import Foundation
import Metal
import OrigamiEngine

/// The wide build (a configured context past `PinnedAttention.narrowContext`, 262,144 keys) against the narrow build on
/// the same problem, or against a path the widened structure is not part of, with keys placed past 262,144: the compact
/// softmax's round words, the K/V page table and file staging past 1,024 pages at file offsets past 2^32, and the
/// indexer's pooled page table and the top-512 selection past 65,536 blocks. No model needed.
package enum WideContextSelfChecks {
    private static func require(_ value: Bool, _ message: @autoclosure () -> String) throws {
        if !value { throw EngineError(message()) }
    }
    private static func metal() throws -> (MTLDevice, MTLCommandQueue) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw FixtureUnavailable(description: "no Metal device")
        }
        return (device, queue)
    }
    private static func buffer(_ device: MTLDevice, _ bytes: Int) throws -> MTLBuffer {
        guard let made = device.makeBuffer(length: max(bytes, 4), options: .storageModeShared) else {
            throw EngineError("Wide-context check allocation failed")
        }
        return made
    }
    private static func upload<T>(_ device: MTLDevice, _ values: [T]) throws -> MTLBuffer {
        let made = try buffer(device, values.count * MemoryLayout<T>.stride)
        values.withUnsafeBytes { if !$0.isEmpty { made.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        return made
    }
    /// One K or V row of `token`: BF16 values in [-0.5, 0.5] that differ from token to token.
    private static func row(_ token: Int, value: Bool) -> [UInt16] {
        (0..<512).map { column in
            BF16.encode(Float((token &* (value ? 43 : 31) &+ column &* (value ? 19 : 13)) % 509 - 254) / 509)
        }
    }
    /// Sorted causal selections with keys in every 262,144-key word of the round mask, rows of 2,051, a few and none.
    private static func selections(rows: Int, keys: Int) -> [[UInt32]] {
        let fixed = [
            0, 1, 4095, 4096, 4097, 8191, 65535, 131071, 262143, 262144, 262145, 262151, 300_001, 393_216, 524_287, 524_288,
            524_289, 600_000, 786_431, 786_432, 786_433, 790_000,
        ]
        return (0..<rows).map { row in
            let position = keys - rows + row
            if row == 1 && rows > 2 { return [] }
            var chosen = Set(fixed.filter { $0 <= position } + [position, position - 1].filter { $0 >= 0 })
            if row % 3 == 0 {
                var key = row * 7
                while chosen.count < PinnedAttention.maximumSelectedKeys && key <= position {
                    chosen.insert(key)
                    key += max(1, position / 1700) + row
                }
            }
            return chosen.sorted().prefix(PinnedAttention.maximumSelectedKeys).map(UInt32.init)
        }
    }

    /// The wide compact softmax keeps its rounds in four 64-bit words, visited in the same ascending order: at 20,000
    /// keys it gives the narrow build's bits, and at 794,624 keys (rounds in all four words) the original batched path's,
    /// which keeps no round mask. The narrow build refuses more than 262,144 keys, and the wide one the in-memory-only paths.
    package static func compactSoftmaxWords() throws {
        let (device, queue) = try metal()
        let ledger = try MemoryLedger(ceiling: 12_000_000_000, transientMargin: 1_000_000_000)
        let narrow = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true)
        let wide = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true, context: 300_000)
        try require(narrow.maximumKeys == 262_144 && wide.maximumKeys == 1_048_576, "The wide build does not address 1,048,576 keys")
        for flags in [(true, false), (false, true)] {
            var refused = false
            do {
                _ = try PinnedAttention(
                    ledger: ledger, architecture: .medium, batched: true, registerDecode: flags.0, fusedPrefill: flags.1,
                    context: 300_000)
            } catch let error as EngineError { refused = error.code == "invalid_configuration" }
            try require(refused, "The wide build took a path that addresses 262,144 keys at most")
        }
        let width = ModelLayout.shape.attentionWidth
        for (keys, rows) in [(20_000, 3), (20_000, 9), (794_624, 3), (794_624, 9)] {
            try autoreleasepool {
                // A 4,096-token pattern repeated, then every selected token's own rows: a wrong page or offset reads other bits.
                let key = try buffer(device, keys * 1024)
                let value = try buffer(device, keys * 1024)
                let block = 4096
                let keyBlock = (0..<block).flatMap { row($0, value: false) }
                let valueBlock = (0..<block).flatMap { row($0, value: true) }
                for start in stride(from: 0, to: keys, by: block) {
                    let count = min(block, keys - start) * 1024
                    keyBlock.withUnsafeBytes {
                        key.contents().advanced(by: start * 1024).copyMemory(from: $0.baseAddress!, byteCount: count)
                    }
                    valueBlock.withUnsafeBytes {
                        value.contents().advanced(by: start * 1024).copyMemory(from: $0.baseAddress!, byteCount: count)
                    }
                }
                let positions = selections(rows: rows, keys: keys)
                for token in Set(positions.joined()) {
                    row(Int(token), value: false).withUnsafeBytes {
                        key.contents().advanced(by: Int(token) * 1024).copyMemory(from: $0.baseAddress!, byteCount: 1024)
                    }
                    row(Int(token), value: true).withUnsafeBytes {
                        value.contents().advanced(by: Int(token) * 1024).copyMemory(from: $0.baseAddress!, byteCount: 1024)
                    }
                }
                let query = try upload(device, (0..<rows * width).map { BF16.encode(Float(($0 * 37 + 11) % 509 - 254) / 300) })
                let stride = max(1, positions.map(\.count).max()!)
                func run(_ attention: PinnedAttention, original: Bool) throws -> [UInt32] {
                    let ids = try buffer(device, rows * PinnedAttention.maximumSelectedKeys * 4)
                    let counts = try buffer(device, rows * 4)
                    let output = try buffer(device, rows * width * 4)
                    let scores = try buffer(device, PinnedAttention.maximumScoreScratchBytes)
                    guard let command = queue.makeCommandBuffer() else { throw EngineError("No wide-context command") }
                    let encoded = try attention.encodeHostPositions(command, selected: positions, keys: keys, ids: ids, counts: counts)
                    if original {
                        try attention.encodeOriginalBatched(
                            command, query: query, key: key, value: value, ids: ids, counts: counts, output: output, scores: scores,
                            rows: rows, keys: keys, stride: stride)
                    } else {
                        try attention.encodeAttention(
                            command, query: query, key: key, value: value, positions: encoded, output: output,
                            scratch: .init(intermediate: nil, sums: nil, maxima: nil, scores: scores))
                    }
                    command.commit()
                    command.waitUntilCompleted()
                    try require(command.status == .completed, "Wide-context attention failed: \(String(describing: command.error))")
                    return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: UInt32.self), count: rows * width))
                }
                let compact = try run(wide, original: false)
                let control = keys <= narrow.maximumKeys ? try run(narrow, original: false) : try run(wide, original: true)
                try require(
                    compact == control && compact.contains { $0 & 0x7fff_ffff != 0 },
                    "The wide compact softmax differs from the \(keys <= 262_144 ? "narrow build" : "original batched path") at \(keys) keys, \(rows) rows"
                )
            }
        }
        var refused = false
        do { _ = try narrow.bufferScratchPlan(rows: 3, keys: 262_145) } catch is EngineError { refused = true }
        try require(refused, "The narrow build took more than 262,144 keys")
    }

    /// A file-backed conversation of 300,000 tokens (1,172 pages a vector, past the narrow table's 1,024) whose pages sit
    /// past slot 16,384 of the context file (offsets past 2^32 bytes): the wide paged library, reading through the staging
    /// frame of a 1,048,576-token context, gives the contiguous arrays' bits for a decode row (sparse staging, 1,024
    /// partitions) and a three-row prompt (whole-layer staging, compact softmax).
    package static func filePagesPastNarrow() throws {
        let ledger = try MemoryLedger(ceiling: 16_000_000_000, transientMargin: 1_000_000_000)
        let old = 300_000
        let burnt = 16_400
        try autoreleasepool {
            let store = try QSAFilePageStore(
                parent: CheckFixtures.scratch, diskBytes: UInt64(burnt + 2400) * UInt64(QSAFilePageStore.pageBytes), ledger: ledger)
            // One row a slot, held, so the conversation's pages are written past 4 GiB of the (sparse) file.
            let first = row(0, value: false)
            let held = try (0..<burnt).map { _ in try first.withUnsafeBytes { try store.make(suffix: $0) } }
            let arena = try QSAPageArena(
                ledger: ledger, maximumBytes: UInt64(old) * 64 + 16_777_216, fileStore: store, stagingTokens: PinnedAttention.maximumContext
            )
            var storage = QSAPagedStorage(arena: arena)
            for start in stride(from: 0, to: old, by: 65_536) {
                let count = min(65_536, old - start)
                storage.keys = try storage.keys.appending((start..<(start + count)).flatMap { row($0, value: false) })
                storage.values = try storage.values.appending((start..<(start + count)).flatMap { row($0, value: true) })
                storage.pooled = try storage.pooled.appending([UInt16](repeating: 0x3f80, count: count / 4 * 128))
            }
            let state = try QSAState(offset: old, pages: storage, rawTail: [])
            guard case .file(let keyPages) = storage.keys else { throw EngineError("The file-backed arena kept its keys in memory") }
            try require(
                keyPages.pages.count == 1172 && keyPages.pages.allSatisfy { $0.cacheIdentity.slot >= burnt },
                "The conversation's pages are not past 1,024 pages and 2^32 bytes of the file")
            let attention = try PinnedAttention(
                ledger: ledger, architecture: .medium, batched: true, context: PinnedAttention.maximumContext)
            let width = ModelLayout.shape.attentionWidth
            for rows in [1, 3] {
                try autoreleasepool {
                    let keys = old + rows
                    let q = (0..<rows * width).map { BF16.decode(BF16.encode(Float(($0 * 29 + 5) % 509 - 254) / 300)) }
                    let newK = (old..<keys).flatMap { row($0, value: false) }
                    let newV = (old..<keys).flatMap { row($0, value: true) }
                    let positions = selections(rows: rows, keys: keys)
                    let expected = try attention.attention(
                        queries: q, oldKeys: state.keys, newKeys: newK, oldValues: state.values, newValues: newV,
                        selectedPositions: positions)
                    let storage = try attention.makePagedStorage(capacityTokens: keys)
                    let actual = try attention.attentionPaged(
                        queries: q, state: state, newKeys: newK, newValues: newV, selectedPositions: positions, storage: storage)
                    try require(
                        expected.map(\.bitPattern) == actual.map(\.bitPattern) && expected.contains { $0 != 0 },
                        "File pages past 1,024 and 2^32 bytes changed attention bits at \(rows) rows")
                    try require(
                        storage.snapshot().sharedPrefixBytes <= UInt64(QSAFileStaging.frameBytes(capacity: PinnedAttention.maximumContext)),
                        "The wide staging frame is not the one read")
                }
            }
            withExtendedLifetime(held) {}
        }
        try require(ledger.snapshot().reserved == 0, "The wide file-page check leaked its admission")
    }

    /// The indexer reads 75,000 pooled blocks (1,172 pages, past the narrow table's 1,024) through the wide page table with
    /// the bits of a whole FP32 copy, and the top-512 selection over them (and over the maximum 262,144 columns) is the
    /// host reference's.
    package static func indexerPastNarrow() throws {
        let (device, queue) = try metal()
        let ledger = try MemoryLedger(ceiling: 8_000_000_000, transientMargin: 1_000_000_000)
        try autoreleasepool {
            let indexer = try PinnedIndexer(ledger: ledger, context: PinnedAttention.maximumContext)
            try require(indexer.pooledPages == 4096, "The wide indexer table does not hold 4,096 pages")
            let table = try QSAPooledPageTable(
                device: device, ledger: ledger, arguments: indexer.pooledArguments, pages: indexer.pooledPages)
            let arena = try QSAPageArena(ledger: ledger, maximumBytes: 64 << 20)
            var state: UInt64 = 0x5EED_1000
            func next() -> Float {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return Float(Int(state >> 41) % 4001 - 2000) / 1000
            }
            let reference = try ReferenceKernels()
            let selector = try BatchedTopIndices(ledger: ledger)
            for (offset, rows) in [(300_000, 1), (299_996, 8)] {
                try autoreleasepool {
                    let keys = offset + rows
                    let blocks = keys / 4
                    let old = offset / 4
                    let pooled = try QSAPagedVector(arena: arena, pageElements: 64 * 128).appending(
                        (0..<old * 128).map { _ in BF16.encode(next()) })
                    let pages = try pooled.pooledMetalBuffers(device: device)
                    let query = try upload(device, (0..<rows * 512).map { _ in next() })
                    let fresh = try upload(device, (0..<max(1, (blocks - old) * 128)).map { _ in next() })
                    let whole = try upload(
                        device,
                        pooled.array().map { Float(bitPattern: UInt32($0) << 16) }
                            + Array(
                                UnsafeBufferPointer(
                                    start: fresh.contents().assumingMemoryBound(to: Float.self), count: (blocks - old) * 128)))
                    let stripe = try PinnedIndexer.tileRows(rows: rows, blocks: blocks, limit: indexer.blockLimit)
                    let dots = try buffer(device, stripe * 4 * blocks * 4)
                    var results: [[Float]] = []
                    for paged in [false, true] {
                        let output = try buffer(device, rows * blocks * 4)
                        guard let command = queue.makeCommandBuffer() else { throw EngineError("No wide indexer command") }
                        let keysTable =
                            paged
                            ? PinnedIndexer.PagedKeys(
                                table: table.table, resources: try table.bind(pages.map { ($0, 0) }, command: command), fresh: fresh,
                                oldBlocks: old) : nil
                        for first in Swift.stride(from: 0, to: rows, by: stripe) {
                            try indexer.encodeScores(
                                command, query: query, queryOffset: first * 512 * 4, pooledKeys: paged ? nil : whole, paged: keysTable,
                                dots: dots, output: output, outputOffset: first * blocks * 4, rows: min(stripe, rows - first),
                                blocks: blocks)
                        }
                        command.commit()
                        command.waitUntilCompleted()
                        try require(command.status == .completed, "Wide indexer failed: \(String(describing: command.error))")
                        results.append(
                            Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: rows * blocks)))
                    }
                    try require(
                        pages.count > 1024 && results[0].map(\.bitPattern) == results[1].map(\.bitPattern),
                        "Pooled scores read through the wide table differ from the FP32 copy at \(blocks) blocks")
                    let positions = (0..<rows).map { offset + $0 }
                    let selected = try selector.selectedPositions(scores: results[1], positions: positions, kvLength: keys)
                    for row in 0..<rows {
                        let expected = try reference.selectedPositions(
                            scores: Array(results[1][(row * blocks)..<((row + 1) * blocks)]), position: positions[row], kvLength: keys)
                        try require(
                            selected[row] == expected && selected[row].contains { $0 >= 262_144 },
                            "The selection over \(blocks) blocks differs from the host reference")
                    }
                }
            }
            // The most columns the selection takes, with ties, NaNs and infinities: eight merge levels.
            let columns = BatchedTopIndices.maximumColumns
            var scores = (0..<2 * columns).map { _ in next() }
            scores[5] = .nan
            scores[columns + 7] = .infinity
            for i in Swift.stride(from: 3, to: 2 * columns, by: 1009) { scores[i] = 1.5 }
            let top = try selector.topIndices(scores: scores, columns: columns, count: 512)
            for row in 0..<2 {
                let expected = try reference.topIndices(scores: Array(scores[(row * columns)..<((row + 1) * columns)]), count: 512)
                try require(top[row] == expected, "The top 512 of \(columns) columns differ from the host reference")
            }
        }
        try require(ledger.snapshot().reserved == 0, "The wide indexer check leaked its admission")
    }
}
