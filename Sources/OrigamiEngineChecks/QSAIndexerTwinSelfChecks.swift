import Foundation
import Metal
import OrigamiEngine

/// Bit-for-bit twins of the prompt path's faster QSA indexer kernels against the kernels they replace, model-free:
/// the 32 x 32 tiled scores (FP32 and paged forms, the finish fused in) against the 8 x 8 dots and the finish, and the radix-select top-k against the chunk
/// sort and merges. Inputs carry NaN, infinities, -0 and subnormals; shapes cover edge tiles and 2K to 128K columns.
/// `bench` prints GPU-time medians of 7 runs of each (indicative only on a shared GPU).
package enum QSAIndexerTwinSelfChecks {
    private struct RNG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) * 4 - 2 }
    }
    private static let specials: [Float] = [
        .nan, .infinity, -.infinity, -0.0, Float(bitPattern: 0x0001_16c2), Float(bitPattern: 0x8000_1be0),
    ]  // subnormals: about 1e-40 and -1e-41
    private static let specialBits: [UInt16] = [0x7FC0, 0x7F80, 0xFF80, 0x8000, 0x0001, 0x8003]
    private static func floats(_ count: Int, seed: UInt64, every: Int = 4099) -> [Float] {
        var rng = RNG(state: seed)
        return (0..<count).map { $0 % every == every - 1 ? specials[($0 / every) % specials.count] : rng.unit() }
    }
    private static func buffer(_ device: MTLDevice, _ bytes: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else { throw EngineError("Twin buffer") }
        return b
    }
    private static func buffer(_ device: MTLDevice, _ values: [Float]) throws -> MTLBuffer {
        let b = try buffer(device, values.count * 4)
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return b
    }
    private static func run(_ queue: MTLCommandQueue, _ body: (MTLCommandBuffer) throws -> Void) throws -> Double {
        guard let command = queue.makeCommandBuffer() else { throw EngineError("Twin command") }
        try body(command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw EngineError.gpu("Twin command failed", command.error) }
        return command.gpuEndTime - command.gpuStartTime
    }

    /// The tiled scores against the 8 x 8 dots and the finish: finished scores byte for byte, both key forms.
    package static func tiledDots() throws { _ = try dots(timed: false) }

    private static func dots(timed: Bool) throws -> [String] {
        let ledger = try MemoryLedger()
        var lines: [String] = []
        try autoreleasepool {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
                throw EngineError("Metal unavailable")
            }
            let indexer = try PinnedIndexer(ledger: ledger)
            let table = try QSAPooledPageTable(device: device, ledger: ledger, arguments: indexer.pooledArguments)
            // (rows, blocks, blocks read from pages): edge row and block tiles, a partial last page, 2K to 40K blocks.
            let shapes =
                timed
                ? [(256, 2048, 2040), (256, 8192, 8180), (64, 32768, 32760)]
                : [(4, 600, 590), (5, 2048, 2040), (37, 8192, 8100), (256, 2051, 2048), (256, 8192, 8128), (52, 40001, 39990)]
            for (index, (rows, blocks, old)) in shapes.enumerated() {
                try autoreleasepool {
                    let seed = UInt64(index * 7 + 1)
                    let query = try buffer(device, floats(rows * 512, seed: seed, every: 1021))
                    let wholeKeys = floats(blocks * 128, seed: seed + 100)
                    let flat = try buffer(device, wholeKeys)
                    let fresh = try buffer(device, Array(wholeKeys[(old * 128)...]))
                    var rng = RNG(state: seed + 200)
                    let pooled: [UInt16] = (0..<old * 128).map {
                        $0 % 3001 == 3000 ? specialBits[($0 / 3001) % specialBits.count] : BF16.encode(rng.unit())
                    }
                    let pooledBuffer = try indexer.copyPooled(pooled)
                    let pages = stride(from: 0, to: pooled.count, by: 64 * 128).map { (buffer: pooledBuffer, offset: $0 * 2) }
                    var times: [Double] = [0, 0, 0, 0]
                    for paged in [false, true] {
                        var pair: [[UInt32]] = []
                        for tiled in [false, true] {
                            indexer.tiledMinimumRows = tiled ? 4 : 1000
                            let dots = try buffer(device, rows * 4 * blocks * 4)
                            let output = try buffer(device, rows * blocks * 4)
                            memset(dots.contents(), 0xA5, dots.length)
                            memset(output.contents(), 0xA5, output.length)
                            var samples: [Double] = []
                            for _ in 0..<(timed ? 7 : 1) {
                                samples.append(
                                    try run(queue) { command in
                                        if paged {
                                            let keys = PinnedIndexer.PagedKeys(
                                                table: table.table, resources: try table.bind(pages, command: command), fresh: fresh,
                                                oldBlocks: old)
                                            try indexer.encodeScores(
                                                command, query: query, paged: keys, dots: dots, output: output, rows: rows, blocks: blocks)
                                        } else {
                                            try indexer.encodeScores(
                                                command, query: query, pooledKeys: flat, dots: dots, output: output, rows: rows,
                                                blocks: blocks)
                                        }
                                    })
                            }
                            times[(paged ? 2 : 0) + (tiled ? 1 : 0)] = samples.sorted()[samples.count / 2]
                            pair.append(
                                Array(
                                    UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: UInt32.self), count: rows * blocks)
                                ))
                        }
                        guard pair[0] == pair[1] else {
                            let at = pair[0].indices.first { pair[0][$0] != pair[1][$0] } ?? -1
                            throw EngineError("Tiled indexer scores differ (rows \(rows), blocks \(blocks), paged \(paged)) at word \(at)")
                        }
                    }
                    lines.append(
                        String(
                            format: "dots rows %d blocks %d: flat 8x8 %.3f ms, tiled %.3f ms; paged 8x8 %.3f ms, tiled %.3f ms", rows,
                            blocks, times[0] * 1000, times[1] * 1000, times[2] * 1000, times[3] * 1000))
                }
            }
            indexer.tiledMinimumRows = 4
        }
        guard ledger.snapshot().reserved == 0 else { throw EngineError("Indexer twin check leaked a reservation") }
        return lines
    }

    /// The radix-select top 512 against the chunk sort and merges: the pairs (key, column) byte for byte, in order.
    package static func radixSelection() throws { _ = try selection(timed: false) }

    private static func selection(timed: Bool) throws -> [String] {
        let ledger = try MemoryLedger()
        var lines: [String] = []
        try autoreleasepool {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
                throw EngineError("Metal unavailable")
            }
            let selector = try BatchedTopIndices(ledger: ledger)
            let shapes = timed ? [(256, 2052), (256, 8192), (256, 32768)] : [(256, 2049), (256, 8192), (64, 32768), (8, 131072)]
            for (rows, columns) in shapes {
                for kind in timed ? ["random"] : ["random", "ties", "masked", "special"] {
                    try autoreleasepool {
                        var rng = RNG(state: UInt64(columns + kind.count))
                        var scores = [Float](repeating: 0, count: rows * columns)
                        for row in 0..<rows {
                            // Visible prefix for "masked": some rows see fewer than 512 blocks, one sees none.
                            let visible = row == 0 ? 0 : (row * 977) % (columns + 1)
                            for column in 0..<columns {
                                let r = rng.next()
                                let value: Float
                                switch kind {
                                case "ties": value = Float(r % 3)
                                case "masked": value = column < visible ? rng.unit() : -.infinity
                                case "special":
                                    value =
                                        row == 1
                                        ? .nan : r % 5 == 0 ? specials[Int(r >> 8) % specials.count] : Float(Int(r >> 16) % 64) / 8 - 4
                                default: value = rng.unit()
                                }
                                scores[row * columns + column] = value
                            }
                        }
                        let input = try buffer(device, scores)
                        let plan = try BatchedTopIndices.bufferPlan(rows: rows, columns: columns, count: 512)
                        var outputs: [[UInt32]] = []
                        var times: [Double] = []
                        for radix in [false, true] {
                            selector.radixMinimumColumns = radix ? 2049 : Int.max
                            let first = try buffer(device, plan.firstBytes)
                            let second = try buffer(device, plan.secondBytes)
                            var result: MTLBuffer?
                            var samples: [Double] = []
                            for _ in 0..<(timed ? 7 : 1) {
                                memset(first.contents(), 0xA5, first.length)
                                samples.append(
                                    try run(queue) { command in
                                        result = try selector.encodeTopIndices(
                                            command, scores: input, first: first, second: second, rows: rows, columns: columns, count: 512)
                                    })
                            }
                            times.append(samples.sorted()[samples.count / 2])
                            outputs.append(
                                Array(
                                    UnsafeBufferPointer(start: result!.contents().assumingMemoryBound(to: UInt32.self), count: rows * 1024))
                            )
                        }
                        selector.radixMinimumColumns = 2049
                        guard outputs[0] == outputs[1] else {
                            let at = outputs[0].indices.first { outputs[0][$0] != outputs[1][$0] } ?? -1
                            throw EngineError("Radix top-512 differs from the chunk sort (\(rows) x \(columns), \(kind)) at word \(at)")
                        }
                        lines.append(
                            String(
                                format: "top-512 rows %d columns %d %@: chunk sort %.3f ms, radix %.3f ms", rows, columns, kind,
                                times[0] * 1000, times[1] * 1000))
                    }
                }
            }
        }
        guard ledger.snapshot().reserved == 0 else { throw EngineError("Selection twin check leaked a reservation") }
        return lines
    }

    /// The QSA selection with the causal mask read inside the radix select against the masked copy before it: selected
    /// pairs, key ids, counts and the exception flag byte for byte. Rows see nothing, a partial block, the middle, all.
    package static func fusedMask() throws { _ = try masking(timed: false) }

    private static func masking(timed: Bool) throws -> [String] {
        let ledger = try MemoryLedger()
        var lines: [String] = []
        try autoreleasepool {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
                throw EngineError("Metal unavailable")
            }
            let selector = try BatchedTopIndices(ledger: ledger)
            let selection = try QSADeviceSelection(device: device, selector: selector)
            let shapes = timed ? [(256, 32768), (256, 131072)] : [(256, 8196), (37, 32768), (16, 131072), (3, 1_048_576)]
            for (rows, keys) in shapes {
                try autoreleasepool {
                    let columns = keys / 4
                    var rng = RNG(state: UInt64(keys + rows))
                    let edges = [0, 2, 3, 4, 7, keys - 1, keys - 2]
                    let positions = (0..<rows).map { row in row < edges.count ? edges[row] : Int(rng.next() % UInt64(keys)) }
                    let scores = try buffer(device, floats(rows * columns, seed: UInt64(keys), every: 997))
                    let plan = try BatchedTopIndices.bufferPlan(rows: rows, columns: columns, count: 512)
                    let masked = try buffer(device, rows * columns * 4)
                    let first = try buffer(device, plan.firstBytes)
                    let second = try buffer(device, plan.secondBytes)
                    var outputs: [[UInt32]] = []
                    var times: [Double] = []
                    for fused in [false, true] {
                        selection.fusesMask = fused
                        let ids = try buffer(device, rows * PinnedAttention.maximumSelectedKeys * 4)
                        let counts = try buffer(device, rows * 4)
                        let exceptions = try buffer(device, 4)
                        let positionsBuffer = try buffer(device, rows * 4)
                        var samples: [Double] = []
                        for _ in 0..<(timed ? 7 : 1) {
                            for b in [first, ids, counts] { memset(b.contents(), 0xA5, b.length) }
                            memset(exceptions.contents(), 0, 4)
                            samples.append(
                                try run(queue) { command in
                                    _ = try selection.encode(
                                        command, positions: positions, keys: keys, positionsBuffer: positionsBuffer, scores: scores,
                                        masked: masked, first: first, second: second, ids: ids, counts: counts, exceptions: exceptions)
                                })
                        }
                        times.append(samples.sorted()[samples.count / 2])
                        func words(_ b: MTLBuffer, _ count: Int) -> [UInt32] {
                            Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt32.self), count: count))
                        }
                        outputs.append(
                            words(first, rows * 1024) + words(ids, rows * PinnedAttention.maximumSelectedKeys) + words(counts, rows)
                                + words(exceptions, 1))
                    }
                    selection.fusesMask = true
                    guard outputs[0] == outputs[1] else {
                        let at = outputs[0].indices.first { outputs[0][$0] != outputs[1][$0] } ?? -1
                        throw EngineError("Fused-mask QSA selection differs (\(rows) rows, \(keys) keys) at word \(at)")
                    }
                    lines.append(
                        String(
                            format: "QSA selection rows %d keys %d: mask copy + radix %.3f ms, fused %.3f ms", rows, keys,
                            times[0] * 1000, times[1] * 1000))
                }
            }
        }
        guard ledger.snapshot().reserved == 0 else { throw EngineError("Mask twin check leaked a reservation") }
        return lines
    }

    /// `engine-checks --bench-qsa-indexer`: medians of 7 runs of each kernel at prompt shapes.
    package static func bench() throws {
        for line in try dots(timed: true) + selection(timed: true) + masking(timed: true) { print(line) }
    }
}
