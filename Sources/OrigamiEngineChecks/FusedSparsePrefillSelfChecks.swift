import Foundation
import Metal
import OrigamiEngine

/// `fused_sparse_prefill_attention` against the current compact-reuse path (the release kernels: grouped PV and
/// `qsa_exact_kernels`) and a double-precision CPU reference of exact softmax attention over the same selected
/// keys. Not bitwise, so the check bounds the error (normalised by the largest reference value of each row's head),
/// and proves the rest: two runs equal, a row's bits independent of the other rows of its 8-query group, empty
/// selections averaged as the current uniform default, non-finite inputs flagged in the same (row, head) outputs
/// (what the gate's host replay keys on), the paged library equal to the nonpaged one. GPU times in `reports` are
/// interleaved current/fused pairs on a shared GPU: indicative only.
package enum FusedSparsePrefillSelfChecks {
    nonisolated(unsafe) package static var reports: [[String: Any]] = []
    private static func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw EngineError(message) }
    }
    private struct RNG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
    }
    private static func fill(_ buffer: MTLBuffer, count: Int, seed: UInt64, scale: Float) {
        let p = buffer.contents().assumingMemoryBound(to: UInt16.self)
        var rng = RNG(state: seed)
        // Every 97th element is -0, to keep signed zeros in the operands.
        for i in 0..<count { p[i] = i % 97 == 0 ? 0x8000 : BF16.encode((rng.unit() * 2 - 1) * scale) }
    }
    private static let maxKeys = 32768

    package static func bounds() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device for the fused sparse attention check")
        }
        reports = []
        let limit = 1_000_000_000
        let ledger = try MemoryLedger(ceiling: 1_200_000_000, transientMargin: 1_000_000)
        try autoreleasepool {
            let control = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true, fusedPrefill: true)
            control.compactPVGrouped = true
            control.qsaExactKernels = true
            try control.prepareExactKernels()
            let variant = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true, fusedPrefill: true)
            variant.compactPVGrouped = true
            variant.qsaExactKernels = true
            try variant.prepareExactKernels()
            variant.fusedSparsePrefill = true
            let lease = try ledger.reserve(bytes: UInt64(limit), category: "fused_sparse_prefill_fixture")
            defer { try? ledger.release(lease) }
            func buffer(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw EngineError("Fused sparse attention fixture allocation failed")
                }
                return b
            }
            let query = try buffer(256 * 6144 * 2)
            let key = try buffer(maxKeys * 512 * 2)
            let value = try buffer(maxKeys * 512 * 2)
            let ids = try buffer(256 * 2051 * 4)
            let counts = try buffer(256 * 4)
            let outs = try (0..<3).map { _ in try buffer(256 * 6144 * 4) }
            let scratch = try (0..<2).map { _ in try buffer(PinnedAttention.maximumScoreScratchBytes) }
            func run(_ attention: PinnedAttention, _ positions: [[UInt32]], keys: Int, _ out: MTLBuffer, _ scratch: MTLBuffer) throws
                -> Double
            {
                guard let command = queue.makeCommandBuffer() else { throw EngineError("Fused sparse fixture command unavailable") }
                memset(out.contents(), 0xA5, positions.count * 6144 * 4)
                let ticket = try attention.encodeHostPositions(command, selected: positions, keys: keys, ids: ids, counts: counts)
                try attention.encodeAttention(
                    command, query: query, key: key, value: value, positions: ticket, output: out,
                    scratch: .init(intermediate: nil, sums: nil, maxima: nil, scores: scratch))
                command.commit()
                command.waitUntilCompleted()
                guard command.status == .completed else { throw EngineError.gpu("Fused sparse fixture command failed", command.error) }
                return command.gpuEndTime - command.gpuStartTime
            }
            func floats(_ b: MTLBuffer, _ rows: Int) -> [Float] {
                Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: rows * 6144))
            }
            func bits(_ b: MTLBuffer, _ rows: Int) -> [UInt32] {
                Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt32.self), count: rows * 6144))
            }
            // Exact softmax attention in double over the selected keys (uniform over all keys when none).
            func reference(_ positions: [[UInt32]], keys: Int, row: Int, head: Int) -> [Double] {
                let q = query.contents().assumingMemoryBound(to: UInt16.self) + (row * 24 + head) * 256
                let k = key.contents().assumingMemoryBound(to: UInt16.self)
                let v = value.contents().assumingMemoryBound(to: UInt16.self)
                let kv = (head / 12) * 256
                let selected = positions[row].isEmpty ? (0..<UInt32(keys)).map { $0 } : positions[row]
                let qd = (0..<256).map { Double(BF16.decode(q[$0])) }
                var scores = [Double](repeating: 0, count: selected.count)
                for (i, id) in selected.enumerated() {
                    let base = Int(id) * 512 + kv
                    var s = 0.0
                    for d in 0..<256 { s += qd[d] * Double(BF16.decode(k[base + d])) }
                    scores[i] = positions[row].isEmpty ? 0 : s / 16
                }
                let m = scores.max() ?? 0
                var o = [Double](repeating: 0, count: 256)
                var sum = 0.0
                for (i, id) in selected.enumerated() {
                    let w = exp(scores[i] - m)
                    sum += w
                    let base = Int(id) * 512 + kv
                    for d in 0..<256 { o[d] += w * Double(BF16.decode(v[base + d])) }
                }
                return o.map { $0 / sum }
            }
            // Largest error of `x` against each sampled (row, head) reference, normalised by that head's largest |ref|.
            func referenceError(_ x: [Float], _ positions: [[UInt32]], keys: Int, rows: [Int]) -> (abs: Double, normalized: Double) {
                var worst = (abs: 0.0, normalized: 0.0)
                for row in rows {
                    for head in 0..<24 {
                        let ref = reference(positions, keys: keys, row: row, head: head)
                        let scale = max(ref.map(Swift.abs).max() ?? 0, 1e-30)
                        for d in 0..<256 {
                            let e = Swift.abs(Double(x[(row * 24 + head) * 256 + d]) - ref[d])
                            worst = (max(worst.abs, e), max(worst.normalized, e / scale))
                        }
                    }
                }
                return worst
            }
            func pairError(_ x: [Float], _ y: [Float], rows: Int) -> (abs: Double, normalized: Double) {
                var worst = (abs: 0.0, normalized: 0.0)
                for rh in 0..<rows * 24 {
                    var scale = 1e-30
                    for d in 0..<256 { scale = max(scale, Double(Swift.abs(y[rh * 256 + d]))) }
                    for d in 0..<256 {
                        let e = Double(Swift.abs(x[rh * 256 + d] - y[rh * 256 + d]))
                        worst = (max(worst.abs, e), max(worst.normalized, e / scale))
                    }
                }
                return worst
            }
            func sameBits(_ a: [UInt32], _ b: [UInt32], rows: [Int], _ what: String) throws {
                for row in rows {
                    for i in row * 6144..<(row + 1) * 6144 where a[i] != b[i] && (a[i] | b[i]) != 0x8000_0000 {
                        throw EngineError(
                            String(format: "%@: row %d head %d col %d %08x/%08x", what, row, (i % 6144) / 256, i % 256, a[i], b[i]))
                    }
                }
            }

            // 1. Bounds and determinism over shapes and value ranges.
            let shapes: [(rows: Int, keys: Int, heavy: Bool)] = [
                (256, 32768, false), (256, 32768, true), (256, 8192, false), (256, 2048, false),
                (253, 32768, false), (11, 8192, false), (3, 4099, false),
            ]
            let ranges: [(name: String, q: Float, k: Float, v: Float)] = [
                ("uniform", 2, 2, 4), ("sharp", 16, 2, 4), ("tiny-values", 2, 2, 1e-30),
            ]
            for range in ranges {
                fill(query, count: 256 * 6144, seed: 11, scale: range.q)
                fill(key, count: maxKeys * 512, seed: 13, scale: range.k)
                fill(value, count: maxKeys * 512, seed: 17, scale: range.v)
                for shape in shapes {
                    try autoreleasepool {
                        let (rows, keys) = (shape.rows, shape.keys)
                        let label = "rows=\(rows) keys=\(keys) \(shape.heavy ? "heavy" : "calibrated") \(range.name)"
                        let positions = QSAExactKernelSelfChecks.selections(rows: rows, keys: keys, heavy: shape.heavy, seed: 101)
                        _ = try run(control, positions, keys: keys, outs[0], scratch[0])
                        let before = variant.fusedSparsePrefillDispatches
                        _ = try run(variant, positions, keys: keys, outs[1], scratch[1])
                        _ = try run(variant, positions, keys: keys, outs[2], scratch[1])
                        try require(variant.fusedSparsePrefillDispatches - before == 2, "Fused sparse path not taken \(label)")
                        try require(control.fusedSparsePrefillDispatches == 0, "Control took the fused sparse path \(label)")
                        try sameBits(bits(outs[1], rows), bits(outs[2], rows), rows: Array(0..<rows), "Fused sparse runs differ \(label)")
                        let current = floats(outs[0], rows)
                        let fused = floats(outs[1], rows)
                        try require(fused.allSatisfy(\.isFinite), "Fused sparse output not finite \(label)")
                        let sample = Array(Swift.stride(from: 0, to: rows, by: 16)) + [rows - 1]
                        let vsCurrent = pairError(fused, current, rows: rows)
                        let currentRef = referenceError(current, positions, keys: keys, rows: sample)
                        let fusedRef = referenceError(fused, positions, keys: keys, rows: sample)
                        // Both paths end in a BF16 cut (2^-9 relative) after BF16 weights; the fused one must stay
                        // within the current path's own distance from exact attention, with one BF16 step of slack; the
                        // distance between the two paths (mostly the current path's own error, large when BF16 scores meet a
                        // sharp softmax) within twice that error and four BF16 steps.
                        try require(
                            fusedRef.normalized <= max(1.5 * currentRef.normalized, 1.0 / 128)
                                && vsCurrent.normalized <= 2 * currentRef.normalized + 1.0 / 32,
                            "Fused sparse error out of bounds \(label): vs exact \(fusedRef.normalized) (current \(currentRef.normalized)), vs current \(vsCurrent.normalized)"
                        )
                        reports.append([
                            "case": "bounds", "rows": rows, "keys": keys, "selection": shape.heavy ? "heavy" : "calibrated",
                            "values": range.name, "maxAbsVsCurrent": vsCurrent.abs, "maxNormalizedVsCurrent": vsCurrent.normalized,
                            "maxAbsVsExact": fusedRef.abs, "maxNormalizedVsExact": fusedRef.normalized,
                            "currentMaxAbsVsExact": currentRef.abs, "currentMaxNormalizedVsExact": currentRef.normalized,
                            "exactRowsSampled": sample.count, "deterministic": true,
                        ])
                    }
                }
            }

            // 2. Row independence: the other seven rows of every group change selection (and some go empty);
            // rows 3 mod 8 keep theirs and must keep their bits. Empty rows are compared with the current path.
            fill(query, count: 256 * 6144, seed: 11, scale: 2)
            fill(key, count: maxKeys * 512, seed: 13, scale: 2)
            fill(value, count: maxKeys * 512, seed: 17, scale: 4)
            for (rows, keys) in [(256, 32768), (256, 8192), (253, 32768)] {
                let label = "rows=\(rows) keys=\(keys)"
                let positions = QSAExactKernelSelfChecks.selections(rows: rows, keys: keys, heavy: false, seed: 101)
                var others = QSAExactKernelSelfChecks.selections(rows: rows, keys: keys, heavy: true, seed: 202)
                let kept = (0..<rows).filter { $0 % 8 == 3 }
                for row in kept { others[row] = positions[row] }
                let empty = [5, rows - 3]
                for row in empty { others[row] = [] }
                _ = try run(variant, positions, keys: keys, outs[1], scratch[1])
                _ = try run(variant, others, keys: keys, outs[2], scratch[1])
                try sameBits(bits(outs[1], rows), bits(outs[2], rows), rows: kept, "A row's fused sparse bits depend on its group \(label)")
                _ = try run(control, others, keys: keys, outs[0], scratch[0])
                let emptyError = referenceError(floats(outs[2], rows), others, keys: keys, rows: empty)
                let currentEmpty = referenceError(floats(outs[0], rows), others, keys: keys, rows: empty)
                try require(
                    emptyError.normalized <= max(1.5 * currentEmpty.normalized, 1.0 / 128),
                    "Empty-selection rows differ from the uniform default \(label): \(emptyError.normalized) (current \(currentEmpty.normalized))"
                )
                reports.append([
                    "case": "row-independence", "rows": rows, "keys": keys, "keptRows": kept.count, "bitwise": true,
                    "emptyRowsNormalizedVsExact": emptyError.normalized, "currentEmptyRowsNormalizedVsExact": currentEmpty.normalized,
                ])
            }

            // 3. Non-finite inputs: the (row, head) outputs holding a non-finite value match the current path's.
            fill(query, count: 256 * 6144, seed: 11, scale: 2)
            fill(key, count: maxKeys * 512, seed: 13, scale: 2)
            fill(value, count: maxKeys * 512, seed: 17, scale: 4)
            let q = query.contents().assumingMemoryBound(to: UInt16.self)
            let k = key.contents().assumingMemoryBound(to: UInt16.self)
            let v = value.contents().assumingMemoryBound(to: UInt16.self)
            q[3] = BF16.encode(.nan)
            q[6144 + 1] = BF16.encode(.infinity)
            k[5 * 512 + 7] = BF16.encode(.nan)
            k[5 * 512 + 256 + 9] = BF16.encode(.nan)
            v[7 * 512 + 3] = BF16.encode(.infinity)
            v[9 * 512 + 300] = BF16.encode(.nan)
            for (rows, keys) in [(256, 8192), (256, 32768)] {
                let positions = QSAExactKernelSelfChecks.selections(rows: rows, keys: keys, heavy: false, seed: 101)
                _ = try run(control, positions, keys: keys, outs[0], scratch[0])
                _ = try run(variant, positions, keys: keys, outs[1], scratch[1])
                let current = floats(outs[0], rows)
                let fused = floats(outs[1], rows)
                var flagged = 0
                var elementMismatches = 0
                for rh in 0..<rows * 24 {
                    let a = (0..<256).contains { !current[rh * 256 + $0].isFinite }
                    let b = (0..<256).contains { !fused[rh * 256 + $0].isFinite }
                    try require(a == b, "Non-finite outputs differ at row \(rh / 24) head \(rh % 24) rows=\(rows) keys=\(keys)")
                    flagged += a ? 1 : 0
                    for d in 0..<256 where current[rh * 256 + d].isFinite != fused[rh * 256 + d].isFinite { elementMismatches += 1 }
                }
                try require(flagged > 0, "Seeded inputs produced no non-finite output")
                reports.append([
                    "case": "non-finite", "rows": rows, "keys": keys, "flaggedRowHeads": flagged,
                    "elementFinitenessMismatches": elementMismatches,
                ])
            }

            // 4. Interleaved timing at the production tile (256 rows, 32K keys): current, fused, current, fused, ...
            fill(query, count: 256 * 6144, seed: 11, scale: 2)
            fill(key, count: maxKeys * 512, seed: 13, scale: 2)
            fill(value, count: maxKeys * 512, seed: 17, scale: 4)
            for keys in [32768, 8192] {
                let positions = QSAExactKernelSelfChecks.selections(rows: 256, keys: keys, heavy: false, seed: 101)
                var current: [Double] = []
                var fused: [Double] = []
                for _ in 0..<7 {
                    current.append(try run(control, positions, keys: keys, outs[0], scratch[0]))
                    fused.append(try run(variant, positions, keys: keys, outs[1], scratch[1]))
                }
                func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
                reports.append([
                    "case": "timing", "rows": 256, "keys": keys, "pairs": current.count,
                    "currentGPUMilliseconds": current.map { $0 * 1000 }, "fusedGPUMilliseconds": fused.map { $0 * 1000 },
                    "currentMedianMsPerToken": median(current) * 1000 / 256, "fusedMedianMsPerToken": median(fused) * 1000 / 256,
                    "scope": "Whole attention command (prepare and union included) on a shared GPU; indicative",
                ])
            }
        }
        try require(ledger.snapshot().reserved == 0, "Fused sparse fixture retained an allocation charge")
        try pagedEquality()
    }

    /// The paged library (prefix pages through the argument table) gives the nonpaged library's bits.
    private static func pagedEquality() throws {
        let (rows, keys) = (256, 32768)
        try autoreleasepool {
            let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 16_000_000)
            let charge = try ledger.reserve(bytes: 2 * UInt64(keys) * 512 * 4 + 64_000_000, category: "fused_sparse_paged_fixture")
            defer { try? ledger.release(charge) }
            var rng = RNG(state: 23)
            let queryBits = (0..<rows * 6144).map { _ in BF16.encode((rng.unit() * 2 - 1) * 2) }
            let keyBits = (0..<keys * 512).map { _ in BF16.encode((rng.unit() * 2 - 1) * 2) }
            let valueBits = (0..<keys * 512).map { _ in BF16.encode((rng.unit() * 2 - 1) * 4) }
            let queries = queryBits.map(BF16.decode)
            let positions = QSAExactKernelSelfChecks.selections(rows: rows, keys: keys, heavy: false, seed: 101)
            let old = keys - rows
            let arena = try QSAPageArena(ledger: ledger, maximumBytes: UInt64(keys) * 2112 + 16_777_216)
            var state = QSAState(arena: arena)
            for start in stride(from: 0, to: old, by: 256) {
                let end = min(old, start + 256)
                try state.append(
                    keys: Array(keyBits[start * 512..<end * 512]), values: Array(valueBits[start * 512..<end * 512]),
                    pooledKeys: [UInt16](repeating: 0x3f80, count: (end / 4 - start / 4) * 128),
                    rawTail: [UInt16](repeating: 0x3f80, count: end % 4 * 128), tokens: end - start)
            }
            let variant = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true, fusedPrefill: true)
            variant.fusedSparsePrefill = true
            let nonpaged = try variant.attention(
                queries: queries, oldKeys: Array(keyBits[0..<old * 512]), newKeys: Array(keyBits[(old * 512)...]),
                oldValues: Array(valueBits[0..<old * 512]), newValues: Array(valueBits[(old * 512)...]), selectedPositions: positions)
            let storage = try variant.makePagedStorage(capacityTokens: keys)
            let paged = try variant.attentionPaged(
                queries: queries, state: state, newKeys: Array(keyBits[(old * 512)...]), newValues: Array(valueBits[(old * 512)...]),
                selectedPositions: positions, storage: storage)
            try require(variant.fusedSparsePrefillDispatches == 2, "Fused sparse paged path not taken")
            for i in 0..<nonpaged.count where nonpaged[i].bitPattern != paged[i].bitPattern {
                throw EngineError("Paged fused sparse attention differs from nonpaged at \(i)")
            }
            reports.append(["case": "paged", "rows": rows, "keys": keys, "bitwise": true])
        }
    }

    /// `prefill_device_tail` in a QSA layer: the ragged last tile's attention runs its r real rows (keys up to offset + r).
    /// Those rows are NOT bit-equal to the first r rows of the same tile run whole (256 rows, keys up to offset + 256),
    /// with the same selected keys per row: measured, a few values in a thousand differ by rounding (one row runs the
    /// decode kernel, about half its values), for the release path (fused sparse) and the grouped one. The check holds
    /// what is true: two runs give the same bits, and every difference is within 1/32 of its head's range;
    /// `fusedSparsePrefillShapes` records how many values differ (`tail-rows`).
    /// The projections run the padded tile like any other (`PrefillDeviceTailSelfChecks`); the index scores, pooling
    /// and top-512 selection are per-row kernels and not covered here.
    package static func tailRows() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device for the QSA tail-row check")
        }
        let ledger = try MemoryLedger(ceiling: 1_200_000_000, transientMargin: 1_000_000)
        try autoreleasepool {
            let grouped = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true, fusedPrefill: true)
            grouped.compactPVGrouped = true
            grouped.qsaExactKernels = true
            try grouped.prepareExactKernels()
            let fused = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true, fusedPrefill: true)
            fused.compactPVGrouped = true
            fused.qsaExactKernels = true
            try fused.prepareExactKernels()
            fused.fusedSparsePrefill = true
            let lease = try ledger.reserve(bytes: 900_000_000, category: "qsa_tail_rows_fixture")
            defer { try? ledger.release(lease) }
            func buffer(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw EngineError("QSA tail-row fixture allocation failed")
                }
                return b
            }
            let query = try buffer(256 * 6144 * 2)
            let key = try buffer(maxKeys * 512 * 2)
            let value = try buffer(maxKeys * 512 * 2)
            let ids = try buffer(256 * 2051 * 4)
            let counts = try buffer(256 * 4)
            let whole = try buffer(256 * 6144 * 4)
            let tail = try buffer(256 * 6144 * 4)
            fill(query, count: 256 * 6144, seed: 11, scale: 2)
            fill(key, count: maxKeys * 512, seed: 13, scale: 2)
            fill(value, count: maxKeys * 512, seed: 17, scale: 4)
            func run(_ attention: PinnedAttention, _ positions: [[UInt32]], keys: Int, _ out: MTLBuffer) throws {
                guard let command = queue.makeCommandBuffer() else { throw EngineError("QSA tail-row command unavailable") }
                memset(out.contents(), 0xA5, 256 * 6144 * 4)
                // As the workspace sizes it: one or two rows take the decode kernel's partitions.
                let plan = try attention.bufferScratchPlan(rows: positions.count, keys: keys)
                func scratch(_ bytes: Int) throws -> MTLBuffer? { bytes == 0 ? nil : try buffer(bytes) }
                let ticket = try attention.encodeHostPositions(command, selected: positions, keys: keys, ids: ids, counts: counts)
                try attention.encodeAttention(
                    command, query: query, key: key, value: value, positions: ticket, output: out,
                    scratch: .init(
                        intermediate: scratch(plan.intermediateBytes), sums: scratch(plan.sumsBytes), maxima: scratch(plan.maximaBytes),
                        scores: scratch(plan.scoreBytes)))
                command.commit()
                command.waitUntilCompleted()
                guard command.status == .completed else { throw EngineError.gpu("QSA tail-row command failed", command.error) }
            }
            // Offsets below and above the indexer's 2,048 keys; tails as `PrefillDeviceTailSelfChecks` takes them.
            for offset in [1024, 8192 - 256, maxKeys - 256] {
                let positions = QSAExactKernelSelfChecks.selections(rows: 256, keys: offset + 256, heavy: false, seed: 101)
                for (name, attention) in [("fused sparse", fused), ("grouped", grouped)] {
                    try run(attention, positions, keys: offset + 256, whole)
                    for r in [1, 7, 8, 63, 64, 65, 194, 255] {
                        try run(attention, Array(positions.prefix(r)), keys: offset + r, tail)
                        let x = UnsafeBufferPointer(start: whole.contents().assumingMemoryBound(to: Float.self), count: r * 6144)
                        let y = UnsafeBufferPointer(start: tail.contents().assumingMemoryBound(to: Float.self), count: r * 6144)
                        let first = Array(UnsafeBufferPointer(start: tail.contents().assumingMemoryBound(to: UInt32.self), count: r * 6144))
                        try run(attention, Array(positions.prefix(r)), keys: offset + r, tail)
                        try require(
                            first
                                == Array(UnsafeBufferPointer(start: tail.contents().assumingMemoryBound(to: UInt32.self), count: r * 6144)),
                            "QSA \(name) tail of \(r) rows at offset \(offset) differs between two runs")
                        // Each (row, head)'s largest difference over that head's largest value in the whole tile.
                        var differing = 0
                        var worst = 0.0
                        for rh in 0..<(r * 24) {
                            var scale = 1e-30
                            for d in 0..<256 { scale = max(scale, Double(abs(x[rh * 256 + d]))) }
                            for d in 0..<256 where x[rh * 256 + d].bitPattern != y[rh * 256 + d].bitPattern {
                                differing += 1
                                worst = max(worst, Double(abs(x[rh * 256 + d] - y[rh * 256 + d])) / scale)
                            }
                        }
                        try require(
                            worst <= 1.0 / 32,
                            "QSA \(name) tail of \(r) rows at offset \(offset) is \(worst) of a head's range from the whole tile")
                        reports.append([
                            "case": "tail-rows", "path": name, "rows": r, "offset": offset, "differingValues": differing,
                            "values": r * 6144, "maxNormalizedVsWholeTile": worst,
                        ])
                    }
                }
            }
        }
    }
}
