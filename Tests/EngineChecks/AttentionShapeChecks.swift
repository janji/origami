import Foundation
import Metal
import OrigamiEngine

// 3.3.6: the attention kernels built for Qwen4-35B-A3B (16 heads, 8 per KV head) against Flash's (24, 12 per KV
// head), which the bitwise checks hold to MLX and the host. Every kernel computes each head's rows on their own, so
// Flash's head kv * 12 + h (h < 8), given the 35B's head kv * 8 + h and the same keys and values, must give the same
// bits: the decode paths, the stripe and batched prompt paths, the 8K reuse tiles, compact selected attention and the
// compact prefill reuse (grouped, exact and fused sparse).

private func shapeRequire(_ condition: Bool, _ message: String) throws {
    if !condition { throw EngineError(message) }
}

/// One attention call through the buffer entry serving uses (host selection, `encodeAttention`).
private func shapeAttention(
    _ attention: PinnedAttention, shape: QwenShape, queries: [UInt16], keys: [UInt16], values: [UInt16], positions: [[UInt32]]
) throws -> [Float] {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw EngineError("No Metal device for the attention shape check")
    }
    let rows = positions.count
    let count = keys.count / 512
    func buffer(_ bytes: Int) throws -> MTLBuffer {
        guard let made = device.makeBuffer(length: max(bytes, 4), options: .storageModeShared) else {
            throw EngineError("Attention shape check allocation failed")
        }
        return made
    }
    func upload(_ values: [UInt16]) throws -> MTLBuffer {
        let made = try buffer(values.count * 2)
        values.withUnsafeBytes { made.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return made
    }
    let query = try upload(queries)
    let key = try upload(keys)
    let value = try upload(values)
    let ids = try buffer(rows * PinnedAttention.maximumSelectedKeys * 4)
    let counts = try buffer(rows * 4)
    let output = try buffer(rows * shape.attentionWidth * 4)
    let plan = try attention.bufferScratchPlan(rows: rows, keys: count)
    func scratch(_ bytes: Int) throws -> MTLBuffer? { bytes == 0 ? nil : try buffer(bytes) }
    let buffers = try PinnedAttention.BufferScratch(
        intermediate: scratch(plan.intermediateBytes), sums: scratch(plan.sumsBytes), maxima: scratch(plan.maximaBytes),
        scores: scratch(plan.scoreBytes))
    guard let command = queue.makeCommandBuffer() else { throw EngineError("No attention shape check command") }
    let encoded = try attention.encodeHostPositions(command, selected: positions, keys: count, ids: ids, counts: counts)
    try attention.encodeAttention(
        command, query: query, key: key, value: value, positions: encoded, output: output, scratch: buffers)
    command.commit()
    command.waitUntilCompleted()
    try shapeRequire(command.status == .completed, "Attention shape check command failed: \(String(describing: command.error))")
    return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: rows * shape.attentionWidth))
}

/// Runs each (rows, keys) case on `flash` and `small` and requires the shared heads to match bit for bit.
private func shapeCompare(
    _ name: String, flash: PinnedAttention, small: PinnedAttention, cases: [(rows: Int, keys: Int)]
) throws {
    let big = QwenShape.flash
    let little = QwenShape.a3b35
    for (rows, keys) in cases {
        try autoreleasepool {
            func bf16(_ i: Int, _ a: Int, _ b: Int) -> UInt16 { BF16.encode(Float((i * a + b) % 509 - 254) / 513) }
            let k = (0..<(keys * 512)).map { bf16($0, 67, 11) }
            let v = (0..<(keys * 512)).map { bf16($0, 113, 19) }
            let q16 = (0..<(rows * little.attentionWidth)).map { bf16($0, 31, 13) }
            // Flash's other four heads per KV head get unrelated queries; they must not reach the shared heads.
            var q24 = (0..<(rows * big.attentionWidth)).map { bf16($0, 47, 5) }
            for row in 0..<rows {
                for kv in 0..<2 {
                    for h in 0..<little.headsPerKV {
                        let to = ((row * big.heads) + kv * big.headsPerKV + h) * 256
                        let from = ((row * little.heads) + kv * little.headsPerKV + h) * 256
                        q24.replaceSubrange(to..<(to + 256), with: q16[from..<(from + 256)])
                    }
                }
            }
            // Sorted causal selections of up to 2,051 keys, one row with a single key and one with none.
            let positions: [[UInt32]] = (0..<rows).map { row in
                let end = keys - rows + row + 1
                if row == 0 { return [UInt32(end - 1)] }
                if row == 1 && rows > 2 { return [] }
                let n = min(2051, end)
                return n == 1 ? [0] : (0..<n).map { UInt32($0 * (end - 1) / (n - 1)) }
            }
            let expected = try shapeAttention(flash, shape: big, queries: q24, keys: k, values: v, positions: positions)
            let actual = try shapeAttention(small, shape: little, queries: q16, keys: k, values: v, positions: positions)
            var nonzero = false
            for row in 0..<rows {
                for kv in 0..<2 {
                    for h in 0..<little.headsPerKV {
                        let a = ((row * big.heads) + kv * big.headsPerKV + h) * 256
                        let b = ((row * little.heads) + kv * little.headsPerKV + h) * 256
                        for d in 0..<256 {
                            nonzero = nonzero || actual[b + d] != 0
                            try shapeRequire(
                                expected[a + d].bitPattern == actual[b + d].bitPattern,
                                "\(name) at 16 heads differs from Flash's kernel: \(rows)x\(keys) row \(row) head \(kv * 8 + h)")
                        }
                    }
                }
            }
            try shapeRequire(nonzero, "\(name) at 16 heads produced only zeros at \(rows)x\(keys)")
        }
    }
}

/// Builds the attention once per shape (the 35B's under its layout, restored after).
private func shapePair(
    batched: Bool, registerDecode: Bool = false, fusedPrefill: Bool = false
) throws -> (flash: PinnedAttention, small: PinnedAttention) {
    let ledger = try MemoryLedger()
    let flash = try PinnedAttention(
        ledger: ledger, architecture: .medium, batched: batched, registerDecode: registerDecode, fusedPrefill: fusedPrefill)
    ModelLayout.use(.affine4Group64, shape: .a3b35)
    defer { ModelLayout.use(.affine4Group64) }
    let small = try PinnedAttention(
        ledger: ledger, architecture: .medium, batched: batched, registerDecode: registerDecode, fusedPrefill: fusedPrefill)
    return (flash, small)
}

func attentionShapeDecode() throws {
    let pair = try shapePair(batched: false, registerDecode: true)
    // Vector, two-pass (P = 128), selected-bucket two-pass (P = 256), register fused, long fused (P = 512), stripes.
    try shapeCompare(
        "decode and stripe attention", flash: pair.flash, small: pair.small,
        cases: [(1, 700), (2, 3000), (2, 9000), (1, 9000), (1, 40000), (9, 300)])
}

func attentionShapeBatchedPrompt() throws {
    let pair = try shapePair(batched: true)
    // Original batched, the 8K reuse tiles, compact selected attention.
    try shapeCompare(
        "batched prompt attention", flash: pair.flash, small: pair.small, cases: [(9, 300), (256, 1024), (3, 16500)])
    for attention in [pair.flash, pair.small] {
        attention.qsaExactKernels = true
        try attention.prepareExactKernels()
    }
    try shapeCompare("exact stripe PV", flash: pair.flash, small: pair.small, cases: [(256, 1024)])
}

func attentionShapeCompactReuse() throws {
    let pair = try shapePair(batched: true, fusedPrefill: true)
    let cases: [(Int, Int)] = [(20, 3000), (3, 20000)]
    try shapeCompare("compact prefill reuse", flash: pair.flash, small: pair.small, cases: cases)
    for attention in [pair.flash, pair.small] { attention.compactPVGrouped = true }
    try shapeCompare("grouped compact PV", flash: pair.flash, small: pair.small, cases: cases)
    for attention in [pair.flash, pair.small] {
        attention.qsaExactKernels = true
        try attention.prepareExactKernels()
    }
    try shapeCompare("exact compact QK and PV", flash: pair.flash, small: pair.small, cases: cases)
    for attention in [pair.flash, pair.small] { attention.fusedSparsePrefill = true }
    try shapeCompare("fused sparse prefill", flash: pair.flash, small: pair.small, cases: cases)
}

func attentionShapeBounds() throws {
    let flash = QwenShape.flash
    let small = QwenShape.a3b35
    try shapeRequire(
        flash.headQuads == 6 && flash.kvQuads == 3 && flash.tileRows == 96 && flash.tileThreads == 384 && flash.compactHeads == 6,
        "Flash's attention geometry is no longer its literals")
    try shapeRequire(
        small.headQuads == 4 && small.kvQuads == 2 && small.tileRows == 64 && small.tileThreads == 256 && small.compactHeads == 8,
        "The 35B's attention geometry differs")
    try shapeRequire(flash.attentionProblem == nil && small.attentionProblem == nil, "A verified shape has no attention kernels")
    try shapeRequire(
        flash.servedContext == 262_144 && small.maximumContext == 1_048_576 && small.servedContext == 1_048_576,
        "The served context is not the checkpoint's own up to what the attention stores address")
    for (tokens, maximum) in [(262_145, PinnedAttention.narrowContext), (1_048_577, PinnedAttention.maximumContext)] {
        var refused = false
        do { try PinnedAttention.requireContext(tokens, maximum: maximum) } catch let error as EngineError {
            refused = error.code == "context_exceeded"
        }
        try shapeRequire(refused, "A context past the attention stores was not refused clearly")
        try PinnedAttention.requireContext(tokens - 1, maximum: maximum)
    }
    for rows in [3, 9, 256] {
        let a = try CompactPrefillReuse.layout(rows: rows, keys: 262_144, shape: small)
        let b = try FusedSparsePrefillAttention.layout(a, rows: rows, keys: 262_144, shape: small)
        try shapeRequire(
            a.bytes <= PinnedAttention.maximumScoreScratchBytes
                && a.compact.bytes
                    < (try CompactPrefillReuse.layout(
                        rows: rows, keys: 262_144, shape: flash)).compact.bytes
                && b.splits >= 1,
            "The 35B's compact layouts exceed the attention scratch")
        try shapeRequire(
            try PinnedAttention.unfusedBatchPlan(queries: rows, keys: 4096, shape: small).units == (rows + 1) / 2 * 4,
            "The 35B's batched units are not 2 queries x 4 heads")
    }
}
