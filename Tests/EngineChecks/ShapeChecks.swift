import Foundation
import Metal
import OrigamiEngine

/// Runs a check with this process in Qwen4-35B-A3B's shape (`QwenShape.a3b35`: kernels compiled with its `SHAPE_*`
/// defines, its widths and top-8 routing), then restores Flash's.
func withA3B35(_ body: () throws -> Void) throws {
    ModelLayout.use(.affine4Group64, shape: .a3b35)
    defer { ModelLayout.use(.affine4Group64) }
    try body()
}

/// The routed experts' weighted sum (`pinned_expert_reduce10`) equals MLX's col_reduce_small order computed on the
/// host for the shape's experts per token: eight lanes, lane r adding p(r + 8) to p(r) + 0 where a token has more than
/// eight (Flash's ten), then the eight lane totals in sequence, BF16-rounded. Zero weights skip their expert (an
/// infinite or NaN contribution included); products cancel, so the order shows.
func expertReduceMatchesHostOrder() throws {
    let ledger = try MemoryLedger()
    let reductions = try PinnedReductions(ledger: ledger)
    let (k, hidden) = (ModelLayout.shape.expertsPerToken, ModelLayout.shape.hidden)
    var state: UInt64 = 0x5EED_0008
    func next() -> UInt64 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return state >> 33
    }
    let tokens = 3
    var experts = (0..<(tokens * k * hidden)).map { _ in Float(Int(next() % 20001) - 10000) / 7 }
    var weights = (0..<(tokens * k)).map { _ in Float(next() % 1000) / 997 }
    for token in 0..<tokens {
        weights[token * k + 2] = 0  // a skipped expert, whatever it holds
        for column in stride(from: 0, to: hidden, by: 5) { experts[(token * k + 2) * hidden + column] = .infinity }
        for column in stride(from: 1, to: hidden, by: 3) {  // rank 5 (nearly) cancels rank 0
            experts[(token * k + 5) * hidden + column] =
                -experts[(token * k) * hidden + column] * weights[token * k] / weights[token * k + 5]
        }
        experts[(token * k + 1) * hidden] = -0.0
    }
    let gpu = try reductions.weightedExpertReduce10(experts: experts, weights: weights)
    for token in 0..<tokens {
        for column in 0..<hidden {
            func product(_ rank: Int) -> Float {
                let w = weights[token * k + rank]
                return w == 0 ? 0 : experts[(token * k + rank) * hidden + column] * w
            }
            var parts = (0..<8).map { product($0) + 0 }
            for rank in 8..<k { parts[rank - 8] = product(rank) + parts[rank - 8] }
            var total = parts[0]
            for rank in 1..<8 { total = parts[rank] + total }
            let expected = BF16.decode(BF16.encode(total))
            guard gpu[token * hidden + column].bitPattern == expected.bitPattern else {
                throw EngineError(
                    "Expert reduce (top-\(k)) differs at token \(token) column \(column): \(gpu[token * hidden + column]) vs \(expected)")
            }
        }
    }
}

/// The gathered decode experts (the argument-buffer QMV, the tile8 kernels, the resident-first and deferred groups and
/// the reduction) equal the fused per-expert path bit for bit at the shape's widths and experts per token, on records
/// laid out as the cache holds them (no expert cache involved).
func gatheredExpertMatchesFusedAtShape() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let ledger = try MemoryLedger(ceiling: 160_000_000, transientMargin: 1_000_000)
    let (k, hidden, recordBytes) = (ModelLayout.shape.expertsPerToken, ModelLayout.shape.hidden, ModelLayout.expertRecordBytes)
    var seed: UInt64 = 0xA3B3_5000
    func next() -> UInt32 {
        seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt32(truncatingIfNeeded: seed >> 32)
    }
    func bf(_ exponent: UInt32) -> UInt16 {
        let b = next()
        return UInt16(truncatingIfNeeded: ((b & 0x807f_0000) | ((exponent + ((b >> 21) % 9)) << 23)) >> 16)
    }
    try autoreleasepool {
        let kernels = try ReferenceKernels(pinnedUnary: true, ledger: ledger)
        let reducer = try PinnedReductions(ledger: ledger)
        let fused = try FusedExpertExecution(arithmetic: kernels.arithmetic, ledger: ledger, scratchReuse: true)
        let helper = try GatheredExpertDecode(ledger: ledger, fused: fused, reductions: reducer)
        // Records at a nonzero offset, back to back, as a cache slab holds them.
        let base = 4096
        guard let slab = device.makeBuffer(length: base + k * recordBytes, options: .storageModeShared) else {
            throw EngineError("Gathered shape fixture allocation failed")
        }
        for record in 0..<k {
            let start = slab.contents().advanced(by: base + record * recordBytes)
            for kind in ExpertProjection.allCases {
                let words = start.advanced(by: kind.weightOffset).assumingMemoryBound(to: UInt32.self)
                let scales = start.advanced(by: kind.scaleOffset).assumingMemoryBound(to: UInt16.self)
                let biases = start.advanced(by: kind.biasOffset).assumingMemoryBound(to: UInt16.self)
                for i in 0..<(kind.width * kind.outputs / 8) { words[i] = next() }
                for i in 0..<(kind.width * kind.outputs / ModelLayout.experts.group) { scales[i] = bf(116) }
                for i in 0..<(kind.width * kind.outputs / ModelLayout.experts.group) { biases[i] = bf(115) }
            }
        }
        let records = (0..<k).map { GatheredExpertDecode.Record(buffer: slab, offset: base + $0 * recordBytes) }
        let ranks = (0..<k).map { ($0 * 3 + 1) % k }  // a permutation for both 10 and 8
        let x = (0..<hidden).map { _ in BF16.decode(bf(120)) }
        var original: [String: [[Float]]] = [:]
        for label in ["gate", "up", "product", "down"] { original[label] = .init(repeating: [], count: k) }
        for (index, record) in records.enumerated() {
            original["down"]![ranks[index]] = try fused.evaluate(
                x, weights: slab, recordOffset: record.offset, capture: { label, values in original[label]![ranks[index]] = values })
        }
        for (label, kind) in zip(["gate", "up", "down"], ExpertProjection.allCases) {
            let input = kind == .down ? original["product"]!.flatMap { $0 } : x
            let actual = try helper.diagnosticProjection(input, records: records, canonicalRanks: ranks, kind: kind)
            guard actual.map(\.bitPattern) == original[label]!.flatMap({ $0 }).map(\.bitPattern) else {
                throw EngineError("Gathered QMV \(label) differs from the fused experts (top-\(k))")
            }
        }
        let scores = (0..<k).map { Float($0 + 1) / Float(k * (k + 1) / 2) }
        let expected = try reducer.weightedExpertReduce10(experts: original["down"]!.flatMap { $0 }, weights: scores)
        let actual = try helper.evaluate(
            x, records: records, canonicalRanks: ranks, weights: scores,
            capture: { label, values in
                guard values.map(\.bitPattern) == original[label]!.flatMap({ $0 }).map(\.bitPattern) else {
                    throw EngineError("Gathered composed \(label) differs from the fused experts (top-\(k))")
                }
            })
        guard actual.map(\.bitPattern) == expected.map(\.bitPattern) else { throw EngineError("Gathered reduction differs (top-\(k))") }
        for first in [[], [k - 1], Array(stride(from: 0, to: k, by: 2)), Array(0..<k)] {
            let split = try helper.diagnosticReadySplit(
                x, records: records, canonicalRanks: ranks, weights: scores, firstIndices: first, independentBindings: true)
            guard split.map(\.bitPattern) == expected.map(\.bitPattern) else {
                throw EngineError("Tile8 split \(first) differs from the fused experts (top-\(k))")
            }
        }
        try helper.deferredGroupParity(
            records: Array(records.prefix(k - 1)), canonicalRanks: Array(ranks.prefix(k - 1)), input: x)
        try helper.trim()
    }
    guard ledger.snapshot().reserved == 0 else { throw EngineError("Gathered shape fixture leaked owners") }
}

/// The plain dense projections at the shape's widths (the router, the shared-expert gate, GDN a/b, the indexer row and
/// HC injection) through every plan they take (scalar dot, GEMV either way, split-K) stay within FP32 accumulation
/// error of a double-precision host sum, and BF16 mode within one BF16 rounding of it: a wrong stride or partition would
/// miss by far. (Their rounding order is checked against MLX's at Flash's sizes by the scalar-dot gold values and the
/// split-K checks.)
func pinnedDenseMatchesHostAtShape() throws {
    let ledger = try MemoryLedger(ceiling: 400_000_000, transientMargin: 1_000_000)
    let dense = try PinnedDenseLinear(ledger: ledger)
    let s = ModelLayout.shape
    var state: UInt64 = 0xDE45_0001
    func value() -> Float {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Float(Int(state >> 40) % 2001 - 1000) / 997
    }
    let index = (s.indexerHeads + s.indexerKVHeads) * s.indexerHeadDim
    for (width, outputs) in [(s.hidden, 1), (s.hidden, s.gdnValueHeads), (s.hidden, s.experts), (s.hidden, index), (s.wide, s.streams)] {
        let weights = (0..<(width * outputs)).map { _ in value() }
        for rows in [1, 2, 7, 64, 256] {
            let input = (0..<(rows * width)).map { _ in value() }
            for bf16 in [false, true] {
                let typed = { (x: Float) in bf16 ? BF16.decode(BF16.encode(x)) : x }
                let output = try dense.linear(input, weights: weights, width: width, outputs: outputs, outputBF16: bf16)
                for row in Set([0, rows / 2, rows - 1]) {  // the host sums are slow in a debug build
                    for column in 0..<outputs {
                        var sum = 0.0
                        var magnitude = 0.0
                        for k in 0..<width {
                            let product = Double(typed(input[row * width + k])) * Double(typed(weights[column * width + k]))
                            sum += product
                            magnitude += abs(product)
                        }
                        let actual = Double(output[row * outputs + column])
                        guard abs(actual - sum) <= 1e-5 * magnitude + (bf16 ? abs(sum) / 128 : 0) else {
                            throw EngineError(
                                "Dense \(rows)x\(width)x\(outputs) bf16=\(bf16) row \(row) output \(column): \(actual) vs \(sum)")
                        }
                    }
                }
            }
        }
    }
}
