import Foundation
import Metal
import OrigamiEngine

/// Model-free checks of the prompt-path kernel ports (execution keys `dense_splitk_registers`, ...): each new
/// kernel against the current one through the engine's own encoders on random inputs with edge shapes and
/// -0/huge/tiny/subnormal values, plus interleaved GPU times (A, B, A, B) in `CheckFixtures.measurements`.
/// The times are indicative only: other work may share the GPU.
package enum PromptKernelPortSelfChecks {
    private static func require(_ value: @autoclosure () throws -> Bool, _ message: String) throws {
        guard try value() else { throw EngineError("prompt kernel port: " + message) }
    }
    private static func buffer<T>(_ values: [T], _ device: MTLDevice) throws -> MTLBuffer {
        guard
            let result = values.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
            )
        else { throw EngineError("prompt kernel port fixture allocation failed") }
        return result
    }
    private static func bits(_ buffer: MTLBuffer, _ count: Int) -> [UInt32] {
        Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt32.self), count: count))
    }
    // splitmix64
    struct RNG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
        mutating func signed() -> Float { unit() * 2 - 1 }
    }
    /// Mostly N(0,1)-scale values with -0.0, +0.0, huge, tiny and subnormal ones sprinkled in.
    private static func values(_ count: Int, _ rng: inout RNG, scale: Float) -> [Float] {
        (0..<count).map { _ in
            switch rng.next() % 64 {
            case 0: return -0.0
            case 1: return 0.0
            case 2: return Float(sign: rng.next() & 1 == 0 ? .plus : .minus, exponent: 60, significand: 1 + rng.unit())
            case 3: return Float(sign: .minus, exponent: -70, significand: 1 + rng.unit())
            case 4: return Float(bitPattern: UInt32(rng.next() % 0x7f_ffff) | (rng.next() & 1 == 0 ? 0 : 0x8000_0000))
            default: return rng.signed() * scale
            }
        }
    }
    private static func gpuSeconds(_ queue: MTLCommandQueue, _ body: (MTLCommandBuffer) throws -> Void) throws -> Double {
        guard let command = queue.makeCommandBuffer() else { throw EngineError("prompt kernel port command unavailable") }
        try body(command)
        command.commit()
        command.waitUntilCompleted()
        try require(command.status == .completed, "fixture command failed: \(String(describing: command.error))")
        return command.gpuEndTime - command.gpuStartTime
    }

    /// `dense_splitk_registers`: every split-K plan of the four dense shapes (2560 -> 512/640/48, 10240 -> 4) at
    /// rows 2...256 including ragged tiles, FP32 and BF16 modes, output words equal to the two-dispatch kernel's;
    /// the register instance runs without a partials buffer, so a silent fallback to two dispatches would throw.
    /// One row of -0.0 inputs. Timing: rows 256 (the prompt tile), old and new interleaved, 7 pairs per shape.
    package static func denseSplitKRegisters() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device for the dense split-K check")
        }
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 1_000_000)
        let old = try PinnedDenseLinear(ledger: ledger)
        let new = try PinnedDenseLinear(ledger: ledger, splitKRegisters: true)
        var rng = RNG(state: 0x5EED_DE45)
        var timings: [[String: Any]] = []
        let s = ModelLayout.shape
        for (width, outputs) in [(s.hidden, s.experts), (s.hidden, 640), (s.hidden, s.gdnValueHeads), (s.wide, s.streams)] {
            let weights = try buffer(values(width * outputs, &rng, scale: 0.05), device)
            var partitionsSeen = Set<Int>()
            for rows in [2, 3, 8, 9, 24, 31, 32, 33, 64, 100, 128, 200, 253, 256] {
                let plan = try PinnedDenseLinear.plan(rows: rows, width: width, outputs: outputs)
                try require(plan.kind == .splitK, "\(rows)x\(width)x\(outputs) is not split-K")
                partitionsSeen.insert(plan.splitKPartitions)
                var x = values(rows * width, &rng, scale: 1)
                if rows > 2 { for i in 0..<width { x[width + i] = -0.0 } }
                let input = try buffer(x, device)
                let partials = try buffer([Float](repeating: 0, count: rows * outputs * plan.splitKPartitions), device)
                for bf16 in [false, true] {
                    let a = try buffer([UInt32](repeating: 0xA5A5_A5A5, count: rows * outputs), device)
                    let b = try buffer([UInt32](repeating: 0x5A5A_5A5A, count: rows * outputs), device)
                    _ = try gpuSeconds(queue) {
                        try old.encodeRows(
                            $0, input: input, weights: weights, output: a, partials: partials, rows: rows, width: width,
                            outputs: outputs, outputBF16: bf16)
                    }
                    _ = try gpuSeconds(queue) {
                        try new.encodeRows(
                            $0, input: input, weights: weights, output: b, partials: nil, rows: rows, width: width,
                            outputs: outputs, outputBF16: bf16)
                    }
                    try require(
                        bits(a, rows * outputs) == bits(b, rows * outputs),
                        "\(rows)x\(width)x\(outputs) bf16=\(bf16) (\(plan.splitKPartitions) partitions) differs from two dispatches")
                }
                if rows == 256 {
                    let a = try buffer([Float](repeating: 0, count: rows * outputs), device)
                    var oldTimes: [Double] = []
                    var newTimes: [Double] = []
                    for _ in 0..<7 {
                        oldTimes.append(
                            try gpuSeconds(queue) {
                                try old.encodeRows(
                                    $0, input: input, weights: weights, output: a, partials: partials, rows: rows, width: width,
                                    outputs: outputs, outputBF16: false)
                            })
                        newTimes.append(
                            try gpuSeconds(queue) {
                                try new.encodeRows(
                                    $0, input: input, weights: weights, output: a, partials: nil, rows: rows, width: width,
                                    outputs: outputs, outputBF16: false)
                            })
                    }
                    let median = { (t: [Double]) in t.sorted()[t.count / 2] * 1000 }
                    timings.append([
                        "shape": "\(rows)x\(width)x\(outputs)", "partitions": plan.splitKPartitions,
                        "two_dispatch_ms": median(oldTimes), "registers_ms": median(newTimes),
                    ])
                }
            }
            try require(width == s.wide || partitionsSeen.count >= 2, "\(width)x\(outputs) covered only one partition count")
        }
        CheckFixtures.measurements.append(["name": "dense_splitk_registers", "median_gpu_ms": timings])
        FileHandle.standardError.write(Data(("dense_splitk_registers " + "\(timings)" + "\n").utf8))
    }

    // MARK: GDN recurrence

    private static var gdnState: Int { ModelLayout.shape.gdnInner * 128 }
    /// A prompt of `tokens` GDN inputs shaped like the prepared ones: unit-norm q (scaled by 1/sqrt(128)) and k per key
    /// head, values of unit scale, decay in [0.75, 1), beta in [0, 1), a small initial state; `edges` adds -0.0, huge and
    /// tiny values and masked tokens.
    private struct GDNPrompt {
        var q: [Float], k: [Float], v: [Float], decay: [Float], beta: [Float], mask: [UInt32], initial: [Float]
        init(tokens: Int, edges: Bool, seed: UInt64) {
            var rng = RNG(state: seed)
            func unitHeads(_ scale: Float) -> [Float] {
                var x = (0..<(tokens * ModelLayout.shape.gdnKeyWidth)).map { _ in rng.signed() }
                for head in 0..<(tokens * ModelLayout.shape.gdnKeyHeads) {
                    let norm = sqrt((0..<128).reduce(Float(0)) { $0 + x[head * 128 + $1] * x[head * 128 + $1] })
                    for i in 0..<128 { x[head * 128 + i] = x[head * 128 + i] / norm * scale }
                }
                return x
            }
            q = unitHeads(1 / Float(128).squareRoot())
            k = unitHeads(1)
            v = (0..<(tokens * ModelLayout.shape.gdnInner)).map { _ in rng.signed() * 2 }
            decay = (0..<(tokens * ModelLayout.shape.gdnValueHeads)).map { _ in 0.75 + 0.25 * rng.unit() }
            beta = (0..<(tokens * ModelLayout.shape.gdnValueHeads)).map { _ in rng.unit() }
            mask = [UInt32](repeating: 1, count: tokens)
            initial = (0..<gdnState).map { _ in rng.signed() * 0.01 }
            if edges {
                for i in stride(from: 0, to: v.count, by: 97) { v[i] = -0.0 }
                for i in stride(from: 5, to: k.count, by: 211) { k[i] = -0.0 }
                for i in stride(from: 3, to: v.count, by: 1009) { v[i] = 3e4 }
                for i in stride(from: 7, to: v.count, by: 1013) { v[i] = 1e-30 }
                for i in stride(from: 1, to: initial.count, by: 101) { initial[i] = -0.0 }
                for t in stride(from: 2, to: tokens, by: 7) { mask[t] = 0 }
            }
        }
        func slice(_ start: Int, _ count: Int) -> [[Float]] {
            [
                Array(q[(start * ModelLayout.shape.gdnKeyWidth)..<((start + count) * ModelLayout.shape.gdnKeyWidth)]),
                Array(k[(start * ModelLayout.shape.gdnKeyWidth)..<((start + count) * ModelLayout.shape.gdnKeyWidth)]),
                Array(v[(start * ModelLayout.shape.gdnInner)..<((start + count) * ModelLayout.shape.gdnInner)]),
                Array(decay[(start * ModelLayout.shape.gdnValueHeads)..<((start + count) * ModelLayout.shape.gdnValueHeads)]),
                Array(beta[(start * ModelLayout.shape.gdnValueHeads)..<((start + count) * ModelLayout.shape.gdnValueHeads)]),
            ]
        }
    }
    /// Runs `tiles` over the prompt, each tile's final state handed to the next as its initial binding (at the
    /// state's offset inside the previous output). Returns the outputs of every token, the final state and GPU times.
    private static func gdnChain(
        _ kernels: ReferenceKernels, _ prompt: GDNPrompt, tiles: [Int], device: MTLDevice, queue: MTLCommandQueue
    ) throws -> (outputs: [UInt32], state: [UInt32], seconds: [Double]) {
        var initial = try buffer(prompt.initial, device)
        var initialOffset = 0
        var outputs: [UInt32] = []
        var seconds: [Double] = []
        var start = 0
        for tokens in tiles {
            let parts = try prompt.slice(start, tokens).map { try buffer($0, device) }
            let mask = try buffer(Array(prompt.mask[start..<(start + tokens)]), device)
            let output = try buffer([UInt32](repeating: 0x7FC0_DEAD, count: tokens * ModelLayout.shape.gdnInner + gdnState), device)
            seconds.append(
                try gpuSeconds(queue) {
                    try kernels.encodeGDNRecurrence(
                        $0, inputs: parts + [initial, mask], initialOffset: initialOffset, output: output, tokens: tokens,
                        contractUpdates: true, prompt: true)
                })
            outputs += bits(output, tokens * ModelLayout.shape.gdnInner)
            initial = output
            initialOffset = tokens * ModelLayout.shape.gdnInner * 4
            start += tokens
        }
        let state = Array(
            UnsafeBufferPointer(
                start: (initial.contents() + initialOffset).assumingMemoryBound(to: UInt32.self), count: gdnState))
        return (outputs, state, seconds)
    }
    /// Double-precision recurrence over the whole prompt: outputs (unrounded) and the final state.
    private static func gdnReference(_ p: GDNPrompt, tokens: Int) -> (outputs: [Double], state: [Double]) {
        var outputs = [Double](repeating: 0, count: tokens * ModelLayout.shape.gdnInner)
        var state = [Double](repeating: 0, count: gdnState)
        outputs.withUnsafeMutableBufferPointer { out in
            state.withUnsafeMutableBufferPointer { st in
                nonisolated(unsafe) let out = out
                nonisolated(unsafe) let st = st
                DispatchQueue.concurrentPerform(iterations: ModelLayout.shape.gdnInner) { row in
                    let hv = row / 128
                    let kv = hv / ModelLayout.shape.gdnValuesPerKey
                    var s = (0..<128).map { Double(p.initial[row * 128 + $0]) }
                    for t in 0..<tokens where p.mask[t] != 0 {
                        let d = Double(p.decay[t * ModelLayout.shape.gdnValueHeads + hv])
                        let b = Double(p.beta[t * ModelLayout.shape.gdnValueHeads + hv])
                        let base = t * ModelLayout.shape.gdnKeyWidth + kv * 128
                        var memory = 0.0
                        for j in 0..<128 {
                            s[j] *= d
                            memory += s[j] * Double(p.k[base + j])
                        }
                        let delta = (Double(p.v[t * ModelLayout.shape.gdnInner + row]) - memory) * b
                        var value = 0.0
                        for j in 0..<128 {
                            s[j] += Double(p.k[base + j]) * delta
                            value += s[j] * Double(p.q[base + j])
                        }
                        out[t * ModelLayout.shape.gdnInner + row] = value
                    }
                    for j in 0..<128 { st[row * 128 + j] = s[j] }
                }
            }
        }
        return (outputs, state)
    }
    /// Median GPU milliseconds of one 256-token tile, old and new interleaved, 7 pairs.
    private static func gdnInterleaved(
        _ old: ReferenceKernels, _ new: ReferenceKernels, device: MTLDevice, queue: MTLCommandQueue
    ) throws -> (Double, Double) {
        let tile = GDNPrompt(tokens: 256, edges: false, seed: 3)
        var oldTimes: [Double] = []
        var newTimes: [Double] = []
        for _ in 0..<7 {
            oldTimes += try gdnChain(old, tile, tiles: [256], device: device, queue: queue).seconds
            newTimes += try gdnChain(new, tile, tiles: [256], device: device, queue: queue).seconds
        }
        return (oldTimes.sorted()[3] * 1000, newTimes.sorted()[3] * 1000)
    }
    private static func gdnKernels(staged: Bool, scan: Bool) throws -> ReferenceKernels {
        try ReferenceKernels(gdnExactKernels: true, gdnStagedInputs: staged, gdnStagedScan: scan)
    }

    /// `gdn_staged_inputs`: over a 2,048-token prompt in eight chained 256-token tiles and an edge prompt (-0.0, huge and
    /// tiny values, masked tokens) in tiles of 1, 17, 16, 15 and 33 tokens, every output word and the handed and final
    /// state equal `gdn_exact_rows8`'s. Timing: one 256-token tile, interleaved, 7 pairs.
    package static func gdnStagedInputs() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device for the staged GDN check")
        }
        let old = try gdnKernels(staged: false, scan: false)
        let new = try gdnKernels(staged: true, scan: false)
        for (tiles, edges) in [([Int](repeating: 256, count: 8), false), ([1, 17, 16, 15, 33], true)] {
            let prompt = GDNPrompt(tokens: tiles.reduce(0, +), edges: edges, seed: edges ? 11 : 7)
            let a = try gdnChain(old, prompt, tiles: tiles, device: device, queue: queue)
            let b = try gdnChain(new, prompt, tiles: tiles, device: device, queue: queue)
            try require(a.outputs == b.outputs, "staged GDN outputs differ from gdn_exact_rows8 (tiles \(tiles))")
            try require(a.state == b.state, "staged GDN final state differs from gdn_exact_rows8 (tiles \(tiles))")
        }
        let times = try gdnInterleaved(old, new, device: device, queue: queue)
        let report: [String: Any] = ["name": "gdn_staged_inputs", "tile_tokens": 256, "rows8_ms": times.0, "staged_rows8_ms": times.1]
        CheckFixtures.measurements.append(report)
        FileHandle.standardError.write(Data(("gdn_staged_inputs \(report)\n").utf8))
    }

    /// The GDN recurrences at the shape's value heads (each reads key head value head / values per key head):
    /// `gdn_exact_rows8` and the staged rows8 kernel equal `gdn_reference` word for word over chained tiles and an edge
    /// prompt, and stay near a double-precision reference (outputs within BF16 rounding of the largest, 2^-7; the FP32
    /// state within 1e-4), which a wrong head mapping or stride would miss by far.
    package static func gdnRecurrenceKernelsAgree() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device for the GDN recurrence check")
        }
        let reference = try ReferenceKernels()
        let exact = try gdnKernels(staged: false, scan: false)
        let staged = try gdnKernels(staged: true, scan: false)
        for (tiles, edges) in [([96, 64], false), ([1, 17, 16, 15, 33], true)] {
            let tokens = tiles.reduce(0, +)
            let prompt = GDNPrompt(tokens: tokens, edges: edges, seed: edges ? 13 : 5)
            let a = try gdnChain(reference, prompt, tiles: tiles, device: device, queue: queue)
            let b = try gdnChain(exact, prompt, tiles: tiles, device: device, queue: queue)
            let c = try gdnChain(staged, prompt, tiles: tiles, device: device, queue: queue)
            try require(a.outputs == b.outputs && a.state == b.state, "gdn_exact_rows8 differs from gdn_reference (tiles \(tiles))")
            try require(a.outputs == c.outputs && a.state == c.state, "staged GDN differs from gdn_reference (tiles \(tiles))")
            guard !edges else { continue }
            let truth = gdnReference(prompt, tokens: tokens)
            let scale = truth.outputs.reduce(0) { max($0, abs($1)) }
            let output = zip(a.outputs, truth.outputs).reduce(0.0) { max($0, abs(Double(Float(bitPattern: $1.0)) - $1.1)) }
            let state = zip(a.state, truth.state).reduce(0.0) { max($0, abs(Double(Float(bitPattern: $1.0)) - $1.1)) }
            try require(
                output <= 8e-3 * scale && state <= 1e-4,
                "GDN recurrence is off the double reference: output \(output / scale), state \(state)")
        }
    }

    /// `gdn_staged_scan`: over a 2,048-token prompt in eight chained 256-token tiles, outputs and the final state against
    /// `gdn_exact_rows8` and a double-precision reference: the scan's error against the reference must stay within twice
    /// the current kernel's plus 2e-6 (outputs relative to the largest |output|, state absolute). Two runs are equal;
    /// one 256-token tile equals the same tokens as 100 + 156 chained tiles word for word (outputs and state), so the
    /// state handed to the next tile is the one the outputs imply; an edge prompt (-0.0, huge, tiny, masked tokens) in
    /// tiles of 1, 17, 16, 15 and 33 stays finite where the current kernel is and writes 0 for masked tokens.
    package static func gdnStagedScan() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device for the staged GDN scan check")
        }
        let old = try gdnKernels(staged: false, scan: false)
        let scan = try gdnKernels(staged: false, scan: true)
        let tiles = [Int](repeating: 256, count: 8)
        let tokens = tiles.reduce(0, +)
        let prompt = GDNPrompt(tokens: tokens, edges: false, seed: 7)
        let a = try gdnChain(old, prompt, tiles: tiles, device: device, queue: queue)
        let b = try gdnChain(scan, prompt, tiles: tiles, device: device, queue: queue)
        let again = try gdnChain(scan, prompt, tiles: tiles, device: device, queue: queue)
        try require(b.outputs == again.outputs && b.state == again.state, "the staged scan is not deterministic")
        let reference = gdnReference(prompt, tokens: tokens)
        let scale = reference.outputs.reduce(0) { max($0, abs($1)) }
        func errors(_ words: [UInt32], _ truth: [Double]) -> (max: Double, mean: Double) {
            var largest = 0.0
            var total = 0.0
            for (word, value) in zip(words, truth) {
                let e = abs(Double(Float(bitPattern: word)) - value)
                largest = max(largest, e)
                total += e
            }
            return (largest, total / Double(max(1, words.count)))
        }
        // Per 256-token tile: the outputs' error against the reference, so the growth over the prompt shows.
        var growth: [[String: Double]] = []
        for t in 0..<tiles.count {
            let range = (t * 256 * ModelLayout.shape.gdnInner)..<((t + 1) * 256 * ModelLayout.shape.gdnInner)
            let o = errors(Array(a.outputs[range]), Array(reference.outputs[range]))
            let s = errors(Array(b.outputs[range]), Array(reference.outputs[range]))
            growth.append([
                "rows8_max": o.max / scale, "scan_max": s.max / scale, "rows8_mean": o.mean / scale, "scan_mean": s.mean / scale,
            ])
        }
        let oldOut = errors(a.outputs, reference.outputs)
        let newOut = errors(b.outputs, reference.outputs)
        let oldState = errors(a.state, reference.state)
        let newState = errors(b.state, reference.state)
        var between = 0.0
        for (x, y) in zip(a.outputs, b.outputs) {
            between = max(between, abs(Double(Float(bitPattern: x)) - Double(Float(bitPattern: y))))
        }
        var stateBetween = 0.0
        for (x, y) in zip(a.state, b.state) {
            stateBetween = max(stateBetween, abs(Double(Float(bitPattern: x)) - Double(Float(bitPattern: y))))
        }
        // One tile against the same tokens split in two.
        let whole = try gdnChain(scan, prompt, tiles: [256], device: device, queue: queue)
        let split = try gdnChain(scan, prompt, tiles: [100, 156], device: device, queue: queue)
        try require(whole.outputs == split.outputs && whole.state == split.state, "the scan's handed state is not the one it carries")
        let times = try gdnInterleaved(old, scan, device: device, queue: queue)
        let edgeTiles = [1, 17, 16, 15, 33]
        let edge = GDNPrompt(tokens: edgeTiles.reduce(0, +), edges: true, seed: 11)
        let edgeOld = try gdnChain(old, edge, tiles: edgeTiles, device: device, queue: queue)
        let edgeScan = try gdnChain(scan, edge, tiles: edgeTiles, device: device, queue: queue)
        for (index, (x, y)) in zip(edgeOld.outputs, edgeScan.outputs).enumerated() {
            let token = index / ModelLayout.shape.gdnInner
            try require(edge.mask[token] != 0 || y == 0, "the scan wrote a masked token")
            try require(Float(bitPattern: x).isFinite == Float(bitPattern: y).isFinite, "the scan's edge outputs lost finiteness")
        }
        let report: [String: Any] = [
            "name": "gdn_staged_scan", "tokens": tokens, "tile_tokens": 256, "output_scale": scale,
            "outputs_max_rel_rows8_vs_fp64": oldOut.max / scale, "outputs_max_rel_scan_vs_fp64": newOut.max / scale,
            "outputs_mean_rel_rows8_vs_fp64": oldOut.mean / scale, "outputs_mean_rel_scan_vs_fp64": newOut.mean / scale,
            "outputs_max_abs_scan_vs_rows8": between, "state_max_abs_rows8_vs_fp64": oldState.max,
            "state_max_abs_scan_vs_fp64": newState.max, "state_max_abs_scan_vs_rows8": stateBetween, "per_tile": growth,
            "rows8_ms": times.0, "scan_ms": times.1,
        ]
        CheckFixtures.measurements.append(report)
        FileHandle.standardError.write(Data(("gdn_staged_scan \(report)\n").utf8))
        try require(newOut.max <= 2 * oldOut.max + 2e-6 * scale, "the scan's output error exceeds its bound")
        try require(newState.max <= 2 * oldState.max + 2e-6, "the scan's state error exceeds its bound")
    }
}
