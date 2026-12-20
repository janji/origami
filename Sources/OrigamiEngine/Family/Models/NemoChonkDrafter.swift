import Foundation
import Metal

/// TensorFold's DFlash2 drafter for NemoChonk Nano (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`: five BF16 Qwen3-style
/// layers that draft a block of 16 positions in one non-causal pass), run as NVIDIA NeMo Automodel's
/// `Qwen3DFlash2DraftModel` runs it (draft_qwen3.py and draft_qwen3_dflash2.py, Apache-2.0): the target's post-block
/// taps of every read position, concatenated, through `fc` and `hidden_norm` give the context each layer's keys and
/// values are extended with; the block `[anchor, mask × 15]` (the target's embeddings) runs the layers (RMSNorm, a
/// grouped dynamic causal conv, attention over context and block with a 4,096 window on the first four layers, the conv
/// again, the residual; the same around the SwiGLU MLP), the final norm and the target's head; the candidate selector
/// walks each position's top 32 greedily from the anchor. Its drafts only propose: `FamilySpeculation` verifies them
/// against the target's own rows, so a wrong drafter costs speed, never a token. All in f32 on BF16 weights.
/// shortcut: the context keeps the last `contextLimit` read positions (4,096, the sliding layers' window; the
/// full-attention layer reads no further back): a longer one could raise acceptance on long conversations.
package final class NemoChonkDrafter: FamilyDrafts {
    struct Layer {
        let q, k, v, o, gate, up, down, attentionConv, mlpConv: FamilyWeights.Matrix
        let inputNorm, postNorm, qNorm, kNorm, attentionBase, mlpBase: MTLBuffer
        let window: Int?, rope: Bool
    }
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let kernels: FamilyKernels
    private let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]
    let matrices: GGMLMatrixKernels
    let layers: [Layer]
    let fc: FamilyWeights.Matrix, selectorGate: FamilyWeights.Matrix
    let hiddenNorm, norm: MTLBuffer
    /// The selector's codebooks, BF16 [vocab][rank] on the host.
    let predecessor, successor: Data
    let hidden, heads, kvHeads, headDim, intermediate, block, mask, convTaps, groupSize, rank, candidates: Int
    let eps: Float, theta: Float
    package let tapLayers: [Int]
    let contextLimit: Int
    /// The target's embedding (token ids to rows of `hidden`) and head; set by the caller before drafting.
    var embed: (([Int]) throws -> [Float])?
    var head: FamilyWeights.Matrix?
    // Context: each layer's keys (normed and rotated) and values of read positions contextStart ..< contextStart + count.
    private var keys: [MTLBuffer] = [], values: [MTLBuffer] = []
    private var contextStart = 0, contextCount = 0
    private var scratch: [String: MTLBuffer] = [:]
    package private(set) var draftSeconds = 0.0
    /// Memory the drafter holds: its weights, codebooks and context.
    package var bytes: UInt64 {
        UInt64(
            (layers.flatMap { [$0.q, $0.k, $0.v, $0.o, $0.gate, $0.up, $0.down, $0.attentionConv, $0.mlpConv] } + [fc, selectorGate])
                .reduce(0) { $0 + $1.buffer.length } + predecessor.count + successor.count + (keys + values).reduce(0) { $0 + $1.length })
    }

    package var tapRows: Int { contextLimit }

    /// Loads `folder` (config.json and model.safetensors).
    package init(folder: URL, device: MTLDevice, matrices: GGMLMatrixKernels, contextLimit: Int = 4096) throws {
        self.device = device
        self.matrices = matrices
        self.contextLimit = contextLimit
        guard let queue = device.makeCommandQueue() else { throw EngineError("No Metal command queue") }
        self.queue = queue
        kernels = try FamilyKernels(device: device)
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        library = try device.makeLibrary(source: Self.source, options: options)
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("config.json")))
        guard let config = json as? [String: Any], let dflash = config["dflash_config"] as? [String: Any],
            (config["architectures"] as? [String])?.first == "DFlash2DraftModel"
        else { throw EngineError("Not a DFlash2 drafter: \(folder.path)", code: "model_incompatible") }
        func int(_ d: [String: Any], _ key: String) throws -> Int {
            guard let v = (d[key] as? NSNumber)?.intValue else { throw EngineError("The drafter's config has no \(key)") }
            return v
        }
        hidden = try int(config, "hidden_size")
        heads = try int(config, "num_attention_heads")
        kvHeads = try int(config, "num_key_value_heads")
        headDim = try int(config, "head_dim")
        intermediate = try int(config, "intermediate_size")
        block = try int(dflash, "block_size")
        mask = try int(dflash, "mask_token_id")
        convTaps = try int(dflash, "conv_kernel_size")
        groupSize = try int(dflash, "conv_group_size")
        rank = try int(dflash, "selector_rank")
        candidates = try int(dflash, "selector_top_k")
        tapLayers = (dflash["target_layer_ids"] as? [NSNumber])?.map(\.intValue) ?? []
        eps = Float((config["rms_norm_eps"] as? NSNumber)?.doubleValue ?? 1e-6)
        theta = Float((config["rope_theta"] as? NSNumber)?.doubleValue ?? 10_000)
        let count = try int(config, "num_hidden_layers")
        let types = config["layer_types"] as? [String] ?? []
        let window = (config["sliding_window"] as? NSNumber)?.intValue
        let noRope = Set((config["no_rope_layers"] as? [NSNumber])?.map(\.intValue) ?? [])
        guard !tapLayers.isEmpty, heads % kvHeads == 0, headDim % 2 == 0, hidden % groupSize == 0, block >= 2, candidates <= 64 else {
            throw EngineError("This DFlash2 drafter's shape has no kernels here", code: "model_incompatible")
        }
        // model.safetensors: an 8-byte header length, the JSON header, then the tensors.
        let file = try FileHandle(forReadingFrom: folder.appendingPathComponent("model.safetensors"))
        defer { try? file.close() }
        let headerLength = try file.read(upToCount: 8).map { $0.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) } } ?? 0
        guard headerLength > 0, headerLength < 1 << 26, let header = try file.read(upToCount: Int(headerLength)),
            let tensors = try JSONSerialization.jsonObject(with: header) as? [String: Any]
        else { throw EngineError("The drafter's safetensors header is unreadable") }
        let base = 8 + UInt64(headerLength)
        func bytes(_ name: String, _ shape: [Int]) throws -> Data {
            guard let t = tensors[name] as? [String: Any], t["dtype"] as? String == "BF16",
                (t["shape"] as? [NSNumber])?.map(\.intValue) == shape, let range = t["data_offsets"] as? [NSNumber], range.count == 2
            else { throw EngineError("The drafter has no BF16 \(name) of \(shape)", code: "model_incompatible") }
            let (start, end) = (range[0].uint64Value, range[1].uint64Value)
            guard end - start == UInt64(shape.reduce(2, *)) else { throw EngineError("The drafter's \(name) has the wrong size") }
            try file.seek(toOffset: base + start)
            guard let data = try file.read(upToCount: Int(end - start)), data.count == Int(end - start) else {
                throw EngineError("The drafter's \(name) is cut short")
            }
            return data
        }
        func buffer(_ data: Data) throws -> MTLBuffer {
            guard let b = data.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) })
            else { throw EngineError("Out of memory for the drafter", code: "insufficient_memory") }
            return b
        }
        func matrix(_ name: String, _ outputs: Int, _ width: Int) throws -> FamilyWeights.Matrix {
            FamilyWeights.Matrix(
                buffer: try buffer(bytes(name, [outputs, width])), offset: 0, type: 30, width: width, outputs: outputs, name: name)
        }
        func floats(_ name: String, _ shape: [Int]) throws -> MTLBuffer {
            let data = try bytes(name, shape)
            let values = data.withUnsafeBytes { raw in
                raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
            }
            return try buffer(values.withUnsafeBytes { Data($0) })
        }
        let groups = hidden / groupSize
        let (hidden, heads, kvHeads, headDim, intermediate, convTaps) = (hidden, heads, kvHeads, headDim, intermediate, convTaps)
        layers = try (0..<count).map { l in
            let p = "layers.\(l)."
            return Layer(
                q: try matrix(p + "self_attn.q_proj.weight", heads * headDim, hidden),
                k: try matrix(p + "self_attn.k_proj.weight", kvHeads * headDim, hidden),
                v: try matrix(p + "self_attn.v_proj.weight", kvHeads * headDim, hidden),
                o: try matrix(p + "self_attn.o_proj.weight", hidden, heads * headDim),
                gate: try matrix(p + "mlp.gate_proj.weight", intermediate, hidden),
                up: try matrix(p + "mlp.up_proj.weight", intermediate, hidden),
                down: try matrix(p + "mlp.down_proj.weight", hidden, intermediate),
                attentionConv: try matrix(p + "attention_conv.kernel_projection.weight", 2 * convTaps * groups, hidden),
                mlpConv: try matrix(p + "mlp_conv.kernel_projection.weight", 2 * convTaps * groups, hidden),
                inputNorm: try floats(p + "input_layernorm.weight", [hidden]),
                postNorm: try floats(p + "post_attention_layernorm.weight", [hidden]),
                qNorm: try floats(p + "self_attn.q_norm.weight", [headDim]), kNorm: try floats(p + "self_attn.k_norm.weight", [headDim]),
                attentionBase: try floats(p + "attention_conv.base_kernel", [2, convTaps, hidden]),
                mlpBase: try floats(p + "mlp_conv.base_kernel", [2, convTaps, hidden]),
                window: types.indices.contains(l) && types[l] == "sliding_attention" ? window : nil, rope: !noRope.contains(l))
        }
        fc = try matrix("fc.weight", hidden, tapLayers.count * hidden)
        hiddenNorm = try floats("hidden_norm.weight", [hidden])
        norm = try floats("norm.weight", [hidden])
        let vocab = try int(config, "vocab_size")
        selectorGate = try matrix("candidate_selector.hidden_projection.weight", rank, hidden)
        predecessor = try bytes("candidate_selector.predecessor_codebook", [vocab, rank])
        successor = try bytes("candidate_selector.successor_codebook", [vocab, rank])
        for _ in layers {
            keys.append(try zeros(2 * contextLimit * kvHeads * headDim))
            values.append(try zeros(2 * contextLimit * kvHeads * headDim))
        }
    }

    private func zeros(_ count: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(16, count * 4), options: .storageModeShared) else {
            throw EngineError("Out of memory for the drafter", code: "insufficient_memory")
        }
        return b
    }
    private func work(_ name: String, _ count: Int) throws -> MTLBuffer {
        if let b = scratch[name], b.length >= count * 4 { return b }
        let b = try zeros(count)
        scratch[name] = b
        return b
    }
    private func run(_ body: (MTLComputeCommandEncoder) throws -> Void) throws {
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
            throw EngineError("No Metal command buffer for the drafter")
        }
        do { try body(encoder) } catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw EngineError.gpu("The GPU failed a drafter step", error) }
    }
    typealias Ref = FamilyKernels.Ref
    private func mm(_ e: MTLComputeCommandEncoder, _ m: FamilyWeights.Matrix, _ input: Ref, _ output: Ref, rows: Int) throws {
        try matrices.encode(
            e, type: m.type, weights: m.buffer, weightOffset: m.offset, width: m.width, outputs: m.outputs, input: input.buffer,
            inputOffset: input.offset, rows: rows, output: output.buffer, outputOffset: output.offset)
    }
    private func rms(_ e: MTLComputeCommandEncoder, _ x: Ref, _ w: MTLBuffer, _ y: Ref, n: Int, rows: Int) throws {
        try kernels.dispatch(
            e, "rms_norm", [x, Ref(w), y], ints: [Int32(n), 1], floats: [eps], grid: MTLSize(width: rows, height: 1, depth: 1),
            group: MTLSize(width: min(1024, max(32, (n + 31) / 32 * 32)), height: 1, depth: 1))
    }
    private func dispatch(_ e: MTLComputeCommandEncoder, _ name: String, _ refs: [Ref], ints: [Int32], floats: [Float] = [], grid: MTLSize)
        throws
    {
        let state: MTLComputePipelineState
        if let cached = pipelines[name] {
            state = cached
        } else {
            guard let function = library.makeFunction(name: name) else { throw EngineError("Missing drafter kernel \(name)") }
            state = try device.makeComputePipelineState(function: function)
            pipelines[name] = state
        }
        e.setComputePipelineState(state)
        for (i, ref) in refs.enumerated() { e.setBuffer(ref.buffer, offset: ref.offset, index: i) }
        var words = ints.map { UInt32(bitPattern: $0) } + floats.map(\.bitPattern)
        e.setBytes(&words, length: words.count * 4, index: refs.count)
        e.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: min(64, grid.width), height: 1, depth: 1))
    }
    private func rope(_ e: MTLComputeCommandEncoder, _ x: Ref, heads h: Int, rows: Int, first: Int) throws {
        try dispatch(
            e, "dflash_rope", [x], ints: [Int32(h), Int32(rows), Int32(first), Int32(headDim)], floats: [theta],
            grid: MTLSize(width: headDim / 2, height: h, depth: rows))
    }

    /// The conversation's read positions `position ..< position + rows` with their taps ([row][tap][hidden], the
    /// target's `taps`): their keys and values join every layer's context. A position before the context's end drops
    /// what follows it (a rolled-back or new conversation); a gap starts the context afresh.
    package func read(position: Int, rows: Int, taps: [Float]) throws {
        let width = tapLayers.count * hidden
        guard rows > 0, taps.count == rows * width else { return }
        if position < contextStart || position > contextStart + contextCount {
            (contextStart, contextCount) = (position, 0)
        } else {
            contextCount = position - contextStart
        }
        var rows = rows
        var taps = taps
        if rows > contextLimit {
            taps = Array(taps.dropFirst((rows - contextLimit) * width))
            (contextStart, contextCount) = (position + rows - contextLimit, 0)
            rows = contextLimit
        }
        let kv = kvHeads * headDim
        if contextCount + rows > 2 * contextLimit {
            // Keep the last `contextLimit - rows` positions at the front.
            let keep = max(0, contextLimit - rows)
            for b in keys + values {
                memmove(b.contents(), b.contents() + (contextCount - keep) * kv * 4, keep * kv * 4)
            }
            contextStart += contextCount - keep
            contextCount = keep
        }
        let input = try work("context-taps", rows * width)
        taps.withUnsafeBytes { input.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let context = try work("context", rows * hidden)
        let at = contextCount
        let first = contextStart + at
        try run { e in
            try mm(e, fc, Ref(input), Ref(context), rows: rows)
            try rms(e, Ref(context), hiddenNorm, Ref(context), n: hidden, rows: rows)
            for (l, layer) in layers.enumerated() {
                let k = Ref(keys[l], at * kv * 4)
                try mm(e, layer.k, Ref(context), k, rows: rows)
                try mm(e, layer.v, Ref(context), Ref(values[l], at * kv * 4), rows: rows)
                try rms(e, k, layer.kNorm, k, n: headDim, rows: rows * kvHeads)
                if layer.rope { try rope(e, k, heads: kvHeads, rows: rows, first: first) }
            }
        }
        contextCount += rows
    }

    /// The final-normed hidden rows of a block whose embedded rows are `noise` (block × hidden) at positions `position
    /// ...`, after the context (each context position before `position`).
    package func hiddenRows(noise: [Float], position: Int) throws -> [Float] {
        let n = block
        let h = hidden
        let kv = kvHeads * headDim
        let groups = h / groupSize
        guard noise.count == n * h else { throw EngineError("A drafter block is \(n) rows") }
        let x = try work("x", n * h)
        noise.withUnsafeBytes { x.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let normed = try work("normed", n * h)
        let conv = try work("conv", n * h)
        let dyn = try work("dyn", n * 2 * convTaps * groups)
        let q = try work("q", n * heads * headDim)
        let k = try work("k", n * kv)
        let v = try work("v", n * kv)
        let o = try work("o", n * heads * headDim)
        let out = try work("out", n * h)
        let gate = try work("gate", n * intermediate)
        let up = try work("up", n * intermediate)
        let context = contextStart + contextCount == position ? contextCount : 0
        let keysAll = context + n
        let scores = try work("scores", n * heads * keysAll)
        let result = try work("result", n * h)
        try run { e in
            func convolve(_ input: MTLBuffer, _ base: MTLBuffer, which: Int, into target: MTLBuffer) throws {
                try dispatch(
                    e, "dflash_conv", [Ref(input), Ref(dyn), Ref(base), Ref(target)],
                    ints: [Int32(h), Int32(n), Int32(which), Int32(convTaps), Int32(groupSize), Int32(2 * convTaps * groups)],
                    grid: MTLSize(width: h, height: n, depth: 1))
            }
            func add(_ y: MTLBuffer) throws {
                try kernels.dispatch(
                    e, "nc_add", [Ref(y), Ref(x)], ints: [Int32(n * h)],
                    grid: MTLSize(width: (n * h + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
            }
            for (l, layer) in layers.enumerated() {
                try rms(e, Ref(x), layer.inputNorm, Ref(normed), n: h, rows: n)
                try mm(e, layer.attentionConv, Ref(normed), Ref(dyn), rows: n)
                try convolve(normed, layer.attentionBase, which: 0, into: conv)
                try mm(e, layer.q, Ref(conv), Ref(q), rows: n)
                try mm(e, layer.k, Ref(conv), Ref(k), rows: n)
                try mm(e, layer.v, Ref(conv), Ref(v), rows: n)
                try rms(e, Ref(q), layer.qNorm, Ref(q), n: headDim, rows: n * heads)
                try rms(e, Ref(k), layer.kNorm, Ref(k), n: headDim, rows: n * kvHeads)
                if layer.rope {
                    try rope(e, Ref(q), heads: heads, rows: n, first: position)
                    try rope(e, Ref(k), heads: kvHeads, rows: n, first: position)
                }
                let common: [Int32] = [
                    Int32(heads), Int32(kvHeads), Int32(headDim), Int32(n), Int32(context), Int32(position - context), Int32(position),
                    Int32(layer.window ?? Int(Int32.max)),
                ]
                try dispatch(
                    e, "dflash_scores", [Ref(q), Ref(keys[l]), Ref(k), Ref(scores)], ints: common,
                    floats: [1 / Float(headDim).squareRoot()], grid: MTLSize(width: keysAll, height: n * heads, depth: 1))
                try kernels.dispatch(
                    e, "softmax_rows", [Ref(scores), Ref(scores)], ints: [Int32(keysAll), 0, 1],
                    grid: MTLSize(width: n * heads, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
                try dispatch(
                    e, "dflash_values", [Ref(scores), Ref(values[l]), Ref(v), Ref(o)], ints: common, floats: [0],
                    grid: MTLSize(width: headDim, height: n * heads, depth: 1))
                try mm(e, layer.o, Ref(o), Ref(out), rows: n)
                try convolve(out, layer.attentionBase, which: 1, into: conv)
                try add(conv)
                try rms(e, Ref(x), layer.postNorm, Ref(normed), n: h, rows: n)
                try mm(e, layer.mlpConv, Ref(normed), Ref(dyn), rows: n)
                try convolve(normed, layer.mlpBase, which: 0, into: conv)
                try mm(e, layer.gate, Ref(conv), Ref(gate), rows: n)
                try mm(e, layer.up, Ref(conv), Ref(up), rows: n)
                try kernels.dispatch(
                    e, "swiglu", [Ref(gate), Ref(up), Ref(gate)],
                    ints: [Int32(intermediate), Int32(n), Int32(intermediate), Int32(intermediate), Int32(intermediate)], floats: [0],
                    grid: MTLSize(width: (intermediate + 255) / 256, height: n, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
                try mm(e, layer.down, Ref(gate), Ref(out), rows: n)
                try convolve(out, layer.mlpBase, which: 1, into: conv)
                try add(conv)
            }
            try rms(e, Ref(x), norm, Ref(result), n: h, rows: n)
        }
        let p = result.contents().bindMemory(to: Float.self, capacity: n * h)
        return Array(UnsafeBufferPointer(start: p, count: n * h))
    }

    /// Up to `count` (at most block - 1) tokens after `anchor`, the token at `position` not yet read: the block's
    /// hidden rows through the target's head, then the selector's greedy walk over each position's top candidates.
    package func draft(anchor: Int, position: Int, history: [Int], count: Int) throws -> [Int] {
        guard let embed, let head else { throw EngineError("The drafter has no target embedding or head") }
        let started = Date()
        defer { draftSeconds += Date().timeIntervalSince(started) }
        let n = min(count, block - 1)
        guard n > 0 else { return [] }
        let rows = try hiddenRows(noise: embed([anchor] + Array(repeating: mask, count: block - 1)), position: position)
        let h = hidden
        let picked = try work("picked", n * h)
        rows.withUnsafeBytes { picked.contents().copyMemory(from: $0.baseAddress! + h * 4, byteCount: n * h * 4) }
        let vocab = head.outputs
        let logits = try work("logits", n * vocab)
        let gates = try work("gates", n * rank)
        try run { e in
            try mm(e, head, Ref(picked), Ref(logits), rows: n)
            try mm(e, selectorGate, Ref(picked), Ref(gates), rows: n)
        }
        let l = logits.contents().bindMemory(to: Float.self, capacity: n * vocab)
        let g = gates.contents().bindMemory(to: Float.self, capacity: n * rank)
        var path: [Int] = []
        var before = anchor
        for t in 0..<n {
            let row = UnsafeBufferPointer(start: l + t * vocab, count: vocab)
            let top = Self.top(row, candidates)
            var best = top[0]
            var bestScore = -Float.infinity
            for c in top {
                let score = row[c] + pair(before, c, gate: g + t * rank)
                if score > bestScore { (best, bestScore) = (c, score) }
            }
            path.append(best)
            before = best
        }
        return path
    }
    /// <A(a) * H(h), B(b)>: the selector's pair term.
    private func pair(_ a: Int, _ b: Int, gate: UnsafePointer<Float>) -> Float {
        predecessor.withUnsafeBytes { p in
            successor.withUnsafeBytes { s in
                let pa = p.bindMemory(to: UInt16.self).baseAddress! + a * rank
                let sb = s.bindMemory(to: UInt16.self).baseAddress! + b * rank
                var sum: Float = 0
                for r in 0..<rank {
                    sum += Float(bitPattern: UInt32(pa[r]) << 16) * gate[r] * Float(bitPattern: UInt32(sb[r]) << 16)
                }
                return sum
            }
        }
    }
    /// The indices of the `k` largest values, largest first (lower index first on ties).
    static func top(_ x: UnsafeBufferPointer<Float>, _ k: Int) -> [Int] {
        var best: [(Float, Int)] = []
        best.reserveCapacity(k + 1)
        for i in x.indices {
            let v = x[i]
            if best.count == k, let last = best.last, !(v > last.0) { continue }
            let at = best.firstIndex { v > $0.0 } ?? best.count
            best.insert((v, i), at: at)
            if best.count > k { best.removeLast() }
        }
        return best.map(\.1)
    }

    static let source = #"""
        #include <metal_stdlib>
        using namespace metal;

        struct ConvArgs { int hidden; int rows; int which; int taps; int groupSize; int dynStride; };
        // DFlash2's grouped dynamic causal conv over one block: out[t][c] = sum over taps of (base[which][tap][c] +
        // dyn[t][which][tap][c / groupSize]) x[t - tap][c], positions before the block's start reading zero.
        kernel void dflash_conv(device const float *x [[buffer(0)]], device const float *dyn [[buffer(1)]], device const float *base [[buffer(2)]],
                                device float *out [[buffer(3)]], constant ConvArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            int c = (int)p.x, t = (int)p.y;
            if (c >= a.hidden || t >= a.rows) return;
            int groups = a.hidden / a.groupSize;
            float acc = 0.0f;
            for (int tap = 0; tap < a.taps; ++tap) {
                float v = t >= tap ? x[(ulong)(t - tap) * a.hidden + c] : 0.0f;
                acc += base[(ulong)(a.which * a.taps + tap) * a.hidden + c] * v;
                acc += dyn[(ulong)t * a.dynStride + (a.which * a.taps + tap) * groups + c / a.groupSize] * v;
            }
            out[(ulong)t * a.hidden + c] = acc;
        }

        struct RopeArgs { int heads; int rows; int first; int dim; float theta; };
        // Rotary positions, rotate-half (Qwen3): row t at position first + t, each head's pairs (i, i + dim / 2).
        kernel void dflash_rope(device float *x [[buffer(0)]], constant RopeArgs &a [[buffer(1)]], uint3 p [[thread_position_in_grid]]) {
            int i = (int)p.x, h = (int)p.y, t = (int)p.z, half_dim = a.dim / 2;
            if (i >= half_dim || h >= a.heads || t >= a.rows) return;
            float inv = 1.0f / pow(a.theta, float(2 * i) / float(a.dim));
            float angle = float(a.first + t) * inv, c = cos(angle), s = sin(angle);
            device float *r = x + ((ulong)t * a.heads + h) * a.dim;
            float x1 = r[i], x2 = r[i + half_dim];
            r[i] = x1 * c - x2 * s;
            r[i + half_dim] = x2 * c + x1 * s;
        }

        struct AttendArgs { int heads; int kvHeads; int dim; int rows; int context; int contextFirst; int first; int window; float scale; };
        // Scores of block row t, head h over the context's keys (positions contextFirst ...) then the block's own
        // (positions first ...), non-causal; a key further than `window` positions away is -inf. GQA: head h reads kv
        // head h / (heads / kvHeads).
        kernel void dflash_scores(device const float *q [[buffer(0)]], device const float *ck [[buffer(1)]], device const float *bk [[buffer(2)]],
                                  device float *scores [[buffer(3)]], constant AttendArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            int j = (int)p.x, row = (int)p.y, keysAll = a.context + a.rows;
            if (j >= keysAll || row >= a.rows * a.heads) return;
            int t = row / a.heads, h = row % a.heads, g = h / (a.heads / a.kvHeads);
            int keyPosition = j < a.context ? a.contextFirst + j : a.first + j - a.context;
            int distance = abs(a.first + t - keyPosition);
            float s = -INFINITY;
            if (distance < a.window) {
                device const float *k = (j < a.context ? ck + (ulong)j * a.kvHeads * a.dim : bk + (ulong)(j - a.context) * a.kvHeads * a.dim) + g * a.dim;
                device const float *qr = q + (ulong)row * a.dim;
                float acc = 0.0f;
                for (int i = 0; i < a.dim; ++i) acc += qr[i] * k[i];
                s = acc * a.scale;
            }
            scores[(ulong)row * keysAll + j] = s;
        }
        kernel void dflash_values(device const float *probs [[buffer(0)]], device const float *cv [[buffer(1)]], device const float *bv [[buffer(2)]],
                                  device float *out [[buffer(3)]], constant AttendArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            int d = (int)p.x, row = (int)p.y, keysAll = a.context + a.rows;
            if (d >= a.dim || row >= a.rows * a.heads) return;
            int h = row % a.heads, g = h / (a.heads / a.kvHeads);
            device const float *pr = probs + (ulong)row * keysAll;
            float acc = 0.0f;
            for (int j = 0; j < keysAll; ++j) {
                float w = pr[j];
                if (w == 0.0f) continue;
                device const float *v = j < a.context ? cv + (ulong)j * a.kvHeads * a.dim : bv + (ulong)(j - a.context) * a.kvHeads * a.dim;
                acc += w * v[g * a.dim + d];
            }
            out[(ulong)row * a.dim + d] = acc;
        }
        """#
}
