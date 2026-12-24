import Foundation
import Metal

/// The small reader: a dense Qwen3.5 GGUF (`qwen35`) that reads a long text and says which of its tokens matter for the
/// question after it, by the attention the prompt's own last rows pay them. After SpecPrefill (arXiv 2502.02789, 2603.02631),
/// which scores eight generated tokens over every layer; on 48 cases the last 32 rows over the first half of the layers kept
/// as much of what the answers need (46 against 45 at 30% kept, 46 against 42 at 20%) for half the work.
/// Its recurrent layers, norms, conv and matrices run on the family engines' kernels; only its rotary attention is its
/// own. It lives for one text: weights, state and scratch are held from `init` to `deinit`, within `bytes(of:)`, which
/// the caller borrows from the loaded model's expert cache first.
/// NUMERIC: it chooses text, no reply is computed from its numbers; the same text and question give the same choice.
package final class PromptReader {
    package struct Shape: Sendable, Equatable {
        package let layers, hidden, feedForward, vocabulary, heads, keyHeads, interval, groups: Int
        package let ropeBase, eps: Float
        /// Every head is 256 wide with 64 rotary channels, every recurrent key and value 128: the kernels' widths.
        static let head = 256, rope = 64, state = 128
        func isAttention(_ layer: Int) -> Bool { (layer + 1) % interval == 0 }
        /// The layers that run: the first half, up to an attention layer, of which only the weights are wanted.
        var used: Int { max(interval, layers / 2 / interval * interval) }

        package init(_ gguf: GGUFSource) throws {
            func refuse(_ why: String) -> EngineError {
                EngineError("\(gguf.files.first ?? "This file") cannot be the prompt reader: \(why)", code: "model_incompatible")
            }
            guard case .string(let architecture)? = gguf.metadata["general.architecture"], architecture == "qwen35" else {
                throw refuse("it must be a Qwen3.5 dense GGUF (architecture qwen35)")
            }
            func int(_ key: String, _ range: ClosedRange<Int>) throws -> Int {
                guard let value = gguf.metadata["qwen35." + key]?.integer, let number = Int(exactly: value), range.contains(number) else {
                    throw refuse("\(key) is missing or out of range")
                }
                return number
            }
            func number(_ key: String) throws -> Float {
                guard case .float(let value)? = gguf.metadata["qwen35." + key], value.isFinite, value > 0 else {
                    throw refuse("\(key) is missing")
                }
                return Float(value)
            }
            layers = try int("block_count", 1...256)
            hidden = try int("embedding_length", 128...16_384)
            feedForward = try int("feed_forward_length", 128...65_536)
            heads = try int("attention.head_count", 1...64)
            keyHeads = try int("attention.head_count_kv", 1...64)
            interval = try int("full_attention_interval", 1...256)
            groups = try int("ssm.group_count", 1...256)
            ropeBase = try number("rope.freq_base")
            eps = try number("attention.layer_norm_rms_epsilon")
            guard let embedding = gguf.tensors["token_embd.weight"], embedding.shape.count == 2, embedding.shape[1] == hidden else {
                throw refuse("it has no token embedding")
            }
            vocabulary = embedding.shape[0]
            guard try int("attention.key_length", 1...4096) == Self.head, try int("attention.value_length", 1...4096) == Self.head,
                try int("rope.dimension_count", 1...4096) == Self.rope, try int("ssm.state_size", 1...4096) == Self.state,
                try int("ssm.conv_kernel", 1...64) == 4, try int("ssm.inner_size", 1...65_536) == groups * Self.state,
                heads % keyHeads == 0, layers >= interval
            else { throw refuse("its layer sizes have no kernels here") }
        }
    }

    private typealias Matrix = FamilyWeights.Matrix
    private typealias Ref = FamilyKernels.Ref
    private struct Recurrent {
        let q, k, v, gate, alpha, beta, out: Matrix
        let conv, dt, a, norm: MTLBuffer
    }
    private struct Attention {
        let q, k: Matrix
        let qNorm, kNorm: MTLBuffer
        /// nil in the last layer: its weights are the result.
        let v, out: Matrix?
    }
    private struct FeedForward {
        let norm: MTLBuffer
        let gate, up, down: Matrix
    }
    private struct Layer {
        let norm: MTLBuffer
        let recurrent: Recurrent?
        let attention: Attention?
        let feed: FeedForward?
    }

    /// Prompt rows a pass takes, attention rows a dispatch takes at most, the last rows whose attention is scored.
    /// (`chunk` is settable for checks.)
    nonisolated(unsafe) package static var chunk = 1024
    static let attentionRows = 128
    package static let scoredRows = 32
    /// The longest text with its question: past it the caller reads the text whole.
    package static let maximumTokens = 131_072

    private let shape: Shape
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let matrices: GGMLMatrixKernels
    private let layers: [Layer]
    private let embedding: Matrix
    private let frequencies: MTLBuffer
    private let capacity: Int
    private let keys, values, recurrentState, convState: [MTLBuffer]
    private let scratch: [String: MTLBuffer]
    private let counts: [String: Int]
    private var position = 0
    private var command: MTLCommandBuffer!
    private var encoder: MTLComputeCommandEncoder!
    private var pending: [MTLCommandBuffer] = []

    /// Scratch by name, in floats, for a text of `capacity` positions.
    private static func plan(_ s: Shape, capacity: Int) -> [String: Int] {
        let n = chunk
        let rows = attentionBlock(capacity)
        return [
            "x": n * s.hidden, "in": n * s.hidden, "mixed": n * s.hidden, "gate": n * s.feedForward, "up": n * s.feedForward,
            "raw": n * 3 * s.groups * Shape.state, "q": n * s.groups * Shape.state, "k": n * s.groups * Shape.state,
            "v": n * s.groups * Shape.state, "g": n * s.groups, "beta": n * s.groups, "o": n * s.groups * Shape.state,
            "z": n * s.groups * Shape.state, "aq": n * s.heads * 2 * Shape.head, "akv": n * s.keyHeads * Shape.head,
            "qh": s.heads * rows * Shape.head / 2, "scores": s.heads * rows * capacity, "weights": s.heads * rows * capacity / 2,
            "ao": s.heads * rows * Shape.head, "am": n * s.heads * Shape.head, "kept": scoredRows * capacity,
        ]
    }
    /// Attention rows of one dispatch: a multiple of 16 whose scores stay near 128 MB, and at least the scored ones.
    private static func attentionBlock(_ capacity: Int) -> Int { max(scoredRows, min(attentionRows, (1 << 22) / capacity / 16 * 16)) }
    private static func capacity(_ tokens: Int) -> Int { (tokens + 15) / 16 * 16 }

    /// The bytes a reader of `gguf` for `tokens` tokens holds while it lives.
    package static func bytes(of gguf: GGUFSource, tokens: Int) throws -> UInt64 {
        let shape = try Shape(gguf)
        let capacity = capacity(tokens)
        let page = Int(getpagesize())
        // A vector is held as f32: at most four times its stored bytes; each buffer rounds up to a page.
        let weights = gguf.tensors.values.reduce(0) { sum, tensor in
            let layer = tensor.name.split(separator: ".").dropFirst().first.flatMap { Int($0) }
            return (layer ?? 0) < shape.used ? sum + Int(tensor.length) * (tensor.shape.count < 2 ? 4 : 1) + page : sum
        }
        let attention = shape.used / shape.interval
        let state =
            attention * 2 * shape.keyHeads * capacity * Shape.head * 2
            + (shape.used - attention) * shape.groups * (Shape.state * Shape.state + 9 * Shape.state) * 4
        let scratch = plan(shape, capacity: capacity).values.reduce(0) { $0 + $1 * 4 + page }
        return UInt64(weights + state + scratch) + 32 << 20
    }

    package init(gguf: GGUFSource, tokens: Int, device: MTLDevice) throws {
        shape = try Shape(gguf)
        guard (1...Self.maximumTokens).contains(tokens) else { throw EngineError("The text is too long for the prompt reader") }
        guard let queue = device.makeCommandQueue() else { throw EngineError("No Metal command queue") }
        self.device = device
        self.queue = queue
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        library = try device.makeLibrary(source: FamilyKernels.source + Self.source, options: options)
        matrices = try GGMLMatrixKernels(device: device)
        capacity = Self.capacity(tokens)
        counts = Self.plan(shape, capacity: capacity)
        let s = shape
        var files: [String: ExactFile] = [:]
        func tensor(_ name: String, _ expected: [Int]) throws -> GGUFSource.Tensor {
            guard let tensor = gguf.tensors[name], tensor.shape == expected else {
                throw EngineError("The prompt reader's \(name) is missing or has another shape", code: "model_incompatible")
            }
            return tensor
        }
        func read(_ tensor: GGUFSource.Tensor, into target: UnsafeMutableRawPointer) throws {
            let file = try files[tensor.file] ?? ExactFile(url: gguf.url(tensor.file))
            files[tensor.file] = file
            try file.read(offset: tensor.offset, into: UnsafeMutableRawBufferPointer(start: target, count: Int(tensor.length)))
        }
        func matrix(_ name: String, width: Int, outputs: Int) throws -> Matrix {
            let tensor = try tensor(name, [outputs, width])
            guard ModelCompatibility.matrixTypes.contains(tensor.type) else {
                throw EngineError(
                    "The prompt reader's \(name) is \(GGUFQuant.name(tensor.type)), which no kernel reads", code: "model_incompatible")
            }
            let buffer = try Self.buffer(device, bytes: Int(tensor.length))
            try read(tensor, into: buffer.contents())
            return Matrix(buffer: buffer, offset: 0, type: tensor.type, width: width, outputs: outputs, name: name)
        }
        func floats(_ name: String, _ shape: [Int]) throws -> MTLBuffer {
            let tensor = try tensor(name, shape)
            guard GGUFQuant.readable.contains(tensor.type) else { throw EngineError("The prompt reader's \(name) cannot be read") }
            let count = shape.reduce(1, *)
            let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(tensor.length), alignment: 16)
            defer { raw.deallocate() }
            try read(tensor, into: raw)
            let buffer = try Self.buffer(device, bytes: count * 4)
            GGUFQuant.dequantize(raw, type: tensor.type, count: count, into: buffer.contents().bindMemory(to: Float.self, capacity: count))
            return buffer
        }
        func rows(_ m: Matrix, _ first: Int, _ count: Int) -> Matrix {
            let (block, bytes) = GGUFQuant.sizes[m.type]!
            return Matrix(
                buffer: m.buffer, offset: first * (m.width / block * bytes), type: m.type, width: m.width, outputs: count, name: m.name)
        }
        embedding = try matrix("token_embd.weight", width: s.hidden, outputs: s.vocabulary)
        frequencies = try Self.buffer(device, bytes: Shape.rope / 2 * 4)
        let f = frequencies.contents().bindMemory(to: Float.self, capacity: Shape.rope / 2)
        for i in 0..<Shape.rope / 2 { f[i] = pow(s.ropeBase, -Float(i) / Float(Shape.rope / 2)) }
        let inner = s.groups * Shape.state
        let cacheBytes = s.keyHeads * capacity * Shape.head * 2
        var layers: [Layer] = []
        var keys: [MTLBuffer] = []
        var values: [MTLBuffer] = []
        var recurrentState: [MTLBuffer] = []
        var convState: [MTLBuffer] = []
        for l in 0..<s.used {
            let name = { (part: String) in "blk.\(l).\(part)" }
            var recurrent: Recurrent?
            var attention: Attention?
            if s.isAttention(l) {
                let last = l == s.used - 1
                attention = Attention(
                    q: try matrix(name("attn_q.weight"), width: s.hidden, outputs: s.heads * 2 * Shape.head),
                    k: try matrix(name("attn_k.weight"), width: s.hidden, outputs: s.keyHeads * Shape.head),
                    qNorm: try floats(name("attn_q_norm.weight"), [Shape.head]),
                    kNorm: try floats(name("attn_k_norm.weight"), [Shape.head]),
                    v: last ? nil : try matrix(name("attn_v.weight"), width: s.hidden, outputs: s.keyHeads * Shape.head),
                    out: last ? nil : try matrix(name("attn_output.weight"), width: s.heads * Shape.head, outputs: s.hidden))
                keys.append(try Self.buffer(device, bytes: cacheBytes))
                values.append(try Self.buffer(device, bytes: cacheBytes))
            } else {
                let qkv = try matrix(name("attn_qkv.weight"), width: s.hidden, outputs: 3 * inner)
                recurrent = Recurrent(
                    q: rows(qkv, 0, inner), k: rows(qkv, inner, inner), v: rows(qkv, 2 * inner, inner),
                    gate: try matrix(name("attn_gate.weight"), width: s.hidden, outputs: inner),
                    alpha: try matrix(name("ssm_alpha.weight"), width: s.hidden, outputs: s.groups),
                    beta: try matrix(name("ssm_beta.weight"), width: s.hidden, outputs: s.groups),
                    out: try matrix(name("ssm_out.weight"), width: inner, outputs: s.hidden),
                    conv: try floats(name("ssm_conv1d.weight"), [3 * inner, 4]), dt: try floats(name("ssm_dt.bias"), [s.groups]),
                    a: try floats(name("ssm_a"), [s.groups]), norm: try floats(name("ssm_norm.weight"), [Shape.state]))
                recurrentState.append(try Self.buffer(device, bytes: s.groups * Shape.state * Shape.state * 4))
                convState.append(try Self.buffer(device, bytes: 3 * 3 * inner * 4))
            }
            let feed =
                l == s.used - 1
                ? nil
                : FeedForward(
                    norm: try floats(name("post_attention_norm.weight"), [s.hidden]),
                    gate: try matrix(name("ffn_gate.weight"), width: s.hidden, outputs: s.feedForward),
                    up: try matrix(name("ffn_up.weight"), width: s.hidden, outputs: s.feedForward),
                    down: try matrix(name("ffn_down.weight"), width: s.feedForward, outputs: s.hidden))
            layers.append(
                Layer(norm: try floats(name("attn_norm.weight"), [s.hidden]), recurrent: recurrent, attention: attention, feed: feed))
        }
        self.layers = layers
        (self.keys, self.values, self.recurrentState, self.convState) = (keys, values, recurrentState, convState)
        scratch = try counts.mapValues { try Self.buffer(device, bytes: $0 * 4) }
    }

    /// A zeroed shared buffer.
    private static func buffer(_ device: MTLDevice, bytes: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: max(16, bytes), options: .storageModeShared) else {
            throw EngineError("No memory for the prompt reader", code: "insufficient_memory")
        }
        return buffer
    }

    /// One score per token of `tokens` (the text, then its question, as the reader's own prompt): the attention the last rows
    /// pay it, smoothed over 13 tokens, the maximum over layers and heads, the mean over the rows. `check` is asked between
    /// passes and throws to stop. Once per reader.
    package func score(_ tokens: [Int], check: () throws -> Void) throws -> [Float] {
        guard position == 0, tokens.count >= Self.scoredRows, Self.capacity(tokens.count) <= capacity,
            tokens.allSatisfy({ (0..<shape.vocabulary).contains($0) })
        else { throw EngineError("The prompt reader got a text it was not made for") }
        defer {
            // After a throw too: no buffer may still run when this reader's memory goes back to the model.
            encoder?.endEncoding()
            encoder = nil
            for buffer in pending { buffer.waitUntilCompleted() }
            pending = []
        }
        // The scored rows are a pass of their own, so one dispatch holds them.
        let before = tokens.count - Self.scoredRows
        while position < tokens.count {
            try check()
            let end = position < before ? min(position + Self.chunk, before) : tokens.count
            try autoreleasepool {
                try run(Array(tokens[position..<end]), scored: position == before)
                try finish()
            }
        }
        let kept = scratch["kept"]!.contents().bindMemory(to: Float.self, capacity: Self.scoredRows * capacity)
        return tokens.indices.map { i in (0..<Self.scoredRows).reduce(0) { $0 + kept[$1 * capacity + i] } / Float(Self.scoredRows) }
    }

    // MARK: the pass

    private func open() {
        command = queue.makeCommandBuffer()!
        command.label = "prompt reader"
        encoder = command.makeComputeCommandEncoder()!
    }
    private func commit() {
        encoder.endEncoding()
        encoder = nil
        command.commit()
        pending.append(command)
    }
    private func finish() throws {
        defer { pending = [] }
        for buffer in pending {
            try buffer.waitBounded()
            if buffer.status == .error { throw EngineError.gpu("The GPU failed a prompt reader step", buffer.error) }
        }
    }
    /// As `FamilyKernels.dispatch`, on this reader's library: the buffers, then the constants as packed 32-bit values.
    private func dispatch(_ name: String, _ buffers: [Ref], ints: [Int32], floats: [Float] = [], grid: MTLSize, group: MTLSize) throws {
        if pipelines[name] == nil {
            guard let function = library.makeFunction(name: name) else { throw EngineError("Missing prompt reader kernel \(name)") }
            pipelines[name] = try device.makeComputePipelineState(function: function)
        }
        encoder.setComputePipelineState(pipelines[name]!)
        for (i, ref) in buffers.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: i) }
        let words = ints.map { UInt32(bitPattern: $0) } + floats.map(\.bitPattern)
        encoder.setBytes(words, length: words.count * 4, index: buffers.count)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
    }
    private func mm(_ m: Matrix, _ input: Ref, _ out: Ref, rows: Int) throws {
        try matrices.encode(
            encoder, type: m.type, weights: m.buffer, weightOffset: m.offset, width: m.width, outputs: m.outputs, input: input.buffer,
            inputOffset: input.offset, rows: rows, output: out.buffer, outputOffset: out.offset)
    }
    private func at(_ name: String) -> Ref { Ref(scratch[name]!) }
    private func each(_ name: String, _ buffers: [Ref], count: Int, ints: [Int32], floats: [Float] = []) throws {
        try dispatch(
            name, buffers, ints: ints, floats: floats, grid: MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            group: MTLSize(width: 256, height: 1, depth: 1))
    }
    private func rms(_ x: Ref, _ w: MTLBuffer, _ y: Ref, rows: Int) throws {
        let n = shape.hidden
        try dispatch(
            "rms_norm", [x, Ref(w), y], ints: [Int32(n), 1], floats: [shape.eps], grid: MTLSize(width: rows, height: 1, depth: 1),
            group: MTLSize(width: min(1024, max(32, (n + 31) / 32 * 32)), height: 1, depth: 1))
    }

    /// `tokens` after the position so far; `scored`: their weights are kept.
    private func run(_ tokens: [Int], scored: Bool) throws {
        let n = tokens.count
        let x = scratch["x"]!.contents().bindMemory(to: Float.self, capacity: n * shape.hidden)
        for (i, token) in tokens.enumerated() { FamilyWeights.row(embedding, token, into: x + i * shape.hidden) }
        var recurrent = 0
        var attention = 0
        for layer in layers {
            open()
            try rms(at("x"), layer.norm, at("in"), rows: n)
            if let r = layer.recurrent {
                try mix(r, state: recurrentState[recurrent], conv: convState[recurrent], rows: n)
                recurrent += 1
            } else if let a = layer.attention {
                try attend(a, index: attention, rows: n, scored: scored)
                attention += 1
            }
            if let feed = layer.feed {
                try each("nc_add", [at("mixed"), at("x")], count: n * shape.hidden, ints: [Int32(n * shape.hidden)])
                try rms(at("x"), feed.norm, at("in"), rows: n)
                try mm(feed.gate, at("in"), at("gate"), rows: n)
                try mm(feed.up, at("in"), at("up"), rows: n)
                let width = Int32(shape.feedForward)
                try dispatch(
                    "swiglu", [at("gate"), at("up"), at("gate")], ints: [width, Int32(n), width, width, width], floats: [0],
                    grid: MTLSize(width: (shape.feedForward + 255) / 256, height: n, depth: 1),
                    group: MTLSize(width: 256, height: 1, depth: 1))
                try mm(feed.down, at("gate"), at("mixed"), rows: n)
                try each("nc_add", [at("mixed"), at("x")], count: n * shape.hidden, ints: [Int32(n * shape.hidden)])
            }
            commit()
        }
        position += n
    }

    /// The gated delta rule with one decay a head: NemoChonk's scan with one update a token.
    private func mix(_ r: Recurrent, state: MTLBuffer, conv: MTLBuffer, rows n: Int) throws {
        let inner = shape.groups * Shape.state
        let heads = Int32(shape.groups)
        for (part, m) in [r.q, r.k, r.v].enumerated() { try mm(m, at("in"), Ref(scratch["raw"]!, part * n * inner * 4), rows: n) }
        try each(
            "kda_conv3", [at("raw"), Ref(conv), Ref(r.conv), at("q"), at("k"), at("v")], count: 3 * inner,
            ints: [Int32(inner), Int32(inner), Int32(inner), Int32(n)])
        for name in ["q", "k"] {
            try dispatch(
                "l2_norm_heads", [at(name)], ints: [Int32(Shape.state)], floats: [1e-3],
                grid: MTLSize(width: n * shape.groups, height: 1, depth: 1), group: MTLSize(width: Shape.state, height: 1, depth: 1))
        }
        try mm(r.beta, at("in"), at("beta"), rows: n)
        try each("sigmoid_inplace", [at("beta")], count: n * shape.groups, ints: [Int32(n * shape.groups)])
        try mm(r.alpha, at("in"), at("g"), rows: n)
        try each(
            "nc_gdp_decay", [at("g"), Ref(r.dt), Ref(r.a)], count: n * shape.groups, ints: [heads, Int32(n * shape.groups)], floats: [0])
        try dispatch(
            "nc_gdp_scan", [at("q"), at("k"), at("v"), at("g"), at("beta"), Ref(state), at("o")],
            ints: [heads, Int32(n), 1, Int32(Shape.state)], floats: [1 / Float(Shape.state).squareRoot()],
            grid: MTLSize(width: shape.groups * Shape.state / 32, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        try mm(r.gate, at("in"), at("z"), rows: n)
        try dispatch(
            "reader_mix_out", [at("o"), at("z"), Ref(r.norm)], ints: [Int32(Shape.state)], floats: [shape.eps],
            grid: MTLSize(width: n * shape.groups, height: 1, depth: 1), group: MTLSize(width: Shape.state, height: 1, depth: 1))
        try mm(r.out, at("o"), at("mixed"), rows: n)
    }

    /// Full causal attention, the output gated per channel: keys and values join the cache first, then the rows in blocks.
    private func attend(_ a: Attention, index: Int, rows n: Int, scored: Bool) throws {
        let (heads, keyHeads, d) = (shape.heads, shape.keyHeads, Shape.head)
        func perHead(
            _ x: Ref, _ norm: MTLBuffer?, _ out: MTLBuffer, heads: Int, stride: Int, outRows: Int, at row: Int, rows: Int, position: Int
        ) throws {
            try dispatch(
                "reader_heads", [x, Ref(norm ?? frequencies), Ref(frequencies), Ref(out)],
                ints: [Int32(heads), Int32(stride), Int32(outRows), Int32(row), Int32(position), norm == nil ? 0 : 1], floats: [shape.eps],
                grid: MTLSize(width: heads, height: rows, depth: 1), group: MTLSize(width: 32, height: 1, depth: 1))
        }
        try mm(a.k, at("in"), at("akv"), rows: n)
        try perHead(
            at("akv"), a.kNorm, keys[index], heads: keyHeads, stride: d, outRows: capacity, at: position, rows: n, position: position)
        // The last layer's rows before the scored ones only leave their keys.
        guard a.v != nil || scored else { return }
        if let v = a.v {
            try mm(v, at("in"), at("akv"), rows: n)
            try perHead(
                at("akv"), nil, values[index], heads: keyHeads, stride: d, outRows: capacity, at: position, rows: n, position: position)
        }
        try mm(a.q, at("in"), at("aq"), rows: n)
        let block = Self.attentionBlock(capacity)
        for first in stride(from: 0, to: n, by: block) {
            let rows = min(block, n - first)
            let start = position + first
            let total = (start + rows + 15) / 16 * 16
            let (tileRows, tileKeys) = ((rows + 15) / 16, total / 16)
            let query = Ref(scratch["aq"]!, first * heads * 2 * d * 4)
            try perHead(query, a.qNorm, scratch["qh"]!, heads: heads, stride: 2 * d, outRows: block, at: 0, rows: rows, position: start)
            let tiles = [Int32(heads), Int32(heads / keyHeads), Int32(block), Int32(capacity), Int32(rows), Int32(start), Int32(total)]
            let tile = MTLSize(width: 32, height: 1, depth: 1)
            try dispatch(
                "reader_scores", [at("qh"), Ref(keys[index]), at("scores")], ints: tiles,
                grid: MTLSize(width: tileKeys, height: tileRows, depth: heads), group: tile)
            try dispatch(
                "reader_softmax", [at("scores"), at("weights")], ints: tiles,
                grid: MTLSize(width: rows, height: heads, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
            if scored {
                try dispatch(
                    "reader_keep", [at("weights"), at("kept")], ints: tiles,
                    grid: MTLSize(width: (total + 255) / 256, height: rows, depth: 1),
                    group: MTLSize(width: 256, height: 1, depth: 1))
            }
            guard a.v != nil else { continue }
            try dispatch(
                "reader_values", [at("weights"), Ref(values[index]), at("ao")], ints: tiles,
                grid: MTLSize(width: d / 16, height: tileRows, depth: heads), group: tile)
            try dispatch(
                "reader_gate", [at("ao"), query, Ref(scratch["am"]!, first * heads * d * 4)], ints: tiles,
                grid: MTLSize(width: heads, height: rows, depth: 1), group: MTLSize(width: d, height: 1, depth: 1))
        }
        if let out = a.out { try mm(out, at("am"), at("mixed"), rows: n) }
    }

    /// After `FamilyKernels.source` (its includes and `group_sum`, `group_max`).
    private static let source = #"""
        struct MixOutArgs { int dim; float eps; };
        // The recurrent output: RMSNorm over a head's values with the shared weight, times silu of the gate; over o.
        kernel void reader_mix_out(device float *o [[buffer(0)]], device const float *z [[buffer(1)]], device const float *w [[buffer(2)]],
                                   constant MixOutArgs &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            ulong base = (ulong)row * a.dim;
            float s = 0.0f;
            for (int i = tid; i < a.dim; i += threads) s += o[base + i] * o[base + i];
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.dim) + a.eps);
            for (int i = tid; i < a.dim; i += threads) { float g = z[base + i]; o[base + i] *= scale * w[i] * g / (1.0f + exp(-g)); }
        }

        struct HeadsArgs { int heads; int stride; int outRows; int at; int position; int normed; float eps; };
        // One 256-wide head vector a SIMD group, [row][head][stride] to half [head][outRows][256]: with `normed`, RMSNorm
        // and the rotation of its first 64 channels (channel i with i + 32), as MLX's non-traditional RoPE pairs them.
        kernel void reader_heads(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *freq [[buffer(2)]],
                                 device half *out [[buffer(3)]], constant HeadsArgs &a [[buffer(4)]],
                                 uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
            device const float *v = x + ((ulong)g.y * a.heads + g.x) * a.stride;
            device half *y = out + ((ulong)g.x * a.outRows + a.at + g.y) * 256;
            float t[8];
            for (int j = 0; j < 8; ++j) t[j] = v[i + 32 * j];
            if (a.normed) {
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) s += t[j] * t[j];
                float scale = rsqrt(simd_sum(s) / 256.0f + a.eps);
                for (int j = 0; j < 8; ++j) t[j] *= scale * w[i + 32 * j];
                float angle = float(a.position + (int)g.y) * freq[i], c = cos(angle), n = sin(angle), t0 = t[0], t1 = t[1];
                t[0] = t0 * c - t1 * n; t[1] = t0 * n + t1 * c;
            }
            for (int j = 0; j < 8; ++j) y[i + 32 * j] = half(t[j]);
        }

        // `block` rows a head in qh, scores, weights and ao; `capacity` positions a row of scores and a key head of the cache;
        // `rows` rows are used, from position `first`; `total` positions (a multiple of 16) are scored.
        struct TileArgs { int heads; int share; int block; int capacity; int rows; int first; int total; };
        // q . k / 16 of 16 rows by 16 positions, one SIMD group; a tile wholly after its rows is left out (softmax drops it).
        kernel void reader_scores(device const half *q [[buffer(0)]], device const half *k [[buffer(1)]], device float *s [[buffer(2)]],
                                  constant TileArgs &a [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]]) {
            int row = g.y * 16, key = g.x * 16;
            if (key > a.first + row + 15) return;
            device const half *qr = q + ((ulong)g.z * a.block + row) * 256, *kr = k + ((ulong)(g.z / a.share) * a.capacity + key) * 256;
            simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c10 = c00, c11 = c00;
            for (int i = 0; i < 256; i += 8) {
                simdgroup_half8x8 q0, q1, k0, k1;
                simdgroup_load(q0, qr + i, 256); simdgroup_load(q1, qr + 8 * 256 + i, 256);
                simdgroup_load(k0, kr + i, 256, 0, true); simdgroup_load(k1, kr + 8 * 256 + i, 256, 0, true);
                simdgroup_multiply_accumulate(c00, q0, k0, c00); simdgroup_multiply_accumulate(c01, q0, k1, c01);
                simdgroup_multiply_accumulate(c10, q1, k0, c10); simdgroup_multiply_accumulate(c11, q1, k1, c11);
            }
            device float *o = s + ((ulong)g.z * a.block + row) * a.capacity + key;
            simdgroup_store(c00, o, a.capacity); simdgroup_store(c01, o + 8, a.capacity);
            simdgroup_store(c10, o + 8 * (ulong)a.capacity, a.capacity); simdgroup_store(c11, o + 8 * (ulong)a.capacity + 8, a.capacity);
        }
        // Softmax of a row over the positions up to its own, as half; zero after them.
        kernel void reader_softmax(device const float *s [[buffer(0)]], device half *w [[buffer(1)]], constant TileArgs &a [[buffer(2)]],
                                   uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint2 width [[threads_per_threadgroup]]) {
            uint threads = width.x;
            threadgroup float scratch[32];
            ulong at = ((ulong)g.y * a.block + g.x) * a.capacity;
            int n = a.first + (int)g.x + 1;
            float m = -INFINITY;
            for (int i = tid; i < n; i += threads) m = max(m, s[at + i]);
            m = group_max(m, scratch, tid, threads);
            float sum = 0.0f;
            for (int i = tid; i < n; i += threads) sum += exp((s[at + i] - m) / 16.0f);
            sum = group_sum(sum, scratch, tid, threads);
            for (int i = tid; i < a.total; i += threads) w[at + i] = i < n ? half(exp((s[at + i] - m) / 16.0f) / sum) : 0.0h;
        }
        // weights . values of 16 rows by 16 channels, one SIMD group, over the positions its rows may see.
        kernel void reader_values(device const half *w [[buffer(0)]], device const half *v [[buffer(1)]], device float *o [[buffer(2)]],
                                  constant TileArgs &a [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]]) {
            int row = g.y * 16, channel = g.x * 16, n = min(a.total, (a.first + row + 16 + 7) / 8 * 8);
            device const half *wr = w + ((ulong)g.z * a.block + row) * a.capacity;
            device const half *vr = v + (ulong)(g.z / a.share) * a.capacity * 256 + channel;
            simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), c01 = c00, c10 = c00, c11 = c00;
            for (int i = 0; i < n; i += 8) {
                simdgroup_half8x8 w0, w1, v0, v1;
                simdgroup_load(w0, wr + i, a.capacity); simdgroup_load(w1, wr + 8 * (ulong)a.capacity + i, a.capacity);
                simdgroup_load(v0, vr + (ulong)i * 256, 256); simdgroup_load(v1, vr + (ulong)i * 256 + 8, 256);
                simdgroup_multiply_accumulate(c00, w0, v0, c00); simdgroup_multiply_accumulate(c01, w0, v1, c01);
                simdgroup_multiply_accumulate(c10, w1, v0, c10); simdgroup_multiply_accumulate(c11, w1, v1, c11);
            }
            device float *y = o + ((ulong)g.z * a.block + row) * 256 + channel;
            simdgroup_store(c00, y, 256); simdgroup_store(c01, y + 8, 256);
            simdgroup_store(c10, y + 8 * 256, 256); simdgroup_store(c11, y + 8 * 256 + 8, 256);
        }
        // [head][row][256] times sigmoid of the gate (the second half of each head's query projection), to [row][head][256].
        kernel void reader_gate(device const float *o [[buffer(0)]], device const float *q [[buffer(1)]], device float *y [[buffer(2)]],
                                constant TileArgs &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
                                uint i [[thread_index_in_threadgroup]]) {
            ulong row = (ulong)g.y * a.heads + g.x;
            y[row * 256 + i] = o[((ulong)g.x * a.block + g.y) * 256 + i] / (1.0f + exp(-q[row * 512 + 256 + i]));
        }
        // [row][capacity]: the largest so far of each head's weights averaged over 13 positions (zero past the ends).
        kernel void reader_keep(device const half *w [[buffer(0)]], device float *y [[buffer(1)]], constant TileArgs &a [[buffer(2)]],
                                uint2 p [[thread_position_in_grid]]) {
            int i = p.x;
            if (i >= a.total) return;
            float best = y[(ulong)p.y * a.capacity + i];
            for (int h = 0; h < a.heads; ++h) {
                device const half *r = w + ((ulong)h * a.block + p.y) * a.capacity;
                float sum = 0.0f;
                for (int j = max(0, i - 6); j <= min(a.total - 1, i + 6); ++j) sum += r[j];
                best = max(best, sum / 13.0f);
            }
            y[(ulong)p.y * a.capacity + i] = best;
        }
        """#
}
