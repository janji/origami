import Foundation
import Metal

/// Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`) on Metal from a GGUF, its matrices split, or merged as llama.cpp writes
/// them: four residual streams joined by gated low-rank reads; recurrent layers (a gated delta net) and every fourth layer
/// attention over the blocks an indexer picks; an n-gram table's rows added at layer 1; every layer's experts read on
/// demand (`FamilyExperts`). In the family engine's f32, keys and values kept in bf16. A prompt and a decode token run the
/// same code, as in `NemoChonkModel`. The widths come from the file's tensors.
package final class QwenFamilyModel: FamilyRunner, @unchecked Sendable {
    typealias Matrix = FamilyWeights.Matrix
    struct HC {
        let norm: MTLBuffer
        let down, up: Matrix
        let inject: Matrix?
    }
    struct GDN {
        let qkv, gate, alpha, beta, out: Matrix
        let conv, dtBias, a, norm: MTLBuffer
    }
    struct QSA {
        let q, k, v, out, indexQ, indexK: Matrix
        let qNorm, kNorm, indexQNorm, indexKNorm: MTLBuffer
    }
    struct Layer {
        let attnHC, ffnHC: HC
        let gdn: GDN?
        let qsa: QSA?
        let router, sharedGate: Matrix
        let shared: FFN
    }
    struct PLE {
        let table: FamilyWeights.Rows
        let key, value: Matrix
        let normKey, normQuery, normConv, conv: MTLBuffer
        let multipliers, offsets, sizes: [Int64]
    }

    /// Decode rows with the joined kernels (`qw_inject_norm`, `qw_gdn_conv`, `qw_gdn_step`, `qw_attend_step`); off to compare.
    nonisolated(unsafe) package static var fused = true
    nonisolated(unsafe) package static var guessesBehindRouter = true
    override var spinsForRouter: Bool { true }
    /// The n-gram table's rows of one pass.
    private final class RowRead: @unchecked Sendable {
        let done = DispatchGroup()
        private let lock = NSLock()
        private(set) var error: Error?
        func start(
            _ file: ExactFile, _ table: FamilyWeights.Rows, _ ids: [Int], into out: UnsafeMutablePointer<Float>,
            reader: FamilyWeights.RowReader?
        ) {
            nonisolated(unsafe) let out = out
            // Neighbours in the file go to one thread, one after the other.
            let order = ids.indices.sorted { ids[$0] < ids[$1] }
            let lanes = min(16, order.count)
            for lane in 0..<lanes {
                DispatchQueue.global(qos: .userInteractive).async(group: done) { [self] in
                    do {
                        var last: Int?
                        for at in order[lane * order.count / lanes..<(lane + 1) * order.count / lanes] {
                            // An image's tokens all ask for the same rows.
                            if let last, ids[last] == ids[at] {
                                (out + at * table.width).update(from: out + last * table.width, count: table.width)
                                continue
                            }
                            last = at
                            if let reader {
                                try reader(ids[at], out + at * table.width)
                                continue
                            }
                            let raw = try file.read(offset: table.tensor.offset + Int64(ids[at] * table.rowBytes), length: table.rowBytes)
                            raw.withUnsafeBytes {
                                GGUFQuant.dequantize(
                                    $0.baseAddress!, type: table.tensor.type, count: table.width, into: out + at * table.width)
                            }
                        }
                    } catch { lock.withLock { self.error = error } }
                }
            }
        }
    }
    static let selectedLimit = 2_051, indexTop = 512, eps: Float = 1e-6
    let layers: [Layer]
    let ple: PLE
    let embed: FamilyWeights.Rows
    let output: Matrix
    let mixer: HC
    /// The widths the kernels are written for; the head counts are the file's.
    static let headDim = 256, indexDim = 128, dim = 128, streams = 4, ropeDims = 64
    /// The token that ends a text, before which the n-gram table looks at nothing, and the one an image's tokens count as there.
    static let textEnd: Int64 = 248_044, imagePad: Int64 = 248_056
    let heads: Int, kvHeads: Int, indexHeads: Int, keyHeads: Int, valueHeads: Int
    var headDim: Int { Self.headDim }
    var indexDim: Int { Self.indexDim }
    var dim: Int { Self.dim }
    /// Query heads one thread of the attention kernels takes, all of one key/value head: 6 (Flash's 12 a KV head) or 8.
    let headGroup: Int
    var qkWidth: Int { 2 * keyHeads * dim }
    var inner: Int { valueHeads * dim }
    var convWidth: Int { qkWidth + inner }
    var lowRank: Int { mixer.down.outputs }
    /// Value heads grouped by key head (the MLX checkpoint's order, h reads h / 3) or tiled (llama.cpp's, h % 16).
    let grouped: Bool
    let ropeFrequencies, indexWeight: MTLBuffer
    private var gdnState: [Int: MTLBuffer] = [:], convState: [Int: MTLBuffer] = [:], rawTail: [Int: MTLBuffer] = [:]
    /// bf16 rows [position][KV head][256]; the pooled index keys f32 [block][128].
    private var keys: [Int: MTLBuffer] = [:], values: [Int: MTLBuffer] = [:], pooled: [Int: MTLBuffer] = [:]
    private var pleState: MTLBuffer?
    private var history: [Int64] = []

    override package func scratchPlan(rows n: Int) -> [String: Int] {
        let c = min(n, chunk)
        let h = hidden
        var plan = moeScratchPlan(rows: n, sharedWidth: layers[0].shared.up.outputs)
        let blocks = (scratchPositionLimit(rows: n) + 3) / 4
        plan.merge([
            "positions": (n + 3) * 3, "streams": n * 4 * h, "embedded": n * h, "hc-norm": c * 4 * h, "hc-down": c * lowRank,
            "hc-up": c * 4 * h,
            "mix-in": n * h, "mix-out": c * h, "gates": n * 4, "shared-out": n * h, "routed-out": n * h, "shared-gate": n,
            "norm-attn": 4 * h, "norm-ffn": 4 * h, "norm-guess": 4 * h,
            "head-in": h, "logits": output.outputs,
            "gdn-raw": c * convWidth, "gdn-conv": c * convWidth, "gdn-gate": c * inner, "gdn-o": c * inner,
            "gdn-beta": c * valueHeads, "gdn-alpha": c * valueHeads,
            "att-qg": c * 2 * heads * headDim, "att-q": c * heads * headDim, "att-kv": c * kvHeads * headDim, "att-o": c * heads * headDim,
            "att-sel": c * Self.selectedLimit, "att-scores": c * heads * Self.selectedLimit,
            "idx-qin": c * indexHeads * indexDim, "idx-q": c * indexHeads * indexDim, "idx-raw": (c + 3) * indexDim,
            "idx-scores": c * max(1, blocks),
            "ple-rows": n * h, "ple-key": c * 4 * h, "ple-value": c * h, "ple-query": c * 4 * h, "ple-gated": c * 4 * h,
            "ple-full": (c + 9) * 4 * h,
        ]) { max($0, $1) }
        if guessRows(n) > 0 { plan["guess-in"] = guessRows(n) * h }
        return plan
    }

    /// `expertBudget` nil: the expert slots sized from the memory limit (`FamilyRunner.makeExperts`), held to `ledger`'s
    /// budget when the memory governor runs.
    package init(
        weights: FamilyWeights, expertBudget: UInt64?, memoryLimit: UInt64? = nil, context: Int,
        contextFile: ((UInt64) -> URL?)? = nil, ledger: MemoryLedger? = nil, log: (String) -> Void = { _ in }
    ) throws {
        let geo = weights.geometry
        let h = geo.hidden
        func refuse(_ what: String) -> EngineError {
            EngineError("This \(geo.family.displayName) GGUF has no kernels: \(what)", code: "model_incompatible")
        }
        for (key, only) in [
            ("hc_count", Self.streams), ("linear_conv_kernel_dim", 4), ("indexer_budget", 4 * Self.indexTop), ("head_dim", Self.headDim),
            ("indexer_head_dim", Self.indexDim), ("linear_key_head_dim", Self.dim), ("indexer_compress_ratio", 4),
        ] {
            if let value = geo.values[key], value != Double(only) { throw refuse("\(key) is \(value), not \(only)") }
        }
        guard geo.family == .qwen, let recurrent = geo.mixers.firstIndex(of: .recurrent),
            let attention = geo.mixers.firstIndex(of: .attention)
        else { throw refuse("it lacks recurrent or attention layers") }
        guard geo.layers > 1, (geo.lists["ple_layer_ids"] ?? [1]) == [1] else { throw refuse("its n-gram rows are not layer 1's") }
        guard !weights.gguf.metadata.keys.contains(where: { $0.hasPrefix("prism.hadamard.") }) else {
            throw refuse("Hadamard rotations are folded into its weights, which Origami does not undo")
        }
        try weights.beginStartup(ledger: ledger)
        defer { weights.endStartup() }
        /// The rows of a tensor (all but its last dimension).
        func rows(_ name: String) throws -> Int { try weights.require([name], layer: nil).shape.dropLast().reduce(1, *) }
        let lowRank = try rows("output_hc_down.weight")
        let inner = try weights.require(["blk.\(recurrent).ssm_out.weight"], layer: nil).shape.last ?? 0
        let convWidth = try weights.require(["blk.\(recurrent).ssm_conv1d.weight"], layer: nil).shape.reduce(1, *) / 4
        let qkWidth = convWidth - inner
        let (valueHeads, keyHeads) = (inner / Self.dim, qkWidth / (2 * Self.dim))
        let heads = try rows("blk.\(attention).attn_q.weight") / (2 * Self.headDim)
        let kvHeads = try rows("blk.\(attention).attn_k.weight") / Self.headDim
        let indexHeads = try rows("blk.\(attention).indexer.q_proj.weight") / Self.indexDim
        guard valueHeads > 0, keyHeads > 0, inner == valueHeads * Self.dim, qkWidth == 2 * keyHeads * Self.dim, valueHeads % keyHeads == 0
        else { throw refuse("its linear attention has \(inner) values and \(qkWidth) queries and keys") }
        guard kvHeads > 0, heads > 0, heads % kvHeads == 0, indexHeads == 4,
            let group = [6, 8].first(where: { heads / kvHeads % $0 == 0 })
        else { throw refuse("its attention has \(heads) heads, \(kvHeads) key/value heads and \(indexHeads) indexer heads") }
        (self.heads, self.kvHeads, self.indexHeads, self.valueHeads, self.keyHeads) = (heads, kvHeads, indexHeads, valueHeads, keyHeads)
        headGroup = group
        /// The GPU does not check bounds: every matrix must have the size its kernels are given.
        func sized(_ m: Matrix, _ outputs: Int, _ width: Int) throws -> Matrix {
            guard m.outputs == outputs, m.width == width else {
                throw refuse("\(m.name) is \(m.outputs) x \(m.width), not \(outputs) x \(width)")
            }
            return m
        }
        /// `name`, or rows `first ..< first + count` of the tensor of `total` rows real GGUFs merge it into.
        var merged: [String: Matrix] = [:]
        func part(_ name: String, of whole: String, first: Int, count: Int, total: Int, width: Int) throws -> Matrix {
            guard weights.tensor([name + ".weight"]) == nil else { return try sized(weights.matrix(name + ".weight"), count, width) }
            let m = try merged[whole] ?? sized(weights.matrix(whole + ".weight"), total, width)
            merged[whole] = m
            let (block, bytes) = GGUFQuant.sizes[m.type]!
            return Matrix(
                buffer: m.buffer, offset: m.offset + first * (m.width / block * bytes), type: m.type, width: m.width, outputs: count,
                name: name)
        }
        let wide = Self.streams * h
        func hc(_ prefix: String, inject: Bool = true) throws -> HC {
            func half(_ name: String, _ first: Int, _ count: Int) throws -> Matrix {
                try part(
                    prefix + name, of: prefix + "_down_inject", first: first, count: count, total: lowRank + Self.streams, width: wide)
            }
            return HC(
                norm: try weights.floatBuffer(prefix + "_norm.weight", count: wide), down: try half("_down", 0, lowRank),
                up: try sized(weights.matrix(prefix + "_up.weight"), wide, lowRank),
                inject: inject ? try half("_inject", lowRank, Self.streams) : nil)
        }
        var layers: [Layer] = []
        for l in 0..<geo.layers {
            let b = "blk.\(l)."
            func m(_ name: String, _ outputs: Int, _ width: Int) throws -> Matrix {
                try sized(weights.matrix(b + name + ".weight"), outputs, width)
            }
            func f(_ name: String, _ count: Int) throws -> MTLBuffer { try weights.floatBuffer(b + name, count: count) }
            var gdn: GDN?
            var qsa: QSA?
            if geo.mixers[l] == .recurrent {
                func projection(_ name: String, _ first: Int, _ count: Int) throws -> Matrix {
                    try part(b + name, of: b + "attn_qkv_gate", first: first, count: count, total: convWidth + inner, width: h)
                }
                func rate(_ name: String, _ first: Int) throws -> Matrix {
                    try part(b + name, of: b + "ssm_beta_alpha", first: first, count: valueHeads, total: 2 * valueHeads, width: h)
                }
                gdn = GDN(
                    qkv: try projection("attn_qkv", 0, convWidth), gate: try projection("attn_gate", convWidth, inner),
                    alpha: try rate("ssm_alpha", valueHeads), beta: try rate("ssm_beta", 0), out: try m("ssm_out", h, inner),
                    conv: try f("ssm_conv1d.weight", 4 * convWidth), dtBias: try f("ssm_dt.bias", valueHeads),
                    a: try f("ssm_a", valueHeads), norm: try f("ssm_norm.weight", Self.dim))
            } else {
                qsa = QSA(
                    q: try m("attn_q", 2 * heads * Self.headDim, h), k: try m("attn_k", kvHeads * Self.headDim, h),
                    v: try m("attn_v", kvHeads * Self.headDim, h), out: try m("attn_output", h, heads * Self.headDim),
                    indexQ: try m("indexer.q_proj", indexHeads * Self.indexDim, h), indexK: try m("indexer.k_proj", Self.indexDim, h),
                    qNorm: try f("attn_q_norm.weight", Self.headDim), kNorm: try f("attn_k_norm.weight", Self.headDim),
                    indexQNorm: try f("indexer.q_norm.weight", Self.indexDim), indexKNorm: try f("indexer.k_norm.weight", Self.indexDim))
            }
            let shared = try rows(b + "ffn_up_shexp.weight")
            layers.append(
                Layer(
                    attnHC: try hc(b + "hc_attn"), ffnHC: try hc(b + "hc_ffn"), gdn: gdn, qsa: qsa,
                    router: try m("ffn_gate_inp", geo.experts, h), sharedGate: try m("ffn_gate_inp_shexp", 1, h),
                    shared: FFN(
                        gate: try m("ffn_gate_shexp", shared, h), up: try m("ffn_up_shexp", shared, h),
                        down: try m("ffn_down_shexp", h, shared))))
        }
        self.layers = layers
        func constants(_ key: String) throws -> [Int64] {
            guard let values = weights.gguf.metadata["qwen4exp.ple." + key]?.integers else { throw refuse("no qwen4exp.ple.\(key)") }
            return values
        }
        ple = PLE(
            table: try weights.rows("per_layer_token_embd.weight"), key: try sized(weights.matrix("blk.1.ple_key.weight"), wide, h),
            value: try sized(weights.matrix("blk.1.ple_value.weight"), h, h),
            normKey: try weights.floatBuffer("blk.1.ple_norm_key.weight", count: wide),
            normQuery: try weights.floatBuffer("blk.1.ple_norm_query.weight", count: wide),
            normConv: try weights.floatBuffer("blk.1.ple_norm_conv.weight", count: wide),
            conv: try weights.floatBuffer("blk.1.ple_conv1d.weight", count: 4 * wide),
            multipliers: try constants("layer_multipliers"), offsets: try constants("head_offsets"),
            sizes: try constants("head_vocab_sizes"))
        let table = Int64(ple.table.outputs)
        guard ple.multipliers.count == 3, ple.sizes.count == ple.offsets.count, ple.sizes.count % 2 == 0,
            ple.sizes.count * ple.table.width == h,
            zip(ple.sizes, ple.offsets).allSatisfy({ $0 > 0 && $0 <= table && $1 >= 0 && $1 <= table - $0 })
        else { throw refuse("its n-gram table of \(table) rows of \(ple.table.width) does not match its heads") }
        embed = try weights.rows("token_embd.weight")
        output = try sized(weights.matrix("output.weight"), geo.vocab, h)
        guard embed.width == h, embed.outputs == geo.vocab else { throw refuse("token_embd.weight is \(embed.outputs) x \(embed.width)") }
        mixer = try hc("output_hc", inject: false)
        grouped = weights.gguf.metadata["origami.grouped_value_heads"] != nil || !weights.substitutes.isEmpty
        var theta: Float = 10_000_000
        if case .float(let base)? = weights.gguf.metadata["qwen4exp.rope.freq_base"] { theta = Float(base) }
        ropeFrequencies = try weights.buffer((0..<Self.ropeDims / 2).map { powf(theta, -Float($0 * 2) / Float(Self.ropeDims)) })
        indexWeight = try weights.buffer([Float](repeating: 1 / Float(Self.indexDim).squareRoot(), count: 4 * 256))
        try super.init(weights: weights, context: context)
        contextFolder = contextFile?(positionStateBytes(at: contextLimit))
        lendsState = expertBudget == nil && contextFolder == nil
        try reset()
        stateBytes = UInt64(stateParts(at: 0).reduce(0) { $0 + $1.bytes }) + positionStateBytes(at: contextLimit)
        // A prompt row's working floats: the streams, its embedding and n-gram rows, the reads, both halves' outputs, the
        // router's logits.
        slicePrompts(rowBytes: 4 * (12 * hidden + geo.experts))
        let free = try makeExperts(budget: expertBudget, memoryLimit: memoryLimit, ledger: ledger)
        log(
            "\(geo.family.displayName): \(geo.layers) layers, \(OrigamiPlan.gigabytes(UInt64(weights.residentBytes))) resident "
                + "(\(OrigamiPlan.gigabytes(UInt64(weights.wiredBytes))) wired), \(experts.slotCount) expert slots of \(experts.slotSizes)"
                + " (\(OrigamiPlan.gigabytes(UInt64(experts.poolBytes)))); \(OrigamiPlan.gigabytes(free)) was free")
    }

    /// Clears the conversation (the per-position buffers are allocated once, for `stateCapacity` positions).
    package func reset() throws {
        resetPosition()
        remember([])
        if pleState == nil { pleState = try zeros(9 * Self.streams * hidden) }
        for l in layers.indices where layers[l].gdn != nil && gdnState[l] == nil {
            gdnState[l] = try zeros(valueHeads * dim * dim)
            convState[l] = try zeros(3 * convWidth)
        }
        for l in layers.indices where layers[l].qsa != nil && rawTail[l] == nil { rawTail[l] = try zeros(3 * indexDim) }
        for b in [gdnState, convState, rawTail].flatMap(\.values) + [pleState!] { memset(b.contents(), 0, b.length) }
        if keys.isEmpty { try allocatePositionState(stateCapacity) }
    }
    /// Floats of one attention layer's keys (as many values) and pooled index keys for `capacity` positions.
    private func positionCounts(_ capacity: Int) -> (rows: Int, pooled: Int) {
        (capacity * kvHeads * headDim / 2, (capacity + 3) / 4 * indexDim)
    }
    override package func positionStateBytes(at capacity: Int) -> UInt64 {
        guard contextFolder == nil || countsFileState else { return 0 }
        let counts = positionCounts(capacity)
        return UInt64(layers.filter { $0.qsa != nil }.count * (2 * max(16, counts.rows * 4) + max(16, counts.pooled * 4)))
    }
    override package func allocatePositionState(_ capacity: Int, grow: (MTLBuffer?, Int) throws -> MTLBuffer) throws {
        let counts = positionCounts(capacity)
        var next = (keys: keys, values: values, pooled: pooled)
        for l in layers.indices where layers[l].qsa != nil {
            next.keys[l] = try grow(keys[l], counts.rows)
            next.values[l] = try grow(values[l], counts.rows)
            next.pooled[l] = try grow(pooled[l], counts.pooled)
        }
        (keys, values, pooled) = next
    }
    override package func stateParts(at position: Int) -> [(buffer: MTLBuffer, bytes: Int)] {
        stateLock.lock()
        defer { stateLock.unlock() }
        return [(pleState!, pleState!.length)]
            + layers.indices.flatMap { l -> [(buffer: MTLBuffer, bytes: Int)] in
                if layers[l].gdn != nil { return [(gdnState[l]!, gdnState[l]!.length), (convState[l]!, convState[l]!.length)] }
                // The unfinished block's raw index keys are running state, whole; finished blocks are only appended.
                let row = 2 * kvHeads * headDim
                return [
                    (keys[l]!, position * row), (values[l]!, position * row), (pooled[l]!, position / 4 * indexDim * 4),
                    (rawTail[l]!, rawTail[l]!.length),
                ]
            }
    }
    /// The last two tokens feed the n-gram table's look-back.
    package func restored(_ tokens: [Int]) {
        restorePosition(tokens.count)
        remember(tokens)
    }
    private func remember(_ tokens: [Int]) {
        history = Array(([Self.textEnd, Self.textEnd] + tokens.suffix(2).map(ngramToken)).suffix(2))
    }
    /// A token as the n-gram table hashes it: an image's as `<|image_pad|>`, whatever number holds its place in the prompt.
    private func ngramToken(_ token: Int) -> Int64 { token >= embed.outputs ? Self.imagePad : Int64(token) }

    /// The n-gram table's rows of the last `count` tokens of `history`, a token's heads side by side: the first half hash it
    /// with the token before, the others also with the one before that, wrapping; nothing at or before a text's end is seen.
    package static func ngramRows(_ history: [Int64], count: Int, sizes: [Int64], offsets: [Int64], multipliers: [Int64]) -> [Int] {
        var ids: [Int] = []
        ids.reserveCapacity(count * sizes.count)
        var start = 0
        for (at, token) in history.enumerated() {
            if at >= history.count - count {
                var mixed = token &* multipliers[0]
                for back in 1...2 {
                    mixed ^= (at - start >= back ? history[at - back] : textEnd) &* multipliers[back]
                    let half = sizes.count / 2
                    for head in (back - 1) * half..<back * half {
                        let rest = mixed % sizes[head]
                        ids.append(Int((rest < 0 ? rest + sizes[head] : rest) + offsets[head]))
                    }
                }
            }
            if token == textEnd { start = at + 1 }
        }
        return ids
    }

    /// The rows of the prompt's image spans from the vision tower, each from the position its span starts at; set for a
    /// prompt's read and emptied after it.
    package var imageSpans: [(start: Int, rows: [Float])] = []
    /// Where the conversation's images are, for the rotary positions of their tokens and of every token after them. Unlike
    /// `imageSpans` it must stay set for the reply: set it (nil without images) for each request, before its prompt is read.
    package var positionMap: RoPEPositionMap?

    package func forward(_ tokens: [Int]) throws -> [Float] {
        guard !tokens.isEmpty else { throw EngineError("Nothing to run") }
        guard position + tokens.count <= contextLimit else {
            throw EngineError(
                "The conversation needs \(position + tokens.count) tokens; the context holds \(contextLimit)", code: "context_exceeded")
        }
        return try forwardPass(rows: tokens.count) { try run(tokens) }
    }

    private func run(_ tokens: [Int]) throws -> [Float] {
        let n = tokens.count
        let h = hidden
        let x = try work("streams", n * 4 * h)
        let embedded = try work("embedded", n * h)
        let e = embedded.contents().bindMemory(to: Float.self, capacity: n * h)
        var wanted: [(row: Int, out: UnsafeMutablePointer<Float>)] = []
        for (i, token) in tokens.enumerated() {
            let (row, at) = (e + i * h, position + i)
            // An image's token (one of the map's, or any above the vocabulary) takes the vision tower's row.
            if token >= embed.outputs || positionMap?.images.contains(where: { at >= $0.start && at < $0.start + $0.count }) == true {
                guard let span = imageSpans.first(where: { at >= $0.start && at < $0.start + $0.rows.count / h }) else {
                    throw EngineError("An image was read before it was encoded")
                }
                span.rows.withUnsafeBufferPointer { row.update(from: $0.baseAddress! + (at - span.start) * h, count: h) }
                continue
            }
            guard token >= 0 else { throw EngineError("Token \(token) is outside the vocabulary") }
            wanted.append((token, row))
        }
        if let read = weights.substituteRows["token_embd.weight"] {
            for (token, row) in wanted { try read(token, row) }
        } else {
            try weights.rows(embed, wanted)
        }
        // Rotary positions (time, height, width) from the first token of the block these rows start in.
        let first = position - position % 4
        let axes = try work("positions", (n + 3) * 3).contents().bindMemory(to: Int32.self, capacity: (n + 3) * 3)
        for at in first..<position + n {
            let p = positionMap?.position(at) ?? (t: at, h: at, w: at)
            (axes[(at - first) * 3], axes[(at - first) * 3 + 1], axes[(at - first) * 3 + 2]) = (Int32(p.t), Int32(p.h), Int32(p.w))
        }
        let window = history + tokens.map(ngramToken)
        let ids = Self.ngramRows(window, count: n, sizes: ple.sizes, offsets: ple.offsets, multipliers: ple.multipliers)
        let rows = try work("ple-rows", n * h).contents().bindMemory(to: Float.self, capacity: n * h)
        // 16 scattered rows a token: read by several threads at once while layer 0 is encoded and runs.
        let rowRead = RowRead()
        rowRead.start(
            try weights.file(ple.table.tensor.file), ple.table, ids, into: rows,
            reader: weights.substituteRows["per_layer_token_embd.weight"])
        defer { rowRead.done.wait() }
        let (grid, group) = grid2(h, n)
        try kernels.dispatch(
            encoder, "nc_hc_init", [Ref(embedded), Ref(x)], ints: [Int32(h), Int32(n), 4], floats: Array(repeating: 0, count: 20),
            grid: grid, group: group)
        let cur = try work("mix-in", n * h)
        let gates = try work("gates", n * 4)
        // Fused decode: the attention read's norm, made with the injection before it.
        let fused = n == 1 && Self.fused
        var attnNorm: MTLBuffer?
        for (l, layer) in layers.enumerated() {
            if n > 1 { layerProgress?(Double(l) / Double(layers.count)) }
            guard n == 1 || shouldContinue() else {
                try flush(wait: true)
                throw EngineError("Cancelled", code: "cancelled")
            }
            step = "layer \(l) \(layer.gdn != nil ? "GDN" : "QSA") rows \(position)+\(n)"
            if l == 1 {
                attnNorm = nil  // PLE adds to the streams after layer 0's injection
                rowRead.done.wait()
                if let error = rowRead.error { throw error }
            }
            if l == 1 { try chunked(n) { first, rows in try pleStep(x, first: first, rows: rows) } }
            let last = l + 1 == layers.count
            var ffnNorm: MTLBuffer?
            var guessNorm: MTLBuffer?
            try chunked(n) { first, rows in
                let input = Ref(cur, first * h * 4)
                let mixed = Ref(try work("mix-out", rows * h))
                try hyper(layer.attnHC, x, first: first, rows: rows, into: input, gates: gates, normed: attnNorm)
                try commitIfLong()
                if let gdn = layer.gdn {
                    try gdnMixer(gdn, layer: l, input: input, output: mixed, rows: rows)
                } else if let qsa = layer.qsa {
                    try attend(qsa, layer: l, input: input, output: mixed, start: position + first, rows: rows)
                }
                if fused {
                    ffnNorm = try work("norm-ffn", 4 * h)
                    guessNorm = !last && guessesNext ? try work("norm-guess", 4 * h) : nil
                    try injectNorm(
                        x, gates: gates, update: mixed, norm: layer.ffnHC.norm, into: ffnNorm!,
                        and: guessNorm.map { (layers[l + 1].ffnHC.norm, $0) })
                } else {
                    try inject(x, first: first, rows: rows, gates: gates, update: mixed)
                }
            }
            step = "layer \(l) feed-forward rows \(position)+\(n)"
            try chunked(n) { first, rows in
                try hyper(layer.ffnHC, x, first: first, rows: rows, into: Ref(cur, first * h * 4), gates: gates, normed: ffnNorm)
                try mm(encoder, layer.sharedGate, Ref(cur, first * h * 4), Ref(try work("shared-gate", n), first * 4), rows: rows)
            }
            let routed = try work("routed-out", n * h)
            let shared = try work("shared-out", n * h)
            try kernels.dispatch(
                encoder, "fill_int", [Ref(routed)], ints: [Int32(n * h), 0], grid: MTLSize(width: (n * h + 255) / 256, height: 1, depth: 1),
                group: MTLSize(width: 256, height: 1, depth: 1))
            var guessIn: MTLBuffer?
            // Fused decode commits the router first: the next layer's guess then runs while the host wakes and picks.
            var behindRouter: (() throws -> Void)?
            if !last, n == 1 && guessesNext || guessesAhead(n) {
                let guess = try work("guess-in", n * h)
                let encodeGuess = { [self] in
                    try chunked(n) { first, rows in
                        try hyper(
                            layers[l + 1].ffnHC, x, first: first, rows: rows, into: Ref(guess, first * h * 4), gates: nil, normed: guessNorm
                        )
                    }
                }
                if fused, Self.guessesBehindRouter { behindRouter = encodeGuess } else { try encodeGuess() }
                guessIn = guess
            }
            try moe(
                layer: l, router: layer.router, bias: [], shared: layer.shared, input: cur, output: shared, rows: n,
                probability: { exp($0) }, normalize: true, scale: 1, sum: { $0 }, limit: 0,
                next: last ? nil : (l + 1, layers[l + 1].router, [], guessIn), keepRows: n > 1 && last ? n - 1..<n : nil,
                experts: (cur, routed), behindRouter: behindRouter)
            step = "layer \(l) injection"
            if fused {
                let norm = try work("norm-attn", 4 * h)
                try injectNorm(
                    x, gates: gates, update: Ref(routed), shared: (shared, try work("shared-gate", 1)),
                    norm: last ? mixer.norm : layers[l + 1].attnHC.norm,
                    into: norm)
                attnNorm = norm
                continue
            }
            try chunked(n) { first, rows in
                try inject(
                    x, first: first, rows: rows, gates: gates, update: Ref(routed, first * h * 4),
                    shared: (Ref(shared, first * h * 4), Ref(try work("shared-gate", n), first * 4)))
            }
            if n > 1 { try flush(wait: false) }
        }
        step = "head"
        let normed = try work("head-in", h)
        try hyper(mixer, x, first: n - 1, rows: 1, into: Ref(normed), gates: nil, normed: attnNorm)
        let logits = try head(normed, output: output, rows: 1)
        history = Array(window.suffix(2))
        return logits
    }

    /// One hyper-connection read of rows `first ..< first + rows` of the streams, and its four gates a row when asked.
    func hyper(_ m: HC, _ x: MTLBuffer, first: Int, rows: Int, into: Ref, gates: MTLBuffer?, normed: MTLBuffer? = nil) throws {
        let h = hidden
        let norm = try normed ?? work("hc-norm", rows * 4 * h)
        let down = try work("hc-down", rows * lowRank)
        let up = try work("hc-up", rows * 4 * h)
        if normed == nil { try groupNorm(Ref(x, first * 4 * h * 4), m.norm, Ref(norm), rows: rows) }
        try mm(encoder, m.down, Ref(norm), Ref(down), rows: rows)
        let injection = Ref(gates ?? down, gates == nil ? 0 : first * 16)
        if let inject = m.inject, gates != nil { try mm(encoder, inject, Ref(norm), injection, rows: rows) }
        try kernels.dispatch(
            encoder, "qw_hc_act", [Ref(down)], ints: [Int32(rows * lowRank)],
            grid: MTLSize(width: (rows * lowRank + 63) / 64, height: 1, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
        try mm(encoder, m.up, Ref(down), Ref(up), rows: rows)
        let (grid, group) = grid2(h, rows)
        try kernels.dispatch(
            encoder, "qw_hc_mix", [Ref(up), Ref(norm), injection, into], ints: [Int32(h), Int32(rows), gates == nil ? 0 : 1], grid: grid,
            group: group)
    }
    func groupNorm(_ x: Ref, _ w: MTLBuffer, _ y: Ref, rows: Int) throws {
        try kernels.dispatch(
            encoder, "qw_group_norm", [x, Ref(w), y], ints: [Int32(hidden), 4], floats: [Self.eps],
            grid: MTLSize(width: rows * 4, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
    }
    /// One row's `inject` and the norms its next reads start with (`qw_inject_norm`).
    func injectNorm(
        _ x: MTLBuffer, gates: MTLBuffer, update: Ref, shared: (MTLBuffer, MTLBuffer)? = nil, norm: MTLBuffer, into: MTLBuffer,
        and second: (norm: MTLBuffer, into: MTLBuffer)? = nil
    ) throws {
        try kernels.dispatch(
            encoder, "qw_inject_norm",
            [
                Ref(x), Ref(gates), update, shared.map { Ref($0.0) } ?? update, shared.map { Ref($0.1) } ?? update, Ref(norm), Ref(into),
                Ref(second?.norm ?? norm), Ref(second?.into ?? into),
            ], ints: [Int32(hidden), shared == nil ? 0 : 1, second == nil ? 0 : 1], floats: [Self.eps],
            grid: MTLSize(width: 4, height: 1, depth: 1), group: MTLSize(width: 512, height: 1, depth: 1))
    }
    func inject(_ x: MTLBuffer, first: Int, rows: Int, gates: MTLBuffer, update: Ref, shared: (Ref, Ref)? = nil) throws {
        let (grid, group) = grid2(hidden, rows)
        try kernels.dispatch(
            encoder, "qw_inject",
            [Ref(x, first * 4 * hidden * 4), Ref(gates, first * 16), update, shared?.0 ?? update, shared?.1 ?? update],
            ints: [Int32(hidden), Int32(rows), shared == nil ? 0 : 1], grid: grid, group: group)
    }
    private func each(_ name: String, _ refs: [Ref], _ count: Int) throws {
        try kernels.dispatch(
            encoder, name, refs, ints: [Int32(count)], grid: MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            group: MTLSize(width: 256, height: 1, depth: 1))
    }

    func gdnMixer(_ d: GDN, layer l: Int, input: Ref, output: Ref, rows: Int) throws {
        let raw = try work("gdn-raw", rows * convWidth)
        let c = try work("gdn-conv", rows * convWidth)
        let gate = try work("gdn-gate", rows * inner)
        let o = try work("gdn-o", rows * inner)
        let beta = try work("gdn-beta", rows * valueHeads)
        let alpha = try work("gdn-alpha", rows * valueHeads)
        try mm(encoder, d.qkv, input, Ref(raw), rows: rows)
        try commitIfLong()
        try mm(encoder, d.gate, input, Ref(gate), rows: rows)
        try mm(encoder, d.beta, input, Ref(beta), rows: rows)
        try mm(encoder, d.alpha, input, Ref(alpha), rows: rows)
        if rows == 1, Self.fused {
            try kernels.dispatch(
                encoder, "qw_gdn_conv", [Ref(raw), Ref(convState[l]!), Ref(d.conv), Ref(c)], ints: [Int32(convWidth), Int32(2 * keyHeads)],
                floats: [Self.eps], grid: MTLSize(width: convWidth / dim, height: 1, depth: 1),
                group: MTLSize(width: dim, height: 1, depth: 1))
            try kernels.dispatch(
                encoder, "qw_gdn_step",
                [Ref(c), Ref(alpha), Ref(beta), Ref(d.dtBias), Ref(d.a), Ref(gate), Ref(d.norm), Ref(gdnState[l]!), Ref(o)],
                ints: [grouped ? Int32(valueHeads / keyHeads) : 1, Int32(keyHeads), Int32(keyHeads * dim), Int32(qkWidth)],
                floats: [1 / Float(dim).squareRoot(), Self.eps],
                grid: MTLSize(width: valueHeads, height: 1, depth: 1), group: MTLSize(width: 1024, height: 1, depth: 1))
            return try mm(encoder, d.out, Ref(o), output, rows: 1)
        }
        try kernels.dispatch(
            encoder, "kda_conv", [Ref(raw), Ref(convState[l]!), Ref(d.conv), Ref(c)],
            ints: [Int32(convWidth), Int32(rows), Int32(convWidth)],
            grid: MTLSize(width: (convWidth + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        try kernels.dispatch(
            encoder, "qw_l2_norm", [Ref(c)], ints: [Int32(convWidth), Int32(2 * keyHeads), Int32(dim)], floats: [Self.eps],
            grid: MTLSize(width: 2 * keyHeads, height: rows, depth: 1), group: MTLSize(width: dim, height: 1, depth: 1))
        try each("sigmoid_inplace", [Ref(beta)], rows * valueHeads)
        try kernels.dispatch(
            encoder, "nc_gdp_decay", [Ref(alpha), Ref(d.dtBias), Ref(d.a)], ints: [Int32(valueHeads), Int32(rows * valueHeads)],
            floats: [0],
            grid: MTLSize(width: (rows * valueHeads + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        try commitIfLong()
        try kernels.dispatch(
            encoder, "qw_gdn_scan", [Ref(c), Ref(alpha), Ref(beta), Ref(gdnState[l]!), Ref(o)],
            ints: [
                Int32(valueHeads), Int32(rows), grouped ? Int32(valueHeads / keyHeads) : 1, Int32(keyHeads), Int32(convWidth),
                Int32(keyHeads * dim), Int32(qkWidth),
            ], floats: [1 / Float(dim).squareRoot()], grid: MTLSize(width: valueHeads * 4, height: 1, depth: 1),
            group: MTLSize(width: 256, height: 1, depth: 1))
        try kernels.dispatch(
            encoder, "kda_out", [Ref(o), Ref(d.norm), Ref(gate), Ref(o)], ints: [Int32(dim)], floats: [Self.eps],
            grid: MTLSize(width: rows * valueHeads, height: 1, depth: 1), group: MTLSize(width: dim, height: 1, depth: 1))
        try commitIfLong()
        try mm(encoder, d.out, Ref(o), output, rows: rows)
    }

    /// The rotary positions `run` wrote, from token `index` of the conversation.
    private func axes(from index: Int) throws -> Ref { Ref(try work("positions", 0), (index - position + position % 4) * 12) }
    func normRope(
        _ x: Ref, _ w: MTLBuffer, _ out: Ref, dim: Int, stride: Int, headStride: Int, heads: Int, start: Int, rows: Int, half: Bool
    ) throws {
        try kernels.dispatch(
            encoder, "qw_norm_rope", [x, Ref(w), Ref(ropeFrequencies), try axes(from: start), out],
            ints: [Int32(dim), Int32(stride), Int32(headStride), Int32(heads), Int32(Self.ropeDims), half ? 1 : 0], floats: [Self.eps],
            grid: MTLSize(width: heads, height: rows, depth: 1), group: MTLSize(width: dim, height: 1, depth: 1))
    }

    func attend(_ a: QSA, layer l: Int, input: Ref, output: Ref, start: Int, rows: Int) throws {
        let kvWidth = kvHeads * headDim
        let width = heads * headDim
        let qg = try work("att-qg", rows * 2 * width)
        let q = try work("att-q", rows * width)
        let kv = try work("att-kv", rows * kvWidth)
        try mm(encoder, a.q, input, Ref(qg), rows: rows)
        try normRope(
            Ref(qg), a.qNorm, Ref(q), dim: headDim, stride: 2 * width, headStride: 2 * headDim, heads: heads, start: start, rows: rows,
            half: false)
        try mm(encoder, a.k, input, Ref(kv), rows: rows)
        try normRope(
            Ref(kv), a.kNorm, Ref(keys[l]!, start * kvWidth * 2), dim: headDim, stride: kvWidth, headStride: headDim, heads: kvHeads,
            start: start,
            rows: rows, half: true)
        try mm(encoder, a.v, input, Ref(kv), rows: rows)
        try each("qw_to_bf16", [Ref(kv), Ref(values[l]!, start * kvWidth * 2)], rows * kvWidth)
        // The indexer's raw keys follow the unfinished block's; each block these rows complete is pooled.
        let raw = try work("idx-raw", (rows + 3) * indexDim)
        let tail = start % 4
        if tail > 0 {
            let (grid, group) = grid2(indexDim, tail)
            try kernels.dispatch(
                encoder, "copy_rows", [Ref(rawTail[l]!), Ref(raw)], ints: [Int32(indexDim), Int32(tail)], grid: grid, group: group)
        }
        try mm(encoder, a.indexK, input, Ref(raw, tail * indexDim * 4), rows: rows)
        let blocks = (tail + rows) / 4
        if blocks > 0 {
            try kernels.dispatch(
                encoder, "qw_pool", [Ref(raw), Ref(a.indexKNorm), Ref(ropeFrequencies), try axes(from: start - tail), Ref(pooled[l]!)],
                ints: [Int32(indexDim), Int32(start / 4), Int32(Self.ropeDims)], floats: [Self.eps],
                grid: MTLSize(width: blocks, height: 1, depth: 1),
                group: MTLSize(width: indexDim, height: 1, depth: 1))
        }
        let left = (tail + rows) % 4
        if left > 0 {
            let (grid, group) = grid2(indexDim, left)
            try kernels.dispatch(
                encoder, "copy_rows", [Ref(raw, blocks * 4 * indexDim * 4), Ref(rawTail[l]!)], ints: [Int32(indexDim), Int32(left)],
                grid: grid,
                group: group)
        }
        let end = start + rows
        let selected = min(Self.selectedLimit, end)
        let sel = try work("att-sel", rows * selected)
        if end <= 4 * Self.indexTop {
            try kernels.dispatch(
                encoder, "window_select", [Ref(sel)], ints: [Int32(selected), Int32(start)],
                grid: MTLSize(width: (selected + 63) / 64, height: rows, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
        } else {
            let qIn = try work("idx-qin", rows * indexHeads * indexDim)
            let iq = try work("idx-q", rows * indexHeads * indexDim)
            try mm(encoder, a.indexQ, input, Ref(qIn), rows: rows)
            try normRope(
                Ref(qIn), a.indexQNorm, Ref(iq), dim: indexDim, stride: indexHeads * indexDim, headStride: indexDim, heads: indexHeads,
                start: start,
                rows: rows, half: false)
            let entries = end / 4
            let scores = try work("idx-scores", rows * entries)
            try sliced(rows, perRow: 4 * Double(entries * indexHeads * indexDim) + 2560 * Double(entries)) { done, m in
                let s = Ref(scores, done * entries * 4)
                // A decode row takes index_scores (the same bits): the tile would compute sixteen.
                let one = rows == 1
                try kernels.dispatch(
                    encoder, one ? "index_scores" : "index_scores_tiled4",
                    [Ref(iq, done * indexHeads * indexDim * 4), Ref(pooled[l]!), Ref(indexWeight), s],
                    ints: [Int32(indexHeads), Int32(indexDim), Int32(entries), 4, Int32(start + done)] + (one ? [] : [Int32(m)]),
                    grid: one
                        ? MTLSize(width: (entries + 63) / 64, height: 1, depth: 1)
                        : MTLSize(width: (m + 15) / 16, height: (entries + 31) / 32, depth: 1),
                    group: MTLSize(width: one ? 64 : 256, height: 1, depth: 1))
                try kernels.dispatch(
                    encoder, "index_select", [s, Ref(sel, done * selected * 4)],
                    ints: [Int32(entries), 4, Int32(Self.indexTop), Int32(selected), Int32(start + done), 1, 4, 0, Int32(selected)],
                    grid: MTLSize(width: m, height: 1, depth: 1), group: MTLSize(width: 1024, height: 1, depth: 1))
            }
        }
        let scores = try work("att-scores", rows * heads * selected)
        let o = try work("att-o", rows * width)
        if rows == 1, Self.fused {
            encoded(Self.attendWork(heads: heads, selected: selected, dim: headDim))
            try kernels.dispatch(
                encoder, "qw_attend_step", [Ref(q), Ref(keys[l]!), Ref(values[l]!), Ref(sel), Ref(o)],
                ints: [Int32(heads), Int32(heads / kvHeads), Int32(headDim), Int32(selected)], floats: [1 / 16],
                grid: MTLSize(width: heads, height: 1, depth: 1), group: MTLSize(width: 1024, height: 1, depth: 1))
        } else {
            // A prompt's scores: all twelve heads of a key/value head in one thread, which reads each key once for them.
            let scoreGroup = heads / kvHeads == 12 && rows > 8 ? 12 : headGroup
            let variant = headGroup == 8 ? "_heads8" : ""
            try sliced(rows, perRow: Self.attendWork(heads: heads, selected: selected, dim: headDim)) { t, m in
                let s = Ref(scores, t * heads * selected * 4)
                let picked = Ref(sel, t * selected * 4)
                let ints = [Int32(heads), Int32(heads / kvHeads), Int32(headDim), Int32(selected)]
                try kernels.dispatch(
                    encoder, "qw_attend_scores" + (scoreGroup == 6 ? "" : "_heads\(scoreGroup)"),
                    [Ref(q, t * width * 4), Ref(keys[l]!), picked, s], ints: ints, floats: [1 / 16],
                    grid: MTLSize(width: (selected + 63) / 64, height: m, depth: heads / scoreGroup),
                    group: MTLSize(width: 64, height: 1, depth: 1))
                try kernels.dispatch(
                    encoder, "softmax_rows", [s, s], ints: [Int32(selected), 0, 1], grid: MTLSize(width: m * heads, height: 1, depth: 1),
                    group: MTLSize(width: 256, height: 1, depth: 1))
                try kernels.dispatch(
                    encoder, "qw_attend_values" + variant, [s, Ref(values[l]!), picked, Ref(o, t * width * 4)], ints: ints, floats: [1],
                    grid: MTLSize(width: 1, height: m, depth: heads / headGroup), group: MTLSize(width: 64, height: 1, depth: 1))
            }
        }
        let (grid, group) = grid2(width, rows)
        try kernels.dispatch(
            encoder, "qw_attn_gate", [Ref(o), Ref(qg)], ints: [Int32(heads), Int32(headDim), Int32(rows)], grid: grid, group: group)
        try mm(encoder, a.out, Ref(o), output, rows: rows)
    }

    /// Layer 1's n-gram embeddings added to the streams.
    private func pleStep(_ x: MTLBuffer, first: Int, rows: Int) throws {
        let h = hidden
        let w = 4 * h
        let embedding = Ref(try work("ple-rows", (first + rows) * h), first * h * 4)
        let key = try work("ple-key", rows * w)
        let value = try work("ple-value", rows * h)
        let query = try work("ple-query", rows * w)
        let gated = try work("ple-gated", rows * w)
        let full = try work("ple-full", (rows + 9) * w)
        let streams = Ref(x, first * w * 4)
        try mm(encoder, ple.key, embedding, Ref(key), rows: rows)
        try groupNorm(Ref(key), ple.normKey, Ref(key), rows: rows)
        try mm(encoder, ple.value, embedding, Ref(value), rows: rows)
        try groupNorm(streams, ple.normQuery, Ref(query), rows: rows)
        try kernels.dispatch(
            encoder, "qw_ple_gate", [Ref(key), Ref(query), Ref(value), Ref(gated)], ints: [Int32(h)],
            grid: MTLSize(width: rows * 4, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        let (copyGrid, copyGroup) = grid2(w, 9)
        try kernels.dispatch(encoder, "copy_rows", [Ref(pleState!), Ref(full)], ints: [Int32(w), 9], grid: copyGrid, group: copyGroup)
        try groupNorm(Ref(gated), ple.normConv, Ref(full, 9 * w * 4), rows: rows)
        let (grid, group) = grid2(w, rows)
        try kernels.dispatch(
            encoder, "qw_ple_conv", [Ref(full), Ref(ple.conv), Ref(gated), streams], ints: [Int32(w)], grid: grid, group: group)
        try kernels.dispatch(
            encoder, "copy_rows", [Ref(full, rows * w * 4), Ref(pleState!)], ints: [Int32(w), 9], grid: copyGrid, group: copyGroup)
    }
}
