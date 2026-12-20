import Foundation
import Metal

/// NemoChonk (Mistral 5 Nano and Flash, `nemochonk`) on Metal from a GGUF: three residual streams with fixed read, mix
/// and write weights; recurrent layers (a gated delta rule of three updates a token) and attention layers (one key/value
/// head, no rotary positions) whose keys are picked per row by an indexer; squared-ReLU dense, shared and routed experts,
/// the routed ones in a latent width, read on demand (`FamilyExperts`). Follows llama.cpp's nemochonk graph (MIT). A
/// prompt runs layer by layer over all its tokens, as `GLMModel` does; decode is the same code with one row.
package final class NemoChonkModel: FamilyRunner, FamilyVerifying, @unchecked Sendable {
    override package var attentionGroupLayers: [Int] { layers.indices.filter { layers[$0].attention != nil } }
    /// Read weights, the 3 × 3 mix (row o: the weights of each old stream in new stream o) and write weights.
    struct HC {
        let read, mix, write: [Float]
    }
    struct GDP {
        let q, k, v, gate, alpha, beta, out: FamilyWeights.Matrix
        let conv, dtBias, a, norm: MTLBuffer
    }
    struct Indexer {
        let qB, k, proj: FamilyWeights.Matrix
        let qNormW, qNormB, kNormW, kNormB: MTLBuffer
    }
    struct Attention {
        let q, k, v, out: FamilyWeights.Matrix
        let indexer: Indexer
    }
    struct MoE {
        let read: [Float]
        let norm: MTLBuffer
        let router, latentDown, latentUp: FamilyWeights.Matrix
        let bias: [Float]
        let routedNorm: MTLBuffer
        let shared: FFN
    }
    struct Layer {
        let attnNorm: MTLBuffer
        let hcAttn: HC
        let gdp: GDP?
        let attention: Attention?
        /// nil: the block has no feed-forward half.
        let ffnNorm: MTLBuffer?
        let hcFFN: HC?
        let dense: FFN?
        let moe: MoE?
    }

    static let streams = 3, steps = 3, keyDim = 128
    /// The fused small kernels (a stream write made by the next read, reads with their norms, the q/k/v conv and q/k norms
    /// in one dispatch each) and the staged recurrent scan: the same bits; off only to compare with the separate kernels in
    /// checks and benchmarks.
    nonisolated(unsafe) package static var fusesSmallKernels = true
    /// Rows up to which gdpMixer's conv is fused (its scratch grows by q and v widths a row).
    static let fusedConvRows = 8
    let layers: [Layer]
    let embed: FamilyWeights.Rows
    let output: FamilyWeights.Matrix
    let outputNorm: MTLBuffer
    let headRead: [Float]
    let eps: Float, normEps: Float, routedScale: Float, normTopK: Bool, decayMin: Float
    /// llama.cpp's relu_clamp for every squared ReLU of this family.
    let clamp: Float = 16
    let heads: Int, headDim: Int, indexHeads: Int, indexDim: Int, indexTop: Int
    let gdpHeads: Int, valueDim: Int, latent: Int
    // Conversation state.
    private var gdpState: [Int: MTLBuffer] = [:], convState: [Int: MTLBuffer] = [:]
    private var keys: [Int: MTLBuffer] = [:], values: [Int: MTLBuffer] = [:], indexKeys: [Int: MTLBuffer] = [:]
    /// `state_precision f16`: keys, values and indexer keys kept as half (llama.cpp's default cache type), half the bytes
    /// a position; read by the `_f16` kernels. Not exact: replies differ from f32's (the default).
    package let halfState: Bool
    /// Bytes of one per-position number.
    private var stateScalar: Int { halfState ? 2 : 4 }

    var qWidth: Int { gdpHeads * Self.keyDim }
    var kWidth: Int { Self.steps * gdpHeads * Self.keyDim }
    var vWidth: Int { Self.steps * gdpHeads * valueDim }
    /// One recurrent layer's state floats: the delta rule's and the conv's.
    var gdpStateCount: Int { gdpHeads * valueDim * Self.keyDim }
    var convStateCount: Int { 3 * (qWidth + kWidth + vWidth) }

    override package func scratchPlan(rows n: Int) -> [String: Int] {
        let c = min(n, chunk)
        let h = hidden
        let width = layers.flatMap { [$0.dense?.up.outputs, $0.moe?.shared.up.outputs].compactMap { $0 } }.max() ?? 0
        var plan = moeScratchPlan(rows: n, sharedWidth: width)
        let counts = [
            "streams": n * Self.streams * h, "embedded": n * h, "mix-in": n * h, "moe-in": n * h, "mix-out": n * h,
            "ffn-in": n * h, "ffn-out": n * h, "latent": n * latent, "latent-out": n * latent, "latent-up": c * h,
            "head-in": h, "logits": output.outputs,
        ]
        plan.merge(counts) { max($0, $1) }
        if verifiesRows {
            let recurrent = layers.filter { $0.gdp != nil }.count
            plan["head-in"] = n * h
            plan["logits"] = n * output.outputs
            plan["verify-gdp"] = recurrent * n * gdpStateCount
            plan["verify-conv"] = recurrent * n * convStateCount
        }
        if layers.contains(where: { $0.gdp != nil }) {
            let fused = n <= Self.fusedConvRows  // gdpMixer's fused conv
            plan["gdp-raw"] = c * (fused ? qWidth + kWidth + vWidth : kWidth)
            plan["gdp-q"] = c * (fused ? qWidth + kWidth : qWidth)
            plan["gdp-k"] = c * kWidth
            plan["gdp-v"] = c * vWidth
            plan["gdp-beta"] = c * Self.steps * gdpHeads
            plan["gdp-g"] = c * gdpHeads
            plan["gdp-o"] = c * gdpHeads * valueDim
            plan["gdp-gate"] = c * gdpHeads * valueDim
        }
        if layers.contains(where: { $0.attention != nil }) {
            plan["att-q"] = c * heads * headDim
            plan["att-o"] = c * heads * headDim
            plan["att-sel"] = c * indexTop
            plan["att-scores"] = c * heads * indexTop
            plan["idx-qin"] = c * h
            plan["idx-q"] = c * indexHeads * indexDim
            plan["idx-w"] = c * indexHeads
            plan["idx-scores"] = c * max(1, scratchPositionLimit(rows: n))
            if halfState {
                plan["att-k"] = c * headDim
                plan["att-v"] = c * headDim
                plan["idx-k"] = c * indexDim
            }
        }
        if guessRows(n) > 0 { plan["guess-in"] = guessRows(n) * h }
        if tapRows > 0 { plan["taps"] = tapLayers.count * min(n, tapRows) * h }
        return plan
    }

    /// `expertBudget` nil: the expert slots sized from the memory limit (`FamilyRunner.makeExperts`), held to `ledger`'s
    /// budget when the memory governor runs.
    package init(
        weights: FamilyWeights, expertBudget: UInt64?, memoryLimit: UInt64? = nil, context: Int,
        contextFile: ((UInt64) -> URL?)? = nil, ledger: MemoryLedger? = nil, halfState: Bool = false,
        log: (String) -> Void = { _ in }
    ) throws {
        self.halfState = halfState
        let geo = weights.geometry
        guard geo.family == .nemochonk, geo.hyperConnections == Self.streams else {
            throw EngineError("NemoChonkModel runs NemoChonk with three residual streams", code: "model_incompatible")
        }
        try weights.beginStartup(ledger: ledger)
        defer { weights.endStartup() }
        func value(_ key: String, _ fallback: Double) -> Double { geo.values[key] ?? fallback }
        let maxCount = ModelGeometry.countLimit
        eps = Float(value("rms_norm_eps", 1e-5))
        normEps = Float(value("layer_norm_eps", 1e-6))
        routedScale = Float(value("routed_scaling_factor", 1))
        normTopK = value("norm_topk_prob", 1) != 0
        decayMin = Float(value("ssm_decay_min", 0))
        heads = try geo.int("num_attention_heads", 32, 1...64)
        headDim = try geo.int("head_dim", 128, 4...4096)
        indexHeads = try geo.int("index_n_heads", 4, 1...1024)
        indexDim = try geo.int("index_head_dim", 128, 4...4096)
        indexTop = try geo.int("index_topk", 2048, 1...maxCount)
        gdpHeads = try geo.int("ssm_group_count", 24, 1...256)
        latent = geo.expertInput
        let inner = try geo.int("ssm_inner_size", 64 * gdpHeads, 1...maxCount)
        valueDim = inner / gdpHeads
        var bias = ""
        if case .string(let space)? = weights.gguf.metadata["nemochonk.router_bias_space"] { bias = space }
        guard try geo.int("ssm_state_size", 128, 1...4096) == Self.keyDim, try geo.int("ssm_conv_kernel", 4, 1...16) == 4,
            inner == valueDim * gdpHeads, valueDim % 32 == 0, valueDim <= Self.keyDim,
            try geo.int("ssm_time_step_rank", gdpHeads, 1...256) == gdpHeads,
            value("expert_gating_func", 2) == 2, geo.sharedExperts == 1, headDim % 4 == 0, indexDim % 4 == 0,
            value("v_head_dim", Double(headDim)) == Double(headDim), latent > 0, ["score", "logit"].contains(bias)
        else {
            throw EngineError(
                "This NemoChonk geometry has no kernels: state \(value("ssm_state_size", 0)), value dim \(valueDim), head dim \(headDim), "
                    + "router bias space \"\(bias)\"", code: "model_incompatible")
        }
        func hcValues(_ part: String, layer: Int) throws -> HC {
            HC(
                read: try weights.floats("blk.{L}.hc_\(part)_read.weight", layer: layer),
                mix: try weights.floats("blk.{L}.hc_\(part)_mix.weight", layer: layer),
                write: try weights.floats("blk.{L}.hc_\(part)_write.weight", layer: layer))
        }
        embed = try weights.rows("token_embd.weight")
        output = try weights.matrix("output.weight")
        outputNorm = try weights.floatBuffer("output_norm.weight", count: geo.hidden)
        headRead = try weights.floats("hc_head_read.weight")
        let expertWidths = geo.lists["expert_feed_forward_length"] ?? []
        var layers: [Layer] = []
        for l in 0..<geo.layers {
            func m(_ name: String) throws -> FamilyWeights.Matrix { try weights.matrix("blk.{L}.\(name).weight", layer: l) }
            func f(_ name: String, _ count: Int) throws -> MTLBuffer { try weights.floatBuffer("blk.{L}.\(name)", layer: l, count: count) }
            var gdp: GDP?
            var attention: Attention?
            if geo.mixers[l] == .recurrent {
                gdp = GDP(
                    q: try m("attn_q"), k: try m("attn_k"), v: try m("attn_v"), gate: try m("attn_gate"), alpha: try m("ssm_alpha"),
                    beta: try m("ssm_beta"), out: try m("attn_output"),
                    conv: try f("ssm_conv1d.weight", 4 * (gdpHeads * Self.keyDim + Self.steps * (gdpHeads * Self.keyDim + inner))),
                    dtBias: try f("ssm_dt.bias", gdpHeads), a: try f("ssm_a.weight", gdpHeads), norm: try f("ssm_norm.weight", inner))
            } else {
                attention = Attention(
                    q: try m("attn_q"), k: try m("attn_k"), v: try m("attn_v"), out: try m("attn_output"),
                    indexer: Indexer(
                        qB: try m("indexer.attn_q_b"), k: try m("indexer.attn_k"), proj: try m("indexer.proj"),
                        qNormW: try f("indexer.q_norm.weight", geo.hidden), qNormB: try f("indexer.q_norm.bias", geo.hidden),
                        kNormW: try f("indexer.k_norm.weight", indexDim), kNormB: try f("indexer.k_norm.bias", indexDim)))
            }
            let hasFFN = weights.tensor(["blk.{L}.ffn_norm.weight"], layer: l) != nil
            var moe: MoE?
            if geo.moe[l] {
                guard expertWidths.indices.contains(l), expertWidths[l] == geo.expertWidth else {
                    throw EngineError("NemoChonk's expert width differs between layers; the engine reads one", code: "model_incompatible")
                }
                moe = MoE(
                    read: try weights.floats("blk.{L}.hc_moe_read.weight", layer: l), norm: try f("ffn_pre_exp_norm.weight", geo.hidden),
                    router: try m("ffn_gate_inp"), latentDown: try m("ffn_latent_down"), latentUp: try m("ffn_latent_up"),
                    bias: try weights.floats("blk.{L}.exp_probs_b.bias", layer: l), routedNorm: try f("ffn_routed_norm.weight", latent),
                    shared: FFN(gate: nil, up: try m("ffn_up_shexp"), down: try m("ffn_down_shexp")))
            }
            layers.append(
                Layer(
                    attnNorm: try f("attn_norm.weight", geo.hidden), hcAttn: try hcValues("attn", layer: l), gdp: gdp, attention: attention,
                    ffnNorm: hasFFN ? try f("ffn_norm.weight", geo.hidden) : nil, hcFFN: hasFFN ? try hcValues("ffn", layer: l) : nil,
                    dense: hasFFN && moe == nil ? FFN(gate: nil, up: try m("ffn_up"), down: try m("ffn_down")) : nil, moe: moe))
        }
        let streams = Self.streams
        guard headRead.count == streams,
            layers.allSatisfy({ l in
                ([l.hcAttn] + (l.hcFFN.map { [$0] } ?? [])).allSatisfy {
                    $0.read.count == streams && $0.write.count == streams && $0.mix.count == streams * streams
                } && (l.moe.map { $0.read.count == streams && $0.bias.count == geo.experts } ?? true)
            })
        else { throw EngineError("This NemoChonk GGUF's stream weights do not match three streams", code: "model_incompatible") }
        self.layers = layers
        try super.init(weights: weights, context: context)
        routerBiasOnLogits = bias == "logit"
        let positionBytes = UInt64(positionCounts().reduce(0, +) * stateScalar)
        contextFolder = contextFile?(positionBytes)
        lendsState = expertBudget == nil && contextFolder == nil
        try reset()
        stateBytes = UInt64(stateParts(at: 0).reduce(0) { $0 + $1.bytes }) + positionStateBytes(at: contextLimit)
        // A prompt row's working floats: the streams, embedding, the two reads, mixer and FFN input and output, the
        // latent rows and router logits.
        slicePrompts(rowBytes: 4 * ((Self.streams + 6) * hidden + 2 * latent + geo.experts))
        let free = try makeExperts(budget: expertBudget, memoryLimit: memoryLimit, ledger: ledger)
        log(
            "NemoChonk: \(geo.layers) layers, \(OrigamiPlan.gigabytes(UInt64(weights.residentBytes))) resident "
                + "(\(OrigamiPlan.gigabytes(UInt64(weights.wiredBytes))) wired), \(experts.slotCount) expert slots of \(experts.slotSizes)"
                + " (\(OrigamiPlan.gigabytes(UInt64(experts.poolBytes)))); \(OrigamiPlan.gigabytes(free)) was free")
    }

    /// Per attention layer and position: its key, its value and its indexer key.
    private var positionWidth: Int { 2 * headDim + indexDim }
    private func positionCounts() -> [Int] { layers.compactMap(\.attention).map { _ in contextLimit * positionWidth } }

    /// Clears the conversation (the per-position buffers are allocated once, for `stateCapacity` positions).
    package func reset() throws {
        resetPosition()
        for l in 0..<g.layers where g.mixers[l] == .recurrent {
            if gdpState[l] == nil {
                gdpState[l] = try zeros(gdpStateCount)
                convState[l] = try zeros(convStateCount)
            } else {
                memset(gdpState[l]!.contents(), 0, gdpState[l]!.length)
                memset(convState[l]!.contents(), 0, convState[l]!.length)
            }
        }
        if keys.isEmpty { try allocatePositionState(stateCapacity) }
    }
    override package func positionStateBytes(at capacity: Int) -> UInt64 {
        guard contextFolder == nil else { return 0 }
        return UInt64(
            layers.filter { $0.attention != nil }.count
                * (2 * max(16, capacity * headDim * stateScalar) + max(16, capacity * indexDim * stateScalar)))
    }
    override package func allocatePositionState(_ capacity: Int, grow: (MTLBuffer?, Int) throws -> MTLBuffer) throws {
        var nextKeys = keys
        var nextValues = values
        var nextIndex = indexKeys
        for l in 0..<g.layers where g.mixers[l] != .recurrent {
            // `grow` counts floats: a half row is half as many (both widths are multiples of 4).
            nextKeys[l] = try grow(keys[l], capacity * headDim * stateScalar / 4)
            nextValues[l] = try grow(values[l], capacity * headDim * stateScalar / 4)
            nextIndex[l] = try grow(indexKeys[l], capacity * indexDim * stateScalar / 4)
        }
        keys = nextKeys
        values = nextValues
        indexKeys = nextIndex
    }
    override package func stateParts(at position: Int) -> [(buffer: MTLBuffer, bytes: Int)] {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (0..<g.layers).flatMap { l -> [(buffer: MTLBuffer, bytes: Int)] in
            if g.mixers[l] == .recurrent { return [(gdpState[l]!, gdpState[l]!.length), (convState[l]!, convState[l]!.length)] }
            let row = headDim * stateScalar
            return [(keys[l]!, position * row), (values[l]!, position * row), (indexKeys[l]!, position * indexDim * stateScalar)]
        }
    }
    package func restored(_ tokens: [Int]) { restorePosition(tokens.count) }

    // MARK: forward

    /// The rows of the prompt's image spans from the vision tower (`NemoChonkVisionEncoder.encode`), each from the
    /// position its span starts at; set for a prompt's read and emptied after it.
    package var imageSpans: [(start: Int, rows: [Float])] = []

    /// Runs `tokens` after the conversation so far and returns the logits after the last one.
    package func forward(_ tokens: [Int]) throws -> [Float] {
        guard !tokens.isEmpty else { throw EngineError("Nothing to run") }
        guard position + tokens.count <= contextLimit else {
            throw EngineError(
                "The conversation needs \(position + tokens.count) tokens; the context holds \(contextLimit)", code: "context_exceeded")
        }
        return try forwardPass(rows: tokens.count) { try run(tokens) }
    }

    /// Speculative verification: runs `tokens` (2 to 8) after the conversation and returns every row's logits, each with
    /// the bits `forward([token])` one at a time gives it (the same kernels a row, decode's grouped experts per row, every
    /// row's head; `NemoChonkVerify` checks it). Exact routing only. The state advances by all rows; `keepVerified` then
    /// keeps the first rows the caller accepts.
    package func verify(_ tokens: [Int]) throws -> [[Float]] {
        guard (2...8).contains(tokens.count), tokens.allSatisfy({ (0..<embed.outputs).contains($0) }) else {
            throw EngineError("A verify block takes 2 to 8 text tokens", code: "verify_unsupported")
        }
        guard routing.isExact else { throw EngineError("Verify blocks run at exact quality only", code: "verify_unsupported") }
        guard position + tokens.count <= contextLimit else {
            throw EngineError(
                "The conversation needs \(position + tokens.count) tokens; the context holds \(contextLimit)", code: "context_exceeded")
        }
        verifiesRows = true
        defer { verifiesRows = false }
        verifiedRows = 0
        let flat = try forwardPass(rows: tokens.count, generation: true) { try run(tokens) }
        verifiedRows = tokens.count
        let v = output.outputs
        return (0..<tokens.count).map { Array(flat[$0 * v..<($0 + 1) * v]) }
    }
    /// Keeps the first `rows` rows of the last `verify` (1 ... all of them): each recurrent layer's state becomes the one
    /// after that row (written by the verify step), and the conversation ends there.
    package func keepVerified(_ rows: Int) throws {
        let all = verifiedRows
        guard all > 0, (1...all).contains(rows) else { throw EngineError("Nothing verified to keep \(rows) rows of") }
        verifiedRows = 0
        guard rows < all else { return }
        let gdp = try work("verify-gdp", 0).contents()
        let conv = try work("verify-conv", 0).contents()
        stateLock.lock()
        defer { stateLock.unlock() }
        var recurrent = 0
        for l in layers.indices where layers[l].gdp != nil {
            let at = recurrent * all + rows - 1
            gdpState[l]!.contents().copyMemory(from: gdp + at * gdpStateCount * 4, byteCount: gdpStateCount * 4)
            convState[l]!.contents().copyMemory(from: conv + at * convStateCount * 4, byteCount: convStateCount * 4)
            recurrent += 1
        }
        restorePosition(position - all + rows)
    }
    /// The rows of the last `verify` that `keepVerified` may keep (0 once kept or after any other pass).
    private var verifiedRows = 0
    /// A drafter's taps (`FamilyDrafts`): after each pass, the head's read of the streams after each of `tapLayers`
    /// for the pass's last `tapRows` rows ([row][tap][hidden], the first row at position `first`); none when 0.
    package var tapLayers: [Int] = [], tapRows = 0
    package private(set) var taps: (first: Int, rows: Int, values: [Float]) = (0, 0, [])
    /// The token embedding's rows of `tokens` (text tokens), as a pass reads them.
    package func embeddingRows(_ tokens: [Int]) throws -> [Float] {
        var rows = [Float](repeating: 0, count: tokens.count * hidden)
        try rows.withUnsafeMutableBufferPointer { b in
            try weights.rows(embed, tokens.enumerated().map { ($0.element, b.baseAddress! + $0.offset * hidden) })
        }
        return rows
    }
    package var headMatrix: FamilyWeights.Matrix { output }

    private func run(_ tokens: [Int]) throws -> [Float] {
        let n = tokens.count
        let h = hidden
        let x = try work("streams", n * Self.streams * h)
        pendingWrite = nil  // an earlier pass's, left by a throw
        let embedded = try work("embedded", n * h)
        var wanted: [(row: Int, out: UnsafeMutablePointer<Float>)] = []
        for (i, token) in tokens.enumerated() {
            let row = embedded.contents().bindMemory(to: Float.self, capacity: n * h) + i * h
            // A token above the vocabulary is a position of an image's span (`NemoChonkImage`): its row is the tower's.
            if token >= embed.outputs {
                guard let span = imageSpans.first(where: { position + i >= $0.start && position + i < $0.start + $0.rows.count / h }) else {
                    throw EngineError("An image was read before it was encoded")
                }
                span.rows.withUnsafeBufferPointer { row.update(from: $0.baseAddress! + (position + i - span.start) * h, count: h) }
                continue
            }
            guard token >= 0 else { throw EngineError("Token \(token) is outside the vocabulary") }
            wanted.append((token, row))
        }
        try weights.rows(embed, wanted)
        try streamsKernel("nc_hc_init", Ref(embedded), Ref(x), rows: n)
        let cur = try work("mix-in", n * h)
        let routed = try work("moe-in", n * h)
        let mixed = try work("mix-out", n * h)
        for (l, layer) in layers.enumerated() {
            if n > 1 { layerProgress?(Double(l) / Double(layers.count)) }
            guard n == 1 || shouldContinue() else {
                try flush(wait: true)
                throw EngineError("Cancelled", code: "cancelled")
            }
            step = "layer \(l) \(layer.gdp != nil ? "GDP" : "attention") rows \(position)+\(n)"
            // Both reads of the block's input streams: the mixer's, and the routed experts' (their shortcut).
            try chunked(n) { first, rows in
                try read(
                    layer.hcAttn.read, streams: x, first: first, rows: rows, norm: layer.attnNorm, into: cur,
                    and: layer.moe.map { ($0.read, $0.norm, routed) })
            }
            // Decode: the routed experts' input is known before the mixer, so their router runs first and the missing
            // experts are read while the GPU runs the mixer (`demandsEarly`); `moe` routes again, to the same bits.
            var routedEarly: MTLCommandBuffer?
            if n == 1, !verifiesRows, Self.demandsEarly, routing.isExact, let moe = layer.moe {
                try mm(encoder, moe.router, Ref(routed), Ref(try work("router", g.experts)), rows: 1)
                routedEarly = try flush(wait: false)
            }
            try chunked(n) { first, rows in
                if let gdp = layer.gdp {
                    try gdpMixer(gdp, layer: l, input: Ref(cur, first * h * 4), output: Ref(mixed, first * h * 4), rows: rows)
                } else if let attention = layer.attention {
                    try attend(
                        attention, layer: l, input: Ref(cur, first * h * 4), output: Ref(mixed, first * h * 4), first: first, rows: rows)
                }
            }
            try write(layer.hcAttn, streams: x, update: mixed, rows: n)
            if let routedEarly, let moe = layer.moe {
                try flush(wait: false)
                try finish(routedEarly)
                demandEarly(layer: l, logits: try work("router", g.experts), bias: moe.bias, probability: { 1 / (1 + exp(-$0)) })
            }
            if let ffnNorm = layer.ffnNorm, let hcFFN = layer.hcFFN {
                step = "layer \(l) feed-forward rows \(position)+\(n)"
                let ffnIn = try work("ffn-in", n * h)
                let ffnOut = try work("ffn-out", n * h)
                try chunked(n) { first, rows in try read(hcFFN.read, streams: x, first: first, rows: rows, norm: ffnNorm, into: ffnIn) }
                if let dense = layer.dense {
                    try chunked(n) { first, rows in
                        try swigluFFN(dense, Ref(ffnIn, first * h * 4), Ref(ffnOut, first * h * 4), rows: rows, limit: clamp)
                    }
                } else if let moe = layer.moe {
                    try experts(moe, layer: l, streams: x, routed: routed, sharedInput: ffnIn, output: ffnOut, rows: n)
                }
                try write(hcFFN, streams: x, update: ffnOut, rows: n)
            }
            if tapRows > 0, let i = tapLayers.firstIndex(of: l) {
                try settleWrite()
                let m = min(n, tapRows)
                try streamsKernel(
                    "nc_hc_read", Ref(x, (n - m) * Self.streams * h * 4), Ref(try work("taps", tapLayers.count * m * h), i * m * h * 4),
                    rows: m, w: headRead)
            }
            if n > 1 { try flush(wait: false) }
        }
        step = "head"
        let headRows = verifiesRows ? n : 1
        let normed = try work("head-in", headRows * h)
        try read(headRead, streams: x, first: n - headRows, rows: headRows, norm: outputNorm, into: normed, at: 0)
        let logits = try head(normed, output: output, rows: headRows)
        if tapRows > 0 {
            // [tap][row][hidden] on the GPU, [row][tap][hidden] for the drafter.
            let m = min(n, tapRows)
            let count = tapLayers.count
            let p = try work("taps", count * m * h).contents().bindMemory(to: Float.self, capacity: count * m * h)
            var values = [Float](repeating: 0, count: count * m * h)
            for r in 0..<m {
                for i in 0..<count {
                    for c in 0..<h { values[(r * count + i) * h + c] = p[(i * m + r) * h + c] }
                }
            }
            taps = (position + n - m, m, values)
        }
        return logits
    }

    func streamsKernel(_ name: String, _ a: Ref, _ b: Ref, rows: Int, w: [Float] = [], u: [Float] = []) throws {
        let (grid, group) = grid2(hidden, rows)
        try kernels.dispatch(
            encoder, name, [a, b], ints: [Int32(hidden), Int32(rows), Int32(Self.streams)],
            floats: w + Array(repeating: 0, count: 16 - w.count) + u + Array(repeating: 0, count: 4 - u.count), grid: grid, group: group)
    }
    /// RMSNorm(sum_s w[s] streams[s]) of rows `first ..< first + rows` into `into` at row `at` (default `first`).
    /// With `and`, a second read and norm of the same rows into its own buffer (at `first`), in the same dispatch.
    func read(
        _ w: [Float], streams: MTLBuffer, first: Int, rows: Int, norm: MTLBuffer, into: MTLBuffer, at: Int? = nil,
        and second: (w: [Float], norm: MTLBuffer, into: MTLBuffer)? = nil
    ) throws {
        let h = hidden
        let target = Ref(into, (at ?? first) * h * 4)
        if Self.fusesSmallKernels {
            // A write left for this read is made in its dispatch when the read covers the written rows.
            let write = pendingWrite.flatMap { $0.streams === streams && first == 0 && rows == $0.rows ? $0 : nil }
            if write == nil { try settleWrite() }
            pendingWrite = nil
            func padded(_ v: [Float], _ count: Int = 4) -> [Float] { v + Array(repeating: 0, count: count - v.count) }
            try kernels.dispatch(
                encoder, "nc_hc_read_norm",
                [
                    Ref(streams, first * Self.streams * h * 4), Ref(norm), target, Ref(second?.norm ?? norm),
                    second.map { Ref($0.into, first * h * 4) } ?? target, Ref(write?.update ?? streams),
                ], ints: [Int32(h), Int32(Self.streams), second == nil ? 0 : 1, write == nil ? 0 : 1],
                floats: [eps] + padded(w) + padded(second?.w ?? []) + padded(write?.hc.mix ?? [], 16) + padded(write?.hc.write ?? []),
                grid: MTLSize(width: rows, height: 1, depth: 1),
                group: MTLSize(width: min(1024, max(32, (h + 31) / 32 * 32)), height: 1, depth: 1))
            return
        }
        if let second { try read(second.w, streams: streams, first: first, rows: rows, norm: second.norm, into: second.into) }
        try streamsKernel("nc_hc_read", Ref(streams, first * Self.streams * h * 4), target, rows: rows, w: w)
        try rms(encoder, target, norm, target, n: h, rows: rows, eps: eps)
    }
    /// With the fused kernels, left for the next read of the streams to make in its dispatch (`pendingWrite`).
    func write(_ hc: HC, streams: MTLBuffer, update: MTLBuffer, rows: Int) throws {
        try settleWrite()
        guard Self.fusesSmallKernels else {
            return try streamsKernel("nc_hc_write", Ref(streams), Ref(update), rows: rows, w: hc.mix, u: hc.write)
        }
        pendingWrite = (hc, streams, update, rows)
    }
    /// A stream write not yet made (`write`); every use of the streams other than `read` settles it first.
    private var pendingWrite: (hc: HC, streams: MTLBuffer, update: MTLBuffer, rows: Int)?
    func settleWrite() throws {
        guard let w = pendingWrite else { return }
        pendingWrite = nil
        try streamsKernel("nc_hc_write", Ref(w.streams), Ref(w.update), rows: w.rows, w: w.hc.mix, u: w.hc.write)
    }

    /// The routed experts in the latent width beside the shared expert: shared(ffnIn) + latentUp(RMSNorm(sum of experts on
    /// latentDown(routed))), into `output`.
    func experts(_ m: MoE, layer l: Int, streams x: MTLBuffer, routed: MTLBuffer, sharedInput: MTLBuffer, output: MTLBuffer, rows n: Int)
        throws
    {
        let h = hidden
        let low = try work("latent", n * latent)
        let sum = try work("latent-out", n * latent)
        try chunked(n) { first, rows in try mm(encoder, m.latentDown, Ref(routed, first * h * 4), Ref(low, first * latent * 4), rows: rows)
        }
        try kernels.dispatch(
            encoder, "fill_int", [Ref(sum)], ints: [Int32(n * latent), 0],
            grid: MTLSize(width: (n * latent + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        // The next MoE layer's experts are guessed from its own read and norm of these streams (one write early).
        let after = layers.indices.contains(l + 1) ? layers[l + 1].moe : nil
        var guessIn: MTLBuffer?
        if let after, n == 1 && guessesNext || guessesAhead(n) {
            let guess = try work("guess-in", n * h)
            try chunked(n) { first, rows in try read(after.read, streams: x, first: first, rows: rows, norm: after.norm, into: guess) }
            guessIn = guess
        }
        let last = l + 1 == layers.count
        var next = n > 1 && l + 2 == layers.count ? nil : after.map { (l + 1, $0.router, $0.bias, guessIn) }
        // A long call reads the first wave of the next MoE layer past layers without experts (`readsAcrossLayers`); for
        // these rows `moe` uses `next` for that read only. Not the last layer, which runs only the last row's experts.
        if after == nil, readsAcrossLayers, n >= readAheadRows,
            let ahead = layers.indices.dropFirst(l + 1).first(where: { layers[$0].moe != nil }), ahead + 1 < layers.count,
            let later = layers[ahead].moe
        {
            next = (ahead, later.router, later.bias, nil)
        }
        try moe(
            layer: l, router: m.router, bias: m.bias, shared: m.shared, input: routed, output: output, rows: n,
            probability: { 1 / (1 + exp(-$0)) }, normalize: normTopK, scale: routedScale, sum: { max($0, 6.103515625e-5) }, limit: clamp,
            next: next, keepRows: n > 1 && last && !verifiesRows ? n - 1..<n : nil, sharedInput: sharedInput, experts: (low, sum))
        let up = try work("latent-up", min(n, chunk) * h)
        try chunked(n) { first, rows in
            let s = Ref(sum, first * latent * 4)
            try rms(encoder, s, m.routedNorm, s, n: latent, rows: rows, eps: eps)
            try mm(encoder, m.latentUp, s, Ref(up), rows: rows)
            try kernels.dispatch(
                encoder, "nc_add", [Ref(up), Ref(output, first * h * 4)], ints: [Int32(rows * h)],
                grid: MTLSize(width: (rows * h + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    /// The recurrent mixer for `rows` rows: q, k and v (three of each a token) through the causal conv, the delta rule,
    /// then the gated, normed output.
    func gdpMixer(_ d: GDP, layer l: Int, input: Ref, output: Ref, rows: Int) throws {
        let state = convState[l]!
        // A verify block keeps each row's states (`keepVerified`): this layer's rows after the recurrent layers before it.
        let recurrent = layers[..<l].filter { $0.gdp != nil }.count
        let keepConv = verifiesRows ? Ref(try work("verify-conv", 0), recurrent * rows * convStateCount * 4) : nil
        // Decode: the three projections side by side in `raw` ([part][row][width]), one conv dispatch for all three, and k
        // right after q so one l2_norm_heads dispatch normalizes both.
        let fused = Self.fusesSmallKernels && keepConv == nil && rows <= Self.fusedConvRows
        let raw = try work("gdp-raw", rows * (fused ? qWidth + kWidth + vWidth : kWidth))
        let q = try work("gdp-q", rows * (fused ? qWidth + kWidth : qWidth))
        let k = fused ? Ref(q, rows * qWidth * 4) : Ref(try work("gdp-k", rows * kWidth))
        let v = try work("gdp-v", rows * vWidth)
        if fused {
            for (proj, at) in [(d.q, 0), (d.k, qWidth), (d.v, qWidth + kWidth)] {
                try mm(encoder, proj, input, Ref(raw, rows * at * 4), rows: rows)
            }
            try kernels.dispatch(
                encoder, "kda_conv3", [Ref(raw), Ref(state), Ref(d.conv), Ref(q), k, Ref(v)],
                ints: [Int32(qWidth), Int32(kWidth), Int32(vWidth), Int32(rows)],
                grid: MTLSize(width: (qWidth + kWidth + vWidth + 255) / 256, height: 1, depth: 1),
                group: MTLSize(width: 256, height: 1, depth: 1))
            try commitIfLong()
            try kernels.dispatch(
                encoder, "l2_norm_heads", [Ref(q)], ints: [Int32(Self.keyDim)], floats: [1e-6],
                grid: MTLSize(width: rows * gdpHeads + rows * Self.steps * gdpHeads, height: 1, depth: 1),
                group: MTLSize(width: Self.keyDim, height: 1, depth: 1))
        }
        var offset = 0
        for (proj, width, target) in fused ? [] : [(d.q, qWidth, Ref(q)), (d.k, kWidth, k), (d.v, vWidth, Ref(v))] {
            try mm(encoder, proj, input, Ref(raw), rows: rows)
            let refs = [Ref(raw), Ref(state, 3 * offset * 4), Ref(d.conv, offset * 16), target]
            let grid = MTLSize(width: (width + 255) / 256, height: 1, depth: 1)
            if let keep = keepConv {
                try kernels.dispatch(
                    encoder, "kda_conv_keep", refs + [Ref(keep.buffer, keep.offset + 3 * offset * 4)],
                    ints: [Int32(width), Int32(rows), Int32(width), Int32(convStateCount)], grid: grid,
                    group: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                try kernels.dispatch(
                    encoder, "kda_conv", refs, ints: [Int32(width), Int32(rows), Int32(width)], grid: grid,
                    group: MTLSize(width: 256, height: 1, depth: 1))
            }
            offset += width
            try commitIfLong()
        }
        for (buffer, count) in fused ? [] : [(Ref(q), rows * gdpHeads), (k, rows * Self.steps * gdpHeads)] {
            try kernels.dispatch(
                encoder, "l2_norm_heads", [buffer], ints: [Int32(Self.keyDim)], floats: [1e-6],
                grid: MTLSize(width: count, height: 1, depth: 1), group: MTLSize(width: Self.keyDim, height: 1, depth: 1))
        }
        let beta = try work("gdp-beta", rows * Self.steps * gdpHeads)
        try mm(encoder, d.beta, input, Ref(beta), rows: rows)
        try kernels.dispatch(
            encoder, "sigmoid_inplace", [Ref(beta)], ints: [Int32(rows * Self.steps * gdpHeads)],
            grid: MTLSize(width: (rows * Self.steps * gdpHeads + 255) / 256, height: 1, depth: 1),
            group: MTLSize(width: 256, height: 1, depth: 1))
        let g = try work("gdp-g", rows * gdpHeads)
        try mm(encoder, d.alpha, input, Ref(g), rows: rows)
        try kernels.dispatch(
            encoder, "nc_gdp_decay", [Ref(g), Ref(d.dtBias), Ref(d.a)], ints: [Int32(gdpHeads), Int32(rows * gdpHeads)], floats: [decayMin],
            grid: MTLSize(width: (rows * gdpHeads + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        let o = try work("gdp-o", rows * gdpHeads * valueDim)
        let scan = [Ref(q), k, Ref(v), Ref(g), Ref(beta), Ref(gdpState[l]!), Ref(o)]
        let scanGrid = MTLSize(width: gdpHeads * valueDim / 32, height: 1, depth: 1)
        if verifiesRows {
            try kernels.dispatch(
                encoder, "nc_gdp_scan_keep", scan + [Ref(try work("verify-gdp", 0), recurrent * rows * gdpStateCount * 4)],
                ints: [Int32(gdpHeads), Int32(rows), Int32(Self.steps), Int32(valueDim), Int32(gdpStateCount)],
                floats: [1 / Float(Self.keyDim).squareRoot()], grid: scanGrid, group: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            try kernels.dispatch(
                encoder, Self.fusesSmallKernels ? "nc_gdp_scan" : "nc_gdp_scan_unstaged", scan,
                ints: [Int32(gdpHeads), Int32(rows), Int32(Self.steps), Int32(valueDim)],
                floats: [1 / Float(Self.keyDim).squareRoot()], grid: scanGrid, group: MTLSize(width: 256, height: 1, depth: 1))
        }
        let gate = try work("gdp-gate", rows * gdpHeads * valueDim)
        try mm(encoder, d.gate, input, Ref(gate), rows: rows)
        try kernels.dispatch(
            encoder, "nc_gdp_out", [Ref(o), Ref(gate), Ref(d.norm)], ints: [Int32(valueDim), Int32(gdpHeads)], floats: [eps],
            grid: MTLSize(width: rows * gdpHeads, height: 1, depth: 1), group: MTLSize(width: valueDim, height: 1, depth: 1))
        try commitIfLong()
        try mm(encoder, d.out, Ref(o), output, rows: rows)
    }

    /// Attention of rows `first ..< first + rows` (positions `position + first …`) over their selected positions: all of
    /// them up to `indexTop`, else the indexer's top `indexTop`.
    func attend(_ a: Attention, layer l: Int, input: Ref, output: Ref, first: Int, rows: Int) throws {
        let start = position + first
        if verifiesRows, start < indexTop, start + rows > indexTop {
            // One row at a time sees all its positions up to `indexTop` of them and the indexer's picks after: so here.
            let m = indexTop - start
            try attend(a, layer: l, input: input, output: output, first: first, rows: m)
            let step = m * hidden * 4
            return try attend(
                a, layer: l, input: Ref(input.buffer, input.offset + step), output: Ref(output.buffer, output.offset + step),
                first: first + m, rows: rows - m)
        }
        let q = try work("att-q", rows * heads * headDim)
        try mm(encoder, a.q, input, Ref(q), rows: rows)
        let keyCache = keys[l]!
        let valueCache = values[l]!
        let indexCache = indexKeys[l]!
        let x = a.indexer
        // f32: the rows straight into the caches; f16: through scratch, then rounded to half there.
        let newK = try halfState ? Ref(work("att-k", rows * headDim)) : Ref(keyCache, start * headDim * 4)
        let newV = try halfState ? Ref(work("att-v", rows * headDim)) : Ref(valueCache, start * headDim * 4)
        let newKeys = try halfState ? Ref(work("idx-k", rows * indexDim)) : Ref(indexCache, start * indexDim * 4)
        try mm(encoder, a.k, input, newK, rows: rows)
        try mm(encoder, a.v, input, newV, rows: rows)
        try mm(encoder, x.k, input, newKeys, rows: rows)
        try kernels.dispatch(
            encoder, "layer_norm", [newKeys, Ref(x.kNormW), Ref(x.kNormB), newKeys], ints: [Int32(indexDim)], floats: [normEps],
            grid: MTLSize(width: rows, height: 1, depth: 1), group: MTLSize(width: min(1024, indexDim), height: 1, depth: 1))
        if halfState {
            for (from, cache, width) in [(newK, keyCache, headDim), (newV, valueCache, headDim), (newKeys, indexCache, indexDim)] {
                let n = rows * width
                try kernels.dispatch(
                    encoder, "floats_to_half", [from, Ref(cache, start * width * 2)], ints: [Int32(n)],
                    grid: MTLSize(width: (n + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        let sel = try work("att-sel", rows * indexTop)
        if start + rows <= indexTop {
            // Every row sees all its positions.
            try kernels.dispatch(
                encoder, "window_select", [Ref(sel)], ints: [Int32(indexTop), Int32(start)],
                grid: MTLSize(width: (indexTop + 63) / 64, height: rows, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
        } else {
            let qIn = try work("idx-qin", rows * hidden)
            try kernels.dispatch(
                encoder, "layer_norm", [input, Ref(x.qNormW), Ref(x.qNormB), Ref(qIn)], ints: [Int32(hidden)], floats: [normEps],
                grid: MTLSize(width: rows, height: 1, depth: 1), group: MTLSize(width: 1024, height: 1, depth: 1))
            let iq = try work("idx-q", rows * indexHeads * indexDim)
            let w = try work("idx-w", rows * indexHeads)
            try mm(encoder, x.qB, Ref(qIn), Ref(iq), rows: rows)
            try mm(encoder, x.proj, input, Ref(w), rows: rows)
            try kernels.dispatch(
                encoder, "scale_inplace", [Ref(w)], ints: [Int32(rows * indexHeads)],
                floats: [1 / Float(indexDim * indexHeads).squareRoot()],
                grid: MTLSize(width: (rows * indexHeads + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
            let entries = start + rows
            let scores = try work("idx-scores", rows * entries)
            let half = halfState ? "_f16" : ""
            // The tiled kernel gives index_scores' bits, each key read once for 16 rows; it ran about 9x faster at 100K
            // entries on an M2 Pro (about 2 `mm` multiply-adds of time per indexer multiply-add, counted as 4).
            let tiled = indexHeads == 4 && indexDim % 32 == 0
            let perRow =
                tiled
                ? 4 * Double(entries * indexHeads * indexDim) + 2560 * Double(entries)
                : Self.indexWork(entries: entries, heads: indexHeads, dim: indexDim)
            try sliced(rows, perRow: perRow) { done, m in
                let at = start + done
                let s = Ref(scores, done * entries * 4)
                let scoreRefs = [Ref(iq, done * indexHeads * indexDim * 4), Ref(indexCache), Ref(w, done * indexHeads * 4), s]
                if tiled {
                    try kernels.dispatch(
                        encoder, "index_scores_tiled4" + half, scoreRefs,
                        ints: [Int32(indexHeads), Int32(indexDim), Int32(entries), 1, Int32(at), Int32(m)],
                        grid: MTLSize(width: (m + 15) / 16, height: (entries + 31) / 32, depth: 1),
                        group: MTLSize(width: 256, height: 1, depth: 1))
                } else {
                    try kernels.dispatch(
                        encoder, "index_scores" + half, scoreRefs,
                        ints: [Int32(indexHeads), Int32(indexDim), Int32(entries), 1, Int32(at)],
                        grid: MTLSize(width: (entries + 63) / 64, height: m, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
                }
                try kernels.dispatch(
                    encoder, "index_select", [s, Ref(sel, done * indexTop * 4)],
                    ints: [Int32(entries), 1, Int32(indexTop), Int32(indexTop), Int32(at), 0, 1, 0, Int32(indexTop)],
                    grid: MTLSize(width: m, height: 1, depth: 1), group: MTLSize(width: 1024, height: 1, depth: 1))
            }
        }
        let scores = try work("att-scores", rows * heads * indexTop)
        let o = try work("att-o", rows * heads * headDim)
        let width = heads * headDim
        var batch = 0
        while batch < rows {
            let n = min(64, rows - batch)
            let eights = heads % 8 == 0
            let few = n <= 8
            let variant = (eights ? "_heads8" : few ? "_heads" : "") + (halfState ? "_f16" : "")
            let depth = eights ? heads / 8 : few ? heads : 1
            try sliced(n, perRow: Self.attendWork(heads: heads, selected: indexTop, dim: headDim)) { done, m in
                let t = batch + done
                let s = Ref(scores, t * heads * indexTop * 4)
                let picked = Ref(sel, t * indexTop * 4)
                try kernels.dispatch(
                    encoder, "attend_scores" + variant, [Ref(q, t * width * 4), Ref(keyCache), Ref(keyCache), picked, s],
                    ints: [Int32(heads), Int32(headDim), Int32(indexTop), Int32(width), Int32(headDim), 0, 0, Int32.max],
                    floats: [1 / Float(headDim).squareRoot()],
                    grid: MTLSize(width: (indexTop + 63) / 64, height: m, depth: depth), group: MTLSize(width: 64, height: 1, depth: 1))
                try kernels.dispatch(
                    encoder, "softmax_rows", [s, s], ints: [Int32(indexTop), 0, 1],
                    grid: MTLSize(width: m * heads, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
                try kernels.dispatch(
                    encoder, "attend_values" + variant, [s, Ref(valueCache), Ref(valueCache), picked, Ref(o, t * width * 4)],
                    ints: [Int32(heads), Int32(headDim), Int32(indexTop), 0, 0, Int32(width), Int32(headDim), Int32.max], floats: [0],
                    grid: MTLSize(width: ((eights ? headDim / 4 : headDim) + 63) / 64, height: m, depth: depth),
                    group: MTLSize(width: 64, height: 1, depth: 1))
                // A row that sees no more than `indexTop` positions selects them all.
                try addAttention(
                    scores: s, sel: picked, layer: l, heads: heads, selected: indexTop, rows: m, firstPosition: start + t,
                    minPosition: indexTop, picks: true, group: attentionGroupLayers.firstIndex(of: l))
            }
            batch += n
        }
        try mm(encoder, a.out, Ref(o), output, rows: rows)
    }
}
