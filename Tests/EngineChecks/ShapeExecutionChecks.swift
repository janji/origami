import Foundation
import OrigamiEngine

/// 3.3.6 track E: what the execution and state code sizes from `ModelLayout.shape`, at Flash (the numbers the literals
/// had) and at Qwen4-35B-A3B. Model-free: no GPU, no checkpoint.
private func shapeRequire(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
    guard try condition() else { throw EngineError(message) }
}

/// Every dense tensor one whole-schedule layer acquires, at both shapes. The 35B's numbers are read from its GGUF header
/// (unsloth Qwen4-35B-A3B UD-IQ4_XS, blocks 0 and 3; GGUF lists dimensions innermost first): token_embd (2048, 248320);
/// hc_attn_norm (8192); hc_attn_down_inject (8192, 260) = 256 down rows + 4 inject rows; hc_attn_up (256, 8192);
/// attn_qkv_gate (2048, 12288) = 8192 qkv + 4096 z; ssm_out (4096, 2048); ssm_beta_alpha (2048, 64) = b and a, 32 each;
/// ssm_conv1d (4, 8192); ssm_a, ssm_dt (32); ssm_norm (128); attn_q (2048, 8192); attn_k, attn_v (2048, 512);
/// attn_output (4096, 2048); indexer q_proj (2048, 512) + k_proj (2048, 128); attn_q_norm/k_norm (256), indexer norms
/// (128); ffn_gate_inp (2048, 256); ffn_*_shexp (2048, 512) and (512, 2048); ffn_gate_exps (2048, 512, 256),
/// ffn_down_exps (512, 2048, 256); ple_key (2048, 8192), ple_value (2048, 2048); per_layer_token_embd (128, 160003584).
func shapeWeightSpecsMatchCheckpoints() throws {
    defer { ModelLayout.use(.affine4Group64) }
    func specs(_ layer: Int) -> [String: [Int]] {
        let (raw, dense, constants) = ReferenceWeights.wholeLayerSpecs(layer: layer)
        var out: [String: [Int]] = [:]
        for (name, shape, _) in raw where name.hasSuffix(".weight") { out[String(name.split(separator: ".", maxSplits: 4).last!)] = shape }
        for (name, shape) in dense { out[String(name.split(separator: ".", maxSplits: 4).last!)] = shape }
        for (name, count) in constants { out[String(name.split(separator: ".", maxSplits: 4).last!)] = [count] }
        return out
    }
    // (hidden, wide, low rank, qkv, z/attention out, value heads, query+gate, router, shared, conv taps)
    for (shape, h, w, r, qkv, inner, vh, qg, experts, shared) in [
        (QwenShape.flash, 2560, 10240, 320, 10240, 6144, 48, 12288, 512, 640),
        (QwenShape.a3b35, 2048, 8192, 256, 8192, 4096, 32, 8192, 256, 512),
    ] {
        ModelLayout.use(.affine4Group64, shape: shape)
        let gdn = specs(0)
        let qsa = specs(3)
        let expected: [(String, [String: [Int]], [Int])] = [
            ("attn_hyper_connection.hc_norm.weight", gdn, [w]),
            ("attn_hyper_connection.input_mix_weight_down.weight", gdn, [r, w / 8]),
            ("attn_hyper_connection.input_mix_weight_up.weight", gdn, [w, r / 8]),
            ("attn_hyper_connection.block_inject_weight.weight", gdn, [4, w]),
            ("linear_attn.in_proj_qkv.weight", gdn, [qkv, h / 8]),
            ("linear_attn.in_proj_z.weight", gdn, [inner, h / 8]),
            ("linear_attn.out_proj.weight", gdn, [h, inner / 8]),
            ("linear_attn.in_proj_b.weight", gdn, [vh, h]),
            ("linear_attn.in_proj_a.weight", gdn, [vh, h]),
            ("linear_attn.conv1d.weight", gdn, [4 * qkv]),
            ("linear_attn.dt_bias", gdn, [vh]),
            ("linear_attn.A_log", gdn, [vh]),
            ("linear_attn.norm.weight", gdn, [128]),
            ("self_attn.q_proj.weight", qsa, [qg, h / 8]),
            ("self_attn.k_proj.weight", qsa, [512, h / 8]),
            ("self_attn.v_proj.weight", qsa, [512, h / 8]),
            ("self_attn.o_proj.weight", qsa, [h, inner / 8]),
            ("self_attn.indexer.index_qk_proj.weight", qsa, [640, h]),
            ("self_attn.q_norm.weight", qsa, [256]),
            ("self_attn.indexer.k_layernorm.weight", qsa, [128]),
            ("mlp.gate.weight", qsa, [experts, h]),
            ("mlp.shared_expert_gate.weight", qsa, [1, h]),
            ("mlp.shared_expert.gate_proj.weight", qsa, [shared, h / 8]),
            ("mlp.shared_expert.down_proj.weight", qsa, [h, shared / 8]),
        ]
        for (name, table, dims) in expected {
            try shapeRequire(table[name] == dims, "\(name) at hidden \(h): \(table[name] ?? []) is not \(dims)")
        }
        try shapeRequire(gdn["self_attn.q_proj.weight"] == nil && qsa["linear_attn.out_proj.weight"] == nil, "Layer kinds differ")
        // A routed expert's record: gate and up take hidden to the expert width, down takes it back.
        let format = ModelLayout.experts
        try shapeRequire(
            ExpertProjection.gate.width == h && ExpertProjection.gate.outputs == shape.expertWidth
                && ExpertProjection.down.width == shape.expertWidth && ExpertProjection.down.outputs == h
                && ExpertProjection.down.weightOffset == 2 * format.bytes(width: h, outputs: shape.expertWidth),
            "Expert record layout differs at hidden \(h)")
    }
    ModelLayout.use(.affine4Group64)
    try shapeRequire(ExpertProjection.up.weightOffset == 921_600, "Flash's expert record offsets changed")
    try shapeRequire(QwenShape.a3b35.pleRowBytes == 80 && QwenShape.a3b35.pleRows == 160_003_584, "35B PLE rows differ from its header")
}

/// Conversation state at Qwen4-35B-A3B: GDN and QSA layers, recurrent and convolution sizes, the saved sections and
/// the frontier image; a checkpoint captured at one shape round-trips there and is refused at the other. Flash's
/// numbers are the stored ones and must not move.
func shapeStateLayout() throws {
    defer { ModelLayout.use(.affine4Group64) }
    let flashSections = PersistentCheckpointStore.expectedSections(tokens: 256, hasLogits: true)
    try shapeRequire(
        flashSections.count == 3 + 36 * 2 + 12 * 4 + 1 && flashSections.reduce(UInt64(0)) { $0 + $1.2 } == 123_125_776
            && ConversationFrontierStore.imageBytes == 115_458_048 && ConversationFrontierStore.stagingSlotBytes == 3_207_168,
        "Flash's saved-state layout changed")
    try shapeRequire(
        try ConversationGeometry(context: 8192).arenaBytes == 8192 * 25_344 + 268_435_456
            && (try ConversationGeometry(context: 262_144, fileBacked: true).arenaBytes) == 262_144 * 768 + 268_435_456
            && (try MemoryLedger.sequenceStateBytes(inputTokens: 100, outputTokens: 28)) == 128 * 25_344 + 108 * 1_048_576,
        "Flash's key/value charges changed")
    let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 100_000_000)
    let hash = String(repeating: "a", count: 64)
    let identity = try CheckpointIdentity(
        modelSHA256: hash, tokenizerSHA256: hash, templateSHA256: hash, quantizationSHA256: hash, arithmeticEpoch: "shape")
    let flashState = try SequenceState(inputTokens: 1, outputTokens: 1, ledger: ledger, contextLimit: 2)
    let flashCheckpoint = try ModelCheckpoint.capture(state: flashState, consumedIDs: [], identity: identity, segments: [], ledger: ledger)

    ModelLayout.use(.affine4Group64, shape: .a3b35)
    let state = GDNState()
    try state.validate()
    try shapeRequire(state.recurrent.count == 32 * 128 * 128 && state.convolutionTail.count == 3 * 8192, "35B GDN state differs")
    let sections = PersistentCheckpointStore.expectedSections(tokens: 256, hasLogits: true)
    try shapeRequire(sections.count == 3 + 30 * 2 + 10 * 4 + 1, "35B saved sections: \(sections.count)")
    let sizes = Dictionary(uniqueKeysWithValues: sections.map { ($0.0, $0.2) })
    try shapeRequire(
        sizes["ple_convolution"] == 9 * 8192 * 2 && sizes["gdn.0.recurrent"] == 32 * 128 * 128 * 4 && sizes["gdn.0.tail"] == 3 * 8192 * 2
            && sizes["qsa.39.keys"] == 256 * 512 * 2 && sizes["gdn.40.recurrent"] == nil && sizes["qsa.43.keys"] == nil,
        "35B saved section sizes differ")
    try shapeRequire(
        ConversationFrontierStore.imageBytes == 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2)
            && (try ConversationGeometry(context: 8192).arenaBytes) == 8192 * (10 * 2048 + 640) + 268_435_456,
        "35B frontier image or arena differs")
    // The PLE convolution history (`PLEState`, Qwen/Layers) is Flash's [9][10240] until track K sizes it from the shape.
    func plain(_ state: SequenceState) -> SequenceState {
        if state.ple.convolution.count != 9 * 8192 { state.ple.convolution = [UInt16](repeating: 0, count: 9 * 8192) }
        return state
    }
    let source = plain(try SequenceState(inputTokens: 1, outputTokens: 1, ledger: ledger, contextLimit: 2))
    try source.validate()
    try shapeRequire(source.gdn.count == 30 && source.qsa.count == 10 && source.qsa[39] != nil, "35B sequence layers differ")
    let checkpoint = try ModelCheckpoint.capture(state: source, consumedIDs: [], identity: identity, segments: [], ledger: ledger)
    let target = plain(try SequenceState(inputTokens: 1, outputTokens: 1, ledger: ledger, contextLimit: 2))
    var refused = false
    do {
        _ = try flashCheckpoint.restore(
            into: target, expectedIdentity: identity, expectedSegments: [], expectedConsumedIDs: [], intent: .appendInput)
    } catch { refused = true }
    try shapeRequire(refused && target.valid && target.tokenCount == 0, "A Flash checkpoint was restored into a 35B state")
    _ = try checkpoint.restore(
        into: target, expectedIdentity: identity, expectedSegments: [], expectedConsumedIDs: [], intent: .appendInput)
    try target.validate()
    try shapeRequire(target.gdn[0]?.recurrent.count == 32 * 128 * 128, "35B checkpoint round trip differs")
}

/// Workspace and scope sizes, expert geometry and routing counts at Qwen4-35B-A3B; the key stride stays 512.
func shapeWorkspacesAndRouting() throws {
    defer { ModelLayout.use(.affine4Group64) }
    let flashScope = try WholePrefillScope.layout(tokens: 2048)
    let flashMoE = try PrefillMoEBudget.bytesForScope(tokens: 2048)
    try shapeRequire(
        flashScope?.sizes == [2048 * 10240 * 4, 2048 * 2560 * 4, 2048 * 16, 2048 * 40, 2048 * 2560 * 4, 2048 * 4, 2048 * 2560 * 4]
            && ExpertCache.layers == 48 && ExpertCache.expertsPerLayer == 512 && OrigamiPlan.maximumSlots == 48 * 512,
        "Flash's scope or expert geometry changed")
    ModelLayout.use(.affine4Group64, shape: .a3b35)
    let scope = try WholePrefillScope.layout(tokens: 2048)
    try shapeRequire(
        scope?.sizes == [2048 * 8192 * 4, 2048 * 2048 * 4, 2048 * 16, 2048 * 32, 2048 * 2048 * 4, 2048 * 4, 2048 * 2048 * 4]
            && (try PrefillMoEBudget.bytesForScope(tokens: 2048)) < flashMoE,
        "35B scope sizes differ")
    try shapeRequire(
        ExpertCache.layers == 40 && ExpertCache.expertsPerLayer == 512 && OrigamiPlan.maximumSlots == 40 * 256
            && ModelLayout.shape.servedContext == 1_048_576,
        "35B expert geometry or served context differs")
    let profile = RoutingProfile()
    for _ in 0..<5 { for layer in 0..<40 { profile.record(layer: layer, experts: [3, 200]) } }
    let ranking = profile.ranking(minimumTokens: 0) ?? []
    try shapeRequire(profile.tokens == 5, "35B tokens are not one window per layer: \(profile.tokens)")
    try shapeRequire(
        ranking.count == 40 * 256 && ranking.allSatisfy({ $0 / 512 < 40 && $0 % 512 < 256 })
            && Set(ranking.prefix(80)).contains(39 * 512 + 200),
        "35B ranking holds keys outside the model or misses counted ones")
    ModelLayout.use(.affine4Group64)
    try shapeRequire(RoutingProfile().ranking(minimumTokens: 0)?.count == 48 * 512, "Flash's ranking lost keys")
}
