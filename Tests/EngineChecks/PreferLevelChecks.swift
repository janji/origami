import Foundation
import Metal
import OrigamiEngine

private func require(_ ok: @autoclosure () throws -> Bool, _ what: @autoclosure () -> String) throws {
    if try !ok() { throw EngineError("Prefer level: " + what()) }
}

/// `prefer`: margin 0 selects as exact does, to the weight bits, whatever is in memory; a margin gives a close call to the
/// expert in memory and never a wide one, with the model's own weights; of the named levels only close has a margin.
func familyRoutingPrefer() throws {
    func select(_ probs: [Float], _ bias: [Float], _ dial: QualityDial, _ resident: Set<Int>?, logits: [Float]? = nil) -> [(
        expert: Int, weight: Float
    )] {
        FamilyRouting.select(
            probs: probs, bias: bias, k: 4, dial: dial, resident: resident, normalize: true, scale: 2.5, sum: { $0 + 1e-20 }, logits: logits
        )
    }
    let zero = QualityDial(preferMargin: 0)
    try require(zero.isExact && zero == .exact && !FamilyRouting.needsResidency(zero), "margin 0 is not exact")
    try require(
        QualityDial.levels.allSatisfy { ($0.dial.preferMargin != nil) == ($0.name == "close") }, "a level other than close has a margin")
    var random = SystemRandomNumberGenerator()
    for trial in 0..<500 {
        let probs = (0..<64).map { _ in Float.random(in: 0..<2, using: &random) }
        let bias = trial % 2 == 0 ? [] : (0..<64).map { _ in Float.random(in: -0.1..<0.1, using: &random) }
        let logits = trial % 3 == 0 ? probs.map { $0 * 3 - 2 } : nil
        let resident = Set((0..<64).filter { _ in Bool.random(using: &random) })
        let exact = select(probs, bias, .exact, nil, logits: logits)
        func same(_ other: [(expert: Int, weight: Float)]) -> Bool {
            other.elementsEqual(exact) { $0.expert == $1.expert && $0.weight.bitPattern == $1.weight.bitPattern }
        }
        try require(same(select(probs, bias, zero, resident, logits: logits)), "margin 0 differs from exact in trial \(trial)")
        // Nothing in memory, or everything: the margin moves no expert past another.
        let margin = QualityDial(preferMargin: 0.5)
        try require(same(select(probs, bias, margin, Set(0..<64), logits: logits)), "all in memory differs in trial \(trial)")
        // The largest margin takes the four best in memory, in exact's order among them.
        let most = select(probs, bias, QualityDial(preferMargin: 100), resident, logits: logits).map(\.expert)
        let scores = (0..<64).map { bias.isEmpty ? probs[$0] : (logits ?? probs)[$0] + bias[$0] }
        if resident.count >= 4 {
            try require(most == Array(resident.sorted { (scores[$0], $1) > (scores[$1], $0) }.prefix(4)), "margin 100 in trial \(trial)")
        }
    }
    // Scores 0.9, 0.7, 0.5, 0.45 are exact's; 0.4 is in memory, 0.45 and 0.5 are not.
    let probs: [Float] = [0.9, 0.5, 0.7, 0.45, 0.4, 0.1]
    let near = select(probs, [], QualityDial(preferMargin: 0.06), [0, 2, 4])
    try require(near.map(\.expert) == [0, 2, 1, 4], "a margin of 0.06 chose \(near)")
    let total: Float = 0.9 + 0.7 + 0.5 + 0.4
    try require(
        zip(near, [0.9, 0.7, 0.5, 0.4] as [Float]).allSatisfy { abs($0.weight - $1 / total * 2.5) < 1e-6 }, "weights \(near)")
    try require(
        select(probs, [], QualityDial(preferMargin: 0.04), [0, 2, 4]).map(\.expert) == [0, 2, 1, 3], "a margin of 0.04 took a wide call")

    let prefer = QualityDial(preferMargin: 0.5)
    try require(
        prefer.name == "prefer" && prefer.signature == "p0.5" && prefer != QualityDial(preferMargin: 0.25) && !prefer.isExact
            && prefer.step(after: [1, 2]) == prefer
            && ModelFamily.allCases.allSatisfy { prefer.offered(by: $0) == prefer && prefer.name($0) == "prefer" },
        "name \(prefer.name), signature \(prefer.signature)")
    try require(QualityDial.exact.name == "exact" && QualityDial(tailSkip: 0.2, preferMargin: 0.5).name == "custom", "names")
    let close = QualityDial(preferMargin: 0.1)
    try require(
        close.name == "close" && close.knobs["prefer_margin"] == "0.1" && QualityDial.exact.knobs["prefer_margin"] == nil
            && close.name(.deepseek) == "close" && close.offered(by: .qwen).isExact, "close: \(close.name), \(close.knobs)")
    try require(QualityDial.level("prefer") == nil && !QualityDial.offeredByModel.contains("prefer"), "the level is shown")
    try require(
        (try? prefer.validated()) == prefer && (try? QualityDial(preferMargin: -1).validated()) == nil
            && (try? QualityDial(preferMargin: 101).validated()) == nil, "range")
}

/// `origami_tune.prefer_margin` at the request boundary: absent, present, 0, out of range or of another type, beside a
/// named level and beside a switch that needs an exact reply.
func preferMarginRequestField() throws {
    func parse(_ tune: [String: Any]?, _ extra: [String: Any] = [:]) throws -> ServingRequest {
        var body: [String: Any] = ["messages": [["role": "user", "content": "hi"]], "max_tokens": 3]
        if let tune { body["origami_tune"] = tune }
        return try ServingRequest.parse(JSONSerialization.data(withJSONObject: body.merging(extra) { $1 }), contextTier: 8192)
    }
    func refusal(_ tune: [String: Any], _ extra: [String: Any] = [:]) -> String? {
        do { _ = try parse(tune, extra) } catch let failure as ServingFailure where failure.status == 400 {
            return failure.description
        } catch { return nil }
        return nil
    }
    let absent = try parse([:])
    try require(absent.quality.isExact && !absent.explicitMode && absent.tune?.preferMargin == nil, "no field: \(absent.quality)")
    // As the measurement sends it: forced along given tokens, at each of its margins.
    for margin in [0.5, 1.0, 2.0] {
        let request = try parse(
            ["prefer_margin": margin],
            ["origami_mode": "exact", "origami_teacher_tokens": [1, 2, 3], "temperature": 0, "reasoning_effort": "none"])
        try require(
            request.quality == QualityDial(preferMargin: margin) && request.explicitMode && request.teacherTokens == [1, 2, 3],
            "margin \(margin): \(request.quality)")
    }
    try require(try parse(["prefer_margin": 1]).quality == QualityDial(preferMargin: 1), "without a mode")
    let zero = try parse(["prefer_margin": 0])
    try require(zero.quality.isExact && zero.explicitMode, "margin 0: \(zero.quality)")
    for bad in [-0.1, 100.5, 1e300, true, "1", NSNull()] as [Any] {
        try require(refusal(["prefer_margin": bad])?.contains("origami_tune.prefer_margin must be") == true, "accepted \(bad)")
    }
    for level in ["close", "dynamic", "fast", "fastest"] {
        try require(refusal(["prefer_margin": 1], ["origami_mode": level])?.contains("origami_mode") == true, "accepted beside \(level)")
    }
    try require(refusal([:], ["origami_mode": "prefer"]) != nil, "the level is taken by name")
    for (key, value) in [
        ("gpu_keepalive", true), ("family_prefetch", false), ("family_prefetch_depth", 2), ("family_spin", true),
        ("family_prefill_slices", 2),
    ] as [(String, Any)] {
        try require(refusal(["prefer_margin": 1, key: value])?.contains("exact") == true, "accepted beside \(key)")
    }
    let tune = TuneOverrides(preferMargin: 0.5)
    try require(try TuneOverrides(json: tune.wire) == tune, "wire round trip")
}

/// Whole requests on each synthetic model, too few experts in memory: margin 0 gives exact's scores to the bit, a wide
/// margin other scores for fewer reads; its rows are continued by a request of the same margin only, a tool call is
/// exact from its opener on; the prompt's drive activity is among the request's counters.
func syntheticPreferReplies() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    for family in [ModelFamily.deepseek, .glm, .qwen] {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-prefer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(family, in: folder)), device: device)
        let routed = weights.gguf.tensors.values.filter { $0.name.contains("_exps.") }.reduce(0) { $0 + Int($1.length) }
        let tokenizer = try tinyFamilyTokenizer("{% for m in messages %}{{ m.content }}{% endfor %}", fillers: weights.geometry.vocab - 261)
        let forced = Array("a<tool_call>bc".utf8).map(Int.init)
        /// A new server's replies to `turns` (user text, forced reply, margin), each turn after the ones before it.
        func replies(_ turns: [(text: String, reply: [Int], margin: Double?)]) throws -> [GenerationStatistics] {
            try autoreleasepool {
                let model = try makeFamilyModel(weights, expertBudget: evictingBudget(family, routed), context: 4_096) { _ in }
                let backend = FamilyServingBackend(model: model, tokenizer: tokenizer, stops: [259], version: "check", fastAllowed: true)
                var messages: [[String: Any]] = []
                return try turns.map { turn in
                    messages.append(["role": "user", "content": turn.text])
                    var body: [String: Any] = [
                        "messages": messages, "max_tokens": turn.reply.count, "temperature": 0, "reasoning_effort": "none",
                        "origami_teacher_tokens": turn.reply,
                    ]
                    if let margin = turn.margin { body["origami_tune"] = ["prefer_margin": margin] }
                    messages.append(["role": "assistant", "content": String(decoding: turn.reply.map(UInt8.init), as: UTF8.self)])
                    let request = try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 4_096)
                    return try backend.prepare(request, cancellation: GenerationControl()).run { _ in true }
                }
            }
        }
        let long = Array("the reply runs along these given tokens".utf8).map(Int.init)
        let text = "A short question about nothing in particular, with some words in it."
        func scores(_ s: GenerationStatistics) -> [Double?] { s.teacher?.tokenLogProbabilities ?? [] }
        let runs = try [nil, 0, 100].map { try replies([(text, long, $0)])[0] }
        let (exact, zero, wide) = (runs[0], runs[1], runs[2])
        try require(
            scores(exact).count == long.count && scores(zero) == scores(exact) && zero.quality.isExact,
            "\(family): margin 0 scored otherwise than exact")
        let reads = runs.map { $0.phaseCounters["decode_expert_read_bytes"] ?? -1 }
        FileHandle.standardError.write(Data("\(family): decode read \(reads.map { Int($0) }) bytes at exact, 0 and 100\n".utf8))
        // Qwen's small fixture keeps every expert in memory: the margin then changes nothing.
        let evicts = family != .qwen
        try require((reads[0] > 0) == evicts && (reads[2] < reads[0]) == evicts, "\(family): decode read \(reads)")
        try require(
            wide.quality == QualityDial(preferMargin: 100) && scores(wide)[0] == scores(exact)[0]
                && (scores(wide) != scores(exact)) == evicts,
            "\(family): a wide margin's scores \(scores(wide)) against exact's \(scores(exact))")
        let activity = exact.phaseCounters.filter { $0.key.hasPrefix("prefill.drive_activity.") }
        try require(
            Set(activity.keys.map { $0.dropFirst(8) })
                == Set(exact.phaseCounters.keys.filter { $0.hasPrefix("decode.drive_activity.") }.map { $0.dropFirst(7) })
                && activity.filter { $0.key.contains("wall_seconds") }.values.reduce(0, +) > 0
                && activity.values.allSatisfy { $0 >= 0 },
            "\(family): a prompt's drive activity \(activity)")

        // Who continues rows made at a margin.
        for (margin, continues) in [(100.0, true), (50, false), (0, false)] {
            let next = try replies([(text, long, 100), (" More.", long, margin)])[1]
            try require(
                (next.cachedTokens > 0) == continues, "\(family): margin \(margin) reused \(next.cachedTokens) tokens of margin 100's reply"
            )
        }
        let call = try replies([(text, forced, 100)])[0]
        try require(call.exactFrom == 12, "\(family): a tool call was exact from \(String(describing: call.exactFrom))")
    }
}
