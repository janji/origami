import CryptoKit
import Foundation
import Metal
import OrigamiEngine

/// A template that opens a think block with more than a history has (`<think>GG`) and drops the reasoning of the replies
/// before the last user message: the next user message leaves a prompt before its `<think>`, a tool loop's next call after it.
private let thinkingTemplate = """
    {% set ns = namespace(last=-1) %}{% for m in messages %}{% if m.role == 'user' %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}\
    {% for m in messages %}{% if m.role == 'assistant' %}<|assistant|>\
    {% if loop.index0 > ns.last %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}\
    {% else %}<|user|>{{ m.content }}{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|><think>GG{% endif %}
    """

private func sharedEndRequest(
    _ messages: [[String: Any]], tokens: Int, noStore: Bool = false, effort: String = "none", context: Int
) throws -> ServingRequest {
    let body: [String: Any] = [
        "model": "family", "max_tokens": tokens, "temperature": 0, "reasoning_effort": effort, "messages": messages,
        "origami_return_tokens": true, "prompt_cache_policy": noStore ? "no_store" : "default",
    ]
    return try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: context)
}

/// Where the next prompt leaves this one is read up to, kept in memory and saved instead of the whole prompt: the next
/// turn starts there live and after a restart, with the state of a cold read. A tool loop's later points replace each
/// other and leave the turn's. A cancelled read is saved at its last finished call by the server's stop, unless `no_store`.
func familySharedEnds() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw FixtureUnavailable(description: "no Metal device") }
    func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw EngineError("Family shared ends: " + message) }
    }
    /// Its running state depends on every row in order, so a wrong rewind or restore shows.
    final class Stub: FamilyModel {
        var position = 0, contextLimit = 16384, routing = QualityDial.exact
        var shouldContinue: () -> Bool = { true }
        var routedExperts: Int { 8 }
        var vocabulary: Int { 512 }
        var expertUses: [Int: Int] { [:] }
        var expertMisses: [Int: Int] { [:] }
        var timing: FamilyRunner.Timing { .init() }
        func statusNotes() -> [String: Any] { [:] }
        let running = MTLCreateSystemDefaultDevice()!.makeBuffer(length: 16, options: .storageModeShared)!
        let rows = MTLCreateSystemDefaultDevice()!.makeBuffer(length: 16384 * 8, options: .storageModeShared)!
        /// Cancels once a call ends at or after `after`.
        var cancel: (() -> Void)?, after = Int.max
        func stateParts(at position: Int) -> [(buffer: MTLBuffer, bytes: Int)] { [(running, 16), (rows, position * 8)] }
        var state: Data { Data(bytes: running.contents(), count: 16) + Data(bytes: rows.contents(), count: position * 8) }
        func reset() throws {
            position = 0
            memset(running.contents(), 0, running.length)
            memset(rows.contents(), 0, rows.length)
        }
        func restored(_ tokens: [Int]) { position = tokens.count }
        func feed(_ tokens: [Int]) throws { _ = try forward(tokens) }
        func forward(_ tokens: [Int]) throws -> [Float] {
            let state = running.contents().assumingMemoryBound(to: Int64.self)
            let appended = rows.contents().assumingMemoryBound(to: Int64.self)
            for (i, token) in tokens.enumerated() {
                appended[position + i] = Int64(token) &+ state[0]
                state[0] = state[0] &* 31 &+ Int64(token)
                state[1] &+= 1
            }
            position += tokens.count
            if position >= after {
                after = .max
                cancel?()
            }
            var logits = [Float](repeating: 0, count: vocabulary)
            logits[65 + Int(UInt64(bitPattern: state[0]) % 26)] = 100
            return logits
        }
    }
    let tokenizer = try tinyFamilyTokenizer(thinkingTemplate)
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-shared-ends-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    /// A server on the saved prompts `name`; nil keeps none.
    func server(_ name: String?) throws -> (FamilyServingBackend, Stub) {
        let stub = Stub()
        try stub.reset()
        let backend = FamilyServingBackend(model: stub, tokenizer: tokenizer, stops: [259], version: "check", fastAllowed: true)
        if let name {
            backend.promptCache = try PromptCache(
                root: root.appendingPathComponent(name), epoch: "ends", entries: 3,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
                ledger: MemoryLedger(ceiling: 1 << 30, transientMargin: 1, availableFloor: 1), capacity: 8192)
            backend.epoch = "ends"
        }
        return (backend, stub)
    }
    func say(_ backend: FamilyServingBackend, _ messages: [[String: Any]], noStore: Bool = false) throws -> GenerationStatistics {
        let request = try sharedEndRequest(messages, tokens: 6, noStore: noStore, context: 16384)
        return try backend.prepare(request, cancellation: GenerationControl()).run { _ in true }
    }
    func saved(_ backend: FamilyServingBackend) -> [String] {
        (backend.promptCache?.entries ?? []).sorted { $0.tokens < $1.tokens }.map { "\($0.kind) \($0.tokens)" }
    }
    func user(_ count: Int) -> [String: Any] { ["role": "user", "content": String(repeating: "H", count: count)] }
    func call(_ n: Int) -> [[String: Any]] {
        [
            [
                "role": "assistant", "content": "", "reasoning_content": "RR",
                "tool_calls": [["id": "c\(n)", "type": "function", "function": ["name": "f", "arguments": "{}"]]],
            ], ["role": "tool", "tool_call_id": "c\(n)", "content": String(repeating: "T", count: 200)],
        ]
    }
    let first = [user(1000)]
    let answer: [String: Any] = ["role": "assistant", "content": "HHH"]
    let second = first + [answer, user(300)]
    // <|user|> and the text, <|assistant|>; then <think>GG.
    let turn = 1002
    let whole = turn + 3
    let secondTurn = turn + 3 + 302

    let cold = try server(nil)
    let wanted = try say(cold.0, second)
    let (live, liveStub) = try server("live")
    let opened = try say(live, first)
    try require(
        opened.promptTokens == whole && saved(live) == ["turn \(turn)"], "the first turn saved \(saved(live)) of \(opened.promptTokens)")
    let continued = try say(live, second)
    try require(
        continued.cachedTokens == turn && continued.outputTokens == wanted.outputTokens && liveStub.state == cold.1.state,
        "the next turn started from \(continued.cachedTokens) in memory, not \(turn), or read another state")
    try require(
        saved(live) == ["turn \(turn)", "turn \(secondTurn)"] && live.promptCache?.entries.allSatisfy({ $0.restores == 0 }) == true,
        "the second turn saved \(saved(live))")

    _ = try autoreleasepool { try say(server("restart").0, first) }
    try autoreleasepool {
        let (backend, stub) = try server("restart")
        let restarted = try say(backend, second)
        try require(
            restarted.cachedTokens == turn && restarted.outputTokens == wanted.outputTokens && stub.state == cold.1.state,
            "after a restart the next turn started from \(restarted.cachedTokens), not \(turn), or read another state")
        try require(
            backend.promptCache?.entries.first { $0.tokens == turn }?.restores == 1, "the restored entry does not count its restore")
    }

    // A tool loop: each call goes back to the last one's point in memory. Three slots: the loop's points replace each other.
    let (loop, loopStub) = try server("loop")
    _ = try say(loop, first)
    var messages = first
    var last = 0
    for n in 1...4 {
        messages += call(n)
        let step = try say(loop, messages)
        // Every call adds <|assistant|><think>RR</think> and <|user|> with its 200 characters.
        let end = turn - 1 + n * (5 + 201) + 2
        try require(step.promptTokens == end + 2, "call \(n): a prompt of \(step.promptTokens), not \(end + 2)")
        try require(step.cachedTokens == (n == 1 ? turn : last), "call \(n) started from \(step.cachedTokens), not \(n == 1 ? turn : last)")
        last = end
    }
    try require(
        saved(loop) == ["turn \(turn)", "prompt \(last - 206)", "prompt \(last)"], "the loop left \(saved(loop)), its last end \(last)")
    let after = try say(loop, second)
    try require(
        after.cachedTokens == turn && after.outputTokens == wanted.outputTokens && loopStub.state == cold.1.state,
        "the message after the loop started from \(after.cachedTokens), not \(turn), or read another state")

    // The models' own templates, thinking: the next message, sent without the reasoning, starts at the last token the two
    // prompts share, live and after a restart.
    let templates = "Tests/Fixtures/models/"
    // Qwen's reads two newlines as one token, as its tokenizer does: a history's empty think block then leaves the prompt
    // at its last token.
    let (qwen, qwenStops) = try qwenTokenizer(vocabulary: 512, merge: "\u{010A} \u{010A}")
    for name in ["qwen3.8-flash-next", "glm-5.3-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"] {
        let (tokenizer, stops): (TokenizerStack, Set<Int>) =
            try name.hasPrefix("qwen")
            ? (qwen, qwenStops)
            : (tinyFamilyTokenizer(String(contentsOfFile: templates + name + "/chat_template.jinja", encoding: .utf8)), [259])
        func request(_ messages: [[String: Any]]) throws -> ServingRequest {
            try sharedEndRequest(messages, tokens: 6, effort: "medium", context: 16384)
        }
        let opening = try ServingPrompt.encode(request(first), tokenizer: tokenizer)
        let shared = TokenizerStack.commonTokenPrefix(try ServingPrompt.encode(request(second), tokenizer: tokenizer), opening)
        for restart in [false, true] {
            func open() throws -> (FamilyServingBackend, Stub) {
                let (backend, stub) = try server("\(name)-\(restart)")
                let own = FamilyServingBackend(model: stub, tokenizer: tokenizer, stops: stops, version: "check", fastAllowed: true)
                (own.promptCache, own.epoch) = (backend.promptCache, "ends")
                return (own, stub)
            }
            var used = try open()
            _ = try used.0.prepare(request(first), cancellation: GenerationControl()).run { _ in true }
            let entries = saved(used.0)
            if restart { used = try open() }
            let next = try used.0.prepare(request(second), cancellation: GenerationControl()).run { _ in true }
            if !restart {
                CheckFixtures.measurements.append([
                    "name": "shared_end", "template": name, "prompt": opening.count, "shared": shared, "reused": next.cachedTokens,
                    "saved": entries,
                ])
            }
            try require(
                next.cachedTokens == shared && shared == opening.count - (name.hasPrefix("qwen") ? 1 : 0),
                "\(name), restart \(restart): the next turn reused \(next.cachedTokens) of the \(shared) it shares")
        }
    }

    // Cancelled after two slices, then stopped: the next server starts from them, unless the request saved nothing.
    let long = [user(6000)]
    let kept = 2 * FamilyRunner.promptSlice
    let longCold = try server(nil)
    let longWanted = try say(longCold.0, long)
    for noStore in [false, true] {
        let name = "cancel-\(noStore)"
        try autoreleasepool {
            let (backend, stub) = try server(name)
            // An earlier request that did save must not speak for the cancelled one.
            _ = try say(backend, first)
            let control = GenerationControl()
            (stub.cancel, stub.after) = ({ control.cancel() }, kept)
            do {
                _ = try backend.prepare(sharedEndRequest(long, tokens: 6, noStore: noStore, context: 16384), cancellation: control).run {
                    _ in true
                }
                throw EngineError("Family shared ends: the cancelled request ran to its end")
            } catch { if !control.isCancelled { throw error } }
            try require(stub.position == kept, "the cancelled read kept \(stub.position), not \(kept)")
            backend.serverStopped()
        }
        try autoreleasepool {
            let (backend, stub) = try server(name)
            // The opening, left for the long prompt, took a free slot with its reply.
            try require(
                saved(backend) == ["turn \(turn)", "prompt \(whole + 5)"] + (noStore ? [] : ["prompt \(kept)"]),
                "no_store \(noStore): the stop left \(saved(backend))")
            let resumed = try say(backend, long)
            try require(
                resumed.cachedTokens == (noStore ? 0 : kept) && resumed.outputTokens == longWanted.outputTokens
                    && stub.state == longCold.1.state,
                "no_store \(noStore): resumed from \(resumed.cachedTokens), or read another state")
        }
    }
}

/// The next turn of a chat whose reasoning is dropped, on a real engine: from the point in memory, and after a restart
/// from its save at the same context and at another one, the same tokens are reused and the reply, the state's bytes and
/// the logits after it are the same bits.
func familySharedEndRestoreMatchesLive(_ family: ModelFamily) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-shared-end-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let path = try syntheticFamilyGGUF(family, in: folder)
    let tokenizer = try tinyFamilyTokenizer(thinkingTemplate, fillers: 2_048 - 261)
    func text(_ count: Int, _ seed: Int) -> String {
        String((0..<count).map { Character(UnicodeScalar(UInt8(97 + ($0 * $0 + seed * $0) % 26))) })
    }
    let first: [[String: Any]] = [["role": "user", "content": text(700, 3)]]
    let second = first + [["role": "assistant", "content": "ok"], ["role": "user", "content": text(40, 5)]]
    func session(_ name: String, context: Int) throws -> (FamilyServingBackend, FamilyRunner) {
        let ledger = try MemoryLedger(ceiling: 64 << 30, transientMargin: 1, availableFloor: 1)
        let model = try makeFamilyModel(
            FamilyWeights(gguf: GGUFSource(path), device: device), expertBudget: nil, memoryLimit: 8 << 30, context: context, ledger: ledger
        ) { _ in }
        let backend = FamilyServingBackend(model: model, tokenizer: tokenizer, stops: [259], version: "check", fastAllowed: false)
        backend.promptCache = try PromptCache(
            root: folder.appendingPathComponent(name), epoch: "ends", entries: 3,
            entryBytes: PromptCache.entryDiskBytes(context: 8_192) * 2,
            ledger: ledger, capacity: 8_192)
        backend.epoch = "ends"
        return (backend, model as! FamilyRunner)
    }
    func serve(_ backend: FamilyServingBackend, _ messages: [[String: Any]], context: Int) throws -> GenerationStatistics {
        try backend.prepare(sharedEndRequest(messages, tokens: 4, context: context), cancellation: GenerationControl()).run { _ in true }
    }
    struct Result: Equatable { var cached = 0, reply: [Int] = [], state = "", logits: [UInt32] = [] }
    func finish(_ backend: FamilyServingBackend, _ runner: FamilyRunner, context: Int) throws -> Result {
        let stats = try serve(backend, second, context: context)
        var hash = SHA256()
        for part in runner.stateParts(at: runner.position) {
            hash.update(bufferPointer: UnsafeRawBufferPointer(start: part.buffer.contents(), count: part.bytes))
        }
        return try Result(
            cached: stats.cachedTokens, reply: stats.outputTokens ?? [], state: hash.finalize().description,
            logits: (runner as! FamilyModel).forward([97]).map(\.bitPattern))
    }
    let live = try autoreleasepool {
        let (backend, runner) = try session("live", context: 16_384)
        _ = try serve(backend, first, context: 16_384)
        return try finish(backend, runner, context: 16_384)
    }
    guard live.cached == 702, live.reply.count == 4 else {
        throw EngineError(
            "\(family.short) shared end: the next turn reused \(live.cached) of the 702 tokens it shares, reply \(live.reply)")
    }
    for context in [16_384, 32_768] {
        _ = try autoreleasepool { try serve(session("restart-\(context)", context: 16_384).0, first, context: 16_384) }
        let restarted = try autoreleasepool {
            let (backend, runner) = try session("restart-\(context)", context: context)
            return try finish(backend, runner, context: context)
        }
        guard restarted == live else {
            throw EngineError(
                "\(family.short) shared end, saved at 16384 and restored at \(context): cached \(restarted.cached) vs \(live.cached), "
                    + "reply \(restarted.reply) vs \(live.reply), state equal \(restarted.state == live.state), logits equal \(restarted.logits == live.logits)"
            )
        }
    }
}

/// A prompt read in one call against the same prompt split a few rows before its end (where the next prompt leaves it),
/// where the kernels a call takes change with its rows. The logits then and after four more tokens differ no more than
/// those of the prompt read one row at a time, which only takes other kernels, and far less than those of a state that
/// lacks the row before the split; the picked tokens are the same. Distances go under `measurements`.
func familySplitReadIsRounding(_ family: ModelFamily) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-split-read-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(syntheticFamilyGGUF(family, in: folder)), device: device)
    let model = try makeFamilyModel(weights, expertBudget: nil, memoryLimit: 8 << 30, context: 8_192) { _ in }
    let prompt = PromptCanary.probeTokens(300, vocabulary: weights.geometry.vocab)
    /// Each call's logits from the prompt's last row on: `calls` end the prompt's reads.
    func read(_ calls: [[Int]]) throws -> [[Float]] {
        try model.reset()
        var steps: [[Float]] = []
        for call in calls { steps = [try model.forward(call)] }
        for token in prompt.prefix(4) { steps.append(try model.forward([token])) }
        return steps
    }
    func split(_ left: Int) -> [[Int]] { [Array(prompt.dropLast(left)), Array(prompt.suffix(left))] }
    func top(_ logits: [Float]) -> Int { logits.indices.max { logits[$0] < logits[$1] }! }
    let whole = try read([prompt])
    guard try read([prompt]) == whole else { throw EngineError("\(family.short) split read: the same read twice differs") }
    typealias Distance = (largest: Float, typical: Float, sameTop: Int)
    func distance(_ name: String, _ calls: [[Int]]) throws -> Distance {
        let other = try read(calls)
        let gaps = zip(whole, other).flatMap { zip($0, $1).map { abs($0 - $1) } }
        let result: Distance = (
            gaps.max()!, (gaps.reduce(0) { $0 + $1 * $1 } / Float(gaps.count)).squareRoot(),
            zip(whole, other).filter { top($0) == top($1) }.count
        )
        CheckFixtures.measurements.append([
            "name": "split_read", "family": family.short, "read": name, "logit_range": whole[0].max()! - whole[0].min()!,
            "largest_difference": result.largest, "typical_difference": result.typical, "same_top_tokens_of_5": result.sameTop,
        ])
        return result
    }
    let single = try distance("one row at a time", prompt.map { [$0] })
    for left in [1, 2, 9, 44] {
        let close = try distance("split, \(left) rows after it", split(left))
        let bad = try distance(
            "split, \(left) rows after it, the row before it lost", [Array(prompt.dropLast(left + 1)), Array(prompt.suffix(left))])
        guard close.sameTop == whole.count, close.typical <= single.typical * 1.5, close.typical * 5 < bad.typical else {
            throw EngineError("\(family.short) split read, \(left) rows after it: \(close), one row at a time \(single), a row lost \(bad)")
        }
    }
}
