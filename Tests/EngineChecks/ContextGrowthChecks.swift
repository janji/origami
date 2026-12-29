import Foundation
import Metal
import OrigamiEngine

/// A conversation whose state cannot grow in place (no room for its rows twice) is saved, starts over with one copy and is
/// restored: its replies are the ones it would have had. When not even one copy fits, the refusal says what to do.
func contextGrowsThroughItsSavedState() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Context growth: " + what) } }
    let denied = EngineError("needs memory; `origami config set context_on_disk true`", code: "insufficient_memory")
    final class Stub: FamilyModel {
        var position = 0, contextLimit = 8192, routing = QualityDial.exact
        var shouldContinue: () -> Bool = { true }
        var routedExperts: Int { 8 }
        var vocabulary: Int { 261 }
        var expertUses: [Int: Int] { [:] }
        var expertMisses: [Int: Int] { [:] }
        var timing: FamilyRunner.Timing { FamilyRunner.Timing() }
        func statusNotes() -> [String: Any] { [:] }
        /// The state: how many tokens were read and a sum that depends on each one's place.
        let state: MTLBuffer
        /// The most positions that fit once, and beside a copy (`live`); each refused growth's position.
        var room = Int.max, live = Int.max, refused: [Int] = []
        var stateCapacity = 0
        let denied: EngineError
        init(_ device: MTLDevice, denied: EngineError) {
            state = device.makeBuffer(length: 16, options: .storageModeShared)!
            self.denied = denied
        }
        func reserveState(_ positions: Int) throws {
            guard positions > stateCapacity || position == 0 else { return }
            guard positions <= (position == 0 ? room : live) else {
                refused.append(position)
                throw denied
            }
            stateCapacity = positions
        }
        func stateParts(at position: Int) -> [(buffer: MTLBuffer, bytes: Int)] { [(state, 16)] }
        func restored(_ tokens: [Int]) { position = tokens.count }
        func reset() throws {
            position = 0
            memset(state.contents(), 0, 16)
        }
        func forward(_ tokens: [Int]) throws -> [Float] {
            let values = state.contents().bindMemory(to: Int64.self, capacity: 2)
            for token in tokens {
                position += 1
                values[0] = Int64(position)
                values[1] = (values[1] &* 31 &+ Int64(token)) % 1_000_003
            }
            // The next token follows the whole state, a letter: a row lost or read twice changes the reply.
            var logits = [Float](repeating: 0, count: vocabulary)
            logits[97 + Int(values[1] % 26)] = 100
            return logits
        }
    }
    let tokenizer = try tinyFamilyTokenizer("{% for m in messages %}{{ m.content }}{% endfor %}")
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-context-growth-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    func conversation(_ name: String) throws -> (Stub, (String) throws -> GenerationStatistics) {
        let ledger = try MemoryLedger(ceiling: 1 << 30, transientMargin: 1, availableFloor: 1)
        let stub = Stub(device, denied: denied)
        let backend = FamilyServingBackend(model: stub, tokenizer: tokenizer, stops: [259], version: "check", fastAllowed: true)
        backend.promptCache = try PromptCache(
            root: root.appendingPathComponent(name), epoch: "check", entries: 3,
            entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2, ledger: ledger, capacity: 8192)
        backend.epoch = "check"
        return (
            stub,
            { text in
                let body: [String: Any] = [
                    "model": "family", "max_tokens": 8, "temperature": 0, "reasoning_effort": "none", "origami_return_tokens": true,
                    "messages": [["role": "user", "content": text]],
                ]
                let request = try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192)
                return try backend.prepare(request, cancellation: GenerationControl()).run { _ in true }
            }
        )
    }
    /// The conversation so far and the next message, as the next prompt.
    func said(_ text: String, _ reply: GenerationStatistics) -> String {
        text + String(decoding: (reply.outputTokens ?? []).map { UInt8($0) }, as: UTF8.self) + String(repeating: "b", count: 300)
    }
    let start = String(repeating: "a", count: 700)
    let (free, ask) = try conversation("free")
    let first = try ask(start)
    let long = said(start, first)
    let second = try ask(long)
    try require(free.refused.isEmpty && second.cachedTokens >= 700, "the case itself: \(free.refused), \(second.cachedTokens) reused")

    let (tight, askTight) = try conversation("tight")
    tight.live = 0
    let same = try askTight(start)
    try require(same.outputTokens == first.outputTokens, "the first turn differs")
    let through = try askTight(long)
    try require(tight.refused.count == 1 && tight.refused[0] > 0, "no growth in place was refused: \(tight.refused)")
    try require(through.outputTokens == second.outputTokens, "the reply after going through the saved state differs")
    try require(through.cachedTokens >= 700, "read again instead of restored: \(through.cachedTokens) of \(through.promptTokens)")

    // Not even one copy fits: refused, saying what to do, and the next request that fits is served.
    let (full, askFull) = try conversation("full")
    (full.live, full.room) = (0, 800)
    _ = try askFull(start)
    do {
        _ = try askFull(long)
        throw EngineError("Context growth: a state larger than memory was taken")
    } catch let error as EngineError where error.code == "insufficient_memory" {
        let failure = ServingFailure.from(error)
        try require(
            failure.status == 503 && failure.code == "insufficient_memory" && failure.description.contains("context_on_disk true"),
            "the refusal: \(failure)")
    }
    try require(try askFull(start).outputTokens == first.outputTokens, "the request after a refusal differs")
}
