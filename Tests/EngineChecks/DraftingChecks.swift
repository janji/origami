import Foundation
import Metal
import OrigamiEngine

/// `encodeBatch` of a stacked tensor's eight heads over 2, 3 and 8 rows (a many-row dispatch a head) against one one-row
/// `encode` a head and row, byte for byte, in the type DeepSeek's grouped output has.
func matrixStackedRowsMatchSingle() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw EngineError("Missing Metal device")
    }
    let kernels = try GGMLMatrixKernels(device: device)
    var many = 0
    kernels.willDispatch = { encoder, name in
        if name.hasPrefix("mvmulti_") { many += 1 }
        return encoder
    }
    var random = MatrixRandom(state: 0x5BEC_0371)
    let (type, width, outputs, heads) = (13, 1024, 64, 8)
    let bytes = randomGGMLBlocks(type, values: width * outputs * heads, &random)
    let weights = bytes.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    let head = bytes.count / heads
    for rows in [2, 3, 8] {
        let input = (0..<heads * rows * width).map { _ in random.unit() }.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
        let length = heads * rows * outputs * 4
        let (single, stacked) = (device.makeBuffer(length: length)!, device.makeBuffer(length: length)!)
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
            throw EngineError("Encoder unavailable")
        }
        do {
            for z in 0..<heads {
                for r in 0..<rows {
                    try kernels.encode(
                        encoder, type: type, weights: weights, weightOffset: z * head, width: width, outputs: outputs, input: input,
                        inputOffset: (z * rows + r) * width * 4, rows: 1, output: single, outputOffset: (z * rows + r) * outputs * 4)
                }
            }
            try kernels.encodeBatch(
                encoder, type: type, matrices: (0..<heads).map { (weights, $0 * head) }, width: width, outputs: outputs, input: input,
                inputOffset: 0, inputStride: rows * width * 4, rows: rows, output: stacked, outputOffset: 0,
                outputStride: rows * outputs * 4)
        } catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw EngineError("stacked rows check: \(error)") }
        guard memcmp(single.contents(), stacked.contents(), length) == 0 else {
            throw EngineError("a stacked tensor's heads over \(rows) rows differ from one row each")
        }
    }
    // Q5_K runs in pairs: 2 and 3 rows hold one, 8 rows four.
    guard many == 6 * heads else { throw EngineError("\(many) of \(6 * heads) many-row dispatches ran") }
}

/// The lookup index (`FamilyLookupDrafts`) against a scan of the whole conversation for the last earlier occurrence of
/// its last 8 tokens: conversations of few distinct tokens that grow by one to three tokens between drafts.
func lookupDraftsMatchScan() throws {
    func scan(_ all: [Int], _ count: Int) -> [Int] {
        for i in stride(from: all.count - 9, through: 0, by: -1) where all[i..<i + 8].elementsEqual(all.suffix(8)) {
            return Array(all[(i + 8)...].prefix(count))
        }
        return []
    }
    var random = MatrixRandom(state: 0x5BEC_0372)
    var found = 0
    for kinds in [1, 2, 3] {
        for _ in 0..<20 {
            let drafts = FamilyLookupDrafts()
            var history = (0..<Int(random.next() % 30)).map { _ in Int(random.next()) % kinds }
            for step in 0..<60 {
                let anchor = Int(random.next()) % kinds
                let count = 1 + step % 7
                let got = try drafts.draft(anchor: anchor, position: history.count, history: history, count: count)
                let want = scan(history + [anchor], count)
                guard got == want else { throw EngineError("lookup after \(history) + \(anchor): \(got), a scan finds \(want)") }
                found += want.isEmpty ? 0 : 1
                history.append(anchor)
                for _ in 0..<Int(random.next() % 3) { history.append(Int(random.next()) % kinds) }
            }
        }
    }
    guard found > 1000 else { throw EngineError("only \(found) lookups found a match") }
}

/// The tiny NemoChonk and the synthetic DeepSeek behind a serving backend, both with verify blocks. Their pools hold every
/// expert: a layer whose pool cannot hold a block's experts twice refuses the block (`runVerifyExperts`).
private func draftingServers(_ body: (_ name: String, _ server: (_ most: Int?) throws -> SyntheticServer) throws -> Void) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let fixture = try SyntheticFixture(.deepseek, device: device)
    defer { fixture.remove() }
    try body("DeepSeek") { most in
        let server = try SyntheticServer(fixture.weights, tokenizer: fixture.tokenizer, folder: fixture.folder, evicting: false)
        server.backend.mostDrafts = most
        return server
    }
    let path =
        ProcessInfo.processInfo.environment["ORIGAMI_NEMOCHONK_TINY"] ?? NSHomeDirectory() + "/nemochonk-work/fixture/tiny-nemochonk.gguf"
    guard FileManager.default.fileExists(atPath: path) else {
        throw FixtureUnavailable(description: "set ORIGAMI_NEMOCHONK_TINY to the tiny NemoChonk GGUF")
    }
    let weights = try FamilyWeights(gguf: GGUFSource(URL(fileURLWithPath: path)), device: device)
    let tokenizer = try tinyFamilyTokenizer(
        "{% for m in messages %}{{ m.content }}{% endfor %}", fillers: weights.geometry.vocab - 261)
    try body("NemoChonk") { most in
        let server = try SyntheticServer(weights, tokenizer: tokenizer, folder: fixture.folder, evicting: false)
        server.backend.mostDrafts = most
        return server
    }
}

private let draftingOpening = String(repeating: "the same words again, ", count: 20)
/// Tokens that repeat with slips, so lookup drafts are accepted, rejected and accepted in part.
private let draftingTeacher = Array("abcdefgh abcdefgh abcdxfgh abcdefgh abcdefgh zbcdefgh abcdefgh abcdefgh ".utf8).map(Int.init)

private func draftingRequest(_ fields: [String: Any]) throws -> ServingRequest {
    let body: [String: Any] = [
        "model": "synthetic", "messages": [["role": "user", "content": draftingOpening]], "reasoning_effort": "none",
        "origami_return_tokens": true, "max_tokens": draftingTeacher.count,
    ]
    return try ServingRequest.parse(JSONSerialization.data(withJSONObject: body.merging(fields) { $1 }), contextTier: 8_192)
}

/// Replies with drafting on (the model's own count and 7) against off, through the serving backend: greedy, sampled, and
/// teacher-forced through text that repeats with slips, where every step's log-probability and own pick must be the same
/// too. After each reply the conversation goes on from the same position with the same logits, bit for bit (the stored
/// state may differ in rows of rejected drafts, which are rewritten before they are read). The forced replies accept and
/// reject drafts.
func draftedRepliesMatchPlain() throws {
    let requests: [(String, [String: Any])] = [
        ("greedy", ["temperature": 0]), ("sampled", ["temperature": 1, "top_p": 0.95, "presence_penalty": 0.5, "seed": 11]),
        ("forced", ["temperature": 0, "origami_teacher_tokens": draftingTeacher]),
    ]
    try draftingServers { name, server in
        for (kind, fields) in requests {
            func reply(_ most: Int?) throws -> (
                tokens: [Int], teacher: TeacherAgreement?, after: [[Float]], position: Int, counters: [String: Double]
            ) {
                try autoreleasepool {
                    let server = try server(most)
                    let stats = try server.backend.prepare(draftingRequest(fields), cancellation: GenerationControl()).run { _ in true }
                    let position = server.model.position
                    let after = try [97, 98, 99, 32].map { try server.model.forward([$0]) }
                    return (stats.outputTokens ?? [], stats.teacher, after, position, stats.phaseCounters)
                }
            }
            let plain = try reply(0)
            for most in [nil, 7] {
                let drafted = try reply(most)
                let rounds = drafted.counters["decode.speculation_rounds"] ?? 0
                let (made, accepted) = (
                    drafted.counters["decode.speculation_drafted"] ?? 0, drafted.counters["decode.speculation_accepted"] ?? 0
                )
                let label = "\(name), \(kind), \(most.map(String.init) ?? "the model's") drafts"
                FileHandle.standardError.write(
                    Data("\(label): \(drafted.tokens.count) tokens, \(rounds) rounds, \(made) drafted, \(accepted) accepted\n".utf8))
                guard drafted.tokens == plain.tokens, drafted.teacher == plain.teacher, drafted.position == plain.position,
                    drafted.after == plain.after
                else {
                    throw EngineError(
                        "\(label): tokens \(drafted.tokens == plain.tokens), forced steps \(drafted.teacher == plain.teacher), "
                            + "position \(drafted.position == plain.position), the steps after it \(drafted.after == plain.after) as plain decode's"
                    )
                }
                if kind == "forced", accepted == 0 || accepted == made { throw EngineError("\(label): \(accepted) of \(made) accepted") }
            }
        }
    }
}

/// A reply cancelled inside a verify block, some of its drafts accepted, keeps the conversation in memory: the request
/// that goes on from the tokens read so far continues it with no reset, and gives the reply and state a reply without
/// drafts cancelled at the same token gives.
func draftedReplyCancelKeepsConversation() throws {
    try draftingServers { name, server in
        var inside = 0
        for cut in 34...41 {
            func run(_ most: Int) throws -> (reused: Int, position: Int, tokens: [Int], state: String, accepted: Int) {
                try autoreleasepool {
                    let server = try server(most)
                    let control = GenerationControl()
                    final class Made: @unchecked Sendable { var tokens = 0 }
                    let made = Made()
                    do {
                        _ = try server.backend.prepare(
                            draftingRequest(["temperature": 0, "origami_teacher_tokens": draftingTeacher]), cancellation: control
                        ).run { _ in
                            made.tokens += 1
                            if made.tokens == cut { control.cancel() }
                            return true
                        }
                        throw EngineError("\(name): the cancelled reply ran to its end")
                    } catch { if !control.isCancelled { throw error } }
                    let position = server.model.position
                    let counts = server.runner.speculationCounts
                    let said = String(decoding: draftingTeacher.prefix(cut).map(UInt8.init), as: UTF8.self)
                    let next = try server.send([
                        "messages": [
                            ["role": "user", "content": draftingOpening], ["role": "assistant", "content": said],
                            ["role": "user", "content": "and then?"],
                        ], "max_tokens": 6,
                    ])
                    return (next.cachedTokens, position, next.outputTokens ?? [], sha256(server.model), counts.accepted)
                }
            }
            let plain = try run(0)
            let drafted = try run(7)
            guard drafted.reused == drafted.position, drafted.position == plain.position, drafted.tokens == plain.tokens,
                drafted.state == plain.state
            else { throw EngineError("\(name), cancelled after \(cut) tokens: \(drafted), without drafts \(plain)") }
            inside += drafted.accepted
        }
        guard inside > 0 else { throw EngineError("\(name): no draft was accepted before a cancel") }
    }
}

/// Where memory refuses a verify block's working buffers, the reply goes on without drafts: no round runs, and the
/// logits are plain decode's.
func draftsRefusedMemoryGoOn() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-drafts-refused-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    for model in [try tinyDeepSeek(in: folder), try tinyNemoChonk()] as [FamilyVerifying] {
        let prompt = [1, 13, 14, 15, 9, 13, 14, 15, 9, 13]
        let reply = [14, 15, 9, 13, 14, 15, 9, 13, 14, 15]
        func run(_ allowance: UInt64?, drafts: Bool) throws -> (logits: [[Float]], rounds: Int) {
            try model.reset()
            _ = try model.forward(prompt)
            model.beginDecode()
            let speculation = drafts ? FamilySpeculation(model: model, drafts: FamilyLookupDrafts(), maximum: 4, stops: []) : nil
            speculation?.scratchAllowance = allowance
            let before = model.speculationCounts.rounds
            var history = prompt
            var logits: [[Float]] = []
            for (i, token) in reply.enumerated() {
                logits.append(
                    try speculation?.read(token, history: history, produced: i + 1, remaining: reply.count - i) ?? model.forward([token]))
                history.append(token)
            }
            try speculation?.settle()
            return (logits, model.speculationCounts.rounds - before)
        }
        let plain = try run(nil, drafts: false)
        let drafted = try run(nil, drafts: true)
        let refused = try run(0, drafts: true)
        guard drafted.rounds > 0, refused.rounds == 0, drafted.logits == plain.logits, refused.logits == plain.logits else {
            throw EngineError(
                "\(type(of: model)): \(drafted.rounds) rounds, \(refused.rounds) where memory refuses them; logits as plain decode's: "
                    + "\(drafted.logits == plain.logits), \(refused.logits == plain.logits)")
        }
    }
}

/// Sampled replies with drafts against without, token by token through the engine's sampler. The tiny models never repeat
/// themselves, so the sampler sees only four tokens' logits, the one the prompt's cycle goes on with raised, and lookup's guesses are
/// accepted and rejected. The
/// tokens, every step's logits and the random stream's place at the end must be plain decode's.
func sampledDraftsMatchPlain() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-drafts-sampled-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    for model in [try tinyDeepSeek(in: folder), try tinyNemoChonk()] as [FamilyVerifying] {
        for maximum in [1, 2, 7] {
            func run(drafts: Bool) throws -> (
                tokens: [Int], logits: [[Float]], next: UInt64, counts: (rounds: Int, drafted: Int, accepted: Int)
            ) {
                try model.reset()
                let prompt = [1, 13, 14, 15, 9, 13, 14, 15, 9, 13]
                var logits = try model.forward(prompt)
                model.beginDecode()
                let speculation = drafts ? FamilySpeculation(model: model, drafts: FamilyLookupDrafts(), maximum: maximum, stops: []) : nil
                let before = model.speculationCounts
                var sampler = ReferenceSampler(seed: 37)
                var parameters = SamplingParameters()
                parameters.temperature = 0.8
                parameters.topP = 0.95
                var history = prompt
                var tokens: [Int] = []
                var steps: [[Float]] = []
                let count = 48
                while tokens.count < count {
                    let cycle = [9, 13, 14, 15]
                    let likely = cycle[(cycle.firstIndex(of: history.last!)! + 1) % 4]
                    let few = logits.indices.map { cycle.contains($0) ? logits[$0] + ($0 == likely ? 1.5 : 0) : -1e9 }
                    let token = try sampler.next(logits: few, parameters: parameters)
                    tokens.append(token)
                    logits =
                        try speculation?.read(token, history: history, produced: tokens.count, remaining: count - tokens.count)
                        ?? model.forward([token])
                    history.append(token)
                    steps.append(logits)
                }
                try speculation?.settle()
                let now = model.speculationCounts
                return (
                    tokens, steps, sampler.random.uniform().bitPattern,
                    (now.rounds - before.rounds, now.drafted - before.drafted, now.accepted - before.accepted)
                )
            }
            let plain = try run(drafts: false)
            let drafted = try run(drafts: true)
            let label = "\(type(of: model)), up to \(maximum) drafts: \(drafted.counts)"
            FileHandle.standardError.write(Data("\(label)\n".utf8))
            guard drafted.tokens == plain.tokens, drafted.logits == plain.logits, drafted.next == plain.next else {
                throw EngineError("\(label): not plain decode's sampled reply")
            }
            guard drafted.counts.accepted > 0, drafted.counts.accepted < drafted.counts.drafted else {
                throw EngineError("\(label): drafts must be accepted and rejected")
            }
        }
    }
}
