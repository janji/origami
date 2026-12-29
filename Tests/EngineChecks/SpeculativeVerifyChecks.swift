import Foundation
import Metal
import OrigamiEngine

/// `encode` of 2 to 8 rows of every type with a many-row kernel (`kernel_mul_mv_multi*`, each weight read once for all
/// rows) against one one-row `encode` (mul_mv) per row, byte for byte: at decode's widths and a short one, the floats
/// also with a tail past the last 32 (the `_4` kernel's scalar loop), output counts that are not a multiple of the rows a
/// threadgroup makes, at odd offsets; and that every block ran on a many-row kernel.
func ggmlMatrixMultiRowsMatchSingle() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw EngineError("Missing Metal device")
    }
    let kernels = try GGMLMatrixKernels(device: device)
    var random = MatrixRandom(state: 0x5BEC_0001)
    func buffer(_ bytes: [UInt8]) -> MTLBuffer {
        let b = device.makeBuffer(length: max(16, bytes.count), options: .storageModeShared)!
        bytes.withUnsafeBytes { if let base = $0.baseAddress { b.contents().copyMemory(from: base, byteCount: $0.count) } }
        return b
    }
    var problems: [String] = []
    var many = 0
    kernels.willDispatch = { encoder, name in
        if name.hasPrefix("mvmulti_") { many += 1 }
        return encoder
    }
    // Every width the served NemoChonk and DeepSeek files hold in these types (outputs cut short), and odd edges.
    let shapes = [
        (8, 3072, 67), (8, 4096, 130), (8, 768, 33), (8, 96, 5), (8, 12288, 20), (8, 5120, 64), (0, 3072, 67), (0, 3072, 512),
        (0, 100, 9), (0, 36, 3), (30, 5120, 67), (30, 5120, 384), (30, 5120, 512),
        (12, 3072, 67), (12, 1536, 34), (12, 256, 5), (12, 3072, 96), (12, 1536, 64), (12, 4096, 36), (13, 5120, 67), (13, 1280, 33),
        (13, 256, 3), (13, 4096, 1024), (13, 8192, 36), (13, 2304, 64), (13, 6144, 32), (13, 1280, 128), (23, 3072, 67),
        (23, 1536, 34), (23, 256, 5), (23, 3072, 96), (23, 1536, 64), (23, 4096, 36),
    ]
    for (type, width, outputs) in shapes {
        let weights = buffer([UInt8](repeating: 0, count: 48) + randomGGMLBlocks(type, values: width * outputs, &random))
        for rows in 2...8 {
            many = 0
            let input = buffer(
                [UInt8](repeating: 0, count: 32) + (0..<rows * width).map { _ in random.unit() }.withUnsafeBytes { Array($0) })
            let length = 16 + rows * ((outputs * 4 + 15) / 16 * 16)
            let single = buffer([UInt8](repeating: 0xA5, count: length + 16))
            let multi = buffer([UInt8](repeating: 0xA5, count: length + 16))
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw EngineError("Encoder unavailable")
            }
            defer { GGMLMatrixKernels.multiRows = true }
            do {
                GGMLMatrixKernels.multiRows = false
                for r in 0..<rows {
                    try kernels.encode(
                        encoder, type: type, weights: weights, weightOffset: 48, width: width, outputs: outputs, input: input,
                        inputOffset: 32 + r * width * 4, rows: 1, output: single, outputOffset: 16 + r * ((outputs * 4 + 15) / 16 * 16))
                }
                GGMLMatrixKernels.multiRows = true
                try kernels.encode(
                    encoder, type: type, weights: weights, weightOffset: 48, width: width, outputs: outputs, input: input,
                    inputOffset: 32, rows: rows, output: multi, outputOffset: 16)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw EngineError("multi-row check: \(error)") }
            for r in 0..<rows
            where memcmp(
                single.contents() + 16 + r * ((outputs * 4 + 15) / 16 * 16), multi.contents() + 16 + r * outputs * 4, outputs * 4) != 0
            {
                problems.append("\(GGUFQuant.name(type)) \(outputs) x \(width), row \(r) of \(rows)")
            }
            // On a many-row kernel, whole or in parts (a part's output must start at a multiple of 16 bytes).
            if many == 0, rows == 2 || outputs % 4 == 0 {
                problems.append("\(GGUFQuant.name(type)) \(outputs) x \(width): \(rows) rows ran a row each")
            }
        }
    }
    guard problems.isEmpty else { throw EngineError("multi-row mul_mv differs from one row: " + problems.joined(separator: "; ")) }
}

/// One row of a wide Q8_0 matrix (a vocabulary head, `GGMLMatrixKernels.wideRows`) against ggml's tile, byte for byte:
/// output counts at and past `wideOutputs` that are not a multiple of the wide tile, at odd offsets.
func ggmlMatrixWideRowsMatchGGML() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw EngineError("Missing Metal device")
    }
    let kernels = try GGMLMatrixKernels(device: device)
    var random = MatrixRandom(state: 0x5BEC_0002)
    func buffer(_ bytes: [UInt8]) -> MTLBuffer {
        let b = device.makeBuffer(length: max(16, bytes.count), options: .storageModeShared)!
        bytes.withUnsafeBytes { if let base = $0.baseAddress { b.contents().copyMemory(from: base, byteCount: $0.count) } }
        return b
    }
    let saved = GGMLMatrixKernels.wideRows[8]
    defer { GGMLMatrixKernels.wideRows[8] = saved }
    var problems: [String] = []
    for (width, outputs) in [(512, GGMLMatrixKernels.wideOutputs + 5), (3072, GGMLMatrixKernels.wideOutputs + 3), (96, 70_001)] {
        let weights = buffer([UInt8](repeating: 0, count: 48) + randomGGMLBlocks(8, values: width * outputs, &random))
        let input = buffer([UInt8](repeating: 0, count: 32) + (0..<width).map { _ in random.unit() }.withUnsafeBytes { Array($0) })
        let outs = [0, 4, 8].map { _ in buffer([UInt8](repeating: 0xA5, count: outputs * 4 + 32)) }
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
            throw EngineError("Encoder unavailable")
        }
        do {
            for (rows, out) in zip([0, 4, 8], outs) {
                GGMLMatrixKernels.wideRows[8] = rows
                try kernels.encode(
                    encoder, type: 8, weights: weights, weightOffset: 48, width: width, outputs: outputs, input: input, inputOffset: 32,
                    rows: 1, output: out, outputOffset: 16)
            }
        } catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw EngineError("wide-row check: \(error)") }
        for (rows, out) in zip([4, 8], outs.dropFirst()) where memcmp(outs[0].contents(), out.contents(), outputs * 4 + 32) != 0 {
            problems.append("\(outputs) x \(width) at \(rows) rows")
        }
    }
    guard problems.isEmpty else { throw EngineError("wide mul_mv differs from ggml's tile: " + problems.joined(separator: "; ")) }
}

/// NemoChonk's fused small kernels (`NemoChonkModel.fusesSmallKernels`: a stream write made by the next read, a read
/// with its norm, two reads in one dispatch, the q/k/v conv and the q/k norms in one dispatch each, the staged scan)
/// against the separate kernels on the tiny fixture, byte for byte: a 5-token prompt's logits, then 10 decode steps'.
func nemochonkFusedKernelsMatchSeparate() throws {
    let model = try tinyNemoChonk()
    let prompt = [1, 1300, 1401, 1502, 1033]
    let tokens = [1100, 1200, 1300, 1050, 1490, 1003, 1250, 1111, 1, 1499]
    defer { NemoChonkModel.fusesSmallKernels = true }
    func run(_ fused: Bool) throws -> [[Float]] {
        NemoChonkModel.fusesSmallKernels = fused
        try model.reset()
        return try [model.forward(prompt)] + tokens.map { try model.forward([$0]) }
    }
    let separate = try run(false)
    let fused = try run(true)
    let differ = zip(separate, fused).enumerated().filter { _, p in
        p.0.withUnsafeBytes { x in p.1.withUnsafeBytes { y in !x.elementsEqual(y) } }
    }.map(\.offset)
    guard differ.isEmpty else { throw EngineError("fused NemoChonk kernels differ at passes \(differ) (0: the prompt)") }
}

/// The tiny NemoChonk fixture (`ORIGAMI_NEMOCHONK_TINY`, default ~/nemochonk-work/fixture/tiny-nemochonk.gguf: 4 layers,
/// recurrent, attention with an indexer top-k of 8, MoE), loaded with a small expert pool.
func tinyNemoChonk(halfState: Bool = false) throws -> NemoChonkModel {
    let path =
        ProcessInfo.processInfo.environment["ORIGAMI_NEMOCHONK_TINY"]
        ?? NSHomeDirectory() + "/nemochonk-work/fixture/tiny-nemochonk.gguf"
    guard FileManager.default.fileExists(atPath: path) else {
        throw FixtureUnavailable(description: "set ORIGAMI_NEMOCHONK_TINY to the tiny NemoChonk GGUF")
    }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let weights = try FamilyWeights(gguf: GGUFSource(URL(fileURLWithPath: path)), device: device)
    return try makeFamilyModel(weights, expertBudget: 64 << 20, context: 512, halfState: halfState) { _ in } as! NemoChonkModel
}

/// NemoChonk's `verify` against one-row decode on the tiny fixture, byte for byte: after a 5-token prompt, blocks of 2 to
/// 8 tokens (from 4 rows on across the indexer's top-k of 8, where one row at a time switches from every position to the
/// indexer's picks), each row's logits against `forward([token])` in turn; then blocks kept in part (`keepVerified`) with
/// decode and more blocks after them, against decode of only the kept tokens.
func nemochonkVerifyMatchesDecode() throws {
    let problems = try verifyProblems(
        try tinyNemoChonk(), prompt: [1, 1300, 1401, 1502, 1033], tokens: [1100, 1200, 1300, 1050, 1490, 1003, 1250, 1111],
        rollback: [1499, 1007, 1008, 1009, 1200, 1333, 1, 2, 3])
    guard problems.isEmpty else { throw EngineError("verify differs from one-row decode: " + problems.joined(separator: "; ")) }
}

/// `verify` against one-row decode after `prompt`: blocks of 2 to 8 of `tokens`, each row's logits byte for byte; then
/// 5 verified and 2 kept, a decode step, 3 verified and all kept, 4 verified and 1 kept, a decode step (`rollback`'s
/// tokens), against decode of only the kept tokens; then a block that fails at each of its GPU waits in turn, which must
/// leave the conversation as it was.
func verifyProblems(_ model: FamilyVerifying, prompt: [Int], tokens: [Int], rollback r: [Int]) throws -> [String] {
    func same(_ a: [Float], _ b: [Float]) -> Bool { a.withUnsafeBytes { x in b.withUnsafeBytes { y in x.elementsEqual(y) } } }
    func decoded(_ steps: [Int]) throws -> [[Float]] {
        try model.reset()
        _ = try model.forward(prompt)
        return try steps.map { try model.forward([$0]) }
    }
    var problems: [String] = []
    for k in 2...8 {
        let expected = try decoded(Array(tokens.prefix(k)))
        try model.reset()
        _ = try model.forward(prompt)
        let rows = try model.verify(Array(tokens.prefix(k)))
        for row in 0..<k where !same(rows[row], expected[row]) { problems.append("block of \(k), row \(row)") }
        if model.position != prompt.count + k { problems.append("block of \(k) left position \(model.position)") }
    }
    let kept = [tokens[0], tokens[1], r[0], r[1], r[2], r[3], r[4], r[5]]
    let expected = try decoded(kept)
    try model.reset()
    _ = try model.forward(prompt)
    var got = Array(try model.verify(Array(tokens.prefix(5))).prefix(2))
    try model.keepVerified(2)
    got.append(try model.forward([r[0]]))
    got += try model.verify([r[1], r[2], r[3]])
    try model.keepVerified(3)
    got += Array(try model.verify([r[4], r[6], r[7], r[8]]).prefix(1))
    try model.keepVerified(1)
    got.append(try model.forward([r[5]]))
    for row in kept.indices where !same(got[row], expected[row]) { problems.append("after rollbacks, row \(row)") }
    if model.position != prompt.count + kept.count { problems.append("after rollbacks, position \(model.position)") }
    for wait in 0... {
        try model.reset()
        _ = try model.forward(prompt)
        model.interruptWait = wait
        guard (try? model.verify(Array(tokens.prefix(5)))) == nil else {
            model.interruptWait = nil
            if wait == 0 { problems.append("the faked GPU failure did not stop the block") }
            break
        }
        let left = model.position
        let next = try kept.prefix(2).map { try model.forward([$0]) }
        if left != prompt.count || !same(next[0], expected[0]) || !same(next[1], expected[1]) {
            problems.append("a block that failed at wait \(wait) changed the conversation")
        }
    }
    return problems
}

/// NemoChonk decode routes a block once, before its mixer, and reads the routed experts while the mixer runs, on the tiny
/// fixture: 24 greedy tokens with the smallest expert pool (so decode reads) and with every expert in memory give the
/// same logits byte for byte (`nemochonk_verify_matches_decode` holds them to the order of a verify block, which routes
/// after the mixer); a token without a miss takes three command buffers a MoE block, one more for a guess at the next, and one
/// for the head; and a GPU
/// failure at any wait of a token fails that token, the guess's wait included (its buffer ran the mixer too). All of it
/// with the waits spun and slept (Low Power Mode's way).
func nemochonkDecodeRoutesOnce() throws {
    let path =
        ProcessInfo.processInfo.environment["ORIGAMI_NEMOCHONK_TINY"] ?? NSHomeDirectory() + "/nemochonk-work/fixture/tiny-nemochonk.gguf"
    guard FileManager.default.fileExists(atPath: path) else {
        throw FixtureUnavailable(description: "set ORIGAMI_NEMOCHONK_TINY to the tiny NemoChonk GGUF")
    }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let weights = try FamilyWeights(gguf: GGUFSource(URL(fileURLWithPath: path)), device: device)
    let prompt = [1, 1300, 1401, 1502, 1033]
    func decode(_ model: NemoChonkModel) throws -> (logits: [[Float]], misses: Int, buffers: Set<Int>) {
        var logits = [try model.forward(prompt)]
        var buffers: Set<Int> = []
        let before = model.experts.counters.misses
        for _ in 0..<24 {
            let (misses, commits) = (model.experts.counters.misses, model.timing.commits)
            logits.append(try model.forward([logits.last!.indices.max { logits.last![$0] < logits.last![$1] }!]))
            if model.experts.counters.misses == misses { buffers.insert(model.timing.commits - commits) }
        }
        model.experts.waitForReads()
        return (logits, model.experts.counters.misses - before, buffers)
    }
    let spins = FamilyExperts.spins
    defer { FamilyExperts.spins = spins }
    let spun = try decode(try tinyNemoChonk()).logits
    FamilyExperts.spins = false
    let small = try makeFamilyModel(weights, expertBudget: try FamilyExperts.startBytes(weights), context: 512) { _ in } as! NemoChonkModel
    let reading = try decode(small)
    let model = try tinyNemoChonk()
    _ = try decode(model)  // the second time every expert is in memory, none still read as a guess
    try model.reset()
    let resident = try decode(model)
    func same(_ a: [Float], _ b: [Float]) -> Bool { a.withUnsafeBytes { x in b.withUnsafeBytes { y in x.elementsEqual(y) } } }
    let differ = reading.logits.indices.filter { !same(reading.logits[$0], resident.logits[$0]) }
    guard differ.isEmpty else { throw EngineError("expert reads change decode at steps \(differ)") }
    guard zip(spun, resident.logits).allSatisfy(same) else { throw EngineError("a spun wait changes decode") }
    guard reading.misses > 0 else { throw EngineError("the smallest pool never missed") }
    let moe = weights.geometry.moe
    let expected = 3 * moe.filter { $0 }.count + zip(moe, moe.dropFirst()).filter { $0 && $1 }.count + 1
    guard resident.buffers == [expected] else {
        throw EngineError("a token without a miss took \(resident.buffers.sorted()) command buffers, expected \(expected)")
    }
    for wait in 0... {
        try model.reset()
        _ = try model.forward(prompt)
        model.interruptWait = wait
        guard (try? model.forward([1100])) == nil else {
            guard model.interruptWait != nil, wait > 0 else { throw EngineError("a GPU failure at wait \(wait) of a token was lost") }
            model.interruptWait = nil
            break
        }
    }
    try model.reset()
    guard same(try model.forward(prompt), resident.logits[0]) else { throw EngineError("the prompt differs after the failures") }
}

/// Proposes the given continuation (the oracle's), with every `wrong`-th draft replaced: rounds accept some drafts and
/// reject at others.
private final class OracleDrafts: FamilyDrafts {
    let tapLayers: [Int] = [], tapRows = 0, draftSeconds = 0.0
    let continuation: [Int], start: Int, wrong: Int, vocabulary: Int
    var asked = 0
    init(_ continuation: [Int], start: Int, wrong: Int, vocabulary: Int) {
        (self.continuation, self.start, self.wrong, self.vocabulary) = (continuation, start, wrong, vocabulary)
    }
    func read(position: Int, rows: Int, taps: [Float]) throws {}
    func draft(anchor: Int, position: Int, history: [Int], count: Int) throws -> [Int] {
        let at = position + 1 - start
        guard at >= 0 else { return [] }
        return continuation.dropFirst(at).prefix(count).map {
            asked += 1
            return asked % wrong == 0 ? ($0 + 1) % vocabulary : $0
        }
    }
}

/// NemoChonk's speculative decode (`FamilySpeculation`) against plain decode on the tiny fixture: 40 tokens after a
/// prompt, greedy and sampled (temperature 1, top-k 20, a presence penalty), with drafts of up to 4 and 7 tokens from
/// an oracle that gets every 3rd or 2nd draft wrong, and from prompt lookup: the same tokens, the same position, and
/// the counters move.
func nemochonkSpeculationMatchesDecode() throws {
    let problems = try speculationProblems(try tinyNemoChonk(), prompt: [1, 1300, 1401, 1502, 1033, 1300, 1401], maxima: [4, 7])
    guard problems.isEmpty else { throw EngineError("speculative decode differs from plain decode: " + problems.joined(separator: "; ")) }
}

/// `FamilySpeculation` against plain decode: 40 tokens after `prompt`, greedy and sampled, with oracle drafts of up to
/// each of `maxima` tokens (every 3rd, then every 2nd wrong) and prompt lookup (up to the first maximum): the same
/// tokens and position, and the counters move.
func speculationProblems(_ model: FamilyVerifying, prompt: [Int], maxima: [Int]) throws -> [String] {
    let count = 40
    func reply(_ drafts: FamilyDrafts?, maximum: Int, sampling: SamplingParameters, seed: UInt64) throws -> [Int] {
        try model.reset()
        var logits = try model.forward(prompt)
        let speculation = drafts.map { FamilySpeculation(model: model, drafts: $0, maximum: maximum, stops: [2]) }
        try speculation?.begin()
        var sampler = ReferenceSampler(seed: seed)
        var out: [Int] = []
        var generated: [Int: Int] = [:]
        var history = prompt
        while out.count < count {
            let t = try sampler.next(logits: logits, parameters: sampling, generated: generated)
            out.append(t)
            generated[t, default: 0] += 1
            if out.count == count { break }
            logits =
                try speculation?.read(t, history: history, produced: out.count, remaining: count - out.count) ?? model.forward([t])
            history.append(t)
        }
        try speculation?.settle()
        return out + [model.position]
    }
    var problems: [String] = []
    var greedy = SamplingParameters()
    greedy.temperature = 0
    var sampled = SamplingParameters()
    sampled.presencePenalty = 0.5
    for (name, sampling) in [("greedy", greedy), ("sampled", sampled)] {
        let plain = try reply(nil, maximum: 0, sampling: sampling, seed: 7)
        let before = model.speculationCounts
        for (maximum, wrong) in zip(maxima, [3, 2]) {
            let oracle = OracleDrafts(Array(plain.dropLast()), start: prompt.count, wrong: wrong, vocabulary: model.vocabulary)
            if try reply(oracle, maximum: maximum, sampling: sampling, seed: 7) != plain {
                problems.append("\(name), oracle drafts of \(maximum)")
            }
        }
        if try reply(FamilyLookupDrafts(), maximum: maxima[0], sampling: sampling, seed: 7) != plain {
            problems.append("\(name), lookup drafts")
        }
        let after = model.speculationCounts
        if after.rounds == before.rounds || after.accepted == before.accepted || after.drafted == after.accepted {
            problems.append("\(name): rounds \(after.rounds - before.rounds), accepted \(after.accepted - before.accepted)")
        }
    }
    return problems
}

/// A tiny DeepSeek (`poolModelFixture`: one layer with a ratio-2 pooling compressor, an indexer top-k of 8 and a window
/// of 8) with four Q8_0 experts, two a token, so decode groups them as it does the real builds'.
func tinyDeepSeek(in folder: URL) throws -> DeepSeekModel {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let url = try poolModelFixture(.deepseek, in: folder, experts: 4, perToken: 2, expertType: 8)
    return try DeepSeekModel(weights: FamilyWeights(gguf: GGUFSource(url), device: device), expertBudget: 1 << 20, context: 512)
}

/// DeepSeek's `verify` against one-row decode (`verifyProblems`), after prompts that put the blocks at odd and even
/// pooling carries, past the indexer's top-k of compressed rows, and across the window ring's wrap (264 rows).
func deepseekVerifyMatchesDecode() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-ds-verify-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let model = try tinyDeepSeek(in: folder)
    var problems: [String] = []
    for length in [5, 6, 17, 22, 259] {
        let prompt = (0..<length).map { 3 + $0 * 7 % 29 }
        problems += try verifyProblems(
            model, prompt: prompt, tokens: [8, 21, 5, 30, 12, 9, 17, 4], rollback: [11, 6, 25, 14, 7, 19, 1, 2, 3]
        ).map { "prompt of \(length): \($0)" }
    }
    guard problems.isEmpty else { throw EngineError("DeepSeek verify differs from one-row decode: " + problems.joined(separator: "; ")) }
}

/// DeepSeek's speculative decode against plain decode (`speculationProblems`) on the tiny model: one and up to four
/// drafts a round.
func deepseekSpeculationMatchesDecode() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-ds-speculation-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let problems = try speculationProblems(try tinyDeepSeek(in: folder), prompt: [1, 13, 14, 15, 9, 13, 14], maxima: [1, 4])
    guard problems.isEmpty else {
        throw EngineError("DeepSeek speculative decode differs from plain decode: " + problems.joined(separator: "; "))
    }
}

/// The DFlash2 drafter's block against the NeMo-semantics numpy reference (`scripts/dflash2_reference.py`), with its
/// real weights (`ORIGAMI_NEMOCHONK_DRAFTER_DIR`, default ~/nemochonk-work/drafters/dflash2; the reference's output in
/// its sibling `dflash2-check`): random taps for 40 context positions and a random noise block; every final hidden row
/// within a cosine of 0.9999.
func nemochonkDrafterMatchesReference() throws {
    let folder = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["ORIGAMI_NEMOCHONK_DRAFTER_DIR"]
            ?? NSHomeDirectory() + "/nemochonk-work/drafters/dflash2")
    let check = folder.deletingLastPathComponent().appendingPathComponent("dflash2-check")
    guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("model.safetensors").path),
        FileManager.default.fileExists(atPath: check.appendingPathComponent("hidden.f32").path)
    else {
        throw FixtureUnavailable(description: "set ORIGAMI_NEMOCHONK_DRAFTER_DIR to the DFlash2 drafter (and run dflash2_reference.py)")
    }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    func floats(_ name: String) throws -> [Float] {
        try Data(contentsOf: check.appendingPathComponent(name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    let drafter = try NemoChonkDrafter(folder: folder, device: device, matrices: GGMLMatrixKernels(device: device))
    let taps = try floats("taps.f32")
    let context = taps.count / (drafter.tapLayers.count * 3072)
    try drafter.read(position: 0, rows: context, taps: taps)
    let ours = try drafter.hiddenRows(noise: floats("noise.f32"), position: context)
    let expected = try floats("hidden.f32")
    var worst = 1.0
    for r in 0..<ours.count / 3072 {
        let a = ours[r * 3072..<(r + 1) * 3072]
        let b = expected[r * 3072..<(r + 1) * 3072]
        var (dot, na, nb) = (0.0, 0.0, 0.0)
        for (x, y) in zip(a, b) { (dot, na, nb) = (dot + Double(x * y), na + Double(x * x), nb + Double(y * y)) }
        worst = min(worst, dot / (na * nb).squareRoot())
    }
    FileHandle.standardError.write(Data("drafter vs reference: lowest row cosine \(worst)\n".utf8))
    guard worst >= 0.9999 else { throw EngineError("The drafter's block differs from the reference: lowest row cosine \(worst)") }
}
