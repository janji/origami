import CryptoKit
import Foundation
import Metal
import OrigamiEngine

/// Short turns on the synthetic model (ROADMAP 0.19 item 2): turns of 2 to 24 new rows (under its `readAheadRows` of 25),
/// each followed by two decode tokens, with an expert budget of two fifths of the routed experts. (a) Reading the next
/// layer's picked experts ahead in those calls (`guessesAhead`) reads ahead and those reads are used, and every logit
/// and the state's bytes are those of the same turns with it off. (c) Every token embedding row read from the file
/// (`FamilyWeights.Rows`) is the row the resident matrix gives.
func familyShortTurnReadAhead(_ family: ModelFamily) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let name = family == .glm ? "glm" : "deepseek"
    func require(_ condition: Bool, _ what: String) throws {
        if !condition { throw EngineError("synthetic \(name) short turns: " + what) }
    }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-short-turns-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(family, in: folder)), device: device)
    let vocab = weights.geometry.vocab
    let routed = weights.gguf.tensors.values.filter { $0.name.contains("_exps.") }.reduce(0) { $0 + Int($1.length) }
    func run(ahead: Bool) throws -> (logits: [UInt32], state: String, counters: FamilyExperts.Counters) {
        try autoreleasepool {
            let model = try makeFamilyModel(weights, expertBudget: UInt64(routed * 2 / 5), context: 4_096) { _ in }
            let runner = model as! FamilyRunner
            try require(runner.readAheadRows == 25, "read-ahead starts at \(runner.readAheadRows) rows, not 25")
            runner.readsShortPromptsAhead = ahead
            var bits: [UInt32] = []
            var token = 11
            for (turn, rows) in [24, 17, 2, 9, 24, 12, 5, 20].enumerated() {
                try runner.beginPrefill()
                let prompt = (0..<rows).map { (token * 31 + $0 * 97 + turn * 7) % vocab }
                var logits = try model.forward(prompt)
                bits += logits.map(\.bitPattern)
                runner.beginDecode()
                for _ in 0..<2 {
                    token = logits.indices.max { logits[$0] < logits[$1] || logits[$0] == logits[$1] && $0 > $1 }!
                    logits = try model.forward([token])
                    bits += logits.map(\.bitPattern)
                }
            }
            var hash = SHA256()
            for part in model.stateParts(at: model.position) {
                hash.update(bufferPointer: UnsafeRawBufferPointer(start: part.buffer.contents(), count: part.bytes))
            }
            runner.experts.waitForReads()
            return (bits, hash.finalize().description, runner.experts.counters)
        }
    }
    let off = try run(ahead: false)
    let on = try run(ahead: true)
    try require(off.counters.readAheads == 0, "with it off, \(off.counters.readAheads) records were read ahead")
    try require(
        on.counters.readAheads > 0 && on.counters.readAheadUsed > 0,
        "short calls read \(on.counters.readAheads) records ahead, \(on.counters.readAheadUsed) used")
    try require(on.logits == off.logits, "reading ahead changed the logits")
    try require(on.state == off.state, "reading ahead changed the state")
    // (c) The embedding rows, from the file and from the loaded matrix.
    let rows = try weights.rows("token_embd.weight")
    let matrix = try weights.matrix("token_embd.weight")
    try require(rows.outputs == vocab && rows.width == matrix.width, "rows \(rows.outputs) x \(rows.width)")
    var fromFile = [Float](repeating: 0, count: rows.width)
    var resident = [Float](repeating: .nan, count: rows.width)
    for token in 0..<vocab {
        try weights.row(rows, token, into: &fromFile)
        FamilyWeights.row(matrix, token, into: &resident)
        try require(fromFile.map(\.bitPattern) == resident.map(\.bitPattern), "token \(token)'s embedding row differs")
    }
}

/// Batched embedding rows (`FamilyWeights.rows(_:_:)`): token lists with repeats, adjacent and far-apart ids give
/// every row the bits `row` gives one at a time, with one read per cluster of nearby rows.
func familyEmbeddingRowsBatched() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-embedding-rows-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(.glm, in: folder)), device: device)
    let rows = try weights.rows("token_embd.weight")
    let w = rows.width
    // 272-byte rows: ids under 241 apart share a read, so these three clusters take three reads.
    let clustered = [5, 6, 7, 5, 1_000, 999, 1_200, 6, 2_047, 2_000, 1_000]
    var seed: UInt64 = 0x5EED_0E3B
    func next(_ bound: Int) -> Int {
        seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Int(seed >> 33) % bound
    }
    var lists = [clustered]
    for count in [1, 2, 37, 300] {
        lists.append((0..<count).map { _ in next(rows.outputs) })
        lists.append((0..<count).map { _ in 700 + next(9) })  // adjacent ids, many repeats
    }
    for tokens in lists {
        var batched = [Float](repeating: .nan, count: tokens.count * w)
        var single = [Float](repeating: .nan, count: tokens.count * w)
        let reads = weights.rowReads
        try batched.withUnsafeMutableBufferPointer { out in
            try weights.rows(rows, tokens.enumerated().map { ($1, out.baseAddress! + $0 * w) })
        }
        let batchedReads = weights.rowReads - reads
        for (i, token) in tokens.enumerated() {
            try single.withUnsafeMutableBufferPointer { try weights.row(rows, token, into: $0.baseAddress! + i * w) }
        }
        guard batched.map(\.bitPattern) == single.map(\.bitPattern) else {
            throw EngineError("batched embedding rows differ from single rows for \(tokens.count) tokens")
        }
        guard batchedReads <= Set(tokens).count, tokens != clustered || batchedReads == 3 else {
            throw EngineError("\(tokens.count) tokens (\(Set(tokens).count) distinct) took \(batchedReads) reads")
        }
    }
}
