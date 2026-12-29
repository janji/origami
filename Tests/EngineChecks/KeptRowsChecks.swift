import Foundation
import Metal
import OrigamiEngine

/// Embedding rows read once are kept: asked for again, alone or among others, they take no read and give the bits of
/// the loaded matrix.
func familyEmbeddingRowsKept() throws {
    func require(_ ok: Bool, _ what: String) throws { if !ok { throw EngineError("Kept embedding rows: " + what) } }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-kept-rows-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(.glm, in: folder)), device: device)
    let rows = try weights.rows("token_embd.weight")
    let matrix = try weights.matrix("token_embd.weight")
    /// The reads `tokens` took.
    func reads(_ tokens: [Int]) throws -> Int {
        let before = weights.rowReads
        var got = [Float](repeating: .nan, count: tokens.count * rows.width)
        try got.withUnsafeMutableBufferPointer { out in
            try weights.rows(rows, tokens.enumerated().map { ($1, out.baseAddress! + $0 * rows.width) })
        }
        var want = [Float](repeating: 0, count: rows.width)
        for (at, token) in tokens.enumerated() {
            FamilyWeights.row(matrix, token, into: &want)
            try require(
                got[(at * rows.width)..<((at + 1) * rows.width)].elementsEqual(want) { $0.bitPattern == $1.bitPattern },
                "token \(token) of \(tokens) differs from the matrix")
        }
        return weights.rowReads - before
    }
    // Far-apart ids: each takes its own read the first time.
    for (tokens, expected) in [([5, 1_000, 5], 2), ([5], 0), ([1_000], 0), ([1_000, 2_000, 5], 1), ([2_000, 2_000], 0), ([6], 1)] {
        let took = try reads(tokens)
        try require(took == expected, "\(tokens) took \(took) reads, not \(expected)")
    }
}
