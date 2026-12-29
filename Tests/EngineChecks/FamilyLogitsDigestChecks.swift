import CryptoKit
import Foundation
import Metal
import OrigamiEngine

func logitsDigest(_ logits: [Float]) -> String {
    logits.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
}

/// Every family on its synthetic model: a prompt past its indexer's top, then 24 single decode steps of fixed tokens.
/// Records under `measurements` the SHA-256 of each step's raw logits and of the state after the prompt and after the
/// steps, so two builds can be compared bit for bit, and 64 logits a step for the size of a difference. NemoChonk's tiny
/// GGUF is a file made outside (`tinyNemoChonk`): recorded as missing without it. Fails only on logits that are not finite.
func familyLogitsDigests() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-logits-digest-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    func synthetic(_ family: ModelFamily) throws -> any FamilyModel {
        let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(family, in: folder)), device: device)
        return try makeFamilyModel(weights, expertBudget: 64 << 20, context: 4_096) { _ in }
    }
    let families: [(name: String, rows: Int, model: () throws -> any FamilyModel)] = [
        ("glm", 1_500, { try synthetic(.glm) }), ("deepseek", 1_500, { try synthetic(.deepseek) }),
        ("qwen", 2_303, { try synthetic(.qwen) }), ("nemochonk", 480, { try tinyNemoChonk() }),
    ]
    for (name, rows, make) in families {
        try autoreleasepool {
            let model: any FamilyModel
            do { model = try make() } catch let missing as FixtureUnavailable {
                CheckFixtures.measurements.append(["check": "family_logits_digests", "family": name, "missing": missing.description])
                return
            }
            let runner = model as! FamilyRunner
            var digests: [String] = []
            var samples: [[Double]] = []
            func note(_ logits: [Float]) throws {
                guard logits.allSatisfy(\.isFinite) else { throw EngineError("\(name): logits of step \(digests.count) are not finite") }
                digests.append(logitsDigest(logits))
                samples.append((0..<64).map { Double(logits[$0 * logits.count / 64]) })
            }
            func state() -> String {
                var hash = SHA256()
                for part in model.stateParts(at: model.position) {
                    hash.update(bufferPointer: UnsafeRawBufferPointer(start: part.buffer.contents(), count: part.bytes))
                }
                return hash.finalize().map { String(format: "%02x", $0) }.joined()
            }
            func token(_ i: Int) -> Int { (i * 7_919 + i / 13 * 31 + 5) % model.vocabulary }
            try runner.beginPrefill()
            var logits: [Float] = []
            for first in stride(from: 0, to: rows, by: model.promptRows) {
                logits = try model.forward((first..<min(rows, first + model.promptRows)).map(token))
            }
            try note(logits)
            let promptState = state()
            runner.beginDecode()
            for i in rows..<rows + 24 { try note(try model.forward([token(i)])) }
            CheckFixtures.measurements.append([
                "check": "family_logits_digests", "family": name, "promptRows": rows, "logits": digests, "promptState": promptState,
                "endState": state(), "samples": samples,
            ])
        }
    }
}
