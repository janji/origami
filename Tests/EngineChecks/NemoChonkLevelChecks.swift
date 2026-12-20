import Foundation
import Metal
import OrigamiEngine

/// NemoChonk's quality levels on the tiny fixtures, Nano's (selection bias on scores) and Flash's (on logits,
/// `ORIGAMI_NEMOCHONK_TINY_FLASH`, default ~/nemochonk-work/fixture-flash/tiny-nemochonk-flash.gguf), each with the
/// smallest expert pool so decode misses: a prompt read exact, then 24 greedy decode steps per level. Exact decode is
/// bit-identical before and after the levels ran; every offered level decodes finite logits and counts its misses;
/// the knobs reach the latent rows (two experts a token change the logits). Then the routing itself with logits:
/// substitution ranks the resident spares by logit plus bias, and the skips keep the heaviest by probability.
func nemochonkQualityLevels() throws {
    let home = NSHomeDirectory() + "/nemochonk-work/"
    let environment = ProcessInfo.processInfo.environment
    let paths = [
        environment["ORIGAMI_NEMOCHONK_TINY"] ?? home + "fixture/tiny-nemochonk.gguf",
        environment["ORIGAMI_NEMOCHONK_TINY_FLASH"] ?? home + "fixture-flash/tiny-nemochonk-flash.gguf",
    ]
    guard paths.allSatisfy({ FileManager.default.fileExists(atPath: $0) }) else {
        throw FixtureUnavailable(description: "set ORIGAMI_NEMOCHONK_TINY and ORIGAMI_NEMOCHONK_TINY_FLASH to the tiny NemoChonk GGUFs")
    }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    var problems: [String] = []
    let prompt = [1, 1300, 1401, 1502, 1033, 1300, 1401]
    for path in paths {
        let weights = try FamilyWeights(gguf: GGUFSource(URL(fileURLWithPath: path)), device: device)
        let least = (try makeFamilyModel(weights, expertBudget: 64 << 20, context: 512) { _ in } as! NemoChonkModel).experts.leastBytes
        let model = try makeFamilyModel(weights, expertBudget: least, context: 512) { _ in } as! NemoChonkModel
        let name = URL(fileURLWithPath: path).lastPathComponent
        func decode(_ dial: QualityDial) throws -> (logits: [[Float]], misses: Int) {
            try model.reset()
            model.routing = .exact
            var logits = try model.forward(prompt)
            let before = model.expertMisses.values.reduce(0, +)
            var rows: [[Float]] = []
            for _ in 0..<24 {
                model.routing = dial.step(after: logits)
                logits = try model.forward([logits.indices.max { logits[$0] < logits[$1] }!])
                rows.append(logits)
            }
            model.routing = .exact
            return (rows, model.expertMisses.values.reduce(0, +) - before)
        }
        func bits(_ rows: [[Float]]) -> [UInt32] { rows.flatMap { $0.map(\.bitPattern) } }
        let exact = try decode(.exact)
        if exact.misses == 0 { problems.append("\(name): exact decode never missed with the smallest pool") }
        for level in QualityDial.offered(.nemochonk).dropFirst() {
            let run = try decode(QualityDial.level(level)!.offered(by: .nemochonk))
            if !run.logits.allSatisfy({ $0.allSatisfy(\.isFinite) }) { problems.append("\(name): \(level) logits not finite") }
            FileHandle.standardError.write(Data("nemochonk \(name) \(level): \(run.misses) misses against exact's \(exact.misses)\n".utf8))
        }
        if bits(try decode(QualityDial(expertsPerToken: 2)).logits) == bits(exact.logits) {
            problems.append("\(name): two experts a token decode exact's logits")
        }
        if bits(try decode(.exact).logits) != bits(exact.logits) { problems.append("\(name): exact differs after the levels ran") }
    }
    // Routing on logits (Flash): the sigmoid keeps the logits' order, the bias moves the selection only.
    let logits: [Float] = [3, -1, 1, -3, 2, 0, -4, 1.5]
    let probs = logits.map { 1 / (1 + exp(-$0)) }
    let bias: [Float] = [0, 2.5, 0, 0, 0, 0, 0, -2]
    func pick(_ dial: QualityDial, _ resident: Set<Int>?) -> [Int] {
        FamilyRouting.select(
            probs: probs, bias: bias, k: 4, dial: dial, resident: resident, normalize: true, scale: 1, sum: { $0 }, logits: logits
        ).map(\.expert)
    }
    // Logit + bias: 3, 1.5, 1, -3, 2, 0, -4, -0.5: top 4 = 0, 4, 1, 2; spares by score 5, 7, 3, 6.
    if pick(.exact, nil) != [0, 4, 1, 2] { problems.append("trained top 4 on logits \(pick(.exact, nil))") }
    if pick(QualityDial(lateMiss: .substitute), [0, 1, 7, 5]) != [0, 5, 1, 7] {
        problems.append("substitution on logits \(pick(QualityDial(lateMiss: .substitute), [0, 1, 7, 5]))")
    }
    // Late-miss skip with only 1 resident: the heaviest by probability (0) stays though missing; 4 and 2 go.
    if pick(QualityDial(lateMiss: .skip), [1]) != [0, 1] {
        problems.append("late-miss skip on logits \(pick(QualityDial(lateMiss: .skip), [1]))")
    }
    guard problems.isEmpty else { throw EngineError("NemoChonk levels: " + problems.joined(separator: "; ")) }
}
