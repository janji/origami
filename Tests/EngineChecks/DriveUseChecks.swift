import Foundation
import Metal
import OrigamiEngine

/// `DriveActivity` keeps a prompt's passes apart: decode's totals are the same with and without a prompt window between
/// decode's, and the prompt's own totals add up to its window.
func driveActivityPromptApart() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Prompt drive activity: " + what) } }
    final class Clock: @unchecked Sendable { var now: UInt64 = 0 }
    func run(prompt: Bool) -> (decode: DriveActivity.Totals, prompt: DriveActivity.Totals) {
        let clock = Clock()
        let activity = DriveActivity(lanes: 2) { clock.now }
        func pass(from start: UInt64, prompt: Bool) {
            clock.now = start * 1_000_000
            activity.window(true, prompt: prompt)
            let other = activity.enter(.reads)
            activity.began(0)
            clock.now += 3_000_000
            activity.ended(0, bytes: 100)
            activity.restore(other)
            clock.now += 2_000_000
            activity.window(false, prompt: prompt)
        }
        pass(from: 0, prompt: false)
        if prompt { pass(from: 10, prompt: true) }
        pass(from: 20, prompt: false)
        clock.now = 40_000_000
        return (activity.snapshot, activity.promptSnapshot)
    }
    let (alone, with) = (run(prompt: false), run(prompt: true))
    try require(DriveActivity.notes(alone.decode) == DriveActivity.notes(with.decode), "a prompt's pass changed decode's totals")
    try require(alone.prompt.wall.allSatisfy { $0 == 0 }, "decode's passes counted as a prompt's")
    let ms = { (s: Double) in (s * 1e3).rounded() }
    try require(
        with.prompt.wall.map(ms) == [3, 0, 2] && with.prompt.busy[0].map(ms) == [3, 0, 0] && with.prompt.bytes[0] == [100, 0, 0]
            && with.prompt.idle[1].map(ms) == [3, 0, 2], "prompt totals \(with.prompt)")
}

/// A guess pressure refused counts as asked for later only when the layer's own fetch then wants that expert, once.
func familyRefusedGuessAskedFor() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Refused guesses: " + what) } }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-family-refused-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(try expertFixtureGGUF(in: folder)), device: device)
    let saved = FamilyExperts.slabBytes
    FamilyExperts.slabBytes = 1
    defer { FamilyExperts.slabBytes = saved }
    let ledger = try MemoryLedger(ceiling: 32 << 20, transientMargin: 1, availableFloor: 1)
    let pool = try FamilyExperts(weights: weights, budget: 4 * (212_992 + 114_688))
    pool.ledger = ledger
    ledger.setOptionalGrowthAllowed(false)
    _ = try pool.fetch(layer: 1, experts: [0, 1], decode: true)
    pool.prefetch(layer: 2, experts: [0, 1])
    _ = try pool.fetch(layer: 2, experts: [1, 2], decode: true)
    _ = try pool.fetch(layer: 2, experts: [0, 1], decode: true)
    let model = pool.counters.guessDrives[1]
    try require(
        model.refusedPressure == 2 && model.refusedAskedFor == 1 && model.refusedConfidenceAskedFor == 0,
        "\(model.refusedPressure) refused, \(model.refusedAskedFor) asked for later")
    try require(
        pool.counters.overlapTiming["guess.model_drive.refused_asked_for"] == 1, "the count is not among the phase counters")
}
