import Foundation
import OrigamiEngine

/// Usage counts decay (`HotCopy.halved`): after a workload shift the new experts overtake the old within
/// `2 * HotCopy.decayTokens` tokens, and do not without the halving; a halving never leaves fewer counts than its floor.
func usageCountsDecay() throws {
    func require(_ ok: Bool, _ what: @autoclosure () -> String) throws { if !ok { throw EngineError("usage decay: " + what()) } }
    let bound = 2 * HotCopy.decayTokens
    // Per-reply merges of 1,000 tokens (8 uses per token here), as `FamilyServingBackend` does.
    let perToken = 8
    let floor = HotCopy.decayTokens * perToken
    for decays in [true, false] {
        var earlier = Dictionary(uniqueKeysWithValues: (0..<8).map { ($0, 1_000_000) })
        var model: [Int: Int] = [:]
        var halvedAt: [Int: Int] = [:]
        var passed: Int?
        for reply in 1...(bound / 1_000) {
            for key in 100..<108 { model[key, default: 0] += 1_000 }
            var uses = HotCopy.mergeUses(earlier, HotCopy.added(model, since: halvedAt))
            if decays, let halved = HotCopy.halved(uses, [:], floor: floor) {
                uses = halved.uses
                earlier = halved.uses
                halvedAt = model
                try require(uses.values.reduce(0, +) >= floor, "family total \(uses.values.reduce(0, +)) under \(floor)")
            }
            if passed == nil, (100..<108).allSatisfy({ (uses[$0] ?? 0) > (uses[0] ?? 0) }) { passed = reply * 1_000 }
        }
        try require((passed != nil) == decays, "family overtaking with decay \(decays): \(String(describing: passed))")
    }
    // Below the bound nothing changes; a key counted once stays counted.
    try require(HotCopy.halved([1: 5], [:], floor: 10) == nil, "halved below the bound")
    try require(
        HotCopy.halved([1: 1, 2: 39], [3: 1], floor: 10).map { $0.uses == [1: 1, 2: 10] && $0.misses == [3: 1] } == true, "rounding")
}
