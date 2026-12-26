import Foundation
import OrigamiEngine

/// Automatic mode (`MemoryGovernorPolicy.automatic`) on a 32 GB Mac whose other apps hold what each case says, a check every
/// 2 s and caches that fill and leave at once: it takes what is free within seconds and in one step, gives back what
/// another app takes and no more, takes it again when that app quits, sits out a dip, answers a warning once, and after a
/// growth that was cut keeps to that level for minutes.
func memoryAutomaticFollowsFreeMemory() throws {
    let gb: UInt64 = 1_000_000_000
    struct Mac {
        var policy = MemoryGovernorPolicy(
            mode: .automatic, cap: 24_000_000_000, floor: 4_000_000_000, minimum: 5_000_000_000, swapouts: 0)
        var usable: UInt64
        var now: TimeInterval = 0
        var changes: [(at: TimeInterval, to: UInt64)] = []
        /// `seconds` with the other apps at `others`; `held` in the caches (the whole budget by default).
        mutating func run(_ seconds: TimeInterval, others: UInt64, held: UInt64? = nil, pressure: MemoryPressureLevel = .normal) {
            let end = now + seconds
            while now < end {
                let reserved = held ?? usable
                let used = others + reserved
                if let change = policy.step(
                    now: now, available: used < 32_000_000_000 ? 32_000_000_000 - used : 0, reserved: reserved, usable: usable,
                    swapouts: 0, pressure: pressure)
                {
                    usable = change.target
                    changes.append((now, usable))
                }
                now += 2
            }
        }
    }
    func expect(_ condition: Bool, _ what: String, _ mac: Mac) throws {
        guard condition else {
            throw EngineError("automatic memory: \(what): \(mac.changes.map { "\(Int($0.at)) s \(Double($0.to) / 1e9)" })")
        }
    }

    // 20 GB are left with the floor kept: all but 1 GB of it, 10 s on, in one step.
    var mac = Mac(usable: 14 * gb)
    mac.run(60, others: 8 * gb)
    try expect(mac.changes.count == 1 && mac.changes[0] == (10, 19 * gb), "free memory was not taken at once", mac)
    // Another app takes 4 GB: down to what it leaves, within seconds, and no further.
    mac.run(60, others: 12 * gb)
    try expect(mac.usable == 16 * gb && mac.changes.count == 2 && mac.changes[1].at <= 66, "another app's memory", mac)
    // It came within two minutes of the growth: the brake holds that level for five minutes, then all of it comes back.
    let braked = mac.changes[1].at
    mac.run(600, others: 8 * gb)
    try expect(
        mac.changes.count == 3 && mac.usable == 19 * gb && mac.changes[2].at >= braked + MemoryGovernorPolicy.brakeSeconds
            && mac.changes[2].at <= braked + MemoryGovernorPolicy.brakeSeconds + 14, "after the brake", mac)
    // Long after a growth there is no brake: the app comes and goes, and the budget is back within seconds.
    mac.run(300, others: 8 * gb)
    mac.run(30, others: 12 * gb)
    let quit = mac.now
    mac.run(30, others: 8 * gb)
    try expect(mac.changes.count == 5 && mac.usable == 19 * gb && mac.changes[4].at <= quit + 12, "the app quit", mac)

    // Free memory 0.8 GB under the floor is a dip, not a cut; under half the floor it is one at once.
    var dip = Mac(usable: 19 * gb)
    dip.run(120, others: 9_800_000_000)
    try expect(dip.changes.isEmpty, "a dip cost budget", dip)
    dip.run(2, others: 12 * gb)
    try expect(dip.changes.count == 1 && dip.usable == 16 * gb, "a sudden shortage", dip)

    // macOS warns with the floor free: nothing for 4 s, then 1 GB, and no more until that has left the caches.
    var warned = Mac(usable: 18 * gb)
    warned.run(4, others: 8 * gb, pressure: .warning)
    try expect(warned.changes.isEmpty, "a brief warning cost budget", warned)
    warned.run(20, others: 8 * gb, held: 18 * gb, pressure: .warning)
    try expect(warned.changes.count == 1 && warned.usable == 17 * gb, "a cut before the last one left", warned)
    warned.run(6, others: 8 * gb, pressure: .warning)
    try expect(warned.changes.count == 2 && warned.usable == 16 * gb, "a warning that lasts", warned)
    // A critical one does not wait.
    var critical = Mac(usable: 18 * gb)
    critical.run(2, others: 8 * gb, pressure: .critical)
    try expect(critical.usable == 15 * gb, "a critical warning", critical)
}
