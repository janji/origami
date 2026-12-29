import Foundation
import OrigamiEngine

private let gb: UInt64 = 1_000_000_000
private let mib: UInt64 = 1 << 20

private func cutRequire(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("memory cuts: " + what) } }

/// Automatic memory on a 32 GB Mac (ceiling 24.05 GB, floor 3.22 GB, the least budget 6.3 GB), a check at the time each case
/// says; `swapped`: MiB macOS wrote to swap since the last check.
private struct CutMac {
    var policy: MemoryGovernorPolicy
    var usable: UInt64
    var held: UInt64
    var free: UInt64
    var swapouts: UInt64 = 0
    /// Of `free`, what a context's files take back.
    var files: UInt64 = 0
    init(usable: UInt64, held: UInt64, free: UInt64, regrows: UInt64? = nil) {
        policy = MemoryGovernorPolicy(
            mode: .automatic, cap: 24_050_000_000, floor: 3_220_000_000, minimum: 6_300_000_000, swapouts: 0, regrows: regrows)
        (self.usable, self.held, self.free) = (usable, held, free)
    }
    mutating func check(_ now: TimeInterval, swapped: Double = 0, pressure: MemoryPressureLevel = .normal) -> MemoryGovernorPolicy.Decision?
    {
        swapouts += UInt64(swapped * Double(mib))
        let change = policy.step(
            now: now, available: free, reserved: held, usable: usable, swapouts: swapouts, pressure: pressure,
            growable: free - files)
        if let change { usable = change.target }
        return change
    }
    /// Checks every 2 s from `from` to `to`: the time of the first change, or nil.
    mutating func run(_ from: TimeInterval, _ to: TimeInterval) -> TimeInterval? {
        for now in stride(from: from, through: to, by: 2) where check(now) != nil { return now }
        return nil
    }
}

/// Three recorded cuts. A load whose caches were still empty had 243 MiB swapped 4 s after its first cut: the budget fell
/// from 20.8 GB to the least there is, because the second cut was counted from the little the caches held. And two small
/// swaps (5.3 and 1.9 MiB) seconds after a growth: the cut is what free memory lost since, and it holds for minutes. A Mac
/// really short of memory is still cut hard, at once.
func memoryCutFitsTheSignal() throws {
    func loading() throws -> CutMac {
        var mac = CutMac(usable: 24_050_000_000, held: 4_600_000_000, free: 22_500_000_000)
        try cutRequire(
            mac.check(0, swapped: 2_941)?.reason == .swap && (20_700_000_000...20_900_000_000).contains(mac.usable),
            "the first cut of the load: \(mac.usable)")
        return mac
    }
    var load = try loading()
    let second = load.check(4, swapped: 242.64)
    try cutRequire(
        second?.reason == .swap && load.usable >= 19_400_000_000 && load.usable <= 19_800_000_000,
        "243 MiB of swap with 22 GB free left \(load.usable) bytes of 20.8 GB")
    // The same moment with memory really gone, a critical warning, and a warning that lasts: down to what is left or held.
    var gone = try loading()
    gone.free = gb
    try cutRequire(gone.check(4, swapped: 242.64) != nil && gone.usable == 6_300_000_000, "memory gone: \(gone.usable)")
    var critical = try loading()
    critical.held = 18 * gb
    critical.free = 9 * gb
    try cutRequire(critical.check(4, pressure: .critical) != nil && critical.usable == 15 * gb, "critical: \(critical.usable)")
    var warned = CutMac(usable: 20 * gb, held: 18 * gb, free: 6 * gb)
    _ = warned.check(0, pressure: .warning)
    try cutRequire(warned.check(4, pressure: .warning) != nil && warned.usable == 17 * gb, "a warning that lasts: \(warned.usable)")
    // Full caches and swapping that goes on: each check takes what was swapped and 1 GB more, so memory is given back.
    var full = CutMac(usable: 20 * gb, held: 20 * gb, free: 3 * gb)
    _ = full.check(0, swapped: 300)
    for now in [2.0, 4, 6] {
        full.held = full.usable
        full.free = 3 * gb
        let before = full.usable
        try cutRequire(
            full.check(now, swapped: 100) != nil && before - full.usable >= gb + 100 * mib, "swap that goes on: \(before) to \(full.usable)"
        )
    }

    // Grown to 20.6 and 20.9 GB; 8 and 36 s later the free memory is no longer there and a little is swapped.
    for (swapped, after, left) in [(5.31, 8.0, 17_350_000_000 as UInt64), (1.88, 36.0, 19_700_000_000)] {
        let held: UInt64 = 16 * gb
        var mac = CutMac(usable: 16 * gb, held: held, free: 8_900_000_000)
        let grew = mac.run(0, 20)
        try cutRequire(grew == 10 && mac.usable == 20_680_000_000, "the growth: \(String(describing: grew)) \(mac.usable)")
        mac.free = left + 3_220_000_000 - held
        _ = mac.check(10 + after - 2, swapped: 1)
        try cutRequire(
            mac.check(10 + after, swapped: swapped)?.reason == .swap && mac.usable <= left && left - mac.usable < 10 * mib
                && mac.usable > held, "\(swapped) MiB of swap: \(mac.usable), \(left) were left")
        // The memory is free again at once: this growth was taken back within two minutes, so the next waits five.
        mac.free = 8_900_000_000
        let again = mac.run(12 + after, 1_000)
        try cutRequire(
            again.map { $0 >= 10 + after + MemoryGovernorPolicy.brakeSeconds && $0 <= 26 + after + MemoryGovernorPolicy.brakeSeconds }
                == true,
            "grew again after \(String(describing: again)) s")
    }
}

/// A load that found 1.3 GB free starts with 3.9 GB; the memory is back 2 s later, and so is the budget at the second calm
/// check: to the level this Mac kept lately, the rest after the usual quiet. A Mac that stays short keeps the small start,
/// and long after the load the usual quiet counts.
func memoryStartRegrowsAtOnce() throws {
    func start(_ regrows: UInt64) -> CutMac { CutMac(usable: 3_900_000_000, held: 5_800_000_000, free: 1_300_000_000, regrows: regrows) }
    var mac = start(24_050_000_000)
    try cutRequire(mac.check(0) == nil, "a start with little free memory changed at once")
    mac.free = 21 * gb
    try cutRequire(mac.run(2, 30) == 4 && mac.usable == 22_580_000_000, "back after a bad moment: \(mac.usable)")
    var kept = start(18 * gb)
    _ = kept.check(0)
    kept.free = 21 * gb
    try cutRequire(kept.run(2, 30) == 4 && kept.usable == 18 * gb, "the level this Mac kept: \(kept.usable)")
    try cutRequire(kept.run(6, 40) == 16 && kept.usable == 22_580_000_000, "the rest: \(kept.usable)")
    var short = start(24_050_000_000)
    try cutRequire(short.run(0, 60) == nil && short.usable == 3_900_000_000, "grew without free memory: \(short.usable)")
    short.free = 21 * gb
    try cutRequire(short.run(62, 100) == 72, "a minute after the load the usual quiet did not count")
}

/// What the status, `origami status` and the page call "lower for now" (`SlowedBy.reduced`) is measured against what free
/// memory allows at this moment, not the ceiling; and a cut counts against requests for five minutes.
func memoryStatusFollowsFreeMemory() throws {
    let ledger = try MemoryLedger(ceiling: 25 * gb, transientMargin: gb, availableFloor: 3 * gb, budgetMode: .automatic)
    let governor = MemoryGovernor(
        ledger: ledger, memory: OrigamiMemory(cap: 24 * gb, start: 24 * gb, floor: 3 * gb, minimum: 6 * gb),
        trim: { 0 }, log: { _ in }, initialSwapouts: 0)
    func reduced() -> Bool { SlowedBy.reduced(budget: Double(ledger.usableBytes), target: Double(governor.target)) }
    // Another app holds the rest: 17 GB is all there is.
    ledger.setUsable(17 * gb)
    governor.measured(reserved: 17 * gb, available: 3_400_000_000)
    try cutRequire(governor.target == 17 * gb && !reduced(), "other apps' memory: target \(governor.target)")
    // It quits: until the budget has followed, it is lower than it may be. Never above the ceiling.
    governor.measured(reserved: 17 * gb, available: 9 * gb)
    try cutRequire(governor.target == 22 * gb && reduced(), "memory free again: target \(governor.target)")
    governor.measured(reserved: 17 * gb, available: 20 * gb)
    try cutRequire(governor.target == 24 * gb && reduced(), "above the ceiling: target \(governor.target)")
    // A cut from 17 to 14 GB counts 3 GB against the requests that run in the next five minutes, then no more.
    let cut = ProcessInfo.processInfo.systemUptime - 1_000
    governor.apply(
        .init(target: 14 * gb, reason: .available, freshSwap: 0), usable: 17 * gb, available: gb, footprint: 0, reserved: 17 * gb,
        now: cut)
    governor.markDeficit(now: cut)
    governor.markDeficit(now: cut + MemoryGovernorPolicy.brakeSeconds + 1)
    let total = governor.budgetDeficitGBSeconds()
    try cutRequire(total > 900 && total < 910, "a 3 GB cut counted \(total) GB-seconds")
}

/// A context kept in files (6.8 GB) while a prompt is read: macOS shows its pages as free, but they are held already and the
/// reply needs them back. The budget grew into them, and was cut when the reply began. Growth now leaves them out; a cut
/// goes by all that is free, since a prompt's quick passes keep some of the files held.
func memoryPromptLeavesContextFiles() throws {
    let files: UInt64 = 6_800_000_000
    var reading = CutMac(usable: 17_700_000_000, held: 17_700_000_000, free: 10_300_000_000)
    var counted = reading
    try cutRequire(counted.run(0, 60) == 10 && counted.usable > 22 * gb, "without the files the case grows: \(counted.usable)")
    reading.files = files
    try cutRequire(reading.run(0, 120) == nil, "grew into the context's files: \(reading.usable)")
    // The reply begins: the pages are held and no longer free. Nothing to cut.
    (reading.free, reading.files) = (reading.free - files, 0)
    try cutRequire(reading.run(122, 240) == nil, "cut when the reply began: \(reading.usable)")
    // Memory another app gives back is still taken while the prompt is read.
    var spare = CutMac(usable: 14 * gb, held: 14 * gb, free: 14_020_000_000)
    spare.files = files
    try cutRequire(spare.run(0, 60) == 10 && spare.usable == 17 * gb, "free memory beside the files: \(spare.usable)")

    // Idle: neither may take the files. Reading: growth only. Writing (nothing given): both go by all of it.
    let idle = MemoryGovernor.free(10 * gb, fileBacked: 9 * gb, own: (files, true))
    let read = MemoryGovernor.free(10 * gb, fileBacked: 9 * gb, own: (files, false))
    let wrote = MemoryGovernor.free(10 * gb, fileBacked: 9 * gb, own: (0, false))
    try cutRequire(idle.now == 10 * gb - files && idle.growable == 10 * gb - files, "idle: \(idle)")
    try cutRequire(read.now == 10 * gb && read.growable == 10 * gb - files, "reading: \(read)")
    try cutRequire(wrote.now == 10 * gb && wrote.growable == 10 * gb, "writing: \(wrote)")
    try cutRequire(MemoryGovernor.free(gb, fileBacked: gb, own: (files, false)).growable == 0, "less free than the files take")
}
