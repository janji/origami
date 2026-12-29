import Darwin
import Foundation

/// Automatic follows what the other apps leave (`MemoryGovernorPolicy.automatic`): all of it above the floor, given back as
/// they take it and claimed again seconds after they free it. An explicit limit is the user's ceiling and starting target;
/// only actual pressure, fresh swapping or a hard physical-ceiling overrun reduces its allowance, and after a cut it
/// regrows to the level that held, then half the way to the cap per 40 s quiet with memory to spare.
public enum MemoryBudgetMode: String, Sendable, Codable {
    case automatic, explicit
}

/// XNU's read-only sysctl exports Dispatch memory-pressure levels, not a free-page estimate.
public enum MemoryPressureLevel: UInt32, Sendable, Codable {
    case normal = 1
    case warning = 2
    case critical = 4
    public var isElevated: Bool { self != .normal }

    /// Nil means unsupported or unrecognized; it must not be interpreted as pressure.
    /// XNU: bsd/kern/kern_memorystatus_notify.c, sysctl_memorystatus_vm_pressure_level.
    public static func current() -> Self? {
        var raw: UInt32 = 0
        var size = MemoryLayout<UInt32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &raw, &size, nil, 0) == 0,
            size == MemoryLayout<UInt32>.size
        else { return nil }
        return Self(rawValue: raw)
    }
}

/// Deterministic governor decisions. Inputs are supplied snapshots and monotonic time;
/// this type neither probes the host nor allocates or releases model memory.
package struct MemoryGovernorPolicy: Sendable {
    package enum Reason: Sendable, Equatable {
        case warning, critical, swap, footprint, available, recovery, growthRetry
        /// A cut the Mac asked for (pressure events, fresh swap, short free memory), not the process holding to its own
        /// ceiling: what `origami tune --memory` counts against a limit, the same on every model.
        package var isPressure: Bool { [.warning, .critical, .swap, .available].contains(self) }
    }
    package struct Decision: Sendable, Equatable {
        package let target: UInt64
        package let reason: Reason
        package let freshSwap: UInt64
        package init(target: UInt64, reason: Reason, freshSwap: UInt64) {
            (self.target, self.reason, self.freshSwap) = (target, reason, freshSwap)
        }
    }
    private let mode: MemoryBudgetMode
    private let cap, hardCeiling, floor, minimum: UInt64
    private var observedSwapouts: UInt64
    private var sampledSwapouts: UInt64
    private var swapWindowStart: TimeInterval?
    private var swapWindowBytes: UInt64 = 0
    private var swapWindowSamples = 0
    private var pendingSwapRelief = false
    private var lastShrink: TimeInterval = -.infinity
    private var lastShrinkWasUrgent = false
    private var quietSince: TimeInterval?
    private var lastGrowth: TimeInterval?
    private var stableSince: TimeInterval?
    private var recoveryBackoff = 0
    /// The level the last cut left, which regrowth does not pass until 40 s quiet with free memory to spare raise it
    /// half way to the cap (`raised`); nil means the whole cap.
    private var held: UInt64?
    /// Optional allocations stop on real distress even when no further budget reduction is
    /// possible. A quiet recovery interval reopens admission without reducing the saved cap.
    package private(set) var optionalGrowthInhibited = false
    /// Qwen prompt read-ahead (it only fills slots of the cache the current budget already holds) stops only while the
    /// pressure is live: an elevated level, a swap relief, an overrun or short free memory at this step, or a cut still
    /// settling. The recovery after it narrows them through the smaller cache, not through this flag.
    package private(set) var optionalReadsPaused = false
    private var settleUntil: TimeInterval = -.infinity
    private var growthQuietSince: TimeInterval?
    private static let gb: UInt64 = 1_000_000_000
    /// Free memory a growth step keeps above the floor (`fit`'s slack in `step`); a prompt read's arena loan keeps it too.
    package static let growthSlack: UInt64 = gb
    package static let recoveryInterval: TimeInterval = 20
    /// Automatic mode: the calm before the budget grows; how long macOS may warn with free memory above the floor before that
    /// costs 1 GB; how long a cut may take to leave before another is made on the same signal; how soon after a growth a cut
    /// counts against it, how long the budget then keeps to the level of that cut (doubled each time, to four times), and the
    /// time without one that forgives it.
    package static let automaticQuiet: TimeInterval = 10, warningPatience: TimeInterval = 4, releaseWait: TimeInterval = 30
    /// How far under the floor free memory may dip in automatic mode before others' use costs budget: what is free moves by
    /// hundreds of MB from second to second, and macOS seldom warns there (under 1% of samples over eight days of use).
    package static let dip: UInt64 = gb
    package static let brakeRegret: TimeInterval = 120, brakeSeconds: TimeInterval = 300, brakeCalm: TimeInterval = 3_600
    /// A load that began under the level this Mac kept (`regrows`) goes back to it after two calm checks (they come every
    /// 2 s), as long as nothing was cut or grown yet and for this long after the first check.
    package static let startQuiet: TimeInterval = 1.5, startSpan: TimeInterval = 30
    private var regrows: UInt64?, regrowsUntil: TimeInterval?
    private var elevatedSince: TimeInterval?, lowSince: TimeInterval?
    /// The most room seen since free memory went low, and the least since it was calm: neither a cut nor a growth goes by
    /// one second's figure.
    private var lowLeft: UInt64 = 0, calmFit: UInt64 = .max
    /// The brake: the level the budget keeps to, and until when; `brakes`, how many in a row.
    package private(set) var brake: (level: UInt64, until: TimeInterval)?
    private var brakes = 0
    // A global counter cannot attribute a small isolated write to this process. Two
    // distinct increases within ten seconds, or a 64 MiB burst, warrant swap relief.
    private static let swapWindow: TimeInterval = 10
    private static let swapBurst: UInt64 = 64 * 1_024 * 1_024

    /// `start`: a level under the cap the budget begins at (a measured limit under the automatic ceiling). It is held
    /// like the level a cut left: the budget passes it only after 40 s quiet with free memory to spare.
    /// `regrows`: automatic mode, the level this Mac kept lately: a load that found little free memory goes back to it at
    /// once when memory is free (`startQuiet`).
    package init(
        mode: MemoryBudgetMode, cap: UInt64, floor: UInt64, minimum: UInt64, swapouts: UInt64, hardCeiling: UInt64? = nil,
        start: UInt64? = nil, regrows: UInt64? = nil
    ) {
        let targetCap = min(cap, hardCeiling ?? cap)
        held = start.flatMap { $0 < targetCap ? $0 : nil }
        self.mode = mode
        self.regrows = regrows
        self.cap = targetCap
        self.hardCeiling = hardCeiling ?? cap
        self.floor = floor
        self.minimum = min(minimum, targetCap)
        observedSwapouts = swapouts
        sampledSwapouts = swapouts
    }

    private static func add(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let (value, overflow) = a.addingReportingOverflow(b)
        return overflow ? .max : value
    }
    private static func subtract(_ a: UInt64, _ b: UInt64) -> UInt64 { a > b ? a - b : 0 }
    /// The held level after one quiet recovery step from `level`: half the gap to `cap`, at least 1 GB, at most `spare`
    /// (free memory above the floor and 1 GB); nil once that reaches the cap.
    package static func raised(_ level: UInt64, cap: UInt64, spare: UInt64) -> UInt64? {
        let step = min(max(subtract(cap, level) / 2, gb), spare)
        return add(level, step) < cap ? level + step : nil
    }
    package static func fit(reserved: UInt64, available: UInt64, floor: UInt64, slack: UInt64 = 0) -> UInt64 {
        subtract(add(reserved, available), add(floor, slack))
    }
    /// What automatic mode grows to with `room` (`fit` less `growthSlack`) now: `usable` itself unless the room is half a GB
    /// above it or reaches the cap, so that harmless changes in what is free do not resize the caches.
    package static func reachable(room: UInt64, usable: UInt64, cap: UInt64) -> UInt64 {
        let grown = min(cap, room)
        return grown > usable && (grown - usable > gb / 2 || grown == cap) ? grown : usable
    }

    package mutating func step(
        now: TimeInterval, available: UInt64, reserved: UInt64, usable: UInt64,
        swapouts: UInt64, pressure: MemoryPressureLevel, footprint: UInt64 = 0,
        kept: UInt64? = nil, regain: UInt64? = nil, growable: UInt64? = nil
    ) -> Decision? {
        // A reset or unavailable counter must not underflow into a fictitious swap burst.
        if swapouts < sampledSwapouts {
            observedSwapouts = swapouts
            sampledSwapouts = swapouts
            swapWindowStart = nil
            swapWindowBytes = 0
            swapWindowSamples = 0
            pendingSwapRelief = false
        }
        let sampled = Self.subtract(swapouts, sampledSwapouts)
        sampledSwapouts = swapouts
        if let start = swapWindowStart, now - start >= Self.swapWindow {
            swapWindowStart = nil
            swapWindowBytes = 0
            swapWindowSamples = 0
        }
        if sampled > 0 {
            if swapWindowStart == nil { swapWindowStart = now }
            swapWindowBytes = Self.add(swapWindowBytes, sampled)
            swapWindowSamples = min(2, swapWindowSamples + 1)
        }
        let fresh = swapouts > observedSwapouts ? swapouts - observedSwapouts : 0
        let overrun = Self.subtract(footprint, hardCeiling)
        let lowAvailable = mode == .automatic && available < Self.subtract(floor, Self.dip)
        // One small increment alone is another app's page going out, in either mode: a burst, pressure or an overrun cuts.
        if fresh > 0,
            pressure.isElevated || overrun > 0
                || swapWindowBytes >= Self.swapBurst || swapWindowSamples >= 2
        {
            pendingSwapRelief = true
        }
        let swapRelief = fresh > 0 && pendingSwapRelief
        let distressed = fresh > 0 || pressure != .normal || overrun > 0 || lowAvailable
        if distressed {
            quietSince = nil
            stableSince = nil
        }
        // A pressure reversal shortly after attempted recovery calls for a slower pace;
        // a retry may allocate nothing, so this is not causal attribution of pressure.
        // Back off temporarily, never lower the user's immutable target. Count one
        // reversal per growth, not each callback from the same pressure episode.
        // Automatic mode has its own answer, the brake, and needs `lastGrowth` for it.
        if swapRelief || pressure.isElevated || overrun > 0 || lowAvailable,
            mode == .explicit, let grew = lastGrowth, now - grew <= 2 * Self.recoveryInterval
        {
            recoveryBackoff = min(2, recoveryBackoff + 1)
            lastGrowth = nil
        }

        optionalReadsPaused = swapRelief || pressure.isElevated || overrun > 0 || lowAvailable || now < settleUntil
        if swapRelief || pressure.isElevated || overrun > 0 || lowAvailable {
            optionalGrowthInhibited = true
            growthQuietSince = nil
        } else if optionalGrowthInhibited {
            if distressed {
                growthQuietSince = nil
            } else {
                let since = growthQuietSince ?? now
                growthQuietSince = since
                let interval = mode == .automatic ? Self.automaticQuiet : Self.recoveryInterval * Double(1 << recoveryBackoff)
                if now - since >= interval {
                    optionalGrowthInhibited = false
                    growthQuietSince = nil
                }
            }
        }

        if mode == .automatic {
            return automatic(
                now: now, available: available, reserved: reserved, usable: usable, swapouts: swapouts,
                swapped: swapRelief ? fresh : 0, pressure: pressure, overrun: overrun, distressed: distressed,
                growable: growable ?? available)
        }
        var target = usable
        var reason = Reason.available
        if swapRelief {
            // A first signal lowers the budget by the swap plus 1 GB (memory held above that level goes back to macOS);
            // a signal within `swapWindow` of the last cut means pressure persists, and the cut is taken from what is
            // held, as before. Either way the budget drops at least 1 GB per settled signal and growth stops at once.
            let step = Self.add(fresh, Self.gb)
            let from = now - lastShrink <= Self.swapWindow ? min(usable, reserved) : usable
            target = min(target, Self.subtract(from, step))
            reason = .swap
        }
        if pressure != .normal {
            let pressureTarget = Self.subtract(reserved, pressure == .critical ? 3 * Self.gb : Self.gb)
            if pressureTarget <= target {
                target = pressureTarget
                reason = pressure == .critical ? .critical : .warning
            }
        }
        if overrun > 0 {
            // Footprint includes unreserved framework/driver memory. Respect the immutable
            // process ceiling (including its declared transient margin), not a temporary
            // lower usable budget whose old cache slabs may still be retiring.
            let footprintTarget = Self.subtract(reserved, Self.add(overrun, Self.gb / 4))
            if footprintTarget <= target {
                target = footprintTarget
                reason = .footprint
            }
        }
        target = min(cap, max(target, minimum))
        // Repeated callbacks cannot repeatedly trim the same not-yet-released slabs. A new
        // critical state or hard-ceiling overrun can escalate a weaker trim at once;
        // subsequent urgent trims wait for the previously released slabs to retire.
        let urgent = pressure == .critical || overrun > 0
        let interval: TimeInterval = swapRelief || urgent ? 2 : 8
        let escalated = urgent && !lastShrinkWasUrgent
        let settling = now - lastShrink < interval && !escalated
        if !settling || !swapRelief {
            observedSwapouts = swapouts
            pendingSwapRelief = false
        }
        if target < usable, overrun > 0 || usable - target > Self.gb / 4, !settling {
            lastShrink = now
            lastShrinkWasUrgent = urgent
            settleUntil = now + interval
            optionalReadsPaused = true
            quietSince = nil
            // A cut that takes nothing (a model just loaded holds less than the least budget, its cache still empty) says
            // nothing of what this Mac keeps: regrowth is not held under it.
            if reserved > target { held = target }
            return Decision(target: target, reason: reason, freshSwap: fresh)
        }
        guard !distressed else { return nil }
        let available = growable ?? available

        let stable = stableSince ?? now
        stableSince = stable
        if recoveryBackoff > 0 {
            if now - stable >= 6 * Self.recoveryInterval {
                recoveryBackoff -= 1
                stableSince = now
            }
        } else if now - stable >= 2 * Self.recoveryInterval, let level = held, usable >= level, let kept = regain ?? kept,
            level < min(cap, kept), available >= Self.add(Self.subtract(min(cap, kept), level), floor / 2)
        {
            // Quiet this long under the level this Mac kept lately: back to it in one go. That level is already half way
            // down from where the squeeze began, so it does not wait for 2 GB to spare, only for the squeeze to be over
            // and for half the floor to stay free after it. A cut that follows lowers the kept level again.
            held = min(cap, kept)
            stableSince = now
        } else if now - stable >= 2 * Self.recoveryInterval, let level = held, usable >= level,
            available >= Self.add(floor, 2 * Self.gb)
        {
            // Quiet this long with memory to spare: raise the held level by half its gap to the cap (at least 1 GB), but
            // never past what free memory holds with 1 GB above the floor, whether or not the caches have filled it (they
            // fill slowly, and a short squeeze by another app must not cost many minutes). A reversal after the growth
            // raises `recoveryBackoff`, which must decay (120 s a step) before the next probe.
            held = Self.raised(level, cap: cap, spare: Self.subtract(available, Self.add(floor, Self.gb)))
            stableSince = now
        }

        // `kept` (`MemoryHistory.kept`): the level this Mac kept lately, which no regrowth passes; it rises by itself.
        // `regain`: the same level under the user's own memory_limit, where it only lifts the held level (above): the
        // limit stays the top, so free memory still brings it back at once.
        let grown = min(min(cap, kept ?? cap), held ?? cap)
        // Cache allocation may stop on a transient pressure event before the governor
        // lowers its allowance. Retry that unfinished growth even if the allowance is
        // already at target; otherwise no later budget increase would wake the owner.
        let retriesGrowth = usable >= grown
        let since = quietSince ?? now
        quietSince = since
        let factor = UInt64(1 << recoveryBackoff)
        let recoveryWait = Self.recoveryInterval * Double(factor)
        guard now - since >= recoveryWait else { return nil }
        if retriesGrowth {
            quietSince = now
            lastGrowth = now
            return Decision(target: usable, reason: .growthRetry, freshSwap: 0)
        }
        // Each quiet interval closes half the gap to the cap (at least 1 GB; slower after a reversal), as the held level does.
        let recovered = min(grown, Self.add(usable, max(Self.gb, Self.subtract(cap, usable) / 2) / factor))
        quietSince = now
        lastGrowth = now
        return Decision(target: recovered, reason: .recovery, freshSwap: 0)
    }

    /// Automatic mode. What the other apps leave is the Mac's memory less theirs, less the floor kept for macOS: what
    /// Origami holds plus what is free, less the floor (`fit`), so a change in Origami's own memory does not move it.
    ///
    /// Down: to that when free memory stays more than `dip` under the floor for `warningPatience` (at once under half the
    /// floor), or when macOS warns or swaps; so a cut is as large as what the others took. When macOS asks although the floor is free, the count misses something: after `warningPatience` (at once
    /// when critical) it costs 1 GB (3 when critical) of what is held. A second swap within `swapWindow` of a cut costs what
    /// was swapped and 1 GB of the budget: counted from what is held, a load whose caches are still empty lost all of it.
    /// No such cut follows another before that one has left the caches (`releaseWait` at most): slabs go at a reply's
    /// next step, and cutting again meanwhile takes twice what was asked.
    ///
    /// Up: after `automaticQuiet` without any of these, to all of it but 1 GB, in one step. What was free last week or an
    /// hour ago does not count, only a growth that was cut again within `brakeRegret`: the brake keeps the budget at the
    /// level of that cut, and of any cut while it lasts, for minutes, so it does not climb and fall every few seconds.
    ///
    /// On eight days of one 32 GB Mac's recorded memory (68 h with a model loaded) these rules hold 19.5 GB on average, where
    /// starting at a level learned from two weeks and growing by at most 1 GB an hour after a cut held 13.6.
    private mutating func automatic(
        now: TimeInterval, available: UInt64, reserved: UInt64, usable: UInt64, swapouts: UInt64, swapped: UInt64,
        pressure: MemoryPressureLevel, overrun: UInt64, distressed: Bool, growable: UInt64
    ) -> Decision? {
        elevatedSince = pressure.isElevated ? elevatedSince ?? now : nil
        regrowsUntil = regrowsUntil ?? now + Self.startSpan
        let critical = pressure == .critical
        let left = Self.fit(reserved: reserved, available: available, floor: floor)
        var target = usable
        var reason = Reason.available
        let starved = available < floor / 2
        if available < Self.subtract(floor, Self.dip) {
            lowLeft = lowSince == nil ? left : max(lowLeft, left)
            lowSince = lowSince ?? now
        } else {
            lowSince = nil
        }
        if starved { target = min(target, left) }
        if let since = lowSince, now - since >= Self.warningPatience { target = min(target, lowLeft) }
        if pressure.isElevated || swapped > 0 {
            reason = swapped > 0 ? .swap : critical ? .critical : .warning
            target = min(target, Self.subtract(left, swapped))
            let asks = critical || elevatedSince.map { now - $0 >= Self.warningPatience } == true
            let releasing = reserved > usable && now - lastShrink < Self.releaseWait
            if asks, !releasing { target = min(target, Self.subtract(reserved, critical ? 3 * Self.gb : Self.gb)) }
            if swapped > 0, now - lastShrink <= Self.swapWindow, !releasing {
                target = min(target, Self.subtract(usable, Self.add(swapped, Self.gb)))
            }
        }
        if overrun > 0 {
            let footprintTarget = Self.subtract(reserved, Self.add(overrun, Self.gb / 4))
            if footprintTarget <= target {
                target = footprintTarget
                reason = .footprint
            }
        }
        target = min(cap, max(target, minimum))
        let urgent = critical || overrun > 0
        let interval: TimeInterval = swapped > 0 || urgent ? 2 : 8
        let settling = now - lastShrink < interval && !(urgent && !lastShrinkWasUrgent)
        if !settling || swapped == 0 {
            observedSwapouts = swapouts
            pendingSwapRelief = false
        }
        if target < usable, overrun > 0 || usable - target > Self.gb / 4, !settling {
            if brake != nil || lastGrowth.map({ now - $0 <= Self.brakeRegret }) == true {
                brakes = min(3, brakes + 1)
                brake = (target, now + Self.brakeSeconds * Double(1 << (brakes - 1)))
                lastGrowth = nil
            }
            lastShrink = now
            lastShrinkWasUrgent = urgent
            settleUntil = now + interval
            optionalReadsPaused = true
            quietSince = nil
            regrows = nil
            return Decision(target: target, reason: reason, freshSwap: swapped)
        }
        guard !distressed else { return nil }
        if let held = brake, now >= held.until { brake = nil }
        if brake == nil, now - lastShrink >= Self.brakeCalm { brakes = 0 }
        let grown = Self.reachable(
            room: Self.fit(reserved: reserved, available: growable, floor: floor, slack: Self.growthSlack), usable: usable,
            cap: min(cap, brake?.level ?? cap))
        guard grown > usable else {
            quietSince = nil
            return nil
        }
        calmFit = quietSince == nil ? grown : min(calmFit, grown)
        let since = quietSince ?? now
        quietSince = since
        if let level = regrows, now <= regrowsUntil ?? now, now - since >= Self.startQuiet {
            regrows = nil
            // Not a growth the brake counts: it only makes up for a load that began at a bad moment.
            let target = min(calmFit, level)
            if target > usable, target - usable > Self.gb / 2 {
                quietSince = nil
                return Decision(target: target, reason: .recovery, freshSwap: 0)
            }
        }
        guard now - since >= Self.automaticQuiet else { return nil }
        quietSince = nil
        regrows = nil
        lastGrowth = now
        return Decision(target: calmFit, reason: .recovery, freshSwap: 0)
    }
}
