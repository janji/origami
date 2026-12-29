import Dispatch
import Foundation
import Synchronization

/// Keeps Origami a good neighbour. It watches the Mac's free memory and macOS memory-pressure
/// events and fresh swap. An explicit limit stays the target until those real pressure
/// signals or a hard physical-ceiling overrun require relief; automatic follows what the other apps leave, both ways.
/// After pressure clears the cache recovers (Qwen: its trimmed slabs return mid-reply).
public final class MemoryGovernor: @unchecked Sendable {
    private let ledger: MemoryLedger
    private let memory: OrigamiMemory
    private let trim: @Sendable () -> UInt64
    /// After the budget grows back: the engine prepares the cache it trimmed, mid-reply (Qwen; nothing by default).
    private let grow: @Sendable () -> Void
    /// Origami's own state in mapped files that macOS may show as reclaimable file memory now: a context kept in files,
    /// while no request runs (`idle`) and while a prompt is read; not while a reply is written, when the GPU driver holds
    /// it. 0 by default.
    public typealias OwnFiles = (bytes: UInt64, idle: Bool)
    private let ownFileMemory: @Sendable () -> OwnFiles
    /// The free memory cuts and growth go by. Growth never takes what the context's files need back. Cuts leave them out
    /// between requests only: a prompt's quick passes keep some of the files held, and those are in neither count.
    package static func free(_ available: UInt64, fileBacked: UInt64, own: OwnFiles) -> (now: UInt64, growable: UInt64) {
        (
            own.idle ? withoutOwn(available: available, fileBacked: fileBacked, own: own.bytes) : available,
            available > own.bytes ? available - own.bytes : 0
        )
    }
    /// Free memory without Origami's own file pages: counted as free, the budget grew into them after every idle gap
    /// and the next reply paged them back in. Never more than the Mac's file memory is taken off.
    // shortcut: pages macOS already dropped are taken off other apps' file memory instead (growth waits a little
    // longer); count the mapping's resident pages if that ever matters.
    package static func withoutOwn(available: UInt64, fileBacked: UInt64, own: UInt64) -> UInt64 {
        available - min(available, fileBacked, own)
    }
    private let log: @Sendable (String) -> Void
    private let queue = DispatchQueue(label: "origami.memory-governor", qos: .utility)
    private var timer: DispatchSourceTimer?
    private var pressure: DispatchSourceMemoryPressure?
    private var policy: MemoryGovernorPolicy
    private var pressureLevel = MemoryPressureLevel.normal
    private var lastLog = Date.distantPast
    /// A budget change the 10 s limit held back (merged with the next in the same direction): it is never lost.
    private typealias Change = (reason: String, from: UInt64, to: UInt64, retired: UInt64, steps: Int, first: Date, last: Date)
    private var held: Change?
    private let decisionFormatter: ISO8601DateFormatter = {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter
    }()
    /// Boundary pokes arrive up to hundreds of times a second while the host is short: at most one check per 0.25 s.
    private var lastPoke = Date.distantPast
    private let gb: UInt64 = 1_000_000_000
    /// This Mac's memory over time (`MemoryHistory`): each check and trim is recorded, for `limitAdvice`, `kept` and
    /// `origami tune --memory`.
    private let history: MemoryHistory?
    /// The level this Mac kept lately (`MemoryHistory.kept`) caps the start and every regrowth of a measured limit: not of the
    /// user's own memory_limit (that one always starts at itself), nor of automatic mode, which follows what is free now.
    private let keeps: Bool
    /// The budget's ceiling: the cap, within the ledger's hard limit.
    private let budgetCap: UInt64
    private let pressureCutCount = Atomic<Int>(0)
    /// Budget cuts for real pressure since start (`MemoryGovernorPolicy.Reason.isPressure`), for `/v1/status`.
    public var pressureCuts: Int { pressureCutCount.load(ordering: .relaxed) }
    private let lowestCutTo = Atomic<UInt64>(.max)
    /// The lowest budget a pressure cut set since start, or nil (the budget may have grown back since), for `/v1/status`.
    public var lowestPressureCut: UInt64? {
        let value = lowestCutTo.load(ordering: .relaxed)
        return value == .max ? nil : value
    }
    /// Automatic mode: what free memory left Origami at the last check, less the 1 GB a growth keeps free.
    private let room = Atomic<UInt64>(.max)
    /// What the budget climbs to now: in automatic mode what free memory allows at this moment, never under the budget; else
    /// the cap, or under a measured limit the level this Mac kept lately while that is lower (`kept`).
    /// From a measured start (`startLevel`) the budget rests there, or where free memory has let it grow since.
    public var target: UInt64 {
        if ledger.budgetMode == .automatic {
            return MemoryGovernorPolicy.reachable(room: room.load(ordering: .relaxed), usable: ledger.usableBytes, cap: budgetCap)
        }
        let top = min(budgetCap, kept ?? budgetCap)
        return startLevel.map { min(top, max($0, ledger.usableBytes)) } ?? top
    }
    /// A measured limit under the automatic ceiling: where the budget starts and what it keeps against anything but
    /// real pressure; it uses more only while memory stays free (`MemoryGovernorPolicy.init`'s `start`).
    private let startLevel: UInt64?
    /// The level macOS left Origami lately, or nil: no recent cut, or the user's memory_limit sets the budget.
    /// Nor from a measured start: growth past a held level waits for free memory there, so the kept level only lifts it.
    public var kept: UInt64? {
        keeps && startLevel == nil && ledger.budgetMode == .explicit ? history?.kept(cap: budgetCap, ceiling: memory.cap) : nil
    }
    /// Under the user's memory_limit: the level its last cuts left, rising about 1 GB an hour, which the budget climbs
    /// back to once the squeeze is over without waiting for memory to spare (`MemoryGovernorPolicy.step`).
    private var regain: UInt64? { keeps && startLevel == nil ? nil : history?.kept(cap: budgetCap, ceiling: memory.cap) }
    /// What a cut is counted against (`budgetDeficitGBSeconds`, a request's "memory was cut"): what the budget climbs to; in
    /// automatic mode the budget its cuts began at, until it is back there (`apply`) or for five minutes after the last one:
    /// under the cap otherwise is no cut, and memory another app keeps is not Origami's any more.
    private func deficitLevel(now: TimeInterval) -> UInt64 {
        guard ledger.budgetMode == .automatic else { return target }
        return cutLock.withLock {
            if now - cutAt >= MemoryGovernorPolicy.brakeSeconds { cutFrom = nil }
            return cutFrom
        } ?? ledger.usableBytes
    }
    private let cutLock = NSLock()
    private var lastCutSaid: (reason: String, at: Date)?
    /// Automatic mode: the budget before the cuts it has not made up for yet, and the uptime of the last of them.
    private var cutFrom: UInt64?
    private var cutAt: TimeInterval = -.infinity
    /// The last cut's reason and time, or nil (none since load), for `/v1/status`.
    public var lastCut: (reason: String, at: Date)? { cutLock.withLock { lastCutSaid } }

    /// The budget's gap below its `target` over time: each change with the GB-seconds before it.
    private let deficitLock = NSLock()
    private var deficitMarks: [(at: TimeInterval, total: Double, gap: Double)] = []
    package func markDeficit(now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let target = deficitLevel(now: now)
        let gap = Double(target - min(target, ledger.usableBytes)) / 1e9
        deficitLock.withLock {
            guard deficitMarks.last?.gap != gap else { return }
            deficitMarks.append((now, Self.total(deficitMarks, at: now), gap))
            // Old marks only serve requests older than a few hours; the total since load stays in the first one kept.
            if deficitMarks.count > 4_096 { deficitMarks.removeFirst(deficitMarks.count - 4_096) }
        }
    }
    private static func total(_ marks: [(at: TimeInterval, total: Double, gap: Double)], at time: TimeInterval) -> Double {
        guard let mark = marks.last(where: { $0.at <= time }) else { return marks.first?.total ?? 0 }
        return mark.total + mark.gap * (time - mark.at)
    }
    /// GB-seconds the budget has spent below its target since load, or in the last `seconds` (a request's span).
    public func budgetDeficitGBSeconds(last seconds: TimeInterval = .infinity) -> Double {
        let now = ProcessInfo.processInfo.systemUptime
        return deficitLock.withLock {
            Self.total(deficitMarks, at: now) - (seconds.isFinite ? Self.total(deficitMarks, at: now - seconds) : 0)
        }
    }

    /// The uptime from which cuts enter the history (`settles` seconds after the load).
    private let remembersFrom: TimeInterval
    public init(
        ledger: MemoryLedger, memory: OrigamiMemory, trim: @escaping @Sendable () -> UInt64,
        log: @escaping @Sendable (String) -> Void, history: MemoryHistory? = nil, keeps: Bool = false,
        initialSwapouts: UInt64? = nil, settles: TimeInterval = 0, start: UInt64? = nil,
        grow: @escaping @Sendable () -> Void = {}, ownFileMemory: @escaping @Sendable () -> OwnFiles = { (0, true) }
    ) {
        self.ownFileMemory = ownFileMemory
        remembersFrom = ProcessInfo.processInfo.systemUptime + settles
        self.ledger = ledger
        self.memory = memory
        self.trim = trim
        self.log = log
        self.history = history
        self.keeps = keeps
        self.grow = grow
        let cap = min(memory.cap, ledger.maximumUsableBytes)
        budgetCap = cap
        startLevel = start.flatMap { $0 < cap ? $0 : nil }
        // Every mode starts at what it may have now: earlier cuts only make advice (`limitAdvice`) or a measured limit
        // stale, so one evening of pressure does not slow the next two weeks.
        policy = MemoryGovernorPolicy(
            mode: ledger.budgetMode, cap: cap,
            floor: memory.floor, minimum: memory.minimum, swapouts: initialSwapouts ?? swapoutBytes(),
            hardCeiling: ledger.ceiling, start: startLevel, regrows: history?.kept(cap: cap, ceiling: memory.cap) ?? cap)
    }
    /// Under memory_limit: the suggestion when this Mac could not hold it (`MemoryHistory.limitAdvice`), or nil.
    public var limitAdvice: [String: Any]? {
        ledger.budgetMode == .explicit ? history?.limitAdvice(limit: memory.cap, cap: budgetCap, minimum: memory.minimum) : nil
    }
    public func start() {
        if let start = startLevel, start + gb / 4 < ledger.usableBytes {
            ledger.setUsable(start)
            ledger.recordCacheReliefRequest(targetBytes: start)
            _ = trim()
        }
        if let start = startLevel {
            log(
                "memory: starting at the measured \(OrigamiPlan.gigabytes(start)); it uses more while memory stays free, up to \(OrigamiPlan.gigabytes(budgetCap))"
            )
        }
        if let start = kept, start + gb / 4 < ledger.usableBytes {
            let from = ledger.usableBytes
            ledger.setUsable(start)
            ledger.recordCacheReliefRequest(targetBytes: start)
            _ = trim()
            log(
                "memory: starting at \(OrigamiPlan.gigabytes(start)) instead of \(OrigamiPlan.gigabytes(from)): macOS took memory back above it in the last hours; it rises again by itself, about 1 GB an hour"
            )
        }
        markDeficit()
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 2, repeating: 2)
        timer.setEventHandler { [weak self] in self?.tick(event: nil) }
        timer.resume()
        self.timer = timer
        let pressure = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: queue)
        pressure.setEventHandler { [weak self, weak pressure] in self?.tick(event: pressure?.data) }
        pressure.resume()
        self.pressure = pressure
        // Execution boundaries that see the host short of memory ask for an early check.
        ledger.onPressure = { [weak self] in
            guard let self else { return }
            self.queue.async { self.poke() }
        }
        // An already-pressured Mac need not send a new edge after this listener starts.
        queue.async { [weak self] in self?.tick(event: nil) }
    }
    private func poke() {
        guard Date().timeIntervalSince(lastPoke) >= 0.25 else { return }
        lastPoke = Date()
        tick(event: nil)
    }
    deinit {
        timer?.cancel()
        pressure?.cancel()
    }

    /// Targets are absolute (from this process's reservations and the free memory now), so repeated
    /// checks while slabs are still being released do not keep lowering the budget.
    private func tick(event: DispatchSource.MemoryPressureEvent?) {
        defer { markDeficit() }
        let wasAllowed = ledger.optionalGrowthAllowed
        if let change = held, Date().timeIntervalSince(lastLog) >= 10 {
            held = nil
            write(change)
        }
        // The event is also authoritative, including platforms where the sysctl is unavailable.
        if event?.contains(.critical) == true {
            pressureLevel = .critical
        } else if event?.contains(.warning) == true {
            pressureLevel = .warning
        } else if event?.contains(.normal) == true {
            pressureLevel = .normal
        }
        // The fresh snapshot wins over an older notification already queued for delivery.
        if let current = MemoryPressureLevel.current() { pressureLevel = current }
        // Close optional admission before the remaining host probes or any deferred trim.
        if pressureLevel.isElevated {
            ledger.setOptionalReadsAllowed(false)
            ledger.setOptionalGrowthAllowed(false)
        }
        let own = ownFileMemory()
        let (available, growable) = Self.free(
            availableMemoryBytes(), fileBacked: own.bytes == 0 ? 0 : fileBackedMemoryBytes(), own: own)
        let reserved = ledger.reservedBytes
        let usable = ledger.usableBytes
        let footprint = processFootprintBytes()
        measured(reserved: reserved, available: available, growable: growable)
        let change = policy.step(
            now: ProcessInfo.processInfo.systemUptime, available: available, reserved: reserved,
            usable: usable, swapouts: swapoutBytes(), pressure: pressureLevel, footprint: footprint, kept: kept, regain: regain,
            growable: growable)
        ledger.setOptionalGrowthAllowed(!policy.optionalGrowthInhibited)
        ledger.setOptionalReadsAllowed(!policy.optionalReadsPaused)
        guard let change else {
            // Even at the compulsory floor, stop prepared optional owners from sitting
            // charged until a later target reduction. The trim callback preserves that floor.
            if wasAllowed, !ledger.optionalGrowthAllowed {
                ledger.recordCacheReliefRequest(targetBytes: usable)
                _ = trim()
            }
            // Recovery can reopen admission while already at a minimum/cap, with no target change.
            if !wasAllowed, ledger.optionalGrowthAllowed { grow() }
            return
        }
        if change.reason == .growthRetry {
            grow()
            return
        }
        apply(change, usable: usable, available: available, footprint: footprint, reserved: reserved)
    }

    /// What a check found free: kept for the history (at the floor) and for `target` (1 GB above it, as growth leaves).
    package func measured(reserved: UInt64, available: UInt64, growable: UInt64? = nil) {
        history?.observe(fit: MemoryGovernorPolicy.fit(reserved: reserved, available: available, floor: memory.floor))
        room.store(
            MemoryGovernorPolicy.fit(
                reserved: reserved, available: growable ?? available, floor: memory.floor, slack: MemoryGovernorPolicy.growthSlack),
            ordering: .relaxed)
    }

    /// A policy decision carried out: the budget set, a cut recorded in the history and trimmed, a growth handed to the
    /// engine; each logged.
    package func apply(
        _ change: MemoryGovernorPolicy.Decision, usable: UInt64, available: UInt64, footprint: UInt64, reserved: UInt64? = nil,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        ledger.setUsable(change.target)
        cutLock.withLock {
            if change.target < usable {
                cutFrom = max(cutFrom ?? 0, usable)
                cutAt = now
            } else if change.target >= cutFrom ?? 0 {
                cutFrom = nil
            }
        }
        if change.target < usable {
            // A cut while the load settles (`settles`: the cache filling beside the first prompt) is the load's own
            // squeeze, not the level this Mac keeps; nor is one that takes nothing (`reserved` at or under the new
            // budget: the cache still empty).
            if ProcessInfo.processInfo.systemUptime >= remembersFrom, reserved.map({ $0 > change.target }) ?? true {
                history?.trimmed(to: change.target, limit: memory.cap, from: usable)
            }
            if change.reason.isPressure {
                pressureCutCount.add(1, ordering: .relaxed)
                lowestCutTo.min(change.target, ordering: .relaxed)
            }
            ledger.recordCacheReliefRequest(targetBytes: change.target)
            let freed = trim()
            let reason: String
            switch change.reason {
            case .warning: reason = "macOS reports memory pressure"
            case .critical: reason = "macOS reports critical memory pressure"
            case .swap: reason = "the system swap counter increased"
            case .footprint: reason = "process memory exceeds its hard ceiling (\(OrigamiPlan.gigabytes(footprint)) used)"
            default: reason = "memory is short (\(OrigamiPlan.gigabytes(available)) free)"
            }
            cutLock.withLock { lastCutSaid = (reason, Date()) }
            note(
                reason
                    + (change.freshSwap > 0
                        ? " (\(String(format: "%.2f", Double(change.freshSwap) / 1_048_576)) MiB globally swapped)" : ""),
                from: usable, to: change.target, retired: freed)
        } else {
            history?.grew()
            grow()
            note(
                ledger.budgetMode == .explicit
                    ? startLevel.map { change.target > $0 } == true
                        ? "memory has stayed free; growing past the measured start"
                        : "memory pressure is clear; recovering toward the requested limit"
                    : "memory is free",
                from: usable, to: change.target)
        }
    }

    /// At most one line per 10 s, so a long squeeze does not flood the log; held changes merge into one line
    /// ("budget 24.1 GB -> 17.1 GB in 2 steps"), and a change of direction prints the held one at once.
    private func note(_ reason: String, from: UInt64, to: UInt64, retired: UInt64 = 0) {
        let now = Date()
        var change: Change = (reason, from, to, retired, 1, now, now)
        if let held {
            if (held.to < held.from) == (to < from) {
                change.from = held.from
                change.steps += held.steps
                change.first = held.first
                change.retired += held.retired
            } else {
                write(held)
            }
            self.held = nil
        }
        guard Date().timeIntervalSince(lastLog) >= 10 else {
            held = change
            return
        }
        write(change)
    }
    private func write(_ change: Change) {
        lastLog = Date()
        log(
            "\(change.reason): budget \(OrigamiPlan.gigabytes(change.from)) -> \(OrigamiPlan.gigabytes(change.to))"
                + (change.steps > 1 ? " in \(change.steps) steps" : "")
                + (change.to < change.from
                    ? change.retired > 0
                        ? "; cache freed at once \(OrigamiPlan.gigabytes(change.retired))"
                        : "; no cache freed at once (a reply under way frees what is over at its next step)" : "")
                + "; decision \(decisionFormatter.string(from: change.first))"
                + (change.steps > 1 ? " ... \(decisionFormatter.string(from: change.last))" : ""))
    }
}
