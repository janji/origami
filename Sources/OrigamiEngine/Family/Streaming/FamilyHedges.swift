import Dispatch
import Foundation

/// The family engine's two sources of a record, the hot copy (`.internalSSD`, its places together) and the model's drive
/// (`.externalSSD`): each one's rate and latency (`DriveEstimate`), its current rate (bytes over busy seconds, both decaying
/// with a one-second time constant, so it follows the last second or so, a stalled read's wait included) and its healthy
/// rate (the moving average's running maximum, decaying toward it with a one-minute time constant, so a slow period of
/// many seconds barely lowers it, while a drive that really is slower is learned within minutes). The constants are
/// times, not drive speeds: nothing here depends on the Mac. Stalls are told from a whole fetch's reads on a drive, so
/// Qwen, which times each of several reads at once, has no such rule: its samples are bounded instead
/// (`ExpertSourceOnlineCalibration`).
package final class FamilyDriveRates: @unchecked Sendable {
    private struct Drive {
        var rate: DriveEstimate
        var latency = DriveEstimate(stored: 0, smoothing: 1.0 / 8)
        var current = (bytes: 0.0, seconds: 0.0, at: 0.0)
        var healthy: (rate: Double, at: Double)?
        init(rate: Double) { self.rate = DriveEstimate(stored: rate, smoothing: 1.0 / 8) }
        var currentRate: Double? { current.seconds > 0 ? current.bytes / current.seconds : nil }
        mutating func add(bytes: Double, seconds: Double, now: Double) {
            let keep = exp(-max(0, now - current.at))
            current = (current.bytes * keep + bytes, current.seconds * keep + seconds, now)
        }
    }
    private let lock = NSLock()
    private let clock: @Sendable () -> Double
    private var copy = Drive(rate: 2e9), model = Drive(rate: 2e9)

    /// `clock`: seconds, monotonic (checks pass their own).
    package init(clock: @escaping @Sendable () -> Double = { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }) { self.clock = clock }

    private func with<T>(_ source: IOSource, _ body: (inout Drive) -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return source == .internalSSD ? body(&copy) : body(&model)
    }
    /// Starts `source` over at `rate` (bytes per second), its measured rate, which an idle drive settles back to.
    package func start(_ source: IOSource, rate: Double) { with(source) { $0 = Drive(rate: rate) } }
    /// A batch of reads from `source`: `bytes` over `seconds` from its first read's start to its last one's end. What that
    /// took beyond the bytes at the drive's rate is its latency (a read's own time beyond its bytes would count the
    /// batch's other reads, already in the queue the plan adds).
    package func learn(_ source: IOSource, bytes: Double, seconds: Double) {
        let now = clock()
        with(source) { drive in
            let old = drive.rate.average
            drive.add(bytes: bytes, seconds: seconds, now: now)
            drive.rate.observe(min(64e9, max(1e6, min(old * 4, max(old / 4, bytes / seconds)))), now: now)
            drive.latency.observe(min(0.05, max(0, seconds - bytes / old)), now: now)
            let average = drive.rate.average
            let healthy = drive.healthy ?? (average, now)
            drive.healthy = (max(average, average + (healthy.rate - average) * exp(-max(0, now - healthy.at) / 60)), now)
        }
    }
    /// A stalled read's wait so far (`bytes`, the record's), or the rest of a lost one's (none): its current rate alone.
    func add(_ source: IOSource, bytes: Double, seconds: Double) {
        let now = clock()
        with(source) { $0.add(bytes: bytes, seconds: seconds, now: now) }
    }
    /// The moving averages themselves.
    package func average(_ source: IOSource) -> (rate: Double, latency: Double) { with(source) { ($0.rate.average, $0.latency.average) } }
    func current(_ source: IOSource) -> Double? { with(source) { $0.currentRate } }
    func healthy(_ source: IOSource) -> Double { with(source) { $0.healthy?.rate ?? $0.rate.average } }
    /// The rate and latency to plan with: the current rate while the drive is stalled (below a third of its healthy rate:
    /// outside the factor of two a healthy drive's short-window rate moves by with queue depth and record size), else its
    /// estimate.
    package func planned(_ source: IOSource) -> (rate: Double, latency: Double) {
        let now = clock()
        return with(source) { drive in
            let latency = drive.latency.value(now: now)
            if now - drive.current.at <= DriveEstimate.graceSeconds, let current = drive.currentRate,
                current < (drive.healthy?.rate ?? drive.rate.average) / 3
            {
                return (max(1, current), latency)
            }
            return (drive.rate.value(now: now), latency)
        }
    }
}

/// The last 256 hedge decisions (`FamilyExperts.hedgeTrace`): per demand record both drives hold whose read outlasted
/// its minimum delay, the latest estimates, whether its replica fired and why, the winner, and when each read ended.
final class FamilyHedgeTrace: @unchecked Sendable {
    /// One record's decision (changed under `lock`); times in uptime nanoseconds.
    final class Mark: @unchecked Sendable {
        let key: Int, primary: IOSource, start: UInt64
        var elapsed = 0.0, primaryLeft = 0.0, replica = 0.0
        var decision: String?
        var fired: UInt64?, primaryEnd: UInt64?, replicaEnd: UInt64?
        var winner: String?
        init(key: Int, primary: IOSource, start: UInt64) {
            self.key = key
            self.primary = primary
            self.start = start
        }
    }
    let lock = NSLock()
    private var ring: [Mark] = []
    private var next = 0
    /// Adds `mark` (under `lock`).
    func appendLocked(_ mark: Mark) {
        if ring.count < 256 { ring.append(mark) } else { ring[next] = mark }
        next = (next + 1) % 256
    }
    var count: Int { lock.withLock { ring.count } }
    /// Oldest first; seconds from the batch's start.
    var snapshot: [[String: Any]] {
        lock.withLock {
            let ordered = ring.count < 256 ? ring : Array(ring[next...] + ring[..<next])
            return ordered.map { m in
                func seconds(_ at: UInt64?) -> Any { at.map { Double($0 - min($0, m.start)) / 1e9 } ?? NSNull() }
                return [
                    "key": m.key, "primary": m.primary == .internalSSD ? "copy" : "original", "elapsed_seconds": m.elapsed,
                    "expected_primary_left_seconds": m.primaryLeft, "expected_replica_seconds": m.replica,
                    "decision": m.decision ?? "", "fired_seconds": seconds(m.fired), "winner": m.winner ?? NSNull(),
                    "primary_end_seconds": seconds(m.primaryEnd), "replica_end_seconds": seconds(m.replicaEnd),
                ]
            }
        }
    }
}

/// One `fetch` batch's hedged reads: per missing record both drives hold, a race (`ExpertReadReplica`) between its
/// primary (its job, or the GGUF's three part jobs, which `FamilyExperts.perform` submits) and a replica of the same
/// record from the other drive into an arena lease. Per job: its record; per hedged record: its race and a group its
/// primary's jobs leave as they end (a primary that lost while still reading becomes a guess that waits on it).
/// A replica fires once its primary failed, or once the race's minimum delay passed and `decide` says it would end first.
final class FamilyHedges: @unchecked Sendable {
    /// At `elapsed` seconds into the batch: whether hedged record `n`'s replica would end before its primary, both
    /// estimates (seconds from now), and when not, the elapsed seconds at which to ask again.
    typealias Decide = (_ n: Int, _ elapsed: Double) -> (fire: Bool, primaryLeft: Double, replica: Double, again: Double)

    let wake: DispatchSemaphore
    let record: [Int]
    let races: [ExpertReadReplica?]
    let done: [DispatchGroup?]
    private let marks: [FamilyHedgeTrace.Mark?]
    private let trace: FamilyHedgeTrace
    private let rates: FamilyDriveRates
    private let recordBytes: Int
    private let decide: Decide
    private let start: UInt64
    /// Per record, when `decide` is asked again (polls run on the waiting thread only).
    private var again: [UInt64]
    private let lock = NSLock()
    /// Jobs of records not hedged that have not ended, and why each hedged record's read failed (set by its job before
    /// the job's completion runs).
    private var open: Int
    private var failures: [String?]

    /// `record`: each job's record; `races`: each record's race (nil: not hedged), already given its primary (`expect`),
    /// and `marks` its trace mark; `start`: the batch's start. A stalled or lost primary's time goes to `rates`.
    init(
        wake: DispatchSemaphore, record: [Int], races: [ExpertReadReplica?], marks: [FamilyHedgeTrace.Mark?],
        trace: FamilyHedgeTrace, rates: FamilyDriveRates, recordBytes: Int, start: UInt64, decide: @escaping Decide
    ) {
        self.wake = wake
        self.record = record
        self.races = races
        self.marks = marks
        self.trace = trace
        self.rates = rates
        self.recordBytes = recordBytes
        self.start = start
        self.decide = decide
        again = Array(repeating: 0, count: races.count)
        failures = Array(repeating: nil, count: races.count)
        done = races.map { $0 == nil ? nil : DispatchGroup() }
        open = record.filter { races[$0] == nil }.count
        for miss in record { done[miss]?.enter() }
    }

    /// A job of hedged record `miss` failed to read it.
    func fail(_ miss: Int, _ error: Error) {
        lock.lock()
        if failures[miss] == nil { failures[miss] = String(describing: error) }
        lock.unlock()
    }

    /// Fires record `n`'s replica when due: its minimum delay passed, and its primary failed or `decide` says so.
    private func consider(_ n: Int, _ race: ExpertReadReplica, now: UInt64) {
        guard let due = race.hedgeDeadline, due <= now, again[n] <= now, let mark = marks[n] else { return }
        let elapsed = Double(now - min(now, start)) / 1e9
        let failed = race.primaryFinished
        let estimate = failed ? (fire: true, primaryLeft: 0, replica: 0, again: 0) : decide(n, elapsed)
        if estimate.fire {
            race.tryReplica()
        } else {
            again[n] = start + UInt64(max(elapsed + 0.001, estimate.again) * 1e9)
        }
        let fired = race.isHedged
        trace.lock.withLock {
            if mark.decision == nil { trace.appendLocked(mark) }
            guard mark.fired == nil else { return }
            (mark.elapsed, mark.primaryLeft, mark.replica) = (elapsed, estimate.primaryLeft, estimate.replica)
            mark.decision = failed ? "fired: primary failed" : estimate.fire ? "fired: replica sooner" : "held: primary sooner"
            if fired { mark.fired = now }
        }
        // A primary still reading when its hedge fires: its wait so far counts toward its drive's current rate.
        if fired && !failed { rates.add(mark.primary, bytes: Double(recordBytes), seconds: elapsed) }
    }

    var hedging: FamilyExperts.Hedging {
        .init(
            wake: wake, submitted: { [self] job, ticket in races[record[job]]?.addPrimary(ticket) },
            ended: { [self] job, outcome in
                let miss = record[job]
                lock.lock()
                let failure = failures[miss]
                if races[miss] == nil { open -= 1 }
                lock.unlock()
                guard let race = races[miss] else { return }
                if let failure, case .succeeded = outcome { race.finishPart(.failed(failure)) } else { race.finishPart(outcome) }
                if race.primaryFinished, let mark = marks[miss] {
                    let lost = race.winningReplica != nil && !race.primaryDropped
                    let now = DispatchTime.now().uptimeNanoseconds
                    let fired: UInt64? = trace.lock.withLock {
                        guard mark.primaryEnd == nil else { return nil }
                        mark.primaryEnd = now
                        return mark.fired
                    }
                    // A primary that lost while reading: the rest of its wait counts too, once it ends.
                    if lost, let fired { rates.add(mark.primary, bytes: 0, seconds: Double(now - min(now, fired)) / 1e9) }
                }
                done[miss]!.leave()
            },
            poll: { [self] in
                lock.lock()
                var settled = open == 0
                lock.unlock()
                var next: UInt64?
                let now = DispatchTime.now().uptimeNanoseconds
                for (n, race) in races.enumerated() {
                    guard let race else { continue }
                    consider(n, race, now: now)
                    guard race.wait(timeout: 0) == nil else { continue }
                    settled = false
                    // A due hedge that found no free staging record waits for the next wake (a replica ending).
                    if let due = race.hedgeDeadline.map({ max($0, again[n]) }), due > now { next = min(next ?? due, due) }
                }
                return (settled, next)
            }, left: { [self] job in races[record[job]]?.winningReplica != nil })
    }

    /// Records each traced race's winner (after the batch's wait).
    func traceWinners() {
        for (race, mark) in zip(races, marks) {
            guard let race, let mark else { continue }
            let winner = race.winningReplica != nil ? "replica" : race.primarySucceeded ? "primary" : "none"
            trace.lock.withLock { if mark.decision != nil { mark.winner = winner } }
        }
    }

    /// Why the batch fails: a hedged record whose primary and replica both failed (or whose failed primary found no
    /// staging record), or one cancelled.
    var failure: Error? {
        for race in races.compactMap({ $0 }) {
            switch race.wait(timeout: 0) {
            case .failed(let reason)?: return EngineError(race.isHedged ? "Both expert read sources failed: \(reason)" : reason)
            case .cancelled?: return EngineError("An expert read was cancelled before it ran")
            default: continue
            }
        }
        return nil
    }

    /// Waits for every read of every race (the error path, before the slots are freed).
    func joinAll() { for race in races { race?.joinAll() } }
}
