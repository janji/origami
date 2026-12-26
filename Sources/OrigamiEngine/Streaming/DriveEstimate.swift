import Foundation

/// A drive's live estimate (a rate, a latency, or a time multiple of its stored measurement): the one both engines choose
/// a drive by. A moving average of what its reads measured, settled back toward `stored` once the drive has had no reads
/// for `graceSeconds`, with a `settleSeconds` time constant: a drive that slowed and was then avoided is tried again at
/// its measured speed instead of being judged forever on its last slow reads. Lock-owned by whoever keeps it.
package struct DriveEstimate: Sendable {
    package static let graceSeconds = 0.25
    package static let settleSeconds = 1.0

    package let stored: Double
    /// The moving average itself, not settled (`stored` before the first sample).
    package private(set) var average: Double
    package private(set) var observations: UInt64 = 0
    /// Seconds of the last sample.
    private var at = 0.0
    /// A sample's weight. Qwen samples each read (1/50), Family a whole fetch's reads from the drive (1/8).
    private let smoothing: Double
    /// Samples before the average counts. Qwen's stored curve is of single reads while its records may be nine spans, so
    /// it starts from the first sample and waits for enough of them; Family's (0) starts from the measured rate itself.
    private let warmup: UInt64

    package init(stored: Double, smoothing: Double, warmup: UInt64 = 0) {
        self.stored = stored
        average = stored
        self.smoothing = smoothing
        self.warmup = warmup
    }

    /// `sample` measured at `now` (seconds, never backwards), clamped by the caller.
    package mutating func observe(_ sample: Double, now: Double) {
        observations &+= 1
        if observations == 1 && warmup > 0 {
            average = sample
        } else {
            average += Self.weight(smoothing, gapSeconds: observations == 1 ? 0 : now - at) * (sample - average)
        }
        at = now
    }
    package var warm: Bool { observations >= warmup }
    /// What to plan with at `now`.
    package func value(now: Double) -> Double {
        warm && observations > 0 ? Self.settled(average, stored: stored, idleSeconds: now - at) : stored
    }

    /// A read observed `gapSeconds` after the drive's previous one weighs at least this much in a moving average: rare
    /// reads (a drive mostly avoided) stand for more time, so its estimate follows the drive within seconds, not reads.
    package static func weight(_ smoothing: Double, gapSeconds: Double) -> Double {
        max(smoothing, 1 - exp(-max(0, gapSeconds) / 0.5))
    }
    package static func settled(_ live: Double, stored: Double, idleSeconds: Double) -> Double {
        stored + (live - stored) * exp(-max(0, idleSeconds - graceSeconds) / settleSeconds)
    }
}

/// The starvation probe of two sources holding the same records: after `every` choices in a row that gave one of them
/// nothing, `due` names it, and the next demand read goes there if its drive is idle
/// (`IOScheduler.earliestSource(idleProbeSource:)`), so an estimate no read trains any more is refreshed from an ordinary
/// read. No extra read is made. Lock-owned by whoever keeps it.
package struct StarvationProbe: Sendable {
    private let every: Int
    private var passedInternal = 0, passedExternal = 0
    package init(every: Int) { self.every = every }
    package var due: IOSource? { passedInternal >= every ? .internalSSD : passedExternal >= every ? .externalSSD : nil }
    /// One choice both sources could serve: whether each got a read of it.
    package mutating func chose(internalSSD: Bool, externalSSD: Bool) {
        passedInternal = internalSSD ? 0 : passedInternal + 1
        passedExternal = externalSSD ? 0 : passedExternal + 1
    }
}
