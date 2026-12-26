import Foundation
import OrigamiEngine

private final class SimulatedClock: @unchecked Sendable { var now = 0.0 }

/// An idle drive's estimate settles back to its measurement; a rare read counts for the time since the previous one.
func driveEstimateSettling() throws {
    let settled = [0, 0.25, 1.25, 20].map { DriveEstimate.settled(20, stored: 1, idleSeconds: $0) }
    guard settled[0] == 20, settled[1] == 20, abs(settled[2] - (1 + 19 / M_E)) < 1e-9, settled[3] < 1.001,
        DriveEstimate.weight(0.02, gapSeconds: 0) == 0.02,
        abs(DriveEstimate.weight(0.02, gapSeconds: 0.5) - (1 - 1 / M_E)) < 1e-9
    else { throw EngineError("Live drive estimate settling: \(settled)") }
}

/// The family engine's drive estimates (`FamilyDriveRates`). Fetches a few milliseconds apart are averaged by 1/8, with the
/// current rate in place of the average while a drive is stalled: 5,000 synthetic fetches, one in ten of them in a stall,
/// give the numbers of the rule before the estimate was shared with Qwen, replayed beside it. A drive then avoided is judged by
/// its few reads and the time between them: its latency is forgotten and its speed followed back within three reads.
func familyDriveRatesRule() throws {
    let clock = SimulatedClock()
    let rates = FamilyDriveRates(clock: { [clock] in clock.now })
    rates.start(.internalSSD, rate: 3e9)
    var (average, latency) = (3e9, 0.0)
    var current = (bytes: 0.0, seconds: 0.0, at: 0.0)
    var healthy: (rate: Double, at: Double)?
    var random: UInt64 = 1
    func next() -> Double {
        random = random &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(random >> 40) / Double(1 << 24)
    }
    for batch in 0..<5_000 {
        clock.now += 0.001 + 0.004 * next()
        let bytes = 3_342_336 * (1 + (4 * next()).rounded(.down))
        let speed = (batch % 1_000 >= 900 ? 0.05 : 1) * 3e9 * (0.8 + 0.4 * next())
        let seconds = 0.0005 * next() + bytes / speed
        rates.learn(.internalSSD, bytes: bytes, seconds: seconds)
        let observed = min(0.05, max(0, seconds - bytes / average))
        let sample = min(average * 4, max(average / 4, bytes / seconds))
        let keep = exp(-(clock.now - current.at))
        current = (current.bytes * keep + bytes, current.seconds * keep + seconds, clock.now)
        average += (sample - average) / 8
        latency += (observed - latency) / 8
        let old = healthy ?? (average, clock.now)
        healthy = (max(average, average + (old.rate - average) * exp(-(clock.now - old.at) / 60)), clock.now)
        let live = current.bytes / current.seconds
        let want = live < healthy!.rate / 3 ? max(1, live) : average
        let planned = rates.planned(.internalSSD)
        guard abs(planned.rate / want - 1) < 1e-9, abs(planned.latency - latency) < 1e-12 else {
            throw EngineError("fetch \(batch): planned \(planned), the rule gives \(want), \(latency)")
        }
    }
    rates.start(.internalSSD, rate: 3e9)
    // Forty records at once at the drive's rate are no latency; one read of 51 ms is.
    rates.learn(.internalSSD, bytes: 1.2e8, seconds: 0.04)
    guard rates.planned(.internalSSD).latency < 1e-6 else { throw EngineError("a batch's own queue counted as latency") }
    rates.learn(.internalSSD, bytes: 3e6, seconds: 0.051)
    guard rates.planned(.internalSSD).latency > 0.006 else { throw EngineError("a late read taught no latency") }
    clock.now += 4
    guard rates.planned(.internalSSD).latency < 0.0005 else {
        throw EngineError("an idle drive kept its latency: \(rates.planned(.internalSSD))")
    }
    for _ in 0..<60 { rates.learn(.internalSSD, bytes: 1.5e8 * 0.002, seconds: 0.002) }
    for _ in 0..<3 {
        clock.now += 0.5
        rates.learn(.internalSSD, bytes: 3e6, seconds: 0.001)
    }
    guard rates.average(.internalSSD).rate > 1.5e9 else {
        throw EngineError("three reads at full speed left the drive at \(rates.average(.internalSSD))")
    }
}
