import Foundation

/// The usual writing speed of one model at one quality level, from its finished replies, and whether the last two were
/// extraordinarily slow (`far_slower` in `SlowedBy`). A reply counts when its speed says something: at least 50 tokens or
/// 20 seconds of writing. The usual speed is the median of up to the last 200 counted replies and needs 10; the two slow
/// ones are compared with those before them, so they never lower what they are measured against.
public struct ReplySpeeds: Sendable {
    public struct Reply: Sendable {
        public let tps: Double, finished: Date
        public init(tps: Double, finished: Date) { (self.tps, self.finished) = (tps, finished) }
    }
    public static func counts(written: Int, writeSeconds: Double) -> Bool { written >= 50 || writeSeconds >= 20 }

    /// Tokens a second, nil under 10 counted replies, and how many replies it comes from.
    public let usual: Double?, replies: Int
    /// The last two replies when both ran under half the usual speed, and when the first in a row of such replies finished.
    public let slow: [Double], since: Date?

    /// `counted`: the counted replies, oldest first; `current`: how many of the last are the running model's (a reload ends a
    /// slowdown until two more replies show it).
    public init(_ counted: [Reply], current: Int = .max) {
        func median(_ part: ArraySlice<Reply>) -> Double? {
            let speeds = part.suffix(200).map(\.tps).sorted()
            guard speeds.count >= 10 else { return nil }
            return (speeds[speeds.count / 2] + speeds[(speeds.count - 1) / 2]) / 2
        }
        let last = counted.suffix(2)
        let before = counted.dropLast(2)
        if current >= 2, let speed = median(before), last.allSatisfy({ $0.tps < speed / 2 }) {
            (usual, replies, slow) = (speed, min(200, before.count), last.map(\.tps))
            since = counted.reversed().prefix { $0.tps < speed / 2 }.last?.finished
        } else {
            (usual, replies, slow, since) = (median(counted[...]), min(200, counted.count), [], nil)
        }
    }
}
