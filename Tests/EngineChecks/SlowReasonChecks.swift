import Foundation
import OrigamiEngine

/// `SlowReason.verdict` on each rule's synthetic request in `Tests/Fixtures/status/slow-reasons.json`, the file the
/// dashboard's checks run its `slowReason` against too, so `origami status` and the page say the same.
func slowReasonRules() throws {
    let cases =
        try JSONSerialization.jsonObject(with: Data(contentsOf: CheckFixtures.file("status/slow-reasons.json"))) as? [[String: Any]] ?? []
    guard cases.count >= 6 else { throw EngineError("slow reasons: fixture missing") }
    for item in cases {
        let got = SlowReason.verdict(request: item["request"] as? [String: Any] ?? [:], status: item["status"] as? [String: Any] ?? [:])
        guard got == item["verdict"] as? String else { throw EngineError("slow reasons: \(item["rule"] ?? "?"): \(got)") }
    }
}

/// GLM's and DeepSeek's wait on reads is the time the reply spent in fetches (`drive_activity.wall_seconds.reads`), not
/// the sum of the drives' busy time (two drives read at once), and "Slowed by" names memory from it.
func slowReasonFamilyWait() throws {
    func row(_ wall: Double) -> [String: Any] {
        [
            "stage_seconds": ["generation": 100.0],
            "phase_counters": [
                "decode.drive_activity.model_drive.busy_seconds.reads": wall * 0.6,
                "decode.drive_activity.copy_place_0.busy_seconds.reads": wall * 0.9,
                "decode.drive_activity.wall_seconds.reads": wall,
            ],
        ]
    }
    let parts = SlowReason.parts(row(55))
    guard parts.wait == 55, parts.waits.count == 2 else { throw EngineError("slow reason: family wait \(parts.wait), \(parts.waits)") }
    func slowed(_ wall: Double) -> [String] {
        SlowedBy.notes([
            "requests": ["completed": 3, "recent": [row(wall)]],
            "memory": ["budget_bytes": 17e9, "target_bytes": 17e9, "cap_bytes": 17e9, "budget_mode": "explicit"],
        ]).compactMap { $0["id"] as? String }
    }
    guard slowed(55).contains("memory_full"), !slowed(0).contains("memory_full") else {
        throw EngineError("slow reason: memory_full from a family reply's wait: \(slowed(55)), \(slowed(0))")
    }
}
