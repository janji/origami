import Foundation
import OrigamiEngine

/// The parts of /v1/status and /v1/plan that `FamilyStatus` shares with the front and `doctor`: what a retired setting
/// left, the drives' reading, and the quality levels.
enum StatusSource {
    /// The Experts card's Clear for a retired `expert_bits` saved in the settings file or the model's entry (flags and
    /// the environment are not cleared): the option is gone and the model's own experts run.
    static func retiredSettings(_ settings: Settings) -> [[String: String]] {
        guard let value = settings.retiredExpertBits, !["flag", "env"].contains(settings.sources["expert_bits"] ?? "") else { return [] }
        return [
            [
                "key": "expert_bits", "label": "expert_bits " + value,
                "why":
                    "no longer an option; for smaller experts add a published low-bit file: origami model add <experts.gguf> --base <model>",
            ]
        ]
    }

    /// The quality dial for /v1/status and /v1/plan: the level the default runs, its knobs, each level `family` offers
    /// with its knobs, and whether levels other than exact are allowed.
    static func qualityReport(_ settings: Settings, family: ModelFamily = .qwen) -> [String: Any] {
        let level = settings.quality.offered(by: family)
        return [
            "level": level.name(family), "knobs": level.knobs, "allowed": settings.allowFast,
            "levels": QualityDial.offered(family).map { name -> [String: Any] in
                ["name": name, "knobs": QualityDial.level(name)!.offered(by: family).knobs]
            },
        ]
    }

    /// The model row's `slow_reads` (`SlowDriveReads`), and while it is high its `detail` says so and what cures it.
    /// `experts`: a low-bit variant's experts file parts, named with their drive and counted in the time a refresh takes.
    static func slowReads(_ row: inout [String: Any], _ report: [String: Any], bytes: UInt64, experts: [String] = []) {
        row["slow_reads"] = report
        let file = ExpertVariant.filesSummary(experts)
        if let file { row["experts_file"] = ["path": experts[0], "drive": file.drive, "bytes": file.bytes] }
        if let advice = SlowDriveReads.advice(report, modelBytes: bytes + (file?.bytes ?? 0), experts: file?.text) {
            row["detail"] = advice
        }
    }

    /// What a request's reads added to the drive history (`DriveReadLog`): the model's files (`model`, nil while
    /// another copy replaces them) and the hot copy. Once per request, after it ends.
    static func recordReads(_ log: DriveReadLog, model: URL?, reads: SlowDriveReads?, keeper: HotCopyPlaces?) {
        if let model, let reads { log.record(model, reads: reads) }
        for copy in keeper?.keepers.compactMap(\.current) ?? [] { log.record(copy.folder, reads: copy.reads, generation: copy.generation) }
    }

    /// `since_rewrite` on the model and hot copy rows: their files' reading since last written (`DriveReadHistory`), and on
    /// the model's what the idle refresh (`idle`: on) does about it.
    static func sinceRewrite(_ sources: inout [[String: Any]], data: URL, idle: Bool) {
        let all = DriveReadLog.read(DriveReadLog.file(data))
        for index in sources.indices {
            let role = sources[index]["role"] as? String
            guard role == "all" || role == "hot", let path = sources[index]["path"] as? String,
                let history = all[DriveReadLog.key(URL(fileURLWithPath: path))]
            else { continue }
            var report = history.report(hot: role == "hot")
            if role == "all" {
                let folder = URL(fileURLWithPath: path)
                report["text"] = IdleRefresh.text(history, folder, data: data, on: idle)
                // Not the advice to rewrite the files (`slowReads`) where that was tried and did nothing.
                if IdleRefresh.incurable(folder, data: data) {
                    report["incurable"] = true
                    if sources[index]["detail"] is String { sources[index]["detail"] = report["text"] }
                }
            }
            sources[index]["since_rewrite"] = report
        }
    }
}

/// Whether a read counter moved since the last ask: one ask as each request finishes (requests run one at a time), so
/// it says whether the hot copy served reads during that reply.
final class ReadsSince: @unchecked Sendable {
    private let lock = NSLock()
    private var last = 0
    func moved(_ now: Int) -> Bool {
        lock.withLock {
            defer { last = now }
            return now > last
        }
    }
}

/// The server's last log lines, for the dashboard's events list.
final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [(Date, String)] = []
    func add(_ text: String) {
        lock.lock()
        lines.append((Date(), text))
        if lines.count > 50 { lines.removeFirst() }
        lock.unlock()
    }
    var recent: [[String: String]] {
        lock.lock()
        defer { lock.unlock() }
        let formatter = ISO8601DateFormatter()
        return lines.map { ["time": formatter.string(from: $0.0), "text": $0.1] }
    }
}

extension Int {
    /// "6,536": grouped as the dashboard groups numbers, whatever the server's locale.
    var grouped: String { formatted(.number.locale(Locale(identifier: "en_US"))) }
}
