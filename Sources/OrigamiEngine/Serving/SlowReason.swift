import Foundation

/// Why a finished request (a `/v1/status` `requests.recent` row) was slower than usual, in one line of plain words picked
/// by fixed rules: what happened and what it cost. `origami status` prints it, and the dashboard's Now page (`slowReason`
/// in its script) applies the same rules (both checked against `Tests/Fixtures/status/slow-reasons.json`). Rules, first
/// that holds: memory cut by at least 1 GB on average over the request, when the reply also waited on a drive; else the
/// larger of a prompt read again (at least 1,000 tokens a saved prompt should have given) and the longest wait on one
/// drive's reads, when it took at least 2 s and a fifth of the request (as the wait above must); else nothing unusual. The "Slowed by" box uses the same words for its causes.
public enum SlowReason {
    /// A restore's `reason` (`PromptCache.explainRestore`) as a clause about the prompt ("it"), read after "because".
    static let restoreWhy = [
        "save_skipped_disk": "there was too little free disk space to save it last time", "save_failed": "saving it last time failed",
        "save_not_finished": "it was sent before the last reply had finished saving",
        "entry_evicted": "its saved copy had been replaced by newer conversations", "entry_not_used": "its saved copy could not be used",
        "no_entry": "it had not been saved before", "saved_by_other_build": "its saved copy was made by another version of Origami",
    ]
    /// A restore's `reason` in words; a reason this build has no words for (a newer one) as the general case.
    public static func why(_ reason: String) -> String {
        guard reason.hasPrefix("prefix_differs_at=") else { return restoreWhy[reason] ?? "its saved copy could not be used" }
        let at = grouped(Int(reason.dropFirst(18)) ?? 0)
        return "the app changed the start of the conversation (after \(at) tokens it no longer matched the saved copy)"
    }
    /// A memory cut's reason (`MemoryGovernor.lastCut`) as what happened: the "Slowed by" box (the page's Memory line has
    /// the same words).
    public static func cutWhy(_ reason: String) -> String {
        if reason.hasPrefix("macOS reports critical") { return "it was very short of memory" }
        if reason.hasPrefix("macOS reports") { return "it was running short of memory" }
        if reason.hasPrefix("the system swap") { return "the Mac had started to use swap (memory written to disk)" }
        if reason.hasPrefix("process memory exceeds") { return "Origami had gone over its own limit" }
        return "free memory had run low"
    }

    /// Where the request's time went: reading the prompt and writing (stage seconds), the GPU's share of writing, and
    /// each drive's wait while the reply waited on reads; the prompt tokens read new and restored, and those a saved
    /// prompt should have given (`lost`, with its reason).
    public struct Parts {
        public var read = 0.0, write = 0.0, gpu = 0.0
        public var waits: [(drive: String, seconds: Double)] = []
        /// The reply's whole wait on reads: drives busy at once count once.
        public var wait = 0.0
        public var fresh = 0, restored = 0, lost = 0
        public var why: String?
    }

    public static func parts(_ r: [String: Any]) -> Parts {
        func number(_ value: Any?) -> Double { (value as? NSNumber)?.doubleValue ?? 0 }
        let counters = r["phase_counters"] as? [String: Any] ?? [:]
        let stages = r["stage_seconds"] as? [String: Any] ?? [:]
        var p = Parts()
        p.read = number(stages["prefill_and_capture"] ?? stages["prefill_and_save"])
        p.write = number(stages["generation"])
        // GLM and DeepSeek: each drive's busy time while the reply waited on reads.
        for (key, value) in counters {
            let parts = key.split(separator: ".")
            guard parts.count == 5, parts[0] == "decode", parts[1] == "drive_activity", parts[3] == "busy_seconds", parts[4] == "reads"
            else { continue }
            let lane = String(parts[2])
            let name = lane == "model_drive" ? "the model's drive" : "copy " + String((Int(lane.dropFirst("copy_place_".count)) ?? 0) + 1)
            p.waits.append((name, number(value)))
        }
        // Qwen: the reply's wait on late reads, split by each drive's read time.
        let late = number(counters["generation.decode_late_wait_seconds"])
        let times = [
            ("the model's drive", number(counters["generation.reads_internal_seconds"])),
            ("the pack's drive", number(counters["generation.reads_external_seconds"])),
            ("the hot copy", number(counters["generation.reads_hot_seconds"])),
        ]
        let all = times.reduce(0) { $0 + $1.1 }
        if late > 0, all > 0 { p.waits += times.filter { $0.1 > 0 }.map { ($0.0, late * $0.1 / all) } }
        p.waits.sort { $0.seconds > $1.seconds }
        // GLM and DeepSeek: the time the reply spent in fetches (several drives read at once); Qwen: its late wait.
        p.wait =
            late > 0 ? late : (counters["decode.drive_activity.wall_seconds.reads"]).map(number) ?? p.waits.reduce(0) { $0 + $1.seconds }
        p.gpu = number(counters["generation.decode_gpu_seconds"] ?? counters["decode.drive_activity.wall_seconds.gpu"])
        let prompt = Int(number(r["prompt_tokens"]))
        p.restored = Int(number(r["cached_tokens"]))
        p.fresh = max(0, prompt - p.restored)
        if let restore = r["prompt_restore"] as? [String: Any] {
            p.lost = max(0, Int(number(restore["wanted"])) - Int(number(restore["restored"])))
            p.why = restore["reason"] as? String
        }
        return p
    }

    /// The verdict: "slower than usual: …" (what happened and what it cost) or "nothing unusual". `status` (the
    /// `/v1/status` it came with) adds the hot copy's experts waiting to be added to a wait on the model's drive.
    public static func verdict(request r: [String: Any], status s: [String: Any] = [:]) -> String {
        let p = parts(r)
        let seconds = (r["seconds"] as? NSNumber)?.doubleValue ?? 0
        guard seconds > 0 else { return "nothing unusual" }
        let short = ((r["memory_budget_deficit_gb_seconds"] as? NSNumber)?.doubleValue ?? 0) / seconds
        let wait = p.waits.first
        let enough = { (cost: Double) in cost >= 2 && cost >= 0.2 * seconds }
        if short >= 1, enough(wait?.seconds ?? 0) {
            return "slower than usual: macOS took back about \(String(format: "%.1f", short)) GB of Origami's memory during this reply,"
                + " so more of the model had to be read from the drive"
        }
        let reread = p.lost >= 1000 && p.fresh > 0 ? p.read * min(1, Double(p.lost) / Double(p.fresh)) : 0
        if enough(reread), reread >= wait?.seconds ?? 0 {
            return "slower than usual: \(grouped(p.lost)) tokens of the prompt had to be read again"
                + (p.why.map { " because " + why($0) } ?? "")
        }
        if let wait, enough(wait.seconds) {
            let sources = (s["experts_from"] as? [String: Any])?["sources"] as? [[String: Any]] ?? []
            let backlog = sources.filter { $0["role"] as? String == "hot" }.reduce(0) {
                $0 + ((($1["backlog_records"] as? NSNumber)?.intValue) ?? 0)
            }
            let drive =
                wait.drive.hasPrefix("copy ")
                ? "the drive of " + wait.drive : wait.drive == "the hot copy" ? "the hot copy's drive" : wait.drive
            return
                "slower than usual: the reply waited \(Int(wait.seconds.rounded())) s for \(drive) to read the parts of the model it needed"
                + (wait.drive == "the model's drive" && backlog > 0
                    ? ", and the hot copy still has \(grouped(backlog)) of them waiting to be added" : "")
        }
        return "nothing unusual"
    }

    /// 6100 as "6,100", as the dashboard writes numbers.
    static func grouped(_ n: Int) -> String {
        let digits = String(abs(n))
        let head = digits.count % 3 == 0 ? 3 : digits.count % 3
        var out = String(digits.prefix(head))
        var at = digits.index(digits.startIndex, offsetBy: head)
        while at < digits.endIndex {
            let next = digits.index(at, offsetBy: 3)
            out += "," + digits[at..<next]
            at = next
        }
        return (n < 0 ? "-" : "") + out
    }
}
