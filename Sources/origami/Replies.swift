import Foundation
import OrigamiEngine

/// The finished replies of the last 14 days (at most 3,000), one JSON line each in `<data_dir>/replies.jsonl`: when, which
/// model and level, how many tokens and how fast; never a word of a prompt or a reply. The front adds the rows its models
/// report (`requests.recent`), so they outlive a model's process and the server's. `GET /v1/replies` lists a day of them;
/// the usual speed of a model at a level (`ReplySpeeds`) comes from them.
final class Replies: @unchecked Sendable {
    struct Row: Codable {
        let id: String, time: Date  // when it finished
        let model: String, level: String, effort: String, finish: String  // how it ended, as `requests.recent` says it
        let prompt: Int, cached: Int, written: Int
        let tps: Double?, readSeconds: Double, writeSeconds: Double, seconds: Double
        enum CodingKeys: String, CodingKey {
            case id, time, model, level, effort, finish, prompt, cached, written, tps, seconds
            case readSeconds = "read_s"
            case writeSeconds = "write_s"
        }
        var counts: Bool { tps != nil && ReplySpeeds.counts(written: written, writeSeconds: writeSeconds) }
        var wire: [String: Any] {
            [
                "time": ISO8601DateFormatter().string(from: time), "model": model, "level": level, "effort": effort, "finish": finish,
                "prompt": prompt, "cached": cached, "written": written, "tps": tps ?? NSNull(), "read_s": readSeconds,
                "write_s": writeSeconds,
                "seconds": seconds,
            ]
        }
    }
    static let days = 14, limit = 3_000
    private let file: URL, log: @Sendable (String) -> Void
    private let lock = NSLock()
    private var rows: [Row] = [], unsaved: [Row] = []
    /// The requests already looked at, so none is added twice.
    private var known = Set<String>()

    init(_ dataDir: URL, log: @escaping @Sendable (String) -> Void = { _ in }) {
        file = dataDir.appendingPathComponent("replies.jsonl")
        self.log = log
        let (saved, whole) = Self.read(file)
        rows = Self.kept(saved)
        known = Set(rows.map(\.id))
        if !whole || rows.count < saved.count { save(rewrite: true) }
    }

    /// The file's rows, and whether every line was read whole (a power cut can leave the last one torn).
    private static func read(_ file: URL) -> (rows: [Row], whole: Bool) {
        guard let data = try? Data(contentsOf: file), !data.isEmpty else { return ([], true) }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let lines = data.split(separator: UInt8(ascii: "\n"))
        let rows = lines.compactMap { try? decoder.decode(Row.self, from: $0) }
        return (rows, rows.count == lines.count && data.last == UInt8(ascii: "\n"))
    }
    /// Today and the 13 days before it; past 3,000 rows the newest nine tenths, so the file is not rewritten at every reply.
    private static func kept(_ rows: [Row]) -> [Row] {
        let oldest = oldest
        let recent = rows.filter { $0.time >= oldest }
        return recent.count > limit ? recent.suffix(limit * 9 / 10) : recent
    }
    private static var oldest: Date {
        let today = Calendar.current.startOfDay(for: Date())
        return Calendar.current.date(byAdding: .day, value: 1 - days, to: today) ?? today
    }

    /// Adds the finished replies among `requests` (`requests.recent` of `model`'s status) not added yet: those that wrote
    /// something, without `origami tune`'s measurements.
    func add(_ requests: [[String: Any]], model: String) {
        lock.withLock {
            let oldest = Self.oldest
            let waiting = unsaved.count
            for request in requests {
                func number(_ key: String) -> Double? { (request[key] as? NSNumber)?.doubleValue }
                func rounded(_ value: Double) -> Double { (value * 100).rounded() / 100 }
                let id =
                    request["request_id"] as? String
                    ?? "\(request["time"] ?? "")/\(request["seconds"] ?? "")/\(request["completion_tokens"] ?? "")"
                guard known.insert(id).inserted, request["tune"] as? Bool != true, let written = number("completion_tokens"), written > 0,
                    let seconds = number("seconds"),
                    let started = (request["time"] as? String).flatMap({ ISO8601DateFormatter().date(from: $0) }),
                    case let time = started.addingTimeInterval(seconds), time >= oldest
                else { continue }
                let read = min(seconds, number("ttft_s") ?? seconds)
                unsaved.append(
                    Row(
                        id: id, time: time, model: model, level: request["mode"] as? String ?? "exact",
                        effort: request["reasoning_effort"] as? String ?? "none", finish: request["finish"] as? String ?? "unknown",
                        prompt: Int(number("prompt_tokens") ?? 0),
                        cached: Int(number("cached_tokens") ?? 0), written: Int(written), tps: number("decode_tps").map(rounded),
                        readSeconds: rounded(read), writeSeconds: rounded(seconds - read), seconds: rounded(seconds)))
            }
            if unsaved.count > waiting { save() }
        }
    }

    /// Appends the unsaved rows, or rewrites the file when old rows go. Rows that cannot be written wait for the next reply's.
    private func save(rewrite: Bool = false) {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        func lines(_ rows: [Row]) throws -> Data { try rows.reduce(into: Data()) { $0 += try encoder.encode($1) + Data("\n".utf8) } }
        let all = rows + unsaved
        let kept = Self.kept(all)
        do {
            try StateFile.locked(file) {
                if rewrite || kept.count < all.count || !FileManager.default.fileExists(atPath: file.path) {
                    // Another server on the same data folder may have added its own.
                    let mine = Set(kept.map(\.id)).union(known)
                    let others = Self.read(file).rows.filter { !mine.contains($0.id) }
                    rows = others.isEmpty ? kept : Self.kept((others + kept).sorted { $0.time < $1.time })
                    known.formUnion(others.map(\.id))
                    try StateFile.replacePrivate(file, with: lines(rows))
                } else {
                    let handle = try FileHandle(forWritingTo: file)
                    defer { try? handle.close() }
                    try handle.seekToEnd()
                    try handle.write(contentsOf: lines(unsaved))
                    rows = all
                }
            }
            unsaved = []
        } catch {
            log("the reply record cannot be written: \(error)")
        }
    }

    /// The speeds of `model` at `level` (nil: the level of its last counted reply), with the last two slow ones only when
    /// they finished since `loaded`: a warning ends with the model that ran slowly.
    func speeds(model: String, level: String?, loaded: Date) -> (level: String, speeds: ReplySpeeds)? {
        lock.withLock {
            let counted = (rows + unsaved).filter { $0.model == model && $0.counts }
            guard let level = level ?? counted.last?.level else { return nil }
            return (level, Self.speeds(counted.filter { $0.level == level }, loaded: loaded))
        }
    }
    private static func speeds(_ counted: [Row], loaded: Date = .distantPast) -> ReplySpeeds {
        ReplySpeeds(
            counted.map { ReplySpeeds.Reply(tps: $0.tps ?? 0, finished: $0.time) },
            current: counted.reversed().prefix { $0.time >= loaded }.count)
    }

    /// `GET /v1/replies`: the replies of a local day, oldest first; without `day` today's, or the last day's that has any.
    func report(day: String?) throws -> [String: Any] {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.dateFormat = "yyyy-MM-dd"
        let all = lock.withLock { rows + unsaved }
        let today = format.string(from: Date())
        let day = day ?? all.last.map { format.string(from: $0.time) } ?? today
        guard let date = format.date(from: day), format.string(from: date) == day else {
            throw ServingFailure("day is a date such as 2026-12-30")
        }
        let calendar = Calendar.current
        let groups = Dictionary(grouping: all.filter(\.counts)) { [$0.model, $0.level] }
        return [
            "day": day, "today": day == today, "replies": all.filter { calendar.isDate($0.time, inSameDayAs: date) }.map(\.wire),
            "usual": groups.keys.sorted { $0.lexicographicallyPrecedes($1) }.compactMap { key in
                let speeds = Self.speeds(groups[key] ?? [])
                return speeds.usual.map { Self.usual($0, speeds.replies, model: key[0], level: key[1]) }
            },
        ]
    }
    static func usual(_ tps: Double, _ replies: Int, model: String, level: String) -> [String: Any] {
        ["tps": (tps * 100).rounded() / 100, "replies": replies, "model": model, "level": level]
    }
}
