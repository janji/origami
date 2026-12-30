import Foundation
import OrigamiEngine

/// `GET /v1/hot-copy/usage` for a model that is not loaded: its hot copy row (`HotCopy.row`) from what is on disk, the
/// counts serving saved, the copy in its place and the GGUF's headers; no weight is read.
extension HotCopy {
    /// What the row needs of a model's files, noted beside its counts (`family/<key>/records.json`) whenever they are read,
    /// so its counts still show while its drive is not connected or asleep.
    struct Records: Codable, Equatable {
        let path: String, experts: [String]
        /// A routed expert's bytes per layer, the experts per layer, how many a token uses, and the weights kept in memory.
        let layerBytes: [Int: Int], count: Int, perToken: Int, dense: UInt64
        var routed: UInt64 { layerBytes.values.reduce(0) { $0 + UInt64($1 * count) } }

        init(_ gguf: GGUFSource, geometry: ModelGeometry, url: URL) {
            path = url.path
            experts = gguf.expertFiles
            layerBytes = FamilyExperts.recordBytes(gguf, geometry: geometry)
            (count, perToken) = (geometry.experts, geometry.expertsPerToken)
            dense = FamilySetup.dense(gguf)
        }
        private static func file(_ settings: Settings, _ key: String) -> URL {
            settings.dataDir.appendingPathComponent("family/\(key)/records.json")
        }
        /// Kept once the model has counts (its folder): without them there is nothing to show.
        func note(_ settings: Settings, key: String) {
            let file = Self.file(settings, key)
            guard FileManager.default.fileExists(atPath: file.deletingLastPathComponent().path), Self.read(file) != self else { return }
            try? StateFile.replacePrivate(file, with: JSONEncoder().encode(self))
        }
        private static func read(_ file: URL) -> Records? {
            (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode(Records.self, from: $0) }
        }
        /// The newest note of the model whose GGUF is `path` (with a variant's experts file), and its key.
        static func noted(_ settings: Settings, path: String, experts: String?) -> (key: String, records: Records)? {
            let folder = settings.dataDir.appendingPathComponent("family", isDirectory: true)
            func written(_ key: String) -> Date {
                (try? file(settings, key).resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
            }
            return ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).compactMap { key in
                read(file(settings, key)).flatMap { records in
                    records.path == path && (experts.map(records.experts.contains) ?? records.experts.isEmpty) ? (key, records) : nil
                }
            }.max { written($0.key) < written($1.key) }
        }
    }

    /// The configured model's row (`settings` loaded for it): the first place's, as the model would find it if it loaded now.
    static func usage(_ settings: Settings) -> [String: Any] {
        let entry = ModelRegistry.entry(settings.model, settings: settings)
        let path = entry?["path"] as? String ?? settings.model.map(Settings.expand) ?? ""
        let variant = entry?["experts"] as? String
        let found = [path, variant].compactMap { $0 }.map { Stores.check($0, within: 3) }.first { $0 != .available } ?? .available
        var model: (key: String, records: Records)?
        if found == .available, let url = FamilySetup.gguf(settings), let gguf = try? ExpertVariant.source(url, settings: settings),
            let geometry = try? ModelGeometry(gguf: gguf)
        {
            let read = (key: FamilySupport.key(gguf), records: Records(gguf, geometry: geometry, url: url))
            read.records.note(settings, key: read.key)
            model = read
        } else {
            model = Records.noted(settings, path: path, experts: variant)
        }
        let base = settings.hotCopyDir ?? settings.dataDir
        let reads = found == .available ? URL(fileURLWithPath: variant ?? path) : nil
        var report: [String: Any] = [
            "detail": NSNull(), "path": NSNull(), "drive": NSNull(), "bytes": Int64(0), "records": 0, "budget_bytes": settings.hotCopy ?? 0,
            "size_limit": NSNull(), "has_counts": false,
        ]
        func finished(_ folder: URL, usage: HotCopyCurve? = nil, tokens: Int = 0) -> [String: Any] {
            var row = row(
                report, settings: settings, base: base, path: folder, reads: reads, readShare: nil, usage: usage, tokens: tokens)
            row["can_build"] = false  // only the loaded model's copy is built
            row["cap"] = settings.hotCopy.map { $0 == 0 ? "off" as Any : $0 as Any } ?? "auto"
            row["model_files"] = found.rawValue
            return row
        }
        guard let (key, records) = model else {
            report["state"] = "not_known"
            report["detail"] =
                found == .available
                ? "This file is not a model Origami runs."
                : "The model's files cannot be read now, and they have not been read before: its counts show once they can."
            return finished(base)
        }
        let folder = FamilySetup.hotFolder(settings, key: key)
        let sizes = FamilySetup.RecordSizes(records.layerBytes, experts: records.count)
        let copy =
            Stores.volume(folder).mounted && Stores.answers(base, within: 3)
            ? OrigamiEngine.HotCopy.open(
                folder: folder, identity: LocalModelIdentity.familyRepresentation(source: key), source: sizes, attaching: false) : nil
        let held = UInt64(copy?.bytes ?? 0)
        let counted = settings.dataDir.appendingPathComponent("family/\(key)", isDirectory: true)
        let uses = OrigamiEngine.HotCopy.loadUses(counted.appendingPathComponent("uses.json"))
        let misses = OrigamiEngine.HotCopy.loadUses(counted.appendingPathComponent("misses.json"))
        let curve = uses.isEmpty && misses.isEmpty ? nil : HotCopyCurve(uses: uses, misses: misses, source: sizes)
        report["bytes"] = copy?.bytes ?? 0
        report["records"] = copy?.keys.count ?? 0
        report["has_counts"] = curve != nil
        let ceiling = FamilySetup.ceiling(settings, host: try? OrigamiHost.current())
        let resident = FamilySetup.resident(settings, routed: records.routed, dense: records.dense, ceiling: ceiling)
        switch place(settings, model: URL(fileURLWithPath: variant ?? path), key: key, routed: records.routed, resident: resident)({ _ in
            held
        }) {
        case .folder(_, let drive, var budget, _, _, let auto):
            if let auto {
                // As the keeper sizes it when the model loads.
                let pick = curve?.automatic(floor: budget, room: auto.room, whole: auto.whole) ?? (min(budget, auto.room), .noCounts)
                budget = max(budget, pick.bytes, held)
                report["size_limit"] = pick.limit.rawValue
            }
            report["state"] = copy == nil ? "learning" : "ready"
            report["drive"] = drive
            report["budget_bytes"] = budget
        case .none(let state, let detail):
            report["state"] = state
            report["detail"] = detail
        }
        return finished(folder, usage: curve, tokens: Int(curve?.counted ?? 0) / max(1, records.layerBytes.count * records.perToken))
    }
}
