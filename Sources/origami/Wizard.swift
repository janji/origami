import Foundation
import OrigamiEngine

/// The first-time setup (`origami setup` on a terminal, with `--answer step=choice` or `--yes` in a script, and the
/// dashboard's first run): one list of steps, each a question with its choices and a default for this Mac, built from
/// what this Mac has (memory, drives), what is already set up and the vetted builds (`VettedBuilds`). The terminal asks
/// them in turn, the dashboard shows the same list (`plan`, `GET v1/setup`) and runs the answers as a job. Every step can
/// be skipped; on a Mac already set up every default keeps what is there. The work is done by the existing commands:
/// `Models.download`, `model add`, `config set`, the classic setup (`Commands.prepare`), `service install`.
enum Wizard {
    // MARK: the vetted builds

    struct Catalog: Decodable {
        struct Model: Decodable {
            let name: String
            let builds: [Build]
        }
        let models: [String: Model]
    }
    struct Build: Decodable {
        struct Score: Decodable {
            let tasks: String
            let passed, total: Int
            let origami, settings: String
        }
        let id, label, repo, format, `class`: String
        var recommended: Bool?
        var base: String?
        var files: [String: String?]?
        var conversion: String?
        var exact: Bool?
        var bytes: UInt64?
        var needsBytes: UInt64?
        var minMemoryGb: Int?
        var memory: String?
        var scores: [Score]?
        var scored: Bool { !(scores ?? []).isEmpty }
    }
    /// The steps that pick a build, in order, by `ModelFamily`.
    static let families: [(key: String, family: ModelFamily)] = [("qwen", .qwen), ("glm", .glm), ("deepseek", .deepseek)]

    static func catalog() throws -> Catalog {
        let data: Data
        if let path = ProcessInfo.processInfo.environment["ORIGAMI_TEST_BUILDS"] {
            data = try Data(contentsOf: URL(fileURLWithPath: path))
        } else {
            data = Data(VettedBuilds.json.utf8)
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Catalog.self, from: data)
    }

    // MARK: this Mac

    struct Drive: Encodable {
        /// "internal" for the Mac's own drive, else the volume's name.
        let id, name, path, kind: String
        let free, total: UInt64
        /// Whether saved prompts can be kept private there (not exFAT or FAT).
        let ownership: Bool
        var rank: Int { ["internal": 3, "thunderbolt": 2, "usb": 1][kind] ?? 0 }
        var external: Bool { kind != "internal" }
        var shown: String { id == "internal" ? "this Mac's drive" : name }
    }
    struct Host {
        let memory: UInt64
        let gpu: String
        let drives: [Drive]
        /// Network shares mounted under /Volumes: named, never offered for Origami's files.
        var shares: [String] = []
        /// A synthetic Mac (`ORIGAMI_TEST_HOST`): nothing is installed in launchd.
        let test: Bool
        var memoryGB: Int { Int((Double(memory) / 1_073_741_824).rounded()) }
    }

    /// This Mac, or the checks' synthetic one: `ORIGAMI_TEST_HOST`, a JSON object of `memory_gb`, `gpu` and `drives`
    /// (`id`, `name`, `path`, `kind` internal|thunderbolt|usb|other|network, `free_gb`, `total_gb`, `ownership`).
    static func host(_ settings: Settings) throws -> Host {
        if let text = ProcessInfo.processInfo.environment["ORIGAMI_TEST_HOST"] {
            guard let object = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] else {
                throw CLIError("ORIGAMI_TEST_HOST is not a JSON object")
            }
            let gb = { (value: Any?) in UInt64(((value as? NSNumber)?.doubleValue ?? 0) * 1e9) }
            let items = object["drives"] as? [[String: Any]] ?? []
            let drives = items.filter { $0["kind"] as? String != "network" }.map { item in
                Drive(
                    id: item["id"] as? String ?? "internal", name: item["name"] as? String ?? "internal drive",
                    path: item["path"] as? String ?? "/", kind: item["kind"] as? String ?? "internal", free: gb(item["free_gb"]),
                    total: gb(item["total_gb"]), ownership: item["ownership"] as? Bool ?? true)
            }
            return Host(
                memory: UInt64(((object["memory_gb"] as? NSNumber)?.doubleValue ?? 32) * 1_073_741_824),
                gpu: object["gpu"] as? String ?? "Apple M-series", drives: drives,
                shares: items.filter { $0["kind"] as? String == "network" }.compactMap { $0["name"] as? String }, test: true)
        }
        let mac = try OrigamiHost.current()
        let home = FileManager.default.homeDirectoryForCurrentUser
        let inside = Stores.volume(home)
        var drives = [
            Drive(
                id: "internal", name: "internal drive", path: home.path, kind: "internal", free: inside.free, total: inside.total,
                ownership: true)
        ]
        var shares: [String] = []
        for volume in Storage.volumes() where volume.path.hasPrefix("/Volumes/") {
            let url = URL(fileURLWithPath: volume.path, isDirectory: true)
            // A network share (SMB, AFP, NFS, WebDAV) is not a drive Origami reads experts from at speed.
            var mount = statfs()
            if statfs(url.path, &mount) == 0, mount.f_flags & UInt32(MNT_LOCAL) == 0 {
                shares.append(url.lastPathComponent)
                continue
            }
            let info = Stores.volume(url)
            guard info.mounted, info.total > 0 else { continue }
            let link = (DriveSpeed.connection(url) ?? "").lowercased()
            let kind = link.contains("thunderbolt") || link.contains("pci") ? "thunderbolt" : link.contains("usb") ? "usb" : "other"
            drives.append(
                Drive(
                    id: url.lastPathComponent, name: url.lastPathComponent, path: url.path, kind: kind, free: info.free,
                    total: info.total, ownership: PromptCache.driveKeepsOwnership(url)))
        }
        return Host(memory: mac.physicalMemory, gpu: mac.gpuName, drives: drives, shares: shares, test: false)
    }

    // MARK: the steps

    struct Choice: Encodable {
        let id, label: String
        var detail: String?
        var recommended = false
    }
    struct Step: Encodable {
        let id, title: String
        var lines: [String] = []
        var choices: [Choice] = []
        var `default`: String
        /// What is set up now, when it is.
        var now: String?
        /// Takes `custom:<Hugging Face repo, file or folder>`.
        var custom = false
        /// Done from the terminal only (the dashboard's server is already running).
        var terminalOnly = false
        enum CodingKeys: String, CodingKey {
            case id, title, lines, choices, `default`, now, custom
            case terminalOnly = "terminal_only"
        }
    }
    static let order = [
        "mac", "qwen", "glm", "deepseek", "drive", "hot_copy", "prompts", "request_log", "context", "memory", "quality", "updates",
        "service", "test",
    ]

    /// What the steps are built from.
    struct Context {
        let settings: Settings
        let host: Host
        let catalog: Catalog
        /// The model of each family already set up: its name (or path) and, where the wizard added it, its build.
        let present: [String: (name: String, build: String?)]
        let serviceInstalled: Bool
        /// Listed builds already on this Mac (a folder, or a GGUF's first file), by build id: used, not downloaded.
        var found: [String: URL] = [:]
        var setUp: Bool { !present.isEmpty }
    }

    /// Where a listed build is already, complete: in a place an earlier setup or download put it (`<models_dir>`, each
    /// drive's `Origami/models`, the places `Models.find` searches), as its repo's folder; nil when it is not.
    static func locate(_ build: Build, drives: [Drive], settings: Settings) -> URL? {
        let folder = build.repo.replacingOccurrences(of: "/", with: "--")
        let places = [settings.modelsDir] + drives.map { URL(fileURLWithPath: $0.path).appendingPathComponent("Origami/models") }
        guard let files = build.files else {
            return places.lazy.map { $0.appendingPathComponent(folder, isDirectory: true) }
                .first { (try? ModelSource(directory: $0)) != nil } ?? Models.find(repo: build.repo, settings: settings)
        }
        let names = files.keys.map { String($0.split(separator: "/").last!) }.sorted()
        for place in places {
            let dir = place.appendingPathComponent(folder, isDirectory: true)
            if names.allSatisfy({ FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).path) }) {
                return dir.appendingPathComponent(names.first { $0.contains("-00001-of-") } ?? names[0])
            }
        }
        return nil
    }
    /// The listed build a folder or file given as another build is (its repo's folder name, or one of its files' names).
    static func listed(_ url: URL, catalog: Catalog, family: String) -> Build? {
        catalog.models[family]?.builds.first { build in
            build.files == nil
                ? url.lastPathComponent == build.repo.replacingOccurrences(of: "/", with: "--")
                    && FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path)
                : build.files!.keys.contains { $0.split(separator: "/").last.map(String.init) == url.lastPathComponent }
        }
    }

    static func context(_ settings: Settings) throws -> Context {
        var present: [String: (name: String, build: String?)] = [:]
        let entries = (try? ModelRegistry.entries(settings)) ?? []
        // The default model first, so a family shows the one that serves.
        for entry in entries.sorted(by: { a, _ in a["name"] as? String == settings.model }) {
            guard let name = entry["name"] as? String else { continue }
            let family = (entry["family"] as? String).flatMap(ModelFamily.init(rawValue:)) ?? .qwen
            let key = families.first { $0.family == family }!.key
            if present[key] == nil { present[key] = (name, entry["build"] as? String) }
        }
        if ModelRegistry.entry(settings.model, settings: settings) == nil {
            if let gguf = FamilySetup.gguf(settings), let source = try? GGUFSource(gguf),
                let family = ModelFamily.detect(gguf: source.metadata), let key = families.first(where: { $0.family == family })?.key,
                present[key] == nil
            {
                present[key] = (gguf.path, nil)
            } else if present["qwen"] == nil, let url = Models.locate(settings.model, settings: settings),
                FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path)
            {
                present["qwen"] = (url.path, nil)
            }
        }
        let plist = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/LaunchAgents/com.origami.serve.plist")
        var context = Context(
            settings: settings, host: try host(settings), catalog: try catalog(), present: present,
            serviceInstalled: FileManager.default.fileExists(atPath: plist.path))
        for (key, model) in context.catalog.models where present[key] == nil {
            for build in model.builds where build.scored {
                if let url = locate(build, drives: context.host.drives, settings: settings) { context.found[build.id] = url }
            }
        }
        return context
    }

    static func gb(_ bytes: UInt64) -> String { OrigamiPlan.gigabytes(bytes) }
    /// The id of the drive a path is on: the deepest listed drive folder holding it, else the Mac's own drive (a path
    /// off /Volumes); nil for a drive not listed.
    static func driveID(_ url: URL, _ host: Host) -> String? {
        host.drives.filter { url.path.hasPrefix($0.path + "/") }.max { $0.path.count < $1.path.count }?.id
            ?? (url.path.hasPrefix("/Volumes/") ? nil : "internal")
    }
    /// The drives the chosen models are on: found in place, a custom path, one set up already, or the download's drive.
    static func modelDrives(_ context: Context, _ answers: [String: String]) -> Set<String> {
        var ids = Set<String>()
        for (key, _) in families {
            let answer = answers[key] ?? "skip"
            var url: URL?
            if let found = context.found[answer] {
                url = found
            } else if answer.hasPrefix("custom:"), isLocal(String(answer.dropFirst(7))) {
                url = URL(fileURLWithPath: Settings.expand(String(answer.dropFirst(7))))
            } else if ["keep", "skip"].contains(answer), let name = context.present[key]?.name {
                url = Models.locate(name, settings: context.settings) ?? URL(fileURLWithPath: name)
            } else if answer != "skip", let drive = answers["drive"], context.host.drives.contains(where: { $0.id == drive }) {
                ids.insert(drive)
            }
            if let url, let id = driveID(url, context.host) { ids.insert(id) }
        }
        return ids
    }
    /// The drive a path is on, by the names the steps use.
    static func where_(_ url: URL, _ host: Host) -> String {
        host.drives.filter { url.path.hasPrefix($0.path + "/") }.max { $0.path.count < $1.path.count }?.shown ?? Stores.driveName(url.path)
    }

    /// One plain line for a build: download, memory, quality, how Origami runs it.
    /// `here`: already on this Mac, so no download size.
    static func line(_ build: Build, base: Build?, needsBase: Bool, here: Bool = false) -> String {
        var parts: [String] = []
        let size = build.needsBytes ?? build.bytes
        if !here {
            parts.append(
                (size.map { "about " + gb($0) + (build.needsBytes != nil ? " to download and convert" : " download") }
                    ?? "download size not recorded")
                    + (needsBase && base != nil ? " (and about \(gb(base!.bytes ?? 0)) for \(base!.label), which it runs on)" : ""))
        }
        parts.append(build.memory ?? "memory it needs: not measured")
        if let score = build.scores?.first {
            parts.append("solved \(score.passed) of \(score.tasks) (Origami \(score.origami), \(score.settings))")
        }
        switch build.class {
        case "native": parts.append("runs as published, nothing converted")
        case "quantized once": parts.append("converted once, nothing quantized twice")
        default: parts.append("converted with a loss: \(build.conversion ?? "some weights are quantized twice"); its cost is not measured")
        }
        if build.exact == false {
            parts.append(base.map { "replies differ from \($0.label)'s" } ?? "replies differ from the published model's")
        }
        if build.files?.values.allSatisfy({ $0 != nil }) == true { parts.append("checksums pinned") }
        return parts.joined(separator: "; ")
    }

    /// The step `id`, given the answers so far (earlier steps' choices decide later defaults).
    static func step(_ id: String, _ context: Context, _ answers: [String: String]) -> Step {
        let host = context.host
        let settings = context.settings
        switch id {
        case "mac":
            var step = Step(id: id, title: "This Mac", default: "ok")
            step.lines.append("\(host.gpu), \(host.memoryGB) GB of memory.")
            if host.memoryGB < 16 {
                step.lines.append("Origami needs 16 GB or more (24 GB or more for more than an 8K context); it cannot run here.")
            } else if host.memoryGB < 24 {
                step.lines.append("16 GB runs Qwen with an 8K context only, and slowly; 24 GB or more is recommended.")
            }
            for drive in host.drives {
                let kind =
                    [
                        "internal": "this Mac's own SSD, the fastest", "thunderbolt": "an external Thunderbolt or USB4 drive",
                        "usb": "an external USB drive: slower, and a USB 2 cable or hub makes it very slow",
                    ][drive.kind] ?? "an external drive"
                step.lines.append(
                    "\(drive.name): \(gb(drive.free)) free of \(gb(drive.total)), \(kind)"
                        + (drive.ownership ? "" : "; exFAT or FAT: it cannot keep saved prompts private"))
            }
            for share in host.shares {
                step.lines.append("\(share): a network share; Origami keeps none of its files there (too slow, and it can go away).")
            }
            if host.drives.contains(where: \.external) {
                step.lines.append(
                    "An external drive must stay connected while Origami runs, and macOS asks once for permission to read it "
                        + "(Removable Volumes). A drive that reads the same files very often can slow down; `origami refresh` fixes that.")
            }
            step.choices = [Choice(id: "ok", label: "Continue")]
            return step
        case "qwen", "glm", "deepseek":
            let model = context.catalog.models[id]
            let name = model?.name ?? id
            var step = Step(id: id, title: name, default: "skip")
            step.custom = true
            let builds = model?.builds ?? []
            let fits = { (build: Build) in host.memoryGB >= (build.minMemoryGb ?? 16) }
            if let present = context.present[id] {
                step.now = present.name + (present.build.map { $0 == "custom" ? " (custom, not vetted)" : " (\($0))" } ?? "")
                step.choices.append(Choice(id: "keep", label: "Keep \(present.name)"))
                step.default = "keep"
            }
            let recommended = builds.first { $0.recommended == true && $0.scored && fits($0) }
            // Only builds Origami has scored are offered; another one is the custom choice, not vetted.
            for build in builds where build.scored {
                let base = build.base.flatMap { id in builds.first { $0.id == id } }
                var detail = line(
                    build, base: base, needsBase: context.present[id] == nil && base.map { context.found[$0.id] == nil } ?? true,
                    here: context.found[build.id] != nil)
                if let url = context.found[build.id] {
                    detail = "already on \(where_(url, context.host)) (\(url.path)): use it, nothing to download; " + detail
                }
                if !fits(build) {
                    detail = "never run on a Mac with less than \(build.minMemoryGb ?? 16) GB; " + detail
                }
                step.choices.append(
                    // Every build marked so that fits (DeepSeek: one of each release); `recommended`, the first, is the default's.
                    Choice(id: build.id, label: build.label, detail: detail, recommended: build.recommended == true && fits(build)))
            }
            step.choices.append(
                Choice(
                    id: "custom", label: "Another build: a Hugging Face repo, or a file or folder on this Mac",
                    detail: "checked from its headers before anything is downloaded; not vetted"))
            step.choices.append(Choice(id: "skip", label: context.present[id] == nil ? "Not now" : "Skip"))
            // Qwen is what Origami is made for; GLM and DeepSeek are offered, not downloaded unless chosen.
            if context.present[id] == nil, id == "qwen", let recommended { step.default = recommended.id }
            // A listed build already on a drive is used rather than downloaded again.
            if context.present[id] == nil, !(id == "qwen" && recommended.map { context.found[$0.id] != nil } == true),
                let here = builds.first(where: { $0.scored && fits($0) && context.found[$0.id] != nil })
            {
                step.default = here.id
            }
            if recommended == nil, context.present[id] == nil {
                step.lines.append("No vetted build of \(name) has run on a Mac with \(host.memoryGB) GB; the list says where each ran.")
            }
            return step
        case "drive":
            var step = Step(id: id, title: "Where the models go", default: "skip")
            let need = downloadBytes(context, answers)
            guard need > 0 else {
                step.lines.append("Nothing to download.")
                step.choices = [Choice(id: "skip", label: "Continue")]
                return step
            }
            step.lines.append("The downloads need \(gb(need)), with 5 GB to spare on the drive. They resume if stopped.")
            let room = host.drives.filter { $0.free >= need + 5_000_000_000 }.sorted { $0.rank > $1.rank }
            for drive in host.drives {
                let fits = drive.free >= need + 5_000_000_000
                step.choices.append(
                    Choice(
                        id: drive.id,
                        label: drive.name + (drive.id == "internal" ? " (\(settings.modelsDir.path))" : " (\(drive.path)/Origami/models)"),
                        detail: fits ? "\(gb(drive.free)) free" : "too little room: \(gb(drive.free)) free",
                        recommended: drive.id == room.first?.id))
            }
            step.choices.append(Choice(id: "skip", label: "Download nothing now"))
            if let best = room.first {
                step.default = best.id
                if best.external {
                    step.lines.append(
                        "\(best.name) is an external drive: keep it connected while Origami runs; macOS will ask once to let Origami read it."
                    )
                }
            } else {
                step.lines.append("No drive has that much room: free some space, connect a bigger drive, or choose fewer builds.")
            }
            return step
        case "hot_copy":
            var step = Step(id: id, title: "Copies of the experts (read faster than from the model's own files)", default: "auto")
            if let dir = settings.hotCopyDir { step.now = dir.path }
            // Relative to where the chosen models really are: a copy on a model's own drive reads from the same drive.
            let models = modelDrives(context, answers)
            let data = driveID(settings.dataDir, host) ?? "internal"
            let others = host.drives.filter { !models.contains($0.id) && $0.free >= 40_000_000_000 }.sorted { $0.rank > $1.rank }
            step.lines.append(
                "The hot copy holds the experts used most: 20-40 GB to start, grown while it pays and while the drive keeps "
                    + "20 GB free, built while serving. Nothing else is copied unless you choose a full copy.")
            var proposal = "off"
            if let best = others.first {
                proposal = best.id == data ? "auto" : best.id
                step.lines.append("Best on another drive than the models', read alongside them: \(best.name) is proposed.")
            } else if !models.contains(data) {
                proposal = "auto"
            } else {
                step.lines.append(
                    "The models are on the only drive with room: a hot copy there would read from the same drive and give nothing, "
                        + "so none is proposed. Connect a second fast drive and run setup again.")
            }
            step.lines.append("Or give a size, such as 30GB: the hot copy at that size.")
            step.choices.append(
                Choice(
                    id: "auto", label: "A hot copy in the data folder",
                    detail: settings.dataDir.path + ", 20-40 GB to start"
                        + (models.contains(data) ? "; it is the models' drive, so it gives nothing" : "")))
            for drive in host.drives where drive.id != "internal" && drive.id != data && !models.contains(drive.id) {
                step.choices.append(
                    Choice(id: drive.id, label: "A hot copy on \(drive.name)", detail: "20-40 GB to start; \(gb(drive.free)) free there"))
            }
            if let full = fullCopy(context, answers) {
                step.choices.append(
                    Choice(
                        id: "full", label: "All experts, \(gb(full.bytes)), on \(full.drive.name)",
                        detail: "a full copy, read alongside the model's drive; it leaves \(gb(full.drive.free - full.bytes)) free there"))
            } else {
                step.lines.append(
                    "A full copy of all experts can be chosen once a Qwen MLX model is on this Mac and another drive has room for it with 20 GB to spare."
                )
            }
            step.choices.append(Choice(id: "off", label: "No copies"))
            step.default = proposal
            if context.setUp || settings.hotCopyDir != nil {
                step.choices.insert(Choice(id: "keep", label: "Keep as it is"), at: 0)
                step.default = "keep"
            }
            // The default is the choice marked recommended.
            for index in step.choices.indices { step.choices[index].recommended = step.choices[index].id == step.default }
            return step
        case "prompts":
            var step = Step(id: id, title: "Saved prompts (so a follow-up or a restart starts where it was)", default: "keep")
            step.now = settings.promptCacheRoot.path
            step.lines.append("They stay where they are unless you choose: \(settings.promptCacheRoot.path).")
            step.choices.append(Choice(id: "keep", label: "Keep them there", recommended: true))
            for drive in host.drives where drive.id != "internal" {
                step.choices.append(
                    Choice(
                        id: drive.id, label: "On \(drive.name)",
                        detail: drive.ownership ? "read at that drive's speed" : "not possible: exFAT or FAT cannot keep them private"))
            }
            return step
        case "request_log":
            var step = Step(id: id, title: "Request records (one line per request, for your own review)", default: "off")
            if let log = settings.requestLog {
                step.now = log.path
                step.default = "keep"
                step.choices.append(Choice(id: "keep", label: "Keep \(log.path)"))
            }
            step.choices.append(Choice(id: "off", label: "Off", detail: "nothing is recorded", recommended: settings.requestLog == nil))
            step.choices.append(
                Choice(id: "on", label: "On", detail: "in \(settings.dataDir.appendingPathComponent("requests").path), on this Mac only"))
            return step
        case "context":
            var step = Step(id: id, title: "Context size (how long a conversation can be)", default: "auto")
            if settings.sources["context"] != nil {
                step.now = "\(settings.context / 1024)K"
                step.choices.append(Choice(id: "keep", label: "Keep \(settings.context / 1024)K"))
                step.default = "keep"
            } else if host.memoryGB < 24 {
                step.default = "8k"
                step.lines.append("With \(host.memoryGB) GB only an 8K context fits.")
            }
            step.choices.append(
                Choice(
                    id: "auto", label: "What this Mac keeps in memory",
                    detail:
                        "Qwen: the largest of 32K to 128K the memory plan keeps in memory, chosen once the model is here; GLM and DeepSeek keep 8K",
                    recommended: step.default == "auto"))
            for size in ["8k", "32k", "64k", "128k", "256k"] { step.choices.append(Choice(id: size, label: size.uppercased())) }
            return step
        case "memory":
            var step = Step(id: id, title: "Memory limit", default: "auto")
            if let limit = settings.memoryLimit {
                step.now = gb(limit)
                step.choices.append(Choice(id: "keep", label: "Keep \(gb(limit))"))
                step.default = "keep"
            }
            step.choices.append(
                Choice(
                    id: "auto", label: "Automatic", detail: "Origami takes what macOS can spare and gives it back when other apps need it",
                    recommended: true))
            step.lines.append("Or a size such as 24GB. `origami tune` later finds this Mac's fastest limit.")
            return step
        case "quality":
            var step = Step(id: id, title: "Quality", default: "exact")
            if settings.sources["quality"] != nil {
                step.now = settings.display("quality")
                step.choices.append(Choice(id: "keep", label: "Keep \(settings.display("quality"))"))
                step.default = "keep"
            }
            step.choices.append(Choice(id: "exact", label: "Exact", detail: "the model's own replies", recommended: true))
            step.lines.append("Quicker levels skip some experts and change replies: " + QualityDial.offeredByModel + ".")
            return step
        case "updates":
            var step = Step(id: id, title: "Check GitHub for new releases once a day?", default: "yes")
            step.lines.append("Only the public release list is read; nothing about this Mac is sent. Nothing installs by itself.")
            if context.setUp || settings.sources["update_check"] != nil {
                step.now = settings.updateCheck ? "on" : "off"
                step.choices.append(Choice(id: "keep", label: "Keep it \(settings.updateCheck ? "on" : "off")"))
                step.default = "keep"
            }
            step.choices.append(
                Choice(id: "yes", label: "Yes", detail: "the dashboard, status and doctor say when a newer one is out", recommended: true))
            step.choices.append(Choice(id: "no", label: "No", detail: "`origami update --check` asks when you want"))
            return step
        case "service":
            var step = Step(id: id, title: "Start Origami at login", default: context.setUp ? "no" : "yes")
            step.terminalOnly = true
            if context.serviceInstalled {
                step.now = "installed (com.origami.serve)"
                step.default = "keep"
                step.choices.append(Choice(id: "keep", label: "Keep it"))
            }
            step.choices.append(
                Choice(
                    id: "yes", label: "Yes", detail: "`origami service install`: a LaunchAgent that starts the server now and at each login"
                ))
            step.choices.append(
                Choice(id: "no", label: context.serviceInstalled ? "Leave it" : "Not now", detail: "start it yourself with `origami serve`")
            )
            if externalPlaces(context, answers).first != nil {
                step.lines.append(
                    "Origami's files are on an external drive: macOS will ask once to allow Removable Volumes for origami. "
                        + "Click Allow (System Settings › Privacy & Security › Files and Folders has it later).")
            }
            return step
        default:
            var step = Step(id: "test", title: "A first test request", default: "yes")
            step.terminalOnly = true
            step.choices = [
                Choice(
                    id: "yes", label: "Yes", detail: "one short question to http://127.0.0.1:\(settings.port)/v1 once the server answers"),
                Choice(id: "no", label: "No"),
            ]
            return step
        }
    }

    /// The build chosen at a model step, nil for keep, skip or custom.
    static func chosenBuild(_ key: String, _ context: Context, _ answers: [String: String]) -> Build? {
        let choice = answers[key] ?? step(key, context, answers).default
        return context.catalog.models[key]?.builds.first { $0.id == choice }
    }
    /// Bytes the chosen builds download, a base build not here yet included.
    static func downloadBytes(_ context: Context, _ answers: [String: String]) -> UInt64 {
        var total: UInt64 = 0
        for (key, _) in families {
            guard let build = chosenBuild(key, context, answers) else { continue }
            if context.found[build.id] == nil { total += build.needsBytes ?? build.bytes ?? 0 }
            if let base = build.base, context.present[key] == nil, context.found[base] == nil,
                let baseBuild = context.catalog.models[key]?.builds.first(where: { $0.id == base })
            {
                total += baseBuild.bytes ?? 0
            }
        }
        return total
    }
    /// A copy of all of a Qwen MLX model's experts (`StoreBuilder.packBytes`), offered only for a model on this Mac
    /// (set up or found) and on another drive that keeps 20 GB free after it (the hot copy's reserve): its size and drive.
    static func fullCopy(_ context: Context, _ answers: [String: String]) -> (bytes: UInt64, drive: Drive)? {
        let chosen = answers["qwen"].flatMap { context.found[$0] }
        let path = chosen?.path ?? (context.present["qwen"].map { Models.locate($0.name, settings: context.settings)?.path } ?? nil)
        guard let path, let model = try? ModelSource(directory: URL(fileURLWithPath: path)), model.ggufExperts == nil else { return nil }
        let bytes = StoreBuilder.packBytes(model)
        let here = where_(URL(fileURLWithPath: path), context.host)
        return context.host.drives.filter { $0.shown != here && $0.free >= bytes + 20_000_000_000 }.max { $0.rank < $1.rank }
            .map { (bytes, $0) }
    }

    /// The external drives the answers put Origami's files on.
    static func externalPlaces(_ context: Context, _ answers: [String: String]) -> [Drive] {
        let ids = ["drive", "hot_copy", "prompts"].compactMap { answers[$0] }
        var drives = context.host.drives.filter { ids.contains($0.id) && $0.external }
        let paths = [context.settings.dataDir.path, context.settings.promptCacheRoot.path] + context.present.values.map(\.name)
        drives += context.host.drives.filter { drive in drive.external && paths.contains { $0.hasPrefix(drive.path + "/") } }
        return drives
    }

    /// Every step with its default, each built on the defaults before it: what `--json` prints and the dashboard shows.
    static func plan(_ context: Context, answers given: [String: String] = [:]) -> [Step] {
        var answers = given
        return order.map { id in
            let step = step(id, context, answers)
            if answers[id] == nil { answers[id] = step.default }
            return step
        }
    }
    static func planJSON(_ settings: Settings) throws -> [String: Any] {
        let context = try context(settings)
        let encoder = JSONEncoder()
        let steps = try JSONSerialization.jsonObject(with: encoder.encode(plan(context)))
        return [
            "steps": steps, "set_up": context.setUp, "drives": try JSONSerialization.jsonObject(with: encoder.encode(context.host.drives)),
        ]
    }

    // MARK: running it

    /// Whether `origami setup` is this wizard: answers, `--json`, or a person (or `--yes`) with no model or store given;
    /// a dashboard job's `setup --yes` (copies of the experts) and `setup --model …` stay the classic setup.
    static func applies(flags: [String: [String]], switches: Set<String>) -> Bool {
        if flags["answer"] != nil || switches.contains("json") { return true }
        guard flags["model"] == nil, flags["store"] == nil, ProcessInfo.processInfo.environment["ORIGAMI_JOB"] == nil else { return false }
        return Terminal.interactive || switches.contains("yes")
    }

    /// Parses `--answer step=choice` (repeatable; `custom:<source>` at a model step).
    static func answers(_ flags: [String: [String]]) throws -> [String: String] {
        var answers: [String: String] = [:]
        for text in flags["answer"] ?? [] {
            guard let equals = text.firstIndex(of: "="), order.contains(String(text[..<equals])) else {
                throw CLIError.usage("--answer takes step=choice, a step being one of \(order.joined(separator: ", "))")
            }
            answers[String(text[..<equals])] = String(text[text.index(after: equals)...])
        }
        return answers
    }

    static func run(flags: [String: [String]], switches: Set<String>) async throws {
        var flags = flags
        let given = try answers(flags)
        flags.removeValue(forKey: "answer")
        let settings = try Settings.load(flags: flags)
        var context = try context(settings)
        if switches.contains("json") {
            print(
                String(
                    decoding: try JSONSerialization.data(withJSONObject: try planJSON(settings), options: [.prettyPrinted, .sortedKeys]),
                    as: UTF8.self))
            return
        }
        let ask = Terminal.interactive && !switches.contains("yes")
        if ask {
            print("Origami setup. Return takes the [default]; s skips a step; q stops. Run it again any time: it keeps what is set up.\n")
        }
        var answers = given
        for (index, id) in order.enumerated() {
            let step = step(id, context, answers)
            if id == "mac" {
                print("\(index + 1). \(step.title)")
                for line in step.lines { print("   " + line) }
                print("")
                guard context.host.memoryGB >= 16 else {
                    throw CLIError("This Mac has \(context.host.memoryGB) GB of memory; Origami needs 16 GB or more.")
                }
                answers[id] = "ok"
                continue
            }
            if answers[id] == nil, !ask { answers[id] = step.default }
            show(step, number: index + 1, chosen: ask ? nil : answers[id])
            if ask, answers[id] == nil { answers[id] = try prompt(step) }
            if answers[id] == "custom" {
                guard ask else { throw CLIError.usage("At \(id), give the build as --answer \(id)=custom:<owner/name, file or folder>") }
                print("   Hugging Face repo (owner/name), or a .gguf file or model folder on this Mac: ", terminator: "")
                answers[id] = "custom:" + (readLine() ?? "").trimmingCharacters(in: .whitespaces)
            }
            if let answer = answers[id], answer.hasPrefix("custom:"), isLocal(String(answer.dropFirst(7))),
                case let url = URL(fileURLWithPath: Settings.expand(String(answer.dropFirst(7)))),
                let build = listed(url, catalog: context.catalog, family: id)
            {
                print("   \(url.path) is the listed build \(build.label): it is used from there, as vetted.")
                context.found[build.id] = url
                answers[id] = build.id
            }
            if let answer = answers[id], answer.hasPrefix("custom:") {
                answers[id] =
                    try judgeCustom(String(answer.dropFirst(7)), family: id, settings: settings, ask: ask, switches: switches)
                    .map { "custom:" + $0 } ?? "skip"
            }
            try validate(step, answers[id]!)
        }
        try await apply(context, answers: answers, flags: flags, switches: switches)
    }

    static func show(_ step: Step, number: Int, chosen: String?) {
        print("\(number). \(step.title)" + (step.now.map { "  (now: \($0))" } ?? ""))
        for line in step.lines { print("   " + line) }
        for (index, choice) in step.choices.enumerated() {
            let marks = (choice.recommended ? " [recommended]" : "") + (choice.id == step.default ? " [default]" : "")
            print("   \(index + 1)) \(choice.label)\(marks)")
            if let detail = choice.detail { print("      \(detail)") }
        }
        if let chosen { print("   -> \(step.choices.first { $0.id == chosen }?.label ?? chosen)") }
        print("")
    }

    static func prompt(_ step: Step) throws -> String {
        while true {
            print("   Choice [\(step.default)]: ", terminator: "")
            guard let line = readLine()?.trimmingCharacters(in: .whitespaces) else { return step.default }
            if line.isEmpty { return step.default }
            if line == "q" { throw CLIError("Stopped; nothing was changed. Run `origami setup` again to continue.") }
            if line == "s" { return ["keep", "skip", "no", "off"].first { id in step.choices.contains { $0.id == id } } ?? "keep" }
            if let number = Int(line), (1...step.choices.count).contains(number) { return step.choices[number - 1].id }
            if step.choices.contains(where: { $0.id == line })
                || (["memory", "hot_copy"].contains(step.id) && Settings.parseBytes(line) != nil)
            {
                return line
            }
            print("   Type a number from 1 to \(step.choices.count), Return, s or q.")
        }
    }

    static func validate(_ step: Step, _ answer: String) throws {
        let free =
            (["memory", "hot_copy"].contains(step.id) && Settings.parseBytes(answer) != nil) || answer.hasPrefix("custom:")
            || answer == "skip"
            || answer == "keep"
        guard free || step.choices.contains(where: { $0.id == answer }) else {
            throw CLIError.usage(
                "\(answer) is not a choice at \(step.id): " + step.choices.map(\.id).joined(separator: ", ")
                    + (step.custom ? ", custom:<source>" : ""))
        }
    }

    /// D5's header check of a build not in the list, before anything is downloaded: native, converted once, lossy or
    /// refused. The source to add (one build of a repo that holds several: picked from the list on a terminal), nil when
    /// nothing is (a lossy one is added only with a yes or `--lossy`).
    static func judgeCustom(_ source: String, family: String, settings: Settings, ask: Bool, switches: Set<String>) throws -> String? {
        print("   Not vetted: \(source)")
        let reports: [CompatibilityReport]
        do { reports = try customReports(source) } catch {
            print("   Refused: \(error)")
            return nil
        }
        let wanted = families.first { $0.key == family }!.family
        let mine = reports.filter { $0.family == wanted }
        guard var report = mine.first else {
            print(
                "   Refused: "
                    + (reports.first.map { $0.family == nil ? $0.reason : "it is \($0.family!.displayName), not this model" }
                        ?? "no model found there"))
            return nil
        }
        if mine.count > 1 {
            print("   It holds \(mine.count) builds of this model:")
            for (index, one) in mine.enumerated() {
                print(
                    "   \(index + 1)) \(one.source)  \(gb(UInt64(max(0, one.totalBytes))))  \(one.verdict == .runs ? "native" : one.verdict.rawValue)"
                )
            }
            guard ask else {
                print("   Give one as --answer \(family)=custom:<one of these>.")
                return nil
            }
            print("   Which one? [1-\(mine.count), Return for none]: ", terminator: "")
            guard let number = Int(readLine()?.trimmingCharacters(in: .whitespaces) ?? ""), (1...mine.count).contains(number) else {
                return nil
            }
            report = mine[number - 1]
        }
        switch report.verdict {
        case .refused:
            print("   Refused: \(report.reason)")
            return nil
        case .runs:
            print("   Native: Origami runs it as published (\(gb(UInt64(max(0, report.totalBytes))))).")
        case .converts:
            if let loss = ModelCompatibility.lossLine(report) {
                print("   " + loss)
                if !Terminal.confirm("   Convert it with this loss?", yes: switches.contains("lossy"), flag: "--lossy") { return nil }
            } else {
                print("   Converted once: nothing is quantized twice (\(gb(UInt64(max(0, report.totalBytes)))) to read).")
            }
        }
        return mine.count > 1 ? report.source : source
    }

    /// A path (as `model add` reads one: `/`, `~` or `.` first, or there now), not a Hugging Face repo.
    static func isLocal(_ source: String) -> Bool {
        "/~.".contains(source.first ?? "/") || FileManager.default.fileExists(atPath: Settings.expand(source))
    }

    /// The header check's reports for a file or folder here, or for a Hugging Face repo (a GGUF set within it as
    /// `owner/name/<folder>/<name prefix>`, as the report names it).
    static func customReports(_ source: String) throws -> [CompatibilityReport] {
        if isLocal(source) { return [try ModelCompatibility.check(local: URL(fileURLWithPath: Settings.expand(source)))] }
        let parts = source.split(separator: "/").map(String.init)
        guard parts.count >= 2 else { throw CLIError("\(source) is neither a file or folder here nor a Hugging Face repo (owner/name)") }
        let reports = try ModelCompatibility.check(hub: HubRepo(parts[0] + "/" + parts[1]))
        guard parts.count > 2 else { return reports }
        let one = reports.filter { [source, source + ".gguf"].contains($0.source) }
        guard !one.isEmpty else {
            throw CLIError("\(parts[0])/\(parts[1]) has no build \(source); it holds " + reports.map(\.source).joined(separator: ", "))
        }
        return one
    }

    // MARK: doing it

    static func apply(_ context: Context, answers: [String: String], flags: [String: [String]], switches: Set<String>) async throws {
        let settings = context.settings
        let drive = context.host.drives.first { $0.id == answers["drive"] }
        // The room, before a byte is fetched.
        let need = downloadBytes(context, answers)
        if need > 0 {
            guard let drive else {
                print("Nothing downloaded: no drive was chosen for \(gb(need)).")
                return try await finish(context, answers: answers, flags: flags, installed: [])
            }
            guard drive.free >= need + 5_000_000_000 else {
                throw CLIError(
                    "The downloads need \(gb(need)) and 5 GB to spare, and \(drive.name) has \(gb(drive.free)) free: nothing was downloaded. "
                        + "Choose another drive (--answer drive=<drive>) or fewer builds.")
            }
        }
        let folder =
            drive.map { $0.id == "internal" ? settings.modelsDir : URL(fileURLWithPath: $0.path).appendingPathComponent("Origami/models") }
            ?? settings.modelsDir
        if let drive, drive.external, need > 0 {
            print(
                "macOS may now ask to let origami read \(drive.name) (Removable Volumes): click Allow, or the download cannot start.")
        }
        var installed: [(key: String, name: String)] = []
        for (key, _) in families {
            let answer = answers[key] ?? "skip"
            if answer.hasPrefix("custom:") {
                installed.append((key, try await addCustom(String(answer.dropFirst(7)), into: folder, flags: flags, switches: switches)))
            } else if let build = context.catalog.models[key]?.builds.first(where: { $0.id == answer }) {
                var base = context.present[key]?.name
                if let id = build.base, base == nil, let baseBuild = context.catalog.models[key]?.builds.first(where: { $0.id == id }) {
                    base = try await add(baseBuild, base: nil, into: folder, found: context.found[id], flags: flags)
                }
                installed.append(
                    (
                        key,
                        try await add(
                            build, base: build.base == nil ? nil : base, into: folder, found: context.found[build.id], flags: flags)
                    ))
            }
        }
        try await finish(context, answers: answers, flags: flags, installed: installed)
        // Copies are what the hot-copy step said: a full copy only when it was chosen, on the drive it named.
        let full = answers["hot_copy"] == "full" ? fullCopy(context, answers) : nil
        if !installed.isEmpty || full != nil {
            var prepareFlags = flags
            if let full, full.drive.id != "internal" { prepareFlags["store"] = [full.drive.path + "/Origami"] }
            print(
                full.map { "Copies: all experts (\(gb($0.bytes))) on \($0.drive.name), then the hot copy while serving." }
                    ?? "Copies: only the hot copy, built while serving; no full copy.")
            try await Commands.prepare(
                flags: prepareFlags, switches: switches.subtracting(["yes", "full-pack"]).union(full == nil ? ["no-pack"] : []), quiet: true
            )
        }
        try service(context, answers: answers, flags: flags)
        try await test(context, answers: answers, flags: flags)
    }

    /// Downloads a listed build (resumable, checksums checked) and adds it under its id; returns that name.
    static func add(_ build: Build, base: String?, into folder: URL, found: URL?, flags: [String: [String]]) async throws -> String {
        let settings = try Settings.load(flags: flags)
        if ModelRegistry.entry(build.id, settings: settings) != nil {
            print("\(build.id) is already added.")
            return build.id
        }
        var addFlags = flags.merging(["name": [build.id]]) { $1 }
        var switches: Set<String> = ["yes"]
        if build.class == "lossy" { switches.insert("lossy") }
        let source: String
        if let found {
            print("\(build.label): using the copy in \(found.path).")
            source = found.path
            if build.base != nil, let base { addFlags["base"] = [base] }
        } else if let files = build.files {
            print("\(build.label): downloading.")
            let target = folder.appendingPathComponent(build.repo.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
            let downloaded = try await Models.download(repo: build.repo, settings: settings, into: target, files: files)
            let names = files.keys.map { String($0.split(separator: "/").last!) }.sorted()
            source = downloaded.appendingPathComponent(names.first { $0.contains("-00001-of-") } ?? names[0]).path
            if let base { addFlags["base"] = [base] }
        } else {
            print("\(build.label): downloading.")
            source = build.repo
            addFlags["to"] = [folder.path]
        }
        try await Commands.model(["add", source], flags: addFlags, switches: switches)
        try mark(build.id, build: build.id, settings: settings)
        return build.id
    }

    /// Adds a build that is not listed: a file or folder here, a safetensors repo (`model add` downloads it) or one GGUF
    /// set of a repo (its files downloaded as a listed build's are, with the Hub's checksums). Marked not vetted.
    static func addCustom(_ source: String, into folder: URL, flags: [String: [String]], switches: Set<String>) async throws -> String {
        let settings = try Settings.load(flags: flags)
        let before = Set(((try? ModelRegistry.entries(settings)) ?? []).compactMap { $0["name"] as? String })
        var spec = source
        var addFlags = flags
        if !isLocal(source) {
            let parts = source.split(separator: "/").map(String.init)
            let repo = parts[0] + "/" + parts[1]
            let report = try customReports(source).first
            if report?.format == "gguf", let report {
                // The set's files: its folder's GGUFs of its name.
                let set = String(report.source.dropFirst(repo.count + 1))
                let folderPart = set.contains("/") ? String(set[..<set.lastIndex(of: "/")!]) : ""
                let prefix = String(set.split(separator: "/").last ?? "")
                var files: [String: String?] = [:]
                for file in try HubRepo(repo).files() {
                    let name = String(file.path.split(separator: "/").last ?? "")
                    let inFolder = file.path.contains("/") ? String(file.path[..<file.path.lastIndex(of: "/")!]) : ""
                    if inFolder == folderPart, name.lowercased().hasSuffix(".gguf"), GGUFSource.modelPrefix(name) == prefix {
                        files[file.path] = .some(nil)
                    }
                }
                let target = folder.appendingPathComponent(repo.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
                let downloaded = try await Models.download(repo: repo, settings: settings, into: target, files: files)
                let names = files.keys.map { String($0.split(separator: "/").last!) }.sorted()
                spec = downloaded.appendingPathComponent(names.first { $0.contains("-00001-of-") } ?? names[0]).path
            } else {
                spec = repo
                addFlags["to"] = [folder.path]
            }
        }
        try await Commands.model(["add", spec], flags: addFlags, switches: switches.union(["yes"]))
        let added = ((try? ModelRegistry.entries(settings)) ?? []).compactMap { $0["name"] as? String }.filter { !before.contains($0) }
        guard let name = added.last else { throw CLIError("\(source) was not added") }
        try mark(name, build: "custom", settings: settings)
        return name
    }

    /// Notes in the model's entry the build the wizard added it as (`custom`: not vetted), so later runs say so.
    static func mark(_ name: String, build: String, settings: Settings) throws {
        try ModelRegistry.update(settings) { entries in
            for i in entries.indices where entries[i]["name"] as? String == name { entries[i]["build"] = build }
        }
    }

    /// The settings the answers set, and the default model.
    static func finish(_ context: Context, answers: [String: String], flags: [String: [String]], installed: [(key: String, name: String)])
        async throws
    {
        func set(_ key: String, _ value: String) throws { try Commands.config(["set", key, value], flags: flags) }
        let settings = context.settings
        // Qwen serves when it was added now; another model only when nothing served before.
        if let first = installed.first(where: { $0.key == "qwen" }) ?? (context.setUp ? nil : installed.first) {
            try await Commands.model(["default", first.name], flags: flags, switches: [])
        }
        let drive = { (id: String?) in context.host.drives.first { $0.id == id } }
        switch answers["hot_copy"] ?? "keep" {
        case "keep": break
        case "auto": if settings.hotCopyDir != nil { try set("hot_copy_dir", "auto") }
        case "off": try set("hot_copy", "off")
        case "full": break  // the copy itself is built by `prepare`
        case let id:
            if let place = drive(id) {
                try set("hot_copy_dir", place.path + "/Origami/hot-copy")
            } else if Settings.parseBytes(id) != nil {
                try set("hot_copy", id)
            }
        }
        if let place = drive(answers["prompts"]), place.id != "internal" {
            if place.ownership {
                try set("context_dir", place.path + "/Origami/prompt-cache")
            } else {
                print("Saved prompts stay in \(settings.promptCacheRoot.path): \(place.name) cannot keep them private (exFAT or FAT).")
            }
        }
        switch answers["request_log"] ?? "keep" {
        case "on": try set("request_log", settings.dataDir.appendingPathComponent("requests").path)
        case "off": if settings.requestLog != nil { try set("request_log", "off") }
        default: break
        }
        let fresh = try Settings.load(flags: flags)
        switch answers["context"] ?? "keep" {
        case "keep": break
        case "auto":
            // Qwen: the largest tier the memory plan keeps in memory here, 32K to 128K (8K below that).
            guard !context.host.test, FamilySetup.gguf(fresh) == nil, let url = Models.locate(fresh.model, settings: fresh),
                let model = try? ModelSource(directory: url)
            else { break }
            let plan = OrigamiPlan.contextPlan(
                model: model, host: try OrigamiHost.current(), context: 131_072, memoryLimit: fresh.memoryLimit,
                expertMemory: fresh.expertMemory, promptCache: fresh.promptCacheRoot)
            let size = [131_072, 65_536, 32_768].first { $0 <= plan.inMemory } ?? 8192
            try set("context", "\(size / 1024)k")
        case let size: try set("context", size)
        }
        switch answers["memory"] ?? "keep" {
        case "keep": break
        case "auto": if fresh.memoryLimit != nil { try set("memory_limit", "auto") }
        case let size: try set("memory_limit", size)
        }
        if let level = answers["quality"], level != "keep", level != fresh.display("quality") { try set("quality", level) }
        if let check = answers["updates"], check != "keep", (check == "yes") != fresh.updateCheck || fresh.sources["update_check"] == nil {
            try set("update_check", check == "yes" ? "true" : "false")
        }
    }

    static func service(_ context: Context, answers: [String: String], flags: [String: [String]]) throws {
        guard answers["service"] == "yes" else { return }
        guard !context.host.test else { return print("Start at login: not installed on a test Mac.") }
        if let drive = externalPlaces(context, answers).first {
            print("macOS will now ask once to let origami read \(drive.name) (Removable Volumes): click Allow.")
        }
        try Commands.service(["install"], flags: flags.filter { settingOptions.contains($0.key) }, yes: false)
    }

    /// One short question to the server on the settings' port, waiting while it loads; how to start one if none answers.
    static func test(_ context: Context, answers: [String: String], flags: [String: [String]]) async throws {
        guard answers["test"] == "yes" else { return }
        let settings = try Settings.load(flags: flags)
        let base = "http://127.0.0.1:\(settings.port)"
        func reachable() async -> Bool {
            var request = URLRequest(url: URL(string: base + "/health")!, timeoutInterval: 2)
            request.httpMethod = "GET"
            return (try? await URLSession.shared.data(for: request)) != nil
        }
        var up = await reachable()
        // A service just installed takes a few seconds to open its port.
        for _ in 0..<(answers["service"] == "yes" && !context.host.test ? 30 : 0) where !up {
            try await Task.sleep(for: .seconds(1))
            up = await reachable()
        }
        guard up else {
            print(
                "Test: no server answers on port \(settings.port). Start one with `origami serve`, then run `origami setup --answer test=yes` "
                    + "or open http://127.0.0.1:\(settings.port)/dashboard.")
            return
        }
        print("Test: asking the server a short question (the first reply waits for the model to load)…")
        var request = URLRequest(url: URL(string: base + "/v1/chat/completions")!, timeoutInterval: 900)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let key = settings.apiKey { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "origami", "messages": [["role": "user", "content": "Say hello in five words."]], "max_tokens": 32,
            "reasoning_effort": "none",
        ])
        let started = Date()
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            let text = ((object?["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])?["content"] as? String
            guard (response as? HTTPURLResponse)?.statusCode == 200, let text else {
                throw CLIError(
                    "the server answered HTTP \((response as? HTTPURLResponse)?.statusCode ?? 0): \(String(decoding: data.prefix(300), as: UTF8.self))"
                )
            }
            print(
                String(format: "Test: it answered in %.0f s: ", Date().timeIntervalSince(started))
                    + text.trimmingCharacters(in: .whitespacesAndNewlines))
            print("Ready. Point any OpenAI client at \(base)/v1; the dashboard is at \(base)/dashboard.")
        } catch {
            throw CLIError("The test request failed: \(error). `origami doctor` checks everything and says what to fix.")
        }
    }
}
