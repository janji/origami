import Foundation

/// The update check (ROADMAP 0.16): the newest release of Origami's public repository, read from GitHub's releases API
/// when a server starts and then at most once a day (`update_check`), and by `origami update`. The answer is kept in
/// the data folder; `status`, `doctor` and the dashboard only read that. A failed, slow, refused or malformed answer
/// changes nothing. Nothing installs by itself.
enum UpdateCheck {
    static let repository = "janji/origami"
    static let releasesPage = "https://github.com/\(repository)/releases"
    static let day: TimeInterval = 86_400

    /// GitHub's latest release (it lists no drafts or pre-releases), or the checks' stub feed: `ORIGAMI_TEST_UPDATE_FEED`,
    /// taken only on 127.0.0.1.
    static func feed(_ environment: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        if let test = environment["ORIGAMI_TEST_UPDATE_FEED"], test.hasPrefix("http://127.0.0.1:"), let url = URL(string: test) {
            return url
        }
        return URL(string: "https://api.github.com/repos/\(repository)/releases/latest")!
    }

    /// A release as it is shown: its version, the first lines of its notes and its "**Replies:**" paragraph, plain text.
    struct Release: Equatable {
        var version, summary, replies: String
        var page: String { "\(releasesPage)/tag/v\(version)" }
    }

    static func file(_ settings: Settings) -> URL { settings.dataDir.appendingPathComponent("update-check.json") }

    /// "3.2.10" or "v3.1.8.3" as its numbers; nil for anything else (a pre-release tag such as v3.3.0-beta.1 too).
    static func numbers(_ text: String) -> [Int]? {
        let bare = text.hasPrefix("v") ? String(text.dropFirst()) : text
        guard bare.range(of: "^[0-9]{1,6}(\\.[0-9]{1,6}){1,3}$", options: .regularExpression) != nil else { return nil }
        return bare.split(separator: ".").map { Int($0)! }
    }
    /// Whether `candidate` is a later version than `installed`: 3.2.2 < 3.2.10 < 3.3.0, 3.1.8 = 3.1.8.0 < 3.1.8.3.
    static func newer(_ candidate: String, than installed: String) -> Bool {
        guard var a = numbers(candidate), var b = numbers(installed) else { return false }
        a += Array(repeating: 0, count: max(0, b.count - a.count))
        b += Array(repeating: 0, count: max(0, a.count - b.count))
        return b.lexicographicallyPrecedes(a)
    }

    /// Feed text as one plain line: no markup characters, no control characters, at most `limit` characters.
    static func plain(_ text: String, limit: Int) -> String {
        let flat = String(
            text.unicodeScalars.filter { !"*`<>".unicodeScalars.contains($0) }.map {
                CharacterSet.controlCharacters.contains($0) || CharacterSet.newlines.contains($0) ? " " : Character($0)
            })
        let words = flat.split(separator: " ").joined(separator: " ")
        return words.count <= limit ? words : String(words.prefix(limit - 1)).trimmingCharacters(in: .whitespaces) + "…"
    }

    /// The release a feed answer names, or nil: not JSON, a draft or pre-release, or a tag that is not a version.
    static func release(_ data: Data) -> Release? {
        guard data.count <= 1_000_000, let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
            object["draft"] as? Bool != true, object["prerelease"] as? Bool != true,
            let tag = object["tag_name"] as? String, numbers(tag) != nil
        else { return nil }
        let version = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
        // The notes are the CHANGELOG entry: a "**Replies:**" paragraph (whether saved prompts are read again), then bullets.
        let paragraphs = (object["body"] as? String ?? "").replacingOccurrences(of: "\r", with: "")
            .components(separatedBy: "\n\n").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter {
                !$0.isEmpty && !$0.hasPrefix("#")
            }
        let replies = paragraphs.first { $0.hasPrefix("**Replies:**") || $0.localizedCaseInsensitiveContains("saved prompts") }
        // The first bullets' bold leads ("**Qwen replies are a few percent faster**"), else the first paragraph.
        let bullets = paragraphs.filter { $0 != replies }.flatMap { $0.components(separatedBy: "\n- ") }
            .map { $0.hasPrefix("- ") ? String($0.dropFirst(2)) : $0 }
        let leads = bullets.prefix(3).map { item -> String in
            guard item.hasPrefix("**"), let end = item.dropFirst(2).range(of: "**") else { return item }
            let lead = item[item.index(item.startIndex, offsetBy: 2)..<end.lowerBound]
            return ".!?:".contains(lead.last ?? ".") ? String(lead) : lead + "."
        }
        return Release(
            version: version, summary: plain(leads.joined(separator: " "), limit: 400), replies: plain(replies ?? "", limit: 600))
    }

    /// The release kept from the last answer that named one, and when GitHub was last asked.
    static func cached(_ settings: Settings) -> (release: Release?, checked: Date?) {
        guard let data = try? Data(contentsOf: file(settings)),
            let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return (nil, nil) }
        let checked = (object["checked_at"] as? Double).map(Date.init(timeIntervalSince1970:))
        guard let version = object["version"] as? String, numbers(version) != nil else { return (nil, checked) }
        let release = Release(
            version: version, summary: plain(object["summary"] as? String ?? "", limit: 400),
            replies: plain(object["replies"] as? String ?? "", limit: 600))
        return (release, checked)
    }

    /// Whether a day has passed since GitHub was last asked (or the clock went back).
    static func due(_ settings: Settings, now: Date = Date()) -> Bool {
        guard let checked = cached(settings).checked else { return true }
        return now.timeIntervalSince(checked) >= day || checked.timeIntervalSince(now) > 60
    }

    /// Asks the feed once and keeps the answer; any failure keeps the last release and only records the try, so the
    /// next one waits a day. True when the feed named a release.
    @discardableResult static func check(_ settings: Settings) async -> Bool {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 10
        configuration.timeoutIntervalForResource = 15
        configuration.httpCookieAcceptPolicy = .never
        configuration.urlCache = nil
        let session = URLSession(configuration: configuration)
        defer { session.finishTasksAndInvalidate() }
        var request = URLRequest(url: feed())
        // Nothing about this Mac: the User-Agent names Origami's version only, and the language is fixed.
        request.setValue("origami/\(version)", forHTTPHeaderField: "User-Agent")
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue("en", forHTTPHeaderField: "Accept-Language")
        let answer = try? await session.data(for: request)
        let release = answer.flatMap { ($0.1 as? HTTPURLResponse)?.statusCode == 200 ? Self.release($0.0) : nil }
        var object =
            ((try? Data(contentsOf: file(settings))).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any]) ?? [:]
        object["checked_at"] = Date().timeIntervalSince1970
        if let release { object.merge(["version": release.version, "summary": release.summary, "replies": release.replies]) { $1 } }
        if let data = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]) {
            try? FileManager.default.createDirectory(at: settings.dataDir, withIntermediateDirectories: true)
            try? data.write(to: file(settings), options: .atomic)
        }
        return release != nil
    }

    /// The server's check: at start and then hourly asks whether a day has passed, with the settings read afresh.
    static func keepChecking(flags: [String: [String]]) async {
        while !Task.isCancelled {
            if let settings = try? Settings.load(flags: flags), settings.updateCheck, due(settings) { await check(settings) }
            try? await Task.sleep(for: .seconds(3600))
        }
    }

    /// The newer release the last check found, or nil (none, the check off, or this build as new).
    static func available(_ settings: Settings) -> Release? {
        guard settings.updateCheck, let release = cached(settings).release, newer(release.version, than: version) else { return nil }
        return release
    }
    /// The one line `status`, `doctor` and the dashboard give.
    static func line(_ release: Release) -> String {
        "\(release.version) is available (this is \(version)): `origami update` shows how to update"
    }

    /// The commands that update to `version`: README's path for a build from source, in the checkout this binary was
    /// built in when it sits in one's `.build`.
    /// shortcut: a source checkout only; replace with an installer once releases ship a binary (ROADMAP 0.16).
    static func commands(_ version: String, executable: URL? = Bundle.main.executableURL) -> [String] {
        let path = executable?.resolvingSymlinksInPath().path ?? ""
        // Installed by Homebrew (Formula/origami.rb): it builds the release from source.
        if path.contains("/Cellar/origami/") { return ["brew update", "brew upgrade origami"] }
        let root = path.range(of: "/.build/").map { String(path[..<$0.lowerBound]) }
        let checkout = root.flatMap { root in
            ["/.git", "/Package.swift"].allSatisfy { FileManager.default.fileExists(atPath: root + $0) } ? root : nil
        }
        let folder =
            checkout.map {
                $0.range(of: "^[A-Za-z0-9/._-]+$", options: .regularExpression) != nil
                    ? $0 : "'" + $0.replacingOccurrences(of: "'", with: "'\\''") + "'"
            }
        return [
            folder.map { "cd \($0)" } ?? "cd /path/to/origami   # the folder you cloned and built Origami in",
            "git fetch --tags origin", "git checkout v\(version)", "swift build -c release",
        ]
    }
    static let restart =
        "Then restart Origami: Ctrl-C where `origami serve` runs and start it again, or, run as a service, "
        + "`launchctl kickstart -k gui/$(id -u)/com.origami.serve` (your label if you chose another)."
    static let limit = "Origami does not install updates itself yet: these are the README's steps for a build from source."

    /// What the dashboard shows, or nil.
    static func notice(_ settings: Settings) -> [String: Any]? {
        available(settings).map {
            [
                "version": $0.version, "installed": version, "summary": $0.summary, "replies": $0.replies, "url": $0.page,
                "line": line($0), "commands": commands($0.version), "restart": restart,
            ]
        }
    }

    /// `origami update [--check]`.
    static func run(flags: [String: [String]], check force: Bool) async throws {
        let settings = try Settings.load(flags: flags)
        var failed = false
        if force || (settings.updateCheck && due(settings)) { failed = !(await check(settings)) }
        let (release, checked) = cached(settings)
        print("Installed: Origami \(version)" + (Bundle.main.executableURL.map { " (\($0.resolvingSymlinksInPath().path))" } ?? ""))
        if failed { print("Could not read the newest release from GitHub (offline, refused or rate-limited); try again later.") }
        guard let release, newer(release.version, than: version) else {
            if !settings.updateCheck && !force {
                print("The update check is off (update_check false); `origami update --check` asks GitHub once.")
            } else if let checked, release != nil || !failed {
                print("Origami \(version) is the newest release (GitHub asked \(checked.formatted(date: .abbreviated, time: .shortened))).")
            } else if !failed {
                print("Not known yet: `origami update --check` asks GitHub now.")
            }
            return
        }
        print("Available: \(release.version) (\(release.page))")
        if !release.summary.isEmpty { print("  " + release.summary) }
        if !release.replies.isEmpty { print("  " + release.replies) }
        let steps = commands(release.version)
        print("\nTo update:\n" + steps.map { "  " + $0 }.joined(separator: "\n"))
        print(restart + (steps.first == "brew update" ? "" : "\n" + limit))
    }
}
