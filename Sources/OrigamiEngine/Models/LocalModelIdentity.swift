import CryptoKit
import Darwin
import Foundation

/// A local file incarnation, not a portable content digest. Names and sizes alone alias different checkpoints.
/// Resolve symlinks and bind the path, file object and change times: replacing a file or rewriting it changes this
/// identity. Copies/moves intentionally lose cache reuse. This does not verify a publisher's checksum or defend against a
/// filesystem that forges/reuses all metadata; verified content receipts are separate.
package enum LocalModelIdentity {
    // An unreadable/non-regular source must never acquire an identity reusable after a process restart.
    private static let unavailableEpoch = UUID().uuidString
    /// Where the change time each file had when first seen is kept (`<data_dir>/file-stamps.json`, set by the settings).
    /// A hard link made or removed (`ln`), a permission or attribute change moves a file's change time and nothing else:
    /// with this set, the change time first seen stays in the identity while path, file object, size, modification and
    /// birth times are unchanged, so counts, saved prompts and copies keyed by it survive. A file first seen hashes its
    /// change time as it is, as builds before this one did. Nil (checks, tools): the change time as it is now.
    package static var stamps: URL? {
        get { stampsLock.withLock { storedStamps } }
        set { stampsLock.withLock { storedStamps = newValue } }
    }
    // Every settings read sets it, from several threads of a server at once: unguarded, a URL was freed twice (a crash).
    nonisolated(unsafe) private static var storedStamps: URL?
    private static let stampsLock = NSLock()

    package static func file(_ input: URL) -> Data {
        let url = input.standardizedFileURL.resolvingSymlinksInPath()
        var info = stat()
        guard stat(url.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            return fields(["unavailable-v1", unavailableEpoch, url.path])
        }
        let held = [
            String(info.st_dev), String(info.st_ino), String(info.st_size), String(info.st_mtimespec.tv_sec),
            String(info.st_mtimespec.tv_nsec), String(info.st_birthtimespec.tv_sec), String(info.st_birthtimespec.tv_nsec),
        ]
        let changed =
            stamps.map { firstChange(url.path, held: held, now: info.st_ctimespec, in: $0) }
            ?? [String(info.st_ctimespec.tv_sec), String(info.st_ctimespec.tv_nsec)]
        return fields(["local-file-incarnation-v1", url.path] + held[0..<5] + changed + held[5...])
    }

    /// The change time `path` had when first seen with the same `held` fields, recorded now if it has none (under an
    /// flock, so servers and commands that look at once keep one record). A record that cannot be read or written: now.
    private static func firstChange(_ path: String, held: [String], now: timespec, in file: URL) -> [String] {
        let current = [String(now.tv_sec), String(now.tv_nsec)]
        func read() -> [String: [String]] {
            (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([String: [String]].self, from: $0) } ?? [:]
        }
        if let known = read()[path], known.count == held.count + 2, Array(known.prefix(held.count)) == held {
            return Array(known.suffix(2))
        }
        let lock = Darwin.open(file.path + ".lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard lock >= 0 else { return current }
        defer { Darwin.close(lock) }
        flock(lock, LOCK_EX)
        var all = read()
        if let known = all[path], known.count == held.count + 2, Array(known.prefix(held.count)) == held {
            return Array(known.suffix(2))
        }
        all[path] = held + current
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        try? encoder.encode(all).write(to: file, options: .atomic)
        return current
    }

    /// Length-prefix fields so arbitrary paths cannot make two sequences have the same serialized form.
    private static func fields(_ values: [String]) -> Data {
        Data(values.map { "\($0.utf8.count):\($0)" }.joined().utf8)
    }

    /// Small support/provenance files also distinguish local checkpoints. A declared digest is only a separator;
    /// it is never treated as evidence that the current weight bytes were verified against it.
    package static func updateSupport(_ hash: inout SHA256, directory: URL) {
        for name in [
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
            "download-provenance.json", ".origami-download.json", "origami-model.json",
        ] {
            let url = directory.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) {
                hash.update(data: fields([name]))
                hash.update(data: file(url))
            }
        }
    }

    /// The representation actually executed: the GGUF's own experts (the suffix keeps earlier identities).
    package static func familyRepresentation(source: String) -> String { source + "|expert-source" }
}
