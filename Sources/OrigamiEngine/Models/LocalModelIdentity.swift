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
    /// Where the change time and device number each file had when first seen are kept (`<data_dir>/file-stamps.json`,
    /// set by the settings).
    /// A hard link made or removed (`ln`), a permission or attribute change moves a file's change time and nothing else:
    /// with this set, the change time first seen stays in the identity while path, file object, size, modification and
    /// birth times are unchanged, so counts, saved prompts and copies keyed by it survive. So does the device number first
    /// seen: macOS numbers drives as they attach, so a replug or a restart may change it. A file first seen hashes its
    /// change time and device as they are, as builds before this one did. Nil (checks, tools): the change time as it is now.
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
        var modified: [Int64] = []
        // A slice of the idle refresh moves the modification time until it is put back (`IdleRefresh.modified`). Looked at
        // again when the time moved between the stat and that lookup: the slice ended there.
        for _ in 0..<3 {
            guard stat(url.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
                return fields(["unavailable-v1", unavailableEpoch, url.path])
            }
            let now = ModelRefresh.Stamp(info)
            modified = IdleRefresh.modified(url.path, now)
            if modified != now.modified || ModelRefresh.Stamp(url.path)?.modified == now.modified { break }
        }
        let device = String(info.st_dev)
        let held = [
            String(info.st_ino), String(info.st_size), String(modified[0]), String(modified[1]),
            String(info.st_birthtimespec.tv_sec), String(info.st_birthtimespec.tv_nsec),
        ]
        let now = [String(info.st_ctimespec.tv_sec), String(info.st_ctimespec.tv_nsec)]
        let first = stamps.map { firstSeen(url.path, held: held, device: device, changed: now, in: $0) } ?? (device: device, changed: now)
        return fields(["local-file-incarnation-v1", url.path, first.device] + held[0..<4] + first.changed + held[4...])
    }

    /// The device number and change time `path` had when first seen with the same `held` fields, recorded now if it has
    /// none (under an flock, so servers and commands that look at once keep one record): `device`, `held`, `changed`. A
    /// record that cannot be read or written: the ones given.
    private static func firstSeen(_ path: String, held: [String], device: String, changed: [String], in file: URL) -> (
        device: String, changed: [String]
    ) {
        func read() -> [String: [String]] {
            (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([String: [String]].self, from: $0) } ?? [:]
        }
        func first(_ record: [String]?) -> (device: String, changed: [String])? {
            guard let record, record.count == held.count + 3, Array(record[1...held.count]) == held else { return nil }
            return (record[0], Array(record.suffix(2)))
        }
        if let known = first(read()[path]) { return known }
        let lock = Darwin.open(file.path + ".lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard lock >= 0 else { return (device, changed) }
        defer { Darwin.close(lock) }
        flock(lock, LOCK_EX)
        var all = read()
        if let known = first(all[path]) { return known }
        all[path] = [device] + held + changed
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        try? encoder.encode(all).write(to: file, options: .atomic)
        return (device, changed)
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
