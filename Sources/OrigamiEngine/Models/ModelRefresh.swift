import CryptoKit
import Darwin
import Foundation

/// `origami refresh` (ROADMAP R15): rewrites every weight file of a model in place, so a drive that reads heavily used
/// blocks slowly stores the same bytes on fresh blocks, then moves what was keyed by the model's old local identity
/// (`LocalModelIdentity`: the rewrite changes each file's change time) to the new one. With `LocalModelIdentity.stamps`
/// (every command and server) the identity normally stays, and nothing is moved: `rebind` runs only for a changed one.
///
/// Safe to interrupt: every write repeats the bytes just read from that position, so the file holds the same bytes at
/// every moment. Each piece read is compared with the file's `Reference` before it is written: a drive that returns wrong
/// bytes without an error must not have them stored for good. Each file is read and written back (SHA-256 of what was
/// read), flushed with `F_FULLFSYNC`, read again (SHA-256 again) and its modification time restored; the two digests must
/// match. The weight files are locked meanwhile (`FileLocks`), so no server's idle refresh (`IdleRefresh`) works on them. The journal
/// (`<data_dir>/refresh.json`) records the model, its old identity, each file's original stat and, once done, its
/// digest and stat after; a rerun skips the files done and resumes. Only when every file is proven unchanged does the
/// journal take the new identity, and only then does `rebind` run, in the same run or a later one that finds every
/// file as this refresh left it. A file found otherwise (replaced, edited, missing) ends the refresh with nothing
/// re-bound: its copies stay orphaned, as for any changed model.
package enum ModelRefresh {
    /// Where artefacts keyed by a model's identity live: the data folder, the prompt cache's root (`context_dir`), and
    /// every folder that holds per-model folders (the stores, the home store, `hot_copy_dir`).
    package struct Places: Sendable {
        package var data: URL, prompts: URL, folders: [URL]
        package init(data: URL, prompts: URL, folders: [URL]) {
            self.data = data
            self.prompts = prompts
            self.folders = folders
        }
    }

    /// A file's stat, as far as the local identity binds it.
    struct Stamp: Codable, Equatable {
        let device: Int64, inode: UInt64, size: Int64
        let modified: [Int64], changed: [Int64], born: [Int64]
        init?(_ path: String) {
            var info = stat()
            guard stat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { return nil }
            self.init(info)
        }
        init?(descriptor: Int32) {
            var info = stat()
            guard fstat(descriptor, &info) == 0 else { return nil }
            self.init(info)
        }
        init(_ info: stat) {
            device = Int64(info.st_dev)
            inode = UInt64(info.st_ino)
            size = Int64(info.st_size)
            modified = [Int64(info.st_mtimespec.tv_sec), Int64(info.st_mtimespec.tv_nsec)]
            changed = [Int64(info.st_ctimespec.tv_sec), Int64(info.st_ctimespec.tv_nsec)]
            born = [Int64(info.st_birthtimespec.tv_sec), Int64(info.st_birthtimespec.tv_nsec)]
        }
        /// The same file object: what a rewrite of its own bytes keeps (it changes the modification and change times). No
        /// comparison here takes the device number, which macOS gives anew when a drive is connected again or the Mac restarts
        /// (`LocalModelIdentity` keeps the one first seen); inode, size and birth time still tell another file.
        func sameFile(_ other: Stamp) -> Bool { inode == other.inode && size == other.size && born == other.born }
        /// The same file object, not written to since. Without the change time: a link or a permission changes it.
        func unwritten(_ other: Stamp) -> Bool { sameFile(other) && modified == other.modified }
        /// Nothing at all changed since, the change time included.
        static func == (a: Stamp, b: Stamp) -> Bool { a.unwritten(b) && a.changed == b.changed }
    }
    struct Entry: Codable {
        let path: String
        let original: Stamp
        var started = false
        /// Read back differently from what was read (`rewrite`): its bytes are no longer known to be the model's.
        var mismatch: Bool?
        var sha256: String?
        var after: Stamp?
    }
    struct Journal: Codable {
        var version = 1
        let model: String
        let family: Bool
        let old: String
        var new: String?
        var files: [Entry]
        /// Each related model's identity before and after (`Related`), by name.
        var related: [String: String]?
        var relatedNew: [String: String]?
    }
    package static func journalURL(data: URL) -> URL { data.appendingPathComponent("refresh.json") }
    /// The model an unfinished refresh is for (its path), when there is one: its files' identity is in flux, so nothing
    /// may build or re-key copies of it until a rerun finishes.
    package static func unfinished(data: URL) -> String? {
        (try? Data(contentsOf: journalURL(data: data))).flatMap { try? JSONDecoder().decode(Journal.self, from: $0) }?.model
    }

    /// Fault injection and interruption points for the checks.
    package struct Hooks {
        /// Called on each chunk before it is written back (a check may change the bytes).
        package var write: ((String, Int64, UnsafeMutableRawBufferPointer) -> Void)?
        package var afterFile: ((Int) throws -> Void)?
        package var beforeRebind: (() throws -> Void)?
        package init() {}
    }

    /// Another model whose identity binds some of the files rewritten (a low-bit variant of the model, or the base of
    /// the variant refreshed, and its other variants): what was keyed by it is moved to its new identity the same way.
    package struct Related {
        package let name: String
        package let identity: () throws -> String
        package let epochs: (String) -> [String]
        package init(name: String, identity: @escaping () throws -> String, epochs: @escaping (String) -> [String] = { _ in [] }) {
            self.name = name
            self.identity = identity
            self.epochs = epochs
        }
    }

    package struct Outcome {
        package let old: String, new: String
        /// The files rewritten in this run (a rerun skips the ones done before).
        package let rewritten: [String]
        /// What `rebind` moved, dropped or could not reach, one line each.
        package let rebound: [String]
    }

    /// Runs, or resumes, a refresh of the model at `model` (a Qwen folder, `family` false, or a GGUF) whose weight
    /// files are `files`; `identity` computes its fingerprint (Qwen) or key (GGUF) from the files as they are now.
    /// `epochs` gives a GGUF key's saved-prompt epochs (see `rebind`). `related`: the other models these files' identity
    /// binds, re-bound too. `known`: SHA-256s of published files (`Reference`). `progress` gets the bytes swept and to sweep.
    package static func run(
        model: URL, family: Bool, files: [URL], identity: () throws -> String, places: Places, epochs: (String) -> [String] = { _ in [] },
        related: [Related] = [], known: Set<String> = [], progress: (Int64, Int64) -> Void = { _, _ in }, hooks: Hooks = Hooks()
    ) throws -> Outcome {
        /// Each related model's identity now; one that cannot be computed is left out (nothing of it is moved).
        func relatedIdentities() -> [String: String] {
            Dictionary(related.compactMap { item in (try? item.identity()).map { (item.name, $0) } }) { first, _ in first }
        }
        let locks = try holdPromptLocks(places.prompts)
        defer { for fd in locks { Darwin.close(fd) } }
        let weights = try FileLocks(files)
        defer { weights.release() }
        let url = journalURL(data: places.data)
        var journal: Journal
        var fresh = false
        if let data = try? Data(contentsOf: url) {
            guard let found = try? JSONDecoder().decode(Journal.self, from: data) else {
                throw EngineError(
                    "\(url.path) cannot be read; delete it to start over (copies of the files already refreshed stay orphaned)")
            }
            guard found.model == model.path else {
                throw EngineError(
                    "A refresh of \(found.model) is unfinished; run `origami refresh --model \(found.model)` first (or delete \(url.path) to give it up)"
                )
            }
            // A low-bit variant shares its base's path but not its files (or identity): resumed only for the same files.
            guard Set(found.files.map(\.path)) == Set(files.map { $0.standardizedFileURL.resolvingSymlinksInPath().path }) else {
                throw EngineError(
                    "A refresh of other files of \(found.model) is unfinished (\(found.files.map { URL(fileURLWithPath: $0.path).lastPathComponent }.joined(separator: ", "))); run `origami refresh` again for the same model first (or delete \(url.path) to give it up)"
                )
            }
            journal = found
        } else {
            let old = try identity()
            var entries: [Entry] = []
            for file in files {
                let path = file.standardizedFileURL.resolvingSymlinksInPath().path
                guard let stamp = Stamp(path) else { throw EngineError("\(path) is not a readable file") }
                // Opened for writing before any journal exists: a read-only drive, a 0444 file or a privacy refusal (which
                // `access` does not see) stops here with nothing changed, instead of leaving the model locked out.
                let fd = Darwin.open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC)
                guard fd >= 0 else {
                    throw EngineError(
                        "Cannot open \(path) for writing (\(String(cString: strerror(errno)))); nothing was changed. Make the files writable (or allow Origami in System Settings > Privacy & Security), then run `origami refresh` again"
                    )
                }
                Darwin.close(fd)
                if !entries.contains(where: { $0.path == path }) { entries.append(Entry(path: path, original: stamp)) }
            }
            journal = Journal(model: model.path, family: family, old: old, files: entries, related: relatedIdentities())
            fresh = true
        }
        // Every file's reference before the journal and the first write: a file that is not what its publisher lists stops
        // here with nothing changed and the model still served. The first refresh of a file reads it once more for this.
        let left = journal.new == nil ? journal.files.filter { $0.after == nil && $0.mismatch != true } : []
        var references: [String: Reference] = [:]
        for entry in left { references[entry.path] = Reference.load(entry.path, stamp: entry.original, data: places.data) }
        let unread = left.filter { references[$0.path] == nil && Stamp($0.path)?.sameFile($0.original) == true }
        let total = 2 * left.reduce(Int64(0)) { $0 + $1.original.size } + unread.reduce(Int64(0)) { $0 + $1.original.size }
        var swept: Int64 = 0
        for entry in unread {
            let reader = try ReferenceReader(entry.path, width: 8)
            while try reader.next() { progress(swept + reader.offset, total) }
            references[entry.path] = try reader.finish(stamp: entry.original, data: places.data, known: known)
            swept += entry.original.size
        }
        if fresh {
            try FileManager.default.createDirectory(at: places.data, withIntermediateDirectories: true)
            try save(journal, to: url)
        }
        func abandon(_ why: String) throws -> Never {
            try? FileManager.default.removeItem(at: url)
            throw EngineError(
                "\(why); nothing was re-bound, so copies, usage counts and saved prompts made for the earlier files are not used. Run `origami refresh` again to refresh the files as they are now"
            )
        }
        var rewritten: [String] = []
        if journal.new == nil {
            for index in journal.files.indices {
                let entry = journal.files[index]
                guard let now = Stamp(entry.path) else { try abandon("\(entry.path) is gone") }
                if let after = entry.after {
                    guard now == after else { try abandon("\(entry.path) changed after it was refreshed") }
                    continue
                }
                // A file that read back differently is never carried over: rehashing it would take the changed bytes as the model's.
                guard entry.mismatch != true else {
                    throw EngineError(
                        "\(entry.path) read back differently when an earlier refresh wrote it, so its bytes may no longer be the model's; nothing was re-bound. Check the drive (Disk Utility's First Aid), download that file again, then delete \(url.path); copies, usage counts and saved prompts made for the earlier files are then not used"
                    )
                }
                guard entry.started ? now.sameFile(entry.original) : now == entry.original else {
                    try abandon("\(entry.path) was replaced or edited since the refresh began")
                }
                journal.files[index].started = true
                try save(journal, to: url)
                let base = swept
                let digest: String
                do {
                    digest = try rewrite(
                        entry.path, modified: entry.original.modified, reference: references[entry.path], hook: hooks.write
                    ) { done in progress(base + done, total) }
                } catch let error as EngineError where error.code == "refresh_read_back_mismatch" {
                    journal.files[index].mismatch = true
                    try save(journal, to: url)
                    throw error
                }
                swept += 2 * entry.original.size
                journal.files[index].sha256 = digest
                journal.files[index].after = Stamp(entry.path)
                try save(journal, to: url)
                rewritten.append(entry.path)
                try hooks.afterFile?(index)
            }
            for entry in journal.files where Stamp(entry.path) != entry.after {
                try abandon("\(entry.path) changed after it was refreshed")
            }
            journal.new = try identity()
            journal.relatedNew = relatedIdentities()
            try save(journal, to: url)
        } else {
            for entry in journal.files where Stamp(entry.path) != entry.after {
                try abandon("\(entry.path) changed after it was refreshed")
            }
            guard try identity() == journal.new else { try abandon("the model's files changed after they were refreshed") }
        }
        try hooks.beforeRebind?()
        let new = journal.new!
        var rebound =
            journal.old == new
            ? [] : try rebind(family: journal.family, old: journal.old, new: new, places: places, epochs: epochs, verified: true)
        for item in related {
            guard let old = journal.related?[item.name], let now = journal.relatedNew?[item.name], old != now else { continue }
            rebound += try rebind(family: journal.family, old: old, new: now, places: places, epochs: item.epochs, verified: true)
        }
        try FileManager.default.removeItem(at: url)
        return Outcome(old: journal.old, new: new, rewritten: rewritten, rebound: rebound)
    }

    private static func save(_ journal: Journal, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(journal).write(to: url, options: .atomic)
    }

    /// Rewrites the file at `path` in place, 8 chunks of 16 MiB at a time, uncached; returns the SHA-256 of its bytes
    /// once the written bytes read back the same, with its modification time put back to `modified`. `reference`: what each
    /// piece must hold to be written back; without one (a hot copy, which can be built again) what was read is written.
    static func rewrite(
        _ path: String, modified: [Int64], reference: Reference? = nil, hook: ((String, Int64, UnsafeMutableRawBufferPointer) -> Void)?,
        progress: (Int64) -> Void
    ) throws -> String {
        let chunk = 16 << 20
        let wide = 8
        let fd = Darwin.open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { throw EngineError("Cannot open \(path) for writing: \(String(cString: strerror(errno)))") }
        defer { Darwin.close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)
        var info = stat()
        guard fstat(fd, &info) == 0 else { throw EngineError("Cannot stat \(path)") }
        let size = Int64(info.st_size)
        let buffers = (0..<wide).map { _ in UnsafeMutableRawBufferPointer.allocate(byteCount: chunk, alignment: 16384) }
        defer { for buffer in buffers { buffer.deallocate() } }
        nonisolated(unsafe) let shared = buffers
        func sweep(write: Bool, done: Int64) throws -> String {
            var hash = SHA256()
            var base: Int64 = 0
            while base < size {
                let offsets = Array(stride(from: base, to: min(base + Int64(chunk * wide), size), by: chunk))
                let lengths = offsets.map { Int(min(Int64(chunk), size - $0)) }
                let failed = Atomic()
                let differs = Atomic()
                DispatchQueue.concurrentPerform(iterations: offsets.count) { i in
                    if !Self.full({ pread($0, $1, $2, $3) }, fd, shared[i], lengths[i], offsets[i]) { return failed.set() }
                    guard write, let reference else { return }
                    for start in stride(from: 0, to: lengths[i], by: Reference.sliceBytes) {
                        let piece = shared[i][start..<min(start + Reference.sliceBytes, lengths[i])]
                        if !reference.holds(UnsafeRawBufferPointer(rebasing: piece), at: offsets[i] + Int64(start)) { differs.set() }
                    }
                }
                guard !failed.value else { throw EngineError("Reading \(path) failed: \(String(cString: strerror(errno)))") }
                if differs.value, let reference { throw reference.mismatch }
                for i in offsets.indices { hash.update(bufferPointer: UnsafeRawBufferPointer(rebasing: shared[i][..<lengths[i]])) }
                if write {
                    if let hook {
                        for i in offsets.indices {
                            hook(path, offsets[i], UnsafeMutableRawBufferPointer(rebasing: shared[i][..<lengths[i]]))
                        }
                    }
                    DispatchQueue.concurrentPerform(iterations: offsets.count) { i in
                        if !Self.full({ pwrite($0, UnsafeRawPointer($1), $2, $3) }, fd, shared[i], lengths[i], offsets[i]) { failed.set() }
                    }
                    guard !failed.value else { throw EngineError("Writing \(path) failed: \(String(cString: strerror(errno)))") }
                }
                base += Int64(lengths.reduce(0, +))
                progress(done + base)
            }
            return hex(hash.finalize())
        }
        let before: String
        do { before = try sweep(write: true, done: 0) } catch {
            _ = restore(fd, modified)  // the pieces written before hold what they held
            throw error
        }
        guard flush(fd) else { throw EngineError("Flushing \(path) failed") }
        let after = try sweep(write: false, done: size)
        // The read-back is judged first: a modification time that cannot be put back must not hide a mismatch from the journal.
        let restored = restore(fd, modified)
        guard before == after else {
            throw EngineError(
                "\(path) read back differently after it was written (SHA-256 \(before) before, \(after) after); stopped, nothing was re-bound. Every write repeated the bytes read from the same place, so the drive changed them: check it (Disk Utility's First Aid) and download that file again; a later `origami refresh` refuses until then",
                code: "refresh_read_back_mismatch")
        }
        guard restored else { throw EngineError("Cannot restore the modification time of \(path)") }
        return before
    }
    static func full(
        _ call: (Int32, UnsafeMutableRawPointer, Int, off_t) -> Int, _ fd: Int32, _ buffer: UnsafeMutableRawBufferPointer, _ length: Int,
        _ offset: Int64
    ) -> Bool {
        var done = 0
        while done < length {
            let n = call(fd, buffer.baseAddress! + done, length - done, off_t(offset) + off_t(done))
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { return false }
            done += n
        }
        return true
    }
    static func read(_ fd: Int32, _ buffer: UnsafeMutableRawBufferPointer, at offset: Int64) -> Bool {
        full({ pread($0, $1, $2, $3) }, fd, buffer, buffer.count, offset)
    }
    static func write(_ fd: Int32, _ buffer: UnsafeMutableRawBufferPointer, at offset: Int64) -> Bool {
        full({ pwrite($0, UnsafeRawPointer($1), $2, $3) }, fd, buffer, buffer.count, offset)
    }
    /// To the drive's own storage, not only to its cache.
    static func flush(_ fd: Int32) -> Bool { fsync(fd) == 0 && fcntl(fd, F_FULLFSYNC) != -1 }
    /// Puts a file's modification time back.
    static func restore(_ fd: Int32, _ modified: [Int64]) -> Bool {
        var times = [timespec(tv_sec: 0, tv_nsec: Int(UTIME_OMIT)), timespec(tv_sec: Int(modified[0]), tv_nsec: Int(modified[1]))]
        return futimens(fd, &times) == 0
    }
    static func digest(_ bytes: UnsafeMutableRawBufferPointer) -> String { hex(SHA256.hash(data: UnsafeRawBufferPointer(bytes))) }
    private final class Atomic: @unchecked Sendable {
        private let lock = NSLock()
        private var flag = false
        func set() { lock.withLock { flag = true } }
        var value: Bool { lock.withLock { flag } }
    }

    /// What a weight file's bytes are known to be: its SHA-256 and one per `sliceBytes` piece, in
    /// `<data_dir>/references/`, read once before the file's first rewrite and compared before every write since.
    ///
    /// Origami cannot know that a file already on disk is right. `publisher` names who lists the SHA-256 the whole file
    /// matched when it was read (`publishedDigest`, or `known`); without it the reference says only what the file held on
    /// `date`: later damage is found, damage from before is not. Say "matches what it was on <date>", never "verified".
    package struct Reference: Codable, Sendable {
        /// One piece is what an idle server rewrites at a time (`IdleRefresh`): small enough that a request waits for its
        /// write only (8 ms at 1 GB/s, 84 ms at 100 MB/s), large enough that two flushes a piece do not dominate.
        static let sliceBytes = 8 << 20
        let path: String
        let stamp: Stamp
        let sha256: String
        let slices: [String]
        let publisher: String?
        let date: Date

        static func url(_ path: String, data: URL) -> URL {
            data.appendingPathComponent("references/\(hex(SHA256.hash(data: Data(path.utf8))).prefix(16)).json")
        }
        /// The one kept for the file at `path`, when that is still the file it was made from (`stamp`).
        static func load(_ path: String, stamp: Stamp, data: URL) -> Reference? {
            guard let bytes = try? Data(contentsOf: url(path, data: data)),
                let found = try? JSONDecoder().decode(Reference.self, from: bytes), found.path == path, found.stamp.unwritten(stamp),
                found.slices.count == Int((stamp.size + Int64(sliceBytes) - 1) / Int64(sliceBytes))
            else { return nil }
            return found
        }
        func holds(_ bytes: UnsafeRawBufferPointer, at offset: Int64) -> Bool {
            slices[Int(offset / Int64(Self.sliceBytes))] == ModelRefresh.hex(SHA256.hash(data: bytes))
        }
        /// "the SHA-256 its download record lists", or "what it was on 2026-12-22".
        var basis: String {
            publisher.map { "the SHA-256 \($0) lists" } ?? "what it was on \(date.formatted(.iso8601.year().month().day()))"
        }
        var mismatch: EngineError {
            EngineError(
                "A part of \(path) no longer matches \(basis), so it was not written back and the refresh stopped. The drive returned other"
                    + " bytes than it stored: check it (Disk Utility's First Aid) and download that file again",
                code: "refresh_reference_mismatch")
        }
    }

    /// What each file's bytes were compared with, one line each.
    package static func bases(_ files: [URL], data: URL) -> [String] {
        files.compactMap { file in
            let path = file.standardizedFileURL.resolvingSymlinksInPath().path
            guard let stamp = Stamp(path), let reference = Reference.load(path, stamp: stamp, data: data) else { return nil }
            return "\(file.lastPathComponent) matches \(reference.basis)"
        }
    }

    /// Reads a file once for its `Reference`, `width` pieces at a time, so an idle server can stop between any two.
    final class ReferenceReader {
        let path: String
        private let stamp: Stamp
        private let fd: Int32
        private let buffers: [UnsafeMutableRawBufferPointer]
        private var hash = SHA256()
        private var slices: [String] = []
        private(set) var offset: Int64 = 0
        init(_ path: String, width: Int) throws {
            guard let stamp = Stamp(path) else { throw EngineError("\(path) is not a readable file") }
            fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
            guard fd >= 0 else { throw EngineError("Cannot open \(path): \(String(cString: strerror(errno)))") }
            _ = fcntl(fd, F_NOCACHE, 1)
            self.path = path
            self.stamp = stamp
            buffers = (0..<width).map { _ in .allocate(byteCount: Reference.sliceBytes, alignment: 16384) }
        }
        deinit {
            Darwin.close(fd)
            for buffer in buffers { buffer.deallocate() }
        }
        /// Reads on; false once the whole file is read.
        func next() throws -> Bool {
            guard offset < stamp.size else { return false }
            let piece = Int64(Reference.sliceBytes)
            let offsets = Array(stride(from: offset, to: min(offset + piece * Int64(buffers.count), stamp.size), by: Int(piece)))
            let lengths = offsets.map { Int(min(piece, stamp.size - $0)) }
            nonisolated(unsafe) let shared = buffers
            let failed = Atomic()
            DispatchQueue.concurrentPerform(iterations: offsets.count) { [fd] i in
                if !ModelRefresh.full({ pread($0, $1, $2, $3) }, fd, shared[i], lengths[i], offsets[i]) { failed.set() }
            }
            guard !failed.value else { throw EngineError("Reading \(path) failed: \(String(cString: strerror(errno)))") }
            for i in offsets.indices {
                let bytes = UnsafeRawBufferPointer(rebasing: buffers[i][..<lengths[i]])
                hash.update(bufferPointer: bytes)
                slices.append(ModelRefresh.hex(SHA256.hash(data: bytes)))
            }
            offset += Int64(lengths.reduce(0, +))
            return true
        }
        /// The reference, saved: refused when the file is not what a record beside it lists, or was written to meanwhile
        /// (`stamp`: what it must still be, but for a time a stopped rewrite left).
        func finish(stamp original: Stamp, data: URL, known: Set<String>) throws -> Reference {
            guard let now = Stamp(path), now.unwritten(stamp), now.sameFile(original) else {
                throw EngineError("\(path) changed while it was read; nothing was written")
            }
            let digest = ModelRefresh.hex(hash.finalize())
            var publisher = known.contains(digest) ? "Origami's list of builds" : nil
            if let listed = ModelRefresh.publishedDigest(path, stamp: original) {
                guard listed.sha256 == digest else {
                    throw EngineError(
                        "\(path) is not the file \(listed.source) lists (SHA-256 \(digest), listed \(listed.sha256)); nothing was written."
                            + " Download that file again",
                        code: "refresh_reference_mismatch")
                }
                publisher = listed.source
            }
            let reference = Reference(
                path: path, stamp: original, sha256: digest, slices: slices, publisher: publisher, date: Date())
            let url = Reference.url(path, data: data)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(reference).write(to: url, options: .atomic)
            return reference
        }
    }

    /// The SHA-256 a record left with the file at `path` lists for it: Origami's download record, or what Hugging Face's own
    /// tool keeps (`<folder>/.cache/huggingface/download/<file>.metadata`: revision, SHA-256, time; or, in its cache, the
    /// file's own name). Its metadata counts only for a file not written to since, as that tool takes it.
    static func publishedDigest(_ path: String, stamp: Stamp) -> (sha256: String, source: String)? {
        func digest(_ text: String) -> Bool { text.count == 64 && text.allSatisfy(\.isHexDigit) }
        let file = URL(fileURLWithPath: path)
        var folder = file.deletingLastPathComponent()
        if let data = try? Data(contentsOf: folder.appendingPathComponent(".origami-download.json")),
            let record = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let entry = (record["files"] as? [String: Any])?[file.lastPathComponent] as? [String: Any],
            let listed = entry["sha256"] as? String, (entry["size"] as? NSNumber)?.int64Value == stamp.size
        {
            return (listed, "its download record")
        }
        if digest(file.lastPathComponent) { return (file.lastPathComponent, "Hugging Face's cache") }
        // A file in a subfolder of the repo has its metadata under the download's top folder.
        var name = file.lastPathComponent
        for _ in 0..<3 {
            let lines =
                (try? String(contentsOf: folder.appendingPathComponent(".cache/huggingface/download/\(name).metadata"), encoding: .utf8))
                .map { $0.split(separator: "\n").map(String.init) }
            if let lines, lines.count >= 3, digest(lines[1]), let saved = Double(lines[2]), Double(stamp.modified[0]) <= saved + 1 {
                return (lines[1], "Hugging Face's download record")
            }
            name = folder.lastPathComponent + "/" + name
            folder.deleteLastPathComponent()
        }
        return nil
    }
    static func hex(_ digest: some Sequence<UInt8>) -> String { digest.map { String(format: "%02x", $0) }.joined() }

    /// An advisory lock (`flock`) on weight files themselves, so it holds between data folders too: a refresh, a server's
    /// idle refresh, a move, a deletion and a download over them never work on the same file at once.
    package final class FileLocks {
        private var held: [Int32] = []
        /// Throws `files_busy` when another holds one. `needed`: also when one cannot be locked (a drive without locks, a
        /// file that is gone), where a command a person runs goes on without.
        package init(_ files: [URL], needed: Bool = false) throws {
            for path in Set(files.map { $0.standardizedFileURL.resolvingSymlinksInPath().path }).sorted() {
                let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
                if fd >= 0, flock(fd, LOCK_EX | LOCK_NB) == 0 {
                    held.append(fd)
                    continue
                }
                let code = errno
                if fd >= 0 { Darwin.close(fd) }
                let busy = fd >= 0 && code == EWOULDBLOCK
                guard busy || needed else { continue }
                release()
                throw busy
                    ? EngineError(
                        "\(path) is being rewritten or moved by another Origami (`origami refresh`, or a server's idle refresh); try again when it is done",
                        code: "files_busy")
                    : EngineError("Cannot lock \(path) (\(String(cString: strerror(code))))")
            }
        }
        package func release() {
            for fd in held { Darwin.close(fd) }
            held = []
        }
        deinit { release() }
    }

    /// The prompt cache's own lock: the `.lock` (flock) a server holds on its epoch folder in `context_dir` (and, for
    /// Qwen, in each `<fingerprint12>-<context>` folder). Held by another process: refused, naming it; else held here
    /// until the refresh ends, so a server started meanwhile neither reads nor writes saved prompts.
    static func holdPromptLocks(_ root: URL) throws -> [Int32] {
        func children(_ folder: URL) -> [URL] {
            (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        }
        func epoch(_ name: String) -> Bool { name.count == 16 && name.allSatisfy(\.isHexDigit) }
        let folders = children(root).flatMap { folder -> [URL] in
            epoch(folder.lastPathComponent)
                ? [folder]
                : PromptCache.modelFolder(folder.lastPathComponent) != nil ? children(folder).filter { epoch($0.lastPathComponent) } : []
        }
        var held: [Int32] = []
        for folder in folders {
            let lock = folder.appendingPathComponent(".lock")
            let fd = Darwin.open(lock.path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard fd >= 0 else { continue }
            if flock(fd, LOCK_EX | LOCK_NB) != 0 {
                let busy = errno == EWOULDBLOCK
                Darwin.close(fd)
                guard !busy else {
                    for fd in held { Darwin.close(fd) }
                    throw EngineError(
                        "A running Origami server holds the prompt cache lock \(lock.path); stop it (and any other server using this context_dir), then run `origami refresh` again"
                    )
                }
                continue  // a drive without locks
            }
            held.append(fd)
        }
        return held
    }

    /// Moves everything keyed by a model's identity `old` to `new` (a Qwen fingerprint, or a GGUF key when `family`):
    /// per artefact atomically (a folder rename, a JSON file rewritten beside and renamed over), and idempotently, so
    /// an interrupted re-bind finishes when run again. Only for bytes proven unchanged: `run` calls it after every file
    /// read back the same, and ROADMAP R12 (adopting copies of an earlier version) is meant to reuse it.
    ///
    /// - Family (`K` → `N`): `<data>/family/K` (usage counts, a hot copy kept there) and `<data>/support/K`, and
    ///   `family-K` in every folder (a hot copy in `hot_copy_dir`, packs in stores) are renamed, and the key inside each
    ///   copy's `index.json` and each pack's `pack.json` replaced. The tuning files' `K[..12]` become `N[..12]`, and
    ///   `models.json`'s `K` becomes `N`. Saved prompts: `epochs(K)[i]` names an epoch of `<prompts>/<epoch16>` whose
    ///   `index.json` and each `entry-*/state.json` carry it: they are rewritten to `epochs(N)[i]` and the folder
    ///   renamed (a family state's own digest covers its tokens and bytes, not the epoch).
    /// - Qwen (`O` → `P`): each `<name>-O[..12]` folder (packs, further copies, the hot copy) becomes `<name>-P[..12]`,
    ///   with `O` replaced in its store headers (`model_fingerprint`) and `hot/index.json`; `routing-O[..12].json`
    ///   becomes `routing-P[..12].json`; `calibration.json`'s keys `O[..16]`, the tuning files' `O[..12]` and
    ///   `models.json`'s `O` are replaced. Saved prompts in `<prompts>/O[..12]-<context>`: each image embeds the
    ///   fingerprint in its identity and the epoch under its own digests, so they cannot be re-stamped. When `verified`
    ///   (a refresh read every file back unchanged, `run`), the folder becomes `<prompts>/P[..12]-<context>` and records
    ///   `O` (`earlierFingerprints`): the server finds the saves by it and reads them under the identity they were written
    ///   with (`PromptCanary.adopt`). Otherwise (a move or Locate, which compare less) they are dropped.
    package static func rebind(
        family: Bool, old: String, new: String, places: Places, epochs: (String) -> [String] = { _ in [] }, verified: Bool = false
    ) throws -> [String] {
        var lines: [String] = []
        let manager = FileManager.default
        func exists(_ url: URL) -> Bool { manager.fileExists(atPath: url.path) }
        /// Renames `from` to `to` when only `from` exists; the folder that now holds the artefact, if any.
        func move(_ from: URL, _ to: URL) throws -> URL? {
            switch (exists(from), exists(to)) {
            case (true, false):
                try manager.moveItem(at: from, to: to)
                lines.append("moved \(from.path) to \(to.lastPathComponent)")
                return to
            case (true, true):
                lines.append("kept \(from.path): \(to.path) already exists")
                return nil
            case (false, true): return to
            case (false, false): return nil
            }
        }
        /// `old` replaced by `new` in each JSON file of `folder` and of its subfolders one level down.
        func restampTree(_ folder: URL, _ old: String, _ new: String) throws {
            let inner = ((try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [])
            for url in [folder] + inner.filter({ $0.hasDirectoryPath }) {
                for file in (try? manager.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)) ?? []
                where file.pathExtension == "json" && !file.lastPathComponent.hasPrefix(".") {
                    try restamp(file, old, new)
                }
            }
        }
        let data = places.data
        let tuning = ["tuning.json", "tuning-proposal.json", "tuning-history.jsonl"].map { data.appendingPathComponent($0) }
        if family {
            if let folder = try move(data.appendingPathComponent("family/\(old)"), data.appendingPathComponent("family/\(new)")) {
                try restampTree(folder, old, new)
            }
            _ = try move(data.appendingPathComponent("support/\(old)"), data.appendingPathComponent("support/\(new)"))
            for root in places.folders {
                if let folder = try move(root.appendingPathComponent("family-\(old)"), root.appendingPathComponent("family-\(new)")) {
                    try restampTree(folder, old, new)
                }
            }
            for (from, to) in zip(epochs(old), epochs(new)) where from != to {
                let source = places.prompts.appendingPathComponent(String(from.prefix(16)))
                let target = places.prompts.appendingPathComponent(String(to.prefix(16)))
                // Re-stamped before the rename, so a stop in between is finished by running again.
                if exists(source) && !exists(target) { try restampTree(source, from, to) }
                if let folder = try move(source, target) { try restampTree(folder, from, to) }
            }
        } else {
            let (old12, new12) = (String(old.prefix(12)), String(new.prefix(12)))
            for root in places.folders {
                for folder in (try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
                where folder.lastPathComponent.hasSuffix("-" + old12) {
                    let name = String(folder.lastPathComponent.dropLast(old12.count)) + new12
                    if let moved = try move(folder, root.appendingPathComponent(name)) { try restampTree(moved, old, new) }
                }
            }
            if let file = try move(
                data.appendingPathComponent("routing-\(old12).json"), data.appendingPathComponent("routing-\(new12).json"))
            {
                try restamp(file, old, new)
            }
            try restamp(data.appendingPathComponent("calibration.json"), String(old.prefix(16)), String(new.prefix(16)))
            for folder in (try? manager.contentsOfDirectory(at: places.prompts, includingPropertiesForKeys: nil)) ?? []
            where PromptCache.modelFolder(folder.lastPathComponent).map({ $0 == old12 }) == true {
                guard verified else {
                    try manager.removeItem(at: folder)
                    lines.append("dropped the saved prompts in \(folder.path): they cannot be re-stamped")
                    continue
                }
                let name = new12 + folder.lastPathComponent.dropFirst(old12.count)
                if let moved = try move(folder, places.prompts.appendingPathComponent(name, isDirectory: true)) {
                    try noteEarlier(moved, old)
                }
            }
        }
        for file in tuning { try restamp(file, String(old.prefix(12)), String(new.prefix(12))) }
        try restamp(data.appendingPathComponent("models.json"), old, new)
        return lines
    }

    /// The fingerprints the model of a Qwen `<fingerprint12>-<context>` prompt folder had before refreshes that read its
    /// bytes back unchanged, oldest first (`rebind`): its saves may still be keyed on them (`PromptCanary.adopt`).
    package static func earlierFingerprints(_ folder: URL) -> [String] {
        (try? Data(contentsOf: folder.appendingPathComponent(earlierFile))).flatMap { try? JSONDecoder().decode([String].self, from: $0) }
            ?? []
    }
    static let earlierFile = "earlier-fingerprints.json"
    /// Adds `fingerprint` to the folder's `earlierFingerprints` (once), written beside and renamed over.
    static func noteEarlier(_ folder: URL, _ fingerprint: String) throws {
        var list = earlierFingerprints(folder)
        guard !list.contains(fingerprint) else { return }
        list.append(fingerprint)
        let url = folder.appendingPathComponent(earlierFile)
        try JSONEncoder().encode(list).write(to: url, options: .atomic)
    }

    /// Replaces every `old` in the text file at `url` by `new` (a file without it is left alone): written beside and
    /// renamed over, with the file's permissions. Identities are hex digests, so they appear nowhere by accident.
    static func restamp(_ url: URL, _ old: String, _ new: String) throws {
        guard old != new, let data = try? Data(contentsOf: url), let text = String(data: data, encoding: .utf8), text.contains(old) else {
            return
        }
        let mode = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.posixPermissions] as? NSNumber
        let staging = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).refresh")
        try Data(text.replacingOccurrences(of: old, with: new).utf8).write(to: staging)
        if let mode { try FileManager.default.setAttributes([.posixPermissions: mode], ofItemAtPath: staging.path) }
        guard Darwin.rename(staging.path, url.path) == 0 else {
            try? FileManager.default.removeItem(at: staging)
            throw EngineError("Cannot replace \(url.path)")
        }
    }
}
