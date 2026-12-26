import CExactIO
import CryptoKit
import Darwin
import Foundation
import Synchronization

/// The idle refresh (`idle_refresh`, off by default): `origami refresh` in small slices while a server is idle, so a drive
/// that slows down on heavily read blocks gets them rewritten: as soon as it does, or before that when much was read. It rewrites only the files the caller
/// names (the ones holding the routed experts, never a hot copy), one slice (`ModelRefresh.Reference.sliceBytes`) at a time,
/// and goes on where it stopped until the pass is complete.
///
/// One slice: read uncached; compared with its reference (`ModelRefresh.Reference`), and not written when it differs; its
/// bytes kept in a file of their own (`KeptSlice`), flushed; then, under the backend's lock and only while no request runs or
/// arrives, written and the modification time put back; then, without the lock, flushed (`F_FULLFSYNC`), read back uncached
/// and compared; then the kept bytes are removed. So a request waits at most for one slice's write.
///
/// Anything unexpected (a slice that differs, a read, write or flush that fails, a drive that left, a file replaced) ends it
/// for these files until `origami refresh` has run or they are downloaded again: never a second try on a drive that may be
/// failing.
package final class IdleRefresh: @unchecked Sendable {
    /// A pass starts once the drive reads the files slowly (`DriveReadHistory.slowed`), and in any case after this many bytes
    /// were read from them since they were last rewritten.
    /// Reading slowed after 35 to 40 TB on the one drive this was measured on, so 15 TB leaves more than half of that as a
    /// margin for drives that slow sooner, and is about one pass per day of heavy use.
    package static let dueBytes = 15e12
    /// At most one pass in this time, whatever was read: it bounds what is written to the drive.
    package static let passInterval: TimeInterval = 86_400
    /// Idle this long before the first slice, so a conversation's pauses between turns are left alone.
    package static let quietSeconds: TimeInterval = 10
    /// Free bytes the files' drive must have: an APFS snapshot (Time Machine) keeps the blocks a rewrite replaces.
    static let freeBytes: UInt64 = 10_000_000_000
    /// How often progress is saved within a run of slices (it also is at each pause): a crash repeats at most this much.
    static let savedEvery: Int64 = 512 << 20

    /// What the server answers.
    package struct Host: Sendable {
        let idle: @Sendable () -> Bool
        let whileIdle: @Sendable (() throws -> Void) throws -> Bool
        let busy: @Sendable (URL) -> Bool
        let rewritten: @Sendable () -> Void
        /// `idle`: no request runs or arrives, and nothing else of the server's reads the drive (a hot copy being built).
        /// `whileIdle` runs its work while requests wait, or returns false without running it (`ServingGate.whileIdle`).
        /// `rewritten`: a pass is complete; the server's own counts of the drive's speed start again.
        package init(
            idle: @escaping @Sendable () -> Bool, whileIdle: @escaping @Sendable (() throws -> Void) throws -> Bool,
            busy: @escaping @Sendable (URL) -> Bool = IdleRefresh.macBusy, rewritten: @escaping @Sendable () -> Void = {}
        ) {
            self.idle = idle
            self.whileIdle = whileIdle
            self.busy = busy
            self.rewritten = rewritten
        }
    }
    /// The Mac has something else to do, or the drive no room. A model of another app that uses only the GPU, with memory to
    /// spare and nothing read from this drive, is not seen; a slice costs it a little memory bandwidth and no GPU time.
    package static func macBusy(_ file: URL) -> Bool {
        var info = statfs()
        return DriveSpeed.refusal() != nil || MemoryPressureLevel.current()?.isElevated == true
            || ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
            || (statfs(file.path, &info) == 0 && UInt64(info.f_bavail) * UInt64(info.f_bsize) < freeBytes) || DriveSpeed.othersBusy(file)
    }

    /// Whether another process of this user has the file open: a second server of the model (its reader would refuse the file
    /// once a slice changed its change time, `rewrote` being this process's), a copy or a backup of it. About 4 ms, so asked
    /// before every slice; `HotCopy`'s question to macOS (which sees memory maps too) takes 45 to 300.
    static func openElsewhere(_ file: ModelRefresh.Stamp) -> Bool {
        var pids = [pid_t](repeating: 0, count: Int(max(0, proc_listallpids(nil, 0))) + 64)
        let count = Int(proc_listallpids(&pids, Int32(pids.count * MemoryLayout<pid_t>.size)))
        for pid in pids.prefix(max(0, count)) where pid != getpid() {
            let bytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, nil, 0)
            guard bytes > 0 else { continue }
            var open = [proc_fdinfo](repeating: proc_fdinfo(), count: Int(bytes) / MemoryLayout<proc_fdinfo>.stride + 16)
            let got = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, &open, Int32(open.count * MemoryLayout<proc_fdinfo>.stride))
            for item in open.prefix(max(0, Int(got)) / MemoryLayout<proc_fdinfo>.stride) where item.proc_fdtype == UInt32(PROX_FDTYPE_VNODE)
            {
                var info = vnode_fdinfo()
                let size = Int32(MemoryLayout<vnode_fdinfo>.size)
                guard proc_pidfdinfo(pid, item.proc_fd, PROC_PIDFDVNODEINFO, &info, size) == size else { continue }
                if info.pvi.vi_stat.vst_ino == file.inode && Int64(Int32(bitPattern: info.pvi.vi_stat.vst_dev)) == file.device {
                    return true
                }
            }
        }
        return false
    }

    /// Fault injection for the checks.
    package struct Hooks {
        /// Called on a slice right before it is written (a check may change the bytes: a drive that stores others).
        package var write: ((String, Int64, UnsafeMutableRawBufferPointer) -> Void)?
        /// Asked once the slice is kept (`false`) and once it is written (`true`), with its offset: true leaves everything
        /// as a crash at that moment would.
        package var crash: ((Bool, Int64) -> Bool)?
        package init() {}
    }

    // MARK: state

    /// A pass over a model's files, in `<data_dir>/idle-refresh.json` by the model's folder (`DriveReadLog.key`).
    struct Pass: Codable {
        struct File: Codable {
            let path: String
            let stamp: ModelRefresh.Stamp
        }
        var files: [File]
        let started: Date
        var index = 0
        var offset: Int64 = 0
        var finished: Date?
        var stopped: String?
        var stoppedAt: Date?
        /// The earliest day a file's reference was made from the file itself, where no publisher lists its SHA-256.
        var recorded: Date?
        var total: Int64 { files.reduce(0) { $0 + $1.stamp.size } }
        var done: Int64 { files.prefix(index).reduce(offset) { $0 + $1.stamp.size } }
        /// Whether it is about these files as they are now.
        func covers(_ paths: [String]) -> Bool {
            files.map(\.path) == paths && files.allSatisfy { ModelRefresh.Stamp($0.path)?.unwritten($0.stamp) == true }
        }
    }
    static func file(_ data: URL) -> URL { data.appendingPathComponent("idle-refresh.json") }
    private static func decode(_ data: Data) throws -> [String: Pass] { try JSONDecoder().decode([String: Pass].self, from: data) }
    private static func passes(_ data: URL) -> [String: Pass] { (try? Data(contentsOf: file(data))).flatMap { try? decode($0) } ?? [:] }
    private static func update(_ data: URL, _ change: (inout [String: Pass]) -> Void) throws {
        let file = file(data)
        try StateFile.locked(file) {
            guard var all = StateFile.load(file, empty: [:], decode) else { throw EngineError("\(file.path) cannot be read or set aside") }
            change(&all)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(all).write(to: file, options: .atomic)
        }
    }
    /// `origami refresh` rewrote the files in `folder`: a stop, or a pass half done, is over.
    package static func refreshed(_ folder: URL, data: URL) {
        guard passes(data)[DriveReadLog.key(folder)] != nil else { return }
        try? update(data) { $0[DriveReadLog.key(folder)] = nil }
    }
    /// Whether it takes care of the files in `folder`: on, and not stopped.
    package static func healthy(_ folder: URL, data: URL, on: Bool) -> Bool { on && passes(data)[DriveReadLog.key(folder)]?.stopped == nil }
    /// One plain sentence for the status and `origami doctor`; nil when it is off and never ran.
    package static func line(_ folder: URL, data: URL, on: Bool) -> String? {
        func day(_ date: Date) -> String { date.formatted(.iso8601.year().month().day()) }
        guard let pass = passes(data)[DriveReadLog.key(folder)] else {
            return on
                ? "The idle refresh is on: it rewrites them when the drive gets slow at reading them, or after \(DriveReadHistory.amount(dueBytes))."
                : nil
        }
        if let why = pass.stopped { return "The idle refresh stopped on \(day(pass.stoppedAt ?? pass.started)): \(why)." }
        if let finished = pass.finished {
            return "The idle refresh last rewrote them on \(day(finished)); every part "
                + (pass.recorded.map { "matches what it was on \(day($0))." } ?? "matches the SHA-256 their publisher lists.")
        }
        return
            "The idle refresh has rewritten \(DriveReadHistory.amount(Double(pass.done))) of \(DriveReadHistory.amount(Double(pass.total)))"
            + (on ? "; it continues while Origami is idle." : "; it is off now.")
    }

    /// The history's sentence with this refresh's own (`line`).
    package static func text(_ history: DriveReadHistory, _ folder: URL, data: URL, on: Bool) -> String {
        [history.text(idle: healthy(folder, data: data, on: on)), line(folder, data: data, on: on)].compactMap { $0 }.joined(separator: " ")
    }

    // MARK: the slice in flight

    /// The slice being written, beside its weight file (`.<name>.origami-slice`): a header block (JSON) with the file's stamp
    /// and the slice's place and SHA-256, then its bytes. It is flushed before the weight file is written and removed once the
    /// slice read back the same, so it names the slice a crash or power cut left in flight (`recover`).
    ///
    /// The bytes are kept, not only their digest, although a slice is replaced by the same bytes, so that a write torn between
    /// old and new sectors is harmless: a drive without power-loss protection (most) may lose or garble sectors it was moving
    /// when the power went, and a digest would only say so about the user's only copy. It costs one more write of each byte.
    /// On the weight file's own drive, as then any server or command finds it, whatever its data folder.
    struct KeptSlice: Codable {
        static let header = 4096
        let stamp: ModelRefresh.Stamp
        let offset: Int64
        let length: Int
        let sha256: String

        static func url(_ path: String) -> URL {
            let file = URL(fileURLWithPath: path)
            return file.deletingLastPathComponent().appendingPathComponent(".\(file.lastPathComponent).origami-slice")
        }
        static func remove(_ path: String) throws {
            guard unlink(url(path).path) == 0 || errno == ENOENT else {
                throw EngineError("Cannot remove \(url(path).path): \(String(cString: strerror(errno)))")
            }
        }
        func save(_ path: String, _ bytes: UnsafeMutableRawBufferPointer) throws {
            var head = try JSONEncoder().encode(self)
            guard head.count <= Self.header else { throw EngineError("The header of \(Self.url(path).path) is too long") }
            head.append(Data(repeating: 0x20, count: Self.header - head.count))
            let fd = Darwin.open(Self.url(path).path, O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard fd >= 0 else { throw EngineError("Cannot create \(Self.url(path).path): \(String(cString: strerror(errno)))") }
            defer { Darwin.close(fd) }
            _ = fcntl(fd, F_NOCACHE, 1)
            let written =
                head.withUnsafeMutableBytes { ModelRefresh.write(fd, $0, at: 0) } && ModelRefresh.write(fd, bytes, at: Int64(Self.header))
            guard written, ModelRefresh.flush(fd) else {
                let why = String(cString: strerror(errno))
                try? Self.remove(path)
                throw EngineError("Writing \(Self.url(path).path) failed: \(why)")
            }
        }
        /// The one beside `path`: its header alone (`bytes` nil), or its bytes too, which must match the header's SHA-256. Nil
        /// when there is none, or what was asked for was not written whole.
        static func load(_ path: String, bytes: UnsafeMutableRawBufferPointer? = nil) -> KeptSlice? {
            let fd = Darwin.open(url(path).path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
            guard fd >= 0 else { return nil }
            defer { Darwin.close(fd) }
            var head = Data(count: header)
            guard head.withUnsafeMutableBytes({ ModelRefresh.read(fd, $0, at: 0) }),
                let slice = try? JSONDecoder().decode(KeptSlice.self, from: head), slice.offset >= 0,
                (1...ModelRefresh.Reference.sliceBytes).contains(slice.length)
            else { return nil }
            guard let bytes else { return slice }
            let room = UnsafeMutableRawBufferPointer(rebasing: bytes[..<slice.length])
            guard ModelRefresh.read(fd, room, at: Int64(header)), ModelRefresh.digest(room) == slice.sha256 else { return nil }
            return slice
        }
        /// Whether it is about the file `now`: its size and birth time. Not its inode, which some file systems give anew at
        /// each connection; a file downloaded again has another birth time.
        func about(_ now: ModelRefresh.Stamp) -> Bool { now.size == stamp.size && now.born == stamp.born }
    }

    /// The modification time `path` has for the model's identity: a slice in flight, or left by a crash, moves it for a
    /// moment, and an identity computed then would be another model's (`LocalModelIdentity`).
    static func modified(_ path: String, _ now: ModelRefresh.Stamp) -> [Int64] {
        KeptSlice.load(path).flatMap { $0.about(now) ? $0.stamp.modified : nil } ?? now.modified
    }

    /// Before a model's files are read (a start) or rewritten (`origami refresh`): finishes the slice a crash or a power cut
    /// left in flight. It is as it was: done. It is not: the kept bytes are written back once and read back. Throws when that
    /// fails: the file is then damaged there. A slice another server has in flight (its lock) is left to it. Whether there
    /// was one: a reader opened before holds times the repair changed.
    @discardableResult
    package static func recover(_ files: [URL]) throws -> Bool {
        var found = false
        for file in files {
            let path = file.standardizedFileURL.resolvingSymlinksInPath().path
            guard FileManager.default.fileExists(atPath: KeptSlice.url(path).path) else { continue }
            let lock: ModelRefresh.FileLocks
            do { lock = try ModelRefresh.FileLocks([file]) } catch let error as EngineError where error.code == "files_busy" { continue }
            defer { lock.release() }
            try repair(path)
            found = true
        }
        return found
    }
    /// The files are being deleted: what was kept of them goes too.
    package static func discard(_ files: [URL]) {
        for file in files { try? KeptSlice.remove(file.standardizedFileURL.resolvingSymlinksInPath().path) }
    }
    private static func repair(_ path: String) throws {
        guard FileManager.default.fileExists(atPath: KeptSlice.url(path).path) else { return }
        let kept = UnsafeMutableRawBufferPointer.allocate(byteCount: ModelRefresh.Reference.sliceBytes, alignment: 16384)
        let now = UnsafeMutableRawBufferPointer.allocate(byteCount: ModelRefresh.Reference.sliceBytes, alignment: 16384)
        defer {
            kept.deallocate()
            now.deallocate()
        }
        // Not even a header: the crash came before the weight file was touched. About another file: that one was replaced.
        guard let slice = KeptSlice.load(path), let stamp = ModelRefresh.Stamp(path), slice.about(stamp) else {
            return try KeptSlice.remove(path)
        }
        var fd = Darwin.open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC)
        if fd < 0 { fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC) }  // enough when the slice is whole
        guard fd >= 0 else { throw EngineError("Cannot open \(path): \(String(cString: strerror(errno)))") }
        defer { Darwin.close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)
        let bytes = UnsafeMutableRawBufferPointer(rebasing: kept[..<slice.length])
        let place = UnsafeMutableRawBufferPointer(rebasing: now[..<slice.length])
        func whole() -> Bool { ModelRefresh.read(fd, place, at: slice.offset) && ModelRefresh.digest(place) == slice.sha256 }
        if !whole() {
            guard KeptSlice.load(path, bytes: kept) != nil, ModelRefresh.write(fd, bytes, at: slice.offset), ModelRefresh.flush(fd), whole()
            else {
                throw EngineError(
                    "A part of \(path) (at byte \(slice.offset)) was being rewritten by the idle refresh when Origami or the Mac stopped,"
                        + " and it could not be repaired from the copy kept in \(KeptSlice.url(path).path). If the drive is read-only,"
                        + " make it writable and start again; otherwise check the drive (Disk Utility's First Aid) and download that file again",
                    code: "idle_refresh_damage")
            }
        }
        // A time that cannot be put back leaves the kept slice, which stands in for it (`modified`).
        if ModelRefresh.restore(fd, slice.stamp.modified) { try KeptSlice.remove(path) }
    }

    // MARK: a running server's open files

    /// What a slice left each file's stat as. A model's reader refuses a file whose stat changed since it opened it
    /// (`ExactFile.validateIdentity`); a slice changes the change time.
    private static let left = Mutex<[[UInt64]: FileIdentity]>([:])
    /// Whether all that changed in the open file `fd` since `opened` is a slice of ours. Waits for a slice being written.
    static func rewrote(_ fd: Int32, since opened: FileIdentity) -> Bool {
        left.withLock { left in
            guard let now = identity(fd) else { return false }
            return left[[now.device, now.inode]] == now && now.size == opened.size && now.modificationSeconds == opened.modificationSeconds
                && now.modificationNanoseconds == opened.modificationNanoseconds
        }
    }
    private static func identity(_ fd: Int32) -> FileIdentity? {
        var raw = origami_file_identity()
        return origami_get_identity(fd, &raw) == 0 ? FileIdentity(raw) : nil
    }

    // MARK: the pass

    private let folder: URL, data: URL, paths: [String], known: Set<String>, host: Host, hooks: Hooks
    private let event: @Sendable (String) -> Void
    private let lock = NSLock()
    private var stopping = false, running = false
    // The thread's own.
    private var quietSince: Date?
    private var pass: Pass?
    private var locks: ModelRefresh.FileLocks?
    private var open: Open?
    private var reader: ModelRefresh.ReferenceReader?
    private var unsaved: Int64 = 0

    /// The weight file being rewritten.
    private final class Open {
        let fd: Int32, reference: ModelRefresh.Reference
        let bytes = UnsafeMutableRawBufferPointer.allocate(byteCount: ModelRefresh.Reference.sliceBytes, alignment: 16384)
        let back = UnsafeMutableRawBufferPointer.allocate(byteCount: ModelRefresh.Reference.sliceBytes, alignment: 16384)
        init(_ path: String, _ reference: ModelRefresh.Reference) throws {
            self.reference = reference
            fd = Darwin.open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC)
            guard fd >= 0 else { throw EngineError("Cannot open \(path) for writing: \(String(cString: strerror(errno)))") }
            _ = fcntl(fd, F_NOCACHE, 1)
        }
        deinit {
            if fd >= 0 { Darwin.close(fd) }
            bytes.deallocate()
            back.deallocate()
        }
    }

    /// `files`: the heavily read weight files of the model in `folder` (whose reads `DriveReadLog` counts). `known`: SHA-256s of
    /// published files.
    package init(
        files: [URL], folder: URL, data: URL, known: Set<String> = [], host: Host, hooks: Hooks = Hooks(),
        event: @escaping @Sendable (String) -> Void
    ) {
        paths = Set(files.map { $0.standardizedFileURL.resolvingSymlinksInPath().path }).sorted()
        self.folder = folder
        self.data = data
        self.known = known
        self.host = host
        self.hooks = hooks
        self.event = event
    }
    /// Runs on its own thread until `stop`; nil (nothing runs) unless `enabled`.
    package static func start(
        enabled: Bool, files: [URL], folder: URL, data: URL, known: Set<String>, host: Host, event: @escaping @Sendable (String) -> Void
    ) -> IdleRefresh? {
        guard enabled, !files.isEmpty else { return nil }
        let refresh = IdleRefresh(files: files, folder: folder, data: data, known: known, host: host, event: event)
        refresh.running = true
        Thread.detachNewThread {
            while !refresh.stopped, let wait = refresh.turn() {
                let until = ProcessInfo.processInfo.systemUptime + wait
                while !refresh.stopped && ProcessInfo.processInfo.systemUptime < until { Thread.sleep(forTimeInterval: 0.1) }
            }
            refresh.close()
            refresh.lock.withLock { refresh.running = false }
        }
        return refresh
    }
    private var stopped: Bool { lock.withLock { stopping } }
    /// Ends after the slice in flight; waits up to `seconds` for it.
    package func stop(waiting seconds: Double) {
        lock.withLock { stopping = true }
        let until = ProcessInfo.processInfo.systemUptime + seconds
        while lock.withLock({ running }) && ProcessInfo.processInfo.systemUptime < until { Thread.sleep(forTimeInterval: 0.05) }
    }

    /// Does what there is to do now, slice after slice while the server stays idle; returns the seconds to wait before the
    /// next turn, nil when it ended (`Pass.stopped`).
    package func turn(now: Date = Date()) -> Double? {
        guard host.idle() else {
            quietSince = nil
            return 1
        }
        let since = quietSince ?? now
        quietSince = since
        guard now.timeIntervalSince(since) >= Self.quietSeconds else { return 1 }
        do {
            guard try pass != nil || begin(now) else { return 60 }
            var looked = -Double.infinity
            slices: while !stopped && host.idle() {
                if ProcessInfo.processInfo.systemUptime - looked >= 2 {
                    if host.busy(URL(fileURLWithPath: paths[0])) {
                        try save()
                        return 30
                    }
                    looked = ProcessInfo.processInfo.systemUptime
                }
                switch try step(now) {
                case .moved: continue
                case .yielded: break slices
                case .waits:
                    try save()
                    return 30
                case .finished: return 60
                case .crashed:
                    close()
                    return nil
                }
            }
            quietSince = nil
            try save()
            return 1
        } catch let error as EngineError where error.code == "files_busy" {
            return 60
        } catch {
            halt(String(describing: error), now)
            return nil
        }
    }

    /// Continues the pass on record, or starts one when it is due; false when there is nothing to do.
    private func begin(_ now: Date) throws -> Bool {
        let last = Self.passes(data)[DriveReadLog.key(folder)]
        let same = last?.covers(paths) == true
        if same, last?.stopped != nil { return false }
        let goesOn = same && last?.finished == nil
        if !goesOn {
            guard let history = DriveReadLog.history(folder, data: data), history.slowed || history.bytes >= Self.dueBytes,
                now.timeIntervalSince(last?.started ?? .distantPast) >= Self.passInterval,
                !history.rewritten || now.timeIntervalSince(history.since) >= Self.passInterval
            else { return false }
        }
        // An `origami refresh` stopped halfway (of a variant with the same files) goes by the change times it left.
        guard ModelRefresh.unfinished(data: data) == nil, !host.busy(URL(fileURLWithPath: paths[0])) else { return false }
        locks = try ModelRefresh.FileLocks(paths.map { URL(fileURLWithPath: $0) }, needed: true)
        for path in paths { try Self.repair(path) }
        if goesOn, let last, last.covers(paths) {
            pass = last
        } else {
            let files = try paths.map { path in
                guard let stamp = ModelRefresh.Stamp(path) else { throw EngineError("\(path) is not a readable file") }
                return Pass.File(path: path, stamp: stamp)
            }
            pass = Pass(files: files, started: now)
        }
        try save()
        event("idle refresh: \(goesOn ? "continuing to rewrite" : "rewriting") the model's most-read files while idle")
        return true
    }
    private func save() throws {
        unsaved = 0
        guard let pass else { return }
        try Self.update(data) { $0[DriveReadLog.key(folder)] = pass }
    }
    private func close() {
        pass = nil
        self.open = nil
        reader = nil
        locks?.release()
        locks = nil
    }
    private func halt(_ why: String, _ now: Date) {
        if pass == nil {
            pass = Pass(files: paths.compactMap { path in ModelRefresh.Stamp(path).map { Pass.File(path: path, stamp: $0) } }, started: now)
        }
        pass?.stopped = why
        pass?.stoppedAt = now
        do { try save() } catch { event("idle refresh: its state could not be saved: \(error)") }
        close()
        event("idle refresh stopped: \(why)")
    }

    private enum Step { case moved, yielded, waits, finished, crashed }
    /// One slice, or one piece of a file's first reading for its reference.
    private func step(_ now: Date) throws -> Step {
        guard let current = pass else { return .yielded }
        guard current.index < current.files.count else {
            DriveReadLog.rewritten(folder, data: data, now: now)
            host.rewritten()
            pass?.finished = now
            try save()
            close()
            event("idle refresh: every part of the model's most-read files was rewritten and read back the same")
            return .finished
        }
        let file = current.files[current.index]
        let path = file.path
        guard let open else {
            if let reference = ModelRefresh.Reference.load(path, stamp: file.stamp, data: data) {
                self.open = try Open(path, reference)
                return .moved
            }
            let reading = try reader ?? ModelRefresh.ReferenceReader(path, width: 1)
            reader = reading
            if try !reading.next() {
                self.open = try Open(path, reading.finish(stamp: file.stamp, data: data, known: known))
                reader = nil
            }
            return .moved
        }
        let offset = current.offset
        let length = Int(min(Int64(ModelRefresh.Reference.sliceBytes), file.stamp.size - offset))
        if length > 0 {
            let bytes = UnsafeMutableRawBufferPointer(rebasing: open.bytes[..<length])
            guard ModelRefresh.read(open.fd, bytes, at: offset) else {
                throw EngineError("Reading \(path) failed: \(String(cString: strerror(errno)))")
            }
            guard open.reference.holds(UnsafeRawBufferPointer(bytes), at: offset) else { throw open.reference.mismatch }
            guard !Self.openElsewhere(try unchanged(file, open.fd)) else { return .waits }
            try KeptSlice(stamp: file.stamp, offset: offset, length: length, sha256: ModelRefresh.digest(bytes)).save(path, bytes)
            if hooks.crash?(false, offset) == true { return .crashed }
            var problem: String?
            var restored = false
            var crashed = false
            let ran: Bool
            do {
                ran = try host.whileIdle {
                    try unchanged(file, open.fd)
                    hooks.write?(path, offset, bytes)
                    Self.left.withLock { left in
                        if !ModelRefresh.write(open.fd, bytes, at: offset) {
                            problem = "Writing \(path) failed: \(String(cString: strerror(errno)))"
                        }
                        if hooks.crash?(true, offset) == true {
                            crashed = true
                            return
                        }
                        restored = ModelRefresh.restore(open.fd, file.stamp.modified)
                        if let now = Self.identity(open.fd) { left[[now.device, now.inode]] = now }
                    }
                }
            } catch {
                try KeptSlice.remove(path)  // nothing was written
                throw error
            }
            if crashed { return .crashed }
            guard ran else {
                try KeptSlice.remove(path)
                return .yielded
            }
            if !restored { problem = problem ?? "Cannot restore the modification time of \(path) (restart Origami: it does that first)" }
            if problem == nil, !ModelRefresh.flush(open.fd) { problem = "Flushing \(path) failed: \(String(cString: strerror(errno)))" }
            let back = UnsafeMutableRawBufferPointer(rebasing: open.back[..<length])
            guard ModelRefresh.read(open.fd, back, at: offset), open.reference.holds(UnsafeRawBufferPointer(back), at: offset) else {
                // The kept slice stays, for the next start's `recover`; until then nothing may be answered from these bytes.
                let why =
                    (problem.map { $0 + ". " } ?? "")
                    + "A part of \(path) did not read back as it was written. Origami stopped reading the model's files; restart it, and it"
                    + " repairs that part from the copy it kept, or says that the file must be downloaded again"
                ModelDrive.condemn(why)
                throw EngineError(why, code: "idle_refresh_damage")
            }
            if let problem {
                if restored { try KeptSlice.remove(path) }
                throw EngineError(problem)
            }
            try KeptSlice.remove(path)
            pass?.offset += Int64(length)
            unsaved += Int64(length)
        }
        if offset + Int64(length) >= file.stamp.size {
            if open.reference.publisher == nil { pass?.recorded = min(current.recorded ?? .distantFuture, open.reference.date) }
            pass?.index += 1
            pass?.offset = 0
            self.open = nil
        }
        if unsaved >= Self.savedEvery { try save() }
        return .moved
    }
    /// The file at the path is the one open here, and nobody wrote to it since the pass began.
    @discardableResult
    private func unchanged(_ file: Pass.File, _ fd: Int32) throws -> ModelRefresh.Stamp {
        guard let now = ModelRefresh.Stamp(file.path), now.unwritten(file.stamp), ModelRefresh.Stamp(descriptor: fd)?.sameFile(now) == true
        else { throw EngineError("\(file.path) was replaced or edited while it was being rewritten; it was left as it is") }
        return now
    }
}
