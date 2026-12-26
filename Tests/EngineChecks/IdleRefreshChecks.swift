import CryptoKit
import Darwin
import Foundation
import OrigamiEngine

/// The idle refresh (`IdleRefresh`) and the checksums it shares with `origami refresh` (`ModelRefresh.Reference`), on
/// small files: no bytes change, a request goes first, and nothing is written that is not known to be the file's.
func idleRefreshChecks() -> [(String, () throws -> Void)] {
    [
        ("idle_refresh_pass", idleRefreshPass),
        ("idle_refresh_gives_way", idleRefreshGivesWay),
        ("idle_refresh_mismatch_not_written", idleRefreshMismatchNotWritten),
        ("idle_refresh_crash_repaired", idleRefreshCrashRepaired),
        ("idle_refresh_read_back_fault", idleRefreshReadBackFault),
        ("idle_refresh_replaced_file", idleRefreshReplacedFile),
        ("idle_refresh_due", idleRefreshDue),
        ("idle_refresh_when_slow", idleRefreshWhenSlow),
        ("idle_refresh_only_slow_stretches", idleRefreshOnlySlowStretches),
        ("idle_refresh_drive_wide_spell", idleRefreshDriveWideSpell),
        ("idle_refresh_scan_interrupted", idleRefreshScanInterrupted),
        ("idle_refresh_gives_up", idleRefreshGivesUp),
        ("idle_refresh_state_of_3601", idleRefreshStateOf3601),
        ("idle_refresh_drive_leaves", idleRefreshDriveLeaves),
        ("idle_refresh_files_in_use", idleRefreshFilesInUse),
        ("model_refresh_reference_mismatch", modelRefreshReferenceMismatch),
    ]
}

private let slice: Int64 = 8 << 20
private func expect(_ value: @autoclosure () throws -> Bool, _ message: String) throws {
    if try !value() { throw EngineError("idle refresh: " + message) }
}
private func sha(_ url: URL) throws -> String { SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined() }
private func kept(_ file: URL) -> URL {
    file.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent(".\(file.lastPathComponent).origami-slice")
}
private func times(_ url: URL) throws -> (modified: timespec, changed: timespec) {
    var info = stat()
    guard stat(url.path, &info) == 0 else { throw EngineError("idle refresh: no \(url.path)") }
    return (info.st_mtimespec, info.st_ctimespec)
}
private func same(_ a: timespec, _ b: timespec) -> Bool { a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec }
/// Writes one byte's complement into `file` without a trace in its modification time, as failing flash would change it.
private func damage(_ file: URL, at offset: Int64) throws {
    let before = try times(file).modified
    let fd = open(file.path, O_RDWR)
    guard fd >= 0 else { throw EngineError("idle refresh: cannot open \(file.path)") }
    defer { close(fd) }
    var byte: UInt8 = 0
    var both = [before, before]
    guard pread(fd, &byte, 1, offset) == 1 else { throw EngineError("idle refresh: no byte to damage") }
    byte ^= 0xFF
    guard pwrite(fd, &byte, 1, offset) == 1, futimens(fd, &both) == 0 else { throw EngineError("idle refresh: damage failed") }
}

/// A model of two weight files (three slices, the last one short, and one) with 16 TB read from it, and a server that is
/// idle until told otherwise. Time is `now`, moved by hand. A stretch is one slice long, so the files have three (a@0, a@1
/// with a@2, b@0); how fast they read is `speeds`, on a drive that reads fresh data at 3,200 MB/s: all worn at first, and
/// fresh once rewritten.
private final class Fixture: @unchecked Sendable {
    let root: URL, folder: URL, data: URL, files: [URL]
    let gate = ServingGate()
    let digests: [String]
    var idle = true, busy = false
    /// How often the server was asked whether it is idle, and the time a request is there just then.
    var asked = 0, interruptAt = 0
    var now = Date(timeIntervalSince1970: 1_800_000_000)
    var hooks = IdleRefresh.Hooks()
    /// Every slice written: file name and offset.
    var written: [String] = []
    var events: [String] = []
    var onWrite: ((String, UnsafeMutableRawBufferPointer) -> Void)?
    static let worn = ["a.gguf@0": 650, "a.gguf@1": 1640, "b.gguf@0": 440]
    var speeds = worn, fresh = 3200
    /// Stretches a rewrite does not make fast.
    var stubborn: Set<String> = []
    /// Every timing (a stretch's place, or "control"), and whether the whole drive is slow at the one with this number.
    var timed: [String] = []
    var spell: (Int) -> Bool = { _ in false }

    init(_ name: String, read bytes: Double = 16e12) throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-idle-\(name)-\(UUID().uuidString)")
        folder = root.appendingPathComponent("model")
        data = root.appendingPathComponent("data")
        for url in [folder, data] { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true) }
        files = ["a.gguf", "b.gguf"].map { [folder] in folder.appendingPathComponent($0) }
        for (file, count) in zip(files, [Int(2 * slice) + 12_345, Int(slice)]) {
            var bytes = Data(count: count)
            bytes.withUnsafeMutableBytes { arc4random_buf($0.baseAddress!, count) }
            try bytes.write(to: file)
        }
        digests = try files.map(sha)
        LocalModelIdentity.stamps = data.appendingPathComponent("file-stamps.json")
        reads(bytes)
        hooks.write = { [unowned self] path, offset, bytes in
            let place = "\(URL(fileURLWithPath: path).lastPathComponent)@\(offset / slice)"
            written.append(place)
            if !stubborn.contains(place), speeds[place] != nil { speeds[place] = fresh }
            onWrite?(place, bytes)
        }
        hooks.stretch = slice
        hooks.speed = { [unowned self] path, offset in
            let place = path.map { "\(URL(fileURLWithPath: $0).lastPathComponent)@\(offset / slice)" }
            timed.append(place ?? "control")
            return min(spell(timed.count) ? 131 : .max, place.map { speeds[$0]! } ?? fresh)
        }
    }
    func reads(_ bytes: Double) {
        let reads = SlowDriveReads()
        reads.add(bytes: bytes, seconds: 1)
        DriveReadLog(data: data).record(folder, reads: reads, now: now)
    }
    func remove() {
        LocalModelIdentity.stamps = nil
        try? FileManager.default.removeItem(at: root)
    }
    /// A server's idle refresh, new as after a restart.
    func server() -> IdleRefresh {
        IdleRefresh(
            files: files, folder: folder, data: data,
            host: .init(
                idle: { [unowned self] in
                    gate.idle {
                        self.asked += 1
                        return self.idle && self.asked != self.interruptAt
                    }
                },
                whileIdle: { [unowned self] work in try gate.whileIdle({ self.idle }, work) }, busy: { [unowned self] _ in busy }),
            hooks: hooks, event: { [unowned self] in events.append($0) })
    }
    /// A turn after the server was quiet long enough.
    func turn(_ refresh: IdleRefresh) -> Double? {
        _ = refresh.turn(now: now)
        now += IdleRefresh.quietSeconds + 1
        return refresh.turn(now: now)
    }
    var line: String { IdleRefresh.line(folder, data: data, on: true) ?? "" }
    func intact() throws -> Bool { try files.map(sha) == digests }
    /// The bytes of all files: one full reading.
    static let size = Double(3 * slice + 12_345)
    static let whole = ["a.gguf@0", "a.gguf@1", "a.gguf@2", "b.gguf@0"]
}

/// A whole pass: every slice written once, the bytes, modification time and local identity the same after it and at the
/// worst moment of each slice (written, its time not yet put back), and a reader that has the file open still accepts it.
private func idleRefreshPass() throws {
    let f = try Fixture("pass")
    defer { f.remove() }
    let before = try f.files.map(times)
    let identities = f.files.map(LocalModelIdentity.file)
    let readers = try f.files.map { try ExactFile(url: $0) }
    var moved: [Int64] = []
    f.hooks.crash = { [unowned f] _, offset in
        if f.files.map(LocalModelIdentity.file) != identities { moved.append(offset) }
        return false
    }
    try expect(f.turn(f.server()) == 60, "the pass did not end: \(f.events) \(f.line)")
    try expect(f.written == Fixture.whole, "not every slice was written once: \(f.written)")
    try expect(try f.intact(), "the bytes changed")
    let after = try f.files.map(times)
    try expect(zip(before, after).allSatisfy { same($0.modified, $1.modified) }, "a modification time moved")
    try expect(zip(before, after).allSatisfy { !same($0.changed, $1.changed) }, "nothing was written, by the change times")
    try expect(moved.isEmpty, "the identity changed during the slices at \(moved)")
    try expect(f.files.map(LocalModelIdentity.file) == identities, "the identity changed")
    for reader in readers { try reader.validateIdentity() }
    try expect(f.files.allSatisfy { !FileManager.default.fileExists(atPath: kept($0).path) }, "a kept slice stayed")
    try expect(f.line.contains("3 of 3 parts read slowly") && f.line.contains("matches what it was on"), "the line: \(f.line)")
    try expect(
        try FileManager.default.contentsOfDirectory(atPath: f.folder.path).sorted() == ["a.gguf", "b.gguf"], "a file was left behind")
    let history = DriveReadLog.history(f.folder, data: f.data)
    try expect(history?.rewritten == true && history?.bytes == 0, "the count of bytes read did not start again")
    // An edit by anyone else is still refused by the reader.
    try damage(f.files[0], at: 0)
    do { try readers[0].validateIdentity() } catch { return }
    throw EngineError("idle refresh: a reader accepted a file another program wrote to")
}

/// A request that arrives during a slice's write ends the run after that slice, one that arrives just before the write
/// stops it, and a busy Mac holds it back; a restarted server goes on where it stopped, no slice twice.
private func idleRefreshGivesWay() throws {
    let f = try Fixture("way")
    defer { f.remove() }
    f.onWrite = { [unowned f] place, _ in f.idle = place != "a.gguf@0" }
    var server: IdleRefresh? = f.server()
    try expect(f.turn(server!) == 1 && f.written == ["a.gguf@0"], "it went on after a request arrived: \(f.written)")
    try expect(server!.turn(now: f.now) == 1 && f.written.count == 1, "it worked while a request ran")
    server = nil  // with its locks
    // Between the read and the write: nothing is written, and nothing kept.
    f.idle = true
    f.hooks.crash = { [unowned f] written, _ in
        if !written { f.idle = false }
        return false
    }
    _ = f.turn(f.server())
    try expect(f.written.count == 1, "it wrote although a request had arrived: \(f.written)")
    try expect(!FileManager.default.fileExists(atPath: kept(f.files[0]).path), "the slice not written stayed kept")
    f.hooks.crash = nil
    f.idle = true
    f.busy = true
    try expect(f.turn(f.server()) == 60 && f.written.count == 1, "it wrote while the Mac was busy")
    f.busy = false
    try expect(f.line.contains("continues while Origami is idle"), "the line: \(f.line)")
    try expect(f.turn(f.server()) == 60, "the pass did not end: \(f.events) \(f.line)")
    try expect(f.written == Fixture.whole, "a slice was left out or written twice: \(f.written)")
    try expect(try f.intact(), "the bytes changed")
}

/// Bytes that no longer match their checksum are not written back: the pass stops there and says so, and no later server
/// tries again until the files were refreshed or replaced.
private func idleRefreshMismatchNotWritten() throws {
    let f = try Fixture("mismatch")
    defer { f.remove() }
    f.onWrite = { [unowned f] _, _ in f.idle = false }
    _ = f.turn(f.server())
    f.idle = true
    f.onWrite = nil
    try damage(f.files[0], at: slice + 100)
    let damaged = try sha(f.files[0])
    try expect(f.turn(f.server()) == nil, "it did not stop at the damaged slice")
    try expect(f.written == ["a.gguf@0"] && (try sha(f.files[0])) == damaged, "the damaged slice was written: \(f.written)")
    try expect(f.line.contains("stopped on") && f.line.contains("no longer matches"), "the line: \(f.line)")
    try expect(!IdleRefresh.healthy(f.folder, data: f.data, on: true), "it says it is well")
    f.reads(40e12)
    f.now += 3 * 86_400
    try expect(f.turn(f.server()) == 60 && f.written.count == 1, "it tried again after a stop")
    IdleRefresh.refreshed(f.folder, data: f.data)
    try expect(IdleRefresh.healthy(f.folder, data: f.data, on: true), "a refresh did not end the stop")
}

/// A crash once the slice is kept, and one in the middle of its write with the file's bytes there garbled: the identity is
/// the same before anything is repaired, the next start puts the bytes back from the kept slice, and the pass goes on.
/// With the kept bytes damaged too, it says so instead of serving the file.
private func idleRefreshCrashRepaired() throws {
    let f = try Fixture("crash")
    defer { f.remove() }
    let identities = f.files.map(LocalModelIdentity.file)
    let before = try times(f.files[0])
    f.hooks.crash = { written, offset in !written && offset == 0 }
    try expect(f.turn(f.server()) == nil && f.written.isEmpty, "no crash before the write")
    try expect(try f.intact() && FileManager.default.fileExists(atPath: kept(f.files[0]).path), "no slice was kept before the write")
    try expect(try IdleRefresh.recover(f.files) && f.intact(), "a crash before the write was not cleared up")
    try expect(!FileManager.default.fileExists(atPath: kept(f.files[0]).path), "the kept slice stayed")

    f.hooks.crash = { written, offset in written && offset == slice }
    f.onWrite = { place, bytes in if place == "a.gguf@1" { memset(bytes.baseAddress! + 4096, 0, 65_536) } }
    try expect(f.turn(f.server()) == nil, "no crash during the write")
    try expect(try !f.intact(), "the write was not torn: the check shows nothing")
    try expect(!same(try times(f.files[0]).modified, before.modified), "the time did not move: the check shows nothing")
    try expect(f.files.map(LocalModelIdentity.file) == identities, "the identity changed with the crash")
    let sidecar = try Data(contentsOf: kept(f.files[0]))
    try damage(kept(f.files[0]), at: 5000)
    do {
        try IdleRefresh.recover(f.files)
        throw EngineError("idle refresh: a damaged file with a damaged kept slice was taken as whole")
    } catch let error as EngineError where error.code == "idle_refresh_damage" {}
    try sidecar.write(to: kept(f.files[0]))
    try expect(try IdleRefresh.recover(f.files) && f.intact(), "the torn slice was not repaired")
    try expect(same(try times(f.files[0]).modified, before.modified), "the modification time was not put back")
    try expect(f.files.map(LocalModelIdentity.file) == identities, "the identity changed with the repair")
    try expect(try !IdleRefresh.recover(f.files), "the repair left something to do")

    f.hooks.crash = nil
    f.onWrite = nil
    f.written = []
    f.speeds["a.gguf@1"] = 1640
    try expect(f.turn(f.server()) == 60 && f.intact(), "the pass did not go on: \(f.events) \(f.line)")
    try expect(f.written.suffix(2) == Fixture.whole.suffix(2), "not to its end: \(f.written)")
}

/// A drive that stores other bytes than it was given: found by the read-back, the pass stops, and the kept slice puts the
/// bytes back at the next start.
private func idleRefreshReadBackFault() throws {
    let f = try Fixture("fault")
    defer { f.remove() }
    f.onWrite = { place, bytes in if place == "a.gguf@1" { bytes[7] ^= 0xFF } }
    try expect(f.turn(f.server()) == nil && f.written == ["a.gguf@0", "a.gguf@1"], "it went on: \(f.written)")
    try expect(f.line.contains("did not read back as it was written"), "the line: \(f.line)")
    try expect(try !f.intact(), "the fault changed nothing: the check shows nothing")
    try expect(try IdleRefresh.recover(f.files) && f.intact(), "the next start did not repair it")
}

/// A file replaced halfway through (same size and modification time), and one another program wrote to: refused, not
/// written.
private func idleRefreshReplacedFile() throws {
    for edited in [false, true] {
        let f = try Fixture(edited ? "edited" : "replaced")
        defer { f.remove() }
        f.onWrite = { [unowned f] _, _ in f.idle = false }
        let refresh = f.server()
        _ = f.turn(refresh)
        f.idle = true
        f.onWrite = nil
        let file = f.files[0]
        var (modified, _) = try times(file)
        let other = f.root.appendingPathComponent("other")
        var bytes = try Data(contentsOf: file)
        if edited {
            // In the part done already: only the file's stat shows it.
            modified.tv_sec += 1
            try damage(file, at: 5)
        } else {
            bytes[5] ^= 1
            try bytes.write(to: other)
            guard rename(other.path, file.path) == 0 else { throw EngineError("idle refresh: the replacement failed") }
        }
        var both = [modified, modified]
        guard utimensat(AT_FDCWD, file.path, &both, 0) == 0 else { throw EngineError("idle refresh: no time set") }
        let now = try sha(file)
        try expect(f.turn(refresh) == nil && f.written == ["a.gguf@0"], "it wrote to a changed file: \(f.written)")
        try expect(try sha(file) == now, "the changed file was written")
        try expect(f.events.last?.contains("replaced or edited") == true, "the event: \(f.events)")
    }
}

/// Not off, not before the files were read in full 25 times, and at most once a day.
private func idleRefreshDue() throws {
    let f = try Fixture("due", read: 24 * Fixture.size)
    defer { f.remove() }
    let host = IdleRefresh.Host(idle: { true }, whileIdle: { _ in false }, busy: { _ in true })
    try expect(
        IdleRefresh.start(enabled: false, files: f.files, folder: f.folder, data: f.data, known: [], host: host, event: { _ in }) == nil,
        "it runs although it is off")
    try expect(f.turn(f.server()) == 60 && f.timed.isEmpty, "a hardly read model was scanned")
    f.reads(1.5 * Fixture.size)
    let refresh = f.server()
    try expect(refresh.turn(now: f.now) == 1 && f.timed.isEmpty, "it started at once, without a quiet time")
    try expect(f.turn(refresh) == 60 && f.written.count == 4, "it did not start after 25 readings")
    f.speeds = Fixture.worn
    f.reads(100 * Fixture.size)
    f.now += 20 * 3600
    try expect(f.turn(refresh) == 60 && f.turn(f.server()) == 60 && f.written.count == 4, "it ran twice in a day")
    f.now += 5 * 3600
    try expect(f.turn(refresh) == 60 && f.written.count == 8 && f.intact(), "it did not run the next day")
    // A scan that found nothing: counted from there, although the files' own count goes on.
    f.reads(26 * Fixture.size)
    f.now += 25 * 3600
    f.timed = []
    try expect(f.turn(refresh) == 60 && f.written.count == 8 && !f.timed.isEmpty, "it did not scan again")
    try expect(DriveReadLog.history(f.folder, data: f.data).map { $0.bytes > 0 } == true, "a scan started the count again")
    f.reads(24 * Fixture.size)
    f.now += 25 * 3600
    f.timed = []
    try expect(f.turn(refresh) == 60 && f.timed.isEmpty, "it scanned again after 24 readings")
}

/// Serving that notices slow reads has the files scanned long before 25 readings, but not before one, and the slow reading
/// from before the rewrite does not start the next scan a day later.
private func idleRefreshWhenSlow() throws {
    let f = try Fixture("slow", read: 0)
    defer { f.remove() }
    var clock = 0.0
    let reads = SlowDriveReads { clock }
    let log = DriveReadLog(data: f.data)
    /// `seconds` of reading at `rate`, counted by the server after a reply.
    func read(_ rate: Double, seconds: Int) {
        for _ in 0..<seconds {
            clock += 1
            reads.add(bytes: rate, seconds: 1)
        }
        log.record(f.folder, reads: reads, now: f.now)
    }
    func slowly(_ rate: Double) {
        for _ in 0..<5 {
            read(rate, seconds: 20)
            read(0.1 * rate, seconds: 20)
        }
    }
    slowly(Fixture.size / 200)
    try expect(DriveReadLog.history(f.folder, data: f.data)?.high == true, "the reading did not count as slow")
    try expect(f.turn(f.server()) == 60 && f.timed.isEmpty, "it started after half a reading")
    slowly(Fixture.size / 50)
    let host = IdleRefresh.Host(
        idle: { [unowned f] in f.gate.idle { f.idle } }, whileIdle: { [unowned f] work in try f.gate.whileIdle({ f.idle }, work) },
        busy: { _ in false }, rewritten: { reads.restart() })
    let refresh = IdleRefresh(files: f.files, folder: f.folder, data: f.data, host: host, hooks: f.hooks, event: { _ in })
    try expect(f.turn(refresh) == 60 && f.written == Fixture.whole, "a slow drive's files were not rewritten: \(f.written)")
    f.now += 25 * 3600
    f.timed = []
    read(Fixture.size / 50, seconds: 500)
    let after = DriveReadLog.history(f.folder, data: f.data)
    try expect(
        after?.high == false && abs((after?.bytes ?? 0) - 10 * Fixture.size) < 1000,
        "the count did not start again: \(String(describing: after))")
    try expect(f.turn(refresh) == 60 && f.timed.isEmpty && f.intact(), "it ran again although reading was fast")
}

/// Only the slow stretch is written: not one that is a little slower than fresh data, as data never read is. On a drive that
/// is slow with everything, fresh data too, nothing is.
private func idleRefreshOnlySlowStretches() throws {
    let f = try Fixture("only")
    defer { f.remove() }
    f.speeds = ["a.gguf@0": 2580, "a.gguf@1": 1640, "b.gguf@0": 3190]
    try expect(f.turn(f.server()) == 60 && f.written == ["a.gguf@1", "a.gguf@2"] && f.intact(), "written: \(f.written) \(f.events)")
    try expect(f.line.contains("1 of 3 parts read slowly") && !f.line.contains("stayed slow"), "the line: \(f.line)")
    let slow = try Fixture("uniform")
    defer { slow.remove() }
    slow.fresh = 110
    slow.speeds = ["a.gguf@0": 100, "a.gguf@1": 85, "b.gguf@0": 104]
    try expect(slow.turn(slow.server()) == 60 && slow.written.isEmpty, "a slow drive's files were rewritten: \(slow.written)")
    try expect(slow.line.contains("none of 3 parts read slowly"), "the line: \(slow.line)")
    try expect(DriveReadLog.history(slow.folder, data: slow.data)?.rewritten == false, "it says the files were rewritten")
}

/// The whole drive slow for a while: during the scan, during the judging (it waits, and goes on when that is over), and for so
/// long that it gives the pass up. Fast stretches are never written, a slow one once it can be told.
private func idleRefreshDriveWideSpell() throws {
    let healthy = ["a.gguf@0": 3190, "a.gguf@1": 3000, "b.gguf@0": 2580]
    // Timings: the scan 1 to 3, the control 4 to 6, then a@1 7, control 8.
    let f = try Fixture("spell")
    defer { f.remove() }
    f.speeds = healthy
    f.spell = { $0 == 2 || $0 == 3 || $0 == 7 || $0 == 8 }
    let refresh = f.server()
    try expect(f.turn(refresh) == 30 && f.written.isEmpty, "it did not wait: \(f.timed) \(f.events)")
    try expect(refresh.turn(now: f.now) == 60 && f.written.isEmpty && f.line.contains("none of 3"), "written: \(f.written) \(f.line)")

    let worn = try Fixture("wornspell")
    defer { worn.remove() }
    worn.speeds["a.gguf@0"] = 3190
    worn.speeds["b.gguf@0"] = 3190
    worn.spell = { $0 >= 4 }  // the control's first timings too: they must not pass for the drive's speed
    let waiting = worn.server()
    try expect(
        worn.turn(waiting) == 30 && waiting.turn(now: worn.now) == 60 && worn.written.isEmpty, "it did not wait longer: \(worn.timed)")
    worn.spell = { _ in false }
    try expect(waiting.turn(now: worn.now) == 60 && worn.written == ["a.gguf@1", "a.gguf@2"] && worn.intact(), "written: \(worn.written)")

    let long = try Fixture("longspell")
    defer { long.remove() }
    long.spell = { $0 >= 4 }
    let last = long.server()
    try expect(long.turn(last) == 30, "it did not wait")
    for turn in 2...10 { try expect(last.turn(now: long.now) == 30 * Double(turn), "turn \(turn): \(long.events)") }
    try expect(
        last.turn(now: long.now) == 60 && long.written.isEmpty && long.line.contains("could not be judged"), "the line: \(long.line)")
}

/// A request at any moment of a pass ends the work there; a restarted server goes on, times nothing twice that it had timed,
/// and the pass ends with the same stretches rewritten.
private func idleRefreshScanInterrupted() throws {
    for moment in stride(from: 3, through: 39, by: 4) {
        let f = try Fixture("interrupted")
        defer { f.remove() }
        f.speeds["a.gguf@0"] = 3190
        f.interruptAt = moment
        let first = f.turn(f.server())
        try expect(first == 1 || first == 60 && f.asked < moment, "it went on at question \(moment): \(f.timed)")
        if first == 1 { try expect(f.turn(f.server()) == 60, "it did not go on after question \(moment): \(f.events)") }
        try expect(f.timed.filter { $0 == "a.gguf@0" }.count == 1, "timed again after question \(moment): \(f.timed)")
        try expect(f.written == ["a.gguf@1", "a.gguf@2", "b.gguf@0"] && f.intact(), "question \(moment): \(f.written)")
    }
}

/// Where rewriting changes nothing it stops after two parts and says so; a single part that stays slow while others were
/// cured is tried twice in all.
private func idleRefreshGivesUp() throws {
    let f = try Fixture("nocure")
    defer { f.remove() }
    f.stubborn = Set(Fixture.whole)
    try expect(f.turn(f.server()) == nil && f.written == Fixture.whole.dropLast() && f.intact(), "written: \(f.written)")
    try expect(
        f.line.contains("rewriting does not cure this drive") && IdleRefresh.incurable(f.folder, data: f.data), "the line: \(f.line)")
    f.reads(40e12)
    f.now += 3 * 86_400
    try expect(f.turn(f.server()) == 60 && f.written.count == 3, "it tried again")

    let one = try Fixture("stubborn")
    defer { one.remove() }
    one.stubborn = ["b.gguf@0"]
    for day in 1...3 {
        try expect(one.turn(one.server()) == 60, "day \(day): \(one.events)")
        try expect(one.line.contains("1 stayed slow"), "day \(day), the line: \(one.line)")
        one.reads(40e12)
        one.now += 25 * 3600
    }
    try expect(one.written == Fixture.whole + ["b.gguf@0"] && one.intact(), "written: \(one.written)")
}

/// What 3.6.0.1 and 3.6.0.2 left in idle-refresh.json: a finished pass holds the next one back for a day, a stop stays, and a
/// pass half done, which rewrote everything, gives way to a scan. And they can read what this version writes.
private func idleRefreshStateOf3601() throws {
    let f = try Fixture("old")
    defer { f.remove() }
    let file = f.data.appendingPathComponent("idle-refresh.json")
    try expect(f.turn(f.server()) == 60, "no pass to take the state from")
    guard let all = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: [String: Any]], var old = all.values.first,
        let key = all.keys.first
    else { throw EngineError("idle refresh: the state is not a map of passes") }
    try expect(old["index"] is Int && old["offset"] is Int && old["files"] is [[String: Any]], "3.6.0.2 cannot read the state: \(old)")
    old["scan"] = nil
    func put(_ change: [String: Any]) throws {
        try JSONSerialization.data(withJSONObject: [key: old.merging(change) { $1 }]).write(to: file)
        f.speeds = Fixture.worn
        f.written = []
        f.reads(40e12)
    }
    try put([:])
    try expect(f.line.contains("last rewrote them on"), "the line: \(f.line)")
    try expect(f.turn(f.server()) == 60 && f.written.isEmpty, "it ran within a day of the old pass")
    f.now += 25 * 3600
    try put(["stopped": "the drive left", "stoppedAt": old["started"]!])
    try expect(f.turn(f.server()) == 60 && f.written.isEmpty && f.line.contains("the drive left"), "the stop was lost: \(f.line)")
    old["finished"] = nil
    try put(["index": 1, "offset": 0])
    f.speeds["a.gguf@0"] = 3190
    try expect(f.line.contains("is on"), "the line: \(f.line)")
    try expect(f.turn(f.server()) == 60 && f.written == Fixture.whole.suffix(3) && f.intact(), "no scan: \(f.written) \(f.events)")
}

/// The drive leaves in the middle of the timing: nothing is stopped, and the pass goes on once it is back. A pass that ended
/// without a verdict, the drive slow as a whole throughout, is due again a day later without any more reading.
private func idleRefreshDriveLeaves() throws {
    let f = try Fixture("leaves")
    defer { f.remove() }
    let away = f.root.appendingPathComponent("away")
    let speed = f.hooks.speed!
    f.hooks.speed = { [unowned f] path, offset in
        if f.timed.count == 1 { try? FileManager.default.moveItem(at: f.folder, to: away) }
        return speed(path, offset)
    }
    let refresh = f.server()
    try expect(f.turn(refresh) == 60 && f.timed.count == 2, "a drive that left ended the scan: \(f.events) \(f.line)")
    try expect(f.turn(refresh) == 60 && IdleRefresh.healthy(f.folder, data: f.data, on: true), "it stopped while the drive was away")
    try FileManager.default.moveItem(at: away, to: f.folder)
    try expect(f.turn(refresh) == 60 && f.written.count > 0 && f.intact(), "it did not go on: \(f.events) \(f.line)")
    try expect(f.line.contains("last timed them"), "the pass did not end: \(f.line)")

    let g = try Fixture("unclear")
    defer { g.remove() }
    g.spell = { _ in true }
    g.speeds = Fixture.worn.merging(["a.gguf@0": 3200]) { $1 }
    let slow = g.server()
    // Something read at speed once, so the control counts as slow.
    g.spell = { $0 > 1 }
    for _ in 0..<40 { _ = g.turn(slow) }
    try expect(g.written.isEmpty && g.line.contains("last timed them"), "no end without a verdict: \(g.events) \(g.line)")
    let timed = g.timed.count
    _ = g.turn(slow)
    try expect(g.timed.count == timed, "it tried again the same day")
    g.now += 25 * 3600
    g.spell = { _ in false }
    try expect(g.turn(slow) == 60 && !g.written.isEmpty && g.intact(), "it was not due the next day: \(g.line)")
}

/// Another Origami at the files (its lock) and any other process that has one open: nothing is written; and while a pass
/// is under way, `origami refresh` is refused.
private func idleRefreshFilesInUse() throws {
    let f = try Fixture("use")
    defer { f.remove() }
    let lock = try ModelRefresh.FileLocks([f.files[1]])
    try expect(f.turn(f.server()) == 60 && f.written.isEmpty, "it wrote to files another Origami holds")
    lock.release()
    let reader = Process()
    reader.executableURL = URL(fileURLWithPath: "/bin/sleep")
    reader.arguments = ["60"]
    reader.standardInput = try FileHandle(forReadingFrom: f.files[0])
    try reader.run()
    let refresh = f.server()
    let wait = f.turn(refresh)
    reader.terminate()
    reader.waitUntilExit()
    try expect(wait == 30 && f.written.isEmpty, "it wrote to a file another process has open")
    f.onWrite = { [unowned f] _, _ in f.idle = false }
    _ = f.turn(refresh)
    try expect(f.written.count == 1, "it did not go on once the file was free: \(f.events) \(f.line)")
    do {
        _ = try ModelRefresh.run(
            model: f.files[0], family: true, files: [f.files[0]], identity: { "same" },
            places: .init(data: f.data, prompts: f.data.appendingPathComponent("prompt-cache"), folders: []))
        throw EngineError("idle refresh: `origami refresh` ran during a pass")
    } catch let error as EngineError where error.code == "files_busy" {}
    f.idle = true
    f.onWrite = nil
    try expect(f.turn(refresh) == 60 && f.intact(), "the pass did not end: \(f.events) \(f.line)")
}

/// `origami refresh` compares each part with its checksum before it writes it: a part a drive returns wrong stays as it is
/// on the drive, and a file that is not what its download record lists is refused before anything is written.
private func modelRefreshReferenceMismatch() throws {
    let f = try Fixture("manual")
    defer { f.remove() }
    let places = ModelRefresh.Places(data: f.data, prompts: f.data.appendingPathComponent("prompt-cache"), folders: [])
    func refresh() throws {
        var hooks = ModelRefresh.Hooks()
        hooks.write = { path, offset, _ in f.written.append("\(URL(fileURLWithPath: path).lastPathComponent)@\(offset / slice)") }
        _ = try ModelRefresh.run(model: f.folder, family: false, files: f.files, identity: { "same" }, places: places, hooks: hooks)
    }
    func refused() throws {
        do { try refresh() } catch let error as EngineError where error.code == "refresh_reference_mismatch" { return }
        throw EngineError("idle refresh: a file that does not match was refreshed")
    }
    let record = f.folder.appendingPathComponent(".origami-download.json")
    let size = try f.files[1].resourceValues(forKeys: [.fileSizeKey]).fileSize!
    func list(_ sha: String) throws { try Data(#"{"files":{"b.gguf":{"size":\#(size),"sha256":"\#(sha)"}}}"#.utf8).write(to: record) }
    try list(String(repeating: "0", count: 64))
    try refused()
    try expect(f.written.isEmpty && ModelRefresh.unfinished(data: f.data) == nil, "something was written before the refusal")
    try list(f.digests[1])
    try refresh()
    let bases = ModelRefresh.bases(f.files, data: f.data)
    try expect(
        bases.count == 2 && bases[0].contains("what it was on") && bases[1].contains("its download record lists"), "the bases: \(bases)")
    try damage(f.files[1], at: 10)
    let damaged = try sha(f.files[1])
    f.written = []
    try refused()
    try expect(!f.written.contains("b.gguf@0") && (try sha(f.files[1])) == damaged, "the damaged part was written back")
}
