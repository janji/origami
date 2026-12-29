import Foundation
import Metal
import OrigamiEngine

private func memoryRequire(_ ok: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String) throws {
    if try !ok() { throw EngineError("hot copy from memory: " + message()) }
}

/// Records of 16 KiB whose bytes depend on the key; `memory` are the ones in memory, `reads` the ones read from the model.
private final class MemoryRecords: HotCopySource, @unchecked Sendable {
    let lock = NSLock()
    private var memory = Set<Int>(), read: [Int] = [], listed: (() -> Void)?
    var inMemory: Set<Int> {
        get { lock.withLock { memory } }
        set { lock.withLock { memory = newValue } }
    }
    var reads: [Int] { lock.withLock { read } }
    /// Runs once, right after the keeper listed what is in memory.
    func onListed(_ body: @escaping () -> Void) { lock.withLock { listed = body } }
    func fill(_ key: Int, _ into: UnsafeMutableRawPointer) {
        for at in 0..<16384 { into.storeBytes(of: UInt8(truncatingIfNeeded: key &* 31 &+ at &* 7 &+ 1), toByteOffset: at, as: UInt8.self) }
    }
    func hotCopyRecordBytes(_ key: Int) -> Int? { 16384 }
    func readHotCopyRecord(_ key: Int, into: UnsafeMutableRawPointer) throws {
        lock.withLock { read.append(key) }
        fill(key, into)
    }
    func hotCopyKeysInMemory() -> Set<Int> {
        let (keys, body) = lock.withLock { () -> (Set<Int>, (() -> Void)?) in
            defer { listed = nil }
            return (memory, listed)
        }
        body?()
        return keys
    }
    func copyHotCopyRecord(_ key: Int, into: UnsafeMutableRawPointer) -> Bool {
        guard inMemory.contains(key) else { return false }
        fill(key, into)
        return true
    }
    func check(_ copy: HotCopy?, holds keys: Set<Int>, _ what: String) throws {
        guard let copy else { throw EngineError("hot copy from memory: \(what): no copy") }
        try memoryRequire(Set(copy.keys) == keys, "\(what): holds \(copy.keys)")
        let (bytes, right) = (
            UnsafeMutableRawBufferPointer.allocate(byteCount: 16384, alignment: 16384),
            UnsafeMutableRawPointer.allocate(byteCount: 16384, alignment: 16384)
        )
        defer {
            bytes.deallocate()
            right.deallocate()
        }
        for key in keys {
            try copy.read(key, into: bytes)
            fill(key, right)
            try memoryRequire(memcmp(bytes.baseAddress!, right, 16384) == 0, "\(what): key \(key) read other bytes")
        }
    }
}

/// A record a token waited for enters the copy from memory with the hourly allowance spent and no read of the model; the
/// same ranking again writes nothing; one no token waited for, or evicted before it is written, waits, its slot unchanged.
func hotCopyDemandFromMemory() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-hot-memory-\(UUID().uuidString)")
    let allowance = HotCopyKeeper.swapBytesPerHour
    HotCopyKeeper.swapBytesPerHour = 0
    defer {
        HotCopyKeeper.swapBytesPerHour = allowance
        try? FileManager.default.removeItem(at: folder)
    }
    let source = MemoryRecords()
    let events = Events()
    let first: (uses: [Int: Int], misses: [Int: Int]) = ([0: 9, 1: 8, 2: 7], [0: 9, 1: 8, 2: 7])
    let keeper = HotCopyKeeper(
        source: source, identity: "fixture", copy: nil, counts: first,
        place: { _ in .folder(folder, drive: "fixture", budget: 3 * 16384, free: .max) }, attach: { _ in true }, idle: { true },
        withIdle: { work in
            try work()
            return true
        }, event: { events.add($0) })
    defer { keeper.stop(waiting: 3) }
    func settle(_ counts: (uses: [Int: Int], misses: [Int: Int])? = nil) throws {
        keeper.trigger(counts: counts)
        let end = Date().addingTimeInterval(10)
        repeat {
            guard Date() < end else { throw EngineError("hot copy from memory: the keeper never settled (\(keeper.report))") }
            Thread.sleep(forTimeInterval: 0.1)
        } while keeper.report["state"] as? String != "ready" || keeper.building
    }
    try settle()
    let built = source.reads
    try source.check(keeper.current, holds: [0, 1, 2], "built")

    // 3 was waited for and is in memory; 4 was waited for and is not.
    source.inMemory = [0, 3]
    let counts: (uses: [Int: Int], misses: [Int: Int]) = ([0: 9, 1: 1, 2: 2, 3: 50, 4: 40], [0: 9, 1: 1, 2: 2, 3: 50, 4: 40])
    try settle(counts)
    try memoryRequire(source.reads == built, "read \(source.reads.dropFirst(built.count)) from the model")
    try source.check(keeper.current, holds: [0, 2, 3], "swapped")
    try source.check(HotCopy.open(folder: folder, identity: "fixture", source: source), holds: [0, 2, 3], "reopened")
    try memoryRequire(
        keeper.report["swapped_today"] as? Int == 1 && keeper.report["backlog_records"] as? Int == 1
            && events.lines.last?.contains("of it from memory") == true, "report \(keeper.report), \(events.lines)")

    let index = try Data(contentsOf: folder.appendingPathComponent("index.json"))
    try settle(counts)
    try memoryRequire(keeper.report["swapped_today"] as? Int == 1, "the same record was written twice")
    // In memory, but no token ever waited for it: the allowance holds it back.
    source.inMemory = [5]
    try settle(([0: 9, 2: 2, 3: 50, 5: 900], [0: 0, 2: 0, 3: 50]))
    // Waited for and in memory when the swaps are chosen, evicted before its bytes are copied.
    source.inMemory = [4]
    source.onListed { source.inMemory = [] }
    try settle(counts)
    try memoryRequire(
        source.reads == built && keeper.report["swapped_today"] as? Int == 1
            && (try Data(contentsOf: folder.appendingPathComponent("index.json"))) == index,
        "a record not in memory changed the copy: \(keeper.current?.keys ?? [])")
    try source.check(keeper.current, holds: [0, 2, 3], "after an eviction")
}

private final class Events: @unchecked Sendable {
    private let lock = NSLock()
    private var all: [String] = []
    var lines: [String] { lock.withLock { all } }
    func add(_ line: String) { lock.withLock { all.append(line) } }
}

/// The expert cache gives a hot copy its verified records as the model's file has them, and only while it holds them.
func familyRecordsForTheCopyFromMemory() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-family-memory-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(try expertFixtureGGUF(in: folder)), device: device)
    let pool = try FamilyExperts(weights: weights, budget: 4 * (212_992 + 114_688))
    let e = weights.geometry.experts
    _ = try pool.fetch(layer: 1, experts: [0, 1], decode: true)
    let bytes = pool.hotCopyRecordBytes(e + 1)!
    let (memory, file) = (
        UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: 16384),
        UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: 16384)
    )
    defer {
        memory.deallocate()
        file.deallocate()
    }
    try memoryRequire(pool.hotCopyKeysInMemory() == [e, e + 1], "in memory: \(pool.hotCopyKeysInMemory())")
    let read = pool.counters.readBytes
    for key in [e, e + 1] {
        try pool.readHotCopyRecord(key, into: file)
        try memoryRequire(
            pool.copyHotCopyRecord(key, into: memory) && memcmp(memory, file, bytes) == 0, "record \(key) differs from the model's file")
    }
    try memoryRequire(
        !pool.copyHotCopyRecord(e + 2, into: memory) && !pool.copyHotCopyRecord(-1, into: memory) && pool.counters.readBytes == read,
        "a record not in memory was given")
    // The copies left no pin behind: the slots are still free to reuse.
    for _ in 0..<2 {
        _ = try pool.fetch(layer: 1, experts: [2, 3], decode: true)
        _ = try pool.fetch(layer: 2, experts: [0, 1], decode: true)
    }
    try memoryRequire(pool.evictionMirrorMismatch() == nil, pool.evictionMirrorMismatch() ?? "")
}

/// A copy that lent space, opened again at the next start with a size the drive has no room for: it serves as it is (same
/// file, no rebuild, no read of a record it holds), follows usage in place, never holds more than its size, and once
/// room returns reads only the records it lacks.
func hotCopyLentServesAsItIs() throws {
    let gb: UInt64 = 1_000_000_000
    func plan(lent: UInt64) -> HotCopyKeeper.Plan {
        HotCopyKeeper.plan(held: [1, 2, 3], heldBytes: 5 * gb, lent: lent, chosen: [4, 5, 6], budget: 3 * gb, size: { _ in gb })
    }
    try memoryRequire(plan(lent: 2 * gb) == .none, "a copy that lent space is rebuilt: \(plan(lent: 2 * gb))")
    try memoryRequire(plan(lent: 0) == .rebuild([4, 5, 6]), "a lowered size does not rebuild: \(plan(lent: 0))")

    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-hot-lent-\(UUID().uuidString)")
    let record: UInt64 = 16384
    final class Drive: @unchecked Sendable {
        private let lock = NSLock()
        private var now: (wanted: UInt64, room: UInt64) = (10, 0)
        var state: (wanted: UInt64, room: UInt64) {
            get { lock.withLock { now } }
            set { lock.withLock { now = newValue } }
        }
    }
    let drive = Drive()
    let keep = HotCopyKeeper.keepFreeSetting ?? 20 * gb
    DiskBudget.shared.freeForChecks = { _ in keep + drive.state.room * record }
    defer {
        DiskBudget.shared.freeForChecks = nil
        try? FileManager.default.removeItem(at: folder)
    }
    let source = MemoryRecords()
    let events = Events()
    var written: HotCopy? = try HotCopy.write(source: source, keys: Array(0..<10), folder: folder, identity: "fixture")
    let payload = written!.payload
    _ = try written!.giveBack(Array(5..<10))
    written = nil
    let before = source.reads.count
    guard let opened = HotCopy.open(folder: folder, identity: "fixture", source: source) else {
        throw EngineError("hot copy from memory: a copy that lent space did not open")
    }
    try source.check(opened, holds: Set(0..<5), "opened")
    /// Counts ranking `first` in this order, then every other key.
    func counts(_ first: [Int]) -> (uses: [Int: Int], misses: [Int: Int]) {
        (Dictionary(uniqueKeysWithValues: (0..<20).map { key in (key, first.firstIndex(of: key).map { 1000 >> $0 } ?? 0) }), [:])
    }
    let keeper = HotCopyKeeper(
        source: source, identity: "fixture", copy: opened, counts: counts([3, 4, 5, 6, 7]),
        place: { heldHere in
            let (wanted, room) = drive.state
            let free = keep + room * record
            let budget = HotCopyRefreshPlan.capacity(wanted: wanted * record, held: heldHere(folder), free: free, reserve: keep) ?? 0
            return .folder(folder, drive: "fixture", budget: budget, free: free)
        }, attach: { _ in true }, idle: { true }, event: { events.add($0) })
    defer { keeper.stop(waiting: 3) }
    func settle(_ counts: (uses: [Int: Int], misses: [Int: Int])? = nil) throws {
        keeper.trigger(counts: counts)
        let end = Date().addingTimeInterval(10)
        repeat {
            guard Date() < end else { throw EngineError("hot copy from memory: the keeper never settled (\(keeper.report))") }
            Thread.sleep(forTimeInterval: 0.1)
        } while keeper.report["state"] as? String != "ready" || keeper.building
    }
    func same(_ keys: Set<Int>, reads: [Int], _ what: String) throws {
        try source.check(keeper.current, holds: keys, what)
        try memoryRequire(
            keeper.current === opened && keeper.current?.payload == payload && Array(source.reads.dropFirst(before)).sorted() == reads
                && keeper.report["build_reason"] is NSNull,
            "\(what): read \(source.reads.dropFirst(before)), \(events.lines)")
    }
    try settle()
    try same([3, 4, 5, 6, 7], reads: [5, 6, 7], "no room, the ranking moved")
    // A size lowered to what it holds: the room on the drive fills no slot beyond that size.
    drive.state = (5, 2)
    try settle(counts([3, 4, 5, 8, 9]))
    try same([3, 4, 5, 8, 9], reads: [5, 6, 7, 8, 9], "a size of five records")
    drive.state = (10, 5)
    try settle(counts([3, 4, 5, 8, 9, 10, 11, 12, 13, 14]))
    try same([3, 4, 5, 8, 9, 10, 11, 12, 13, 14], reads: Array(5..<15), "room returned")
    try source.check(HotCopy.open(folder: folder, identity: "fixture", source: source), holds: Set([3, 4, 5] + (8..<15)), "reopened")
}
