import Foundation
import Metal
import OrigamiEngine

/// Decode guesses the next layer while a layer's records are still read (`fetch`'s `reading`): the guess's reads start
/// only after the demand reads on their drive, a guess the fetch itself waits for may land inside it, and every slot
/// holds its record's bytes.
func familyGuessDuringFetch() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Guess during a fetch: " + what) } }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-guess-during-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: folder) }
    let weights = try FamilyWeights(gguf: GGUFSource(try expertFixtureGGUF(in: folder)), device: device)
    let pool = try FamilyExperts(weights: weights, budget: 8 * (212_992 + 114_688))
    func bytes(_ layer: Int, _ experts: [Int], _ slots: [FamilyExperts.Slot]) throws {
        let record = pool.bank(layer)!.bytes.reduce(0, +)
        for (expert, slot) in zip(experts, slots) {
            var expected = [UInt8](repeating: 0, count: record)
            try expected.withUnsafeMutableBytes { try pool.readRecord(layer: layer, expert: expert, into: $0.baseAddress!) }
            let same = expected.withUnsafeBytes { memcmp($0.baseAddress!, slot.buffer.contents() + slot.offsets[0], record) == 0 }
            try require(same, "layer \(layer) expert \(expert) has other bytes")
        }
    }
    final class Events: @unchecked Sendable {
        let lock = NSLock()
        let guess = DispatchSemaphore(value: 0), demand = DispatchSemaphore(value: 0)
        var began: [Int] = []
        func snapshot() -> [Int] { lock.withLock { began } }
    }
    let events = Events()
    // Keys are layer * 4 + expert. The first guess (key 5) is held until the fetch that wants it is reading.
    pool.backgroundProbe = { key in
        events.lock.withLock { events.began.append(key) }
        if key == 5 { events.guess.wait() }
    }
    pool.readProbe = { _, _ in events.demand.wait() }
    for _ in 0..<3 { events.demand.signal() }
    _ = try pool.fetch(layer: 1, experts: [0], decode: true)
    pool.prefetch(layer: 1, experts: [1])
    var early: [Int] = []
    var calls = 0
    let slots = try pool.fetch(
        layer: 1, experts: [0, 1, 2], decode: true,
        reading: {
            calls += 1
            for _ in 0..<3 { events.guess.signal() }
            // The held guess ends (the demand record's three reads stay), so the guess below lands it although this fetch
            // waits for it.
            let limit = Date().addingTimeInterval(5)
            while pool.pendingReads > 3, Date() < limit { usleep(1_000) }
            pool.prefetch(layer: 2, experts: [0, 1])
            usleep(20_000)
            early = events.snapshot().filter { $0 >= 8 }
            for _ in 0..<3 { events.demand.signal() }
        })
    try require(calls == 1, "called \(calls) times")
    try require(early.isEmpty, "guesses \(early) began beside a demand read")
    try bytes(1, [0, 1, 2], slots)
    pool.readProbe = nil
    let next = try pool.fetch(layer: 2, experts: [0, 1], decode: true)
    try bytes(2, [0, 1], next)
    try require(
        pool.counters.prefetches == 3 && pool.counters.prefetchUsed == 3 && pool.counters.misses == 2,
        "\(pool.counters.prefetches) guessed, \(pool.counters.prefetchUsed) used, \(pool.counters.misses) misses")
    // Nothing to read: not called, the caller guesses once its experts are committed.
    _ = try pool.fetch(layer: 2, experts: [0, 1], decode: true, reading: { calls += 1 })
    try require(calls == 1, "called with every record in memory")
}
