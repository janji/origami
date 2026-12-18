import Foundation
import Metal
import OrigamiEngine

/// ROADMAP W18: a cut takes the memory, not only the budget. On the synthetic model, inside one request's autorelease
/// pool (production's serving thread drains its pool only when the request ends), the governor lowers the budget in
/// the middle of a reply: within one token the slabs Metal still owns (`wiring.ownedBytes`) fall to what the cache holds
/// and the cache to its new limit, and while the pools reshuffle under that limit, owned bytes never pass it.
func familyCutMemoryLeaves(_ family: ModelFamily) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let name = family == .glm ? "glm" : "deepseek"
    func require(_ condition: Bool, _ what: String) throws {
        if !condition { throw EngineError("synthetic \(name) cut memory: " + what) }
    }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-cut-memory-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let saved = (FamilyExperts.slabBytes, FamilySlabStorage.wire, FamilySlabStorage.unwire)
    defer { (FamilyExperts.slabBytes, FamilySlabStorage.wire, FamilySlabStorage.unwire) = saved }
    FamilyExperts.slabBytes = 1  // a slab a slot: every slot past a limit is a slab to give back
    FamilySlabStorage.unwire = { _, _ in true }
    let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(family, in: folder)), device: device)
    let vocab = weights.geometry.vocab
    let ledger = try MemoryLedger(ceiling: 64 << 30, transientMargin: 1, availableFloor: 1, budgetMode: .explicit)
    try autoreleasepool {
        let model = try makeFamilyModel(weights, expertBudget: nil, memoryLimit: 64 << 30, context: 1_024, ledger: ledger) { _ in }
        let runner = model as! FamilyRunner
        let experts = runner.experts!
        var peak = 0
        // The largest owned bytes any new slab makes, the slab itself included (no real pages are wired).
        FamilySlabStorage.wire = { _, length in
            peak = max(peak, experts.wiring.ownedBytes + length)
            return true
        }
        var token = 7
        func decode(_ count: Int) throws {
            for _ in 0..<count {
                let logits = try model.forward([token])
                token = logits.indices.max { logits[$0] < logits[$1] || logits[$0] == logits[$1] && $0 > $1 }!
            }
        }
        func pools() -> [Int] { weights.geometry.moeLayers.map { experts.slots(layer: $0) } }
        // One request: a prompt, then a reply long enough to fill the cache. No autorelease pool of its own.
        try runner.beginPrefill()
        _ = try model.forward((0..<48).map { ($0 * 37 + 5) % vocab })
        runner.beginDecode()
        try decode(24)
        let full = experts.residentBytes
        try require(full > 2 * Int(experts.leastAllocatedBytes), "the reply filled only \(full) bytes of slabs")
        try require(experts.wiring.ownedBytes == full, "before any cut, Metal owns \(experts.wiring.ownedBytes) of \(full)")
        // The governor's cut, on its own thread, while the request runs: about half the cache's room goes.
        ledger.setUsable(ledger.reservedBytes - UInt64(full / 2))
        let governor = Thread { _ = runner.trimExperts(idle: false) }
        governor.start()
        while !governor.isFinished { usleep(100) }
        try decode(1)
        let limit = max(experts.budget, experts.leastAllocatedBytes)
        let owned = experts.wiring.ownedBytes
        try require(experts.budget < UInt64(full), "the cut did not lower the budget (\(experts.budget) of \(full))")
        try require(
            UInt64(experts.residentBytes) <= limit,
            "one token after the cut the cache holds \(experts.residentBytes) bytes over its limit \(limit)")
        try require(
            owned == experts.residentBytes,
            "one token after the cut Metal still owns \(owned - experts.residentBytes) bytes of retired slabs "
                + "(\(owned) owned, \(experts.residentBytes) in the cache, limit \(limit))")
        // The pools reshuffle under the cut's limit, at request boundaries and as the reply's experts change.
        peak = 0
        let before = pools()
        for turn in 0..<6 {
            runner.fitExperts()
            try runner.beginPrefill()
            _ = try model.forward((0..<(9 + turn)).map { ($0 * 53 + turn * 11 + token) % vocab })
            runner.beginDecode()
            try decode(16)
            try require(
                experts.wiring.ownedBytes == experts.residentBytes,
                "turn \(turn): Metal owns \(experts.wiring.ownedBytes - experts.residentBytes) bytes the cache retired")
        }
        try require(pools() != before, "the pools never reshuffled (\(before))")
        try require(
            UInt64(peak) <= max(experts.budget, experts.leastAllocatedBytes),
            "owned bytes peaked at \(peak) across the reshuffle, over the limit \(experts.budget)")
        runner.experts.waitForReads()
    }
}

/// W18, the third suspect: a cut that reaches the pool while a guessed read hangs (`applyLimits` waits out the read's
/// bound and keeps the pool's size) applies at the next MoE layer once the read has returned, not at the next budget
/// change. The budget the cut set must not be left recorded with the slots of the old one.
func familyCutAfterHungGuess() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    func require(_ condition: Bool, _ what: String) throws {
        if !condition { throw EngineError("synthetic cut after a hung guess: " + what) }
    }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-cut-hung-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let saved = (FamilyExperts.slabBytes, ExpertReadStall.floor)
    defer { (FamilyExperts.slabBytes, ExpertReadStall.floor) = saved }
    FamilyExperts.slabBytes = 1
    let weights = try FamilyWeights(gguf: GGUFSource(try syntheticFamilyGGUF(.deepseek, in: folder)), device: device)
    let routed = weights.gguf.tensors.values.filter { $0.name.contains("_exps.") }.reduce(0) { $0 + Int($1.length) }
    let ledger = try MemoryLedger(ceiling: 64 << 30, transientMargin: 1, availableFloor: 1, budgetMode: .explicit)
    let gate = DispatchGroup()
    gate.enter()
    let entered = DispatchSemaphore(value: 0)
    // Whatever fails below, the hung read returns.
    var open = false
    defer { if !open { gate.leave() } }
    try autoreleasepool {
        let model = try makeFamilyModel(
            weights, expertBudget: UInt64(routed / 2), memoryLimit: 64 << 30, context: 1_024, ledger: ledger
        ) { _ in }
        let runner = model as! FamilyRunner
        let experts = runner.experts!
        runner.guessesNext = false
        experts.adaptiveGuesses = false
        try runner.beginPrefill()
        _ = try model.forward((0..<24).map { ($0 * 37 + 5) % weights.geometry.vocab })
        runner.beginDecode()
        _ = try model.forward([7])
        let layer = weights.geometry.moeLayers[0]
        let missing = Array((0..<weights.geometry.experts).filter { !experts.resident(layer: layer).contains($0) }.prefix(2))
        try require(!missing.isEmpty, "every expert of layer \(layer) is resident")
        experts.backgroundProbe = { _ in
            entered.signal()
            gate.wait()
        }
        ExpertReadStall.floor = 0.2
        experts.prefetch(layer: layer, experts: missing)
        try require(entered.wait(timeout: .now() + 5) == .success, "the guess's read did not begin")
        let full = experts.residentBytes
        ledger.setUsable(ledger.reservedBytes - UInt64(full / 2))
        _ = runner.trimExperts(idle: false)
        runner.fitIfTrimmed()  // a MoE layer: the read's bound passes and the pool keeps its size
        try require(experts.residentBytes == full, "the cut applied over a hung guess")
        open = true
        gate.leave()
        experts.waitForReads()
        runner.fitIfTrimmed()  // the next MoE layer, the read returned
        let limit = max(experts.budget, experts.leastAllocatedBytes)
        try require(
            UInt64(experts.residentBytes) <= limit,
            "a cut that met a hung guess never applied: the cache holds \(experts.residentBytes) bytes, its limit is \(limit)")
    }
}

/// W18's check on Qwen's cache (`ExpertCache`, `ExpertSlotCore.retireSlabsLocked`), inside one request's autorelease
/// pool: records read and pinned as decode does, one still pinned by running GPU work when the governor cuts. Once that
/// work ends and the next boundary retries the trim, the charged slab bytes (which follow the Metal buffers) are the
/// cache's, within its new limit.
func expertCacheCutMemoryLeaves() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "Metal unavailable") }
    func require(_ condition: Bool, _ what: String) throws {
        if !condition { throw EngineError("Qwen cut memory: " + what) }
    }
    let ledger = try MemoryLedger(ceiling: 64_000_000_000, transientMargin: 1_000_000)
    let slab = UInt64(8 * PackStore.expertBytes)
    let full = ledger.maximumUsableBytes
    let others = full - 8 * slab
    let fixed = try ledger.reserve(bytes: others, category: "fixture-phase-owners")
    defer { try? ledger.release(fixed) }
    try autoreleasepool {
        let cache = try ExpertCache(device: device, ledger: ledger, byteLimit: 8 * slab, slotsPerSlab: 8, maximumByteLimit: 8 * slab)
        var tickets: [ExpertTicket] = []
        for expert in 0..<64 {
            let acquired = try cache.acquire(ExpertKey(layer: expert / 16, expert: expert % 16))
            let buffer = try cache.beginRead(acquired.ticket)
            buffer.bytes[0] = UInt8(expert)
            try require(cache.completeRead(acquired.ticket, verified: true), "record \(expert) did not verify")
            tickets.append(acquired.ticket)
        }
        for ticket in tickets {
            _ = try cache.pin(ticket)
            try cache.unpinAfterGPUCompletion(ticket)
        }
        try require(ledger.reservedBytes == full, "filled: \(ledger.reservedBytes - others) charged of \(8 * slab)")
        // GPU work still runs on the last record when the governor cuts the budget in half.
        var running: ExpertBuffer? = try cache.pin(tickets[63])
        ledger.setUsable(others + 4 * slab)
        _ = try cache.trimToBudget(minimumBytes: 0)
        try cache.unpinAfterGPUCompletion(tickets[63])
        withExtendedLifetime(running) {}
        running = nil
        cache.completePendingTrim()
        let allocated = cache.snapshot().allocatedBytes
        try require(allocated <= 4 * slab, "one boundary after the cut the cache holds \(allocated / slab) slabs, not 4")
        try require(
            ledger.reservedBytes - others == allocated,
            "Metal still owns \((ledger.reservedBytes - others - allocated) / slab) retired slabs one boundary after the cut")
    }
    try require(ledger.reservedBytes == others, "the cache's slabs stayed charged after it went")
}
