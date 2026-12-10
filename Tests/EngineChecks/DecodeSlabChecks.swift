import Dispatch
import Foundation
import Metal
import OrigamiEngine

/// The ledger of the checks that prepare slabs. Preparation stops at the ledger's available-memory floor by design
/// (`ExpertCache.prepareSlabs`), so on a host already near it (another app's model wired in memory) they would prove
/// nothing and fail: reported as skipped then, with the numbers.
private func slabLedger() throws -> MemoryLedger {
    let ledger = try MemoryLedger(ceiling: 16_000_000_000, transientMargin: 1_000_000_000)
    let available = availableMemoryBytes()
    guard available >= ledger.availableFloorBytes + 1_073_741_824 else {
        throw FixtureUnavailable(
            description: "this Mac has \(available >> 20) MiB available, under the \(ledger.availableFloorBytes >> 20) MiB floor"
                + " slab preparation keeps plus 1 GiB for the fixture's slabs")
    }
    return ledger
}
private func warmRequire(_ value: @autoclosure () throws -> Bool, _ message: String) throws {
    guard try value() else { throw EngineError(message) }
}
/// Counts fixture expert reads and how many overlap, so a check can prove slab preparation read nothing.
private final class WarmReaderState: @unchecked Sendable {
    private let lock = NSLock()
    private var active = 0, calls = 0, maximum = 0
    func begin() {
        lock.lock()
        active += 1
        calls += 1
        maximum = max(maximum, active)
        lock.unlock()
    }
    func end() {
        lock.lock()
        active -= 1
        lock.unlock()
    }
    func value() -> (active: Int, calls: Int, maximum: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (active, calls, maximum)
    }
}
func decodeSlabPreparationConfigurationAndAdmission() throws {
    let source = CheckFixtures.file("config/prefill-layer-command-8192.json")
    let original = try JSONSerialization.jsonObject(with: Data(contentsOf: source)) as! [String: Any]
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("origami-last-prompt-warm-" + UUID().uuidString + ".json")
    defer { try? FileManager.default.removeItem(at: url) }
    func load(_ value: Any?) throws -> RuntimeConfiguration {
        var object = original
        var execution = object["execution"] as! [String: Any]
        execution["preallocate_decode_slabs"] = value
        object["execution"] = execution
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        return try RuntimeConfiguration.load(url)
    }
    let off = try load(nil)
    let on = try load(true)
    let before = try off.memoryAdmission()
    let after = try on.memoryAdmission()
    try warmRequire(
        !off.experts.preallocateDecodeSlabs && on.experts.preallocateDecodeSlabs
            && off.experts.decodeSlabOwnerBytes == 0 && on.experts.decodeSlabOwnerBytes == 16_384
            && after.nonGeometryOwnerBytes == before.nonGeometryOwnerBytes + 16_384
            && after.coldFixedBytes == before.coldFixedBytes + 16_384
            && after.coldTotalBytes == before.coldTotalBytes + 16_384
            && after.noFrontierFixedBytes == before.noFrontierFixedBytes + 16_384
            && after.fullFrontierFixedBytes == before.fullFrontierFixedBytes + 16_384
            && after.shortFixedBytes == before.shortFixedBytes + 16_384,
        "Slab receipt owner was omitted or double charged across live phases")
    let remaining = min(
        before.usableBytes - before.coldTotalBytes,
        before.usableBytes - before.lentArenaFixedBytes - UInt64(before.configuredSlots * PackStore.expertBytes))
    _ = try off.memoryAdmission(additionalOwnerBytes: remaining)
    var overfullRefused = false
    do { _ = try on.memoryAdmission(additionalOwnerBytes: remaining) } catch is EngineError { overfullRefused = true }
    try warmRequire(overfullRefused, "Slab receipt metadata spent the complete admission margin")
    for value in [1, "true"] as [Any] {
        var refused = false
        do { _ = try load(value) } catch { refused = true }
        try warmRequire(refused, "Non-Boolean slab configuration was admitted")
    }
}

func decodeSlabPreparationPreservesDemandAndCancellation() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("Metal unavailable") }
    let ledger = try slabLedger()
    let readers = WarmReaderState()
    try autoreleasepool {
        let config = ExpertExecutionConfiguration(
            mode: .slabPackedPreferred,
            cacheSlots: 16, slotsPerSlab: 8, demandWindow: 8, readConcurrency: 4,
            prefillCacheSlots: 8, preallocateDecodeSlabs: true)
        let engine = try ExpertExecution(device: device, ledger: ledger, configuration: config, packedAvailable: { false }) { _, _, bytes in
            readers.begin()
            defer { readers.end() }
            bytes.initializeMemory(as: UInt8.self, repeating: 0xA7)
        }
        try engine.beginSequence()
        let window = try engine.makeWindow(layer: 0, experts: [0])
        try window.consume(expert: 0) { bytes in
            try warmRequire(bytes.bytes.allSatisfy { $0 == 0xA7 }, "Fixture read changed")
        }
        try engine.beginDecodePhase()
        let before = engine.snapshot()
        let calls = readers.value().calls
        var cancelled = false
        do { try engine.prepareDecodeSlabs(shouldContinue: { false }) } catch is IOOperationCancelled { cancelled = true }
        try warmRequire(
            cancelled && engine.snapshot().decodeSlabPreparation == nil
                && engine.snapshot().cache.allocatedBytes == before.cache.allocatedBytes,
            "Cancelled slab preparation grew cache or claimed completion")
        try engine.prepareDecodeSlabs(shouldContinue: { true })
        let after = engine.snapshot()
        let receipt = after.decodeSlabPreparation!
        try warmRequire(
            receipt.transitions == 1 && receipt.lastTargetBytes == UInt64(16 * PackStore.expertBytes)
                && receipt.lastCoveredBytes == receipt.lastTargetBytes && receipt.seconds >= 0
                && receipt.physicalHighWater > 0 && receipt.minimumHeadroom >= 3 * 1024 * 1024 * 1024
                && after.cache.allocatedBytes == receipt.lastTargetBytes && readers.value().calls == calls
                && after.cache.hits == before.cache.hits && after.cache.misses == before.cache.misses
                && after.cache.evictions == before.cache.evictions && after.windows == before.windows,
            "Slab preparation omitted capacity, readers or admission/path evidence")
        let reused = try engine.makeWindow(layer: 0, experts: [0])
        try reused.consume(expert: 0) { bytes in
            try warmRequire(bytes.bytes.allSatisfy { $0 == 0xA7 }, "Preserving slab touch changed expert bytes")
        }
        try warmRequire(readers.value().calls == calls, "Slab preparation displaced a resident expert")
        try engine.finishSequence()
    }
    try warmRequire(
        ledger.snapshot().reserved == 0 && readers.value().active == 0,
        "Slab preparation escaped a charged owner or writer")
}

/// `wire_decode_slabs`: boolean, requires slab preallocation, adds no admitted bytes, and its
/// whole-execution path proof is absent when off and present (fallbacks zero) when on.
func decodeSlabWiringConfigurationAndReporting() throws {
    let source = CheckFixtures.file("config/prefill-layer-command-8192.json")
    let original = try JSONSerialization.jsonObject(with: Data(contentsOf: source)) as! [String: Any]
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("origami-slab-wire-" + UUID().uuidString + ".json")
    defer { try? FileManager.default.removeItem(at: url) }
    func load(preallocate: Any?, wire: Any?) throws -> RuntimeConfiguration {
        var object = original
        var execution = object["execution"] as! [String: Any]
        execution["preallocate_decode_slabs"] = preallocate
        execution["wire_decode_slabs"] = wire
        object["execution"] = execution
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        return try RuntimeConfiguration.load(url)
    }
    let off = try load(preallocate: true, wire: nil)
    let explicitOff = try load(preallocate: true, wire: false)
    let on = try load(preallocate: true, wire: true)
    try warmRequire(
        !off.experts.wireDecodeSlabs && !explicitOff.experts.wireDecodeSlabs && on.experts.wireDecodeSlabs,
        "wire_decode_slabs was not honoured")
    let before = try off.memoryAdmission()
    let after = try on.memoryAdmission()
    try warmRequire(
        after.coldTotalBytes == before.coldTotalBytes && after.nonGeometryOwnerBytes == before.nonGeometryOwnerBytes
            && after.shortFixedBytes == before.shortFixedBytes && after.fullFrontierFixedBytes == before.fullFrontierFixedBytes,
        "Slab wiring changed admitted bytes")
    let sorted = JSONEncoder()
    sorted.outputFormatting = .sortedKeys
    try warmRequire(
        try sorted.encode(off.experts) == sorted.encode(on.experts),
        "Slab wiring changed the coded expert configuration")
    for (preallocate, wire) in [(false, true), (true, 1), (true, "true")] as [(Any, Any)] {
        var refused = false
        do { _ = try load(preallocate: preallocate, wire: wire) } catch is EngineError { refused = true }
        try warmRequire(refused, "Invalid wire_decode_slabs configuration was admitted")
    }
}

/// Wiring replaces the preserving touch without changing expert bytes, reads or cache policy;
/// every slab is wired exactly once (a repeated preparation re-wires nothing), fallbacks stay zero,
/// and releasing the cache returns every charged byte.
func decodeSlabWiringPreservesBytesAndCounts() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("Metal unavailable") }
    let ledger = try slabLedger()
    let readers = WarmReaderState()
    try autoreleasepool {
        var config = ExpertExecutionConfiguration(
            mode: .slabPackedPreferred,
            cacheSlots: 16, slotsPerSlab: 8, demandWindow: 8, readConcurrency: 4,
            prefillCacheSlots: 8, preallocateDecodeSlabs: true)
        config.wireDecodeSlabs = true
        let engine = try ExpertExecution(device: device, ledger: ledger, configuration: config, packedAvailable: { false }) { _, _, bytes in
            readers.begin()
            defer { readers.end() }
            bytes.initializeMemory(as: UInt8.self, repeating: 0x5C)
        }
        try engine.beginSequence()
        let window = try engine.makeWindow(layer: 0, experts: [0])
        try window.consume(expert: 0) { bytes in
            try warmRequire(bytes.bytes.allSatisfy { $0 == 0x5C }, "Fixture read changed")
        }
        try engine.beginDecodePhase()
        let before = engine.snapshot()
        let calls = readers.value().calls
        try engine.prepareDecodeSlabs(shouldContinue: { true })
        let page = UInt64(getpagesize())
        let target = UInt64(16 * PackStore.expertBytes)
        let receipt = engine.snapshot().decodeSlabPreparation!
        try warmRequire(
            receipt.transitions == 1 && receipt.lastCoveredBytes == target
                && receipt.slabsWired == 2 && receipt.pagesWired == target / page
                && receipt.lastWiredBytes == target && receipt.wireFallbacks == 0,
            "Slab wiring omitted a slab or fell back: \(receipt)")
        try engine.prepareDecodeSlabs(shouldContinue: { true })
        let again = engine.snapshot()
        let repeated = again.decodeSlabPreparation!
        try warmRequire(
            repeated.transitions == 2 && repeated.slabsWired == 2 && repeated.pagesWired == target / page
                && repeated.lastWiredBytes == target && repeated.wireFallbacks == 0,
            "A repeated preparation re-wired or dropped a wired slab: \(repeated)")
        try warmRequire(
            readers.value().calls == calls && again.cache.hits == before.cache.hits
                && again.cache.misses == before.cache.misses && again.cache.evictions == before.cache.evictions
                && again.cache.allocatedBytes == target, "Slab wiring changed reads or cache policy")
        let reused = try engine.makeWindow(layer: 0, experts: [0])
        try reused.consume(expert: 0) { bytes in
            try warmRequire(bytes.bytes.allSatisfy { $0 == 0x5C }, "Slab wiring changed expert bytes")
        }
        try warmRequire(readers.value().calls == calls, "Slab wiring displaced a resident expert")
        try engine.finishSequence()
    }
    try warmRequire(
        ledger.snapshot().reserved == 0 && readers.value().active == 0,
        "Slab wiring escaped a charged owner or writer")
}

/// `qwen_size_classes_wire_fallbacks`: 3.1.8.2 stopped production at its first reply: with several slot size classes,
/// slabs macOS would not lock were counted at the full size, and the wired bytes went below zero
/// (`ExpertExecution.prepareDecodeSlabs`, fixed in 3.1.8.3). A small expert geometry (12 layers x 16 experts) makes the
/// classes affordable: GGUF layers of three record sizes (Q2_0, IQ3_S, Q4_0) in three slot classes, slabs prepared and
/// wired with every lock refused (RLIMIT_MEMLOCK 0), then allowed. No trap; wired bytes are the covered bytes less the
/// fallback slabs' own; records read back unchanged, with no read and no cache change. The real config's geometry is
/// the one the expert cache uses by default (48 x 512).
func qwenSizeClassesWireFallbacks() throws {
    let config = try Data(contentsOf: CheckFixtures.file("models/mlx-community-4bit/config.json"))
    try ModelContract.validate(config: config)
    let root = try JSONSerialization.jsonObject(with: config) as! [String: Any]
    let text = root["text_config"] as? [String: Any] ?? root
    try warmRequire(
        text["num_hidden_layers"] as? Int == 48 && text["num_experts"] as? Int == 512 && ExpertCache.layers == 48
            && ExpertCache.expertsPerLayer == 512 && ExpertCache.SizeClasses.one.layerClasses.count == 48
            && GatheredExpertDecode.source.contains("keys[layerEpoch.x * 512 + min(pairs[rank * 2 + 1], 511u)]"),
        "The real config's expert geometry is not 48 x 512")

    guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("Metal unavailable") }
    ExpertCache.useGeometry(layers: 12, experts: 16)
    defer { ExpertCache.useGeometry() }
    let layout = GGUFExperts(experts: 16, types: (0..<12).map { [[42, 42, 42], [21, 21, 21], [2, 2, 2]][$0 % 3] })
    ModelLayout.use(.ggufExperts, gguf: layout)
    defer { ModelLayout.use(.affine4Group64) }
    let sizes = ExpertCache.SizeClasses.grouping(layout.layers.map(\.bytes))
    try warmRequire(sizes.recordBytes.count == 3, "The fixture's layers are not three size classes: \(sizes.recordBytes)")
    // Each class holds one layer of experts, the window and the transient slots (44 records): 48, in whole slabs.
    let slots = (48 * sizes.slotBytes.reduce(0, +) / ExpertCache.slotBytes + 15) / 8 * 8
    var limit = rlimit()
    try warmRequire(getrlimit(RLIMIT_MEMLOCK, &limit) == 0, "RLIMIT_MEMLOCK unreadable")
    defer { _ = withUnsafePointer(to: limit) { setrlimit(RLIMIT_MEMLOCK, $0) } }
    @Sendable func pattern(_ key: ExpertKey) -> UInt8 { UInt8(truncatingIfNeeded: key.layer * 16 + key.expert + 1) }
    let ledger = try slabLedger()
    let readers = WarmReaderState()
    try autoreleasepool {
        var config = ExpertExecutionConfiguration(
            mode: .slabPackedPreferred, cacheSlots: slots, slotsPerSlab: 8, demandWindow: 4, readConcurrency: 4,
            preallocateDecodeSlabs: true)
        config.wireDecodeSlabs = true
        let engine = try ExpertExecution(device: device, ledger: ledger, configuration: config, packedAvailable: { false }) {
            key, _, bytes in
            readers.begin()
            defer { readers.end() }
            bytes.initializeMemory(as: UInt8.self, repeating: pattern(key))
        }
        try warmRequire(engine.snapshot().cache.sizeClasses?.count == 3, "The cache did not keep three size classes")
        try engine.beginSequence()
        let keys = try (0..<3).map { try ExpertKey(layer: $0, expert: 15) }
        func consume() throws {
            for key in keys {
                let window = try engine.makeWindow(layer: key.layer, experts: [key.expert])
                try window.consume(expert: key.expert) { buffer in
                    try warmRequire(buffer.bytes.allSatisfy { $0 == pattern(key) }, "Layer \(key.layer)'s record changed")
                }
            }
        }
        try consume()
        try engine.beginDecodePhase()
        let before = engine.snapshot()
        let calls = readers.value().calls
        var refused = limit
        refused.rlim_cur = 0
        try warmRequire(withUnsafePointer(to: refused) { setrlimit(RLIMIT_MEMLOCK, $0) } == 0, "RLIMIT_MEMLOCK not lowered")
        try engine.prepareDecodeSlabs(shouldContinue: { true })
        let fell = engine.snapshot().decodeSlabPreparation!
        let slabs = engine.snapshot().cache.slabs
        try warmRequire(
            fell.lastCoveredBytes > 0 && fell.slabsWired == 0 && fell.wireFallbacks == UInt64(slabs) && fell.lastWiredBytes == 0
                && engine.snapshot().cache.sizeClasses!.allSatisfy { $0.byteLimit > 0 },
            "Refused locks were not counted as fallbacks of their own bytes: \(fell), \(slabs) slabs")
        try warmRequire(withUnsafePointer(to: limit) { setrlimit(RLIMIT_MEMLOCK, $0) } == 0, "RLIMIT_MEMLOCK not restored")
        try engine.prepareDecodeSlabs(shouldContinue: { true })
        let wired = engine.snapshot().decodeSlabPreparation!
        try warmRequire(
            wired.transitions == 2 && wired.slabsWired == UInt64(slabs) && wired.wireFallbacks == fell.wireFallbacks
                && wired.lastWiredBytes == wired.lastCoveredBytes && wired.lastCoveredBytes == fell.lastCoveredBytes
                && wired.pagesWired! * UInt64(getpagesize()) == wired.lastCoveredBytes,
            "Allowed locks did not wire every slab: \(wired)")
        try consume()
        let after = engine.snapshot()
        try warmRequire(
            readers.value().calls == calls && after.cache.misses == before.cache.misses && after.cache.evictions == before.cache.evictions,
            "Slab wiring with fallbacks changed reads or cache policy")
        try engine.finishSequence()
    }
    try warmRequire(ledger.snapshot().reserved == 0 && readers.value().active == 0, "Slab wiring escaped a charged owner or writer")
}
