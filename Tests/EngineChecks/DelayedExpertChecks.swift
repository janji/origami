import Darwin
import Dispatch
import Foundation
import Metal
import OrigamiEngine

func delayedExpertChecks() -> [(String, () throws -> Void)] {
    [
        ("delayed_expert_policy_and_modes", delayedExpertPolicyAndModes),
        ("delayed_expert_hc_reference", delayedExpertHCReference),
        ("delayed_expert_family_kernel", delayedExpertFamilyKernel),
        ("delayed_expert_storage_ownership", delayedExpertStorageOwnership),
        ("delayed_expert_read_lifecycle", delayedExpertReadLifecycle),
        ("delayed_expert_v2_schedule", delayedExpertV2Schedule),
        ("delayed_expert_v2_reads", delayedExpertV2Reads),
        ("delayed_expert_off_unchanged", delayedExpertOffUnchanged),
    ]
}

private func delayedRequire(_ condition: Bool, _ message: String) throws {
    guard condition else { throw EngineError("Delayed expert: " + message) }
}
private func delayedRefuses(_ body: () throws -> Void) -> Bool {
    do {
        try body()
        return false
    } catch { return true }
}

private func delayedExpertPolicyAndModes() throws {
    let policy = try DelayedExpertPolicy().validated()
    let gates: [Float] = [0.9, 0.04, 0.04, 0.02]
    try delayedRequire(
        policy.rank(weights: gates, late: [0, 1, 2, 3], capacity: 1) == 3,
        "smallest admissible original mass was not selected")
    try delayedRequire(
        policy.rank(weights: gates, late: [0, 1, 2], capacity: 1) == 1,
        "equal-mass tie is not deterministic")
    try delayedRequire(
        policy.rank(weights: gates, late: [0, 1, 2, 3], resident: [3], capacity: 1) == 1,
        "resident expert was delayed")
    try delayedRequire(
        policy.rank(weights: gates, late: [0], capacity: 1) == nil
            && policy.rank(weights: gates, late: [3], capacity: 0) == nil
            && policy.rank(weights: [.nan, 0.01], late: [1], capacity: 1) == nil
            && policy.rank(weights: [0, 0], late: [1], capacity: 1) == nil,
        "largest/invalid/no-capacity case was admitted")
    try delayedRequire(
        policy.rank(weights: gates.map { $0 * 8 }, late: [3], capacity: 1) == 3,
        "selection depends on the trained gate scale")
    for invalid in [
        DelayedExpertPolicy(version: 3), DelayedExpertPolicy(maximumMass: 0.11),
        DelayedExpertPolicy(maximumExpertMass: .nan), DelayedExpertPolicy(maximumExperts: 2),
        DelayedExpertPolicy(maximumLayersLate: 2), DelayedExpertPolicy(earlyDemand: true), .version2(maximumExperts: 0),
        .version2(maximumExperts: 33),
        .version2(maximumLayersLate: 0), .version2(maximumLayersLate: 9),
        DelayedExpertPolicy(version: 2, maximumMass: 1.5, maximumExpertMass: 1, maximumExperts: 4, maximumLayersLate: 2),
    ] {
        try delayedRequire(delayedRefuses { _ = try invalid.validated() }, "invalid bounded policy accepted")
    }
    try delayedRequire(delayedRefuses { _ = try QualityDial(delayedExperts: policy).validated() }, "exact mode accepted deferral")
    var faster = QualityDial.level("faster")!
    var dynamic = QualityDial.level("dynamic")!
    faster.delayedExperts = policy
    dynamic.delayedExperts = policy
    try delayedRequire(
        try faster.validated() == faster && faster.name == "fast" && !faster.dropsExperts
            && faster.keptRanks(gates) == Array(gates.indices), "base mode changed or original gates were dropped")
    try delayedRequire(
        dynamic.step(after: [10, 0]).delayedExperts == policy
            && dynamic.step(after: [0, 0]) == .exact, "dynamic confidence gate leaked the policy into exact steps")
    try delayedRequire(
        faster.signature != QualityDial.level("faster")!.signature
            && FastLateMissSkip.timelineEpoch("base", quality: faster)
                != FastLateMissSkip.timelineEpoch("base", quality: QualityDial.level("faster")!),
        "approximate history identity did not change")
    let saved = #"{"tailSkipMissesOnly":true,"tailSkip":0.1,"lateMiss":"wait"}"#
    try delayedRequire(
        try JSONDecoder().decode(QualityDial.self, from: Data(saved.utf8)).delayedExperts == nil
            && JSONDecoder().decode(QualityDial.self, from: JSONEncoder().encode(faster)) == faster, "policy JSON compatibility differs")
    let exact = FamilyRouting.select(probs: gates, bias: [], k: 4, dial: .exact, resident: nil, normalize: true, scale: 2, sum: { $0 })
    let delayed = FamilyRouting.select(probs: gates, bias: [], k: 4, dial: faster, resident: [0], normalize: true, scale: 2, sum: { $0 })
    try delayedRequire(
        exact.map(\.expert) == delayed.map(\.expert) && exact.map(\.weight) == delayed.map(\.weight),
        "family deferral changed the original router gates or renormalized the immediate set")
}

/// Freeze the next attention branch and its HC coefficients. Transport the source delta through its
/// residual map only; this deliberately does not claim equivalence with a replayed full network.
private func delayedExpertHCReference() throws {
    let expert: [Float] = [0.25, -2, 3]
    let post: [Float] = [0.5, 1, -0.25, 2]
    let gate: Float = 0.03125
    let streams = (0..<12).map { Float($0 - 3) / 8 }
    let combine: [Float] = [
        0.5, 0.25, 0.125, 0.125, 0.1, 0.6, 0.2, 0.1,
        0.2, 0.1, 0.6, 0.1, 0.125, 0.125, 0.25, 0.5,
    ]
    for family in [DelayedExpertReference.Family.qwen, .glm, .deepseek] {
        let zero = try DelayedExpertReference.inject(
            streams, expert: expert, gate: 0, sourcePost: post, family: family, nextCombine: combine)
        try delayedRequire(zero == streams, "no-delay reference changed streams for \(family)")
        let actual = try DelayedExpertReference.inject(
            streams, expert: expert, gate: gate, sourcePost: post, family: family, nextCombine: combine)
        var expected = streams
        for d in 0..<4 {
            for j in expert.indices {
                if family == .qwen {
                    expected[d * 3 + j] = LayerArithmetic.round(
                        streams[d * 3 + j]
                            + LayerArithmetic.round(LayerArithmetic.round(expert[j] * gate) * post[d]))
                } else {
                    // Explicit source-stream transport checks the column-major combine convention.
                    var contribution: Float = 0
                    for s in 0..<4 { contribution += combine[d + 4 * s] * post[s] * (expert[j] * gate) }
                    expected[d * 3 + j] += contribution
                }
            }
        }
        try delayedRequire(zip(actual, expected).allSatisfy { abs($0 - $1) < 1e-6 }, "HC transport differs for \(family)")
        let twice = try DelayedExpertReference.inject(
            actual, expert: expert, gate: gate, sourcePost: post, family: family, nextCombine: combine)
        try delayedRequire(twice != actual, "fixture cannot detect a double application")
    }
    try delayedRequire(
        delayedRefuses { _ = try DelayedExpertReference.inject([1], expert: [1], gate: 1, sourcePost: post, family: .qwen) },
        "flattened/wrong stream geometry accepted")
}

private func delayedExpertFamilyKernel() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
        let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
    else {
        throw FixtureUnavailable(description: "Metal unavailable")
    }
    let kernels = try FamilyKernels(device: device)
    let expert: [Float] = [0.25, -2, 3]
    let gate: Float = 0.03125
    let post: [Float] = [0.5, 1, -0.25, 2]
    let streams = (0..<12).map { Float($0 - 3) / 8 }
    let combine = (0..<16).map { Float(($0 * 7 + 3) % 11) / 16 }
    func buffer(_ values: [Float]) throws -> MTLBuffer {
        guard
            let value = values.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) })
        else {
            throw EngineError("No fixture buffer")
        }
        return value
    }
    let delta = try buffer(expert.map { $0 * gate })
    let sourcePost = try buffer(post)
    let c = try buffer(combine)
    let target = try buffer(streams)
    try kernels.dispatch(
        encoder, "hc_delayed_add", [.init(delta), .init(sourcePost), .init(c), .init(target)],
        ints: [3], grid: MTLSize(width: 1, height: 1, depth: 1), group: MTLSize(width: 32, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if let error = command.error { throw error }
    let actual = Array(UnsafeBufferPointer(start: target.contents().assumingMemoryBound(to: Float.self), count: 12))
    for family in [DelayedExpertReference.Family.glm, .deepseek] {
        let reference = try DelayedExpertReference.inject(
            streams, expert: expert, gate: gate, sourcePost: post, family: family, nextCombine: combine)
        try delayedRequire(
            zip(actual, reference).allSatisfy { abs($0 - $1) < 1e-6 }, "shared family kernel differs from \(family) reference")
    }
}

private func delayedExpertStorageOwnership() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "Metal unavailable") }
    // A synthetic zero footprint keeps admission off the host's real process footprint; ownership remains measured exactly.
    let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 1, availableFloor: 0, budgetMode: .explicit)
    var escaped: MTLBuffer?
    var escapedBytes: UInt64 = 0
    try autoreleasepool {
        let slot = try DelayedExpertStorage(device: device, ledger: ledger, hidden: 8, footprint: 0)
        try delayedRequire(
            Set([slot.input, slot.output, slot.post].map { ObjectIdentifier($0) }).count == 3,
            "pending activations alias a live contribution")
        let expectedBytes = UInt64(3 * getpagesize())
        try delayedRequire(
            slot.allocatedBytes == expectedBytes,
            "optional physical extent \(slot.allocatedBytes) differs from three VM pages \(expectedBytes)")
        try delayedRequire(
            ledger.reservedBytes == slot.allocatedBytes,
            "optional reservation \(ledger.reservedBytes) differs from owned physical extent \(slot.allocatedBytes)")
        escaped = slot.input
        escapedBytes = UInt64(slot.input.allocatedSize)
    }
    try withExtendedLifetime(escaped) {
        try delayedRequire(
            escaped != nil && ledger.reservedBytes == escapedBytes,
            "escaped final Metal owner charge \(ledger.reservedBytes) differs from its physical extent \(escapedBytes)")
    }
    autoreleasepool { escaped = nil }
    try delayedRequire(ledger.reservedBytes == 0, "last pending owner leaked its reservation")
    try autoreleasepool {
        let slot = try DelayedExpertStorage(device: device, ledger: ledger, hidden: Int(getpagesize()) / 4 + 1, footprint: 0)
        let expectedBytes = UInt64(5 * getpagesize())  // Two pages each for input/output, one for post gates.
        try delayedRequire(
            slot.allocatedBytes == expectedBytes && ledger.reservedBytes == expectedBytes,
            "cross-page extent \(slot.allocatedBytes), reservation \(ledger.reservedBytes), expected \(expectedBytes)")
    }
    try delayedRequire(ledger.reservedBytes == 0, "cross-page slot leaked its reservation")
    let tiny = try MemoryLedger(ceiling: 2, transientMargin: 1, availableFloor: 0, budgetMode: .explicit)
    try delayedRequire(
        delayedRefuses { _ = try DelayedExpertStorage(device: device, ledger: tiny, hidden: 8, footprint: 0) }
            && tiny.reservedBytes == 0, "capacity refusal leaked or bypassed the cap")
}

/// The actual demand-window transfer keeps one read alive after its source window closes. Its record is
/// pinned only while the consumer owns it; double application, read errors, cancellation and throw cleanup
/// exercise the same production owner, with a semaphore instead of real disk latency.
private func delayedExpertReadLifecycle() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "Metal unavailable") }
    final class Reads: @unchecked Sendable {
        let release = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var failedReadEntered = false
        func run(_ key: ExpertKey, _ bytes: UnsafeMutableRawBufferPointer) throws {
            if key.expert == 9 {
                if key.layer == 3 {
                    lock.lock()
                    let retry = failedReadEntered
                    failedReadEntered = true
                    lock.unlock()
                    if retry { throw EngineError("Injected delayed retry failure", code: "fixture_read") }
                }
                guard release.wait(timeout: .now() + 5) == .success else { throw EngineError("Delayed fixture read timed out") }
                if key.layer == 3 { throw EngineError("Injected delayed read failure", code: "fixture_read") }
            }
            bytes.initializeMemory(as: UInt8.self, repeating: UInt8(key.expert))
        }
    }
    let ledger = try MemoryLedger(ceiling: 500_000_000, transientMargin: 1_000_000)
    try autoreleasepool {
        let reads = Reads()
        let config = ExpertExecutionConfiguration(
            mode: .slabPackedPreferred, cacheSlots: 32, slotsPerSlab: 8, demandWindow: 16, readConcurrency: 2)
        let execution = try ExpertExecution(
            device: device, ledger: ledger, configuration: config, fastSkipReserve: 1, packedAvailable: { false }
        ) { key, _, bytes in
            try reads.run(key, bytes)
        }
        let retained = execution.makeDelayedRead()
        for layer in 0..<4 {
            try execution.beginSequence()
            let warm = try execution.makeWindow(layer: layer, experts: Array(0..<9))
            for expert in 0..<9 { try warm.consume(expert: expert) { _ in } }
            try execution.beginDecodePhase()
            let window = try execution.makeWindow(layer: layer, experts: Array(0..<10))
            try window.consumeTenReadyFirst(
                experts: Array(0..<10),
                skipLate: { late, capacity in
                    try delayedRequire(late == [9] && capacity == 1, "fixture did not retain exactly one late read")
                    return [9]
                }, delayed: retained, ready: { _, _ in }, finish: { (_: [Int], _: [ExpertBuffer]) -> Void in })
            try delayedRequire(window.isClosed && retained.isPending, "source window discarded its delayed read")
            reads.release.signal()
            if layer == 0 {
                var applications = 0
                try retained.consume(shouldContinue: { true }) { record in
                    applications += 1
                    try delayedRequire(record.bytes[0] == 9 && execution.snapshot().cache.pinnedSlots == 1, "wrong/unpinned source record")
                }
                try delayedRequire(
                    applications == 1 && !retained.isPending
                        && delayedRefuses { try retained.consume(shouldContinue: { true }) { _ in applications += 1 } }
                        && applications == 1, "contribution could be consumed twice")
            } else if layer == 1 {
                try delayedRequire(
                    delayedRefuses { try retained.consume(shouldContinue: { true }) { _ in throw EngineError("Injected consumer error") } },
                    "consumer error was hidden")
            } else if layer == 2 {
                var called = false
                try delayedRequire(
                    delayedRefuses { try retained.consume(shouldContinue: { false }) { _ in called = true } } && !called,
                    "cancellation was hidden or the consumer ran")
            } else {
                var called = false
                try delayedRequire(
                    delayedRefuses { try retained.consume(shouldContinue: { true }) { _ in called = true } } && !called,
                    "read failure was hidden or the consumer ran")
            }
            retained.discard()
            retained.discard()
            try execution.finishSequence()
            let snapshot = execution.snapshot()
            try delayedRequire(
                !retained.isPending && snapshot.cache.pinnedSlots == 0 && snapshot.cache.inFlightReads == 0,
                "joined request left a read or pin after lifecycle case \(layer)")
        }
    }
    for _ in 0..<2_000 where ledger.reservedBytes > 0 { Thread.sleep(forTimeInterval: 0.001) }
    try delayedRequire(ledger.reservedBytes == 0, "delayed read lifecycle leaked its owner")
}

/// Version 2's bookkeeping, model-free: the selection never defers the heaviest, keeps the lightest first within the
/// capacity and mass caps; over many simulated tokens with random landings every deferred contribution joins exactly
/// once, after its own layer and no later than its bound, slots are never shared by two pending sources, the pending
/// bound holds, and the schedule is empty after the token's last layer (so no saved state can hold half a token); a
/// crossed bound and a replayed source are handled; version 1 through the same schedule is version 1.
private func delayedExpertV2Schedule() throws {
    let open = DelayedExpertPolicy.version2(maximumExperts: 32, maximumLayersLate: 8)
    let gates: [Float] = [0.05, 0.4, 0.2, 0.15, 0.1, 0.1]
    try delayedRequire(
        open.ranks(weights: gates, late: Set(gates.indices), capacity: 10) == [0, 4, 5, 3, 2]
            && open.ranks(weights: gates, late: Set(gates.indices), capacity: 2) == [0, 4]
            && open.ranks(weights: gates, late: [1], capacity: 10).isEmpty
            && open.ranks(weights: gates, late: [2, 3], capacity: 0).isEmpty,
        "v2 selection order, heaviest or capacity")
    var capped = open
    capped.maximumMass = 0.2
    capped.maximumExpertMass = 0.12
    try delayedRequire(capped.ranks(weights: gates, late: Set(gates.indices), capacity: 10) == [0, 4], "v2 mass caps")
    try delayedRequire(
        try DelayedExpertPolicy.version2().validated() == .version2()
            && DelayedExpertPolicy.version2().signature == "defer-v2-m1.0-e1.0-n4-l2",
        "v2 defaults or signature")

    var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
    func random(_ n: Int) -> Int {
        seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Int((seed >> 33) % UInt64(n))
    }
    for (experts, late) in [(1, 1), (4, 1), (4, 2), (8, 2), (16, 4), (2, 8), (32, 8)] {
        let policy = DelayedExpertPolicy.version2(maximumExperts: experts, maximumLayersLate: late)
        for _ in 0..<200 {
            let layers = 2 + random(47)
            var schedule = DelayedExpertSchedule(policy: policy, layers: layers)
            var admitted: [DelayedExpertSchedule.Contribution] = []
            var joined: [(DelayedExpertSchedule.Contribution, Int)] = []
            for layer in 0..<layers {
                // Attention boundary, then this layer's experts (as forwardWholeDecode orders them).
                for c in try schedule.take(target: layer, landed: { _ in random(3) == 0 }) { joined.append((c, layer)) }
                let weights = (0..<10).map { _ in Float(1 + random(100)) }
                let lateRanks = Set((0..<10).filter { _ in random(2) == 0 })
                let added = schedule.admit(
                    source: layer, late: lateRanks, weights: weights, experts: (0..<10).map { $0 * 7 }, capacity: random(11))
                let heaviest = weights.indices.max { weights[$0] < weights[$1] }!
                try delayedRequire(
                    added.allSatisfy { $0.rank != heaviest && lateRanks.contains($0.rank) && $0.expert == $0.rank * 7 },
                    "deferred the heaviest or a rank that was not late")
                try delayedRequire(schedule.pending.count <= experts, "pending bound \(experts) exceeded")
                let sources = Dictionary(grouping: schedule.pending, by: \.slot).mapValues { Set($0.map(\.source)) }
                try delayedRequire(
                    sources.values.allSatisfy { $0.count == 1 } && sources.keys.allSatisfy { $0 < schedule.slots },
                    "two pending sources share a saved input")
                admitted += added
            }
            try delayedRequire(schedule.isEmpty, "a contribution outlived its token")
            try delayedRequire(
                joined.map(\.0).sorted { ($0.source, $0.rank) < ($1.source, $1.rank) }
                    == admitted.sorted { ($0.source, $0.rank) < ($1.source, $1.rank) },
                "a contribution was dropped or joined twice")
            try delayedRequire(
                joined.allSatisfy { $0.1 > $0.0.source && $0.1 <= $0.0.deadline && $0.0.deadline <= min($0.0.source + late, layers - 1) },
                "a contribution joined outside its bound")
        }
    }
    var schedule = DelayedExpertSchedule(policy: .version2(maximumExperts: 4, maximumLayersLate: 2), layers: 6)
    try delayedRequire(schedule.deadline(for: 5) == nil && schedule.deadline(for: 4) == 5 && schedule.deadline(for: 1) == 3, "deadlines")
    try delayedRequire(
        schedule.admit(source: 5, late: [0], weights: [0.1, 0.9], experts: [3, 4], capacity: 4).isEmpty, "deferred past the last layer")
    _ = schedule.admit(source: 1, late: [0, 2], weights: [0.1, 0.8, 0.1], experts: [3, 4, 5], capacity: 4)
    try delayedRequire(try schedule.take(target: 2, landed: { _ in false }).isEmpty && schedule.pending.count == 2, "joined early")
    try delayedRequire(delayedRefuses { _ = try schedule.take(target: 4, landed: { _ in false }) }, "a crossed bound was accepted")
    try delayedRequire(schedule.replayed(source: 1).count == 2 && schedule.isEmpty, "a replayed source kept its contributions")

    var v1 = DelayedExpertSchedule(policy: DelayedExpertPolicy(), layers: 48)
    let v1Gates: [Float] = [0.9, 0.04, 0.04, 0.02]
    let one = v1.admit(source: 3, late: [1, 2, 3], weights: v1Gates, experts: [10, 11, 12, 13], capacity: 5)
    try delayedRequire(
        one.map(\.rank) == [3] && one[0].deadline == 4 && v1.slots == 1
            && v1.admit(source: 4, late: [1], weights: v1Gates, experts: [10, 11, 12, 13], capacity: 5).isEmpty,
        "version 1 through the schedule changed")
}

/// Several late reads of one window are held at once, each joins and pins its record when consumed (in the order
/// asked), one can be discarded alone, and none leaks a pin, a read or its ledger charge.
private func delayedExpertV2Reads() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "Metal unavailable") }
    final class Reads: @unchecked Sendable {
        let release = DispatchSemaphore(value: 0)
        func run(_ key: ExpertKey, _ bytes: UnsafeMutableRawBufferPointer) throws {
            if key.expert >= 7 {
                guard release.wait(timeout: .now() + 5) == .success else { throw EngineError("Delayed fixture read timed out") }
            }
            bytes.initializeMemory(as: UInt8.self, repeating: UInt8(key.expert))
        }
    }
    let ledger = try MemoryLedger(ceiling: 500_000_000, transientMargin: 1_000_000)
    try autoreleasepool {
        let reads = Reads()
        let config = ExpertExecutionConfiguration(
            mode: .slabPackedPreferred, cacheSlots: 32, slotsPerSlab: 8, demandWindow: 16, readConcurrency: 4)
        let execution = try ExpertExecution(
            device: device, ledger: ledger, configuration: config, fastSkipReserve: 3, packedAvailable: { false }
        ) { key, _, bytes in
            try reads.run(key, bytes)
        }
        let held = execution.makeDelayedRead()
        try execution.beginSequence()
        let warm = try execution.makeWindow(layer: 2, experts: Array(0..<7))
        for expert in 0..<7 { try warm.consume(expert: expert) { _ in } }
        try execution.beginDecodePhase()
        let window = try execution.makeWindow(layer: 2, experts: Array(0..<10))
        try window.consumeTenReadyFirst(
            experts: Array(0..<10),
            skipLate: { late, capacity in
                try delayedRequire(late == [7, 8, 9] && capacity == 3, "fixture did not see three late reads")
                return [7, 8, 9]
            }, delayed: held, ready: { _, _ in }, finish: { (_: [Int], _: [ExpertBuffer]) -> Void in })
        try delayedRequire(window.isClosed && held.isPending && held.unfinished == 3, "the window did not hand over three reads")
        let keys = try [9, 7, 8].map { try ExpertKey(layer: 2, expert: $0) }
        for _ in 0..<3 { reads.release.signal() }
        held.discard(keys[2])
        for _ in 0..<5_000 where !(held.landed(keys[0]) && held.landed(keys[1])) { Thread.sleep(forTimeInterval: 0.001) }
        try delayedRequire(held.landed(keys[0]) && held.landed(keys[1]) && !held.landed(keys[2]), "landed reads not seen")
        var seen: [UInt8] = []
        try held.consume(Array(keys.prefix(2)), shouldContinue: { true }) { records in
            seen = records.map { $0.bytes[0] }
            try delayedRequire(execution.snapshot().cache.pinnedSlots == 2, "consumed records were not pinned")
        }
        try delayedRequire(seen == [9, 7] && !held.isPending, "records out of order (\(seen)) or left pending")
        try delayedRequire(delayedRefuses { try held.consume([keys[0]], shouldContinue: { true }) { _ in } }, "consumed twice")
        try execution.finishSequence()
        let snapshot = execution.snapshot()
        try delayedRequire(snapshot.cache.pinnedSlots == 0 && snapshot.cache.inFlightReads == 0, "a held read left a pin or a read")
    }
    for _ in 0..<2_000 where ledger.reservedBytes > 0 { Thread.sleep(forTimeInterval: 0.001) }
    try delayedRequire(ledger.reservedBytes == 0, "held reads leaked their owner")
}

/// Off is the old code path: without a delayed policy or a thinking scope every level's dial, name, signature and
/// timeline epoch are what 3.3.4.1 had (pinned), a request without the new fields parses to the plain level, the
/// thinking scope never switches, and the scope on exact is exact. The decode loop branches on `delayedExperts == nil`
/// (no schedule, no callback, no skip) and on `!quality.isExact` before anything new runs.
private func delayedExpertOffUnchanged() throws {
    let pinned = ["exact": "", "dynamic": "t0.1m-c0.9", "fast": "t0.1m", "fastest": "t0.1m-skip", "dynamic-fastest": "t0.1m-skip-c0.9"]
    for (name, dial) in QualityDial.levels {
        try delayedRequire(
            dial.signature == pinned[name] && dial.name == name && !dial.thinkingOnly && dial.delayedExperts == nil
                && (try dial.validated()) == dial && dial.knobs["thinking_only"] == nil,
            "level \(name) changed: \(dial.signature)")
        for token in [0, 258, 151_668] {
            try delayedRequire(
                !dial.leavesScope(after: token, thinking: true, thinkEnd: 258)
                    && !dial.leavesScope(after: token, thinking: false, thinkEnd: 258),
                "a dial without the scope switched")
        }
    }
    try delayedRequire(DelayedExpertPolicy().signature == "defer-v1-m0.05-e0.05-n1", "version 1's identity moved")
    try delayedRequire(
        try QualityDial(thinkingOnly: true).validated() == .exact
            && QualityDial(confidentAbove: 0.9, thinkingOnly: true).validated() == .exact, "a scope over exact is not exact")
    var scoped = QualityDial.level("fast")!
    scoped.thinkingOnly = true
    try delayedRequire(
        scoped.name == "fast" && scoped.signature == "t0.1m-think" && scoped.offered(by: .deepseek).thinkingOnly
            && scoped.leavesScope(after: 258, thinking: true, thinkEnd: 258)
            && !scoped.leavesScope(after: 97, thinking: true, thinkEnd: 258)
            && scoped.leavesScope(after: 97, thinking: false, thinkEnd: 258)
            && JSONDecoder().decode(QualityDial.self, from: JSONEncoder().encode(scoped)) == scoped,
        "the thinking scope's identity or switch")
    func parse(_ extra: [String: Any]) throws -> QualityDial {
        var body: [String: Any] = ["model": "m", "messages": [["role": "user", "content": "Hi"]]]
        for (key, value) in extra { body[key] = value }
        return try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192).quality
    }
    try delayedRequire(
        try parse(["origami_mode": "fast"]) == QualityDial.level("fast")! && parse([:]) == .exact
            && parse(["origami_thinking_only": true]) == .exact
            && parse(["origami_mode": "fast", "origami_thinking_only": false]) == QualityDial.level("fast")!
            && parse(["origami_mode": "fast", "origami_thinking_only": true]) == scoped,
        "request fields changed the plain levels")
    let v2 = try parse([
        "origami_mode": "fast", "origami_tune": ["delayed_experts": ["version": 2, "max_experts": 8, "max_layers_late": 2]],
    ]).delayedExperts
    try delayedRequire(
        v2 == .version2(maximumExperts: 8, maximumLayersLate: 2)
            && (try parse(["origami_mode": "fast", "origami_tune": ["delayed_experts": ["version": 2]]])).delayedExperts == .version2()
            && (try parse(["origami_mode": "fast", "origami_tune": ["delayed_experts": true]])).delayedExperts == DelayedExpertPolicy()
            && (try parse(["origami_mode": "fast", "origami_tune": ["delayed_experts": ["version": 2, "early_demand": true]]]))
                .delayedExperts == .version2(earlyDemand: true),
        "delayed expert request fields")
    try delayedRequire(
        delayedRefuses { _ = try parse(["origami_mode": "fast", "origami_thinking_only": "yes"]) }
            && delayedRefuses {
                _ = try parse(["origami_mode": "fast", "origami_tune": ["delayed_experts": ["version": 2, "max_layers_late": 9]]])
            },
        "invalid fields accepted")
}
