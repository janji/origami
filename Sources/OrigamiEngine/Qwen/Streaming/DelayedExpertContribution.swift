import Darwin
import Foundation
import Metal
import ObjectiveC

/// Experimental decode-only semantics. An omitted source FFN contribution is applied once at a later
/// attention boundary, using the original input and gate. This is intentionally approximate.
/// Version 1 replaces tail/late skipping, keeps the largest routed expert and permits one pending expert, applied at the
/// next layer. Version 2 (ROADMAP 0.19 item 15): every late expert but the heaviest may be deferred, up to
/// `maximumExperts` pending at once; each joins at the first attention boundary after its read lands, and at the latest
/// `maximumLayersLate` layers after its own (the token waits for it there). Nothing is dropped.
/// Both versions run Qwen's joined decode path (no queued layers); version 2's `earlyDemand` keeps the reads that start
/// when the GPU's router signals (`decode_early_demand`) and the next layer's pre-routing, which version 1 turns off.
public struct DelayedExpertPolicy: Codable, Sendable, Equatable {
    public var version: Int
    public var maximumMass: Double
    public var maximumExpertMass: Double
    public var maximumExperts: Int
    public var maximumLayersLate: Int
    public var earlyDemand: Bool
    public init(
        version: Int = 1, maximumMass: Double = 0.05, maximumExpertMass: Double = 0.05, maximumExperts: Int = 1,
        maximumLayersLate: Int = 1, earlyDemand: Bool = false
    ) {
        self.version = version
        self.maximumMass = maximumMass
        self.maximumExpertMass = maximumExpertMass
        self.maximumExperts = maximumExperts
        self.maximumLayersLate = maximumLayersLate
        self.earlyDemand = earlyDemand
    }
    /// Version 2 with its window defaults: no mass cap (every late expert but the heaviest), four pending, two layers late.
    public static func version2(maximumExperts: Int = 4, maximumLayersLate: Int = 2, earlyDemand: Bool = false) -> Self {
        Self(
            version: 2, maximumMass: 1, maximumExpertMass: 1, maximumExperts: maximumExperts, maximumLayersLate: maximumLayersLate,
            earlyDemand: earlyDemand)
    }
    public var signature: String {
        "defer-v\(version)-m\(maximumMass)-e\(maximumExpertMass)-n\(maximumExperts)"
            + (version == 1 ? "" : "-l\(maximumLayersLate)") + (earlyDemand ? "-early" : "")
    }
    public func validated() throws -> Self {
        let masses = maximumMass.isFinite && maximumExpertMass.isFinite && maximumExpertMass > 0 && maximumExpertMass <= maximumMass
        if version == 2 {
            guard masses, maximumMass <= 1, (1...32).contains(maximumExperts), (1...8).contains(maximumLayersLate) else {
                throw EngineError(
                    "Delayed experts version 2 take 1 to 32 pending experts, 1 to 8 layers late and mass limits in (0, 1]",
                    code: "invalid_configuration")
            }
            return self
        }
        guard version == 1, maximumExperts == 1, maximumLayersLate == 1, !earlyDemand, masses, maximumMass <= 0.1 else {
            throw EngineError(
                "Delayed experts require version 1, one expert, and finite mass limits in (0, 0.1]", code: "invalid_configuration")
        }
        return self
    }
    /// Version 2's pure selection: the late ranks to defer, lightest first, never the heaviest, each within
    /// `maximumExpertMass` of the routed mass and together within `maximumMass`, at most `capacity` of them.
    package func ranks(weights: [Float], late: Set<Int>, capacity: Int) -> [Int] {
        guard capacity > 0, weights.count > 1, weights.allSatisfy({ $0.isFinite && $0 >= 0 }),
            let largest = weights.indices.max(by: { weights[$0] < weights[$1] })
        else { return [] }
        let mass = weights.reduce(0, +)
        guard mass.isFinite, mass > 0 else { return [] }
        var total = 0.0
        var chosen: [Int] = []
        for rank in weights.indices.sorted(by: { weights[$0] == weights[$1] ? $0 < $1 : weights[$0] < weights[$1] })
        where chosen.count < capacity && rank != largest && late.contains(rank) && weights[rank] > 0 {
            let share = Double(weights[rank] / mass)
            guard share <= maximumExpertMass, total + share <= maximumMass else { continue }
            total += share
            chosen.append(rank)
        }
        return chosen
    }
    /// Pure selection, with original (not renormalised immediate) routed gates. The caller supplies
    /// actual incomplete/nonresident candidates and refuses the policy at final/token/exact boundaries.
    package func rank(weights: [Float], late: Set<Int>, resident: Set<Int> = [], capacity: Int) -> Int? {
        guard capacity > 0, weights.count > 1, weights.allSatisfy({ $0.isFinite && $0 >= 0 }),
            let largest = weights.indices.max(by: { weights[$0] < weights[$1] })
        else { return nil }
        let mass = weights.reduce(0, +)
        guard mass.isFinite, mass > 0 else { return nil }
        return weights.indices.filter {
            $0 != largest && late.contains($0) && !resident.contains($0) && weights[$0] > 0
                && Double(weights[$0] / mass) <= min(maximumMass, maximumExpertMass)
        }.min { weights[$0] == weights[$1] ? $0 < $1 : weights[$0] < weights[$1] }
    }
}

/// One token's pending contributions, as pure bookkeeping (no Metal, no reads), so the checks drive it model-free.
/// A deferral at a source layer keeps that layer's input and post gates in a slot (one per source layer with pending
/// work). At each attention boundary `take` hands out, oldest source first, every contribution whose read landed and
/// every one at its bound; the bound is never past the token's last layer, so an empty schedule at the end of the
/// token is the proof that nothing was dropped or carried into a saved state.
package struct DelayedExpertSchedule {
    package struct Contribution: Equatable {
        package let source, deadline, rank, expert, slot: Int
        package let gate: Float
        package let share: Double
    }
    package let policy: DelayedExpertPolicy
    package let layers: Int
    /// Saved inputs needed at most: one per source layer that can still be pending.
    package var slots: Int { min(policy.maximumExperts, policy.maximumLayersLate) }
    package private(set) var pending: [Contribution] = []
    package private(set) var mostPending = 0
    package var isEmpty: Bool { pending.isEmpty }
    package init(policy: DelayedExpertPolicy, layers: Int) {
        self.policy = policy
        self.layers = layers
    }
    /// The layer a contribution of `source` joins at the latest (nil: no later layer in the token).
    package func deadline(for source: Int) -> Int? {
        source + 1 < layers ? min(source + policy.maximumLayersLate, layers - 1) : nil
    }
    /// The slot a deferral at `source` would keep its input in (nil: none free).
    package func slot(for source: Int) -> Int? {
        if let held = pending.first(where: { $0.source == source }) { return held.slot }
        let used = Set(pending.map(\.slot))
        return (0..<slots).first { !used.contains($0) }
    }
    /// Defers late ranks of `source` (`weights`: the routed gates, `experts`: the routed ids, both by rank), at most
    /// `capacity` and within the policy's pending bound; version 1 picks its one rank as it always did.
    package mutating func admit(source: Int, late: Set<Int>, weights: [Float], experts: [Int], capacity: Int) -> [Contribution] {
        guard weights.count == experts.count, let deadline = deadline(for: source), let slot = slot(for: source) else { return [] }
        let room = min(capacity, policy.maximumExperts - pending.count)
        let ranks =
            policy.version == 1
            ? policy.rank(weights: weights, late: late, capacity: room).map { [$0] } ?? []
            : policy.ranks(weights: weights, late: late, capacity: room)
        let mass = weights.reduce(0, +)
        let added = ranks.map {
            Contribution(
                source: source, deadline: deadline, rank: $0, expert: experts[$0], slot: slot, gate: weights[$0],
                share: Double(weights[$0] / mass))
        }
        pending += added
        mostPending = max(mostPending, pending.count)
        return added
    }
    /// At `target`'s attention boundary: the contributions to add now, oldest source first, then by rank. They leave the
    /// schedule (their slots free once their source has none left).
    package mutating func take(target: Int, landed: (Contribution) throws -> Bool) throws -> [Contribution] {
        guard pending.allSatisfy({ $0.source < target && $0.deadline >= target }) else {
            throw EngineError("Delayed Qwen contribution crossed its attention deadline", code: "delayed_deadline")
        }
        let due = try pending.filter { try landed($0) || $0.deadline == target }
            .sorted { ($0.source, $0.rank) < ($1.source, $1.rank) }
        pending.removeAll { due.contains($0) }
        return due
    }
    /// A source layer that ran the original arithmetic again computed every routed expert: its pending ones leave.
    package mutating func replayed(source: Int) -> [Contribution] {
        let gone = pending.filter { $0.source == source }
        pending.removeAll { $0.source == source }
        return gone
    }
}

/// Versioned tiny mathematical reference. Streams are [stream][hidden], never a flattened hidden
/// vector. GLM and DeepSeek use comb[destination + 4 * source], exactly as hc_expand does.
/// Next attention/HC coefficients and recurrent/KV updates are evaluated on the immediate streams.
/// DeepSeek's lagged pre coefficients remain those already computed; injection does not replay them.
package enum DelayedExpertReference {
    package enum Family: Equatable { case qwen, glm, deepseek }
    package static func inject(
        _ streams: [Float], expert: [Float], gate: Float, sourcePost: [Float],
        family: Family, nextCombine: [Float] = []
    ) throws -> [Float] {
        guard !expert.isEmpty, streams.count == expert.count * 4, sourcePost.count == 4,
            family == .qwen || nextCombine.count == 16
        else { throw EngineError("Delayed HC reference geometry differs") }
        let h = expert.count
        var result = streams
        for d in 0..<4 {
            var scale = sourcePost[d]
            if family != .qwen {
                scale =
                    nextCombine[d] * sourcePost[0] + nextCombine[d + 4] * sourcePost[1]
                    + nextCombine[d + 8] * sourcePost[2] + nextCombine[d + 12] * sourcePost[3]
            }
            for j in 0..<h {
                if family == .qwen {
                    let delta = LayerArithmetic.round(expert[j] * gate)
                    result[d * h + j] = LayerArithmetic.round(result[d * h + j] + LayerArithmetic.round(delta * scale))
                } else {
                    result[d * h + j] += (expert[j] * gate) * scale
                }
            }
        }
        return result
    }
}

/// One separately owned request slot. It never borrows phase scratch. The associated reservation
/// follows the last Metal buffer owner; request cleanup joins work before dropping this slot.
package final class DelayedExpertStorage {
    private final class Owner {
        let ledger: MemoryLedger, reservation: MemoryLedger.Reservation
        init(_ ledger: MemoryLedger, bytes: UInt64, footprint: UInt64?) throws {
            self.ledger = ledger
            reservation = try ledger.reservePhysical(bytes: bytes, category: "delayed-expert-slot", footprint: footprint)
        }
        deinit { try? ledger.release(reservation) }
    }
    private enum Association { nonisolated(unsafe) static var key: UInt8 = 0 }
    package let hidden: Int
    /// FP32 input for families (Qwen stores BF16 in its leading half), one expert output, four source post gates.
    package let input, output, post: MTLBuffer
    package let allocatedBytes: UInt64
    /// `footprint` replaces the process-footprint sample for physical admission (checks only).
    package init(device: MTLDevice, ledger: MemoryLedger, hidden: Int, footprint: UInt64? = nil) throws {
        guard hidden > 0 else { throw EngineError("Invalid delayed expert width") }
        func allocate(_ count: Int) throws -> MTLBuffer {
            let bytes = count * 4
            let page = Int(getpagesize())
            let charge = (bytes + page - 1) / page * page
            let owner = try Owner(ledger, bytes: UInt64(charge), footprint: footprint)
            // Request the admitted physical extent, not the tiny logical payload. Metal may
            // suballocate shorter requests at a granularity below the host VM page size;
            // the owned extent and final-owner ledger charge must describe the same bytes.
            guard let b = device.makeBuffer(length: charge, options: .storageModeShared), b.allocatedSize == charge else {
                throw EngineError("Cannot admit delayed expert storage", code: "insufficient_memory")
            }
            objc_setAssociatedObject(b, &Association.key, owner, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
            return b
        }
        self.hidden = hidden
        input = try allocate(hidden)
        output = try allocate(hidden)
        post = try allocate(4)
        allocatedBytes = UInt64(input.allocatedSize + output.allocatedSize + post.allocatedSize)
    }
}

public struct DelayedExpertCounters: Sendable {
    public var deferredExperts: UInt64 = 0
    public var deferredMass: Double = 0
    public var deadlineJoins: UInt64 = 0
    public var capacityRefusals: UInt64 = 0
    public var appliedContributions: UInt64 = 0
    public var earlyReadSubmissions: UInt64 = 0
    /// Demand bytes were still outstanding at submission; this is not an exclusive I/O overlap timer.
    public var earlySubmissionsWithDemand: UInt64 = 0
    /// Version 2 (Qwen): joined because the read had landed (`deadlineJoins`: at the bound, waiting); layers between
    /// each contribution's own and the one it joined at, summed; the bound's waits and the rest of the joins' time; the
    /// most pending at once.
    public var landedJoins: UInt64 = 0
    public var layersLate: UInt64 = 0
    public var deadlineWaitSeconds = 0.0
    public var injectSeconds = 0.0
    public var mostPending = 0
    public init() {}
}
