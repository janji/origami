import Dispatch
import Foundation

/// Expert read-ahead for one whole-prefill scope. A single producer thread requests every expert record of every
/// layer in order (index = layer * 512 + expert), keeping at most `held` speculative requests (the cache's live slot
/// count minus the demand window, never below one layer), counted per record size class of the cache (each class's
/// own slots: `ExpertCache.SizeClasses`). Routed demand may use that reserved window and takes the
/// next free queue slot ahead of the scan. There remain at most `pipeline` unjoined reads, retired in completion order.
/// The demand window borrows these requests instead of reading (`request`); `release` drops consumed records and
/// `finishLayer` the layer's unused ones. Reads only: no tensor arithmetic, record layout or consumption order changes
/// (BITWISE-neutral). Only complete handoff-pinned records reach the synchronous demand window; a failed read stays in
/// its request and the demand performs the joined internal-source fallback.
package final class PrefillExpertReadAhead: @unchecked Sendable {
    package static let metadataBytes: UInt64 = 4 * 1024 * 1024
    /// One read-ahead scope only. ExpertExecution retains the last closed
    /// scope's snapshot; these counters are not cumulative request totals.
    package struct Snapshot: Codable, Sendable {
        package let submitted, joined, consumed, skipped: Int
        /// Producer joins of a ready entry behind the oldest pending.
        package let outOfOrderRetirements: Int
        package let retained, maximumRetained, maximumPending: Int
        package let requestWaitSeconds: Double
        package let closed: Bool
        package var demandBypasses: Int? = nil
        package var pendingDemands: Int? = nil
    }
    private let condition = NSCondition()
    private let group = DispatchGroup()
    private let loader: SourceExpertLoader
    private let generation: IOScheduler.Generation
    private let configuration: ExpertExecutionConfiguration
    /// The layers it reads, `0..<layers`: a scope whose final layer skips its unread rows ends one layer early.
    package let layers: Int
    private let count, pipeline: Int
    /// Each class's limit at the start (its slots less the demand window).
    private let limits: [Int]
    /// Experts per layer the model has (`ModelLayout.routedExperts`): a pruned GGUF's others are never read.
    private let routed = ModelLayout.routedExperts
    /// The cache's slots now in a size class: the memory governor may shrink the cache while this scope runs.
    private let cacheSlots: (@Sendable (_ sizeClass: Int) -> Int)?
    /// Each layer's size class, and the requests held per class (`requests`, counted as they come and go).
    private let layerClasses: [Int]
    private var classRequests: [Int]
    private var requests: [Int: ExpertLoadRequest] = [:]
    /// Actual routed demand takes the producer's next free queue slot before
    /// its sequential scan, without exceeding the existing I/O queue depth.
    private var demanded: Set<Int> = []
    private var issued: Set<Int> = []
    // At most pipeline integer entries, inside the existing metadata owner.
    // Only the producer removes these; completion callbacks just signal ready.
    private var completed: Set<Int> = []
    private var next = 0, floor = 0
    /// Routed-only: nothing is scanned; only the experts a layer's tiles have routed so far (`hint`) are read, in
    /// the order they were routed, so the reads run beside the layer's remaining tiles and none is wasted.
    private var routedOnly: Bool
    private var hints: [Int] = []
    private var hinted: Set<Int> = []
    private var stopped = false, closed = false
    private var failure: Error?
    private var submitted = 0, joined = 0, consumed = 0, skipped = 0
    private var outOfOrderRetirements = 0
    private var maximumRetained = 0, maximumPending = 0
    private var requestWaitSeconds = 0.0
    private var demandBypasses = 0

    /// `layerClasses`: each layer's size class in the cache (`cacheSlots` gives a class's slots); one class by default.
    package init(
        loader: SourceExpertLoader, generation: IOScheduler.Generation,
        configuration: ExpertExecutionConfiguration, layers: Int, cacheSlots: (@Sendable (_ sizeClass: Int) -> Int)? = nil,
        layerClasses: [Int] = Array(repeating: 0, count: ModelLayout.shape.layers), routedOnly: Bool = false
    ) throws {
        // The cache may run below its configured size when the memory budget is lowered.
        let classes = (layerClasses.max() ?? 0) + 1
        let slots = (0..<classes).map { min(configuration.effectivePrefillCacheSlots, cacheSlots?($0) ?? .max) }.min()!
        guard (1...ModelLayout.shape.layers).contains(layers), slots >= 512 + configuration.demandWindow, configuration.demandWindow >= 2
        else {
            throw EngineError(
                "Prefill read-ahead needs \(512 + configuration.demandWindow) cache slots and a demand window of at least 2; "
                    + "the cache has \(slots) slots, the window is \(configuration.demandWindow) (layers \(layers))")
        }
        self.loader = loader
        self.routedOnly = routedOnly
        self.generation = generation
        self.configuration = configuration
        self.cacheSlots = cacheSlots
        self.layerClasses = layerClasses
        classRequests = Array(repeating: 0, count: classes)
        limits = (0..<classes).map { min(configuration.effectivePrefillCacheSlots, cacheSlots?($0) ?? .max) - configuration.demandWindow }
        self.layers = layers
        count = layers * 512
        // Removed dictionary handles can still be held by the producer's joins.
        // Reserve the entire old demand window for those transient references.
        pipeline = configuration.demandWindow - 1
        group.enter()
        DispatchQueue(label: "origami.prefill-expert-read-ahead").async { [self] in
            defer { group.leave() }
            produce()
        }
    }

    /// Records the producer may hold in size class `c`: the scope's limit, lowered while the governor keeps the cache
    /// smaller (never below one layer with one class, which the governor's floor of 528 slots leaves room for; a class
    /// of several has only its share of that floor, so it follows its own slots).
    private func held(_ c: Int) -> Int {
        min(limits[c], max(limits.count == 1 ? 512 : 1, (cacheSlots?(c) ?? .max) - configuration.demandWindow))
    }
    /// Whether the producer holds its limit of the class of record `index`.
    private func full(_ index: Int, extra: Int = 0) -> Bool {
        let c = layerClasses[min(index, count - 1) / 512]
        return classRequests[c] >= held(c) + extra
    }
    private func hold(_ index: Int, _ request: ExpertLoadRequest) {
        if requests.updateValue(request, forKey: index) == nil { classRequests[layerClasses[index / 512]] += 1 }
    }
    @discardableResult private func drop(_ index: Int) -> Bool {
        guard requests.removeValue(forKey: index) != nil else { return false }
        classRequests[layerClasses[index / 512]] -= 1
        return true
    }

    private func produce() {
        var pending: [(index: Int, request: ExpertLoadRequest)] = []
        defer {
            for item in pending { _ = loader.cancel(item.request) }
            for item in pending { loader.joinDiscarding(item.request) }
        }
        do {
            while true {
                condition.lock()
                while !stopped && pending.isEmpty && demanded.isEmpty
                    && (routedOnly ? hints.first.map { full($0) } ?? true : next >= count || full(next))
                {
                    // Only close() can end a finished scope; a held one polls, as the cache may grow back meanwhile.
                    if routedOnly ? hints.isEmpty : next >= count {
                        condition.wait()
                    } else {
                        _ = condition.wait(until: Date(timeIntervalSinceNow: 0.05))
                    }
                }
                let stop = stopped
                condition.unlock()
                if stop { return }
                while pending.count < pipeline {
                    condition.lock()
                    while next < count && next % 512 >= routed { next += 1 }
                    let urgent = demanded.min()
                    let index = urgent ?? (routedOnly ? hints.first ?? count : next)
                    let canSubmit = !stopped && index < count && !full(index, extra: urgent == nil ? 0 : configuration.demandWindow)
                    if canSubmit {
                        if let urgent { demanded.remove(urgent) } else if routedOnly { hints.removeFirst() } else { next += 1 }
                    }
                    let alreadyRequested = canSubmit ? !issued.insert(index).inserted : false
                    if canSubmit && urgent != nil && !alreadyRequested { demandBypasses += 1 }
                    condition.unlock()
                    if !canSubmit { break }
                    if alreadyRequested { continue }
                    let key = try ExpertKey(layer: index / 512, expert: index % 512)
                    // This scope is the sole read producer. The demand queues keep
                    // their depth of 4 and 16 admissions per physical drive;
                    // consumers borrow these requests instead of submitting.
                    let deadline = Date(timeIntervalSinceNow: 30)
                    var made: ExpertLoadRequest?
                    while made == nil {
                        do {
                            made = try loader.request(
                                key, generation: generation,
                                policy: configuration.prefillSourcePolicy, calibration: configuration.sourceCalibration)
                        } catch let error as EngineError where error.code == "expert_slots_busy" && Date() < deadline {
                            // The governor shrank the cache under this scope: wait (up to 30 s, measured, as every
                            // release wakes this wait) for the consumer to free a record.
                            condition.lock()
                            let stop = stopped
                            if !stop { _ = condition.wait(until: min(deadline, Date(timeIntervalSinceNow: 0.05))) }
                            condition.unlock()
                            if stop { return }
                        }
                    }
                    let request = made!
                    pending.append((index, request))
                    condition.lock()
                    submitted += 1
                    if !stopped && index >= floor && requests[index] == nil { hold(index, request) }
                    maximumRetained = max(maximumRetained, requests.count)
                    maximumPending = max(maximumPending, pending.count)
                    let cancel = stopped
                    condition.broadcast()
                    condition.unlock()
                    if cancel {
                        _ = loader.cancel(request)
                        return
                    }
                    try loader.notifyPrefillCompletion(request) { [weak self] in
                        guard let self else { return }
                        self.condition.lock()
                        defer { self.condition.unlock() }
                        guard !self.stopped else { return }
                        self.completed.insert(index)
                        self.condition.broadcast()
                    }
                }
                if !pending.isEmpty {
                    condition.lock()
                    // Do not let one slow oldest read hold up completed reads
                    // on either drive. This is a completion wait, not a poll.
                    var ready = pending.firstIndex { completed.contains($0.index) }
                    while !stopped && ready == nil {
                        condition.wait()
                        ready = pending.firstIndex { completed.contains($0.index) }
                    }
                    if stopped {
                        condition.unlock()
                        return
                    }
                    let selected = ready!
                    let item = pending.remove(at: selected)
                    completed.remove(item.index)
                    condition.unlock()
                    // Failed speculative reads remain explicit in the shared
                    // request; actual demand performs the existing joined
                    // internal-source fallback. Unused records are never used.
                    loader.joinDiscarding(item.request)
                    condition.lock()
                    joined += 1
                    if selected > 0 { outOfOrderRetirements += 1 }
                    condition.unlock()
                }
            }
        } catch {
            condition.lock()
            failure = error
            stopped = true
            condition.broadcast()
            condition.unlock()
        }
    }

    package func request(_ key: ExpertKey, shouldContinue: () -> Bool) throws -> ExpertLoadRequest {
        let start = DispatchTime.now().uptimeNanoseconds
        condition.lock()
        defer {
            requestWaitSeconds += Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            condition.unlock()
        }
        let index = key.layer * 512 + key.expert
        guard index >= floor && index < count else {
            throw EngineError("Read-ahead demand for layer \(key.layer) is outside the live layers \(floor / 512)..<\(count / 512)")
        }
        while requests[index] == nil {
            if let failure { throw failure }
            guard !stopped, shouldContinue() else { throw IOOperationCancelled() }
            demanded.insert(index)
            condition.broadcast()
            _ = condition.wait(until: Date(timeIntervalSinceNow: 0.025))
        }
        guard !stopped, shouldContinue() else { throw IOOperationCancelled() }
        demanded.remove(index)
        return requests[index]!
    }

    /// Caller already retired every synchronous CPU/GPU consumer pin.
    package func release(_ keys: ArraySlice<ExpertKey>) {
        condition.lock()
        defer {
            condition.broadcast()
            condition.unlock()
        }
        for key in keys {
            if drop(key.layer * 512 + key.expert) { consumed += 1 }
        }
    }
    package func finishLayer(_ layer: Int) throws {
        condition.lock()
        defer {
            condition.broadcast()
            condition.unlock()
        }
        guard layer * 512 == floor, layer < count / 512 else { throw EngineError("Read-ahead layers must retire in order") }
        floor = (layer + 1) * 512
        demanded = demanded.filter { $0 >= floor }
        let unused = requests.keys.filter { $0 < floor }
        for key in unused { drop(key) }
        skipped += unused.count + (!routedOnly && next < floor ? (next..<floor).filter { !issued.contains($0) }.count : 0)
        hints.removeAll { $0 < floor }
        next = max(next, floor)
    }
    /// Idempotent; all reads join before the final producer handoff pins drop.
    /// Caller must have joined synchronous GPU consumers before entering here.
    /// The experts a tile of `layer` has just routed: read them now if the scope reads routed experts only.
    package func hint(layer: Int, experts: [Int]) {
        condition.lock()
        defer {
            condition.broadcast()
            condition.unlock()
        }
        guard routedOnly, !stopped else { return }
        for expert in experts {
            let index = layer * 512 + expert
            if index >= floor && index < count && !issued.contains(index) && hinted.insert(index).inserted { hints.append(index) }
        }
    }
    /// A sparse layer ends the whole-layer scan; the scope goes on reading what its tiles route.
    package func readRoutedOnly() {
        condition.lock()
        routedOnly = true
        condition.broadcast()
        condition.unlock()
    }
    package func close() {
        condition.lock()
        if closed {
            condition.unlock()
            return
        }
        stopped = true
        let current = Array(requests.values)
        condition.broadcast()
        condition.unlock()
        for request in current { _ = loader.cancel(request) }
        group.wait()
        for request in current { loader.joinDiscarding(request) }
        condition.lock()
        requests.removeAll()
        classRequests = classRequests.map { _ in 0 }
        demanded.removeAll()
        issued.removeAll()
        completed.removeAll()
        closed = true
        condition.unlock()
    }
    package func snapshot() -> Snapshot {
        condition.lock()
        defer { condition.unlock() }
        var result = Snapshot(
            submitted: submitted, joined: joined, consumed: consumed, skipped: skipped,
            outOfOrderRetirements: outOfOrderRetirements,
            retained: requests.count, maximumRetained: maximumRetained, maximumPending: maximumPending,
            requestWaitSeconds: requestWaitSeconds, closed: closed)
        result.demandBypasses = demandBypasses
        result.pendingDemands = demanded.count
        return result
    }
}
