import CExactIO
import Darwin
import Foundation
import Metal
import Synchronization

/// What a family engine's forward pass is built from (GLM-5.3-Flash, DeepSeek-V4.1-Flash): the GPU queue, one command
/// buffer and encoder filled at a time and flushed where the host needs a result (the router), reusable working
/// buffers, ggml matrices, and the routed-expert step (top-k on the host, records read into the slot pool, each used
/// expert run over its rows). Decode is one row, a prompt many; the code is the same.
package class FamilyRunner: @unchecked Sendable {
    /// A feed-forward block: SwiGLU with a gate, squared ReLU without one (NemoChonk).
    package struct FFN {
        let gate: FamilyWeights.Matrix?
        let up, down: FamilyWeights.Matrix
        package init(gate: FamilyWeights.Matrix?, up: FamilyWeights.Matrix, down: FamilyWeights.Matrix) {
            self.gate = gate
            self.up = up
            self.down = down
        }
    }
    package typealias Ref = FamilyKernels.Ref

    let weights: FamilyWeights
    package var experts: FamilyExperts!
    let kernels: FamilyKernels
    let matrices: GGMLMatrixKernels
    let queue: MTLCommandQueue
    let g: ModelGeometry
    let hidden: Int
    package let contextLimit: Int
    /// Rows a prompt is cut into inside a layer (attention working memory scales with it).
    let chunk = 256
    /// Rows of a prompt each expert call takes (a prompt is cut into slices of this many rows, as it always was).
    package static let promptSlice = 2048
    /// Rows from which a prompt call is expected to use nearly every expert of the next MoE layer
    /// (`PromptReadRows.minimum`: GLM 246, DeepSeek 439), so `moe` reads that layer's first wave ahead. It changes only
    /// which reads are issued and when, never the output.
    package var readAheadRows: Int { PromptReadRows.minimum(expertsPerToken: g.expertsPerToken, experts: g.experts) }
    /// Rows the next layer's router is run for beside this layer's (the working memory planned for it): decode's one
    /// with `guessesNext`, and every row of a prompt call shorter than `readAheadRows`, whose layer union is too far
    /// from the whole layer to read it blind (`guessesAhead`).
    func guessRows(_ rows: Int) -> Int { rows == 1 ? (guessesNext ? 1 : 0) : min(rows, readAheadRows - 1) }
    /// Whether a call of `rows` reads the next layer's experts ahead from that router's picks. Reads only.
    func guessesAhead(_ rows: Int) -> Bool { readsShortPromptsAhead && rows > 1 && rows < readAheadRows && !generationBlock }
    /// Off: short prompt calls read nothing ahead, as before 3.3.5 (checks and `origami_tune`'s `family_short_read_ahead`).
    package var readsShortPromptsAhead = true
    /// A long prompt call also reads ahead the first wave of a MoE layer no MoE layer comes right before: the call's first
    /// (from the call's start) and, in NemoChonk, each after layers without experts (from the MoE layer before them), so
    /// the drives work through the layers between instead of the GPU waiting on a whole layer's reads. Reads only. Off:
    /// as before 3.5.1.2 (the prefill bench's `noacross`).
    package var readsAcrossLayers = true
    /// `layer`'s first wave (experts 0 ..< half its slots; a long call uses nearly all), read on another thread.
    func readFirstWaveAhead(_ layer: Int) {
        experts.readAhead(layer: layer, experts: Array(0..<min(g.experts, max(1, experts.slots(layer: layer) / 2))))
    }
    /// A prompt call of `rows` (`forwardPass`): its first MoE layer is read beside the layers before it and its own
    /// attention (not the last layer: a prompt runs only its last row's experts there).
    package func readFirstMoELayerAhead(rows: Int) {
        guard readsAcrossLayers, rows >= readAheadRows, experts != nil,
            let first = (0..<g.layers - 1).first(where: { experts.slots(layer: $0) > 0 })
        else { return }
        readFirstWaveAhead(first)
    }
    /// Performance cores (`hw.perflevel0`; all cores where it is missing): a prompt's top-k is split over them, as an
    /// efficiency core's share would finish last.
    static let performanceCores: Int = {
        var count: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("hw.perflevel0.logicalcpu", &count, &size, nil, 0) == 0 && count > 0
            ? Int(count) : ProcessInfo.processInfo.activeProcessorCount
    }()
    /// Slices one forward pass reads (`promptRows`): each layer's experts are read once for all of them, not once a
    /// slice, which nearly every slice uses whole. Set by `slicePrompts` before the expert pool is sized.
    package private(set) var promptSlices = 1
    private var selectedPrefillSlices: Int?
    /// Slices a call of the prompt being read takes when more than `promptSlices` (`planPrompt`).
    private var plannedSlices: Int?
    /// Most slices a call takes, whatever memory allows: a cancelled read keeps the calls that finished and loses the one it
    /// is in, so a client that gives up on a long prompt and sends it again still gets to its end.
    package static let mostSlices = 16
    /// The request's grouping, bounded by the working memory reserved at load, or by the prompt's loan (`planPrompt`)
    /// unless a smaller grouping is chosen. Changing it allocates nothing.
    package var prefillSlices: Int {
        get { selectedPrefillSlices.flatMap { $0 < promptSlices ? $0 : nil } ?? plannedSlices ?? promptSlices }
        set { selectedPrefillSlices = max(1, min(newValue, promptSlices)) }
    }
    package var promptRows: Int { Self.promptSlice * prefillSlices }
    package private(set) var position = 0
    /// The quality dial every MoE layer routes with; the serving backend sets it to exact for prompts.
    package var routing = QualityDial.exact
    /// The router's selection bias is added to its logits, not its probabilities (NemoChonk Flash).
    var routerBiasOnLogits = false
    /// Benches only: runs before each decode layer's experts (a pause, as a read leaves the GPU idle:
    /// `--bench-family-prefill`), given now.
    package var benchBeforeExperts: ((DispatchTime) -> Void)?
    package var routeTrace: FamilyRouteTrace?
    package let wantsRouteTrace = ProcessInfo.processInfo.environment["ORIGAMI_FAMILY_ROUTE_TRACE"] == "1"
    package var shouldContinue: () -> Bool = { true }
    /// A prompt call's share of its layers begun (0 ..< 1), at each layer: one call reads every row through a layer
    /// before the next, so its rows are all done only at the end (`FamilyServingBackend` turns this into tokens read).
    package var layerProgress: ((Double) -> Void)?

    /// Where forward time goes (seconds, summed over calls): waiting for the GPU, the GPU's own execution time, waiting
    /// for expert reads, and in all; `commits` counts the command buffers committed, `longest` is the longest one's GPU
    /// time and `longestStep` its label, `largestWork` the most multiply-adds one held. `gpuByCommandLabels` groups whole
    /// buffers by their open-time label; a buffer can contain later phases too, so these are diagnostic labels, not
    /// exclusive phase timings.
    package struct Timing: Sendable {
        package var gpuWait = 0.0, reads = 0.0, total = 0.0, calls = 0, gpu = 0.0, commits = 0, longest = 0.0, largestWork = 0.0
        /// Completed buffers that ran longer than `CommandBudget.seconds`.
        package var overBound = 0
        package var longestStep = ""
        package var gpuByCommandLabels: [String: Double] = [:]
        package init() {}
    }
    package var timing: Timing {
        timingLock.lock()
        defer { timingLock.unlock() }
        return timingState
    }
    private var timingState = Timing()
    /// Benches: the longest buffer counted from now.
    package func resetLongestBuffer() {
        timingLock.lock()
        timingState.longest = 0
        timingLock.unlock()
    }
    private let timingLock = NSLock()
    private var command: MTLCommandBuffer?
    private var openEncoder: MTLComputeCommandEncoder!
    /// The open buffer's encoder was taken since `open`: without that the buffer is empty (`end`).
    private var encoderTaken = false
    package var encoder: MTLComputeCommandEncoder! {
        get {
            encoderTaken = true
            return openEncoder
        }
        set { openEncoder = newValue }
    }

    package init(weights: FamilyWeights, context: Int) throws {
        self.weights = weights
        g = weights.geometry
        guard let queue = weights.device.makeCommandQueue() else { throw EngineError("No Metal command queue") }
        self.queue = queue
        kernels = try FamilyKernels(device: weights.device)
        matrices = try GGMLMatrixKernels(device: weights.device)
        hidden = g.hidden
        contextLimit = min(context, g.context)
        stateCapacity = contextLimit
    }

    /// The expert slot pool, its slots counted for the most it may hold (`poolMaximum`): `budget` bytes
    /// (`expert_memory`), else what `memoryLimit`, else OrigamiPlan's automatic memory, leaves once the dense weights,
    /// working buffers and the whole context's state are counted (`expertBudget`), with the per-position state past
    /// `stateCapacity` (not allocated) lent on top; `reserveState` takes it back before the state needs it. With
    /// `ledger` (the memory governor's), the weights and working buffers, the state and every slab are reserved in it.
    /// Automatic mode fits free memory; explicit mode targets the chosen allowance unless macOS already reports
    /// pressure. Returns free memory before the pool.
    /// A context kept in files counts as held state (`countsFileState`); when the model would then not start, it starts
    /// with that context left to macOS's paging, uncounted, as a context larger than memory always was.
    func makeExperts(budget: UInt64?, memoryLimit: UInt64?, ledger: MemoryLedger?) throws -> UInt64 {
        do { return try planExperts(budget: budget, memoryLimit: memoryLimit, ledger: ledger) } catch let error as EngineError
            where error.code == "insufficient_memory" && contextFolder != nil && countsFileState && self.ledger == nil
        {
            // Nothing is held yet: every reservation of a failed plan was released, and the pool is rebuilt.
            uncountedFileState = positionStateBytes(at: contextLimit)
            stateBytes -= uncountedFileState
            countsFileState = false
            return try planExperts(budget: budget, memoryLimit: memoryLimit, ledger: ledger)
        }
    }
    private func planExperts(budget: UInt64?, memoryLimit: UInt64?, ledger: MemoryLedger?) throws -> UInt64 {
        // Startup reserves one real one-row forward plan and the mandatory expert floor, not the largest prompt step.
        // Larger requests admit their actual geometry before any scratch allocation (`prepareScratch`).
        let counts =
            try scratchCompactionEnabled
            ? ScratchLifetimeCompaction.familyPlan(scratchPlan(rows: 1), compact: true).counts
            : scratchPlan(rows: 1)
        let minimum = try counts.values.reduce(UInt64(0)) { total, count in
            let bytes = UInt64(try Self.scratchLength(count))
            let (sum, overflow) = total.addingReportingOverflow(bytes)
            guard !overflow else { throw EngineError("Startup scratch capacity overflow", code: "insufficient_memory") }
            return sum
        }
        currentWorkingBytes.store(minimum, ordering: .relaxed)
        let free = availableMemoryBytes()
        let limit = try memoryLimit ?? OrigamiPlan.automaticMemory(host: .current())
        let lent = lendsState ? positionStateBytes(at: contextLimit) - positionStateBytes(at: stateCapacity) : 0
        poolMaximum = budget ?? expertBudget(within: limit) + lent
        lendsPromptWorking = budget == nil
        // A limit without room for two layers' experts per token is refused (insufficient_memory); a busy Mac only starts small.
        let start = try FamilyExperts.startBytes(weights)
        if budget == nil { try requireLimit(limit, start: start, floor: 0, margin: ledger?.transientMargin ?? 0) }
        // Capacity is metadata only. A measured working plan can lend unused scratch without rebuilding pools;
        // the active startup limit still charges the full allowance until the first completed-boundary plan.
        experts = try FamilyExperts(weights: weights, budget: poolMaximum + (lendsPromptWorking ? workingBytes : 0))
        guard poolMaximum >= experts.leastBytes else {
            throw EngineError(
                "\(OrigamiPlan.gigabytes(poolMaximum)) is left for experts and they need at least \(OrigamiPlan.gigabytes(experts.leastBytes))",
                code: "insufficient_memory")
        }
        if let ledger {
            // Fixed owners and the rounded physical two-wave cache floor must fit before any slab can be allocated.
            let fixed = UInt64(weights.residentBytes) + workingBytes + heldState
            try requireLimit(ledger.ceiling, start: 0, floor: experts.leastAllocatedBytes, margin: ledger.transientMargin)
            // Startup allocations were pre-admitted individually. Only final owner bookkeeping follows this handoff;
            // no new buffer is allocated before the complete fixed/state reservation set succeeds.
            weights.endStartup()
            var admitted: [MemoryLedger.Reservation] = []
            do {
                let dense = try ledger.reserve(bytes: UInt64(weights.residentBytes), category: "family-dense")
                admitted.append(dense)
                let working = try ledger.reserveAllowance(bytes: workingBytes, category: "family-working")
                admitted.append(working)
                let state = try ledger.reserve(bytes: fixedStateBytes, category: "family-state")
                admitted.append(state)
                let positions = try ledger.reserve(bytes: positionStateBytes(at: stateCapacity), category: "family-state")
                admitted.append(positions)
                denseReservation = dense
                workingReservations = [(working, workingBytes)]
                stateReservation = state
                positionReservation = positions
            } catch {
                for reservation in admitted { try? ledger.release(reservation) }
                throw error
            }
            if ledger.usesAvailableMemoryFloor {
                // Working buffers are not allocated yet: free memory reaches the floor once they are. Nor are a
                // context file's pages in memory yet: they come out of what is free.
                let held = UInt64(weights.residentBytes) + heldState - (countsFileState ? fileStateBytes : 0)
                ledger.setUsable(held + free > ledger.availableFloorBytes ? held + free - ledger.availableFloorBytes : 0)
            } else if MemoryPressureLevel.current()?.isElevated == true {
                ledger.setUsable(fixed + experts.leastAllocatedBytes)
            } else {
                ledger.setUsable(ledger.maximumUsableBytes)
            }
            self.ledger = ledger
            experts.ledger = ledger
            reconcilePhysicalAdmission()
        }
        experts.admitPrefetchObservations()
        if wantsRouteTrace, let ledger {
            routeTrace = FamilyRouteTrace(
                layers: g.layers, experts: g.experts, ranks: g.expertsPerToken,
                ledger: ledger, retainingBytes: experts.leastAllocatedBytes)
        }
        experts.setLimit(bytes: poolTarget())
        return free
    }

    /// The least memory limit `makeExperts` starts with: the dense weights, working buffers and held state, then for the
    /// experts the larger of their slab-rounded two-wave floor (`floor`, with the ledger's `margin`) and the budget every
    /// pool's share needs (`start`, `FamilyExperts.startBytes`) less the working buffers lent to it.
    func leastLimit(start: UInt64, floor: UInt64, margin: UInt64) -> UInt64 {
        let lent = lendsPromptWorking ? workingBytes : 0
        return UInt64(weights.residentBytes) + workingBytes + heldState + max(floor + margin, start > lent ? start - lent : 0)
    }
    /// The least memory limit this model starts with at its context (`leastLimit`), as `/v1/status` reports it.
    package var minimumLimit: UInt64 {
        leastLimit(start: experts.startBytes, floor: experts.leastAllocatedBytes, margin: ledger?.transientMargin ?? 0)
    }
    /// The refusal when the smallest limit that works (`least`) is more than this Mac allows (`maximum`), or nil.
    package static func beyondThisMac(least: UInt64, maximum: UInt64) -> EngineError? {
        guard least > maximum else { return nil }
        return EngineError(
            "this model does not fit this Mac at this context: the smallest memory limit that works is "
                + "\(OrigamiPlan.gigabytes(least)) and this Mac allows at most \(OrigamiPlan.gigabytes(maximum)); use a smaller context "
                + "or a model that needs less memory",
            code: "insufficient_memory")
    }

    /// Refuses a `limit` under `leastLimit`, saying what is short.
    private func requireLimit(_ limit: UInt64, start: UInt64, floor: UInt64, margin: UInt64) throws {
        let least = leastLimit(start: start, floor: floor, margin: margin)
        guard limit < least else { return }
        if let refusal = Self.beyondThisMac(
            least: least, maximum: WiredMemoryPolicy.maximumBudgetBytes(physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory))
        {
            throw refusal
        }
        // Tenths of a GB, or MB under 1 GB; what is short rounded up, what is left down, so the two never read as equal.
        func size(_ bytes: UInt64, up: Bool = false) -> String {
            let (unit, name) = bytes >= 1_000_000_000 ? (UInt64(100_000_000), "GB") : (1_000_000, "MB")
            let units = (bytes + (up ? unit - 1 : 0)) / unit
            return name == "GB" ? "\(units / 10).\(units % 10) GB" : "\(units) MB"
        }
        let fixed = UInt64(weights.residentBytes) + workingBytes + heldState
        throw EngineError(
            "the model does not fit in a \(size(limit)) limit: after \(size(UInt64(weights.residentBytes))) of dense weights, "
                + "\(size(workingBytes)) of working buffers and \(size(heldState)) of context state, "
                + "\(size(limit > fixed ? limit - fixed : 0)) is left for experts and they need at least \(size(least - fixed, up: true)); "
                + "the smallest limit that works is \(size(least, up: true)), or use a smaller context",
            code: "insufficient_memory")
    }

    /// The memory governor's ledger (`makeExperts`), and the state's reservation in it (`reserveState` moves it).
    package var ledger: MemoryLedger?
    private var denseReservation: MemoryLedger.Reservation?
    private var stateReservation: MemoryLedger.Reservation?
    private var positionReservation: MemoryLedger.Reservation?
    deinit {
        for reservation in [denseReservation, stateReservation, positionReservation].compactMap({ $0 }) {
            try? ledger?.release(reservation)
        }
        for (reservation, _) in workingReservations { try? ledger?.release(reservation) }
    }
    /// The most the expert slots may hold: `expert_memory`, else what the memory limit leaves with the state not held lent
    /// on top (`reserveState` moves it with the state).
    package var poolMaximum: UInt64 = 0
    /// Optional tool-boundary state, charged against the expert pool while it is retained.
    package var toolAnchorBytes: UInt64 = 0
    /// Optional per-model CPU caches remain charged when sizing expert capacity. Subclasses own and retire them.
    package var optionalModelCacheBytes: UInt64 {
        (experts?.observationReservedBytes ?? 0) + (routeTrace == nil ? 0 : FamilyRouteTrace.reservedBytes)
    }
    /// The conversation state held in memory now.
    package var heldState: UInt64 { fixedStateBytes + positionStateBytes(at: stateCapacity) }
    private var fixedStateBytes: UInt64 { stateBytes - positionStateBytes(at: contextLimit) }
    /// What the expert slots may hold: `maximum`, within what the governor's budget leaves once the dense weights,
    /// working buffers and `state` are counted.
    package func poolTarget(maximum: UInt64? = nil, state: UInt64? = nil, working: UInt64? = nil) -> UInt64 {
        let maximum = maximum ?? poolMaximum
        let optional = toolAnchorBytes + optionalModelCacheBytes
        let limit = maximum > optional ? maximum - optional : 0
        guard let ledger else { return limit }
        let others = UInt64(weights.residentBytes) + max(working ?? workingBytes, workingRetainedBytes) + (state ?? heldState) + optional
        let overhead = ledger.physicalOverheadBytes
        let physicalOwners = overhead < ledger.ceiling ? ledger.ceiling - overhead : 0
        let usable = min(ledger.usableBytes, physicalOwners)
        return min(limit, usable > others ? usable - others : 0)
    }
    /// The memory governor's trim (`FamilyServingBackend.trimExperts`, on the governor's thread): the limit fitted to
    /// `poolTarget` now when no request runs (`idle`); else only `trimWanted` is set, as the target reads the state the
    /// request may be reallocating, and the next MoE layer's start or the request's end fits it (`fitIfTrimmed`). The
    /// Cache-owned bytes retired now. A deferred request reports zero until the safe boundary actually retires it.
    package func trimExperts(idle: Bool) -> UInt64 {
        guard idle else {
            trimLock.lock()
            trimWanted = true
            trimLock.unlock()
            return 0
        }
        let resident = experts.residentBytes
        fitExperts()
        return UInt64(max(0, resident - experts.residentBytes))
    }
    private var trimWanted = false
    private var hasPendingTrim: Bool {
        trimLock.lock()
        defer { trimLock.unlock() }
        return trimWanted
    }
    /// Decode reads the next MoE layer's guessed experts while this one runs (`moe`'s `next`), as `FamilyPrefetchPolicy`
    /// admits them. Measured on an M2 Pro with one external SSD and a hot copy: DeepSeek-V4.1 decodes 12-29% faster with
    /// it; GLM-5.3 about 10% faster (a third fewer demand misses) once the policy judged ranks by the reads they start. A
    /// model may set its own default.
    package class var guessesByDefault: Bool { true }
    /// Each MoE layer commits its router and then its shared expert before the host waits for the router, and decode
    /// commits its routed experts as soon as they are encoded, so the GPU works while the host picks, reads and encodes
    /// (the same commands in the same order: BITWISE). Off: the router's waited flush first, the experts committed with
    /// the next layer's router (checks compare the two).
    nonisolated(unsafe) package static var overlapsRouting = true
    /// Decode encodes and commits its resident experts' gate, up and down while the missing ones are read
    /// (`FamilyExperts.fetch`'s `ready`), the rest once they are in, and the weighted add over all in expert order: the
    /// same bits (each expert's output its own row; `add_weighted_rows_at` adds as `add_weighted_rows` does). Off: all
    /// once read.
    nonisolated(unsafe) package static var runsResidentFirst = true
    package lazy var guessesNext = Self.guessesByDefault
    private let trimLock = NSLock()
    /// The limit fitted to `poolTarget`: at a request's start, for a trim that arrived while one ran, and once the
    /// governor raised its budget again.
    /// What bounds the expert slots now, in plain words (status says it when the cache shrank).
    private var limitReason: String {
        guard let ledger else { return "the conversation state and working buffers took more of the memory limit" }
        let overhead = ledger.physicalOverheadBytes
        if (overhead < ledger.ceiling ? ledger.ceiling - overhead : 0) < ledger.usableBytes {
            return "memory the process holds outside its own buffers (\(OrigamiPlan.gigabytes(overhead))) leaves less room"
        }
        if ledger.usableBytes < ledger.maximumUsableBytes {
            return "macOS asked for memory back, and the memory governor lowered the budget to \(OrigamiPlan.gigabytes(ledger.usableBytes))"
        }
        return "the conversation state and working buffers took more of the memory limit"
    }
    package func fitExperts() {
        trimLock.lock()
        trimWanted = false
        trimLock.unlock()
        let target = poolTarget()
        if target != experts.budget || experts.limitsBehind {
            experts.setLimit(bytes: target, why: limitReason)
        } else {
            experts.rebalance()
        }
    }
    /// `fitExperts` if a trim arrived while the request ran, or the budget grew back (automatic: by 256 MB or more; a long reply
    /// squeezed early would otherwise keep its few slots to the end): called where no GPU work uses an expert slot and
    /// no fetch runs (a MoE layer after its router's wait, where only its shared expert may still run, before its wave
    /// size is read; the request's end).
    package func fitIfTrimmed() {
        trimLock.lock()
        let wanted = trimWanted
        trimLock.unlock()
        let hysteresis: UInt64 = ledger?.budgetMode == .explicit ? 0 : 256_000_000
        if wanted || experts.limitsBehind || poolTarget() > experts.budget + hysteresis { fitExperts() }
    }

    /// Startup/maximum first-slice allowance. Once a forward plan is available only its actual page-rounded scratch
    /// remains reserved; the rest can be lent to the expert cache.
    package static let baseWorkingBytes: UInt64 = 3 << 29
    private let currentWorkingBytes = Atomic<UInt64>(FamilyRunner.baseWorkingBytes)
    /// The working set's current allowance, also read by the status thread.
    package var workingBytes: UInt64 { currentWorkingBytes.load(ordering: .relaxed) }
    private var prefillWorkingBytes: UInt64 = FamilyRunner.baseWorkingBytes
    /// The working bytes of one prompt slice past the first (`slicePrompts`).
    private var sliceWorkingBytes: UInt64 = 0
    private var workingReservations: [(MemoryLedger.Reservation, UInt64)] = []
    private var lendsPromptWorking = false
    /// Also read by the memory governor's thread (`ownFiles`).
    private let decoding = Atomic<Bool>(false)
    private var decodeWorkingSet: Bool {
        get { decoding.load(ordering: .relaxed) }
        set { decoding.store(newValue, ordering: .relaxed) }
    }
    /// Scoped to an explicitly requested generation block, never inferred from its row count.
    private var generationBlock = false
    /// A speculative verify block (`FamilyVerifying.verify`): each row's routed experts run as one-row decode runs them.
    var verifiesRows = false
    /// Speculative decode since start (`FamilySpeculation`): verify rounds, drafted and accepted tokens, pauses.
    package var speculationCounts = (rounds: 0, drafted: 0, accepted: 0, paused: 0, draftSeconds: 0.0, roundSeconds: 0.0)
    /// Whether prompt-only workspace has been released for generation (one row or an explicit small block).
    package var isDecodePhase: Bool { decodeWorkingSet }
    /// Checks only: the reserve `slicePrompts` fits slices in, in place of this Mac's.
    nonisolated(unsafe) package static var promptReserve: Double?
    /// Sets `promptSlices` from the bytes a prompt row's working buffers take (`rowBytes`): up to four, no more than
    /// the context holds, and as many past the first as 1/32 of the Mac's memory (at most 2.5 GB) holds, which the
    /// working buffers then count. Before `makeExperts`, so the pool is sized without it.
    func slicePrompts(rowBytes: Int) {
        let reserve = Self.promptReserve ?? min(2.5e9, Double(ProcessInfo.processInfo.physicalMemory) / 32)
        let slice = Self.promptSlice
        promptSlices = max(1, min(4, (contextLimit + slice - 1) / slice, 1 + Int(reserve / Double(slice * rowBytes))))
        sliceWorkingBytes = UInt64(slice * rowBytes)
        prefillWorkingBytes = Self.baseWorkingBytes + UInt64(promptSlices - 1) * sliceWorkingBytes
        currentWorkingBytes.store(prefillWorkingBytes, ordering: .relaxed)
    }

    /// Before a prompt of `rows` new rows: when it has more slices than `promptSlices`, its calls may take as many as the
    /// expert pool can lend the working memory for (each layer's experts are read once a call, and a slice nearly uses
    /// them all): at most half of what the pool could hold with no working memory, never below its two-wave floor. The
    /// ledger admits each call's actual scratch as before (`prepareScratch` trims the pool first), and `beginDecode`
    /// returns it. Only with an automatic pool (`expert_memory` is a fixed cap) and no smaller grouping chosen.
    package func planPrompt(rows: Int) {
        plannedSlices = nil
        prefillWorkingBytes = Self.baseWorkingBytes + UInt64(promptSlices - 1) * sliceWorkingBytes
        let slices = (rows + Self.promptSlice - 1) / Self.promptSlice
        guard slices > prefillSlices, prefillSlices == promptSlices, lendsPromptWorking, sliceWorkingBytes > 0, let experts else { return }
        let room = poolTarget(maximum: poolMaximum + workingBytes, working: 0)
        let floor = experts.leastAllocatedBytes
        let lendable = min(room / 2, room > floor ? room - floor : 0)
        let fits = lendable > Self.baseWorkingBytes ? 1 + Int((lendable - Self.baseWorkingBytes) / sliceWorkingBytes) : 1
        let planned = min(slices, fits, Self.mostSlices)
        guard planned > promptSlices else { return }
        plannedSlices = planned
        prefillWorkingBytes = Self.baseWorkingBytes + UInt64(planned - 1) * sliceWorkingBytes
    }

    /// The next forward plan reclaims its exact scratch requirement before allocation. A complete prompt-cache
    /// hit need not reserve the maximum prompt grouping. Neither phase transition opens an encoder.
    package func beginPrefill() throws {
        experts?.abandonPrefetchObservation()
        decodeWorkingSet = false
    }

    /// Release prompt references only after the preceding GPU work and autorelease pool finish. The first decode
    /// forward admits its exact plan; no fixed 1.5 GiB scratch reservation remains idle throughout a long reply.
    package func beginDecode() {
        guard !decodeWorkingSet else { return }
        autoreleasepool {
            releasePromptReferences()
            scratch.removeAll(keepingCapacity: true)
        }
        decodeWorkingSet = true
        planPrompt(rows: 0)
        // A prompt read through: its buffers may grow back (`commitLimit`).
        commandBudget.recover()
        // Shrinking cannot exceed the ledger's cap or require a new allocation.
        try? adjustWorkingAllowance(to: 0)
        reconcilePhysicalAdmission()
        if experts != nil { fitExperts() }
    }

    /// Phase boundaries have joined their GPU users. Wired dense/cache buffers prove a conservative
    /// resident subset; unwired state, escaped slabs and prospective scratch never justify lowering
    /// an earlier overhead observation. This samples phases, not each layer/token.
    private func reconcilePhysicalAdmission(footprint: UInt64? = nil, lowering: Bool = false) {
        guard let ledger, ledger.budgetMode == .explicit else { return }
        let resident = UInt64(weights.wiredBytes) + UInt64(experts?.wiredBytes ?? 0)
        ledger.reconcilePhysicalOverhead(footprint: footprint, residentOwnedBytes: resident, lowering: lowering)
    }

    /// Called only with no encoder. Planning reclaims space from experts before individual allocation admission;
    /// retained old buffers keep their own ledger charge until the last Metal owner releases them.
    private func adjustWorkingAllowance(to requested: UInt64) throws {
        let wanted = max(requested, workingRetainedBytes)
        let previous = workingBytes
        // Startup reserves the maximum before the first plan exists. Once planned, each actual buffer carries
        // its own reservation (including escaped old buffers); no unallocated allowance is double charged.
        for (reservation, _) in workingReservations { try ledger?.release(reservation) }
        let removedAllowance = !workingReservations.isEmpty
        workingReservations.removeAll()
        if removedAllowance { reconcilePhysicalAdmission() }
        guard wanted != previous else { return }
        let maximum =
            lendsPromptWorking
            ? (wanted > previous
                ? (poolMaximum > wanted - previous ? poolMaximum - (wanted - previous) : 0)
                : poolMaximum + previous - wanted) : poolMaximum
        if wanted > previous {
            experts?.setLimit(
                bytes: poolTarget(maximum: maximum, working: wanted), why: "reading the prompt borrowed working memory from it")
        }
        poolMaximum = maximum
        currentWorkingBytes.store(wanted, ordering: .relaxed)
    }

    /// Model fields which also hold scratch buffers must let them go before the working-set loan is made.
    func releasePromptReferences() {}
    /// What a memory limit leaves the expert slots once the dense weights, the working buffers and the conversation
    /// state (`stateBytes`, the whole context's) are counted.
    func expertBudget(within limit: UInt64) -> UInt64 {
        let held = UInt64(weights.residentBytes) + workingBytes + stateBytes
        return limit > held ? limit - held : 0
    }
    /// The conversation state's allocation for the whole context (without a per-position part on disk), set once the
    /// model has allocated it.
    var stateBytes: UInt64 = 0

    // MARK: the per-position state, lent to the expert slots

    /// The model's conversation state at `position` (`FamilyModel.stateParts`; each model's own).
    package func stateParts(at position: Int) -> [(buffer: MTLBuffer, bytes: Int)] { [] }
    package func stateBytes(at tokens: Int) -> UInt64 { UInt64(stateParts(at: tokens).reduce(0) { $0 + $1.bytes }) }
    /// Per-position allocation bytes, including padding rows. A context in files counts in full (`countsFileState`):
    /// it is never lent to the expert slots, and the GPU driver keeps its buffers in memory whole while it works.
    package func positionStateBytes(at capacity: Int) -> UInt64 { 0 }
    /// Publish replacement buffers only after every allocation and prefix copy succeeds.
    func allocatePositionState(_ capacity: Int) throws { try allocatePositionState(capacity, grow: regrown) }
    package func allocatePositionState(_ capacity: Int, grow: (MTLBuffer?, Int) throws -> MTLBuffer) throws {}
    /// Held while `reserveState` replaces the per-position buffers and while `stateParts` reads them: `/v1/status`
    /// reads the state's size on its own thread while a request runs.
    let stateLock = NSLock()
    /// A per-position buffer of `count` floats in place of `old`, holding its bytes up to the shorter one's length: every
    /// part `stateParts` names is a prefix of its buffer, so the conversation's rows are copied byte for byte.
    package func regrown(_ old: MTLBuffer?, _ count: Int) throws -> MTLBuffer {
        let buffer = try stateBuffer(count)
        if let old { buffer.contents().copyMemory(from: old.contents(), byteCount: min(old.length, buffer.length)) }
        return buffer
    }
    /// Positions an empty conversation's per-position state holds, and the step it grows in.
    package static let stateBase = 4096
    /// Positions the per-position state buffers hold (the context's unless `lendsState`).
    package private(set) var stateCapacity: Int
    /// Whether the per-position state past `stateCapacity` is lent to the expert slots: kept in memory, with no set
    /// `expert_memory`. Set before the state is first allocated.
    var lendsState = false { didSet { stateCapacity = lendsState ? min(contextLimit, Self.stateBase) : contextLimit } }
    /// The positions a state holding `capacity` takes for `positions` at `position`: an empty conversation's is fitted
    /// (whole `stateBase` steps), and a longer one grows to that too, so a reply growing past it copies its rows once in
    /// `stateBase` tokens and the expert slots give up one step, not the state's size again; never past `limit`.
    package static func grownCapacity(for positions: Int, position: Int, holding capacity: Int, limit: Int) -> Int {
        let fit = min(limit, max(1, (positions + stateBase - 1) / stateBase) * stateBase)
        return position == 0 || positions > capacity ? fit : capacity
    }
    /// Makes the per-position state hold `positions` (at most the context), between forward passes. The expert slots
    /// give up the bytes it adds before the buffers take them, and take back what a smaller one frees; the buffers are
    /// reallocated (GPU buffers may be committed whole, so lazy pages would not lend anything) with their rows copied.
    /// At position 0 no row is live: the old buffers go first, so a new conversation never holds both sizes.
    package func reserveState(_ positions: Int) throws { try reserveState(positions, grow: regrown) }
    /// The supplied allocator also lets the fixture exercise a partial replacement failure through real admission;
    /// `footprint` stands in for the measured process footprint in checks.
    package func reserveState(
        _ positions: Int, grow: (MTLBuffer?, Int) throws -> MTLBuffer, footprint: (() -> UInt64)? = nil
    ) throws {
        guard lendsState else { return }
        let capacity = Self.grownCapacity(for: positions, position: position, holding: stateCapacity, limit: contextLimit)
        guard capacity != stateCapacity else { return }
        if position == 0 && stateCapacity > 0 {
            // Kernels read rows below the position only, so nothing here is worth copying or keeping alongside the
            // new buffers. A later denial leaves capacity 0, consistently charged; the next request allocates.
            let held = positionStateBytes(at: stateCapacity)
            let empty = positionStateBytes(at: 0)
            stateLock.lock()
            do { try autoreleasepool { try allocatePositionState(0) { _, count in try stateBuffer(count) } } } catch {
                stateLock.unlock()
                throw error
            }
            stateCapacity = 0
            stateLock.unlock()
            poolMaximum += held - empty
            if let ledger, let old = positionReservation { try? ledger.shrink(old, to: empty) }
        }
        let held = positionStateBytes(at: stateCapacity)
        let wanted = positionStateBytes(at: capacity)
        let maximum = poolMaximum + held > wanted ? poolMaximum + held - wanted : 0
        // With live rows, old and new position buffers coexist until publication: the expert cache lends the complete
        // new allocation, and a denied reservation or failed allocation leaves the old state intact.
        let target = poolTarget(maximum: maximum, state: heldState + wanted)
        let physicalShortfall = ledger?.physicalAllocationShortfall(bytes: wanted, footprint: footprint?()) ?? 0
        let physicalTarget = UInt64(experts.residentBytes) > physicalShortfall ? UInt64(experts.residentBytes) - physicalShortfall : 0
        experts.setLimit(
            bytes: physicalShortfall > 0 ? min(target, physicalTarget) : target, why: "the conversation state grew to \(capacity) positions"
        )
        let replacement: MemoryLedger.Reservation?
        do {
            replacement = try admitState(bytes: wanted, footprint: footprint)
        } catch {
            fitExperts()
            throw error
        }
        stateLock.lock()
        do { try autoreleasepool { try allocatePositionState(capacity, grow: grow) } } catch {
            stateLock.unlock()
            if let replacement { try? ledger?.release(replacement) }
            fitExperts()
            throw error
        }
        stateCapacity = capacity
        stateLock.unlock()
        poolMaximum = maximum
        if let ledger {
            if let old = positionReservation { try? ledger.release(old) }
            positionReservation = replacement
        }
        experts.setLimit(bytes: poolTarget())
    }
    /// The state's physical admission. Pages of slabs or buffers just released can take hundreds of ms to leave the
    /// footprint, so while the charged owners fit, it waits for them (`ReclamationWait`), then once more with the
    /// expert slots at their floor, before it is denied. It probes without reserving until the probe fits: a failed
    /// reservation would count those pages in `physicalOverhead` for good. With live rows the wait ignores
    /// cancellation (at most about 2 s) and a denial leaves the old state whole, so the conversation survives both.
    private func admitState(bytes: UInt64, footprint: (() -> UInt64)?) throws -> MemoryLedger.Reservation? {
        guard let ledger else { return nil }
        func short() -> UInt64 { ledger.physicalAllocationShortfall(bytes: bytes, footprint: footprint?()) }
        let live = position > 0
        for floor in [false, true] {
            if floor { autoreleasepool { experts.setLimit(bytes: 0, why: "the conversation state needed the memory") } }
            if short() > 0, ledger.physicalAllocationShortfall(bytes: bytes, footprint: 0) == 0 {
                try ReclamationWait.wait(shouldContinue: live ? { true } : shouldContinue) { short() == 0 }
            }
            guard short() == 0 else { continue }
            // A logical denial gets the floor's second chance too.
            do {
                if let reservation = try ledger.reservePhysicalIfAvailable(bytes: bytes, category: "family-state", footprint: footprint?())
                {
                    return reservation
                }
            } catch let error as EngineError where error.code == "insufficient_memory" {}
        }
        throw EngineError(
            "This conversation needs \(OrigamiPlan.gigabytes(bytes)) of memory that is not free now; close other apps, or keep "
                + "the context in files: `origami config set context_on_disk true`, then reload the model",
            code: "insufficient_memory")
    }

    // MARK: command buffers

    /// Multiply-adds encoded into the open buffer since it opened (`mm` and the attention kernels; `encoded(_:)`).
    private var pendingWork = 0.0
    /// A buffer is committed once it holds `commitLimit` multiply-adds (`CommandBudget`: about 17 ms of `mm` on an M2 Pro
    /// at the start, fitted to measured GPU time, halved after an abort). At the floor GLM's attention runs a row a
    /// dispatch: a third slower.
    package static let commitWork = CommandBudget.work
    private let commandBudget = CommandBudget()
    /// Settable for checks.
    package var commitLimit: Double {
        get { commandBudget.limit }
        set { commandBudget.limit = newValue }
    }
    /// Counts multiply-adds encoded into the open buffer.
    package func encoded(_ work: Double) { pendingWork += work }
    /// Commits the open buffer without waiting once it holds `commitLimit`. Called only where the code reads `encoder`
    /// afresh (between row chunks and between experts), never inside a step that holds the encoder it was given.
    package func commitIfLong() throws {
        if pendingWork >= commitLimit { try flush(wait: false) }
        try issueGuess(wait: false)
    }
    /// One token row's indexer scoring over `entries` entries and its selection (`blocks` candidate blocks) in `mm`
    /// multiply-adds by time: index_scores runs about 30x slower per multiply-add than `mm`; index_select and
    /// candidate_blocks cost per entry and per block (measured on an M2 Pro: 0.54 s, 11 ms and 2.5 ms for 256 rows at
    /// 21K entries of 32 heads x 128, where 3e10 `mm` multiply-adds take 25 ms). index_scores has since run about 6x faster
    /// (eight heads at a time) and counts 8; `tiled` (index_scores_tiled8, about 1.5x faster again from 4 rows a dispatch)
    /// counts 4: both still about twice the time, and slices hold enough rows to tile.
    package static func indexWork(entries: Int, heads: Int, dim: Int, blocks: Int = 0, tiled: Bool = false) -> Double {
        (tiled ? 4 : 8) * Double(entries) * Double(heads * dim) + 2560 * Double(entries) + 4608 * Double(blocks)
    }
    /// One token row's latent attention (`attend_scores`, `softmax_rows`, `attend_values` over `selected` rows of `dim`
    /// for `heads` heads) in `mm` multiply-adds by time: its 2 x heads x selected x dim multiply-adds take about 6x an
    /// `mm` one in the eight-heads kernels.
    package static func attendWork(heads: Int, selected: Int, dim: Int) -> Double { 12 * Double(heads * selected) * Double(dim) }
    /// A kernel with its threadgroups across a token row, their threads, and the threadgroups that share the heads.
    package typealias RowKernel = (name: String, groups: Int, threads: Int, depth: Int)
    /// The kernels of the attention over a latent or key/value cache, for `rows` token rows that each read `selected` cached
    /// rows of `dim`. Every choice gives the same bits: a prompt's rows take the tiled scores, which read each cached row once
    /// for 16 or 64 heads; a few rows (decode) the kernels that keep the GPU busy on them.
    package static func attendKernels(heads: Int, dim: Int, selected: Int, rows: Int, half: Bool = false)
        -> (scores: RowKernel, values: RowKernel)
    {
        let few = rows <= 8
        let eights = heads % 8 == 0
        let variant = (eights ? "_heads8" : few ? "_heads" : "") + (half ? "_f16" : "")
        let depth = eights ? heads / 8 : few ? heads : 1
        var scores: RowKernel = ("attend_scores" + variant, (selected + 63) / 64, 64, depth)
        var values: RowKernel = ("attend_values" + variant, ((eights ? dim / 4 : dim) + 63) / 64, 64, depth)
        if !half, few, eights { values = ("attend_values_blocks", (dim + 31) / 32, 256, depth) }
        if !half, !few, dim % 64 == 0, let tile = [64, 16].first(where: { heads % $0 == 0 }) {
            scores = ("attend_scores_tiled\(tile)", (selected * tile + 2047) / 2048, 128, heads / tile)
        }
        return (scores, values)
    }
    /// `body(first, count)` over `rows` rows in slices of at most `commitLimit` (`perRow` each, at least one row),
    /// committing first when a slice would take the open buffer past it, so work that grows with the context (the
    /// indexer's) never lengthens a buffer. `body` reads `encoder` afresh; a row's arithmetic is the same in any slice.
    package func sliced(_ rows: Int, perRow: Double, _ body: (Int, Int) throws -> Void) throws {
        let limit = commitLimit
        let slice = max(1, Int(limit / perRow))
        var done = 0
        while done < rows {
            let n = min(slice, rows - done)
            let work = Double(n) * perRow
            if pendingWork > 0, pendingWork + work > limit { try flush(wait: false) }
            try body(done, n)
            encoded(work)
            done += n
        }
    }

    /// What the engine is encoding ("layer 12 attention"), the label of the buffers opened while it holds, named by a
    /// GPU failure.
    var step = "start" { didSet { if step != oldValue { activityChanged?(step) } } }
    /// Latest activity only, reported on the model thread. This describes encoding/work in progress, not completed
    /// tokens or exclusive GPU phase timing; no barriers, history or extra allocations beyond the existing label.
    package var activityChanged: ((String) -> Void)?
    private func open() {
        // The properties retain the live objects. Their autoreleased references must not retain every completed
        // command (and all its bound buffers) until the entire forward pass has finished.
        // With 64 buffers not completed (Metal's queue limit) this blocks until the GPU ends one: a GPU wait, not host work.
        let started = Date()
        let activity = experts?.driveActivity
        let previous = activity?.enter(.gpu)
        defer { activity?.restore(previous) }
        autoreleasepool {
            command = queue.makeCommandBuffer()!
            command!.label = step
            encoder = command!.makeComputeCommandEncoder()!
        }
        timingLock.lock()
        timingState.gpuWait += Date().timeIntervalSince(started)
        timingLock.unlock()
        profile?.open = nil
        pendingWork = 0
        encoderTaken = false
    }
    /// The prefill benchmark's GPU profile (`FamilyGPUProfile`), set between forward passes.
    package var profile: FamilyGPUProfile? {
        didSet {
            let hook: ((MTLComputeCommandEncoder, String) throws -> MTLComputeCommandEncoder)? =
                profile == nil ? nil : { [unowned self] _, kernel in try profiled(kernel) }
            kernels.willDispatch = hook
            matrices.willDispatch = hook
        }
    }
    private var profiledMatrix: (name: String, rows: Int, bytes: Int)?
    private func profiled(_ kernel: String) throws -> MTLComputeCommandEncoder {
        let m = profiledMatrix
        profiledMatrix = nil
        encoder = try profile!.dispatch(
            step: step, kernel: kernel, matrix: m?.name, rows: m?.rows, bytes: m?.bytes ?? 0, current: encoder, command: command!)
        return encoder
    }
    /// Opens the first buffer of a forward pass; `end` commits whatever is left.
    /// The buffers of an earlier pass are not this one's: a pass checks its own before it returns (`forwardPass`).
    package func begin() {
        unchecked = []
        uncheckedWork = 0
        open()
    }
    /// Waits for it too: after a throw mid-layer the buffer still holds real work, and the caller's `reset` writes the
    /// same state on the CPU.
    package func end() {
        // After a pass whose last flush was waited for (`head`) nothing runs and the open buffer is empty: dropped.
        let empty = !encoderTaken && pendingWork == 0 && unchecked.isEmpty
        encoder.endEncoding()
        pendingGuess = nil  // a pass that threw
        if empty {
            command = nil
            encoder = nil
            uncheckedWork = 0
            return
        }
        command!.commit()
        // Not thrown: a pass that failed has thrown already, and a lost GPU fails the next wait (`GPUWait`).
        try? command!.waitBounded(work: uncheckedWork + pendingWork, budget: commandBudget)
        command = nil
        encoder = nil
        unchecked.removeAll(keepingCapacity: true)
        uncheckedWork = 0
        timingLock.lock()
        timingState.commits += 1
        timingLock.unlock()
    }

    /// Commits what is encoded (waiting for it when asked) and opens the next buffer. A waited flush throws when this
    /// or an earlier unwaited buffer failed on the GPU, so stale router or logit values are never read as results.
    /// `signal`: the GPU sets `routerEvent` once the buffer's work is done (`spinForRouter`).
    @discardableResult package func flush(wait: Bool, signal: Bool = false) throws -> MTLCommandBuffer {
        encoder.endEncoding()
        if signal, let routerEvent {
            routerSignal += 1
            command!.encodeSignalEvent(routerEvent, value: routerSignal)
        }
        let work = pendingWork
        command!.addCompletedHandler { [timingLock] done in
            RequestGPUKeepAlive.workEnded()
            let kind = (done.label ?? "").split(separator: " ").filter { Int($0) == nil && !$0.contains("+") && $0 != "rows" }.joined(
                separator: " ")
            timingLock.lock()
            self.timingState.largestWork = max(self.timingState.largestWork, work)
            if done.status == .completed { self.commandBudget.fit(work: work, seconds: done.gpuEndTime - done.gpuStartTime) }
            self.timingState.gpu += done.gpuEndTime - done.gpuStartTime
            if done.gpuEndTime - done.gpuStartTime > CommandBudget.seconds { self.timingState.overBound += 1 }
            self.timingState.gpuByCommandLabels[kind, default: 0] += done.gpuEndTime - done.gpuStartTime
            if done.gpuEndTime - done.gpuStartTime > self.timingState.longest {
                self.timingState.longest = done.gpuEndTime - done.gpuStartTime
                self.timingState.longestStep = done.label ?? ""
            }
            timingLock.unlock()
        }
        let committed = command!
        unchecked.append(committed)
        uncheckedWork += work
        RequestGPUKeepAlive.workBegan()
        committed.commit()
        open()
        timingLock.lock()
        timingState.commits += 1
        timingLock.unlock()
        if wait { try finish(committed) }
        return committed
    }
    /// Waits for a committed buffer (and so for every buffer committed before it); throws as a waited `flush` does.
    func finish(_ committed: MTLCommandBuffer) throws {
        let started = Date()
        let activity = experts?.driveActivity
        let previous = activity?.enter(.gpu)
        defer { activity?.restore(previous) }
        do { try committed.waitBounded(work: uncheckedWork, budget: commandBudget) } catch {
            // Every buffer before it has ended too (stalled), or none will be read again (lost).
            unchecked.removeAll()
            uncheckedWork = 0
            encoderTaken = true  // `end` still waits for what was committed after it
            throw error
        }
        timingLock.lock()
        timingState.gpuWait += Date().timeIntervalSince(started)
        // Every buffer committed up to this one has finished (one queue, in order), so their own statuses are final; a
        // completion handler may not have run yet.
        let done = unchecked.firstIndex { $0 === committed }.map { $0 + 1 } ?? 0
        var failure = (unchecked.prefix(done) + [committed]).first { $0.status == .error }.map {
            (step: $0.label ?? "a step", error: $0.error)
        }
        unchecked.removeFirst(done)
        if unchecked.isEmpty { uncheckedWork = 0 }  // else an overcount: a later wait's bound is only more generous
        if let left = interruptWait {
            interruptWait = left > 0 ? left - 1 : nil
            if left == 0 { failure = (committed.label ?? "a step", EngineError.fakeInterruption) }
        }
        if let failure, EngineError.interrupted(failure.error) { commandBudget.interrupted() }
        timingLock.unlock()
        if let failure { throw EngineError.gpu("The GPU failed a family-engine step: \(failure.step)", failure.error) }
    }
    /// Whether decode spins for its router (`spinForRouter`) instead of sleeping until the buffer has ended.
    var spinsForRouter: Bool { false }
    private lazy var routerEvent: MTLSharedEvent? = weights.device.makeSharedEvent()
    private var routerSignal: UInt64 = 0
    /// The signal behind the buffer of `guessBuffer` or `pendingGuess` (0: none, `finish` waits for it).
    private var guessSignal: UInt64 = 0
    /// `finish(routed)` of one row for a model whose GPU has only the shared expert left while the host picks and encodes
    /// the routed ones. A thread that sleeps at every layer wakes 0.1 ms late, and macOS may move it to the efficiency
    /// cores for seconds, most often after a long prompt, where every step here takes three times as long: the GPU then
    /// ran dry twice a layer. So it spins, as it does for reads (`FamilyExperts.spins`, not in Low Power Mode), until the
    /// GPU signals (`signal`, `routerSignal` as the buffer was committed; 0: sleep) behind the router's work. A failed
    /// buffer stays in `unchecked` for the next wait to throw.
    private func spinForRouter(_ routed: MTLCommandBuffer, signal: UInt64) throws {
        guard signal > 0, let routerEvent, FamilyExperts.spins, !ProcessInfo.processInfo.isLowPowerModeEnabled else {
            return try finish(routed)
        }
        let started = Date()
        let previous = experts.driveActivity.enter(.gpu)
        FamilyExperts.spin(0.02) { routerEvent.signaledValue >= signal }
        experts.driveActivity.restore(previous)
        timingLock.withLock { timingState.gpuWait += Date().timeIntervalSince(started) }
        // No signal: a stalled or failed GPU, which `finish` bounds and names.
        guard routerEvent.signaledValue >= signal else { return try finish(routed) }
        while unchecked.first?.status == .completed { unchecked.removeFirst() }
    }
    /// Buffers committed since the last waited flush, oldest first: a waited flush fails when any of them failed, so
    /// stale router or logit values (or state written after a stopped buffer) are never taken as results.
    private var unchecked: [MTLCommandBuffer] = []
    /// Multiply-adds committed since the last waited flush, which a wait's bound covers.
    private var uncheckedWork = 0.0
    /// Checks: the waited buffer after this many more fails as macOS's Impacting Interactivity abort would.
    package var interruptWait: Int?

    /// Counter A: the serving thread is in an expert fetch or waits on one while `body` runs (`DriveActivity.Host.reads`).
    private func onReads<T>(_ body: () throws -> T) rethrows -> T {
        let activity = experts?.driveActivity
        let previous = activity?.enter(.reads)
        defer { activity?.restore(previous) }
        return try body()
    }

    /// Runs `body` as one forward pass of `rows` new tokens: times it and advances the position when it succeeds.
    /// Inside its own autorelease pool: the command buffers and encoders it makes hold every bound buffer, and the
    /// serving thread's pool drains only when the request ends.
    func forwardPass<T>(rows: Int, generation: Bool = false, _ body: () throws -> T) throws -> T {
        // Direct model callers also have to reclaim the prompt allowance; serving calls this once before prefill.
        if generation { beginDecode() } else if rows > 1 { try beginPrefill() }
        let previousPurpose = generationBlock
        generationBlock = generation
        defer { generationBlock = previousPurpose }
        if position + rows > stateCapacity { try reserveState(position + rows) }
        return try autoreleasepool {
            let started = Date()
            // Counter A counts decode (a reply's rows come one a pass; `generation` marks a verified block) apart from a
            // prompt's passes: from here to the pass's end.
            let decode = generation || rows == 1
            experts?.activityWindow(true, prompt: !decode)
            defer { experts?.activityWindow(false, prompt: !decode) }
            try prepareScratch(scratchPlan(rows: rows))
            begin()
            if !generation { readFirstMoELayerAhead(rows: rows) }
            defer {
                end()
                timingLock.lock()
                timingState.total += Date().timeIntervalSince(started)
                timingState.calls += 1
                timingLock.unlock()
            }
            let result = try body()
            position += rows
            return result
        }
    }
    func resetPosition() {
        experts?.abandonPrefetchObservation()
        position = 0
    }
    /// A saved state was written into the buffers: the conversation is `position` tokens long.
    func restorePosition(_ position: Int) { self.position = position }

    // MARK: working buffers and common steps

    private var scratch: [String: MTLBuffer] = [:]
    private let scratchOwnership = FamilyScratchOwnership()
    package private(set) var scratchCompactionEnabled = ScratchLifetimeCompaction.enabledByDefault
    /// Planned saving at the last successful preparation (actual retained owners remain in workingRetainedBytes).
    package private(set) var scratchCompactionSavedBytes: UInt64 = 0
    private var scratchLogicalLengths: [String: Int] = [:]
    /// Fixtures/configuration may select before first allocation. Never invalidate aliases held by a live plan.
    package func configureScratchCompaction(_ enabled: Bool) throws {
        guard command == nil, encoder == nil, scratch.isEmpty, scratchOwnership.bytes == 0 else {
            throw EngineError("Scratch compaction must be selected before allocating working buffers", code: "invalid_configuration")
        }
        scratchCompactionEnabled = enabled
    }
    package var workingRetainedBytes: UInt64 { scratchOwnership.bytes }
    /// For checks/diagnostics at a completed forward boundary; no bookkeeping is added to the decode path.
    package var workingAllocatedBytes: UInt64 { scratch.values.reduce(0) { $0 + UInt64($1.length) } }
    /// Actual forward geometry, not the maximum prompt grouping or the whole context. Models add only the paths
    /// they contain. Index scores grow in small position quanta so ordinary one-row reuse needs no physical probe.
    package func scratchPlan(rows: Int) -> [String: Int] { [:] }
    func scratchPositionLimit(rows: Int) -> Int { min(contextLimit, (position + rows + chunk - 1) / chunk * chunk) }

    /// Common MoE capacities, also used by direct kernel fixtures before they open an encoder. A routed expert's
    /// prompt input is at most one slice; only row IDs/weights span all slices. Decode's batched path uses k rows.
    package func moeScratchPlan(rows: Int, sharedWidth: Int, slice: Int = FamilyRunner.promptSlice) -> [String: Int] {
        let c = min(rows, chunk)
        let r = min(rows, slice)
        let k = g.expertsPerToken
        var plan = [
            "router": rows * g.experts, "ffn-gate": c * sharedWidth, "ffn-up": c * sharedWidth,
            "exp-ids": rows * k, "exp-ws": rows * k, "exp-add": 3 * rows * k + 4 * g.experts * (rows + slice - 1) / slice,
            "exp-x": r * g.expertInput,
            "exp-gate": r * g.expertWidth, "exp-up": r * g.expertWidth,
            "exp-out": max(r, verifiesRows ? rows * k : rows == 1 ? k : 0) * g.expertInput,
        ]
        // Decode's grouped experts: one row's, or every row's of a verify block (`runVerifyExperts`).
        if rows == 1 || verifiesRows { plan["exp-gu"] = 2 * rows * k * g.expertWidth }
        if guessRows(rows) > 0 { plan["router-next"] = guessRows(rows) * g.experts }
        return plan
    }

    /// Page-rounded bytes, including tiny allocations. Reject arithmetic overflow before allocating anything.
    package static func scratchLength(_ count: Int) throws -> Int {
        let page = Int(getpagesize())
        guard count >= 0, count <= (Int.max - page + 1) / 4 else {
            throw EngineError("Invalid family scratch capacity \(count)", code: "insufficient_memory")
        }
        return (max(16, count * 4) + page - 1) / page * page
    }

    /// All growth happens at a completed forward boundary. Old and new allocations both count while they coexist.
    /// When coexistence alone would exceed the working owner, dead scratch is retired before allocating its
    /// replacement. Conversation state is separate; a failed allocation can retry preparation without restoring it.
    /// No extra reservation counts the already charged working owner twice.
    /// `allowance` may only tighten that bound; the supplied footprint makes allocation checks deterministic.
    package func prepareScratch(_ counts: [String: Int], allowance: UInt64? = nil, footprint: (() -> UInt64)? = nil) throws {
        guard command == nil, encoder == nil else {
            throw EngineError("Family scratch must be prepared before opening a GPU encoder", code: "scratch_plan_mismatch")
        }
        let plan =
            try scratchCompactionEnabled
            ? ScratchLifetimeCompaction.familyPlan(counts, compact: true)
            : ScratchLifetimeCompaction.FamilyPlan(counts: counts, logicalLengths: [:], savedBytes: 0)
        var growth: [(name: String, length: Int)] = []
        var pending: UInt64 = 0
        var superseded: UInt64 = 0
        for (name, count) in plan.counts {
            let length = try Self.scratchLength(count)
            if let current = scratch[name], current.length >= length { continue }
            let (next, overflow) = pending.addingReportingOverflow(UInt64(length))
            guard !overflow else { throw EngineError("Family scratch capacity overflow", code: "insufficient_memory") }
            pending = next
            growth.append((name, length))
            superseded += UInt64(scratch[name]?.length ?? 0)
        }
        let phaseLimit = decodeWorkingSet ? Self.baseWorkingBytes : prefillWorkingBytes
        let limit = min(phaseLimit, allowance ?? phaseLimit)
        let live = workingAllocatedBytes
        let kept = live - superseded
        guard kept <= limit, pending <= limit - kept else {
            throw EngineError(
                "Family scratch needs \(live) live + \(pending) replacement bytes; working allowance is \(limit)",
                code: "insufficient_memory")
        }
        guard !growth.isEmpty else {
            try adjustWorkingAllowance(to: live)
            scratchLogicalLengths = plan.logicalLengths
            scratchCompactionSavedBytes = plan.savedBytes
            return
        }
        var completed = false
        defer {
            if !completed {
                // A denied/partial allocation never owns its prospective plan.
                // The inner autorelease pool has drained before this rollback;
                // escaped old buffers still count through workingRetainedBytes.
                try? adjustWorkingAllowance(to: workingAllocatedBytes)
                if experts != nil { fitExperts() }
            }
        }
        if live > limit || pending > limit - live {
            // The preceding forward joined its GPU work before this boundary. Nothing reads old scratch now;
            // retire only replaced capacities, so increasing rows/context never requires a double-sized owner.
            autoreleasepool {
                releasePromptReferences()
                for (name, _) in growth { scratch.removeValue(forKey: name) }
            }
        }
        try autoreleasepool {
            // Include escaped old buffers in the coexistence peak. They retain their allocation reservations.
            let retained = workingRetainedBytes
            guard retained <= limit, pending <= limit - retained else {
                throw EngineError("Retained family scratch exceeds the phase working allowance", code: "insufficient_memory")
            }
            let cacheBeforeTrim = ledger?.cacheReliefSnapshot.cacheOwnedBytes ?? 0
            try autoreleasepool {
                try adjustWorkingAllowance(to: retained + pending)
                if let experts {
                    experts.setLimit(bytes: min(experts.budget, poolTarget()), why: "reading the prompt needed working buffers")
                }
            }
            if let ledger {
                // The temporary governor target sizes optional cache, not mandatory request scratch. Count ALL
                // charged owners (history and escaped buffers too), plus the complete replacement
                // allocation. Model geometry alone can leave a small overrun after a pressure/recovery transition.
                let reserved = ledger.reservedBytes
                let usable = ledger.usableBytes
                let (projected, overflow) = reserved.addingReportingOverflow(pending)
                let temporaryShortfall = overflow ? UInt64.max : projected > usable ? projected - usable : 0
                func physicalProbe() -> (shortfall: UInt64, footprint: UInt64) {
                    let measured = footprint?() ?? origami_physical_footprint()
                    return (ledger.physicalAllocationShortfall(bytes: pending, footprint: measured), measured)
                }
                let missing = max(temporaryShortfall, physicalProbe().shortfall)
                if missing > 0, let experts {
                    // setLimit joins reads and preserves the two-wave streaming floor. Drain temporary Metal
                    // references before inspecting actual final-owner retirement; a real escaped view stays charged.
                    autoreleasepool {
                        let resident = UInt64(experts.residentBytes)
                        experts.setLimit(
                            bytes: min(experts.budget, resident > missing ? resident - missing : 0),
                            why: "reading the prompt needed working buffers")
                    }
                }
                let maximum = ledger.maximumUsableBytes
                var after = ledger.reservedBytes
                var physical = physicalProbe()
                let cacheAfterTrim = ledger.cacheReliefSnapshot.cacheOwnedBytes
                let retired = cacheBeforeTrim > cacheAfterTrim ? cacheBeforeTrim - cacheAfterTrim : 0
                if physical.shortfall > 0, after <= maximum, pending <= maximum - after {
                    // Metal object retirement can precede the GPU driver's VM reclamation by hundreds of ms, and the
                    // release may be an earlier step's of this request (the state's growth, a governor trim), not
                    // this call's: a charged envelope that fits waits for the footprint, with the overhead observed
                    // before the release reconciled as it falls. Do not discount the reported footprint or allocate
                    // against predicted reclamation. Ordinary admission never sleeps. A persistent excess still
                    // fails after at most 1.023 s of backoff at this boundary;
                    // cancellation is checked on both sides of each wait, before any allocation, unless the conversation
                    // has rows: then the wait finishes (as in `admitState`), so a cancel never resets it mid-token.
                    try ReclamationWait.wait(shouldContinue: position > 0 ? { true } : shouldContinue) {
                        let measured = footprint?() ?? origami_physical_footprint()
                        reconcilePhysicalAdmission(footprint: measured, lowering: true)
                        physical = (ledger.physicalAllocationShortfall(bytes: pending, footprint: measured), measured)
                        return physical.shortfall == 0
                    }
                    after = ledger.reservedBytes
                }
                guard after <= maximum, pending <= maximum - after,
                    physical.shortfall == 0
                else {
                    throw EngineError(
                        "Family scratch replacements would exceed memory_limit (owned \(after), pending \(pending), maximum \(maximum), footprint \(physical.footprint), physical shortfall \(physical.shortfall), expert bytes retired \(retired))",
                        code: "insufficient_memory")
                }
                // A temporary target below fixed owners/the streaming floor cannot be met by more cache eviction.
                // Essential work may proceed inside the immutable and physical limits; each allocation is still
                // admitted atomically below. Never enlarge the saved target or remove a retained owner's charge.
            }
            var replacements: [String: MTLBuffer] = [:]
            for (name, length) in growth {
                let reservation = try ledger?.reservePhysical(bytes: UInt64(length), category: "family-working", footprint: footprint?())
                guard let buffer = weights.device.makeBuffer(length: length, options: .storageModeShared) else {
                    if let reservation { try? ledger?.release(reservation) }
                    throw EngineError("Out of memory for working buffer \(name)", code: "insufficient_memory")
                }
                scratchOwnership.attach(buffer, ledger: ledger, reservation: reservation)
                replacements[name] = buffer
            }
            // Retire any old buffers still coexisting only after every allocation succeeded. These fields contain
            // scratch references, never conversation state; the next forward assigns them before using them.
            releasePromptReferences()
            for (name, buffer) in replacements { scratch[name] = buffer }
        }
        try adjustWorkingAllowance(to: workingAllocatedBytes)
        scratchLogicalLengths = plan.logicalLengths
        scratchCompactionSavedBytes = plan.savedBytes
        completed = true
    }

    /// A pre-admitted f32 buffer. Never flush or trim here: callers may hold this encoder or live expert slots.
    package func work(_ name: String, _ count: Int) throws -> MTLBuffer {
        guard count >= 0, count <= Int.max / 4 else {
            throw EngineError("Invalid family scratch request \(name): \(count)", code: "scratch_plan_mismatch")
        }
        let storage = scratchCompactionEnabled ? ScratchLifetimeCompaction.familyStorageName(name) : name
        // An alias's larger sibling cannot silently authorize an unplanned role or logical capacity.
        let logicalFits = !scratchCompactionEnabled || (scratchLogicalLengths[name].map { $0 >= count * 4 } ?? false)
        if logicalFits, let b = scratch[storage], b.length >= count * 4 { return b }
        throw EngineError(
            "Unplanned family scratch growth for \(name) (\(count) floats); prepare it before GPU encoding", code: "scratch_plan_mismatch")
    }
    /// Where the per-position conversation state lives when kept on disk (a context too large for memory here): a file
    /// per buffer, mapped and unlinked at once, which macOS writes out and reads back like any file. nil: in memory.
    package internal(set) var contextFolder: URL?
    /// Whether a context kept in files counts in the memory plan like one in memory. The GPU driver holds a bound
    /// buffer's pages whole while it works, so slots sized as if the files took no memory push them out again at every
    /// token (0.1 to 1 tok/s where 10 were written). False only when the model would not start with them counted
    /// (`makeExperts`): that context is paged by macOS, and slow.
    package internal(set) var countsFileState = true
    private var uncountedFileState: UInt64 = 0
    /// The context's files in bytes, or 0 in memory. While no request runs macOS shows their pages as reclaimable file
    /// memory, which the memory governor must not take for free (`MemoryGovernor.withoutOwn`).
    package var fileStateBytes: UInt64 {
        contextFolder == nil ? 0 : countsFileState ? positionStateBytes(at: contextLimit) : uncountedFileState
    }
    /// A zeroed f32 buffer of per-position state: in memory, or in `contextFolder`. The same bytes either way, so replies
    /// are unchanged (BITWISE); only where the pages live differs.
    func stateBuffer(_ count: Int) throws -> MTLBuffer {
        guard let folder = contextFolder else { return try zeros(count) }
        return try Self.mappedBuffer(weights.device, count: count, folder: folder)
    }
    /// `count` zeroed floats in a file in `folder`, mapped shared and unlinked at once (so nothing is left when the
    /// process ends), as a GPU buffer.
    package static func mappedBuffer(_ device: MTLDevice, count: Int, folder: URL) throws -> MTLBuffer {
        let page = Int(getpagesize())
        let length = (max(16, count * 4) + page - 1) / page * page
        let url = folder.appendingPathComponent("state-\(getpid())-\(UUID().uuidString)")
        let fd = Darwin.open(url.path, O_RDWR | O_CREAT | O_EXCL, 0o600)
        guard fd >= 0 else { throw EngineError("Cannot create the context file in \(folder.path)", code: "storage_unavailable") }
        defer {
            close(fd)
            unlink(url.path)
        }
        guard ftruncate(fd, off_t(length)) == 0, let base = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0), base != MAP_FAILED
        else {
            throw EngineError("No room for the context file in \(folder.path)", code: "storage_unavailable")
        }
        guard
            let buffer = device.makeBuffer(bytesNoCopy: base, length: length, options: .storageModeShared, deallocator: { munmap($0, $1) })
        else {
            munmap(base, length)
            throw EngineError("The GPU cannot use the context file in \(folder.path)", code: "storage_unavailable")
        }
        return buffer
    }

    /// A zeroed f32 buffer that lives with the conversation (not reused). A large one is wired as the weights are
    /// (`wiredBuffer`): every token reads it, and gigabytes of a long conversation compressed by macOS would come back a page
    /// at a time. Its length stays exact, as saved states take it, so a last partial page is not wired; a wire that fails
    /// leaves it usable, and macOS unwires the pages when it is freed.
    func zeros(_ count: Int) throws -> MTLBuffer {
        try weights.startupAdmission?.reserve(bytes: UInt64(max(16, count * 4)))
        guard let buffer = weights.device.makeBuffer(length: max(16, count * 4), options: .storageModeShared) else {
            throw EngineError("Out of memory for the conversation state", code: "insufficient_memory")
        }
        memset(buffer.contents(), 0, buffer.length)
        if buffer.length >= 1 << 20 {
            let page = Int(getpagesize())
            var pages: UInt64 = 0
            _ = origami_wire_pages(buffer.contents(), buffer.length / page * page, page, &pages)
        }
        return buffer
    }

    package func mm(_ e: MTLComputeCommandEncoder, _ m: FamilyWeights.Matrix, _ input: Ref, _ out: Ref, rows: Int) throws {
        encoded(Double(rows) * Double(m.width) * Double(m.outputs))
        if profile != nil {
            profiledMatrix = (m.name, rows, m.outputs * (m.width / GGUFQuant.sizes[m.type]!.0 * GGUFQuant.sizes[m.type]!.1))
        }
        try matrices.encode(
            e, type: m.type, weights: m.buffer, weightOffset: m.offset, width: m.width, outputs: m.outputs,
            input: input.buffer, inputOffset: input.offset, rows: rows, output: out.buffer, outputOffset: out.offset)
    }
    /// `mm` of each matrix z (one type and shape) from `input + z * inputStride` into `output + z * outputStride`: one
    /// dispatch for up to `GGMLMatrixKernels.batchCapacity` of them where the batch kernels apply (up to 8 rows, a
    /// quantized type), else one each; the same bits either way.
    package func mmBatch(
        _ e: MTLComputeCommandEncoder, _ ms: [FamilyWeights.Matrix], _ input: Ref, inputStride: Int, _ out: Ref, outputStride: Int,
        rows: Int
    ) throws {
        guard let m = ms.first else { return }
        guard rows <= 8, matrices.batches(type: m.type),
            ms.allSatisfy({ $0.type == m.type && $0.width == m.width && $0.outputs == m.outputs })
        else {
            for (z, matrix) in ms.enumerated() {
                try mm(
                    e, matrix, Ref(input.buffer, input.offset + z * inputStride), Ref(out.buffer, out.offset + z * outputStride), rows: rows
                )
            }
            return
        }
        var first = 0
        while first < ms.count {
            let part = ms[first..<min(ms.count, first + GGMLMatrixKernels.batchCapacity)]
            encoded(Double(part.count) * Double(rows) * Double(m.width) * Double(m.outputs))
            if profile != nil {
                profiledMatrix = (
                    m.name, rows, part.count * m.outputs * (m.width / GGUFQuant.sizes[m.type]!.0 * GGUFQuant.sizes[m.type]!.1)
                )
            }
            try matrices.encodeBatch(
                e, type: m.type, matrices: part.map { ($0.buffer, $0.offset) }, width: m.width, outputs: m.outputs,
                input: input.buffer, inputOffset: input.offset + first * inputStride, inputStride: inputStride, rows: rows,
                output: out.buffer, outputOffset: out.offset + first * outputStride, outputStride: outputStride)
            first += part.count
        }
    }
    /// Rows `first ..< first + count` of a matrix as a matrix of their own (one head's slice of a stacked tensor).
    func rowsOf(_ m: FamilyWeights.Matrix, first: Int, count: Int, width: Int? = nil) -> FamilyWeights.Matrix {
        let w = width ?? m.width
        let (block, bytes) = GGUFQuant.sizes[m.type]!
        return FamilyWeights.Matrix(
            buffer: m.buffer, offset: m.offset + first * (w / block * bytes), type: m.type, width: w, outputs: count, name: m.name)
    }
    func grid2(_ n: Int, _ rows: Int) -> (MTLSize, MTLSize) {
        (MTLSize(width: (n + 255) / 256, height: rows, depth: 1), MTLSize(width: 256, height: 1, depth: 1))
    }
    func rms(_ e: MTLComputeCommandEncoder, _ x: Ref, _ w: MTLBuffer?, _ y: Ref, n: Int, rows: Int, eps: Float) throws {
        try kernels.dispatch(
            e, "rms_norm", [x, Ref(w ?? x.buffer), y], ints: [Int32(n), w == nil ? 0 : 1], floats: [eps],
            grid: MTLSize(width: rows, height: 1, depth: 1),
            group: MTLSize(width: min(1024, max(32, (n + 31) / 32 * 32)), height: 1, depth: 1))
    }
    func permute(_ e: MTLComputeCommandEncoder, _ x: Ref, _ y: Ref, a: Int, b: Int, n: Int) throws {
        try kernels.dispatch(
            e, "permute3", [x, y], ints: [Int32(a), Int32(b), Int32(n)],
            grid: MTLSize(width: (n + 63) / 64, height: b, depth: a), group: MTLSize(width: 64, height: 1, depth: 1))
    }
    /// On `encoder`, committed between its matrices when long (a chunk of a wide dense FFN is more than a buffer should hold).
    /// Without a gate: squared ReLU of up, after a tanh clamp at `limit` when it is positive (llama.cpp's relu_clamp).
    func swigluFFN(_ f: FFN, _ input: Ref, _ out: Ref, rows: Int, limit: Float) throws {
        let width = f.up.outputs
        let up = try work("ffn-up", rows * width)
        guard let gateMatrix = f.gate else {
            try mm(encoder, f.up, input, Ref(up), rows: rows)
            try reluSquared(encoder, Ref(up), count: rows * width, limit: limit)
            try commitIfLong()
            try mm(encoder, f.down, Ref(up), out, rows: rows)
            return
        }
        let gate = try work("ffn-gate", rows * width)
        try mm(encoder, gateMatrix, input, Ref(gate), rows: rows)
        try commitIfLong()
        try mm(encoder, f.up, input, Ref(up), rows: rows)
        let (grid, group) = grid2(width, rows)
        try kernels.dispatch(
            encoder, "swiglu", [Ref(gate), Ref(up), Ref(gate)],
            ints: [Int32(width), Int32(rows), Int32(width), Int32(width), Int32(width)], floats: [limit], grid: grid, group: group)
        try commitIfLong()
        try mm(encoder, f.down, Ref(gate), out, rows: rows)
    }
    func reluSquared(_ e: MTLComputeCommandEncoder, _ x: Ref, count: Int, limit: Float) throws {
        try kernels.dispatch(
            e, "relu_sqr", [x], ints: [Int32(count)], floats: [limit],
            grid: MTLSize(width: (count + 255) / 256, height: 1, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
    }
    /// `body` over `n` rows in chunks of `chunk`; a chunk's closure reads `encoder` afresh, so a long buffer is
    /// committed between chunks.
    func chunked(_ n: Int, _ body: (Int, Int) throws -> Void) throws {
        var start = 0
        while start < n {
            let rows = min(chunk, n - start)
            try body(start, rows)
            start += rows
            try commitIfLong()
        }
    }

    /// The routed experts of layer `l` for all rows: the router on the GPU, then the shared expert into `output` (on the
    /// GPU while the host picks the routed experts and reads the missing ones), top-k on the host (`probability` maps a
    /// router logit to its weight before the bias), then each used expert over its rows, records read as needed in waves
    /// of half the slot pool, each wave read while the one before runs. Decode with `next` (the next MoE layer's router)
    /// also runs that router on `next.input` (this layer's input when nil), at the same wait, and starts reading the
    /// experts it picks once this layer's are in (`FamilyExperts.prefetch`): the models pass the next layer's own mix and
    /// norm of these streams, close to the input it will route, and those reads then overlap this layer's GPU work. A shorter prompt call runs it for every row and reads ahead the experts picked (`guessesAhead`), where the longer one reads the wave below. A prompt call of `readAheadRows` or more with `next` reads the next layer's first
    /// wave (experts 0 ..< wave, nearly always all used; an unused one is only a read) once only its own last wave can still run (`FamilyExperts.readAhead`),
    /// so the drive works through that wave, the next attention and shared expert. A prompt of several slices reads each expert once for all of them, and runs it
    /// once per `slice` rows its rows fall in, or once over consecutive slices whose pieces all take mul_mm
    /// (`expertRuns`), so every call keeps the kernels and bits one slice's pass gave its rows. `keepRows` (a prompt's last layer, which only the head's last row reads on): only the experts these
    /// rows pick are read and run, each over all its rows as before, so the kept rows get the same bits and the others
    /// an unspecified sum.
    package func moe(
        layer l: Int, router: FamilyWeights.Matrix, bias: [Float], shared: FFN, input: MTLBuffer, output: MTLBuffer, rows n: Int,
        probability: @escaping @Sendable (Float) -> Float, normalize: Bool, scale: Float, sum: @Sendable (Float) -> Float, limit: Float,
        next: (layer: Int, router: FamilyWeights.Matrix, bias: [Float], input: MTLBuffer?)? = nil, slice: Int = FamilyRunner.promptSlice,
        keepRows: Range<Int>? = nil, imageRows: (bias: [Float], rows: [Bool])? = nil,
        sharedInput: MTLBuffer? = nil, experts expertIO: (input: MTLBuffer, output: MTLBuffer)? = nil,
        behindRouter: (() throws -> Void)? = nil, routed: MTLCommandBuffer? = nil
    ) throws {
        // NemoChonk: the router reads `input`, the shared expert `sharedInput`, and the routed experts add into their
        // own latent rows (`expertIO`); the others read `input` and add into `output` throughout. Its decode has already
        // committed this router (into "router"), in `routed`: the experts are picked and read while the mixer runs.
        let e = g.experts
        let (logits, guess) = try routeAndShared(
            router: router, shared: shared, input: input, sharedInput: sharedInput ?? input, output: output, rows: n, limit: limit,
            next: next, behindRouter: behindRouter, routed: routed)
        let (input, output) = expertIO ?? (input, output)
        if n == 1 { experts.routerResultKnown() }
        let p = logits.contents().bindMemory(to: Float.self, capacity: n * e)
        var rowsOf = [[Int32]](repeating: [], count: e)
        var weightsOf = [[Float]](repeating: [], count: e)
        var probs = [Float](repeating: 0, count: e)
        let dial = routing
        let resident = FamilyRouting.needsResidency(dial) ? experts.resident(layer: l) : nil
        let picks = pickExperts(
            logits: p, rows: n, bias: bias, probability: probability, normalize: normalize, scale: scale, sum: sum, dial: dial,
            resident: resident, imageRows: imageRows)
        for (r, row) in picks.enumerated() {
            for (expert, weight) in row {
                rowsOf[expert].append(Int32(r))
                weightsOf[expert].append(weight)
            }
        }
        let used = (0..<e).filter { x in keepRows.map { k in rowsOf[x].contains { k.contains(Int($0)) } } ?? !rowsOf[x].isEmpty }
        if n == 1 { routeTrace?.record(position: position, layer: l, needed: used) }
        if n == 1, routeTrace?.capturesDecode == true, let buffer = guessBuffer {
            // The trace reads the guess here.
            guessBuffer = nil
            try finish(buffer)
        }
        observeRouting(
            layer: l, picks: picks, logits: p, used: used, bias: bias, probability: probability, input: input, rows: n,
            guess: n == 1 ? next.flatMap { next in guess.map { ($0, next.bias) } } : nil)
        // Verification still computes the same row/expert order. Its unique record demands use generation
        // admission rather than the prompt scan policy, even when several token rows share a record.
        let decodeAccess = n == 1 || generationBlock
        if decodeAccess { experts.observeRoutedDemand(layer: l, needed: used) }
        // A short prompt: the next layer's experts its rows are guessed to pick, those most rows pick first.
        var guessedAhead: [Int]?
        if n > 1, let next, let guess {
            let q = guess.contents().bindMemory(to: Float.self, capacity: n * e)
            var rowsPicking = [Int](repeating: 0, count: e)
            for r in 0..<n {
                for i in 0..<e { probs[i] = probability(q[r * e + i]) }
                let picked = FamilyRouting.select(
                    probs: probs, bias: next.bias, k: g.expertsPerToken, dial: dial, resident: nil, normalize: false, scale: 1,
                    sum: { $0 }, logits: routerBiasOnLogits ? Array(UnsafeBufferPointer(start: q + r * e, count: e)) : nil)
                for pick in picked { rowsPicking[pick.expert] += 1 }
            }
            guessedAhead = (0..<e).filter { rowsPicking[$0] > 0 }.sorted {
                rowsPicking[$0] != rowsPicking[$1] ? rowsPicking[$0] > rowsPicking[$1] : $0 < $1
            }
        }
        var predictionSent = false
        var guessFailure: Error?
        func prefetchNext() {
            guard n == 1, !predictionSent, let next, let guess else { return }
            predictionSent = true
            if let buffer = guessBuffer {
                guessBuffer = nil
                // Not only the guess ran in it: its failure fails the pass (below).
                do { try spinForRouter(buffer, signal: guessSignal) } catch {
                    guessFailure = error
                    return
                }
            }
            let q = guess.contents().bindMemory(to: Float.self, capacity: e)
            for i in 0..<e { probs[i] = probability(q[i]) }
            experts.prefetch(
                layer: next.layer,
                experts: FamilyRouting.select(
                    probs: probs, bias: next.bias, k: g.expertsPerToken, dial: dial, resident: nil,
                    normalize: false, scale: 1, sum: { $0 },
                    logits: routerBiasOnLogits ? Array(UnsafeBufferPointer(start: q, count: e)) : nil
                ).map(\.expert))
        }
        guard !used.isEmpty else { return }
        if n == 1, let benchBeforeExperts {
            benchBeforeExperts(.now())
        }
        // The logical cache target can exceed its allocated slabs while growth is inhibited.
        // Admit both overlapping waves before any slot consumer starts; a later pressure signal
        // cannot invalidate already-owned capacity, and a joined trim replans below.
        let wave = try experts.prepareWave(layer: l, maximumExperts: used.count)
        if verifiesRows, n > 1 {
            try runVerifyExperts(
                layer: l, used: used, wave: wave, rowsOf: rowsOf, weightsOf: weightsOf, rows: n, input: input, output: output, limit: limit)
            return
        }
        // Decode: every used expert in one wave, then four dispatches for all of them (seven when the resident ones run first).
        if n == 1, used.count <= wave, 2 * used.count <= GGMLMatrixKernels.batchCapacity,
            let types = experts.bank(l)?.types,
            types.allSatisfy({ matrices.batches(type: $0) })
        {
            try runGroupedDecodeExperts(
                layer: l, used: used, weightsOf: weightsOf, input: input, output: output, limit: limit,
                prefetchNext: prefetchNext)
            if let guessFailure { throw guessFailure }
            return
        }
        try runExpertWaves(
            layer: l, used: used, wave: wave, rowsOf: rowsOf, weightsOf: weightsOf, rows: n, input: input, output: output,
            limit: limit, next: next, slice: slice, decodeAccess: decodeAccess, guessedAhead: guessedAhead, prefetchNext: prefetchNext)
        if let guessFailure { throw guessFailure }
    }

    /// The next layer's guess committed behind the router (`behindRouter`, `routed`), not yet waited for.
    private var guessBuffer: MTLCommandBuffer?
    /// A guess whose reads are not started yet: its buffer still ran when the routed experts were committed. Waiting for it
    /// there kept the host from the next layer while the GPU ran dry, so the next layer is encoded meanwhile: every
    /// `commitIfLong` looks whether the buffer has ended, and the next router's commit waits for it, before anything
    /// that writes over the guess is committed.
    private var pendingGuess: (buffer: MTLCommandBuffer, issue: () -> Void)?
    private func issueGuess(wait: Bool) throws {
        guard let (buffer, issue) = pendingGuess, wait || [.completed, .error].contains(buffer.status) else { return }
        pendingGuess = nil
        try spinForRouter(buffer, signal: guessSignal)
        issue()
    }
    /// `moe`'s router (and the next layer's guess) and its shared expert, committed in the order `moe` describes.
    private func routeAndShared(
        router: FamilyWeights.Matrix, shared: FFN, input: MTLBuffer, sharedInput: MTLBuffer, output: MTLBuffer, rows n: Int, limit: Float,
        next: (layer: Int, router: FamilyWeights.Matrix, bias: [Float], input: MTLBuffer?)?, behindRouter: (() throws -> Void)? = nil,
        routed early: MTLCommandBuffer? = nil
    ) throws -> (logits: MTLBuffer, guess: MTLBuffer?) {
        guessBuffer = nil  // an earlier pass's, left by a throw
        let earlySignal = spinsForRouter ? routerSignal : 0  // `early`'s: nothing signalled since
        if early != nil || !Self.overlapsRouting { try issueGuess(wait: true) }
        let h = hidden
        let e = g.experts
        let logits = try work("router", n * e)
        let ahead = next != nil && guessesAhead(n)
        let guess = next != nil && (n == 1 && guessesNext || ahead) ? try work("router-next", n * e) : nil
        if let early {
            // One row. What the model encoded since the router (its mixer and this layer's reads) and the guess are one
            // buffer, the shared expert the next, so the guess is known before that runs. The router's was committed after
            // every earlier layer's experts, so its wait covers them and `fitIfTrimmed` holds as below: these buffers read
            // no expert slot.
            if let next, let guess {
                try mm(encoder, next.router, Ref(next.input ?? input), Ref(guess), rows: 1)
                guessBuffer = try flush(wait: false, signal: spinsForRouter)
                guessSignal = spinsForRouter ? routerSignal : 0
            }
            try swigluFFN(shared, Ref(sharedInput), Ref(output), rows: 1, limit: limit)
            try flush(wait: false)
            try spinForRouter(early, signal: earlySignal)
            fitIfTrimmed()
            return (logits, guess)
        }
        try chunked(n) { first, rows in try mm(encoder, router, Ref(input, first * h * 4), Ref(logits, first * e * 4), rows: rows) }
        if let next, let guess {
            if ahead {
                try chunked(n) { first, rows in
                    try mm(encoder, next.router, Ref(next.input ?? input, first * h * 4), Ref(guess, first * e * 4), rows: rows)
                }
            } else if behindRouter == nil || !Self.overlapsRouting {
                try behindRouter?()
                try mm(encoder, next.router, Ref(next.input ?? input), Ref(guess), rows: 1)
            }
        }
        if Self.overlapsRouting {
            // The shared expert is committed behind the router before the host waits: the GPU runs it while the host wakes,
            // picks the routed experts and reads the missing ones. The same commands in the same order.
            let spins = n == 1 && spinsForRouter
            let routed = try flush(wait: false, signal: spins)
            try issueGuess(wait: true)
            try chunked(n) { first, rows in
                try swigluFFN(shared, Ref(sharedInput, first * h * 4), Ref(output, first * h * 4), rows: rows, limit: limit)
            }
            if let behindRouter, let next, let guess {
                try behindRouter()
                try mm(encoder, next.router, Ref(next.input ?? input), Ref(guess), rows: 1)
                guessBuffer = try flush(wait: false)
                guessSignal = 0
            } else {
                try flush(wait: false)
            }
            try spinForRouter(routed, signal: spins ? routerSignal : 0)
            // Only the shared expert may still run (no expert slot) and no fetch runs: a trim the governor asked for applies
            // here, before the wave size.
            fitIfTrimmed()
        } else {
            try flush(wait: true)
            fitIfTrimmed()
            try chunked(n) { first, rows in
                try swigluFFN(shared, Ref(sharedInput, first * h * 4), Ref(output, first * h * 4), rows: rows, limit: limit)
            }
            try flush(wait: false)
        }
        return (logits, guess)
    }

    /// `moe`'s routed experts of each row from the router's `logits`.
    private func pickExperts(
        logits p: UnsafeMutablePointer<Float>, rows n: Int, bias: [Float], probability: @escaping @Sendable (Float) -> Float,
        normalize: Bool, scale: Float, sum: @Sendable (Float) -> Float, dial: QualityDial, resident: Set<Int>?,
        imageRows: (bias: [Float], rows: [Bool])? = nil
    ) -> [[(expert: Int, weight: Float)]] {
        let e = g.experts
        // A prompt's rows split over the performance cores, each row's choice its own; gathered below in row order.
        var picks = [[(expert: Int, weight: Float)]](repeating: [], count: n)
        let lanes = max(1, min(Self.performanceCores, n / 64))
        let k = g.expertsPerToken
        nonisolated(unsafe) let logit = p
        let onLogits = routerBiasOnLogits
        picks.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let rows = buffer  // each lane writes only its own rows
            DispatchQueue.concurrentPerform(iterations: lanes) { lane in
                var probs = [Float](repeating: 0, count: e)
                for r in lane * n / lanes..<(lane + 1) * n / lanes {
                    for i in 0..<e { probs[i] = probability(logit[r * e + i]) }
                    // An image's rows are picked with the router's image bias (DeepSeek's `bias_vl`).
                    rows[r] = FamilyRouting.select(
                        probs: probs, bias: imageRows?.rows[r] == true ? imageRows!.bias : bias, k: k, dial: dial, resident: resident,
                        normalize: normalize, scale: scale, sum: sum,
                        logits: onLogits ? Array(UnsafeBufferPointer(start: logit + r * e, count: e)) : nil)
                }
            }
        }
        return picks
    }

    /// `moe`'s opt-in decode observations (route trace, activations).
    private func observeRouting(
        layer l: Int, picks: [[(expert: Int, weight: Float)]], logits p: UnsafeMutablePointer<Float>, used: [Int], bias: [Float],
        probability: @escaping @Sendable (Float) -> Float, input: MTLBuffer, rows n: Int, guess: (MTLBuffer, bias: [Float])?
    ) {
        let e = g.experts
        if n == 1, let routeTrace, routeTrace.capturesDecode {
            // Opt-in O52 diagnostic: how close the best resident unchosen expert scores to each chosen one not in memory.
            let loaded = experts.observedReadyExperts(layer: l)
            let chosen = picks[0]
            let taken = Set(chosen.map(\.expert))
            let score = (0..<e).map { probability(p[$0]) + (bias.isEmpty ? 0 : bias[$0]) }
            let alternative = (0..<e).filter { loaded.contains($0) && !taken.contains($0) }.map { score[$0] }.max()
            let mass = chosen.reduce(Float(0)) { $0 + $1.weight }
            for (rank, pick) in chosen.enumerated() where !loaded.contains(pick.expert) {
                routeTrace.recordMissing(
                    score: score[pick.expert], alternative: alternative, share: mass > 0 ? pick.weight / mass : 0, rank: rank)
            }
            // The next layer's guess ranked as `FamilyRouting.select` ranks (its first k are the experts it guesses).
            var ranked: [(expert: Int, score: Float)] = []
            if let (buffer, nextBias) = guess {
                let q = buffer.contents().bindMemory(to: Float.self, capacity: e)
                let s = (0..<e).map { probability(q[$0]) + (nextBias.isEmpty ? 0 : nextBias[$0]) }
                ranked = (0..<e).sorted { s[$0] != s[$1] ? s[$0] > s[$1] : $0 < $1 }.prefix(3 * g.expertsPerToken).map { ($0, s[$0]) }
            }
            routeTrace.recordDetail(position: position, layer: l, chosen: chosen, guess: ranked, resident: loaded)
        }
    }

    /// `moe`'s decode path: every used expert in one wave.
    private func runGroupedDecodeExperts(
        layer l: Int, used: [Int], weightsOf: [[Float]], input: MTLBuffer, output: MTLBuffer, limit: Float,
        prefetchNext: @escaping () -> Void
    ) throws {
        step = "layer \(l) experts"
        let readStarted = Date()
        let gpuWaited = timing.gpuWait
        let w = used.map { weightsOf[$0][0] }
        // The resident experts run while the others are read (`runsResidentFirst`), in rows of their own.
        var first: [Int] = []
        let slots = try onReads {
            try experts.fetch(
                layer: l, experts: used, decode: true,
                ready: Self.runsResidentFirst
                    ? { [self] ready, slots in
                        try expertOutputs(encoder, slots: slots, input: input, first: first.count, of: used.count, limit: limit)
                        first += ready
                        try flush(wait: false)
                    } : nil, reading: prefetchNext)
        }
        timingLock.lock()
        // Less the wait for the guess, which `finish` counted.
        timingState.reads += Date().timeIntervalSince(readStarted) - (timingState.gpuWait - gpuWaited)
        timingLock.unlock()
        // Behind the router: read once the experts are committed and it has ended.
        let guess = guessBuffer
        guessBuffer = nil
        if guess == nil { prefetchNext() }
        if first.isEmpty {
            try runExperts(encoder, slots: slots, input: input, output: output, weights: w, limit: limit)
        } else {
            let rest = used.indices.filter { !first.contains($0) }
            let order = first + rest
            if !rest.isEmpty {
                try expertOutputs(
                    encoder, slots: rest.map { slots[$0] }, input: input, first: first.count, of: used.count, limit: limit)
            }
            var row = [Int32](repeating: 0, count: 64)
            for (r, z) in order.enumerated() { row[z] = Int32(r) }
            let width = g.expertInput
            let (grid, group) = grid2(width, 1)
            try kernels.dispatch(
                encoder, "add_weighted_rows_at", [Ref(try work("exp-out", used.count * width)), Ref(output)],
                ints: [Int32(width), Int32(used.count)] + row, floats: w + Array(repeating: 0, count: 64 - used.count), grid: grid,
                group: group)
        }
        // Committed at once: the GPU runs the experts while the host encodes the next layer's attention and router.
        if Self.overlapsRouting { try flush(wait: false) } else { try commitIfLong() }
        if let guess {
            pendingGuess = (guess, prefetchNext)
            try issueGuess(wait: false)
        }
    }

    /// A verify block's routed experts (`verifiesRows`): every row's experts read in one fetch, then all rows' run in one
    /// dispatch a matrix (`encodeFewRowsBatch`, each expert over its one row) and each row's outputs added in expert order,
    /// as `runExperts` adds them, so each row gets one-row decode's bits. Throws `verify_unsupported` where decode would
    /// not group.
    private func runVerifyExperts(
        layer l: Int, used: [Int], wave: Int, rowsOf: [[Int32]], weightsOf: [[Float]], rows n: Int, input: MTLBuffer,
        output: MTLBuffer, limit: Float
    ) throws {
        guard used.count <= wave, 2 * g.expertsPerToken <= GGMLMatrixKernels.batchCapacity,
            let types = experts.bank(l)?.types, types.allSatisfy({ matrices.batches(type: $0) })
        else { throw EngineError("This layer's experts do not run grouped for a verify block", code: "verify_unsupported") }
        step = "layer \(l) experts"
        let readStarted = Date()
        let slots = try onReads { try experts.fetch(layer: l, experts: used, decode: true) }
        timingLock.lock()
        timingState.reads += Date().timeIntervalSince(readStarted)
        timingLock.unlock()
        guard slots.allSatisfy({ $0.types == types }) else {
            throw EngineError("This layer's experts are of several types", code: "verify_unsupported")
        }
        var runs: [(slot: FamilyExperts.Slot, row: Int)] = []  // row by row, each row's in expert order
        var weights: [[Float]] = []
        for r in 0..<n {
            var w: [Float] = []
            for (z, x) in used.enumerated() {
                guard let i = rowsOf[x].firstIndex(of: Int32(r)) else { continue }
                runs.append((slots[z], r))
                w.append(weightsOf[x][i])
            }
            weights.append(w)
        }
        let out = try verifyOutputs(runs, types: types, input: input, limit: limit)
        let (grid, group) = grid2(g.expertInput, 1)
        var first = 0
        for (r, w) in weights.enumerated() {
            try kernels.dispatch(
                encoder, "add_weighted_rows", [Ref(out, first * g.expertInput * 4), Ref(output, r * g.expertInput * 4)],
                ints: [Int32(g.expertInput), Int32(w.count)], floats: w + Array(repeating: 0, count: 64 - w.count), grid: grid,
                group: group)
            first += w.count
        }
        if Self.overlapsRouting { try flush(wait: false) } else { try commitIfLong() }
    }

    /// `moe`'s waves: each read on another thread while the one before it runs.
    private func runExpertWaves(
        layer l: Int, used: [Int], wave: Int, rowsOf: [[Int32]], weightsOf: [[Float]], rows n: Int, input: MTLBuffer,
        output: MTLBuffer, limit: Float, next: (layer: Int, router: FamilyWeights.Matrix, bias: [Float], input: MTLBuffer?)?,
        slice: Int, decodeAccess: Bool, guessedAhead: [Int]? = nil, prefetchNext: () -> Void
    ) throws {
        step = "layer \(l) experts"
        var offset = 0
        var batch = Array(used.prefix(wave))
        final class Read: @unchecked Sendable {
            var slots: [FamilyExperts.Slot] = []
            var error: Error?
            let done = DispatchSemaphore(value: 0)
        }
        func join(_ read: Read) throws -> [FamilyExperts.Slot] {
            let started = Date()
            onReads { read.done.wait() }
            timingLock.lock()
            timingState.reads += Date().timeIntervalSince(started)
            timingLock.unlock()
            if let error = read.error { throw error }
            return read.slots
        }
        let readStarted = Date()
        var slots = try onReads { try experts.fetch(layer: l, experts: batch, decode: decodeAccess) }
        timingLock.lock()
        timingState.reads += Date().timeIntervalSince(readStarted)
        timingLock.unlock()
        if n == 1 { prefetchNext() }  // decode is one wave (pools hold two): nothing else reads while the guesses are placed
        // The last buffer of the wave before this one: its slots, and the rows and weights below, are free once it finishes.
        var before: MTLCommandBuffer?
        let ahead = !generationBlock && n >= readAheadRows ? next?.layer : nil
        while offset < used.count {
            // A client that left stops a long prompt between waves, not only between layers; decode's one row finishes.
            guard n == 1 || shouldContinue() else { throw EngineError("Cancelled", code: "cancelled") }
            if let completed = before {
                try finish(completed)
                before = nil
            }
            if hasPendingTrim {
                // The preceding wave is joined and the prefetched wave has no GPU consumer yet. Drop its views,
                // apply the requested trim, and repartition only the unexecuted experts under the smaller limit.
                // Existing retained records are hits; records retired under pressure are read again on demand.
                slots.removeAll(keepingCapacity: true)
                autoreleasepool { fitExperts() }
                let reducedWave = try experts.prepareWave(layer: l, maximumExperts: used.count - offset)
                batch = Array(used[offset..<min(used.count, offset + reducedWave)])
                let started = Date()
                slots = try onReads { try experts.fetch(layer: l, experts: batch, decode: decodeAccess) }
                timingLock.lock()
                timingState.reads += Date().timeIntervalSince(started)
                timingLock.unlock()
            }
            let after = offset + batch.count
            let nextWave = min(max(1, experts.slots(layer: l) / 2), experts.allocatedSlots(layer: l) - batch.count)
            guard after == used.count || nextWave > 0 else {
                throw EngineError("Prepared expert waves lost their physical capacity", code: "insufficient_memory")
            }
            let nextBatch = Array(used[after..<min(used.count, after + nextWave)])
            // Every earlier wave has finished and the last is the last fetch's; nothing else uses the pool until the next layer.
            if nextBatch.isEmpty, let ahead {
                readFirstWaveAhead(ahead)
            } else if nextBatch.isEmpty, let layer = next?.layer, let guessedAhead {
                // A shorter prompt: the same, for the experts the next layer's router picked for these rows.
                experts.readAhead(layer: layer, experts: Array(guessedAhead.prefix(max(1, experts.slots(layer: layer) / 2))))
            }
            // The next wave is read on another thread while this one is encoded and runs: into slots neither wave holds
            // (`keepingLast`), the wave before having finished. Pools hold at least two waves; encode order is unchanged.
            var next: Read?
            if !nextBatch.isEmpty {
                let read = Read()
                let pool = experts!
                let asked = nextBatch
                let decode = decodeAccess
                DispatchQueue.global(qos: .userInitiated).async {
                    do { read.slots = try pool.fetch(layer: l, experts: asked, decode: decode, keepingLast: true) } catch {
                        read.error = error
                    }
                    read.done.signal()
                }
                next = read
            }
            do {
                // Each expert's rows and weights at its own offset: the GPU reads them only after the whole wave is written
                // (the wave before has finished, and so has every earlier layer's, behind the router's wait).
                try runWave(
                    batch, slots, rowsOf: rowsOf, weightsOf: weightsOf, input: input, output: output, rows: n, limit: limit, slice: slice)
            } catch {
                next?.done.wait()
                throw error
            }  // the read must not run on while the caller resets
            offset = after
            if let next {
                before = try flush(wait: false)
                slots = try join(next)
                batch = nextBatch
            }
        }
    }

    /// Decode's routed experts (one row): gate and up of every expert in one dispatch (two when their types differ),
    /// SwiGLU over all, down in one, then `output += w_z * out_z` in expert order. The same bits as `runExpert` for
    /// each expert in turn: the same matrix kernels per expert, and the adds in the same order.
    func runExperts(
        _ e: MTLComputeCommandEncoder, slots: [FamilyExperts.Slot], input: MTLBuffer, output: MTLBuffer, weights w: [Float], limit: Float
    ) throws {
        let k = slots.count
        let (grid, group) = grid2(g.expertInput, 1)
        try expertOutputs(e, slots: slots, input: input, first: 0, of: k, limit: limit)
        try kernels.dispatch(
            e, "add_weighted_rows", [Ref(try work("exp-out", k * g.expertInput)), Ref(output)],
            ints: [Int32(g.expertInput), Int32(k)],
            floats: w + Array(repeating: 0, count: 64 - k), grid: grid, group: group)
    }
    /// `runExperts`'s experts before the weighted add, `slots` into rows `first ..< first + slots.count` of the `total`
    /// a layer runs (exp-out; gate and up at their own offsets of exp-gu): decode runs its resident experts while the
    /// others are read, in rows of their own, and each expert's output has the same bits wherever its row is.
    func expertOutputs(
        _ e: MTLComputeCommandEncoder, slots: [FamilyExperts.Slot], input buffer: MTLBuffer, first: Int, of total: Int, limit: Float
    ) throws {
        let input = Ref(buffer)
        let h = g.expertInput
        let width = g.expertWidth
        let k = slots.count
        let gu = Ref(try work("exp-gu", 2 * total * width), 2 * first * width * 4)
        let out = Ref(try work("exp-out", total * h), first * h * 4)
        func matrices(_ part: Int, width: Int, outputs: Int) -> [FamilyWeights.Matrix] {
            slots.map {
                FamilyWeights.Matrix(
                    buffer: $0.buffer, offset: $0.offsets[part], type: $0.types[part], width: width, outputs: outputs, name: "expert")
            }
        }
        guard g.expertGated else {
            // Up, squared ReLU, down.
            try mmBatch(e, matrices(0, width: h, outputs: width), input, inputStride: 0, gu, outputStride: width * 4, rows: 1)
            try reluSquared(e, gu, count: k * width, limit: limit)
            try mmBatch(e, matrices(1, width: width, outputs: h), gu, inputStride: width * 4, out, outputStride: h * 4, rows: 1)
            return
        }
        let gates = matrices(0, width: h, outputs: width)
        let ups = matrices(1, width: h, outputs: width)
        let up = Ref(gu.buffer, gu.offset + k * width * 4)
        if gates[0].type == ups[0].type {
            try mmBatch(e, gates + ups, input, inputStride: 0, gu, outputStride: width * 4, rows: 1)
        } else {
            try mmBatch(e, gates, input, inputStride: 0, gu, outputStride: width * 4, rows: 1)
            try mmBatch(e, ups, input, inputStride: 0, up, outputStride: width * 4, rows: 1)
        }
        let (grid, group) = grid2(width, k)
        try kernels.dispatch(
            e, "swiglu", [gu, up, gu], ints: [Int32(width), Int32(k), Int32(width), Int32(width), Int32(width)],
            floats: [limit], grid: grid, group: group)
        try mmBatch(e, matrices(2, width: width, outputs: h), gu, inputStride: width * 4, out, outputStride: h * 4, rows: 1)
    }

    /// `expertOutputs` for a verify block: run z is an expert over one row of `input`, its output row z of the result.
    private func verifyOutputs(
        _ runs: [(slot: FamilyExperts.Slot, row: Int)], types: [Int], input: MTLBuffer, limit: Float
    ) throws -> MTLBuffer {
        let h = g.expertInput
        let width = g.expertWidth
        let k = runs.count
        let gu = try work("exp-gu", 2 * k * width)
        let out = try work("exp-out", k * h)
        // Parts of one type, each over every run: part i's run z reads `offsets[z]` of `source` into row i * k + z of `target`.
        func batch(_ parts: [Int], width: Int, outputs: Int, from source: MTLBuffer, _ offsets: [Int], into target: MTLBuffer, row: Int = 0)
            throws
        {
            let type = types[parts[0]]
            let all = parts.flatMap { p in runs.indices.map { (part: p, run: $0) } }
            for first in stride(from: 0, to: all.count, by: GGMLMatrixKernels.rowsBatchCapacity) {
                let some = all[first..<min(all.count, first + GGMLMatrixKernels.rowsBatchCapacity)]
                encoded(Double(some.count) * Double(width) * Double(outputs))
                if profile != nil {
                    let (block, bytes) = GGUFQuant.sizes[type]!
                    profiledMatrix = (g.expertParts[parts[0]], 1, some.count * outputs * (width / block * bytes))
                }
                try matrices.encodeFewRowsBatch(
                    encoder, type: type, matrices: some.map { (runs[$0.run].slot.buffer, runs[$0.run].slot.offsets[$0.part]) },
                    width: width,
                    outputs: outputs, input: source, inputOffsets: some.map { offsets[$0.run] }, rows: 1, output: target,
                    outputOffsets: some.indices.map { (row + $0) * outputs * 4 })
            }
        }
        let inputs = runs.map { $0.row * h * 4 }
        let hidden = runs.indices.map { $0 * width * 4 }
        guard g.expertGated else {
            try batch([0], width: h, outputs: width, from: input, inputs, into: gu)
            try reluSquared(encoder, Ref(gu), count: k * width, limit: limit)
            try batch([1], width: width, outputs: h, from: gu, hidden, into: out)
            return out
        }
        if types[0] == types[1] {
            try batch([0, 1], width: h, outputs: width, from: input, inputs, into: gu)
        } else {
            try batch([0], width: h, outputs: width, from: input, inputs, into: gu)
            try batch([1], width: h, outputs: width, from: input, inputs, into: gu, row: k)
        }
        let (grid, group) = grid2(width, k)
        try kernels.dispatch(
            encoder, "swiglu", [Ref(gu), Ref(gu, k * width * 4), Ref(gu)],
            ints: [Int32(width), Int32(k), Int32(width), Int32(width), Int32(width)], floats: [limit], grid: grid, group: group)
        try batch([2], width: width, outputs: h, from: gu, hidden, into: out)
        return out
    }

    /// One wave's experts over their rows (`moe`'s prompt path): each expert runs once per slice its rows fall in (a run:
    /// its rows in `ids`, Int32, ascending, their weights in `ws`), in expert order. Consecutive runs of one type go
    /// together, as many as the working buffers' rows and the open buffer's work allow: one gather of their rows, gate,
    /// up and down each in one dispatch (`encodeRowsBatch`; a run of 8 rows or fewer on its own `mm`, as `mm` runs it), one
    /// SwiGLU, then `scatter_add_ordered` adds every row's runs into it in run order. Each row gets the kernels and the adds
    /// one run at a time gave it, in the same order (`family_expert_runs_match_single`).
    /// The lengths of one expert's runs over its `rows` (ascending), in row order: a slice's rows go together, and
    /// consecutive slices' pieces of more than 8 rows each join into one run of at most `capacity` rows (fewer padded
    /// tiles: mul_mm gives a row the sum its piece's own run gave it, whatever rows run beside it). A piece of 8 rows or
    /// fewer keeps its own run, and so the kernel it had.
    package static func expertRuns(_ rows: [Int32], slice: Int, capacity: Int) -> [Int] {
        var runs: [Int] = []
        var start = 0
        var joins = false  // the last run is of pieces of more than 8 rows
        while start < rows.count {
            let part = rows[start...].prefix { Int($0) / slice == Int(rows[start]) / slice }.count
            if joins, part > 8, runs[runs.count - 1] + part <= capacity { runs[runs.count - 1] += part } else { runs.append(part) }
            joins = part > 8
            start += part
        }
        return runs
    }
    private func runWave(
        _ batch: [Int], _ slots: [FamilyExperts.Slot], rowsOf: [[Int32]], weightsOf: [[Float]], input: MTLBuffer, output: MTLBuffer,
        rows n: Int, limit: Float, slice: Int
    ) throws {
        let total = batch.reduce(0) { $0 + rowsOf[$1].count }
        let ids = try work("exp-ids", total)
        let ws = try work("exp-ws", total)
        var runs: [(slot: FamilyExperts.Slot, at: Int, count: Int)] = []
        var at = 0
        let capacity = min(n, slice)  // the rows of exp-x
        for (expert, slot) in zip(batch, slots) {
            let rows = rowsOf[expert]
            let count = rows.count
            rows.withUnsafeBytes { (ids.contents() + at * 4).copyMemory(from: $0.baseAddress!, byteCount: count * 4) }
            weightsOf[expert].withUnsafeBytes { (ws.contents() + at * 4).copyMemory(from: $0.baseAddress!, byteCount: count * 4) }
            var start = 0
            for part in Self.expertRuns(rows, slice: slice, capacity: capacity) {
                runs.append((slot, at + start, part))
                start += part
            }
            at += count
        }
        // Every group's row order and starts, at their own offsets: the GPU reads them after the whole wave is written.
        let order = try work("exp-add", 3 * total + 4 * runs.count)
        var orderAt = 0
        let perRow = Double(g.expertParts.count * g.expertInput) * Double(g.expertWidth)
        var first = 0
        while first < runs.count {
            let types = runs[first].slot.types
            let most = min(capacity, Int(commitLimit / perRow))
            var end = first + 1
            var rows = runs[first].count
            while end < runs.count, end - first < GGMLMatrixKernels.rowsBatchCapacity, runs[end].slot.types == types,
                rows + runs[end].count <= most
            {
                rows += runs[end].count
                end += 1
            }
            if pendingWork > 0, pendingWork + Double(rows) * perRow > commitLimit { try flush(wait: false) }
            orderAt = try runGroup(
                runs[first..<end], rows: rows, ids: ids, ws: ws, order: order, orderAt: orderAt, input: input, output: output, limit: limit)
            first = end
            try commitIfLong()
        }
    }

    /// `runWave`'s runs `group` (`rows` in all, consecutive in `ids`), their row order for the add at `orderAt` of
    /// `order`; returns where the next group's goes.
    private func runGroup(
        _ group: ArraySlice<(slot: FamilyExperts.Slot, at: Int, count: Int)>, rows total: Int, ids: MTLBuffer, ws: MTLBuffer,
        order: MTLBuffer, orderAt: Int, input: MTLBuffer, output: MTLBuffer, limit: Float
    ) throws -> Int {
        let h = g.expertInput
        let width = g.expertWidth
        let first = group.first!.at
        let x = try work("exp-x", total * h)
        let gate = try work("exp-gate", total * width)
        let up = try work("exp-up", total * width)
        let out = try work("exp-out", total * h)
        var (grid, group2) = grid2(h, total)
        try kernels.dispatch(
            encoder, "gather_rows", [Ref(input), Ref(ids, first * 4), Ref(x)], ints: [Int32(h), Int32(total)], grid: grid, group: group2)
        // Each part's runs of more than 8 rows in one dispatch (mul_mm), those of each smaller count in one (mul_mv).
        func part(_ p: Int, width: Int, outputs: Int, from source: MTLBuffer, into target: MTLBuffer) throws {
            var batch: [(slot: FamilyExperts.Slot, at: Int, count: Int)] = []
            var few = [[(slot: FamilyExperts.Slot, at: Int, count: Int)]](repeating: [], count: 9)
            // One run on its own, as `mm` runs it (no batch kernel for its type, or mul_mv for all rows under 64 wide).
            func single(_ run: (slot: FamilyExperts.Slot, at: Int, count: Int)) throws {
                try mm(
                    encoder,
                    FamilyWeights.Matrix(
                        buffer: run.slot.buffer, offset: run.slot.offsets[p], type: run.slot.types[p], width: width, outputs: outputs,
                        name: g.expertParts[p]),
                    Ref(source, (run.at - first) * width * 4), Ref(target, (run.at - first) * outputs * 4), rows: run.count)
            }
            for run in group {
                if run.count <= 8 { few[run.count].append(run) } else if width >= 64 { batch.append(run) } else { try single(run) }
            }
            for (rows, runs) in few.enumerated() {
                guard let type = runs.first?.slot.types[p] else { continue }
                guard matrices.batches(type: type) else {
                    for run in runs { try single(run) }
                    continue
                }
                encoded(Double(runs.count * rows) * Double(width) * Double(outputs))
                if profile != nil {
                    let (block, bytes) = GGUFQuant.sizes[type]!
                    profiledMatrix = (g.expertParts[p], rows, runs.count * outputs * width / block * bytes)
                }
                try matrices.encodeFewRowsBatch(
                    encoder, type: type, matrices: runs.map { ($0.slot.buffer, $0.slot.offsets[p]) }, width: width, outputs: outputs,
                    input: source, inputOffsets: runs.map { ($0.at - first) * width * 4 }, rows: rows, output: target,
                    outputOffsets: runs.map { ($0.at - first) * outputs * 4 })
            }
            guard let type = batch.first?.slot.types[p] else { return }
            let rows = batch.reduce(0) { $0 + $1.count }
            encoded(Double(rows) * Double(width) * Double(outputs))
            if profile != nil {
                let (block, bytes) = GGUFQuant.sizes[type]!
                profiledMatrix = (g.expertParts[p], rows, batch.count * outputs * width / block * bytes)
            }
            try matrices.encodeRowsBatch(
                encoder, type: type, matrices: batch.map { ($0.slot.buffer, $0.slot.offsets[p]) }, width: width, outputs: outputs,
                input: source, inputOffsets: batch.map { ($0.at - first) * width * 4 }, rows: batch.map(\.count), output: target,
                outputOffsets: batch.map { ($0.at - first) * outputs * 4 })
        }
        for run in group {
            routeTrace?.recordPrefill(
                rows: run.count,
                eligible: run.count <= 8 && run.slot.types[0] == run.slot.types[1] && matrices.batches(type: run.slot.types[0]))
        }
        if !g.expertGated {
            try part(0, width: h, outputs: width, from: x, into: up)
            try reluSquared(encoder, Ref(up), count: total * width, limit: limit)
            try part(1, width: width, outputs: h, from: up, into: out)
        } else {
            try part(0, width: h, outputs: width, from: x, into: gate)
            try part(1, width: h, outputs: width, from: x, into: up)
            (grid, group2) = grid2(width, total)
            try kernels.dispatch(
                encoder, "swiglu", [Ref(gate), Ref(up), Ref(gate)],
                ints: [Int32(width), Int32(total), Int32(width), Int32(width), Int32(width)],
                floats: [limit], grid: grid, group: group2)
            try part(2, width: width, outputs: h, from: gate, into: out)
        }
        // Each output row's runs in run order: the group's rows sorted by output row, then by place.
        let rowIds = ids.contents().bindMemory(to: Int32.self, capacity: first + total) + first
        let sorted = (0..<total).sorted { (rowIds[$0], $0) < (rowIds[$1], $1) }
        let base = order.contents().bindMemory(to: Int32.self, capacity: orderAt + 3 * total + 4) + orderAt
        var targets = 0
        for (j, q) in sorted.enumerated() {
            base[j] = Int32(q)
            if j == 0 || rowIds[q] != rowIds[sorted[j - 1]] {
                base[total + targets] = rowIds[q]
                base[2 * total + targets] = Int32(j)
                targets += 1
            }
        }
        base[2 * total + targets] = Int32(total)
        (grid, group2) = grid2(h, targets)
        try kernels.dispatch(
            encoder, "scatter_add_ordered",
            [
                Ref(out), Ref(order, orderAt * 4), Ref(ws, first * 4), Ref(output), Ref(order, (orderAt + total) * 4),
                Ref(order, (orderAt + 2 * total) * 4),
            ], ints: [Int32(h), Int32(targets)], grid: grid, group: group2)
        return orderAt + 3 * total + 1
    }

    /// The head: the logits of the last row of `last` (a hidden row of `hidden` values).
    func head(_ normed: MTLBuffer, output: FamilyWeights.Matrix, rows: Int = 1) throws -> [Float] {
        let logits = try work("logits", rows * output.outputs)
        try mm(encoder, output, Ref(normed), Ref(logits), rows: rows)
        try flush(wait: true)
        let p = logits.contents().bindMemory(to: Float.self, capacity: rows * output.outputs)
        return Array(UnsafeBufferPointer(start: p, count: rows * output.outputs))
    }
}
