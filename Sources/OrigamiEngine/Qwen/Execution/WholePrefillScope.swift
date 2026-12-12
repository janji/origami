import Foundation
import Metal
import ObjectiveC

/// The host part of a scope's allowance, associated with every scope buffer so it retires with the last one.
private final class WholeScopeHostAllocation {
    let ledger: MemoryLedger, reservation: MemoryLedger.Reservation
    init(ledger: MemoryLedger, bytes: UInt64) throws {
        self.ledger = ledger
        reservation = try ledger.reserve(bytes: bytes, category: "read_scope_frontier_bound")
    }
    deinit { try? ledger.release(reservation) }
}
private enum WholeScopeAssociation { nonisolated(unsafe) static var key: UInt8 = 0 }

/// The device frontiers of one whole-prefill scope of R <= 8192 tokens: the residual stream [R][4][hidden] FP32 (four
/// hyper-connection branches per token), the MoE input [R][hidden], injection gates [R][4], routing weights [R][top-k],
/// shared-expert output [R][hidden] and gate [R], and the routed output [R][hidden]. They share one escrow carved from
/// the per-scope allowance max(0, R - 256) * 240,000 bytes that the per-layer path also uses (the fixed 2 GB phase
/// reserve is untouched); its owner lives as long as any buffer, including an adopted MoE input. `layout` is nil
/// when the scope does not fit that allowance (below 1,515 tokens with a ragged tail, 1,536 in C256 multiples) and
/// the caller then takes the per-layer path. Execution may explicitly admit a small scope's shortfall separately;
/// scheduling never uses that extra allowance to merge tiles or change checkpoint arithmetic. Copies only.
package final class WholePrefillScope {
    /// Scope buffers in allocation order; `Layout.sizes` holds each one's bytes.
    package enum Slot: Int, CaseIterable { case residual, input, injection, routingWeights, shared, sharedGate, routed }
    /// An admitted scope: buffer sizes, the original allowance plus any small-scope supplement, and its device/host split.
    package struct Layout {
        package let tokens: Int, sizes: [Int]
        package let originalExtra, supplementalBytes, deviceBytes, remainingHostBytes: UInt64
    }
    package let layout: Layout, budget: PrefillMoEBudget
    private let buffers: [MTLBuffer]

    package static func layout(tokens: Int, allowTail: Bool = false, admitSmallScope: Bool = false) throws -> Layout? {
        guard (1...8192).contains(tokens), tokens % 256 == 0 || allowTail else {
            throw EngineError("Whole prefill requires declared C256 or mixed-tail scope geometry")
        }
        let s = ModelLayout.shape
        let sizes = [
            tokens * s.wide * 4, tokens * s.hidden * 4, tokens * s.streams * 4, tokens * s.expertsPerToken * 4,
            tokens * s.hidden * 4, tokens * 4, tokens * s.hidden * 4,
        ]
        // Keep the historical scheduling allowance: callers that only plan checkpoint segments must not
        // start merging previously separate small scopes because execution can now admit their buffers.
        let old = UInt64(max(0, tokens - 256)) * 240_000
        // bytesForScope already includes input, canonical ten-expert output,
        // batch maps, coverage and producer metadata. Count input exactly once.
        let additional = sizes.enumerated().filter { $0.offset != Slot.input.rawValue }
            .reduce(UInt64(0)) { $0 + PrefillMoEBudget.pageRounded($1.element) }
        let mixedMetadata = tokens % 256 == 0 ? 0 : PrefillMoEBudget.mixedTailLayerMetadataBytes
        let device = try PrefillMoEBudget.bytesForScope(tokens: tokens) + additional + 131072 + mixedMetadata
        // Remaining host frontiers: embeddings + serial route/index maps and
        // their allocator slack. At 32 bytes/route (two Ints plus 2x capacity),
        // routing needs 32 B per routed expert of a token. Keep a conservative additional 4 MiB metadata
        // bound. The unchanged phase reserve covers at most two C256 original
        // replay tiles/PLE work and captures, never full scope duplications.
        let host =
            PrefillMoEBudget.pageRounded(tokens * s.hidden * 4 * 2)
            + PrefillMoEBudget.pageRounded(tokens * 32 * s.expertsPerToken) + 4 * 1024 * 1024
        let required = device + host
        let supplement = required > old ? required - old : 0
        guard supplement == 0 || (admitSmallScope && tokens <= 1536) else { return nil }
        return Layout(
            tokens: tokens, sizes: sizes, originalExtra: old, supplementalBytes: supplement,
            deviceBytes: device, remainingHostBytes: old + supplement - device)
    }
    package init(device: MTLDevice, ledger: MemoryLedger, layout: Layout) throws {
        let host = try WholeScopeHostAllocation(ledger: ledger, bytes: layout.remainingHostBytes)
        let budget = try PrefillMoEBudget(ledger: ledger, bytes: layout.deviceBytes)
        let buffers = try layout.sizes.map { try budget.buffer(bytes: $0, device: device) }
        for buffer in buffers {
            objc_setAssociatedObject(buffer, &WholeScopeAssociation.key, host, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        }
        self.layout = layout
        self.budget = budget
        self.buffers = buffers
    }
    // The last layer's contribution buffer holds the escrow through its permit; it goes with the scope.
    deinit { budget.dropSpare() }
    package subscript(_ role: Slot) -> MTLBuffer { buffers[role.rawValue] }

    /// Input Float rows are copied directly into the four residual branches;
    /// no full-scope host residual Array or transient duplicated frontier.
    package func stageEmbeddings(_ values: [Float]) throws {
        let (hidden, streams) = (ModelLayout.shape.hidden, ModelLayout.shape.streams)
        guard values.count == layout.tokens * hidden else { throw EngineError("Whole scope embedding shape differs") }
        values.withUnsafeBytes { source in
            for row in 0..<layout.tokens {
                for branch in 0..<streams {
                    self[.residual].contents().advanced(by: (row * streams * hidden + branch * hidden) * 4)
                        .copyMemory(from: source.baseAddress!.advanced(by: row * hidden * 4), byteCount: hidden * 4)
                }
            }
        }
    }
    /// `rows` < the workspace's rows (`prefill_device_tail`): the scope's ragged last tile; `padTile` fills the rest.
    package func encodeTileInput(_ command: MTLCommandBuffer, start: Int, workspace: WholeExecutionWorkspace, rows: Int? = nil) throws {
        let rows = rows ?? workspace.layout.rows
        guard (1...256).contains(workspace.layout.rows), (1...workspace.layout.rows).contains(rows), start >= 0,
            start % workspace.layout.rows == 0, start <= layout.tokens - rows,
            command.status == .notEnqueued, let e = command.makeBlitCommandEncoder()
        else { throw EngineError("Whole scope tile extent/command differs") }
        let wide = ModelLayout.shape.wide
        e.copy(
            from: self[.residual], sourceOffset: start * wide * 4, to: workspace[.residual], destinationOffset: 0,
            size: rows * wide * 4)
        e.endEncoding()
        if rows < workspace.layout.rows { try Self.padTile(command, workspace[.residual], rows: rows, of: workspace.layout.rows) }
    }
    /// `prefill_device_tail`: rows `rows..<tileRows` of `buffer` (4 × hidden FP32 values a row) become copies of row
    /// `i % rows`, so a padded row computes what a real row computes and raises no flag a real row would not.
    package static func padTile(_ command: MTLCommandBuffer, _ buffer: MTLBuffer, rows: Int, of tileRows: Int) throws {
        let row = ModelLayout.shape.wide * 4
        guard (1..<tileRows).contains(rows), buffer.length >= tileRows * row, let e = command.makeBlitCommandEncoder() else {
            throw EngineError("Whole tile padding extent/command differs")
        }
        var filled = rows
        while filled < tileRows {
            let count = min(filled, tileRows - filled)
            e.copy(from: buffer, sourceOffset: 0, to: buffer, destinationOffset: filled * row, size: count * row)
            filled += count
        }
        e.endEncoding()
    }
    /// Provisional outputs remain private to this scope. The original input
    /// stays in workspace.residual until all flags/state validate. No following
    /// layer or demand owner may observe these slices before that point.
    package func encodeTileOutputs(
        _ command: MTLCommandBuffer, start: Int, workspace s: WholeExecutionWorkspace, rows: Int? = nil
    ) throws {
        let rows = rows ?? s.layout.rows
        guard (1...256).contains(s.layout.rows), (1...s.layout.rows).contains(rows), start >= 0, start % s.layout.rows == 0,
            start <= layout.tokens - rows, command.status == .notEnqueued, let e = command.makeBlitCommandEncoder()
        else { throw EngineError("Whole scope output extent/command differs") }
        let shape = ModelLayout.shape
        for (from, to, width) in [
            (WholeExecutionWorkspace.Slot.afterAttention, Slot.residual, shape.wide),
            (.hcMMixed, .input, shape.hidden), (.hcMInjection, .injection, shape.streams),
            (.routerWeights, .routingWeights, shape.expertsPerToken),
            (.sharedOutput, .shared, shape.hidden), (.sharedSigmoid, .sharedGate, 1),
        ] {
            e.copy(from: s[from], sourceOffset: 0, to: self[to], destinationOffset: start * width * 4, size: rows * width * 4)
        }
        e.endEncoding()
    }
    package func encodeMixInput(_ command: MTLCommandBuffer, start: Int, workspace s: WholeExecutionWorkspace, rows: Int? = nil) throws {
        let rows = rows ?? s.layout.rows
        guard (1...256).contains(s.layout.rows), (1...s.layout.rows).contains(rows), start >= 0, start % s.layout.rows == 0,
            start <= layout.tokens - rows, command.status == .notEnqueued, let e = command.makeBlitCommandEncoder()
        else { throw EngineError("Whole scope mix extent/command differs") }
        let shape = ModelLayout.shape
        for (from, to, width) in [
            (Slot.residual, WholeExecutionWorkspace.Slot.afterAttention, shape.wide),
            (.injection, .hcMInjection, shape.streams), (.shared, .sharedOutput, shape.hidden), (.sharedGate, .sharedSigmoid, 1),
            (.routed, .routed, shape.hidden),
        ] {
            e.copy(from: self[from], sourceOffset: start * width * 4, to: s[to], destinationOffset: 0, size: rows * width * 4)
        }
        e.endEncoding()
    }
    /// Joined validated tile publication. A shared-memory copy keeps the old
    /// scope residual available for repair without adding another GPU join.
    // Keep this raw copy outside Swift's throwing ABI. CLT 6.3.3 generated a
    // tail memmove with its source pointer in x21 (the error result register)
    // for the throwing Void method; the success return appeared to throw a
    // buffer address. A non-inlined Bool result also prevents that tail call.
    @inline(never)
    package func publishMix(start: Int, workspace s: WholeExecutionWorkspace, command: MTLCommandBuffer, rows: Int = 0) -> Bool {
        let rows = rows == 0 ? s.layout.rows : rows
        guard command.status == .completed, (1...256).contains(s.layout.rows), (1...s.layout.rows).contains(rows), start >= 0,
            start % s.layout.rows == 0, start <= layout.tokens - rows
        else {
            return false
        }
        let wide = ModelLayout.shape.wide
        self[.residual].contents().advanced(by: start * wide * 4).copyMemory(
            from: s[.result].contents(), byteCount: rows * wide * 4)
        return true
    }
    /// Joined discard of a double-buffered successor tile: its encodeTileOutputs already copied
    /// provisional after-attention rows over its own layer input, which the re-issue reads again.
    /// The workspace still holds that input (encodeTileInput). Raw copy for the reason above.
    @inline(never)
    package func restoreTileInput(start: Int, workspace s: WholeExecutionWorkspace, command: MTLCommandBuffer) -> Bool {
        guard command.status == .completed, s.layout.rows == 256, start >= 0, start % s.layout.rows == 0,
            start <= layout.tokens - s.layout.rows
        else {
            return false
        }
        let wide = ModelLayout.shape.wide
        self[.residual].contents().advanced(by: start * wide * 4).copyMemory(
            from: s[.residual].contents(), byteCount: s.layout.rows * wide * 4)
        return true
    }
}
