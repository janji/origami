import Foundation
import Metal

/// `origami_attention`'s sums on the GPU (`attn_telemetry`): per position, the mass prompt rows and generated rows gave it
/// and the indexer's picks of it; per source group, the generated rows' mass; per generated row and message, the mass
/// (for the peaks). Exists only while a request that asked runs: off, nothing is allocated or encoded.
package final class FamilyAttentionSums {
    package let capacity, width, tokens: Int
    package let groupLayers: [Int]
    let buffer: MTLBuffer
    let map: MTLBuffer
    /// Decode: rows go to the generated sums, one token row each, `row` counting them.
    package var generating = false
    package var row = 0
    /// Rows counted per layer pass, prompt and generated (the means' denominators), and the layers that counted.
    package var pairs = (pre: 0, gen: 0)
    package var layers = Set<Int>()
    /// Qwen: positions from `promptCount` on are the reply's; `call` the layer and first position being encoded.
    package var promptCount = 0
    package var call = (layer: 0, first: 0)

    /// `capacity` positions (prompt and reply), `map` the message per position (`AttentionTelemetry.positionMap`, `width`
    /// columns), `tokens` generated rows with a peak, `groupLayers` the source layer of each group.
    package init(device: MTLDevice, capacity: Int, map: [Int32], width: Int, tokens: Int, groupLayers: [Int]) throws {
        self.capacity = capacity
        self.width = width
        self.tokens = tokens
        self.groupLayers = groupLayers
        let floats = capacity * (4 + groupLayers.count) + tokens * width
        // shortcut: not charged to the memory ledger (a few MB for an opt-in request), charge it if contexts grow large.
        guard let buffer = device.makeBuffer(length: max(4, floats * 4), options: .storageModeShared),
            let mapBuffer = device.makeBuffer(length: max(4, capacity * 4), options: .storageModeShared)
        else { throw EngineError("Attention telemetry buffers") }
        memset(buffer.contents(), 0, buffer.length)
        var padded = map + [Int32](repeating: -1, count: max(0, capacity - map.count))
        padded.withUnsafeMutableBytes { mapBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: capacity * 4) }
        self.buffer = buffer
        self.map = mapBuffer
    }

    /// Section `index` (0 prompt mass, 1 generated mass, 2 prompt picks, 3 generated picks, 4 + g group g) as floats.
    package func section(_ index: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self) + index * capacity, count: capacity))
    }
    /// The generated rows' mass per message, `width` a row.
    package var tokenMass: [Float] {
        let base = capacity * (4 + groupLayers.count)
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self) + base, count: tokens * width))
    }
}

extension FamilyRunner {
    /// Adds this attention's weights to `attentionSums` (when a request asked): `scores` [row][head][selected] after the
    /// softmax, `sel` the rows' selections, row 0 at `firstPosition`. See `attn_telemetry` for the rest.
    func addAttention(
        scores: FamilyKernels.Ref, sel: FamilyKernels.Ref, layer: Int, heads: Int, selected: Int, rows: Int, firstPosition: Int,
        firstSlot: Int = 0, subtract: Int = 0, ratio: Int = 1, minPosition: Int = 0, tailPool: Int = 0, picks: Bool,
        pickEvery: Int = 1, group: Int?
    ) throws {
        guard let sums = attentionSums, selected > firstSlot else { return }
        let gen = sums.generating
        sums.layers.insert(layer)
        if gen { sums.pairs.gen += rows } else { sums.pairs.pre += rows }
        let c = sums.capacity
        let token = gen && rows == 1 && sums.row < sums.tokens ? c * (4 + sums.groupLayers.count) + sums.row * sums.width : -1
        let ints: [Int32] = [
            heads, selected, firstSlot, subtract, ratio, pickEvery, picks ? 1 : 0, firstPosition, minPosition, tailPool, c,
            (gen ? 1 : 0) * c, (gen ? 3 : 2) * c, gen ? group.map { (4 + $0) * c } ?? -1 : -1, token, sums.width,
        ].map { Int32($0) }
        try kernels.dispatch(
            encoder, "attn_telemetry", [scores, sel, FamilyKernels.Ref(sums.buffer), FamilyKernels.Ref(sums.map)], ints: ints,
            grid: MTLSize(width: (selected - firstSlot + 63) / 64, height: rows, depth: 1),
            group: MTLSize(width: 64, height: 1, depth: 1))
    }
}
