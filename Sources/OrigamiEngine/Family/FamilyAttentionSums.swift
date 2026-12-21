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

    // Speculative decode: a verify pass's rows may be rejected, so while one runs (`stagingFrom`, its first position) the
    // kernels add each row's generated sums to its own slice of `staging` ([row][generated mass, generated picks, per
    // group, per message]); `keep` then marks how many rows the reply kept, and `encodeCommit` (in the next pass's command
    // buffer) or `commitOnCPU` (when the reply ends) adds those rows to the sums and clears every staged row.
    package private(set) var staging: MTLBuffer?
    package var stagingFrom: Int?
    /// Floats a staged row holds.
    package var rowStride: Int { capacity * (2 + groupLayers.count) + width }
    /// Rows staged since the last `keep`, counted per layer pass (the generated pairs they would add).
    package var stagedPairs = 0
    /// A kept verify waiting for its commit: rows verified and kept, and the generated row of its first.
    package private(set) var pendingKeep: (verified: Int, kept: Int, firstRow: Int)?
    private var commitPipeline: MTLComputePipelineState?

    /// Room for `rows` verify rows: only when the request decodes speculatively.
    package func enableStaging(rows: Int) throws {
        guard staging == nil else { return }
        let device = buffer.device
        guard let staging = device.makeBuffer(length: rows * rowStride * 4, options: .storageModeShared) else {
            throw EngineError("Attention telemetry staging")
        }
        memset(staging.contents(), 0, staging.length)
        let library = try device.makeLibrary(source: Self.commitSource, options: nil)
        commitPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "attn_telemetry_commit")!)
        self.staging = staging
    }
    /// A verify pass of `verified` rows ended with its first `kept` kept, the first of them generated row `firstRow`: the
    /// sums advance by the kept rows (`pairs.gen` by their share of the staged pairs, `row` by `kept`).
    package func keep(verified: Int, kept: Int, firstRow: Int) {
        guard staging != nil, verified > 0 else { return }
        pendingKeep = (verified, kept, firstRow)
        pairs.gen += stagedPairs * kept / verified
        stagedPairs = 0
    }
    private func commitArguments(_ k: (verified: Int, kept: Int, firstRow: Int)) -> [Int32] {
        let base = capacity * (4 + groupLayers.count) + k.firstRow * width
        return [rowStride, k.verified, k.kept, capacity, groupLayers.count, width, base, max(0, tokens - k.firstRow)].map { Int32($0) }
    }
    /// Encodes the pending commit (if any) ahead of the encoder's next work.
    package func encodeCommit(_ encoder: MTLComputeCommandEncoder) {
        guard let k = pendingKeep, let staging, let commitPipeline else { return }
        pendingKeep = nil
        var args = commitArguments(k)
        encoder.setComputePipelineState(commitPipeline)
        encoder.setBuffer(staging, offset: 0, index: 0)
        encoder.setBuffer(buffer, offset: 0, index: 1)
        encoder.setBytes(&args, length: args.count * 4, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: (rowStride + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    /// The pending commit on the CPU, once the GPU has finished (the reply's end).
    package func commitOnCPU() {
        guard let k = pendingKeep, let staging else { return }
        pendingKeep = nil
        let a = commitArguments(k).map(Int.init)
        let (stride, c, groupsEnd) = (a[0], capacity, (2 + groupLayers.count) * capacity)
        let st = staging.contents().assumingMemoryBound(to: Float.self)
        let acc = buffer.contents().assumingMemoryBound(to: Float.self)
        for r in 0..<k.verified {
            for e in 0..<stride where st[r * stride + e] != 0 {
                let v = st[r * stride + e]
                st[r * stride + e] = 0
                guard r < k.kept else { continue }
                if e < c {
                    acc[c + e] += v
                } else if e < 2 * c {
                    acc[3 * c + e - c] += v
                } else if e < groupsEnd {
                    acc[4 * c + e - 2 * c] += v
                } else if r < a[7] {
                    acc[a[6] + r * width + e - groupsEnd] += v
                }
            }
        }
    }
    static let commitSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct CommitArgs { int rowStride; int verified; int kept; int capacity; int groups; int width; int tokenBase; int tokenRows; };
        // Adds the kept verify rows' staged sums to the generated sums (mass, picks, groups, the rows' per-message mass) and
        // clears every staged row; one thread per staged float, the rows in order.
        kernel void attn_telemetry_commit(device float *stage [[buffer(0)]], device atomic_float *acc [[buffer(1)]],
                                          constant CommitArgs &a [[buffer(2)]], uint e [[thread_position_in_grid]]) {
            if ((int)e >= a.rowStride) return;
            int c = a.capacity, groupsEnd = (2 + a.groups) * c, i = (int)e;
            for (int r = 0; r < a.verified; ++r) {
                device float *s = stage + (ulong)r * a.rowStride + e;
                float v = *s;
                if (v == 0.0f) continue;
                *s = 0.0f;
                if (r >= a.kept) continue;
                int dest;
                if (i < c) dest = c + i;
                else if (i < 2 * c) dest = 3 * c + i - c;
                else if (i < groupsEnd) dest = 4 * c + i - 2 * c;
                else if (r < a.tokenRows) dest = a.tokenBase + r * a.width + i - groupsEnd;
                else continue;
                atomic_fetch_add_explicit(&acc[dest], v, memory_order_relaxed);
            }
        }
        """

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
    /// A verify pass kept its first `kept` of `verified` rows: `origami_attention` counts those rows alone.
    func keptAttention(verified: Int, kept: Int) {
        guard let sums = attentionSums, sums.generating else { return }
        sums.keep(verified: verified, kept: kept, firstRow: sums.row)
        sums.row += kept
    }
    /// Adds this attention's weights to `attentionSums` (when a request asked): `scores` [row][head][selected] after the
    /// softmax, `sel` the rows' selections, row 0 at `firstPosition`. See `attn_telemetry` for the rest.
    func addAttention(
        scores: FamilyKernels.Ref, sel: FamilyKernels.Ref, layer: Int, heads: Int, selected: Int, rows: Int, firstPosition: Int,
        firstSlot: Int = 0, subtract: Int = 0, ratio: Int = 1, minPosition: Int = 0, tailPool: Int = 0, picks: Bool,
        pickEvery: Int = 1, group: Int?
    ) throws {
        guard let sums = attentionSums, selected > firstSlot else { return }
        // A kept verify's rows go into the sums before this pass adds anything (or stages its own rows).
        sums.encodeCommit(encoder)
        let gen = sums.generating
        sums.layers.insert(layer)
        let c = sums.capacity
        var ints: [Int32]
        var target = sums.buffer
        if verifiesRows, gen, let staging = sums.staging {
            // A verify pass: each row into its own staged slice (`FamilyAttentionSums.staging`).
            target = staging
            sums.stagedPairs += rows
            let base = (firstPosition - position) * sums.rowStride
            ints = [
                heads, selected, firstSlot, subtract, ratio, pickEvery, picks ? 1 : 0, firstPosition, minPosition, tailPool, c,
                base, base + c, group.map { base + (2 + $0) * c } ?? -1, base + (2 + sums.groupLayers.count) * c, sums.width,
                sums.rowStride,
            ].map { Int32($0) }
        } else {
            if gen { sums.pairs.gen += rows } else { sums.pairs.pre += rows }
            let token = gen && rows == 1 && sums.row < sums.tokens ? c * (4 + sums.groupLayers.count) + sums.row * sums.width : -1
            ints = [
                heads, selected, firstSlot, subtract, ratio, pickEvery, picks ? 1 : 0, firstPosition, minPosition, tailPool, c,
                (gen ? 1 : 0) * c, (gen ? 3 : 2) * c, gen ? group.map { (4 + $0) * c } ?? -1 : -1, token, sums.width, 0,
            ].map { Int32($0) }
        }
        try kernels.dispatch(
            encoder, "attn_telemetry", [scores, sel, FamilyKernels.Ref(target), FamilyKernels.Ref(sums.map)], ints: ints,
            grid: MTLSize(width: (selected - firstSlot + 63) / 64, height: rows, depth: 1),
            group: MTLSize(width: 64, height: 1, depth: 1))
    }
}
