import Darwin
import Foundation
import Metal
import ObjectiveC

private final class BatchedSelectionAllocation {
    let ledger: MemoryLedger
    let reservation: MemoryLedger.Reservation
    init(ledger: MemoryLedger, bytes: UInt64) throws {
        self.ledger = ledger
        reservation = try ledger.reserve(bytes: bytes, category: "batched-selection-buffers")
    }
    deinit { try? ledger.release(reservation) }
}
private enum BatchedSelectionAssociation { nonisolated(unsafe) static var key: UInt8 = 0 }

/// Exact batched counterpart of ReferenceKernels.topIndices. Comparison uses
/// the original Float32 BIT pattern: NaNs sort after -infinity; signed zeros
/// and subnormals tie with +zero; equal keys retain ascending column index.
/// No floating-point arithmetic, score conversion, or approximate top-k occurs.
///
/// Up to 1024 entries are sorted in each 8 KiB threadgroup workspace. Sorted
/// top-k chunks are reduced through stable parallel-rank merges. A 65,536-column
/// domain (262,144 keys) takes six merge encoders, the maximum 262,144 columns
/// (1,048,576 keys) eight, and one final CPU wait.
/// `encodeTopIndices` past 2,048 columns instead runs one radix-select group per row (`selection_radix_top`): the
/// same pairs in the same order, since the order is total.
/// Temporary Metal buffers own page-rounded ledger charges until the underlying
/// resources retire. Input scores and returned index arrays remain caller-owned.
/// The same schedule selects the QSA indexer's 512 blocks and the MoE router's 10 of 512 experts
/// (one 512-column chunk, no merge).
public final class BatchedTopIndices {
    public static let maximumRows = 256
    public static let maximumColumns = PinnedIndexer.maximumBlocks
    public static let maximumCount = 512
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let chunkPipeline, smallTopPipeline, mergePipeline, maskPipeline, radixPipeline: MTLComputePipelineState
    /// Columns from which `encodeTopIndices` takes one radix-select group per row instead of the chunk sort and merges
    /// (the same pairs in the same order; at 2,048 columns the two are even). The twin check sets it past the maximum.
    package var radixMinimumColumns = 2049
    private let ledger: MemoryLedger

    public init(ledger: MemoryLedger) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("Batched selection Metal runtime unavailable")
        }
        try ModelContract.validate(device: device)
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        let library = try device.makeLibrary(source: Self.source, options: options)
        guard let chunk = library.makeFunction(name: "selection_sorted_chunks"),
            let smallTop = library.makeFunction(name: "selection_top_small"),
            let merge = library.makeFunction(name: "selection_merge_chunks"),
            let mask = library.makeFunction(name: "selection_mask_columns"),
            let radix = library.makeFunction(name: "selection_radix_top")
        else {
            throw EngineError("Missing batched selection kernel")
        }
        chunkPipeline = try device.makeComputePipelineState(function: chunk)
        smallTopPipeline = try device.makeComputePipelineState(function: smallTop)
        mergePipeline = try device.makeComputePipelineState(function: merge)
        maskPipeline = try device.makeComputePipelineState(function: mask)
        radixPipeline = try device.makeComputePipelineState(function: radix)
        guard chunkPipeline.maxTotalThreadsPerThreadgroup >= 256, radixPipeline.maxTotalThreadsPerThreadgroup >= 256 else {
            throw EngineError("Batched selection requires 256-thread groups")
        }
        self.device = device
        self.queue = queue
        self.ledger = ledger
    }

    /// Causal masking precedes full-domain selection. Visibility filtering after
    /// sorting preserves future -infinity versus visible NaN behavior exactly.
    public func selectedPositions(scores: [Float], positions: [Int], kvLength: Int) throws -> [[UInt32]] {
        let columns = kvLength / 4
        guard kvLength > 0, kvLength <= PinnedAttention.maximumContext, !positions.isEmpty,
            positions.count <= Self.maximumRows, positions.allSatisfy({ $0 >= 0 && $0 < kvLength }),
            scores.count == positions.count * columns
        else { throw EngineError("Invalid batched causal indexer domain") }
        if kvLength <= 2048 { return positions.map { (0...$0).map(UInt32.init) } }
        var masked = scores
        for row in positions.indices {
            for column in 0..<columns where column * 4 + 3 > positions[row] { masked[row * columns + column] = -.infinity }
        }
        let selected = try topIndices(scores: masked, columns: columns, count: min(512, columns))
        return positions.indices.map { row in
            var result: [UInt32] = []
            for block in selected[row] where Int(block) * 4 + 3 <= positions[row] {
                result.append(contentsOf: (0..<4).map { block * 4 + UInt32($0) })
            }
            let tail = (positions[row] + 1) / 4 * 4
            if tail <= positions[row] { result.append(contentsOf: (tail...positions[row]).map(UInt32.init)) }
            return result.sorted()
        }
    }

    /// Scores are row-major. Count is shared by all rows and must not exceed
    /// the column count. Returned rows each contain exactly `count` indices.
    public func topIndices(scores: [Float], columns: Int, count: Int) throws -> [[UInt32]] {
        guard (1...Self.maximumColumns).contains(columns), !scores.isEmpty,
            scores.count % columns == 0, scores.count / columns <= Self.maximumRows,
            (1...min(Self.maximumCount, columns)).contains(count)
        else {
            throw EngineError("Invalid batched selection row, column, or top-k geometry")
        }
        let rows = scores.count / columns
        var chunkWidth = 1
        while chunkWidth < min(columns, 1024) { chunkWidth *= 2 }
        let chunkCount = (columns + chunkWidth - 1) / chunkWidth
        let threads = min(256, chunkWidth)
        return try autoreleasepool {
            let input = try allocate(bytes: scores.count * MemoryLayout<Float>.stride)
            scores.withUnsafeBytes { input.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            // Each sorted entry is a uint2(key, original-column-index).
            let first = try allocate(bytes: rows * chunkCount * count * 8)
            // Later levels only shrink, so the first merge's output is the
            // largest second backing needed by the ping-pong schedule.
            let second: MTLBuffer?
            if chunkCount > 1 { second = try allocate(bytes: rows * ((chunkCount + 1) / 2) * count * 8) } else { second = nil }
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw EngineError("Batched selection command allocation failed", code: "insufficient_memory")
            }
            command.label = "selection-exact-chunk-sort-merge"
            encoder.setComputePipelineState(chunkPipeline)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(first, offset: 0, index: 1)
            let shape = [rows, columns, count, chunkCount, chunkWidth, threads].map(UInt32.init)
            shape.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 2) }
            encoder.dispatchThreadgroups(
                MTLSize(width: chunkCount, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            encoder.endEncoding()
            var current = first
            var currentChunks = chunkCount
            while currentChunks > 1 {
                let outputChunks = (currentChunks + 1) / 2
                let destination = current === first ? second! : first
                guard let mergeEncoder = command.makeComputeCommandEncoder() else {
                    throw EngineError("Batched selection merge encoder allocation failed", code: "insufficient_memory")
                }
                mergeEncoder.setComputePipelineState(mergePipeline)
                mergeEncoder.setBuffer(current, offset: 0, index: 0)
                mergeEncoder.setBuffer(destination, offset: 0, index: 1)
                let mergeShape = [count, currentChunks, outputChunks].map(UInt32.init)
                mergeShape.withUnsafeBytes { mergeEncoder.setBytes($0.baseAddress!, length: $0.count, index: 2) }
                mergeEncoder.dispatchThreads(
                    MTLSize(width: rows * outputChunks * count * 2, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(256, mergePipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
                mergeEncoder.endEncoding()
                current = destination
                currentChunks = outputChunks
            }
            command.commit()
            try command.waitBounded()
            guard command.status == .completed else {
                throw EngineError.gpu("Batched selection dispatch failed", command.error)
            }
            let pairs = current.contents().assumingMemoryBound(to: UInt32.self)
            var output = [[UInt32]]()
            output.reserveCapacity(rows)
            for row in 0..<rows {
                var indices = [UInt32]()
                indices.reserveCapacity(count)
                for rank in 0..<count {
                    let index = pairs[(row * count + rank) * 2 + 1]
                    guard index < UInt32(columns) else { throw EngineError("Batched selection published a padding index") }
                    indices.append(index)
                }
                output.append(indices)
            }
            return output
        }
    }

    /// Chunk geometry and the two ping-pong pair buffers `encodeTopIndices` needs.
    package struct BufferPlan {
        let rows, columns, count, chunkWidth, chunkCount, threads: Int
        package var firstBytes: Int { rows * chunkCount * count * 8 }
        package var secondBytes: Int { chunkCount > 1 ? rows * ((chunkCount + 1) / 2) * count * 8 : 0 }
    }

    package static func bufferPlan(rows: Int, columns: Int, count: Int) throws -> BufferPlan {
        guard (1...maximumRows).contains(rows), (1...maximumColumns).contains(columns),
            (1...min(maximumCount, columns)).contains(count)
        else { throw EngineError("Invalid encoded selection geometry") }
        var width = 1
        while width < min(columns, 1024) { width *= 2 }
        return BufferPlan(
            rows: rows, columns: columns, count: count, chunkWidth: width,
            chunkCount: (columns + width - 1) / width, threads: min(256, width))
    }

    /// Encode precisely the existing chunk-sort/merge schedule. Returned pairs
    /// are still in score order. No causal expansion, validation, or command
    /// completion is implied by returning this provisional device buffer.
    /// `positions` (the radix path only, else nil): each row's position (uint32 per row); column c counts as -infinity
    /// unless c * 4 + 3 <= the row's position, the bits `QSADeviceSelection`'s masked copy gave it.
    package func encodeTopIndices(
        _ command: MTLCommandBuffer, scores: MTLBuffer, first: MTLBuffer,
        second: MTLBuffer?, rows: Int, columns: Int, count: Int, positions: MTLBuffer? = nil
    ) throws -> MTLBuffer {
        let p = try Self.bufferPlan(rows: rows, columns: columns, count: count)
        var spans = [(scores, rows * columns * 4), (first, p.firstBytes)]
        if p.secondBytes > 0 {
            guard let second else { throw EngineError("Encoded selection missing merge scratch") }
            spans.append((second, p.secondBytes))
        }
        guard command.commandQueue.device.registryID == device.registryID, command.status == .notEnqueued,
            spans.allSatisfy({ $0.0.device.registryID == device.registryID && $0.0.length >= $0.1 }),
            Set(spans.map { ObjectIdentifier($0.0) }).count == spans.count,
            positions.map({ columns >= radixMinimumColumns && $0.length >= rows * 4 }) ?? true,
            let e = command.makeComputeCommandEncoder()
        else { throw EngineError("Invalid encoded selection spans/command") }
        if columns <= 512, count <= 16 {
            e.setComputePipelineState(smallTopPipeline)
            e.setBuffer(scores, offset: 0, index: 0)
            e.setBuffer(first, offset: 0, index: 1)
            let shape = [UInt32(columns), UInt32(count)]
            shape.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 2) }
            e.dispatchThreadgroups(
                MTLSize(width: 1, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e.endEncoding()
            return first
        }
        if columns >= radixMinimumColumns {
            var width = 1
            while width < count { width *= 2 }
            let threads = min(1024, radixPipeline.maxTotalThreadsPerThreadgroup / 32 * 32)
            e.setComputePipelineState(radixPipeline)
            e.setBuffer(scores, offset: 0, index: 0)
            e.setBuffer(first, offset: 0, index: 1)
            e.setBuffer(positions ?? scores, offset: 0, index: 2)
            let shape = [columns, count, width, threads, positions == nil ? 0 : 1].map(UInt32.init)
            shape.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 3) }
            e.dispatchThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            e.endEncoding()
            return first
        }
        e.setComputePipelineState(chunkPipeline)
        e.setBuffer(scores, offset: 0, index: 0)
        e.setBuffer(first, offset: 0, index: 1)
        let shape = [rows, columns, count, p.chunkCount, p.chunkWidth, p.threads].map(UInt32.init)
        shape.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 2) }
        e.dispatchThreadgroups(
            MTLSize(width: p.chunkCount, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: p.threads, height: 1, depth: 1))
        e.endEncoding()
        var current = first
        var chunks = p.chunkCount
        while chunks > 1 {
            let outputChunks = (chunks + 1) / 2
            let destination = current === first ? second! : first
            guard let merge = command.makeComputeCommandEncoder() else { throw EngineError("Encoded selection merge unavailable") }
            merge.setComputePipelineState(mergePipeline)
            merge.setBuffer(current, offset: 0, index: 0)
            merge.setBuffer(destination, offset: 0, index: 1)
            let shape = [count, chunks, outputChunks].map(UInt32.init)
            shape.withUnsafeBytes { merge.setBytes($0.baseAddress!, length: $0.count, index: 2) }
            merge.dispatchThreads(
                MTLSize(width: rows * outputChunks * count * 2, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, mergePipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            merge.endEncoding()
            current = destination
            chunks = outputChunks
        }
        return current
    }

    /// Columns `eligible..<columns` of each row become NaN, which ranks below every score and ties go to the lower column,
    /// so a selection of at most `eligible` never takes them (a pruned GGUF's router columns past its experts). No change
    /// when every column is eligible.
    package static func maskColumns(_ scores: inout [Float], columns: Int, eligible: Int) {
        guard eligible < columns else { return }
        for row in 0..<(scores.count / columns) { for column in eligible..<columns { scores[row * columns + column] = .nan } }
    }
    /// `maskColumns` on the GPU, behind whatever wrote `scores` in `command`.
    func encodeMaskColumns(_ command: MTLCommandBuffer, scores: MTLBuffer, rows: Int, columns: Int, eligible: Int) throws {
        guard (1...Self.maximumRows).contains(rows), (1..<columns).contains(eligible), scores.length >= rows * columns * 4,
            let e = command.makeComputeCommandEncoder()
        else { throw EngineError("Invalid selection mask") }
        e.setComputePipelineState(maskPipeline)
        e.setBuffer(scores, offset: 0, index: 0)
        let shape = [columns, eligible].map(UInt32.init)
        shape.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        e.dispatchThreads(
            MTLSize(width: columns - eligible, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, columns - eligible), height: 1, depth: 1))
        e.endEncoding()
    }

    private func allocate(bytes: Int) throws -> MTLBuffer {
        guard bytes > 0, bytes <= device.maxBufferLength else {
            throw EngineError("Batched selection buffer exceeds the Metal allocation bound")
        }
        let page = UInt64(getpagesize())
        let charged = (UInt64(bytes) + page - 1) / page * page
        let owner = try BatchedSelectionAllocation(ledger: ledger, bytes: charged)
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw EngineError("Batched selection buffer allocation failed", code: "insufficient_memory")
        }
        objc_setAssociatedObject(buffer, &BatchedSelectionAssociation.key, owner, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        guard UInt64(buffer.allocatedSize) <= charged else {
            throw EngineError("Batched selection allocation exceeded its reserved page bound")
        }
        return buffer
    }

    private static let source = #"""
        #include <metal_stdlib>
        using namespace metal;
        // Order-preserving uint key of a Float32 bit pattern: NaN -> 0 (below -infinity), subnormals and
        // -0 -> the +0 key, otherwise the usual sign-flip transform. Larger key = better score.
        inline uint selection_key_bits(uint bits) {
            uint mag = bits & 0x7fffffffu;
            if (mag > 0x7f800000u) return 0;
            if (mag < 0x00800000u) bits = 0;
            return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        }
        // Total order on (key, column): higher key first, then lower column. Columns are unique, so no ties.
        inline bool selection_better(uint2 a, uint2 b) {
            return a.x > b.x || (a.x == b.x && a.y < b.y);
        }
        // Register-only 1-SIMD-group top-k for columns <= 512, count <= 16 (covers all 95 Qwen router/pre-route calls/tok):
        // 0 threadgroup memory, 0 threadgroup_barriers; exact same total order (higher key, then lower column, NaN -> 0).
        kernel void selection_top_small(device const uint *scoreBits [[buffer(0)]],
            device uint2 *output [[buffer(1)]], constant uint *shape [[buffer(2)]],
            uint lane [[thread_index_in_simdgroup]], uint3 group [[threadgroup_position_in_grid]]) {
            uint columns = shape[0], count = shape[1];
            uint row = group.y;
            device const uint *rowPtr = scoreBits + row * columns;
            uint keys[16];
            bool alive[16];
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 16; ++s) {
                uint col = s * 32 + lane;
                if (col < columns) {
                    keys[s] = selection_key_bits(rowPtr[col]);
                    alive[s] = true;
                } else {
                    keys[s] = 0;
                    alive[s] = false;
                }
            }
            for (uint rank = 0; rank < count; ++rank) {
                bool hasBest = false;
                uint bestKey = 0;
                uint bestCol = 0xffffffffu;
                uint bestSlot = 0;
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 16; ++s) {
                    if (alive[s]) {
                        uint col = s * 32 + lane;
                        if (!hasBest || keys[s] > bestKey) {
                            hasBest = true;
                            bestKey = keys[s];
                            bestCol = col;
                            bestSlot = s;
                        }
                    }
                }
                uint anyAlive = simd_max(hasBest ? 1u : 0u);
                if (anyAlive == 0u) break;
                uint candKey = hasBest ? bestKey : 0u;
                // Only alive lanes participate in the max; if all alive keys are 0 (all NaN), maxKey is 0 and candCol filters alive lanes.
                uint maxKey = simd_max(candKey);
                uint candCol = (hasBest && bestKey == maxKey) ? bestCol : 0xffffffffu;
                uint winCol = simd_min(candCol);
                if (hasBest && bestCol == winCol) alive[bestSlot] = false;
                if (lane == 0) output[row * count + rank] = uint2(maxKey, winCol);
            }
        }
        // One threadgroup (<= 256 threads) per (chunk of <= 1024 columns, row): bitonic sort of
        // uint2(key, column) in 8 KiB of threadgroup memory; writes the chunk's best `count` in order.
        kernel void selection_sorted_chunks(device const uint *scoreBits [[buffer(0)]],
            device uint2 *output [[buffer(1)]], constant uint *shape [[buffer(2)]],
            uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
            threadgroup uint2 entries[1024];
            uint columns = shape[1], count = shape[2], chunks = shape[3], width = shape[4], threads = shape[5];
            uint chunk = group.x, row = group.y;
            for (uint i = tid; i < width; i += threads) {
                uint column = chunk * width + i;
                // Padding has the lowest key but a unique index after every valid
                // column. Valid NaNs therefore win every tie against padding, and
                // even padding remains totally ordered in intermediate merges.
                uint key = column < columns ? selection_key_bits(scoreBits[row * columns + column]) : 0;
                entries[i] = uint2(key, column);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint span = 2; span <= width; span <<= 1) {
                for (uint distance = span >> 1; distance > 0; distance >>= 1) {
                    for (uint i = tid; i < width; i += threads) {
                        uint other = i ^ distance;
                        // Each disjoint pair has exactly one writer. No other
                        // pair reads either location before the next barrier.
                        if (other > i) {
                            uint2 a = entries[i], b = entries[other];
                            bool descending = (i & span) == 0;
                            bool swap = descending ? selection_better(b, a) : selection_better(a, b);
                            if (swap) { entries[i] = b; entries[other] = a; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint i = tid; i < count; i += threads) output[(row * chunks + chunk) * count + i] = entries[i];
        }
        // Merges sorted chunk pairs: each entry's output rank is its own rank plus the number of better
        // entries in the partner chunk (binary search); ranks >= count are dropped.
        kernel void selection_merge_chunks(device const uint2 *input [[buffer(0)]],
            device uint2 *output [[buffer(1)]], constant uint *shape [[buffer(2)]],
            uint index [[thread_position_in_grid]]) {
            uint count = shape[0], inputChunks = shape[1], outputChunks = shape[2];
            uint entry = index % (2 * count), group = index / (2 * count);
            uint row = group / outputChunks, pair = group % outputChunks;
            uint side = entry / count, ownRank = entry % count, chunk = 2 * pair + side;
            if (chunk >= inputChunks) return;
            uint2 value = input[(row * inputChunks + chunk) * count + ownRank];
            uint otherChunk = 2 * pair + (1 - side), rank = ownRank;
            if (otherChunk < inputChunks) {
                uint base = (row * inputChunks + otherChunk) * count;
                uint lo = 0, hi = count;
                while (lo < hi) {
                    uint mid = (lo + hi) / 2;
                    if (selection_better(input[base + mid], value)) lo = mid + 1;
                    else hi = mid;
                }
                rank += lo;
            }
            // Disjoint input chunks have unique original indices. Stable total
            // ordering therefore assigns exactly one writer to each retained rank.
            if (rank < count) output[(row * outputChunks + pair) * count + rank] = value;
        }
        // One group per row, the same pairs in the same order as the chunk sort and merges (the order is total, so the
        // best `count` and their order are unique): an MSB-first radix select (8 bits a pass) of the count-th best key,
        // every better entry, then the threshold key's entries in column order until count, bitonic-sorted best first.
        // shape = [columns, count, width (a power of two >= count, <= 1024), threads (a multiple of 32, <= 1024), masked].
        // masked: column c is -infinity unless c * 4 + 3 <= positions[row] (QSA's causal mask, read in place of a copy).
        kernel void selection_radix_top(device const uint *scoreBits [[buffer(0)]], device uint2 *output [[buffer(1)]],
            device const uint *positions [[buffer(2)]], constant uint *shape [[buffer(3)]], uint tid [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
            threadgroup atomic_uint histogram[256];
            threadgroup uint2 entries[1024];
            threadgroup uint threshold[2], totals[32];
            threadgroup atomic_uint better;
            uint columns = shape[0], count = shape[1], width = shape[2], threads = shape[3];
            device const uint *scores = scoreBits + row * columns;
            uint position = shape[4] ? positions[row] : 0xffffffffu;
            #define RADIX_KEY(c) selection_key_bits(shape[4] == 0u || (c) * 4u + 3u <= position ? scores[c] : 0xff800000u)
            uint prefix = 0, need = count;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (uint i = tid; i < 256; i += threads) atomic_store_explicit(&histogram[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint high = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
                for (uint c = tid; c < columns; c += threads) {
                    uint key = RADIX_KEY(c);
                    if ((key & high) == prefix) atomic_fetch_add_explicit(&histogram[(key >> shift) & 255u], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // columns >= count, so the bins hold at least `need` entries and the walk stops at a bin.
                if (tid == 0) {
                    uint b = 255;
                    for (;; --b) {
                        uint h = atomic_load_explicit(&histogram[b], memory_order_relaxed);
                        if (h >= need) break;
                        need -= h;
                    }
                    threshold[0] = prefix | (b << shift);
                    threshold[1] = need;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = threshold[0];
                need = threshold[1];
            }
            // Exactly count - need entries have a better key than `prefix`; `need` entries take it, the lowest columns.
            if (tid == 0) atomic_store_explicit(&better, 0u, memory_order_relaxed);
            for (uint i = count + tid; i < width; i += threads) entries[i] = uint2(0u, 0xffffffffu - i);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = tid; c < columns; c += threads) {
                uint key = RADIX_KEY(c);
                if (key > prefix) entries[atomic_fetch_add_explicit(&better, 1u, memory_order_relaxed)] = uint2(key, c);
            }
            uint groups = threads / 32, taken = 0;
            for (uint base = 0; base < columns && taken < need; base += threads) {
                uint c = base + tid;
                bool tie = c < columns && RADIX_KEY(c) == prefix;
                uint before = simd_prefix_exclusive_sum(uint(tie)), sum = simd_sum(uint(tie));
                if (lane == 0) totals[sg] = sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint earlier = 0, all = 0;
                for (uint g = 0; g < groups; ++g) {
                    uint v = totals[g];
                    earlier += g < sg ? v : 0u;
                    all += v;
                }
                uint slot = taken + earlier + before;
                if (tie && slot < need) entries[count - need + slot] = uint2(prefix, c);
                taken += all;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint span = 2; span <= width; span <<= 1) {
                for (uint distance = span >> 1; distance > 0; distance >>= 1) {
                    for (uint i = tid; i < width; i += threads) {
                        uint other = i ^ distance;
                        if (other > i) {
                            uint2 a = entries[i], b = entries[other];
                            bool descending = (i & span) == 0;
                            bool swap = descending ? selection_better(b, a) : selection_better(a, b);
                            if (swap) { entries[i] = b; entries[other] = a; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint i = tid; i < count; i += threads) output[row * count + i] = entries[i];
            #undef RADIX_KEY
        }
        // scores[row][eligible + x] = NaN (shape = [columns, eligible]).
        kernel void selection_mask_columns(device uint *scoreBits [[buffer(0)]], constant uint *shape [[buffer(1)]],
            uint2 p [[thread_position_in_grid]]) {
            if (p.x < shape[0] - shape[1]) scoreBits[p.y * shape[0] + shape[1] + p.x] = 0x7fc00000u;
        }
        """#
}
