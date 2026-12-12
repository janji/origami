/// `fused_sparse_prefill_attention` (off by default): the compact-reuse prompt attention as three dispatches after
/// the union prepare instead of QK, softmax and PV with BF16 scores and probabilities in device memory. Ported from
/// Splash (Apache-2.0) `q8sgf::sparse_tile` (runtime/metal/kernels/common/sparse_attention_sgf.h, its lane map,
/// fragment orders and value staging from paged_attention_sgf.h) and the split combine of
/// `splash_attention_combine_splits` (paged_attention_tile.h), over Origami's K8 union lists and page table.
/// - Lists: per 8-query group and union K8 tile, the eight rows' 8-bit key masks (two words).
/// - Attention: one group per (key-range split, 8-query group, KV head) of 32 threads per head of the KV head (384 in
///   Flash); a SIMD group per head owns 8 of the 8 x heads-per-KV fused (query, head) rows (96 in Flash), Q in
///   registers, K read from device, V staged transposed; per step four
///   union tiles (32 keys): QK as 128 FP32 MMAs, scores x 1/16, an online softmax whose running maximum is an
///   integer power of two, weights cut to BF16, PV as 128 MMAs; FP32 partial O, maximum exponent and sum.
/// - Reduce: one thread per output element combines the splits in order, divides once and stores BF16-rounded
///   FP32 at the same place as the current PV (the gate and narrowing that follow are unchanged).
/// NOT BITWISE with the current kernels (unrounded scores, one division, the BF16 cut of unnormalised weights).
/// Each union tile is one MMA at fixed key positions, a row's exponent scale changes only by exact powers of two
/// and splits are absolute key ranges, so a row's bits do not depend on the other rows of its group (checked;
/// contributions more than 2^-126 below the row's largest one may flush differently).
package enum FusedSparsePrefillAttention {
    package static let maximumSplits = 4
    package struct Layout {
        /// Partials start at byte 0 of the score scratch (over the compact metadata, read before by the lists).
        package let splits, splitTiles, groups, statisticsOffset, masksOffset: Int
    }
    package static func layout(
        _ reuse: CompactPrefillReuse.Layout, rows: Int, keys: Int, shape: QwenShape = ModelLayout.shape
    ) throws -> Layout {
        func aligned(_ n: Int) -> Int { (n + 255) / 256 * 256 }
        let groups = (rows + 7) / 8
        let masksBytes = groups * reuse.maximumUnionTiles * 8
        let masksOffset = (reuse.compact.bytes - masksBytes) / 256 * 256
        let partialBytes = groups * 2 * shape.tileRows * 256 * 4
        let statisticBytes = groups * 2 * shape.tileRows * 2 * 4
        var splits = maximumSplits
        while splits > 0 && aligned(splits * partialBytes) + aligned(splits * statisticBytes) > masksOffset { splits -= 1 }
        guard splits > 0, masksOffset >= reuse.compact.probabilitiesOffset else {
            throw EngineError("Fused sparse attention exceeds the compact score region")
        }
        let tiles = (keys + 7) / 8
        return .init(
            splits: splits, splitTiles: (tiles + splits - 1) / splits, groups: groups,
            statisticsOffset: aligned(splits * partialBytes), masksOffset: masksOffset)
    }

    static let source = #"""
        #if ORIGAMI_PAGED_KV
        inline device const ushort *origami_key_row(ORIGAMI_KV_ARGS table, uint token) {
            uint old = table.offset[0];
            return token < old ? table.keys[token / 256] + (token % 256) * 512 : table.newKeys + (token - old) * 512;
        }
        #else
        inline device const ushort *origami_key_row(ORIGAMI_KV_ARGS keys, uint token) { return keys + token * 512; }
        #endif
        constant uint origami_fs_none = 0xffffffffu;
        constant int origami_fs_floor = -1073741824;
        // Splash's fragment orders: the staged place of key k of MMA step s, and the dimension of k row k at QK step t.
        inline uint origami_fs_place(uint k, uint s) { return 8 * (k >> 1) + 4 * (s >> 1) + (s & 1) + 2 * (k & 1); }
        inline uint origami_fs_dimension(uint k, uint t) { return 16 * (k >> 1) + 4 * (t >> 1) + (t & 1) + 2 * (k & 1); }
        inline float2 origami_fs_halves(uint a, uint b, bool high) {
            return high ? float2(as_type<float>(a & 0xffff0000u), as_type<float>(b & 0xffff0000u))
                        : float2(as_type<float>(a << 16), as_type<float>(b << 16));
        }
        inline void origami_fs_mma(thread float2 &c, float2 a, float2 b) {
            simdgroup_float8x8 A, B, C, D;
            A.thread_elements()[0] = a.x; A.thread_elements()[1] = a.y;
            B.thread_elements()[0] = b.x; B.thread_elements()[1] = b.y;
            C.thread_elements()[0] = c.x; C.thread_elements()[1] = c.y;
            simdgroup_multiply_accumulate(D, A, B, C);
            c = float2(D.thread_elements()[0], D.thread_elements()[1]);
        }
        // 2^e, exact; 0 below the normal range.
        inline float origami_fs_pow2(int e) { return e < -126 ? 0.0f : as_type<float>(uint(min(e, 128) + 127) << 23); }

        // One 256-thread group per 8 queries: for each union K8 tile, the eight rows' key masks (row r's 8 bits at
        // r % 4 * 8 of word r / 4), from each row's sorted tile list and mappings. Integer only.
        kernel void origami_fused_sparse_lists(device const uint *metadata [[buffer(0)]],
            device const uint *packed [[buffer(1)]], device const uint *unionCounts [[buffer(2)]],
            device uint2 *masks [[buffer(3)]], constant uint *shape [[buffer(4)]],
            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            uint rows = min(8u, shape[0] - group * 8), count = unionCounts[group];
            packed += group * shape[3];
            masks += group * shape[4];
            for (uint i = tid; i < count; i += 256) {
                uint tile = origami_compact_union_id(packed, i);
                uint2 m = uint2(0);
                for (uint r = 0; r < rows; ++r) {
                    device const uint *meta = metadata + (group * 8 + r) * origami_compact_stride;
                    uint at = origami_compact_find(meta + 1025 + origami_compact_max, meta[origami_compact_stride - 1], tile);
                    uint bits = at < origami_compact_max ? (meta[1025 + 2 * origami_compact_max + at] >> 12) & 255u : 0u;
                    if (r < 4) m.x |= bits << (8 * r); else m.y |= bits << (8 * (r - 4));
                }
                masks[i] = m;
            }
        }

        // Splash q8sgf::sparse_tile for BF16 K/V over a K8 union list. Grid (splits, 8-query groups, KV heads),
        // SHAPE_TILE_THREADS threads. Lane (fm, fn) of SIMD group sg holds fused rows f = sg * 8 + fn and f + 1 (query
        // f / SHAPE_HEADS_PER_KV, heads kv * SHAPE_HEADS_PER_KV + f % SHAPE_HEADS_PER_KV and the next). Slot s of a step is union tile s: S^T tile s has key tile * 8 + fm in row
        // fm, and the PV MMA of step s reads that tile's eight keys, so a row's keys always meet the same MMA
        // positions. Split `split` takes the union tiles in [split, split + 1) x shape[6].
        struct origami_fs_scratch {
            uint tiles[4];
            uint2 masks[4];
            alignas(16) ushort values[256 * 32];
        };
        kernel void origami_fused_sparse_attention(device const ushort *queries [[buffer(0)]],
            ORIGAMI_KV_ARGS kv [[buffer(1)]], ORIGAMI_KV_ARGS values [[buffer(2)]], device const uint *packed [[buffer(3)]],
            device const uint *unionCounts [[buffer(4)]], device const uint2 *masks [[buffer(5)]],
            device float *partials [[buffer(6)]], device float *statistics [[buffer(7)]],
            constant uint *shape [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]]) {
            threadgroup origami_fs_scratch scratch;
            threadgroup uint range[2];
            uint n = shape[1], split = group.x, tileGroup = group.y, kvHead = group.z;
            uint count = unionCounts[tileGroup];
            packed += tileGroup * shape[3];
            masks += tileGroup * shape[4];
            if (tid < 2) {
                uint bound = (split + tid) * shape[6], lo = 0, hi = count;
                while (lo < hi) {
                    uint middle = (lo + hi) / 2;
                    if (origami_compact_union_id(packed, middle) < bound) lo = middle + 1; else hi = middle;
                }
                range[tid] = lo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint begin = range[0], end = range[1];
            ORIGAMI_FRAG(lane, fm, fn)
            const uint row = sg * 8 + fn, queryRow = row / SHAPE_HEADS_PER_KV, query = tileGroup * 8 + queryRow;
            const bool active = query < shape[0];
            uint q[4][8];
            {
                device const ushort *q0 = queries + (min(query, shape[0] - 1) * SHAPE_HEADS + kvHead * SHAPE_HEADS_PER_KV + row % SHAPE_HEADS_PER_KV) * 256, *q1 = q0 + 256;
                #pragma unroll
                for (uint b = 0; b < 4; ++b)
                    #pragma unroll
                    for (uint t = 0; t < 8; ++t) {
                        uint d = 64 * b + origami_fs_dimension(fm, t);
                        q[b][t] = active ? uint(q0[d]) | (uint(q1[d]) << 16) : 0u;
                    }
            }
            float2 output[32];
            #pragma unroll
            for (uint d = 0; d < 32; ++d) output[d] = float2(0.0f);
            int2 rowMax = int2(origami_fs_floor);
            float2 rowSum = float2(0.0f);
            // 1/16 x log2(e): the score scale is a power of two, so this is (score / 16) x log2(e) rounded once.
            const float scale2 = 0.0625f * M_LOG2E_F;
            for (uint step = begin; step < end; step += 4) {
                if (tid < 4) {
                    uint index = step + tid;
                    scratch.tiles[tid] = index < end ? origami_compact_union_id(packed, index) : origami_fs_none;
                    scratch.masks[tid] = index < end ? masks[index] : uint2(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // V of the step's 32 keys as [dimension][place]; keys past the list or past n are zero.
                for (uint chunk = tid; chunk < 1024; chunk += SHAPE_TILE_THREADS) {
                    uint token = chunk / 32, first = (chunk % 32) * 8, slot = token / 8, k = token % 8;
                    uint tile = scratch.tiles[slot];
                    uint4 data = uint4(0);
                    if (tile != origami_fs_none && tile * 8 + k < n)
                        data = *reinterpret_cast<device const uint4 *>(origami_value_row(values, tile * 8 + k) + kvHead * 256 + first);
                    uint place = origami_fs_place(k, slot);
                    thread const ushort *element = reinterpret_cast<thread const ushort *>(&data);
                    #pragma unroll
                    for (uint e = 0; e < 8; ++e) scratch.values[(first + e) * 32 + place] = element[e];
                }
                bool allowed[4];
                device const ushort *keyRows[4];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    uint tile = scratch.tiles[s], key = tile * 8 + fm;
                    uint2 m = scratch.masks[s];
                    uint bits = queryRow < 4 ? m.x >> (8 * queryRow) : m.y >> (8 * (queryRow - 4));
                    bool exists = tile != origami_fs_none && key < n;
                    allowed[s] = exists && ((bits >> fm) & 1u) != 0;
                    // The K fragment serves all eight columns (rows) of the MMA, so it loads whatever this row selects.
                    keyRows[s] = exists ? origami_key_row(kv, key) + kvHead * 256 : nullptr;
                }
                float2 scores[4];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) scores[s] = float2(0.0f);
                #pragma unroll
                for (uint b = 0; b < 4; ++b)
                    #pragma unroll
                    for (uint s = 0; s < 4; ++s) {
                        uint4 low = uint4(0), high = uint4(0);
                        if (keyRows[s]) {
                            low = reinterpret_cast<device const uint4 *>(keyRows[s] + 64 * b + 8 * fn)[0];
                            high = reinterpret_cast<device const uint4 *>(keyRows[s] + 64 * b + 8 * fn)[1];
                        }
                        #pragma unroll
                        for (uint t = 0; t < 8; ++t) {
                            uint4 words = t < 4 ? low : high;
                            uint j = 2 * ((t >> 1) & 1);
                            origami_fs_mma(scores[s], origami_fs_halves(words[j], words[j + 1], t & 1),
                                float2(as_type<float>(q[b][t] << 16), as_type<float>(q[b][t] & 0xffff0000u)));
                        }
                    }
                // Each score as g x 2^e with g = 2^frac in [1, 2) and e = floor: the row's scale 2^-max moves by exact
                // powers of two, whatever keys share a step. -inf scores weigh nothing; +inf and NaN give NaN.
                float2 g[4];
                int2 e[4];
                int2 localMax = int2(origami_fs_floor);
                #pragma unroll
                for (uint s = 0; s < 4; ++s)
                    for (uint c = 0; c < 2; ++c) {
                        float x = scores[s][c] * scale2, gc = 0.0f;
                        int ec = origami_fs_floor;
                        if (allowed[s] && x != -INFINITY) {
                            if (isfinite(x)) { float whole = floor(x); ec = int(whole); gc = exp2(x - whole); }
                            else gc = NAN;
                        }
                        g[s][c] = gc; e[s][c] = ec;
                        if (ec != origami_fs_floor) localMax[c] = max(localMax[c], ec + 1);
                    }
                localMax = max(localMax, simd_shuffle_xor(localMax, 2));
                localMax = max(localMax, simd_shuffle_xor(localMax, 4));
                localMax = max(localMax, simd_shuffle_xor(localMax, 16));
                const int2 nextMax = max(rowMax, localMax);
                const float2 rescale(origami_fs_pow2(rowMax.x - nextMax.x), origami_fs_pow2(rowMax.y - nextMax.y));
                rowMax = nextMax;
                rowSum *= rescale;
                float2 weights[4];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    float2 p = float2(allowed[s] ? g[s].x * origami_fs_pow2(e[s].x - nextMax.x) : 0.0f,
                                      allowed[s] ? g[s].y * origami_fs_pow2(e[s].y - nextMax.y) : 0.0f);
                    // A tile's own sum (fixed tree over its eight keys), then the tiles in list order.
                    float2 tileSum = p;
                    tileSum += simd_shuffle_xor(tileSum, 2);
                    tileSum += simd_shuffle_xor(tileSum, 4);
                    tileSum += simd_shuffle_xor(tileSum, 16);
                    rowSum += tileSum;
                    weights[s] = float2(round_bf16(p.x), round_bf16(p.y));
                }
                if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
                    #pragma unroll
                    for (uint d = 0; d < 32; ++d) output[d] *= rescale;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const ushort *valueRow = scratch.values + fm * 32 + 4 * fn;
                #pragma unroll
                for (uint d = 0; d < 32; ++d) {
                    uint4 words = *reinterpret_cast<threadgroup const uint4 *>(valueRow + d * 8 * 32);
                    origami_fs_mma(output[d], origami_fs_halves(words.x, words.y, false), weights[0]);
                    origami_fs_mma(output[d], origami_fs_halves(words.x, words.y, true), weights[1]);
                    origami_fs_mma(output[d], origami_fs_halves(words.z, words.w, false), weights[2]);
                    origami_fs_mma(output[d], origami_fs_halves(words.z, words.w, true), weights[3]);
                }
                // PV's reads of the stage and every lane's reads of the slots end before the next step replaces them.
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint slot = (split * shape[5] + tileGroup) * 2 + kvHead;
            device float *target = partials + slot * SHAPE_TILE_ROWS * 256;
            #pragma unroll
            for (uint d = 0; d < 32; ++d) {
                target[row * 256 + 8 * d + fm] = output[d].x;
                target[(row + 1) * 256 + 8 * d + fm] = output[d].y;
            }
            if (fm == 0) {
                device float *stat = statistics + (slot * SHAPE_TILE_ROWS + row) * 2;
                stat[0] = float(rowMax.x); stat[1] = rowSum.x; stat[2] = float(rowMax.y); stat[3] = rowSum.y;
            }
        }

        // Grid (heads, rows), 256 threads: the splits in order, each scaled by 2^(its exponent - the largest),
        // one division, BF16-rounded FP32 out. A row with no selected key averages every key with weight
        // BF16(1/n), as the current softmax's uniform default does.
        kernel void origami_fused_sparse_reduce(device const float *partials [[buffer(0)]],
            device const float *statistics [[buffer(1)]], device const uint *counts [[buffer(2)]],
            ORIGAMI_KV_ARGS values [[buffer(3)]], device float *out [[buffer(4)]], constant uint *shape [[buffer(5)]],
            uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
            uint head = group.x, query = group.y, n = shape[1], groups = shape[5], splits = shape[7];
            uint kvHead = head / SHAPE_HEADS_PER_KV, row = (query % 8) * SHAPE_HEADS_PER_KV + head % SHAPE_HEADS_PER_KV, tileGroup = query / 8;
            float o = 0.0f, sum = 0.0f;
            if (min(counts[query], origami_compact_max) == 0) {
                float uniform = round_bf16(1.0f / float(n));
                for (uint key = 0; key < n; ++key) o += uniform * load_bf16(origami_value_bits(values, key * 512 + kvHead * 256 + d));
                sum = 1.0f;
            } else {
                float maximum = float(origami_fs_floor);
                for (uint s = 0; s < splits; ++s)
                    maximum = max(maximum, statistics[(((s * groups + tileGroup) * 2 + kvHead) * SHAPE_TILE_ROWS + row) * 2]);
                for (uint s = 0; s < splits; ++s) {
                    uint at = ((s * groups + tileGroup) * 2 + kvHead) * SHAPE_TILE_ROWS + row;
                    float weight = origami_fs_pow2(int(statistics[at * 2] - maximum));
                    o += partials[at * 256 + d] * weight;
                    sum += statistics[at * 2 + 1] * weight;
                }
            }
            out[(query * SHAPE_HEADS + head) * 256 + d] = round_bf16(o / sum);
        }
        """#
}
