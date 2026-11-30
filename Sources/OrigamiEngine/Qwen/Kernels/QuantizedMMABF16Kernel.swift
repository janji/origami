// Copyright © 2023-2024 Apple Inc.
// BM64 x BN64 bfloat-fragment variant of the compact BM32 specialization of pinned MLX affine QMM (1f8e74e3).
// MIT license: engine/THIRD_PARTY_NOTICES.md.

/// Prefill QMM for the dense matrices and the grouped experts (rows >= 64), BITWISE. Same arithmetic contract as
/// `qmm_pinned_tiled32_prefetch_partitions`: BF16 activations, affine 4-bit weights at group `QGROUP` (64 or 32), BF16-rounded
/// dequantized weights, one 8x8x8 MMA per ascending K8 block per output element from a zero FP32
/// accumulator, `round_bf16` of the accumulator, and the BF16 partial boundary per split-K partition.
/// What differs is the tile and the operand path; `engine-checks` (`grouped_mma_bf16_boundaries_counters`, also at
/// group 32) compares the outputs bit for bit with the prefetch kernel on the GPU it runs on. Needs bfloat SIMD-group
/// matrices (Apple8, M2 and later; off on M1); on M5 `QuantizedTensorOpsKernel` replaces it under the same name:
/// - BM64 x BN64 x BK32, 128 threads = 4 SIMD groups in a 2 x 2 arrangement, each owning a 32 x 32
///   sub-tile as 4 x 4 `simdgroup_float8x8` accumulators; threadgroup tiles `xs[64 x 40]`, `ws[64 x 40]`
///   (10,240 bytes); grid `N/64 x ceil(M/64) x splitK`.
/// - Register prefetch of the next K32 step (sixteen activations as four ushort4, eight packed bytes as
///   one uint2, one scale/bias pair per thread) and vector threadgroup stores.
/// - Operand fragments are loaded with `simdgroup_load` of `bfloat` 8x8 blocks (the B block transposed)
///   and multiplied directly into the float accumulators: bfloat x bfloat -> float reproduces the
///   float x float chain bit for bit on this GPU family (proved by the check, not assumed).
/// - Exact fast dequantization: when a group's scale and bias are both finite, `scale * q + bias` is never
///   NaN, so the NaN test of `round_bf16` is skipped for the group's eight values (one uniform branch per
///   group per thread); otherwise the full `round_bf16` runs. The low word of each rounded value is zero,
///   so the pack is `(low >> 16) | high`.
/// Requires N % 64 == 0; callers keep rows >= 64 for the tile to pay off and guarantee 8-byte aligned
/// activation and weight bindings (uint2 / ushort4 loads).
package enum QuantizedMMABF16Kernel {
    static let name = "qmm_pinned_mma_bf16_64x64_partitions"
    static let threadgroupBytes = 2 * 64 * 40 * 2
    /// The kernel's source for the execution keys `quantized_mma_one_barrier` and `quantized_mma_interleaved`
    /// (the latter wins), with the same name, bindings, grid and output contract as `source`.
    package static func source(oneBarrier: Bool, interleaved: Bool) -> String {
        interleaved ? interleavedSource : oneBarrier ? oneBarrierSource : source
    }
    package static func threadgroupBytes(oneBarrier: Bool, interleaved: Bool) -> Int {
        QuantizedTensorOpsKernel.enabled ? threadgroupBytes : interleaved ? 2 * 32 * 72 * 2 : threadgroupBytes
    }
    static let source = #"""
        inline uint qmm_mma_round_fast_bits(float v) {
            const uint b = as_type<uint>(v);
            return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
        }
        kernel void qmm_pinned_mma_bf16_64x64_partitions(
            device const ushort *x [[buffer(0)]], device const uchar *packed [[buffer(1)]],
            device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
            constant uint *shape [[buffer(4)]], device float *out [[buffer(5)]],
            uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
            uint simd [[simdgroup_index_in_threadgroup]]) {
            const uint width = shape[0], outputs = shape[1], rows = shape[2];
            const uint part = tile.z, partition = shape[5];
            const uint kBegin = part * partition, kEnd = kBegin + partition;
            const uint outputBase = part * rows * outputs;
            const uint m = tile.y * 64, n = tile.x * 64, linearThread = simd * 32 + lane;
            threadgroup ushort xs[64 * 40];
            threadgroup ushort ws[64 * 40];
            // Sixteen contiguous activation BF16s per thread (two threads per tile row).
            const uint xm = linearThread / 2, xk = (linearThread % 2) * 16;
            // Sixteen dequantized weights per thread (two threads per output row): eight packed bytes.
            const uint wn = linearThread / 2, wk = (linearThread % 2) * 16;
            const uint qid = lane / 4;
            const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
            const uint sRow = (simd / 2) * 8, sCol = (simd % 2) * 8;
            const bool rowValid = m + xm < rows;
            simdgroup_float8x8 c[4][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) { c[i][j].thread_elements()[0] = 0.0f; c[i][j].thread_elements()[1] = 0.0f; }
            }
            // Registers for the next step: sixteen activations (four ushort4), eight packed bytes (one uint2).
            ushort4 xr0 = ushort4(0), xr1 = ushort4(0), xr2 = ushort4(0), xr3 = ushort4(0);
            uint pr0 = 0, pr1 = 0; ushort sr = 0, br = 0;
            {
                device const ushort4 *xv = (device const ushort4 *)(x + (m + xm) * width + kBegin + xk);
                xr0 = rowValid ? xv[0] : ushort4(0); xr1 = rowValid ? xv[1] : ushort4(0);
                xr2 = rowValid ? xv[2] : ushort4(0); xr3 = rowValid ? xv[3] : ushort4(0);
                const uint metadata = (n + wn) * (width / QGROUP) + kBegin / QGROUP;
                sr = scales[metadata]; br = biases[metadata];
                const uint2 pv = *((device const uint2 *)(packed + (n + wn) * (width / 2) + (kBegin + wk) / 2));
                pr0 = pv.x; pr1 = pv.y;
            }
            for (uint start = kBegin; start < kEnd; start += 32) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    threadgroup ushort4 *xs4 = (threadgroup ushort4 *)(xs + xm * 40 + xk);
                    xs4[0] = xr0; xs4[1] = xr1; xs4[2] = xr2; xs4[3] = xr3;
                    const float scale = from_bf16(sr), bias = from_bf16(br);
                    const float highScale = scale / 16.0f;
                    threadgroup uint *ws2 = (threadgroup uint *)(ws + wn * 40 + wk);
                    const bool exceptional = ((sr & 0x7f80u) == 0x7f80u) || ((br & 0x7f80u) == 0x7f80u);
                    if (!exceptional) {
                        // Finite scale and bias: scale * q + bias is finite or +-Inf, never NaN, so the
                        // NaN test of round_bf16 is redundant and the rounding is the same bits.
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; ++j) {
                            const uchar value = uchar(((j < 4 ? pr0 : pr1) >> (8 * (j % 4))) & 255);
                            ws2[j] = (qmm_mma_round_fast_bits(scale * float(value & 15) + bias) >> 16)
                                | qmm_mma_round_fast_bits(highScale * float(value & 240) + bias);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; ++j) {
                            const uchar value = uchar(((j < 4 ? pr0 : pr1) >> (8 * (j % 4))) & 255);
                            // Match pinned dequantize<T,2,4>; each tile value is rounded
                            // before widening to the FP32 SIMD-matrix accumulator type.
                            const uint low = as_type<uint>(round_bf16(scale * float(value & 15) + bias)) >> 16;
                            const uint high = as_type<uint>(round_bf16(highScale * float(value & 240) + bias)) >> 16;
                            ws2[j] = low | (high << 16);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (start + 32 < kEnd) {
                    device const ushort4 *xv = (device const ushort4 *)(x + (m + xm) * width + start + 32 + xk);
                    xr0 = rowValid ? xv[0] : ushort4(0); xr1 = rowValid ? xv[1] : ushort4(0);
                    xr2 = rowValid ? xv[2] : ushort4(0); xr3 = rowValid ? xv[3] : ushort4(0);
                    const uint metadata = (n + wn) * (width / QGROUP) + (start + 32) / QGROUP;
                    sr = scales[metadata]; br = biases[metadata];
                    const uint2 pv = *((device const uint2 *)(packed + (n + wn) * (width / 2) + (start + 32 + wk) / 2));
                    pr0 = pv.x; pr1 = pv.y;
                }
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_bfloat8x8 a[4], b[4];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(a[i], (threadgroup const bfloat *)(xs + (sRow + i * 16) * 40 + kk), 40);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(b[j], (threadgroup const bfloat *)(ws + (sCol + j * 16) * 40 + kk), 40, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_none);
                    // Serpentine fragment order, as the pinned tile_matmad; each accumulator still
                    // receives exactly one MMA per K8 block.
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            const uint jj = (i % 2 == 0) ? j : 3 - j;
                            simdgroup_multiply_accumulate(c[i][jj], a[i], b[jj], c[i][jj]);
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint row = m + sRow + i * 16 + fm;
                if (row < rows) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j) {
                        const uint col = n + sCol + j * 16 + fn;
                        out[outputBase + row * outputs + col] = round_bf16(c[i][j].thread_elements()[0]);
                        out[outputBase + row * outputs + col + 1] = round_bf16(c[i][j].thread_elements()[1]);
                    }
                }
            }
        }
        """#
}

extension QuantizedMMABF16Kernel {
    /// `quantized_mma_one_barrier`, BITWISE equal to `source` (same operands, same MMA per ascending K8 block), with
    /// the two sub-changes of Splash's prefill tile (Apache-2.0, `runtime/metal/kernels/common/gguf_mma_tile.h`) that
    /// were faster here: rows past `rows` load row `rows - 1` (never stored) instead of selecting zeros, and no
    /// `simdgroup_barrier`s between the fragment loads and the MMAs. The key's namesake, a double-buffered stage with one
    /// threadgroup barrier per step, was 3-6% slower than this (20 KB of threadgroup memory halves the threadgroups a
    /// core holds), and row tiles as the fastest grid dimension 1-10% slower (M2 Pro), so both were left out.
    static let oneBarrierSource = #"""
        inline uint qmm_mma_round_fast_bits(float v) {
            const uint b = as_type<uint>(v);
            return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
        }
        kernel void qmm_pinned_mma_bf16_64x64_partitions(
            device const ushort *x [[buffer(0)]], device const uchar *packed [[buffer(1)]],
            device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
            constant uint *shape [[buffer(4)]], device float *out [[buffer(5)]],
            uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
            uint simd [[simdgroup_index_in_threadgroup]]) {
            const uint width = shape[0], outputs = shape[1], rows = shape[2];
            const uint part = tile.z, partition = shape[5];
            const uint kBegin = part * partition, kEnd = kBegin + partition;
            const uint outputBase = part * rows * outputs;
            const uint m = tile.y * 64, n = tile.x * 64, linearThread = simd * 32 + lane;
            threadgroup ushort xs[64 * 40];
            threadgroup ushort ws[64 * 40];
            const uint xm = linearThread / 2, xk = (linearThread % 2) * 16;
            const uint wn = linearThread / 2, wk = (linearThread % 2) * 16;
            const uint qid = lane / 4;
            const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
            const uint sRow = (simd / 2) * 8, sCol = (simd % 2) * 8;
            // Rows past `rows` read the last row: their sums are never stored (cheaper than a select per load).
            device const ushort *xRow = x + min(m + xm, rows - 1) * width + xk;
            simdgroup_float8x8 c[4][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) { c[i][j].thread_elements()[0] = 0.0f; c[i][j].thread_elements()[1] = 0.0f; }
            }
            ushort4 xr0, xr1, xr2, xr3;
            uint pr0, pr1; ushort sr, br;
            {
                device const ushort4 *xv = (device const ushort4 *)(xRow + kBegin);
                xr0 = xv[0]; xr1 = xv[1]; xr2 = xv[2]; xr3 = xv[3];
                const uint metadata = (n + wn) * (width / QGROUP) + kBegin / QGROUP;
                sr = scales[metadata]; br = biases[metadata];
                const uint2 pv = *((device const uint2 *)(packed + (n + wn) * (width / 2) + (kBegin + wk) / 2));
                pr0 = pv.x; pr1 = pv.y;
            }
            for (uint start = kBegin; start < kEnd; start += 32) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup ushort *xb = xs, *wb = ws;
                {
                    threadgroup ushort4 *xs4 = (threadgroup ushort4 *)(xb + xm * 40 + xk);
                    xs4[0] = xr0; xs4[1] = xr1; xs4[2] = xr2; xs4[3] = xr3;
                    const float scale = from_bf16(sr), bias = from_bf16(br);
                    const float highScale = scale / 16.0f;
                    threadgroup uint *ws2 = (threadgroup uint *)(wb + wn * 40 + wk);
                    const bool exceptional = ((sr & 0x7f80u) == 0x7f80u) || ((br & 0x7f80u) == 0x7f80u);
                    if (!exceptional) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; ++j) {
                            const uchar value = uchar(((j < 4 ? pr0 : pr1) >> (8 * (j % 4))) & 255);
                            ws2[j] = (qmm_mma_round_fast_bits(scale * float(value & 15) + bias) >> 16)
                                | qmm_mma_round_fast_bits(highScale * float(value & 240) + bias);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; ++j) {
                            const uchar value = uchar(((j < 4 ? pr0 : pr1) >> (8 * (j % 4))) & 255);
                            const uint low = as_type<uint>(round_bf16(scale * float(value & 15) + bias)) >> 16;
                            const uint high = as_type<uint>(round_bf16(highScale * float(value & 240) + bias)) >> 16;
                            ws2[j] = low | (high << 16);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (start + 32 < kEnd) {
                    device const ushort4 *xv = (device const ushort4 *)(xRow + start + 32);
                    xr0 = xv[0]; xr1 = xv[1]; xr2 = xv[2]; xr3 = xv[3];
                    const uint metadata = (n + wn) * (width / QGROUP) + (start + 32) / QGROUP;
                    sr = scales[metadata]; br = biases[metadata];
                    const uint2 pv = *((device const uint2 *)(packed + (n + wn) * (width / 2) + (start + 32 + wk) / 2));
                    pr0 = pv.x; pr1 = pv.y;
                }
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_bfloat8x8 a[4], b[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(a[i], (threadgroup const bfloat *)(xb + (sRow + i * 16) * 40 + kk), 40);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(b[j], (threadgroup const bfloat *)(wb + (sCol + j * 16) * 40 + kk), 40, ulong2(0, 0), true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            const uint jj = (i % 2 == 0) ? j : 3 - j;
                            simdgroup_multiply_accumulate(c[i][jj], a[i], b[jj], c[i][jj]);
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint row = m + sRow + i * 16 + fm;
                if (row < rows) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j) {
                        const uint col = n + sCol + j * 16 + fn;
                        out[outputBase + row * outputs + col] = round_bf16(c[i][j].thread_elements()[0]);
                        out[outputBase + row * outputs + col + 1] = round_bf16(c[i][j].thread_elements()[1]);
                    }
                }
            }
        }
        """#

    /// `quantized_mma_interleaved`: Splash's prefill tile structure (Apache-2.0, ported from
    /// `runtime/metal/kernels/common/gguf_mma_tile.h`, `prefill_accumulate_rows`, `load_inputs`, `mma_group`) with
    /// Origami's operands and contract. NOT bitwise with `source`: the eight K of each MMA are, at MMA step j (0-3) of
    /// a K32 group, the physical inputs {4c + j, 16 + 4c + j} for c = 0...3 instead of the ascending block 8j...8j+7;
    /// the products (BF16 activations x round_bf16(scale * q + bias)), the FP32 accumulation from zero per split-K
    /// partition, `round_bf16` of the result and the partials are as in `source`, and every output still sums only its
    /// own row and column, in one order whatever the other rows.
    /// - Threads 0-63 stage a column pair's sixteen K (half of the group) per step into a double-buffered stage
    ///   `ws[2][32 MMA-ordered K][64 columns + 8]`, so one threadgroup barrier per step; activations are never staged.
    /// - Each lane loads its rows' activations as two 8-byte device loads per row fragment (eight per step) into
    ///   registers; operands are set through `thread_elements` (as exact FP32), accumulators are plain `float2` registers.
    /// - SIMD group (half_m, half_n) owns tile rows 32 half_m... and columns 32 half_n...; a SIMD group with no live row
    ///   only stages; rows past `rows` load row `rows - 1` and are never stored. The grid stays `source`'s (row tiles
    ///   as the fastest dimension, Splash's order, measured 0-3% slower here).
    /// On M2 Pro it measured within -4%...+8% of `source` (no gain over `oneBarrierSource`, which is faster): the tile
    /// is bound by the MMAs, not by the staging, the barriers or the operand type (half weights gained 1%).
    static let interleavedSource = #"""
        inline uint qmm_mma_round_fast_bits(float v) {
            const uint b = as_type<uint>(v);
            return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
        }
        // c += a x b for one lane's elements: two BF16 bit patterns each of a and b, widened exactly to FP32 (float
        // operands measured faster than bfloat ones here, with the same bits).
        inline void qmm_mma_float2(thread float2 &c, uint a, uint b) {
            simdgroup_float8x8 A, B;
            reinterpret_cast<thread float2 &>(A.thread_elements()) = float2(as_type<float>(a << 16), as_type<float>(a & 0xffff0000u));
            reinterpret_cast<thread float2 &>(B.thread_elements()) = float2(as_type<float>(b << 16), as_type<float>(b & 0xffff0000u));
            simdgroup_float8x8 C, D;
            reinterpret_cast<thread float2 &>(C.thread_elements()) = c;
            simdgroup_multiply_accumulate(D, A, B, C);
            c = reinterpret_cast<thread float2 &>(D.thread_elements());
        }
        // The low 16 bits of `pair` are the dequantized physical K `p` of one column, the high its neighbour column's;
        // stored at MMA-ordered row 8 (p % 4) + 2 ((p % 16) / 4) + p / 16.
        #define QMM_STAGE_ROW(p) (8u * ((p) % 4u) + 2u * (((p) % 16u) / 4u) + (p) / 16u)
        kernel void qmm_pinned_mma_bf16_64x64_partitions(
            device const ushort *x [[buffer(0)]], device const uchar *packed [[buffer(1)]],
            device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
            constant uint *shape [[buffer(4)]], device float *out [[buffer(5)]],
            uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
            uint simd [[simdgroup_index_in_threadgroup]]) {
            const uint width = shape[0], outputs = shape[1], rows = shape[2];
            const uint part = tile.z, partition = shape[5];
            const uint kBegin = part * partition, kEnd = kBegin + partition;
            const uint outputBase = part * rows * outputs;
            const uint m = tile.y * 64, n = tile.x * 64, linearThread = simd * 32 + lane;
            threadgroup ushort ws[2 * 32 * 72];
            const uint qid = lane / 4;
            const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
            const uint halfM = simd / 2, halfN = simd % 2;
            const bool owns = m + 32 * halfM < rows;  // uniform per SIMD group
            // Stager (threads 0-63): columns n + 2 sc and n + 2 sc + 1, physical K 16 sh...16 sh + 15 of each group.
            const bool stages = linearThread < 64;
            const uint sc = linearThread % 32, sh = linearThread / 32;
            const uint col0 = n + 2 * sc, col1 = col0 + 1;
            // A lane's activations: rows 32 halfM + 8 r + fm, physical K 2 fn...2 fn + 3 and 16 + 2 fn...16 + 2 fn + 3.
            device const ushort *xRows[4];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) xRows[r] = x + min(m + 32 * halfM + 8 * r + fm, rows - 1) * width + 2 * fn;
            float2 acc[4][4];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) acc[r][i] = float2(0.0f);
            }
            uint2 p0 = 0, p1 = 0; ushort s0 = 0, b0 = 0, s1 = 0, b1 = 0;
            if (stages) {
                const uint g = kBegin / QGROUP;
                s0 = scales[col0 * (width / QGROUP) + g]; b0 = biases[col0 * (width / QGROUP) + g];
                s1 = scales[col1 * (width / QGROUP) + g]; b1 = biases[col1 * (width / QGROUP) + g];
                p0 = *((device const uint2 *)(packed + col0 * (width / 2) + (kBegin + 16 * sh) / 2));
                p1 = *((device const uint2 *)(packed + col1 * (width / 2) + (kBegin + 16 * sh) / 2));
            }
            for (uint start = kBegin; start < kEnd; start += 32) {
                threadgroup ushort *wb = ws + (((start - kBegin) / 32) & 1) * (32 * 72);
                if (stages) {
                    ushort v0[16], v1[16];
                    const float scale0 = from_bf16(s0), bias0 = from_bf16(b0), high0 = scale0 / 16.0f;
                    const float scale1 = from_bf16(s1), bias1 = from_bf16(b1), high1 = scale1 / 16.0f;
                    const bool exceptional = ((s0 & 0x7f80u) == 0x7f80u) || ((b0 & 0x7f80u) == 0x7f80u)
                        || ((s1 & 0x7f80u) == 0x7f80u) || ((b1 & 0x7f80u) == 0x7f80u);
                    if (!exceptional) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; ++j) {
                            const uint q0 = ((j < 4 ? p0.x : p0.y) >> (8 * (j % 4))) & 255;
                            const uint q1 = ((j < 4 ? p1.x : p1.y) >> (8 * (j % 4))) & 255;
                            v0[2 * j] = ushort(qmm_mma_round_fast_bits(scale0 * float(q0 & 15) + bias0) >> 16);
                            v0[2 * j + 1] = ushort(qmm_mma_round_fast_bits(high0 * float(q0 & 240) + bias0) >> 16);
                            v1[2 * j] = ushort(qmm_mma_round_fast_bits(scale1 * float(q1 & 15) + bias1) >> 16);
                            v1[2 * j + 1] = ushort(qmm_mma_round_fast_bits(high1 * float(q1 & 240) + bias1) >> 16);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 8; ++j) {
                            const uint q0 = ((j < 4 ? p0.x : p0.y) >> (8 * (j % 4))) & 255;
                            const uint q1 = ((j < 4 ? p1.x : p1.y) >> (8 * (j % 4))) & 255;
                            v0[2 * j] = ushort(as_type<uint>(round_bf16(scale0 * float(q0 & 15) + bias0)) >> 16);
                            v0[2 * j + 1] = ushort(as_type<uint>(round_bf16(high0 * float(q0 & 240) + bias0)) >> 16);
                            v1[2 * j] = ushort(as_type<uint>(round_bf16(scale1 * float(q1 & 15) + bias1)) >> 16);
                            v1[2 * j + 1] = ushort(as_type<uint>(round_bf16(high1 * float(q1 & 240) + bias1)) >> 16);
                        }
                    }
                    threadgroup uint *w2 = (threadgroup uint *)(wb + 2 * sc);
                    #pragma clang loop unroll(full)
                    for (uint p = 0; p < 16; ++p) w2[QMM_STAGE_ROW(16 * sh + p) * 36] = uint(v0[p]) | (uint(v1[p]) << 16);
                    if (start + 32 < kEnd) {
                        const uint g = (start + 32) / QGROUP;
                        s0 = scales[col0 * (width / QGROUP) + g]; b0 = biases[col0 * (width / QGROUP) + g];
                        s1 = scales[col1 * (width / QGROUP) + g]; b1 = biases[col1 * (width / QGROUP) + g];
                        p0 = *((device const uint2 *)(packed + col0 * (width / 2) + (start + 32 + 16 * sh) / 2));
                        p1 = *((device const uint2 *)(packed + col1 * (width / 2) + (start + 32 + 16 * sh) / 2));
                    }
                }
                // The other stage's last readers passed the previous step's barrier: one barrier per step.
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (owns) {
                    uint2 lo[4], hi[4];
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 4; ++r) {
                        lo[r] = *((device const uint2 *)(xRows[r] + start));
                        hi[r] = *((device const uint2 *)(xRows[r] + start + 16));
                    }
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j) {
                        // A element (row fm, MMA K fn and fn + 1) = physical K 2 fn + j and 16 + 2 fn + j.
                        uint a[4];
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 4; ++r) {
                            const uint l = j < 2 ? lo[r].x : lo[r].y, h = j < 2 ? hi[r].x : hi[r].y;
                            a[r] = (j % 2 == 0) ? ((l & 0xffffu) | (h << 16)) : ((l >> 16) | (h & 0xffff0000u));
                        }
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) {
                            // B element (MMA K fm, columns fn and fn + 1).
                            const uint b = *((threadgroup const uint *)(wb + (8 * j + fm) * 72 + 32 * halfN + 8 * i + fn));
                            #pragma clang loop unroll(full)
                            for (uint r = 0; r < 4; ++r) qmm_mma_float2(acc[r][i], a[r], b);
                        }
                    }
                }
            }
            if (!owns) return;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                const uint row = m + 32 * halfM + 8 * r + fm;
                if (row < rows) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const uint col = n + 32 * halfN + 8 * i + fn;
                        out[outputBase + row * outputs + col] = round_bf16(acc[r][i].x);
                        out[outputBase + row * outputs + col + 1] = round_bf16(acc[r][i].y);
                    }
                }
            }
        }
        #undef QMM_STAGE_ROW
        """#
}
