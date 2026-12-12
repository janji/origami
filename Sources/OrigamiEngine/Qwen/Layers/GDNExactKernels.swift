/// Faster BITWISE replacements for the GDN recurrence (`gdn_reference`) and the preparation convolution
/// (`gdn_conv_normalize`), selected by `gdn_exact_kernels` (on in the release configuration): the
/// recurrence for every `ReferenceKernels.encodeGDNRecurrence` whose q/k bindings are 16-byte aligned
/// (GDNDeviceBlock, GDNBufferRegion, whole-layer decode and prefill; `ReferenceKernels.gdn`
/// keeps `gdn_reference`), the convolution in every FusedGDNPreparation dispatch. Both keep every
/// arithmetic step, rounding, check and lane assignment of the kernels they replace and change only how
/// work is grouped and how operands are loaded. They were compared word for word (outputs, carried state,
/// capture and exception word) in a standalone harness on the development GPU; engine-checks has no
/// model-free parity check of them against the reference kernels.
enum GDNExactKernels {
    static let recurrenceName = "gdn_exact_rows8"
    static let convolutionName = "gdn_conv_exact_vec4"

    /// Recurrence: eight value rows of one value head per SIMD group (the reference carries one). For every
    /// value row the thread <-> Dk mapping (lane*4..+3), the decay multiply, the Kahan order over the four
    /// lanes, the two `simd_sum` trees over the same 32 lane values, the fma/non-fma selection by shape[1],
    /// `round_bf16` by lane 0, the zero write for masked tokens and the unchanged FP32 state are the
    /// reference's; q, k, decay and beta are loaded once per token for the eight rows (float4 q/k loads,
    /// so the caller guarantees 16-byte aligned q/k bindings). Grid: 48 * 128 * 128 / 32 threads.
    static let recurrenceSource = #"""
        kernel void gdn_exact_rows8(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *decay [[buffer(3)]],
            device const float *beta [[buffer(4)]], device const float *initial [[buffer(5)]],
            device const uint *mask [[buffer(6)]], constant uint *shape [[buffer(7)]],
            device float *out [[buffer(8)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            const uint group = tid / 32, row0 = group * 8, hv = row0 / 128, dv0 = row0 % 128;
            const uint tokens = shape[0], kvHead = hv / SHAPE_GDN_VALUES_PER_KEY;
            const bool contract = shape[1] != 0;
            float4 state[8];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; ++r) {
                state[r] = *reinterpret_cast<device const float4 *>(initial + (row0 + r) * 128 + lane * 4);
            }
            for (uint t = 0; t < tokens; ++t) {
                const uint qBase = t * SHAPE_GDN_KEY_HEADS * 128 + kvHead * 128 + lane * 4;
                const float4 kk = *reinterpret_cast<device const float4 *>(k + qBase);
                const float4 qq = *reinterpret_cast<device const float4 *>(q + qBase);
                const float d = decay[t * SHAPE_GDN_VALUE_HEADS + hv], b = beta[t * SHAPE_GDN_VALUE_HEADS + hv];
                const uint m = mask[t];
                const uint valueBase = t * SHAPE_GDN_VALUE_HEADS * 128 + hv * 128 + dv0;
                if (m) {
                    float memory[8];
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) {
                        memory[r] = 0.0f;
                        {
                            #pragma clang fp reassociate(off)
                            #pragma clang fp contract(off)
                            float compensation = 0.0f;
                            #pragma clang loop unroll(full)
                            for (uint j = 0; j < 4; ++j) {
                                state[r][j] = state[r][j] * d;
                                float product = state[r][j] * kk[j];
                                float corrected = product - compensation;
                                float next = memory[r] + corrected;
                                compensation = (next - memory[r]) - corrected;
                                memory[r] = next;
                            }
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) memory[r] = simd_sum(memory[r]);
                    float value[8];
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) {
                        const float delta = (v[valueBase + r] - memory[r]) * b;
                        value[r] = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            state[r][j] = contract ? fma(kk[j], delta, state[r][j]) : state[r][j] + kk[j] * delta;
                            value[r] = contract ? fma(state[r][j], qq[j], value[r]) : value[r] + state[r][j] * qq[j];
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) value[r] = simd_sum(value[r]);
                    if (lane == 0) {
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 8; ++r) out[valueBase + r] = round_bf16(value[r]);
                    }
                } else if (lane == 0) {
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 8; ++r) out[valueBase + r] = 0.0f;
                }
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; ++r) {
                *reinterpret_cast<device float4 *>(out + tokens * SHAPE_GDN_VALUE_HEADS * 128 + (row0 + r) * 128 + lane * 4) = state[r];
            }
        }
        """#

    /// Preparation convolution: the four ascending taps, `sum = sum + product` from 0.0f, every gdn_check /
    /// gdn_check_product call on the same values, the SiLU table lookup, the capture write, the reads4 L2
    /// total, simd_sum, precise rsqrt and both BF16 roundings of `gdn_conv_normalize`; only the loads and
    /// stores are vectorized (ushort4 / float4 for a lane's four contiguous columns, float4 for the four taps
    /// of a column). Same grid: rows * 80 threadgroups of 32 lanes (one 128-column head each); all bindings
    /// are at offset 0 and 16-byte aligned. Compiled into FusedGDNPreparation's library (same helpers).
    static let convolutionSource = #"""
        kernel void gdn_conv_exact_vec4(device const float *mixed [[buffer(0)]], device const ushort *tail [[buffer(1)]],
            device const float *weights [[buffer(2)]], device const ushort *silu [[buffer(3)]], device float *qkv [[buffer(4)]],
            device float *capture [[buffer(5)]], constant uint *shape [[buffer(6)]], constant float *constants [[buffer(7)]],
            device atomic_uint *exceptions [[buffer(8)]],
            uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            const uint rows = shape[0];
            const uint token = group / (SHAPE_GDN_CONV / 128), head = group % (SHAPE_GDN_CONV / 128), column = head * 128 + lane * 4;
            float4 w[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) w[j] = *reinterpret_cast<device const float4 *>(weights + (column + j) * 4);
            float4 window[4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint row = token + i;
                if (row < 3) {
                    const ushort4 t = *reinterpret_cast<device const ushort4 *>(tail + row * SHAPE_GDN_CONV + column);
                    window[i] = float4(gdn_from_bf16(t.x), gdn_from_bf16(t.y), gdn_from_bf16(t.z), gdn_from_bf16(t.w));
                } else if (row - 3 < rows) {
                    window[i] = *reinterpret_cast<device const float4 *>(mixed + (row - 3) * SHAPE_GDN_CONV + column);
                } else {
                    window[i] = float4(0.0f);
                }
            }
            float values[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                float sum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint tap = 0; tap < 4; ++tap) {
                    float value = window[tap][j];
                    float weight = w[j][tap]; gdn_check(value, exceptions); gdn_check(weight, exceptions);
                    gdn_check_product(value, weight, exceptions);
                    float product = value * weight;
                    gdn_check(product, exceptions);
                    sum = sum + product;
                    gdn_check(sum, exceptions);
                }
                values[j] = gdn_from_bf16(silu[gdn_key(sum)]);
                gdn_check(sum, exceptions); gdn_check(values[j], exceptions);
            }
            if (shape[1]) *reinterpret_cast<device float4 *>(capture + token * SHAPE_GDN_CONV + column) = float4(values[0], values[1], values[2], values[3]);
            if (head < 2 * SHAPE_GDN_KEY_HEADS) {
                float total = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) { float squared = values[j] * values[j]; total = squared + total; }
                total = simd_sum(total);
                float inverse = metal::precise::rsqrt(total + constants[0]);
                uint base = (head < SHAPE_GDN_KEY_HEADS ? 0 : shape[0] * SHAPE_GDN_KEY_WIDTH) + token * SHAPE_GDN_KEY_WIDTH + (head % SHAPE_GDN_KEY_HEADS) * 128 + lane * 4;
                float4 result;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    float normalized = gdn_bf16(values[j] * inverse);
                    result[j] = head < SHAPE_GDN_KEY_HEADS ? gdn_bf16(normalized * constants[1]) : normalized;
                }
                *reinterpret_cast<device float4 *>(qkv + base) = result;
            } else {
                uint base = shape[0] * 2 * SHAPE_GDN_KEY_WIDTH + token * SHAPE_GDN_INNER + (head - 2 * SHAPE_GDN_KEY_HEADS) * 128 + lane * 4;
                *reinterpret_cast<device float4 *>(qkv + base) = float4(values[0], values[1], values[2], values[3]);
            }
        }
        """#

    static let stagedRowsName = "gdn_staged_rows8"
    static let stagedScanName = "gdn_staged_scan"

    /// Prompt-path recurrences over staged inputs, 128 threads per threadgroup: blocks of 16 tokens of the key head's
    /// q and k, the threadgroup's value rows of v, decay, beta and mask are fetched into registers while the block
    /// before runs and then staged in threadgroup memory, so the per-token chain reads no device memory (after
    /// Splash's runtime/metal/kernels/prefill/gdn.metal, Apache-2.0). Same bindings, grid of `stagedThreadgroups`,
    /// q/k/v bindings 16-byte aligned.
    /// - `gdn_staged_rows8` (`gdn_staged_inputs`): `gdn_exact_rows8`'s arithmetic unchanged, four SIMD groups of eight
    ///   value rows (32 rows of one head) per threadgroup. Same bits.
    /// - `gdn_staged_scan` (`gdn_staged_scan`, contracted updates only): Splash's scan: 16 value rows per threadgroup, a
    ///   lane owns 16 key columns of one row (eight lanes per row), state *= d and fma partials on four float4,
    ///   (x + y) + (z + w) then three shuffle-xor steps for each dot product, no Kahan sum. Changes bits.
    static let stagedSource = #"""
        template <uint Rows>
        struct GDNStaging {
            float4 key[4] = {}, query[4] = {}, value = 0.0f;
            float d = 0.0f, b = 0.0f;
            uint m = 0;
            void fetch(device const float *q, device const float *k, device const float *v, device const float *decay,
                device const float *beta, device const uint *mask, uint start, uint tokens, uint kvHead, uint hv, uint rowBase,
                uint tid) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 4; ++n) {
                    const uint index = n * 128 + tid, token = start + index / 32;
                    if (token < tokens) {
                        const uint base = token * SHAPE_GDN_KEY_WIDTH + kvHead * 128 + (index % 32) * 4;
                        key[n] = *reinterpret_cast<device const float4 *>(k + base);
                        query[n] = *reinterpret_cast<device const float4 *>(q + base);
                    }
                }
                const uint token = start + tid / (Rows / 4);
                if (tid < Rows * 4 && token < tokens) {
                    value = *reinterpret_cast<device const float4 *>(v + token * SHAPE_GDN_INNER + hv * 128 + rowBase + (tid % (Rows / 4)) * 4);
                }
                if (tid < 16 && start + tid < tokens) {
                    d = decay[(start + tid) * SHAPE_GDN_VALUE_HEADS + hv]; b = beta[(start + tid) * SHAPE_GDN_VALUE_HEADS + hv]; m = mask[start + tid];
                }
            }
            void stage(threadgroup float4 *keys, threadgroup float4 *queries, threadgroup float4 *values,
                threadgroup float *gates, threadgroup uint *masks, uint tid) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 4; ++n) { keys[n * 128 + tid] = key[n]; queries[n * 128 + tid] = query[n]; }
                if (tid < Rows * 4) values[tid] = value;
                if (tid < 16) { gates[tid] = d; gates[16 + tid] = b; masks[tid] = m; }
            }
        };

        kernel void gdn_staged_rows8(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *decay [[buffer(3)]],
            device const float *beta [[buffer(4)]], device const float *initial [[buffer(5)]],
            device const uint *mask [[buffer(6)]], constant uint *shape [[buffer(7)]], device float *out [[buffer(8)]],
            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
            threadgroup float4 keys[512], queries[512], values[128];
            threadgroup float gates[32];
            threadgroup uint masks[16];
            const uint rowBase = (group * 32) % 128, row0 = group * 32 + sg * 8, hv = row0 / 128, dv0 = row0 % 128;
            const uint tokens = shape[0], kvHead = hv / SHAPE_GDN_VALUES_PER_KEY;
            const bool contract = shape[1] != 0;
            float4 state[8];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; ++r) {
                state[r] = *reinterpret_cast<device const float4 *>(initial + (row0 + r) * 128 + lane * 4);
            }
            GDNStaging<32> staging;
            staging.fetch(q, k, v, decay, beta, mask, 0, tokens, kvHead, hv, rowBase, tid);
            staging.stage(keys, queries, values, gates, masks, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup float *staged = reinterpret_cast<const threadgroup float *>(values);
            for (uint start = 0; start < tokens; start += 16) {
                const bool more = start + 16 < tokens;
                if (more) staging.fetch(q, k, v, decay, beta, mask, start + 16, tokens, kvHead, hv, rowBase, tid);
                const uint count = min(16u, tokens - start);
                for (uint i = 0; i < count; ++i) {
                    const uint t = start + i;
                    const float4 kk = keys[i * 32 + lane];
                    const float4 qq = queries[i * 32 + lane];
                    const float d = gates[i], b = gates[16 + i];
                    const uint m = masks[i];
                    const uint valueBase = t * SHAPE_GDN_VALUE_HEADS * 128 + hv * 128 + dv0;
                    if (m) {
                        float memory[8];
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 8; ++r) {
                            memory[r] = 0.0f;
                            {
                                #pragma clang fp reassociate(off)
                                #pragma clang fp contract(off)
                                float compensation = 0.0f;
                                #pragma clang loop unroll(full)
                                for (uint j = 0; j < 4; ++j) {
                                    state[r][j] = state[r][j] * d;
                                    float product = state[r][j] * kk[j];
                                    float corrected = product - compensation;
                                    float next = memory[r] + corrected;
                                    compensation = (next - memory[r]) - corrected;
                                    memory[r] = next;
                                }
                            }
                        }
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 8; ++r) memory[r] = simd_sum(memory[r]);
                        float value[8];
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 8; ++r) {
                            const float delta = (staged[i * 32 + sg * 8 + r] - memory[r]) * b;
                            value[r] = 0.0f;
                            #pragma clang loop unroll(full)
                            for (uint j = 0; j < 4; ++j) {
                                state[r][j] = contract ? fma(kk[j], delta, state[r][j]) : state[r][j] + kk[j] * delta;
                                value[r] = contract ? fma(state[r][j], qq[j], value[r]) : value[r] + state[r][j] * qq[j];
                            }
                        }
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 8; ++r) value[r] = simd_sum(value[r]);
                        if (lane == 0) {
                            #pragma clang loop unroll(full)
                            for (uint r = 0; r < 8; ++r) out[valueBase + r] = round_bf16(value[r]);
                        }
                    } else if (lane == 0) {
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < 8; ++r) out[valueBase + r] = 0.0f;
                    }
                }
                if (more) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    staging.stage(keys, queries, values, gates, masks, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8; ++r) {
                *reinterpret_cast<device float4 *>(out + tokens * SHAPE_GDN_VALUE_HEADS * 128 + (row0 + r) * 128 + lane * 4) = state[r];
            }
        }

        kernel void gdn_staged_scan(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *decay [[buffer(3)]],
            device const float *beta [[buffer(4)]], device const float *initial [[buffer(5)]],
            device const uint *mask [[buffer(6)]], constant uint *shape [[buffer(7)]], device float *out [[buffer(8)]],
            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
            threadgroup float4 keys[512], queries[512], values[64];
            threadgroup float gates[32];
            threadgroup uint masks[16];
            const uint hv = group / 8, rowBase = (group % 8) * 16, row = sg * 4 + lane / 8, column4 = (lane % 8) * 4;
            const uint tokens = shape[0], kvHead = hv / SHAPE_GDN_VALUES_PER_KEY, stateBase = (hv * 128 + rowBase + row) * 128 + column4 * 4;
            float4 state[4];
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4; ++c) {
                state[c] = *reinterpret_cast<device const float4 *>(initial + stateBase + c * 4);
            }
            GDNStaging<16> staging;
            staging.fetch(q, k, v, decay, beta, mask, 0, tokens, kvHead, hv, rowBase, tid);
            staging.stage(keys, queries, values, gates, masks, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup float *staged = reinterpret_cast<const threadgroup float *>(values);
            for (uint start = 0; start < tokens; start += 16) {
                const bool more = start + 16 < tokens;
                if (more) staging.fetch(q, k, v, decay, beta, mask, start + 16, tokens, kvHead, hv, rowBase, tid);
                const uint count = min(16u, tokens - start);
                for (uint i = 0; i < count; ++i) {
                    const uint index = (start + i) * SHAPE_GDN_INNER + hv * 128 + rowBase + row;
                    if (masks[i] == 0) {
                        if (lane % 8 == 0) out[index] = 0.0f;
                        continue;
                    }
                    const float d = gates[i], b = gates[16 + i];
                    const threadgroup float4 *key = keys + i * 32 + column4;
                    const threadgroup float4 *query = queries + i * 32 + column4;
                    float4 partial = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint c = 0; c < 4; ++c) {
                        state[c] *= d;
                        partial = fma(state[c], key[c], partial);
                    }
                    float memory = (partial.x + partial.y) + (partial.z + partial.w);
                    #pragma clang loop unroll(full)
                    for (ushort s = 1; s < 8; s <<= 1) memory += simd_shuffle_xor(memory, s);
                    const float delta = (staged[i * 16 + row] - memory) * b;
                    partial = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint c = 0; c < 4; ++c) {
                        state[c] = fma(key[c], delta, state[c]);
                        partial = fma(state[c], query[c], partial);
                    }
                    float result = (partial.x + partial.y) + (partial.z + partial.w);
                    #pragma clang loop unroll(full)
                    for (ushort s = 1; s < 8; s <<= 1) result += simd_shuffle_xor(result, s);
                    if (lane % 8 == 0) out[index] = round_bf16(result);
                }
                if (more) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    staging.stage(keys, queries, values, gates, masks, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4; ++c) *reinterpret_cast<device float4 *>(out + tokens * SHAPE_GDN_INNER + stateBase + c * 4) = state[c];
        }
        """#
}
