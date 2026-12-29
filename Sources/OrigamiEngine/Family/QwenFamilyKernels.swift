import Foundation

/// The kernels Qwen3.8-Flash-Next and Qwen4-35B-A3B need beyond `FamilyKernels`' own, in the family engine's f32 with safe math.
extension FamilyKernels {
    /// Kernel text from a file in place of `qwenSource`, to try kernels without a build (the bench sets it).
    nonisolated(unsafe) package static var qwenOverride: String?
    static let qwenSource = #"""

        inline ushort qw_bf16(float x) { uint b = as_type<uint>(x); return (ushort)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
        inline float4 qw_float4(ushort4 v) { return as_type<float4>(uint4(v) << 16); }
        inline float qw_silu(float v) { return v / (1.0f + exp(-v)); }
        inline float qw_sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }

        struct QNormArgs { int n; int groups; float eps; };
        // RMSNorm of group g % groups (n values) of a row of groups * n, times that group's own weights; one threadgroup each.
        kernel void qw_group_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *y [[buffer(2)]],
                                  constant QNormArgs &a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            ulong base = (ulong)g * a.n;
            device const float *wr = w + (ulong)(g % (uint)a.groups) * a.n;
            float s = 0.0f;
            for (int i = tid; i < a.n; i += threads) s += x[base + i] * x[base + i];
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.n) + a.eps);
            for (int i = tid; i < a.n; i += threads) y[base + i] = x[base + i] * scale * wr[i];
        }
        struct QCountArgs { int n; };
        // The hyper-connection's low-rank activation: SiLU(x / 4) in place.
        kernel void qw_hc_act(device float *x [[buffer(0)]], constant QCountArgs &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) x[i] = qw_silu(x[i] * 0.25f);
        }
        struct QMixArgs { int n; int rows; int gates; };
        // mixed[c] = sum over the four streams of sigmoid(up[s][c]) norm[s][c] / 4; with `gates`, 2 sigmoid(inject / 4) in place.
        kernel void qw_hc_mix(device const float *up [[buffer(0)]], device const float *norm [[buffer(1)]], device float *inj [[buffer(2)]],
                              device float *out [[buffer(3)]], constant QMixArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            ulong base = (ulong)p.y * 4 * a.n + p.x;
            float acc = 0.0f;
            for (int s = 0; s < 4; ++s) acc += qw_sigmoid(up[base + (ulong)s * a.n]) * norm[base + (ulong)s * a.n];
            out[(ulong)p.y * a.n + p.x] = acc * 0.25f;
            if (a.gates && p.x < 4) { device float *g = inj + (ulong)p.y * 4 + p.x; g[0] = 2.0f * qw_sigmoid(g[0] * 0.25f); }
        }
        // x[t][s] += g[t][s] (y[t] + sigmoid(sg[t]) shared[t]); without `gates` (a mixer's output) y alone.
        kernel void qw_inject(device float *x [[buffer(0)]], device const float *g [[buffer(1)]], device const float *y [[buffer(2)]],
                              device const float *shared [[buffer(3)]], device const float *sg [[buffer(4)]],
                              constant QMixArgs &a [[buffer(5)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            ulong at = (ulong)p.y * a.n + p.x;
            float v = y[at];
            if (a.gates) v += qw_sigmoid(sg[p.y]) * shared[at];
            for (int s = 0; s < 4; ++s) x[((ulong)p.y * 4 + s) * a.n + p.x] += g[(ulong)p.y * 4 + s] * v;
        }

        struct QL2Args { int stride; int heads; int dim; float eps; };
        // L2 normalisation of the first `heads` vectors of each row of `stride` values.
        kernel void qw_l2_norm(device float *x [[buffer(0)]], constant QL2Args &a [[buffer(1)]], uint2 g [[threadgroup_position_in_grid]],
                               uint2 tp [[thread_position_in_threadgroup]], uint2 threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            device float *xr = x + (ulong)g.y * a.stride + g.x * a.dim;
            float s = 0.0f;
            for (int i = tp.x; i < a.dim; i += threads.x) s += xr[i] * xr[i];
            float scale = rsqrt(group_sum(s, scratch, tp.x, threads.x) + a.eps);
            for (int i = tp.x; i < a.dim; i += threads.x) xr[i] *= scale;
        }
        struct QGDNArgs { int heads; int tokens; int div; int mod; int stride; int kAt; int vAt; float scale; };
        // Qwen's gated delta net: kda_scan's layout (one threadgroup of 256 threads per head and 32 value channels) with one
        // decay a head and value head h reading key head (h / div) % mod, q | k | v side by side in each row of `c`.
        kernel void qw_gdn_scan(device const float *c [[buffer(0)]], device const float *g [[buffer(1)]], device const float *beta [[buffer(2)]],
                                device float *state [[buffer(3)]], device float *out [[buffer(4)]], constant QGDNArgs &a [[buffer(5)]],
                                uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
            const int D = 128;
            threadgroup float kq[2 * D];
            uint head = group / 4, j = (group % 4) * 32 + tid / 8, part = tid % 8, kh = (head / a.div) % a.mod;
            device float *S = state + (ulong)head * D * D;
            float s[16];
            for (int r = 0; r < 16; ++r) s[r] = S[j * D + part * 16 + r];
            for (int t = 0; t < a.tokens; ++t) {
                device const float *row = c + (ulong)t * a.stride;
                if (tid < D) { kq[tid] = row[a.kAt + kh * D + tid]; kq[D + tid] = row[kh * D + tid]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float f = exp(g[(ulong)t * a.heads + head]), b = beta[(ulong)t * a.heads + head];
                float mem = 0.0f;
                for (int r = 0; r < 16; ++r) { int i = part * 16 + r; s[r] *= f; mem += s[r] * kq[i]; }
                mem += simd_shuffle_xor(mem, 1); mem += simd_shuffle_xor(mem, 2); mem += simd_shuffle_xor(mem, 4);
                float delta = (row[a.vAt + head * D + j] - mem) * b;
                float o = 0.0f;
                for (int r = 0; r < 16; ++r) { int i = part * 16 + r; s[r] += kq[i] * delta; o += s[r] * kq[D + i]; }
                o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2); o += simd_shuffle_xor(o, 4);
                if (part == 0) out[((ulong)t * a.heads + head) * D + j] = o * a.scale;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int r = 0; r < 16; ++r) S[j * D + part * 16 + r] = s[r];
        }

        struct QRopeArgs { int dim; int stride; int headStride; int heads; int rope; int bf16; float eps; };
        // The axis of rotary pair k (`RoPEPositionMap.component`): 0 time, 1 height, 2 width, all three equal for text.
        inline int qw_axis(int k) { return k % 3 == 1 ? 1 : (k % 3 == 2 && k < 30 ? 2 : 0); }
        // RMSNorm of each head, then RoPE of its first `rope` values as halves (x[i], x[i + rope / 2]) at the position `at` gives
        // the row; into [row][head][dim], float or bf16. One threadgroup a (head, row).
        kernel void qw_norm_rope(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *freq [[buffer(2)]],
                                 device const packed_int3 *at [[buffer(3)]], device uchar *out [[buffer(4)]], constant QRopeArgs &a [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
                                 uint2 tp [[thread_position_in_threadgroup]], uint2 threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32], v[256];
            device const float *xr = x + (ulong)g.y * a.stride + g.x * a.headStride;
            float s = 0.0f;
            for (int i = tp.x; i < a.dim; i += threads.x) s += xr[i] * xr[i];
            float scale = rsqrt(group_sum(s, scratch, tp.x, threads.x) / float(a.dim) + a.eps);
            for (int i = tp.x; i < a.dim; i += threads.x) v[i] = xr[i] * scale * w[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong base = ((ulong)g.y * a.heads + g.x) * a.dim;
            int h = a.rope / 2;
            packed_int3 pos = at[g.y];
            for (int i = tp.x; i < a.dim; i += threads.x) {
                float y = v[i];
                if (i < a.rope) {
                    float angle = float(pos[qw_axis(i % h)]) * freq[i % h], c = cos(angle), z = sin(angle);
                    y = i < h ? v[i] * c - v[i + h] * z : v[i] * c + v[i - h] * z;
                }
                if (a.bf16) ((device ushort *)out)[base + i] = qw_bf16(y); else ((device float *)out)[base + i] = y;
            }
        }
        struct QPoolArgs { int dim; int firstBlock; int rope; float eps; };
        // The indexer's key of each block completed by these rows: the mean of its four raw rows, RMSNorm, RoPE at the block's first token.
        kernel void qw_pool(device const float *raw [[buffer(0)]], device const float *w [[buffer(1)]], device const float *freq [[buffer(2)]],
                            device const packed_int3 *at [[buffer(3)]], device float *pooled [[buffer(4)]], constant QPoolArgs &a [[buffer(5)]], uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32], v[256];
            device const float *r = raw + (ulong)g * 4 * a.dim;
            float s = 0.0f;
            for (int i = tid; i < a.dim; i += threads) {
                float m = (r[i] + r[a.dim + i] + r[2 * a.dim + i] + r[3 * a.dim + i]) * 0.25f;
                v[i] = m; s += m * m;
            }
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.dim) + a.eps);
            for (int i = tid; i < a.dim; i += threads) v[i] = v[i] * scale * w[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int h = a.rope / 2; packed_int3 pos = at[4 * g];
            device float *o = pooled + (ulong)(a.firstBlock + (int)g) * a.dim;
            for (int i = tid; i < a.dim; i += threads) {
                float y = v[i];
                if (i < a.rope) {
                    float angle = float(pos[qw_axis(i % h)]) * freq[i % h], c = cos(angle), z = sin(angle);
                    y = i < h ? v[i] * c - v[i + h] * z : v[i] * c + v[i - h] * z;
                }
                o[i] = y;
            }
        }
        kernel void qw_to_bf16(device const float *x [[buffer(0)]], device ushort *y [[buffer(1)]], constant QCountArgs &a [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) y[i] = qw_bf16(x[i]);
        }
        struct QAttendArgs { int heads; int perKV; int dim; int selected; float scale; };
        // attend_scores_heads8 / attend_values_heads8 for grouped-query attention: the G heads of a thread (threadgroup)
        // share key/value head h0 / perK of a cached bf16 row [KV head][dim].
        template <int G> kernel void qw_attend_scores(device const float *q [[buffer(0)]], device const ushort *kv [[buffer(1)]], device const int *sel [[buffer(2)]],
                                     device float *scores [[buffer(3)]], constant QAttendArgs &a [[buffer(4)]], uint3 p [[thread_position_in_grid]]) {
            int h0 = (int)p.z * G;
            if ((int)p.x >= a.selected || h0 >= a.heads) return;
            ulong t = p.y;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { for (int g = 0; g < G; ++g) scores[(t * a.heads + h0 + g) * a.selected + p.x] = -INFINITY; return; }
            float acc[G];
            for (int g = 0; g < G; ++g) acc[g] = 0.0f;
            device const ushort4 *kk = (device const ushort4 *)(kv + ((ulong)row * (a.heads / a.perKV) + h0 / a.perKV) * a.dim);
            device const float4 *qq = (device const float4 *)(q + (t * a.heads + h0) * a.dim);
            int n4 = a.dim / 4;
            for (int i = 0; i < n4; ++i) {
                float4 k4 = qw_float4(kk[i]);
                for (int g = 0; g < G; ++g) acc[g] += dot(qq[g * n4 + i], k4);
            }
            for (int g = 0; g < G; ++g) scores[(t * a.heads + h0 + g) * a.selected + p.x] = acc[g] * a.scale;
        }
        template <int G> kernel void qw_attend_values(device const float *p [[buffer(0)]], device const ushort *kv [[buffer(1)]], device const int *sel [[buffer(2)]],
                                     device float *out [[buffer(3)]], constant QAttendArgs &a [[buffer(4)]], uint3 i [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_threadgroup]], uint3 size [[threads_per_threadgroup]]) {
            threadgroup int rows[64];
            threadgroup float probs[G][64];
            int h0 = (int)i.z * G;
            if (h0 >= a.heads) return;
            bool live = (int)i.x * 4 < a.dim;
            ulong t = i.y;
            device const int *sr = sel + t * a.selected;
            device const float *pt = p + (t * a.heads + h0) * a.selected;
            device const ushort *base = kv + (ulong)(h0 / a.perKV) * a.dim;
            ulong stride = (ulong)(a.heads / a.perKV) * a.dim;
            float4 acc[G];
            for (int g = 0; g < G; ++g) acc[g] = 0.0f;
            for (int j0 = 0; j0 < a.selected; j0 += 64) {
                int n = min(64, a.selected - j0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int l = (int)lane; l < n; l += (int)size.x) {
                    rows[l] = sr[j0 + l];
                    for (int g = 0; g < G; ++g) probs[g][l] = pt[(ulong)g * a.selected + j0 + l];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!live) continue;
                for (int j = 0; j < n; ++j) {
                    int row = rows[j];
                    if (row < 0) continue;
                    float4 v = qw_float4(((device const ushort4 *)(base + (ulong)row * stride))[i.x]);
                    for (int g = 0; g < G; ++g) acc[g] += probs[g][j] * v;
                }
            }
            if (!live) return;
            for (int g = 0; g < G; ++g) ((device float4 *)(out + (t * a.heads + h0 + g) * a.dim))[i.x] = acc[g];
        }
        typedef decltype(qw_attend_scores<6>) qw_attend_scores_t;
        template [[host_name("qw_attend_scores")]] kernel qw_attend_scores_t qw_attend_scores<6>;
        template [[host_name("qw_attend_scores_heads8")]] kernel qw_attend_scores_t qw_attend_scores<8>;
        template [[host_name("qw_attend_scores_heads12")]] kernel qw_attend_scores_t qw_attend_scores<12>;
        typedef decltype(qw_attend_values<6>) qw_attend_values_t;
        template [[host_name("qw_attend_values")]] kernel qw_attend_values_t qw_attend_values<6>;
        template [[host_name("qw_attend_values_heads8")]] kernel qw_attend_values_t qw_attend_values<8>;
        struct QGateArgs { int heads; int dim; int rows; };
        // o[t][h][c] *= sigmoid(qg[t][h][dim + c]): the gate half of each head of the query projection.
        kernel void qw_attn_gate(device float *o [[buffer(0)]], device const float *qg [[buffer(1)]], constant QGateArgs &a [[buffer(2)]],
                                 uint2 p [[thread_position_in_grid]]) {
            int n = a.heads * a.dim;
            if ((int)p.x >= n || (int)p.y >= a.rows) return;
            int h = (int)p.x / a.dim, c = (int)p.x % a.dim;
            o[(ulong)p.y * n + p.x] *= qw_sigmoid(qg[(ulong)p.y * 2 * n + h * 2 * a.dim + a.dim + c]);
        }

        // PLE: one (row, stream): gate = sigmoid(sign(d) sqrt(max(|d|, 1e-6))), d = key . query / sqrt(n); out = gate value.
        kernel void qw_ple_gate(device const float *key [[buffer(0)]], device const float *query [[buffer(1)]], device const float *value [[buffer(2)]],
                                device float *out [[buffer(3)]], constant QCountArgs &a [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            ulong base = (ulong)g * a.n, vb = (ulong)(g / 4) * a.n;
            float s = 0.0f;
            for (int i = tid; i < a.n; i += threads) s += key[base + i] * query[base + i];
            float d = group_sum(s, scratch, tid, threads) / sqrt(float(a.n));
            float gate = qw_sigmoid(sqrt(max(abs(d), 1e-6f)) * (d < 0 ? -1.0f : d > 0 ? 1.0f : 0.0f));
            for (int i = tid; i < a.n; i += threads) out[base + i] = gate * value[vb + i];
        }
        // x += gated + SiLU(causal depthwise conv of width 4, stride 3, over the normed rows after the nine of `full`'s start).
        kernel void qw_ple_conv(device const float *full [[buffer(0)]], device const float *w [[buffer(1)]], device const float *gated [[buffer(2)]],
                                device float *x [[buffer(3)]], constant QCountArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n) return;
            float s = 0.0f;
            for (int tap = 0; tap < 4; ++tap) s += full[(ulong)(p.y + tap * 3) * a.n + p.x] * w[p.x * 4 + tap];
            x[(ulong)p.y * a.n + p.x] += gated[(ulong)p.y * a.n + p.x] + qw_silu(s);
        }

        // One decode row (`QwenFamilyModel.fused`): the dispatches above joined where the next one needs only this one's result.
        struct QInjectNormArgs { int n; int shared; int twice; float eps; };
        // qw_inject of stream g into x, then qw_group_norm of the new values with weights w, and with `twice` also with w2.
        kernel void qw_inject_norm(device float *x [[buffer(0)]], device const float *gate [[buffer(1)]], device const float *y [[buffer(2)]],
                                   device const float *shared [[buffer(3)]], device const float *sg [[buffer(4)]], device const float *w [[buffer(5)]],
                                   device float *out [[buffer(6)]], device const float *w2 [[buffer(7)]], device float *out2 [[buffer(8)]],
                                   constant QInjectNormArgs &a [[buffer(9)]], uint g [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            int base = (int)g * a.n;
            float gs = gate[g], sh = a.shared ? qw_sigmoid(sg[0]) : 0.0f, s = 0.0f;
            for (int i = tid; i < a.n; i += threads) {
                float v = y[i];
                if (a.shared) v += sh * shared[i];
                v = x[base + i] + gs * v;
                x[base + i] = v;
                s += v * v;
            }
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.n) + a.eps);
            for (int i = tid; i < a.n; i += threads) {
                float v = x[base + i] * scale;
                out[base + i] = v * w[base + i];
                if (a.twice) out2[base + i] = v * w2[base + i];
            }
        }
        struct QConvArgs { int channels; int unit; float eps; };
        // kda_conv of one token, and qw_l2_norm of its first `unit` heads of 128: one threadgroup a head.
        kernel void qw_gdn_conv(device const float *x [[buffer(0)]], device float *state [[buffer(1)]], device const float *w [[buffer(2)]],
                                device float *out [[buffer(3)]], constant QConvArgs &a [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
            int c = (int)(g * 128 + tid);
            float s0 = state[c], s1 = state[a.channels + c], s2 = state[2 * a.channels + c], v = x[c];
            float4 t = ((device const float4 *)w)[c];
            float y = qw_silu(t.x * s0 + t.y * s1 + t.z * s2 + t.w * v);
            state[c] = s1; state[a.channels + c] = s2; state[2 * a.channels + c] = v;
            if ((int)g < a.unit) {
                threadgroup float scratch[32];
                y *= rsqrt(group_sum(y * y, scratch, tid, 128) + a.eps);
            }
            out[c] = y;
        }
        struct QStepArgs { int div; int mod; int kAt; int vAt; float scale; float eps; };
        // One token of qw_gdn_scan with its decay (nc_gdp_decay), beta and gated, normed output (kda_out): one threadgroup of 1,024
        // threads a head, a simdgroup four value channels, a lane four key channels.
        kernel void qw_gdn_step(device const float *c [[buffer(0)]], device const float *alpha [[buffer(1)]], device const float *beta [[buffer(2)]],
                                device const float *dt [[buffer(3)]], device const float *A [[buffer(4)]], device const float *z [[buffer(5)]],
                                device const float *norm [[buffer(6)]], device float *state [[buffer(7)]], device float *out [[buffer(8)]],
                                constant QStepArgs &a [[buffer(9)]], uint head [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
            const int D = 128;
            threadgroup float4 ov[32];
            threadgroup float squares[32];
            uint lane = tid % 32, sg = tid / 32, kh = (head / a.div) % a.mod;
            float4 k = ((device const float4 *)(c + a.kAt + kh * D))[lane], q = ((device const float4 *)(c + kh * D))[lane];
            float r = alpha[head] + dt[head];
            float f = exp((r > 20.0f ? r : log(1.0f + exp(r))) * A[head]), b = qw_sigmoid(beta[head]);
            device float4 *S = (device float4 *)(state + ((ulong)head * D + sg * 4) * D) + lane;
            float4 s0 = S[0] * f, s1 = S[32] * f, s2 = S[64] * f, s3 = S[96] * f;
            float4 mem = simd_sum(float4(dot(s0, k), dot(s1, k), dot(s2, k), dot(s3, k)));
            float4 delta = (((device const float4 *)(c + a.vAt + head * D))[sg] - mem) * b;
            s0 += k * delta.x; s1 += k * delta.y; s2 += k * delta.z; s3 += k * delta.w;
            S[0] = s0; S[32] = s1; S[64] = s2; S[96] = s3;
            float4 o = simd_sum(float4(dot(s0, q), dot(s1, q), dot(s2, q), dot(s3, q))) * a.scale;
            if (lane == 0) { ov[sg] = o; squares[sg] = dot(o, o); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0) return;
            float total = 0.0f;
            for (int i = 0; i < 32; ++i) total += squares[i];
            float scale = rsqrt(total / float(D) + a.eps);
            float4 g = ((device const float4 *)(z + head * D))[lane];
            ((device float4 *)(out + head * D))[lane] = ov[lane] * scale * ((device const float4 *)norm)[lane] / (1.0f + exp(-g));
        }
        // One row's whole attention, one threadgroup of 1,024 threads a head (MLX's sdpa_vector layout): simdgroup s takes selected
        // rows s, s + 32, ..., a lane eight channels, an online softmax, then the simdgroups' parts joined.
        kernel void qw_attend_step(device const float *q [[buffer(0)]], device const ushort *keys [[buffer(1)]], device const ushort *vals [[buffer(2)]],
                                   device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant QAttendArgs &a [[buffer(5)]],
                                   uint head [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
            threadgroup float tops[32], sums[32], parts[1024];
            device const float4 *qh = (device const float4 *)(q + head * a.dim) + lane * 2;
            float4 q0 = qh[0] * a.scale, q1 = qh[1] * a.scale, o0 = 0.0f, o1 = 0.0f;
            ulong stride = (ulong)(a.heads / a.perKV) * a.dim, at = (head / a.perKV) * a.dim + lane * 8;
            float top = -INFINITY, sum = 0.0f;
            for (int j = (int)sg; j < a.selected; j += 32) {
                int row = sel[j];
                if (row < 0) continue;
                device const ushort4 *k = (device const ushort4 *)(keys + (ulong)row * stride + at), *v = (device const ushort4 *)(vals + (ulong)row * stride + at);
                float score = simd_sum(dot(q0, qw_float4(k[0])) + dot(q1, qw_float4(k[1])));
                float next = max(top, score), f = exp(top - next), p = exp(score - next);
                top = next; sum = sum * f + p;
                o0 = o0 * f + p * qw_float4(v[0]); o1 = o1 * f + p * qw_float4(v[1]);
            }
            if (lane == 0) { tops[sg] = top; sums[sg] = sum; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float best = simd_max(tops[lane]), total = simd_sum(sums[lane] > 0.0f ? sums[lane] * exp(tops[lane] - best) : 0.0f);
            float w = sum > 0.0f && total > 0.0f ? exp(top - best) / total : 0.0f;
            for (int e = 0; e < 8; ++e) {
                parts[lane * 32 + sg] = (e < 4 ? o0[e] : o1[e - 4]) * w;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float r = simd_sum(parts[sg * 32 + lane]);
                if (lane == 0) out[head * a.dim + sg * 8 + e] = r;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """#
}
