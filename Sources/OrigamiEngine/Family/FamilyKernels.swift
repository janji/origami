import Foundation
import Metal

/// The element-wise and mixing kernels the family engines (GLM-5.3-Flash, DeepSeek-V4.1-Flash) share, in f32:
/// norms, hyper-connection mixing (mHC with Sinkhorn), SwiGLU with a clamp, the KDA recurrence (a gated delta rule
/// with one decay per key channel), the latent (MLA) attention over a selection of cached tokens, and the DSA
/// indexer's pooled keys, scores and top-k. Matrices are `GGMLMatrixKernels`. Written from llama.cpp's
/// glm5-next/deepseek41 graphs (MIT), whose numerics they follow; every kernel takes a row count so decode
/// (one row) and prefill (many) are the same code. Exactness: f32 with safe math, deterministic for a given Mac and
/// macOS, not bit-identical to llama.cpp (the checks compare them with CPU references to about 2e-4).
package final class FamilyKernels {
    let device: MTLDevice
    private let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]
    /// The prefill benchmark's profile (`FamilyGPUProfile`): given each dispatch's encoder and kernel name, the encoder
    /// to encode it into.
    var willDispatch: ((MTLComputeCommandEncoder, String) throws -> MTLComputeCommandEncoder)?

    package init(device: MTLDevice) throws {
        self.device = device
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        library = try device.makeLibrary(source: Self.source + (Self.qwenOverride ?? Self.qwenSource), options: options)
    }

    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if let cached = pipelines[name] { return cached }
        guard let function = library.makeFunction(name: name) else { throw EngineError("Missing family kernel \(name)") }
        let state = try device.makeComputePipelineState(function: function)
        pipelines[name] = state
        return state
    }

    /// A buffer and a byte offset in it.
    package struct Ref {
        package let buffer: MTLBuffer
        package let offset: Int
        package init(_ buffer: MTLBuffer, _ offset: Int = 0) {
            self.buffer = buffer
            self.offset = offset
        }
    }

    /// Encodes `name` over `grid` threadgroups of `group` threads; `buffers` bind in order, then `constants` as
    /// one packed struct of 32-bit values (ints as bit patterns of UInt32, floats as Float).
    package func dispatch(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ buffers: [Ref], ints: [Int32] = [], floats: [Float] = [],
        grid: MTLSize, group: MTLSize
    ) throws {
        let encoder = try willDispatch?(encoder, name) ?? encoder
        let state = try pipeline(name)
        guard group.width * group.height * group.depth <= state.maxTotalThreadsPerThreadgroup else {
            throw EngineError(
                "Family kernel \(name) takes at most \(state.maxTotalThreadsPerThreadgroup) threads a group, not \(group.width * group.height * group.depth)"
            )
        }
        encoder.setComputePipelineState(state)
        for (i, ref) in buffers.enumerated() { encoder.setBuffer(ref.buffer, offset: ref.offset, index: i) }
        var words = ints.map { UInt32(bitPattern: $0) } + floats.map(\.bitPattern)
        if words.isEmpty { words = [0] }
        encoder.setBytes(&words, length: words.count * 4, index: buffers.count)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
    }

    static let source = #"""
        #include <metal_stdlib>
        using namespace metal;

        // Sum over a threadgroup of up to 1024 threads (32 SIMD groups); every thread gets the total.
        inline float group_sum(float v, threadgroup float *scratch, uint tid, uint threads) {
            v = simd_sum(v);
            uint lane = tid % 32, warp = tid / 32, warps = (threads + 31) / 32;
            if (lane == 0) scratch[warp] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            for (uint w = 0; w < warps; ++w) total += scratch[w];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return total;
        }
        inline float group_max(float v, threadgroup float *scratch, uint tid, uint threads) {
            v = simd_max(v);
            uint lane = tid % 32, warp = tid / 32, warps = (threads + 31) / 32;
            if (lane == 0) scratch[warp] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float m = -INFINITY;
            for (uint w = 0; w < warps; ++w) m = max(m, scratch[w]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return m;
        }

        struct NormArgs { int n; int hasWeight; float eps; };
        // RMSNorm of each row (one threadgroup per row): x * rsqrt(mean(x^2) + eps) [* w]. In place is allowed.
        kernel void rms_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *y [[buffer(2)]],
                             constant NormArgs &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            device const float *xr = x + (ulong)row * a.n; device float *yr = y + (ulong)row * a.n;
            float s = 0.0f;
            for (int i = tid; i < a.n; i += threads) s += xr[i] * xr[i];
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.n) + a.eps);
            for (int i = tid; i < a.n; i += threads) yr[i] = xr[i] * scale * (a.hasWeight ? w[i] : 1.0f);
        }

        struct LayerNormArgs { int n; float eps; };
        // LayerNorm with weight and bias (the DSA indexer's key norm).
        kernel void layer_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *b [[buffer(2)]],
                               device float *y [[buffer(3)]], constant LayerNormArgs &a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            device const float *xr = x + (ulong)row * a.n; device float *yr = y + (ulong)row * a.n;
            float s = 0.0f;
            for (int i = tid; i < a.n; i += threads) s += xr[i];
            float mean = group_sum(s, scratch, tid, threads) / float(a.n);
            float v = 0.0f;
            for (int i = tid; i < a.n; i += threads) { float d = xr[i] - mean; v += d * d; }
            float scale = rsqrt(group_sum(v, scratch, tid, threads) / float(a.n) + a.eps);
            for (int i = tid; i < a.n; i += threads) yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
        }

        struct HCArgs { int rows; int iterations; float eps; };
        // mHC (four streams): from the 24 mixes of a row, pre = sigmoid(m*s0+b) + eps, post = 2 sigmoid(m*s1+b), and the
        // 4x4 combination (element dst + 4 src) through a row softmax over dst, then alternating column and row
        // normalisations (Sinkhorn), as llama.cpp's build_hc_sinkhorn. Sixteen threads a row, one per element of the 4x4
        // (and of pre and post): each does the one-thread-a-row arithmetic for its element in the same order, reading the
        // others of its row or column by SIMD shuffle (one thread a row ran the whole chain alone: 43 us a decode row).
        // Grid: rows * 16 threads in groups of a multiple of 32.
        kernel void hc_prepare(device const float *mixes [[buffer(0)]], device const float *scale [[buffer(1)]], device const float *base [[buffer(2)]],
                               device float *pre [[buffer(3)]], device float *post [[buffer(4)]], device float *comb [[buffer(5)]],
                               constant HCArgs &a [[buffer(6)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
            uint row = gid / 16, i = gid % 16;
            if ((int)row >= a.rows) return;   // a row's sixteen threads share a SIMD group and return together
            device const float *m = mixes + row * 24;
            if (i < 4) pre[row * 4 + i] = 1.0f / (1.0f + exp(-(m[i] * scale[0] + base[i]))) + a.eps;
            else if (i < 8) post[row * 4 + i - 4] = 2.0f / (1.0f + exp(-(m[i] * scale[1] + base[i])));
            // Element i is c[d + 4 src]; its row's elements sit at lanes first + 4 src + k, its column's at first + d + 4 k.
            ushort first = lane - i, src = i / 4, d = i % 4;
            float c = m[8 + i] * scale[2] + base[8 + i];
            // softmax over dst (the contiguous index) for each src
            float mx = -INFINITY;
            for (ushort k = 0; k < 4; ++k) mx = max(mx, simd_shuffle(c, first + 4 * src + k));
            c = exp(c - mx);
            float s = 0.0f;
            for (ushort k = 0; k < 4; ++k) s += simd_shuffle(c, first + 4 * src + k);
            c = c / s + a.eps;
            for (int it = 0; it < a.iterations; ++it) {
                if (it > 0) {   // rows: sum over dst for each src
                    s = 0.0f;
                    for (ushort k = 0; k < 4; ++k) s += simd_shuffle(c, first + 4 * src + k);
                    c /= (s + a.eps);
                }
                s = 0.0f;   // columns: sum over src for each dst
                for (ushort k = 0; k < 4; ++k) s += simd_shuffle(c, first + d + 4 * k);
                c /= (s + a.eps);
            }
            comb[row * 16 + i] = c;
        }

        struct HCMixArgs { int n; int rows; };
        // out[r][i] = sum_h pre[r][h] x[r][h][i]   (x rows hold four streams of n).
        kernel void hc_collapse(device const float *x [[buffer(0)]], device const float *pre [[buffer(1)]], device float *out [[buffer(2)]],
                                constant HCMixArgs &a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            device const float *xr = x + (ulong)p.y * 4 * a.n; device const float *w = pre + p.y * 4;
            out[(ulong)p.y * a.n + p.x] = xr[p.x] * w[0] + xr[a.n + p.x] * w[1] + xr[2 * a.n + p.x] * w[2] + xr[3 * a.n + p.x] * w[3];
        }
        // next[r][d][i] = y[r][i] post[r][d] + sum_s comb[r][d + 4 s] residual[r][s][i]. `next` may not alias `residual`.
        kernel void hc_expand(device const float *y [[buffer(0)]], device const float *residual [[buffer(1)]], device const float *post [[buffer(2)]],
                              device const float *comb [[buffer(3)]], device float *next [[buffer(4)]], constant HCMixArgs &a [[buffer(5)]],
                              uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            ulong r = p.y; device const float *res = residual + r * 4 * a.n; device const float *c = comb + r * 16;
            float v = y[r * a.n + p.x];
            float s0 = res[p.x], s1 = res[a.n + p.x], s2 = res[2 * a.n + p.x], s3 = res[3 * a.n + p.x];
            for (int d = 0; d < 4; ++d) {
                next[r * 4 * a.n + d * a.n + p.x] = v * post[r * 4 + d] + c[d] * s0 + c[d + 4] * s1 + c[d + 8] * s2 + c[d + 12] * s3;
            }
        }
        // The mean of the four streams (the head reads it).
        kernel void hc_mean(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant HCMixArgs &a [[buffer(2)]],
                            uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            device const float *xr = x + (ulong)p.y * 4 * a.n;
            out[(ulong)p.y * a.n + p.x] = (xr[p.x] + xr[a.n + p.x] + xr[2 * a.n + p.x] + xr[3 * a.n + p.x]) * 0.25f;
        }
        // Copies one row of n into all four streams (the first layer's input).
        kernel void hc_broadcast(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant HCMixArgs &a [[buffer(2)]],
                                 uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            float v = x[(ulong)p.y * a.n + p.x];
            for (int h = 0; h < 4; ++h) out[(ulong)p.y * 4 * a.n + h * a.n + p.x] = v;
        }

        struct SwigluArgs { int n; int rows; int gateStride; int upStride; int outStride; float limit; };
        // silu(min(gate, limit)) * clamp(up, -limit, limit); limit 0 means no clamp.
        kernel void swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]], device float *out [[buffer(2)]],
                           constant SwigluArgs &a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            float g = gate[(ulong)p.y * a.gateStride + p.x], u = up[(ulong)p.y * a.upStride + p.x];
            if (a.limit > 1e-6f) { g = min(g, a.limit); u = clamp(u, -a.limit, a.limit); }
            out[(ulong)p.y * a.outStride + p.x] = g / (1.0f + exp(-g)) * u;
        }

        struct CopyArgs { int n; int rows; };
        // y[r] = x[r] for `rows` rows of n (exact copies).
        kernel void copy_rows(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant CopyArgs &a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x < a.n && (int)p.y < a.rows) y[(ulong)p.y * a.n + p.x] = x[(ulong)p.y * a.n + p.x];
        }
        struct IntRowsArgs { int n; int rows; int srcStride; int dstStride; };
        // Copies `rows` rows of n ints between strides (selections and ring slots).
        kernel void copy_int_rows(device const int *x [[buffer(0)]], device int *y [[buffer(1)]], constant IntRowsArgs &a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x < a.n && (int)p.y < a.rows) y[(ulong)p.y * a.dstStride + p.x] = x[(ulong)p.y * a.srcStride + p.x];
        }
        struct FillArgs { int n; int value; };
        // x[i] = value for i < n.
        kernel void fill_int(device int *x [[buffer(0)]], constant FillArgs &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) x[i] = a.value;
        }

        struct GatherArgs { int n; int rows; };
        // out[r] = x[index[r]]; scatter: y[index[r]] += w[r] out[r] (rows of one expert, so indices are distinct).
        kernel void gather_rows(device const float *x [[buffer(0)]], device const int *index [[buffer(1)]], device float *out [[buffer(2)]],
                                constant GatherArgs &a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            out[(ulong)p.y * a.n + p.x] = x[(ulong)index[p.y] * a.n + p.x];
        }
        kernel void scatter_add_rows(device const float *x [[buffer(0)]], device const int *index [[buffer(1)]], device const float *w [[buffer(2)]],
                                     device float *y [[buffer(3)]], constant GatherArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            y[(ulong)index[p.y] * a.n + p.x] += w[p.y] * x[(ulong)p.y * a.n + p.x];
        }

        struct OrderedAddArgs { int n; int rows; };
        // y[target[u]] += w[q] * x[q] for q = order[start[u]] ..< order[start[u + 1]], in that order: the adds the
        // scatter_add_rows of a prompt's expert runs make to a row, in run order, for all of a group's runs at once.
        kernel void scatter_add_ordered(device const float *x [[buffer(0)]], device const int *order [[buffer(1)]], device const float *w [[buffer(2)]],
                                        device float *y [[buffer(3)]], device const int *target [[buffer(4)]], device const int *start [[buffer(5)]],
                                        constant OrderedAddArgs &a [[buffer(6)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            device float *row = y + (ulong)target[p.y] * a.n + p.x;
            float acc = *row;
            for (int j = start[p.y]; j < start[p.y + 1]; ++j) {
                int q = order[j];
                acc += w[q] * x[(ulong)q * a.n + p.x];
            }
            *row = acc;
        }

        struct WeightedArgs { int n; int count; float w[64]; };
        // y += w[z] * x[z] for z in order (one row; decode's routed experts): the adds `count` scatter_add_rows of one
        // row each would make, in the same order.
        kernel void add_weighted_rows(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant WeightedArgs &a [[buffer(2)]],
                                      uint p [[thread_position_in_grid]]) {
            if ((int)p >= a.n) return;
            float acc = y[p];
            for (int z = 0; z < a.count; ++z) acc += a.w[z] * x[(ulong)z * a.n + p];
            y[p] = acc;
        }
        struct WeightedAtArgs { int n; int count; int row[64]; float w[64]; };
        // add_weighted_rows with x's row of z at row[z]: the same adds in the same order, whatever order x's rows are in.
        kernel void add_weighted_rows_at(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant WeightedAtArgs &a [[buffer(2)]],
                                         uint p [[thread_position_in_grid]]) {
            if ((int)p >= a.n) return;
            float acc = y[p];
            for (int z = 0; z < a.count; ++z) acc += a.w[z] * x[(ulong)a.row[z] * a.n + p];
            y[p] = acc;
        }

        struct ConvArgs { int channels; int tokens; int stride; };
        // Causal depthwise conv of width 4 over each channel, then SiLU (KDA's q/k/v). `state` holds the previous three
        // inputs (oldest first) and is advanced; `x` rows are `stride` apart, outputs `channels` apart.
        kernel void kda_conv(device const float *x [[buffer(0)]], device float *state [[buffer(1)]], device const float *w [[buffer(2)]],
                             device float *out [[buffer(3)]], constant ConvArgs &a [[buffer(4)]], uint c [[thread_position_in_grid]]) {
            if ((int)c >= a.channels) return;
            float s0 = state[c], s1 = state[a.channels + c], s2 = state[2 * a.channels + c];
            float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
            for (int t = 0; t < a.tokens; ++t) {
                float v = x[(ulong)t * a.stride + c];
                float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
                out[(ulong)t * a.channels + c] = y / (1.0f + exp(-y));
                s0 = s1; s1 = s2; s2 = v;
            }
            state[c] = s0; state[a.channels + c] = s1; state[2 * a.channels + c] = s2;
        }
        struct Conv3Args { int w0; int w1; int w2; int tokens; };
        // kda_conv of three projections in one dispatch (NemoChonk's q, k and v): channel c of w0 + w1 + w2 is in part p;
        // part p's rows are x + tokens * (its first channel), `w_p` apart, its outputs into out_p, its state and weights at
        // its first channel's (3 and 4 floats a channel, as consecutive kda_conv calls take them): the same arithmetic.
        kernel void kda_conv3(device const float *x [[buffer(0)]], device float *state [[buffer(1)]], device const float *w [[buffer(2)]],
                              device float *out0 [[buffer(3)]], device float *out1 [[buffer(4)]], device float *out2 [[buffer(5)]],
                              constant Conv3Args &a [[buffer(6)]], uint g [[thread_position_in_grid]]) {
            int c = (int)g, base = 0, width = a.w0;
            device float *out = out0;
            if (c >= a.w0 + a.w1 + a.w2) return;
            if (c >= a.w0 + a.w1) { base = a.w0 + a.w1; width = a.w2; out = out2; }
            else if (c >= a.w0) { base = a.w0; width = a.w1; out = out1; }
            int i = c - base;
            device float *st = state + 3 * base;
            device const float *xp = x + (ulong)a.tokens * base;
            float s0 = st[i], s1 = st[width + i], s2 = st[2 * width + i];
            float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
            for (int t = 0; t < a.tokens; ++t) {
                float v = xp[(ulong)t * width + i];
                float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
                out[(ulong)t * width + i] = y / (1.0f + exp(-y));
                s0 = s1; s1 = s2; s2 = v;
            }
            st[i] = s0; st[width + i] = s1; st[2 * width + i] = s2;
        }
        struct ConvKeepArgs { int channels; int tokens; int stride; int keepStride; };
        // kda_conv that also writes the state after each token t to keep + t * keepStride (a speculative verify step's rows,
        // so a rejected suffix rolls back to any row) and leaves `state` as it was: the same arithmetic.
        kernel void kda_conv_keep(device const float *x [[buffer(0)]], device const float *state [[buffer(1)]], device const float *w [[buffer(2)]],
                                  device float *out [[buffer(3)]], device float *keep [[buffer(4)]], constant ConvKeepArgs &a [[buffer(5)]],
                                  uint c [[thread_position_in_grid]]) {
            if ((int)c >= a.channels) return;
            float s0 = state[c], s1 = state[a.channels + c], s2 = state[2 * a.channels + c];
            float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
            for (int t = 0; t < a.tokens; ++t) {
                float v = x[(ulong)t * a.stride + c];
                float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
                out[(ulong)t * a.channels + c] = y / (1.0f + exp(-y));
                s0 = s1; s1 = s2; s2 = v;
                device float *k = keep + (ulong)t * a.keepStride;
                k[c] = s0; k[a.channels + c] = s1; k[2 * a.channels + c] = s2;
            }
        }

        struct GateArgs { int heads; int dim; int rows; int aIsLog; float lowerBound; };
        // KDA decay: g = lower * sigmoid(exp(A_log) (f + dt_bias)) with a lower bound, else -exp(A_log) softplus(f + dt_bias).
        // `a` is A_log (DwarfStar) or -exp(A_log) (llama.cpp's ssm_a); g is written over f.
        kernel void kda_gate(device float *f [[buffer(0)]], device const float *dtBias [[buffer(1)]], device const float *alog [[buffer(2)]],
                             constant GateArgs &a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
            int n = a.heads * a.dim;
            if ((int)p.x >= n || (int)p.y >= a.rows) return;
            float A = a.aIsLog ? -exp(alog[p.x / a.dim]) : alog[p.x / a.dim];   // -exp(A_log)
            float v = f[(ulong)p.y * n + p.x] + dtBias[p.x];
            float g = a.lowerBound / (1.0f + exp(v * A));
            f[(ulong)p.y * n + p.x] = g;
        }
        struct SigmoidArgs { int n; };
        // x[i] = 1 / (1 + exp(-x[i])) in place.
        kernel void sigmoid_inplace(device float *x [[buffer(0)]], constant SigmoidArgs &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) x[i] = 1.0f / (1.0f + exp(-x[i]));
        }

        struct ScaleArgs { int n; float scale; };
        // x[i] *= scale in place.
        kernel void scale_inplace(device float *x [[buffer(0)]], constant ScaleArgs &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) x[i] *= a.scale;
        }
        struct WindowArgs { int selected; int firstPosition; };
        // The last `selected` rows up to each token (oldest first; -1 before the start).
        kernel void window_select(device int *sel [[buffer(0)]], constant WindowArgs &a [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.selected) return;
            int pos = a.firstPosition + (int)p.y, row = pos - (a.selected - 1) + (int)p.x;
            sel[(ulong)p.y * a.selected + p.x] = row >= 0 ? row : -1;
        }

        struct HeadNormArgs { int dim; float eps; };
        // L2 normalisation of each head vector (one threadgroup of `dim` threads per head row).
        kernel void l2_norm_heads(device float *x [[buffer(0)]], constant HeadNormArgs &a [[buffer(1)]], uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            device float *xr = x + (ulong)row * a.dim;
            float s = 0.0f;
            for (int i = tid; i < a.dim; i += threads) s += xr[i] * xr[i];
            float scale = rsqrt(max(group_sum(s, scratch, tid, threads), a.eps * a.eps));
            for (int i = tid; i < a.dim; i += threads) xr[i] *= scale;
        }
        // KDA output: RMSNorm of each head with the shared weight, times sigmoid of the output gate.
        kernel void kda_out(device const float *o [[buffer(0)]], device const float *w [[buffer(1)]], device const float *g [[buffer(2)]],
                            device float *y [[buffer(3)]], constant HeadNormArgs &a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            ulong base = (ulong)row * a.dim;
            float s = 0.0f;
            for (int i = tid; i < a.dim; i += threads) s += o[base + i] * o[base + i];
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.dim) + a.eps);
            for (int i = tid; i < a.dim; i += threads) y[base + i] = o[base + i] * scale * w[i] / (1.0f + exp(-g[base + i]));
        }

        struct ScanArgs { int heads; int tokens; int qStride; int kStride; int vStride; float scale; };
        // The KDA recurrence over `tokens` steps (dim 128), one threadgroup of 256 threads per (head, block of 32 value
        // columns): value columns are independent in the delta rule, so a head splits across four groups that share only
        // the inputs. Thread (j, part) holds S[16 part .. 16 part + 15][j], the state stored as llama.cpp's
        // gated_delta_net does (S[i][j]: key channel i, value channel j; column j contiguous). Per token:
        // S[i][:] *= exp(g[i]); delta_j = (v_j - sum_i S[i][j] k_i) * beta; S[i][j] += k_i delta_j; o_j = scale * sum_i S[i][j] q_i.
        kernel void kda_scan(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
                             device const float *g [[buffer(3)]], device const float *beta [[buffer(4)]], device float *state [[buffer(5)]],
                             device float *out [[buffer(6)]], constant ScanArgs &a [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
            const int D = 128;
            threadgroup float kq[2 * D], gg[D];
            uint head = group / 4, j = (group % 4) * 32 + tid / 8, part = tid % 8;
            device float *S = state + (ulong)head * D * D;
            float s[16];
            for (int r = 0; r < 16; ++r) s[r] = S[j * D + part * 16 + r];
            for (int t = 0; t < a.tokens; ++t) {
                ulong hq = (ulong)t * a.qStride + head * D, hk = (ulong)t * a.kStride + head * D, hv = (ulong)t * a.vStride + head * D;
                if (tid < D) { kq[tid] = k[hk + tid]; kq[D + tid] = q[hq + tid]; gg[tid] = exp(g[(ulong)t * a.heads * D + head * D + tid]); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float b = beta[(ulong)t * a.heads + head];
                float mem = 0.0f;
                for (int r = 0; r < 16; ++r) { int i = part * 16 + r; s[r] *= gg[i]; mem += s[r] * kq[i]; }
                mem += simd_shuffle_xor(mem, 1); mem += simd_shuffle_xor(mem, 2); mem += simd_shuffle_xor(mem, 4);
                float delta = (v[hv + j] - mem) * b;
                float o = 0.0f;
                for (int r = 0; r < 16; ++r) { int i = part * 16 + r; s[r] += kq[i] * delta; o += s[r] * kq[D + i]; }
                o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2); o += simd_shuffle_xor(o, 4);
                if (part == 0) out[(ulong)t * a.heads * D + head * D + j] = o * a.scale;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int r = 0; r < 16; ++r) S[j * D + part * 16 + r] = s[r];
        }

        struct PermuteArgs { int a; int b; int n; };
        // [a][b][n] -> [b][a][n]
        kernel void permute3(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant PermuteArgs &p [[buffer(2)]],
                             uint3 i [[thread_position_in_grid]]) {
            if ((int)i.x >= p.n || (int)i.y >= p.b || (int)i.z >= p.a) return;
            y[((ulong)i.y * p.a + i.z) * p.n + i.x] = x[((ulong)i.z * p.b + i.y) * p.n + i.x];
        }

        struct AttendArgs { int heads; int dim; int selected; int qStride; int qHeadStride; int outStride; int outHeadStride; int split; float scale; };
        // Latent attention of token rows over their selected cached rows (`sel` holds `selected` row indices per token,
        // -1 for none). A row index below `split` is a row of `kv`, the others rows of `kv2` from `split` on (DeepSeek's
        // window ring and compressed cache in one selection). All heads share the rows as keys and values (MLA with
        // absorbed projections), so one thread reads a cached row once for every head. Heads are at most 64.
        inline device const float *attend_row(device const float *kv, device const float *kv2, int row, int split, int dim) {
            return row < split ? kv + (ulong)row * dim : kv2 + (ulong)(row - split) * dim;
        }
        // Step 1: scores[t][h][j] = scale * q[t][h] . row(sel[t][j]); one thread per (slot j, token t).
        kernel void attend_scores(device const float *q [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                  device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                  uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.selected) return;
            ulong t = p.y;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { for (int h = 0; h < a.heads; ++h) scores[(t * a.heads + h) * a.selected + p.x] = -INFINITY; return; }
            float acc[64];
            for (int h = 0; h < a.heads; ++h) acc[h] = 0.0f;
            device const float4 *kk = (device const float4 *)attend_row(kv, kv2, row, a.split, a.dim);
            device const float *qt = q + t * a.qStride;
            for (int i = 0; i < a.dim / 4; ++i) {
                float4 k4 = kk[i];
                for (int h = 0; h < a.heads; ++h) acc[h] += dot(((device const float4 *)(qt + (ulong)h * a.qHeadStride))[i], k4);
            }
            for (int h = 0; h < a.heads; ++h) scores[(t * a.heads + h) * a.selected + p.x] = acc[h] * a.scale;
        }
        // Step 1 for few token rows (decode): the same scores, one thread per (slot j, token t, head h), so a single row
        // keeps the GPU busy; each score sums its terms in the same order as `attend_scores` (bitwise the same).
        kernel void attend_scores_heads(device const float *q [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                        device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                        uint3 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.selected || (int)p.z >= a.heads) return;
            ulong t = p.y, h = p.z;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { scores[(t * a.heads + h) * a.selected + p.x] = -INFINITY; return; }
            float acc = 0.0f;
            device const float4 *kk = (device const float4 *)attend_row(kv, kv2, row, a.split, a.dim);
            device const float4 *qh = (device const float4 *)(q + t * a.qStride + h * a.qHeadStride);
            for (int i = 0; i < a.dim / 4; ++i) acc += dot(qh[i], kk[i]);
            scores[(t * a.heads + h) * a.selected + p.x] = acc * a.scale;
        }
        struct SoftmaxArgs { int n; int hasSink; int sinkPeriod; };
        // Softmax of each row in place (one threadgroup per row); with a sink, the row's sink logit (sink[row % period]:
        // one per head) joins the denominator.
        kernel void softmax_rows(device float *x [[buffer(0)]], device const float *sink [[buffer(1)]], constant SoftmaxArgs &a [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            device float *xr = x + (ulong)row * a.n;
            float s0 = a.hasSink ? sink[row % (uint)a.sinkPeriod] : -INFINITY;
            float m = s0;
            for (int i = tid; i < a.n; i += threads) m = max(m, xr[i]);
            m = group_max(m, scratch, tid, threads);
            float s = 0.0f;
            for (int i = tid; i < a.n; i += threads) { float e = xr[i] == -INFINITY ? 0.0f : exp(xr[i] - m); xr[i] = e; s += e; }
            s = group_sum(s, scratch, tid, threads) + (a.hasSink ? exp(s0 - m) : 0.0f);
            float inv = s > 0.0f ? 1.0f / s : 0.0f;
            for (int i = tid; i < a.n; i += threads) xr[i] *= inv;
        }
        // Step 2: out[t][h][c] = sum_j p[t][h][j] row(sel[t][j])[c]; one thread per (channel c, token t) for all heads.
        kernel void attend_values(device const float *p [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                  device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                  uint2 i [[thread_position_in_grid]]) {
            if ((int)i.x >= a.dim) return;
            ulong t = i.y;
            device const int *sr = sel + t * a.selected;
            device const float *pt = p + t * a.heads * a.selected;
            float acc[64];
            for (int h = 0; h < a.heads; ++h) acc[h] = 0.0f;
            for (int j = 0; j < a.selected; ++j) {
                int row = sr[j];
                if (row < 0) continue;
                float v = attend_row(kv, kv2, row, a.split, a.dim)[i.x];
                for (int h = 0; h < a.heads; ++h) acc[h] += pt[(ulong)h * a.selected + j] * v;
            }
            for (int h = 0; h < a.heads; ++h) out[t * a.outStride + (ulong)h * a.outHeadStride + i.x] = acc[h];
        }
        // Step 2 for few token rows (decode): one thread per (channel c, token t, head h), the sum over j in the same order
        // as `attend_values` (bitwise the same).
        kernel void attend_values_heads(device const float *p [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                        device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                        uint3 i [[thread_position_in_grid]]) {
            if ((int)i.x >= a.dim || (int)i.z >= a.heads) return;
            ulong t = i.y, h = i.z;
            device const int *sr = sel + t * a.selected;
            device const float *ph = p + (t * a.heads + h) * a.selected;
            float acc = 0.0f;
            for (int j = 0; j < a.selected; ++j) {
                int row = sr[j];
                if (row < 0) continue;
                acc += ph[j] * attend_row(kv, kv2, row, a.split, a.dim)[i.x];
            }
            out[t * a.outStride + h * a.outHeadStride + i.x] = acc;
        }
        // The heads-parallel kernels with eight heads a thread (z: heads 8z ..< 8z + 8; heads a multiple of 8): one read of a
        // cached row's values serves eight sums, each over its terms in the same order (bitwise the same). One head a thread
        // read every row once per head, 64 times for DeepSeek's heads.
        kernel void attend_scores_heads8(device const float *q [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                         device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                         uint3 p [[thread_position_in_grid]]) {
            int h0 = (int)p.z * 8;
            if ((int)p.x >= a.selected || h0 + 8 > a.heads) return;
            ulong t = p.y;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { for (int g = 0; g < 8; ++g) scores[(t * a.heads + h0 + g) * a.selected + p.x] = -INFINITY; return; }
            float acc[8];
            for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
            device const float4 *kk = (device const float4 *)attend_row(kv, kv2, row, a.split, a.dim);
            for (int i = 0; i < a.dim / 4; ++i) {
                float4 k4 = kk[i];
                for (int g = 0; g < 8; ++g) acc[g] += dot(((device const float4 *)(q + t * a.qStride + (ulong)(h0 + g) * a.qHeadStride))[i], k4);
            }
            for (int g = 0; g < 8; ++g) scores[(t * a.heads + h0 + g) * a.selected + p.x] = acc[g] * a.scale;
        }
        kernel void attend_values_heads8(device const float *p [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                         device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                         uint3 i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                                         uint3 size [[threads_per_threadgroup]]) {
            // Four value columns a thread (x: columns 4x ..< 4x + 4; dim a multiple of 4), and the threadgroup (one token row,
            // eight heads) stages 64 selected rows' indices and probabilities at a time, which every thread reads: each sum
            // is over the same terms in the same order (bitwise the same as a column a thread).
            threadgroup int rows[64];
            threadgroup float probs[8][64];
            int h0 = (int)i.z * 8;
            if (h0 + 8 > a.heads) return;  // the whole threadgroup
            bool live = (int)i.x * 4 < a.dim;
            ulong t = i.y;
            device const int *sr = sel + t * a.selected;
            device const float *pt = p + (t * a.heads + h0) * a.selected;
            float4 acc[8];
            for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
            for (int j0 = 0; j0 < a.selected; j0 += 64) {
                int n = min(64, a.selected - j0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int l = (int)lane; l < n; l += (int)size.x) {
                    rows[l] = sr[j0 + l];
                    for (int g = 0; g < 8; ++g) probs[g][l] = pt[(ulong)g * a.selected + j0 + l];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!live) continue;
                for (int j = 0; j < n; ++j) {
                    int row = rows[j];
                    if (row < 0) continue;
                    float4 v = ((device const float4 *)attend_row(kv, kv2, row, a.split, a.dim))[i.x];
                    for (int g = 0; g < 8; ++g) acc[g] += probs[g][j] * v;
                }
            }
            if (!live) return;
            for (int g = 0; g < 8; ++g) {
                device float *o = out + t * a.outStride + (ulong)(h0 + g) * a.outHeadStride + i.x * 4;
                o[0] = acc[g].x;
                o[1] = acc[g].y;
                o[2] = acc[g].z;
                o[3] = acc[g].w;
            }
        }

        // attend_scores_heads8 for a prompt's rows, over H heads (16 or 64; dim a multiple of 64): a threadgroup reads each
        // selected row once for all of them, not again for every eight. Rows and queries pass through threadgroup memory a
        // block of channels at a time, and a thread keeps the sums of 4 heads x 4 entries, so each value it loads serves
        // four products: the same terms in the same order, so the same bits. Tried and slower: the
        // values the same way, and the indexer's scores with 2 rows x 2 or 4 entries, or 4 x 4, a thread.
        template <int H> kernel void attend_scores_tiled(device const float *q [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                                         device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                                         uint3 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            constexpr int E = 2048 / H, D = H == 64 ? 16 : 8, N = E * D / 128, Q = (H * D + 127) / 128;
            threadgroup float4 ks[D][E], qs[D][H];
            ulong t = tile.y;
            int j0 = (int)tile.x * E, h0 = (int)tile.z * H, e0 = (int)tid % (E / 4) * 4, g0 = (int)tid / (E / 4) * 4;
            device const int *sr = sel + t * a.selected + j0;
            device const float4 *source[N];
            for (int x = 0; x < N; ++x) {
                int e = ((int)tid + x * 128) / D, row = j0 + e < a.selected ? sr[e] : -1;
                source[x] = (device const float4 *)attend_row(kv, kv2, max(row, 0), a.split, a.dim);
            }
            float acc[4][4];
            for (int g = 0; g < 4; ++g) for (int e = 0; e < 4; ++e) acc[g][e] = 0.0f;
            for (int d = 0; d < a.dim / 4; d += D) {
                for (int x = 0; x < N; ++x) {
                    int at = (int)tid + x * 128;
                    ks[at % D][at / D] = source[x][d + at % D];
                }
                for (int x = 0; x < Q; ++x) {
                    int at = (int)tid + x * 128;
                    if (at < H * D) qs[at % D][at / D] = ((device const float4 *)(q + t * a.qStride + (ulong)(h0 + at / D) * a.qHeadStride))[d + at % D];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = 0; i < D; ++i) {
                    float4 k4[4];
                    for (int e = 0; e < 4; ++e) k4[e] = ks[i][e0 + e];
                    for (int g = 0; g < 4; ++g) {
                        float4 q4 = qs[i][g0 + g];
                        for (int e = 0; e < 4; ++e) acc[g][e] += dot(q4, k4[e]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int e = 0; e < 4; ++e) {
                int j = j0 + e0 + e;
                if (j >= a.selected) break;
                bool live = sr[e0 + e] >= 0;
                for (int g = 0; g < 4; ++g) scores[(t * a.heads + h0 + g0 + g) * a.selected + j] = live ? acc[g][e] * a.scale : -INFINITY;
            }
        }
        typedef decltype(attend_scores_tiled<16>) attend_scores_tiled_t;
        template [[host_name("attend_scores_tiled16")]] kernel attend_scores_tiled_t attend_scores_tiled<16>;
        template [[host_name("attend_scores_tiled64")]] kernel attend_scores_tiled_t attend_scores_tiled<64>;

        struct PoolArgs { int dim; int first; int count; int pool; };
        // DSA k-pool: for pools first ..< first + count (each `pool` consecutive cached rows), the pooled key per channel is
        // sum_m softmax_m(gate[m][c] + ape[c + dim m]) key[m][c].
        kernel void kpool_pool(device const float *key [[buffer(0)]], device const float *gate [[buffer(1)]], device const float *ape [[buffer(2)]],
                               device float *pooled [[buffer(3)]], constant PoolArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.dim || (int)p.y >= a.count) return;
            int pool = a.first + (int)p.y, c = (int)p.x;
            float logits[8], mx = -INFINITY;
            for (int m = 0; m < a.pool; ++m) { logits[m] = gate[(ulong)(pool * a.pool + m) * a.dim + c] + ape[c + a.dim * m]; mx = max(mx, logits[m]); }
            float s = 0.0f, acc = 0.0f;
            for (int m = 0; m < a.pool; ++m) { float e = exp(logits[m] - mx); s += e; acc += e * key[(ulong)(pool * a.pool + m) * a.dim + c]; }
            pooled[(ulong)pool * a.dim + c] = acc / s;
        }

        struct IndexArgs { int heads; int dim; int pools; int pool; int firstPosition; };
        // Indexer score of every pool for each token row: sum_h w[t][h] relu(q[t][h] . pooled[p]); a pool is visible to the
        // token at position pos when it ends at or before it ((p + 1) * pool - 1 <= pos), else -inf.
        kernel void index_scores(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                 device float *scores [[buffer(3)]], constant IndexArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.pools) return;
            ulong t = p.y; int pos = a.firstPosition + (int)t;
            float s = -INFINITY;
            if ((int(p.x) + 1) * a.pool - 1 <= pos) {
                s = 0.0f;
                device const float4 *k = (device const float4 *)(pooled + (ulong)p.x * a.dim), *qt = (device const float4 *)(q + t * a.heads * a.dim);
                int n4 = a.dim / 4, h = 0;
                // Eight heads at a time as independent sums, each over its terms in order (one chain a head left the ALUs
                // waiting: 1.2 ms where this takes 0.2 at 20K entries), then the heads added in order.
                for (; h + 8 <= a.heads; h += 8) {
                    float4 acc[8];
                    for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
                    for (int i = 0; i < n4; ++i) {
                        float4 k4 = k[i];
                        for (int g = 0; g < 8; ++g) acc[g] += qt[(h + g) * n4 + i] * k4;
                    }
                    for (int g = 0; g < 8; ++g) s += w[t * a.heads + h + g] * max(acc[g].x + acc[g].y + acc[g].z + acc[g].w, 0.0f);
                }
                // Four the same way (NemoChonk's and Qwen's indexers, a decode row).
                for (; h + 4 <= a.heads; h += 4) {
                    float4 acc[4];
                    for (int g = 0; g < 4; ++g) acc[g] = 0.0f;
                    for (int i = 0; i < n4; ++i) {
                        float4 k4 = k[i];
                        for (int g = 0; g < 4; ++g) acc[g] += qt[(h + g) * n4 + i] * k4;
                    }
                    for (int g = 0; g < 4; ++g) s += w[t * a.heads + h + g] * max(acc[g].x + acc[g].y + acc[g].z + acc[g].w, 0.0f);
                }
                for (; h < a.heads; ++h) {
                    float4 acc = 0.0f;
                    for (int i = 0; i < n4; ++i) acc += qt[h * n4 + i] * k[i];
                    s += w[t * a.heads + h] * max(acc.x + acc.y + acc.z + acc.w, 0.0f);
                }
            }
            scores[t * a.pools + p.x] = s;
        }

        // index_scores for four heads, tiled (NemoChonk's indexer at long prompts): a threadgroup of 256 threads scores 16
        // rows x 32 entries, two a thread; each query row and key is read from device memory once a tile, 32 dims at a time,
        // through threadgroup memory. Each score is the arithmetic index_scores does (per head a float4 sum over i in order,
        // then x + y + z + w, max 0, times w, heads added in order), so the bits are the same. Threadgroups are laid out
        // rows first, so the row tiles sharing a key tile run together and read it from the cache. Four entries a thread
        // (more registers) ran 5x slower on an M2 Pro.
        struct IndexTileArgs { int heads; int dim; int pools; int pool; int firstPosition; int rows; };
        kernel void index_scores_tiled4(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                        device float *scores [[buffer(3)]], constant IndexTileArgs &a [[buffer(4)]],
                                        uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            threadgroup float4 qs[16][4][8];
            threadgroup float4 ks[32][9];  // one float4 of padding a key spreads the column reads over the banks
            int t0 = (int)tile.x * 16, p0 = (int)tile.y * 32, r = (int)tid / 16, c = (int)tid % 16, n4 = a.dim / 4;
            int lastPos = a.firstPosition + min(t0 + 16, a.rows) - 1;
            bool any = (p0 + 1) * a.pool - 1 <= lastPos;  // the same for the whole threadgroup
            float4 acc[2][4];
            for (int j = 0; j < 2; ++j) for (int h = 0; h < 4; ++h) acc[j][h] = 0.0f;
            if (any) {
                device const float4 *q4 = (device const float4 *)q, *k4 = (device const float4 *)pooled;
                int kp = (int)tid / 8, ki = (int)tid % 8, p = p0 + kp;
                for (int d = 0; d < n4; d += 8) {
                    for (int x = (int)tid; x < 512; x += 256) {
                        int qr = x / 32, qh = x / 8 % 4, qi = x % 8, t = t0 + qr;
                        qs[qr][qh][qi] = t < a.rows ? q4[(ulong)(t * 4 + qh) * n4 + d + qi] : 0.0f;
                    }
                    ks[kp][ki] = p < a.pools ? k4[(ulong)p * n4 + d + ki] : 0.0f;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = 0; i < 8; ++i) {
                        float4 qv[4];
                        for (int h = 0; h < 4; ++h) qv[h] = qs[r][h][i];
                        for (int j = 0; j < 2; ++j) {
                            float4 kv = ks[c + 16 * j][i];
                            for (int h = 0; h < 4; ++h) acc[j][h] += qv[h] * kv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            int t = t0 + r;
            if (t >= a.rows) return;
            int pos = a.firstPosition + t;
            for (int j = 0; j < 2; ++j) {
                int p = p0 + c + 16 * j;
                if (p >= a.pools) break;
                float s = -INFINITY;
                if ((p + 1) * a.pool - 1 <= pos) {
                    s = 0.0f;
                    for (int h = 0; h < 4; ++h) s += w[t * 4 + h] * max(acc[j][h].x + acc[j][h].y + acc[j][h].z + acc[j][h].w, 0.0f);
                }
                scores[(ulong)t * a.pools + p] = s;
            }
        }

        // index_scores for heads a multiple of 8 over dims of 128, tiled (DeepSeek's and GLM's indexers at long prompts): a
        // threadgroup of 128 threads scores 4 rows x 32 entries, a simdgroup a row and a thread an entry. The 32 keys are read
        // from device memory once, into threadgroup memory transposed (a simdgroup's reads fall in different banks); queries
        // are read from device memory, one address across a simdgroup. Each score is index_scores' arithmetic (eight heads at
        // a time, each a float4 sum over i in order, then x + y + z + w, max 0, times w, heads added in order), so the bits
        // are the same. About 1.5x faster from 4 rows on an M2 Pro; staging the queries too, or more rows, entries or heads a
        // thread, were no faster (with 32 heads the arithmetic bounds it, not the key reads as with four heads). The masked
        // form gives index_scores_masked's bits but skips only a row's 32 entries all discarded, so it is no faster than
        // index_scores_masked where kept blocks are scattered.
        struct MaskedIndexTileArgs { IndexTileArgs base; int blockSize; int keepStride; };
        template <bool MASKED>
        inline void index_scores_tiled8_rows(device const float *q, device const float *pooled, device const float *w,
                                             device float *scores, device const float *keep, int blockSize, int keepStride,
                                             constant IndexTileArgs &a, uint2 tile, uint tid, threadgroup float4 (&ks)[32][32]) {
            int t0 = (int)tile.x * 4, t = t0 + (int)tid / 32, c = (int)tid % 32, p0 = (int)tile.y * 32, p = p0 + c;
            // Some entry of the tile is visible to some row of it (the same for the whole threadgroup).
            if ((p0 + 1) * a.pool - 1 <= a.firstPosition + min(t0 + 4, a.rows) - 1) {
                device const float4 *k4 = (device const float4 *)pooled;
                for (int x = (int)tid; x < 1024; x += 128) {
                    int kp = x / 32, ki = x % 32;
                    ks[ki][kp] = p0 + kp < a.pools ? k4[(ulong)(p0 + kp) * 32 + ki] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (t >= a.rows || p >= a.pools) return;
            bool live = (p + 1) * a.pool - 1 <= a.firstPosition + t && (!MASKED || keep[(ulong)t * keepStride + p / blockSize] != 0.0f);
            float s = 0.0f;
            if (simd_any(live)) {
                device const float4 *qt = (device const float4 *)(q + (ulong)t * a.heads * 128);
                for (int h = 0; h < a.heads; h += 8) {
                    float4 acc[8];
                    for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float4 k4 = ks[i][c];
                        for (int g = 0; g < 8; ++g) acc[g] += qt[(h + g) * 32 + i] * k4;
                    }
                    for (int g = 0; g < 8; ++g) s += w[t * a.heads + h + g] * max(acc[g].x + acc[g].y + acc[g].z + acc[g].w, 0.0f);
                }
            }
            scores[(ulong)t * a.pools + p] = live ? s : -INFINITY;
        }
        kernel void index_scores_tiled8(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                        device float *scores [[buffer(3)]], constant IndexTileArgs &a [[buffer(4)]],
                                        uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            threadgroup float4 ks[32][32];
            index_scores_tiled8_rows<false>(q, pooled, w, scores, q, 1, 0, a, tile, tid, ks);
        }
        kernel void index_scores_tiled8_masked(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                               device float *scores [[buffer(3)]], device const float *keep [[buffer(4)]],
                                               constant MaskedIndexTileArgs &a [[buffer(5)]],
                                               uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            threadgroup float4 ks[32][32];
            index_scores_tiled8_rows<true>(q, pooled, w, scores, keep, a.blockSize, a.keepStride, a.base, tile, tid, ks);
        }

        // The same ordered dot products as index_scores for surviving candidates. Keep the score layout and
        // index_select unchanged so causal visibility, tie ordering and selected IDs retain their baseline bits.
        struct MaskedIndexArgs { int heads; int dim; int pools; int pool; int firstPosition; int blockSize; int keepStride; };
        kernel void index_scores_masked(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                 device float *scores [[buffer(3)]], device const float *keep [[buffer(4)]], constant MaskedIndexArgs &a [[buffer(5)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.pools) return;
            ulong t = p.y; int pos = a.firstPosition + (int)t;
            // A discarded block would be overwritten with -inf by apply_block_mask. Skip its dot products.
            if (keep[t * a.keepStride + p.x / a.blockSize] == 0.0f) {
                scores[t * a.pools + p.x] = -INFINITY;
                return;
            }
            float s = -INFINITY;
            if ((int(p.x) + 1) * a.pool - 1 <= pos) {
                s = 0.0f;
                device const float4 *k = (device const float4 *)(pooled + (ulong)p.x * a.dim), *qt = (device const float4 *)(q + t * a.heads * a.dim);
                int n4 = a.dim / 4, h = 0;
                // Eight heads at a time as independent sums, each over its terms in order (one chain a head left the ALUs
                // waiting: 1.2 ms where this takes 0.2 at 20K entries), then the heads added in order.
                for (; h + 8 <= a.heads; h += 8) {
                    float4 acc[8];
                    for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
                    for (int i = 0; i < n4; ++i) {
                        float4 k4 = k[i];
                        for (int g = 0; g < 8; ++g) acc[g] += qt[(h + g) * n4 + i] * k4;
                    }
                    for (int g = 0; g < 8; ++g) s += w[t * a.heads + h + g] * max(acc[g].x + acc[g].y + acc[g].z + acc[g].w, 0.0f);
                }
                for (; h < a.heads; ++h) {
                    float4 acc = 0.0f;
                    for (int i = 0; i < n4; ++i) acc += qt[h * n4 + i] * k[i];
                    s += w[t * a.heads + h] * max(acc.x + acc.y + acc.z + acc.w, 0.0f);
                }
            }
            scores[t * a.pools + p.x] = s;
        }

        // index_scores_masked's bits where the kept blocks are a scattered fraction of the row (DeepSeek's later index
        // sources past its candidate blocks; heads a multiple of 8 over dims of 128, blocks dividing 32): a simdgroup takes
        // a row's window of 32 blocks, lists its kept ones in order and scores them 32 entries at a time, so no lane idles
        // on a discarded block (index_scores_masked's lanes do, its simdgroups spanning 32 entries) or computes one (the
        // tiled kernel). With 2,048 kept blocks of 8 at 64K and 128K entries, scattered or alike across rows, about 1.6x and
        // 1.9x faster than index_scores_masked on an M2 Pro; about the same where the kept blocks are contiguous.
        kernel void index_scores_masked_packed(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                               device float *scores [[buffer(3)]], device const float *keep [[buffer(4)]],
                                               constant MaskedIndexTileArgs &m [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
            constant IndexTileArgs &a = m.base;
            threadgroup ushort list[4][32];
            int t = (int)group.y, pos = a.firstPosition + t, bs = m.blockSize;
            int blocks = (a.pools + bs - 1) / bs, b0 = ((int)group.x * 4 + (int)sg) * 32, b = b0 + (int)lane;
            if (b0 >= blocks) return;
            bool kept = b < blocks && keep[(ulong)t * m.keepStride + b] != 0.0f;
            uint rank = simd_prefix_exclusive_sum(kept ? 1u : 0u), count = simd_sum(kept ? 1u : 0u);
            if (kept) list[sg][rank] = (ushort)lane;
            device float *sr = scores + (ulong)t * a.pools;
            if (!kept && b < blocks) for (int j = b * bs; j < min((b + 1) * bs, a.pools); ++j) sr[j] = -INFINITY;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const float4 *qt = (device const float4 *)(q + (ulong)t * a.heads * 128);
            for (int k0 = 0; k0 < (int)count; k0 += 32 / bs) {
                int k = k0 + (int)lane / bs, p = k < (int)count ? (b0 + list[sg][k]) * bs + (int)lane % bs : a.pools;
                bool live = p < a.pools && (p + 1) * a.pool - 1 <= pos;
                float s = 0.0f;
                if (live) {
                    device const float4 *k4 = (device const float4 *)(pooled + (ulong)p * 128);
                    for (int h = 0; h < a.heads; h += 8) {
                        float4 acc[8];
                        for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
                        for (int i = 0; i < 32; ++i) {
                            float4 kv = k4[i];
                            for (int g = 0; g < 8; ++g) acc[g] += qt[(h + g) * 32 + i] * kv;
                        }
                        for (int g = 0; g < 8; ++g) s += w[t * a.heads + h + g] * max(acc[g].x + acc[g].y + acc[g].z + acc[g].w, 0.0f);
                    }
                }
                if (p < a.pools) sr[p] = live ? s : -INFINITY;
            }
        }

        struct SelectArgs { int pools; int pool; int top; int selected; int firstPosition; int tail; int width; int offset; int stride; };
        // The rows a token attends: the `top` visible entries of highest score (all of them when fewer are visible; an entry
        // j is visible to the token at position pos when (j + 1) * pool - 1 <= pos), each written as `width` rows
        // offset + j * width + m, then (with `tail`) the rows after the last complete entry up to the token itself.
        // GLM's pools: pool = width = 4; DeepSeek's compressed rows: pool = ratio, width 1, offset = the window ring size.
        // One threadgroup per token (up to 1,024 threads) finds the top-th largest score exactly (index_threshold, any
        // count); the chosen entries are written in entry order, ties at the threshold lowest first, each simdgroup's
        // segment of entries at the slots the segments before it filled, so the result is deterministic (llama.cpp orders
        // by score; the set is what attention reads). `selected` slots of a row (`stride` apart) are written; unused ones
        // are -1.
        inline uint ordered_bits(float f) { uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
        // The top-th largest order-preserving bits among sr[0 ..< count] (top <= count). First a bound below which it cannot
        // lie: every simdgroup keeps its lanes' four largest entries and takes the value its share of `top` of them reach;
        // the least of those values is reached by `top` entries. The few entries at or above it go to `list` (all entries
        // are read again where they exceed its `capacity`), then the range between bound and maximum narrows 256-fold a turn, each from
        // a histogram of the entries inside it. `hist` holds two histograms: one is cleared while the other fills.
        enum { indexListCapacity = 6144 };
        inline uint index_threshold(device const float *sr, int count, int top, threadgroup uint *list, int capacity, threadgroup atomic_uint *hist,
                                    threadgroup atomic_uint *listed, threadgroup uint2 *ranges, threadgroup uint *pick, uint tid, uint threads) {
            uint warps = (threads + 31) / 32, warp = tid / 32, lane = tid % 32, step = min(32u, threads - warp * 32);
            uint best[4] = {0, 0, 0, 0};
            for (int i = tid; i < count; i += threads) {
                uint u = ordered_bits(sr[i]);
                for (int r = 0; r < 4; ++r) { uint b = max(best[r], u); u = min(best[r], u); best[r] = b; }
            }
            // The share-th largest of the simdgroup's, rounded down to 20 bits (0 when it holds fewer).
            uint share = ((uint)top + warps - 1) / warps, low = 0;
            for (int bit = 31; bit >= 12; --bit) {
                uint trial = low | (1u << bit), reached = 0;
                for (int r = 0; r < 4; ++r) reached += best[r] >= trial ? 1 : 0;
                if (simd_sum(reached) >= share) low = trial;
            }
            uint high = simd_max(best[0]);
            if (lane == 0) ranges[warp] = uint2(low, high);
            if (tid == 0) atomic_store_explicit(listed, 0u, memory_order_relaxed);
            for (uint b = tid; b < 256; b += threads) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint w = 0; w < warps; ++w) { low = min(low, ranges[w].x); high = max(high, ranges[w].y); }
            for (int i0 = (int)(warp * 32); i0 < count; i0 += (int)threads) {
                int i = i0 + (int)lane;
                uint u = i < count ? ordered_bits(sr[i]) : 0;
                bool in = i < count && u >= low;
                uint found = simd_sum(in ? 1u : 0u);
                if (found == 0) continue;
                uint at = simd_prefix_exclusive_sum(in ? 1u : 0u);
                at += simd_broadcast_first(lane == 0 ? atomic_fetch_add_explicit(listed, found, memory_order_relaxed) : 0u);
                if (in && at < (uint)capacity) list[at] = u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int total = (int)atomic_load_explicit(listed, memory_order_relaxed), n = total <= capacity ? total : count;
            uint remaining = (uint)top;
            for (int turn = 0; low < high; turn ^= 1) {
                threadgroup atomic_uint *bins = hist + turn * 256, *next = hist + (turn ^ 1) * 256;
                int shift = max(0, 24 - (int)clz(high - low));
                for (uint b = tid; b < 256; b += threads) atomic_store_explicit(&next[b], 0u, memory_order_relaxed);
                for (int i = tid; i < n; i += threads) {
                    uint u = total <= capacity ? list[i] : ordered_bits(sr[i]);
                    if (u >= low && u <= high) atomic_fetch_add_explicit(&bins[(u - low) >> shift], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0) {
                    uint above = 0;
                    for (int b0 = 255; b0 >= 0 && above < remaining; b0 -= (int)step) {
                        int b = b0 - (int)lane;
                        uint c = b >= 0 ? atomic_load_explicit(&bins[b], memory_order_relaxed) : 0;
                        uint before = above + simd_prefix_exclusive_sum(c);
                        if (before < remaining && before + c >= remaining) { pick[0] = (uint)b; pick[1] = remaining - before; }
                        above += simd_sum(c);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                low += pick[0] << shift;
                high = low + min(high - low, (1u << shift) - 1);
                remaining = pick[1];
            }
            return low;
        }
        kernel void index_select(device const float *scores [[buffer(0)]], device int *sel [[buffer(1)]], constant SelectArgs &a [[buffer(2)]],
                                 uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup uint list[indexListCapacity], pick[2];
            threadgroup atomic_uint hist[512], listed[1];
            threadgroup uint2 ranges[32];
            threadgroup uint4 counts[32];
            device const float *sr = scores + (ulong)t * a.pools;
            device int *out = sel + (ulong)t * a.stride;
            int pos = a.firstPosition + (int)t;
            int visible = min(a.pools, (pos + 1) / a.pool);
            int take = min(visible, a.top);
            bool partial = take < visible;
            uint lo = partial ? index_threshold(sr, visible, take, list, indexListCapacity, hist, listed, ranges, pick, tid, threads) : 0;
            // Each simdgroup takes a segment of entries in order, read a lane an entry (coalesced; a thread's own run was
            // strided across a simdgroup and ran 2x slower at 100K entries on an M2 Pro). One pass counts the segment's
            // entries above lo, its ties, and those chosen and not -inf; the ties at lo before a segment rank its own.
            uint warps = (threads + 31) / 32, warp = tid / 32, lane = tid % 32, step = min(32u, threads - warp * 32);
            int seg = (visible + (int)warps - 1) / (int)warps, sb = min(visible, (int)warp * seg), se = min(visible, sb + seg);
            uint4 own = 0;  // above, ties, above and not -inf, not -inf
            for (int i = sb + (int)lane; i < se; i += (int)step) {
                float f = sr[i]; uint u = ordered_bits(f); bool live = f != -INFINITY;
                own += uint4(u > lo ? 1 : 0, u == lo ? 1 : 0, u > lo && live ? 1 : 0, live ? 1 : 0);
            }
            own = simd_sum(own);
            if (lane == 0) counts[warp] = own;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int ties = take;
            for (uint w = 0; w < warps; ++w) ties -= (int)counts[w].x;
            // The ties at lo share its bits: all -inf (not attended) or none.
            bool tiesLive = as_type<float>(lo & 0x80000000u ? lo & 0x7FFFFFFFu : ~lo) != -INFINITY;
            uint tieBase = 0, slot = 0, tiesBefore = 0, chosenTotal = 0;
            for (uint w = 0; w < warps; ++w) {
                uint4 c = counts[w];
                if (w == warp) { tieBase = tiesBefore; slot = chosenTotal; }
                chosenTotal += !partial ? c.w : c.z + (tiesLive ? (uint)clamp(ties - (int)tiesBefore, 0, (int)c.y) : 0u);
                tiesBefore += c.y;
            }
            for (int i0 = sb; i0 < se; i0 += (int)step) {
                int i = i0 + (int)lane; bool in = i < se;
                float f = in ? sr[i] : -INFINITY; uint u = ordered_bits(f);
                if (!simd_any(in && (!partial || u >= lo))) continue;  // most steps hold no entry at or above lo
                bool tie = in && partial && u == lo;
                uint rank = tieBase + simd_prefix_exclusive_sum(tie ? 1u : 0u);
                // An entry the scores rule out entirely (-inf, as outside DeepSeek's candidate blocks) is not attended.
                bool chosen = in && f != -INFINITY && (!partial || u > lo || (tie && (int)rank < ties));
                uint at = slot + simd_prefix_exclusive_sum(chosen ? 1u : 0u);
                if (chosen) for (int m = 0; m < a.width; ++m) out[at * a.width + m] = a.offset + i * a.width + m;
                tieBase += simd_sum(tie ? 1u : 0u); slot += simd_sum(chosen ? 1u : 0u);
            }
            int filled = (int)chosenTotal * a.width;
            int tail = a.tail ? max(0, min(pos - visible * a.pool + 1, a.selected - filled)) : 0;
            for (int i = tid; i < tail; i += threads) out[filled + i] = a.offset + visible * a.pool + i;
            for (int i = filled + tail + tid; i < a.selected; i += threads) out[i] = -1;
        }

        struct RingArgs { int window; int ring; int stride; int firstPosition; };
        // DeepSeek's sliding window: the ring slots of positions pos - window + 1 ... pos (position p lives in slot p % ring),
        // -1 before the start.
        kernel void ring_select(device int *sel [[buffer(0)]], constant RingArgs &a [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.window) return;
            int pos = a.firstPosition + (int)p.y, at = pos - (a.window - 1) + (int)p.x;
            sel[(ulong)p.y * a.stride + p.x] = at >= 0 ? at % a.ring : -1;
        }

        struct RopeArgs { int dim; int rope; int vectors; int firstPosition; int positionStep; int inverse; };
        // Rotates the last `rope` values of each `dim`-long vector (`vectors` per row) as adjacent pairs (x[2i], x[2i+1])
        // by position * freq[i]; row r is at position firstPosition + r * positionStep. `inverse` rotates back (DeepSeek
        // takes the query's rotation off the attention output).
        kernel void rope_tail(device float *x [[buffer(0)]], device const float *freq [[buffer(1)]], constant RopeArgs &a [[buffer(2)]],
                              uint3 p [[thread_position_in_grid]]) {
            int pairs = a.rope / 2;
            if ((int)p.x >= pairs || (int)p.y >= a.vectors) return;
            float angle = float(a.firstPosition + (int)p.z * a.positionStep) * freq[p.x];
            float c = cos(angle), s = a.inverse ? -sin(angle) : sin(angle);
            device float *v = x + ((ulong)p.z * a.vectors + p.y) * a.dim + (a.dim - a.rope) + 2 * p.x;
            float x0 = v[0], x1 = v[1];
            v[0] = x0 * c - x1 * s; v[1] = x0 * s + x1 * c;
        }

        struct EngramArgs { int n; int streams; float eps; };
        // DeepSeek's Engram gate for one (row, stream): dot = sum(h * w * key) * rsqrt(mean h^2 + eps) * rsqrt(mean key^2 +
        // eps) / sqrt(n); gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); h += gate * value. `kv` rows hold `streams`
        // keys then the value; `w` is the per-stream weight (q_weight * k_weight).
        kernel void engram_gate(device float *x [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *w [[buffer(2)]],
                                constant EngramArgs &a [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            uint row = group / a.streams, stream = group % a.streams;
            device float *h = x + ((ulong)row * a.streams + stream) * a.n;
            device const float *key = kv + (ulong)row * (a.streams + 1) * a.n + (ulong)stream * a.n;
            device const float *value = kv + (ulong)row * (a.streams + 1) * a.n + (ulong)a.streams * a.n;
            device const float *ws = w + (ulong)stream * a.n;
            float hh = 0.0f, kk = 0.0f, d = 0.0f;
            for (int i = tid; i < a.n; i += threads) { float hv = h[i], kv0 = key[i]; hh += hv * hv; kk += kv0 * kv0; d += hv * ws[i] * kv0; }
            hh = group_sum(hh, scratch, tid, threads); kk = group_sum(kk, scratch, tid, threads); d = group_sum(d, scratch, tid, threads);
            float dot = d * rsqrt(hh / float(a.n) + a.eps) * rsqrt(kk / float(a.n) + a.eps) / sqrt(float(a.n));
            float mag = sqrt(max(fabs(dot), 1e-6f));
            float gate = 1.0f / (1.0f + exp(-(dot < 0.0f ? -mag : mag)));
            for (int i = tid; i < a.n; i += threads) h[i] += gate * value[i];
        }

        struct CandidateArgs { int entries; int blockSize; int blocks; int top; int firstPosition; int ratio; int keepStride; };
        // DeepSeek's candidate blocks (level one of its two-level top-k): per token, each block of `blockSize` compressed
        // entries scores its best visible entry; the block holding the newest visible entry is pinned in; the `top` best
        // blocks with any visible entry are kept (keep[b] = 1, else 0), ties lowest block first; threshold and ranks as
        // index_select's. Each block's best score is staged in its own keep slot (device memory, so any context length
        // fits). One threadgroup per token row: scores rows are `entries` apart, keep rows `keepStride`.
        kernel void candidate_blocks(device const float *scores [[buffer(0)]], device float *keep [[buffer(1)]], constant CandidateArgs &a [[buffer(2)]],
                                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup uint list[1], pick[2];
            threadgroup atomic_uint hist[512], listed[1];
            threadgroup uint2 ranges[32], counts[32];
            device const float *sr = scores + (ulong)t * a.entries;
            device float *kr = keep + (ulong)t * a.keepStride, *best = kr;
            int pos = a.firstPosition + (int)t, visible = min(a.entries, (pos + 1) / a.ratio);
            int last = visible > 0 ? (visible - 1) / a.blockSize : -1;
            for (int b = tid; b < a.blocks; b += threads) {
                float m = -INFINITY;
                for (int j = b * a.blockSize; j < min(visible, (b + 1) * a.blockSize); ++j) m = max(m, sr[j]);
                best[b] = b == last ? 1e30f : m;
            }
            threadgroup_barrier(mem_flags::mem_device);
            int reachable = last + 1, take = min(reachable, a.top);
            bool partial = take < reachable;
            uint lo = partial ? index_threshold(best, reachable, take, list, 0, hist, listed, ranges, pick, tid, threads) : 0;
            // Each simdgroup takes a segment of blocks in order; the ties before it rank its own.
            uint warps = (threads + 31) / 32, warp = tid / 32, lane = tid % 32, step = min(32u, threads - warp * 32);
            int seg = (reachable + (int)warps - 1) / (int)warps, sb = min(reachable, (int)warp * seg), se = min(reachable, sb + seg);
            uint2 own = 0;  // above, ties
            for (int b = sb + (int)lane; b < se; b += (int)step) { uint u = ordered_bits(best[b]); own += uint2(u > lo ? 1 : 0, u == lo ? 1 : 0); }
            own = simd_sum(own);
            if (lane == 0) counts[warp] = own;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int ties = take;
            uint tieBase = 0;
            for (uint w = 0; w < warps; ++w) { ties -= (int)counts[w].x; if (w < warp) tieBase += counts[w].y; }
            for (int b0 = sb; b0 < se; b0 += (int)step) {
                int b = b0 + (int)lane; bool in = b < se;
                float f = in ? best[b] : -INFINITY; uint u = ordered_bits(f);
                bool tie = in && partial && u == lo;
                uint rank = tieBase + simd_prefix_exclusive_sum(tie ? 1u : 0u);
                if (in) kr[b] = f > -INFINITY && (!partial || u > lo || (tie && (int)rank < ties)) ? 1.0f : 0.0f;
                tieBase += simd_sum(tie ? 1u : 0u);
            }
            for (int b = reachable + (int)tid; b < a.blocks; b += threads) kr[b] = 0.0f;
        }
        struct BlockMaskArgs { int entries; int blockSize; int blocks; int keepStride; };
        // Level two: scores outside the kept blocks become -inf (row p.y; keep rows `keepStride` apart).
        kernel void apply_block_mask(device float *scores [[buffer(0)]], device const float *keep [[buffer(1)]], constant BlockMaskArgs &a [[buffer(2)]],
                                     uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.entries) return;
            if (keep[(ulong)p.y * a.keepStride + p.x / a.blockSize] == 0.0f) scores[(ulong)p.y * a.entries + p.x] = -INFINITY;
        }

        // NemoChonk (llama.cpp's nemochonk graph). Its residual is `streams` rows of n ([row][stream][n]) mixed by fixed weights.
        struct ReluSqrArgs { int n; float limit; };
        // Squared ReLU in place, after limit * tanh(x / limit) when limit > 0 (llama.cpp's relu_clamp).
        kernel void relu_sqr(device float *x [[buffer(0)]], constant ReluSqrArgs &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if ((int)i >= a.n) return;
            float v = x[i];
            if (a.limit > 0.0f) v = a.limit * tanh(v / a.limit);
            v = max(v, 0.0f);
            x[i] = v * v;
        }
        struct StreamArgs { int n; int rows; int streams; float w[16]; float u[4]; };
        // out[t] = sum_s w[s] x[t][s] (a block's read of the streams).
        kernel void nc_hc_read(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant StreamArgs &a [[buffer(2)]],
                               uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            device const float *xr = x + (ulong)p.y * a.streams * a.n + p.x;
            float acc = 0.0f;
            for (int s = 0; s < a.streams; ++s) acc += a.w[s] * xr[(ulong)s * a.n];
            out[(ulong)p.y * a.n + p.x] = acc;
        }
        struct ReadNormArgs { int n; int streams; int twice; int writes; float eps; float w[4]; float w2[4]; float mix[16]; float u[4]; };
        // nc_hc_read then rms_norm (with its weight) of each row in one dispatch, one threadgroup a row of rms_norm's size,
        // the same expressions in the same order, so the same bits. With `twice`, a second read and norm into out2; with
        // `writes`, nc_hc_write of update y into the row's streams first (the read takes the values it stores).
        kernel void nc_hc_read_norm(device float *x [[buffer(0)]], device const float *nw [[buffer(1)]], device float *out [[buffer(2)]],
                                    device const float *nw2 [[buffer(3)]], device float *out2 [[buffer(4)]], device const float *y [[buffer(5)]],
                                    constant ReadNormArgs &a [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            device float *xr = x + (ulong)row * a.streams * a.n;
            device float *o1 = out + (ulong)row * a.n, *o2 = out2 + (ulong)row * a.n;
            float s1 = 0.0f, s2 = 0.0f;
            for (int i = tid; i < a.n; i += threads) {
                float cur[4];
                if (a.writes) {
                    float old[4];
                    for (int s = 0; s < a.streams; ++s) old[s] = xr[(ulong)s * a.n + i];
                    float v = y[(ulong)row * a.n + i];
                    for (int o = 0; o < a.streams; ++o) {
                        float acc = 0.0f;
                        for (int s = 0; s < a.streams; ++s) acc += a.mix[o * a.streams + s] * old[s];
                        cur[o] = acc + a.u[o] * v;
                        xr[(ulong)o * a.n + i] = cur[o];
                    }
                } else {
                    for (int s = 0; s < a.streams; ++s) cur[s] = xr[(ulong)s * a.n + i];
                }
                float acc = 0.0f;
                for (int s = 0; s < a.streams; ++s) acc += a.w[s] * cur[s];
                o1[i] = acc;
                s1 += acc * acc;
                if (a.twice) {
                    float acc2 = 0.0f;
                    for (int s = 0; s < a.streams; ++s) acc2 += a.w2[s] * cur[s];
                    o2[i] = acc2;
                    s2 += acc2 * acc2;
                }
            }
            float scale = rsqrt(group_sum(s1, scratch, tid, threads) / float(a.n) + a.eps);
            float scale2 = a.twice ? rsqrt(group_sum(s2, scratch, tid, threads) / float(a.n) + a.eps) : 0.0f;
            for (int i = tid; i < a.n; i += threads) {
                o1[i] = o1[i] * scale * nw[i];
                if (a.twice) o2[i] = o2[i] * scale2 * nw2[i];
            }
        }
        // x[t][o] = sum_s w[o * streams + s] x[t][s] + u[o] y[t] in place (a block's write: the mix, then its output).
        kernel void nc_hc_write(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], constant StreamArgs &a [[buffer(2)]],
                                uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            device float *xr = x + (ulong)p.y * a.streams * a.n + p.x;
            float old[4];
            for (int s = 0; s < a.streams; ++s) old[s] = xr[(ulong)s * a.n];
            float v = y[(ulong)p.y * a.n + p.x];
            for (int o = 0; o < a.streams; ++o) {
                float acc = 0.0f;
                for (int s = 0; s < a.streams; ++s) acc += a.w[o * a.streams + s] * old[s];
                xr[(ulong)o * a.n] = acc + a.u[o] * v;
            }
        }
        // x[t][s] = e[t] for every stream (the embedding starts each one).
        kernel void nc_hc_init(device const float *e [[buffer(0)]], device float *x [[buffer(1)]], constant StreamArgs &a [[buffer(2)]],
                               uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.n || (int)p.y >= a.rows) return;
            float v = e[(ulong)p.y * a.n + p.x];
            for (int s = 0; s < a.streams; ++s) x[((ulong)p.y * a.streams + s) * a.n + p.x] = v;
        }
        struct AddArgs { int n; };
        // y[i] += x[i].
        kernel void nc_add(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant AddArgs &a [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) y[i] += x[i];
        }
        struct DecayArgs { int heads; int count; float decayMin; };
        // The recurrent layer's decay g = softplus(alpha + dt_bias) * a (a = ssm_a, negative), clamped to [decayMin, 0] when
        // decayMin < 0; written over alpha ([row][head]).
        kernel void nc_gdp_decay(device float *g [[buffer(0)]], device const float *dt [[buffer(1)]], device const float *A [[buffer(2)]],
                                 constant DecayArgs &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
            if ((int)i >= a.count) return;
            int h = (int)i % a.heads;
            float v = g[i] + dt[h];
            float r = (v > 20.0f ? v : log(1.0f + exp(v))) * A[h];
            if (a.decayMin < 0.0f) r = clamp(r, a.decayMin, 0.0f);
            g[i] = r;
        }
        struct GDPArgs { int heads; int tokens; int steps; int vdim; float scale; };
        // NemoChonk's gated delta rule: `steps` updates a token (keys and values [row][step][head][dim], beta
        // [row][step][head]), the decay exp(g) on the first and the query read on the last (o = scale S q). The state is
        // [head][value j][key i] (dim 128 keys); one threadgroup of 256 threads per (head, 32 value rows), thread
        // (j, part) holding S[j][16 part ..< 16 part + 16], as kda_scan.
        // nc_gdp_scan's body up to the state's write, `NC_GDP_SCAN_WRITE`; `KEEP` runs after each token's updates
        // (nc_gdp_scan_keep: the state written for that row).
        // `STAGED`: a token's keys and query are loaded at once (two barriers a token, not two a step); the same arithmetic.
        #define NC_GDP_SCAN_BODY(STAGED, KEEP) \
            const int D = 128; \
            threadgroup float kq[4 * D]; \
            int blocks = a.vdim / 32; \
            uint head = group / blocks, j = (group % blocks) * 32 + tid / 8, part = tid % 8; \
            device float *S = state + (ulong)head * a.vdim * D; \
            float s[16]; \
            for (int r = 0; r < 16; ++r) s[r] = S[j * D + part * 16 + r]; \
            for (int t = 0; t < a.tokens; ++t) { \
                float decay = exp(g[(ulong)t * a.heads + head]); \
                if (STAGED) { \
                    for (int at = tid; at < (a.steps + 1) * D; at += 256) { \
                        int st = at / D, i = at % D; \
                        kq[at] = st < a.steps ? k[(((ulong)t * a.steps + st) * a.heads + head) * D + i] \
                                              : q[((ulong)t * a.heads + head) * D + i]; \
                    } \
                    threadgroup_barrier(mem_flags::mem_threadgroup); \
                } \
                threadgroup const float *kQ = kq + (STAGED ? a.steps * D : D); \
                for (int st = 0; st < a.steps; ++st) { \
                    ulong row = (ulong)t * a.steps + st; \
                    bool last = st == a.steps - 1; \
                    if (!STAGED) { \
                        if (tid < D) { \
                            kq[tid] = k[(row * a.heads + head) * D + tid]; \
                            if (last) kq[D + tid] = q[((ulong)t * a.heads + head) * D + tid]; \
                        } \
                        threadgroup_barrier(mem_flags::mem_threadgroup); \
                    } \
                    threadgroup const float *kK = kq + (STAGED ? st * D : 0); \
                    float b = beta[row * a.heads + head]; \
                    float f = st == 0 ? decay : 1.0f; \
                    float mem = 0.0f; \
                    for (int r = 0; r < 16; ++r) { int i = part * 16 + r; s[r] *= f; mem += s[r] * kK[i]; } \
                    mem += simd_shuffle_xor(mem, 1); mem += simd_shuffle_xor(mem, 2); mem += simd_shuffle_xor(mem, 4); \
                    float delta = (v[(row * a.heads + head) * a.vdim + j] - mem) * b; \
                    float o = 0.0f; \
                    for (int r = 0; r < 16; ++r) { int i = part * 16 + r; s[r] += kK[i] * delta; o += s[r] * kQ[i]; } \
                    if (last) { \
                        o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2); o += simd_shuffle_xor(o, 4); \
                        if (part == 0) out[((ulong)t * a.heads + head) * a.vdim + j] = o * a.scale; \
                    } \
                    if (!STAGED) threadgroup_barrier(mem_flags::mem_threadgroup); \
                } \
                KEEP \
                if (STAGED) threadgroup_barrier(mem_flags::mem_threadgroup); \
            }
        #define NC_GDP_SCAN_WRITE for (int r = 0; r < 16; ++r) S[j * D + part * 16 + r] = s[r];
        #define NC_GDP_SCAN_ARGS device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], device const float *v [[buffer(2)]], \
            device const float *g [[buffer(3)]], device const float *beta [[buffer(4)]], device float *state [[buffer(5)]], \
            device float *out [[buffer(6)]]
        // Staged when a token's keys and query fit (`steps` up to 3).
        kernel void nc_gdp_scan(NC_GDP_SCAN_ARGS, constant GDPArgs &a [[buffer(7)]],
                                uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
            NC_GDP_SCAN_BODY(true, )
            NC_GDP_SCAN_WRITE
        }
        // nc_gdp_scan a step at a time, as before staging: only to compare with it.
        kernel void nc_gdp_scan_unstaged(NC_GDP_SCAN_ARGS, constant GDPArgs &a [[buffer(7)]],
                                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
            NC_GDP_SCAN_BODY(false, )
            NC_GDP_SCAN_WRITE
        }
        struct GDPKeepArgs { int heads; int tokens; int steps; int vdim; int keepStride; float scale; };
        // nc_gdp_scan that also writes the state after each token t to keep + t * keepStride (a speculative verify step's
        // rows, so a rejected suffix rolls back to any row) and leaves `state` as it was: the same arithmetic.
        kernel void nc_gdp_scan_keep(NC_GDP_SCAN_ARGS, device float *keep [[buffer(7)]], constant GDPKeepArgs &a [[buffer(8)]],
                                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
            NC_GDP_SCAN_BODY(true, for (int r = 0; r < 16; ++r) keep[(ulong)t * a.keepStride + (ulong)head * a.vdim * D + j * D + part * 16 + r] = s[r];)
        }
        struct GDPOutArgs { int dim; int heads; float eps; };
        // The recurrent layer's output: o * silu(gate), RMSNorm over each head's `dim` values, times the per-channel weight
        // (one threadgroup per (row, head)); written over o.
        kernel void nc_gdp_out(device float *o [[buffer(0)]], device const float *gate [[buffer(1)]], device const float *w [[buffer(2)]],
                               constant GDPOutArgs &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
            threadgroup float scratch[32];
            ulong base = (ulong)row * a.dim;
            int head = (int)row % a.heads;
            float s = 0.0f;
            for (int i = tid; i < a.dim; i += threads) {
                float gv = gate[base + i], v = o[base + i] * gv / (1.0f + exp(-gv));
                o[base + i] = v;
                s += v * v;
            }
            float scale = rsqrt(group_sum(s, scratch, tid, threads) / float(a.dim) + a.eps);
            for (int i = tid; i < a.dim; i += threads) o[base + i] *= scale * w[head * a.dim + i];
        }

        // NemoChonk's per-position state in half (`state_precision f16`): rows written as half (round to nearest even),
        // and the attention and indexer kernels above with each cached value widened to float as it is loaded; every
        // other step is theirs, in float, in the same order.
        struct HalfArgs { int n; };
        kernel void floats_to_half(device const float *x [[buffer(0)]], device half *y [[buffer(1)]], constant HalfArgs &a [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
            if ((int)i < a.n) y[i] = half(x[i]);
        }
        inline device const half *attend_row(device const half *kv, device const half *kv2, int row, int split, int dim) {
            return row < split ? kv + (ulong)row * dim : kv2 + (ulong)(row - split) * dim;
        }
        kernel void attend_scores_f16(device const float *q [[buffer(0)]], device const half *kv [[buffer(1)]], device const half *kv2 [[buffer(2)]],
                                      device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                      uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.selected) return;
            ulong t = p.y;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { for (int h = 0; h < a.heads; ++h) scores[(t * a.heads + h) * a.selected + p.x] = -INFINITY; return; }
            float acc[64];
            for (int h = 0; h < a.heads; ++h) acc[h] = 0.0f;
            device const half4 *kk = (device const half4 *)attend_row(kv, kv2, row, a.split, a.dim);
            device const float *qt = q + t * a.qStride;
            for (int i = 0; i < a.dim / 4; ++i) {
                float4 k4 = float4(kk[i]);
                for (int h = 0; h < a.heads; ++h) acc[h] += dot(((device const float4 *)(qt + (ulong)h * a.qHeadStride))[i], k4);
            }
            for (int h = 0; h < a.heads; ++h) scores[(t * a.heads + h) * a.selected + p.x] = acc[h] * a.scale;
        }
        kernel void attend_scores_heads_f16(device const float *q [[buffer(0)]], device const half *kv [[buffer(1)]], device const half *kv2 [[buffer(2)]],
                                            device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                            uint3 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.selected || (int)p.z >= a.heads) return;
            ulong t = p.y, h = p.z;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { scores[(t * a.heads + h) * a.selected + p.x] = -INFINITY; return; }
            float acc = 0.0f;
            device const half4 *kk = (device const half4 *)attend_row(kv, kv2, row, a.split, a.dim);
            device const float4 *qh = (device const float4 *)(q + t * a.qStride + h * a.qHeadStride);
            for (int i = 0; i < a.dim / 4; ++i) acc += dot(qh[i], float4(kk[i]));
            scores[(t * a.heads + h) * a.selected + p.x] = acc * a.scale;
        }
        kernel void attend_scores_heads8_f16(device const float *q [[buffer(0)]], device const half *kv [[buffer(1)]], device const half *kv2 [[buffer(2)]],
                                             device const int *sel [[buffer(3)]], device float *scores [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                             uint3 p [[thread_position_in_grid]]) {
            int h0 = (int)p.z * 8;
            if ((int)p.x >= a.selected || h0 + 8 > a.heads) return;
            ulong t = p.y;
            int row = sel[t * a.selected + p.x];
            if (row < 0) { for (int g = 0; g < 8; ++g) scores[(t * a.heads + h0 + g) * a.selected + p.x] = -INFINITY; return; }
            float acc[8];
            for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
            device const half4 *kk = (device const half4 *)attend_row(kv, kv2, row, a.split, a.dim);
            for (int i = 0; i < a.dim / 4; ++i) {
                float4 k4 = float4(kk[i]);
                for (int g = 0; g < 8; ++g) acc[g] += dot(((device const float4 *)(q + t * a.qStride + (ulong)(h0 + g) * a.qHeadStride))[i], k4);
            }
            for (int g = 0; g < 8; ++g) scores[(t * a.heads + h0 + g) * a.selected + p.x] = acc[g] * a.scale;
        }
        kernel void attend_values_f16(device const float *p [[buffer(0)]], device const half *kv [[buffer(1)]], device const half *kv2 [[buffer(2)]],
                                      device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                      uint2 i [[thread_position_in_grid]]) {
            if ((int)i.x >= a.dim) return;
            ulong t = i.y;
            device const int *sr = sel + t * a.selected;
            device const float *pt = p + t * a.heads * a.selected;
            float acc[64];
            for (int h = 0; h < a.heads; ++h) acc[h] = 0.0f;
            for (int j = 0; j < a.selected; ++j) {
                int row = sr[j];
                if (row < 0) continue;
                float v = float(attend_row(kv, kv2, row, a.split, a.dim)[i.x]);
                for (int h = 0; h < a.heads; ++h) acc[h] += pt[(ulong)h * a.selected + j] * v;
            }
            for (int h = 0; h < a.heads; ++h) out[t * a.outStride + (ulong)h * a.outHeadStride + i.x] = acc[h];
        }
        kernel void attend_values_heads_f16(device const float *p [[buffer(0)]], device const half *kv [[buffer(1)]], device const half *kv2 [[buffer(2)]],
                                            device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                            uint3 i [[thread_position_in_grid]]) {
            if ((int)i.x >= a.dim || (int)i.z >= a.heads) return;
            ulong t = i.y, h = i.z;
            device const int *sr = sel + t * a.selected;
            device const float *ph = p + (t * a.heads + h) * a.selected;
            float acc = 0.0f;
            for (int j = 0; j < a.selected; ++j) {
                int row = sr[j];
                if (row < 0) continue;
                acc += ph[j] * float(attend_row(kv, kv2, row, a.split, a.dim)[i.x]);
            }
            out[t * a.outStride + h * a.outHeadStride + i.x] = acc;
        }
        kernel void attend_values_heads8_f16(device const float *p [[buffer(0)]], device const half *kv [[buffer(1)]], device const half *kv2 [[buffer(2)]],
                                             device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                             uint3 i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                                             uint3 size [[threads_per_threadgroup]]) {
            threadgroup int rows[64];
            threadgroup float probs[8][64];
            int h0 = (int)i.z * 8;
            if (h0 + 8 > a.heads) return;  // the whole threadgroup
            bool live = (int)i.x * 4 < a.dim;
            ulong t = i.y;
            device const int *sr = sel + t * a.selected;
            device const float *pt = p + (t * a.heads + h0) * a.selected;
            float4 acc[8];
            for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
            for (int j0 = 0; j0 < a.selected; j0 += 64) {
                int n = min(64, a.selected - j0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int l = (int)lane; l < n; l += (int)size.x) {
                    rows[l] = sr[j0 + l];
                    for (int g = 0; g < 8; ++g) probs[g][l] = pt[(ulong)g * a.selected + j0 + l];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!live) continue;
                for (int j = 0; j < n; ++j) {
                    int row = rows[j];
                    if (row < 0) continue;
                    float4 v = float4(((device const half4 *)attend_row(kv, kv2, row, a.split, a.dim))[i.x]);
                    for (int g = 0; g < 8; ++g) acc[g] += probs[g][j] * v;
                }
            }
            if (!live) return;
            for (int g = 0; g < 8; ++g) {
                device float *o = out + t * a.outStride + (ulong)(h0 + g) * a.outHeadStride + i.x * 4;
                o[0] = acc[g].x;
                o[1] = acc[g].y;
                o[2] = acc[g].z;
                o[3] = acc[g].w;
            }
        }
        kernel void index_scores_f16(device const float *q [[buffer(0)]], device const half *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                     device float *scores [[buffer(3)]], constant IndexArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
            if ((int)p.x >= a.pools) return;
            ulong t = p.y; int pos = a.firstPosition + (int)t;
            float s = -INFINITY;
            if ((int(p.x) + 1) * a.pool - 1 <= pos) {
                s = 0.0f;
                device const half4 *k = (device const half4 *)(pooled + (ulong)p.x * a.dim);
                device const float4 *qt = (device const float4 *)(q + t * a.heads * a.dim);
                int n4 = a.dim / 4, h = 0;
                for (; h + 8 <= a.heads; h += 8) {
                    float4 acc[8];
                    for (int g = 0; g < 8; ++g) acc[g] = 0.0f;
                    for (int i = 0; i < n4; ++i) {
                        float4 k4 = float4(k[i]);
                        for (int g = 0; g < 8; ++g) acc[g] += qt[(h + g) * n4 + i] * k4;
                    }
                    for (int g = 0; g < 8; ++g) s += w[t * a.heads + h + g] * max(acc[g].x + acc[g].y + acc[g].z + acc[g].w, 0.0f);
                }
                for (; h < a.heads; ++h) {
                    float4 acc = 0.0f;
                    for (int i = 0; i < n4; ++i) acc += qt[h * n4 + i] * float4(k[i]);
                    s += w[t * a.heads + h] * max(acc.x + acc.y + acc.z + acc.w, 0.0f);
                }
            }
            scores[t * a.pools + p.x] = s;
        }
        kernel void index_scores_tiled4_f16(device const float *q [[buffer(0)]], device const half *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                            device float *scores [[buffer(3)]], constant IndexTileArgs &a [[buffer(4)]],
                                            uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            threadgroup float4 qs[16][4][8];
            threadgroup float4 ks[32][9];
            int t0 = (int)tile.x * 16, p0 = (int)tile.y * 32, r = (int)tid / 16, c = (int)tid % 16, n4 = a.dim / 4;
            int lastPos = a.firstPosition + min(t0 + 16, a.rows) - 1;
            bool any = (p0 + 1) * a.pool - 1 <= lastPos;
            float4 acc[2][4];
            for (int j = 0; j < 2; ++j) for (int h = 0; h < 4; ++h) acc[j][h] = 0.0f;
            if (any) {
                device const float4 *q4 = (device const float4 *)q;
                device const half4 *k4 = (device const half4 *)pooled;
                int kp = (int)tid / 8, ki = (int)tid % 8, p = p0 + kp;
                for (int d = 0; d < n4; d += 8) {
                    for (int x = (int)tid; x < 512; x += 256) {
                        int qr = x / 32, qh = x / 8 % 4, qi = x % 8, t = t0 + qr;
                        qs[qr][qh][qi] = t < a.rows ? q4[(ulong)(t * 4 + qh) * n4 + d + qi] : 0.0f;
                    }
                    ks[kp][ki] = p < a.pools ? float4(k4[(ulong)p * n4 + d + ki]) : 0.0f;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = 0; i < 8; ++i) {
                        float4 qv[4];
                        for (int h = 0; h < 4; ++h) qv[h] = qs[r][h][i];
                        for (int j = 0; j < 2; ++j) {
                            float4 kv = ks[c + 16 * j][i];
                            for (int h = 0; h < 4; ++h) acc[j][h] += qv[h] * kv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            int t = t0 + r;
            if (t >= a.rows) return;
            int pos = a.firstPosition + t;
            for (int j = 0; j < 2; ++j) {
                int p = p0 + c + 16 * j;
                if (p >= a.pools) break;
                float s = -INFINITY;
                if ((p + 1) * a.pool - 1 <= pos) {
                    s = 0.0f;
                    for (int h = 0; h < 4; ++h) s += w[t * 4 + h] * max(acc[j][h].x + acc[j][h].y + acc[j][h].z + acc[j][h].w, 0.0f);
                }
                scores[(ulong)t * a.pools + p] = s;
            }
        }
        // attend_values_heads8 for few token rows (decode): a threadgroup of 256 threads takes eight heads and eight value
        // columns of four channels (x: channels 32x ..< 32x + 32), and stages 128 selected rows at a time, so it waits for memory
        // once a block and not once a row, and one token row fills dim / 32 x heads / 8 threadgroups. Each sum is over the
        // same terms in the same order (bitwise the same): a slot without a row adds 0.
        kernel void attend_values_blocks(device const float *p [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *kv2 [[buffer(2)]],
                                         device const int *sel [[buffer(3)]], device float *out [[buffer(4)]], constant AttendArgs &a [[buffer(5)]],
                                         uint3 i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
            threadgroup float4 rows[128][8];
            threadgroup float probs[8][128];
            int h0 = (int)i.z * 8, c0 = (int)i.x * 8, g = (int)tid / 8, c = (int)tid % 8;
            if (h0 + 8 > a.heads) return;  // the whole threadgroup
            ulong t = i.y;
            device const int *sr = sel + t * a.selected;
            device const float *pt = p + (t * a.heads + h0) * a.selected;
            float4 acc = 0.0f;
            for (int j0 = 0; j0 < a.selected; j0 += 128) {
                for (int x = (int)tid; x < 1024; x += 256) {
                    int j = j0 + x / 8, column = c0 + x % 8, row = j < a.selected ? sr[j] : -1;
                    rows[x / 8][x % 8] = row >= 0 && column * 4 < a.dim
                        ? ((device const float4 *)attend_row(kv, kv2, row, a.split, a.dim))[column] : float4(0.0f);
                    int l = j0 + x % 128;
                    probs[x / 128][x % 128] = l < a.selected ? pt[(ulong)(x / 128) * a.selected + l] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (g < 8)
                    for (int l = 0; l < 128; ++l) acc += probs[g][l] * rows[l][c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (g < 8 && (c0 + c) * 4 < a.dim) ((device float4 *)(out + t * a.outStride + (ulong)(h0 + g) * a.outHeadStride))[c0 + c] = acc;
        }
        """#
}
