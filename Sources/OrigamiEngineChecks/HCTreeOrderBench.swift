import Foundation
import Metal
import OrigamiEngine

/// W17 (pricing only, never a default): `engine-checks --bench-qwen hc-tree` times the decode HC row's fused down
/// (10,240 → 320) and up (320 → 10,240 with the sigmoid/sum4 epilogue) against prototypes that keep the same weights
/// and epilogue but sum in a tree order (float4 dots on pre-scaled activations, per-lane accumulators, simd_sum and
/// shuffle trees). Their outputs are not the exact kernels' bits; the bench prints how far they are, and the speed-up.
extension QwenBench {
    static let treeSource = #"""
        // ---- W17 prototype: HC down/up summed in a tree order (NOT bitwise) ------------------------------------
        // Activations pre-scaled by 1, 1/16, 1/256, 1/4096 against nibbles masked in place (x * 16^t * q is exact).
        inline float4 hct_scaled(float4 x) { return x * float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f); }
        // The reference's bias sum of four activations, rounded to BF16 as it rounds them (qmv_pinned_reference).
        inline float hct_bias4(float4 t) { return round_bf16(round_bf16(round_bf16(t.x + t.y) + t.z) + t.w); }
        inline float hct_dot8(uint w, float4 a, float4 b) {
            const uint lo = w & 0xffffu, hi = w >> 16;
            const float4 qa = float4(float(lo & 0x000fu), float(lo & 0x00f0u), float(lo & 0x0f00u), float(lo & 0xf000u));
            const float4 qb = float4(float(hi & 0x000fu), float(hi & 0x00f0u), float(hi & 0x0f00u), float(hi & 0xf000u));
            return dot(a, qa) + dot(b, qb);
        }
        // Down: a threadgroup of S SIMD groups owns shape[0] = R <= 4 rows; SIMD group s takes K slice s of S, lane L
        // 16 values a step; per-row accumulators, one simd_sum each, then a simd_sum over the S partials.
        kernel void hct_down(device const ushort *x [[buffer(0)]], device const uint *words [[buffer(1)]],
            device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
            constant uint *shape [[buffer(4)]], device float *out [[buffer(5)]],
            device ushort *activation [[buffer(6)]], device const ushort *table [[buffer(7)]],
            uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
            const uint R = shape[0];
            const uint steps = SHAPE_WIDE / 512 / groups;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint step = 0; step < steps; ++step) {
                const uint lo = (sg * steps + step) * 512 + lane * 16;
                device const uint4 *xv = (device const uint4 *)(x + lo);
                float v[16];
                hcd_unpack8(xv[0], v); hcd_unpack8(xv[1], v + 8);
                float4 a[4];
                float b[4];
                for (uint q = 0; q < 4; ++q) {
                    const float4 t = float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
                    b[q] = hct_bias4(t);
                    a[q] = hct_scaled(t);
                }
                const float xs = (b[0] + b[1]) + (b[2] + b[3]);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 4; ++r) {
                    if (r >= R) break;
                    const uint row = tg * R + r;
                    const uint2 w = *((device const uint2 *)(words + row * (SHAPE_WIDE / 8) + lo / 8));
                    const uint g = row * (SHAPE_WIDE / QGROUP) + lo / QGROUP;
                    const float qd = hct_dot8(w.x, a[0], a[1]) + hct_dot8(w.y, a[2], a[3]);
                    acc[r] = fma(from_bf16(scales[g]), qd, fma(from_bf16(biases[g]), xs, acc[r]));
                }
            }
            threadgroup float partials[32 * 4];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                if (r >= R) break;
                const float s = simd_sum(acc[r]);
                if (lane == 0) partials[sg * 4 + r] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0) return;
            for (uint r = 0; r < R; ++r) {
                const float total = simd_sum(lane < groups ? partials[lane * 4 + r] : 0.0f);
                if (lane == 0) {
                    const uint row = tg * R + r;
                    const float value = round_bf16(total);
                    out[row] = value;
                    activation[row] = table[hc_decode_key(value)];
                }
            }
        }
        // Up: a SIMD group owns 2 mixed columns x 4 branches x 4 lanes a row (lane L: column L / 16, branch (L / 4) % 4,
        // a quarter of the row's words); activations staged once per threadgroup; two shuffle adds; lane 0 of each
        // column's 16 runs hcd_up_mix_v2's verbatim epilogue.
        kernel void hct_up(device const ushort *x [[buffer(0)]], device const uint *words [[buffer(1)]],
            device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
            constant uint *shape [[buffer(4)]], device float *rawUp [[buffer(5)]],
            device const float *norm [[buffer(6)]], device const ushort *sigmoid [[buffer(7)]],
            device float *mixed [[buffer(8)]], device float *captured [[buffer(9)]],
            device atomic_uint *exceptions [[buffer(10)]], device ushort *mixedBF16 [[buffer(11)]],
            uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
            uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
            threadgroup float4 xs[SHAPE_LOW_RANK / 4];
            threadgroup float xsum[SHAPE_LOW_RANK / 8];
            for (uint w = sg * 32 + lane; w < SHAPE_LOW_RANK / 8; w += groups * 32) {
                float v[8];
                hcd_unpack8(((device const uint4 *)x)[w], v);
                const float4 a = float4(v[0], v[1], v[2], v[3]), b = float4(v[4], v[5], v[6], v[7]);
                xs[2 * w] = hct_scaled(a);
                xs[2 * w + 1] = hct_scaled(b);
                xsum[w] = hct_bias4(a) + hct_bias4(b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint column = (tg * groups + sg) * 2 + lane / 16;
            const uint branch = (lane / 4) % 4, part = lane % 4;
            const uint row = branch * SHAPE_HIDDEN + column;
            const uint per = SHAPE_LOW_RANK / 32;
            float acc = 0.0f;
            if (column < SHAPE_HIDDEN) {
                for (uint i = 0; i < per; ++i) {
                    const uint w = part * per + i;
                    const uint g = row * (SHAPE_LOW_RANK / QGROUP) + w * 8 / QGROUP;
                    const float qd = hct_dot8(words[row * (SHAPE_LOW_RANK / 8) + w], xs[2 * w], xs[2 * w + 1]);
                    acc = fma(from_bf16(scales[g]), qd, fma(from_bf16(biases[g]), xsum[w], acc));
                }
            }
            acc += simd_shuffle_xor(acc, 1);
            acc += simd_shuffle_xor(acc, 2);
            const float up = round_bf16(acc);
            float mine[4];
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 4; ++b) mine[b] = simd_shuffle(up, (lane & 16u) + b * 4);
            if ((lane & 15u) != 0 || column >= SHAPE_HIDDEN) return;
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 4; ++b) rawUp[b * SHAPE_HIDDEN + column] = mine[b];
            const uint index = column;
            const uint token = index / SHAPE_HIDDEN;
            float sum = 0.0f;
            bool repair = false;
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 4; ++b) {
                const uint source = token * SHAPE_WIDE + b * SHAPE_HIDDEN + column;
                const uint key = as_type<uint>(hcd_bf16(mine[b])) >> 16;
                const float weight = as_type<float>(uint(sigmoid[key]) << 16);
                if (shape[0]) captured[source] = weight;
                const uint a = as_type<uint>(weight) & 0x7fffffffu, c0 = as_type<uint>(norm[source]) & 0x7fffffffu;
                const uint ea = a >> 23, eb = c0 >> 23;
                repair |= ea == 255 || eb == 255 || (a != 0 && c0 != 0 && (ea == 0 || eb == 0 || ea + eb <= 128));
                const float product = hcd_bf16(weight * norm[source]);
                const uint c = as_type<uint>(sum) & 0x7fffffffu, d = as_type<uint>(product) & 0x7fffffffu;
                const uint ec = c >> 23, ed = d >> 23;
                repair |= c != 0 && d != 0 && (ec == 0 || ed == 0 || max(ec, ed) <= 7);
                sum = hcd_bf16(sum + product);
                repair |= ((as_type<uint>(sum) >> 23) & 255u) == 255;
            }
            const uint absolute = as_type<uint>(sum) & 0x7fffffffu;
            repair |= absolute != 0 && (absolute >> 23) <= 2;
            const float value = hcd_bf16(sum / 4.0f);
            mixed[index] = value;
            if (repair) atomic_fetch_or_explicit(&exceptions[index >> 5], 1u << (index & 31), memory_order_relaxed);
            if (shape[1]) mixedBF16[index] = hc_decode_key(value);
        }
        """#

    static func hcTreeBench() throws {
        let f = try fixture()
        let (device, queue) = (f.device, f.queue)
        let (wide, rank, hidden) = (ModelLayout.shape.wide, ModelLayout.shape.lowRank, ModelLayout.shape.hidden)
        guard rank == 320, wide % 512 == 0 else { throw EngineError("hc-tree is written for a low rank of 320") }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        let library = try device.makeLibrary(source: HCDecodeFusionKernels.librarySource + treeSource, options: options)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw EngineError("Missing kernel " + name) }
            return try device.makeComputePipelineState(function: function)
        }
        let (exactDown, exactUp, treeDown, treeUp) = try (
            pipeline("hcd_down_act_v2"), pipeline("hcd_up_mix_v2"), pipeline("hct_down"), pipeline("hct_up")
        )
        let xDown = try constant(device, count: wide) { BF16.encode(Float($0 % 97) / 48 - 1) }
        let down = try projection(device, width: wide, outputs: rank, seed: 17)
        let up = try projection(device, width: rank, outputs: wide, seed: 29)
        let activationTable = try constant(device, count: 65_536) { UInt16($0) }  // the identity on BF16 bits
        let sigmoidTable = try constant(device, count: 65_536) { _ in BF16.encode(0.5) }
        let norm = try floats(device, count: wide) { Float($0 % 13) / 16 - 0.375 }
        struct Outputs { let down: MTLBuffer, activation: MTLBuffer, rawUp: MTLBuffer, mixed: MTLBuffer, flags: MTLBuffer, bf16: MTLBuffer }
        func outputs() throws -> Outputs {
            try Outputs(
                down: zeroed(device, rank * 4), activation: zeroed(device, rank * 2), rawUp: zeroed(device, wide * 4),
                mixed: zeroed(device, hidden * 4), flags: zeroed(device, hidden / 8), bf16: zeroed(device, hidden * 2))
        }
        let (exact, tree) = (try outputs(), try outputs())
        func encodeDown(_ c: MTLCommandBuffer, _ p: MTLComputePipelineState, _ o: Outputs, rows: Int, simdGroups: Int) throws {
            guard let e = c.makeComputeCommandEncoder() else { throw EngineError("Bench encoder unavailable") }
            e.setComputePipelineState(p)
            for (i, b) in [xDown, down.words, down.scales, down.biases].enumerated() { e.setBuffer(b, offset: 0, index: i) }
            var shape = UInt32(rows)
            e.setBytes(&shape, length: 4, index: 4)
            for (i, b) in [o.down, o.activation, activationTable].enumerated() { e.setBuffer(b, offset: 0, index: 5 + i) }
            e.dispatchThreadgroups(
                MTLSize(width: rank / rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
            e.endEncoding()
        }
        func encodeUp(
            _ c: MTLCommandBuffer, _ p: MTLComputePipelineState, _ o: Outputs, input: MTLBuffer, columnsPerGroup: Int, simdGroups: Int
        ) throws {
            guard let e = c.makeComputeCommandEncoder() else { throw EngineError("Bench encoder unavailable") }
            e.setComputePipelineState(p)
            for (i, b) in [input, up.words, up.scales, up.biases].enumerated() { e.setBuffer(b, offset: 0, index: i) }
            let shape: [UInt32] = [0, 1, 8]
            shape.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 4) }
            for (i, b) in [o.rawUp, norm, sigmoidTable, o.mixed, o.mixed, o.flags, o.bf16].enumerated() {
                e.setBuffer(b, offset: 0, index: 5 + i)
            }
            e.dispatchThreadgroups(
                MTLSize(width: (hidden + columnsPerGroup - 1) / columnsPerGroup, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * simdGroups, height: 1, depth: 1))
            e.endEncoding()
        }
        // The engine's geometry for the exact kernels (HCDecodeFusionKernels: 4 rows x 20 SIMD groups; 8 columns x 4).
        let exactDownRun = { (c: MTLCommandBuffer, _: Int) in try encodeDown(c, exactDown, exact, rows: 4, simdGroups: wide / 512) }
        let exactUpRun = { (c: MTLCommandBuffer, _: Int) in
            try encodeUp(c, exactUp, exact, input: exact.activation, columnsPerGroup: 32, simdGroups: 4)
        }
        // One pass of each for the distance from exact; the tree up reads the exact down's activation, so both ups
        // compare on the same input.
        guard let check = queue.makeCommandBuffer() else { throw EngineError("Bench command unavailable") }
        try exactDownRun(check, 0)
        try exactUpRun(check, 0)
        try encodeDown(check, treeDown, tree, rows: 4, simdGroups: 4)
        try encodeUp(check, treeUp, tree, input: exact.activation, columnsPerGroup: 8, simdGroups: 4)
        check.commit()
        check.waitUntilCompleted()
        guard check.status == .completed else { throw EngineError("hc-tree check command failed") }
        // The largest difference as a share of the largest exact value (cancellation makes per-value ratios meaningless).
        func distance(_ a: MTLBuffer, _ b: MTLBuffer, _ count: Int) -> (maxRelative: Double, differing: Int) {
            let (x, y) = (a.contents().assumingMemoryBound(to: Float.self), b.contents().assumingMemoryBound(to: Float.self))
            var (worst, scale) = (0.0, 1e-30)
            var differing = 0
            for i in 0..<count {
                scale = max(scale, Double(abs(x[i])))
                if x[i].bitPattern != y[i].bitPattern { differing += 1 }
                worst = max(worst, Double(abs(x[i] - y[i])))
            }
            return (worst / scale, differing)
        }
        let d = distance(exact.down, tree.down, rank)
        let u = distance(exact.rawUp, tree.rawUp, wide)
        let m = distance(exact.mixed, tree.mixed, hidden)
        Swift.print(
            String(
                format:
                    "distance from exact: down %d of %d differ (max rel %.2e), up %d of %d (max rel %.2e), mixed %d of %d (max rel %.2e)",
                d.differing, rank, d.maxRelative, u.differing, wide, u.maxRelative, m.differing, hidden, m.maxRelative))
        guard d.maxRelative < 0.02, u.maxRelative < 0.02 else { throw EngineError("The tree kernels compute something else") }

        func time(_ name: String, _ body: @escaping (MTLCommandBuffer, Int) throws -> Void) throws -> Double {
            let row = try measure(name, perLayer: 1, queue: queue, copies: 64, runs: 9, body)
            Swift.print(String(format: "%@ %8.2f µs", name.padding(toLength: 34, withPad: " ", startingAt: 0) as NSString, row.gpu * 1e6))
            return row.gpu
        }
        let downExact = try time("down, exact (4 rows x 20 SIMD groups)", exactDownRun)
        var downBest = Double.infinity
        for (rows, simdGroups) in [(4, 4), (4, 5), (4, 10), (4, 20), (2, 10), (2, 20), (1, 20), (2, 5)] {
            downBest = min(
                downBest,
                try time("down, tree (\(rows) rows x \(simdGroups) SIMD groups)") { c, _ in
                    try encodeDown(c, treeDown, tree, rows: rows, simdGroups: simdGroups)
                })
        }
        let upExact = try time("up, exact (8 columns x 4 SIMD groups)", exactUpRun)
        var upBest = Double.infinity
        for simdGroups in [1, 2, 4, 8] {
            upBest = min(
                upBest,
                try time("up, tree (2 columns x \(simdGroups) SIMD groups)") { c, _ in
                    try encodeUp(c, treeUp, tree, input: exact.activation, columnsPerGroup: 2 * simdGroups, simdGroups: simdGroups)
                })
        }
        Swift.print(
            String(
                format: "speed-up: down %.2fx, up %.2fx, down + up %.2fx (pass at 1.5x)", downExact / downBest, upExact / upBest,
                (downExact + upExact) / (downBest + upBest)))
    }
}
