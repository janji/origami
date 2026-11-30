import Metal

/// A prompt's routed GGUF experts on Splash's simdgroup MMA tile (the `gguf_expert_fused_tile` execution key), ported from
/// Splash (commit `4291c566`, Apache-2.0; see THIRD_PARTY_NOTICES.md): `runtime/metal/kernels/shared/moe_gguf_mma.metal`
/// (gate and up in one dispatch, the live-row MMAs), `common/gguf_mma_tile.h` (the stage, the register loads, the MMA
/// walk), `common/gguf_staged.h` (a group of 32 decoded at a time) and `common/sgmatrix.h` (the lane map). Splash decodes
/// its own repacked planes; this tile decodes the GGUF blocks of a record as they are, each value with the expression of
/// ggml's `dequantize_<type>` that `kernel_mul_mm` stages (`gguf_expert_fused_tile` compares them bit for bit).
///
/// A run's tiles are its jobs' rows in steps of 32 (an expert's last tile is ragged). Gate and up are one dispatch:
/// threadgroup (x, y) is a gate and an up simdgroup on columns 32x of row tile y, each lane decoding its column's group of
/// 32 into its simdgroup's stage before the group's MMAs, the weights as half against the bf16 rows widened to f32 (exact
/// products) with f32 accumulators; the gate parks its f32 sums in threadgroup memory and the up writes SiLU(gate) × up
/// in f32 (`gguf_expert_swiglu`'s expression). Down reads that product in f32 and writes each row's 2560 sums to row
/// `slots[row]` of its output, the scatter's destination. A tile runs the 8-, 16-, 24- or 32-row MMAs that hold its live
/// rows (the rows past them read the last live row and are not stored). Every output sums its inputs in one order
/// whatever the tile's rows, so a row's bits do not depend on the other rows of its expert, tile or run.
extension GGMLMatrixKernels {
    /// The ggml types the tile decodes: IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ4_NL 20, IQ3_S 21, IQ2_S 22, Q2_0 42.
    package static let tileTypes: Set<Int> = [16, 17, 18, 20, 21, 22, 42]
    /// Most jobs one `encodeTileRun` takes (`OTILE_JOBS`).
    package static let tileJobs = 128

    /// Experts `records` (gate, up and down at `parts`' record offsets; GPU addresses, so argument buffers tier 2) over
    /// their rows back to back in `input` (bf16 [rows][2560]): the product into `product` (f32 [rows][640]) and down's
    /// rows into `output` at f32 row `slots[slotsOffset / 4 + row]` of 2560. The caller owns the slots' bounds (the
    /// workspace's map, as the scatter reads it) and orders the dispatches before and after with barriers.
    package func encodeTileRun(
        _ e: MTLComputeCommandEncoder, parts: [GGUFExperts.Part], records: [(buffer: MTLBuffer, offset: Int)], rows: [Int],
        input: MTLBuffer, product: MTLBuffer, output: MTLBuffer, slots: MTLBuffer, slotsOffset: Int
    ) throws {
        let count = records.count
        let total = rows.reduce(0, +)
        let recordBytes = parts.map { $0.record + $0.bytes }.max() ?? 0
        guard device.argumentBuffersSupport == .tier2, parts.count == 3,
            parts.allSatisfy({ Self.tileTypes.contains($0.type) && $0.width % (GGUFQuant.sizes[$0.type]?.block ?? 1 << 30) == 0 }),
            parts[0].outputs == 640, parts[0].width == 2560, parts[1].outputs == 640, parts[1].width == 2560,
            parts[2].outputs == 2560, parts[2].width == 640, (1...Self.tileJobs).contains(count), rows.count == count,
            rows.allSatisfy({ $0 > 0 }), total <= 1 << 20,
            [input, product, output, slots].allSatisfy({ $0.device.registryID == device.registryID }),
            input.length >= total * 2560 * 2, product.length >= total * 640 * 4, output.length >= 2560 * 4,
            slotsOffset >= 0, slotsOffset % 4 == 0, slotsOffset <= slots.length, slots.length - slotsOffset >= total * 4,
            records.allSatisfy({
                $0.buffer.device.registryID == device.registryID && $0.offset >= 0 && $0.offset % 16 == 0
                    && $0.offset <= $0.buffer.length - recordBytes
            })
        else { throw EngineError("Invalid fused GGUF expert tile run of \(count) records over rows \(rows)") }
        // otile_table: the records' GPU addresses, each job's first row and rows, then each job's first row tile and the total.
        let n = Self.tileJobs
        var table = [UInt8](repeating: 0, count: n * 8 + 2 * n * 4 + (n + 1) * 4)
        var tiles = 0
        table.withUnsafeMutableBytes { raw in
            var start = 0
            for z in 0..<count {
                raw.storeBytes(of: records[z].buffer.gpuAddress + UInt64(records[z].offset), toByteOffset: z * 8, as: UInt64.self)
                raw.storeBytes(of: UInt32(start), toByteOffset: n * 8 + z * 4, as: UInt32.self)
                raw.storeBytes(of: UInt32(rows[z]), toByteOffset: n * 12 + z * 4, as: UInt32.self)
                raw.storeBytes(of: UInt32(tiles), toByteOffset: n * 16 + z * 4, as: UInt32.self)
                start += rows[z]
                tiles += (rows[z] + 31) / 32
            }
            raw.storeBytes(of: UInt32(tiles), toByteOffset: n * 16 + count * 4, as: UInt32.self)
        }
        // otile_args: jobs, each part's record offset and row bytes.
        let args = [UInt32(count)] + parts.map { UInt32($0.record) } + parts.map { UInt32($0.bytes / $0.outputs) }
        let gateUp = try pipeline("gguf_tile_gate_up", [(800, parts[0].type), (801, parts[1].type)], shorts: [], simdgroups: 2)
        let down = try pipeline("gguf_tile_down", [(802, parts[2].type)], shorts: [], simdgroups: 2)
        var used: [ObjectIdentifier: MTLBuffer] = [:]
        for record in records { used[ObjectIdentifier(record.buffer)] = record.buffer }
        for buffer in used.values { e.useResource(buffer, usage: .read) }
        KernelProfile.note(e, bytes: count * recordBytes + total * (2560 * 2 + 640 * 4), detail: "gate+up tile")
        e.setComputePipelineState(gateUp)
        args.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        table.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        e.setBuffer(input, offset: 0, index: 2)
        e.setBuffer(product, offset: 0, index: 3)
        e.setThreadgroupMemoryLength(Self.tileStageBytes, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: 640 / 32, height: tiles, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        e.memoryBarrier(scope: .buffers)
        e.setComputePipelineState(down)
        args.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        table.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        e.setBuffer(product, offset: 0, index: 2)
        e.setBuffer(output, offset: 0, index: 3)
        e.setBuffer(slots, offset: slotsOffset, index: 4)
        e.setThreadgroupMemoryLength(Self.tileStageBytes, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: 2560 / 64, height: tiles, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
    /// Two simdgroups' stages of 32 columns by 40 halves (the gate's f32 32 x 32 sums fit after them).
    private static let tileStageBytes = 2 * 32 * 40 * 2

    /// The tile's decoding of the `groups` groups of 32 of `blocks` (raw `type` blocks) and ggml's `dequantize_<type>`
    /// of the same values, as half bit patterns: what `gguf_expert_fused_tile` compares.
    package func tileDecodeCheck(type: Int, blocks: [UInt8], groups: Int) throws -> (tile: [UInt16], ggml: [UInt16]) {
        guard Self.tileTypes.contains(type), groups > 0, let queue = device.makeCommandQueue(),
            let raw = device.makeBuffer(bytes: blocks, length: blocks.count, options: .storageModeShared),
            let mine = device.makeBuffer(length: groups * 64, options: .storageModeShared),
            let theirs = device.makeBuffer(length: groups * 64, options: .storageModeShared),
            let command = queue.makeCommandBuffer(), let e = command.makeComputeCommandEncoder()
        else { throw EngineError("Tile decode check setup failed") }
        let state = try pipeline("gguf_tile_decode_check", [(800, type)], shorts: [], simdgroups: 1)
        e.setComputePipelineState(state)
        e.setBuffer(raw, offset: 0, index: 0)
        e.setBuffer(mine, offset: 0, index: 1)
        e.setBuffer(theirs, offset: 0, index: 2)
        e.dispatchThreads(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        e.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw EngineError.gpu("Tile decode check failed", command.error) }
        func halves(_ b: MTLBuffer) -> [UInt16] {
            Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt16.self), count: groups * 32))
        }
        return (halves(mine), halves(theirs))
    }

    static let tileSource = #"""
        // ---- Origami: the fused expert tile, ported from Splash (commit 4291c566, Apache-2.0; see THIRD_PARTY_NOTICES.md):
        // shared/moe_gguf_mma.metal, common/gguf_mma_tile.h, common/gguf_staged.h and common/sgmatrix.h. The decoders are
        // ggml's dequantize_<type> (above) for a whole group of 32.
        constant short FC_tile_gate [[function_constant(800)]];
        constant short FC_tile_up   [[function_constant(801)]];
        constant short FC_tile_down [[function_constant(802)]];

        namespace otile {
        constant constexpr uint kStride = 40;   // halves per staged column: a fragment's 8 columns hit distinct banks
        constant constexpr uint FN = 4;         // column fragments of a simdgroup's 32 columns
        constant constexpr uint kStage = 32 * kStride;

        // simdgroup_matrix lane -> element mapping: a lane's thread_elements() are M[fm][fn] and M[fm][fn + 1].
        struct Lane { ushort fm; ushort fn; };
        inline Lane lane_map(uint lane) {
            const uint qid = lane >> 2;
            Lane l;
            l.fm = ushort((qid & 4) | ((lane >> 1) & 3));
            l.fn = ushort(((qid & 2) << 1) | ((lane & 1) << 1));
            return l;
        }
        template <typename T> inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
            return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
        }

        // Group g (values 32g..32g + 31) of a row of blocks, each value as ggml's dequantize_<type> computes it.
        inline void decode_q2_0(device const char *row, uint g, thread half (&v)[32]) {
            device const block_q2_0 *xb = (device const block_q2_0 *)row + g / 2;
            device const uint8_t *qs = xb->qs + 8 * (g % 2);
            const float d = xb->d;
            FOR_UNROLL (int i = 0; i < 8; i++) {
                const uint8_t b = qs[i];
                v[4*i + 0] = (half)(((float)((b >> 0) & 3) - 1.0f) * d);
                v[4*i + 1] = (half)(((float)((b >> 2) & 3) - 1.0f) * d);
                v[4*i + 2] = (half)(((float)((b >> 4) & 3) - 1.0f) * d);
                v[4*i + 3] = (half)(((float)((b >> 6) & 3) - 1.0f) * d);
            }
        }
        inline void decode_iq4_nl(device const char *row, uint g, thread half (&v)[32]) {
            device const block_iq4_nl *xb = (device const block_iq4_nl *)row + g;
            const float d = xb->d;
            FOR_UNROLL (int i = 0; i < 16; i++) {
                const uint8_t q = xb->qs[i];
                v[i] = (half)(d * kvalues_iq4nl_f[q & 0xf]);
                v[16 + i] = (half)(d * kvalues_iq4nl_f[q >> 4]);
            }
        }
        inline void decode_iq2_xxs(device const char *row, uint g, thread half (&v)[32]) {
            device const block_iq2_xxs *xb = (device const block_iq2_xxs *)row + g / 8;
            const float d = xb->d;
            device const uint16_t *q2 = xb->qs + 4*(g % 8);
            const uint32_t aux32_g = q2[0] | (q2[1] << 16);
            const uint32_t aux32_s = q2[2] | (q2[3] << 16);
            const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
            FOR_UNROLL (int l = 0; l < 4; l++) {
                constant uint8_t *grid = (constant uint8_t *)(iq2xxs_grid + ((aux32_g >> 8*l) & 0xff));
                const uint8_t signs = ksigns_iq2xs[(aux32_s >> 7*l) & 127];
                FOR_UNROLL (int i = 0; i < 8; i++) v[8*l + i] = (half)(dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
            }
        }
        inline void decode_iq2_xs(device const char *row, uint g, thread half (&v)[32]) {
            device const block_iq2_xs *xb = (device const block_iq2_xs *)row + g / 8;
            const int ib32 = g % 8;
            const float d = xb->d;
            device const uint16_t *q2 = xb->qs + 4*ib32;
            FOR_UNROLL (int l = 0; l < 4; l++) {
                const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*(l/2)) & 0xf)) * 0.25f;
                constant uint8_t *grid = (constant uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t signs = ksigns_iq2xs[q2[l] >> 9];
                FOR_UNROLL (int i = 0; i < 8; i++) v[8*l + i] = (half)(dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
            }
        }
        inline void decode_iq2_s(device const char *row, uint g, thread half (&v)[32]) {
            device const block_iq2_s *xb = (device const block_iq2_s *)row + g / 8;
            const int ib32 = g % 8;
            const float d = xb->d;
            const uint8_t qh = xb->qh[ib32];
            FOR_UNROLL (int l = 0; l < 4; l++) {
                const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*(l/2)) & 0xf)) * 0.25f;
                constant uint8_t *grid = (constant uint8_t *)(iq2s_grid + (xb->qs[4*ib32 + l] | (((qh >> 2*l) & 3) << 8)));
                const uint8_t signs = xb->qs[QK_K/8 + 4*ib32 + l];
                FOR_UNROLL (int i = 0; i < 8; i++) v[8*l + i] = (half)(dl * grid[i] * select(1, -1, signs & kmask_iq2xs[i]));
            }
        }
        inline void decode_iq3_xxs(device const char *row, uint g, thread half (&v)[32]) {
            device const block_iq3_xxs *xb = (device const block_iq3_xxs *)row + g / 8;
            const int ib32 = g % 8;
            const float d = xb->d;
            device const uint8_t *q3 = xb->qs + 8*ib32;
            device const uint16_t *gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float dl = d * (0.5f + (aux32 >> 28)) * 0.5f;
            FOR_UNROLL (int m = 0; m < 8; m++) {
                constant uint8_t *grid = (constant uint8_t *)(iq3xxs_grid + q3[m]);
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*(m/2)) & 127];
                FOR_UNROLL (int i = 0; i < 4; i++) v[4*m + i] = (half)(dl * grid[i] * (signs & kmask_iq2xs[i + 4*(m%2)] ? -1.f : 1.f));
            }
        }
        inline void decode_iq3_s(device const char *row, uint g, thread half (&v)[32]) {
            device const block_iq3_s *xb = (device const block_iq3_s *)row + g / 8;
            const int ib32 = g % 8;
            const float d = xb->d;
            const float dl = d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf));
            const uint8_t qh = xb->qh[ib32];
            FOR_UNROLL (int m = 0; m < 8; m++) {
                constant uint8_t *grid = (constant uint8_t *)(iq3s_grid + (xb->qs[8*ib32 + m] | (((qh >> m) & 1) << 8)));
                const uint8_t signs = xb->signs[4*ib32 + m/2];
                FOR_UNROLL (int i = 0; i < 4; i++) v[4*m + i] = (half)(dl * grid[i] * select(1, -1, signs & kmask_iq2xs[i + 4*(m%2)]));
            }
        }
        inline void decode(short type, device const char *row, uint g, thread half (&v)[32]) {
            switch (type) {
                case 42: decode_q2_0(row, g, v); break;
                case 20: decode_iq4_nl(row, g, v); break;
                case 16: decode_iq2_xxs(row, g, v); break;
                case 17: decode_iq2_xs(row, g, v); break;
                case 22: decode_iq2_s(row, g, v); break;
                case 18: decode_iq3_xxs(row, g, v); break;
                default: decode_iq3_s(row, g, v); break;
            }
        }

        // Activation rows: bf16 (the gathered rows; four in a uint2, widened at use) or f32 (the product).
        template <typename T> struct rows;
        template <> struct rows<ushort> {
            typedef uint2 V;
            static V read(device const ushort *p) { return *((device const uint2 *)p); }
            static float at(V v, uint j) { const uint w = j < 2 ? v.x : v.y; return as_type<float>((j & 1) ? (w & 0xFFFF0000u) : (w << 16)); }
        };
        template <> struct rows<float> {
            typedef float4 V;
            static V read(device const float *p) { return *((device const float4 *)p); }
            static float at(V v, uint j) { return v[j]; }
        };

        // One simdgroup's 32 columns from `origin` of the matrix at w (rows of `row_bytes`) over 8 FM rows of x (`width`
        // inputs a row; rows from `live` on read row live - 1). At each group of 32 inputs lane c decodes column origin + c
        // into the simdgroup's stage in MMA order (value 4c' + t at 8t + 2c', 16 + 4c' + t at 8t + 2c' + 1), and lane
        // (fm, fn) reads inputs 4 (fm / 2) + 16 (fm & 1) of rows 8r + fn (+1) from device memory into registers.
        template <uint FM, typename T>
        inline void accumulate(short type, device const char *w, uint row_bytes, device const T *x, uint width, uint live,
                               uint origin, threadgroup half *stage, ushort lane, thread float2 (&acc)[FN][FM]) {
            typedef rows<T> R;
            const Lane l = lane_map(lane);
            device const char *row = w + ulong(origin + lane) * row_bytes;
            threadgroup half *mine = stage + lane * kStride;
            for (uint step = 0; step < width / 32; ++step) {
                half q[32];
                decode(type, row, step, q);
                const uint k = step * 32 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
                typename R::V v[FM][2];
                FOR_UNROLL (uint r = 0; r < FM; ++r) {
                    FOR_UNROLL (uint e = 0; e < 2; ++e) v[r][e] = R::read(x + ulong(min(8 * r + l.fn + e, live - 1)) * width + k);
                }
                FOR_UNROLL (uint c = 0; c < 4; ++c) {
                    FOR_UNROLL (uint t = 0; t < 4; ++t) *((threadgroup half2 *)(mine + 8 * t + 2 * c)) = half2(q[4 * c + t], q[16 + 4 * c + t]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                FOR_UNROLL (uint j = 0; j < 4; ++j) {
                    simdgroup_float8x8 b[FM];
                    FOR_UNROLL (uint r = 0; r < FM; ++r) te(b[r]) = float2(R::at(v[r][0], j), R::at(v[r][1], j));
                    FOR_UNROLL (uint i = 0; i < FN; ++i) {
                        simdgroup_half8x8 a;
                        te(a) = *((threadgroup const half2 *)(stage + (8 * i + l.fm) * kStride + 8 * j + l.fn));
                        FOR_UNROLL (uint r = 0; r < FM; ++r) {
                            simdgroup_float8x8 c, d;
                            te(c) = acc[i][r];
                            simdgroup_multiply_accumulate(d, a, b[r], c);
                            acc[i][r] = te(d);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #define OTILE_JOBS 128
        struct table {
            device const char *record[OTILE_JOBS];
            uint start[OTILE_JOBS];
            uint rows[OTILE_JOBS];
            uint first[OTILE_JOBS + 1];
        };
        struct args { uint jobs; uint gate, up, down; uint gate_row, up_row, down_row; };
        // The job of row tile y: the last whose first tile is at or before it.
        inline uint job(constant table &t, uint jobs, uint y) {
            uint lo = 0, hi = jobs;
            while (hi - lo > 1) { const uint mid = (lo + hi) / 2; if (t.first[mid] <= y) lo = mid; else hi = mid; }
            return lo;
        }

        template <uint FM>
        inline void gate_up(constant args &a, device const char *record, device const ushort *x, uint live, uint row0,
                            device float *product, threadgroup char *shmem, uint origin, ushort lane, ushort sg) {
            const bool up = sg == 1;
            float2 acc[FN][FM];
            FOR_UNROLL (uint i = 0; i < FN; ++i) { FOR_UNROLL (uint r = 0; r < FM; ++r) acc[i][r] = float2(0.0f); }
            accumulate<FM, ushort>(up ? FC_tile_up : FC_tile_gate, record + (up ? a.up : a.gate), up ? a.up_row : a.gate_row,
                                   x, 2560, live, origin, (threadgroup half *)shmem + sg * kStage, lane, acc);
            // Both stages are read: the gate parks its sums over them.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *gate = (threadgroup float *)shmem;
            const Lane l = lane_map(lane);
            if (!up) {
                FOR_UNROLL (uint i = 0; i < FN; ++i) { FOR_UNROLL (uint r = 0; r < FM; ++r) {
                    FOR_UNROLL (uint e = 0; e < 2; ++e) gate[(8 * r + l.fn + e) * 32 + 8 * i + l.fm] = acc[i][r][e];
                } }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!up) return;
            FOR_UNROLL (uint i = 0; i < FN; ++i) { FOR_UNROLL (uint r = 0; r < FM; ++r) { FOR_UNROLL (uint e = 0; e < 2; ++e) {
                const uint row = 8 * r + l.fn + e, column = 8 * i + l.fm;
                if (row < live) {
                    const float g = gate[row * 32 + column];
                    product[ulong(row0 + row) * 640 + origin + column] = g / (1.0f + exp(-g)) * acc[i][r][e];
                }
            } } }
        }

        template <uint FM>
        inline void down(constant args &a, device const char *record, device const float *x, uint live, uint row0,
                         device float *out, device const uint *slots, threadgroup char *shmem, uint origin, ushort lane, ushort sg) {
            float2 acc[FN][FM];
            FOR_UNROLL (uint i = 0; i < FN; ++i) { FOR_UNROLL (uint r = 0; r < FM; ++r) acc[i][r] = float2(0.0f); }
            accumulate<FM, float>(FC_tile_down, record + a.down, a.down_row, x, 640, live, origin,
                                  (threadgroup half *)shmem + sg * kStage, lane, acc);
            const Lane l = lane_map(lane);
            FOR_UNROLL (uint i = 0; i < FN; ++i) { FOR_UNROLL (uint r = 0; r < FM; ++r) { FOR_UNROLL (uint e = 0; e < 2; ++e) {
                const uint row = 8 * r + l.fn + e;
                if (row < live) out[ulong(slots[row0 + row]) * 2560 + origin + 8 * i + l.fm] = acc[i][r][e];
            } } }
        }
        } // namespace otile

        // Gate and up of row tile y (threadgroup (x, y): columns 32x, the gate simdgroup and the up simdgroup).
        kernel void gguf_tile_gate_up(constant otile::args &a [[buffer(0)]], constant otile::table &t [[buffer(1)]],
                                      device const ushort *input [[buffer(2)]], device float *product [[buffer(3)]],
                                      threadgroup char *shmem [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
            const uint z = otile::job(t, a.jobs, group.y), tile = group.y - t.first[z];
            const uint row0 = t.start[z] + 32 * tile, live = min(32u, t.rows[z] - 32 * tile);
            device const ushort *x = input + ulong(row0) * 2560;
            const uint origin = group.x * 32;
            if (live <= 8) otile::gate_up<1>(a, t.record[z], x, live, row0, product, shmem, origin, lane, sg);
            else if (live <= 16) otile::gate_up<2>(a, t.record[z], x, live, row0, product, shmem, origin, lane, sg);
            else if (live <= 24) otile::gate_up<3>(a, t.record[z], x, live, row0, product, shmem, origin, lane, sg);
            else otile::gate_up<4>(a, t.record[z], x, live, row0, product, shmem, origin, lane, sg);
        }

        // Down of row tile y (threadgroup (x, y): columns 64x, two simdgroups of 32), each row to its slot's output row.
        kernel void gguf_tile_down(constant otile::args &a [[buffer(0)]], constant otile::table &t [[buffer(1)]],
                                   device const float *product [[buffer(2)]], device float *out [[buffer(3)]],
                                   device const uint *slots [[buffer(4)]],
                                   threadgroup char *shmem [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
            const uint z = otile::job(t, a.jobs, group.y), tile = group.y - t.first[z];
            const uint row0 = t.start[z] + 32 * tile, live = min(32u, t.rows[z] - 32 * tile);
            device const float *x = product + ulong(row0) * 640;
            const uint origin = group.x * 64 + sg * 32;
            if (live <= 8) otile::down<1>(a, t.record[z], x, live, row0, out, slots, shmem, origin, lane, sg);
            else if (live <= 16) otile::down<2>(a, t.record[z], x, live, row0, out, slots, shmem, origin, lane, sg);
            else if (live <= 24) otile::down<3>(a, t.record[z], x, live, row0, out, slots, shmem, origin, lane, sg);
            else otile::down<4>(a, t.record[z], x, live, row0, out, slots, shmem, origin, lane, sg);
        }

        // Group g of a row of FC_tile_gate blocks: the tile's decoding into mine, ggml's dequantize (16 values per il) into theirs.
        kernel void gguf_tile_decode_check(device const char *row [[buffer(0)]], device half *mine [[buffer(1)]],
                                           device half *theirs [[buffer(2)]], uint g [[thread_position_in_grid]]) {
            half v[32];
            otile::decode(FC_tile_gate, row, g, v);
            for (int i = 0; i < 32; i++) mine[32 * g + i] = v[i];
            half4x4 lo, hi;
            switch (FC_tile_gate) {
                case 42: dequantize_q2_0((device const block_q2_0 *)row + g / 2, 2 * (g % 2), lo);
                         dequantize_q2_0((device const block_q2_0 *)row + g / 2, 2 * (g % 2) + 1, hi); break;
                case 20: dequantize_iq4_nl((device const block_iq4_nl *)row + g, 0, lo);
                         dequantize_iq4_nl((device const block_iq4_nl *)row + g, 1, hi); break;
                case 16: dequantize_iq2_xxs((device const block_iq2_xxs *)row + g / 8, 2 * (g % 8), lo);
                         dequantize_iq2_xxs((device const block_iq2_xxs *)row + g / 8, 2 * (g % 8) + 1, hi); break;
                case 17: dequantize_iq2_xs((device const block_iq2_xs *)row + g / 8, 2 * (g % 8), lo);
                         dequantize_iq2_xs((device const block_iq2_xs *)row + g / 8, 2 * (g % 8) + 1, hi); break;
                case 22: dequantize_iq2_s((device const block_iq2_s *)row + g / 8, 2 * (g % 8), lo);
                         dequantize_iq2_s((device const block_iq2_s *)row + g / 8, 2 * (g % 8) + 1, hi); break;
                case 18: dequantize_iq3_xxs((device const block_iq3_xxs *)row + g / 8, 2 * (g % 8), lo);
                         dequantize_iq3_xxs((device const block_iq3_xxs *)row + g / 8, 2 * (g % 8) + 1, hi); break;
                default: dequantize_iq3_s((device const block_iq3_s *)row + g / 8, 2 * (g % 8), lo);
                         dequantize_iq3_s((device const block_iq3_s *)row + g / 8, 2 * (g % 8) + 1, hi); break;
            }
            for (int i = 0; i < 16; i++) { theirs[32 * g + i] = lo[i / 4][i % 4]; theirs[32 * g + 16 + i] = hi[i / 4][i % 4]; }
        }
        """#
}
