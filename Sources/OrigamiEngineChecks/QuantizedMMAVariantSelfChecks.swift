import Foundation
import Metal
import OrigamiEngine

/// `quantized_mma_one_barrier` against the plain 64 x 64 bfloat-MMA kernel bit for bit, and the plain kernel against a
/// double-precision reference, model-free, on the kernel's own bindings and split-K partials (the reduce is shared and
/// unchanged). Ragged tiles, one row, split-K, groups 64 and 32, -0, large, tiny and subnormal activations and one
/// non-finite weight group. Then GPU time per kernel, interleaved (A, B, A, B) at the production split-K of eight Qwen prompt shapes; `measurements` (indicative only).
package enum QuantizedMMAVariantSelfChecks {
    private static func require(_ value: @autoclosure () throws -> Bool, _ message: String) throws {
        guard try value() else { throw EngineError("quantized_mma variants: " + message) }
    }
    private struct RNG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func below(_ n: Int) -> Int { Int(next() % UInt64(n)) }
    }
    private static func bf16(_ value: Float) -> UInt16 { BF16.encode(value) }
    private static func float(_ bits: UInt16) -> Float { Float(bitPattern: UInt32(bits) << 16) }

    private struct Fixture {
        let rows, width, outputs, group: Int
        let x: [UInt16]
        let packed: [UInt8]
        let scales, biases: [UInt16]
    }
    /// Activations of every magnitude class; weights with scales of both signs and one group of +Inf scale.
    private static func fixture(rows: Int, width: Int, outputs: Int, group: Int, seed: UInt64, special: Bool) -> Fixture {
        var rng = RNG(state: seed)
        let x = (0..<(rows * width)).map { _ -> UInt16 in
            switch rng.below(64) {
            case 0: return 0x8000  // -0
            case 1: return 0x0000
            case 2: return UInt16(1 + rng.below(0x7f)) | (rng.below(2) == 0 ? 0 : 0x8000)  // subnormal
            case 3: return bf16(Float(1 + rng.below(1000)) * 0x1p20 * (rng.below(2) == 0 ? 1 : -1))  // large
            case 4: return bf16(Float(1 + rng.below(1000)) * 0x1p-100)  // tiny
            default: return bf16((Float(rng.below(1 << 16)) / 32768 - 1) * Float(1 << rng.below(4)))
            }
        }
        let packed = (0..<(outputs * width / 2)).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
        let groups = outputs * width / group
        var scales = (0..<groups).map { _ in bf16((Float(rng.below(1000)) + 1) * 0x1p-14 * (rng.below(2) == 0 ? 1 : -1)) }
        let biases = (0..<groups).map { _ in bf16((Float(rng.below(2000)) - 1000) * 0x1p-13) }
        if special { scales[groups / 3] = 0x7f80 }
        return Fixture(rows: rows, width: width, outputs: outputs, group: group, x: x, packed: packed, scales: scales, biases: biases)
    }

    private final class Runner {
        let device: MTLDevice
        let queue: MTLCommandQueue
        var pipelines: [String: MTLComputePipelineState] = [:]
        init() throws {
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
                throw EngineError("quantized_mma variants: no Metal device")
            }
            self.device = device
            self.queue = queue
        }
        /// `kind`: reference or one_barrier.
        func pipeline(_ kind: String, group: Int) throws -> MTLComputePipelineState {
            let key = "\(kind)/\(group)"
            if let cached = pipelines[key] { return cached }
            let options = MTLCompileOptions()
            options.languageVersion = .version3_1
            options.mathMode = .safe
            options.mathFloatingPointFunctions = .precise
            let state = try QuantizedTensorOpsKernel.pipeline(
                device: device, defines: "#define QBITS 4\n#define QGROUP \(group)\n#define QFP4 0\n", options: options,
                oneBarrier: kind == "one_barrier")
            pipelines[key] = state
            return state
        }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            guard let result = values.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: max(16, $0.count)) }) else {
                throw EngineError("quantized_mma variants: allocation failed")
            }
            return result
        }
        /// The partials [split][rows][outputs] as FP32 bit patterns.
        func run(_ state: MTLComputePipelineState, _ f: Fixture, splitK: Int) throws -> [UInt32] {
            let shape = [f.width, f.outputs, f.rows, f.group, splitK, f.width / splitK, 0, 0].map(UInt32.init)
            let out = try buffer([UInt32](repeating: 0xdead_beef, count: splitK * f.rows * f.outputs))
            let inputs = [try buffer(f.x), try buffer(f.packed), try buffer(f.scales), try buffer(f.biases), try buffer(shape)]
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw EngineError("quantized_mma variants: command unavailable")
            }
            encoder.setComputePipelineState(state)
            for (index, input) in inputs.enumerated() { encoder.setBuffer(input, offset: 0, index: index) }
            encoder.setBuffer(out, offset: 0, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: f.outputs / 64, height: (f.rows + 63) / 64, depth: splitK),
                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else { throw EngineError.gpu("quantized_mma variants: command failed", command.error) }
            let count = splitK * f.rows * f.outputs
            return Array(UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: UInt32.self), count: count))
        }
    }

    /// Double-precision partials of the BF16-rounded weights, and the sum of the products' magnitudes.
    private static func doubleReference(_ f: Fixture, splitK: Int) -> (values: [Double], magnitudes: [Double]) {
        let partition = f.width / splitK
        var weights = [Double](repeating: 0, count: f.outputs * f.width)
        for o in 0..<f.outputs {
            for k in 0..<f.width {
                let g = o * (f.width / f.group) + k / f.group
                let byte = f.packed[(o * f.width + k) / 2]
                let q = k % 2 == 0 ? Float(byte & 15) : Float(byte & 240)
                let scale = float(f.scales[g])
                let value = k % 2 == 0 ? scale * q + float(f.biases[g]) : (scale / 16) * q + float(f.biases[g])
                weights[o * f.width + k] = Double(float(bf16(value)))
            }
        }
        let x = f.x.map { Double(float($0)) }
        var values = [Double](repeating: 0, count: splitK * f.rows * f.outputs)
        var magnitudes = values
        for s in 0..<splitK {
            for r in 0..<f.rows {
                for o in 0..<f.outputs {
                    var sum = 0.0
                    var magnitude = 0.0
                    for k in (s * partition)..<((s + 1) * partition) {
                        let product = x[r * f.width + k] * weights[o * f.width + k]
                        sum += product
                        magnitude += abs(product)
                    }
                    values[(s * f.rows + r) * f.outputs + o] = sum
                    magnitudes[(s * f.rows + r) * f.outputs + o] = magnitude
                }
            }
        }
        return (values, magnitudes)
    }

    package static func exactnessAndTiming() throws {
        let runner = try Runner()
        // (rows, width, outputs, group, splitK): ragged 100 and 65, one row, 64; split 2 and 16; group 32.
        let cases = [
            (256, 2560, 640, 64, 2), (100, 640, 2560, 64, 1), (65, 6144, 256, 64, 16), (1, 2560, 128, 64, 1),
            (64, 320, 1024, 64, 1), (100, 2048, 512, 32, 4),
        ]
        for (index, (rows, width, outputs, group, splitK)) in cases.enumerated() {
            let f = fixture(rows: rows, width: width, outputs: outputs, group: group, seed: UInt64(index + 1), special: true)
            let current = try runner.run(try runner.pipeline("reference", group: group), f, splitK: splitK)
            let oneBarrier = try runner.run(try runner.pipeline("one_barrier", group: group), f, splitK: splitK)
            try require(oneBarrier == current, "one_barrier differs at M\(rows)/K\(width)/N\(outputs)/g\(group)/s\(splitK)")
            // Bounds: each FP32 partial is within the BF16 rounding plus FP32 accumulation of the exact sum.
            let (exact, magnitudes) = doubleReference(f, splitK: splitK)
            let accumulation = Double(width / splitK) * 0x1p-24
            for e in 0..<exact.count {
                let old = Double(Float(bitPattern: current[e]))
                guard old.isFinite else { continue }
                let bound = 0x1p-8 * abs(exact[e]) + accumulation * magnitudes[e] + 0x1p-140
                try require(abs(old - exact[e]) <= bound, "reference kernel outside the bound at \(e): \(old) / \(exact[e])")
            }
        }
        try timing(runner)
    }

    /// Median GPU milliseconds per dispatch, kernels interleaved in each round (five rounds, four weight copies so the
    /// weights are not all cache-resident), at the production split-K of each prompt shape.
    private static func timing(_ runner: Runner) throws {
        let shapes = [(2560, 10240), (6144, 2560), (2560, 6144), (10240, 320), (2560, 12288), (320, 10240), (2560, 640), (640, 2560)]
        let rounds = Int(ProcessInfo.processInfo.environment["ORIGAMI_MMA_TIMING_ROUNDS"] ?? "") ?? 5
        for rows in [256, 64, 100] {
            for (width, outputs) in shapes {
                let schedule = try QuantizedSchedule(rows: rows, width: width, outputs: outputs, groupSize: 64)
                let splitK = schedule.splitK
                let f = fixture(rows: rows, width: width, outputs: outputs, group: 64, seed: UInt64(width * outputs), special: false)
                let copies = 4
                let x = try runner.buffer(f.x)
                let packed = try (0..<copies).map { _ in try runner.buffer(f.packed) }
                let scales = try (0..<copies).map { _ in try runner.buffer(f.scales) }
                let biases = try (0..<copies).map { _ in try runner.buffer(f.biases) }
                let shape = try runner.buffer([width, outputs, rows, 64, splitK, width / splitK, 0, 0].map(UInt32.init))
                let out = try runner.buffer([UInt32](repeating: 0, count: splitK * rows * outputs))
                var times: [String: [Double]] = [:]
                let repeats = 16
                for _ in 0..<rounds {
                    for kind in ["reference", "one_barrier"] {
                        let state = try runner.pipeline(kind, group: 64)
                        guard let command = runner.queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                            throw EngineError("quantized_mma variants: command unavailable")
                        }
                        encoder.setComputePipelineState(state)
                        encoder.setBuffer(x, offset: 0, index: 0)
                        encoder.setBuffer(shape, offset: 0, index: 4)
                        encoder.setBuffer(out, offset: 0, index: 5)
                        for r in 0..<repeats {
                            encoder.setBuffer(packed[r % copies], offset: 0, index: 1)
                            encoder.setBuffer(scales[r % copies], offset: 0, index: 2)
                            encoder.setBuffer(biases[r % copies], offset: 0, index: 3)
                            encoder.dispatchThreadgroups(
                                MTLSize(width: outputs / 64, height: (rows + 63) / 64, depth: splitK),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
                        }
                        encoder.endEncoding()
                        command.commit()
                        command.waitUntilCompleted()
                        guard command.status == .completed else { throw EngineError.gpu("quantized_mma timing failed", command.error) }
                        times[kind, default: []].append((command.gpuEndTime - command.gpuStartTime) * 1000 / Double(repeats))
                    }
                }
                var entry: [String: Any] = [
                    "name": "quantized_mma_variant_ms", "rows": rows, "width": width, "outputs": outputs, "split_k": splitK,
                ]
                for (kind, values) in times { entry[kind] = values.sorted()[values.count / 2] }
                CheckFixtures.measurements.append(entry)
            }
        }
    }
}
