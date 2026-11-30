import Foundation
import Metal
import OrigamiEngine

/// `prefill_device_tail`, without original weights: a scope's ragged last tile of r rows runs the 256-row device
/// tile, its rows r..<256 padded with copies of row i % r (`WholePrefillScope.padTile`), the GDN recurrence masking
/// the padding and device PLE taking its next state after r rows. For r in 1, 7, 8, 63, 64, 65, 194, 255 the padded
/// tile's first r rows equal, bit for bit, the first r rows of a full 256-row tile whose other rows are unrelated:
/// hyper-connection tile, GDN tile (projections, convolution, recurrence, norm, gate, output projection), the router
/// projection and top-10 selection, the shared-expert projections, and device PLE. The state handed on equals the
/// state after those r rows as the first rows of a tile: the GDN recurrence state equals the same 256-row-layout
/// recurrence run over the full tile's inputs with tokens = r, and the PLE state equals the full tile's state taken
/// after r rows. QSA layers are not covered here (their attention runs the r-row schedule; see the report).
package enum PrefillDeviceTailSelfChecks {
    private static func require(_ value: @autoclosure () throws -> Bool, _ message: String) throws {
        if try !value() { throw EngineError(message) }
    }
    private static let tails = [1, 7, 8, 63, 64, 65, 194, 255]

    package static func exactness() throws {
        let ledger = try MemoryLedger(ceiling: 3_000_000_000, transientMargin: 1_000_000)
        try autoreleasepool {
            let kernels = try ReferenceKernels(
                pinnedUnary: true, ledger: ledger, pinnedRMS: true, quantizedTiled: true,
                quantizedTiledBM32: true, quantizedBM32MinRows: 256, gdnExactKernels: true)
            let device = kernels.device
            guard let queue = device.makeCommandQueue() else { throw EngineError("Device tail queue unavailable") }
            let reductions = try PinnedReductions(ledger: ledger)
            let dense = try PinnedDenseLinear(ledger: ledger)
            let selector = try BatchedTopIndices(ledger: ledger)
            let preparation = try FusedGDNPreparation(
                arithmetic: kernels.arithmetic, reductions: reductions, ledger: ledger, exactKernels: true)
            let gdn = try GDNDeviceBlock(kernels: kernels, dense: dense, preparation: preparation, ledger: ledger, simdMatrix: true)
            let hc = try FusedHCDecode(arithmetic: kernels.arithmetic, ledger: ledger, prefillKernels: kernels, prefillSIMDMatrix: true)
            let reserve = try ledger.reserve(bytes: 1_200_000_000, category: "prefill_device_tail_fixture")
            defer { try? ledger.release(reserve) }

            func buffer<T>(_ values: [T]) throws -> MTLBuffer {
                guard
                    let b = values.withUnsafeBytes({
                        device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                    })
                else { throw EngineError("Device tail allocation failed") }
                return b
            }
            func zeroed(_ bytes: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: max(bytes, 4), options: .storageModeShared) else {
                    throw EngineError("Device tail allocation failed")
                }
                return b
            }
            func optional(_ bytes: Int) throws -> MTLBuffer? { bytes > 0 ? try zeroed(bytes) : nil }
            func raw(_ b: MTLBuffer, _ bytes: Int, offset: Int = 0) -> [UInt8] {
                Array(UnsafeRawBufferPointer(start: b.contents().advanced(by: offset), count: bytes))
            }
            func joined(_ command: MTLCommandBuffer) throws {
                command.commit()
                command.waitUntilCompleted()
                guard command.status == .completed else { throw EngineError.gpu("Device tail fixture command failed", command.error) }
            }
            func command() throws -> MTLCommandBuffer {
                guard let c = queue.makeCommandBuffer() else { throw EngineError("Device tail command unavailable") }
                return c
            }
            // Equal first `bytes` of each pair, or the first differing element's index.
            func same(_ label: String, _ x: MTLBuffer, _ y: MTLBuffer, _ bytes: Int) throws {
                let a = raw(x, bytes)
                let b = raw(y, bytes)
                if a != b {
                    let first = zip(a, b).enumerated().first { $0.element.0 != $0.element.1 }!.offset
                    throw EngineError("Device tail \(label) differs at byte \(first) of \(bytes)")
                }
            }
            func projection(_ width: Int, _ outputs: Int, _ seed: UInt32, _ step: Int) throws -> GDNDeviceBlock.Projection {
                let words = (0..<(outputs * width / 8)).map { (i: Int) -> UInt32 in UInt32(truncatingIfNeeded: i) &* 2_654_435_761 &+ seed }
                let scales = (0..<(outputs * width / 64)).map { (i: Int) -> UInt16 in BF16.encode(Float(i % 5 + step) / 2048) }
                let biases = (0..<(outputs * width / 64)).map { (i: Int) -> UInt16 in BF16.encode(-Float(i % 5 + step) * 7.5 / 2048) }
                return try .init(words: buffer(words), scales: buffer(scales), biases: buffer(biases))
            }
            // A full tile's 256 rows: random values with -0.0, tiny and large magnitudes sprinkled in.
            var random = UInt64(0x5EED_7A11)
            func next() -> UInt64 {
                random = random &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return random >> 33
            }
            func rows(_ count: Int, width: Int, scale: Float) -> [Float] {
                (0..<(count * width)).map { _ in
                    switch next() % 211 {
                    case 0: return -0.0
                    case 1: return Float(bitPattern: 0x0000_0101)
                    case 2: return 3.0e4
                    default: return LayerArithmetic.round(Float(Int(next() % 20001) - 10000) * scale)
                    }
                }
            }
            // The padded tile: the full tile's first r rows, then row i % r.
            func padded(_ full: [Float], width: Int, r: Int) -> [Float] {
                (0..<256).flatMap { (i: Int) -> ArraySlice<Float> in full[(i % r) * width..<(i % r + 1) * width] }
            }

            // 1. padTile repeats the real rows cyclically and leaves them unchanged.
            let tile = rows(256, width: 10240, scale: 1.0 / 4096)
            for r in tails {
                let b = try buffer(tile)
                let c = try command()
                try WholePrefillScope.padTile(c, b, rows: r, of: 256)
                try joined(c)
                let expected = padded(tile, width: 10240, r: r)
                try require(raw(b, 256 * 40960) == expected.withUnsafeBytes { Array($0) }, "padTile differs at \(r) rows")
            }

            // 2. Hyper-connection tile (fused entry off): mixed, injection, exceptions, norm, down and up rows.
            let hcNorm = try buffer((0..<10240).map { (i: Int) -> UInt16 in BF16.encode(Float(i % 17 + 1) / 16) })
            let hcInjection = try buffer(
                (0..<(4 * 10240)).map { (i: Int) -> Float in BF16.decode(BF16.encode(Float((i * 37) % 31 - 15) / 512)) })
            let down = try projection(10240, 320, 17, 1)
            let up = try projection(320, 10240, 71, 1)
            let hcPartial = try hc.tilePartialBytes(rows: 256)
            func runHC(_ x: [Float]) throws -> FusedHCDecode.RowBuffers {
                let s = try FusedHCDecode.RowBuffers(
                    norm: zeroed(256 * 10240 * 4), normBF16: zeroed(256 * 10240 * 2), down: zeroed(256 * 320 * 4),
                    activation: zeroed(256 * 320 * 2), rawUp: zeroed(256 * 10240 * 4), mixed: zeroed(256 * 2560 * 4),
                    exceptions: zeroed(256 * 80 * 4), rawInjection: zeroed(256 * 16), injection: zeroed(256 * 16), capturedUp: nil)
                let c = try command()
                try hc.encodeTile(
                    c, rows: 256, residualBF16: buffer(x.map(BF16.encode)), normWeights: hcNorm,
                    downWeights: .init(
                        words: down.words, scales: down.scales, biases: down.biases),
                    upWeights: .init(words: up.words, scales: up.scales, biases: up.biases), injectionWeights: hcInjection,
                    buffers: s, downPartials: optional(hcPartial.down), upPartials: optional(hcPartial.up),
                    injectionPartials: optional(hcPartial.injection))
                try joined(c)
                return s
            }
            let hcFull = try runHC(tile)
            for r in tails {
                try autoreleasepool {
                    let t = try runHC(padded(tile, width: 10240, r: r))
                    for (name, x, y, width) in [
                        ("norm", hcFull.norm, t.norm, 10240 * 4), ("down", hcFull.down, t.down, 320 * 4),
                        ("rawUp", hcFull.rawUp, t.rawUp, 10240 * 4), ("mixed", hcFull.mixed, t.mixed, 2560 * 4),
                        ("exceptions", hcFull.exceptions, t.exceptions, 80 * 4), ("injection", hcFull.injection, t.injection, 16),
                    ] {
                        try same("HC \(name) at \(r) rows", x, y, r * width)
                    }
                }
            }

            // 3. GDN tile: every row output and the state after r rows.
            let qkv = try projection(2560, 10240, 17, 1)
            let z = try projection(2560, 6144, 731, 1)
            let out = try projection(6144, 2560, 83, 1)
            let b = try buffer((0..<(48 * 2560)).map { (i: Int) in LayerArithmetic.round(Float((i * 31) % 127 - 63) / 4096) })
            let a = try buffer((0..<(48 * 2560)).map { (i: Int) in LayerArithmetic.round(Float((i * 73) % 109 - 54) / 4096) })
            let convolution = (0..<40960).map { (i: Int) in LayerArithmetic.round(Float((i * 17 + 7) % 251 - 125) / 128) }
            let history = (0..<30720).map { (i: Int) -> UInt16 in BF16.encode(Float(i % 17 - 8) / 64) }
            let initial = try buffer((0..<(48 * 128 * 128)).map { (i: Int) -> Float in Float(i % 13 - 6) / 1024 })
            let gdnPartial = try gdn.tilePartialBytes(rows: 256)
            let gdnInput = rows(256, width: 2560, scale: 1.0 / 8192)
            struct GDNRun {
                let buffers: GDNDeviceBlock.RowBuffers
                let recurrence: MTLBuffer
            }
            func runGDN(_ x: [Float], real: Int) throws -> GDNRun {
                let s = try GDNDeviceBlock.RowBuffers(
                    mixed: zeroed(256 * 10240 * 4), z: zeroed(256 * 6144 * 4), b: zeroed(256 * 48 * 4), a: zeroed(256 * 48 * 4),
                    history: buffer(history), convolution: buffer(convolution),
                    bias: buffer((0..<48).map { (i: Int) -> Float in Float(i % 5 - 2) / 16 }),
                    logs: buffer((0..<48).map { (i: Int) -> Float in Float(i % 7 - 3) / 16 }), prepared: zeroed(256 * 10240 * 4),
                    beta: zeroed(256 * 48 * 4), decay: zeroed(256 * 48 * 4), prepareFlags: zeroed(4),
                    mask: buffer((0..<256).map { (i: Int) -> UInt32 in i < real ? 1 : 0 }),
                    normWeights: buffer((0..<128).map { (i: Int) -> Float in Float(i % 7 + 1) / 8 }),
                    normed: zeroed(256 * 6144 * 4), gated: zeroed(256 * 6144 * 4), gateFlags: zeroed(4),
                    narrowed: zeroed(256 * 6144 * 2), output: zeroed(256 * 2560 * 4), convolved: nil)
                let recurrence = try zeroed((256 * 6144 + 48 * 128 * 128) * 4)
                let c = try command()
                try gdn.encodeTile(
                    c, rows: 256, inputFP32: buffer(x), inputBF16: buffer(x.map(BF16.encode)), qkv: qkv, z: z, b: b, a: a, out: out,
                    initial: initial, initialOffset: 0, recurrence: recurrence, buffers: s,
                    partials: .init(
                        qkv: optional(gdnPartial.qkv), z: optional(gdnPartial.z), b: optional(gdnPartial.dense),
                        a: optional(gdnPartial.dense), output: optional(gdnPartial.output)))
                try joined(c)
                return GDNRun(buffers: s, recurrence: recurrence)
            }
            let gdnFull = try runGDN(gdnInput, real: 256)
            let full = gdnFull.buffers
            for r in tails {
                try autoreleasepool {
                    let run = try runGDN(padded(gdnInput, width: 2560, r: r), real: r)
                    let t = run.buffers
                    for (name, x, y, width) in [
                        ("mixed", full.mixed, t.mixed, 10240 * 4), ("z", full.z, t.z, 6144 * 4), ("b", full.b, t.b, 48 * 4),
                        ("a", full.a, t.a, 48 * 4), ("beta", full.beta, t.beta, 48 * 4), ("decay", full.decay, t.decay, 48 * 4),
                        ("recurrent output", gdnFull.recurrence, run.recurrence, 6144 * 4), ("normed", full.normed, t.normed, 6144 * 4),
                        ("gated", full.gated, t.gated, 6144 * 4), ("output", full.output, t.output, 2560 * 4),
                    ] {
                        try same("GDN \(name) at \(r) rows", x, y, r * width)
                    }
                    // `prepared` is [q | k | v] blocks of 256 rows each: compare each block's first r rows.
                    for (offset, width) in [(0, 2048), (256 * 2048, 2048), (256 * 4096, 6144)] {
                        let x = raw(full.prepared, r * width * 4, offset: offset * 4)
                        let y = raw(t.prepared, r * width * 4, offset: offset * 4)
                        try require(x == y, "GDN prepared block at \(offset) differs at \(r) rows")
                    }
                    // The state after r rows as the first rows of the full tile: its own inputs, tokens = r.
                    let reference = try zeroed((r * 6144 + 48 * 128 * 128) * 4)
                    let c = try command()
                    try kernels.encodeGDNRecurrence(
                        c, inputs: [full.prepared, full.prepared, full.prepared, full.decay, full.beta, initial, full.mask],
                        initialOffset: 0, output: reference, tokens: r, contractUpdates: true,
                        qkvOffsets: [0, 256 * 2048 * 4, 256 * 4096 * 4], prompt: true)
                    try joined(c)
                    try require(
                        raw(run.recurrence, 48 * 128 * 128 * 4, offset: 256 * 6144 * 4)
                            == raw(reference, 48 * 128 * 128 * 4, offset: r * 6144 * 4),
                        "GDN state after the padded tail differs from the state after \(r) rows")
                    try require(raw(reference, r * 6144 * 4) == raw(run.recurrence, r * 6144 * 4), "GDN reference rows differ at \(r)")
                }
            }
            try require(
                raw(gdnFull.recurrence, 48 * 128 * 128 * 4, offset: 256 * 6144 * 4) != raw(initial, 48 * 128 * 128 * 4),
                "GDN fixture state did not move")

            // 4. Router projection (dense, split-K at 256 rows) with top-10 selection; shared gate/up/down projections.
            let mixed = rows(256, width: 2560, scale: 1.0 / 4096)
            let router = try buffer((0..<(512 * 2560)).map { (i: Int) in LayerArithmetic.round(Float((i * 113 + 29) % 1009 - 504) / 129) })
            let routerPlan = try PinnedDenseLinear.plan(rows: 256, width: 2560, outputs: 512)
            let gate = try projection(2560, 640, 5, 2)
            let downShared = try projection(640, 2560, 9, 3)
            let gatePlan = try kernels.pinnedProjectionPlan(rows: 256, width: 2560, outputs: 640, simdMatrix: true)
            let downPlan = try kernels.pinnedProjectionPlan(rows: 256, width: 640, outputs: 2560, simdMatrix: true)
            func runRouter(_ x: [Float]) throws -> (logits: MTLBuffer, pairs: MTLBuffer, gate: MTLBuffer, down: MTLBuffer) {
                let logits = try zeroed(256 * 512 * 4)
                let pairs = try zeroed(BatchedTopIndices.bufferPlan(rows: 256, columns: 512, count: 10).firstBytes)
                let gateOut = try zeroed(256 * 640 * 4)
                let downOut = try zeroed(256 * 2560 * 4)
                let c = try command()
                try dense.encodeRows(
                    c, input: buffer(x), weights: router, output: logits,
                    partials: routerPlan.kind == .splitK ? zeroed(256 * 512 * routerPlan.splitKPartitions * 4) : nil,
                    rows: 256, width: 2560, outputs: 512, outputBF16: false)
                _ = try selector.encodeTopIndices(c, scores: logits, first: pairs, second: nil, rows: 256, columns: 512, count: 10)
                try kernels.encodePinnedProjection(
                    c, input: buffer(x.map(BF16.encode)), words: gate.words, scales: gate.scales, biases: gate.biases, output: gateOut,
                    partials: optional(gatePlan.partialBytes), plan: gatePlan, simdMatrix: true)
                // The shared down projection's input: each row's first 640 values, so padding rows repeat real rows here too.
                let product: [UInt16] = (0..<(256 * 640)).map { (i: Int) -> UInt16 in BF16.encode(x[(i / 640) * 2560 + i % 640]) }
                try kernels.encodePinnedProjection(
                    c, input: buffer(product), words: downShared.words, scales: downShared.scales, biases: downShared.biases,
                    output: downOut, partials: optional(downPlan.partialBytes), plan: downPlan, simdMatrix: true)
                try joined(c)
                return (logits, pairs, gateOut, downOut)
            }
            let routed = try runRouter(mixed)
            for r in tails {
                try autoreleasepool {
                    let t = try runRouter(padded(mixed, width: 2560, r: r))
                    try same("router logits at \(r) rows", routed.logits, t.logits, r * 512 * 4)
                    try same("router top-10 at \(r) rows", routed.pairs, t.pairs, r * 10 * 8)
                    try same("shared gate at \(r) rows", routed.gate, t.gate, r * 640 * 4)
                    try same("shared down at \(r) rows", routed.down, t.down, r * 2560 * 4)
                }
            }

            // 5. Device PLE: residual rows and the convolution state after r rows.
            let pleFixture = (0..<(10240 * 320)).map { (i: Int) -> UInt32 in UInt32(truncatingIfNeeded: i) &* 2_654_435_761 &+ 17 }
            let projections = DevicePLE.Projections(
                keyWords: try buffer(pleFixture),
                keyScales: try buffer((0..<(10240 * 40)).map { (i: Int) -> UInt16 in BF16.encode(Float(i % 7 + 1) / 4096) }),
                keyBiases: try buffer((0..<(10240 * 40)).map { (i: Int) -> UInt16 in BF16.encode(-Float(i % 5 + 1) * 7.5 / 4096) }),
                valueWords: try buffer(Array(pleFixture.prefix(2560 * 320))),
                valueScales: try buffer((0..<(2560 * 40)).map { (i: Int) -> UInt16 in BF16.encode(Float(i % 7 + 2) / 4096) }),
                valueBiases: try buffer((0..<(2560 * 40)).map { (i: Int) -> UInt16 in BF16.encode(-Float(i % 5 + 2) * 7.5 / 4096) }),
                retained: [])
            func values(_ count: Int, _ scale: Float, _ seed: Int) -> [Float] {
                (0..<count).map { (i: Int) -> Float in LayerArithmetic.round(Float((i * 37 + seed) % 255 - 127) * scale) }
            }
            let ple = try DevicePLE(
                kernels: kernels, reductions: reductions, simdMatrix: true, arithmetic: kernels.arithmetic,
                normKey: values(2560, 1.0 / 128, 3).map { (v: Float) -> Float in 1 + v },
                normQuery: values(2560, 1.0 / 256, 11).map { (v: Float) -> Float in 1 + v },
                normConv: values(2560, 1.0 / 192, 29).map { (v: Float) -> Float in 1 + v }, convolution: values(40960, 1.0 / 512, 5),
                ledger: ledger)
            let packed = (0..<(256 * 1600)).map { i -> UInt8 in
                let k = i % 100
                if k >= 80 { return k % 2 == 0 ? UInt8(0x80 + (i / 100) % 7) : (k >= 90 ? 0xbb : 0x3b) }
                return UInt8(truncatingIfNeeded: (UInt32(i) &* 2_246_822_519) >> 13)
            }
            let pleState = (0..<92160).map { (i: Int) -> UInt16 in BF16.encode(Float((i * 7) % 61 - 30) / 64) }
            let workspace = try ple.makeWorkspace(rows: 256)
            func runPLE(_ hidden: [Float], packed: [UInt8], stateRows: Int) throws -> (MTLBuffer, [UInt16]) {
                let residual = try buffer(hidden)
                let c = try command()
                try packed.withUnsafeBytes {
                    try ple.encode(
                        c, residual: residual, rows: 256, packedRows: $0, state: pleState, projections: projections,
                        workspace: workspace, decode: false, stateRows: stateRows)
                }
                try joined(c)
                return (residual, ple.nextState(workspace))
            }
            for r in tails {
                try autoreleasepool {
                    let reference = try runPLE(tile, packed: packed, stateRows: r)
                    let pad = (0..<256).flatMap { (i: Int) -> ArraySlice<UInt8> in packed[(i % r) * 1600..<(i % r + 1) * 1600] }
                    let t = try runPLE(padded(tile, width: 10240, r: r), packed: pad, stateRows: r)
                    try same("PLE residual at \(r) rows", reference.0, t.0, r * 40960)
                    try require(reference.1 == t.1, "PLE state after the padded tail differs at \(r) rows")
                    // The state after r rows: the last nine rows of [state | the first r rows], never the padding.
                    if r < 9 {
                        try require(Array(t.1.prefix((9 - r) * 10240)) == Array(pleState.suffix((9 - r) * 10240)), "PLE state kept")
                    }
                }
            }
            let fullState = try runPLE(tile, packed: packed, stateRows: 256).1
            try require(fullState != (try runPLE(tile, packed: packed, stateRows: 194).1), "PLE state ignored its row count")

            // 6. Indicative GPU time of a 194-row tail's GDN tile: the padded 256-row tile (new) against the 194-row
            //    tile schedule (what a standalone 194-row scope runs), A,B interleaved. The old host tail is model-bound.
            let tail = padded(gdnInput, width: 2560, r: 194)
            func timed(_ rows: Int) throws -> Double {
                let x = Array(tail.prefix(rows * 2560))
                let p = try gdn.tilePartialBytes(rows: rows)
                let s = try GDNDeviceBlock.RowBuffers(
                    mixed: zeroed(rows * 10240 * 4), z: zeroed(rows * 6144 * 4), b: zeroed(rows * 48 * 4), a: zeroed(rows * 48 * 4),
                    history: buffer(history), convolution: buffer(convolution),
                    bias: buffer((0..<48).map { (i: Int) -> Float in Float(i % 5 - 2) / 16 }),
                    logs: buffer((0..<48).map { (i: Int) -> Float in Float(i % 7 - 3) / 16 }), prepared: zeroed(rows * 10240 * 4),
                    beta: zeroed(rows * 48 * 4), decay: zeroed(rows * 48 * 4), prepareFlags: zeroed(4),
                    mask: buffer((0..<rows).map { (i: Int) -> UInt32 in i < 194 ? 1 : 0 }),
                    normWeights: buffer((0..<128).map { (i: Int) -> Float in Float(i % 7 + 1) / 8 }),
                    normed: zeroed(rows * 6144 * 4), gated: zeroed(rows * 6144 * 4), gateFlags: zeroed(4),
                    narrowed: zeroed(rows * 6144 * 2), output: zeroed(rows * 2560 * 4), convolved: nil)
                let c = try command()
                try gdn.encodeTile(
                    c, rows: rows, inputFP32: buffer(x), inputBF16: buffer(x.map(BF16.encode)), qkv: qkv, z: z, b: b, a: a, out: out,
                    initial: initial, initialOffset: 0, recurrence: zeroed((rows * 6144 + 48 * 128 * 128) * 4), buffers: s,
                    partials: .init(
                        qkv: optional(p.qkv), z: optional(p.z), b: optional(p.dense), a: optional(p.dense), output: optional(p.output)))
                try joined(c)
                return c.gpuEndTime - c.gpuStartTime
            }
            _ = try timed(256)
            _ = try timed(194)
            var padded256: [Double] = []
            var exact194: [Double] = []
            for _ in 0..<6 {
                try autoreleasepool {
                    padded256.append(try timed(256))
                    exact194.append(try timed(194))
                }
            }
            func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] * 1000 }
            FileHandle.standardError.write(
                Data(
                    String(
                        format:
                            "prefill_device_tail: GDN tile for a 194-row tail, padded 256-row %.3f ms, 194-row schedule %.3f ms (GPU medians)\n",
                        median(padded256), median(exact194)
                    ).utf8))
        }
    }
}
