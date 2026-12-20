import Foundation
import Metal
import OrigamiEngine

/// `engine-checks --bench-expert-types [rows,rows,...]`: model-free GPU time of Qwen's routed experts per record format,
/// through the engine's own paths: decode is `GatheredExpertDecode.encodeRegion` (ten experts of one token and the
/// ten-rank reduction), prefill is `FusedExpertExecution.evaluateDeviceLayer` with 64 experts of `rows` rows each.
/// Formats: Origami's 4-bit records, and GGUF records (`gguf-experts`) whose gate, up and down are one
/// ggml type, plus the mixes the GSQ-RCO files use. Random weights, 80 distinct records rotated so the system cache
/// does not hold them. Reports GPU ms per expert and the record size.
func expertTypeBench(_ arguments: [String]) throws {
    let prefillRows = arguments.first.map { $0.split(separator: ",").compactMap { Int($0) } } ?? [64, 256]
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw EngineError("No Metal device")
    }
    // name, gate/up/down ggml types (none: Origami's 4-bit)
    let formats: [(String, [Int])] = [
        ("4-bit (exact)", []),
        ("Q2_0", [42, 42, 42]), ("IQ2_XXS", [16, 16, 16]), ("IQ2_XS", [17, 17, 17]), ("IQ2_S", [22, 22, 22]),
        ("IQ3_XXS", [18, 18, 18]), ("IQ3_S", [21, 21, 21]), ("IQ4_NL", [20, 20, 20]), ("IQ4_XS", [23, 23, 23]),
        ("Q4_K", [12, 12, 12]),
        ("IQ2_XS/IQ2_XS/Q2_0", [17, 17, 42]), ("IQ3_S/IQ3_S/IQ4_NL", [21, 21, 20]),
        ("IQ2_XXS/IQ2_XXS/Q2_0", [16, 16, 42]), ("IQ3_XXS/IQ3_XXS/IQ4_NL", [18, 18, 20]),
    ]
    let only = ProcessInfo.processInfo.environment["BENCH_FORMATS"].map { Set($0.split(separator: ";").map(String.init)) }
    func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
    print(
        "format                    record bytes  decode ms/10 experts  ms/expert"
            + prefillRows.map { "  prefill \($0) rows ms/expert" }.joined())
    for (name, types) in formats where only?.contains(name) ?? true {
        let gguf = types.isEmpty ? nil : GGUFExperts(experts: 512, types: [types])
        if let gguf {
            ModelLayout.use(.ggufExperts, gguf: gguf)
        } else {
            ModelLayout.use(.affine4Group64)
        }
        defer { ModelLayout.use(.affine4Group64) }
        let bytes = PackStore.expertBytes
        try autoreleasepool {
            let ledger = try MemoryLedger(ceiling: 24_000_000_000, transientMargin: 1_000_000)
            let kernels = try ReferenceKernels(
                pinnedUnary: true, ledger: ledger, pinnedRMS: true, quantizedTiled: true, quantizedTiledBM32: true,
                quantizedBM32MinRows: 256, quantizedTiledPrefetch: true, quantizedMMABF16: true, gdnExactKernels: true,
                hcExactFusion: true)
            let reductions = try PinnedReductions(ledger: ledger)
            let fused = try FusedExpertExecution(
                arithmetic: kernels.arithmetic, ledger: ledger, groupedTiled: true, groupedBM32: true, groupedBM32MinRows: 32,
                scratchReuse: true, groupedPrefetch: true, groupedMMAMinRows: 192)
            let gathered = try GatheredExpertDecode(ledger: ledger, fused: fused, reductions: reductions)
            // 80 records with random codes and sane scales.
            let count = 80
            guard let buffer = device.makeBuffer(length: count * bytes, options: .storageModeShared) else {
                throw EngineError("Bench buffer unavailable")
            }
            var random = MatrixRandom(state: 0x7E57)
            for i in 0..<count {
                let base = buffer.contents().advanced(by: i * bytes)
                if let gguf {
                    gguf.prepare(UnsafeMutableRawBufferPointer(start: base, count: bytes), layer: 0, expert: i)
                    for part in gguf.layers[0].parts {
                        let raw = randomGGMLBlocks(part.type, values: part.outputs * part.width, &random)
                        raw.withUnsafeBytes { base.advanced(by: part.record).copyMemory(from: $0.baseAddress!, byteCount: part.bytes) }
                    }
                } else {
                    let words = base.assumingMemoryBound(to: UInt32.self)
                    for w in 0..<(bytes / 4) { words[w] = random.next() }
                    for kind in ExpertProjection.allCases {
                        let groups = kind.width * kind.outputs / ModelLayout.experts.group
                        let scales = base.advanced(by: kind.scaleOffset).assumingMemoryBound(to: UInt16.self)
                        let biases = base.advanced(by: kind.biasOffset).assumingMemoryBound(to: UInt16.self)
                        for g in 0..<groups {
                            scales[g] = BF16.encode(Float((g + i) % 7 + 1) / 1024)
                            biases[g] = BF16.encode(Float((g + i) % 9 - 4) / 256)
                        }
                    }
                }
            }
            let records = (0..<count).map { ExpertBuffer(replicaBuffer: buffer, offset: $0 * bytes) }
            func zeroed(_ n: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: n, options: .storageModeShared) else {
                    throw EngineError("Bench buffer unavailable")
                }
                memset(b.contents(), 0, n)
                return b
            }
            // Decode: ten experts of one token, 8 tokens per command buffer, 5 timed runs.
            let input = try zeroed(2560 * 2)
            let x = input.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<2560 { x[i] = BF16.encode(Float(i * 103 % 991 - 495) / 4000) }
            let region = try GatheredExpertDecode.RegionBuffers(
                gate: zeroed(10 * 640 * 4), up: zeroed(10 * 640 * 4), product: zeroed(10 * 2560 * 4),
                down: zeroed(10 * 2560 * 4), descriptors: zeroed(gathered.regionArgumentBufferBytes), ranks: zeroed(40))
            let weights = try zeroed(40)
            for i in 0..<10 { weights.contents().assumingMemoryBound(to: Float.self)[i] = 0.1 }
            let output = try zeroed(2560 * 4)
            var decode: [Double] = []
            for run in 0...5 {
                guard let command = queue.makeCommandBuffer() else { throw EngineError("Bench command unavailable") }
                for copy in 0..<8 {
                    try gathered.encodeRegion(
                        command, inputBF16: input, weights: weights,
                        records: (0..<10).map {
                            GatheredExpertDecode.Record(
                                buffer: records[(copy * 10 + $0) % count].buffer, offset: records[(copy * 10 + $0) % count].offset)
                        },
                        canonicalRanks: Array(0..<10), output: output, buffers: region)
                }
                command.commit()
                command.waitUntilCompleted()
                guard command.status == .completed else { throw EngineError.gpu("Bench command failed", command.error) }
                if run > 0 { decode.append((command.gpuEndTime - command.gpuStartTime) / 8) }
            }
            // Prefill: 64 experts with `rows` rows each (tokens = 64 * rows / 10, every token on ten distinct experts).
            var prefill: [Double] = []
            let transfer = try PrefillMoETransfer()
            for rows in prefillRows {
                let experts = 64
                let tokens = experts * rows / 10
                var selected: [Int: [(Int, Int)]] = [:]
                for token in 0..<tokens {
                    for rank in 0..<10 { selected[(token * 10 + rank) % experts, default: []].append((token, rank)) }
                }
                let ids = selected.keys.sorted()
                let inputs = (0..<(tokens * 2560)).map { Float(($0 * 103 % 991) - 495) / 4000 }
                var gpu: [Double] = []
                for run in 0...3 {
                    try autoreleasepool {
                        let budget = try PrefillMoEBudget(ledger: ledger, bytes: PrefillMoEBudget.bytesForScope(tokens: tokens))
                        let workspace = try PrefillMoEWorkspace(input: inputs, selectedRows: selected, budget: budget, transfer: transfer)
                        let before = fused.snapshot().gpuSeconds
                        try fused.evaluateDeviceLayer(
                            experts: ids, buffers: ids.map { records[$0 % count] }, selectedRows: selected, workspace: workspace,
                            simdMatrix: true, waves: 8)
                        if run > 0 { gpu.append(fused.snapshot().gpuSeconds - before) }
                    }
                }
                prefill.append(median(gpu) / Double(experts))
            }
            let d = median(decode)
            print(
                name.padding(toLength: 25, withPad: " ", startingAt: 0)
                    + String(format: " %12d  %20.4f  %9.4f", bytes, d * 1e3, d * 1e2)
                    + prefill.map { String(format: "  %26.4f", $0 * 1e3) }.joined())
        }
    }
}

/// `engine-checks --bench-gather-width [first,first,...]`: model-free GPU time of queued decode's GGUF expert matrices
/// (`GGMLMatrixKernels.encodeGathered`, what a pre-encoded layer runs; widen and SwiGLU left out) at the grid widths
/// written before (20 threadgroups across gate and up, 80 across down: the 4-bit tile8 kernels' grids) and at ggml's own
/// group counts (`gatherGroups`), each with gate and up as two dispatches or one (`encodeGatheredPair`). One token: 48 layers of two groups (`first` GPU-found records, then the late rest),
/// IQ3_XXS gate and up and IQ4_NL down, 160 random records rotated so the system cache does not hold them. The variants
/// alternate encoder by encoder in the same command buffers, each encoder timed by counter samples at its start and end,
/// so a GPU shared with another process slows both alike; per variant: ms per token and GB/s of record bytes.
func gatherWidthBench(_ arguments: [String]) throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
        let counters = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
    else { throw EngineError("No Metal device with timestamps") }
    let matrices = try GGMLMatrixKernels(device: device)
    // BENCH_GGML_TILES=1: ggml's own tiles for every type (`gatherTiles` empty), to compare runs A, B, A, B.
    if ProcessInfo.processInfo.environment["BENCH_GGML_TILES"] == "1" { GGMLMatrixKernels.gatherTiles = [:] }
    let splits = arguments.first.map { $0.split(separator: ",").compactMap { Int($0) } } ?? [9, 7, 10]
    func zeroed(_ n: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(n, 16), options: .storageModeShared) else { throw EngineError("No bench buffer") }
        memset(b.contents(), 0, b.length)
        return b
    }
    func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
    let layout = GGUFExperts(experts: 512, types: [[18, 18, 20]])
    let parts = layout.layers[0].parts
    let count = 160
    var random = MatrixRandom(state: 0x6A7E)
    let records = try (0..<count).map { _ -> MTLBuffer in
        let b = try zeroed(layout.recordBytes)
        for part in parts {
            let raw = randomGGMLBlocks(part.type, values: part.outputs * part.width, &random)
            raw.withUnsafeBytes { b.contents().advanced(by: part.record).copyMemory(from: $0.baseAddress!, byteCount: part.bytes) }
        }
        return b
    }
    let floats = try zeroed(2560 * 4)
    for i in 0..<2560 { floats.contents().assumingMemoryBound(to: Float.self)[i] = Float(i * 103 % 991 - 495) / 4000 }
    let full = (
        UInt32(
            max(
                20, try matrices.gatherGroups(type: parts[0].type, width: 2560, outputs: 640),
                try matrices.gatherGroups(type: parts[1].type, width: 2560, outputs: 640))),
        UInt32(try matrices.gatherGroups(type: parts[2].type, width: 640, outputs: 2560))
    )
    let bytes = parts.reduce(0) { $0 + $1.bytes }
    typealias Group = (records: MTLBuffer, ranks: MTLBuffer, n: Int)
    struct Outputs { let gate, up, down, grids: MTLBuffer }
    /// One variant's encoding of one group into `e` (its own outputs and grid).
    typealias Variant = (
        name: String, widths: (UInt32, UInt32, UInt32), encode: (MTLComputeCommandEncoder, Group, Outputs) throws -> Void
    )
    let separate: (MTLComputeCommandEncoder, Group, Outputs) throws -> Void = { e, t, o in
        for (part, output) in [(parts[0], o.gate), (parts[1], o.up)] {
            try matrices.encodeGathered(
                e, type: part.type, part: part.record, width: 2560, outputs: 640, records: t.records, ranks: t.ranks, grid: (o.grids, 0),
                input: floats, inputOffset: 0, inputStride: 0, output: output, outputOffset: 0, outputStride: 640 * 4)
        }
        try matrices.encodeGathered(
            e, type: parts[2].type, part: parts[2].record, width: 640, outputs: 2560, records: t.records, ranks: t.ranks,
            grid: (o.grids, 12), input: o.gate, inputOffset: 0, inputStride: 640 * 4, output: o.down, outputOffset: 0,
            outputStride: 2560 * 4)
    }
    let paired: (MTLComputeCommandEncoder, Group, Outputs) throws -> Void = { e, t, o in
        try matrices.encodeGatheredPair(
            e, type: parts[0].type, parts: (parts[0].record, parts[1].record), width: 2560, outputs: 640, records: t.records,
            ranks: t.ranks, grid: (o.grids, 0), input: floats, outputs: (o.gate, o.up), outputStride: 640 * 4)
        try matrices.encodeGathered(
            e, type: parts[2].type, part: parts[2].record, width: 640, outputs: 2560, records: t.records, ranks: t.ranks,
            grid: (o.grids, 12), input: o.gate, inputOffset: 0, inputStride: 640 * 4, output: o.down, outputOffset: 0,
            outputStride: 2560 * 4)
    }
    let variants: [Variant] = [
        ("20/80", (20, 1, 80), separate), ("20/80 paired", (20, 2, 80), paired), ("ggml", (full.0, 1, full.1), separate),
        ("ggml paired", (full.0, 2, full.1), paired),
    ]
    print("IQ3_XXS/IQ3_XXS/IQ4_NL, record \(bytes) bytes, ggml widths \(full)")
    for first in splits {
        var groups: [Group] = []
        for layer in 0..<48 {
            for (g, n) in [first, 10 - first].enumerated() where n > 0 {
                let r = try zeroed(80)
                let k = try zeroed(40)
                for i in 0..<n {
                    r.contents().assumingMemoryBound(to: UInt64.self)[i] = records[(layer * 10 + g * first + i) % count].gpuAddress
                    k.contents().assumingMemoryBound(to: UInt32.self)[i] = UInt32(g * first + i)
                }
                groups.append((r, k, n))
            }
        }
        let outputs = try variants.map { v in
            try groups.map { t -> Outputs in
                let o = Outputs(
                    gate: try zeroed(10 * 640 * 4), up: try zeroed(10 * 640 * 4), down: try zeroed(10 * 2560 * 4), grids: try zeroed(24))
                let g = o.grids.contents().assumingMemoryBound(to: UInt32.self)
                (g[0], g[1], g[2], g[3], g[4], g[5]) = (v.widths.0, UInt32(t.n), v.widths.1, v.widths.2, UInt32(t.n), 1)
                return o
            }
        }
        var seconds = [[Double]](repeating: [], count: variants.count)
        for run in 0...8 {
            let descriptor = MTLCounterSampleBufferDescriptor()
            descriptor.counterSet = counters
            descriptor.storageMode = .shared
            descriptor.sampleCount = groups.count * variants.count * 2
            let samples = try device.makeCounterSampleBuffer(descriptor: descriptor)
            guard let command = queue.makeCommandBuffer() else { throw EngineError("No bench command") }
            var index = 0
            for (i, t) in groups.enumerated() {
                // Alternate which variant goes first, so neither always follows the other's cache state.
                for v in (run + i) % 2 == 0 ? Array(variants.indices) : variants.indices.reversed() {
                    let pass = MTLComputePassDescriptor()
                    pass.sampleBufferAttachments[0].sampleBuffer = samples
                    pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = (index * variants.count + v) * 2
                    pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = (index * variants.count + v) * 2 + 1
                    guard let e = command.makeComputeCommandEncoder(descriptor: pass) else { throw EngineError("No bench encoder") }
                    for b in records { e.useResource(b, usage: .read) }
                    try variants[v].encode(e, t, outputs[v][i])
                    e.endEncoding()
                }
                index += 1
            }
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else { throw EngineError.gpu("Bench command failed", command.error) }
            guard let data = try samples.resolveCounterRange(0..<descriptor.sampleCount) else { throw EngineError("No samples") }
            let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
            if run > 0 {
                for v in variants.indices {
                    seconds[v].append(
                        (0..<groups.count).reduce(0.0) {
                            $0 + Double(t[($1 * variants.count + v) * 2 + 1] - t[($1 * variants.count + v) * 2])
                        } / 1e9)
                }
            }
        }
        // Every variant computes the same bits.
        for v in variants.indices.dropFirst() {
            for (a, b) in zip(outputs[0], outputs[v]) where memcmp(a.down.contents(), b.down.contents(), a.down.length) != 0 {
                throw EngineError("\(variants[v].name) computes other bits than \(variants[0].name)")
            }
        }
        print(
            String(format: "  %d + %d records:", first, 10 - first)
                + variants.indices.map {
                    String(
                        format: "  %@ %.2f ms/token %.0f GB/s", variants[$0].name, median(seconds[$0]) * 1e3,
                        Double(480 * bytes) / median(seconds[$0]) / 1e9)
                }.joined())
    }
}

/// `engine-checks --bench-gather-tiles <type> <width> <outputs> <tiles>`: one queued-decode matrix kernel
/// (`GGMLMatrixKernels.encodeGathered`) of ggml type `type` at its default tile against other tiles (`tiles`:
/// simdgroups x rows, comma-separated, e.g. 2x8,4x8), one token's 48 layers of two groups (9 records, then 1), 160
/// random matrices rotated. Variants alternate encoder by encoder, each timed by counter samples, and must compute the
/// same bits. Prints ms a token and GB/s of weight bytes per variant.
func gatherTileBench(_ arguments: [String]) throws {
    guard arguments.count >= 4, let type = Int(arguments[0]), let width = Int(arguments[1]), let outputs = Int(arguments[2]),
        let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
        let counters = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
    else { throw EngineError("Usage: --bench-gather-tiles <type> <width> <outputs> <sgxrows,...>") }
    let tiles: [(Int, Int)?] =
        [nil]
        + arguments[3].split(separator: ",").map {
            let p = $0.split(separator: "x").compactMap { Int($0) }
            return (p[0], p[1])
        }
    let matrices = try GGMLMatrixKernels(device: device)
    func zeroed(_ n: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(n, 16), options: .storageModeShared) else { throw EngineError("No bench buffer") }
        memset(b.contents(), 0, b.length)
        return b
    }
    func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
    var random = MatrixRandom(state: 0x7177)
    let bytes = randomGGMLBlocks(type, values: outputs * width, &random).count
    let records = try (0..<160).map { _ -> MTLBuffer in
        let raw = randomGGMLBlocks(type, values: outputs * width, &random)
        let b = try zeroed(raw.count)
        memcpy(b.contents(), raw, raw.count)  // not a Void closure through withUnsafeBytes (Tests/error-register-check.py)
        return b
    }
    let residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    residency.addAllocations(records)
    residency.commit()
    let input = try zeroed(10 * width * 4)
    for i in 0..<(10 * width) { input.contents().assumingMemoryBound(to: Float.self)[i] = Float(i * 103 % 991 - 495) / 4000 }
    typealias Group = (records: MTLBuffer, ranks: MTLBuffer, n: Int)
    var groups: [Group] = []
    for layer in 0..<48 {
        for (g, n) in [9, 1].enumerated() {
            let r = try zeroed(80)
            let k = try zeroed(40)
            for i in 0..<n {
                r.contents().assumingMemoryBound(to: UInt64.self)[i] = records[(layer * 10 + g * 9 + i) % 160].gpuAddress
                k.contents().assumingMemoryBound(to: UInt32.self)[i] = UInt32(g * 9 + i)
            }
            groups.append((r, k, n))
        }
    }
    // No closure that throws and returns Void here: Swift 6.4 can return from one with garbage in the error register
    // (Tests/error-register-check.py); the tile is set and restored around each call instead.
    let saved = GGMLMatrixKernels.gatherTiles[type]
    defer { GGMLMatrixKernels.gatherTiles[type] = saved }
    func use(_ tile: (Int, Int)?) { GGMLMatrixKernels.gatherTiles[type] = tile.map { (simdgroups: $0.0, rows: $0.1) } ?? saved }
    let outputsOf = try tiles.map { tile in
        try groups.map { t -> (out: MTLBuffer, grid: MTLBuffer) in
            let grid = try zeroed(12)
            use(tile)
            let x = try matrices.gatherGroups(type: type, width: width, outputs: outputs)
            let g = grid.contents().assumingMemoryBound(to: UInt32.self)
            (g[0], g[1], g[2]) = (UInt32(x), UInt32(t.n), 1)
            return (try zeroed(10 * outputs * 4), grid)
        }
    }
    var seconds = [[Double]](repeating: [], count: tiles.count)
    for run in 0...8 {
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = counters
        descriptor.storageMode = .shared
        descriptor.sampleCount = groups.count * tiles.count * 2
        let samples = try device.makeCounterSampleBuffer(descriptor: descriptor)
        guard let command = queue.makeCommandBuffer() else { throw EngineError("No bench command") }
        command.useResidencySet(residency)  // as queued decode makes its records resident
        for (i, t) in groups.enumerated() {
            let order = Array(tiles.indices)
            for v in (run + i) % 2 == 0 ? order : order.reversed() {
                let pass = MTLComputePassDescriptor()
                pass.sampleBufferAttachments[0].sampleBuffer = samples
                pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = (i * tiles.count + v) * 2
                pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = (i * tiles.count + v) * 2 + 1
                guard let e = command.makeComputeCommandEncoder(descriptor: pass) else { throw EngineError("No bench encoder") }
                use(tiles[v])
                try matrices.encodeGathered(
                    e, type: type, part: 0, width: width, outputs: outputs, records: t.records, ranks: t.ranks,
                    grid: (outputsOf[v][i].grid, 0), input: input, inputOffset: 0, inputStride: width * 4, output: outputsOf[v][i].out,
                    outputOffset: 0, outputStride: outputs * 4)
                e.endEncoding()
            }
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw EngineError.gpu("Bench command failed", command.error) }
        guard let data = try samples.resolveCounterRange(0..<descriptor.sampleCount) else { throw EngineError("No samples") }
        let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
        if run > 0 {
            for v in tiles.indices {
                seconds[v].append(
                    (0..<groups.count).reduce(0.0) { $0 + Double(t[($1 * tiles.count + v) * 2 + 1] - t[($1 * tiles.count + v) * 2]) } / 1e9)
            }
        }
    }
    for v in tiles.indices.dropFirst() {
        for (a, b) in zip(outputsOf[0], outputsOf[v]) where memcmp(a.out.contents(), b.out.contents(), a.out.length) != 0 {
            throw EngineError("tile \(String(describing: tiles[v])) computes other bits")
        }
    }
    print(
        "\(GGUFQuant.name(type)) \(outputs)x\(width) (\(bytes) bytes):"
            + tiles.indices.map {
                String(
                    format: "  %@ %.3f ms/token %.0f GB/s", tiles[$0].map { "\($0.0)x\($0.1)" } ?? "default", median(seconds[$0]) * 1e3,
                    Double(480 * bytes) / median(seconds[$0]) / 1e9)
            }.joined())
}

/// `engine-checks --bench-mv-wide <type> <width> <outputs> <rows,...>`: one input row through one matrix (a vocabulary
/// head) with plain mul_mv at ggml's tile against `GGMLMatrixKernels.wideRows` tiles of `rows` rows a threadgroup,
/// alternating encoder by encoder, each timed by counter samples, 20 times; every tile must compute the same bits.
/// Prints ms a pass and GB/s of weight bytes per tile.
func mvWideBench(_ arguments: [String]) throws {
    guard arguments.count >= 4, let type = Int(arguments[0]), let width = Int(arguments[1]), let outputs = Int(arguments[2]),
        let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
        let counters = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
    else { throw EngineError("Usage: --bench-mv-wide <type> <width> <outputs> <rows,...>") }
    let tiles: [Int?] = [nil] + arguments[3].split(separator: ",").map { Int($0) }
    let matrices = try GGMLMatrixKernels(device: device)
    var random = MatrixRandom(state: 0x7178)
    let raw = randomGGMLBlocks(type, values: outputs * width, &random)
    guard let weights = device.makeBuffer(length: raw.count, options: .storageModeShared),
        let input = device.makeBuffer(length: width * 4, options: .storageModeShared)
    else { throw EngineError("No bench buffer") }
    memcpy(weights.contents(), raw, raw.count)
    for i in 0..<width { input.contents().assumingMemoryBound(to: Float.self)[i] = Float(i * 103 % 991 - 495) / 4000 }
    let outs = try tiles.map { _ in
        guard let b = device.makeBuffer(length: outputs * 4, options: .storageModeShared) else { throw EngineError("No bench buffer") }
        return b
    }
    let saved = GGMLMatrixKernels.wideRows[type]
    defer { GGMLMatrixKernels.wideRows[type] = saved }
    let runs = 20
    var seconds = [[Double]](repeating: [], count: tiles.count)
    let descriptor = MTLCounterSampleBufferDescriptor()
    descriptor.counterSet = counters
    descriptor.storageMode = .shared
    descriptor.sampleCount = (runs + 1) * tiles.count * 2
    let samples = try device.makeCounterSampleBuffer(descriptor: descriptor)
    guard let command = queue.makeCommandBuffer() else { throw EngineError("No bench command") }
    for run in 0...runs {
        let order = Array(tiles.indices)
        for v in run % 2 == 0 ? order : order.reversed() {
            let pass = MTLComputePassDescriptor()
            pass.sampleBufferAttachments[0].sampleBuffer = samples
            pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = (run * tiles.count + v) * 2
            pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = (run * tiles.count + v) * 2 + 1
            guard let e = command.makeComputeCommandEncoder(descriptor: pass) else { throw EngineError("No bench encoder") }
            GGMLMatrixKernels.wideRows[type] = tiles[v] ?? 0
            try matrices.encode(
                e, type: type, weights: weights, weightOffset: 0, width: width, outputs: outputs, input: input, inputOffset: 0, rows: 1,
                output: outs[v], outputOffset: 0)
            e.endEncoding()
        }
    }
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw EngineError.gpu("Bench command failed", command.error) }
    guard let data = try samples.resolveCounterRange(0..<descriptor.sampleCount) else { throw EngineError("No samples") }
    let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
    for run in 1...runs {
        for v in tiles.indices { seconds[v].append(Double(t[(run * tiles.count + v) * 2 + 1] - t[(run * tiles.count + v) * 2]) / 1e9) }
    }
    for v in tiles.indices.dropFirst() where memcmp(outs[0].contents(), outs[v].contents(), outputs * 4) != 0 {
        throw EngineError("\(tiles[v]!) rows compute other bits")
    }
    print(
        "\(GGUFQuant.name(type)) \(outputs)x\(width) (\(raw.count) bytes):"
            + tiles.indices.map {
                let s = seconds[$0].sorted()[runs / 2]
                return String(format: "  %@ %.3f ms %.0f GB/s", tiles[$0].map { "r\($0)" } ?? "ggml", s * 1e3, Double(raw.count) / s / 1e9)
            }.joined())
}
