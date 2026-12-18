import Accelerate
import Foundation
import Metal
import OrigamiEngine

private func ggufRequire(_ value: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String) throws {
    guard try value() else { throw EngineError(message()) }
}

/// The GGUF layout the expert checks run: ten experts per layer (a pruned model); layer 0 mixes three encodings (IQ2_XS
/// gate, IQ3_S up, IQ4_NL down), layer 1 is Q2_0 throughout, layer 2 IQ1_M, IQ2_S and Q4_0, the others Q2_0.
private let ggufCheckTypes: [[Int]] = [[17, 21, 20], [42, 42, 42], [29, 22, 2]] + Array(repeating: [42, 42, 42], count: 45)

/// Seeded records of `layer`'s first `count` experts (header, then random valid blocks at the layout's offsets) and, with
/// `dequantized`, their weights as GGUFQuant dequantizes them, [expert][projection][output * width + input].
private func ggufRecords(_ layout: GGUFExperts, layer: Int, count: Int = 10, dequantized: Bool = true) -> (
    records: [[UInt8]], weights: [[[Double]]]
) {
    var random = MatrixRandom(state: 0x6767_0000 + UInt64(layer))
    var records: [[UInt8]] = []
    var weights: [[[Double]]] = []
    for expert in 0..<count {
        var record = [UInt8](repeating: 0xEE, count: layout.recordBytes)
        var matrices: [[Double]] = []
        record.withUnsafeMutableBytes { layout.prepare($0, layer: layer, expert: expert) }
        for part in layout.layers[layer].parts {
            let raw = randomGGMLBlocks(part.type, values: part.outputs * part.width, &random)
            record.replaceSubrange(part.record..<(part.record + part.bytes), with: raw)
            guard dequantized else { continue }
            var values = [Float](repeating: 0, count: part.outputs * part.width)
            raw.withUnsafeBytes { r in
                values.withUnsafeMutableBufferPointer {
                    GGUFQuant.dequantize(r.baseAddress!, type: part.type, count: $0.count, into: $0.baseAddress!)
                }
            }
            matrices.append(values.map(Double.init))
        }
        records.append(record)
        weights.append(matrices)
    }
    return (records, weights)
}

/// One expert in float64: down(SiLU(gate x) × up x).
private func ggufExpert(_ w: [[Double]], _ x: ArraySlice<Float>) -> [Double] {
    func matvec(_ m: [Double], _ v: [Double], outputs: Int, width: Int) -> [Double] {
        m.withUnsafeBufferPointer { mp in
            v.withUnsafeBufferPointer { vp in
                (0..<outputs).map { o in
                    var s = 0.0
                    vDSP_dotprD(mp.baseAddress! + o * width, 1, vp.baseAddress!, 1, &s, vDSP_Length(width))
                    return s
                }
            }
        }
    }
    let input = x.map(Double.init)
    let gate = matvec(w[0], input, outputs: 640, width: 2560)
    let up = matvec(w[1], input, outputs: 640, width: 2560)
    return matvec(w[2], zip(gate, up).map { $0 / (1 + exp(-$0)) * $1 }, outputs: 2560, width: 640)
}

private func ggufClose(_ actual: [Float], _ expected: [Double], _ tolerance: Double, _ what: String) throws {
    try ggufRequire(actual.count == expected.count, "\(what): \(actual.count) outputs, expected \(expected.count)")
    var error = 0.0
    var norm = 0.0
    for (a, e) in zip(actual, expected) {
        error += (Double(a) - e) * (Double(a) - e)
        norm += e * e
    }
    let relative = (error / max(norm, 1e-30)).squareRoot()
    try ggufRequire(
        norm > 0 && relative < tolerance, "\(what): relative error \(relative) against the float64 reference of the dequantized weights")
}

/// GGUF experts (`gguf-experts`) on every path the engine serves them on agree with a float64 reference of GGUFQuant's
/// dequantized weights (SiLU, products, the rank-weighted sum) within relative 5e-3 (worst seen 1.7e-3, the reduction's bf16
/// output): the ten-expert decode (`evaluate`); its resident-first split into groups of scattered ranks
/// (`diagnosticReadySplit`, the encoded decode's groups), equal bit for bit; the prefill layer command (`evaluateDeviceLayer`,
/// waves 1 and 2; mul_mm at 5, 12 and 16 rows) and the device batches of the 256K tier (`evaluateDeviceBatch`),
/// equal to each other bit for bit. Layers: IQ2_XS, IQ3_S and IQ4_NL mixed; Q2_0; IQ1_M, IQ2_S and Q4_0. The layout is
/// pruned to ten experts, and the prefill read-ahead reads no other. A wrong type, part offset or rank is off by ~100%.
func ggufExpertsMatchReference() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let layout = GGUFExperts(experts: 10, types: ggufCheckTypes)
    ModelLayout.use(.ggufExperts, gguf: layout)
    defer { ModelLayout.use(.affine4Group64) }
    try ggufRequire(PackStore.expertBytes == layout.recordBytes && ModelLayout.routedExperts == 10, "GGUF layout did not switch")
    let data = (0..<3).map { ggufRecords(layout, layer: $0) }
    // Small activations: mul_mm stages them and the products as half, as ggml does.
    let input = (0..<(16 * 2560)).map { BF16.decode(BF16.encode(Float(($0 * 103) % 991 - 495) / 4000)) }
    let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 100_000_000)
    let reader: SourceExpertLoader.Reader = { key, _, destination in
        guard key.layer < 3, key.expert < 10 else {
            throw EngineError("Read expert \(key.expert) of layer \(key.layer), which the model does not have")
        }
        data[key.layer].records[key.expert].withUnsafeBytes { destination.copyMemory(from: $0) }
    }
    try autoreleasepool {
        let kernels = try ReferenceKernels(pinnedUnary: true, ledger: ledger)
        let reductions = try PinnedReductions(ledger: ledger)
        let fused = try FusedExpertExecution(arithmetic: kernels.arithmetic, ledger: ledger, scratchReuse: true)
        let gathered = try GatheredExpertDecode(ledger: ledger, fused: fused, reductions: reductions)
        let ranks = [3, 8, 0, 9, 1, 6, 4, 2, 7, 5]
        let mix: [Float] = (0..<10).map { Float($0 + 1) / 55 }
        let decode = try ExpertExecution(
            device: device, ledger: ledger,
            configuration: ExpertExecutionConfiguration(
                mode: .slabPackedPreferred,
                cacheSlots: 12, slotsPerSlab: 2, demandWindow: 10, readConcurrency: 2), packedAvailable: { false }, reader: reader)
        try decode.beginSequence()
        for layer in 0..<3 {
            let window = try decode.makeWindow(layer: layer, experts: Array(0..<10))
            try window.consumeTen(experts: Array(0..<10)) { buffers in
                let records = buffers.map { GatheredExpertDecode.Record(buffer: $0.buffer, offset: $0.offset) }
                let x = input[0..<2560]
                let actual = try gathered.evaluate(Array(x), records: records, canonicalRanks: ranks, weights: mix)
                var expected = [Double](repeating: 0, count: 2560)
                for e in 0..<10 {
                    for (o, v) in ggufExpert(data[layer].weights[e], x).enumerated() { expected[o] += Double(mix[ranks[e]]) * v }
                }
                try ggufClose(actual, expected, 5e-3, "layer \(layer) decode")
                for first in [[0, 2, 4, 6, 8], [3], [9, 1, 0]] {
                    let split = try gathered.diagnosticReadySplit(
                        Array(x), records: records, canonicalRanks: ranks, weights: mix, firstIndices: first)
                    try ggufRequire(
                        split.map(\.bitPattern) == actual.map(\.bitPattern),
                        "layer \(layer) decode split \(first) differs from the whole group")
                }
                let arrival = try gathered.diagnosticReadySplit(
                    Array(x), records: records, canonicalRanks: ranks,
                    weights: mix, firstIndices: [], groups: [[4], [7], [0, 3, 8], [1, 2, 5, 6, 9]])
                try ggufRequire(
                    arrival.map(\.bitPattern) == actual.map(\.bitPattern),
                    "layer \(layer) incremental arrival differs from the whole group")
            }
        }
        try decode.finishSequence()
        try gathered.trim()

        let prefill = try ExpertExecution(
            device: device, ledger: ledger,
            configuration: ExpertExecutionConfiguration(
                mode: .slabPackedPreferred,
                cacheSlots: 528, slotsPerSlab: 8, demandWindow: 16, readConcurrency: 4, prefillReadAhead: true, prefillLayerCommand: true),
            packedAvailable: { false },
            reader: reader)
        let transfer = try PrefillMoETransfer()
        try prefill.beginSequence()
        for (layer, tokens) in [(0, 12), (1, 16), (2, 5)] {
            var rows: [Int: [(Int, Int)]] = [:]
            for token in 0..<tokens { for rank in 0..<10 { rows[(token * 7 + rank) % 10, default: []].append((token, rank)) } }
            let experts = rows.keys.sorted()
            let x = Array(input[0..<(tokens * 2560)])
            let weights = (0..<(tokens * 10)).map { Float($0 % 17 + 1) / 128 }
            func workspace() throws -> PrefillMoEWorkspace {
                try PrefillMoEWorkspace(
                    input: x, selectedRows: rows,
                    budget: PrefillMoEBudget(ledger: ledger, bytes: PrefillMoEBudget.bytesForScope(tokens: tokens)),
                    transfer: transfer)
            }
            let control = try workspace()
            let candidate = try workspace()
            let batches = try prefill.makeWindow(layer: layer, experts: experts)
            for first in stride(from: 0, to: experts.count, by: 8) {
                let group = Array(experts[first..<min(first + 8, experts.count)])
                try batches.consumeBatch(experts: group) { buffers in
                    try fused.evaluateDeviceBatch(
                        zip(group, buffers).map { expert, buffer in
                            FusedExpertExecution.DeviceJob(
                                expert: expert, slots: rows[expert]!.map { UInt32($0.0 * 10 + $0.1) }, buffer: buffer,
                                groupedExpert: true, simdMatrix: true)
                        }, workspace: control)
                }
            }
            batches.close()
            try prefill.beginPrefillReadAhead(layers: layer + 1)
            for earlier in 0..<layer { try prefill.finishPrefillReadAheadLayer(earlier) }
            let window = try prefill.makeWindow(layer: layer, experts: experts)
            try window.consumeLayer { buffers in
                try fused.evaluateDeviceLayer(
                    experts: experts, buffers: buffers, selectedRows: rows, workspace: candidate,
                    simdMatrix: true, waves: layer == 0 ? 2 : 1)
            }
            try prefill.finishPrefillReadAheadLayer(layer)
            prefill.finishPrefillReadAhead()
            let actual = try candidate.reduce(weights: weights, using: reductions)
            let batched = try control.reduce(weights: weights, using: reductions)
            try ggufRequire(
                actual.map(\.bitPattern) == batched.map(\.bitPattern),
                "layer \(layer) prefill: the layer command differs from the device batches")
            var expected = [Double](repeating: 0, count: tokens * 2560)
            for (expert, positions) in rows {
                for (token, rank) in positions {
                    for (o, v) in ggufExpert(data[layer].weights[expert], x[(token * 2560)..<((token + 1) * 2560)]).enumerated() {
                        expected[token * 2560 + o] += Double(weights[token * 10 + rank]) * v
                    }
                }
            }
            try ggufClose(actual, expected, 5e-3, "layer \(layer) prefill of \(tokens) tokens")
        }
        let read = prefill.snapshot().cache
        try prefill.finishSequence()
        try ggufRequire(read.pinnedSlots == 0, "prefill kept a record pinned")
    }
    try ggufRequire(ledger.snapshot().reserved == 0, "GGUF expert fixture leaked resources")
}

/// A prompt read whole and the same prompt read in two parts (a restored prefix, then the rest) give every row the same
/// GGUF expert bits: a prefill row's result must not depend on how many other rows of the scope share its expert, or a
/// turn that restores part of its prompt diverges from the same prompt read from nothing (seen live 2026-11-28 on
/// IQ3_XXS: a 768-token restore + 23,854 read differed from 24,622 from nothing at the 12th reply token). Each scope runs
/// the prefill layer command; every token routes to all ten experts, so an expert's job is the scope's row count (≤ 8
/// took ggml's mul_mv, more mul_mm). Splits at 3, 8, 9 and 37 of 40 rows (one side ≤ 8 rows, or both above), three
/// layers of mixed types; the reduced rows are compared bit for bit. Also with `gguf_expert_fused_tile`, whose tile runs
/// layers 0 and 1.
func ggufPrefillSplitMatchesWhole() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let layout = GGUFExperts(experts: 10, types: ggufCheckTypes)
    ModelLayout.use(.ggufExperts, gguf: layout)
    defer { ModelLayout.use(.affine4Group64) }
    let data = (0..<3).map { ggufRecords(layout, layer: $0) }
    let tokens = 40
    let input = (0..<(tokens * 2560)).map { BF16.decode(BF16.encode(Float(($0 * 103) % 991 - 495) / 4000)) }
    let weights = (0..<(tokens * 10)).map { Float($0 % 17 + 1) / 128 }
    let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 100_000_000)
    let reader: SourceExpertLoader.Reader = { key, _, destination in
        data[key.layer].records[key.expert].withUnsafeBytes { destination.copyMemory(from: $0) }
    }
    try autoreleasepool {
        let kernels = try ReferenceKernels(pinnedUnary: true, ledger: ledger)
        let reductions = try PinnedReductions(ledger: ledger)
        let fused = try FusedExpertExecution(arithmetic: kernels.arithmetic, ledger: ledger, scratchReuse: true)
        let transfer = try PrefillMoETransfer()
        // One read scope of tokens `range` on `layer`: its reduced rows.
        func scope(_ layer: Int, _ range: Range<Int>, fused tile: Bool) throws -> [Float] {
            var rows: [Int: [(Int, Int)]] = [:]
            for token in 0..<range.count {
                for rank in 0..<10 { rows[((range.lowerBound + token) * 7 + rank) % 10, default: []].append((token, rank)) }
            }
            let experts = rows.keys.sorted()
            let workspace = try PrefillMoEWorkspace(
                input: Array(input[(range.lowerBound * 2560)..<(range.upperBound * 2560)]), selectedRows: rows,
                budget: PrefillMoEBudget(ledger: ledger, bytes: PrefillMoEBudget.bytesForScope(tokens: range.count)),
                transfer: transfer)
            let prefill = try ExpertExecution(
                device: device, ledger: ledger,
                configuration: ExpertExecutionConfiguration(
                    mode: .slabPackedPreferred, cacheSlots: 528, slotsPerSlab: 8, demandWindow: 16, readConcurrency: 4,
                    prefillReadAhead: true, prefillLayerCommand: true),
                packedAvailable: { false }, reader: reader)
            try prefill.beginSequence()
            try prefill.beginPrefillReadAhead(layers: layer + 1)
            for earlier in 0..<layer { try prefill.finishPrefillReadAheadLayer(earlier) }
            let window = try prefill.makeWindow(layer: layer, experts: experts)
            try window.consumeLayer { buffers in
                try fused.evaluateDeviceLayer(
                    experts: experts, buffers: buffers, selectedRows: rows, workspace: workspace, simdMatrix: true, fusedTile: tile)
            }
            try prefill.finishPrefillReadAheadLayer(layer)
            prefill.finishPrefillReadAhead()
            try prefill.finishSequence()
            return try workspace.reduce(weights: Array(weights[(range.lowerBound * 10)..<(range.upperBound * 10)]), using: reductions)
        }
        // With `gguf_expert_fused_tile` too: layers 0 and 1 then run the fused tile, layer 2 (IQ1_M, Q4_0) the default.
        for fused in [false, true] {
            for layer in 0..<3 {
                let whole = try scope(layer, 0..<tokens, fused: fused)
                for split in [3, 8, 9, 37] {
                    let parts = try scope(layer, 0..<split, fused: fused) + scope(layer, split..<tokens, fused: fused)
                    if let row = (0..<tokens).first(where: { r in
                        (r * 2560..<(r + 1) * 2560).contains { parts[$0].bitPattern != whole[$0].bitPattern }
                    }) {
                        throw EngineError(
                            "layer \(layer)\(fused ? " (fused tile)" : ""): read in two parts at row \(split), row \(row) differs from the whole read"
                        )
                    }
                }
            }
        }
    }
    try ggufRequire(ledger.snapshot().reserved == 0, "GGUF split fixture leaked resources")
}

/// `ggufCheckTypes`' banks, ten experts per layer, one after another in a sparse 1 GiB `experts.gguf` in `root`: its
/// path, size and the manifest's layers.
private func ggufCheckFile(_ root: URL) throws -> (
    path: String, size: UInt64, layers: [[(path: String, offset: Int, stride: Int, type: Int, rows: Int, columns: Int)]]
) {
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    let path = root.appendingPathComponent("experts.gguf").path
    let size: UInt64 = 1 << 30
    FileManager.default.createFile(atPath: path, contents: nil)
    let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
    try handle.truncate(atOffset: size)
    try handle.close()
    func bank(_ type: Int, rows: Int, columns: Int, at offset: Int) -> (
        path: String, offset: Int, stride: Int, type: Int, rows: Int, columns: Int
    ) {
        let (block, bytes) = GGUFQuant.sizes[type]!
        return (path, offset, rows * (columns / block) * bytes, type, rows, columns)
    }
    // Ten experts per layer, layer 0 mixed (IQ2_XS, IQ3_S, IQ4_NL), the others Q2_0; banks one after another.
    var layers: [[(path: String, offset: Int, stride: Int, type: Int, rows: Int, columns: Int)]] = []
    var cursor = 0
    for types in ggufCheckTypes {
        var list: [(path: String, offset: Int, stride: Int, type: Int, rows: Int, columns: Int)] = []
        for (type, shape) in zip(types, [(640, 2560), (640, 2560), (2560, 640)]) {
            list.append(bank(type, rows: shape.0, columns: shape.1, at: cursor))
            cursor += 10 * list.last!.stride
        }
        layers.append(list)
    }
    try ggufRequire(UInt64(cursor) <= size, "the fixture's banks do not fit its file")
    return (path, size, layers)
}

/// `gguf-experts.json` is untrusted input: a manifest of real banks (in a sparse file) gives the layout its records are
/// read with (16-byte aligned parts after the header, the slot the largest layer's record), and a manifest with another
/// format, a layer missing, a type without a kernel, a shape off the architecture, a bank past its file, a relative path or
/// a file of another size is refused with a coded error.
func ggufExpertManifestBounds() throws {
    let root = CheckFixtures.scratch.appendingPathComponent("gguf-manifest-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let (path, size, layers) = try ggufCheckFile(root)
    let valid = try GGUFExperts(manifest: GGUFExperts.manifest(experts: 10, files: [(path, size)], layers: layers))
    let parts = valid.layers[0].parts
    try ggufRequire(
        valid.experts == 10 && parts.map(\.type) == [17, 21, 20] && parts[0].record == 16
            && parts.allSatisfy({ $0.record % 16 == 0 }) && parts[1].record >= parts[0].record + parts[0].bytes
            && valid.recordBytes == valid.layers.map(\.bytes).max() && valid.recordBytes % 16 == 0
            && parts[2].offset == layers[0][2].offset
            && valid == GGUFExperts(manifest: GGUFExperts.manifest(experts: 10, files: [(path, size)], layers: layers)),
        "the manifest's layout differs from its banks")
    func refused(_ what: String, _ data: Data, code: String = "model_incompatible") throws {
        do { _ = try GGUFExperts(manifest: data) } catch let error as EngineError where error.code == code { return }
        throw EngineError("A manifest with \(what) was accepted")
    }
    func edited(_ change: (inout [String: Any]) -> Void) throws -> Data {
        var object =
            try JSONSerialization.jsonObject(with: GGUFExperts.manifest(experts: 10, files: [(path, size)], layers: layers))
            as! [String: Any]
        change(&object)
        return try JSONSerialization.data(withJSONObject: object)
    }
    func part(_ object: inout [String: Any], layer: Int, _ name: String, _ key: String, _ value: Any) {
        var list = object["layers"] as! [[String: Any]]
        var entry = list[layer][name] as! [String: Any]
        entry[key] = value
        list[layer][name] = entry
        object["layers"] = list
    }
    try refused("another format", edited { $0["format"] = "origami-gguf-experts-v0" })
    try refused("47 layers", edited { $0["layers"] = Array(($0["layers"] as! [Any]).dropLast()) })
    try refused("9 experts", edited { $0["experts"] = 9 })
    try refused("a type without a kernel", edited { part(&$0, layer: 3, "up", "type", 43) })
    try refused("a shape off the architecture", edited { part(&$0, layer: 0, "down", "rows", 640) })
    try refused("a bank past its file", edited { part(&$0, layer: 47, "down", "offset", Int(size) - 1000) })
    try refused("a negative offset", edited { part(&$0, layer: 5, "gate", "offset", -16) })
    try refused("a relative path", edited { $0["files"] = [["path": "experts.gguf", "size": Int(size)]] })
    try refused("a file of another size", edited { $0["files"] = [["path": path, "size": Int(size) + 1]] }, code: "model_incomplete")
    try refused("a size that is a boolean", edited { part(&$0, layer: 1, "gate", "rows", true) })
    try refused("no JSON", Data("{".utf8))
}

/// The hot copy of GGUF experts (`HotCopy.qwenKeeper`, a low-bit variant's): a record in the copy is its layer's own
/// bytes, not the cache slot's (the largest layer's), an expert the pruned GGUF lacks has none, and
/// `PackStore.readInternalExpert` fills a slot with the same bytes from the copy as from the GGUF (the slot's padding
/// zeroed over what it held), counting the copy's reads and bytes; a key the copy lacks is read from the GGUF. Given a
/// slot's room, a copy read is whole 4 KiB pages (W6): the record's CRC still matches, and the bytes equal the GGUF's.
func ggufExpertsHotCopyMatchesGGUF() throws {
    let root = CheckFixtures.scratch.appendingPathComponent("gguf-hot-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let (path, size, layers) = try ggufCheckFile(root)
    // Seeded bytes over layers 0 (mixed types, the largest record) and 1 (Q2_0, a smaller one); the rest reads as zeros.
    let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
    try handle.write(contentsOf: Data((0..<layers[2][0].offset).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ $0 >> 9 &+ 7) }))
    try handle.close()
    let layout = try GGUFExperts(manifest: GGUFExperts.manifest(experts: 10, files: [(path, size)], layers: layers))
    ModelLayout.use(.ggufExperts, gguf: layout)
    defer { ModelLayout.use(.affine4Group64) }
    let model = try ModelSource(fixture: root, spans: [:], gguf: layout)
    let keys = [1, 2, ModelContract.experts + 4]
    let small = layout.layers[1].bytes
    try ggufRequire(
        small < layout.recordBytes && model.hotCopyRecordBytes(keys[2]) == small && model.hotCopyRecordBytes(1) == layout.layers[0].bytes
            && model.hotCopyRecordBytes(10) == nil && model.expertsLocation.path == path,
        "a copy's record is not its layer's own bytes")
    func read(_ store: PackStore, _ key: Int, original: Bool = false) throws -> [UInt8] {
        var slot = [UInt8](repeating: 0xff, count: ExpertSlotShape.slotBytes(record: PackStore.expertBytes))
        try slot.withUnsafeMutableBytes { whole in
            let record = UnsafeMutableRawBufferPointer(rebasing: whole[..<PackStore.expertBytes])
            original
                ? try store.readExpert(
                    layer: key / ModelContract.experts, expert: key % ModelContract.experts, into: record, source: .original)
                : try store.readInternalExpert(
                    ExpertKey(layer: key / ModelContract.experts, expert: key % ModelContract.experts), into: record, room: whole.count)
        }
        return Array(slot[..<PackStore.expertBytes])
    }
    let source = try PackStore(model: model)
    let copy = try HotCopy.write(
        source: source, keys: keys, folder: root.appendingPathComponent("hot"), identity: PackStore.hotCopyIdentity(model))
    try ggufRequire(
        copy.slots.map(\.bytes).sorted() == keys.map { UInt64((model.hotCopyRecordBytes($0)! + 16383) / 16384 * 16384) }.sorted(),
        "the copy's slots are not its records' sizes")
    let serving = try PackStore(model: model)
    let expected = try (keys + [3]).map { try read(serving, $0, original: true) }
    try ggufRequire(Set(expected).count == 4 && expected[2][small...].allSatisfy { $0 == 0 }, "the fixture's records do not differ")
    serving.attachHotCopy(HotCopy.open(folder: copy.folder, identity: PackStore.hotCopyIdentity(model), source: serving))
    let held = keys.map { model.hotCopyRecordBytes($0)! }
    try ggufRequire(held.contains { $0 % 4096 != 0 }, "no record of the fixture ends inside a page")
    let before = serving.attachedHotCopy!.file.readBytes
    for (index, key) in keys.enumerated() {
        try ggufRequire(try read(serving, key) == expected[index], "record \(key) from the copy differs from the GGUF's")
    }
    let pages = serving.attachedHotCopy!.file.readBytes - before
    try ggufRequire(
        pages == UInt64(held.map { ExpertSlotShape.slotBytes(record: $0) }.reduce(0, +)), "copy reads took \(pages) bytes, not whole pages")
    let status = serving.status()
    try ggufRequire(
        status.hotCopyReads == 3 && status.hotCopyBytes == UInt64(2 * layout.layers[0].bytes + small),
        "copy reads \(status.hotCopyReads), bytes \(status.hotCopyBytes)")
    try ggufRequire(try read(serving, 3) == expected[3] && serving.status().hotCopyReads == 3, "a key the copy lacks")
}

/// Queued decode of GGUF experts (`GGUFExpertKernels.encodeDeferredGroup`): a group queued before its records are known,
/// then filled by the host or by the GPU's residency lookup, computes the joined ready group's bytes bit for bit (one row)
/// on seeded records of the types the published low-bit files use: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S and IQ2_S gate and up
/// with Q2_0 or IQ4_NL down, and Q2_0 throughout. An empty fill writes nothing (`deferredGroupParity`).
func ggufQueuedDecodeMatchesJoined() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let types = [[16, 16, 42], [17, 17, 20], [18, 18, 42], [21, 21, 20], [22, 22, 42], [42, 42, 42]]
    let layout = GGUFExperts(experts: 10, types: types + Array(repeating: [42, 42, 42], count: ModelContract.layers - types.count))
    ModelLayout.use(.ggufExperts, gguf: layout)
    defer { ModelLayout.use(.affine4Group64) }
    let data = types.indices.map { ggufRecords(layout, layer: $0).records }
    let ledger = try MemoryLedger(ceiling: 1_000_000_000, transientMargin: 100_000_000)
    let reader: SourceExpertLoader.Reader = { key, _, destination in
        guard key.layer < types.count, key.expert < 10 else { throw EngineError("Read a record the fixture does not have") }
        data[key.layer][key.expert].withUnsafeBytes { destination.copyMemory(from: $0) }
    }
    try autoreleasepool {
        let kernels = try ReferenceKernels(pinnedUnary: true, ledger: ledger)
        let reductions = try PinnedReductions(ledger: ledger)
        let fused = try FusedExpertExecution(arithmetic: kernels.arithmetic, ledger: ledger, scratchReuse: true)
        let gathered = try GatheredExpertDecode(ledger: ledger, fused: fused, reductions: reductions)
        let decode = try ExpertExecution(
            device: device, ledger: ledger,
            configuration: ExpertExecutionConfiguration(
                mode: .slabPackedPreferred, cacheSlots: 12, slotsPerSlab: 2, demandWindow: 10, readConcurrency: 2),
            packedAvailable: { false }, reader: reader)
        try decode.beginSequence()
        let input = (0..<2560).map { BF16.decode(BF16.encode(Float(($0 * 103) % 991 - 495) / 4000)) }
        for layer in types.indices {
            let window = try decode.makeWindow(layer: layer, experts: Array(0..<10))
            try window.consumeTen(experts: Array(0..<10)) { buffers in
                let records = buffers.map { GatheredExpertDecode.Record(buffer: $0.buffer, offset: $0.offset) }
                try gathered.deferredGroupParity(
                    records: Array(records.prefix(7)), canonicalRanks: [3, 8, 0, 9, 1, 6, 4], input: input, layer: layer)
            }
        }
        try decode.finishSequence()
        try gathered.trim()
    }
    try ggufRequire(ledger.snapshot().reserved == 0, "GGUF queued decode fixture leaked resources")
}

/// `ORIGAMI_KERNEL_PROFILE` (`KernelProfile`): one token's ten GGUF experts as production runs them (IQ3_XXS gate and
/// up, IQ4_NL down; the joined group, the ten-rank reduction, then queued groups filled by the host and by the GPU)
/// give the same bytes with the profile running as without it, and the profile reports each kernel with GPU time, its
/// encoders and dispatches, its noted bytes (a queued group's from the GPU-written count) and the command's label.
func kernelProfileBitwise() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw FixtureUnavailable(description: "no Metal device")
    }
    let layout = GGUFExperts(experts: 10, types: Array(repeating: [18, 18, 20], count: ModelContract.layers))
    ModelLayout.use(.ggufExperts, gguf: layout)
    defer { ModelLayout.use(.affine4Group64) }
    let data = ggufRecords(layout, layer: 0).records
    let input = (0..<2560).map { BF16.decode(BF16.encode(Float(($0 * 103) % 991 - 495) / 4000)) }
    func zeroed(_ n: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: n, options: .storageModeShared) else { throw EngineError("No check buffer") }
        memset(b.contents(), 0, n)
        return b
    }
    /// The joined group and reduction's output and the group's down rows; the queued groups check themselves.
    func run() throws -> [UInt8] {
        try autoreleasepool {
            let ledger = try MemoryLedger(ceiling: 1_000_000_000, transientMargin: 100_000_000)
            let kernels = try ReferenceKernels(pinnedUnary: true, ledger: ledger)
            let reductions = try PinnedReductions(ledger: ledger)
            let fused = try FusedExpertExecution(arithmetic: kernels.arithmetic, ledger: ledger, scratchReuse: true)
            let gathered = try GatheredExpertDecode(ledger: ledger, fused: fused, reductions: reductions)
            let records = try data.map { bytes -> GatheredExpertDecode.Record in
                let b = try zeroed(bytes.count)
                bytes.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                return .init(buffer: b, offset: 0)
            }
            let x = try zeroed(2560 * 2)
            for i in 0..<2560 { x.contents().assumingMemoryBound(to: UInt16.self)[i] = BF16.encode(input[i]) }
            let weights = try zeroed(40)
            for i in 0..<10 { weights.contents().assumingMemoryBound(to: Float.self)[i] = Float(i + 1) / 55 }
            let region = try GatheredExpertDecode.RegionBuffers(
                gate: zeroed(10 * 640 * 4), up: zeroed(10 * 640 * 4), product: zeroed(10 * 2560 * 4),
                down: zeroed(10 * 2560 * 4), descriptors: zeroed(gathered.regionArgumentBufferBytes), ranks: zeroed(40))
            let output = try zeroed(2560 * 4)
            guard let command = queue.makeCommandBuffer() else { throw EngineError("No check command") }
            command.label = "profile-check-region 0"
            try gathered.encodeRegion(
                command, inputBF16: x, weights: weights, records: records, canonicalRanks: [3, 8, 0, 9, 1, 6, 4, 2, 7, 5], output: output,
                buffers: region)
            command.commit()
            try command.waitBounded()
            guard command.status == .completed else { throw EngineError.gpu("Profile check command failed", command.error) }
            try gathered.deferredGroupParity(
                records: Array(records.prefix(7)), canonicalRanks: [3, 8, 0, 9, 1, 6, 4], input: input, layer: 0)
            try gathered.trim()
            return [UInt8](UnsafeRawBufferPointer(start: output.contents(), count: output.length))
                + [UInt8](UnsafeRawBufferPointer(start: region.down.contents(), count: region.down.length))
        }
    }
    KernelProfile.stop()
    let plain = try run()
    let profile = try KernelProfile.start()
    defer { KernelProfile.stop() }
    let profiled = try run()
    try ggufRequire(plain == profiled, "the profiled experts' bytes differ from the unprofiled ones")
    let gate = "kernel_mul_mv_batch_iq3_xxs_f32 [2560x640]"
    let gathered = "kernel_mul_mv_gather2_iq3_xxs_f32 [2560x640 x2]"  // gate and up of one type: one dispatch
    // Gate and up: 10 matrices of 640 rows of 980 bytes, a 2560-float input and 640 outputs each; the queued groups ran
    // 7 (host-filled), 0 and 5 (GPU-filled) records.
    let perMatrix = 640 * 980 + 2560 * 4 + 640 * 4
    var values: [String: Double] = [:]
    for _ in 0..<100 {
        values = profile.snapshot()
        if values["kernel_encoders." + gathered] == 3 { break }
        usleep(10_000)
    }
    try ggufRequire(values["kernel_encoders." + gate] ?? 0 >= 2, "no gate and up encoders in \(values.keys.sorted())")
    try ggufRequire((values["kernel_seconds." + gate] ?? 0) > 0, "no GPU time for \(gate)")
    try ggufRequire(
        values["kernel_encoders." + gathered] == 3, "queued gate and up encoders \(values["kernel_encoders." + gathered] ?? -1)")
    try ggufRequire(
        values["kernel_bytes." + gathered] == Double(12 * 2 * perMatrix), "queued bytes \(values["kernel_bytes." + gathered] ?? -1)")
    try ggufRequire(values["command_count.profile-check-region"] == 1, "no command label in \(values.keys.sorted())")
    try ggufRequire(values["kernel_profile_unresolved"] == 0, "unresolved spans")
    let joinedBytes = values["kernel_bytes." + gate] ?? 0
    try ggufRequire(joinedBytes > 0 && Int(joinedBytes) % perMatrix == 0, "joined gate and up bytes \(joinedBytes)")
}

/// `ORIGAMI_KERNEL_PROFILE` in a request record: a long prompt runs hundreds of kernel shapes, and a record past
/// `HTTPRequestMetrics`' 128 KB is dropped whole (the profile once lost a live request's record that way). Each phase
/// reports its 40 costliest kernels and the rest as `other` (`KernelProfile.phase`), so a record with a real profiled
/// kernel, 600 more kernels in each of two phases and the 178 ordinary counters reaches `RequestRecorder`'s file with its
/// `kernel_seconds` keys; the unbounded keys it used to carry would not.
func kernelProfileRequestRecord() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw FixtureUnavailable(description: "no Metal device")
    }
    let profile = try KernelProfile.start()
    defer { KernelProfile.stop() }
    let library = try device.makeLibrary(
        source: "kernel void profile_record_touch(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] += 1u; }",
        options: nil)
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "profile_record_touch")!)
    guard let target = device.makeBuffer(length: 4096, options: .storageModeShared), let command = queue.makeCommandBuffer(),
        let e = command.makeComputeCommandEncoder()
    else { throw EngineError("No check command") }
    command.label = "profile-record 1"
    e.setComputePipelineState(pipeline)
    e.setBuffer(target, offset: 0, index: 0)
    e.dispatchThreads(MTLSize(width: 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    var real: [String: Double] = [:]
    for _ in 0..<100 where real["kernel_encoders.profile_record_touch"] == nil {
        usleep(10_000)
        real = profile.snapshot()
    }
    try ggufRequire(real["kernel_encoders.profile_record_touch"] == 1, "the profiled kernel is missing from \(real.keys.sorted())")
    var now = real
    for i in 0..<600 {
        let name = "kernel_mul_mm_batch_iq3_xxs_f32 [\(2560 + i)x640 tile]"
        // Shorter than any real kernel, so the real one ranks first.
        (now["kernel_seconds." + name], now["kernel_encoders." + name]) = (1e-9 * Double(i + 1), 2)
        (now["kernel_dispatches." + name], now["kernel_bytes." + name]) = (2, 1e9)
    }
    var counters: [String: Double] = [:]
    for i in 0..<178 { counters["generation.counter_\(i)_with_a_name_this_long"] = Double(i) * 1.5 }
    let bounded = counters.merging(KernelProfile.phase(now, since: [:], phase: "prefill_and_prepare")) { $1 }
        .merging(KernelProfile.phase(now, since: [:], phase: "generation")) { $1 }
    var unbounded = counters
    for phase in ["prefill_and_prepare", "generation"] { for (k, v) in now { unbounded[phase + "." + k] = v } }
    try ggufRequire(
        try JSONSerialization.data(withJSONObject: ["phase_counters": unbounded]).count > 128 * 1_024,
        "the unbounded profile keys fit a record: the fixture no longer shows the loss")
    let root = CheckFixtures.scratch.appendingPathComponent("profile-record-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let recorder = try RequestRecorder(folder: root)
    let metrics = HTTPRequestMetrics(scope: "check") { recorder.record($0, units: [:]) }
    let lifecycle = metrics.begin()
    lifecycle.fields(["phase_counters": bounded])
    metrics.finish(lifecycle, outcome: "completed")
    var rows: [[String: Any]] = []
    for _ in 0..<200 where rows.isEmpty {
        usleep(10_000)
        let files = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        for url in files where url.lastPathComponent.hasPrefix("requests-") {
            rows = String(decoding: (try? Data(contentsOf: url)) ?? Data(), as: UTF8.self).split(separator: "\n").compactMap {
                (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any]
            }
        }
    }
    let written = rows.first?["phase_counters"] as? [String: Double] ?? [:]
    try ggufRequire(!written.isEmpty, "the profiled request left no record")
    try ggufRequire(written["generation.kernel_encoders.profile_record_touch"] == 1, "the real kernel's counters are missing")
    try ggufRequire((written["generation.kernel_seconds.profile_record_touch"] ?? 0) > 0, "the real kernel has no GPU time")
    try ggufRequire(written["generation.command_count.profile-record"] == 1, "the command label is missing")
    let kernels = Set(written.keys.filter { $0.hasPrefix("generation.kernel_seconds.") })
    try ggufRequire(kernels.count == KernelProfile.reportedKernels + 1, "\(kernels.count) kernels reported, not 40 and other")
    try ggufRequire(written["generation.kernel_encoders.other"] == Double(2 * (601 - KernelProfile.reportedKernels)), "other's encoders")
    // The serve-log table of a phase (`KernelProfile.report`): a header, 41 kernels eight a line, the labels.
    let lines = KernelProfile.report(now, since: [:], phase: "reply", tokens: 10, unit: "token")
    try ggufRequire(
        lines.count == 1 + 6 + 1 && lines[0].hasPrefix("kernel profile, reply (10 tokens): ") && lines[1].contains("profile_record_touch")
            && lines[6].contains("other ") && lines[7].contains("profile-record"), "report lines \(lines)")
}

/// `gguf_expert_fused_tile` (`GGUFExpertKernels.encodeFusedTileRun`, Splash's MMA tile) against the default prompt tiles
/// (`encodeTileRun`, ggml's mul_mm) and a float64 reference of GGUFQuant's dequantized weights, on layers that use each
/// type the tile decodes (the IQ2/IQ3 types as gate and up over a Q2_0 or IQ4_NL down) and a mixed one (IQ2_XS, IQ3_S):
/// - the execution key is off when absent and refused unless boolean;
/// - the tile decodes every group of random blocks (one of scale -0.0, one of 65504) to ggml's `dequantize_<type>` values,
///   bit for bit;
/// - one run of experts of 1, 5, 20, 33, 140 and 256 rows (bf16 rows in ±0.12 with -0.0 and ±3e-20 among them; the
///   33-row expert's rows 16 times larger, past what the default's half staging holds) stays within relative 2e-3 of
///   the reference per row (L2), as close as the default is (worst seen: tile 4.3e-4, default 5.2e-4), and within the
///   same of the default where the default is finite;
/// - a row's bits do not depend on the other rows of its expert, tile or run (its expert split 33 + 107 after another
///   expert's 5 rows, or a 1-row job each), and a second run gives the same bits.
/// Then times both on 1.1K-token layers (450 experts x 25 rows, and x 20) and a 7K-token one (480 x 140) of IQ3_XXS gate and up
/// and IQ4_NL down, 64 distinct records, runs of at most 128 experts and 2048 rows as the layer command cuts them,
/// interleaved, and prints the GPU times to stderr (indicative: the default's times leave out its scatter pass).
func ggufExpertFusedTile() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw FixtureUnavailable(description: "no Metal device")
    }
    guard device.argumentBuffersSupport == .tier2 else { throw FixtureUnavailable(description: "no argument buffers tier 2") }
    // The key: off when absent, a boolean only.
    let source = CheckFixtures.file("config/prefill-layer-command-8192.json")
    let original = try JSONSerialization.jsonObject(with: Data(contentsOf: source)) as! [String: Any]
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("origami-fused-tile-" + UUID().uuidString + ".json")
    defer { try? FileManager.default.removeItem(at: url) }
    func load(_ value: Any?) throws -> RuntimeConfiguration {
        var object = original
        var execution = object["execution"] as! [String: Any]
        execution["gguf_expert_fused_tile"] = value
        object["execution"] = execution
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        return try RuntimeConfiguration.load(url)
    }
    try ggufRequire(
        try !load(nil).experts.ggufFusedTile && !load(false).experts.ggufFusedTile && load(true).experts.ggufFusedTile,
        "gguf_expert_fused_tile was not honoured")
    for value in [1, "true"] as [Any] {
        var refused = false
        do { _ = try load(value) } catch is EngineError { refused = true }
        try ggufRequire(refused, "gguf_expert_fused_tile \(value) was admitted")
    }
    let kernels = try GGUFExpertKernels(device: device)
    let types = GGMLMatrixKernels.tileTypes.sorted()
    for type in types {
        var random = MatrixRandom(state: 0x7469_6C65 + UInt64(type))
        let (block, bytes) = GGUFQuant.sizes[type]!
        var raw = randomGGMLBlocks(type, values: 64 * block, &random)
        (raw[0], raw[1], raw[bytes], raw[bytes + 1]) = (0, 0x80, 0xFF, 0x7B)
        let (tile, ggml) = try kernels.matrices.tileDecodeCheck(type: type, blocks: raw, groups: 2 * block)
        if let i = tile.indices.first(where: { tile[$0] != ggml[$0] }) {
            throw EngineError("\(GGUFQuant.name(type)) value \(i): the tile decodes \(tile[i]), ggml \(ggml[i]) (half bits)")
        }
    }
    func buffer(_ bytes: Int) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else { throw EngineError("No check buffer") }
        memset(b.contents(), 0, b.length)
        return b
    }
    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        let b = try buffer(values.count * MemoryLayout<T>.stride)
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return b
    }
    func floats(_ b: MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: count))
    }
    /// GPU seconds of `body`'s dispatches in one command on a concurrent encoder, as the layer command encodes them.
    func command(_ body: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
        guard let c = queue.makeCommandBuffer(), let e = c.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw EngineError("No check command")
        }
        try body(e)
        e.endEncoding()
        c.commit()
        c.waitUntilCompleted()
        guard c.status == .completed else { throw EngineError.gpu("Fused tile check command failed", c.error) }
        return c.gpuEndTime - c.gpuStartTime
    }
    // Down has 640 inputs: a 32- or 64-value block type (IQ4_NL, Q2_0) under the 256-value IQ types' gate and up.
    let layerTypes = [
        [16, 16, 42], [17, 17, 20], [18, 18, 42], [21, 21, 20], [22, 22, 42], [20, 20, 20], [42, 42, 42], [17, 21, 20], [18, 18, 20],
    ]
    let layout = GGUFExperts(
        experts: 10, types: layerTypes + Array(repeating: [42, 42, 42], count: ModelContract.layers - layerTypes.count))
    let jobRows = [1, 5, 20, 33, 140, 256]
    let starts = jobRows.indices.map { jobRows[..<$0].reduce(0, +) }
    let total = jobRows.reduce(0, +)
    let large = starts[3]..<(starts[3] + jobRows[3])
    var random = MatrixRandom(state: 0x6675_7365)
    let input: [UInt16] = (0..<(total * 2560)).map { i in
        var v = random.unit() * 0.12
        if i % 97 == 0 { v = -0.0 } else if i % 89 == 0 { v = v < 0 ? -3e-20 : 3e-20 }
        return BF16.encode(large.contains(i / 2560) ? v * 16 : v)
    }
    let x = input.map(BF16.decode)
    let rowsIn = try buffer(input)
    let identity = try buffer((0..<UInt32(total)).map { $0 })
    let (gate, up, oldOut, product, newOut) = try (
        buffer(total * 640 * 4), buffer(total * 640 * 4), buffer(total * 2560 * 4), buffer(total * 640 * 4), buffer(total * 2560 * 4)
    )
    // Row independence: job 5's rows 0..<5, job 4's rows split 33 + 107, then job 5's rows 5..<25 as 1-row jobs.
    let order = Array(starts[5]..<(starts[5] + 5)) + Array(starts[4]..<starts[5]) + Array((starts[5] + 5)..<(starts[5] + 25))
    let splitIn = try buffer(order.flatMap { input[($0 * 2560)..<(($0 + 1) * 2560)] })
    let splitJobs = [5, 4, 4] + Array(repeating: 5, count: 20)
    let splitRows = [5, 33, 107] + Array(repeating: 1, count: 20)
    let (splitProduct, splitOut) = try (buffer(order.count * 640 * 4), buffer(order.count * 2560 * 4))
    var worst = (tile: 0.0, ggml: 0.0, apart: 0.0)
    for (layer, typesOfLayer) in layerTypes.enumerated() {
        let what = typesOfLayer.map(GGUFQuant.name).joined(separator: "/")
        let (bytes, weights) = ggufRecords(layout, layer: layer, count: jobRows.count)
        let records = try bytes.map { (buffer: try buffer($0), offset: 0) }
        func fused(_ e: MTLComputeCommandEncoder, _ jobs: [Int], _ rows: [Int], _ input: MTLBuffer, _ product: MTLBuffer, _ out: MTLBuffer)
            throws
        {
            try kernels.encodeFusedTileRun(
                e, records: jobs.map { records[$0] }, rows: rows, input: input, product: product, output: out, slots: identity,
                slotsOffset: 0, layout: layout)
        }
        _ = try command { e in
            try kernels.encodeTileRun(
                e, records: records, rows: jobRows, input: rowsIn, gate: gate, up: up, output: oldOut, layout: layout)
            try fused(e, Array(jobRows.indices), jobRows, rowsIn, product, newOut)
            try fused(e, splitJobs, splitRows, splitIn, splitProduct, splitOut)
        }
        let (old, new, split) = (floats(oldOut, total * 2560), floats(newOut, total * 2560), floats(splitOut, order.count * 2560))
        _ = try command { try fused($0, Array(jobRows.indices), jobRows, rowsIn, product, newOut) }
        guard floats(newOut, total * 2560).map(\.bitPattern) == new.map(\.bitPattern) else {
            throw EngineError("\(what): two runs of the fused tile differ")
        }
        for (at, row) in order.enumerated()
        where split[(at * 2560)..<((at + 1) * 2560)].map(\.bitPattern) != new[(row * 2560)..<((row + 1) * 2560)].map(\.bitPattern) {
            throw EngineError("\(what): row \(row) differs when its expert's rows are split or share a run with others")
        }
        func relative(_ a: ArraySlice<Float>, _ b: [Double]) -> Double {
            var (error, norm) = (0.0, 0.0)
            for (u, v) in zip(a, b) { (error, norm) = (error + (Double(u) - v) * (Double(u) - v), norm + v * v) }
            return (error / max(norm, 1e-300)).squareRoot()
        }
        for (job, rows) in jobRows.enumerated() {
            for r in Set([0, rows - 1] + Array(stride(from: 0, to: rows, by: 7))) {
                let row = starts[job] + r
                let span = (row * 2560)..<((row + 1) * 2560)
                let reference = ggufExpert(weights[job], x[span])
                let tile = relative(new[span], reference)
                guard tile.isFinite, tile < 2e-3 else {
                    throw EngineError("\(what): row \(r) of the \(rows)-row expert is \(tile) from the float64 reference")
                }
                worst.tile = max(worst.tile, tile)
                guard old[span].allSatisfy(\.isFinite) else {
                    guard large.contains(row) else { throw EngineError("\(what): the default is not finite on row \(row)") }
                    continue
                }
                let ggml = relative(old[span], reference)
                let apart = relative(new[span], old[span].map(Double.init))
                guard apart < 2e-3, tile < 2e-3 + ggml else {
                    throw EngineError(
                        "\(what): row \(r) of the \(rows)-row expert: \(tile) from the reference, the default \(ggml), apart \(apart)")
                }
                worst = (worst.tile, max(worst.ggml, ggml), max(worst.apart, apart))
            }
        }
    }
    var report =
        "gguf_expert_fused_tile: relative to float64, tile \(worst.tile), default \(worst.ggml); tile against default \(worst.apart)"
    // Timing, IQ3_XXS gate and up, IQ4_NL down (the last layer above).
    let timed = layerTypes.count - 1
    let pool = try ggufRecords(layout, layer: timed, count: 64, dequantized: false).records.map { (buffer: try buffer($0), offset: 0) }
    let scratchIn = try buffer((0..<(2048 * 2560)).map { BF16.encode(Float(($0 * 103) % 991 - 495) / 4000) })
    let (g2, u2, o2, p2, n2) = try (
        buffer(2048 * 640 * 4), buffer(2048 * 640 * 4), buffer(2048 * 2560 * 4), buffer(2048 * 640 * 4), buffer(2048 * 2560 * 4)
    )
    let slots = try buffer((0..<UInt32(2048)).map { $0 })
    for (experts, rows) in [(450, 25), (450, 20), (480, 140)] {
        // The layer command's runs: consecutive experts, at most 128 and 2048 rows.
        var runs: [[Int]] = [[]]
        for z in 0..<experts {
            if runs[runs.count - 1].count == 128 || (runs[runs.count - 1].count + 1) * rows > 2048 { runs.append([]) }
            runs[runs.count - 1].append(z)
        }
        func layerSeconds(_ fusedTile: Bool) throws -> Double {
            try command { e in
                for run in runs {
                    let records = run.map { pool[$0 % pool.count] }
                    let counts = Array(repeating: rows, count: run.count)
                    if fusedTile {
                        try kernels.encodeFusedTileRun(
                            e, records: records, rows: counts, input: scratchIn, product: p2, output: n2, slots: slots, slotsOffset: 0,
                            layout: layout)
                    } else {
                        try kernels.encodeTileRun(
                            e, records: records, rows: counts, input: scratchIn, gate: g2, up: u2, output: o2, layout: layout)
                    }
                    e.memoryBarrier(scope: .buffers)
                }
            }
        }
        _ = try (layerSeconds(false), layerSeconds(true))
        var (old, new): ([Double], [Double]) = ([], [])
        for _ in 0..<7 {
            old.append(try layerSeconds(false))
            new.append(try layerSeconds(true))
        }
        let (a, b) = (old.sorted()[3] * 1000, new.sorted()[3] * 1000)
        let tokens = Double(experts * rows) / 10
        report += String(
            format: "; %d experts x %d rows: default %.2f ms (%.3f ms/token), fused %.2f ms (%.3f ms/token), %.2fx", experts, rows, a,
            a / tokens, b, b / tokens, a / b)
    }
    FileHandle.standardError.write(Data((report + "\n").utf8))
}
