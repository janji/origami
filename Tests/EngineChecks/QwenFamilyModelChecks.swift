import CryptoKit
import Foundation
import Metal
import OrigamiEngine

/// A qwen4exp GGUF of hidden width 256 with random weights: five layers (the fourth attends), 16 experts of which four a
/// token, and the head counts of Qwen3.8-Flash-Next (24 heads, 48 value heads) or Qwen4-35B-A3B (16 and 32). `merged`: layer 0
/// has its matrices merged as llama.cpp writes them.
func qwenFamilyFixture(in folder: URL, little: Bool, merged: Bool = false, hidden h: Int = 256) throws -> URL {
    let (heads, valueHeads, lowRank, experts, width) = (little ? 16 : 24, little ? 32 : 48, 32, 16, 64)
    let (wide, inner, vocab, layers, perHead) = (4 * h, valueHeads * 128, 512, 5, 256)
    let conv = 4096 + inner
    var tensors: [(String, [Int], Int)] = []
    var fills: [String: (scale: Float, center: Float)] = [:]
    func add(_ name: String, _ dims: [Int], _ type: Int = 0, scale: Float? = nil, center: Float = 0) {
        tensors.append((name + ".weight", dims, type))
        fills[name + ".weight"] = (scale ?? (3 / Float(dims.last!)).squareRoot(), center)
    }
    for l in 0..<layers {
        let b = "blk.\(l)."
        let whole = merged && l == 0
        for part in ["hc_attn", "hc_ffn"] {
            add(b + part + "_norm", [wide], scale: 0.1, center: 1)
            add(b + part + "_up", [wide, lowRank])
            if whole {
                add(b + part + "_down_inject", [lowRank + 4, wide])
            } else {
                add(b + part + "_down", [lowRank, wide])
                add(b + part + "_inject", [4, wide])
            }
        }
        if l % 4 != 3 {
            if whole {
                add(b + "attn_qkv_gate", [conv + inner, h])
                add(b + "ssm_beta_alpha", [2 * valueHeads, h])
            } else {
                add(b + "attn_qkv", [conv, h])
                add(b + "attn_gate", [inner, h])
                add(b + "ssm_beta", [valueHeads, h])
                add(b + "ssm_alpha", [valueHeads, h])
            }
            tensors += [(b + "ssm_a", [valueHeads], 0), (b + "ssm_dt.bias", [valueHeads], 0)]
            (fills[b + "ssm_a"], fills[b + "ssm_dt.bias"]) = ((0.01, -0.03), (0.3, 0))
            add(b + "ssm_conv1d", [conv, 4], scale: 0.7)
            add(b + "ssm_norm", [128], scale: 0.1, center: 1)
            add(b + "ssm_out", [h, inner])
        } else {
            add(b + "attn_q", [2 * heads * 256, h])
            for k in ["attn_k", "attn_v"] { add(b + k, [512, h]) }
            add(b + "attn_output", [h, heads * 256])
            // Peaked attention: a wrong key, position or selection shows.
            for n in ["attn_q_norm", "attn_k_norm"] { add(b + n, [256], scale: 0.1, center: 2.5) }
            add(b + "indexer.q_proj", [512, h])
            add(b + "indexer.k_proj", [128, h])
            for n in ["indexer.q_norm", "indexer.k_norm"] { add(b + n, [128], scale: 0.1, center: 1) }
        }
        add(b + "ffn_gate_inp", [experts, h])
        add(b + "ffn_gate_inp_shexp", [h])
        for p in ["gate", "up"] {
            add(b + "ffn_\(p)_shexp", [width, h])
            add(b + "ffn_\(p)_exps", [experts, width, h], 8)
        }
        add(b + "ffn_down_shexp", [h, width])
        add(b + "ffn_down_exps", [experts, h, width], 8)
    }
    add("blk.1.ple_conv1d", [wide, 4], scale: 0.7)
    add("blk.1.ple_key", [wide, h])
    add("blk.1.ple_value", [h, h])
    for n in ["conv", "key", "query"] { add("blk.1.ple_norm_\(n)", [wide], scale: 0.1, center: 1) }
    add("token_embd", [vocab, h], scale: 1)
    add("output", [vocab, h])
    add("output_hc_norm", [wide], scale: 0.1, center: 1)
    add("output_hc_down", [lowRank, wide])
    add("output_hc_up", [wide, lowRank])
    add("per_layer_token_embd", [16 * perHead, h / 16], scale: 1)
    var metadata: [(String, Any)] = [("general.architecture", "qwen4exp"), ("general.name", "check")]
    for (key, value) in [
        ("block_count", layers), ("context_length", 32_768), ("embedding_length", h), ("attention.head_count", heads),
        ("attention.head_count_kv", 2), ("attention.key_length", 256), ("expert_count", experts), ("expert_used_count", 4),
        ("expert_feed_forward_length", width), ("expert_shared_feed_forward_length", width), ("full_attention_interval", 4),
        ("hyper_connection.count", 4), ("hyper_connection.low_rank", lowRank), ("ple.heads_per_ngram", 8),
    ] { metadata.append(("qwen4exp." + key, value)) }
    metadata.append(("qwen4exp.ple.layers", [1]))
    metadata.append(("qwen4exp.ple.layer_multipliers", [1_103_515_245, 1_299_709, 15_485_863]))
    metadata.append(("qwen4exp.ple.head_offsets", (0..<16).map { $0 * perHead }))
    metadata.append(("qwen4exp.ple.head_vocab_sizes", (0..<16).map { perHead - 1 - $0 % 7 }))
    var rng = MatrixRandom(state: 0x9A)
    let pool = (0..<(1 << 16)).map { _ in rng.unit() }
    let shapes = Dictionary(uniqueKeysWithValues: tensors.map { ($0.0, $0) })
    var offset = 0
    let url = folder.appendingPathComponent("qwen-\(little)-\(merged).gguf")
    try familyGGUF(
        metadata, tensors: tensors,
        fill: { name, _ in
            guard let (_, dims, type) = shapes[name], let (scale, center) = fills[name] else { return nil }
            offset += 7919
            // A period prime to every width, so no two rows are alike.
            let values = (0..<dims.reduce(1, *)).map { center + scale * pool[($0 &* 5 &+ offset) % 65_521] }
            var bytes = Data(count: GGUFQuantize.bytes(type, count: values.count))
            values.withUnsafeBufferPointer { v in
                bytes.withUnsafeMutableBytes { GGUFQuantize.encode(v.baseAddress!, count: v.count, type: type, into: $0.baseAddress!) }
            }
            return bytes
        }, to: url)
    return url
}

private struct QwenCheck {
    let folder: URL, device: MTLDevice
    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
        self.device = device
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-qwen-family-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Qwen family model: " + what) } }
    func weights(_ url: URL) throws -> FamilyWeights { try FamilyWeights(gguf: GGUFSource(url), device: device) }
    func model(_ url: URL, context: Int = 8_192) throws -> QwenFamilyModel {
        try makeFamilyModel(weights(url), expertBudget: 64 << 20, context: context) { _ in } as! QwenFamilyModel
    }
    func read(_ tokens: [Int], _ model: QwenFamilyModel) throws -> [Float] {
        var logits: [Float] = []
        for first in stride(from: 0, to: tokens.count, by: model.promptRows) {
            logits = try model.forward(Array(tokens[first..<min(tokens.count, first + model.promptRows)]))
        }
        return logits
    }
    /// The bits of each reply token's logits and of the state after them.
    func reply(_ model: QwenFamilyModel, _ tokens: [Int]) throws -> [Data] {
        model.beginDecode()
        return try tokens.map { t in try model.forward([t]).withUnsafeBytes { Data($0) } } + state(model, at: model.position)
    }
    func state(_ model: QwenFamilyModel, at position: Int) -> [Data] {
        model.stateParts(at: position).map { Data(SHA256.hash(data: Data(bytes: $0.buffer.contents(), count: $0.bytes))) }
    }
    static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var (ab, aa, bb) = (0.0, 0.0, 0.0)
        for (x, y) in zip(a, b) { (ab, aa, bb) = (ab + Double(x * y), aa + Double(x * x), bb + Double(y * y)) }
        return ab / (aa * bb).squareRoot()
    }
}

/// Decode that spins for the router's signal and asks for the guessed experts while the next layer is encoded gives the
/// replies, the state and the guesses of the order it replaces (the guess in the router's buffer, every wait asleep), byte
/// for byte; a GPU failure at any wait of a token fails that token, with the signal seen or not.
func qwenDecodeWaits() throws {
    let c = try QwenCheck()
    defer { try? FileManager.default.removeItem(at: c.folder) }
    let saved = (QwenFamilyModel.guessesBehindRouter, FamilyExperts.spins)
    defer { (QwenFamilyModel.guessesBehindRouter, FamilyExperts.spins) = saved }
    let model = try c.model(try qwenFamilyFixture(in: c.folder, little: false))
    var rng = MatrixRandom(state: 0x371)
    let prompt = (0..<40).map { _ in Int(rng.next()) % model.vocabulary }
    let next = (0..<24).map { _ in Int(rng.next()) % model.vocabulary }
    func decode(behind: Bool, spins: Bool) throws -> (reply: [Data], predicted: Int, right: Int) {
        (QwenFamilyModel.guessesBehindRouter, FamilyExperts.spins) = (behind, spins)
        try model.reset()
        _ = try c.read(prompt, model)
        let before = model.experts.counters
        let reply = try c.reply(model, next)
        let after = model.experts.counters
        return (reply, after.predicted - before.predicted, after.predictedRight - before.predictedRight)
    }
    let expected = try decode(behind: false, spins: false)
    try c.require(expected.predicted > 0, "decode guessed no expert")
    for (behind, spins) in [(true, true), (true, false), (false, true)] {
        let got = try decode(behind: behind, spins: spins)
        try c.require(got.reply == expected.reply, "the reply differs (guess behind the router \(behind), spins \(spins))")
        try c.require(
            got.predicted == expected.predicted && got.right == expected.right,
            "\(got.right) of \(got.predicted) guesses right, not \(expected.right) of \(expected.predicted)")
    }
    for spins in [true, false] {
        (QwenFamilyModel.guessesBehindRouter, FamilyExperts.spins) = (true, spins)
        for wait in 0... {
            try model.reset()
            _ = try c.read(prompt, model)
            model.beginDecode()
            model.interruptWait = wait
            guard (try? model.forward([next[0]])) == nil else {
                try c.require(model.interruptWait != nil && wait > 0, "a GPU failure at wait \(wait) of a token was lost")
                model.interruptWait = nil
                break
            }
        }
    }
    try c.require(try decode(behind: true, spins: true).reply == expected.reply, "the reply differs after the failures")
}

/// Both head counts, a prompt with an image past the indexer's 2,048 positions: the conversation written back from a tool
/// anchor and from a saved file (in the same model and in a new one) gives the reply's logits and state bit for bit; a damaged
/// file is refused; decode agrees with one prompt pass; image rows and their positions count.
func qwenFamilyState() throws {
    let c = try QwenCheck()
    defer { try? FileManager.default.removeItem(at: c.folder) }
    for little in [false, true] {
        let name = little ? "16 heads" : "24 heads"
        let url = try qwenFamilyFixture(in: c.folder, little: little, merged: little)
        let model = try c.model(url)
        let vocab = model.vocabulary
        var rng = MatrixRandom(state: 0x51)
        let map = RoPEPositionMap(images: [.init(start: 702, rows: 6, columns: 9)])
        let rows = (0..<54 * 256).map { _ in rng.unit() }
        var text = (0..<2_310).map { _ in Int(rng.next()) % vocab }
        for i in 702..<756 { text[i] = vocab + 77 }
        let next = (0..<5).map { _ in Int(rng.next()) % vocab }
        model.positionMap = map
        // 756: right behind the image, so the restored n-gram history is two of its tokens.
        for count in [756, 2_301, 2_302, 2_303, 2_304] {
            let prompt = Array(text[..<count])
            try model.reset()
            model.imageSpans = [(702, rows)]
            let logits = try c.read(prompt, model)
            model.imageSpans = []
            try c.require(logits.allSatisfy(\.isFinite), "\(name) logits are not finite")
            let anchor = model.stateParts(at: 0).map { Data(bytes: $0.buffer.contents(), count: $0.bytes) }
            try c.require(anchor.reduce(0) { $0 + $1.count } < 256 << 20, "\(name) anchor size")
            let saved = c.folder.appendingPathComponent("state-\(little)-\(count)", isDirectory: true)
            try FileManager.default.createDirectory(at: saved, withIntermediateDirectories: true)
            try FamilyStateFile.write(model.stateParts(at: count), logits: logits, tokens: prompt, epoch: "check", to: saved)
            let expected = try c.reply(model, next)
            for (part, data) in zip(model.stateParts(at: 0), anchor) where !data.isEmpty {
                data.withUnsafeBytes { part.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            }
            model.restored(prompt)
            try c.require(try c.reply(model, next) == expected, "\(name) at \(count): the reply after a tool anchor differs")
            func restore(_ m: QwenFamilyModel) throws -> [Float]? {
                try m.reset()
                let header = try FamilyStateFile.header(saved, epoch: "check", prompt: prompt + next)
                let kept = try FamilyStateFile.read(saved, header: header, into: m.stateParts(at: count), expectedLogits: m.vocabulary)
                m.restored(prompt)
                return kept
            }
            try c.require(try restore(model) == logits, "\(name) saved logits differ")
            try c.require(try c.reply(model, next) == expected, "\(name) at \(count): the reply after a saved prompt differs")
            guard count == 2_303 else { continue }
            let fresh = try c.model(url)
            fresh.positionMap = map
            _ = try restore(fresh)
            try c.require(try c.reply(fresh, next) == expected, "\(name): the reply of a new model from the saved prompt differs")
            // Damage: one byte changed, then the file cut short.
            var data = try Data(contentsOf: FamilyStateFile.dataURL(saved))
            data[data.count / 2] ^= 1
            for bad in [data, data.dropLast(4)] {
                try bad.write(to: FamilyStateFile.dataURL(saved))
                try c.require((try? restore(fresh)) == nil, "\(name): a damaged saved state was taken")
            }
            // The last tokens read one at a time, or with the rest in one pass (the row boundaries fall inside a block).
            try model.reset()
            model.imageSpans = [(702, rows)]
            _ = try c.read(Array(prompt[..<(count - 30)]), model)
            model.beginDecode()
            var stepped: [Float] = []
            for token in prompt[(count - 30)...] { stepped = try model.forward([token]) }
            let agreement = QwenCheck.cosine(stepped, logits)
            try c.require(agreement > 0.9999, "\(name): decode against one prompt pass, cosine \(agreement)")
            // Text positions, a map whose image is still ahead (the same bits as none), and no rows for the image.
            let plain = prompt.map { $0 % vocab }
            func bits(_ map: RoPEPositionMap?) throws -> [UInt32] {
                try model.reset()
                model.imageSpans = []
                model.positionMap = map
                return try c.read(plain, model).map(\.bitPattern)
            }
            try c.require(
                try bits(nil) == bits(RoPEPositionMap(images: [.init(start: 4_000, rows: 2, columns: 2)])), "\(name): text positions")
            try model.reset()
            model.positionMap = nil
            model.imageSpans = [(702, rows)]
            try c.require(try c.read(prompt, model) != logits, "\(name): the image's positions change nothing")
            model.positionMap = map
            model.imageSpans = []
            try model.reset()
            do {
                _ = try c.read(prompt, model)
                try c.require(false, "\(name): an image without rows was read")
            } catch let error as EngineError { try c.require("\(error)".contains("before it was encoded"), "\(error)") }
            // A cancelled prompt throws; the model is whole after a reset.
            try model.reset()
            model.imageSpans = [(702, rows)]
            model.shouldContinue = { false }
            let cancelled: Bool
            do {
                _ = try c.read(prompt, model)
                cancelled = false
            } catch let error as EngineError { cancelled = "\(error)".contains("Cancelled") }
            model.shouldContinue = { true }
            try model.reset()
            try c.require(cancelled && (try c.read(prompt, model)) == logits, "\(name): after a cancelled prompt")
        }
    }
}

/// The memory governor's ledger, the state's growth past 4,096 positions and the context kept in a file change no bit; the
/// state's planned bytes are the ones allocated; a context in files is counted in the ledger and comes out of the expert
/// slots, unless the model would then not start (it starts with them uncounted); the governor does not take Origami's own file
/// pages for free memory; a file whose matrix has another size is refused.
func qwenFamilyMemory() throws {
    let c = try QwenCheck()
    defer { try? FileManager.default.removeItem(at: c.folder) }
    let url = try qwenFamilyFixture(in: c.folder, little: false)
    var rng = MatrixRandom(state: 0x77)
    let prompt = (0..<4_091).map { _ in Int(rng.next()) % 512 }
    let next = (0..<12).map { _ in Int(rng.next()) % 512 }
    func run(_ model: QwenFamilyModel) throws -> [Data] {
        let logits = try c.read(prompt, model)
        return try [logits.withUnsafeBytes { Data($0) }] + c.reply(model, next)
    }
    let expected = try run(try c.model(url, context: 16_384))
    let limit: UInt64 = 8 << 30
    for onDisk in [false, true] {
        let ledger = try MemoryLedger(ceiling: limit + 1, transientMargin: 1, availableFloor: 1)
        var asked: UInt64 = 0
        let weights = try c.weights(url)
        let model =
            try makeFamilyModel(
                weights, expertBudget: nil, memoryLimit: limit, context: 16_384,
                contextFile: onDisk
                    ? {
                        asked = $0
                        return c.folder
                    } : nil, ledger: ledger
            ) { _ in } as! QwenFamilyModel
        ledger.setUsable(limit)
        model.fitExperts()
        try c.require(model.contextOnDisk == onDisk && model.stateCapacity == (onDisk ? 16_384 : 4_096), "capacity \(model.stateCapacity)")
        try c.require(try run(model) == expected, onDisk ? "the context in a file changes the reply" : "growth changes the reply")
        try c.require(model.stateCapacity == (onDisk ? 16_384 : 8_192), "the state did not grow: \(model.stateCapacity)")
        let whole = model.stateParts(at: 0).filter { $0.bytes > 0 }.reduce(0) { $0 + $1.bytes }
        let held = model.stateParts(at: 4).reduce(0) { $0 + $1.buffer.length } - whole
        let rows = UInt64(16_384 * 2 * 1_024 + 4_096 * 512)
        if onDisk {
            try c.require(asked == rows, "the context file was asked for \(asked) bytes, not \(rows)")
            // The files count: reserved as state, and the slots are planned without them.
            try c.require(model.countsFileState && model.fileStateBytes == rows, "file state \(model.fileStateBytes)")
            let state = ledger.snapshot().categories["family-state"] ?? 0
            try c.require(state >= rows, "\(state) bytes of state reserved for \(rows) in files")
            try c.require(model.poolMaximum + rows <= limit, "the slots may hold \(model.poolMaximum) beside \(rows) in files")
            // A limit the model starts at only without them: the files are left to macOS, as before they were counted.
            let tight = model.minimumLimit - rows / 2
            let small = try MemoryLedger(ceiling: tight + 1, transientMargin: 1, availableFloor: 1)
            let paged =
                try makeFamilyModel(
                    try c.weights(url), expertBudget: nil, memoryLimit: tight, context: 16_384, contextFile: { _ in c.folder },
                    ledger: small
                ) { _ in } as! QwenFamilyModel
            small.setUsable(tight)
            paged.fitExperts()
            try c.require(paged.contextOnDisk && !paged.countsFileState && paged.fileStateBytes == rows, "a context that does not fit")
            try c.require((small.snapshot().categories["family-state"] ?? 0) < rows, "uncounted files were reserved")
            try c.require(small.reservedBytes <= small.maximumUsableBytes, "reserved \(small.reservedBytes) at a tight limit")
        } else {
            try c.require(UInt64(held) == model.positionStateBytes(at: 8_192), "\(held) bytes held")
        }
        try c.require(ledger.reservedBytes <= ledger.maximumUsableBytes, "reserved \(ledger.reservedBytes)")
    }
    // Between requests a context's files read as reclaimable file memory: not free, and never more than the Mac's file memory.
    let gb: UInt64 = 1_000_000_000
    try c.require(MemoryGovernor.withoutOwn(available: 10 * gb, fileBacked: 8 * gb, own: 6 * gb) == 4 * gb, "own file pages counted free")
    try c.require(MemoryGovernor.withoutOwn(available: 2 * gb, fileBacked: gb, own: 6 * gb) == gb, "more than the file memory taken off")
    try c.require(MemoryGovernor.withoutOwn(available: gb, fileBacked: 3 * gb, own: 6 * gb) == 0, "available memory below zero")
    let gguf = try GGUFSource(url)
    let weights = try FamilyWeights(gguf: gguf, device: c.device)
    weights.substitutes["blk.0.attn_gate.weight"] = .init(shape: [16, 256], type: 0) { Data(count: 16 * 256 * 4) }
    do {
        _ = try makeFamilyModel(weights, expertBudget: 64 << 20, context: 512) { _ in }
        try c.require(false, "a matrix of the wrong size was taken")
    } catch let error as EngineError { try c.require("\(error)".contains("attn_gate"), "\(error)") }
}
