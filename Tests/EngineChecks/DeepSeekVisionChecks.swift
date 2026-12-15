import Foundation
import Metal
import OrigamiEngine

/// DeepSeek-V4.1-Flash's images: the canvas plan against the reference's own functions, the span's tokens, the
/// message blocks its template takes, Engram leaving image tokens out, the vision tower's graph against a plain
/// CPU reading of `inference/vision.py` on a small random tower, and image rows through a synthetic model.
func deepSeekVisionChecks() -> [(String, () throws -> Void)] {
    [
        ("deepseek_image_canvas", deepSeekImageCanvas),
        ("deepseek_image_tokens_and_blocks", deepSeekImageTokensAndBlocks),
        ("deepseek_vision_tower_matches_cpu", deepSeekVisionTowerMatchesCPU),
        ("deepseek_image_rows_in_model", deepSeekImageRowsInModel),
        ("deepseek_vision_reference", deepSeekVisionMatchesReference),
    ]
}

private func require(_ ok: Bool, _ what: @autoclosure () -> String) throws { if !ok { throw EngineError("DeepSeek images: " + what()) } }

/// Width, height, then what `plan_image_grid` and PIL's `ImageOps.pad` give for 1,024 tokens and 295,936 pixels at
/// least: canvas height and width, the span's tokens, and the picture's place on the canvas (x, y, width, height).
/// From `inference/image_processor.py` of deepseek-ai/DeepSeek-V4.1-Flash-1214 and Pillow 13.0.
private let canvasCases: [[Int]] = [
    [1920, 1080, 966, 1708, 968, 0, 2, 1708, 961],
    [640, 480, 490, 644, 206, 0, 4, 644, 483],
    [100, 100, 546, 546, 184, 0, 0, 546, 546],
    [3024, 4032, 1512, 1134, 1010, 0, 0, 1134, 1512],
    [5000, 40, 56, 6090, 294, 0, 4, 6090, 49],
    [40, 5000, 6090, 56, 437, 4, 0, 49, 6090],
    [672, 672, 672, 672, 274, 0, 0, 672, 672],
    [1000, 999, 1008, 1008, 602, 0, 0, 1008, 1007],
    [2560, 1440, 952, 1708, 968, 8, 0, 1692, 952],
    [37, 4000, 5656, 56, 407, 2, 0, 52, 5656],
    [1179, 2556, 1890, 868, 992, 0, 4, 868, 1882],
]

private func deepSeekImageCanvas() throws {
    for c in canvasCases {
        let canvas = try DeepSeekImage.canvas(height: c[1], width: c[0], maximumTokens: 1024, minimumPixels: 295_936)
        try require(canvas == (c[2], c[3]), "a \(c[0]) x \(c[1]) image got the canvas \(canvas), the reference \(c[2]) x \(c[3])")
        let tokens = DeepSeekImage.tokens(height: canvas.height, width: canvas.width)
        try require(tokens == c[4], "a \(c[0]) x \(c[1]) image takes \(tokens) tokens, the reference \(c[4])")
        let place = DeepSeekImage.placement(height: c[1], width: c[0], canvas: canvas)
        try require(place == (c[5], c[6], c[7], c[8]), "a \(c[0]) x \(c[1]) image is placed at \(place), by PIL at \(c[5...])")
    }
}

private func deepSeekImageTokensAndBlocks() throws {
    // A span's token: above the vocabulary, the image's own.
    let a = DeepSeekImage.token(vocabulary: 129_280, digest: String(repeating: "0", count: 64))
    let b = DeepSeekImage.token(vocabulary: 129_280, digest: "ffffffffff" + String(repeating: "0", count: 54))
    try require(a == 129_281 && b == 129_281 + 0xff_ffff_ffff, "span tokens are \(a) and \(b)")
    // The template gets blocks: text typed as text (a marker in it broken), images as image blocks, in order.
    var urls: [String] = []
    let user: [String: TemplateValue] = [
        "role": .string("user"),
        "content": .array([
            .object(["type": .string("text"), "text": .string("look " + DeepSeekImage.marker)]),
            .object(["type": .string("image_url"), "image_url": .object(["url": .string("data:one")])]),
            .object(["type": .string("image_url"), "image_url": .string("data:two")]),
            .object(["type": .string("text"), "text": .string("and say")]),
        ]),
    ]
    let blocks = try TokenizerStack.normalizeMessages([user], images: &urls, imageBlocks: true)
    guard case .array(let parts)? = blocks[0]["content"], parts.count == 4, case .object(let first) = parts[0],
        case .string(let text)? = first["text"], parts[1] == .object(["type": .string("image")]), parts[2] == parts[1],
        parts[3] == .object(["type": .string("text"), "text": .string("and say")])
    else { throw EngineError("DeepSeek images: the blocks are \(blocks[0]["content"] ?? .null)") }
    try require(urls == ["data:one", "data:two"], "the images are \(urls)")
    try require(text.hasPrefix("look ") && !text.contains(DeepSeekImage.marker), "typed text spells the image token: \(text)")
    // Qwen's form is unchanged: one string with its markers.
    urls = []
    let flat = try TokenizerStack.normalizeMessages([user], images: &urls)
    guard case .string(let joined)? = flat[0]["content"] else { throw EngineError("DeepSeek images: Qwen's content is not text") }
    try require(
        joined.components(separatedBy: TokenizerStack.imageMarker).count == 3 && joined.hasSuffix("and say"), "Qwen's content is \(joined)")
    // Engram: a token above the table stops the look-back, as the start of the sequence does.
    let map = (0..<64).map { Int32($0 * 5 % 61) }
    func ids(_ tokens: [Int], _ history: [Int]) -> [Int64] {
        DeepSeekEngramHash.rows(
            tokens: tokens, history: history, layer: 0, ngram: 3, heads: 2, multipliers: [3, 5, 7], primes: [31, 37, 41, 43],
            offsets: [0, 31, 68, 109], tokenMap: map, pad: 2)
    }
    let image = DeepSeekImage.token(vocabulary: 64, digest: String(repeating: "a", count: 64))
    try require(ids([7, 9], [1, image]) == ids([7, 9], []), "a text token after an image looks back across it")
    try require(Array(ids([image, 7, 9], [4, 5]).suffix(8)) == ids([7, 9], []), "tokens after an image in one call look back across it")
    try require(ids([7], [1, 4]) != ids([7], []), "the hash ignores its history")
}

/// A projector GGUF of a small random tower, every tensor F32.
private func smallProjector(in folder: URL, hidden: Int, heads: Int, depth: Int, intermediate: Int, output: Int) throws -> (
    URL, [String: [Float]]
) {
    let shape: [(String, [Int])] =
        [
            ("v.patch_embd.weight", [hidden, 3, 14, 14]), ("v.patch_embd.bias", [hidden]), ("v.post_ln.weight", [hidden]),
            ("v.token_embd.img_start", [output]), ("v.token_embd.img_end", [output]), ("v.image_newline", [output]),
            ("mm.1.weight", [output, hidden * 9]), ("mm.1.bias", [output]), ("mm.2.weight", [output, output]), ("mm.2.bias", [output]),
        ]
        + (0..<depth).flatMap { block -> [(String, [Int])] in
            let p = "v.blk.\(block)."
            return [
                (p + "ln1.weight", [hidden]), (p + "ln2.weight", [hidden]), (p + "attn_qkv.weight", [3 * hidden, hidden]),
                (p + "attn_qkv.bias", [3 * hidden]), (p + "attn_out.weight", [hidden, hidden]), (p + "attn_out.bias", [hidden]),
                (p + "ffn_gate.weight", [intermediate, hidden]), (p + "ffn_up.weight", [intermediate, hidden]),
                (p + "ffn_down.weight", [hidden, intermediate]),
            ]
        }
    var state: UInt64 = 0xD5EE_41
    func unit() -> Float {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Float(state >> 40) / Float(1 << 23) - 1
    }
    var values: [String: [Float]] = [:]
    var data: [String: Data] = [:]
    for (name, dims) in shape {
        let norm = name.contains("ln") && name.hasSuffix(".weight")
        let scale = norm ? 0.2 : (2 / Float(dims.last!)).squareRoot()
        let tensor = (0..<dims.reduce(1, *)).map { _ in (norm ? 1 : 0) + scale * unit() }
        values[name] = tensor
        data[name] = tensor.withUnsafeBytes { Data($0) }
    }
    let url = folder.appendingPathComponent("mmproj-small.gguf")
    try familyGGUF(
        [
            ("general.architecture", "clip"), ("clip.projector_type", "deepseek41v"), ("clip.vision.embedding_length", hidden),
            ("clip.vision.attention.head_count", heads), ("clip.vision.block_count", depth),
            ("clip.vision.feed_forward_length", intermediate),
            ("clip.vision.projection_dim", output), ("clip.vision.patch_size", 14), ("clip.vision.projector.scale_factor", 3),
            ("clip.vision.image_min_pixels", 196),
        ], tensors: shape.map { ($0.0, $0.1, 0) }, data: data, to: url)
    return (url, values)
}

/// `inference/vision.py` read plainly: one patch after another, doubles for the sums.
private func towerOnCPU(
    _ w: [String: [Float]], patches: [Float], rows: Int, columns: Int, hidden: Int, heads: Int, depth: Int, intermediate: Int, output: Int
) -> [Float] {
    let n = rows * columns
    let headDim = hidden / heads
    func linear(_ x: [Float], _ name: String, inputs: Int, outputs: Int, bias: Bool) -> [Float] {
        let weight = w[name + ".weight"]!
        let offset = bias ? w[name + ".bias"]! : []
        let count = x.count / inputs
        var y = [Float](repeating: 0, count: count * outputs)
        for r in 0..<count {
            for o in 0..<outputs {
                var sum = 0.0
                for i in 0..<inputs { sum += Double(x[r * inputs + i]) * Double(weight[o * inputs + i]) }
                y[r * outputs + o] = Float(sum) + (bias ? offset[o] : 0)
            }
        }
        return y
    }
    func rms(_ x: [Float], _ name: String) -> [Float] {
        let weight = w[name + ".weight"]!
        var y = x
        for r in 0..<(x.count / hidden) {
            var mean = 0.0
            for i in 0..<hidden { mean += Double(x[r * hidden + i]) * Double(x[r * hidden + i]) }
            let scale = Float(1 / (mean / Double(hidden) + 1e-6).squareRoot())
            for i in 0..<hidden { y[r * hidden + i] = x[r * hidden + i] * scale * weight[i] }
        }
        return y
    }
    let inverse = (0..<(headDim / 4)).map { 1 / pow(Float(10_000), Float(2 * $0) / Float(headDim / 2)) }
    func rotate(_ t: inout [Float], patch: Int, offset: Int) {
        let (row, column) = (patch / columns, patch % columns)
        for head in 0..<heads {
            let base = offset + head * headDim
            for k in 0..<(headDim / 2) {
                let angle = k < headDim / 4 ? Float(row) * inverse[k] : Float(column) * inverse[k - headDim / 4]
                let (a, b) = (t[base + k], t[base + k + headDim / 2])
                t[base + k] = a * cos(angle) - b * sin(angle)
                t[base + k + headDim / 2] = b * cos(angle) + a * sin(angle)
            }
        }
    }
    var x = linear(patches, "v.patch_embd", inputs: 588, outputs: hidden, bias: true)
    for block in 0..<depth {
        let p = "v.blk.\(block)."
        let qkv = linear(rms(x, p + "ln1"), p + "attn_qkv", inputs: hidden, outputs: 3 * hidden, bias: true)
        var q = [Float](repeating: 0, count: n * hidden)
        var k = q
        var v = q
        for r in 0..<n {
            for i in 0..<hidden {
                q[r * hidden + i] = qkv[r * 3 * hidden + i]
                k[r * hidden + i] = qkv[r * 3 * hidden + hidden + i]
                v[r * hidden + i] = qkv[r * 3 * hidden + 2 * hidden + i]
            }
            rotate(&q, patch: r, offset: r * hidden)
            rotate(&k, patch: r, offset: r * hidden)
        }
        var attended = [Float](repeating: 0, count: n * hidden)
        for head in 0..<heads {
            for r in 0..<n {
                var scores = [Double](repeating: 0, count: n)
                for c in 0..<n {
                    for i in 0..<headDim {
                        scores[c] += Double(q[r * hidden + head * headDim + i]) * Double(k[c * hidden + head * headDim + i])
                    }
                    scores[c] /= Double(headDim).squareRoot()
                }
                let top = scores.max()!
                let weights = scores.map { exp($0 - top) }
                let total = weights.reduce(0, +)
                for i in 0..<headDim {
                    var sum = 0.0
                    for c in 0..<n { sum += weights[c] * Double(v[c * hidden + head * headDim + i]) }
                    attended[r * hidden + head * headDim + i] = Float(sum / total)
                }
            }
        }
        let out = linear(attended, p + "attn_out", inputs: hidden, outputs: hidden, bias: true)
        for i in x.indices { x[i] += out[i] }
        let normed = rms(x, p + "ln2")
        let gate = linear(normed, p + "ffn_gate", inputs: hidden, outputs: intermediate, bias: false)
        let up = linear(normed, p + "ffn_up", inputs: hidden, outputs: intermediate, bias: false)
        let down = linear(
            zip(gate, up).map { $0 / (1 + exp(-$0)) * $1 }, p + "ffn_down", inputs: intermediate, outputs: hidden, bias: false)
        for i in x.indices { x[i] += down[i] }
    }
    x = rms(x, "v.post_ln")
    // The aligner: `F.unfold` of the grid padded with zeros to a multiple of three, channel outermost.
    let (gridRows, gridColumns) = ((rows + 2) / 3, (columns + 2) / 3)
    var unfolded = [Float](repeating: 0, count: gridRows * gridColumns * hidden * 9)
    for row in 0..<rows {
        for column in 0..<columns {
            let block = (row / 3) * gridColumns + column / 3
            for c in 0..<hidden {
                unfolded[block * hidden * 9 + c * 9 + (row % 3) * 3 + column % 3] = x[(row * columns + column) * hidden + c]
            }
        }
    }
    let first = linear(unfolded, "mm.1", inputs: hidden * 9, outputs: output, bias: true)
    let merged = linear(
        first.map { 0.5 * $0 * (1 + Float(erf(Double($0) / 2.0.squareRoot()))) }, "mm.2", inputs: output, outputs: output, bias: true)
    var span = w["v.token_embd.img_start"]!
    for row in 0..<gridRows { span += merged[(row * gridColumns * output)..<((row + 1) * gridColumns * output)] + w["v.image_newline"]! }
    return span + w["v.token_embd.img_end"]!
}

private func deepSeekVisionTowerMatchesCPU() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-ds-vision-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let (hidden, heads, depth, intermediate, output) = (32, 4, 2, 24, 48)
    let (url, weights) = try smallProjector(
        in: folder, hidden: hidden, heads: heads, depth: depth, intermediate: intermediate, output: output)
    let source = try DeepSeekVisionEncoder.open(url)
    let shape = try DeepSeekVisionEncoder.shape(of: source)
    try require(shape.hidden == hidden && shape.output == output && shape.minimumPixels == 196, "the projector's shape reads \(shape)")
    try require(DeepSeekVisionEncoder.find(beside: folder, hidden: output) != nil, "the projector beside the model is not found")
    try require(DeepSeekVisionEncoder.find(beside: folder, hidden: output + 1) == nil, "a projector of another width is taken")
    let encoder = try DeepSeekVisionEncoder(source: source, ledger: nil)
    // A grid that needs the zero padding in both directions (4 x 5 patches: 2 x 2 merged tokens), and one that needs none.
    for (rows, columns) in [(4, 5), (3, 6)] {
        var state: UInt64 = UInt64(rows * 100 + columns)
        let patches = (0..<(rows * columns * 588)).map { _ -> Float in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) / Float(1 << 23) - 1
        }
        let actual = try encoder.encode(patches: patches, rows: rows, columns: columns)
        let expected = towerOnCPU(
            weights, patches: patches, rows: rows, columns: columns, hidden: hidden, heads: heads, depth: depth,
            intermediate: intermediate, output: output)
        try require(
            actual.count == expected.count, "a \(rows) x \(columns) grid gives \(actual.count) values, the reference \(expected.count)")
        try require(
            actual.count == DeepSeekImage.tokens(height: rows * 14, width: columns * 14) * output, "the span's length is not its tokens'")
        let worst = zip(actual, expected).map { abs($0 - $1) }.max()!
        let largest = expected.map { abs($0) }.max()!
        try require(
            worst <= 2e-4 * max(1, largest),
            "a \(rows) x \(columns) grid differs from the CPU reading by \(worst) (largest value \(largest))")
    }
    // A projector that is not this tower is refused by name.
    let other = folder.appendingPathComponent("mmproj-other.gguf")
    try familyGGUF([("general.architecture", "clip"), ("clip.projector_type", "qwen3vl_merger")], tensors: [], to: other)
    do {
        _ = try DeepSeekVisionEncoder.shape(of: try DeepSeekVisionEncoder.open(other))
        throw EngineError("DeepSeek images: another projector type is accepted")
    } catch let error as EngineError where error.code == "model_incompatible" {}
}

/// A synthetic DeepSeek model reads a prompt with an image span: its rows are the ones given (other rows, other
/// logits; no rows, a refusal), twice the same bits, and the model's position and Engram history take the span.
private func deepSeekImageRowsInModel() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-ds-image-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let path = try syntheticFamilyGGUF(.deepseek, in: folder)
    let (hidden, vocabulary) = (256, 2_048)
    let image = DeepSeekImage.token(vocabulary: vocabulary, digest: String(repeating: "3", count: 64))
    let prompt = [5, 9, 11] + Array(repeating: image, count: 6) + [17, 23, 4, 8]
    func rows(_ seed: Float) -> [Float] { (0..<(6 * hidden)).map { sin(Float($0) * 0.37 + seed) * 0.5 } }
    let model =
        try makeFamilyModel(try FamilyWeights(gguf: GGUFSource(path), device: device), expertBudget: 64 << 20, context: 512) { _ in }
        as! DeepSeekModel
    func read(_ spans: [(start: Int, rows: [Float])]) throws -> [Float] {
        try model.reset()
        model.imageSpans = spans
        return try model.forward(prompt)
    }
    let first = try read([(3, rows(0))])
    try require(first.count == vocabulary && first.allSatisfy(\.isFinite), "the logits after an image are not finite")
    try require(try read([(3, rows(0))]) == first, "the same image gives other bits the second time")
    try require(try read([(3, rows(1))]) != first, "other image rows give the same logits")
    do {
        _ = try read([])
        throw EngineError("DeepSeek images: an image that was never encoded is read")
    } catch let error as EngineError where "\(error)".contains("before it was encoded") {}
}

/// On real files (ORIGAMI_DEEPSEEK_MMPROJ: the projector GGUF; ORIGAMI_DEEPSEEK_VISION_REFERENCE: a folder with
/// `patches.f32`, `span.f32` and `reference.json` holding `rows` and `columns`, written by the model repository's
/// `inference/vision.py`): each row of the span within cosine 0.999 of the reference's.
private func deepSeekVisionMatchesReference() throws {
    let environment = ProcessInfo.processInfo.environment
    guard let projector = environment["ORIGAMI_DEEPSEEK_MMPROJ"], let reference = environment["ORIGAMI_DEEPSEEK_VISION_REFERENCE"] else {
        throw FixtureUnavailable(
            description: "set ORIGAMI_DEEPSEEK_MMPROJ and ORIGAMI_DEEPSEEK_VISION_REFERENCE to run the vision reference check")
    }
    let folder = URL(fileURLWithPath: reference, isDirectory: true)
    func floats(_ name: String) throws -> [Float] {
        try Data(contentsOf: folder.appendingPathComponent(name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    let info = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("reference.json"))) as! [String: Any]
    let (rows, columns) = (info["rows"] as! Int, info["columns"] as! Int)
    let encoder = try DeepSeekVisionEncoder(source: try DeepSeekVisionEncoder.open(URL(fileURLWithPath: projector)), ledger: nil)
    let started = Date()
    let actual = try encoder.encode(patches: try floats("patches.f32"), rows: rows, columns: columns)
    let seconds = Date().timeIntervalSince(started)
    let expected = try floats("span.f32")
    try require(actual.count == expected.count, "the span has \(actual.count) values, the reference \(expected.count)")
    let width = encoder.shape.output
    var worst = 1.0
    for token in 0..<(actual.count / width) {
        var (dot, a, b) = (0.0, 0.0, 0.0)
        for i in (token * width)..<((token + 1) * width) {
            dot += Double(actual[i]) * Double(expected[i])
            a += Double(actual[i]) * Double(actual[i])
            b += Double(expected[i]) * Double(expected[i])
        }
        worst = min(worst, dot / (a * b).squareRoot())
    }
    FileHandle.standardError.write(
        Data(String(format: "deepseek vision: %d x %d patches in %.1f s, worst cosine %.6f\n", rows, columns, seconds, worst).utf8))
    try require(worst >= 0.999, "a row's cosine with the reference is \(worst)")
}
