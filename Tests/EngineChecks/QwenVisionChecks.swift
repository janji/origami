import CoreGraphics
import Foundation
import ImageIO
import Metal
import OrigamiEngine

/// Qwen's images on the family engine: the projector GGUF read by the vision tower, and the prompt an image makes from a
/// GGUF's own tokenizer and template.
func qwenVisionChecks() -> [(String, () throws -> Void)] {
    [("qwen_vision_reads_projector", qwenVisionReadsProjector), ("qwen_prompt_from_gguf", qwenPromptFromGGUF)]
}

private func require(_ ok: Bool, _ what: @autoclosure () -> String) throws { if !ok { throw EngineError("Qwen images: " + what()) } }

/// What the projector's header says, with `changes` in it.
func qwenProjectorHeader(output: Int, _ changes: [String: Any] = [:]) -> [(String, Any)] {
    let header: [(String, Any)] = [
        ("general.architecture", "clip"), ("clip.projector_type", "qwen3vl_merger"), ("clip.vision.embedding_length", 1152),
        ("clip.vision.attention.head_count", 16), ("clip.vision.block_count", 27), ("clip.vision.feed_forward_length", 4304),
        ("clip.vision.projection_dim", output), ("clip.vision.patch_size", 16), ("clip.vision.spatial_merge_size", 2),
        ("clip.vision.image_mean", [Float](repeating: 0.5, count: 3)), ("clip.vision.image_std", [Float](repeating: 0.5, count: 3)),
    ]
    return header.map { ($0.0, changes[$0.0] ?? $0.1) }
}
/// The tower's tensors as builds store them: matrices BF16 (30), vectors, the patch kernel and the positions F32 (0).
func qwenProjectorTensors(output: Int) -> [(String, [Int], Int)] {
    QwenVisionEncoder.tensors(output: output).sorted { $0.key < $1.key }.map { name, shape in
        (name, shape, shape.count == 2 && name != "v.position_embd.weight" ? 30 : 0)
    }
}

/// A projector whose blocks add nothing (a sparse file), so the merged tokens can be computed by hand from the patch
/// kernel's two frames, the positions, the last norm and the merger; and files that are not this tower are refused by name.
private func qwenVisionReadsProjector() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-qwen-vision-\(UUID().uuidString)")
    let quantization = folder.appendingPathComponent("IQ3_S", isDirectory: true)
    try FileManager.default.createDirectory(at: quantization, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let (hidden, output, frame) = (1152, 2048, 3 * 256)
    func f32(_ values: [Float]) -> Data { values.withUnsafeBytes { Data($0) } }
    var first = [Float](repeating: 0, count: hidden * frame)
    var second = first
    for h in 0..<hidden {
        first[h * frame + (h * 7) % frame] = 1 + Float(h % 5) / 4
        second[h * frame + (h * 11) % frame] = -0.5 - Float(h % 3)
    }
    let bias = (0..<hidden).map { Float($0 % 7) / 8 }
    let place = (0..<hidden).map { Float($0 % 3) / 16 }
    let normWeight = (0..<hidden).map { 1 + Float($0 % 4) / 4 }
    let normBias = (0..<hidden).map { Float($0 % 5) / 8 - 0.25 }
    let last = (0..<output).map { Float($0 % 9) / 16 }
    let wide = 4 * hidden
    var identity = [UInt16](repeating: 0, count: wide * wide)
    for i in 0..<wide { identity[i * wide + i] = BF16.encode(1) }
    var pick = [UInt16](repeating: 0, count: output * wide)
    for o in 0..<output { pick[o * wide + (o * 3) % wide] = BF16.encode(2) }
    let tensors = qwenProjectorTensors(output: output)
    let url = folder.appendingPathComponent("mmproj-BF16.gguf")
    try familyGGUF(
        qwenProjectorHeader(output: output), tensors: tensors,
        data: [
            "v.patch_embd.weight": f32(first), "v.patch_embd.weight.1": f32(second), "v.patch_embd.bias": f32(bias),
            "v.position_embd.weight": f32((0..<2304).flatMap { _ in place }), "v.post_ln.weight": f32(normWeight),
            "v.post_ln.bias": f32(normBias), "mm.0.weight": identity.withUnsafeBytes { Data($0) },
            "mm.2.weight": pick.withUnsafeBytes { Data($0) }, "mm.2.bias": f32(last),
        ], to: url)
    try require(QwenVisionEncoder.find(beside: folder, hidden: output) != nil, "the projector in the model's folder is not found")
    try require(QwenVisionEncoder.find(beside: quantization, hidden: output) != nil, "the projector one folder up is not found")
    try require(QwenVisionEncoder.find(beside: folder, hidden: 2560) == nil, "a projector of another width is taken")
    let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 1)
    try {
        let encoder = try QwenVisionEncoder(source: DeepSeekVisionEncoder.open(url), ledger: ledger)
        let (rows, columns) = (2, 4)
        let patches = (0..<(rows * columns * 2 * frame)).map { sin(Float($0) * 1.7) }
        var merged = [Float](repeating: 0, count: rows * columns * hidden)
        for p in 0..<(rows * columns) {
            var x = (0..<hidden).map { h -> Float in
                // A patch is channel, frame, row, column.
                func pixel(_ at: Int, frame f: Int) -> Float { patches[p * 2 * frame + (at / 256 * 2 + f) * 256 + at % 256] }
                return pixel((h * 7) % frame, frame: 0) * first[h * frame + (h * 7) % frame]
                    + pixel((h * 11) % frame, frame: 1) * second[h * frame + (h * 11) % frame] + bias[h] + place[h]
            }
            let mean = x.reduce(0, +) / Float(hidden)
            x = x.map { $0 - mean }
            let scale = 1 / (x.reduce(0) { $0 + $1 * $1 } / Float(hidden) + 1e-6).squareRoot()
            for h in 0..<hidden { merged[p * hidden + h] = x[h] * scale * normWeight[h] + normBias[h] }
        }
        let actual = try encoder.encode(patches: patches, rows: rows, columns: columns)
        try require(actual.count == rows * columns / 4 * output, "\(actual.count) values")
        var worst: Float = 0
        for token in 0..<(rows * columns / 4) {
            for o in 0..<output {
                let v = merged[token * wide + (o * 3) % wide]
                let expected = v * (1 + Float(erf(Double(v) / 2.0.squareRoot()))) + last[o]
                worst = max(worst, abs(actual[token * output + o] - expected))
            }
        }
        try require(worst < 1e-4, "the tower differs from the plain reading by \(worst)")
    }()
    try require(ledger.snapshot().reserved == 0, "the tower kept its reservation")

    let other = folder.appendingPathComponent("other.gguf")
    var renamed = tensors
    renamed[renamed.firstIndex { $0.0 == "v.post_ln.weight" }!].0 = "v.deepstack.8.norm.weight"
    var short = tensors
    short[short.firstIndex { $0.0 == "v.position_embd.weight" }!].1 = [1024, 1152]
    var half = tensors
    half[half.firstIndex { $0.0 == "mm.0.weight" }!].2 = 1
    for (header, tensors, named) in [
        (qwenProjectorHeader(output: output, ["clip.projector_type": "pixtral"]), tensors, "qwen3vl_merger"),
        (qwenProjectorHeader(output: output, ["clip.vision.block_count": 24]), tensors, "block_count"),
        (qwenProjectorHeader(output: output, ["clip.vision.image_mean": [Float](repeating: 0.4, count: 3)]), tensors, "image_mean"),
        (qwenProjectorHeader(output: 2560), tensors, "mm.2"),
        (qwenProjectorHeader(output: output), renamed, "v.deepstack.8.norm.weight"),
        (qwenProjectorHeader(output: output), short, "v.position_embd.weight"),
        (qwenProjectorHeader(output: output), half, "mm.0.weight"),
        (qwenProjectorHeader(output: output), tensors.filter { $0.0 != "v.patch_embd.weight.1" }, "v.patch_embd.weight.1"),
    ] as [([(String, Any)], [(String, [Int], Int)], String)] {
        try familyGGUF(header, tensors: tensors, to: other)
        do {
            _ = try QwenVisionEncoder(source: DeepSeekVisionEncoder.open(other), ledger: ledger)
            throw EngineError("Qwen images: a projector with a wrong \(named) is accepted")
        } catch let error as EngineError where error.code == "model_incompatible" {
            try require(error.description.contains(named), "the refusal does not name \(named): \(error)")
        }
    }
    try require(ledger.snapshot().reserved == 0, "a refused tower kept its reservation")
}

/// The tokenizer written from a Qwen GGUF reads text in NFC and stops at `<|endoftext|>` too; its prompt holds one image
/// pad per image, which becomes the image's own id over its grid, so two pictures of one size are two prompts.
private func qwenPromptFromGGUF() throws {
    let (stack, stops) = try qwenTokenizer()
    let vocabulary = 267
    try require(stops == [257, 259], "stop tokens \(stops)")
    try require(stack.encode("e\u{301}") == Array("é".utf8).map(Int.init), "text is not read in NFC")
    try require(stack.imagePad == 262 && stack.imageToken == nil, "the image pad is \(stack.imagePad as Any)")

    let urls = [try qwenPicture(0.2), try qwenPicture(0.8)]
    let body: [String: Any] = [
        "model": "m",
        "messages": [
            [
                "role": "user",
                "content": urls.map { ["type": "image_url", "image_url": ["url": $0]] } + [["type": "text", "text": "Compare"]],
            ]
        ],
    ]
    var found: [String] = []
    let prompt = try ServingPrompt.encode(
        ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192), tokenizer: stack, images: &found)
    try require(found == urls && prompt.filter { $0 == 262 }.count == 2, "the prompt holds \(prompt.filter { $0 == 262 }.count) image pads")
    let images = try urls.map { try PromptImage(url: $0) }
    let (expanded, map) = try PromptImage.expand(prompt, pad: 262, images: images, vocabulary: vocabulary)
    let ids = images.map { DeepSeekImage.token(vocabulary: vocabulary, digest: $0.digest) }
    try require(ids[0] != ids[1] && ids.allSatisfy { $0 > vocabulary }, "the images' ids are \(ids)")
    for (span, id) in zip(map.images, ids) {
        try require(
            span.rows == 8 && span.columns == 10 && expanded[span.start..<(span.start + 80)].allSatisfy { $0 == id },
            "an image's span is \(span)")
    }
    try require(expanded.count == prompt.count + 2 * 79, "the expanded prompt has \(expanded.count) tokens")
}

/// The tokenizer Origami writes from a small Qwen GGUF with the model's own template, and its stop tokens: bytes, then
/// `<|endoftext|>` (257) to `</tool_call>` (266), then fillers up to `vocabulary`.
func qwenTokenizer(vocabulary: Int = 267, merge: String = "a b") throws -> (TokenizerStack, Set<Int>) {
    let folder = CheckFixtures.scratch.appendingPathComponent("qwen-tokenizer-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    var shifted = 0
    let alphabet = (0..<256).map { b -> String in
        if (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b) { return String(UnicodeScalar(UInt8(b))) }
        shifted += 1
        return String(UnicodeScalar(UInt32(255 + shifted))!)
    }
    let specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>",
    ]
    let fillers = (267..<max(267, vocabulary)).map { "word\($0)" }
    let gguf = folder.appendingPathComponent("t.gguf")
    try familyGGUF(
        [
            ("general.architecture", "qwen4exp"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen4"),
            ("tokenizer.ggml.tokens", alphabet + [merge.replacingOccurrences(of: " ", with: "")] + specials + fillers),
            ("tokenizer.ggml.merges", [merge]),
            (
                "tokenizer.ggml.token_type",
                [Int](repeating: 1, count: 257) + [Int](repeating: 3, count: specials.count) + [Int](repeating: 1, count: fillers.count)
            ), ("tokenizer.ggml.eos_token_id", 259), ("tokenizer.ggml.padding_token_id", 257),
            (
                "tokenizer.chat_template",
                try String(contentsOf: CheckFixtures.file("models/qwen3.8-flash-next/chat_template.jinja"), encoding: .utf8)
            ),
        ], tensors: [], to: gguf)
    let stops = FamilySupport.stopTokens(try GGUFSource(gguf, tokenizer: true))
    return (try loadTokenizer(FamilySupport.prepare(gguf, into: folder.appendingPathComponent("support"))), stops)
}

/// A 320 x 256 picture of one grey, as a data URL: 8 x 10 image tokens.
func qwenPicture(_ grey: CGFloat) throws -> String {
    let context = CGContext(
        data: nil, width: 320, height: 256, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(),
        bitmapInfo: CGImageAlphaInfo.none.rawValue)!
    context.setFillColor(gray: grey, alpha: 1)
    context.fill(CGRect(x: 0, y: 0, width: 320, height: 256))
    let data = NSMutableData()
    let png = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(png, context.makeImage()!, nil)
    try require(CGImageDestinationFinalize(png), "no PNG")
    return "data:image/png;base64," + (data as Data).base64EncodedString()
}

func loadTokenizer(_ folder: URL) throws -> TokenizerStack {
    final class Box: @unchecked Sendable { var result: Result<TokenizerStack, Error>! }
    let box = Box()
    let done = DispatchSemaphore(value: 0)
    Task {
        do { box.result = .success(try await TokenizerStack(modelDirectory: folder)) } catch { box.result = .failure(error) }
        done.signal()
    }
    done.wait()
    return try box.result.get()
}
