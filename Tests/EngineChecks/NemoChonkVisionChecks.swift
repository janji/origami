import Foundation
import Metal
import OrigamiEngine

private func require(_ ok: Bool, _ what: @autoclosure () -> String) throws { if !ok { throw EngineError("NemoChonk images: " + what()) } }

/// NemoChonk's images against llama.cpp's mtmd on CPU (ORIGAMI_NEMOCHONK_MMPROJ: the projector GGUF;
/// ORIGAMI_NEMOCHONK_VISION_REFERENCE: a folder with `image.png`, `nemochonk-vocab.gguf`, `embeddings.f32` and
/// `layout.json`, written by `scripts/dump_vision.cpp` of the NemoChonk work folder): the image token counts for a list
/// of picture sizes; the prompt of "Describe", the picture and " briefly." with the image's span and [IMG_END] where
/// llama.cpp puts its image chunk; and each of the span's rows within cosine 0.999 of llama.cpp's.
func nemoChonkVisionMatchesLlamaCpp() throws {
    let environment = ProcessInfo.processInfo.environment
    guard let projector = environment["ORIGAMI_NEMOCHONK_MMPROJ"], let reference = environment["ORIGAMI_NEMOCHONK_VISION_REFERENCE"] else {
        throw FixtureUnavailable(
            description: "set ORIGAMI_NEMOCHONK_MMPROJ and ORIGAMI_NEMOCHONK_VISION_REFERENCE to run the NemoChonk vision check")
    }
    guard MTLCreateSystemDefaultDevice() != nil else { throw FixtureUnavailable(description: "no Metal device") }
    let folder = URL(fileURLWithPath: reference, isDirectory: true)
    let layout = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent("layout.json"))) as! [String: Any]
    let source = try DeepSeekVisionEncoder.open(URL(fileURLWithPath: projector))
    let shape = try NemoChonkVisionEncoder.shape(of: source)
    try require(
        shape.hidden == 2048 && shape.depth == 30 && shape.output == 3072 && shape.maximumTokens == 2116 && shape.longestEdge == 1540,
        "the projector's shape reads \(shape)")

    // Sizes: width, height, llama.cpp's image tokens.
    for size in layout["sizes"] as! [[Int]] {
        let scaled = try NemoChonkImage.size(height: size[1], width: size[0], shape: shape)
        let tokens = NemoChonkImage.tokens(height: scaled.height, width: scaled.width)
        try require(tokens == size[2], "a \(size[0]) x \(size[1]) image takes \(tokens) tokens (\(scaled)), llama.cpp's \(size[2])")
    }

    // The prompt's layout.
    let support = FileManager.default.temporaryDirectory.appendingPathComponent("origami-nemochonk-vision-\(getpid())-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: support) }
    try FamilySupport.prepare(folder.appendingPathComponent("nemochonk-vocab.gguf"), into: support)
    final class Box: @unchecked Sendable {
        var stack: TokenizerStack?
        var error: Error?
    }
    let box = Box()
    let done = DispatchSemaphore(value: 0)
    Task {
        do { box.stack = try await TokenizerStack(modelDirectory: support) } catch { box.error = error }
        done.signal()
    }
    done.wait()
    if let error = box.error { throw error }
    let stack = box.stack!
    let png = try Data(contentsOf: folder.appendingPathComponent("image.png"))
    let url = "data:image/png;base64," + png.base64EncodedString()
    let body: [String: Any] = [
        "model": "m", "reasoning_effort": "high",
        "messages": [
            [
                "role": "user",
                "content": [
                    ["type": "text", "text": "Describe"], ["type": "image_url", "image_url": ["url": url]],
                    ["type": "text", "text": " briefly."],
                ],
            ]
        ],
    ]
    let request = try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192)
    var urls: [String] = []
    let prompt = try ServingPrompt.encode(request, tokenizer: stack, images: &urls)
    try require(stack.imageToken == 10 && urls == [url], "the image token is \(stack.imageToken as Any), the images \(urls.count)")
    try require(prompt.filter { $0 == 10 }.count == 1, "the prompt holds \(prompt.filter { $0 == 10 }.count) image tokens")
    let image = try PromptImage(url: url)
    let size = try NemoChonkImage.size(height: image.height, width: image.width, shape: shape)
    let count = NemoChonkImage.tokens(height: size.height, width: size.width)
    // As `FamilyServingBackend.expandImages`: the span's own id, then [IMG_END].
    let at = prompt.firstIndex(of: 10)!
    let id = DeepSeekImage.token(vocabulary: 262_144, digest: image.digest)
    let ours = Array(prompt[..<at]) + Array(repeating: id, count: count) + stack.encode(NemoChonkImage.end) + Array(prompt[(at + 1)...])
    var theirs: [Int] = []
    var tokens = 0
    for chunk in layout["chunks"] as! [[String: Any]] {
        if let ids = chunk["ids"] as? [Int] {
            theirs += ids
        } else {
            tokens = chunk["n_tokens"] as! Int
            theirs += Array(repeating: id, count: tokens)
        }
    }
    try require(
        ours == theirs,
        "the prompt is \(ours.map { $0 == id ? -1 : $0 }), llama.cpp's \(theirs.map { $0 == id ? -1 : $0 }) (-1: the image)")

    // The span's rows.
    let encoder = try NemoChonkVisionEncoder(source: source, ledger: nil)
    let started = Date()
    let actual = try encoder.encode(
        patches: NemoChonkImage.patches(image, size: size, shape: shape), rows: size.height / NemoChonkImage.patch,
        columns: size.width / NemoChonkImage.patch)
    let seconds = Date().timeIntervalSince(started)
    let expected = try Data(contentsOf: folder.appendingPathComponent("embeddings.f32")).withUnsafeBytes {
        Array($0.bindMemory(to: Float.self))
    }
    try require(
        actual.count == expected.count && actual.count == tokens * 3072,
        "the span has \(actual.count) values, llama.cpp's \(expected.count)")
    var worst = 1.0
    for row in 0..<tokens {
        var (dot, a, b) = (0.0, 0.0, 0.0)
        for i in (row * 3072)..<((row + 1) * 3072) {
            dot += Double(actual[i]) * Double(expected[i])
            a += Double(actual[i]) * Double(actual[i])
            b += Double(expected[i]) * Double(expected[i])
        }
        worst = min(worst, dot / (a * b).squareRoot())
    }
    FileHandle.standardError.write(
        Data(
            String(
                format: "nemochonk vision: %d x %d pixels, %d image tokens in %.1f s, worst cosine %.6f\n", size.width, size.height, tokens,
                seconds, worst
            ).utf8))
    try require(worst >= 0.999, "a row's cosine with llama.cpp's is \(worst)")
}
