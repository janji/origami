import CryptoKit
import Foundation
import Metal
import OrigamiEngine

/// A small Qwen (`qwenFamilyFixture`) with a projector through the serving backend: a prompt with an image is saved and its
/// next turn restores it without encoding the image again, live or after a restart (the same reply, state and logits); the
/// same text with another picture of the same size reuses nothing past the image; a rewritten tool call goes back to the
/// tool boundary.
func qwenServingImagesToolsAndSaves() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    func require(_ ok: Bool, _ what: @autoclosure () -> String) throws { if !ok { throw EngineError("Qwen serving: " + what()) } }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-qwen-serving-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let (vocabulary, width) = (512, 256)
    let path = try qwenFamilyFixture(in: folder, little: false)
    let (tokenizer, stops) = try qwenTokenizer(vocabulary: vocabulary)
    // The tower's blocks add nothing; what a picture gives still depends on its pixels.
    let tensors = qwenProjectorTensors(output: width)
    try familyGGUF(
        qwenProjectorHeader(output: width), tensors: tensors,
        fill: { name, bytes in
            guard !name.hasPrefix("v.blk."), name != "v.position_embd.weight" else { return nil }
            if name == "mm.0.weight" || name == "mm.2.weight" {
                return (0..<bytes / 2).map { BF16.encode(sin(Float($0) * 0.7) / 40) }.withUnsafeBytes { Data($0) }
            }
            return (0..<bytes / 4).map { sin(Float($0) * 1.3) }.withUnsafeBytes { Data($0) }
        }, to: folder.appendingPathComponent("mmproj-BF16.gguf"))
    final class Lines: @unchecked Sendable {
        private let lock = NSLock()
        private var all: [String] = []
        func add(_ line: String) { lock.withLock { all.append(line) } }
        func take() -> String {
            lock.withLock {
                defer { all = [] }
                return all.filter { $0.hasPrefix("images:") }.joined(separator: "; ")
            }
        }
    }
    let lines = Lines()
    func session() throws -> (FamilyServingBackend, QwenFamilyModel) {
        let ledger = try MemoryLedger(ceiling: 64 << 30, transientMargin: 1, availableFloor: 1)
        let model = try makeFamilyModel(
            FamilyWeights(gguf: GGUFSource(path), device: device), expertBudget: nil, memoryLimit: 8 << 30, context: 8_192, ledger: ledger
        ) { _ in }
        let backend = FamilyServingBackend(model: model, tokenizer: tokenizer, stops: stops, version: "check", fastAllowed: false)
        backend.promptCache = try PromptCache(
            root: folder.appendingPathComponent("cache"), epoch: "qwen-serving", entries: 8,
            entryBytes: PromptCache.entryDiskBytes(context: 8_192) * 2, ledger: ledger, capacity: 8_192)
        backend.epoch = "qwen-serving"
        backend.vision = QwenVisionEncoder.find(beside: folder, hidden: width)
        backend.log = { lines.add($0) }
        return (backend, model as! QwenFamilyModel)
    }
    func serve(_ backend: FamilyServingBackend, _ messages: [[String: Any]], _ maximum: Int, _ extra: [String: Any] = [:]) throws
        -> GenerationStatistics
    {
        var body: [String: Any] = [
            "model": "m", "messages": messages, "max_tokens": maximum, "temperature": 0, "reasoning_effort": "none",
            "origami_return_tokens": true,
        ]
        body.merge(extra) { $1 }
        let request = try ServingRequest.parse(
            JSONSerialization.data(withJSONObject: body), contextTier: 8_192, defaults: ServingDefaults())
        return try backend.prepare(request, cancellation: GenerationControl()).run { _ in true }
    }
    func after(_ model: QwenFamilyModel) -> String {
        var hash = SHA256()
        for part in model.stateParts(at: model.position) {
            hash.update(bufferPointer: UnsafeRawBufferPointer(start: part.buffer.contents(), count: part.bytes))
        }
        return hash.finalize().description
    }
    let text = String(decoding: (0..<700).map { (i: Int) -> UInt8 in UInt8(97 + i * i / 7 % 26) }, as: UTF8.self)
    func ask(_ grey: CGFloat) throws -> [[String: Any]] {
        [
            [
                "role": "user",
                "content": [
                    ["type": "text", "text": "Look:"], ["type": "image_url", "image_url": ["url": try qwenPicture(grey)]],
                    ["type": "text", "text": text],
                ],
            ]
        ]
    }
    let first = try ask(0.2)
    let next = first + [["role": "assistant", "content": "Grey."], ["role": "user", "content": "And now?"]]
    let live = try autoreleasepool {
        let (backend, model) = try session()
        try require(backend.status().vision, "the server says it reads text only")
        let a = try serve(backend, first, 6)
        try require(lines.take().hasPrefix("images: 1 of 1 (80 tokens) encoded"), "the image was not encoded")
        try require(a.promptTokens > 780 && a.cachedTokens == 0, "\(a.promptTokens) prompt tokens, \(a.cachedTokens) reused")
        let b = try serve(backend, next, 6)
        try require(lines.take().hasPrefix("images: 1 restored"), "the next turn encoded its image again")
        try require(b.cachedTokens >= a.promptTokens, "the next turn reused \(b.cachedTokens) of \(a.promptTokens)")
        let state = after(model)
        // The tokens before the picture are the same, so a wrong match would reuse the first picture's rows.
        let other = try serve(backend, try ask(0.8), 6)
        try require(other.promptTokens == a.promptTokens && other.cachedTokens == 0, "another picture reused \(other.cachedTokens) tokens")
        try require(lines.take().hasPrefix("images: 1 of 1"), "the other picture was not encoded")
        return (b, state)
    }
    try autoreleasepool {
        let (backend, model) = try session()
        let b = try serve(backend, next, 6)
        try require(b.cachedTokens == b.promptTokens, "a restart restored \(b.cachedTokens) of \(b.promptTokens)")
        try require(lines.take().hasPrefix("images: 1 restored"), "a restart encoded the image again")
        try require(b.outputTokens == live.0.outputTokens && after(model) == live.1, "the reply after a restart differs")
    }
    // The grammar makes the reply open a tool call; the client sends it back written differently.
    let (backend, _) = try session()
    let parameters: [String: Any] = ["type": "object", "properties": ["path": ["type": "string"]]]
    let tools: [String: Any] = ["tools": [["type": "function", "function": ["name": "read", "parameters": parameters] as [String: Any]]]]
    let forced = tools.merging(["tool_choice": "required"]) { $1 }
    let question: [[String: Any]] = [["role": "user", "content": text]]
    // One token of thinking, then Qwen's own closing sentence: the boundary lies past the saved prompt.
    let thinks = forced.merging(["reasoning_effort": "medium", "thinking_budget": 1]) { $1 }
    let called = try serve(backend, question, 200, thinks)
    let output = called.outputTokens ?? []
    guard let opener = output.firstIndex(of: 265), let end = output.firstIndex(of: 264) else {
        throw EngineError("Qwen serving: the reply opened no tool call: \(output)")
    }
    try require(Array(output[1..<opener]) == tokenizer.thinkClosing, "the think block closed with \(output[..<opener])")
    let call: [String: Any] = ["id": "a", "type": "function", "function": ["name": "read", "arguments": "{\"path\":\"/x\"}"]]
    let reply: [String: Any] = [
        "role": "assistant", "content": "", "reasoning_content": try tokenizer.decode(Array(output[..<end])), "tool_calls": [call],
    ]
    let back = try serve(backend, question + [reply, ["role": "tool", "tool_call_id": "a", "content": "nothing"]], 4, thinks)
    try require(
        back.cachedTokens == called.promptTokens + opener,
        "the tool turn reused \(back.cachedTokens), the call opens at \(called.promptTokens) + \(opener)")
    // Another chat with the same tools starts after them, without a system message too.
    let another = try serve(backend, [["role": "user", "content": "Hello"]], 4, tools)
    try require(another.cachedTokens >= 512, "another chat with the same tools reused \(another.cachedTokens) tokens")
}
