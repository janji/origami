import Foundation
import OrigamiEngine

private func nemoChonkAssert(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
    guard try condition() else { throw EngineError("NemoChonk tokenizer: " + message) }
}

/// NemoChonk's tokenizer and chat template against llama.cpp's (`ORIGAMI_NEMOCHONK_FIXTURES`: a folder holding
/// `nemochonk-vocab.gguf`, `tok-*.json` {"text", "ids"} and `chat-*.json` {"messages", "tools", "kwargs", "ids"}).
/// Each text tokenizes to the same ids after the BOS, and each conversation, sent as a request, renders and tokenizes to
/// the same ids, its effort as the fixture's (the template's `high` when it names none). Then the reply's side: a
/// `[THINK]` the model opens splits off as reasoning, and `[TOOL_CALLS]name[ARGS]{…}` calls parse, two in a row.
func nemoChonkTokenizerMatchesLlamaCpp() throws {
    guard let path = ProcessInfo.processInfo.environment["ORIGAMI_NEMOCHONK_FIXTURES"] else {
        throw FixtureUnavailable(description: "set ORIGAMI_NEMOCHONK_FIXTURES to a folder of NemoChonk tokenizer fixtures")
    }
    let folder = URL(fileURLWithPath: path)
    let support = FileManager.default.temporaryDirectory.appendingPathComponent(
        "origami-nemochonk-tokenizer-\(getpid())-\(UUID().uuidString)")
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
    try nemoChonkAssert(stack.thinkStart == 34 && stack.thinkEnd == 35, "[THINK] and [/THINK] are not tokens 34 and 35")
    try nemoChonkAssert(stack.toolCallOpeners == [9], "[TOOL_CALLS] is not the one tool-call opener")

    var failures: [String] = []
    let files = try FileManager.default.contentsOfDirectory(atPath: path).sorted()
    for file in files where file.hasPrefix("tok-") && file.hasSuffix(".json") {
        let fixture = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent(file))) as! [String: Any]
        let expected = fixture["ids"] as! [Int]
        let ours = [1] + stack.encode(fixture["text"] as! String)
        if ours != expected { failures.append("\(file): \(ours.prefix(24)) vs \(expected.prefix(24))") }
    }
    var chats = 0
    for file in files where file.hasPrefix("chat-") && file.hasSuffix(".json") {
        let fixture = try JSONSerialization.jsonObject(with: Data(contentsOf: folder.appendingPathComponent(file))) as! [String: Any]
        let kwargs = fixture["kwargs"] as? [String: Any] ?? [:]
        var body: [String: Any] = [
            "model": "m", "messages": fixture["messages"]!, "reasoning_effort": kwargs["reasoning_effort"] ?? "high",
        ]
        if let tools = fixture["tools"] as? [Any] { body["tools"] = tools }
        let request = try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192)
        let ours = try ServingPrompt.encode(request, tokenizer: stack)
        let expected = fixture["ids"] as! [Int]
        if ours != expected {
            let at = TokenizerStack.commonTokenPrefix(ours, expected)
            failures.append(
                "\(file) differs at token \(at): ours \(try stack.decode(Array(ours[at...].prefix(16))).debugDescription), "
                    + "llama.cpp's \(try stack.decode(Array(expected[at...].prefix(16))).debugDescription)")
        }
        chats += 1
    }
    try nemoChonkAssert(failures.isEmpty, failures.joined(separator: "\n"))
    try nemoChonkAssert(chats > 0, "no chat-*.json fixtures in \(path)")

    // Every effort Origami takes renders as one the template accepts (low, high or max).
    for (effort, level) in [
        ("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max"),
    ] {
        let ids = try stack.encodeChat(messages: [["role": .string("user"), "content": .string("Hi")]], reasoningEffort: effort)
        try nemoChonkAssert(
            try stack.decode(ids).contains("{\"reasoning_effort\": \"\(level)\"}"), "effort \(effort) does not render as \(level)")
    }
    try nemoChonkAssert(ServingDefaults.efforts(for: .nemochonk) == ["low", "high", "max"], "NemoChonk's efforts")

    // The think closer closes only a block the model opened.
    func closer() -> ThinkCloser { ThinkCloser(open: false, maximumTokens: 4096, budget: 2, end: 35, closing: [35], opener: 34) }
    let opened = closer()
    let answered = closer()
    try nemoChonkAssert(
        opened.next([]) == nil && opened.next([34]) == nil && opened.next([34, 5]) == [35], "an opened block is not closed")
    try nemoChonkAssert(answered.next([7]) == nil && answered.next([7, 8, 9]) == nil, "an answer without [THINK] is closed")

    // The reply: the model opens its reasoning, or answers at once; two calls in a row, the second split across deltas.
    func reply(_ pieces: [String], effort: String = "none", tools: Bool = false) throws -> ServingStream {
        var body: [String: Any] = ["model": "m", "messages": [["role": "user", "content": "Hi"]], "reasoning_effort": effort]
        if tools {
            body["tools"] = [
                [
                    "type": "function",
                    "function": ["name": "get_weather", "parameters": ["type": "object", "properties": ["city": ["type": "string"]]]],
                ]
            ]
        }
        let stream = ServingStream(
            request: try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192), family: .nemochonk)
        for piece in pieces { _ = try stream.push(piece) }
        _ = try stream.finish(reason: "stop")
        return stream
    }
    let thought = try reply(["[TH", "INK]Let me see.[/TH", "INK]Rome."])
    try nemoChonkAssert(
        thought.reasoning == "Let me see." && thought.text == "Rome.", "a [THINK] block: \(thought.reasoning) | \(thought.text)")
    let direct = try reply(["[T", "his] is the answer."], effort: "high")
    try nemoChonkAssert(direct.reasoning.isEmpty && direct.text == "[This] is the answer.", "an answer without [THINK]: \(direct.text)")
    let calls = try reply(
        [
            "[THINK]Two cities.", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}", "[TOOL_CALLS]get_wea", "ther[ARGS]{\"city\": \"Pa",
            "ris \\\"}{\\\"\", \"days\": [1, 2]}",
        ], tools: true)
    try nemoChonkAssert(
        calls.reasoning == "Two cities." && calls.text.isEmpty
            && calls.calls.map(\.inputJSON)
                == ["{\"city\":\"Rome\"}", "{\"city\":\"Paris \\\"}{\\\"\",\"days\":[1,2]}"],
        "two calls: \(calls.reasoning) | \(calls.text) | \(calls.calls.map(\.inputJSON))")
    let broken = try reply(["[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\""], tools: true)
    try nemoChonkAssert(
        broken.calls.isEmpty && broken.text == "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"", "an unclosed call: \(broken.text)")
    // The calls sent back as a client sends them render as the model wrote them (json.dumps spacing), then its `</s>`.
    let history: [String: Any] = [
        "model": "m", "reasoning_effort": "high",
        "tools": [["type": "function", "function": ["name": "get_weather", "parameters": ["type": "object"]]]],
        "messages": [
            ["role": "user", "content": "Hi"], calls.message,
            ["role": "tool", "tool_call_id": calls.calls[0].id, "content": "21"],
            ["role": "tool", "tool_call_id": calls.calls[1].id, "content": "19"],
        ],
    ]
    let rendered = try stack.decode(
        ServingPrompt.encode(ServingRequest.parse(JSONSerialization.data(withJSONObject: history), contextTier: 8192), tokenizer: stack))
    try nemoChonkAssert(
        rendered.contains(
            "[/INST][THINK]Two cities.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}[TOOL_CALLS]get_weather[ARGS]"
                + "{\"city\": \"Paris \\\"}{\\\"\", \"days\": [1, 2]}</s>[TOOL_RESULTS]21[/TOOL_RESULTS][TOOL_RESULTS]19[/TOOL_RESULTS]"),
        "the calls sent back render as \(rendered)")
}
