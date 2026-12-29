import Foundation
import Metal
import OrigamiEngine

// Faults a client meets at the wires: a stream cut by a dead model process, a content block Origami does not read, tool
// arguments that come back in the client's order, a refusal no retry can change, and the load a request waited for.

private func require(_ condition: Bool, _ message: @autoclosure () -> String) throws {
    if !condition { throw EngineError("Wire faults: " + message()) }
}

/// Every cut of a stream, at any byte, is told from its end, in all four formats, with the response's head or without; an
/// error event ends a stream too; a reply that is no stream never breaks off.
func streamEndingTellsACutStream() throws {
    let usage: [String: Any] = ["prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3]
    // The text spells every closing event: inside JSON none of them ends the stream.
    let text = "\ndata: [DONE]\n\nevent: message_stop\n\nevent: response.completed\n\n{\"done\":true}\n"
    let deltas: [[String: Any]] = [
        ["reasoning_content": "hm"], ["content": text],
        ["tool_calls": [["index": 0, "id": "c", "type": "function", "function": ["name": "f", "arguments": ""]]]],
        ["tool_calls": [["index": 0, "function": ["arguments": #"{"done":true}"#]]]],
    ]
    for format in [WireFormat.openAI, .anthropic, .responses, .ollama] {
        func writer() -> WireWriter { WireWriter(format: format, id: "id1", created: 0, model: "m", includeUsage: true) }
        let whole = writer()
        var frames = try whole.open()
        for delta in deltas { frames += try whole.frames(delta) }
        frames += try whole.close(reason: "tool_calls", usage: usage)
        let body = frames.reduce(Data(), +)
        let head = Data("HTTP/1.1 200 OK\r\nContent-Type: \(whole.contentType)\r\nConnection: close\r\n\r\n".utf8)
        for (bytes, inBody, from) in [(body, true, 0), (head + body, false, head.count)] {
            var ending = StreamEnding(format: format, body: inBody)
            for (index, byte) in bytes.enumerated() {
                try require(
                    index < from ? !ending.brokeOff : ending.brokeOff, "\(format): a stream cut at byte \(index) of \(bytes.count) passed")
                ending.add([byte])
            }
            try require(!ending.brokeOff && !ending.insideFrame, "\(format): a whole stream was taken for a cut one")
        }
        // A cut, then the error event the front adds: the stream has ended.
        var cut = StreamEnding(format: format, body: true)
        cut.add(body.prefix(body.count / 2))
        try require(cut.brokeOff, "\(format): half a stream passed")
        if cut.insideFrame { cut.add(Data("\n\n".utf8)) }
        for frame in try writer().errorFrame(ServingFailure("gone", status: 502)) { cut.add(frame) }
        try require(!cut.brokeOff && !cut.insideFrame, "\(format): an error event did not end the stream")
        var plain = StreamEnding(format: format, body: false)
        plain.add(Data("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 99\r\n\r\n{\"a\":".utf8))
        try require(!plain.brokeOff, "\(format): a reply that is not a stream broke off")
    }
}

/// A user's block of an unknown type becomes a line saying it was left out, an assistant's is dropped, on every wire, so the
/// conversation goes on; what a client can only mean as a stored conversation is still refused.
func wireUnknownBlocksBecomeNotes() throws {
    func parse(_ body: [String: Any], _ format: WireFormat) throws -> [[String: TemplateValue]] {
        let data = try JSONSerialization.data(withJSONObject: body)
        let request = try ServingRequest.parse(WireTranslation.chatBody(data, format: format), original: data, contextTier: 8192)
        return try TokenizerStack.normalizeMessages(request.messages)
    }
    func text(_ message: [String: TemplateValue]) -> String { if case .string(let text)? = message["content"] { text } else { "" } }
    let anthropic = try parse(
        [
            "model": "m", "max_tokens": 9,
            "messages": [
                [
                    "role": "user",
                    "content": [
                        ["type": "text", "text": "Read"], ["type": "document", "source": ["type": "base64"]],
                        ["type": "image", "source": ["type": "file", "file_id": "f"]],
                    ],
                ],
                ["role": "assistant", "content": [["type": "server_tool_use", "id": "s"], ["type": "text", "text": "Done"]]],
                ["role": "user", "content": "And?"],
            ],
        ], .anthropic)
    try require(
        anthropic.count == 3 && text(anthropic[0]).hasPrefix("Read\n[content of type document was left out")
            && text(anthropic[0]).contains("image file") && text(anthropic[1]) == "Done", "Anthropic: \(anthropic)")
    let responses = try parse(
        [
            "model": "m",
            "input": [
                ["role": "user", "content": [["type": "input_text", "text": "Read"], ["type": "input_file", "file_id": "f"]]],
                ["type": "web_search_call", "id": "w"],
                ["type": "message", "role": "assistant", "content": [["type": "output_text", "text": "Done"]]],
                ["role": "user", "content": [["type": "input_image", "file_id": "f"]]],
            ],
        ], .responses)
    try require(
        responses.count == 3 && text(responses[0]).contains("[content of type input_file was left out")
            && text(responses[2]).contains("image file"),
        "Responses: \(responses)")
    let chat = try parse(
        [
            "messages": [
                ["role": "user", "content": [["type": "text", "text": "Hear"], ["type": "input_audio", "input_audio": ["data": "x"]]]],
                ["role": "assistant", "content": [["type": "refusal", "refusal": "No"], ["type": "audio", "id": "a"]]],
                ["role": "user", "content": "And?"],
            ]
        ], .openAI)
    try require(text(chat[0]).contains("[content of type input_audio was left out") && text(chat[1]) == "No", "OpenAI: \(chat)")
    do {
        _ = try parse(["model": "m", "input": [["type": "item_reference", "id": "x"]]], .responses)
        throw EngineError("Wire faults: an item_reference was accepted")
    } catch let failure as ServingFailure { try require(failure.status == 400, "item_reference: \(failure.status)") }
}

/// Anthropic's `input` and Ollama's `arguments` reach the chat body as the client wrote them (key order, number spelling),
/// without its spaces; other values with the same names, escapes and brackets in strings do not mislead the search.
func wireToolArgumentsKeepKeyOrder() throws {
    let arguments = #"{"path": "a ]}\" b", "zeta": [1, {"b": 1.0, "a": null}], "alpha": {"input": {}}}"#
    let compact = #"{"path":"a ]}\" b","zeta":[1,{"b":1.0,"a":null}],"alpha":{"input":{}}}"#
    let anthropic = #"""
        {"input": {"z": 1}, "model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "input: [{"},
         {"role": "assistant", "content": [{"type": "text", "text": "\\"}, {"input": \#(arguments), "type": "tool_use", "id": "t", "name": "f"},
          {"type": "tool_use", "id": "u", "name": "g"}]},
         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}, {"type": "tool_result", "tool_use_id": "u"}]}]}
        """#
    let ollama = #"""
        {"model": "m", "messages": [{"role": "user", "content": "x"},
         {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": \#(arguments)}}, {"function": {"name": "g"}}]},
         {"role": "tool", "content": "x"}, {"role": "tool", "content": "y"}]}
        """#
    for (body, format) in [(anthropic, WireFormat.anthropic), (ollama, .ollama)] {
        let chat = try WireTranslation.chatBody(Data(body.utf8), format: format)
        let messages = (try JSONSerialization.jsonObject(with: chat) as? [String: Any])?["messages"] as? [[String: Any]] ?? []
        let calls = messages.compactMap { $0["tool_calls"] as? [[String: Any]] }.first ?? []
        let sent = calls.map { ($0["function"] as? [String: Any])?["arguments"] as? String ?? "?" }
        try require(sent == [compact, "{}"], "\(format): \(sent)")
        _ = try ServingRequest.parse(chat, contextTier: 8192)
    }
    // A call without arguments sent back as an empty string is a call without arguments.
    let empty = try ServingRequest.parse(
        Data(
            #"{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": ""}}]}, {"role": "tool", "tool_call_id": "a", "content": "y"}]}"#
                .utf8), contextTier: 8192)
    try require("\(empty.messages[1])".contains("{}"), "empty arguments: \(empty.messages[1])")
}

/// Only what another try cannot change tells the SDKs not to retry; the load the front measured is added to the row's own,
/// and a client cannot send one through the front.
func wireRetryHeaderAndLoadSeconds() throws {
    let slow = ServingFailure("HTTP request deadline exceeded", status: 408, code: "request_timeout")
    try require(
        ServingFailure.timeLimit().retryHeaders == ["X-Should-Retry: false"] && slow.retryHeaders.isEmpty
            && ServingFailure("busy", status: 503, type: "server_busy").retryHeaders.isEmpty, "retry headers")
    let lifecycle = HTTPRequestLifecycle(scope: "worker")
    lifecycle.fields(["load_seconds": 7.5])
    lifecycle.mark("load_start")
    lifecycle.mark("load_end")
    let seconds = lifecycle.finish(outcome: "completed")?["load_seconds"] as? Double ?? 0
    try require((7.5..<8).contains(seconds), "load_seconds \(seconds)")
    var decoder = BoundedHTTPRequestDecoder(maximumHeaderBytes: 4_096, maximumBodyBytes: 4_096)
    guard
        let request = try decoder.append(
            Data("POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nX-Origami-Load-Seconds: 9\r\nContent-Length: 2\r\n\r\n{}".utf8))
    else { throw EngineError("Wire faults: request not read") }
    let forwarded = String(decoding: BoundedHTTPIngress.forwarded(request, requestID: "a"), as: UTF8.self).lowercased()
    try require(!forwarded.contains(BoundedHTTPIngress.loadHeader), "a client's load time was passed on")
}

/// The next pass runs while a token's text is still being sent, and everything that ends a reply early leaves the
/// tokens and the model's position as a send before each pass does.
func servingSendAhead() throws {
    final class Stub: FamilyModel, @unchecked Sendable {
        var position = 0, contextLimit = 8192, routing = QualityDial.exact
        var shouldContinue: () -> Bool = { true }
        var routedExperts: Int { 6 }
        var vocabulary: Int { 261 }
        var expertUses: [Int: Int] { [:] }
        var expertMisses: [Int: Int] { [:] }
        var timing: FamilyRunner.Timing { .init() }
        private let lock = NSCondition()
        private var reads = 0
        var interruptAt = -1
        /// Whether `count` passes have started within `seconds`.
        func started(_ count: Int, within seconds: Double) -> Bool {
            let end = Date(timeIntervalSinceNow: seconds)
            return lock.withLock {
                while reads < count, lock.wait(until: end) {}
                return reads >= count
            }
        }
        func statusNotes() -> [String: Any] { [:] }
        func stateParts(at position: Int) -> [(buffer: MTLBuffer, bytes: Int)] { [] }
        func restored(_ tokens: [Int]) { position = tokens.count }
        func reset() throws { position = 0 }
        func forward(_ tokens: [Int]) throws -> [Float] {
            position += tokens.count
            let reads = lock.withLock {
                self.reads += 1
                lock.broadcast()
                return self.reads
            }
            if reads == interruptAt { throw EngineError("check", code: "gpu_interrupted") }
            var logits = [Float](repeating: -100, count: vocabulary)
            logits[97 + reads % 7] = 100
            return logits
        }
    }
    final class Sent: @unchecked Sendable { var text = "", sends = 0, ahead = 0 }
    let tokenizer = try tinyFamilyTokenizer("{% for m in messages %}{{ m.content }}{% endfor %}")
    func run(_ fields: [String: Any], model: Stub = Stub(), wait: Double = 5, failAt: Int = -1) throws -> (
        sent: Sent, model: Stub, stats: GenerationStatistics?, error: Error?
    ) {
        var body: [String: Any] = [
            "model": "family", "messages": [["role": "user", "content": "Hi"]], "max_tokens": 6, "temperature": 0,
            "reasoning_effort": "none", "prompt_cache_policy": "no_store",
        ]
        for (key, value) in fields { body[key] = value }
        let backend = FamilyServingBackend(model: model, tokenizer: tokenizer, stops: [259], version: "check", fastAllowed: false)
        let request = try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8192)
        let sent = Sent()
        do {
            let stats = try backend.prepare(request, cancellation: GenerationControl()).run { piece in
                sent.sends += 1
                if sent.sends == failAt { throw IOOperationCancelled() }
                if model.started(sent.sends + 1, within: wait) { sent.ahead += 1 }
                sent.text += piece
                return true
            }
            return (sent, model, stats, nil)
        } catch { return (sent, model, nil, error) }
    }
    let prompt = tokenizer.encode("Hi").count
    // The last token is sent without a pass after it.
    let limit = try run([:], wait: 0.5)
    try require(
        limit.error == nil && limit.sent.text.count == 6 && limit.sent.ahead == 5, "limit: \(limit.sent.ahead) ahead, \(limit.sent.text)")
    try require(limit.model.position == prompt + 5 && limit.stats?.finishReason == "length", "limit: position \(limit.model.position)")
    let text = limit.sent.text
    let stop = try run(["stop": [String(text.dropFirst(3).prefix(1))]])
    try require(
        stop.sent.text == String(text.prefix(3)) && stop.stats?.finishReason == "stop" && stop.model.position == prompt + 3,
        "stop: \(stop.sent.text) at \(stop.model.position)")
    // A request for one call may end with any send, so each send comes first.
    let single = try run(
        ["parallel_tool_calls": false, "tools": [["type": "function", "function": ["name": "f", "parameters": ["type": "object"]]]]],
        wait: 0.05)
    try require(single.sent.text.count == 6 && single.sent.ahead == 0, "one call: \(single.sent.ahead) ahead")
    let failed = try run([:], failAt: 2)
    try require(failed.error is IOOperationCancelled && failed.sent.sends == 2, "failed send: \(String(describing: failed.error))")
    // An interrupted pass is retried only after the send under it ended: no text is lost or sent twice.
    let model = Stub()
    model.interruptAt = 4
    let retried = try run([:], model: model, wait: 0.05)
    try require(
        retried.error == nil && retried.stats?.completionTokens == 6 && retried.sent.text.hasPrefix(String(text.prefix(3))),
        "retry: \(retried.sent.text)")
}
