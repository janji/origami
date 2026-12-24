import Foundation
import Metal
import OrigamiEngine

private func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Prompt reader: " + what) } }

private func shortenRequest(_ messages: [[String: Any]], _ more: [String: Any] = [:]) throws -> ServingRequest {
    var body: [String: Any] = ["model": "origami", "messages": messages]
    body.merge(more) { $1 }
    return try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 131_072)
}
private func content(_ request: ServingRequest, _ index: Int) -> String {
    if case .string(let text)? = request.messages[index]["content"] { return text }
    return ""
}

/// `origami_shorten` without a model: which texts are cut and which never, that the parts kept are the text's own bytes,
/// that a later turn (another question, another process) sends the same shortened text, and that a failing reader, or none,
/// leaves the text whole while a client that left ends the request.
func promptShortenerKeepsAndFreezes() throws {
    // One token for every four bytes of a line; those of a line with NEEDLE score.
    let encode: (String) -> [Int] = { text in
        text.split(separator: "\n", omittingEmptySubsequences: false).flatMap {
            [Int](repeating: $0.contains("NEEDLE") ? 1 : 0, count: ($0.utf8.count + 3) / 4)
        }
    }
    final class Reads: @unchecked Sendable { var questions: [String] = [], count = 0 }
    let reads = Reads()
    let folder = CheckFixtures.scratch.appendingPathComponent("shorten-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let file = folder.appendingPathComponent("shortened.json")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    func make(_ scorer: PromptShortener.Scorer? = nil) -> PromptShortener {
        PromptShortener(
            identity: "fake", encode: encode,
            frame: { question in
                reads.questions.append(question)
                return ([7, 7], [8, 8, 8])
            }, file: file,
            scorer: scorer ?? { tokens, count, _, _ in
                reads.count += 1
                return tokens.prefix(count).map { $0 == 1 ? 1 : 0 }
            })
    }
    let lines = (0..<900).map { $0 == 450 ? "è la riga NEEDLE numero \($0) 🐋" : "an ordinary line of the document, number \($0)" }
    let document = lines.joined(separator: "\n")
    let system = String(repeating: "A long system prompt line.\n", count: 1200)
    let conversation: [[String: Any]] = [
        ["role": "system", "content": system], ["role": "user", "content": "Which line is odd?"],
        [
            "role": "assistant", "content": "",
            "tool_calls": [["id": "c1", "type": "function", "function": ["name": "read", "arguments": "{}"]]],
        ], ["role": "tool", "tool_call_id": "c1", "content": document],
    ]
    let first = try make().shorten(shortenRequest(conversation), share: 0.3, room: nil, check: {})
    let short = content(first.request, 3)
    try require(content(first.request, 0) == system && content(first.request, 1) == "Which line is odd?", "a protected text changed")
    try require(reads.count == 1 && reads.questions == ["Which line is odd?"], "read \(reads.count) times for \(reads.questions)")
    try require(short.contains(lines[450] + "\n"), "the line that matters was left out")
    try require(encode(short).count * 10 <= encode(document).count * 4, "kept \(encode(short).count) of \(encode(document).count) tokens")
    let kept = Set(lines)
    try require(
        short.split(separator: "\n").allSatisfy {
            kept.contains(String($0)) || $0 == "[...]" || $0 + "\n" == PromptShortener.note(user: false)
        }
            && short.hasPrefix(PromptShortener.note(user: false)) && short.contains("[...]"),
        "a kept line is not the document's own")
    try require(first.report.wire["texts"] as? Int == 1 && first.report.wire["skipped"] == nil, "report \(first.report.wire)")
    // The next turn, in another process: the same text, not read again.
    let later = conversation + [["role": "assistant", "content": "450"], ["role": "user", "content": "And the first line?"]]
    let second = try make().shorten(shortenRequest(later), share: 0.3, room: nil, check: {})
    try require(content(second.request, 3) == short && reads.count == 1, "a later turn sent another text or read it again")
    try require(second.report.wire["remembered_texts"] as? Int == 1, "report \(second.report.wire)")
    // The same file read a second time: whole there, and the first place unchanged.
    let twice =
        conversation + [
            [
                "role": "assistant", "content": "",
                "tool_calls": [["id": "c2", "type": "function", "function": ["name": "read", "arguments": "{}"]]],
            ], ["role": "tool", "tool_call_id": "c2", "content": document],
        ]
    let again = try make().shorten(shortenRequest(twice), share: 0.3, room: nil, check: {})
    try require(content(again.request, 3) == short && content(again.request, 5) == document, "a text read again was not sent whole")
    let stored = String(decoding: try Data(contentsOf: file), as: UTF8.self)
    try require(!stored.contains("NEEDLE") && !stored.contains("ordinary"), "the file holds the text")
    // no_store leaves nothing on disk.
    _ = try make().shorten(shortenRequest(conversation, ["prompt_cache_policy": "no_store"]), share: 0.5, room: nil, check: {})
    try require(String(decoding: try Data(contentsOf: file), as: UTF8.self) == stored, "no_store was written")

    // A document in the user's own message: its last paragraph stays whole and is the question.
    let asked = document + "\n\nWhich line above is odd?\nAnswer with its number."
    let user = try make().shorten(shortenRequest([["role": "user", "content": asked]]), share: 0.3, room: nil, check: {})
    try require(content(user.request, 0).hasSuffix("Which line above is odd?\nAnswer with its number."), "the user's question changed")
    try require(
        content(user.request, 0).contains("NEEDLE") && reads.questions.last == "Which line above is odd?\nAnswer with its number.",
        "question")
    // Tool results only: a user's document stays whole, a tool's is cut as before; a marked message is never cut.
    var marked = conversation
    marked[3]["origami_whole"] = true
    let agent = try make().shorten(
        shortenRequest(conversation + [["role": "user", "content": asked]], ["origami_shorten": "tool_results"]), share: 0.3, room: nil,
        check: {})
    try require(content(agent.request, 4) == asked && content(agent.request, 3).contains("[...]"), "tool_results")
    try require(
        content(try make().shorten(shortenRequest(marked), share: 0.3, room: nil, check: {}).request, 3) == document,
        "a marked message was cut")
    // Text parts: the same; a short text and a request without long texts: untouched, not read.
    let before = reads.count
    let small = try shortenRequest([["role": "user", "content": String(document.prefix(12_000))]])
    try require(
        try make().shorten(small, share: 0.3, room: nil, check: {}).request.messages == small.messages && reads.count == before,
        "a short text")

    // A reader that fails, or gives nothing usable, leaves the text whole; a client that left ends the request.
    let whole = try shortenRequest(conversation)
    let fails: [PromptShortener.Scorer] = [
        { _, _, _, _ in throw EngineError("no memory") }, { _, _, _, _ in [1] }, { _, n, _, _ in [Float](repeating: .nan, count: n) },
    ]
    for scorer in fails {
        let result = try make(scorer).shorten(whole, share: 0.25, room: nil, check: {})
        try require(result.request.messages == whole.messages && result.report.wire["skipped"] != nil, "a failed read changed the request")
    }
    do {
        _ = try make { _, _, _, check in
            try check()
            return []
        }.shorten(whole, share: 0.25, room: nil, check: { throw CancellationError() })
        throw EngineError("Prompt reader: a cancelled read went on")
    } catch is CancellationError {}

    // The field: absent and false read every text whole, true takes the default share, anything outside its range is refused.
    func share(_ value: Any?) throws -> Double? {
        let request = try shortenRequest([["role": "user", "content": "x"]], value.map { ["origami_shorten": $0] } ?? [:])
        return request.shortenTo
    }
    let shares = try [share(nil), share(false), share(true), share(0.5)]
    try require(shares == [nil, nil, PromptShortener.defaultShare, 0.5], "origami_shorten read as \(shares)")
    for wrong: Any in [2, 0, "yes"] {
        if (try? share(wrong)) != nil { throw EngineError("Prompt reader: origami_shorten \(wrong) was accepted") }
    }
    // A long line without spaces, and one text of several scripts: the pieces are the text, in order.
    for text in [String(repeating: "x", count: 5_000), document, "a\r\nb\n\n\nc", ""] {
        let pieces = PromptShortener.pieces(text[...], size: 32, encode: encode)
        let bytes = Array(text.utf8)
        try require(pieces.flatMap { bytes[$0.range] } == bytes, "pieces lost some of the text")
        try require(PromptShortener.join(text, kept: text.isEmpty ? [] : [[0, bytes.count]], code: false) == text, "joining all of it")
    }
}

/// The reader on a tiny random `qwen35` GGUF (eight layers, every second one attention) against a plain CPU forward
/// pass of its first four: the same importance, read whole and in short passes.
func promptReaderMatchesReference() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let (h, f, vocab, heads, groups, layerCount) = (128, 192, 96, 2, 2, 8)
    let inner = groups * 128
    let folder = CheckFixtures.scratch.appendingPathComponent("reader-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    var state: UInt64 = 0x1234_5678
    func random(_ count: Int, _ scale: Float, _ centre: Float = 0) -> [Float] {
        (0..<count).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return centre + (Float(state >> 40) / Float(1 << 24) - 0.5) * 2 * scale
        }
    }
    var w: [String: [Float]] = [:]
    var tensors: [(String, [Int], Int)] = []
    func add(_ name: String, _ shape: [Int], _ scale: Float, _ centre: Float = 0) {
        tensors.append((name, shape, 0))
        w[name] = random(shape.reduce(1, *), scale, centre)
    }
    add("token_embd.weight", [vocab, h], 1)
    add("output_norm.weight", [h], 0.2, 1)
    for l in 0..<layerCount {
        let n = "blk.\(l)."
        add(n + "attn_norm.weight", [h], 0.2, 1)
        add(n + "post_attention_norm.weight", [h], 0.2, 1)
        add(n + "ffn_gate.weight", [f, h], 0.1)
        add(n + "ffn_up.weight", [f, h], 0.1)
        add(n + "ffn_down.weight", [h, f], 0.1)
        if l % 2 == 1 {
            add(n + "attn_q.weight", [heads * 512, h], 0.1)
            add(n + "attn_k.weight", [256, h], 0.1)
            add(n + "attn_v.weight", [256, h], 0.1)
            add(n + "attn_output.weight", [h, heads * 256], 0.1)
            add(n + "attn_q_norm.weight", [256], 0.3, 1)
            add(n + "attn_k_norm.weight", [256], 0.3, 1)
        } else {
            add(n + "attn_qkv.weight", [3 * inner, h], 0.1)
            add(n + "attn_gate.weight", [inner, h], 0.1)
            add(n + "ssm_alpha.weight", [groups, h], 0.1)
            add(n + "ssm_beta.weight", [groups, h], 0.1)
            add(n + "ssm_out.weight", [h, inner], 0.1)
            add(n + "ssm_conv1d.weight", [3 * inner, 4], 0.5)
            add(n + "ssm_dt.bias", [groups], 0.5)
            add(n + "ssm_a", [groups], 0.2, -0.4)
            add(n + "ssm_norm.weight", [128], 0.2, 1)
        }
    }
    let url = folder.appendingPathComponent("tiny.gguf")
    let metadata: [(String, Any)] = [
        ("general.architecture", "qwen35"), ("qwen35.block_count", layerCount), ("qwen35.embedding_length", h),
        ("qwen35.feed_forward_length", f),
        ("qwen35.attention.head_count", heads), ("qwen35.attention.head_count_kv", 1), ("qwen35.full_attention_interval", 2),
        ("qwen35.ssm.group_count", groups), ("qwen35.ssm.state_size", 128), ("qwen35.ssm.conv_kernel", 4), ("qwen35.ssm.inner_size", inner),
        ("qwen35.attention.key_length", 256), ("qwen35.attention.value_length", 256), ("qwen35.rope.dimension_count", 64),
        ("qwen35.rope.freq_base", Float(10_000)), ("qwen35.attention.layer_norm_rms_epsilon", Float(1e-6)),
    ]
    try familyGGUF(metadata, tensors: tensors, data: w.mapValues { $0.withUnsafeBytes { Data($0) } }, to: url)

    // The reference, a token at a time.
    func times(_ name: String, _ x: [Float], first: Int = 0, count: Int? = nil) -> [Float] {
        let m = w[name]!
        return (first..<first + (count ?? m.count / x.count)).map { r in
            var sum = 0.0
            for i in x.indices { sum += Double(m[r * x.count + i]) * Double(x[i]) }
            return Float(sum)
        }
    }
    func rms(_ x: ArraySlice<Float>, _ weight: [Float]) -> [Float] {
        let scale = 1 / (x.reduce(0) { $0 + $1 * $1 } / Float(x.count) + 1e-6).squareRoot()
        return zip(x, weight).map { $0 * scale * $1 }
    }
    func silu(_ x: Float) -> Float { x / (1 + exp(-x)) }
    func unit(_ x: ArraySlice<Float>) -> [Float] {
        let scale = 1 / max(x.reduce(0) { $0 + $1 * $1 }, 1e-6).squareRoot()
        return x.map { $0 * scale }
    }
    func rotate(_ x: [Float], _ position: Int) -> [Float] {
        var y = x
        for i in 0..<32 {
            let angle = Float(position) * pow(10_000, -Float(i) / 32)
            y[i] = x[i] * cos(angle) - x[i + 32] * sin(angle)
            y[i + 32] = x[i] * sin(angle) + x[i + 32] * cos(angle)
        }
        return y
    }
    var conv = [[[Float]]](repeating: [[Float]](repeating: [Float](repeating: 0, count: 3 * inner), count: 3), count: layerCount)
    var delta = [[Float]](repeating: [Float](repeating: 0, count: groups * 128 * 128), count: layerCount)
    var keys = [[[Float]]](repeating: [], count: layerCount)
    var values = keys
    var weights: [[Float]] = []
    func step(_ token: Int, _ position: Int, keep: Bool) {
        var x = Array(w["token_embd.weight"]![token * h..<(token + 1) * h])
        for l in 0..<layerCount / 2 {
            let n = "blk.\(l)."
            let input = rms(x[...], w[n + "attn_norm.weight"]!)
            var mixed: [Float]
            if l % 2 == 1 {
                let q = times(n + "attn_q.weight", input)
                keys[l].append(rotate(rms(times(n + "attn_k.weight", input)[...], w[n + "attn_k_norm.weight"]!), position))
                values[l].append(times(n + "attn_v.weight", input))
                var out: [Float] = []
                for head in 0..<heads {
                    let query = rotate(rms(q[head * 512..<head * 512 + 256], w[n + "attn_q_norm.weight"]!), position)
                    let scores = keys[l].map { zip(query, $0).reduce(0) { $0 + $1.0 * $1.1 } / 16 }
                    let top = scores.max()!
                    let e = scores.map { exp($0 - top) }
                    let sum = e.reduce(0, +)
                    let p = e.map { $0 / sum }
                    if keep { weights.append(p) }
                    for i in 0..<256 {
                        var v: Float = 0
                        for k in p.indices { v += p[k] * values[l][k][i] }
                        out.append(v / (1 + exp(-q[head * 512 + 256 + i])))
                    }
                }
                mixed = times(n + "attn_output.weight", out)
            } else {
                let raw = times(n + "attn_qkv.weight", input)
                let c = w[n + "ssm_conv1d.weight"]!
                let y = raw.indices.map { i in
                    silu(c[i * 4] * conv[l][0][i] + c[i * 4 + 1] * conv[l][1][i] + c[i * 4 + 2] * conv[l][2][i] + c[i * 4 + 3] * raw[i])
                }
                conv[l] = [conv[l][1], conv[l][2], raw]
                let alpha = times(n + "ssm_alpha.weight", input)
                let beta = times(n + "ssm_beta.weight", input).map { 1 / (1 + exp(-$0)) }
                let z = times(n + "attn_gate.weight", input)
                var out: [Float] = []
                for g in 0..<groups {
                    let q = unit(y[g * 128..<(g + 1) * 128])
                    let k = unit(y[inner + g * 128..<inner + (g + 1) * 128])
                    let decay = exp(log(1 + exp(alpha[g] + w[n + "ssm_dt.bias"]![g])) * w[n + "ssm_a"]![g])
                    var o = [Float](repeating: 0, count: 128)
                    for j in 0..<128 {
                        let at = (g * 128 + j) * 128
                        var memory: Float = 0
                        for i in 0..<128 {
                            delta[l][at + i] *= decay
                            memory += delta[l][at + i] * k[i]
                        }
                        let d = (y[2 * inner + g * 128 + j] - memory) * beta[g]
                        for i in 0..<128 {
                            delta[l][at + i] += k[i] * d
                            o[j] += delta[l][at + i] * q[i]
                        }
                        o[j] /= Float(128).squareRoot()
                    }
                    out += zip(rms(o[...], w[n + "ssm_norm.weight"]!), z[g * 128..<(g + 1) * 128]).map { $0 * silu($1) }
                }
                mixed = times(n + "ssm_out.weight", out)
            }
            for i in 0..<h { x[i] += mixed[i] }
            let feed = rms(x[...], w[n + "post_attention_norm.weight"]!)
            mixed = times(
                n + "ffn_down.weight", zip(times(n + "ffn_gate.weight", feed), times(n + "ffn_up.weight", feed)).map { silu($0) * $1 })
            for i in 0..<h { x[i] += mixed[i] }
        }
    }
    let tokens = random(150, 48, 48).map { min(vocab - 1, max(0, Int($0))) }
    let scored = PromptReader.scoredRows
    for (i, token) in tokens.enumerated() { step(token, i, keep: i >= tokens.count - scored) }
    // Each row's weights: smoothed over 13, the largest of its layers and heads; then the mean over the rows.
    var expected = [Float](repeating: 0, count: tokens.count)
    let sources = weights.count / scored
    for row in 0..<scored {
        for i in expected.indices {
            let means = weights[row * sources..<(row + 1) * sources].map { w in
                (max(0, i - 6)...i + 6).reduce(0) { $0 + ($1 < w.count ? w[$1] : 0) } / 13
            }
            expected[i] += means.max()! / Float(scored)
        }
    }
    let gguf = try GGUFSource(url)
    let whole = PromptReader.chunk
    defer { PromptReader.chunk = whole }
    for chunk in [whole, 37] {
        PromptReader.chunk = chunk
        let got = try PromptReader(gguf: gguf, tokens: tokens.count, device: device).score(tokens, check: {})
        let worst = zip(got, expected).map { abs($0 - $1) }.max()!
        let scale = expected.max()!
        try require(worst <= 0.02 * scale, "with passes of \(chunk) a score is off by \(worst) of \(scale)")
        CheckFixtures.measurements.append([
            "check": "prompt_reader_matches_reference", "chunk": chunk, "worst_share": Double(worst / scale),
        ])
    }
    // Any other model is refused by name, before memory is taken.
    try familyGGUF([("general.architecture", "llama")], tensors: [("token_embd.weight", [vocab, h], 0)], to: url)
    if (try? PromptReader.bytes(of: GGUFSource(url), tokens: 100)) != nil { throw EngineError("Prompt reader: a llama file was accepted") }
}

private final class Outcome<T>: @unchecked Sendable { var result: Result<T, Error>? }
private func waitFor<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let box = Outcome<T>()
    let done = DispatchSemaphore(value: 0)
    Task {
        do { box.result = .success(try await body()) } catch { box.result = .failure(error) }
        done.signal()
    }
    done.wait()
    return try box.result!.get()
}

/// The real reader over a file of cases (skipped unless set): ORIGAMI_PROMPT_READER is the GGUF, ORIGAMI_READER_CASES a JSON
/// file {"cases": [{"id", "material", "question", "evidence": [text the answer needs]}]}, ORIGAMI_READER_SHARE the share
/// kept (0.3), ORIGAMI_READER_OUT a file for each case's shortened text and seconds. ORIGAMI_READER_TOKENS, a JSON list of
/// {"text", "ids"}, compares its tokenizer with the model's own instead (no GPU). Fails when under 9 in 10 cases keep their
/// evidence.
func promptReaderKeepsEvidence() throws {
    let environment = ProcessInfo.processInfo.environment
    guard let path = environment["ORIGAMI_PROMPT_READER"] else {
        throw FixtureUnavailable(description: "set ORIGAMI_PROMPT_READER and ORIGAMI_READER_CASES to run the real prompt reader")
    }
    func json(_ path: String) throws -> Any { try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) }
    let folder = CheckFixtures.scratch.appendingPathComponent("reader-real-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    if let list = environment["ORIGAMI_READER_TOKENS"] {
        try FamilySupport.prepare(URL(fileURLWithPath: path), into: folder)
        let loading = Date()
        let tokenizer = try waitFor { try await TokenizerStack(modelDirectory: folder) }
        let loaded = Date()
        var encoded = 0
        for (i, row) in (try json(list) as? [[String: Any]] ?? []).enumerated() {
            let ids = tokenizer.encode(row["text"] as? String ?? "")
            let expected = row["ids"] as? [Int] ?? []
            encoded += ids.count
            if ids != expected {
                let at = zip(ids, expected).prefix { $0 == $1 }.count
                throw EngineError("Prompt reader: text \(i) differs from token \(at) of \(expected.count)")
            }
        }
        CheckFixtures.measurements.append([
            "check": "prompt_reader_tokenizer", "load_seconds": loaded.timeIntervalSince(loading), "tokens": encoded,
            "encode_seconds": Date().timeIntervalSince(loaded),
        ])
        return
    }
    guard let cases = environment["ORIGAMI_READER_CASES"].flatMap({ try? json($0) }) as? [String: Any],
        let list = cases["cases"] as? [[String: Any]]
    else { throw FixtureUnavailable(description: "ORIGAMI_READER_CASES is not a file of cases") }
    let shortener = try waitFor {
        try await PromptShortener.make(
            reader: URL(fileURLWithPath: path), support: folder, file: folder.appendingPathComponent("shortened.json"),
            log: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    }
    func flat(_ text: String) -> String { text.split(whereSeparator: \.isWhitespace).joined(separator: " ") }
    var rows: [[String: Any]] = []
    for item in list {
        let text = (item["material"] as? String ?? "") + "\n\nQuestion about the text above: " + (item["question"] as? String ?? "")
        let result = try shortener.shorten(
            shortenRequest([["role": "user", "content": text]]), share: environment["ORIGAMI_READER_SHARE"].flatMap(Double.init) ?? 0.3,
            room: nil, check: {})
        let short = content(result.request, 0)
        let holds = (item["evidence"] as? [String] ?? []).allSatisfy { flat(short).contains(flat($0)) }
        rows.append(result.report.wire.merging(["id": item["id"] ?? "", "holds": holds, "text": short]) { $1 })
        FileHandle.standardError.write(Data("\(item["id"] ?? "") \(holds ? "kept" : "LOST") \(result.report.wire)\n".utf8))
        if let out = environment["ORIGAMI_READER_OUT"] {
            try JSONSerialization.data(withJSONObject: rows).write(to: URL(fileURLWithPath: out))
        }
    }
    let kept = rows.filter { $0["holds"] as? Bool == true }.count
    CheckFixtures.measurements.append(["check": "prompt_reader_keeps_evidence", "cases": rows.count, "kept": kept])
    try require(kept * 10 >= rows.count * 9, "kept the evidence of \(kept) of \(rows.count) cases")
}
