import CryptoKit
import Foundation
import Metal

/// `origami_shorten`: long texts of a request (tool results, documents in a user's message) cut to the parts that matter
/// for its question before the chat template runs, so every model reads a shorter ordinary prompt. What is kept from a
/// text is chosen once and then frozen under its hash: a later turn sends the same shortened text, so saved prompts
/// still match. A text that comes a second time in a conversation is sent whole there: the model asked again. Only the kept places are remembered, never the text. System prompts, tools, the assistant's turns, messages a client marks
/// `origami_whole`, short
/// texts and the end of a user's message are never touched. Anything that fails leaves the text whole.
public final class PromptShortener: @unchecked Sendable {
    /// What the reader needs from the loaded engine: its ledger and its cache's trim (as `MemoryGovernor`).
    public struct Room: Sendable {
        let ledger: MemoryLedger
        let trim: @Sendable () -> UInt64
        public init(ledger: MemoryLedger, trim: @escaping @Sendable () -> UInt64) {
            self.ledger = ledger
            self.trim = trim
        }
    }
    /// Scores `tokens`' first `count` (the text) for the question in the rest.
    package typealias Scorer = (_ tokens: [Int], _ count: Int, _ room: Room?, _ check: () throws -> Void) throws -> [Float]

    /// The least tokens of a text worth shortening, and of what shortening it must save.
    package static let minimumTokens = 4_096, minimumSaving = 1_024
    /// The end of a user's message kept whole (its question), at most, and the question handed to the reader, in characters.
    package static let protectedTokens = 512, questionCharacters = 4_000
    /// The share kept by `origami_shorten: true`.
    package static let defaultShare = 0.3
    static let rememberedTexts = 4_096
    /// The first line of a shortened text: an agent must know that parts are missing before it edits the file they came from,
    /// and how to get them (the same text read again is sent whole).
    package static func note(user: Bool) -> String {
        "[Shortened by Origami to the parts that matter for the question; the gaps are marked. "
            + (user
                ? "If something is missing, ask for the text to be sent again.]\n"
                : "Read it again to get all of it, and never write this version back to a file.]\n")
    }

    private let identity: String
    private let encode: (String) -> [Int]
    private let frame: (_ question: String) -> (before: [Int], after: [Int])
    private let scorer: Scorer
    private let file: URL?
    private let lock = NSLock()
    /// Kept UTF-8 ranges by the text's key, the most recently used last.
    private var frozen: [String: Saved] = [:]
    private var order: [String] = []
    private var unsaved = Set<String>()
    private let log: @Sendable (String) -> Void

    package init(
        identity: String, encode: @escaping (String) -> [Int], frame: @escaping (String) -> (before: [Int], after: [Int]),
        file: URL?, log: @escaping @Sendable (String) -> Void = { _ in }, scorer: @escaping Scorer
    ) {
        self.identity = identity
        self.encode = encode
        self.frame = frame
        self.scorer = scorer
        self.file = file
        self.log = log
        if let file, let saved = StateFile.load(file, empty: [], { try JSONDecoder().decode([Saved].self, from: $0) }) {
            for entry in saved where frozen.updateValue(entry, forKey: entry.key) == nil { order.append(entry.key) }
        }
    }
    private struct Saved: Codable {
        let key: String, kept: [[Int]]
        /// The text's tokens, and those left of it.
        let original, left: Int
    }

    /// A shortener reading with the GGUF at `reader`; its tokenizer files go under `support`, its remembered places in
    /// `file`. Throws when the file cannot be the reader.
    public static func make(
        reader: URL, support: URL, file: URL, log: @escaping @Sendable (String) -> Void
    ) async throws -> PromptShortener {
        let gguf = try GGUFSource(reader)
        _ = try PromptReader.Shape(gguf)
        guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("No Metal device") }
        let folder = support.appendingPathComponent(FamilySupport.key(gguf), isDirectory: true)
        try FamilySupport.prepare(reader, into: folder)
        let tokenizer = try await TokenizerStack(modelDirectory: folder)
        return PromptShortener(
            identity: FamilySupport.key(gguf), encode: { tokenizer.encode($0) },
            frame: { question in
                // As if to be answered without thinking: these last rows look for the answer, and are the ones scored.
                (
                    tokenizer.encode("<|im_start|>user\n"),
                    tokenizer.encode(
                        "\n\nQuestion about the text above: \(question)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                )
            }, file: file, log: log
        ) { tokens, count, room, check in
            func read() throws -> [Float] {
                try autoreleasepool {
                    let reader = try PromptReader(gguf: gguf, tokens: tokens.count, device: device)
                    return Array(try reader.score(tokens, check: check).prefix(count))
                }
            }
            guard let room else { return try read() }
            // Borrowed in the model's own books and given back before it reads: outside them macOS runs short, the governor
            // cuts the budget, and the model writes slowly for minutes.
            let need = try PromptReader.bytes(of: gguf, tokens: tokens.count)
            var scores: [Float] = []
            var began = false
            // The cache gives back whole slabs and the process's own overhead moves meanwhile, so a loan can end some megabytes
            // short (5 of 12 on DeepSeek at 24 GB). What it freed stays free; some slabs more, and it is asked for again.
            for attempt in 1...3 where !began {
                do {
                    try NativeServingBackend.withImageRoom(
                        need, ledger: room.ledger, trim: room.trim, shouldContinue: { (try? check()) != nil }
                    ) { _ in
                        began = true
                        let reservation = try room.ledger.reserve(bytes: need, category: "prompt-reader")
                        defer { try? room.ledger.release(reservation) }
                        scores = try read()
                    }
                } catch {
                    try check()
                    if began || attempt == 3 { throw error }
                    let budget = room.ledger.usableBytes
                    let less = room.ledger.reservedBytes.subtractingReportingOverflow(UInt64(attempt) << 28)
                    let lowered = min(budget, less.overflow ? 1 : less.partialValue)
                    room.ledger.setUsable(lowered)
                    _ = autoreleasepool { room.trim() }
                    // The governor may have moved the budget meanwhile; only this lowering is undone.
                    if room.ledger.usableBytes == lowered { room.ledger.setUsable(budget) }
                }
            }
            return scores
        }
    }

    /// `shorten` for the server (`LocalHTTPConfiguration.shorten`), its report as JSON values.
    public func serve(
        _ request: ServingRequest, share: Double, room: Room?, control: GenerationControl, willRead: () throws -> Void
    ) throws -> (ServingRequest, [String: Any]) {
        let result = try shorten(request, share: share, room: room, check: { try control.check() }) {
            control.report { $0.activity = "a small model picks what matters in a long text" }
            try willRead()
        }
        control.report { $0.activity = nil }
        return (result.request, result.report.wire)
    }

    /// What happened, for `usage.origami_shortened` and the request's record.
    package struct Report {
        var original = 0, kept = 0, texts = 0, remembered = 0
        var seconds = 0.0
        var skipped: String?
        package var wire: [String: Any] {
            var wire: [String: Any] = [
                "original_tokens": original, "kept_tokens": kept, "texts": texts, "remembered_texts": remembered,
                "reader_seconds": (seconds * 1000).rounded() / 1000,
            ]
            if let skipped { wire["skipped"] = skipped }
            return wire
        }
    }

    /// `request` with its long texts shortened to about `share` of their tokens; `willRead` is called once before the first
    /// text is read (not for remembered ones). Throws only when `check` does.
    package func shorten(
        _ request: ServingRequest, share: Double, room: Room?, check: () throws -> Void, willRead: () throws -> Void = {}
    ) throws -> (request: ServingRequest, report: Report) {
        var request = request
        var report = Report()
        var announced = false
        var seen = Set<String>()
        let asked = Self.lastQuestion(request.messages)
        func cut(_ text: String, user: Bool) throws -> String? {
            // Two bytes a token is denser than any real text: shorter ones need no count.
            guard text.utf8.count >= 2 * Self.minimumTokens else { return nil }
            let started = Date()
            defer { report.seconds += Date().timeIntervalSince(started) }
            let protected = user ? Self.question(of: text, encode: encode) : text.endIndex
            let body = text[..<protected]
            let code = Self.looksLikeCode(body)
            let key = SHA256.hash(data: Data("2|\(identity)|\(share)|\(user)|".utf8) + Data(text.utf8)).map { String(format: "%02x", $0) }
                .joined()
            // The same text again: the model asked for it a second time, so this one it gets whole. The first stays as it was.
            guard seen.insert(key).inserted else { return nil }
            if let saved = recall(key), let short = Self.join(text, kept: saved.kept, code: code, note: Self.note(user: user)) {
                report.texts += 1
                report.remembered += 1
                report.original += saved.original
                report.kept += saved.left
                return short
            }
            let pieces = Self.pieces(body, size: code ? 128 : 32, encode: encode)
            let count = pieces.reduce(0) { $0 + $1.tokens.count }
            guard count >= Self.minimumTokens else { return nil }
            let question = user ? String(text[protected...]) : asked
            let (before, after) = frame(String(question.suffix(Self.questionCharacters)))
            let tokens = before + pieces.flatMap(\.tokens) + after
            guard tokens.count <= PromptReader.maximumTokens else {
                report.skipped = "a text of \(count) tokens is longer than the reader takes"
                return nil
            }
            if !announced {
                announced = true
                try willRead()
            }
            let scores: [Float]
            do { scores = Array(try scorer(tokens, before.count + count, room, check).dropFirst(before.count)) } catch {
                try check()  // a client that left ends the request
                report.skipped = "the reader failed: \(error)"
                log("prompt reader: \(error); the text is read whole")
                return nil
            }
            guard scores.count == count, scores.allSatisfy(\.isFinite) else {
                report.skipped = "the reader gave no usable scores"
                return nil
            }
            var kept = Self.choose(pieces, scores: scores, budget: Int(share * Double(count)))
            if protected < text.endIndex { kept.append([body.utf8.count, text.utf8.count]) }
            guard let short = Self.join(text, kept: kept, code: code, note: Self.note(user: user)) else { return nil }
            let left = encode(short).count
            guard left + Self.minimumSaving <= count else { return nil }
            let original = count + (user ? encode(question).count : 0)
            remember(Saved(key: key, kept: kept, original: original, left: left), save: !request.noStore)
            report.texts += 1
            report.original += original
            report.kept += left
            return short
        }
        for i in request.messages.indices {
            guard case .string(let role)? = request.messages[i]["role"], role == "tool" || role == "user" && !request.shortensToolsOnly,
                request.messages[i]["origami_whole"] != .bool(true)
            else { continue }
            switch request.messages[i]["content"] {
            case .string(let text)?:
                if let short = try cut(text, user: role == "user") { request.messages[i]["content"] = .string(short) }
            case .array(var parts)?:
                for p in parts.indices {
                    guard case .object(var part) = parts[p], case .string(let text)? = part["text"],
                        let short = try cut(text, user: role == "user")
                    else { continue }
                    part["text"] = .string(short)
                    parts[p] = .object(part)
                }
                request.messages[i]["content"] = .array(parts)
            default: continue
            }
        }
        return (request, report)
    }

    // MARK: the text

    package struct Piece {
        package let range: Range<Int>
        package let tokens: [Int]
    }
    /// `text` in runs of whole lines of at least `size` tokens each (a line over twice that in parts), with their UTF-8
    /// ranges. Lines are encoded one by one, so a piece's tokens are exactly its text's.
    package static func pieces(_ text: Substring, size: Int, encode: (String) -> [Int]) -> [Piece] {
        var pieces: [Piece] = []
        var tokens: [Int] = []
        var begin = 0
        var end = 0
        func close() {
            if end > begin { pieces.append(Piece(range: begin..<end, tokens: tokens)) }
            (begin, tokens) = (end, [])
        }
        func add(_ part: Substring) {
            tokens += encode(String(part))
            end += part.utf8.count
            if tokens.count >= size { close() }
        }
        var rest = text
        while !rest.isEmpty {
            let stop = rest.firstIndex(where: \.isNewline).map { rest.index(after: $0) } ?? rest.endIndex
            var line = rest[..<stop]
            rest = rest[stop...]
            // About 4 characters a token: a long line goes in parts of that many, cut after a space where one is near.
            while line.count > 8 * size {
                let limit = line.index(line.startIndex, offsetBy: 4 * size)
                let cut = line[..<limit].lastIndex(of: " ").map { line.index(after: $0) } ?? limit
                add(line[..<cut])
                line = line[cut...]
            }
            add(line)
        }
        close()
        return pieces
    }
    /// The UTF-8 ranges of the best pieces by mean score that fit `budget` tokens, joined where they touch, in order.
    package static func choose(_ pieces: [Piece], scores: [Float], budget: Int) -> [[Int]] {
        var at = 0
        let means = pieces.map { piece -> Float in
            defer { at += piece.tokens.count }
            return scores[at..<at + piece.tokens.count].reduce(0, +) / Float(max(1, piece.tokens.count))
        }
        var used = 0
        var chosen = Set<Int>()
        for i in pieces.indices.sorted(by: { (means[$0], $1) > (means[$1], $0) }) where used + pieces[i].tokens.count <= budget {
            used += pieces[i].tokens.count
            chosen.insert(i)
        }
        var ranges: [[Int]] = []
        for i in chosen.sorted() {
            if ranges.last?[1] == pieces[i].range.lowerBound {
                ranges[ranges.count - 1][1] = pieces[i].range.upperBound
            } else {
                ranges.append([pieces[i].range.lowerBound, pieces[i].range.upperBound])
            }
        }
        return ranges
    }
    /// `note`, then the kept ranges of `text` with a mark in each gap; nil when they are not ranges of it.
    package static func join(_ text: String, kept: [[Int]], code: Bool, note: String = "") -> String? {
        let bytes = Array(text.utf8)
        let mark = code ? "// omitted\n" : "[...]\n"
        var out = note
        var last = 0
        for range in kept {
            guard range.count == 2, range[0] >= last, range[0] < range[1], range[1] <= bytes.count,
                let part = String(validating: bytes[range[0]..<range[1]], as: UTF8.self)
            else { return nil }
            if range[0] > last {
                if !out.isEmpty, !out.hasSuffix("\n") { out += "\n" }
                out += mark
            }
            out += part
            last = range[1]
        }
        if last < bytes.count {
            if !out.isEmpty, !out.hasSuffix("\n") { out += "\n" }
            out += mark
        }
        return out
    }
    /// Where the kept end of a user's message begins: its last paragraph, or as many of its last lines (or, without
    /// lines, characters) as `protectedTokens` hold.
    package static func question(of text: String, encode: (String) -> [Int]) -> String.Index {
        func fits(_ from: String.Index) -> Bool { encode(String(text[from...])).count <= protectedTokens }
        let trimmed = text.lastIndex { !$0.isWhitespace }.map { text.index(after: $0) } ?? text.endIndex
        if let gap = text[..<trimmed].range(of: "\n\n", options: .backwards)?.upperBound, fits(gap) { return gap }
        var start = text.endIndex
        while start > text.startIndex {
            let before = text[..<text.index(before: start)].lastIndex(where: \.isNewline).map { text.index(after: $0) } ?? text.startIndex
            guard fits(before) else { break }
            start = before
        }
        // Not one whole line fits: its last characters (four a token at most are tried).
        if start == text.endIndex { start = text.index(text.endIndex, offsetBy: -min(text.count, protectedTokens)) }
        return start
    }
    /// Code, JSON and logs are cut in larger pieces and marked with a comment.
    package static func looksLikeCode(_ text: Substring) -> Bool {
        let lines = text.split(whereSeparator: \.isNewline).prefix(400)
        let marked = lines.filter { $0.hasPrefix("  ") || $0.hasPrefix("\t") || $0.last.map { "{};,)]".contains($0) } == true }
        return !lines.isEmpty && marked.count * 10 >= lines.count * 3
    }
    /// What a tool result is read for: the text of the last user message.
    static func lastQuestion(_ messages: [[String: TemplateValue]]) -> String {
        guard let last = messages.last(where: { $0["role"] == .string("user") }) else { return "What matters in it?" }
        switch last["content"] {
        case .string(let text)?: return text
        case .array(let parts)?:
            return parts.compactMap { part -> String? in
                guard case .object(let part) = part, case .string(let text)? = part["text"] else { return nil }
                return text
            }.joined(separator: "\n")
        default: return ""
        }
    }

    // MARK: what was kept

    private func recall(_ key: String) -> Saved? {
        lock.withLock {
            guard let saved = frozen[key] else { return nil }
            order.removeAll { $0 == key }
            order.append(key)
            return saved
        }
    }
    private func remember(_ entry: Saved, save: Bool) {
        let entries: [Saved] = lock.withLock {
            if frozen.updateValue(entry, forKey: entry.key) == nil { order.append(entry.key) }
            if !save { unsaved.insert(entry.key) }
            while order.count > Self.rememberedTexts {
                let oldest = order.removeFirst()
                frozen[oldest] = nil
                unsaved.remove(oldest)
            }
            return order.filter { !unsaved.contains($0) }.compactMap { frozen[$0] }
        }
        guard save, let file else { return }
        do { try StateFile.replacePrivate(file, with: JSONEncoder().encode(entries)) } catch {
            log("prompt reader: \(error); what it kept is forgotten at the stop")
        }
    }
}
