import Foundation

/// `origami_attention`: how much attention a reply's tokens (and the prompt tokens read in this request) gave each message
/// of the prompt, from the engine's own softmax weights over the positions each attention layer selected. Counted on the
/// GPU per position, reduced to the messages' token spans once, when the request ends. Positions every query attends by
/// construction (a fixed window, rows that still select every position) are not counted.
public struct AttentionTelemetry: Sendable {
    /// Where a message (or the tool declarations) sits in the rendered prompt.
    public struct Span: Sendable, Equatable {
        public var index, first, tokens: Int
        public init(index: Int, first: Int, tokens: Int) {
            self.index = index
            self.first = first
            self.tokens = tokens
        }
    }
    public struct Part: Sendable {
        public var genMass = 0.0, genPeak = 0.0, preMass = 0.0
        public var genSelected = 0, preSelected = 0
        var json: [String: Any] {
            ["gen_mass": genMass, "gen_peak": genPeak, "gen_selected": genSelected, "pre_mass": preMass, "pre_selected": preSelected]
        }
    }
    public var family: String
    public var layers, generated, prefilled: Int
    public var messages: [(span: Span, part: Part)] = []
    public var tools: (span: Span, part: Part)
    public var replyMass = 0.0
    public var replySelected = 0
    /// Per indexer source group: its layer and the generated tokens' mass on each message (the order of `messages`).
    public var bySource: [(sourceLayer: Int, genMass: [Double])] = []
    public var exact = true

    public var json: [String: Any] {
        [
            "version": 1, "family": family, "layers": layers, "generated_tokens": generated, "prefilled_tokens": prefilled,
            "messages": messages.map { m in
                ["index": m.span.index, "first": m.span.first, "tokens": m.span.tokens].merging(m.part.json) { $1 }
            },
            "tools": ["first": tools.span.first, "tokens": tools.span.tokens].merging(tools.part.json) { $1 },
            "reply": ["gen_mass": replyMass, "gen_selected": replySelected],
            "by_source": bySource.map { ["source_layer": $0.sourceLayer, "gen_mass": $0.genMass] }, "exact": exact,
        ]
    }

    /// Each message's span in `prompt`: from where the prompt of the messages before it stops matching (rendered with
    /// the generation prompt, or with an empty user message after them where the template wants one) to where the next
    /// one's starts; the last ends where the prompt with an empty user message after it differs (the generation prompt is
    /// in no span). The tool declarations are where the prompt without tools differs. A wrapper's tokens count toward the
    /// message they wrap, but for the markers two renderings share (a turn's opening token can count toward the turn before).
    /// shortcut: a `tool_choice` instruction moves the last user turn's end into the next span; exact spans need the
    /// template's own message marks.
    public static func spans(_ request: ServingRequest, tokenizer: TokenizerStack, prompt: [Int]) -> (messages: [Span], tools: Span) {
        func common(_ a: [Int]) -> Int {
            var n = 0
            while n < a.count, n < prompt.count, a[n] == prompt[n] { n += 1 }
            return n
        }
        func rendered(_ count: Int, placeholder: Bool) -> [Int]? {
            var prefix = request
            prefix.messages = Array(request.messages[..<count])
            if placeholder { prefix.messages.append(["role": .string("user"), "content": .string("")]) }
            return try? ServingPrompt.encode(prefix, tokenizer: tokenizer)
        }
        let count = request.messages.count
        var bounds = [0]
        for i in 1..<max(1, count) {
            let ids = rendered(i, placeholder: false) ?? rendered(i, placeholder: true)
            bounds.append(min(prompt.count, max(bounds.last!, ids.map(common) ?? bounds.last!)))
        }
        bounds.append(max(bounds.last!, rendered(count, placeholder: true).map(common) ?? prompt.count))
        var tools = Span(index: -1, first: 0, tokens: 0)
        if !request.tools.isEmpty,
            let bare = try? { () throws -> [Int] in
                var images: [String] = []
                return try ServingPrompt.encode(request, tokenizer: tokenizer, images: &images, tools: [])
            }()
        {
            let head = common(bare)
            var tail = 0
            while tail < bare.count - head, tail < prompt.count - head, bare[bare.count - 1 - tail] == prompt[prompt.count - 1 - tail] {
                tail += 1
            }
            tools = Span(index: -1, first: head, tokens: max(0, prompt.count - tail - head))
        }
        let messages = (0..<count).map { i in Span(index: i, first: bounds[i], tokens: bounds[i + 1] - bounds[i]) }
        return (messages, tools)
    }

    /// Message index per position (tools: `messages.count`, elsewhere -1), for the per-token peaks counted on the GPU.
    public static func positionMap(messages: [Span], tools: Span, positions: Int) -> [Int32] {
        var map = [Int32](repeating: -1, count: positions)
        for m in messages { for p in m.first..<min(positions, m.first + m.tokens) { map[p] = Int32(m.index) } }
        for p in tools.first..<min(positions, tools.first + tools.tokens) { map[p] = Int32(messages.count) }
        return map
    }

    /// The report from per-position sums: masses over the counted (row, layer) passes (`generatedPairs`, `prefilledPairs`),
    /// picks per position, per-token peaks (`tokenMass`, `generatedRows` rows of `messages.count + 1`, tools last), and
    /// per source group.
    public static func reduce(
        family: String, layers: Int, generated: Int, generatedPairs: Int, generatedRows: Int, prefilled: Int, prefilledPairs: Int,
        promptCount: Int,
        messages spans: [Span], tools toolSpan: Span, preMass: [Float], genMass: [Float], prePicks: [Float], genPicks: [Float],
        tokenMass: [Float], groups: [(sourceLayer: Int, mass: [Float])], exact: Bool
    ) -> AttentionTelemetry {
        // Means over the (row, layer) passes that counted: generated_tokens x layers when every pass did.
        let genScale = generatedPairs > 0 ? 1 / Double(generatedPairs) : 0
        let preScale = prefilledPairs > 0 ? 1 / Double(prefilledPairs) : 0
        let toolRange = toolSpan.first..<(toolSpan.first + toolSpan.tokens)
        func positions(_ s: Span) -> [Int] { (s.first..<(s.first + s.tokens)).filter { s.index < 0 || !toolRange.contains($0) } }
        func sum(_ a: [Float], _ ps: [Int]) -> Double { ps.reduce(0) { $1 < a.count ? $0 + Double(a[$1]) : $0 } }
        let width = spans.count + 1
        func peak(_ column: Int) -> Double {
            guard layers > 0, width > 0 else { return 0 }
            var best: Float = 0
            var row = 0
            while (row + 1) * width <= tokenMass.count, row < generatedRows {
                best = max(best, tokenMass[row * width + column])
                row += 1
            }
            return Double(best) / Double(layers)
        }
        func part(_ s: Span, column: Int) -> Part {
            let ps = positions(s)
            return Part(
                genMass: sum(genMass, ps) * genScale, genPeak: peak(column), preMass: sum(preMass, ps) * preScale,
                genSelected: Int(sum(genPicks, ps)), preSelected: Int(sum(prePicks, ps)))
        }
        var report = AttentionTelemetry(
            family: family, layers: layers, generated: generated, prefilled: prefilled,
            tools: (toolSpan, part(toolSpan, column: spans.count)))
        report.messages = spans.enumerated().map { (column, s) in (s, part(s, column: column)) }
        let reply = Array(promptCount..<max(promptCount, min(genMass.count, promptCount + generated)))
        report.replyMass = sum(genMass, reply) * genScale
        report.replySelected = Int(sum(genPicks, reply))
        report.bySource = groups.map { g in (g.sourceLayer, spans.map { sum(g.mass, positions($0)) * genScale }) }
        report.exact = exact
        return report
    }
}
