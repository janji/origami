import Foundation
import Metal
import OrigamiEngine

/// `origami_attention`, model-free: the shared family kernel against a CPU sum (DeepSeek's window and ratio-2 rows,
/// GLM's pools and tail, NemoChonk's rows that select everything), its read-only use (attention's output bitwise the
/// same with it encoded), message spans from a real template, and Qwen's decode side kernel against the attention's
/// own weights (output bitwise the same with and without it).
func attentionTelemetryCheck() throws {
    func require(_ value: Bool, _ message: String) throws { if !value { throw EngineError("attention telemetry: " + message) } }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw EngineError("Metal unavailable") }
    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(16, values.count * MemoryLayout<T>.stride), options: .storageModeShared) else {
            throw EngineError("buffer")
        }
        values.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return b
    }
    func floats(_ b: MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: count))
    }
    func run(_ body: (MTLComputeCommandEncoder, MTLCommandBuffer) throws -> Void) throws {
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        try body(encoder, command)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try require(command.status == .completed, "command failed: \(String(describing: command.error))")
    }
    var seed: UInt64 = 7
    func random() -> Float {
        seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Float(seed >> 40) / Float(1 << 24)
    }

    // 1. The shared kernel. Accumulator layout as FamilyAttentionSums: 4 sections, one group, then per-token rows.
    let kernels = try FamilyKernels(device: device)
    let heads = 3
    let capacity = 64
    let width = 4
    let groups = 1
    let tokens = 2
    let map = (0..<capacity).map { Int32($0 < 8 ? 0 : $0 < 20 ? 1 : $0 < 40 ? 2 : -1) }
    let mapBuffer = try buffer(map)
    struct Shape {
        var name: String
        var selected, firstSlot, subtract, ratio, minPosition, tailPool, pickEvery: Int
        var sel: (Int, Int) -> Int32  // (row position, slot) -> selection entry
    }
    let shapes = [
        // DeepSeek: 4 window slots (ring rows 0..<8), then compressed rows (ratio 2) offset by the ring of 8.
        Shape(
            name: "deepseek", selected: 10, firstSlot: 4, subtract: 8, ratio: 2, minPosition: 0, tailPool: 0, pickEvery: 1,
            sel: { pos, j in j < 4 ? Int32((pos - 3 + j) % 8) : j - 4 < (pos + 1) / 2 ? Int32(8 + (j - 4) * 3 % ((pos + 1) / 2)) : -1 }),
        // GLM: pools of 4 (two picked) and the tail; rows below position 11 still select every pool.
        Shape(
            name: "glm", selected: 11, firstSlot: 0, subtract: 0, ratio: 1, minPosition: 11, tailPool: 4, pickEvery: 4,
            sel: { pos, j in
                j < 8 ? Int32([1, 0][j / 4] * 4 + j % 4) : (pos + 1) / 4 * 4 + (j - 8) <= pos ? Int32((pos + 1) / 4 * 4 + (j - 8)) : -1
            }),
        // NemoChonk: positions; rows up to position 11 select all their positions.
        Shape(
            name: "nemochonk", selected: 12, firstSlot: 0, subtract: 0, ratio: 1, minPosition: 12, tailPool: 0, pickEvery: 1,
            sel: { pos, j in Int32((pos * 5 + j * 7) % (pos + 1)) }),
    ]
    let firstPosition = 9
    let rows = 5
    for shape in shapes {
        let selected = shape.selected
        let sel = (0..<rows * selected).map { shape.sel(firstPosition + $0 / selected, $0 % selected) }
        var scores = (0..<rows * heads * selected).map { _ in random() }
        for r in 0..<rows * heads {
            let sum = scores[(r * selected)..<((r + 1) * selected)].reduce(0, +)
            for j in 0..<selected { scores[r * selected + j] /= sum }
        }
        for generation in [false, true] {
            let n = generation ? 1 : rows
            let first = generation ? firstPosition + rows - 1 : firstPosition
            let rowOffset = generation ? rows - 1 : 0
            let p = try buffer(Array(scores[(rowOffset * heads * selected)...]))
            let s = try buffer(Array(sel[(rowOffset * selected)...]))
            let total = capacity * (4 + groups) + tokens * width
            let acc = try buffer([Float](repeating: 0, count: total))
            let token = generation ? capacity * (4 + groups) + 1 * width : -1
            let ints: [Int32] = [
                heads, selected, shape.firstSlot, shape.subtract, shape.ratio, shape.pickEvery, 1, first, shape.minPosition,
                shape.tailPool, capacity, generation ? capacity : 0, (generation ? 3 : 2) * capacity, generation ? 4 * capacity : -1,
                token, width, 0,
            ].map { Int32($0) }
            let before = (Data(bytes: p.contents(), count: p.length), Data(bytes: s.contents(), count: s.length))
            try run { e, _ in
                try kernels.dispatch(
                    e, "attn_telemetry", [.init(p), .init(s), .init(acc), .init(mapBuffer)], ints: ints,
                    grid: MTLSize(width: (selected - shape.firstSlot + 63) / 64, height: n, depth: 1),
                    group: MTLSize(width: 64, height: 1, depth: 1))
            }
            try require(
                before == (Data(bytes: p.contents(), count: p.length), Data(bytes: s.contents(), count: s.length)),
                "\(shape.name) wrote its inputs")
            // The CPU sum, as the definitions read.
            var expect = [Float](repeating: 0, count: total)
            var windowOrAll: Float = 0
            for t in 0..<n {
                let pos = first + t
                for j in 0..<selected {
                    let w = (0..<heads).reduce(Float(0)) { $0 + scores[((rowOffset + t) * heads + $1) * selected + j] } / Float(heads)
                    let raw = Int(sel[(rowOffset + t) * selected + j])
                    let v = raw - shape.subtract
                    let excluded =
                        j < shape.firstSlot || pos < shape.minPosition
                        || (shape.tailPool > 0 && raw >= 0 && v >= (pos + 1) / shape.tailPool * shape.tailPool)
                    if raw < 0 { continue }
                    if excluded {
                        windowOrAll += w
                        continue
                    }
                    for k in 0..<shape.ratio where v * shape.ratio + k < capacity {
                        let q = v * shape.ratio + k
                        expect[(generation ? capacity : 0) + q] += w / Float(shape.ratio)
                        if generation { expect[4 * capacity + q] += w / Float(shape.ratio) }
                        if generation, map[q] >= 0 { expect[token + Int(map[q])] += w / Float(shape.ratio) }
                    }
                    if (j - shape.firstSlot) % shape.pickEvery == 0 { expect[(generation ? 3 : 2) * capacity + v * shape.ratio] += 1 }
                }
            }
            let got = floats(acc, total)
            let worst = zip(got, expect).map { abs($0 - $1) }.max()!
            try require(worst < 1e-5, "\(shape.name) \(generation ? "generated" : "prompt") sums differ from the CPU by \(worst)")
            try require(generation || windowOrAll > 0, "\(shape.name) has no window or all-positions rows to leave out")
            let counted = got[(generation ? capacity : 0)..<((generation ? 2 : 1) * capacity)].reduce(0, +)
            try require(
                counted < Float(n) - windowOrAll + 1e-4, "\(shape.name) counted a window or all-positions row (\(counted))")
            if shape.ratio == 2 {
                // Each compressed row's weight lands on its two tokens, equally (atomic adds in any order).
                for c in 0..<(capacity / 2) where got[(generation ? capacity : 0) + 2 * c] > 0 {
                    try require(
                        abs(got[(generation ? capacity : 0) + 2 * c] - got[(generation ? capacity : 0) + 2 * c + 1]) < 1e-6,
                        "ratio-2 split unequal")
                }
            }
        }
    }

    // 2. Off and on give the same attention output: the kernel between softmax and attend_values changes nothing.
    do {
        let selected = 12
        let dim = 8
        let sel = try buffer((0..<rows * selected).map { Int32(($0 * 7) % 30) })
        let kv = try buffer((0..<64 * dim).map { _ in random() - 0.5 })
        let p = try buffer((0..<rows * heads * selected).map { _ in random() })
        var outputs: [[Float]] = []
        for on in [false, true] {
            let out = try buffer([Float](repeating: 0, count: rows * heads * dim))
            let acc = try buffer([Float](repeating: 0, count: capacity * 5))
            try run { e, _ in
                if on {
                    try kernels.dispatch(
                        e, "attn_telemetry", [.init(p), .init(sel), .init(acc), .init(mapBuffer)],
                        ints: [
                            Int32(heads), Int32(selected), 0, 0, 1, 1, 1, 30, 0, 0, Int32(capacity), 0, 2 * Int32(capacity), -1, -1, 4, 0,
                        ],
                        grid: MTLSize(width: 1, height: rows, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
                }
                try kernels.dispatch(
                    e, "attend_values", [.init(p), .init(kv), .init(kv), .init(sel), .init(out)],
                    ints: [Int32(heads), Int32(dim), Int32(selected), 0, 0, Int32(heads * dim), Int32(dim), Int32.max], floats: [0],
                    grid: MTLSize(width: 1, height: rows, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
            }
            outputs.append(floats(out, rows * heads * dim))
        }
        try require(
            outputs[0].map(\.bitPattern) == outputs[1].map(\.bitPattern) && outputs[0].contains { $0 != 0 },
            "attention output changed with the sums on")
    }

    // 3. Message spans from the Qwen template: in order, each holding its own text, the tools where the declarations are.
    do {
        let template = try String(contentsOf: CheckFixtures.file("models/qwen3.8-flash-next/chat_template.jinja"), encoding: .utf8)
        let tokenizer = try templateTokenizer(template, specials: templateSpecials(template))
        let texts = ["you are terse", "the code is ZEBRA", "noted", "what is the code"]
        let body: [String: Any] = [
            "model": "m", "origami_attention": true,
            "messages": zip(["system", "user", "assistant", "user"], texts).map { ["role": $0, "content": $1] },
            "tools": [["type": "function", "function": ["name": "lookup", "description": "find", "parameters": ["type": "object"]]]],
        ]
        let request = try ServingRequest.parse(JSONSerialization.data(withJSONObject: body), contextTier: 8_192)
        try require(request.attention, "origami_attention was not read")
        let prompt = try ServingPrompt.encode(request, tokenizer: tokenizer)
        let (messages, tools) = AttentionTelemetry.spans(request, tokenizer: tokenizer, prompt: prompt)
        try require(messages.map(\.index) == [0, 1, 2, 3] && messages.first?.first == 0, "span indices")
        for (i, span) in messages.enumerated() {
            if i > 0 { try require(span.first == messages[i - 1].first + messages[i - 1].tokens, "spans not contiguous") }
            let text = tokenizer.encode(texts[i])
            let range = span.first..<(span.first + span.tokens)
            let found = range.contains { start in
                start + text.count <= range.upperBound && Array(prompt[start..<(start + text.count)]) == text
            }
            try require(found, "message \(i) text outside its span \(range)")
        }
        let lookup = tokenizer.encode("lookup")
        try require(
            tools.tokens > 0
                && (tools.first...(tools.first + tools.tokens - lookup.count)).contains {
                    Array(prompt[$0..<($0 + lookup.count)]) == lookup
                },
            "tool declarations outside the tools span")
        let positionMap = AttentionTelemetry.positionMap(messages: messages, tools: tools, positions: prompt.count)
        try require(positionMap[messages[1].first] == 1 && positionMap[tools.first] == 4, "position map")
    }

    // 4. Qwen's decode side kernel: the attention's own weights (CPU from the same BF16 inputs), the output unchanged.
    try autoreleasepool {
        let ledger = try MemoryLedger()
        let attention = try PinnedAttention(ledger: ledger, architecture: .medium, batched: true)
        let shape = ModelLayout.shape
        let keys = 2602
        let position = keys - 1
        var generator = SeededGenerator(seed: 3)
        let blocks = (0..<(keys / 4)).map { $0 }.shuffled(using: &generator).prefix(512).sorted()
        let selection: [UInt32] = blocks.flatMap { b in (0..<4).map { UInt32(b * 4 + $0) } } + [2600, 2601]
        let bf = { (x: Float) -> UInt16 in BF16.encode(x) }
        let q = (0..<shape.heads * 256).map { _ in bf(random() * 2 - 1) }
        let k = (0..<keys * 512).map { _ in bf(random() * 2 - 1) }
        let v = (0..<keys * 512).map { _ in bf(random() * 2 - 1) }
        let (query, key, value) = (try buffer(q), try buffer(k), try buffer(v))
        let plan = try attention.bufferScratchPlan(rows: 1, keys: keys)
        func scratch(_ bytes: Int) throws -> MTLBuffer? { bytes > 0 ? try buffer([UInt8](repeating: 0, count: bytes)) : nil }
        var outputs: [[UInt32]] = []
        var sums: FamilyAttentionSums?
        for on in [false, true] {
            if on {
                let made = try FamilyAttentionSums(
                    device: device, capacity: keys, map: [Int32](repeating: 0, count: keys), width: 1, tokens: 1, groupLayers: [3])
                made.promptCount = position
                made.call = (3, position)
                sums = made
            }
            PinnedAttention.telemetry = sums
            defer { PinnedAttention.telemetry = nil }
            let ids = try buffer([UInt32](repeating: 0, count: PinnedAttention.maximumSelectedKeys))
            let counts = try buffer([UInt32(0)])
            let output = try buffer([Float](repeating: 0, count: shape.attentionWidth))
            let command = queue.makeCommandBuffer()!
            let positions = try attention.encodeHostPositions(command, selected: [selection], keys: keys, ids: ids, counts: counts)
            try attention.encodeAttention(
                command, query: query, key: key, value: value, positions: positions, output: output,
                scratch: .init(
                    intermediate: try scratch(plan.intermediateBytes), sums: try scratch(plan.sumsBytes),
                    maxima: try scratch(plan.maximaBytes), scores: try scratch(plan.scoreBytes)))
            command.commit()
            command.waitUntilCompleted()
            try require(command.status == .completed, "Qwen attention failed")
            outputs.append(
                Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: UInt32.self), count: shape.attentionWidth)))
        }
        try require(outputs[0] == outputs[1], "Qwen attention output changed with the side kernel")
        // CPU weights per head from the same BF16 values, their mean, and the output they give.
        var mean = [Double](repeating: 0, count: keys)
        var worstOutput = 0.0
        let attended = outputs[0].map { Float(bitPattern: $0) }
        for h in 0..<shape.heads {
            let kvHead = h / shape.headsPerKV
            let scores = selection.map { j in
                (0..<256).reduce(0.0) {
                    $0 + Double(0.0625 * BF16.decode(q[h * 256 + $1])) * Double(BF16.decode(k[Int(j) * 512 + kvHead * 256 + $1]))
                }
            }
            let m = scores.max()!
            let e = scores.map { exp($0 - m) }
            let total = e.reduce(0, +)
            for (i, j) in selection.enumerated() { mean[Int(j)] += e[i] / total / Double(shape.heads) }
            for c in stride(from: 0, to: 256, by: 37) {
                let o = selection.enumerated().reduce(0.0) {
                    $0 + e[$1.offset] / total * Double(BF16.decode(v[Int($1.element) * 512 + kvHead * 256 + c]))
                }
                worstOutput = max(worstOutput, abs(o - Double(attended[h * 256 + c])))
            }
        }
        let side = sums!.section(1)
        var rowDifference = 0.0
        for j in selection where j < 2600 { rowDifference += abs(Double(side[Int(j)]) - mean[Int(j)]) }
        try require(worstOutput < 1e-2, "the CPU weights do not give the attention's output (\(worstOutput))")
        try require(rowDifference <= 1e-3, "the side kernel's weights differ from the attention's by \(rowDifference) in the row")
        try require(side[2600] == 0 && side[2601] == 0, "Qwen counted the tail past the last whole block")
        try require(sums!.section(3).reduce(0, +) == 512, "Qwen picks \(sums!.section(3).reduce(0, +)), not 512 blocks")
        try require(sums!.pairs.gen == 1 && sums!.pairs.pre == 0, "Qwen row counts")
        // A drafted step (`stagingFrom`): rows at `position` and the next, staged; the second rejected. The commit (in the next
        // command, as a decode step encodes it) leaves the one-row step's sums, to 1e-5 relative.
        let staged = try FamilyAttentionSums(
            device: device, capacity: keys + 1, map: [Int32](repeating: 0, count: keys + 1), width: 1, tokens: 1, groupLayers: [3])
        staged.promptCount = position
        staged.call = (3, position)
        try staged.enableStaging(rows: 2)
        staged.stagingFrom = position
        PinnedAttention.telemetry = staged
        defer { PinnedAttention.telemetry = nil }
        let k2 = try buffer(k + (0..<512).map { _ in bf(random() * 2 - 1) })
        let v2 = try buffer(v + (0..<512).map { _ in bf(random() * 2 - 1) })
        let q2 = try buffer(q + (0..<shape.heads * 256).map { _ in bf(random() * 2 - 1) })
        let plan2 = try attention.bufferScratchPlan(rows: 2, keys: keys + 1)
        let ids2 = try buffer([UInt32](repeating: 0, count: 2 * PinnedAttention.maximumSelectedKeys))
        let counts2 = try buffer([UInt32](repeating: 0, count: 2))
        let output2 = try buffer([Float](repeating: 0, count: 2 * shape.attentionWidth))
        var command = queue.makeCommandBuffer()!
        let positions2 = try attention.encodeHostPositions(
            command, selected: [selection, Array(selection.dropFirst(4)) + [2602]], keys: keys + 1, ids: ids2, counts: counts2)
        try attention.encodeAttention(
            command, query: q2, key: k2, value: v2, positions: positions2, output: output2,
            scratch: .init(
                intermediate: try scratch(plan2.intermediateBytes), sums: try scratch(plan2.sumsBytes),
                maxima: try scratch(plan2.maximaBytes), scores: try scratch(plan2.scoreBytes)))
        command.commit()
        command.waitUntilCompleted()
        staged.stagingFrom = nil
        staged.keep(verified: 2, kept: 1, firstRow: 0)
        command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        staged.encodeCommit(encoder)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try require(command.status == .completed && staged.pendingKeep == nil, "Qwen staged commit failed")
        for (name, x, y) in [
            ("mass", sums!.section(1), staged.section(1)), ("picks", sums!.section(3), staged.section(3)),
            ("group", sums!.section(4), staged.section(4)), ("token row", sums!.tokenMass, staged.tokenMass),
        ] {
            let worst =
                (0..<keys).map { i -> Float in
                    let (p, r) = (i < x.count ? x[i] : 0, i < y.count ? y[i] : 0)
                    return abs(p - r) / max(1e-6, max(abs(p), abs(r)))
                }.max() ?? 0
            try require(worst <= 1e-5 && y.contains { $0 != 0 }, "Qwen staged \(name) differs from the one-row step by \(worst)")
        }
        try require(staged.section(1)[keys] == 0 && staged.pairs.gen == 1, "Qwen counted the rejected row")
        let left = UnsafeBufferPointer(start: staged.staging!.contents().assumingMemoryBound(to: Float.self), count: 2 * staged.rowStride)
        try require(!left.contains { $0 != 0 }, "Qwen's staged rows were not cleared")
    }
}

private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        return z ^ (z >> 27)
    }
}
