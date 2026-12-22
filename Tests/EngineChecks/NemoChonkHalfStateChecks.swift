import Foundation
import Metal
import OrigamiEngine

/// The `_f16` attention and indexer kernels (`state_precision f16`) against the f32 ones on the same values rounded to
/// half, bit for bit: they differ only in loading a half. NemoChonk's shapes (Nano: 16 heads of 256, indexer 4 of 128;
/// Flash: 32 heads, indexer 8 of 128; the tiny fixture: 4 heads of 64, indexer 4 of 32), every variant, unselected
/// slots, one and many rows; and floats_to_half against Swift's Float16 rounding.
func nemochonkHalfStateKernelsMatch() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw FixtureUnavailable(description: "no Metal device")
    }
    let kernels = try FamilyKernels(device: device)
    var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
    func random() -> Float {
        seed ^= seed << 13
        seed ^= seed >> 7
        seed ^= seed << 17
        return Float(seed >> 40) / Float(1 << 23) - 1
    }
    func floats(_ v: [Float]) -> MTLBuffer { device.makeBuffer(bytes: v, length: max(16, v.count * 4), options: .storageModeShared)! }
    func halves(_ v: [Float]) -> MTLBuffer {
        let h = v.map { Float16($0) }
        return device.makeBuffer(bytes: h, length: max(16, h.count * 2), options: .storageModeShared)!
    }
    func bits(_ b: MTLBuffer, _ n: Int) -> [UInt32] {
        Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: UInt32.self, capacity: n), count: n))
    }
    func run(_ name: String, _ buffers: [MTLBuffer], ints: [Int32], floats: [Float] = [], grid: MTLSize, group: MTLSize) throws {
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        try kernels.dispatch(encoder, name, buffers.map { FamilyKernels.Ref($0) }, ints: ints, floats: floats, grid: grid, group: group)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
    }
    // floats_to_half: values across half's range, its overflow and underflow included.
    let wide = (0..<4099).map { i in random() * Float([1, 1e-6, 1e-3, 100, 7e4][i % 5]) }
    let out = halves([Float](repeating: 0, count: wide.count))
    try run(
        "floats_to_half", [floats(wide), out], ints: [Int32(wide.count)],
        grid: MTLSize(width: (wide.count + 255) / 256, height: 1, depth: 1),
        group: MTLSize(width: 256, height: 1, depth: 1))
    let got = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: UInt16.self, capacity: wide.count), count: wide.count))
    guard got == wide.map({ Float16($0).bitPattern }) else { throw EngineError("floats_to_half differs from Float16 rounding") }

    // Attention: (heads, dim, selected, positions, rows).
    for (heads, dim, selected, positions, rows) in [
        (16, 256, 2048, 5000, 1), (16, 256, 2048, 3000, 20), (32, 256, 300, 400, 3), (4, 64, 8, 40, 1), (4, 64, 8, 40, 12),
    ] {
        let cache = (0..<positions * dim).map { _ in random() }
        let rounded = cache.map { Float(Float16($0)) }
        let sel = floats(
            (0..<rows * selected).map { _ in
                // About one slot in 20 unselected (-1).
                let r = Int32(Float(positions) * (random() * 0.525 + 0.475)) - Int32(positions) / 20
                return Float(bitPattern: UInt32(bitPattern: max(-1, min(r, Int32(positions) - 1))))
            })
        let q = floats((0..<rows * heads * dim).map { _ in random() })
        let p = floats((0..<rows * heads * selected).map { _ in abs(random()) / Float(selected) })
        let width = heads * dim
        let scoreInts = [Int32(heads), Int32(dim), Int32(selected), Int32(width), Int32(dim), 0, 0, Int32.max]
        let valueInts = [Int32(heads), Int32(dim), Int32(selected), 0, 0, Int32(width), Int32(dim), Int32.max]
        let (f32, f16) = (floats(rounded), halves(cache))
        var variants = [("", 1), ("_heads", heads)]
        if heads % 8 == 0 { variants.append(("_heads8", heads / 8)) }
        for (variant, depth) in variants {
            for (name, ints, scalars, input, count, columns) in [
                ("attend_scores", scoreInts, [Float(0.0625)], q, rows * heads * selected, selected),
                ("attend_values", valueInts, [Float(0)], p, rows * heads * dim, variant == "_heads8" ? dim / 4 : dim),
            ] {
                let expected = floats([Float](repeating: .nan, count: count))
                let half = floats([Float](repeating: .nan, count: count))
                let grid = MTLSize(width: (columns + 63) / 64, height: rows, depth: depth)
                let group = MTLSize(width: 64, height: 1, depth: 1)
                try run(name + variant, [input, f32, f32, sel, expected], ints: ints, floats: scalars, grid: grid, group: group)
                try run(name + variant + "_f16", [input, f16, f16, sel, half], ints: ints, floats: scalars, grid: grid, group: group)
                guard bits(half, count) == bits(expected, count) else {
                    throw EngineError(
                        "\(name)\(variant)_f16 differs from \(name)\(variant) on half values: \(heads) heads of \(dim), \(rows) rows")
                }
            }
        }
    }

    // Indexer: (heads, dim, entries, first position, rows); tiled4 where heads are 4 and dims a multiple of 32.
    for (heads, dim, entries, first, rows) in [
        (4, 128, 9001, 9000, 1), (4, 128, 5003, 4747, 256), (8, 128, 3001, 2990, 11), (4, 32, 40, 28, 12),
    ] {
        let keys = (0..<entries * dim).map { _ in random() }
        let (f32, f16) = (floats(keys.map { Float(Float16($0)) }), halves(keys))
        let q = floats((0..<rows * heads * dim).map { _ in random() })
        let w = floats((0..<rows * heads).map { _ in random() })
        let count = rows * entries
        var runs: [(String, [Int32], MTLSize, MTLSize)] = [
            (
                "index_scores", [Int32(heads), Int32(dim), Int32(entries), 1, Int32(first)],
                MTLSize(width: (entries + 63) / 64, height: rows, depth: 1), MTLSize(width: 64, height: 1, depth: 1)
            )
        ]
        if heads == 4 && dim % 32 == 0 {
            runs.append(
                (
                    "index_scores_tiled4", [Int32(heads), Int32(dim), Int32(entries), 1, Int32(first), Int32(rows)],
                    MTLSize(width: (rows + 15) / 16, height: (entries + 31) / 32, depth: 1), MTLSize(width: 256, height: 1, depth: 1)
                ))
        }
        for (name, ints, grid, group) in runs {
            let expected = floats([Float](repeating: .nan, count: count))
            let half = floats([Float](repeating: .nan, count: count))
            try run(name, [q, f32, w, expected], ints: ints, grid: grid, group: group)
            try run(name + "_f16", [q, f16, w, half], ints: ints, grid: grid, group: group)
            guard bits(half, count) == bits(expected, count) else {
                throw EngineError(
                    "\(name)_f16 differs from \(name) on half values: \(heads) heads of \(dim), \(entries) entries, \(rows) rows")
            }
        }
    }
}

/// `state_precision f16` on the tiny NemoChonk fixture against f32: the per-position state takes half the bytes; every
/// position's logits (a prompt read at once, then decoded a token at a time) stay close (cosine, top-1 printed); a state
/// saved and read back (`FamilyStateFile`, as saved prompts are) continues bit for bit; an f32 save is refused by an f16
/// model (sizes differ), so the two never mix even under one key. Reports the numbers on stderr.
func nemochonkHalfStateCloseToF32() throws {
    let full = try tinyNemoChonk()
    let half = try tinyNemoChonk(halfState: true)
    let tokensPath =
        ProcessInfo.processInfo.environment["ORIGAMI_NEMOCHONK_TINY_TOKENS"] ?? NSHomeDirectory()
        + "/nemochonk-work/fixture/seq40.tokens.json"
    let tokens =
        try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: tokensPath))) as? [Int]
        ?? [1] + (0..<39).map { 1000 + ($0 * 97) % 536 }
    var problems: [String] = []
    // The per-position part halves; the recurrent part stays.
    let fixed = full.stateBytes(at: 0)
    guard half.stateBytes(at: 0) == fixed, full.stateBytes(at: 100) - fixed == 2 * (half.stateBytes(at: 100) - fixed),
        full.positionStateBytes(at: 512) == 2 * half.positionStateBytes(at: 512)
    else { throw EngineError("f16 state bytes are not half of f32's per position") }
    func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var (d, x, y) = (0.0, 0.0, 0.0)
        for (u, v) in zip(a, b) {
            d += Double(u) * Double(v)
            x += Double(u) * Double(u)
            y += Double(v) * Double(v)
        }
        return d / (x * y).squareRoot()
    }
    func top(_ v: [Float]) -> Int { v.indices.max { v[$0] < v[$1] }! }
    try full.reset()
    try half.reset()
    let prompt = cosine(try full.forward(tokens), try half.forward(tokens))
    try full.reset()
    try half.reset()
    var lowest = 1.0
    var agree = 0
    var widest: Float = 0
    for token in tokens {
        let (a, b) = (try full.forward([token]), try half.forward([token]))
        lowest = min(lowest, cosine(a, b))
        widest = max(widest, zip(a, b).map { abs($0 - $1) }.max() ?? 0)
        if top(a) == top(b) { agree += 1 }
    }
    FileHandle.standardError.write(
        Data(
            String(
                format:
                    "nemochonk f16 state vs f32: %d tokens, prompt logits cosine %.8f; decoded every position: lowest cosine %.8f, max |logit diff| %.5f, top-1 agrees at %d of %d\n",
                tokens.count, prompt, lowest, widest, agree, tokens.count
            ).utf8))
    // Not the f32 path in disguise: half keys and values move some logit.
    if widest == 0 { problems.append("f16 logits are f32's bit for bit") }
    if prompt < 0.999 || lowest < 0.99 || agree * 10 < tokens.count * 9 {
        problems.append("f16 logits far from f32's (prompt cosine \(prompt), lowest \(lowest), top-1 \(agree) of \(tokens.count))")
    }
    // Saved and read back mid-conversation: the continuation is the same bits.
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("nemochonk-half-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let saved = Array(tokens.prefix(25))
    let rest = Array(tokens.dropFirst(25))
    try half.reset()
    _ = try half.forward(saved)
    try FamilyStateFile.write(half.stateParts(at: saved.count), logits: nil, tokens: saved, epoch: "half", to: folder)
    let straight = try rest.map { try half.forward([$0]) }
    try half.reset()
    let header = try FamilyStateFile.header(folder, epoch: "half", prompt: tokens)
    _ = try FamilyStateFile.read(folder, header: header, into: half.stateParts(at: saved.count))
    half.restored(saved)
    let resumed = try rest.map { try half.forward([$0]) }
    func same(_ a: [Float], _ b: [Float]) -> Bool { a.withUnsafeBytes { x in b.withUnsafeBytes { y in x.elementsEqual(y) } } }
    if !zip(straight, resumed).allSatisfy(same) { problems.append("a restored f16 state continues differently") }
    // An f32 save does not read into the f16 model.
    try full.reset()
    _ = try full.forward(saved)
    try FamilyStateFile.write(full.stateParts(at: saved.count), logits: nil, tokens: saved, epoch: "half", to: folder)
    try half.reset()
    if (try? FamilyStateFile.read(
        folder, header: FamilyStateFile.header(folder, epoch: "half", prompt: tokens), into: half.stateParts(at: saved.count))) != nil
    {
        problems.append("an f32 save was read into an f16 state")
    }
    guard problems.isEmpty else { throw EngineError("state_precision f16: " + problems.joined(separator: "; ")) }
}
