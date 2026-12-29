import Foundation
import Metal
import OrigamiEngine

/// Family kernels rewritten for speed give the bits their previous versions gave, on random data of the real shapes
/// (DeepSeek-V4.1-Flash and GLM-5.3-Flash decode and prompt rows), ties, -inf and NaN included. The previous kernels are
/// kept here verbatim (renamed `previous_*`), compiled with `FamilyKernels`' options.
private struct Previous {
    let device: MTLDevice, queue: MTLCommandQueue, library: MTLLibrary, kernels: FamilyKernels
    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("No Metal device")
        }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        self.device = device
        self.queue = queue
        library = try device.makeLibrary(source: previousFamilyKernels, options: options)
        kernels = try FamilyKernels(device: device)
    }
    func buffer(_ v: [Float]) -> MTLBuffer { device.makeBuffer(bytes: v, length: max(16, v.count * 4), options: .storageModeShared)! }
    func filled(_ count: Int, _ value: UInt32 = 0x7FC0_0001) -> MTLBuffer {
        buffer([Float](repeating: Float(bitPattern: value), count: count))
    }
    func bits(_ b: MTLBuffer, _ count: Int, at: Int = 0) -> [UInt32] {
        Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: UInt32.self, capacity: at + count) + at, count: count))
    }
    /// One dispatch of the previous kernel `name` (arguments packed as `FamilyKernels.dispatch` packs them).
    func previous(_ name: String, _ buffers: [MTLBuffer], ints: [Int32] = [], floats: [Float] = [], grid: MTLSize, group: MTLSize) throws {
        let state = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(state)
        for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i) }
        var words = ints.map { UInt32(bitPattern: $0) } + floats.map(\.bitPattern)
        if words.isEmpty { words = [0] }
        encoder.setBytes(&words, length: words.count * 4, index: buffers.count)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
    }
    /// One dispatch of the engine's kernel `name`.
    func current(_ name: String, _ buffers: [MTLBuffer], ints: [Int32] = [], floats: [Float] = [], grid: MTLSize, group: MTLSize) throws {
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        try kernels.dispatch(encoder, name, buffers.map { FamilyKernels.Ref($0) }, ints: ints, floats: floats, grid: grid, group: group)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
    }
}

private struct Random {
    var state: UInt64
    mutating func next() -> UInt64 {
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return state
    }
    /// Uniform in [-1, 1).
    mutating func float() -> Float { Float(next() >> 40) / Float(1 << 23) - 1 }
}

/// index_select (a bound from the simdgroups' largest entries, a histogram of what reaches it, segments written by every
/// simdgroup) against the previous bisection with one writing thread: DeepSeek's compressed rows (20,480 and 10,240
/// entries, top 512, offset by the ring), NemoChonk's (30,001 and 100,003 entries, top 2,048), GLM's and Qwen's pools
/// (width 4 with the tail) and a top no simdgroup's lanes can bound, with fewer, as many and more entries visible than
/// the top, several rows a dispatch, scores with many ties, -inf runs (masked candidate blocks), all -inf, all equal,
/// NaNs, the largest side by side, mostly zeros, and ascending; 1,024, 1,000 (a partial simdgroup), 256 and 32 threads a row.
func familyIndexSelectMatchesPrevious() throws {
    let k = try Previous()
    var random = Random(state: 0x2545_F491_4F6C_DD1D)
    func scores(_ count: Int, pattern: Int) -> [Float] {
        (0..<count).map { i in
            switch pattern {
            case 0: return random.float()
            case 1: return Float(Int(random.float() * 6)) / 4  // many ties
            case 2: return i / 8 % 3 == 1 ? -Float.infinity : Float(Int(random.float() * 40)) / 8  // masked blocks
            case 3: return -.infinity
            case 4: return 0.5
            case 5: return i % 97 == 0 ? .nan : i % 89 == 0 ? -.nan : random.float()
            case 6: return random.float() + (abs(i - count / 2) < 1500 ? 3 : 0)
            case 7: return max(random.float() - 0.95, 0)
            default: return Float(i) / 1000
            }
        }
    }
    // (entries, pool, top, selected, first position, tail, width, offset, rows)
    let cases: [(Int, Int, Int, Int, Int, Int, Int, Int, Int)] = [
        (20480, 1, 512, 512, 20479, 0, 1, 384, 1), (10240, 2, 512, 512, 20479, 0, 1, 384, 1), (20480, 1, 512, 512, 19000, 0, 1, 384, 3),
        (700, 1, 512, 512, 300, 0, 1, 384, 2), (512, 1, 512, 512, 511, 0, 1, 384, 1), (513, 1, 512, 512, 512, 0, 1, 384, 1),
        (5000, 4, 128, 515, 19999, 1, 4, 0, 1), (5000, 4, 128, 515, 19990, 1, 4, 0, 4), (40, 4, 128, 515, 150, 1, 4, 0, 3),
        (100_003, 1, 2048, 2048, 99_990, 0, 1, 0, 3), (30_001, 1, 2048, 2048, 30_000, 0, 1, 0, 1),
        (7500, 4, 512, 2051, 30_001, 1, 4, 0, 2), (6000, 1, 5000, 5000, 5999, 0, 1, 0, 1),
    ]
    var checked = 0
    for (entries, pool, top, selected, first, tail, width, offset, rows) in cases {
        for pattern in 0...8 {
            let input = k.buffer((0..<rows).flatMap { _ in scores(entries, pattern: pattern) })
            let ints = [
                Int32(entries), Int32(pool), Int32(top), Int32(selected), Int32(first), Int32(tail), Int32(width), Int32(offset),
                Int32(selected),
            ]
            let expected = k.filled(rows * selected)
            try k.previous(
                "previous_index_select", [input, expected], ints: ints, grid: MTLSize(width: rows, height: 1, depth: 1),
                group: MTLSize(width: 256, height: 1, depth: 1))
            for threads in [1024, 1000, 256, 32] {
                let got = k.filled(rows * selected)
                try k.current(
                    "index_select", [input, got], ints: ints, grid: MTLSize(width: rows, height: 1, depth: 1),
                    group: MTLSize(width: threads, height: 1, depth: 1))
                guard k.bits(got, rows * selected) == k.bits(expected, rows * selected) else {
                    throw EngineError(
                        "index_select differs from the previous kernel: \(entries) entries of pool \(pool), top \(top), rows \(rows) at \(first), pattern \(pattern), \(threads) threads"
                    )
                }
                checked += 1
            }
        }
    }
    guard checked == cases.count * 9 * 4 else { throw EngineError("index_select: \(checked) cases run") }
}

/// candidate_blocks (index_select's threshold, every simdgroup ranking its own segment) against the previous bisection with
/// one writing thread: DeepSeek's 2,048 best blocks of 8 at 30,000 and 150,001 entries, fewer blocks than the top, rows whose
/// last blocks are not visible, ratio 2, with ties, -inf runs, all -inf, all equal and ascending scores; 256, 1,024 and 100
/// threads a row.
func familyCandidateBlocksMatchPrevious() throws {
    let k = try Previous()
    var random = Random(state: 0x2545_F491_4F6C_DD1D)
    // (entries, block, top, first position, ratio, rows)
    let cases: [(Int, Int, Int, Int, Int, Int)] = [
        (30_000, 8, 2048, 29_999, 1, 1), (30_000, 8, 2048, 29_980, 1, 3), (150_001, 8, 2048, 150_000, 1, 2), (9_000, 8, 2048, 8_990, 1, 2),
        (15_000, 8, 16, 29_990, 2, 3), (700, 8, 12, 3, 1, 2), (4_099, 4, 1_000, 3_000, 1, 2),
    ]
    for (entries, block, top, first, ratio, rows) in cases {
        let blocks = (entries + block - 1) / block
        let stride = blocks + 5
        for pattern in 0...5 {
            let scores = k.buffer(
                (0..<rows * entries).map { i in
                    switch pattern {
                    case 0: return random.float()
                    case 1: return Float(Int(random.float() * 6)) / 4
                    case 2: return i / 24 % 3 == 1 ? -.infinity : random.float()
                    case 3: return -.infinity
                    case 4: return 0.5
                    default: return Float(i) / 1000
                    }
                })
            let ints = [entries, block, blocks, top, first, ratio, stride].map { Int32($0) }
            let grid = MTLSize(width: rows, height: 1, depth: 1)
            let expected = k.filled(rows * stride)
            try k.previous(
                "previous_candidate_blocks", [scores, expected], ints: ints, grid: grid, group: MTLSize(width: 256, height: 1, depth: 1))
            for threads in [256, 1024, 100] {
                let got = k.filled(rows * stride)
                try k.current(
                    "candidate_blocks", [scores, got], ints: ints, grid: grid, group: MTLSize(width: threads, height: 1, depth: 1))
                guard k.bits(got, rows * stride) == k.bits(expected, rows * stride) else {
                    throw EngineError(
                        "candidate_blocks differs from the previous kernel: \(entries) entries, top \(top), \(rows) rows at \(first), pattern \(pattern), \(threads) threads"
                    )
                }
            }
        }
    }
}

/// index_scores (eight heads as independent sums) against the previous one sum a head: DeepSeek's indexer (32 heads of
/// 128 over 20,480 entries of ratio 1, 10,240 of ratio 2) and smaller head counts that leave a remainder or only one,
/// one row and several rows a dispatch, entries not yet visible included.
func familyIndexScoresMatchesPrevious() throws {
    let k = try Previous()
    var random = Random(state: 0x9E37_79B9_7F4A_7C15)
    // (heads, dim, entries, pool, first position, rows)
    let cases: [(Int, Int, Int, Int, Int, Int)] = [
        (32, 128, 20480, 1, 20479, 1), (32, 128, 10240, 2, 20479, 1), (32, 128, 2000, 1, 1990, 5),
        (12, 128, 700, 4, 2700, 3), (4, 16, 330, 1, 300, 2), (64, 64, 900, 1, 950, 1), (4, 128, 30_001, 1, 30_000, 1),
        (4, 128, 7500, 4, 30_001, 1), (7, 128, 900, 1, 899, 2),
    ]
    for (heads, dim, entries, pool, first, rows) in cases {
        let q = k.buffer((0..<rows * heads * dim).map { _ in random.float() })
        let keys = k.buffer((0..<entries * dim).map { _ in random.float() })
        let w = k.buffer((0..<rows * heads).map { _ in random.float() })
        let ints = [Int32(heads), Int32(dim), Int32(entries), Int32(pool), Int32(first)]
        let grid = MTLSize(width: (entries + 63) / 64, height: rows, depth: 1)
        let group = MTLSize(width: 64, height: 1, depth: 1)
        let expected = k.filled(rows * entries)
        let got = k.filled(rows * entries)
        try k.previous("previous_index_scores", [q, keys, w, expected], ints: ints, grid: grid, group: group)
        try k.current("index_scores", [q, keys, w, got], ints: ints, grid: grid, group: group)
        guard k.bits(got, rows * entries) == k.bits(expected, rows * entries) else {
            throw EngineError(
                "index_scores differs from the previous kernel: \(heads) heads of \(dim), \(entries) entries of pool \(pool), \(rows) rows")
        }
    }
}

/// index_scores_tiled4 (16 rows x 32 entries a threadgroup, through threadgroup memory) against index_scores on
/// NemoChonk's indexer (4 heads of 128, pool 1): long prompts (to 150K entries) with 1, 7 and 256 rows, entries not
/// multiples of the tiles, the rows' own positions the last visible (later ones -inf), whole tiles not yet visible,
/// pool 2 and Qwen's pool 4. One row is what decode runs through index_scores and a prompt through the tile.
func familyIndexScoresTiledMatchesIndexScores() throws {
    let k = try Previous()
    var random = Random(state: 0xA076_1D64_78BD_642F)
    // (entries, pool, first position, rows)
    let cases: [(Int, Int, Int, Int)] = [
        (150_001, 1, 150_000, 1), (150_001, 1, 149_994, 7), (100_003, 1, 99_747, 256), (20_011, 1, 19_755, 256),
        (37_000, 1, 30_000, 256), (65, 1, 0, 7), (20_000, 2, 39_990, 7),
        (30_001, 1, 30_000, 1), (7500, 4, 30_001, 1), (7500, 4, 29_900, 100),
    ]
    for (entries, pool, first, rows) in cases {
        let q = k.buffer((0..<rows * 4 * 128).map { _ in random.float() })
        let keys = k.buffer((0..<entries * 128).map { _ in random.float() })
        let w = k.buffer((0..<rows * 4).map { _ in random.float() })
        let expected = k.filled(rows * entries)
        let got = k.filled(rows * entries)
        try k.current(
            "index_scores", [q, keys, w, expected], ints: [4, 128, Int32(entries), Int32(pool), Int32(first)],
            grid: MTLSize(width: (entries + 63) / 64, height: rows, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
        try k.current(
            "index_scores_tiled4", [q, keys, w, got], ints: [4, 128, Int32(entries), Int32(pool), Int32(first), Int32(rows)],
            grid: MTLSize(width: (rows + 15) / 16, height: (entries + 31) / 32, depth: 1), group: MTLSize(width: 256, height: 1, depth: 1))
        guard k.bits(got, rows * entries) == k.bits(expected, rows * entries) else {
            throw EngineError("index_scores_tiled4 differs from index_scores: \(entries) entries of pool \(pool), \(rows) rows at \(first)")
        }
    }
}

/// index_scores_tiled8 and index_scores_tiled8_masked (4 rows x 32 entries a threadgroup, keys through threadgroup
/// memory) against index_scores and index_scores_masked on DeepSeek's and GLM's indexers (32 heads of 128) and 8 and 16
/// heads: pools 1, 2 and 4, 1, 7 and 256 rows, entries not multiples of the tile, rows whose later entries are not yet
/// visible and whole tiles no row sees; masked with every block kept, none, some (rows with none among them) and one in
/// eight, and index_scores_masked_packed against index_scores_masked the same way with blocks of 8, 4 and 32.
func familyIndexScoresTiled8MatchesIndexScores() throws {
    let k = try Previous()
    var random = Random(state: 0x2545_F491_4F6C_DD1D)
    // (heads, entries, pool, first position, rows)
    let cases: [(Int, Int, Int, Int, Int)] = [
        (32, 16_389, 1, 16_133, 256), (32, 8_197, 2, 16_390, 7), (32, 8_195, 4, 32_779, 256), (32, 2_000, 1, 1_999, 1),
        (32, 5_003, 4, 3_000, 256), (32, 31, 1, 0, 7), (16, 1_001, 2, 1_900, 7), (8, 777, 1, 700, 256),
    ]
    for (heads, entries, pool, first, rows) in cases {
        let q = k.buffer((0..<rows * heads * 128).map { _ in random.float() })
        let keys = k.buffer((0..<entries * 128).map { _ in random.float() })
        let w = k.buffer((0..<rows * heads).map { _ in random.float() })
        let plain = [Int32(heads), 128, Int32(entries), Int32(pool), Int32(first)]
        let oldGrid = MTLSize(width: (entries + 63) / 64, height: rows, depth: 1)
        let oldGroup = MTLSize(width: 64, height: 1, depth: 1)
        let grid = MTLSize(width: (rows + 3) / 4, height: (entries + 31) / 32, depth: 1)
        let group = MTLSize(width: 128, height: 1, depth: 1)
        let expected = k.filled(rows * entries)
        let got = k.filled(rows * entries)
        try k.current("index_scores", [q, keys, w, expected], ints: plain, grid: oldGrid, group: oldGroup)
        try k.current("index_scores_tiled8", [q, keys, w, got], ints: plain + [Int32(rows)], grid: grid, group: group)
        guard k.bits(got, rows * entries) == k.bits(expected, rows * entries) else {
            throw EngineError(
                "index_scores_tiled8 differs from index_scores: \(heads) heads, \(entries) entries of pool \(pool), \(rows) rows at \(first)"
            )
        }
        for (size, pattern) in [(8, "all"), (8, "none"), (8, "some"), (8, "sparse"), (4, "some"), (32, "sparse")] {
            let blocks = (entries + size - 1) / size
            let stride = blocks + 3
            let keep = k.buffer(
                (0..<rows * stride).map { i in
                    switch pattern {
                    case "all": return 1
                    case "none": return 0
                    case "sparse": return random.next() % 8 == 0 ? 1 : 0
                    default: return i / stride % 3 == 1 || random.next() % 4 != 0 ? 0 : 1
                    }
                })
            let masked = plain + [Int32(size), Int32(stride)]
            let expected = k.filled(rows * entries)
            try k.current("index_scores_masked", [q, keys, w, expected, keep], ints: masked, grid: oldGrid, group: oldGroup)
            let packedGrid = MTLSize(width: (blocks + 127) / 128, height: rows, depth: 1)
            for (name, kernelGrid) in [("index_scores_tiled8_masked", grid), ("index_scores_masked_packed", packedGrid)] {
                if name == "index_scores_tiled8_masked" && size != 8 { continue }
                let got = k.filled(rows * entries)
                try k.current(
                    name, [q, keys, w, got, keep], ints: plain + [Int32(rows), Int32(size), Int32(stride)], grid: kernelGrid, group: group)
                guard k.bits(got, rows * entries) == k.bits(expected, rows * entries) else {
                    throw EngineError(
                        "\(name) differs from index_scores_masked: \(heads) heads, \(entries) entries of pool \(pool), \(rows) rows at \(first), blocks of \(size), \(pattern) kept"
                    )
                }
            }
        }
    }
}

/// The eight-heads-a-thread and the tiled attention against the one-head kernels where heads divide:
/// DeepSeek's (64 heads of 512 over the 128-row window ring and 512 compressed rows, two buffers) and GLM's (64 heads,
/// 2,051 selected rows of one cache, heads apart by rows) layouts, unselected (-1) slots included, one and several rows.
func familyAttentionHeads8MatchesHeads() throws {
    let k = try Previous()
    var random = Random(state: 0xD1B5_4A32_D192_ED03)
    // (heads, dim, selected, split, rows, GLM layout)
    let cases: [(Int, Int, Int, Int, Int, Bool)] = [
        (64, 512, 640, 384, 1, false), (64, 512, 128, 384, 1, false), (64, 512, 640, 384, 3, false),
        (64, 512, 2051, Int(Int32.max), 1, true), (16, 64, 300, Int(Int32.max), 4, true), (16, 256, 2048, Int(Int32.max), 9, false),
        (32, 128, 131, Int(Int32.max), 10, true),
    ]
    for (heads, dim, selected, split, rows, glm) in cases {
        let ringRows = min(split, 384)
        let second = 3000
        let kv = k.buffer((0..<ringRows * dim).map { _ in random.float() })
        let kv2 = k.buffer((0..<second * dim).map { _ in random.float() })
        let sel = k.buffer(
            (0..<rows * selected).map { j in
                let r = Int(random.next() % 1000)
                let row: Int32 =
                    r < 30
                    ? -1
                    : split == Int(Int32.max) ? Int32(r % ringRows) : (j % selected < 128 ? Int32(r % ringRows) : Int32(split + r % second))
                return Float(bitPattern: UInt32(bitPattern: row))
            })
        let q = k.buffer((0..<rows * heads * dim).map { _ in random.float() })
        let p = k.buffer((0..<rows * heads * selected).map { _ in abs(random.float()) / Float(selected) })
        // q and the output: [rows][heads][dim] (DeepSeek) or [heads][rows][dim] (GLM).
        let (rowStride, headStride) = glm ? (dim, rows * dim) : (heads * dim, dim)
        let scoreInts = [Int32(heads), Int32(dim), Int32(selected), Int32(rowStride), Int32(headStride), 0, 0, Int32(clamping: split)]
        let valueInts = [Int32(heads), Int32(dim), Int32(selected), 0, 0, Int32(rowStride), Int32(headStride), Int32(clamping: split)]
        let group = MTLSize(width: 64, height: 1, depth: 1)
        for (name, ints, floats, input, width, count) in [
            ("attend_scores", scoreInts, [Float(0.044)], q, selected, rows * heads * selected),
            ("attend_values", valueInts, [Float(0)], p, dim, rows * heads * dim),
        ] {
            let one = k.filled(count)
            let eight = k.filled(count)
            try k.current(
                name + "_heads", [input, kv, kv2, sel, one], ints: ints, floats: floats,
                grid: MTLSize(width: (width + 63) / 64, height: rows, depth: heads), group: group)
            try k.current(
                name + "_heads8", [input, kv, kv2, sel, eight], ints: ints, floats: floats,
                grid: MTLSize(width: (width + 63) / 64, height: rows, depth: heads / 8), group: group)
            // The kernels of a prompt's rows (attendKernels takes them from nine).
            let choice = FamilyRunner.attendKernels(heads: heads, dim: dim, selected: selected, rows: 9)
            let kernel = name == "attend_scores" ? choice.scores : choice.values
            let tiled = k.filled(count)
            try k.current(
                kernel.name, [input, kv, kv2, sel, tiled], ints: ints, floats: floats,
                grid: MTLSize(width: kernel.groups, height: rows, depth: kernel.depth),
                group: MTLSize(width: kernel.threads, height: 1, depth: 1))
            guard kernel.name.hasPrefix(name == "attend_scores" ? "attend_scores_tiled" : "attend_values_heads8"),
                k.bits(tiled, count) == k.bits(one, count)
            else {
                throw EngineError(
                    "\(kernel.name) differs from \(name)_heads: \(heads) heads of \(dim), \(selected) selected, \(rows) rows, GLM layout \(glm)"
                )
            }
            guard k.bits(eight, count) == k.bits(one, count) else {
                throw EngineError(
                    "\(name)_heads8 differs from \(name)_heads: \(heads) heads of \(dim), \(selected) selected, \(rows) rows, GLM layout \(glm)"
                )
            }
        }
    }
}

/// Grouped-query attention scores with every query head of a key/value head in one thread (twelve) against six a thread.
func familyAttentionHeads12MatchesHeads6() throws {
    let k = try Previous()
    var random = Random(state: 0x9E6C_63D0_876A_68DE)
    for (kvHeads, dim, selected, rows) in [(1, 256, 700, 9), (2, 256, 2051, 3), (2, 64, 40, 20)] {
        let heads = kvHeads * 12
        let cached = 900
        // bf16 values: the upper halves of random floats, two a word.
        let kv = k.buffer(
            (0..<(cached * kvHeads * dim + 1) / 2).map { _ in
                Float(bitPattern: random.float().bitPattern & 0xFFFF_0000 | random.float().bitPattern >> 16)
            })
        let sel = k.buffer(
            (0..<rows * selected).map { _ in
                let r = Int32(random.next() % 1000)
                return Float(bitPattern: UInt32(bitPattern: r < 30 ? -1 : r % Int32(cached)))
            })
        let q = k.buffer((0..<rows * heads * dim).map { _ in random.float() })
        let ints = [Int32(heads), 12, Int32(dim), Int32(selected)]
        let count = rows * heads * selected
        let (six, twelve) = (k.filled(count), k.filled(count))
        for (kernel, output, depth) in [("qw_attend_scores", six, heads / 6), ("qw_attend_scores_heads12", twelve, heads / 12)] {
            try k.current(
                kernel, [q, kv, sel, output], ints: ints, floats: [1 / 16],
                grid: MTLSize(width: (selected + 63) / 64, height: rows, depth: depth), group: MTLSize(width: 64, height: 1, depth: 1))
        }
        let expected = k.bits(six, count)
        guard !expected.contains(0x7FC0_0001), k.bits(twelve, count) == expected else {
            throw EngineError("qw_attend_scores_heads12 differs: \(heads) heads of \(dim), \(selected) selected, \(rows) rows")
        }
    }
}

/// hc_prepare (sixteen threads a row) against the previous one thread a row: decode and prompt row counts (one row,
/// rows that end inside a SIMD group, 300 rows), DeepSeek's 20 Sinkhorn iterations and 0 and 1, large and small mixes.
func familyHCPrepareMatchesPrevious() throws {
    let k = try Previous()
    var random = Random(state: 0xA076_1D64_78BD_642F)
    for (rows, iterations, spread) in [(1, 20, Float(3)), (3, 20, 3), (5, 1, 3), (70, 20, 40), (300, 20, 3), (2, 0, 3)] {
        let mixes = k.buffer((0..<rows * 24).map { _ in random.float() * spread })
        let scale = k.buffer((0..<3).map { _ in random.float() * 0.2 })
        let base = k.buffer((0..<24).map { _ in random.float() * 4 })
        let outputs = [4, 4, 16].map { n in [k.filled(rows * n), k.filled(rows * n)] }  // [pre, post, comb] x [previous, current]
        try k.previous(
            "previous_hc_prepare", [mixes, scale, base, outputs[0][0], outputs[1][0], outputs[2][0]],
            ints: [Int32(rows), Int32(iterations)], floats: [1e-6],
            grid: MTLSize(width: (rows + 63) / 64, height: 1, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
        try k.current(
            "hc_prepare", [mixes, scale, base, outputs[0][1], outputs[1][1], outputs[2][1]], ints: [Int32(rows), Int32(iterations)],
            floats: [1e-6],
            grid: MTLSize(width: (rows * 16 + 63) / 64, height: 1, depth: 1), group: MTLSize(width: 64, height: 1, depth: 1))
        for (part, n) in zip(outputs, [4, 4, 16]) where k.bits(part[1], rows * n) != k.bits(part[0], rows * n) {
            throw EngineError("hc_prepare differs from the previous kernel: \(rows) rows, \(iterations) iterations, mixes of \(spread)")
        }
    }
}

/// The previous family kernels, verbatim from FamilyKernels.source before they were rewritten, renamed `previous_*`.
private let previousFamilyKernels = #"""
    #include <metal_stdlib>
    using namespace metal;

    inline float group_sum(float v, threadgroup float *scratch, uint tid, uint threads) {
        v = simd_sum(v);
        uint lane = tid % 32, warp = tid / 32, warps = (threads + 31) / 32;
        if (lane == 0) scratch[warp] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint w = 0; w < warps; ++w) total += scratch[w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return total;
    }
    inline uint ordered_bits(float f) { uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

    struct HCArgs { int rows; int iterations; float eps; };
    kernel void previous_hc_prepare(device const float *mixes [[buffer(0)]], device const float *scale [[buffer(1)]], device const float *base [[buffer(2)]],
                                    device float *pre [[buffer(3)]], device float *post [[buffer(4)]], device float *comb [[buffer(5)]],
                                    constant HCArgs &a [[buffer(6)]], uint row [[thread_position_in_grid]]) {
        if ((int)row >= a.rows) return;
        device const float *m = mixes + row * 24;
        for (int h = 0; h < 4; ++h) {
            pre[row * 4 + h] = 1.0f / (1.0f + exp(-(m[h] * scale[0] + base[h]))) + a.eps;
            post[row * 4 + h] = 2.0f / (1.0f + exp(-(m[4 + h] * scale[1] + base[4 + h])));
        }
        float c[16];
        for (int i = 0; i < 16; ++i) c[i] = m[8 + i] * scale[2] + base[8 + i];
        for (int src = 0; src < 4; ++src) {
            float mx = -INFINITY;
            for (int d = 0; d < 4; ++d) mx = max(mx, c[d + 4 * src]);
            float s = 0.0f;
            for (int d = 0; d < 4; ++d) { c[d + 4 * src] = exp(c[d + 4 * src] - mx); s += c[d + 4 * src]; }
            for (int d = 0; d < 4; ++d) c[d + 4 * src] = c[d + 4 * src] / s + a.eps;
        }
        for (int it = 0; it < a.iterations; ++it) {
            if (it > 0) {
                for (int src = 0; src < 4; ++src) {
                    float s = 0.0f;
                    for (int d = 0; d < 4; ++d) s += c[d + 4 * src];
                    for (int d = 0; d < 4; ++d) c[d + 4 * src] /= (s + a.eps);
                }
            }
            for (int d = 0; d < 4; ++d) {
                float s = 0.0f;
                for (int src = 0; src < 4; ++src) s += c[d + 4 * src];
                for (int src = 0; src < 4; ++src) c[d + 4 * src] /= (s + a.eps);
            }
        }
        for (int i = 0; i < 16; ++i) comb[row * 16 + i] = c[i];
    }

    struct IndexArgs { int heads; int dim; int pools; int pool; int firstPosition; };
    kernel void previous_index_scores(device const float *q [[buffer(0)]], device const float *pooled [[buffer(1)]], device const float *w [[buffer(2)]],
                                      device float *scores [[buffer(3)]], constant IndexArgs &a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
        if ((int)p.x >= a.pools) return;
        ulong t = p.y; int pos = a.firstPosition + (int)t;
        float s = -INFINITY;
        if ((int(p.x) + 1) * a.pool - 1 <= pos) {
            s = 0.0f;
            device const float4 *k = (device const float4 *)(pooled + (ulong)p.x * a.dim);
            for (int h = 0; h < a.heads; ++h) {
                device const float4 *qq = (device const float4 *)(q + (t * a.heads + h) * a.dim);
                float4 acc = 0.0f;
                for (int i = 0; i < a.dim / 4; ++i) acc += qq[i] * k[i];
                s += w[t * a.heads + h] * max(acc.x + acc.y + acc.z + acc.w, 0.0f);
            }
        }
        scores[t * a.pools + p.x] = s;
    }

    struct SelectArgs { int pools; int pool; int top; int selected; int firstPosition; int tail; int width; int offset; int stride; };
    kernel void previous_index_select(device const float *scores [[buffer(0)]], device int *sel [[buffer(1)]], constant SelectArgs &a [[buffer(2)]],
                                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
        threadgroup float scratch[32];
        device const float *sr = scores + (ulong)t * a.pools;
        device int *out = sel + (ulong)t * a.stride;
        int pos = a.firstPosition + (int)t;
        int visible = min(a.pools, (pos + 1) / a.pool);
        int take = min(visible, a.top);
        uint lo = 0, hi = 0xFFFFFFFFu;
        if (take < visible) {
            while (lo < hi) {
                uint mid = lo + (hi - lo) / 2 + 1;
                float count = 0.0f;
                for (int i = tid; i < visible; i += threads) count += ordered_bits(sr[i]) >= mid ? 1.0f : 0.0f;
                count = group_sum(count, scratch, tid, threads);
                if (count >= float(take)) lo = mid; else hi = mid - 1;
            }
        }
        if (tid != 0) return;
        int above = 0;
        if (take < visible) for (int i = 0; i < visible; ++i) above += ordered_bits(sr[i]) > lo ? 1 : 0;
        int ties = take - above, slot = 0;
        for (int i = 0; i < visible && slot < take; ++i) {
            bool chosen = take == visible;
            if (!chosen) { uint u = ordered_bits(sr[i]); chosen = u > lo || (u == lo && ties-- > 0); }
            if (chosen && sr[i] == -INFINITY) chosen = false;
            if (chosen) { for (int m = 0; m < a.width; ++m) out[slot * a.width + m] = a.offset + i * a.width + m; ++slot; }
        }
        int filled = slot * a.width;
        if (a.tail) for (int r = visible * a.pool; r <= pos && filled < a.selected; ++r) out[filled++] = a.offset + r;
        for (int i = filled; i < a.selected; ++i) out[i] = -1;
    }
    struct CandidateArgs { int entries; int blockSize; int blocks; int top; int firstPosition; int ratio; int keepStride; };
    kernel void previous_candidate_blocks(device const float *scores [[buffer(0)]], device float *keep [[buffer(1)]], constant CandidateArgs &a [[buffer(2)]],
                                 uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
        threadgroup float scratch[32];
        device const float *sr = scores + (ulong)t * a.entries;
        device float *kr = keep + (ulong)t * a.keepStride, *best = kr;
        int pos = a.firstPosition + (int)t, visible = min(a.entries, (pos + 1) / a.ratio);
        int last = visible > 0 ? (visible - 1) / a.blockSize : -1;
        for (int b = tid; b < a.blocks; b += threads) {
            float m = -INFINITY;
            for (int j = b * a.blockSize; j < min(visible, (b + 1) * a.blockSize); ++j) m = max(m, sr[j]);
            best[b] = b == last ? 1e30f : m;
        }
        threadgroup_barrier(mem_flags::mem_device);
        int reachable = last + 1, take = min(reachable, a.top);
        uint lo = 0, hi = 0xFFFFFFFFu;
        if (take < reachable) {
            while (lo < hi) {
                uint mid = lo + (hi - lo) / 2 + 1;
                float count = 0.0f;
                for (int b = tid; b < reachable; b += threads) count += ordered_bits(best[b]) >= mid ? 1.0f : 0.0f;
                count = group_sum(count, scratch, tid, threads);
                if (count >= float(take)) lo = mid; else hi = mid - 1;
            }
        }
        if (tid != 0) return;
        int above = 0;
        if (take < reachable) for (int b = 0; b < reachable; ++b) above += ordered_bits(best[b]) > lo ? 1 : 0;
        int ties = take - above, kept = 0;
        for (int b = 0; b < a.blocks; ++b) {
            bool chosen = b < reachable && best[b] > -INFINITY && kept < take;
            if (chosen && take < reachable) { uint u = ordered_bits(best[b]); chosen = u > lo || (u == lo && ties-- > 0); }
            kr[b] = chosen ? 1.0f : 0.0f; kept += chosen ? 1 : 0;
        }
    }
    """#
