import Foundation
import Metal
import OrigamiEngine

/// NemoChonk's decode attention takes `attend_values_blocks` at the real Nano's shape (16 heads of 256 over 2,048 selected
/// rows of one key/value head, as its GGUF's header has them; a fallback there costs 10 ms a token), and the kernel gives
/// the bits of the one-head-a-thread kernel on random data: that shape with one and three token rows and with empty slots
/// (-1), selections that end inside a block of 128, heads of 40 and 128 channels, and two buffers of rows (`split`).
func nemochonkAttendValuesBlocksMatch() throws {
    for rows in [1, 8] {
        let taken = NemoChonkModel.attendKernels(heads: 16, dim: 256, selected: 2048, rows: rows).values
        guard taken == ("attend_values_blocks", 8, 256, 2) else {
            throw EngineError("the real Nano's attention takes \(taken) for \(rows) rows, not attend_values_blocks")
        }
    }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw FixtureUnavailable(description: "no Metal device")
    }
    let kernels = try FamilyKernels(device: device)
    var state: UInt64 = 0x9E37_79B9_7F4A_7C15
    func random() -> UInt64 {
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return state
    }
    func buffer<T: BitwiseCopyable>(_ values: [T]) -> MTLBuffer {
        device.makeBuffer(bytes: values, length: max(16, values.count * MemoryLayout<T>.stride), options: .storageModeShared)!
    }
    func floats(_ count: Int) -> MTLBuffer { buffer((0..<count).map { _ in Float(random() >> 40) / Float(1 << 23) - 1 }) }
    let cached = 3000
    // (heads, dim, selected, token rows, share of empty slots in 100, rows of the first buffer)
    let cases: [(heads: Int, dim: Int, selected: Int, rows: Int, empty: UInt64, split: Int)] = [
        (16, 256, 2048, 1, 0, .max), (16, 256, 2048, 1, 60, .max), (16, 256, 2048, 3, 5, .max), (32, 128, 2048, 1, 0, .max),
        (8, 40, 300, 2, 5, .max), (16, 256, 8, 1, 30, .max), (64, 512, 640, 1, 5, 384),
    ]
    for (heads, dim, selected, rows, empty, split) in cases {
        let values = floats(cached * dim)
        let more = split == .max ? values : floats(cached * dim)
        let reach = UInt64(split == .max ? cached : split + cached)
        let sel = buffer((0..<rows * selected).map { _ in random() % 100 < empty ? Int32(-1) : Int32(random() % reach) })
        let probabilities = floats(rows * heads * selected)
        let count = rows * heads * dim
        let outputs = (0..<2).map { _ in buffer([UInt32](repeating: 0x7FC0_0001, count: count)) }
        let blocks = NemoChonkModel.attendKernels(heads: heads, dim: dim, selected: selected, rows: rows).values
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        for (kernel, output, grid, threads) in [
            ("attend_values_heads", outputs[0], MTLSize(width: (dim + 63) / 64, height: rows, depth: heads), 64),
            (blocks.name, outputs[1], MTLSize(width: blocks.groups, height: rows, depth: heads / 8), blocks.threads),
        ] {
            try kernels.dispatch(
                encoder, kernel, [probabilities, values, more, sel, output].map { FamilyKernels.Ref($0) },
                ints: [Int32(heads), Int32(dim), Int32(selected), 0, 0, Int32(heads * dim), Int32(dim), Int32(clamping: split)],
                floats: [0], grid: grid, group: MTLSize(width: threads, height: 1, depth: 1))
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        let what = "\(heads) heads of \(dim), \(selected) slots, \(rows) rows, \(empty)% empty"
        if let error = command.error { throw EngineError("attend_values_blocks: \(what): \(error)") }
        let written = UnsafeBufferPointer(start: outputs[1].contents().bindMemory(to: Float.self, capacity: count), count: count)
        guard blocks.name == "attend_values_blocks", written.allSatisfy(\.isFinite), written.contains(where: { $0 != 0 }) else {
            throw EngineError("\(blocks.name) wrote values that are not finite, or all 0: \(what)")
        }
        guard memcmp(outputs[0].contents(), outputs[1].contents(), count * 4) == 0 else {
            throw EngineError("attend_values_blocks differs from attend_values_heads: \(what)")
        }
        FileHandle.standardError.write(Data("attend_values_blocks: \(what): \(count) values, the same bits\n".utf8))
    }
}
