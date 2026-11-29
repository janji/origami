import CExactIO
import Darwin
import Foundation
import Metal
import OrigamiEngine

/// Bytes this process has read from storage devices (not from the file cache).
private func deviceBytesRead() -> UInt64 {
    var info = rusage_info_v4()
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
    }
    return result == 0 ? info.ri_diskio_bytesread : 0
}

/// A file of `bytes` written uncached (none of it in the file cache), byte `i` = `pattern(i)`.
private func uncachedFixture(bytes: Int, pattern: (Int) -> UInt8) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let fd = open(url.path, O_RDWR | O_CREAT | O_TRUNC, 0o600)
    guard fd >= 0 else { throw EngineError("cannot create \(url.path)") }
    defer { close(fd) }
    _ = fcntl(fd, F_NOCACHE, 1)
    let chunk = UnsafeMutableRawBufferPointer.allocate(byteCount: 1 << 20, alignment: 16384)
    defer { chunk.deallocate() }
    var written = 0
    while written < bytes {
        let count = min(chunk.count, bytes - written)
        for i in 0..<count { chunk[i] = pattern(written + i) }
        guard pwrite(fd, chunk.baseAddress, count, off_t(written)) == count else { throw EngineError("cannot write \(url.path)") }
        written += count
    }
    guard fsync(fd) == 0 else { throw EngineError("cannot sync \(url.path)") }
    return url
}

/// `qwen_slots_take_direct_reads` (C7): Qwen's cache slots are their records rounded up to 4 KiB, so every slot of each
/// size class (C5's three IQ3_XXS sizes, none a multiple of 4 KiB) starts 4 KiB-aligned, and an uncached read from a
/// hot copy's 16 KiB-aligned offset is issued whole and lands in the slot itself: one read, the record's 4 KiB blocks
/// from the device (its last partial block still in a 16 KiB page, as before), the file's bytes. Records at `index * recordBytes` (before) are read in 1 MiB pieces
/// through the file cache. The size-class split and slabs count slot bytes, so the cache stays within its limit.
func qwenSlotsTakeDirectReads() throws {
    func require(_ value: Bool, _ message: String) throws { if !value { throw EngineError("Direct slots: " + message) } }
    guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("Metal unavailable") }
    let align = Int(ORIGAMI_UNALIGNED_PIECE_ALIGN)
    let records = [1_561_616, 1_971_216, 2_329_616]
    let sizes = ExpertCache.SizeClasses(recordBytes: records, layerClasses: (0..<48).map { $0 % 3 })
    try require(sizes.slotBytes == records.map { ($0 + align - 1) / align * align }, "slots \(sizes.slotBytes)")
    try require(records.allSatisfy { $0 % align != 0 }, "a fixture record is already aligned")
    let limit = UInt64(64 * sizes.slotBytes.max()!)
    let ledger = try MemoryLedger(ceiling: 2 * limit, transientMargin: 1_000_000)
    // The hot copy's layout: each record at a 16 KiB-aligned offset.
    let stride = (records.max()! + 16383) / 16384 * 16384
    let url = try uncachedFixture(bytes: 4 * stride) { UInt8(truncatingIfNeeded: $0 &* 131 &+ $0 >> 9) }
    defer { try? FileManager.default.removeItem(at: url) }
    let file = try ExactFile(url: url)
    var pieces: [Int] = []
    let recorder: origami_read_fn = { _, _, count, _, context in
        context!.assumingMemoryBound(to: [Int].self).pointee.append(count)
        return count
    }
    try autoreleasepool {
        let cache = try ExpertCache(device: device, ledger: ledger, byteLimit: limit, sizes: sizes)
        try require(cache.sizes == sizes, "the classes were not used")
        for c in 0..<3 {
            let layers = (0..<48).filter { sizes.layerClasses[$0] == c }
            var offsets: [ObjectIdentifier: [Int]] = [:]
            for i in 0..<cache.slotLimit(sizeClass: c) {
                let key = try ExpertKey(layer: layers[i % layers.count], expert: i / layers.count)
                let a = try cache.acquire(key)
                let slot = try cache.beginRead(a.ticket)
                let address = Int(bitPattern: slot.bytes.baseAddress!)
                try require(address % align == 0 && slot.length == records[c], "class \(c) slot \(i) at \(address % align)")
                offsets[ObjectIdentifier(slot.buffer), default: []].append(slot.offset)
                if i == 0 {
                    // The device read: one whole read into the slot, the record's blocks only, the file's bytes.
                    pieces = []
                    _ = withUnsafeMutablePointer(to: &pieces) {
                        origami_pread_exact_with(-1, slot.bytes.baseAddress, slot.length, Int64(c * stride), recorder, $0)
                    }
                    try require(pieces == [records[c]], "class \(c) read in pieces \(pieces)")
                    let before = deviceBytesRead()
                    try file.read(offset: Int64(c * stride), into: slot.bytes)
                    let read = deviceBytesRead() - before
                    try require(
                        read <= UInt64((records[c] + 16383) / 16384 * 16384) && read >= UInt64(records[c]),
                        "class \(c) read \(read) bytes from the device for \(records[c])")
                    try require(
                        (0..<slot.length).allSatisfy {
                            slot.bytes[$0] == UInt8(truncatingIfNeeded: (c * stride + $0) &* 131 &+ (c * stride + $0) >> 9)
                        },
                        "class \(c) bytes differ")
                    // Before: the same record into `index * recordBytes` (slot 1) went through the file cache in pieces.
                    pieces = []
                    _ = withUnsafeMutablePointer(to: &pieces) {
                        origami_pread_exact_with(-1, slot.bytes.baseAddress! + records[c], records[c], Int64(c * stride), recorder, $0)
                    }
                    try require(pieces.count > 1, "the unaligned layout read whole")
                }
                try require(cache.completeRead(a.ticket, verified: true), "class \(c) read did not complete")
            }
            // Slots of a slab are `slotBytes` apart: none overlaps the next record.
            for list in offsets.values {
                let sorted = list.sorted()
                try require(zip(sorted, sorted.dropFirst()).allSatisfy { $1 - $0 == sizes.slotBytes[c] }, "class \(c) slot stride")
            }
        }
        let snapshot = cache.snapshot()
        try require(snapshot.allocatedBytes <= limit, "allocated \(snapshot.allocatedBytes) past \(limit)")
        try require(
            zip(snapshot.sizeClasses ?? [], sizes.slotBytes).allSatisfy { $0.recordBytes == $1 && $0.byteLimit % UInt64(8 * $1) == 0 },
            "limits not in whole slabs of slots")
    }
    try require(ledger.reservedBytes == 0, "slab charges were not retired: \(ledger.reservedBytes)")
}

/// `ple_pieces_read_as_aligned_blocks` (C7): a PLE row's three pieces (80 bytes of codes, 10 of scales, 10 of biases,
/// at row offsets inside their tensors) are read as the 4 KiB-aligned blocks around them, uncached and direct
/// (`PackStore.readPiece`): the same bytes as the plain read, about 4 KiB from the device per piece where the plain
/// unaligned uncached read took a whole 16 KiB page through the file cache, and nothing left in the file cache.
func plePiecesReadAsAlignedBlocks() throws {
    func require(_ value: Bool, _ message: String) throws { if !value { throw EngineError("PLE pieces: " + message) } }
    let rows = 400_000
    let picks = 200
    // A safetensors-like file: an unaligned header, then the three tensors of one PLE shard back to back.
    let header = 3_000
    let parts = [(80, header), (10, header + 80 * rows), (10, header + 90 * rows)]
    let bytes = header + 100 * rows
    func pattern(_ i: Int) -> UInt8 { UInt8(truncatingIfNeeded: i &* 2_654_435_761 >> 13) }
    let plain = try uncachedFixture(bytes: bytes, pattern: pattern)
    let pieced = try uncachedFixture(bytes: bytes, pattern: pattern)
    defer {
        try? FileManager.default.removeItem(at: plain)
        try? FileManager.default.removeItem(at: pieced)
    }
    var random = SystemRandomNumberGenerator()
    // Rows far apart, so no two pieces share a 16 KiB page.
    let chosen = (0..<picks).map { $0 * (rows / picks) + Int.random(in: 0..<(rows / picks - 200), using: &random) }
    func readAll(_ url: URL, _ read: (ExactFile, Int64, UnsafeMutableRawBufferPointer) throws -> Void) throws -> (
        rows: [[UInt8]], device: UInt64, asked: UInt64
    ) {
        let file = try ExactFile(url: url)
        var out: [[UInt8]] = []
        let before = deviceBytesRead()
        for row in chosen {
            var record = [UInt8](repeating: 0, count: 100)
            var cursor = 0
            for (length, base) in parts {
                try record.withUnsafeMutableBytes {
                    try read(file, Int64(base + row * length), UnsafeMutableRawBufferPointer(rebasing: $0[cursor..<cursor + length]))
                }
                cursor += length
            }
            out.append(record)
        }
        return (out, deviceBytesRead() - before, file.readBytes)
    }
    let old = try readAll(plain) { try $0.read(offset: $1, into: $2) }
    let new = try readAll(pieced) { try PackStore.readPiece($0, offset: $1, into: $2) }
    let expected = chosen.map { row in parts.flatMap { length, base in (0..<length).map { pattern(base + row * length + $0) } } }
    try require(old.rows == expected && new.rows == expected, "bytes differ")
    // What the drive was asked for: the aligned blocks around each piece, one or two 4 KiB blocks.
    let blocks = chosen.reduce(UInt64(0)) { sum, row in
        parts.reduce(sum) { sum, part in
            let start = (part.1 + row * part.0) / 4096 * 4096
            return sum + UInt64(((part.1 + row * part.0 + part.0 + 4095) / 4096 * 4096) - start)
        }
    }
    try require(new.asked == blocks && old.asked == UInt64(picks * 100), "asked \(new.asked) of \(blocks), plain \(old.asked)")
    let pieces = UInt64(3 * picks)
    try require(
        // Whole-device counters: other programs' reads land in them too, so only the ratio is required.
        old.device >= 12_288 * pieces && 3 * new.device <= old.device,
        "device bytes per piece: plain \(old.device / pieces), aligned \(new.device / pieces)")
    FileHandle.standardError.write(
        Data(
            "ple_pieces_read_as_aligned_blocks: device bytes per piece plain \(old.device / pieces), aligned \(new.device / pieces)\n".utf8)
    )
}
