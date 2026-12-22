import Foundation
import Metal
import OrigamiEngine

/// A consumer error must wait for both ordinary reads and an already requested prediction, suppress later callbacks,
/// and leave complete cache records reusable. A failed read must instead remove every fresh record before returning.
/// Uses tiny fixture records and shared buffers only; no model or GPU commands are needed.
func familyArrivalErrorsJoinAndRecover() throws {
    func require(_ condition: Bool, _ message: String) throws {
        guard condition else { throw EngineError("Family arrival cleanup: " + message) }
    }
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-family-arrival-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let savedSpins = FamilyExperts.spins
    defer { FamilyExperts.spins = savedSpins }
    enum ConsumerError: Error { case stopped }
    let perExpert = GGUFQuantize.bytes(8, count: 256 * 256)
    func verify(_ slots: [FamilyExperts.Slot], experts: [Int]) throws {
        try require(slots.count == experts.count, "missing complete records")
        for (slot, expert) in zip(slots, experts) {
            for part in 0..<3 {
                let bytes = UnsafeRawBufferPointer(start: slot.buffer.contents() + slot.offsets[part], count: perExpert)
                try require(
                    bytes.allSatisfy { $0 == UInt8(50 + expert * 10 + part) },
                    "expert \(expert) part \(part) was published before all of its bytes arrived")
            }
        }
    }
    for spins in [false, true] {
        FamilyExperts.spins = spins
        let folder = root.appendingPathComponent(spins ? "spin" : "blocking")
        let path = try expertFixtureGGUF(in: folder)
        let weights = try FamilyWeights(gguf: GGUFSource(path), device: device)
        let pool = try FamilyExperts(weights: weights, budget: UInt64(4 * (212_992 + 114_688)))
        var suspended: IOPrefetchHold?
        defer {
            suspended?.release()
            pool.waitForReads()
        }
        _ = try pool.fetch(layer: 1, experts: [0], decode: true)
        // Hold every start: the fetch promotes the prediction it asks for, and that must stay queued until the callback.
        suspended = pool.reads.holdStarts()
        pool.prefetch(layer: 1, experts: [1])
        try require(pool.resident(layer: 1) == [0], "an unstarted prediction was already resident")
        var callbacks = 0
        var stopped = false
        do {
            _ = try pool.fetch(
                layer: 1, experts: [0, 1, 2], decode: true
            ) { indices, slots in
                callbacks += 1
                try require(indices == [0], "the resident callback included an incomplete record")
                try verify(slots, experts: [0])
                // The prediction is deterministically still pending when the callback begins, so a thrown consumer
                // cannot bypass the later awaited-prediction join merely because all fixture reads were fast.
                suspended?.release()
                throw ConsumerError.stopped
            }
        } catch ConsumerError.stopped { stopped = true }
        try require(
            stopped && callbacks == 1 && pool.resident(layer: 1) == [0, 1, 2],
            "consumer failure escaped before every requested producer joined")
        let readBefore = pool.counters.readBytes
        let missBefore = pool.counters.misses
        try verify(pool.fetch(layer: 1, experts: [0, 1, 2], decode: true), experts: [0, 1, 2])
        try require(
            pool.counters.readBytes == readBefore && pool.counters.misses == missBefore,
            "a consumer failure discarded successfully joined records")

        // Corrupt only this disposable fixture after its file descriptor and first resident record are installed.
        // The real pread path fails; no fresh record may be handed to the caller or retained as a cache hit.
        let failed = try FamilyExperts(weights: weights, budget: UInt64(4 * (212_992 + 114_688)))
        defer { failed.waitForReads() }
        _ = try failed.fetch(layer: 1, experts: [0], decode: true)
        let original = try Data(contentsOf: path)
        let writer = try FileHandle(forWritingTo: path)
        defer { try? writer.close() }
        try writer.truncate(atOffset: 0)
        callbacks = 0
        var readFailed = false
        do {
            _ = try failed.fetch(
                layer: 1, experts: [0, 1, 2], decode: true
            ) { indices, slots in
                callbacks += 1
                try require(indices == [0], "a failed record reached an arrival callback")
                try verify(slots, experts: [0])
            }
        } catch let error as EngineError { readFailed = String(describing: error).contains("pread failed") }
        try require(
            readFailed && callbacks == 1 && failed.resident(layer: 1) == [0],
            "read failure retained a partial record or lost the resident one")
        try writer.seek(toOffset: 0)
        try writer.write(contentsOf: original)
        try writer.synchronize()
        let beforeRetry = failed.counters.misses
        try verify(failed.fetch(layer: 1, experts: [0, 1, 2], decode: true), experts: [0, 1, 2])
        try require(failed.counters.misses == beforeRetry + 2, "retry trusted a failed record instead of reading it again")
    }
}
