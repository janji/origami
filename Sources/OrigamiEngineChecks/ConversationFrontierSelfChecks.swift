import CryptoKit
import Darwin
import Dispatch
import Foundation
import OrigamiEngine

extension FrontierRecurrentFile {
    /// Only this check mutates the sealed fixture.
    fileprivate func corruptFixture() throws {
        var byte: UInt8 = 0xff
        guard pwrite(fd, &byte, 1, 0) == 1 else { throw EngineError("Frontier corruption fixture write failed") }
    }
}

/// Model-free checks of the frontier store: window bounds, writer stalls, ownership, faults and corruption.
public enum ConversationFrontierSelfChecks {
    /// A wide staging window absorbs a stalled writer without blocking any retain, keeps every image
    /// byte-identical, charges exactly its slots and reports its path counters. The default window keeps
    /// its four-slot bound; widths outside 4...96 and a widened synchronous store refuse.
    public static func stagingWindowAbsorbsWriterStall() throws {
        func require(_ value: Bool, _ message: String) throws { if !value { throw EngineError(message) } }
        func digest(_ bytes: UnsafeRawBufferPointer) -> String {
            var hash = SHA256()
            hash.update(bufferPointer: bytes)
            return hash.finalize().map { String(format: "%02x", $0) }.joined()
        }
        let parent = CheckFixtures.scratch
        let ledger = try MemoryLedger(ceiling: 1_000_000_000, transientMargin: 16_000_000)
        for (slots, asynchronous) in [(3, true), (97, true), (8, false), (0, true)] {
            var refused = false
            do {
                _ = try ConversationFrontierStore(
                    parent: parent, maximumBytes: 1_100_000_000, ledger: ledger,
                    asyncWrites: asynchronous, stagingSlots: slots)
            } catch let error as EngineError { refused = error.code == "invalid_configuration" }
            try require(refused, "Out-of-range frontier staging window \(slots) async=\(asynchronous) was admitted")
        }
        try require(ledger.snapshot().reserved == 0, "Refused staging windows retained ownership")
        let layers = (0..<ModelLayout.shape.layers).filter { $0 % 4 != 3 }
        var inputs: [(Int, GDNState)] = []
        for layer in layers {
            let salt = layer * 32771 + 7
            let tailSalt = layer * 19 + 7
            let recurrent: [Float] = (0..<ModelLayout.shape.gdnStateValues).map {
                Float(bitPattern: 0x3e80_0000 | UInt32(($0 * 65537 + salt) & 0x007f_ffff))
            }
            let tail: [UInt16] = (0..<3 * ModelLayout.shape.gdnConv).map { UInt16(($0 + tailSalt) % 65536) }
            inputs.append((layer, try GDNState(offset: 256, recurrent: recurrent, convolutionTail: tail)))
        }
        var expected: [String: String] = [:]
        for (layer, state) in inputs {
            expected["\(layer).recurrent"] = state.withRecurrentBytes(digest)
            expected["\(layer).tail"] = state.convolutionTail.withUnsafeBytes(digest)
        }
        for slots in [ConversationFrontierStore.defaultStagingSlots, 32] {
            try autoreleasepool {
                let store = try ConversationFrontierStore(
                    parent: parent, maximumBytes: 1_100_000_000, ledger: ledger,
                    asyncWrites: true, stagingSlots: slots)
                try require(
                    store.stagingSlots == slots
                        && ledger.snapshot().categories["conversation_frontier_write_staging"]
                            == ConversationFrontierStore.stagingReservationBytes(slots: slots)
                        && ConversationFrontierStore.stagingReservationBytes(slots: slots)
                            == UInt64(slots) * ConversationFrontierStore.stagingReservationBytes
                            / UInt64(ConversationFrontierStore.defaultStagingSlots),
                    "Frontier staging window charge differs from its slots")
                let file = try store.make(offset: 256)
                // Stall the writer: the first `slots` retains must still return (no window wait).
                let stalled = min(slots, inputs.count)
                store.writer.suspend()
                var stallFailure: Error?
                do { for (layer, state) in inputs.prefix(stalled) { try file.retain(layer: layer, state: state) } } catch {
                    stallFailure = error
                }
                let duringStall = store.writeWindowSnapshot()
                store.writer.resume()
                if let stallFailure { throw stallFailure }
                try require(
                    duringStall?.windowWaits == 0 && duringStall?.stagedSlots == stalled
                        && duringStall?.maximumSlotsInUse == stalled, "A stalled writer blocked retains inside the staging window")
                for (layer, state) in inputs.dropFirst(stalled) { try file.retain(layer: layer, state: state) }
                try file.seal()
                try file.withTensors { layer, name, bytes in
                    try require(digest(bytes) == expected["\(layer).\(name)"], "Staging window width changed tensor bits")
                }
                guard let window = store.snapshot().writeWindow else {
                    throw EngineError("Async frontier store omitted its window counters")
                }
                try require(
                    window.stagingSlots == slots && window.stagedSlots == inputs.count
                        && window.maximumSlotsInUse <= slots && window.maximumSlotsInUse >= stalled
                        && window.writerSeconds > 0 && window.maximumSlotWriteSeconds > 0
                        && window.maximumSlotWriteSeconds <= window.writerSeconds
                        && window.sealWaitSeconds >= 0 && window.fsyncSeconds >= 0 && window.windowWaitSeconds >= 0
                        && (window.windowWaits == 0) == (window.windowWaitSeconds == 0),
                    "Frontier write window counters are inconsistent")
            }
            try require(ledger.snapshot().reserved == 0, "Frontier staging window leaked ownership")
        }
        // The synchronous path reports no window.
        try autoreleasepool {
            let store = try ConversationFrontierStore(parent: parent, maximumBytes: 1_100_000_000, ledger: ledger)
            try require(
                store.snapshot().writeWindow == nil && store.writeWindowSnapshot() == nil
                    && ledger.snapshot().categories["conversation_frontier_write_staging"] == nil,
                "Synchronous frontier store reported a write window")
        }
        try require(ledger.snapshot().reserved == 0, "Synchronous frontier store leaked ownership")
    }
    public static func ownershipAndFaults() throws {
        func require(_ value: Bool, _ message: String) throws { if !value { throw EngineError(message) } }
        func rejects(_ body: () throws -> Void) throws {
            do { try body() } catch is EngineError { return }
            throw EngineError("Expected file-backed frontier refusal")
        }
        func digest(_ bytes: UnsafeRawBufferPointer) -> String {
            var hash = SHA256()
            hash.update(bufferPointer: bytes)
            return hash.finalize().map { String(format: "%02x", $0) }.joined()
        }
        let ledger = try MemoryLedger(ceiling: 1_000_000_000, transientMargin: 16_000_000)
        let fixture = try ledger.reserve(bytes: 64_000_000, category: "frontier_fixture_inputs")
        var escaped: FrontierRecurrentFile?
        try autoreleasepool {
            let parent = CheckFixtures.scratch
            let store = try ConversationFrontierStore(parent: parent, maximumBytes: 1_100_000_000, ledger: ledger, asyncWrites: true)
            var held = try (0..<9).map { _ in try store.make(offset: 256) }
            try rejects { _ = try store.make(offset: 256) }
            try rejects { try held[0].seal() }
            try rejects { _ = try held[0].restore() }
            held.removeAll()
            try require(store.snapshot().liveBytes == 0, "Unpublished frontier files leaked their disk charge")
            let file = try store.make(offset: 256)
            var expected: [String: String] = [:]
            for layer in (0..<ModelLayout.shape.layers).filter({ $0 % 4 != 3 }) {
                let state = try GDNState(
                    offset: 256,
                    recurrent: (0..<ModelLayout.shape.gdnStateValues).map {
                        Float(bitPattern: 0x3e80_0000 | UInt32(($0 * 65537 + layer * 32771) & 0x007f_ffff))
                    },
                    convolutionTail: (0..<3 * ModelLayout.shape.gdnConv).map { UInt16(($0 + layer * 19) % 65536) })
                expected["\(layer).recurrent"] = state.withRecurrentBytes(digest)
                expected["\(layer).tail"] = state.convolutionTail.withUnsafeBytes(digest)
                try file.retain(layer: layer, state: state)
                try rejects { try file.retain(layer: layer, state: state) }
            }
            try file.seal()
            try file.withTensors { layer, name, bytes in
                try require(digest(bytes) == expected["\(layer).\(name)"], "Frontier file changed original tensor bits")
            }
            let current = ledger.snapshot().reserved
            let blocker = try ledger.reserve(bytes: 984_000_000 - current - 1_048_576, category: "frontier_fixture_denial")
            try rejects { _ = try file.restore() }
            try ledger.release(blocker)
            try require(ledger.snapshot().reserved == current, "Failed frontier read leaked transient ownership")
            try autoreleasepool {
                let restored = try file.restore()
                for (layer, state) in restored.states {
                    try require(
                        state.withRecurrentBytes(digest) == expected["\(layer).recurrent"]
                            && state.convolutionTail.withUnsafeBytes(digest) == expected["\(layer).tail"], "Restored recurrent bits differ")
                }
            }
            try require(ledger.snapshot().reserved == current, "Restoration lease survived its reader")
            try autoreleasepool {
                let files = try [512, 768].map { try store.make(offset: $0) }
                var expectedPair: [Int: [String: String]] = [:]
                for layer in (0..<ModelLayout.shape.layers).filter({ $0 % 4 != 3 }) {
                    for (index, other) in files.enumerated() {
                        let state = try GDNState(
                            offset: other.offset,
                            recurrent: (0..<ModelLayout.shape.gdnStateValues).map {
                                Float(bitPattern: 0x3f00_0000 | UInt32(($0 * 40503 + layer * 977 + index * 7919) & 0x007f_ffff))
                            },
                            convolutionTail: (0..<3 * ModelLayout.shape.gdnConv).map { UInt16(($0 * 3 + layer * 29 + index) % 65536) })
                        expectedPair[index, default: [:]]["\(layer).recurrent"] = state.withRecurrentBytes(digest)
                        expectedPair[index, default: [:]]["\(layer).tail"] = state.convolutionTail.withUnsafeBytes(digest)
                        try other.retain(layer: layer, state: state)
                    }
                }
                for (index, other) in files.enumerated() {
                    try other.seal()
                    try other.withTensors { layer, name, bytes in
                        try require(
                            digest(bytes) == expectedPair[index]!["\(layer).\(name)"], "Interleaved frontier writer changed tensor bits")
                    }
                }
            }
            try require(ledger.snapshot().reserved == current, "Interleaved frontier files leaked ownership")
            try file.corruptFixture()
            try rejects { _ = try file.restore() }
            escaped = file
        }
        try require(
            ledger.snapshot().reserved == 64_000_000 + 131072 + ConversationFrontierStore.stagingReservationBytes + 262144,
            "Escaped file reader lost its store/allocation charge")
        try autoreleasepool {
            try rejects { try escaped!.validate(expectedOffset: 256) }
            escaped = nil
        }
        try require(ledger.snapshot().reserved == 64_000_000, "Final file reader did not release store metadata")
        try ledger.release(fixture)
        try require(ledger.snapshot().reserved == 0, "Frontier fixture retained memory ownership")
    }
}
