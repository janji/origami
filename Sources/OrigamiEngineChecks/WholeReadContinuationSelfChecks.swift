import Foundation
import Metal
import OrigamiEngine

/// A Qwen prompt continued from a saved or live state equals the same prompt read whole only where the two compute the
/// same tiles. A prompt read that ends inside a tile ends in a short tail tile, and a tail's dense projections take another
/// schedule than the full tile a whole read computes there (`denseTailDiffers`); tiles counted from such a point never meet
/// a whole read's again. A full tile's rows are the same wherever it starts. So an exact request continues only from a
/// multiple of 256 or the prompt's end (`PersistentConversation.continuesWholeRead`), re-reading at most 255 tokens,
/// and its tiles are then the whole read's (`schedule`); `frontierSelection` checks the choice on a conversation fixture.
package enum WholeReadContinuationSelfChecks {
    private static func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw EngineError(message) }
    }

    package static func run() throws {
        try denseTailDiffers()
        try schedule()
        try frontierSelection()
    }

    /// The release projection kernels on one affine-4 matrix (2560 → 512): rows of a 256-row tile and the same rows in a
    /// 46-row tail tile differ (another QMM split); a 256-row tile started 46 rows later gives the shared rows the same bits.
    private static func denseTailDiffers() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("No Metal device") }
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 100_000_000)
        let kernels = try ReferenceKernels(
            pinnedUnary: true, ledger: ledger, quantizedTiled: true, quantizedTiledBM32: true, quantizedBM32MinRows: 256,
            quantizedTiledPrefetch: true, quantizedMMABF16: ModelContract.supportsBFloatMatrices(device))
        let (width, outputs, group) = (2560, 512, ModelLayout.group)
        let words = (0..<(outputs * width / 8)).map { UInt32(truncatingIfNeeded: UInt64($0 + 1) &* 0x9e37_79b9_7f4a_7c15 >> 17) }
        let scales = (0..<(outputs * width / group)).map { BF16.encode(Float($0 % 7 + 1) / 1024) }
        let biases = (0..<(outputs * width / group)).map { BF16.encode(Float($0 % 9 - 4) / 256) }
        let x = (0..<(302 * width)).map { BF16.decode(BF16.encode(Float(($0 * 103) % 991 - 495) / 193)) }
        func tile(_ rows: Range<Int>) throws -> [Float] {
            try kernels.qlinearPinnedBF16(
                x: Array(x[(rows.lowerBound * width)..<(rows.upperBound * width)]), width: width, words: words, scales: scales,
                biases: biases, simdMatrix: true
            ).output
        }
        let full = try tile(0..<256)
        let tail = try tile(0..<46)
        let shifted = try tile(46..<302)
        try require(
            (0..<(46 * outputs)).contains { tail[$0].bitPattern != full[$0].bitPattern },
            "A 46-row tail tile gave its rows a full tile's bits: the continuation rule may be relaxed")
        try require(
            (0..<(210 * outputs)).allSatisfy { shifted[$0].bitPattern == full[46 * outputs + $0].bitPattern },
            "A full tile's rows depend on where the tile starts")
    }

    /// From the last multiple of 256 below an unaligned end, the continuation's tiles are the whole read's tiles; from the
    /// unaligned end they are not.
    private static func schedule() throws {
        func tiles(_ prompt: Int, from start: Int) throws -> [Range<Int>] {
            try PrefillReadSchedule(
                promptTokens: prompt, computeTile: 256, readScope: 8192, startOffset: start, mergeTerminalTile: true
            ).checkpointSegments(arithmeticEpoch: "fixture").map { $0.start..<($0.start + $0.count) }
        }
        for (end, prompt) in [(24_622, 27_730), (600, 1000), (300, 700), (255, 400), (513, 514)] {
            let whole = try tiles(prompt, from: 0)
            let aligned = end / 256 * 256
            try require(
                try tiles(prompt, from: aligned) == whole.filter { $0.lowerBound >= aligned },
                "Continuing from \(aligned) computes other tiles than the whole read of \(prompt)")
            try require(try tiles(prompt, from: end) != whole.filter { $0.lowerBound >= end }, "Fixture is vacuous at \(end)")
            try require(
                !PersistentConversation.continuesWholeRead(end, segments: [], prompt: prompt)
                    && PersistentConversation.continuesWholeRead(aligned, segments: [], prompt: prompt)
                    && PersistentConversation.continuesWholeRead(end, segments: [], prompt: end),
                "Whole-read rule misjudged \(end)")
        }
    }

    /// Images at 512 and 600 tokens (both prompt reads): an exact request for 1,000 tokens takes 512 (also when a save
    /// holds it too, or the prompt edits after 600); without the rule the longest image, 600, as before.
    private static func frontierSelection() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 1_000_000)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("origami-whole-read-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try autoreleasepool {
            let hash = String(repeating: "a", count: 64)
            let identity = try CheckpointIdentity(
                modelSHA256: hash, tokenizerSHA256: hash, templateSHA256: hash,
                quantizationSHA256: hash, arithmeticEpoch: "whole-read-fixture")
            let geometry = try ConversationGeometry(context: 8192)
            let store = try ConversationFrontierStore(
                parent: folder, maximumBytes: geometry.frontierDiskBytes,
                ledger: ledger, memoryBytes: geometry.frontierMemoryBytes)
            let owner = try PersistentConversation(
                identity: identity, ledger: ledger, maximumBytes: geometry.conversationBytes,
                contextLimit: 8192, frontierStore: store)
            let state = try SequenceState(inputTokens: 1000, outputTokens: 4, ledger: ledger, contextLimit: 8192, pageArena: owner.arena)
            let ids = (0..<1000).map { 100 + $0 % 97 }
            var images: [ModelCheckpoint] = []
            for (start, end) in [(0, 512), (512, 600)] {
                let tokens = end - start
                for layer in 0..<48 {
                    if layer % 4 == 3 {
                        try state.qsa[layer]!.append(
                            keys: [UInt16](repeating: 1, count: tokens * 512), values: [UInt16](repeating: 2, count: tokens * 512),
                            pooledKeys: [UInt16](repeating: 3, count: tokens / 4 * 128), rawTail: [], tokens: tokens)
                    } else {
                        state.gdn[layer]!.offset = end
                    }
                }
                state.tokenCount = end
                state.history = Array(ids[(end - 2)..<end].map(Int64.init))
                let segments = try PrefillReadSchedule(promptTokens: end, computeTile: 256, readScope: 512, startOffset: start)
                    .checkpointSegments(arithmeticEpoch: identity.arithmeticEpoch)
                try owner.committed(Array(ids[start..<end]), producing: segments, state: state, logits: nil, replay: false)
                images.append(try owner.capture(state))
            }
            let request = ids.map(Int64.init)
            try require(
                try owner.reusableFrontier(for: request, exactTimeline: true, wholeRead: true) === images[0],
                "An exact request continued from 600 tokens, inside a tile, instead of 512")
            try require(
                try owner.reusableFrontier(for: request, exactTimeline: true) === images[1],
                "A request without the whole-read rule did not take the longest image")
            try require(
                try owner.reusableFrontier(for: Array(request.prefix(600)) + [7], exactTimeline: true, wholeRead: true)
                    === images[0], "The aligned image was not chosen for a prompt that edits after 600")
            try require(
                try owner.reusableFrontier(for: request, exactTimeline: true, wholeRead: true, saved: { $0 == 512 }) === images[0],
                "A held image gave way to a save of the same point")
        }
        try require(ledger.reservedBytes == 0, "Whole-read fixture retained its state")
    }
}
