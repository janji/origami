import Foundation
import Metal

/// The selected conversation representations and their simultaneous owners.
/// These are admission bounds, never a physical-host or quality qualification.
/// Per token the QSA layers keep 25,344 bytes for Flash (12 layers x (512 key + 512 value) bf16 + the pooled index), so
/// an in-memory arena holds one full context plus 256 MiB of divergence; the file tiers keep only the pooled index (768
/// bytes per token) in memory and their key/value pages in an unlinked file sized for two complete histories of the
/// shape's full-attention layers.
package struct ConversationGeometry {
    /// The tiers; a model is served up to its own context (`QwenShape.servedContext`).
    package static let contexts = [8192, 32768, 65536, 131072, 262144, 524288, 1_048_576]
    /// Tiers that always keep every key/value page in memory; 262,144 keeps them in a file unless planned in memory.
    package static let inMemoryContexts = [8192, 32768, 65536, 131072]
    package static func inMemory(_ context: Int, fileBacked: Bool) -> Bool { contexts.contains(context) && !fileBacked }
    /// The shortest tier that keeps its key/value pages in a file (unless planned in memory); the longer ones always do.
    package static let minimumFileContext = 262144
    /// The file of `context`: two complete divergent histories of every full-attention layer's keys and values and one
    /// R8192 growth/COW admission (33 pages a vector). 13.1 GB for Flash at 262,144 tokens.
    package static func fileBytes(context: Int) -> UInt64 {
        let layers = UInt64(ModelLayout.shape.fullAttentionLayers)
        return 2 * UInt64(context) * layers * 2048 + 33 * 2 * layers * UInt64(QSAFilePageStore.pageBytes)
    }
    /// The 262,144-token tier's file, saved-conversation quota and disk aggregate (the floors of the longer tiers').
    package static var fileDiskBytes: UInt64 { fileBytes(context: minimumFileContext) }
    package static let durableDiskBytes: UInt64 = 14_000_000_000
    package static let aggregateDiskLimit: UInt64 = 64 * 1024 * 1024 * 1024
    package var fileDiskBytes: UInt64 { Self.fileBytes(context: context) }
    /// The saved conversation's quota: 14 GB, or two images of a longer capacity.
    package let durableDiskBytes: UInt64
    /// The file, the saved conversation and at most 360 recurrent frontiers: 64 GiB up to 262,144 tokens.
    package var aggregateDiskLimit: UInt64 {
        max(Self.aggregateDiskLimit, fileDiskBytes + durableDiskBytes + 360 * ConversationFrontierStore.imageBytes)
    }
    package let context: Int
    /// 8K and 32K keep their fixed 2.2 GB; a longer in-memory context adds its pages to the same 1.1 GB for the rest. A file
    /// tier keeps 2.9 GB at 262,144 tokens, and a longer one adds what its arena, file metadata and staging grow by.
    package var conversationBytes: UInt64 {
        fileBacked
            ? 2_900_000_000 + Self.fileOwnerBytes(context) - Self.fileOwnerBytes(Self.minimumFileContext)
            : max(2_200_000_000, arenaBytes + 1_100_000_000)
    }
    private static func fileOwnerBytes(_ context: Int) -> UInt64 {
        UInt64(context) * UInt64(ModelLayout.shape.pooledIndexBytesPerToken)
            + QSAFilePageStore.metadataBytes(diskBytes: fileBytes(context: context))
            + QSAFileStaging.admittedBytes(capacity: context)
    }
    /// A file tier's frontiers share what the file and the saved conversation leave of the aggregate (at most 359: the
    /// store holds 360 images).
    package var maximumFrontiers: Int {
        fileBacked
            ? min(359, Int((aggregateDiskLimit - fileDiskBytes - durableDiskBytes) / ConversationFrontierStore.imageBytes) - 1)
            : min(context / 256 + 2, 130)  // 32K's 15 GB of frontiers at most
    }
    package var frontierDiskBytes: UInt64 { UInt64(maximumFrontiers + 1) * ConversationFrontierStore.imageBytes }
    /// The key/value pages live in a file: the 262,144 tier unless it was planned in memory, and every longer one.
    package let fileBacked: Bool
    package var arenaBytes: UInt64 { UInt64(context) * pooledBytesPerToken + 268_435_456 }
    package var fileMetadataBytes: UInt64 {
        get throws { fileBacked ? try QSAFilePageStore.layout(diskBytes: fileDiskBytes).metadataBytes : 0 }
    }
    package var stagingBytes: UInt64 { fileBacked ? QSAFileStaging.admittedBytes(capacity: context) : 0 }
    package var frontierMemoryBytes: UInt64 {
        get throws {
            let residual = conversationBytes - arenaBytes - (try fileMetadataBytes) - stagingBytes - 120_000_000
            return min(residual, UInt64(maximumFrontiers) * (UInt64(context) * 1024 + 4 * 1024 * 1024))
        }
    }
    package var pooledBytesPerToken: UInt64 {
        UInt64(fileBacked ? ModelLayout.shape.pooledIndexBytesPerToken : ModelLayout.shape.attentionBytesPerToken)
    }
    /// The arena charge a request of `growth` more tokens can reach beside `live` page bytes: its pages with
    /// admitGrowth's extra page set, and the arena's 256 MiB of divergence. The rest is lent to the expert cache.
    package func heldArenaBytes(live: UInt64, growth: Int) -> UInt64 {
        min(arenaBytes, live + UInt64(max(0, growth) / 256 + 2) * 256 * pooledBytesPerToken + 268_435_456)
    }
    package var http: LocalHTTPConfiguration {
        var value = LocalHTTPConfiguration()
        value.applyContextLimits(context)
        return value
    }
    package init(context: Int, fileBacked: Bool? = nil) throws {
        // In memory up to 262,144 tokens; in a file from there.
        guard Self.contexts.contains(context), fileBacked != true || context >= Self.minimumFileContext,
            fileBacked != false || context <= Self.minimumFileContext
        else {
            throw EngineError("Unsupported conversation geometry", code: "invalid_configuration")
        }
        self.context = context
        self.fileBacked = fileBacked ?? (context >= Self.minimumFileContext)
        durableDiskBytes = max(
            Self.durableDiskBytes, try PagedCheckpointFormat.layout(capacity: context, tokens: context, hasLogits: true).bytes * 2)
    }
    package func makeArena(ledger: MemoryLedger, parent: URL?) throws -> QSAPageArena {
        let store: QSAFilePageStore?
        if fileBacked {
            guard let parent else {
                throw EngineError("A file-backed conversation requires its external KV owner", code: "invalid_configuration")
            }
            store = try QSAFilePageStore(parent: parent, diskBytes: fileDiskBytes, ledger: ledger)
        } else {
            store = nil
        }
        let arena = try QSAPageArena(
            ledger: ledger, maximumBytes: arenaBytes, fileStore: store, stagingTokens: max(context, Self.minimumFileContext))
        // The planned staging (1 GiB at 262,144 tokens) is reserved now: a Mac short of memory refuses at start, not in
        // the first long prompt.
        if fileBacked, let device = MTLCreateSystemDefaultDevice() { _ = try arena.staging(device: device) }
        return arena
    }

    // Maximum C256 allocation, checked against the actual Metal layout by the
    // workspace fixture. Two decode generations can coexist with checkpoint
    // serialization; restoration ends before those generations are allocated.
    // Neither holds a 32 MiB fp32 copy of the pooled index (the indexer reads the pages in place).
    package static let maximumPrefillTileBytes: UInt64 = 556_171_264
    package static let maximumDecodeTileBytes: UInt64 = 24_559_616
    /// The same bounds for a longer tier: the slots that grow with the context (the indexer's dots up to their 32 MiB
    /// stripe, its scores and masked copy, the top-512 sort's two pair buffers, a decode row's partition buckets) at its
    /// size instead of 262,144's.
    package static func maximumPrefillTileBytes(context: Int) -> UInt64 {
        maximumPrefillTileBytes + contextSlotBytes(rows: 256, context: context) - contextSlotBytes(rows: 256, context: minimumFileContext)
    }
    package static func maximumDecodeTileBytes(context: Int) -> UInt64 {
        maximumDecodeTileBytes + contextSlotBytes(rows: 1, context: context) - contextSlotBytes(rows: 1, context: minimumFileContext)
    }
    private static func contextSlotBytes(rows: Int, context: Int) -> UInt64 {
        let keys = max(context, minimumFileContext)
        let blocks = keys / 4
        let chunks = (blocks + 1023) / 1024
        let positions = rows == 1 ? 1024 * (1 + (keys + 1023) / 1024) * 4 : 0
        return [
            min(32 * 1024 * 1024, rows * 4 * blocks * 4), rows * blocks * 4, rows * blocks * 4, rows * chunks * 512 * 8,
            rows * ((chunks + 1) / 2) * 512 * 8, positions,
        ]
        .reduce(0) { $0 + PrefillMoEBudget.pageRounded($1) }
    }
    // Two 6 MiB maximum original-rotation buffers, bounded cached/provisional
    // tables and page rounding. Tables contain <=256 positions, not all keys.
    package static let maximumRoPEBytes: UInt64 = 16 * 1024 * 1024
    package var maximumCheckpointScratchBytes: UInt64 {
        get throws {
            max(
                try CheckpointMemoryLease.arrayAdmissionBytes(count: context * 512, element: UInt16.self)
                    + 32 * 1024 * 1024,
                PagedCheckpointFormat.scratchBytes + UInt64(context * 1024 + 65_536))
        }
    }
    /// `heldArenaBytes`: the arena charge held now (nil: the whole arena).
    package func maximumFixedBytes(
        input: Int, residentBytes: UInt64,
        retainedFrontierBytes: UInt64? = nil, heldArenaBytes: UInt64? = nil
    ) throws -> UInt64 {
        guard (0...8192).contains(input) else { throw EngineError("Conversation phase geometry differs") }
        let frontier = try frontierMemoryBytes
        guard retainedFrontierBytes == nil || (input == 0 && !fileBacked && retainedFrontierBytes! <= frontier) else {
            throw EngineError("Frontier loan requires bounded8K/32K decode owners", code: "invalid_configuration")
        }
        let host = input == 0 ? ReferencePhaseWorkspace.decodeBytes : ReferencePhaseWorkspace.fullBytes
        // A scope of up to `input` rows (prepareUpcomingInput rounds the prompt's real rows up to whole tiles): the
        // historical 240 KB per row past 256, plus what a small scope's buffers need beyond it (none from 1,537 rows).
        // A tail one row shorter carries mixed-tail metadata a whole-tile scope does not, so the larger of the two.
        func scopeBytes(_ rows: Int) throws -> UInt64 {
            guard rows > 0 else { return 0 }
            let layout = try WholePrefillScope.layout(tokens: rows, allowTail: true, admitSmallScope: true)
            return UInt64(max(0, rows - 256)) * 240_000 + (layout?.supplementalBytes ?? 0)
        }
        let scope = max(try scopeBytes(input), try scopeBytes(input - 1))
        // The complete 262K decode allowance also covers both smaller layouts.
        // Retain its slack for synchronous readout and joined phase bridges.
        let gpu =
            input == 0
            ? 2 * Self.maximumDecodeTileBytes(context: context)
            : (context > 32768 ? Self.maximumPrefillTileBytes(context: context) : 512_000_000)
        let phase = input == 0 ? gpu + (try maximumCheckpointScratchBytes) : max(gpu, 238_000_000)
        return residentBytes + min(heldArenaBytes ?? arenaBytes, arenaBytes) + (try fileMetadataBytes) + stagingBytes
            + 240_000_000 + 120_000_000 + (retainedFrontierBytes ?? frontier) + 128_000_000 + http.admittedBytes
            + host + scope + phase + 14_352_384 + Self.maximumRoPEBytes
    }
}
