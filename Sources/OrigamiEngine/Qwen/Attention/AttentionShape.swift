/// What the QSA attention kernels take from the shape beyond `QwenShape.metalDefines`. The batched layouts group
/// work in 8-row units of 2 queries x a quad of 4 heads of one KV head; the prompt tiles hold 8 queries x the heads of
/// one KV head, one SIMD group per 8 rows. Flash's values are the literals the kernels had (6 quads, 3 per KV head,
/// 96-row tiles of 384 threads, six heads per compact QK group).
extension QwenShape {
    package var headQuads: Int { heads / 4 }
    package var kvQuads: Int { headsPerKV / 4 }
    package var tileRows: Int { 8 * headsPerKV }
    package var tileThreads: Int { 32 * headsPerKV }
    /// Heads one compact-selected QK SIMD group computes (at most 8 MMA rows): the most that divide a KV head's.
    package var compactHeads: Int { (1...8).last { headsPerKV % $0 == 0 }! }

    /// Nil when the attention kernels can be built for this shape: the KV row (2 x 256) every store and kernel
    /// addresses, and 2 or 3 head quads per KV head (16 or 24 heads), which the grouped compact PV is written for.
    package var attentionProblem: String? {
        kvHeads == 2 && headDim == 256 && headsPerKV % 4 == 0 && (2...3).contains(kvQuads)
            ? nil : "attention of \(heads) heads over \(kvHeads) KV heads of \(headDim) has no checked kernels"
    }

    /// Prepended after `metalDefines` to the attention library.
    var attentionMetalDefines: String {
        [
            ("SHAPE_HEAD_QUADS", headQuads), ("SHAPE_KV_QUADS", kvQuads), ("SHAPE_TILE_ROWS", tileRows),
            ("SHAPE_TILE_THREADS", tileThreads), ("SHAPE_COMPACT_HEADS", compactHeads),
            // Loads per thread of a 16 x 128 K stage (2,048 values) in the double-buffered compact QK.
            ("SHAPE_TILE_K_LOADS", (2048 + tileThreads - 1) / tileThreads),
        ].map { "#define \($0.0) \($0.1)\n" }.joined()
    }
}
