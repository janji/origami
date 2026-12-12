import Foundation

extension QwenShape {
    /// A qwen4exp GGUF's config.json text block: its metadata by config.json names (`ModelGeometry`, llama.cpp's keys)
    /// and what llama.cpp writes only as a tensor or another number: the linear attention's value width (`ssm.inner_size`
    /// over the value heads), the indexer's key/value heads (rows of its k projection over the head width), its compress
    /// ratio (the attention layers' entry of `attention.compress_ratios`) and the n-gram table's rows. Throws when it is not
    /// a qwen4exp header whose width, depth, vocabulary, experts and widths can be read.
    package static func ggufText(_ gguf: GGUFSource) throws -> [String: Any] {
        let geometry = try ModelGeometry(gguf: gguf)
        guard geometry.family == .qwen else { throw EngineError("it is not qwen4exp", code: "model_incompatible") }
        var text: [String: Any] = geometry.values.mapValues { NSNumber(value: $0) }
        func integer(_ key: String) -> Int? { gguf.metadata["qwen4exp." + key]?.integer.map(Int.init) }
        // Some converters list KV heads per layer, 0 for a recurrent one.
        if let heads = gguf.metadata["qwen4exp.attention.head_count_kv"]?.integers?.max() { text["num_key_value_heads"] = Int(heads) }
        if text["linear_value_head_dim"] == nil, let inner = integer("ssm.inner_size"), let heads = geometry.int("linear_num_value_heads"),
            heads > 0, inner % heads == 0
        {
            text["linear_value_head_dim"] = inner / heads
        }
        if text["indexer_kv_heads"] == nil, let width = geometry.int("indexer_head_dim"), width > 0,
            let rows = gguf.tensors.first(where: { $0.key.hasSuffix(".indexer.k_proj.weight") })?.value.shape.first, rows % width == 0
        {
            text["indexer_kv_heads"] = rows / width
        }
        if text["indexer_compress_ratio"] == nil, let ratio = gguf.metadata["qwen4exp.attention.compress_ratios"]?.integers?.max() {
            text["indexer_compress_ratio"] = Int(ratio)
        }
        if text["ple_rows"] == nil, let rows = gguf.tensors["per_layer_token_embd.weight"]?.shape.first { text["ple_rows"] = rows }
        // A number a converter left out is the verified shape's of the same width and depth, as the support config gave it.
        if let same = QwenShape.verified.first(where: { $0.hidden == geometry.hidden && $0.layers == geometry.layers }) {
            for (key, value) in same.config where text[key] == nil { text[key] = value }
        }
        return text
    }

    /// The shape of a qwen4exp GGUF, when its kernels are checked (`ModelContract.shape`; a pruned GGUF keeps its full
    /// expert count); else throws naming the first key that differs.
    package init(gguf: GGUFSource) throws { self = try ModelContract.shape(text: Self.ggufText(gguf), ggufExperts: true) }

    /// An n-gram table row's three parts as a checkpoint stores them: 4-bit codes, a bf16 scale and a bf16 bias per 32
    /// values (Flash: 80, 10 and 10 bytes).
    package var pleRowParts: [(part: String, bytes: Int)] {
        [("weight", pleRowValues / 2), ("scales", pleRowValues / 16), ("biases", pleRowValues / 16)]
    }
    /// The expert keys (layer * `ModelContract.experts` + expert) this shape has, in order: all of the key space for Flash.
    package var expertKeys: [Int] { (0..<layers).flatMap { layer in (0..<experts).map { layer * ModelContract.experts + $0 } } }
}
