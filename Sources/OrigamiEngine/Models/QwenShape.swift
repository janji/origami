import CoreFoundation
import Foundation

/// The dimensions of one `qwen4exp` checkpoint, read from its config.json. The Qwen engine sizes every buffer, loop
/// and kernel from the shape in use (its model's `QwenShape`); `flash` is Qwen3.8-Flash-Next's, and with it every kernel
/// compiles to the text and the constants it had when they were literals.
/// `ModelContract.layers` and `ModelContract.experts` stay the key space (expert keys are `layer * 512 + expert`, in
/// caches, counts, hot copies and packs): a shape has at most that many layers and experts.
public struct QwenShape: Sendable, Equatable {
    public let hidden: Int
    public let layers: Int
    public let vocab: Int
    /// Routed experts per layer, how many a token uses, and the inner widths of a routed and of the shared expert.
    public let experts: Int
    public let expertsPerToken: Int
    public let expertWidth: Int
    public let sharedWidth: Int
    /// Full attention: query heads, key/value heads and the width of one head; every `fullAttentionInterval`th layer.
    public let heads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let fullAttentionInterval: Int
    /// Linear attention (GDN): key heads, value heads, their widths and the short convolution's kernel.
    public let gdnKeyHeads: Int
    public let gdnValueHeads: Int
    public let gdnKeyDim: Int
    public let gdnValueDim: Int
    public let convKernel: Int
    public let indexerHeads: Int
    public let indexerKVHeads: Int
    public let indexerHeadDim: Int
    public let indexerCompressRatio: Int
    public let indexerBudget: Int
    /// Hyper-connections: residual streams and the low rank of their projections.
    public let streams: Int
    public let lowRank: Int
    /// The n-gram (PLE) table: heads per n-gram order, its rows in all and the shards they are split into.
    public let headsPerNgram: Int
    public let pleRows: Int
    public let pleShards: Int
    /// The longest context the checkpoint is trained for (`max_position_embeddings`).
    public let maximumContext: Int

    /// The residual streams side by side: the width hyper-connection rows and the PLE gate work on.
    public var wide: Int { streams * hidden }
    public var attentionWidth: Int { heads * headDim }
    public var kvWidth: Int { kvHeads * headDim }
    public var headsPerKV: Int { heads / kvHeads }
    public var gdnKeyWidth: Int { gdnKeyHeads * gdnKeyDim }
    public var gdnInner: Int { gdnValueHeads * gdnValueDim }
    public var gdnValuesPerKey: Int { gdnValueHeads / gdnKeyHeads }
    /// Channels of the GDN convolution: queries, keys and values.
    public var gdnConv: Int { 2 * gdnKeyWidth + gdnInner }
    /// Rows a token reads of the PLE table (two n-gram orders), the values in one and its bytes as stored (4-bit codes,
    /// a bf16 scale and bias per 32 values).
    public var pleHeads: Int { 2 * headsPerNgram }
    public var pleRowValues: Int { hidden / pleHeads }
    public var pleRowBytes: Int { pleRowValues / 2 + pleRowValues / 32 * 4 }
    public var pleRowsPerShard: Int { pleRows / pleShards }
    public var layerTypes: [String] {
        (0..<layers).map { $0 % fullAttentionInterval == fullAttentionInterval - 1 ? "full_attention" : "linear_attention" }
    }

    /// Qwen3.8-Flash-Next.
    public static let flash = QwenShape(
        hidden: 2_560, layers: 48, vocab: 248_320, experts: 512, expertsPerToken: 10, expertWidth: 640, sharedWidth: 640,
        heads: 24, kvHeads: 2, headDim: 256, fullAttentionInterval: 4, gdnKeyHeads: 16, gdnValueHeads: 48, gdnKeyDim: 128,
        gdnValueDim: 128, convKernel: 4, indexerHeads: 4, indexerKVHeads: 1, indexerHeadDim: 128, indexerCompressRatio: 4,
        indexerBudget: 2_048, streams: 4, lowRank: 320, headsPerNgram: 8, pleRows: 320_001_536, pleShards: 128,
        maximumContext: 262_144)
    /// Qwen4-35B-A3B.
    public static let a3b35 = QwenShape(
        hidden: 2_048, layers: 40, vocab: 248_320, experts: 256, expertsPerToken: 8, expertWidth: 512, sharedWidth: 512,
        heads: 16, kvHeads: 2, headDim: 256, fullAttentionInterval: 4, gdnKeyHeads: 16, gdnValueHeads: 32, gdnKeyDim: 128,
        gdnValueDim: 128, convKernel: 4, indexerHeads: 4, indexerKVHeads: 1, indexerHeadDim: 128, indexerCompressRatio: 4,
        indexerBudget: 2_048, streams: 4, lowRank: 256, headsPerNgram: 8, pleRows: 160_003_584, pleShards: 128,
        maximumContext: 1_048_576)
    /// Qwen3.8-Flash-Next's dimensions, whatever context the checkpoint states: what is shipped for Flash alone (the hot
    /// expert ranking) goes by this.
    public var isFlash: Bool { difference(from: .flash) == nil }
    /// The shapes whose kernels are checked against the host reference. Another shape is refused, not guessed at.
    public static var verified: [QwenShape] { [.flash, .a3b35] + (bench.map { [$0] } ?? []) }
    /// Experiment (Qwen on the family engine): Flash's widths with fewer layers, vocabulary and n-gram rows, for the
    /// model-free comparison of the two engines (`engine-checks --bench-qwen-family`); nil outside it.
    nonisolated(unsafe) package static var bench: QwenShape?
    package static func reduced(layers: Int, vocab: Int, pleRows: Int) -> QwenShape {
        let f = flash
        return QwenShape(
            hidden: f.hidden, layers: layers, vocab: vocab, experts: f.experts, expertsPerToken: f.expertsPerToken,
            expertWidth: f.expertWidth, sharedWidth: f.sharedWidth, heads: f.heads, kvHeads: f.kvHeads, headDim: f.headDim,
            fullAttentionInterval: f.fullAttentionInterval, gdnKeyHeads: f.gdnKeyHeads, gdnValueHeads: f.gdnValueHeads,
            gdnKeyDim: f.gdnKeyDim, gdnValueDim: f.gdnValueDim, convKernel: f.convKernel, indexerHeads: f.indexerHeads,
            indexerKVHeads: f.indexerKVHeads, indexerHeadDim: f.indexerHeadDim, indexerCompressRatio: f.indexerCompressRatio,
            indexerBudget: f.indexerBudget, streams: f.streams, lowRank: f.lowRank, headsPerNgram: f.headsPerNgram,
            pleRows: pleRows, pleShards: f.pleShards, maximumContext: f.maximumContext)
    }

    /// The config.json key of each field `init(config:)` requires.
    static var keys: [(String, KeyPath<QwenShape, Int>)] {
        [
            ("hidden_size", \.hidden), ("num_hidden_layers", \.layers), ("vocab_size", \.vocab), ("num_experts", \.experts),
            ("num_experts_per_tok", \.expertsPerToken), ("moe_intermediate_size", \.expertWidth),
            ("shared_expert_intermediate_size", \.sharedWidth), ("num_attention_heads", \.heads),
            ("num_key_value_heads", \.kvHeads), ("head_dim", \.headDim), ("full_attention_interval", \.fullAttentionInterval),
            ("linear_num_key_heads", \.gdnKeyHeads), ("linear_num_value_heads", \.gdnValueHeads),
            ("linear_key_head_dim", \.gdnKeyDim), ("linear_value_head_dim", \.gdnValueDim),
            ("linear_conv_kernel_dim", \.convKernel), ("indexer_n_heads", \.indexerHeads), ("indexer_kv_heads", \.indexerKVHeads),
            ("indexer_head_dim", \.indexerHeadDim), ("indexer_compress_ratio", \.indexerCompressRatio),
            ("indexer_budget", \.indexerBudget), ("hc_count", \.streams), ("hc_lowrank", \.lowRank),
            ("heads_per_ngram", \.headsPerNgram),
        ]
    }

    /// The config.json values of this shape, as a converter writes them.
    public var config: [String: Int] {
        var out = Dictionary(uniqueKeysWithValues: Self.keys.map { ($0.0, self[keyPath: $0.1]) })
        out["ple_rows"] = pleRows
        out["split_ngram_parts"] = pleShards
        out["max_position_embeddings"] = maximumContext
        return out
    }

    /// From a config.json's text block; an error names the key alone (`ModelContract` says whose checkpoint it is). `ple_rows`, `split_ngram_parts` and `max_position_embeddings` are Flash's when
    /// absent (its published configs do not all carry them). `expertsOf`: a pruned GGUF's `num_experts` is the routed
    /// experts it keeps of this many; the shape keeps the full count.
    public init(text: [String: Any], expertsOf full: Int? = nil) throws {
        func number(_ key: String) throws -> Int? {
            guard let raw = text[key] else { return nil }
            guard let value = raw as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID(),
                value.doubleValue == value.doubleValue.rounded(), value.doubleValue >= 1, value.doubleValue <= 1e12
            else {
                throw EngineError("\(key) is \(raw)", code: "model_incompatible")
            }
            return value.intValue
        }
        func required(_ key: String) throws -> Int {
            guard let value = try number(key) else {
                throw EngineError("\(key) is missing", code: "model_incompatible")
            }
            return value
        }
        self.init(
            hidden: try required("hidden_size"), layers: try required("num_hidden_layers"), vocab: try required("vocab_size"),
            experts: try full ?? required("num_experts"), expertsPerToken: try required("num_experts_per_tok"),
            expertWidth: try required("moe_intermediate_size"), sharedWidth: try required("shared_expert_intermediate_size"),
            heads: try required("num_attention_heads"), kvHeads: try required("num_key_value_heads"),
            headDim: try required("head_dim"), fullAttentionInterval: try required("full_attention_interval"),
            gdnKeyHeads: try required("linear_num_key_heads"), gdnValueHeads: try required("linear_num_value_heads"),
            gdnKeyDim: try required("linear_key_head_dim"), gdnValueDim: try required("linear_value_head_dim"),
            convKernel: try required("linear_conv_kernel_dim"), indexerHeads: try required("indexer_n_heads"),
            indexerKVHeads: try required("indexer_kv_heads"), indexerHeadDim: try required("indexer_head_dim"),
            indexerCompressRatio: try required("indexer_compress_ratio"), indexerBudget: try required("indexer_budget"),
            streams: try required("hc_count"), lowRank: try required("hc_lowrank"),
            headsPerNgram: try required("heads_per_ngram"), pleRows: try number("ple_rows") ?? Self.flash.pleRows,
            pleShards: try number("split_ngram_parts") ?? Self.flash.pleShards,
            maximumContext: try number("max_position_embeddings") ?? Self.flash.maximumContext)
    }

    init(
        hidden: Int, layers: Int, vocab: Int, experts: Int, expertsPerToken: Int, expertWidth: Int, sharedWidth: Int, heads: Int,
        kvHeads: Int, headDim: Int, fullAttentionInterval: Int, gdnKeyHeads: Int, gdnValueHeads: Int, gdnKeyDim: Int,
        gdnValueDim: Int, convKernel: Int, indexerHeads: Int, indexerKVHeads: Int, indexerHeadDim: Int,
        indexerCompressRatio: Int, indexerBudget: Int, streams: Int, lowRank: Int, headsPerNgram: Int, pleRows: Int,
        pleShards: Int, maximumContext: Int
    ) {
        self.hidden = hidden
        self.layers = layers
        self.vocab = vocab
        self.experts = experts
        self.expertsPerToken = expertsPerToken
        self.expertWidth = expertWidth
        self.sharedWidth = sharedWidth
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.fullAttentionInterval = fullAttentionInterval
        self.gdnKeyHeads = gdnKeyHeads
        self.gdnValueHeads = gdnValueHeads
        self.gdnKeyDim = gdnKeyDim
        self.gdnValueDim = gdnValueDim
        self.convKernel = convKernel
        self.indexerHeads = indexerHeads
        self.indexerKVHeads = indexerKVHeads
        self.indexerHeadDim = indexerHeadDim
        self.indexerCompressRatio = indexerCompressRatio
        self.indexerBudget = indexerBudget
        self.streams = streams
        self.lowRank = lowRank
        self.headsPerNgram = headsPerNgram
        self.pleRows = pleRows
        self.pleShards = pleShards
        self.maximumContext = maximumContext
    }

    /// The first field in which this shape differs from `other`, as "key is a, expected b"; nil when they are the same
    /// model's (the context a checkpoint declares is its own: fine-tunes and conversions of one model state others).
    public func difference(from other: QwenShape) -> String? {
        for (key, path) in Self.keys.sorted(by: { $0.0 < $1.0 }) where self[keyPath: path] != other[keyPath: path] {
            return "\(key) is \(self[keyPath: path]), expected \(other[keyPath: path])"
        }
        if pleRows != other.pleRows { return "ple_rows is \(pleRows), expected \(other.pleRows)" }
        return pleShards != other.pleShards ? "split_ngram_parts is \(pleShards), expected \(other.pleShards)" : nil
    }
}
