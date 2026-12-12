/// Widths the execution paths derive from the shape in use.
extension QwenShape {
    /// The full-attention query projection's outputs: the queries and their output gate.
    package var queryGateWidth: Int { 2 * attentionWidth }
    /// One row of the indexer's joint query-and-key projection.
    package var indexerRow: Int { (indexerHeads + indexerKVHeads) * indexerHeadDim }
    /// Full-attention and GDN layers: every `fullAttentionInterval`th layer is full attention.
    package var fullAttentionLayers: Int { layers / fullAttentionInterval }
    package var gdnLayers: Int { layers - fullAttentionLayers }
    /// One GDN layer's recurrent state: a key-by-value matrix per value head.
    package var gdnStateValues: Int { gdnValueHeads * gdnKeyDim * gdnValueDim }
    /// What the full-attention layers keep per token: the indexer's pooled keys (BF16, one row per compressed block), and
    /// those plus every key and value row (BF16): 768 and 25,344 bytes for Flash.
    package var pooledIndexBytesPerToken: Int { fullAttentionLayers * indexerHeadDim * 2 / indexerCompressRatio }
    package var attentionBytesPerToken: Int { fullAttentionLayers * 2 * kvWidth * 2 + pooledIndexBytesPerToken }
    /// The longest context served: the checkpoint's, bounded by the longest tier the key/value and checkpoint stores are
    /// built and checked for (`ConversationGeometry.contexts`) and by what the attention kernels address
    /// (`PinnedAttention.maximumContext`).
    public var servedContext: Int { min(maximumContext, ConversationGeometry.contexts.last!, PinnedAttention.maximumContext) }
}
