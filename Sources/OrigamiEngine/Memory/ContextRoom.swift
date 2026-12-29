/// `context_on_disk auto`: how much per-position context state fits in memory beside the model. A larger context is kept in
/// files; one that fits grows in memory as the conversation does, and the expert slots hold the rest meanwhile.
extension OrigamiPlan {
    /// The most state for a whole context that `ceiling` holds beside the dense weights, the working buffers and the
    /// smallest expert pool (`experts`). Counted twice: a conversation that grows copies its rows into larger buffers
    /// beside the old ones (`FamilyRunner.reserveState`), so with room for one only it would be refused past half of it.
    package static func contextRoom(dense: UInt64, experts: UInt64, ceiling: UInt64) -> UInt64 {
        let model = dense + FamilyRunner.baseWorkingBytes + experts
        return ceiling > model ? (ceiling - model) / 2 : 0
    }
    /// `contextRoom` for a GGUF: before its dense weights are loaded, by their size in the file. The tables read a row at
    /// a time are never loaded.
    package static func contextRoom(weights: FamilyWeights, ceiling: UInt64) throws -> UInt64 {
        let stored = weights.gguf.tensors.values.reduce(UInt64(0)) { total, tensor in
            let onDemand =
                tensor.name.contains("_exps.") || tensor.name == "per_layer_token_embd.weight" || tensor.name.contains(".engram_embd.")
            return onDemand ? total : total + UInt64(max(0, tensor.length))
        }
        return contextRoom(
            dense: weights.residentBytes > 0 ? UInt64(weights.residentBytes) : stored, experts: try FamilyExperts.startBytes(weights),
            ceiling: ceiling)
    }
}

extension FamilyRunner {
    /// The context's files as the memory governor counts them (`MemoryGovernor.OwnFiles`); `idle`: no request runs.
    package func ownFiles(idle: Bool) -> MemoryGovernor.OwnFiles { (idle || !isDecodePhase ? fileStateBytes : 0, idle) }
    /// The room for a context under `memoryLimit`, else under the budget this model was loaded with.
    package func contextRoom(memoryLimit: UInt64?) throws -> UInt64 {
        try OrigamiPlan.contextRoom(
            weights: weights, ceiling: memoryLimit ?? ledger?.ceiling ?? OrigamiPlan.automaticMemory(host: .current()))
    }
}
