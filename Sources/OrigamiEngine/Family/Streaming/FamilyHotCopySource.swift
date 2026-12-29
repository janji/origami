import Foundation

/// A GLM or DeepSeek hot copy holds a routed expert's record as a slot holds it (gate, up and down back to back), read
/// from the GGUF or the pack (`readRecord`); a key is layer * experts + expert.
extension FamilyExperts: HotCopySource {
    package func hotCopyRecordBytes(_ key: Int) -> Int? { bank(key / weights.geometry.experts).map { $0.bytes.reduce(0, +) } }
    package func readHotCopyRecord(_ key: Int, into: UnsafeMutableRawPointer) throws {
        try readRecord(layer: key / weights.geometry.experts, expert: key % weights.geometry.experts, into: into)
    }
    package func hotCopyKeysInMemory() -> Set<Int> {
        let core = slotCore
        return core.lock.withLock {
            Set(
                core.lookup.indices.filter { key in
                    guard let i = core.lookup[key], let slot = core.classes[core.sizeClass(ofKey: key)].slots[i] else { return false }
                    return [.verified, .pinned, .evictable].contains(slot.phase)
                })
        }
    }
    /// The slot is pinned while its bytes are copied, so nothing evicts or reuses it meanwhile.
    package func copyHotCopyRecord(_ key: Int, into: UnsafeMutableRawPointer) -> Bool {
        let core = slotCore
        let ticket = core.lock.withLock { () -> ExpertSlotTicket? in
            guard core.lookup.indices.contains(key), let i = core.lookup[key] else { return nil }
            let c = core.sizeClass(ofKey: key)
            return core.classes[c].slots[i].map { ExpertSlotTicket(sizeClass: c, slot: i, generation: $0.generation, key: key) }
        }
        guard let ticket, let bytes = hotCopyRecordBytes(key), let at = try? core.pin(ticket) else { return false }
        defer { try? core.unpin(ticket) }
        memcpy(into, at.storage.buffer.contents() + at.offset, bytes)
        return true
    }
    /// A record's bytes per MoE layer as the pools hold them, from the GGUF's headers alone (`origami verify`).
    package static func recordBytes(_ gguf: GGUFSource, geometry: ModelGeometry) -> [Int: Int] {
        var out: [Int: Int] = [:]
        for layer in geometry.moeLayers {
            let tensors = geometry.expertParts.compactMap { gguf.tensors["blk.\(layer).ffn_\($0)_exps.weight"] }
            if tensors.count == geometry.expertParts.count { out[layer] = tensors.reduce(0) { $0 + Int($1.length) / geometry.experts } }
        }
        return out
    }
}
