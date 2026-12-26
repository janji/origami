import Foundation
import Metal

/// The Qwen3.8-Flash-Next architecture (qwen4exp), and what every model asks of the GPU.
public enum ModelContract {
    /// The longest context any model is served at.
    public static let maximumContext = 1_048_576
    public static let layers = 48
    public static let experts = 512
    public static let geometry: [String: Int] = [
        "hidden_size": 2_560, "num_hidden_layers": layers, "vocab_size": 248_320,
        "num_experts": experts, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640, "num_attention_heads": 24,
        "num_key_value_heads": 2, "head_dim": 256, "full_attention_interval": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
        "indexer_compress_ratio": 4, "indexer_budget": 2_048,
        "hc_count": 4, "hc_lowrank": 320, "heads_per_ngram": 8,
    ]

    /// The shape a config's text block describes, when the kernels are checked for it (`QwenShape.verified`). A pruned
    /// GGUF keeps fewer routed experts than its shape has: the engine keeps every id and never routes the others.
    public static func shape(text: [String: Any], ggufExperts: Bool) throws -> QwenShape {
        let given = try QwenShape(text: text)
        if QwenShape.verified.contains(where: { given.difference(from: $0) == nil }) { return given }
        if ggufExperts, given.experts >= given.expertsPerToken {
            for full in QwenShape.verified where full.experts > given.experts {
                if let widened = try? QwenShape(text: text, expertsOf: full.experts), widened.difference(from: full) == nil {
                    return widened
                }
            }
        }
        // Named against the nearest shape: the one with the same hidden size, else Flash.
        let nearest = QwenShape.verified.first { $0.hidden == given.hidden } ?? .flash
        throw EngineError(given.difference(from: nearest) ?? "its geometry differs", code: "model_incompatible")
    }
    /// Feature probe instead of a chip-name check. Refuses only what the kernels cannot do:
    /// Apple-silicon unified memory, SIMD-group matrices (Apple7, M1 and later) and 32 KiB
    /// threadgroup memory. Returns notes for `origami status` and the startup log.
    @discardableResult
    public static func validate(device: MTLDevice) throws -> [String] {
        guard device.hasUnifiedMemory, device.supportsFamily(.apple7), device.maxThreadgroupMemoryLength >= 32_768 else {
            throw EngineError(
                "\(device.name) is not supported: Origami needs an Apple-silicon GPU (M1 or later)", code: "device_unsupported")
        }
        var notes: [String] = []
        if !device.supportsFamily(.apple8) {
            notes.append("\(device.name): bfloat16 matrix kernels disabled (Apple8 or later needed); prefill is slower")
        }
        return notes
    }

    /// True when the bfloat16 SIMD-group matrix kernels are known to compile and run (M2 and later).
    public static func supportsBFloatMatrices(_ device: MTLDevice) -> Bool { device.supportsFamily(.apple8) }
}
