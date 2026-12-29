import Foundation
import OrigamiEngine

/// docs/models.md's format matrix, one safetensors class per row, from headers alone: what `model add` does with it
/// (converts, refused) and whether the conversion quantizes weights a second time (`lossy`, which `model add` names and
/// needs `--lossy` for). Qwen's safetensors, whatever their format, are refused naming the GGUF to download. The GGUF rows
/// are in `qwen_gguf_shape_verdict` and `model_family_geometry`.
func modelFormatMatrix() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Format matrix: " + what) } }
    func config(_ name: String) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(contentsOf: CheckFixtures.file("models/\(name)/config.json"))) as! [String: Any]
    }
    func spans(_ tensors: [String: String]) throws -> [String: TensorSpan] {
        let json = tensors.mapValues { ["file": "a.safetensors", "dtype": $0, "offset": 0, "length": 2, "shape": [1]] as [String: Any] }
        return try JSONDecoder().decode([String: TensorSpan].self, from: JSONSerialization.data(withJSONObject: json))
    }
    let native = try config("mlx-community-4bit")
    let bf16 = try config("official-bf16")
    var nvfp4 = bf16
    nvfp4["quantization_config"] = ["quant_method": "modelopt", "quant_algo": "NVFP4"]
    var glmBF16 = try config("glm-5.3-flash")
    glmBF16["quantization_config"] = nil
    var glmMLX = glmBF16
    glmMLX["quantization_config"] = ["bits": 4, "group_size": 64]
    var exl3 = try config("deepseek-v4.1-flash")
    exl3["quantization_config"] = ["quant_method": "exl3"]
    // (class, config, tensors, verdict, words the lossy line has; nil: not lossy)
    let rows: [(String, [String: Any], [String: String], CompatibilityReport.Verdict, String?)] = [
        ("Qwen MLX 4-bit", native, ["language_model.model.layers.0.self_attn.q_proj.weight": "U32"], .refused, nil),
        ("Qwen BF16", bf16, ["lm_head.weight": "BF16"], .refused, nil),
        ("Qwen NVFP4 (ModelOpt)", nvfp4, ["x": "F8_E4M3"], .refused, nil),
        ("GLM BF16", glmBF16, ["model.layers.0.mlp.experts.0.up_proj.weight": "BF16"], .converts, nil),
        (
            "GLM FP8", try config("glm-5.3-flash"), ["model.layers.0.mlp.experts.0.up_proj.weight": "F8_E4M3", "x": "F32"], .converts,
            "re-quantizes 1 FP8 E4M3 tensors"
        ),
        ("GLM MLX 4-bit", glmMLX, ["model.layers.0.mlp.experts.0.up_proj.weight": "U32"], .refused, nil),
        ("DeepSeek FP8", try config("deepseek-v4.1-flash"), ["x": "F8_E4M3"], .refused, nil),
        ("DeepSeek EXL3", exl3, ["x": "I16"], .refused, nil),
    ]
    for (what, checkpoint, tensors, verdict, lossy) in rows {
        let report = ModelCompatibility.check(config: checkpoint, headers: try spans(tensors), source: what)
        try require(report.verdict == verdict, "\(what) is \(report.verdict): \(report.reason)")
        if what.hasPrefix("Qwen") {
            try require(report.reason == ModelCompatibility.qwenNeedsGGUF && report.reason.contains("GGUF"), "\(what): \(report.reason)")
        }
        try require(
            lossy.map { report.lossy?.contains($0) ?? false } ?? (report.lossy == nil), "\(what) lossy: \(report.lossy ?? "none")")
        try require(
            (ModelCompatibility.lossLine(report) != nil) == (lossy != nil)
                && (ModelCompatibility.lossLine(report)?.hasSuffix("Measured cost: not measured.") ?? true),
            "\(what) line: \(ModelCompatibility.lossLine(report) ?? "none")")
    }
    // A model_type that is not text is missing: printing 513 lists nested 200 deep took 500 MB (a fuzz finding).
    var nested: Any = [Any]()
    for _ in 0..<200 { nested = [nested] }
    let odd = ModelCompatibility.check(config: ["model_type": Array(repeating: nested, count: 513)], headers: [:], source: "odd")
    try require(odd.verdict == .refused && odd.architecture == "missing", "a nested model_type: \(odd.architecture.prefix(80))")
}
