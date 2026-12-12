import Foundation
import OrigamiEngine

/// A qwen4exp GGUF header (metadata and tensor table only, the weights a virtual run of zeros) with Qwen4-35B-A3B's
/// numbers converts under its own name and yields `QwenShape.a3b35`; the config the converter writes for it passes
/// `ModelContract.validate` with that shape. Flash's numbers yield `.flash` and no name of their own, so a Flash GGUF's
/// conversion keeps the support folder's config untouched, also when its header lacks a number (`converter_gguf` checks the rest of that path). A header with
/// a number no verified shape has is refused by the search's verdict, naming the key.
func qwenGGUFShapeVerdict() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Qwen GGUF shape: " + what) } }
    func header(_ shape: QwenShape, name: String, change: [String: UInt32] = [:], drop: Set<String> = []) throws -> GGUFSource {
        var file = Data("GGUF".utf8)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { file.append(contentsOf: $0) } }
        func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { file.append(contentsOf: $0) } }
        func string(_ s: String) {
            u64(UInt64(s.utf8.count))
            file.append(contentsOf: s.utf8)
        }
        let scalars: [(String, Int)] = [
            ("block_count", shape.layers + 1), ("nextn_predict_layers", 1), ("context_length", shape.maximumContext),
            ("embedding_length", shape.hidden), ("attention.head_count", shape.heads), ("attention.head_count_kv", shape.kvHeads),
            ("attention.key_length", shape.headDim), ("expert_count", shape.experts), ("expert_used_count", shape.expertsPerToken),
            ("expert_feed_forward_length", shape.expertWidth), ("expert_shared_feed_forward_length", shape.sharedWidth),
            ("ssm.conv_kernel", shape.convKernel), ("ssm.state_size", shape.gdnKeyDim), ("ssm.group_count", shape.gdnKeyHeads),
            ("ssm.time_step_rank", shape.gdnValueHeads), ("ssm.inner_size", shape.gdnInner),
            ("full_attention_interval", shape.fullAttentionInterval), ("hyper_connection.count", shape.streams),
            ("hyper_connection.low_rank", shape.lowRank), ("attention.indexer.head_count", shape.indexerHeads),
            ("attention.indexer.key_length", shape.indexerHeadDim), ("attention.indexer.top_k", shape.indexerBudget),
            ("ple.heads_per_ngram", shape.headsPerNgram),
        ].filter { !drop.contains($0.0) }
        // (name, shape in PyTorch order, ggml type): the tensors the shape is read from.
        let tensors: [(String, [Int], UInt32)] = [
            ("token_embd.weight", [shape.vocab, shape.hidden], 8),
            ("per_layer_token_embd.weight", [shape.pleRows, shape.pleRowValues], 30),
            ("blk.3.indexer.k_proj.weight", [shape.indexerKVHeads * shape.indexerHeadDim, shape.hidden], 30),
        ]
        u32(3)
        u64(UInt64(tensors.count))
        u64(UInt64(scalars.count + 3))
        for (key, value) in [("general.architecture", "qwen4exp"), ("general.name", name)] {
            string(key)
            u32(8)
            string(value)
        }
        for (key, value) in scalars {
            string("qwen4exp." + key)
            u32(4)
            u32(change[key] ?? UInt32(value))
        }
        string("qwen4exp.attention.compress_ratios")
        u32(9)
        u32(4)
        u64(UInt64(shape.layers + 1))
        for layer in 0...shape.layers {
            u32(shape.layerTypes.indices.contains(layer) && shape.layerTypes[layer] == "linear_attention" ? 0 : 4)
        }
        var at: UInt64 = 0
        for (tensor, dims, type) in tensors {
            string(tensor)
            u32(UInt32(dims.count))
            dims.reversed().forEach { u64(UInt64($0)) }
            u32(type)
            u64(at)
            let bytes = type == 8 ? dims.reduce(1, *) / 32 * 34 : dims.reduce(1, *) * 2
            at += UInt64((bytes + 31) / 32 * 32)
        }
        file.append(Data(count: (32 - file.count % 32) % 32))
        return try GGUFSource(
            folder: CheckFixtures.scratch, parts: [("shape-\(name).gguf", FuzzVirtualBytes(data: file, tail: at) as any ByteSource)])
    }

    let a3b = try header(.a3b35, name: "Qwen4-35B-A3B")
    try require(try QwenShape(gguf: a3b) == .a3b35, "the 35B's header is not QwenShape.a3b35: \(try QwenShape(gguf: a3b))")
    let report = ModelCompatibility.check(gguf: a3b, source: "a3b")
    try require(
        report.verdict == .converts && report.family == .qwen && report.familyName == "Qwen4-35B-A3B",
        "the 35B's verdict is \(report.verdict.rawValue) (\(report.reason)) as \(report.familyName ?? "nothing")")

    let flash = try header(.flash, name: "Qwen3.8-Flash-Next")
    try require(try QwenShape(gguf: flash) == .flash, "Flash's header is not QwenShape.flash")
    let flashReport = ModelCompatibility.check(gguf: flash, source: "flash")
    try require(
        flashReport.verdict == .converts && flashReport.modelName == nil && flashReport.familyName == "Qwen3.8-Flash-Next",
        "Flash's verdict is \(flashReport.verdict.rawValue) as \(flashReport.familyName ?? "nothing")")
    // A number an older converter leaves out is the verified shape's of the same width and depth.
    let sparse = try header(.flash, name: "Sparse", drop: ["attention.indexer.top_k", "ple.heads_per_ngram", "ssm.conv_kernel"])
    try require(try QwenShape(gguf: sparse) == .flash, "a Flash header without three numbers is not QwenShape.flash")

    let other = ModelCompatibility.check(gguf: try header(.a3b35, name: "Other", change: ["expert_used_count": 6]), source: "other")
    try require(
        other.verdict == .refused && other.reason.contains("num_experts_per_tok is 6, expected 8"),
        "an unverified shape: \(other.verdict.rawValue), \(other.reason)")

    // The 35B's config as the converter writes it (Flash's support config with the GGUF's numbers, the n-gram table on
    // GGUF layer 1, a 4-bit group-32 override per table shard as the converter adds them).
    var support =
        try JSONSerialization.jsonObject(with: Data(contentsOf: CheckFixtures.file("models/official-bf16/config.json"))) as! [String: Any]
    var quantization: [String: Any] = ["group_size": 64, "bits": 4, "expert_format": "gguf"]
    for shard in 0..<QwenShape.a3b35.pleShards {
        quantization["model.layers.1.ple.ple_embedding.ngram_embedding.shard_\(shard)"] = ["group_size": 32, "bits": 4]
    }
    support["quantization"] = quantization
    let written = try JSONSerialization.data(
        withJSONObject: CheckpointConverter.shapeConfig(support, shape: .a3b35, pleLayers: [1]), options: [.sortedKeys])
    try require(try ModelContract.validate(config: written) == .ggufExperts, "the 35B's config is not a GGUF-experts layout")
    try require(try ModelContract.shape(config: written) == .a3b35, "the 35B's config reads as another shape")
}

/// The hot copy's reserve (`hot_copy_free`): 5% of the drive, at least 5 GB and at most 20 GB (unchanged from 400 GB up);
/// a stated size wins on every drive; a folder's drive is measured through its nearest existing folder.
func hotCopyFreeReserve() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Hot copy reserve: " + what) } }
    defer { HotCopyKeeper.keepFreeSetting = nil }
    HotCopyKeeper.keepFreeSetting = nil
    let gb: UInt64 = 1_000_000_000
    for (drive, keep) in [(50 * gb, 5 * gb), (100 * gb, 5 * gb), (200 * gb, 10 * gb), (400 * gb, 20 * gb), (4_000 * gb, 20 * gb)] {
        try require(HotCopyKeeper.keepFree(capacity: drive) == keep, "\(drive) bytes keep \(HotCopyKeeper.keepFree(capacity: drive))")
    }
    let missing = CheckFixtures.scratch.appendingPathComponent("not-made-\(UUID().uuidString)/copy", isDirectory: true)
    try require(
        (5 * gb...20 * gb).contains(HotCopyKeeper.keepFree(missing)), "a folder not made yet keeps \(HotCopyKeeper.keepFree(missing))")
    HotCopyKeeper.keepFreeSetting = 7 * gb
    try require(
        HotCopyKeeper.keepFree(capacity: 4_000 * gb) == 7 * gb && HotCopyKeeper.keepFree(missing) == 7 * gb
            && HotCopyKeeper.keepFree == 7 * gb,
        "hot_copy_free 7 GB is not kept everywhere")
}
