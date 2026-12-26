import Foundation
import Metal
import OrigamiEngine

// Model files are untrusted input: each malformed header must be refused with `model_incompatible`, never trap,
// over-read or allocate what the file cannot hold. The cases are written to a scratch folder.

/// The body must throw an `EngineError` with `code` whose message contains `fragment`.
private func refuses(_ what: String, _ fragment: String, code: String = "model_incompatible", _ body: () throws -> Void) throws {
    do { try body() } catch let error as EngineError where error.code == code && error.description.contains(fragment) { return } catch {
        throw EngineError("\(what): expected a \(code) error naming \"\(fragment)\", got \(error)")
    }
    throw EngineError("\(what) was accepted")
}
private func demand(_ value: Bool, _ message: String) throws { if !value { throw EngineError(message) } }

private struct Bytes {
    var data = Data()
    mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    mutating func string(_ s: String) {
        u64(UInt64(s.utf8.count))
        data.append(contentsOf: s.utf8)
    }
    mutating func kv(_ key: String, u32 value: UInt32) {
        string(key)
        u32(4)
        u32(value)
    }
    mutating func kv(_ key: String, string value: String) {
        string(key)
        u32(8)
        string(value)
    }
    /// `shape` in PyTorch order; GGUF lists the fastest dimension first.
    mutating func tensor(_ name: String, _ shape: [UInt64], type: UInt32 = 0, offset: UInt64 = 0) {
        string(name)
        u32(UInt32(shape.count))
        shape.reversed().forEach { u64($0) }
        u32(type)
        u64(offset)
    }
}

/// A GGUF v3 file: the counts, what `write` adds (metadata, then tensor infos), padding to 32 bytes and `body`.
private func gguf(tensors: UInt64, kvs: UInt64, version: UInt32 = 3, body: Data = Data(), _ write: (inout Bytes) -> Void = { _ in }) -> Data
{
    var b = Bytes(data: Data("GGUF".utf8))
    b.u32(version)
    b.u64(tensors)
    b.u64(kvs)
    write(&b)
    b.data.append(Data(count: (32 - b.data.count % 32) % 32))
    b.data.append(body)
    return b.data
}

/// A safetensors file: the length prefix (the header's own unless given), the header and `body`.
private func safetensors(_ header: String, length: UInt64? = nil, body: Data = Data()) -> Data {
    var b = Bytes()
    b.u64(length ?? UInt64(header.utf8.count))
    b.data.append(contentsOf: header.utf8)
    b.data.append(body)
    return b.data
}

/// Safetensors headers S1–S18 (`ModelSource.header`).
func malformedSafetensorsHeaders() throws {
    let root = CheckFixtures.scratch.appendingPathComponent("malformed-st-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    func parse(_ name: String, _ data: Data) throws -> [String: TensorSpan] {
        let url = root.appendingPathComponent(name + ".safetensors")
        try data.write(to: url)
        return try ModelSource.header(of: url, file: name)
    }
    func entry(_ value: String) -> String { "{\"t\":\(value)}" }
    let invalidHeader = "invalid safetensors header"
    let invalidEntry = "invalid tensor entry t"
    try refuses("S1", "is not a safetensors file") { _ = try parse("s1", Data([0, 0, 0, 0])) }
    try refuses("S2", invalidHeader) { _ = try parse("s2", safetensors("{}", length: 0)) }
    try refuses("S3", invalidHeader) { _ = try parse("s3", safetensors("{}", length: .max)) }
    // S4: a header longer than the 64 MiB cap in a (sparse) file large enough to hold it.
    let big = root.appendingPathComponent("s4.safetensors")
    try safetensors("{}", length: 65 << 20).write(to: big)
    let handle = try FileHandle(forWritingTo: big)
    try handle.truncate(atOffset: 70 << 20)
    try handle.close()
    try refuses("S4", invalidHeader) { _ = try ModelSource.header(of: big, file: "s4") }
    try refuses("S5", invalidHeader) { _ = try parse("s5", safetensors("[1,2]")) }
    try refuses("S6", invalidHeader) { _ = try parse("s6", safetensors("{\"a\":")) }
    let cases: [(String, String, Data)] = [
        ("S7", "{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,9223372036854775807]}", Data(count: 4)),
        ("S8", "{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[10,5]}", Data(count: 16)),
        ("S9", "{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[-8,0]}", Data(count: 16)),
        ("S10", "{\"dtype\":\"BF16\",\"shape\":[2048],\"data_offsets\":[0,4096]}", Data(count: 60)),
        ("S11", "{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0.5,4]}", Data(count: 16)),
        ("S12", "{\"dtype\":\"BF16\",\"shape\":[-1,4],\"data_offsets\":[0,8]}", Data(count: 16)),
        ("S13", "{\"dtype\":\"BF16\",\"shape\":[1099511627776,1099511627776],\"data_offsets\":[0,2]}", Data(count: 16)),
        ("S14", "{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,30]}", Data(count: 32)),
        ("S15", "{\"shape\":[2],\"data_offsets\":[0,4]}", Data(count: 16)),
        ("S15b", "{\"dtype\":3,\"shape\":[2],\"data_offsets\":[0,4]}", Data(count: 16)),
    ]
    for (label, value, body) in cases {
        try refuses(label, invalidEntry) { _ = try parse(label, safetensors(entry(value), body: body)) }
    }
    // S20 (found by the fuzzer): two tensors sharing bytes.
    try refuses("S20", "tensors a and b overlap") {
        _ = try parse(
            "s20",
            safetensors(
                "{\"a\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]},\"b\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[4,12]}}",
                body: Data(count: 12)))
    }
    // S16: metadata of any form is ignored; a well-formed tensor of a dtype without a fixed width is not size-checked.
    let s16 = try parse(
        "s16",
        safetensors(
            "{\"__metadata__\":\"x\",\"t\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]},"
                + "\"u\":{\"dtype\":\"F4\",\"shape\":[3],\"data_offsets\":[8,10]}}", body: Data(count: 10)))
    try demand(s16.count == 2 && s16["t"]?.length == 8 && s16["t"]?.shape == [2, 2], "S16: \(s16)")
    // S18: a shard that is a relative symlink (a Hugging Face cache snapshot) is measured through the link.
    try FileManager.default.createDirectory(at: root.appendingPathComponent("blobs"), withIntermediateDirectories: true)
    try safetensors("{\"t\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[0,256]}}", body: Data(count: 256))
        .write(to: root.appendingPathComponent("blobs/abc"))
    let link = root.appendingPathComponent("s18.safetensors")
    try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: "blobs/abc")
    try demand(try ModelSource.header(of: link, file: "s18")["t"]?.length == 256, "S18: a symlinked shard was not read through the link")

    // S19 (found by the fuzzer): a config number beyond a double's range (-1e400) is read as -infinity, which Foundation's JSON
    // writer raised an uncatchable exception on.
    let infinite = try JSONSerialization.jsonObject(with: Data(#"{"model_type":"qwen4_exp","rope_theta":-1e400}"#.utf8)) as! [String: Any]
    try refuses("S19", "number out of range") { _ = try ModelSource.configJSON(infinite) }
}

/// GGUF headers G1–G17 (`GGUFSource`).
func malformedGGUFHeaders() throws {
    let root = CheckFixtures.scratch.appendingPathComponent("malformed-gguf-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    func read(_ name: String, _ data: Data) throws -> GGUFSource {
        let url = root.appendingPathComponent(name + ".gguf")
        try data.write(to: url)
        return try GGUFSource(url)
    }
    var magic = gguf(tensors: 0, kvs: 0)
    magic[3] = UInt8(ascii: "X")
    try refuses("G1", "is not a GGUF file") { _ = try read("g1", magic) }
    try refuses("G2", "GGUF version 1") { _ = try read("g2a", gguf(tensors: 0, kvs: 0, version: 1)) }
    try refuses("G2", "GGUF version 4") { _ = try read("g2b", gguf(tensors: 0, kvs: 0, version: 4)) }
    try refuses("G3", "ends early") { _ = try read("g3", Data(gguf(tensors: 1, kvs: 0).prefix(24))) }
    try refuses("G4", "claims 0 tensors and 9223372036854775808 metadata keys") {
        _ = try read("g4", Data(gguf(tensors: 0, kvs: 1 << 63).prefix(24)))
    }
    // G21 (found by the fuzzer): a corrupt count over a large file walked its weights as empty keys for seconds.
    try refuses("G21", "claims 2097152 tensors") { _ = try read("g21", gguf(tensors: 1 << 21, kvs: 0, body: Data(count: 4096))) }
    try refuses("G5", "string of") {
        _ = try read(
            "g5",
            gguf(tensors: 0, kvs: 1) {
                $0.u64(512 << 20)
                $0.data.append(Data(count: 60))
            })
    }
    try refuses("G6", "metadata type 13 is unknown") {
        _ = try read(
            "g6",
            gguf(tensors: 0, kvs: 1) {
                $0.string("k")
                $0.u32(13)
            })
    }
    try refuses("G7", "nested arrays") {
        _ = try read(
            "g7",
            gguf(tensors: 0, kvs: 1) { b in
                b.string("k")
                b.u32(9)
                for _ in 0..<100_000 {
                    b.u32(9)
                    b.u64(1)
                }
            })
    }
    try refuses("G8", "array larger than the file") {
        _ = try read(
            "g8",
            gguf(tensors: 0, kvs: 1) {
                $0.string("k")
                $0.u32(9)
                $0.u32(10)
                $0.u64(1 << 62)
            })
    }
    try refuses("G9", "has 4294967295 dimensions") {
        _ = try read(
            "g9",
            gguf(tensors: 1, kvs: 0) {
                $0.string("t")
                $0.u32(.max)
                $0.u64(1)
            })
    }
    try refuses("G10", "dimension too large") { _ = try read("g10", gguf(tensors: 1, kvs: 0) { $0.tensor("t", [1 << 63]) }) }
    try refuses("G11", "too many elements") { _ = try read("g11", gguf(tensors: 1, kvs: 0) { $0.tensor("t", [1 << 32, 1 << 32]) }) }
    for (label, write) in [
        ("u32 0", { (b: inout Bytes) in b.kv("general.alignment", u32: 0) }),
        (
            "i32 -1",
            { (b: inout Bytes) in
                b.string("general.alignment")
                b.u32(5)
                b.u32(UInt32(bitPattern: -1))
            }
        ),
        ("u32 3", { (b: inout Bytes) in b.kv("general.alignment", u32: 3) }),
    ] {
        try refuses("G12 \(label)", "is not a power of two") { _ = try read("g12", gguf(tensors: 0, kvs: 1, write)) }
    }
    try refuses("G13", "lies past the end of the file") {
        _ = try read("g13", gguf(tensors: 1, kvs: 0, body: Data(count: 64)) { $0.tensor("t", [4], offset: .max - 15) })
    }
    // G18–G20 (found by `engine-checks --fuzz gguf`): tensors that share bytes, a name listed twice (the second silently
    // replaced the first) and an offset off the alignment are refused, as ggml refuses them.
    try refuses("G18", "tensors a and b overlap") {
        _ = try read(
            "g18",
            gguf(tensors: 2, kvs: 0, body: Data(count: 128)) {
                $0.tensor("a", [16])
                $0.tensor("b", [16], offset: 32)
            })
    }
    try refuses("G19", "tensor a is listed twice") {
        _ = try read(
            "g19",
            gguf(tensors: 2, kvs: 0, body: Data(count: 128)) {
                $0.tensor("a", [16])
                $0.tensor("a", [16], offset: 64)
            })
    }
    try refuses("G20", "a starts at 4, not a multiple of 32") {
        _ = try read("g20", gguf(tensors: 1, kvs: 0, body: Data(count: 128)) { $0.tensor("a", [16], offset: 4) })
    }
    // G22 (found by the fuzzer): a 6 MB tensor name over a large file took seconds in every reader of names.
    try refuses("G22", "GGUF string of 257 bytes") {
        _ = try read("g22", gguf(tensors: 1, kvs: 0, body: Data(count: 64)) { $0.tensor(String(repeating: "a", count: 257), [16]) })
    }
    // G14: a K-quant row of 640 values is 2.5 blocks of 256.
    try refuses("G14", "rows of 640 values, not whole Q4_K blocks of 256") {
        _ = try read("g14", gguf(tensors: 1, kvs: 0, body: Data(count: 5 * 144)) { $0.tensor("t", [2, 640], type: 12) })
    }
    // G15: an unknown type is kept as it is and named by the compatibility check.
    let g15 = try read(
        "g15",
        gguf(tensors: 1, kvs: 1, body: Data(count: 32)) {
            $0.kv("general.architecture", string: "qwen4exp")
            $0.tensor("t", [4], type: 99)
        })
    try demand(g15.tensors["t"]?.type == 99, "G15: \(String(describing: g15.tensors["t"]))")
    // G16: a split set with a part missing.
    let split = root.appendingPathComponent("split", isDirectory: true)
    try FileManager.default.createDirectory(at: split, withIntermediateDirectories: true)
    for part in 1...2 {
        try gguf(tensors: 0, kvs: 1) { $0.kv("split.count", u32: 3) }.write(to: split.appendingPathComponent("m-0000\(part)-of-00003.gguf"))
    }
    try refuses("G16", "has 2 of its 3 parts") { _ = try GGUFSource(split.appendingPathComponent("m-00001-of-00003.gguf")) }

}

/// A folder whose chat template lives only in tokenizer_config.json loads with that template, under the same identity
/// as a folder holding it in chat_template.jinja; a folder with neither is refused.
func tokenizerTemplateFallback() throws {
    let fm = FileManager.default
    let root = CheckFixtures.scratch.appendingPathComponent("tokenizer-template-\(UUID().uuidString)", isDirectory: true)
    defer { try? fm.removeItem(at: root) }
    let template = "{{ messages[0]['content'] }}"
    let tokenizer =
        [
            "model": ["type": "BPE", "vocab": ["s": 0, "y": 1, "t": 2, "e": 3, "m": 4, "sy": 5], "merges": [["s", "y"]]],
            "added_tokens": [],
        ] as [String: Any]
    func folder(_ name: String, config: [String: Any], jinja: Bool) throws -> URL {
        let url = root.appendingPathComponent(name, isDirectory: true)
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: tokenizer, options: [.sortedKeys]).write(
            to: url.appendingPathComponent("tokenizer.json"))
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]).write(
            to: url.appendingPathComponent("tokenizer_config.json"))
        if jinja { try Data(template.utf8).write(to: url.appendingPathComponent("chat_template.jinja")) }
        return url
    }
    final class Outcome: @unchecked Sendable { var value: Result<TokenizerStack, Error>? }
    func load(_ url: URL) throws -> TokenizerStack {
        let outcome = Outcome()
        let done = DispatchSemaphore(value: 0)
        Task {
            do { outcome.value = .success(try await TokenizerStack(modelDirectory: url)) } catch { outcome.value = .failure(error) }
            done.signal()
        }
        done.wait()
        return try outcome.value!.get()
    }
    let config: [String: Any] = ["tokenizer_class": "Qwen2Tokenizer", "chat_template": template]
    let embedded = try load(folder("embedded", config: config, jinja: false))
    let file = try load(folder("file", config: config, jinja: true))
    let messages: [[String: TemplateValue]] = [["role": .string("user"), "content": .string("system")]]
    try demand(embedded.identity == file.identity, "The embedded template changed the tokenizer identity")
    try demand(
        try embedded.encodeChat(messages: messages) == file.encodeChat(messages: messages)
            && embedded.encodeChat(messages: messages) == embedded.encode("system"), "The embedded template renders differently")
    try refuses("No template anywhere", "lacks chat_template.jinja", code: "model_incomplete") {
        _ = try load(folder("none", config: ["tokenizer_class": "Qwen2Tokenizer"], jinja: false))
    }
}
