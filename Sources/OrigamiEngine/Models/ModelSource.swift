import Foundation

/// One tensor's bytes inside a safetensors shard.
public struct TensorSpan: Decodable, Sendable, Equatable {
    public let file, dtype: String
    public let offset, length: Int64
    public let shape: [Int]
}

/// Safetensors headers, read without the weights.
public enum ModelSource {
    /// Bytes per element of the safetensors dtypes with a fixed width; a tensor of another dtype is not size-checked.
    static let dtypeBytes = [
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
        "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
    ]
    /// A model's config written as JSON again. Foundation reads a number beyond a double's range (`1e400`) as infinity
    /// and raises an uncatchable exception writing it, so such a config is refused here.
    package static func configJSON(_ config: [String: Any], options: JSONSerialization.WritingOptions = []) throws -> Data {
        guard JSONSerialization.isValidJSONObject(config) else {
            throw EngineError("config.json holds a number out of range", code: "model_incompatible")
        }
        return try JSONSerialization.data(withJSONObject: config, options: options)
    }

    /// The element count of `shape`; nil for a negative dimension or a count that overflows.
    static func elementCount(_ shape: [Int]) -> Int? {
        var count = 1
        for dimension in shape {
            let (product, overflow) = count.multipliedReportingOverflow(by: dimension)
            guard dimension >= 0, !overflow else { return nil }
            count = product
        }
        return count
    }

    /// Parses one safetensors header: 8-byte little-endian length, then a JSON table of byte ranges. The file is
    /// measured here (through a symlink, as in a Hugging Face cache); every tensor must lie inside it, and one of a
    /// fixed-width dtype must fill exactly its shape, so readers can size buffers from the shape.
    package static func header(of url: URL, file: String) throws -> [String: TensorSpan] {
        try header(of: try LocalBytes(url), file: file)
    }

    /// The same from any byte source (a Hugging Face file by HTTP range): two reads, no weights.
    package static func header(of source: any ByteSource, file: String) throws -> [String: TensorSpan] {
        let size = source.size
        guard size >= 8, case let prefix = try source.read(at: 0, count: 8), prefix.count == 8 else {
            throw EngineError("\(file) is not a safetensors file", code: "model_incompatible")
        }
        let length = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length > 0, length <= 64 * 1024 * 1024, length <= size - 8,
            case let json = try source.read(at: 8, count: Int(length)), json.count == Int(length),
            let table = (try? JSONSerialization.jsonObject(with: json)) as? [String: Any]
        else {
            throw EngineError("\(file) has an invalid safetensors header", code: "model_incompatible")
        }
        let base = Int64(8 + length)
        let end = Int64(size)
        var spans: [String: TensorSpan] = [:]
        for (name, value) in table where name != "__metadata__" {
            guard let entry = value as? [String: Any], let dtype = entry["dtype"] as? String,
                let shape = entry["shape"] as? [Int], let elements = elementCount(shape),
                let offsets = entry["data_offsets"] as? [Int64],
                offsets.count == 2, offsets[0] >= 0, offsets[1] >= offsets[0], offsets[1] <= end - base,
                dtypeBytes[dtype].map({ elements.multipliedReportingOverflow(by: $0) == (Int(offsets[1] - offsets[0]), false) }) ?? true
            else {
                throw EngineError("\(file): invalid tensor entry \(name)", code: "model_incompatible")
            }
            spans[name] = TensorSpan(
                file: file, dtype: dtype, offset: base + offsets[0],
                length: offsets[1] - offsets[0], shape: shape)
        }
        // No two tensors may share bytes, as the safetensors format requires.
        let ordered = spans.filter { $0.value.length > 0 }.sorted { $0.value.offset < $1.value.offset }
        for (a, b) in zip(ordered, ordered.dropFirst()) where a.value.offset + a.value.length > b.value.offset {
            throw EngineError("\(file): tensors \(a.key) and \(b.key) overlap", code: "model_incompatible")
        }
        return spans
    }
}
