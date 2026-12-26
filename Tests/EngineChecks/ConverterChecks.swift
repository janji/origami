import Foundation
import OrigamiEngine
import OrigamiEngineChecks

/// GGUF: every ggml type Origami reads decodes bit for bit as llama.cpp's gguf-py does (random raw blocks and
/// gguf-py's floats in the fixture), and the types it does not read are named, not guessed.
func ggufDequantize() throws {
    let fixture = try JSONSerialization.jsonObject(with: Data(contentsOf: CheckFixtures.file("gguf/dequantize.json"))) as! [String: Any]
    var checked: [String] = []
    for entry in fixture["types"] as! [[String: Any]] {
        let type = entry["type"] as! Int
        let name = entry["name"] as! String
        let hex = entry["hex"] as! String
        let expected = (entry["expected"] as! [NSNumber]).map(\.uint32Value)
        var raw = [UInt8]()
        var index = hex.startIndex
        while index < hex.endIndex {
            let next = hex.index(index, offsetBy: 2)
            raw.append(UInt8(hex[index..<next], radix: 16)!)
            index = next
        }
        var values = [Float](repeating: .nan, count: expected.count)
        raw.withUnsafeBytes { source in
            values.withUnsafeMutableBufferPointer {
                GGUFQuant.dequantize(source.baseAddress!, type: type, count: expected.count, into: $0.baseAddress!)
            }
        }
        if let wrong = values.indices.first(where: { values[$0].bitPattern != expected[$0] }) {
            throw EngineError("GGUF \(name) value \(wrong): \(values[wrong]) where gguf-py gives \(Float(bitPattern: expected[wrong]))")
        }
        guard GGUFQuant.readable.contains(type), GGUFQuant.name(type) == name else {
            throw EngineError("GGUF \(name) is not listed as readable")
        }
        checked.append(name)
    }
    guard checked.count == GGUFQuant.readable.count, !GGUFQuant.readable.contains(34), GGUFQuant.name(21) == "IQ3_S" else {
        throw EngineError("GGUF types checked \(checked) against readable \(GGUFQuant.readable.sorted())")
    }
}
