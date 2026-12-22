import Foundation
import OrigamiEngine
import OrigamiEngineChecks

// `hc_decode_fusion` is default-off and boolean; the exactness check lives in HCDecodeFusionSelfChecks.

func hcDecodeFusionConfiguration() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("origami-hc-decode-fusion-" + UUID().uuidString + ".json")
    defer { try? FileManager.default.removeItem(at: url) }
    func load(_ execution: [String: Any]) throws -> RuntimeConfiguration {
        try JSONSerialization.data(withJSONObject: ["schema": "origami-config-v1", "profile": "exact", "execution": execution]).write(
            to: url)
        return try RuntimeConfiguration.load(url)
    }
    func reject(_ execution: [String: Any], _ label: String) throws {
        do { _ = try load(execution) } catch is EngineError { return }
        throw EngineError("hc_decode_fusion accepted an invalid configuration: " + label)
    }
    guard try !load([:]).hcDecodeFusion else { throw EngineError("hc_decode_fusion is not default-off") }
    guard try !load(["hc_decode_fusion": false]).hcDecodeFusion, try load(["hc_decode_fusion": true]).hcDecodeFusion else {
        throw EngineError("hc_decode_fusion selection ignored")
    }
    for value in [1, "true"] as [Any] { try reject(["hc_decode_fusion": value], "non-boolean") }
}
