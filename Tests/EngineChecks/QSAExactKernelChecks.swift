import Foundation
import OrigamiEngine

/// `qsa_exact_kernels` defaults to false, is a boolean, and is
/// accepted on the 8K and 32K fixture configurations.
func qsaExactKernelsConfiguration() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("qsa-exact-kernels-config-" + UUID().uuidString + ".json")
    defer { try? FileManager.default.removeItem(at: url) }
    func load(_ object: [String: Any]) throws -> RuntimeConfiguration {
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        return try RuntimeConfiguration.load(url)
    }
    func refused(_ object: [String: Any], _ fragment: String) throws -> Bool {
        do { _ = try load(object) } catch let error as EngineError { return error.description.contains(fragment) }
        return false
    }
    let minimal: [String: Any] = ["schema": "origami-config-v1", "profile": "exact"]
    guard try !load(minimal).qsaExactKernels else { throw EngineError("qsa_exact_kernels is not default-off") }
    for context in [8192, 32768] {
        let source = CheckFixtures.file("config/exact-per-layer-\(context).json")
        var object = try JSONSerialization.jsonObject(with: Data(contentsOf: source)) as! [String: Any]
        var execution = object["execution"] as! [String: Any]
        guard try !load(object).qsaExactKernels else {
            throw EngineError("qsa_exact_kernels is not default-off on the per-layer configuration")
        }
        execution["qsa_exact_kernels"] = true
        object["execution"] = execution
        guard try load(object).qsaExactKernels else { throw EngineError("qsa_exact_kernels flag was lost") }
        for value in [1, "true"] as [Any] {
            var candidate = object
            var changed = execution
            changed["qsa_exact_kernels"] = value
            candidate["execution"] = changed
            guard try refused(candidate, "boolean") else { throw EngineError("Non-boolean qsa_exact_kernels was accepted") }
        }
        execution["qsa_exact_kernels"] = false
        object["execution"] = execution
        guard try !load(object).qsaExactKernels else { throw EngineError("qsa_exact_kernels false was not honoured") }
    }
}
