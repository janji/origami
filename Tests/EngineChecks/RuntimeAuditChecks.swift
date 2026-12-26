import Darwin
import Foundation
import Metal
import OrigamiEngine

private func auditRequire(_ value: @autoclosure () throws -> Bool, _ message: String) throws {
    if try !value() { throw EngineError("Runtime audit regression: " + message) }
}

/// The identity Origami 2.x gave a GGUF model (part names and sizes), which names the copies it made, is recomputed
/// exactly: the value here comes from 2.4.3's formula, computed outside Swift.
func earlierVersionIdentities() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-earlier-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    try Data("abcde".utf8).write(to: root.appendingPathComponent("m-00001-of-00002.gguf"))
    try Data("abc".utf8).write(to: root.appendingPathComponent("m-00002-of-00002.gguf"))
    try auditRequire(
        FamilySupport.earlierKey(folder: root, files: ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]) == "80a54b4b87b1dae2",
        "a 2.x GGUF key is not recognised")
}

/// Two folders of equal files are two models, a symlink to one is that one, and a file rewritten in place or replaced (its
/// size and modification time kept) makes a new identity.
func modelIncarnationsSeparateSameShapeWeights() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-identity-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let first = root.appendingPathComponent("normal")
    let second = root.appendingPathComponent("other")
    for folder in [first, second] { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true) }
    let file = "model.gguf"
    let original = Data(repeating: 0x17, count: 64)
    for folder in [first, second] {
        try original.write(to: folder.appendingPathComponent(file))
    }
    func key(_ folder: URL) -> String { FamilySupport.key(folder: folder, files: [file]) }
    let before = key(first)
    try auditRequire(before == key(first), "unchanged files changed identity")
    try auditRequire(before != key(second), "different local files aliased")
    let alias = root.appendingPathComponent("alias")
    try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: first)
    try auditRequire(before == key(alias), "symlink to the same checkpoint changed identity")

    // In-place replacement preserves byte count and restores mtime. ctime/file incarnation must invalidate reuse.
    let source = first.appendingPathComponent(file)
    let oldDate = try FileManager.default.attributesOfItem(atPath: source.path)[.modificationDate]!
    let writer = try FileHandle(forWritingTo: source)
    try writer.write(contentsOf: Data(repeating: 0x29, count: 64))
    try writer.synchronize()
    try writer.close()
    try FileManager.default.setAttributes([.modificationDate: oldDate], ofItemAtPath: source.path)
    try auditRequire(before != key(first), "same-size rewrite reused its identity")
    let changed = key(first)
    let replacement = first.appendingPathComponent("replacement")
    try original.write(to: replacement)
    guard rename(replacement.path, source.path) == 0 else { throw EngineError("Fixture replacement failed") }
    try FileManager.default.setAttributes([.modificationDate: oldDate], ofItemAtPath: source.path)
    try auditRequire(changed != key(first), "replacement file reused identity")
}

/// Tiny fake expert bytes and shared buffers only: no inference or GPU command execution.
func familyHotFallbackCountsActualSource() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "no Metal device") }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("origami-hot-fallback-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let weights = try FamilyWeights(gguf: GGUFSource(try expertFixtureGGUF(in: root)), device: device)
    let budget = UInt64(4 * (212_992 + 114_688))
    let maker = try FamilyExperts(weights: weights, budget: budget)
    let copy = try HotCopy.write(source: maker, keys: [4, 5, 6, 7], folder: root.appendingPathComponent("hot"), identity: "fixture")
    let control = try FamilyExperts(weights: weights, budget: budget)
    control.attach(copy)
    _ = try control.fetch(layer: 1, experts: [0, 1, 2, 3], decode: true)
    try auditRequire(control.counters.hotReads > 0, "fixture did not exercise hot reads")
    let writer = try FileHandle(forWritingTo: copy.payload)
    try writer.truncate(atOffset: 0)
    try writer.close()
    for ahead in [false, true] {
        let pool = try FamilyExperts(weights: weights, budget: budget)
        pool.attach(copy)
        if ahead {
            pool.readAhead(layer: 1, experts: [0, 1, 2, 3])
            pool.waitForReads()
        }
        let slots = try pool.fetch(layer: 1, experts: [0, 1, 2, 3], decode: !ahead)
        let per = GGUFQuantize.bytes(8, count: 256 * 256)
        for (expert, slot) in slots.enumerated() {
            for part in 0..<3 {
                let bytes = UnsafeRawBufferPointer(start: slot.buffer.contents() + slot.offsets[part], count: per)
                try auditRequire(bytes.allSatisfy { $0 == UInt8(50 + expert * 10 + part) }, "fallback corrupted a record")
            }
        }
        try auditRequire(pool.counters.hotReads == 0 && pool.counters.hotBytes == 0, "fallback counted successful hot bytes")
        try auditRequire(pool.counters.readBytes == 4 * 3 * per, "fallback lost logical bytes")
    }
}
