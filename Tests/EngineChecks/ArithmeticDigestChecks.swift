import CryptoKit
import Foundation
import OrigamiEngine

/// `ArithmeticDigest` against the source tree: the checked-in value must be the digest of its sources now.
func arithmeticDigestChecks() -> [(String, () throws -> Void)] {
    [("arithmetic_digest_current", arithmeticDigestCurrent)]
}

/// `scripts/arithmetic-digest.py`'s digest for the tree at `root`: every .swift, .metal, .c and .h file under an included
/// path and not under an excluded one, in byte order of its path, as path, NUL, hex SHA-256 of its bytes, newline.
func arithmeticDigest(root: URL) throws -> String {
    var files = Set<String>()
    for entry in ArithmeticDigest.included {
        let url = root.appendingPathComponent(entry)
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &directory) else { continue }
        guard directory.boolValue else {
            files.insert(entry)
            continue
        }
        let base = url.resolvingSymlinksInPath().path
        for case let file as URL in FileManager.default.enumerator(at: url, includingPropertiesForKeys: nil) ?? .init()
        where [".swift", ".metal", ".c", ".h"].contains(where: file.lastPathComponent.hasSuffix) {
            files.insert(entry + file.resolvingSymlinksInPath().path.dropFirst(base.count + 1))
        }
    }
    func under(_ file: String, _ prefix: String) -> Bool { file == prefix || file.hasPrefix(prefix) }
    var total = SHA256()
    for file in files.sorted() where !ArithmeticDigest.excluded.contains(where: { under(file, $0) }) {
        let bytes = try Data(contentsOf: root.appendingPathComponent(file))
        let line = file + "\0" + SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined() + "\n"
        total.update(data: Data(line.utf8))
    }
    return total.finalize().map { String(format: "%02x", $0) }.joined()
}

/// Recomputed from the sources (`#filePath`; skipped where they are not there), the digest is the checked-in one. On a copy
/// of the covered sources plus a Serving file and a command-line file: changing either of those leaves it as it was; a
/// kernel file, the GGUF parser or a core file moves it.
private func arithmeticDigestCurrent() throws {
    let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let script = root.appendingPathComponent("scripts/arithmetic-digest.py")
    guard FileManager.default.fileExists(atPath: script.path),
        FileManager.default.fileExists(atPath: root.appendingPathComponent("Sources/OrigamiEngine/Family").path)
    else { throw FixtureUnavailable(description: "the sources are not at \(root.path)") }
    let current = try arithmeticDigest(root: root)
    guard ArithmeticDigest.all == [.family], current == ArithmeticDigest.family.value else {
        throw EngineError(
            "ArithmeticDigest.family is stale (\(ArithmeticDigest.family.value.prefix(12)), the sources give \(current.prefix(12))): "
                + "run python3 -B scripts/arithmetic-digest.py, and rebuild")
    }
    let copy = FileManager.default.temporaryDirectory.appendingPathComponent("origami-digest-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: copy) }
    let outside = ["Sources/OrigamiEngine/Serving/LocalHTTPServer.swift", "Sources/origami/Commands.swift"]
    for entry in ArithmeticDigest.included + outside {
        let target = copy.appendingPathComponent(entry)
        try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: root.appendingPathComponent(entry), to: target)
    }
    func append(_ file: String) throws {
        let handle = try FileHandle(forWritingTo: copy.appendingPathComponent(file))
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("\n// changed\n".utf8))
        try handle.close()
    }
    guard try arithmeticDigest(root: copy) == current else { throw EngineError("A copy of the sources gives another digest") }
    for file in outside { try append(file) }
    guard try arithmeticDigest(root: copy) == current else {
        throw EngineError("Changing Serving or the command-line tool changed the digest")
    }
    var before = current
    for file in ["Family/FamilyKernels.swift", "Family/QwenFamilyKernels.swift", "Formats/GGUF.swift", "Core/BF16.swift"] {
        try append("Sources/OrigamiEngine/" + file)
        let now = try arithmeticDigest(root: copy)
        guard now != before else { throw EngineError("Changing \(file) left the digest as it was") }
        before = now
    }
}
