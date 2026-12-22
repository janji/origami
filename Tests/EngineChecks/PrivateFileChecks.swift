import Darwin
import Foundation
import OrigamiEngine

/// `StateFile.replacePrivate`, which writes the settings file and the service's plist (either may hold a key): a new file
/// and a replaced 0644 one end 0600; a link stays a link and the file it names is replaced; a link that leads nowhere is
/// an error and stays; no staging file is left.
func privateFileReplacedThroughLink() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("private-file-\(UUID().uuidString)")
    let real = root.appendingPathComponent("real")
    let linked = root.appendingPathComponent("linked")
    for folder in [real, linked] { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true) }
    defer { try? FileManager.default.removeItem(at: root) }
    func mode(_ url: URL) -> mode_t {
        var info = stat()
        return stat(url.path, &info) == 0 ? info.st_mode & 0o777 : 0
    }
    let file = real.appendingPathComponent("config.json")
    let link = linked.appendingPathComponent("config.json")
    try StateFile.replacePrivate(file, with: Data("one".utf8))
    guard mode(file) == 0o600 else { throw EngineError("a new private file has mode \(String(mode(file), radix: 8))") }
    chmod(file.path, 0o644)
    try FileManager.default.createSymbolicLink(at: link, withDestinationURL: file)
    try StateFile.replacePrivate(link, with: Data("two".utf8))
    guard try FileManager.default.destinationOfSymbolicLink(atPath: link.path) == file.path, try Data(contentsOf: file) == Data("two".utf8),
        mode(file) == 0o600
    else { throw EngineError("a linked private file was not replaced through its link") }
    let dangling = linked.appendingPathComponent("gone.json")
    try FileManager.default.createSymbolicLink(at: dangling, withDestinationURL: real.appendingPathComponent("nowhere/config.json"))
    guard (try? StateFile.replacePrivate(dangling, with: Data("three".utf8))) == nil,
        (try? FileManager.default.destinationOfSymbolicLink(atPath: dangling.path)) != nil
    else { throw EngineError("a link that leads nowhere was replaced") }
    let left = try FileManager.default.contentsOfDirectory(atPath: real.path) + FileManager.default.contentsOfDirectory(atPath: linked.path)
    guard left.sorted() == ["config.json", "config.json", "gone.json"] else { throw EngineError("staging files left: \(left)") }
}
