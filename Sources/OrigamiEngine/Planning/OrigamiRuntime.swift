import CryptoKit
import Foundation

/// The running build's identity.
public enum OrigamiRuntime {
    /// The running binary's digest: the builds a saved-prompt folder's canary lists (`PromptCanary`).
    package static func executableDigest() throws -> String {
        guard let url = Bundle.main.executableURL else { return "unknown-build" }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while let data = try handle.read(upToCount: 4 * 1024 * 1024), !data.isEmpty { hash.update(data: data) }
        return hex(hash.finalize())
    }
    package static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
