import Darwin
import Foundation

/// One slot folder of the prompt cache: its writers' lock and the leftovers of a killed one. `FamilyStateFile` writes the
/// saved state inside it.
public final class PersistentCheckpointStore {
    public let directory: URL

    init(directory: URL) throws {
        self.directory = directory.standardizedFileURL.resolvingSymlinksInPath()
        try FileManager.default.createDirectory(
            at: self.directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    }

    package func withStoreLock<T>(_ body: () throws -> T) throws -> T {
        let url = directory.appendingPathComponent(".checkpoint.lock")
        let fd = url.withUnsafeFileSystemRepresentation { Darwin.open($0!, O_RDWR | O_CREAT | O_NOFOLLOW, 0o600) }
        guard fd >= 0 else { throw EngineError("Checkpoint lock open failed: errno=\(errno)") }
        defer { Darwin.close(fd) }
        while flock(fd, LOCK_EX) != 0 { if errno != EINTR { throw EngineError("Checkpoint store lock failed") } }
        defer { flock(fd, LOCK_UN) }
        return try body()
    }
    /// Store lock held. The flock serializes writers, so every staging file is a killed
    /// writer's leftover that would otherwise hold old+staged quota forever. Only regular
    /// files go; lstat/unlink never follow a symlink.
    func removeLeftoverStaging() throws {
        for name in try FileManager.default.contentsOfDirectory(atPath: directory.path)
        where name.hasPrefix(".checkpoint-") && name.hasSuffix(".tmp") || name == ".state.bin.staging" || name == ".state.json.staging" {
            let path = directory.appendingPathComponent(name)
            var info = stat()
            guard path.withUnsafeFileSystemRepresentation({ lstat($0!, &info) }) == 0 else { continue }
            guard (info.st_mode & S_IFMT) == S_IFREG else {
                // Family staging names are fixed and would be opened by the next writer. Never leave a symlink
                // there for createFile/FileHandle to follow; an unexpected object requires explicit repair.
                if name == ".state.bin.staging" || name == ".state.json.staging" {
                    throw EngineError("Unexpected family checkpoint staging file type", code: "storage_unavailable")
                }
                continue
            }
            guard path.withUnsafeFileSystemRepresentation({ unlink($0!) }) == 0 || errno == ENOENT else {
                throw EngineError("Leftover checkpoint staging removal failed: errno=\(errno)")
            }
        }
    }
    /// macOS fsync leaves data in the drive's write cache; F_FULLFSYNC flushes it where supported.
    static func fullSync(_ fd: Int32) -> Bool {
        fcntl(fd, F_FULLFSYNC) == 0 || ([ENOTSUP, EINVAL, ENOTTY].contains(errno) && fsync(fd) == 0)
    }
}
