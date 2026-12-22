import CExactIO
import CryptoKit
import Darwin
import Foundation

/// Runtime-only immutable KV extents. One unlinked file owns all slots; live page leases prevent reuse, and every
/// returned read unit is SHA256 verified. A slot only grows: a page is a view of its first `count` tokens, so appending
/// to the slot's longest view writes just the new rows after it (the older view still reads what it read), and
/// appending to a shorter one copies it into a new slot. This is not a durable checkpoint: publication requires
/// complete writes but no per-page fsync. Restart images retain their separate journal contract.
package final class QSAFilePageStore: @unchecked Sendable {
    package static let pageBytes = 256 * 512 * 2
    package static let chunkBytes = 8 * 512 * 2
    package static let maximumDiskBytes: UInt64 = 64 * 1024 * 1024 * 1024
    /// Slots of one 256 KiB page each, and the anonymous metadata slab: per slot 32 SHA-256 digests (one per full
    /// 8 KiB chunk = 8 tokens; a view's last partial chunk keeps its own in the page), a generation, the bytes written,
    /// a free-stack entry and the number of live views.
    package struct Layout: Sendable {
        package let slots, slabBytes: Int
        package let metadataBytes, diskBytes: UInt64
    }
    package static func layout(diskBytes: UInt64) throws -> Layout {
        guard diskBytes > 0, diskBytes <= maximumDiskBytes, diskBytes % UInt64(pageBytes) == 0 else {
            throw EngineError("Invalid file-KV extent quota")
        }
        let slots = Int(diskBytes / UInt64(pageBytes))
        return Layout(
            slots: slots, slabBytes: slabBytes(slots: slots), metadataBytes: metadataBytes(diskBytes: diskBytes), diskBytes: diskBytes)
    }
    // 32 SHA256s, generation, written-byte count, bounded free stack and view count.
    private static func slabBytes(slots: Int) -> Int { (slots * (1024 + 8 + 4 + 4 + 4) + pageBytes + 16383) / 16384 * 16384 }
    /// The slab, plus 256 B a slot for the page lease/immutable-page objects.
    package static func metadataBytes(diskBytes: UInt64) -> UInt64 {
        let slots = Int(diskBytes / UInt64(pageBytes))
        return UInt64(slabBytes(slots: slots) + slots * 256 + 131072)
    }
    package struct Snapshot: Codable, Sendable {
        package let diskQuotaBytes, liveBytes, highWaterBytes, writtenBytes, readBytes, metadataBytes: UInt64
        package let livePages, allocations, reusedSlots, refusals: Int
    }
    /// A lease on the first `count` tokens of one published slot, which never change; the last view's release
    /// returns the slot to the free stack. `tail` is the digest of its last partial chunk (nil when it ends on one).
    package final class Page: @unchecked Sendable {
        fileprivate let store: QSAFilePageStore, slot: Int, generation: UInt64
        package let count: Int
        fileprivate let tail: Data?
        package var cacheIdentity: (slot: Int, generation: UInt64) { (slot, generation) }
        fileprivate init(store: QSAFilePageStore, slot: Int, generation: UInt64, count: Int, tail: Data?) {
            self.store = store
            self.slot = slot
            self.generation = generation
            self.count = count
            self.tail = tail
        }
        deinit { store.retire(slot: slot, generation: generation) }
    }
    package let layout: Layout
    private let memory: CheckpointMemoryLease
    /// `package` for the fault injection of `QSAFilePageSelfChecks` only.
    package let fd: Int32
    private let parent: URL, identity: stat
    private let slab: UnsafeMutableRawPointer, hashes: UnsafeMutableRawPointer, scratch: UnsafeMutableRawPointer
    private let generations: UnsafeMutablePointer<UInt64>, lengths: UnsafeMutablePointer<UInt32>, free: UnsafeMutablePointer<UInt32>
    private let views: UnsafeMutablePointer<UInt32>
    private let lock = NSLock()
    private var next = 0, freeCount = 0, live = 0, high = 0, allocations = 0, reused = 0, refusals = 0
    private var written: UInt64 = 0, read: UInt64 = 0

    package init(parent: URL, diskBytes: UInt64 = maximumDiskBytes, ledger: MemoryLedger) throws {
        let layout = try Self.layout(diskBytes: diskBytes)
        let memory = try CheckpointMemoryLease(ledger: ledger, bytes: layout.metadataBytes, category: "conversation_file_kv_metadata")
        let directory = parent.appendingPathComponent("kv-" + UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let directoryFD = directory.withUnsafeFileSystemRepresentation { Darwin.open($0!, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC) }
        // The file is unlinked and its folder removed before the store is used, so a killed process leaves
        // nothing behind; the open descriptor keeps the file until the store goes.
        defer {
            if directoryFD >= 0 {
                _ = ".extents".withCString { unlinkat(directoryFD, $0, 0) }
                Darwin.close(directoryFD)
            }
            _ = directory.withUnsafeFileSystemRepresentation { rmdir($0!) }
        }
        var fd: Int32 = -1
        var mapped: UnsafeMutableRawPointer?
        do {
            var directoryStat = stat()
            guard directoryFD >= 0, fstat(directoryFD, &directoryStat) == 0,
                directoryStat.st_uid == geteuid(), directoryStat.st_mode & 0o777 == 0o700
            else {
                throw EngineError("File-KV directory ownership differs")
            }
            fd = ".extents".withCString { openat(directoryFD, $0, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600) }
            guard fd >= 0 else { throw Self.failure("create the context file", in: parent, errno) }
            guard ".extents".withCString({ unlinkat(directoryFD, $0, 0) }) == 0,
                fcntl(fd, F_NOCACHE, 1) == 0, ftruncate(fd, off_t(diskBytes)) == 0
            else {
                throw Self.failure("set up the context file", in: parent, errno)
            }
            var identity = stat()
            guard fstat(fd, &identity) == 0, identity.st_nlink == 0, identity.st_uid == geteuid(),
                identity.st_mode & S_IFMT == S_IFREG, identity.st_mode & 0o777 == 0o600,
                identity.st_size == off_t(diskBytes)
            else { throw EngineError("File-KV descriptor identity differs") }
            mapped = mmap(nil, layout.slabBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
            guard let mapped, mapped != MAP_FAILED else {
                throw EngineError("File-KV metadata allocation failed", code: "insufficient_memory")
            }
            self.layout = layout
            self.memory = memory
            self.parent = parent
            self.fd = fd
            self.identity = identity
            slab = mapped
            hashes = mapped
            generations = mapped.advanced(by: layout.slots * 1024).assumingMemoryBound(to: UInt64.self)
            lengths = mapped.advanced(by: layout.slots * 1032).assumingMemoryBound(to: UInt32.self)
            free = mapped.advanced(by: layout.slots * 1036).assumingMemoryBound(to: UInt32.self)
            views = mapped.advanced(by: layout.slots * 1040).assumingMemoryBound(to: UInt32.self)
            scratch = mapped.advanced(by: layout.slots * 1044)
        } catch {
            if let mapped, mapped != MAP_FAILED { munmap(mapped, layout.slabBytes) }
            if fd >= 0 { Darwin.close(fd) }
            throw error
        }
    }
    deinit {
        Darwin.close(fd)
        munmap(slab, layout.slabBytes)
    }
    /// What failed, in which folder and why, and what to do: a full drive is `insufficient_storage`, any other
    /// error `kv_io_failure` (0: the file ended early).
    package static func failure(_ action: String, in folder: URL, _ code: Int32) -> EngineError {
        let reason = code == 0 ? "the file is shorter than its pages" : String(cString: strerror(code))
        let hint =
            code == ENOSPC
            ? "Free space on that drive"
            : (code == EFBIG || code == ENOTSUP ? "Use a folder on an APFS or Mac OS Extended drive" : "Check that drive")
        return EngineError(
            "Could not \(action) in \(folder.path): \(reason). \(hint), or set context_dir to another folder.",
            code: code == ENOSPC ? "insufficient_storage" : "kv_io_failure")
    }
    private func validate() throws {
        var current = stat()
        guard fstat(fd, &current) == 0 else { throw Self.failure("check the context file", in: parent, errno) }
        guard current.st_dev == identity.st_dev, current.st_ino == identity.st_ino,
            current.st_size == identity.st_size, current.st_nlink == 0, current.st_uid == identity.st_uid,
            current.st_mode == identity.st_mode
        else { throw EngineError("File-KV descriptor changed") }
        // mtime/ctime legitimately change when other immutable slots publish.
        // Per-chunk hashes plus live generation checks protect existing pages.
    }
    private func validate(_ page: Page) throws {
        guard page.store === self, page.slot >= 0, page.slot < next, page.count > 0, views[page.slot] > 0,
            generations[page.slot] == page.generation, UInt32(page.count * 2) <= lengths[page.slot],
            (page.tail != nil) == (page.count * 2 % Self.chunkBytes != 0)
        else {
            throw EngineError("File-KV page belongs to another owner/generation")
        }
    }
    private func retire(slot: Int, generation: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        precondition(generations[slot] == generation && lengths[slot] > 0 && views[slot] > 0 && live > 0 && freeCount < layout.slots)
        views[slot] -= 1
        guard views[slot] == 0 else { return }
        lengths[slot] = 0
        free[freeCount] = UInt32(slot)
        freeCount += 1
        live -= 1
    }
    /// Whether `digest` is what a view's chunk at `offset` must hash to: the slot's digest for a full chunk, the view's
    /// own for its last partial one.
    private func matches(_ page: Page, offset: Int, _ digest: SHA256.Digest) -> Bool {
        digest.withUnsafeBytes { computed in
            if offset + Self.chunkBytes > page.count * 2, let tail = page.tail {
                return tail.withUnsafeBytes { memcmp(computed.baseAddress!, $0.baseAddress!, 32) == 0 }
            }
            return memcmp(computed.baseAddress!, hashes.advanced(by: page.slot * 1024 + offset / Self.chunkBytes * 32), 32) == 0
        }
    }
    private func hash(_ bytes: UnsafeRawBufferPointer) -> SHA256.Digest {
        var value = SHA256()
        value.update(bufferPointer: bytes)
        return value.finalize()
    }
    private func readLocked(
        _ page: Page, range: Range<Int>, into target: UnsafeMutableRawBufferPointer,
        shouldContinue: () -> Bool
    ) throws {
        try validate(page)
        let valid = page.count * 2
        guard !range.isEmpty, range.lowerBound >= 0, range.upperBound <= valid, range.lowerBound % Self.chunkBytes == 0,
            range.upperBound == valid || range.upperBound % Self.chunkBytes == 0,
            target.count == range.count, let pointer = target.baseAddress
        else { throw EngineError("File-KV read is not a complete verification unit") }
        guard shouldContinue() else { throw IOOperationCancelled() }
        let result = origami_pread_exact(fd, pointer, range.count, Int64(page.slot * Self.pageBytes + range.lowerBound))
        guard result.error_code == 0, result.bytes_read == range.count else {
            throw Self.failure("read the context file", in: parent, result.error_code)
        }
        read += UInt64(range.count)
        for offset in stride(from: range.lowerBound, to: range.upperBound, by: Self.chunkBytes) {
            guard shouldContinue() else { throw IOOperationCancelled() }
            let bytes = UnsafeRawBufferPointer(
                start: pointer.advanced(by: offset - range.lowerBound), count: min(Self.chunkBytes, valid - offset))
            guard matches(page, offset: offset, hash(bytes)) else {
                throw EngineError("File-KV chunk checksum differs", code: "kv_integrity_failure")
            }
        }
    }
    package func read(
        _ page: Page, range: Range<Int>, into target: UnsafeMutableRawBufferPointer,
        shouldContinue: () -> Bool = { true }
    ) throws {
        lock.lock()
        defer { lock.unlock() }
        try validate()
        try readLocked(page, range: range, into: target, shouldContinue: shouldContinue)
        try validate()
    }
    /// A view of `prefix` (if any) plus `suffix`, whole 512-element rows. Appended to the slot's longest view, only the new
    /// rows are written (in place, after the bytes every older view reads); otherwise the prefix is copied into a new
    /// slot. Nothing is published unless every write succeeded: an earlier view stays valid either way.
    package func make(
        prefix: Page? = nil, suffix: UnsafeRawBufferPointer,
        shouldContinue: () -> Bool = { true }
    ) throws -> Page {
        lock.lock()
        defer { lock.unlock() }
        try validate()
        let prior = (prefix?.count ?? 0) * 2
        guard suffix.count > 0, suffix.count % 1024 == 0, prior < Self.pageBytes,
            suffix.count <= Self.pageBytes - prior, let source = suffix.baseAddress
        else { throw EngineError("File-KV append exceeds a256-token page") }
        if let prefix { try validate(prefix) }
        guard shouldContinue() else { throw IOOperationCancelled() }
        // In place: the prefix is the slot's longest view, so nothing after it is read by anyone.
        let inPlace = prefix.map { lengths[$0.slot] == UInt32(prior) } ?? false
        // `start` is the first byte rewritten in `scratch`: the prefix's partial last chunk in place, all of it in a copy.
        let start = inPlace ? prior / Self.chunkBytes * Self.chunkBytes : 0
        if let prefix, prior > start {
            try readLocked(
                prefix, range: start..<prior, into: UnsafeMutableRawBufferPointer(start: scratch, count: prior - start),
                shouldContinue: shouldContinue)
        }
        scratch.advanced(by: prior - start).copyMemory(from: source, byteCount: suffix.count)
        let slot: Int
        if inPlace {
            slot = prefix!.slot
        } else {
            guard live < layout.slots else {
                refusals += 1
                throw EngineError("Pinned file-KV pages exhaust disk quota", code: "conversation_kv_disk_quota")
            }
            if freeCount > 0 {
                freeCount -= 1
                slot = Int(free[freeCount])
                reused += 1
            } else {
                slot = next
                next += 1
            }
        }
        var published = false
        defer {
            if !published && !inPlace {
                free[freeCount] = UInt32(slot)
                freeCount += 1
            }
        }
        guard inPlace || generations[slot] < UInt64.max else { throw EngineError("File-KV slot generation overflow") }
        let length = prior + suffix.count
        var done = inPlace ? prior : 0
        while done < length {
            guard shouldContinue() else { throw IOOperationCancelled() }
            let amount = pwrite(fd, scratch.advanced(by: done - start), length - done, off_t(slot * Self.pageBytes + done))
            if amount < 0 && errno == EINTR { continue }
            guard amount > 0 else { throw Self.failure("write the context file", in: parent, amount < 0 ? errno : EIO) }
            done += amount
            self.written += UInt64(amount)
        }
        // Full chunks get the slot's digest (they never change again); a partial last chunk is the view's own.
        var tail: Data?
        for offset in stride(from: start, to: length, by: Self.chunkBytes) {
            let count = min(Self.chunkBytes, length - offset)
            let digest = hash(UnsafeRawBufferPointer(start: scratch.advanced(by: offset - start), count: count))
            if count == Self.chunkBytes {
                digest.withUnsafeBytes {
                    hashes.advanced(by: slot * 1024 + offset / Self.chunkBytes * 32).copyMemory(from: $0.baseAddress!, byteCount: 32)
                }
            } else {
                tail = Data(digest)
            }
        }
        guard shouldContinue() else { throw IOOperationCancelled() }
        try validate()
        if inPlace {
            views[slot] += 1
        } else {
            generations[slot] += 1
            views[slot] = 1
            live += 1
            high = max(high, live)
        }
        lengths[slot] = UInt32(length)
        allocations += 1
        let page = Page(store: self, slot: slot, generation: generations[slot], count: length / 2, tail: tail)
        published = true
        return page
    }
    package func snapshot() -> Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return Snapshot(
            diskQuotaBytes: layout.diskBytes, liveBytes: UInt64(live * Self.pageBytes),
            highWaterBytes: UInt64(high * Self.pageBytes), writtenBytes: written, readBytes: read,
            metadataBytes: layout.metadataBytes, livePages: live, allocations: allocations, reusedSlots: reused, refusals: refusals)
    }
    /// Digest metadata belongs to the immutable generation. Changed pages are
    /// still verified from their bytes before durable publication.
    package func checkpointRoot(_ page: Page) throws -> Data {
        lock.lock()
        defer { lock.unlock() }
        try validate()
        try validate(page)
        var length = UInt64(page.count * 2).littleEndian
        var digest = SHA256()
        withUnsafeBytes(of: &length) { digest.update(bufferPointer: $0) }
        let full = page.count * 2 / Self.chunkBytes
        digest.update(bufferPointer: UnsafeRawBufferPointer(start: hashes.advanced(by: page.slot * 1024), count: full * 32))
        if let tail = page.tail { tail.withUnsafeBytes { digest.update(bufferPointer: $0) } }
        return Data(digest.finalize())
    }
}
