import Darwin
import Dispatch
import Foundation
import OrigamiEngine

/// Model-free checks of the paged context file: in-place appends, quota, faults and corruption, and its errors.
package enum QSAFilePageSelfChecks {
    private static func require(_ value: Bool, _ message: String) throws {
        if !value { throw EngineError(message) }
    }
    private static func rejected(_ body: () throws -> Void) throws {
        do { try body() } catch is EngineError { return }
        throw EngineError("File-KV check expected an explicit refusal")
    }
    /// A row appended to a slot's longest view is written in place, its bytes alone, while every older view of the slot
    /// still reads exactly its own rows; appending to an older view copies it into a new slot and leaves the longer one
    /// intact. `measurements` (`file_kv_tail_appends`) gives the bytes written and seconds of filling one page with
    /// one-row appends, in place and copying (2.0.5's way).
    package static func appendsInPlace() throws {
        let ledger = try MemoryLedger(ceiling: 64_000_000, transientMargin: 0)
        try autoreleasepool {
            let store = try QSAFilePageStore(
                parent: CheckFixtures.scratch, diskBytes: UInt64(16 * QSAFilePageStore.pageBytes), ledger: ledger)
            func row(_ token: Int) -> [UInt16] { (0..<512).map { UInt16(truncatingIfNeeded: token * 131 + $0) } }
            func read(_ page: QSAFilePageStore.Page) throws -> [UInt16] {
                var values = [UInt16](repeating: 0, count: page.count)
                try values.withUnsafeMutableBytes { try store.read(page, range: 0..<(page.count * 2), into: $0) }
                return values
            }
            var views: [QSAFilePageStore.Page] = []
            var current: QSAFilePageStore.Page?
            var written = store.snapshot().writtenBytes
            var start = DispatchTime.now().uptimeNanoseconds
            for token in 0..<256 {
                let next = try row(token).withUnsafeBytes { try store.make(prefix: current, suffix: $0) }
                views.append(next)
                current = next
            }
            let inPlaceSeconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            let inPlaceBytes = store.snapshot().writtenBytes - written
            try require(
                inPlaceBytes == 256 * 1024 && Set(views.map(\.cacheIdentity.slot)).count == 1,
                "In-place appends wrote \(inPlaceBytes) bytes")
            for (index, view) in views.enumerated() where index % 23 == 0 || index == 255 {
                try require(try read(view) == (0...index).flatMap(row), "View \(index) no longer reads its own rows")
            }
            // A branch from an older view: a copy in a new slot; the longest view is unchanged.
            written = store.snapshot().writtenBytes
            let branch = try row(999).withUnsafeBytes { try store.make(prefix: views[100], suffix: $0) }
            try require(
                branch.cacheIdentity.slot != views[100].cacheIdentity.slot && store.snapshot().writtenBytes - written == 102 * 1024
                    && read(branch) == (0...100).flatMap(row) + row(999) && read(views[255]) == (0...255).flatMap(row),
                "A branch from an older view was not a copy, or changed the longer view")
            views.removeAll()
            current = nil
            // Copying, as every one-row append did: each row extends a view another continuation already extended.
            var copyBytes: UInt64 = 0
            var copySeconds = 0.0
            for token in 0..<256 {
                let sibling = try row(token).withUnsafeBytes { try store.make(prefix: current, suffix: $0) }
                written = store.snapshot().writtenBytes
                start = DispatchTime.now().uptimeNanoseconds
                let next = try row(token).withUnsafeBytes { try store.make(prefix: current, suffix: $0) }
                copySeconds += Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                copyBytes += store.snapshot().writtenBytes - written
                withExtendedLifetime(sibling) {}
                current = next
            }
            try require(copyBytes == UInt64(256 * 257 / 2 * 1024) && read(current!) == (0..<256).flatMap(row), "Copying appends differ")
            CheckFixtures.measurements.append([
                "name": "file_kv_tail_appends", "rows": 256, "bytes_in_place": inPlaceBytes, "seconds_in_place": inPlaceSeconds,
                "bytes_copying": copyBytes, "seconds_copying": copySeconds,
            ])
        }
        try require(ledger.snapshot().reserved == 0, "File-KV append fixture leaked")
    }
    package static func integrityAndLifetime() throws {
        let maximum = try QSAFilePageStore.layout(diskBytes: QSAFilePageStore.maximumDiskBytes)
        try require(maximum.slots == 262144 && maximum.metadataBytes == 341_180_416, "Maximum file-KV geometry differs")
        try rejected { _ = try QSAFilePageStore.layout(diskBytes: QSAFilePageStore.maximumDiskBytes + 1) }
        let parent = CheckFixtures.scratch
        let quota = UInt64(4 * QSAFilePageStore.pageBytes)
        let layout = try QSAFilePageStore.layout(diskBytes: quota)
        let denied = try MemoryLedger(ceiling: layout.metadataBytes - 1, transientMargin: 0)
        try rejected { _ = try QSAFilePageStore(parent: parent, diskBytes: quota, ledger: denied) }
        try require(denied.snapshot().reserved == 0, "Denied file-KV owner leaked")
        let ledger = try MemoryLedger(ceiling: 2_000_000, transientMargin: 0)
        var store: QSAFilePageStore? = try QSAFilePageStore(parent: parent, diskBytes: quota, ledger: ledger)
        var escaped: QSAFilePageStore.Page?
        try autoreleasepool {
            let owner = store!
            let row = [UInt16](repeating: 0x3f80, count: 512)
            var first: QSAFilePageStore.Page? = try row.withUnsafeBytes { try owner.make(suffix: $0) }
            escaped = first
            let seven = [UInt16](repeating: 0xc001, count: 7 * 512)
            // Appended in place: the same slot, two views.
            var appended: QSAFilePageStore.Page? = try seven.withUnsafeBytes { try owner.make(prefix: first, suffix: $0) }
            let eight = [UInt16](repeating: 0x7fc1, count: 8 * 512)
            var third: QSAFilePageStore.Page? = try eight.withUnsafeBytes { try owner.make(suffix: $0) }
            var fourth: QSAFilePageStore.Page? = try eight.withUnsafeBytes { try owner.make(suffix: $0) }
            var fifth: QSAFilePageStore.Page? = try eight.withUnsafeBytes { try owner.make(suffix: $0) }
            try rejected { _ = try row.withUnsafeBytes { try owner.make(suffix: $0) } }
            try require(fourth != nil && fifth != nil && owner.snapshot().livePages == 4, "File-KV quota refusal changed existing leases")
            var bytes = [UInt16](repeating: 0, count: 8 * 512)
            try bytes.withUnsafeMutableBytes { try owner.read(appended!, range: 0..<$0.count, into: $0) }
            try require(
                bytes == row + seven && appended!.cacheIdentity.slot == first!.cacheIdentity.slot, "File-KV in-place prefix differs")
            first = nil
            try require(owner.snapshot().livePages == 4, "Escaped file-KV reader lost its slot")
            fourth = nil
            var calls = 0
            var cancelled = false
            do {
                _ = try row.withUnsafeBytes {
                    try owner.make(
                        suffix: $0,
                        shouldContinue: {
                            calls += 1
                            return calls < 3
                        })
                }
            } catch is IOOperationCancelled { cancelled = true }
            try require(cancelled && calls == 3 && owner.snapshot().livePages == 3, "Cancelled write published/lost a slot")
            fourth = try row.withUnsafeBytes { try owner.make(suffix: $0) }
            try require(owner.snapshot().reusedSlots >= 2 && owner.snapshot().livePages == 4, "Last-reader slot reuse failed")
            // An owner mismatch, incomplete hash unit and corrupt/truncated
            // underlying descriptor must never return authorized bytes.
            let foreign = try QSAFilePageStore(parent: parent, diskBytes: UInt64(QSAFilePageStore.pageBytes), ledger: ledger)
            try rejected { try bytes.withUnsafeMutableBytes { try foreign.read(appended!, range: 0..<$0.count, into: $0) } }
            try rejected { try bytes.withUnsafeMutableBytes { try owner.read(appended!, range: 2..<$0.count, into: $0) } }
            var bad: UInt8 = 0
            let corrupt = withUnsafePointer(to: &bad) {
                pwrite(owner.fd, $0, 1, off_t(third!.cacheIdentity.slot * QSAFilePageStore.pageBytes + 1))
            }
            try require(corrupt == 1, "File-KV fault setup failed")
            try rejected { try bytes.withUnsafeMutableBytes { try owner.read(third!, range: 0..<$0.count, into: $0) } }
            // Another slot's corruption cannot retroactively invalidate a
            // verified immutable prefix; its own hash remains authoritative.
            try bytes.withUnsafeMutableBytes { try owner.read(appended!, range: 0..<$0.count, into: $0) }
            try require(bytes == row + seven, "Foreign slot fault changed a retained prefix")
            try require(ftruncate(owner.fd, off_t(quota - 1)) == 0, "File-KV truncation setup failed")
            try rejected { try bytes.withUnsafeMutableBytes { try owner.read(appended!, range: 0..<$0.count, into: $0) } }
            appended = nil
            third = nil
            fourth = nil
            fifth = nil
            try require(owner.snapshot().livePages == 1, "File-KV leases did not retire")
        }
        store = nil
        try require(
            escaped != nil && ledger.snapshot().reserved == layout.metadataBytes, "Escaped file page did not retain complete admission")
        escaped = nil
        try require(ledger.snapshot().reserved == 0, "File-KV last reader leaked metadata admission")
    }
}

extension QSAFilePageSelfChecks {
    /// The context file leaves no folder behind, even when the process is killed, and its I/O errors name the
    /// folder, the reason and what to do, with a code the server maps (a full drive is `insufficient_storage`).
    package static func leavesNoFolderAndNamesErrors() throws {
        let parent = CheckFixtures.scratch.appendingPathComponent("file-kv-" + UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? FileManager.default.removeItem(at: parent) }
        let ledger = try MemoryLedger(ceiling: 2_000_000, transientMargin: 0)
        try autoreleasepool {
            let store = try QSAFilePageStore(parent: parent, diskBytes: UInt64(2 * QSAFilePageStore.pageBytes), ledger: ledger)
            try require(
                try FileManager.default.contentsOfDirectory(atPath: parent.path).isEmpty, "The context file left its folder in place")
            let row = [UInt16](repeating: 0x3f80, count: 512)
            let page = try row.withUnsafeBytes { try store.make(suffix: $0) }
            var bytes = [UInt16](repeating: 0, count: 512)
            try bytes.withUnsafeMutableBytes { try store.read(page, range: 0..<$0.count, into: $0) }
            try require(bytes == row, "An unlinked context file lost its bytes")
        }
        let full = QSAFilePageStore.failure("write the context file", in: parent, ENOSPC)
        let gone = QSAFilePageStore.failure("read the context file", in: parent, ENXIO)
        try require(
            full.code == "insufficient_storage" && full.description.contains(parent.path)
                && full.description.contains(String(cString: strerror(ENOSPC))) && full.description.contains("Free space"),
            "A full drive is not reported as such: \(full)")
        try require(
            gone.code == "kv_io_failure" && gone.description.contains(parent.path) && gone.description.contains("context_dir"),
            "A drive error is not reported as such: \(gone)")
        try require(ledger.snapshot().reserved == 0, "Context file fixture leaked its metadata")
    }

}
