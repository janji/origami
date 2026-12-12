import Darwin
import Foundation
import Metal

/// Reusable pool of warm, already-faulted GDN recurrent Metal buffers for one execution scope.
/// Holds at most `capacity` recycled buffers (each keeping its exact MemoryLedger reservation)
/// so sequential GDN layers across a decode token reuse warm pages without 111 MiB/token of
/// Metal buffer alloc/zero-fault/dealloc churn. Drained at scope end and deinit.
package final class GDNRecurrentStoragePool: @unchecked Sendable {
    private struct Key: Hashable {
        let outputCount: Int
        let retainConvolutionTail: Bool
        let bytes: Int
    }
    private struct Entry {
        let buffer: MTLBuffer
        let reservation: MemoryLedger.Reservation
        let ledger: MemoryLedger
    }
    private let lock = NSLock()
    private let capacity: Int
    private var entries: [Key: [Entry]] = [:]
    private var count = 0

    package init(capacity: Int = 4) { self.capacity = max(0, capacity) }
    deinit { drain() }

    fileprivate func take(outputCount: Int, retainConvolutionTail: Bool, bytes: Int, device: MTLDevice, ledger: MemoryLedger)
        -> (MTLBuffer, MemoryLedger.Reservation)?
    {
        guard capacity > 0 else { return nil }
        let key = Key(outputCount: outputCount, retainConvolutionTail: retainConvolutionTail, bytes: bytes)
        lock.lock()
        defer { lock.unlock() }
        guard var bucket = entries[key],
            let index = bucket.lastIndex(where: { $0.buffer.device.registryID == device.registryID && $0.ledger === ledger })
        else {
            return nil
        }
        let entry = bucket.remove(at: index)
        entries[key] = bucket.isEmpty ? nil : bucket
        count -= 1
        return (entry.buffer, entry.reservation)
    }

    fileprivate func recycle(
        buffer: MTLBuffer, reservation: MemoryLedger.Reservation, ledger: MemoryLedger,
        outputCount: Int, retainConvolutionTail: Bool, bytes: Int
    ) -> Bool {
        guard capacity > 0, ledger.optionalGrowthAllowed else { return false }
        let key = Key(outputCount: outputCount, retainConvolutionTail: retainConvolutionTail, bytes: bytes)
        lock.lock()
        defer { lock.unlock() }
        guard count < capacity else { return false }
        entries[key, default: []].append(Entry(buffer: buffer, reservation: reservation, ledger: ledger))
        count += 1
        return true
    }

    package func drain() {
        lock.lock()
        let old = entries
        entries.removeAll(keepingCapacity: false)
        count = 0
        lock.unlock()
        for bucket in old.values {
            for entry in bucket { try? entry.ledger.release(entry.reservation) }
        }
    }
}

/// One shared CPU/Metal allocation, charged once until its final state or
/// checkpoint reader retires. Layout: [recurrence output (outputCount FP32) | state 48 x 128 x 128 FP32
/// (value head, value row, key column) | optional 3 x 10240 BF16 convolution tail]. Only the producing
/// joined command may write it; every subsequent recurrence creates a different allocation, so a
/// checkpoint or MTP snapshot can share it without copying.
package final class GDNRecurrentStorage: @unchecked Sendable {
    package let buffer: MTLBuffer
    package let byteOffset: Int
    let convolutionByteOffset: Int?
    let count = dims.gdnStateCount
    package let allocationBytes: UInt64
    private let outputCount: Int
    private let retainConvolutionTail: Bool
    private let ledger: MemoryLedger
    private let reservation: MemoryLedger.Reservation
    private weak var pool: GDNRecurrentStoragePool?

    package init(
        device: MTLDevice, outputCount: Int, ledger: MemoryLedger, retainConvolutionTail: Bool = false,
        pool: GDNRecurrentStoragePool? = nil
    ) throws {
        guard outputCount > 0, outputCount <= 2 * dims.gdnKeyWidth * dims.gdnInner else {
            throw EngineError("Invalid resident GDN output extent")
        }
        self.outputCount = outputCount
        self.retainConvolutionTail = retainConvolutionTail
        self.pool = pool
        byteOffset = outputCount * 4
        // Use the host page alignment before reserving, including trailing
        // padding and the small recurrent output retained in the same buffer.
        convolutionByteOffset = retainConvolutionTail ? byteOffset + count * 4 : nil
        let page = Int(getpagesize())
        let requested = byteOffset + count * 4 + (retainConvolutionTail ? dims.gdnTailCount * 2 : 0)
        let bytes = ((requested + page - 1) / page) * page
        guard bytes <= device.maxBufferLength else { throw EngineError("Resident GDN exceeds Metal buffer limit") }
        if let pooled = pool?.take(
            outputCount: outputCount, retainConvolutionTail: retainConvolutionTail, bytes: bytes, device: device, ledger: ledger)
        {
            self.buffer = pooled.0
            self.ledger = ledger
            self.reservation = pooled.1
            allocationBytes = UInt64(bytes)
            return
        }
        let reservation = try ledger.reserve(bytes: UInt64(bytes), category: "gdn_resident_state")
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            try ledger.release(reservation)
            throw EngineError("Resident GDN allocation failed", code: "insufficient_memory")
        }
        self.buffer = buffer
        self.ledger = ledger
        self.reservation = reservation
        allocationBytes = UInt64(bytes)
    }
    deinit {
        if let pool,
            pool.recycle(
                buffer: buffer, reservation: reservation, ledger: ledger,
                outputCount: outputCount, retainConvolutionTail: retainConvolutionTail, bytes: Int(allocationBytes))
        {
            return
        }
        try? ledger.release(reservation)
    }
    func withBytes<Result>(_ body: (UnsafeRawBufferPointer) throws -> Result) rethrows -> Result {
        try withExtendedLifetime(self) {
            try body(UnsafeRawBufferPointer(start: buffer.contents().advanced(by: byteOffset), count: count * 4))
        }
    }
    package func withConvolutionBytes<Result>(_ body: (UnsafeRawBufferPointer) throws -> Result) rethrows -> Result {
        precondition(convolutionByteOffset != nil)
        return try withExtendedLifetime(self) {
            try body(UnsafeRawBufferPointer(start: buffer.contents().advanced(by: convolutionByteOffset!), count: dims.gdnTailCount * 2))
        }
    }
    func array() -> [Float] {
        withBytes { Array($0.bindMemory(to: Float.self)) }
    }
}
