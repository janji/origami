import Foundation
import Metal
import ObjectiveC
import OrigamiEngine

private func demand(_ value: Bool, _ message: String) throws {
    guard value else { throw EngineError(message) }
}
private final class Charge {
    let ledger: MemoryLedger, reservation: MemoryLedger.Reservation
    init(_ ledger: MemoryLedger, bytes: UInt64) throws {
        self.ledger = ledger
        reservation = try ledger.reserve(bytes: bytes, category: "check_slab")
    }
    deinit { try? ledger.release(reservation) }
}
private enum ChargeKey { nonisolated(unsafe) static var key: UInt8 = 0 }

/// A Metal residency set keeps every buffer it holds alive, so a slab's ledger charge (an associated object, as in
/// ExpertCache) stays until the set is emptied: why WholeExecutionSchedule.trim() empties it after each request.
func residencySetKeepsSlabsUntilEmptied() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw FixtureUnavailable(description: "Metal unavailable") }
    let ledger = try MemoryLedger(ceiling: 100_000_000, transientMargin: 1_000_000)
    let bytes = 1 << 20
    let descriptor = MTLResidencySetDescriptor()
    descriptor.initialCapacity = 4
    let residency = try device.makeResidencySet(descriptor: descriptor)
    try autoreleasepool {
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw EngineError("Check buffer unavailable")
        }
        objc_setAssociatedObject(buffer, &ChargeKey.key, try Charge(ledger, bytes: UInt64(bytes)), .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        residency.addAllocation(buffer)
        residency.commit()
        residency.requestResidency()
    }
    try demand(ledger.reservedBytes == UInt64(bytes), "The residency set did not keep its buffer")
    autoreleasepool {
        residency.removeAllAllocations()
        residency.commit()
    }
    for _ in 0..<1_000 where ledger.reservedBytes > 0 { Thread.sleep(forTimeInterval: 0.001) }
    try demand(ledger.reservedBytes == 0, "Emptying the residency set did not free its buffer")
}
