import CExactIO
import Foundation
import Metal
import ObjectiveC

/// What a cache's slabs wired (`ExpertSlabStorage`), for the family engine's status.
package final class ExpertSlabWiring: @unchecked Sendable {
    package init() {}
    /// Logical live allocations, not the host's resident-page/physical-footprint measurement.
    package struct Snapshot: Sendable {
        package var ownedBytes = 0, wiredBytes = 0, attempts = 0, failures = 0, failedBytes = 0
        package var unwiredOwnedBytes: Int { ownedBytes - wiredBytes }
        package var unwireAttempts = 0, unwireFailures = 0
        /// Coarse cumulative page preparation/wire time, including failed attempts. Sampled only on slab growth.
        package var wireSeconds = 0.0
    }
    private let lock = NSLock()
    private var value = Snapshot()
    package var snapshot: Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
    func allocated(bytes: Int, wired: Bool, wireSeconds: Double) {
        lock.lock()
        defer { lock.unlock() }
        value.attempts += 1
        value.ownedBytes += bytes
        value.wireSeconds += wireSeconds
        if wired {
            value.wiredBytes += bytes
        } else {
            value.failures += 1
            value.failedBytes += bytes
        }
    }
    func unwired(bytes: Int, success: Bool) {
        lock.lock()
        defer { lock.unlock() }
        value.unwireAttempts += 1
        if success { value.wiredBytes -= bytes } else { value.unwireFailures += 1 }
    }
    func destroyed(bytes: Int, stillWired: Int) {
        lock.lock()
        defer { lock.unlock() }
        value.wiredBytes -= stillWired
        value.ownedBytes -= bytes
    }
}

package enum AllocationAssociation { nonisolated(unsafe) package static var key: UInt8 = 0 }
/// A buffer's charge, associated with the Metal resource itself: a cache may unwire a retired slab, but a Metal command (or
/// any raw `MTLBuffer` retain) can still hold its allocation, so the reservation goes with that last owner.
package final class ExpertSlabReservation {
    private let ledger: MemoryLedger?, reservation: MemoryLedger.Reservation?
    private let wiring: ExpertSlabWiring?, bytes: Int
    fileprivate var wiredBytes = 0
    package init(
        ledger: MemoryLedger?, reservation: MemoryLedger.Reservation?, wiring: ExpertSlabWiring? = nil, bytes: Int = 0
    ) {
        self.ledger = ledger
        self.reservation = reservation
        self.wiring = wiring
        self.bytes = bytes
    }
    deinit {
        wiring?.destroyed(bytes: bytes, stillWired: wiredBytes)
        if let reservation { try? ledger?.release(reservation) }
    }
}

/// One slab of either engine's expert cache: its Metal buffer, its ledger charge and its user-wired (mlock) pages.
package final class ExpertSlabStorage {
    package let buffer: MTLBuffer
    private let charge: ExpertSlabReservation?
    private let wiring: ExpertSlabWiring?
    /// A staging record's lease (`init(buffer:retaining:)`), released with this storage.
    private let owner: AnyObject?
    /// Pages user-wired (mutated under the cache lock). Unwired when the last cache-side owner drops, before the
    /// storage's own retain of the Metal resource ends.
    package var wiredBytes: Int {
        get { charge?.wiredBytes ?? 0 }
        set { charge?.wiredBytes = newValue }
    }
    // Injectable outcomes allow checks to exercise failed wire/unwire calls without depending on machine limits.
    nonisolated(unsafe) package static var wire: (UnsafeMutableRawPointer, Int) -> Bool = { pointer, length in
        var pages: UInt64 = 0
        return origami_wire_pages(pointer, length, Int(getpagesize()), &pages) == 0
    }
    nonisolated(unsafe) package static var unwire: (UnsafeMutableRawPointer, Int) -> Bool = {
        origami_unwire_pages($0, $1) == 0
    }
    /// `wiring`: wires the slab now and counts it there. nil: the owner wires it later and
    /// sets `wiredBytes`.
    package init(buffer: MTLBuffer, ledger: MemoryLedger?, reservation: MemoryLedger.Reservation?, wiring: ExpertSlabWiring? = nil) {
        self.buffer = buffer
        self.wiring = wiring
        owner = nil
        let charge = ExpertSlabReservation(ledger: ledger, reservation: reservation, wiring: wiring, bytes: buffer.length)
        self.charge = charge
        objc_setAssociatedObject(buffer, &AllocationAssociation.key, charge, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        guard let wiring else { return }
        let started = Date()
        // `contents()` autoreleases the buffer; drained here, or the caller's pool would keep a retired slab (W18).
        let wired = autoreleasepool { Self.wire(buffer.contents(), buffer.length) }
        if wired { charge.wiredBytes = buffer.length }
        wiring.allocated(bytes: buffer.length, wired: wired, wireSeconds: max(0, Date().timeIntervalSince(started)))
    }
    /// A record elsewhere (a replica's staging lease, a check's buffer), charged by `owner`.
    package init(buffer: MTLBuffer, retaining owner: AnyObject) {
        self.buffer = buffer
        self.owner = owner
        charge = nil
        wiring = nil
    }
    deinit {
        // Never call munlock for a failed wire: munlock can succeed on unwired memory and hide another slab's bytes.
        guard wiredBytes > 0 else { return }
        let success = autoreleasepool { Self.unwire(buffer.contents(), wiredBytes) }
        wiring?.unwired(bytes: wiredBytes, success: success)
        if success { wiredBytes = 0 }
    }
}
