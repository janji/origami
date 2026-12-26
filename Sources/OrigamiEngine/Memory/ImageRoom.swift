import Foundation

/// The room an image encoder borrows from the expert cache, for every model.
package enum NativeServingBackend {
    /// Runs `body` with `need` bytes free in the ledger: what is short is borrowed from the expert cache (`trim`
    /// releases down to a lowered budget) and the budget is handed back after `body`, which gets the bytes released.
    package static func withImageRoom(
        _ need: UInt64, ledger: MemoryLedger, trim: () -> UInt64, shouldContinue: () -> Bool, _ body: (_ borrowed: UInt64) throws -> Void
    ) throws {
        let budget = ledger.usableBytes
        // Room is needed in the ledger; automatic mode also reserves free-memory headroom.
        let reserved = ledger.reservedBytes
        let available = availableMemoryBytes()
        let shortfall = max(
            reserved + need > ledger.maximumUsableBytes ? reserved + need - ledger.maximumUsableBytes : 0,
            ledger.usesAvailableMemoryFloor && available < ledger.availableFloorBytes + need
                ? ledger.availableFloorBytes + need - available : 0,
            ledger.physicalAllocationShortfall(bytes: need))
        var lowered: UInt64?
        var released: UInt64 = 0
        if shortfall > 0 {
            // A little more than is short: a cache gives back whole slots and the footprint moves by megabytes meanwhile
            // (a DeepSeek image was refused 9 and 20 MB short of a hand-set limit).
            let asked = shortfall + 64 << 20
            lowered = min(budget, reserved > asked ? reserved - asked : 1)
            ledger.setUsable(lowered!)
            // A retired slab's charge goes with its Metal buffer: without this pool the references the trim leaves on
            // this thread would keep both until the request ends, and the reservations below would be refused.
            released = autoreleasepool { trim() }
        }
        // The governor may have moved the budget meanwhile; only an untouched lowering is undone.
        defer { if let lowered, ledger.usableBytes == lowered { ledger.setUsable(budget) } }
        func short() -> Bool {
            ledger.reservedBytes + need > ledger.maximumUsableBytes || ledger.physicalAllocationShortfall(bytes: need) > 0
        }
        do {
            // As the family scratch admission (R22): only after a proved cache release may the reclamation wait run.
            if released > 0, short() { try ReclamationWait.wait(shouldContinue: shouldContinue) { !short() } }
            guard !short() else {
                let now = ledger.snapshot()
                throw EngineError(
                    "Image encoding would exceed memory_limit: \(need) bytes needed, \(now.reserved) of "
                        + "\(ledger.maximumUsableBytes) reserved, \(now.physicalFootprint) in use, the expert cache released \(released)",
                    code: "insufficient_memory")
            }
            try body(released)
        } catch { throw ServingFailure.from(error) }
    }
}
