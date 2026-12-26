import Foundation
import OrigamiEngine

/// An explicit memory target ignores free-page estimates and includes the transient overhead; the physical guard of the
/// next allocation holds at equality and overflow, and only for an explicit target. No Metal, no sampling of this process.
func planExplicitMemoryTarget() throws {
    func require(_ condition: Bool, _ what: String) throws { if !condition { throw EngineError("Explicit memory plan: " + what) } }
    let gib: UInt64 = 1 << 30
    func ledger(_ mode: MemoryBudgetMode) throws -> MemoryLedger {
        try MemoryLedger(ceiling: 28 * gib, transientMargin: gib, availableFloor: 2 * gib, budgetMode: mode)
    }
    let (explicit, automatic) = (try ledger(.explicit), try ledger(.automatic))
    try require(
        explicit.budgetMode == .explicit && !explicit.usesAvailableMemoryFloor && explicit.usableBytes == explicit.maximumUsableBytes,
        "low free-memory estimate reduced the explicit target")
    try require(explicit.maximumUsableBytes + explicit.transientMargin == 28 * gib, "transient allocations exceed the explicit bound")
    try require(automatic.budgetMode == .automatic && automatic.usesAvailableMemoryFloor, "the automatic target ignores free memory")
    try require(
        explicit.physicalAllocationShortfall(bytes: 16, footprint: explicit.ceiling - 16) == 0
            && explicit.physicalAllocationShortfall(bytes: 17, footprint: explicit.ceiling - 16) == 1
            && explicit.physicalAllocationShortfall(bytes: .max, footprint: 1) == .max
            && automatic.physicalAllocationShortfall(bytes: .max, footprint: .max) == 0,
        "physical allocation bounds or automatic compatibility")
}

/// The shared reclamation wait (family scratch and image admission): stops at the first satisfied re-probe,
/// gives up after the bounded schedule and throws on cancellation before probing again.
func reclamationWaitIsBoundedAndCancellable() throws {
    func require(_ ok: Bool, _ message: String) throws { if !ok { throw EngineError("Reclamation wait: " + message) } }
    var slept: [Double] = []
    var checks = 0
    try ReclamationWait.wait(shouldContinue: { true }, sleep: { slept.append($0) }) {
        checks += 1
        return checks >= 3
    }
    try require(slept == Array(ReclamationWait.delays.prefix(3)), "did not stop once memory was reclaimed: \(slept)")
    slept = []
    try ReclamationWait.wait(shouldContinue: { true }, sleep: { slept.append($0) }) { false }
    try require(slept == ReclamationWait.delays && abs(slept.reduce(0, +) - 1.023) < 1e-9, "unbounded or wrong schedule")
    var calls = 0
    var probes = 0
    do {
        try ReclamationWait.wait(
            shouldContinue: {
                calls += 1
                return calls < 2
            }, sleep: { _ in }
        ) {
            probes += 1
            return true
        }
        throw EngineError("Reclamation wait: cancellation ignored")
    } catch let error as EngineError where error.code == "cancelled" {}
    try require(probes == 0, "probed or admitted after cancellation")
}
