import Foundation
import OrigamiEngine

func requestGPUKeepAliveJoinsAndReleases() throws {
    let ledger = try MemoryLedger(ceiling: 2_000_000, transientMargin: 1)
    let helper = try RequestGPUKeepAlive(ledger: ledger)
    for iteration in 0..<8 {
        try autoreleasepool {
            var session: RequestGPUKeepAlive.Session? = try helper.begin()
            guard ledger.snapshot().reserved == 16384 else { throw EngineError("Keepalive shared flag not charged") }
            do {
                _ = try helper.begin()
                throw EngineError("Nested keepalive was admitted")
            } catch let error as EngineError where error.description == "Keepalive already has an active request" {}
            if iteration == 0 { Thread.sleep(forTimeInterval: 0.03) }
            let snapshot = session!.close()
            guard snapshot.joined, snapshot.maximumInFlight <= 2, snapshot.error == nil,
                iteration != 0 || snapshot.submittedCommands > 0
            else { throw EngineError("Keepalive did not bound and join GPU work") }
            guard session!.close().submittedCommands == snapshot.submittedCommands else {
                throw EngineError("Keepalive close was not idempotent")
            }
            // The stopped resource remains retained and charged by the session.
            guard ledger.snapshot().reserved == 16384 else { throw EngineError("Retained keepalive flag lost its charge") }
            session = nil
        }
        // The flag goes with the worker's last reference and Metal's, a moment after the join.
        guard ledger.waitForRelease(until: { reserved, _ in reserved == 0 }) else {
            throw EngineError("Keepalive leaked between requests")
        }
    }
    try autoreleasepool {
        _ = try helper.begin()  // Deinit closes an immediately discarded session.
    }
    guard ledger.waitForRelease(until: { reserved, _ in reserved == 0 }) else {
        throw EngineError("Discarded keepalive did not join and release")
    }
}

func requestGPUKeepAliveAdmission() throws {
    let ledger = try MemoryLedger(ceiling: 16384, transientMargin: 1)
    let helper = try RequestGPUKeepAlive(ledger: ledger)
    do {
        _ = try helper.begin()
        throw EngineError("Uncharged keepalive flag admitted")
    } catch let error as EngineError where error.code == "insufficient_memory" {}
    guard ledger.snapshot().reserved == 0 else {
        throw EngineError("Keepalive denial changed accounting")
    }
}

func requestGPUKeepAliveShortPolicy() throws {
    let ledger = try MemoryLedger(ceiling: 2_000_000, transientMargin: 1)
    let helper = try RequestGPUKeepAlive(ledger: ledger, policy: .shortRegisterAttention)
    for iteration in 0..<8 {
        try autoreleasepool {
            var session: RequestGPUKeepAlive.Session? = try helper.begin()
            guard ledger.snapshot().reserved == 16384 else { throw EngineError("Keepalive shared flag not charged") }
            do {
                _ = try helper.begin()
                throw EngineError("Nested keepalive was admitted")
            } catch let error as EngineError where error.description == "Keepalive already has an active request" {}
            if iteration == 0 { Thread.sleep(forTimeInterval: 0.03) }
            let snapshot = session!.close()
            guard snapshot.policy == .shortRegisterAttention, snapshot.pollIterations == 1024, snapshot.joined,
                snapshot.maximumInFlight <= 2, snapshot.error == nil,
                iteration != 0 || snapshot.submittedCommands > 0
            else { throw EngineError("Keepalive did not bound and join GPU work") }
            guard session!.close().submittedCommands == snapshot.submittedCommands else {
                throw EngineError("Keepalive close was not idempotent")
            }
            // The stopped resource remains retained and charged by the session.
            guard ledger.snapshot().reserved == 16384 else { throw EngineError("Retained keepalive flag lost its charge") }
            session = nil
        }
        // The flag goes with the worker's last reference and Metal's, a moment after the join.
        guard ledger.waitForRelease(until: { reserved, _ in reserved == 0 }) else {
            throw EngineError("Keepalive leaked between requests")
        }
    }
    try autoreleasepool {
        _ = try helper.begin()  // Deinit closes an immediately discarded session.
    }
    guard ledger.waitForRelease(until: { reserved, _ in reserved == 0 }) else {
        throw EngineError("Discarded keepalive did not join and release")
    }
}

/// The keep-alive pauses while a command buffer of the engine is in flight (`workBegan` to the last `workEnded`) and
/// spins again after it: no command is submitted under work begun before the session, some once it ended, and no
/// more around a long pause than around a short one; a session closed during work still joins.
func requestGPUKeepAlivePausesForWork() throws {
    let helper = try RequestGPUKeepAlive(ledger: try MemoryLedger(ceiling: 2_000_000, transientMargin: 1))
    func run(_ body: () -> Void) throws -> Int {
        let session = try helper.begin()
        body()
        let snapshot = session.close()
        guard snapshot.joined, snapshot.error == nil else { throw EngineError("Keepalive did not join: \(snapshot.error ?? "-")") }
        return snapshot.submittedCommands
    }
    RequestGPUKeepAlive.workBegan()
    RequestGPUKeepAlive.workBegan()
    let busy = try run {
        Thread.sleep(forTimeInterval: 0.03)
        RequestGPUKeepAlive.workEnded()  // one of two: still busy
        Thread.sleep(forTimeInterval: 0.03)
    }
    guard busy == 0 else { throw EngineError("Keepalive ran \(busy) commands while the GPU was busy") }
    let resumed = try run {
        Thread.sleep(forTimeInterval: 0.03)
        RequestGPUKeepAlive.workEnded()
        Thread.sleep(forTimeInterval: 0.1)
    }
    guard resumed > 0 else { throw EngineError("Keepalive did not resume after the work ended") }
    // Submitted before and after a pause, never during it: a longer pause adds none (an idle session of its length does).
    func paused(_ seconds: Double) throws -> Int {
        try run {
            Thread.sleep(forTimeInterval: 0.02)
            RequestGPUKeepAlive.workBegan()
            Thread.sleep(forTimeInterval: seconds)
            RequestGPUKeepAlive.workEnded()
        }
    }
    let short = try (0..<5).map { _ in try paused(0.05) }.max()!
    let long = try (0..<3).map { _ in try paused(1) }.min()!
    let idle = try run { Thread.sleep(forTimeInterval: 1) }
    FileHandle.standardError.write(
        Data("keep-alive commands: \(resumed) resumed, \(short) and \(long) around a short and a long pause, \(idle) idle\n".utf8))
    guard long <= short, long < idle / 2 else {
        throw EngineError("Keepalive ran \(long) commands around a long pause, \(short) around a short one, \(idle) without one")
    }
}
