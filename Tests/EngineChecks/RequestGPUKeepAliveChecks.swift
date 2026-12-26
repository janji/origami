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
