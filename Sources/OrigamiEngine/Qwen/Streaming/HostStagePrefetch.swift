import Foundation

/// Unique embedding rows of one prefill scope, read concurrently before the expert read-ahead starts
/// (the device PLE lesson: concurrent multi-megabyte expert reads slow small row reads 3-6x).
/// Each row is the checkpoint's affine4 row: words, then scales, then biases, exactly as
/// `ReferenceWeights.embedding` reads them; `embedding` dequantizes with the same function.
package final class EmbeddingRowPrefetch: RowPrefetch, @unchecked Sendable {
    /// Bytes of one embedding row's three parts as stored in the checkpoint (u32 code words, bf16 scales, bf16 biases).
    package struct Layout: Equatable {
        package let wordBytes, scaleBytes, biasBytes: Int
        package init(wordBytes: Int, scaleBytes: Int, biasBytes: Int) {
            self.wordBytes = wordBytes
            self.scaleBytes = scaleBytes
            self.biasBytes = biasBytes
        }
        package var rowBytes: Int { wordBytes + scaleBytes + biasBytes }
    }
    let ids: [Int]
    let layout: Layout

    package init(
        ids: [Int], layout: Layout, ledger: MemoryLedger, workers: Int = 32,
        read: @escaping @Sendable (Int, UnsafeMutableRawBufferPointer) throws -> Void
    ) throws {
        guard !ids.isEmpty, ids.allSatisfy({ (0..<ModelLayout.shape.vocab).contains($0) }), (1...64).contains(workers),
            layout.wordBytes > 0, layout.wordBytes % 4 == 0, layout.scaleBytes == layout.biasBytes,
            layout.scaleBytes > 0, layout.scaleBytes % 2 == 0,
            (layout.wordBytes / 4 * 8) % (layout.scaleBytes / 2) == 0
        else {
            throw EngineError("Embedding row prefetch geometry differs")
        }
        self.ids = ids
        self.layout = layout
        try super.init(
            rows: ids, rowBytes: layout.rowBytes, what: "embedding row", category: "embedding_prefetched_rows", ledger: ledger,
            workers: workers, pool: nil, hold: nil, race: nil, alternateDescending: false, read: read)
    }

    /// The scope's embeddings in token order, identical to `ReferenceWeights.embedding(ids)`.
    package func embedding() throws -> [Float] {
        guard joined else { throw EngineError("Embedding prefetch used before its readers joined") }
        let rowBytes = layout.rowBytes
        let groupSize = layout.wordBytes / 4 * 8 / (layout.scaleBytes / 2)
        var rows: [[Float]] = []
        rows.reserveCapacity(unique.count)
        for slot in unique.indices {
            let row = Data(bytes: payload.advanced(by: slot * rowBytes), count: rowBytes)
            rows.append(
                try ReferenceWeights.dequantizedRow(
                    words: ReferenceWeights.array(row.subdata(in: 0..<layout.wordBytes), UInt32.self),
                    scales: ReferenceWeights.array(row.subdata(in: layout.wordBytes..<(layout.wordBytes + layout.scaleBytes)), UInt16.self),
                    biases: ReferenceWeights.array(row.subdata(in: (layout.wordBytes + layout.scaleBytes)..<rowBytes), UInt16.self),
                    groupSize: groupSize))
        }
        return ids.flatMap { rows[slots[$0]!] }
    }
}

/// Warms the resident dense caches for prefill layers 0..<layers on one background thread, at most
/// `distance` layers ahead of the layer the loop has entered, so the reads overlap the GPU work of
/// earlier layers instead of stalling `acquireWholeLayerWeights`. It only admits what the loop would
/// admit itself, never evicts, and holds no lease: the loop's acquisition stays the authority for
/// validation, geometry and errors. A failed or partial layer is counted and left to the loop.
package final class DenseLayerPrefetch: @unchecked Sendable {
    private let condition = NSCondition()
    private let group = DispatchGroup()
    private var entered = -1, draining = false
    private var layers = 0, reads = 0, incomplete = 0, failures = 0

    /// `prefetch(layer)` returns (tensor reads, complete).
    package init(layers count: Int, distance: Int, prefetch: @escaping @Sendable (Int) throws -> (reads: Int, complete: Bool)) throws {
        guard (1...ModelLayout.shape.layers).contains(count), (0...8).contains(distance) else {
            throw EngineError("Dense layer prefetch bounds differ")
        }
        group.enter()
        let thread = Thread { [self] in
            defer { group.leave() }
            for layer in 0..<count {
                condition.lock()
                while !draining && layer > entered + distance { condition.wait() }
                let stop = layer > entered + distance
                condition.unlock()
                if stop { break }
                do {
                    let result = try prefetch(layer)
                    condition.lock()
                    layers += 1
                    reads += result.reads
                    incomplete += result.complete ? 0 : 1
                    condition.unlock()
                } catch {
                    condition.lock()
                    failures += 1
                    condition.unlock()
                    break
                }
            }
        }
        thread.stackSize = 512 * 1024
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    deinit { _ = finish() }

    /// The loop has entered `layer`; the prefetcher may run up to `layer + distance`.
    package func enter(_ layer: Int) {
        condition.lock()
        entered = max(entered, layer)
        condition.broadcast()
        condition.unlock()
    }

    /// Complete every layer up to the bound of the last entered layer (all of them after a full
    /// loop; at most `distance` more after an early exit), then join the thread.
    package func finish() -> (layers: Int, reads: Int, incomplete: Int, failures: Int) {
        condition.lock()
        draining = true
        condition.broadcast()
        condition.unlock()
        group.wait()
        condition.lock()
        defer { condition.unlock() }
        return (layers, reads, incomplete, failures)
    }
}

/// Sendable handle for the dense prefetcher thread, which calls only the lock-protected
/// resident cache methods behind `ReferenceWeights.prefetchWholeLayer`.
final class HostStageWeights: @unchecked Sendable {
    let weights: ReferenceWeights
    init(_ weights: ReferenceWeights) { self.weights = weights }
}
