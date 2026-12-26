import Foundation

/// Row addresses of the PLE n-gram embedding table (`tableRows` rows; Flash: 320,001,536 of 160 values).
/// Each new token gets one row a head (Flash: 16): the first half hash the bigram (token, previous), the rest the trigram
/// (token, previous, the one before); a previous token at or before the most recent EOS (id 248044) is
/// replaced by that id. Only the two previous tokens matter, which is why sequence state keeps a
/// history of two (seeded with two EOS ids).
public enum PLEHash {
    /// Signed wrapping multiply/XOR and Euclidean remainder; an EOS at p only
    /// clears the history for positions after p, exactly as the pinned model.
    public static func rows(
        history: [Int64], newCount: Int, multipliers: [Int64], sizes: [Int64], offsets: [Int64],
        tableRows: Int = QwenShape.flash.pleRows
    ) throws -> [[Int]] {
        guard newCount >= 0, newCount <= history.count, multipliers.count == 3, !sizes.isEmpty, sizes.count % 2 == 0,
            offsets.count == sizes.count, sizes.allSatisfy({ $0 > 0 }), offsets.allSatisfy({ $0 >= 0 })
        else {
            throw EngineError("Invalid PLE hash geometry")
        }
        let heads = sizes.count / 2
        var lastEOS = -1
        var result: [[Int]] = []
        for (position, token) in history.enumerated() {
            var shifted = [token]
            for distance in 1...2 { shifted.append(position - lastEOS - 1 >= distance ? history[position - distance] : 248_044) }
            if position >= history.count - newCount {
                var mixed = shifted[0] &* multipliers[0]
                var row: [Int] = []
                for order in 1...2 {
                    mixed ^= shifted[order] &* multipliers[order]
                    for head in ((order - 1) * heads)..<(order * heads) {
                        var remainder = mixed % sizes[head]
                        if remainder < 0 { remainder += sizes[head] }
                        let (index, overflow) = remainder.addingReportingOverflow(offsets[head])
                        guard !overflow, index >= 0, index < tableRows else { throw EngineError("PLE hash address exceeds table") }
                        row.append(Int(index))
                    }
                }
                result.append(row)
            }
            if token == 248_044 { lastEOS = position }
        }
        return result
    }
}
