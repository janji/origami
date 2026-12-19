import Foundation

/// Ends a think block early: at the request's thinking budget, or once only the answer room is left
/// (max(1024, 15% of the output budget)), so a capped reply ends with an answer, not `length` and no content.
/// The answer room is at most half the output budget (rounded up), so a small cap still thinks, as asked or not.
/// It also ends a block that repeats itself: its last `repeatedTokens` tokens or more equal, token for token, the same
/// number just before them at one distance up to `longestPeriod` (a cycle of paragraphs written again, word for word).
/// A model in that loop writes it until the budget: one production reply spent 709 s and 8,215 tokens, 41% repeats.
public final class ThinkCloser {
    static let longestPeriod = 4096, repeatedTokens = 512
    public static func limit(maximumTokens: Int, budget: Int?) -> Int {
        min(budget ?? .max, maximumTokens - min(max(1024, maximumTokens * 15 / 100), (maximumTokens + 1) / 2))
    }
    private let limit: Int, budget: Int?, end: Int, closing: [Int]
    private var open: Bool
    /// The token that opens the block when the model writes it first (NemoChonk's `[THINK]`): `open` false until then.
    private var opener: Int?
    public private(set) var closedBy: String?
    /// `runs[p - 1]`: how many of the latest tokens equal the token `p` before each; `seen`: tokens counted so far.
    private var runs = [Int](repeating: 0, count: longestPeriod), seen = 0, repeating = false
    public init(open: Bool, maximumTokens: Int, budget: Int?, end: Int, closing: [Int], opener: Int? = nil) {
        self.open = open
        self.opener = opener
        self.budget = budget
        self.end = end
        self.closing = closing
        limit = Self.limit(maximumTokens: maximumTokens, budget: budget)
    }
    /// Tokens to write instead of sampling, given the output so far; nil to sample.
    public func next(_ output: [Int]) -> [Int]? {
        if let first = output.first, let token = opener {
            opener = nil
            open = first == token
        }
        guard open else { return nil }
        if output.last == end {
            open = false
            return nil
        }
        for n in seen..<max(seen, output.count) where n > 0 {
            for p in 1...min(n, Self.longestPeriod) {
                runs[p - 1] = output[n] == output[n - p] ? runs[p - 1] + 1 : 0
                if runs[p - 1] >= max(p, Self.repeatedTokens) { repeating = true }
            }
        }
        seen = max(seen, output.count)
        guard output.count >= limit || repeating else { return nil }
        open = false
        closedBy = output.count < limit ? "repetition" : limit == budget ? "budget" : "answer_room"
        return closing
    }
}
