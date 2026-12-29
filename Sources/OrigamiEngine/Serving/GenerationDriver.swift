import Foundation

/// Reply rules every model's backend shares.
public enum GenerationDriver {
    /// Prompts and conversations shorter than this are not saved to the disk prompt cache.
    public static let minimumSavedTokens = 512

    /// What `text` adds after the already sent `sent`, compared by Unicode scalars, not characters: a token that adds a
    /// combining mark or a variation selector (or "\n" after "\r") extends the character sent last. Nil when `sent` is no
    /// longer a prefix.
    package static func streamDelta(_ text: String, after sent: String) -> String? {
        // By bytes, which is the same: `sent` ends on a scalar.
        guard text.utf8.starts(with: sent.utf8) else { return nil }
        return String(Substring(text.utf8.dropFirst(sent.utf8.count)))
    }
}

/// One token's text sent on its own thread while the model reads the token. The caller waits before the next token, so
/// sends never overlap and nothing is pending when a reply ends.
package final class SendAhead: @unchecked Sendable {
    private static let queue = DispatchQueue(label: "origami.send", qos: .userInitiated, autoreleaseFrequency: .workItem)
    private let done = DispatchSemaphore(value: 0)
    private var result: Result<Bool, Error> = .success(true)
    package init(_ send: @escaping @Sendable () throws -> Bool) {
        Self.queue.async { [self] in
            result = Result { try send() }
            done.signal()
        }
    }
    /// What the send returned or threw. Called once.
    package func wait() throws -> Bool {
        done.wait()
        return try result.get()
    }
}

/// Teacher-forced agreement of a decode with a reference reply (top-1 agreement of greedy picks).
public struct TeacherAgreement: Codable, Sendable, Equatable {
    public var positions = 0, agreed = 0
    public var firstDifference: Int?
    /// Diagnostic requests only: raw model log-probability at each forced position.
    /// Nil entries expose invalid distributions without emitting non-JSON infinities.
    /// Each arm advances its own recurrent state using the same teacher tokens.
    public var tokenLogProbabilities: [Double?]?
    /// Every position where the request's own pick differed (nil until one does), so agreement can be split by part.
    public var differences: [Int]?
    public init() {}
    package mutating func record(_ own: Int, _ teacher: Int, position: Int, logits: [Float]? = nil) {
        positions += 1
        if own == teacher {
            agreed += 1
        } else {
            firstDifference = firstDifference ?? position
            differences = (differences ?? []) + [position]
        }
        if let logits {
            if tokenLogProbabilities == nil { tokenLogProbabilities = [] }
            tokenLogProbabilities!.append(Self.logProbability(teacher, logits: logits))
        }
    }
    package static func logProbability(_ token: Int, logits: [Float]) -> Double? {
        guard logits.indices.contains(token), logits[token].isFinite,
            logits.allSatisfy({ $0.isFinite || $0 == -.infinity }),
            let top = logits.max(), top.isFinite
        else { return nil }
        let maximum = Double(top)
        let normalizer = logits.reduce(0.0) { $0 + exp(Double($1) - maximum) }
        guard normalizer > 0, normalizer.isFinite else { return nil }
        let result = Double(logits[token]) - maximum - log(normalizer)
        return result.isFinite ? result : nil
    }
}
