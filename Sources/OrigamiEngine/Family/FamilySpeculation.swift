import Foundation

/// A family model whose decode can read a block of drafted tokens at once (NemoChonk, DeepSeek): `verify` returns every
/// row's logits with the bits one-row `forward` gives it and advances the state by all rows; `keepVerified` then keeps
/// the first rows. Taps are a drafter's reads of the streams (none where the model has no drafter that reads them).
package protocol FamilyVerifying: FamilyRunner {
    func reset() throws
    func forward(_ tokens: [Int]) throws -> [Float]
    func verify(_ tokens: [Int]) throws -> [[Float]]
    func keepVerified(_ rows: Int) throws
    var tapLayers: [Int] { get set }
    var tapRows: Int { get set }
    var taps: (first: Int, rows: Int, values: [Float]) { get }
}

/// A source of draft tokens for a family model's speculative decode (`FamilySpeculation`).
package protocol FamilyDrafts: AnyObject {
    /// The target layers whose post-block taps the drafter reads (`NemoChonkModel.tapLayers`), and how many of a pass's
    /// last rows it wants them for (0: none).
    var tapLayers: [Int] { get }
    var tapRows: Int { get }
    /// The conversation read positions `position ..< position + rows`, with their taps ([row][tap][hidden]).
    func read(position: Int, rows: Int, taps: [Float]) throws
    /// Up to `count` tokens guessed to follow `anchor`, the token at `position` not yet read; `history` is the
    /// conversation before it.
    func draft(anchor: Int, position: Int, history: [Int], count: Int) throws -> [Int]
    /// Seconds spent drafting so far.
    var draftSeconds: Double { get }
}

/// Drafts from the conversation itself (prompt lookup): the tokens that followed the last earlier occurrence of its
/// last 3, 2 or 1 tokens and the anchor. Needs no weights; the checks' proposer, and a cheap one for code and tool calls.
package final class FamilyLookupDrafts: FamilyDrafts {
    package let tapLayers: [Int] = []
    package let tapRows = 0
    package let draftSeconds = 0.0
    package init() {}
    package func read(position: Int, rows: Int, taps: [Float]) throws {}
    package func draft(anchor: Int, position: Int, history: [Int], count: Int) throws -> [Int] {
        let all = history + [anchor]
        for n in stride(from: min(4, all.count - 1), through: 2, by: -1) {
            let suffix = all.suffix(n)
            var i = all.count - n - 1
            while i >= 0 {
                if all[i..<i + n].elementsEqual(suffix) { return Array(all[(i + n)...].prefix(count)) }
                i -= 1
            }
        }
        return []
    }
}

/// Speculative decode at exact quality (`ORIGAMI_NEMOCHONK_DRAFTER`, `ORIGAMI_DEEPSEEK_DRAFTER`): where plain decode reads
/// the token it just emitted, this reads it together with drafted tokens in one verify block (`FamilyVerifying.verify`, each row
/// with the bits one-row decode gives it) and hands back the first row's logits. The caller samples from them exactly
/// as it does from plain decode's, with the same random stream; when it emits the next draft, that row's logits are
/// the next ones without any pass, and the first token that differs (or any forced token) keeps only the rows read so
/// far (`keepVerified`) and is read as usual. So every reply, greedy or sampled, is plain decode's, token for token.
/// Drafting pays or stops: rounds and plain steps are timed, and drafting pauses (backing off) while (1 + accepted
/// drafts a round) × a plain step does not beat a round.
package final class FamilySpeculation {
    let model: FamilyVerifying
    let drafts: FamilyDrafts
    /// Most drafts a round (a verify block reads at most 8 rows).
    let maximum: Int
    let stops: Set<Int>
    private var pending: (start: Int, rows: [[Float]], drafts: [Int], taps: [Float], kept: Int)?
    private var plain = 0.0, round = 0.0, accepted = 1.0, rounds = 0
    // The first reply token after a prompt is a plain step with one-off costs; the second is the plain step timed.
    private var pausedUntil = 3, backoff = 32, off = false, produced = 0

    package init(model: FamilyVerifying, drafts: FamilyDrafts, maximum: Int, stops: Set<Int>) {
        self.model = model
        self.drafts = drafts
        self.maximum = min(7, max(1, maximum))
        self.stops = stops
        model.tapLayers = drafts.tapLayers
        model.tapRows = drafts.tapRows
    }

    /// After the prompt: the drafter reads the taps its last pass left.
    package func begin() throws {
        let t = model.taps
        if t.rows > 0 { try drafts.read(position: t.first, rows: t.rows, taps: t.values) }
    }

    /// Reads `token`, just emitted (`produced` tokens so far, `remaining` more allowed) after `history`, the conversation
    /// read so far, and returns the logits after it.
    package func read(_ token: Int, history: [Int], produced: Int, remaining: Int) throws -> [Float] {
        self.produced = produced
        if var p = pending {
            if p.drafts.first == token {
                p.drafts.removeFirst()
                p.kept += 1
                model.speculationCounts.accepted += 1
                pending = p
                if p.drafts.isEmpty { try settle() }
                return p.rows[p.kept - 1]
            }
            try settle()
        }
        if !off, produced >= pausedUntil, remaining > 1 {
            let started = Date()
            let draftedBefore = drafts.draftSeconds
            defer { model.speculationCounts.draftSeconds += drafts.draftSeconds - draftedBefore }
            var guess = try drafts.draft(anchor: token, position: model.position, history: history, count: min(maximum, remaining - 1))
            if let stop = guess.firstIndex(where: { stops.contains($0) || !(0..<model.vocabulary).contains($0) }) {
                guess.removeSubrange(stop...)
            }
            if !guess.isEmpty {
                let start = model.position
                do {
                    let rows = try model.verify([token] + guess)
                    pending = (start, rows, guess, model.taps.values, 1)
                    let seconds = Date().timeIntervalSince(started)
                    model.speculationCounts.roundSeconds += seconds
                    round = rounds == 0 ? seconds : 0.8 * round + 0.2 * seconds
                    rounds += 1
                    model.speculationCounts.rounds += 1
                    model.speculationCounts.drafted += guess.count
                    return rows[0]
                } catch let error as EngineError where error.code == "verify_unsupported" {
                    off = true
                }
            }
        }
        let started = Date()
        let start = model.position
        let logits = try model.forward([token])
        let seconds = Date().timeIntervalSince(started)
        if produced >= 2 { plain = plain == 0 ? seconds : 0.8 * plain + 0.2 * seconds }
        let t = model.taps
        if t.rows > 0 { try drafts.read(position: start, rows: 1, taps: t.values) }
        return logits
    }

    /// Ends a pending block at the rows read so far: the model keeps them, the drafter reads their taps, and the
    /// controller scores the round. Before the state is saved or copied, and when the reply ends.
    package func settle() throws {
        guard let p = pending else { return }
        pending = nil
        try model.keepVerified(p.kept)
        (model as? FamilyRunner)?.keptAttention(verified: p.rows.count, kept: p.kept)
        let width = p.taps.count / p.rows.count
        if width > 0 { try drafts.read(position: p.start, rows: p.kept, taps: Array(p.taps.prefix(p.kept * width))) }
        accepted = 0.8 * accepted + 0.2 * Double(p.kept - 1)
        if rounds >= 4, plain > 0 {
            if (1 + accepted) * plain > round {
                backoff = 32
            } else {
                pausedUntil = produced + backoff
                model.speculationCounts.paused += 1
                backoff = min(512, 2 * backoff)
            }
        }
    }
}
