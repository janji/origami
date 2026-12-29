import Foundation
import OrigamiEngine

/// Saved prompts (`PromptCache`, `PromptCanary`) with states written as every model writes them (`FamilyStateFile`). No
/// model runs and no GPU is asked for: a fixture's state is its logits.
package enum PrefixReuseSelfChecks {
    private static func require(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
        guard try condition() else { throw EngineError(message) }
    }
    private static func rejects(_ body: () throws -> Void) throws {
        do { try body() } catch { return }
        throw EngineError("Invalid prefix operation did not reject")
    }

    // MARK: prompt cache on disk

    private static func cache(
        _ root: URL, _ ledger: MemoryLedger, capacity: Int = 8192, minimumFreeBytes: UInt64 = 0, systemEntries: Int = 0
    ) throws -> PromptCache {
        try PromptCache(
            root: root, epoch: "fixture", entries: 1, systemEntries: systemEntries,
            entryBytes: PromptCache.entryDiskBytes(context: capacity) * 2,
            ledger: ledger, capacity: capacity, minimumFreeBytes: minimumFreeBytes)
    }
    /// Saves `ids` as a model does, in a state of `bytes`.
    private static func saveState(_ cache: PromptCache, _ ids: [Int64], bytes: Int = 4096, epoch: String = "fixture") throws {
        let (tokens, logits) = (ids.map(Int.init), [Float](repeating: 0.5, count: bytes / 4))
        try cache.writeState(tokens: tokens, bytes: FamilyStateFile.bytes([], logits: logits)) {
            try FamilyStateFile.write([], logits: logits, tokens: tokens, epoch: epoch, to: $0)
        }
    }
    /// Whether `ids`' saved state is there and reads back as a model reads it, its tokens and digest checked.
    private static func restores(_ cache: PromptCache, _ ids: [Int64], epoch: String = "fixture") throws -> Bool {
        guard cache.contains(ids[...]), let slot = cache.candidates(for: ids + [1]).first?.slot else { return false }
        let folder = cache.stateFolder(slot)
        let header = try FamilyStateFile.header(folder, epoch: epoch, prompt: ids.map(Int.init) + [1])
        return try FamilyStateFile.read(folder, header: header, into: [])?.first == 0.5
    }
    private static func folder() throws -> URL {
        let url = CheckFixtures.scratch.appendingPathComponent("prompt-cache-" + UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        return url
    }

    /// Entry sizes are the blocks on disk, a save into a pool whose slots are all pinned fails instead of passing
    /// as saved, and low disk ends even when another build's folder cannot be removed.
    package static func promptCacheDiskRules() throws {
        final class Attempt: @unchecked Sendable {
            let cache: PromptCache, ids: [Int64], done = DispatchSemaphore(value: 0)
            var error: Error?
            init(_ cache: PromptCache, _ ids: [Int64]) {
                self.cache = cache
                self.ids = ids
            }
        }
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        let stuck = parent.appendingPathComponent("fedcba9876543210/locked", isDirectory: true)
        defer {
            chmod(stuck.path, 0o700)
            try? FileManager.default.removeItem(at: parent)
        }
        let root = parent.appendingPathComponent("0123456789abcdef")
        try autoreleasepool {
            let cache = try cache(root, ledger, capacity: 32768)
            let first = (0..<600).map { Int64($0 + 1) }
            let second = first + [5]
            try saveState(cache, first, bytes: 8 << 20)
            let bytes = cache.entries.first?.bytes ?? 0
            try require(
                cache.entries.count == 1 && bytes >= 8 << 20 && bytes < 9 << 20, "Entry size is not its blocks on disk: \(cache.entries)")
            try require(cache.keep(first[...], name: "session"), "Keeping the saved prompt failed")
            try rejects { try saveState(cache, second) }
            try require(cache.entries.count == 1 && cache.entries[0].tokens == 600, "A save into a pinned pool changed the pool")
            try FileManager.default.createDirectory(at: stuck, withIntermediateDirectories: true)
            try Data([1]).write(to: stuck.appendingPathComponent("file"))
            try require(chmod(stuck.path, 0o500) == 0, "Locked folder setup failed")
            let low = try Self.cache(root, ledger, capacity: 32768, minimumFreeBytes: UInt64.max / 2)
            _ = low.forget(named: "session")
            let attempt = Attempt(low, second)
            Thread {
                do { try saveState(attempt.cache, attempt.ids) } catch { attempt.error = error }
                attempt.done.signal()
            }.start()
            try require(attempt.done.wait(timeout: .now() + 120) == .success, "Low disk kept retrying a folder it cannot remove")
            try require(
                (attempt.error as? EngineError)?.description.contains("Too little free disk") == true,
                "Low disk did not refuse the save: \(String(describing: attempt.error))")
        }
        try require(ledger.snapshot().reserved == 0, "Prompt cache disk fixture leaked a reservation")
    }

    /// `Index.read` goes on over a restart, and an index whose marks run ahead of it (builds before 3.5.3 restarted it at
    /// 0) gets one counter in order of use again, so the stalest conversation is evicted and not the one in use.
    package static func readCounterOverRestart() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        /// The marks by slot, and the counter, after a start on an index of `entries` (used, mark) and `read`.
        func started(_ name: String, epoch: String = "fixture", read: Int, _ entries: [(Double, Int)]) throws -> (
            [Int: Int], PromptCache.Index
        ) {
            let root = parent.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            let file = root.appendingPathComponent("index.json")
            // Slots 0..<3 hold conversations, the rest system prompts.
            let rows = entries.enumerated().map { n, entry in
                #""\#(n)":{"tokens":1000,"prefix":"\#(n)","used":\#(entry.0),"mark":\#(entry.1)\#(n < 3 ? "" : #","kind":"system""#)}"#
            }
            try Data(#"{"epoch":"\#(epoch)","read":\#(read),"entries":{\#(rows.joined(separator: ","))}}"#.utf8).write(to: file)
            try autoreleasepool {
                _ = try PromptCache(
                    root: root, epoch: "fixture", entries: 3, systemEntries: 2,
                    entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2, ledger: ledger,
                    capacity: 8192, minimumFreeBytes: 0)
            }
            let index = try JSONDecoder().decode(PromptCache.Index.self, from: Data(contentsOf: file))
            return (Dictionary(uniqueKeysWithValues: index.entries.map { (Int($0.key)!, $0.value.mark ?? 0) }), index)
        }
        let kept = try started("0123456789abcdea", read: 5_000, [(1, 1_000), (2, 4_000)])
        try require(kept.1.read == 5_000 && kept.0 == [0: 1_000, 1: 4_000], "A restart changed a sound index: \(kept)")
        // Slot 2 is in use since the counter restarted; 0, 1 and the system prompts 3 and 4 are from before, and 4 after.
        let healed = try started("0123456789abcdeb", read: 100, [(3, 1_000), (2, 900), (6, 90), (1, 800), (5, 20)])
        try require(
            healed.1.read == 1_100 && healed.0 == [3: 800, 1: 900, 0: 1_000, 4: 1_020, 2: 1_090],
            "Marks ahead of the counter were not put in order of use: \(healed)")
        func victim(_ kind: String?) -> Int? {
            PromptCache.slot(for: "new", tokens: 1, kind: kind, entries: healed.1.entries, regular: 3, total: 5, read: healed.1.read ?? 0)
        }
        try require(victim(nil) == 1 && victim("system") == 3, "Not the stalest entries go: \(String(describing: victim(nil)))")
        let other = try started("0123456789abcdec", epoch: "another", read: 5_000, [(1, 1_000)])
        try require(other.1.read ?? 0 == 0 && other.0.isEmpty, "Another epoch's counter was kept: \(other)")
    }

    /// A family engine's saved state goes only when it is proven unusable (`PromptCache.forget(_:after:)`): not for a read
    /// that failed, nor with its drive away, where a failed save keeps it too; and an index that cannot be read at start
    /// costs no saved state.
    package static func readErrorKeepsState() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef")
        let away = parent.appendingPathComponent("away")
        let tokens = Array(1...600)
        let ids = tokens.map(Int64.init)
        func save(_ tokens: [Int], to folder: URL) throws {
            try FamilyStateFile.write([], logits: [1, 2, 3], tokens: tokens, epoch: "fixture", to: folder)
        }
        try autoreleasepool {
            let cache = try cache(root, ledger)
            try cache.writeState(tokens: tokens, bytes: 0) { try save(tokens, to: $0) }
            let state = cache.stateFolder(0)
            func read() throws {
                _ = try FamilyStateFile.read(state, header: FamilyStateFile.header(state, epoch: "fixture", prompt: tokens), into: [])
            }
            func forgotten() throws -> Bool {
                do { try read() } catch { return cache.forget(0, after: error) }
                throw EngineError("A broken saved state was read")
            }
            for file in [FamilyStateFile.dataURL(state), FamilyStateFile.headerURL(state)] {
                try require(chmod(file.path, 0) == 0, "Saved state setup failed")
                try require(try !forgotten() && cache.contains(ids[...]), "An unreadable \(file.lastPathComponent) lost the saved state")
                try require(chmod(file.path, 0o600) == 0, "Saved state setup failed")
            }
            try rejects {
                try cache.writeState(tokens: tokens + [7], replacing: 0, bytes: 0) { _ in
                    try require(rename(root.path, away.path) == 0, "Saved state setup failed")
                    throw EngineError("the drive went")
                }
            }
            try require(try !forgotten() && cache.contains(ids[...]), "A missing drive lost the saved state")
            try require(rename(away.path, root.path) == 0, "Saved state setup failed")
            try read()
        }
        let index = root.appendingPathComponent("index.json")
        try require(chmod(index.path, 0) == 0, "Index setup failed")
        try require(PromptCanary.holdsEntries(root) && !PromptCanary.holdsEntries(parent), "An unreadable index passed for an empty one")
        try autoreleasepool {
            let cache = try cache(root, ledger)
            try require(
                cache.savesOff?.contains("could not be read") == true && cache.entries.isEmpty, "An unreadable index passed for one")
        }
        try require(chmod(index.path, 0o600) == 0, "Index setup failed")
        try autoreleasepool {
            let cache = try cache(root, ledger)
            let state = cache.stateFolder(0)
            try require(
                cache.contains(ids[...]) && FileManager.default.fileExists(atPath: FamilyStateFile.headerURL(state).path),
                "An index that could not be read once cost the saved states")
            // Proven damage still goes: a truncated payload.
            try require(truncate(FamilyStateFile.dataURL(state).path, 4) == 0, "Saved state setup failed")
            do {
                _ = try FamilyStateFile.read(state, header: FamilyStateFile.header(state, epoch: "fixture", prompt: tokens), into: [])
            } catch {
                try require(cache.forget(0, after: error) && !cache.contains(ids[...]), "A truncated saved state was kept: \(error)")
            }
            try require(cache.entries.isEmpty, "A truncated saved state was read")
        }
    }

    /// Another build's folder unused for 14 days goes at start, but not one whose index is there and cannot be read (it may
    /// name or pin prompts): only `origami cache prune` removes that.
    package static func unreadableSiblingIndexKept() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let unreadable = parent.appendingPathComponent("1111111111111111", isDirectory: true)
        let unused = parent.appendingPathComponent("2222222222222222", isDirectory: true)
        for sibling in [unreadable, unused] { try FileManager.default.createDirectory(at: sibling, withIntermediateDirectories: false) }
        let index = unreadable.appendingPathComponent("index.json")
        try Data("{\"layout\": 9}".utf8).write(to: index)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(-20 * 86_400)], ofItemAtPath: index.path)
        try autoreleasepool { _ = try cache(parent.appendingPathComponent("0123456789abcdef"), ledger) }
        try require(!FileManager.default.fileExists(atPath: unused.path), "A build unused for 14 days was not removed")
        try require(FileManager.default.fileExists(atPath: index.path), "A build whose index could not be read was removed")
    }

    /// An index that cannot be read is rebuilt from the slots (each holds its token IDs): the entry comes back, matches only
    /// its own prompt and reads back whole.
    package static func unreadableIndexFromSlot() throws {
        let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef")
        let ids = (0..<600).map { Int64($0 % 1000 + 1) }
        try autoreleasepool { try saveState(cache(root, ledger), ids) }
        try Data("{\"epoch\":".utf8).write(to: root.appendingPathComponent("index.json"))
        try autoreleasepool {
            let reread = try cache(root, ledger)
            try require(
                reread.entries.map(\.tokens) == [600] && reread.contains(ids[...]) && !reread.contains((ids.dropLast() + [7])[...])
                    && FileManager.default.fileExists(atPath: root.appendingPathComponent("index.json.unreadable").path),
                "An unreadable index lost its slot: \(reread.entries)")
            try require(try restores(reread, ids), "A slot of an unreadable index does not read back")
        }
        try require(ledger.snapshot().reserved == 0, "Index rebuild fixture leaked a reservation")
    }

    /// What a cache hit costs on the request's path (`touch`; its durable index write of a few ms goes off the path, and
    /// hits close together share one), on the scratch folder's drive; printed under `measurements`. The queued write
    /// still reaches the disk.
    package static func hitIndexWriteTime() throws {
        let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        try autoreleasepool {
            let cache = try cache(parent.appendingPathComponent("0123456789abcdef"), ledger)
            let ids = (0..<600).map { Int64($0 % 1000 + 1) }
            try saveState(cache, ids)
            let hits = 40
            let index = cache.root.appendingPathComponent("index.json")
            let before = try Data(contentsOf: index)
            var nanoseconds: UInt64 = 0
            for _ in 0..<hits {
                let start = DispatchTime.now().uptimeNanoseconds
                cache.touch(0)
                nanoseconds += DispatchTime.now().uptimeNanoseconds - start
                Thread.sleep(forTimeInterval: 0.002)  // apart, as hits are: most queue a write of their own
            }
            let seconds = Double(nanoseconds) / 1e9 / Double(hits)
            // The queued write lands: the index on disk holds the entry's new last use.
            var written = false
            for _ in 0..<200 where !written {
                Thread.sleep(forTimeInterval: 0.01)
                written = (try? Data(contentsOf: index)).map { $0 != before } ?? false
            }
            try require(cache.entries.count == 1 && written, "A cache hit's last use never reached the index on disk")
            CheckFixtures.measurements.append(["name": "prompt_cache_hit_index_write", "hits": hits, "seconds_per_hit": seconds])
        }
    }

    /// At start: a killed save's staging file and a context-file folder go, a damaged index cannot address a
    /// slot that does not exist, and a folder without permissions (exFAT, FAT) or on a missing drive is refused.
    package static func promptCacheStartRules() throws {
        let ledger = try MemoryLedger(ceiling: 100_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef", isDirectory: true)
        let slot = root.appendingPathComponent("entry-0", isDirectory: true)
        let staging = slot.appendingPathComponent(".checkpoint-killed.tmp")
        try FileManager.default.createDirectory(at: slot, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try FileManager.default.createDirectory(at: root.appendingPathComponent("kv-killed"), withIntermediateDirectories: false)
        try Data([1]).write(to: staging)
        let entry = #"{"tokens":600,"prefix":"x","used":0}"#
        try Data(#"{"epoch":"fixture","entries":{"-1":\#(entry),"0":\#(entry)}}"#.utf8).write(to: root.appendingPathComponent("index.json"))
        let cache = try cache(root, ledger)
        try require(
            !FileManager.default.fileExists(atPath: staging.path)
                && !FileManager.default.fileExists(atPath: root.appendingPathComponent("kv-killed").path),
            "Leftovers of a killed process stayed")
        try require(cache.entries.count == 1 && cache.summary.entries == 1, "A damaged index kept an entry for a slot that does not exist")
        // Fewer regular entries (`prompt_cache_entries` 5, then 3) move the system slots: entries no longer in their
        // pool's slots and slot folders past the last slot go.
        let resized = parent.appendingPathComponent("00112233445566ff", isDirectory: true)
        let last = 3 + PromptCache.systemSlots
        let past = resized.appendingPathComponent("entry-\(last)")
        try FileManager.default.createDirectory(at: past, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let system = #"{"tokens":600,"prefix":"y","used":0,"kind":"system"}"#
        try Data(#"{"epoch":"fixture","entries":{"0":\#(entry),"4":\#(entry),"5":\#(entry),"6":\#(system),"\#(last)":\#(system)}}"#.utf8)
            .write(to: resized.appendingPathComponent("index.json"))
        let smaller = try PromptCache(
            root: resized, epoch: "fixture", entries: 3,
            entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2, ledger: ledger,
            capacity: 8192)
        try require(
            smaller.entries.map(\.kind).sorted() == ["prompt", "system"] && !FileManager.default.fileExists(atPath: past.path),
            "A resized prompt cache kept entries outside their pools: \(smaller.entries.map(\.kind))")
        func refused(_ root: URL, _ text: String) throws {
            do {
                _ = try Self.cache(root, ledger)
                throw EngineError("A data folder was accepted: \(root.path)")
            } catch let error as EngineError where error.code == "invalid_configuration" {
                try require(error.description.contains(text), "Refusal does not say what to do: \(error)")
            }
        }
        // A folder others can write serves without saves, and says what to do, instead of refusing to start.
        let open = parent.appendingPathComponent("fedcba9876543210/entry-0", isDirectory: true)
        try FileManager.default.createDirectory(at: open, withIntermediateDirectories: true)
        try require(chmod(open.path, 0o777) == 0, "Open folder setup failed")
        let unsaved = try Self.cache(open.deletingLastPathComponent(), ledger)
        try require(
            unsaved.savesOff?.contains("not private") == true && unsaved.candidates(for: [1, 2, 3]).isEmpty,
            "An open data folder kept saving")
        _ = unsaved.rememberSystemBlock([7, 8, 9])
        try require(
            !FileManager.default.fileExists(atPath: open.deletingLastPathComponent().appendingPathComponent("system-blocks.json").path),
            "An open data folder got system-prompt token IDs")
        let missing = URL(fileURLWithPath: "/Volumes/origami-missing-\(UUID().uuidString)/data", isDirectory: true)
        try refused(missing, "not connected")
        try require(PromptCache.missingDrive(parent) == nil, "A connected folder reads as a missing drive")
    }

    /// The dashboard's saved prompts (`/v1/prompts`): an entry's tokens read back from its state's header (and refused once the slot holds others), rename to a valid name no other entry has, keep and
    /// release, delete by id with its files (a stale or malformed id refused), and a system prompt's own text found under
    /// any chat template.
    package static func promptCacheEdits() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let root = try folder()
        defer { try? FileManager.default.removeItem(at: root) }
        try autoreleasepool {
            let cache = try PromptCache(
                root: root, epoch: "fixture", entries: 1, systemEntries: 1,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2, ledger: ledger,
                capacity: 8192,
                minimumFreeBytes: 0)
            let chat = (0..<600).map { Int64($0 + 1) }
            let systemTokens = Array(700..<1300)
            func header(_ tokens: [Int], _ folder: URL) throws {
                try JSONEncoder().encode(FamilyStateFile.Header(epoch: "fixture", tokens: tokens, parts: [], logits: 0, sha256: ""))
                    .write(to: FamilyStateFile.headerURL(folder))
            }
            try saveState(cache, chat)
            try cache.writeState(tokens: systemTokens, kind: "system", bytes: 0) { try header(systemTokens, $0) }
            let ids = Dictionary(uniqueKeysWithValues: cache.entries.map { ($0.kind, $0.id) })
            guard let prompt = ids["prompt"], let system = ids["system"] else {
                throw EngineError("Saved entries missing: \(cache.entries)")
            }
            try require(
                try cache.saved(prompt).tokens == chat.map(Int.init) && cache.saved(system).tokens == systemTokens,
                "Saved tokens do not read back")
            try require(try cache.update(system, name: "coder", keep: true).pinned, "Keeping a system prompt failed")
            try rejects { _ = try cache.update(prompt, name: "coder", keep: nil) }
            try rejects { _ = try cache.update(prompt, name: "../x", keep: nil) }
            let kept = try cache.update(prompt, name: "chat", keep: true)
            try require(
                kept.pinned && kept.name == "chat" && cache.entries.first { $0.id == system }?.name == "coder",
                "Rename or keep differs: \(cache.entries)")
            try require(try !cache.update(prompt, name: nil, keep: false).pinned, "Release kept the entry pinned")
            let folder = cache.stateFolder(1)
            try header(Array(1..<601), folder)
            try rejects { _ = try cache.saved(system) }
            for stale in ["1-000000000000", "../1", "", "x", "+" + system, system + "0"] { try rejects { try cache.remove(stale) } }
            try cache.remove(system)
            try require(
                cache.entries.map(\.id) == [prompt] && !FileManager.default.fileExists(atPath: FamilyStateFile.headerURL(folder).path)
                    && FileManager.default.fileExists(atPath: folder.path), "Delete left the entry or its files, or took its folder")
            try rejects { _ = try cache.saved(system) }
        }
        let qwenProbe = "<|im_start|>system\n\u{2}<|im_end|>\n<|im_start|>user\n\u{1}<|im_end|>\n<|im_start|>assistant\n"
        let texts = [
            PromptCache.systemText("<|im_start|>system\nYou code.<|im_end|>\n<|im_start|>user\n", probe: qwenProbe),
            PromptCache.systemText("<|im_start|>system\nYou co", probe: qwenProbe),
            PromptCache.systemText(
                "[gMASK]<sop><|system|>\nBe brief.<|user|>", probe: "[gMASK]<sop><|system|>\n\u{2}<|user|>\n\u{1}<|assistant|>"),
            PromptCache.systemText("plain", probe: "no placeholder"),
        ]
        try require(
            texts.map(\.text) == ["You code.", "You co", "Be brief.", "plain"] && texts.map(\.whole) == [true, false, true, true],
            "System text differs: \(texts)")
        try require(ledger.snapshot().reserved == 0, "Saved prompt edits leaked a reservation")
    }

    /// Each reply saves where its turn starts, its reply and then its prompt; with two kept sessions and an unkept chat
    /// taking turns, every save finds a slot and each kept name moves to its session's newest prompt, at every entry
    /// count `prompt_cache_entries` allows.
    package static func keptSessionsAdvance() throws {
        for context in [8192, 32768, 65536, 131_072, 262_144, 524_288, 1_048_576] {
            for count in context <= 8192 ? [PromptCache.defaultEntries] : Array(PromptCache.entryRange) {
                let regular = PromptCache.regularEntries(context: context, entries: count)
                try require(regular == (context <= 8192 ? 8 : count), "Regular entries at \(context): \(regular)")
                var entries: [String: PromptCache.Entry] = [:]
                var read = 0
                var clock = 0.0
                func save(_ prefix: String, _ tokens: Int) throws -> String {
                    guard
                        let slot = PromptCache.slot(
                            for: prefix, tokens: tokens, kind: nil, entries: entries, regular: regular,
                            total: regular + 4, read: read)
                    else { throw EngineError("A regular save found every slot pinned at \(context)") }
                    let key = String(slot)
                    let previous = entries.removeValue(forKey: key)
                    let same = previous?.prefix == prefix
                    clock += 1
                    entries[key] = PromptCache.Entry(
                        tokens: tokens, prefix: prefix, used: clock, name: same ? previous?.name : nil,
                        pinned: same ? previous?.pinned : nil, mark: read)
                    return key
                }
                for turn in 0..<6 {
                    for session in ["a", "b", "chat"] {
                        read += 1000
                        _ = try save("\(session)\(turn)t", 1900 + 100 * turn)
                        _ = try save("\(session)\(turn)r", 2050 + 100 * turn)
                        let prompt = try save("\(session)\(turn)p", 2000 + 100 * turn)
                        guard session != "chat" else { continue }
                        try require(
                            entries[prompt]?.prefix == "\(session)\(turn)p", "A kept session's prompt was evicted before keep at \(context)"
                        )
                        entries = PromptCache.kept(entries, key: prompt, name: session)
                    }
                }
                try require(
                    entries.values.filter { $0.pinned == true }.map(\.prefix).sorted() == ["a5p", "b5p"],
                    "Kept sessions did not advance at \(context), \(count) entries")
            }
        }
    }

    /// Low disk pauses saves visibly: a save that dropping every entry could not make room for drops none, and sets the
    /// status note with the real numbers, logged once; the next save that fits resumes them, logged once.
    /// Records of 4 MiB whose every byte depends on the key and its position (a hot copy's model, for `diskBudgetGiveBack`).
    private final class Records: HotCopySource, @unchecked Sendable {
        static let bytes = 4 << 20
        static func byte(_ key: Int, _ at: Int) -> UInt8 { UInt8(truncatingIfNeeded: key &* 31 &+ at &* 7 &+ 1) }
        func hotCopyRecordBytes(_ key: Int) -> Int? { (0..<40).contains(key) ? Self.bytes : nil }
        func readHotCopyRecord(_ key: Int, into: UnsafeMutableRawPointer) throws {
            for at in 0..<Self.bytes { into.storeBytes(of: Self.byte(key, at), toByteOffset: at, as: UInt8.self) }
        }
        /// Every record `copy` maps reads back as the model's bytes.
        func check(_ copy: HotCopy) throws -> Bool {
            let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: Self.bytes, alignment: 16384)
            defer { buffer.deallocate() }
            for key in copy.keys {
                try copy.read(key, into: buffer)
                guard buffer.indices.allSatisfy({ buffer[$0] == Self.byte(key, $0) }) else { return false }
            }
            return true
        }
    }

    /// One disk budget per drive (`DiskBudget`): a prompt-cache save short of room with a hot copy on its drive makes the
    /// copy give back exactly the whole records it lacks, a duplicate first, then the least used; the save succeeds, the
    /// copy still serves every other record with the model's bytes (also opened again from disk). A save that fits takes
    /// nothing; without a copy a save short of room pauses as before and counts as skipped. Once the drive has room above
    /// the copy's reserve again, its swaps fill the freed slots.
    package static func diskBudgetGiveBack() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer {
            DiskBudget.shared.freeForChecks = nil
            try? FileManager.default.removeItem(at: parent)
        }
        let floor: UInt64 = 1_000_000_000
        func skipped() -> Int {
            (DiskBudget.shared.report.first { $0["volume"] as? String == DiskBudget.volume(parent) })?["saves_skipped"] as? Int ?? 0
        }
        // No copy on the drive: a save short of room pauses as before, and counts as skipped.
        try autoreleasepool {
            let lone = try PromptCache(
                root: parent.appendingPathComponent("fedcba9876543210"), epoch: "fixture", entries: 2, systemEntries: 0,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
                ledger: ledger, capacity: 8192, minimumFreeBytes: floor)
            let before = skipped()
            lone.freeBytesForChecks = { floor / 2 }
            try rejects { try saveState(lone, (0..<600).map { Int64($0 + 3) }) }
            try require(lone.savesPaused != nil && skipped() == before + 1, "A save without room was not paused and counted")
        }
        try? FileManager.default.removeItem(at: parent.appendingPathComponent("fedcba9876543210"))
        let records = Records()
        let copyFolder = parent.appendingPathComponent("hot")
        let built = try HotCopy.write(source: records, keys: Array(0..<40), folder: copyFolder, identity: "fixture")
        final class Lines: @unchecked Sendable {
            let lock = NSLock()
            var all: [String] = []
        }
        let lines = Lines()
        // Key k is used (k + 1) times; key 7 is also on a faster drive.
        let keeper = HotCopyKeeper(
            source: records, identity: "fixture", copy: built,
            counts: (Dictionary(uniqueKeysWithValues: (0..<40).map { ($0, $0 + 1) }), [:]),
            place: { _ in .folder(copyFolder, drive: "fixture", budget: UInt64(built.bytes), free: 0) },
            attach: { _ in true }, idle: { true }, event: { line in lines.lock.withLock { lines.all.append(line) } })
        defer { keeper.stop(waiting: 3) }
        keeper.redundant = { [7] }
        try autoreleasepool {
            let cache = try PromptCache(
                root: parent.appendingPathComponent("0123456789abcdef"), epoch: "fixture", entries: 2, systemEntries: 0,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
                ledger: ledger, capacity: 8192, minimumFreeBytes: floor)
            let bytes: UInt64 = 4096
            // The drive, all injected: a fixed base plus the slots the copy has emptied (the drive's own block count
            // after a punched hole depends on the volume: local snapshots, shared extents).
            func emptied() -> UInt64 { built.slots.filter { $0.key < 0 }.reduce(UInt64(0)) { $0 + $1.bytes } }
            var base = floor + bytes + 100 << 20
            cache.freeBytesForChecks = { base + emptied() }
            // A save that fits: nothing given back.
            try saveState(cache, (0..<600).map { Int64($0 + 1) }, bytes: Int(bytes))
            try require(built.keys.count == 40 && lines.lock.withLock { lines.all.isEmpty }, "A save that fit made the copy give back")
            // 10 MiB short: three 4 MiB records go, the duplicate (7), then the least used (0, 1).
            base = floor + bytes - 10 << 20
            let skippedBefore = skipped()
            func given() -> UInt64 {
                (DiskBudget.shared.report.first { $0["volume"] as? String == DiskBudget.volume(parent) })?["given_back_bytes"] as? UInt64
                    ?? 0
            }
            let givenBefore = given()
            try saveState(cache, (0..<600).map { Int64($0 + 9) }, bytes: Int(bytes))
            try require(
                emptied() == 3 * UInt64(Records.bytes) && Set(built.keys) == Set(0..<40).subtracting([7, 0, 1])
                    && cache.entries.count == 2,
                "The copy did not give back exactly the 3 least-used records: \(emptied()) bytes, \(built.keys.count) kept")
            try require(
                try records.check(built) && records.check(HotCopy.open(folder: copyFolder, identity: "fixture", source: records)!),
                "A record kept after the give-back read other bytes")
            try require(
                lines.lock.withLock { lines.all.count == 1 && lines.all[0].contains("(3 least-used experts) for a prompt-cache save") },
                "The give-back was not said once: \(lines.lock.withLock { lines.all })")
            let volume = DiskBudget.shared.report.first { $0["volume"] as? String == DiskBudget.volume(parent) }
            try require(
                given() - givenBefore == 3 * UInt64(Records.bytes)
                    && volume?["saves_skipped"] as? Int == skippedBefore
                    && keeper.report["given_back_records"] as? Int == 3,
                "The disk budget did not show the give-back: \(String(describing: volume))")
            // Space returns: the copy's swaps fill the three slots again (none while the drive lacks room above its reserve).
            DiskBudget.shared.freeForChecks = { _ in 0 }
            keeper.trigger()
            Thread.sleep(forTimeInterval: 0.5)
            try require(built.keys.count == 37, "The copy grew back into space a save had just needed")
            DiskBudget.shared.freeForChecks = { _ in 100_000_000_000 }
            keeper.trigger()
            let end = Date().addingTimeInterval(10)
            while built.keys.count < 40, Date() < end { Thread.sleep(forTimeInterval: 0.05) }
            try require(
                Set(built.keys) == Set(0..<40) && emptied() == 0 && (try records.check(built)),
                "The copy did not grow back once space returned: \(built.keys.count) records")
        }
        try require(ledger.snapshot().reserved == 0, "Disk-budget fixture leaked a reservation")
    }

    /// The restore account (`PromptCache.explainRestore`): for each reason a request restored fewer tokens than a save could
    /// have given, the reason and the tokens wanted; none when it restored all a save holds.
    package static func restoreReasons() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        try autoreleasepool {
            let cache = try PromptCache(
                root: parent.appendingPathComponent("0123456789abcdef"), epoch: "fixture", entries: 3, systemEntries: 0,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
                ledger: ledger, capacity: 8192, minimumFreeBytes: 0)
            func ids(_ from: Int, _ count: Int = 600) -> [Int] { (0..<count).map { $0 + from } }
            func reason(_ request: [Int], restored: Int) -> (wanted: Int, reason: String?) {
                cache.explainRestore(request, restored: restored)
                let row = cache.takeRestore()
                return (row?["wanted"] as? Int ?? -1, row?["reason"] as? String)
            }
            // No entry: the previous request's prompt was never saved.
            _ = reason(ids(1), restored: 0)
            let none = reason(ids(1, 700), restored: 0)
            try require(none.wanted == 600 && none.reason == "no_entry", "no entry: \(none)")
            // A saved entry the request extends, restored whole: nothing to explain; not restored: entry_not_used.
            try saveState(cache, ids(1).map(Int64.init))
            let whole = reason(ids(1) + ids(9_000, 100), restored: 600)
            try require(whole.wanted == 600 && whole.reason == nil, "restored whole: \(whole)")
            let unused = reason(ids(1) + ids(9_100, 100), restored: 0)
            try require(unused.wanted == 600 && unused.reason == "entry_not_used", "entry not used: \(unused)")
            // A different prefix: the request leaves the saved tokens at 300.
            let differs = reason(ids(1, 300) + ids(5_000, 400), restored: 0)
            try require(differs.wanted == 300 && differs.reason == "prefix_differs_at=300", "different prefix: \(differs)")
            // The entry evicted.
            cache.forget(cache.candidates(for: ids(1).map(Int64.init)).first!.slot)
            let evicted = reason(ids(1) + ids(9_200, 100), restored: 0)
            try require(evicted.wanted == 600 && evicted.reason == "entry_evicted", "entry evicted: \(evicted)")
            // A save skipped for space.
            cache.freeBytesForChecks = { 0 }
            try rejects { try saveState(cache, ids(20_000).map(Int64.init)) }
            let skipped = reason(ids(20_000) + ids(9_300, 100), restored: 0)
            try require(skipped.wanted == 600 && skipped.reason == "save_skipped_disk", "save skipped: \(skipped)")
            // A save still running when the request looks.
            let gate = DispatchSemaphore(value: 0)
            let entered = DispatchSemaphore(value: 0)
            cache.freeBytesForChecks = {
                entered.signal()
                gate.wait()
                return .max / 4
            }
            let save = ids(30_000).map(Int64.init)
            nonisolated(unsafe) let pending = cache
            let done = DispatchSemaphore(value: 0)
            Thread.detachNewThread {
                try? saveState(pending, save)
                done.signal()
            }
            entered.wait()
            let running = reason(ids(30_000) + ids(9_400, 100), restored: 0)
            // One that leaves that unfinished save's tokens is a different prefix, whatever the save's fate.
            let leaves = reason(ids(30_000, 400) + ids(9_500, 300), restored: 0)
            gate.signal()
            while done.wait(timeout: .now() + 0.01) == .timedOut { gate.signal() }
            try require(running.wanted == 600 && running.reason == "save_not_finished", "save not finished: \(running)")
            try require(leaves.wanted == 400 && leaves.reason == "prefix_differs_at=400", "differs from a running save: \(leaves)")
            let counted = cache.report["restore_fallbacks"] as? [String: Int] ?? [:]
            try require(
                counted == [
                    "no_entry": 1, "entry_not_used": 1, "prefix_differs": 2, "entry_evicted": 1, "save_skipped_disk": 1,
                    "save_not_finished": 1,
                ] && cache.report["restore_lost_tokens"] as? Int == 600 * 5 + 300 + 400,
                "restore counters: \(counted) \(String(describing: cache.report["restore_lost_tokens"]))")
        }
        // After a restart no save has been tried since load: a request about to read 1,000 tokens or more again is held
        // against the saves on disk, and one that changed a single token of a saved conversation (an app's date in its
        // system prompt) says where, with the tokens equal after it counted as wanted.
        try autoreleasepool {
            func open() throws -> PromptCache {
                try PromptCache(
                    root: parent.appendingPathComponent("fedcba9876543210"), epoch: "fixture", entries: 3, systemEntries: 0,
                    entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
                    ledger: ledger, capacity: 8192, minimumFreeBytes: 0)
            }
            let saved = (1...3_000).map { $0 }
            try saveState(open(), saved.map(Int64.init))
            let restarted = try open()
            var request = saved + [9, 9, 9]
            request[1_200] = 7_777
            restarted.explainRestore(request, restored: 1_200)
            let row = restarted.takeRestore()
            try require(
                row?["wanted"] as? Int == 3_000 && row?["reason"] as? String == "prefix_differs_at=1200",
                "one changed token after a restart: \(String(describing: row))")
        }
        try require(ledger.snapshot().reserved == 0, "Restore-reason fixture leaked a reservation")
    }

    /// A family conversation's next end with every slot taken (`PromptCache.writeState`): while the other entries are in
    /// use it replaces its own earlier end, as it always did; an entry not used for an hour goes instead, so the
    /// conversation keeps its last end before the newest; of two earlier ends the older goes.
    package static func conversationKeepsPreviousEnd() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let root = try folder()
        defer { try? FileManager.default.removeItem(at: root) }
        func open() throws -> PromptCache {
            try PromptCache(
                root: root, epoch: "fixture", entries: 4, systemEntries: 0,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2, ledger: ledger,
                capacity: 8192, minimumFreeBytes: 0)
        }
        func chat(_ n: Int, _ count: Int = 600) -> [Int] { (0..<count).map { n * 10_000 + $0 } }
        func save(_ cache: PromptCache, _ tokens: [Int]) throws {
            try cache.writeState(tokens: tokens, replacing: cache.extended(by: tokens.map(Int64.init))?.slot, bytes: 0) { folder in
                try JSONEncoder().encode(FamilyStateFile.Header(epoch: "fixture", tokens: tokens, parts: [], logits: 0, sha256: ""))
                    .write(to: FamilyStateFile.headerURL(folder))
            }
        }
        func holds(_ cache: PromptCache, _ tokens: [Int]) -> Bool { cache.contains(tokens.map(Int64.init)[...]) }
        try autoreleasepool {
            let cache = try open()
            for n in 1...4 { try save(cache, chat(n)) }
            try save(cache, chat(1, 700))
            try require(
                holds(cache, chat(1, 700)) && !holds(cache, chat(1)) && (2...4).allSatisfy { holds(cache, chat($0)) },
                "With every other entry in use a conversation's next end did not replace its own earlier one")
        }
        // Chat 4 has not been used for two hours.
        let file = root.appendingPathComponent("index.json")
        var index = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any] ?? [:]
        var entries = index["entries"] as? [String: [String: Any]] ?? [:]
        let stale = PromptCache.prefixHash(chat(4).map(Int64.init)[...])
        for (key, entry) in entries where entry["prefix"] as? String == stale {
            entries[key]?["used"] = (entry["used"] as? Double ?? 0) - 7_200
        }
        index["entries"] = entries
        try JSONSerialization.data(withJSONObject: index).write(to: file)
        try autoreleasepool {
            let cache = try open()
            try save(cache, chat(1, 800))
            try require(
                holds(cache, chat(1, 800)) && holds(cache, chat(1, 700)) && !holds(cache, chat(4)) && holds(cache, chat(2))
                    && holds(cache, chat(3)), "An entry unused for two hours did not give its slot to the conversation's previous end")
            try save(cache, chat(1, 900))
            try require(
                holds(cache, chat(1, 900)) && holds(cache, chat(1, 800)) && !holds(cache, chat(1, 700)) && holds(cache, chat(2))
                    && holds(cache, chat(3)), "Of two earlier ends the older did not go")
        }
    }

    package static func savesPauseOnLowDisk() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        try autoreleasepool {
            let cache = try PromptCache(
                root: parent.appendingPathComponent("0123456789abcdef"), epoch: "fixture", entries: 2, systemEntries: 0,
                entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
                ledger: ledger, capacity: 8192, minimumFreeBytes: 10_000_000_000)
            var lines: [String] = []
            var free: UInt64 = 1_000_000_000_000
            cache.log = { lines.append($0) }
            cache.freeBytesForChecks = { free }
            try saveState(cache, (0..<600).map { Int64($0 + 1) })
            free = 4_000_000_000
            for offset in [7, 9] { try rejects { try saveState(cache, (0..<600).map { Int64($0 + offset) }) } }
            let note = cache.report["saves_paused"] as? String ?? ""
            try require(cache.entries.count == 1, "A save that could not fit dropped the saved prompt")
            try require(
                note.hasPrefix("conversation saves are paused: 4.0 GB free, and a save keeps 10.0 GB free plus its image (")
                    && lines == ["prompt cache: " + note], "Paused saves were not said once with their numbers: \(lines)")
            free = 1_000_000_000_000
            try saveState(cache, (0..<600).map { Int64($0 + 7) })
            try require(
                cache.savesPaused == nil && cache.report["saves_paused"] is NSNull
                    && lines.last == "prompt cache: conversation saves resumed" && lines.count == 2, "Resumed saves were not said: \(lines)"
            )
        }
        try require(ledger.snapshot().reserved == 0, "Paused-save fixture leaked a reservation")
    }

    /// A save that fails before publishing (here: no room) keeps the entry and image it would have replaced.
    package static func failedSaveKeepsPrevious() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef")
        try autoreleasepool {
            let first = (0..<600).map { Int64($0 + 1) }
            let other = (0..<600).map { Int64($0 + 7) }
            try saveState(cache(root, ledger), first)
            let low = try cache(root, ledger, minimumFreeBytes: UInt64.max / 2)
            try rejects { try saveState(low, other) }
            try require(low.entries.count == 1 && low.entries[0].tokens == 600, "A failed save dropped the entry it would have replaced")
            try require(try restores(low, first), "A failed save damaged the state it would have replaced")
        }
        try require(ledger.snapshot().reserved == 0, "Failed-save fixture leaked a reservation")
    }

    // Saved prompts across upgrades (`PromptCanary`): fake builds are executable digests, probes return canaries.
    private static func canaryCache(_ root: URL, _ ledger: MemoryLedger, build: String, epoch: String = "fixture") throws -> PromptCache {
        try PromptCache(
            root: root, epoch: epoch, entries: 2, systemEntries: 0,
            entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2,
            ledger: ledger, capacity: 8192, minimumFreeBytes: 0, build: build)
    }
    /// The canary of fixed logits; `perturbed` flips one logit's lowest bit (a build with one kernel changed).
    private static func canary(perturbed: Bool = false) -> String {
        var logits: [[Float]] = [[0.25, -1.5, 3], [7, 0.125, -2]]
        if perturbed { logits[1][1] = logits[1][1].nextUp }
        return PromptCanary.digest(logits: logits)
    }
    private static func noProbe() throws -> String { throw EngineError("A build its folder's canary lists ran the probe") }
    /// Every file of a folder with its bytes' SHA-256: nothing of it may change.
    private static func snapshot(_ folder: URL) -> [String: Data] {
        var files: [String: Data] = [:]
        for case let url as URL in FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil) ?? .init()
        where (try? url.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true {
            files[url.path] = (try? Data(contentsOf: url)) ?? Data("unreadable".utf8)
        }
        return files
    }

    /// A build's idle probe writes its folder's canary (`canaryWhenIdle` with its idle time 0 and on the caller's thread).
    /// A cache held closed for the load-time probe opens with what the server made meanwhile intact: a folder for
    /// the conversation's files is made under `frontierParent` before `settle` (as a model makes it at load), and
    /// after `settle` a file is made in it, a prompt is saved, and the next start restores it.
    /// On (a) a new folder probed at load (`ORIGAMI_TEST_CANARY_AT_LOAD`), (b) a folder whose canary matches (an
    /// upgrade) and (c) a refused canary's own folder.
    package static func canaryOpensForSaves() throws {
        let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef", isDirectory: true)
        for (n, (build, probe, forced)) in [
            ("build-a", canary(), true), ("build-b", canary(), false), ("build-c", canary(perturbed: true), false),
        ]
        .enumerated() {
            try autoreleasepool {
                if forced { setenv("ORIGAMI_TEST_CANARY_AT_LOAD", "1", 1) }
                let cache = try canaryCache(root, ledger, build: build)
                unsetenv("ORIGAMI_TEST_CANARY_AT_LOAD")  // the switch probes at every load: the next start here runs without it
                try require(cache.savesOff == PromptCache.checking, "Case \(n): the cache was not held closed for the probe")
                let files = cache.frontierParent.appendingPathComponent("files-\(n)", isDirectory: true)
                try FileManager.default.createDirectory(at: files, withIntermediateDirectories: false)
                cache.settle { probe }
                try require(
                    cache.savesOff == nil && (n == 2) == (cache.root.lastPathComponent != root.lastPathComponent),
                    "Case \(n): \(cache.savesOff ?? "folder")")
                do { try Data([1]).write(to: files.appendingPathComponent("rows")) } catch {
                    throw EngineError("Case \(n): after the probe the conversation's file could not be made: \(error)")
                }
                let ids = (1...600).map { Int64($0 + n * 1_000) }
                try saveState(cache, ids)
                let next = try canaryCache(root, ledger, build: build)
                next.settle(probe: noProbe)
                try require(next.candidates(for: ids).count == 1, "Case \(n): the next start did not find the save")
            }
        }
    }

    private static func idleCanary(_ cache: PromptCache, _ probe: @escaping () throws -> String = { canary() }) {
        cache.canaryIdle = 0
        cache.canaryWhenIdle(idle: true, blocked: false, wait: true, critical: { false }, probe: probe)
    }

    /// Two builds (other executables) of one arithmetic share saved prompts once the second's canary matches the first's.
    /// A new folder runs no probe at load: its build is listed at once. Build B arriving before the canary exists cannot
    /// check and saves in its own folder; the folder reads as not checked yet for it, never unusable. Build A's idle probe
    /// does not run while busy, gives way to a request (cancelled) and is tried again, then writes the canary. Build B's
    /// load then runs the probe, says so first, and restores both of A's saves; the canary lists both,
    /// neither probes again, and B on another macOS build probes once more.
    package static func canarySharedByBuilds() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef", isDirectory: true)
        let chat = (1...600).map(Int64.init)
        let second = Array(700..<1300)
        let (a, b, newOS) = ("build-a macOS 1", "build-b macOS 1", "build-b macOS 2")
        try require(
            PromptCanary.build.hasPrefix(PromptCanary.executable)
                && PromptCanary.build.hasSuffix(ProcessInfo.processInfo.operatingSystemVersionString),
            "A canary's build is not the executable and the macOS build")
        try autoreleasepool {
            let first = try canaryCache(root, ledger, build: a)
            first.settle(probe: noProbe)
            try require(
                first.savesOff == nil
                    && PromptCanary.marker(root) == .init(arithmetic: ArithmeticDigest.family.value, canary: nil, builds: [a]),
                "A new folder was not this build's at once: \(first.savesOff ?? "")")
            try saveState(first, chat)
            try first.writeState(tokens: second, bytes: 4) {
                try FamilyStateFile.write([], logits: [0.5], tokens: second, epoch: "fixture", to: $0)
            }
        }
        try require(
            PromptCanary.whyUnreadable(root, build: a) == nil && PromptCanary.whyUnreadable(root, build: b) == nil
                && PromptCanary.notCheckedYet(root, build: a) == nil && PromptCanary.notCheckedYet(root, build: b) != nil,
            "A folder without its canary yet does not read as usable for its build and not checked yet for another")
        try autoreleasepool {
            let early = try canaryCache(root, ledger, build: b)
            early.settle(probe: noProbe)
            try require(
                early.root.lastPathComponent == PromptCanary.ownFolder(root, build: b).lastPathComponent
                    && early.canaryNote?.contains("no canary yet") == true && early.candidates(for: chat).isEmpty,
                "A build arriving before the canary did not save in its own folder and say so")
        }
        try autoreleasepool {
            let first = try canaryCache(root, ledger, build: a)
            first.canaryIdle = 0
            // Not while busy, blocked by other work, or under critical memory pressure (the Mac's own level plays no part).
            first.canaryWhenIdle(idle: false, blocked: false, wait: true, critical: { false }, probe: noProbe)
            first.canaryWhenIdle(idle: true, blocked: true, wait: true, critical: { false }, probe: noProbe)
            first.canaryWhenIdle(idle: true, blocked: false, wait: true, critical: { true }, probe: noProbe)
            idleCanary(first) { throw IOOperationCancelled() }
            try require(PromptCanary.marker(root)?.canary == nil, "A cancelled idle probe wrote a canary")
            idleCanary(first)
            try require(PromptCanary.marker(root)?.canary == canary(), "The idle probe was not tried again or wrote no canary")
        }
        try autoreleasepool {
            let later = try canaryCache(root, ledger, build: b)
            try require(later.candidates(for: chat).isEmpty, "Build B read saved prompts before its canary")
            var lines: [String] = []
            later.log = { lines.append($0) }
            later.settle {
                guard lines.contains(where: { $0.contains(PromptCache.checking) }) else { throw EngineError("The probe ran unannounced") }
                return canary()
            }
            try require(
                lines.contains { $0.contains("checked against the folder's canary in") } && later.root == root.resolvingSymlinksInPath(),
                "Build B was not checked against the canary: \(lines)")
            let found = later.candidates(for: chat)
            try require(found.count == 1 && (try restores(later, chat)), "Build B did not restore build A's chat")
            let slot = later.entries.first { $0.tokens == second.count }.flatMap { Int($0.id.split(separator: "-")[0]) }
            let folder = try slot.map { later.stateFolder($0) } ?? { throw EngineError("Build B lost build A's second save") }()
            let header = try FamilyStateFile.header(folder, epoch: "fixture", prompt: second + [1])
            try require(try FamilyStateFile.read(folder, header: header, into: []) == [0.5], "Build B did not read build A's second save")
        }
        try require(
            PromptCanary.marker(root)?.builds == [a, b] && PromptCanary.whyUnreadable(root, build: b) == nil
                && PromptCanary.notCheckedYet(root, build: b) == nil,
            "The canary does not list both builds")
        // The same build on a known folder does no extra work; on another macOS build it proves the canary again.
        for build in [a, b] {
            try autoreleasepool {
                let again = try canaryCache(root, ledger, build: build)
                try require(again.savesOff == nil && !again.candidates(for: chat).isEmpty, "A listed build found its folder closed")
                again.settle(probe: noProbe)
                try require(again.savesOff == nil, "A listed build ran its probe")
            }
        }
        try autoreleasepool {
            let updated = try canaryCache(root, ledger, build: newOS)
            var probes = 0
            updated.settle {
                probes += 1
                return canary()
            }
            try require(probes == 1 && PromptCanary.marker(root)?.builds == [a, b, newOS], "A new macOS build did not prove the canary")
        }
    }

    /// A context folder on exFAT (a 16 MB disk image made here) does not report an open file as unlinked, which the
    /// conversation's files require (`st_nlink` 0): there they go to a
    /// private temporary folder on the Mac's own drive, so prompts are reused within a run. On APFS they stay beside the
    /// saved prompts.
    package static func frontiersOffExFAT() throws {
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let image = parent.appendingPathComponent("fat.dmg")
        let mount = parent.appendingPathComponent("fat", isDirectory: true)
        try FileManager.default.createDirectory(at: mount, withIntermediateDirectories: false)
        func hdiutil(_ arguments: [String]) -> Bool {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
            process.arguments = arguments
            process.standardOutput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
            guard (try? process.run()) != nil else { return false }
            process.waitUntilExit()
            return process.terminationStatus == 0
        }
        guard hdiutil(["create", "-quiet", "-size", "16m", "-fs", "ExFAT", "-volname", "OrigamiFat", image.path]),
            hdiutil(["attach", "-quiet", "-nobrowse", "-mountpoint", mount.path, image.path])
        else { throw FixtureUnavailable(description: "no exFAT disk image (hdiutil)") }
        defer {
            PromptCache.removeTemporaryFolders()
            _ = hdiutil(["detach", "-quiet", "-force", mount.path])
        }
        try require(
            !PromptCache.keepsUnlinkedFiles(mount) && PromptCache.keepsUnlinkedFiles(parent)
                && (try FileManager.default.contentsOfDirectory(atPath: mount.path)).allSatisfy { !$0.hasPrefix(".unlink-probe") },
            "The unlink probe did not tell exFAT from APFS, or left its file")
        let ledger = try MemoryLedger(ceiling: 4_000_000_000, transientMargin: 0)
        for (root, away) in [(mount.appendingPathComponent("prompts"), true), (parent.appendingPathComponent("prompts"), false)] {
            try autoreleasepool {
                let cache = try cache(root, ledger)
                let place = cache.frontierParent.resolvingSymlinksInPath().path
                try require(
                    away
                        ? !place.hasPrefix(mount.resolvingSymlinksInPath().path) && PromptCache.keepsUnlinkedFiles(cache.frontierParent)
                        : place == cache.root.path && PromptCache.keepsUnlinkedFiles(cache.root),
                    "The conversation's files go to \(place) for a context folder \(away ? "on exFAT" : "on APFS")")
            }
        }
    }

    /// A server that is never idle (an agent's back-to-back turns, the idle probe never due) writes its folder's canary
    /// at its stop (`canaryAtStop`), once, and only with something saved; the next build is checked against it and
    /// restores the save.
    package static func canaryAtStop() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef", isDirectory: true)
        let ids = (1...600).map(Int64.init)
        try autoreleasepool {
            let busy = try canaryCache(root, ledger, build: "build-a")
            busy.settle(probe: noProbe)
            var probes = 0
            let probe = {
                probes += 1
                return canary()
            }
            busy.canaryAtStop(probe: probe)  // nothing saved yet: nothing to vouch for
            try saveState(busy, ids)
            for idle in [false, true, false, true] {
                busy.canaryWhenIdle(idle: idle, blocked: false, wait: true, critical: { false }, probe: probe)
            }
            try require(probes == 0 && PromptCanary.marker(root)?.canary == nil, "A probe ran before the stop")
            var lines: [String] = []
            busy.log = { lines.append($0) }
            busy.canaryAtStop(probe: probe)
            busy.canaryAtStop(probe: probe)
            try require(
                probes == 1 && PromptCanary.marker(root)?.canary == canary() && lines.contains { $0.contains("canary at its stop") },
                "The stop wrote no canary, or probed twice (\(probes)): \(lines)")
        }
        try autoreleasepool {
            let next = try canaryCache(root, ledger, build: "build-b")
            var lines: [String] = []
            next.log = { lines.append($0) }
            next.settle { canary() }
            try require(
                lines.contains { $0.contains("checked against the folder's canary in") } && next.candidates(for: ids).count == 1,
                "The next build did not accept the stop's canary: \(lines)")
        }
    }

    /// A build whose canary differs (one logit's lowest bit) is refused: one loud line, nothing of the shared folder
    /// restored, written or removed, its saves go to its own folder, a restore says why the shared save is not used, and
    /// at its next start it goes to its own folder without a probe. Another arithmetic is another folder, read as
    /// another build's; a folder from before (no canary) is ignored, said so, and still removed after 14 days unused.
    package static func canaryRefusedAndOlderFolders() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef", isDirectory: true)
        let saved = (1...600).map(Int64.init)
        try autoreleasepool {
            let a = try canaryCache(root, ledger, build: "build-a")
            try saveState(a, saved)
            idleCanary(a)
        }
        let before = snapshot(root)
        try autoreleasepool {
            let c = try canaryCache(root, ledger, build: "build-c")
            var lines: [String] = []
            c.log = { lines.append($0) }
            c.settle { canary(perturbed: true) }
            try require(
                lines.contains { $0.contains("WARNING") && $0.contains("different bits") }
                    && c.root.lastPathComponent != root.lastPathComponent && c.savesOff == nil,
                "A different canary was not refused loudly: \(lines)")
            try require(c.candidates(for: saved).isEmpty, "A refused build found the shared folder's prompts")
            try saveState(c, (2_001...2_600).map(Int64.init))
            c.explainRestore(saved.map(Int.init) + [7], restored: 0)
            let row = c.takeRestore()
            try require(
                row?["reason"] as? String == "saved_by_other_build" && row?["reason_words"] as? String == PromptCanary.otherArithmetic
                    && row?["wanted"] as? Int == saved.count,
                "A restore did not say the save is another build's: \(row ?? [:])")
            try require(
                PromptCanary.whyUnreadable(root, build: "build-c") == PromptCanary.otherArithmetic, "The refused folder reads as readable")
        }
        try require(snapshot(root) == before, "The refused folder changed")
        try autoreleasepool {
            let c = try canaryCache(root, ledger, build: "build-c")
            try require(
                c.root.lastPathComponent == PromptCanary.ownFolder(root, build: "build-c").lastPathComponent
                    && c.candidates(for: (2_001...2_600).map(Int64.init)).count == 1,
                "A refused build did not go back to its own folder")
            c.settle(probe: noProbe)
        }
        // Another arithmetic keys another folder; its prompts read as another build's.
        let other = parent.appendingPathComponent(String(PromptCanary.epoch("settings", arithmetic: "other").prefix(16)))
        try require(
            PromptCanary.epoch("settings", arithmetic: "other")
                != PromptCanary.epoch("settings", arithmetic: ArithmeticDigest.family.value),
            "The arithmetic digest does not key the folder")
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        try require(
            PromptCanary.write(.init(arithmetic: "other", canary: canary(), builds: ["build-a"]), to: other)
                && PromptCanary.whyUnreadable(other, build: "build-a") == PromptCanary.otherArithmetic,
            "Another arithmetic's folder reads as readable")
        // A folder from before upgrades kept saved prompts (no canary): not read, said so, removed after 14 days unused.
        let old = parent.appendingPathComponent("00112233445566ff", isDirectory: true)
        let kept = parent.appendingPathComponent("00112233445566fe", isDirectory: true)
        let entry = #"{"tokens":600,"prefix":"\#(PromptCache.prefixHash(saved[...]))","used":0}"#
        for (folder, pinned) in [(old, false), (kept, true)] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let pin = pinned ? #","pinned":true"# : ""
            let index = folder.appendingPathComponent("index.json")
            try Data(#"{"epoch":"old","entries":{"0":\#(entry.dropLast())\#(pin)}}}"#.utf8).write(to: index)
            try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -15 * 86_400)], ofItemAtPath: index.path)
        }
        // A 3.1 family marker (model, key, build) has no canary fields.
        try Data(#"{"model":"m","family_key":"k","context":8192,"build":"0123456789abcdef"}"#.utf8)
            .write(to: old.appendingPathComponent(PromptCanary.file))
        try require(
            PromptCanary.whyUnreadable(old, build: "build-a") == PromptCanary.beforeUpgrades, "An executable-keyed folder reads as readable"
        )
        try autoreleasepool {
            let fresh = parent.appendingPathComponent("fedcba9876543210", isDirectory: true)
            let d = try canaryCache(fresh, ledger, build: "build-d", epoch: "new")
            d.settle { canary() }
            try require(
                !FileManager.default.fileExists(atPath: old.path) && FileManager.default.fileExists(atPath: kept.path),
                "The 14-day rule did not remove the old unpinned folder, or removed a pinned one")
            d.explainRestore(saved.map(Int.init) + [7], restored: 0)
            let row = d.takeRestore()
            try require(
                row?["reason"] as? String == "saved_by_other_build" && row?["reason_words"] as? String == PromptCanary.beforeUpgrades
                    && d.unusableNote?.contains("saved before upgrades kept saved prompts") == true,
                "A restore or the start did not say the save predates the canary: \(d.unusableNote ?? "no note")")
            try saveState(d, saved)
            idleCanary(d)
        }
        // Its own save of that prompt, made before a restart and evicted after it: evicted, not another build's.
        try autoreleasepool {
            let d = try canaryCache(parent.appendingPathComponent("fedcba9876543210"), ledger, build: "build-d", epoch: "new")
            try require(d.contains(saved[...]), "The restart lost the save")
            for start in [3_001, 5_001] { try saveState(d, (start..<start + 600).map(Int64.init)) }
            d.explainRestore(saved.map(Int.init) + [7], restored: 0)
            let row = d.takeRestore()
            try require(
                !d.contains(saved[...]) && row?["reason"] as? String == "entry_evicted" && row?["wanted"] as? Int == saved.count,
                "An evicted save read as another build's: \(row ?? [:])")
        }
        // An empty folder with another build's canary holds nothing to protect: no probe at load, and it becomes this build's.
        try autoreleasepool {
            let empty = parent.appendingPathComponent("0123456789abcdee", isDirectory: true)
            try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
            _ = PromptCanary.write(.init(arithmetic: ArithmeticDigest.family.value, canary: canary(), builds: ["build-x"]), to: empty)
            let e = try canaryCache(empty, ledger, build: "build-e")
            e.settle(probe: noProbe)
            try require(
                e.savesOff == nil
                    && PromptCanary.marker(empty) == .init(arithmetic: ArithmeticDigest.family.value, canary: nil, builds: ["build-e"]),
                "An empty folder ran the probe at load or kept another build's canary")
        }
    }

    /// Saves whose key moved while their bits did not (3.1.8.3's single digest, a refresh) are kept: `adopt` renames the
    /// earlier key's folder to the new key and says which identity they were written under; the next build is not in
    /// its canary, so it probes before reading, then restores the state under that identity. Adopting again changes
    /// nothing; a folder another server holds, or a new key that already has a folder, is left alone.
    package static func adoptsEarlierKey() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        func key(_ digest: String, _ settings: String = "settings") -> (epoch: String, url: URL) {
            let epoch = PromptCanary.epoch(settings, arithmetic: digest)
            return (epoch, parent.appendingPathComponent(String(epoch.prefix(16)), isDirectory: true))
        }
        let (old, new) = (key("before"), key("now"))
        let saved = (1...600).map(Int64.init)
        // Saved by another process: this one holds every folder it opened (`PromptCache.inUse`), so the folder is a copy.
        let made = try folder()
        defer { try? FileManager.default.removeItem(at: made) }
        try autoreleasepool {
            let a = try canaryCache(made.appendingPathComponent("0123456789abcdef"), ledger, build: "build-a", epoch: old.epoch)
            try saveState(a, saved, epoch: old.epoch)
            idleCanary(a)
            try FileManager.default.copyItem(at: a.root, to: old.url)
        }
        let written = PromptCanary.adopt(new.url, epoch: new.epoch, model: "m", arithmetic: "now", from: [(old.epoch, "m")])
        try require(
            written == (old.epoch, "m") && !FileManager.default.fileExists(atPath: old.url.path)
                && PromptCanary.marker(new.url)?.arithmetic == "now" && PromptCanary.marker(new.url)?.builds == ["build-a"],
            "The earlier key's folder was not adopted under the new key")
        try autoreleasepool {
            let b = try canaryCache(new.url, ledger, build: "build-b", epoch: written.epoch)
            try require(b.candidates(for: saved).isEmpty, "An adopted folder was read before its canary")
            var probes = 0
            b.settle {
                probes += 1
                return canary()
            }
            try require(
                try probes == 1 && restores(b, saved, epoch: written.epoch), "The adopted save was not restored after the canary")
        }
        let again = PromptCanary.adopt(new.url, epoch: new.epoch, model: "m", arithmetic: "now", from: [(old.epoch, "m")])
        try require(again == written, "Adopting again changed the identity")
        // A folder a server holds stays where it is; so does an earlier key when the new one has a folder.
        let (held, target) = (key("before", "other"), key("now", "other"))
        try autoreleasepool {
            let server = try canaryCache(held.url, ledger, build: "build-a", epoch: held.epoch)
            let kept = PromptCanary.adopt(target.url, epoch: target.epoch, model: "m", arithmetic: "now", from: [(held.epoch, "m")])
            try require(
                kept == (target.epoch, "m") && FileManager.default.fileExists(atPath: held.url.path)
                    && !FileManager.default.fileExists(atPath: target.url.path),
                "A folder another server holds was adopted")
            withExtendedLifetime(server) {}
        }
        try FileManager.default.createDirectory(at: target.url, withIntermediateDirectories: true)
        let own = PromptCanary.adopt(target.url, epoch: target.epoch, model: "m", arithmetic: "now", from: [(held.epoch, "m")])
        try require(
            own == (target.epoch, "m") && FileManager.default.fileExists(atPath: held.url.path), "An existing key's folder was replaced")
    }

    /// An entry counts the requests that started from it, over a restart and over a new save of the same prompt; an index
    /// from before the count reads as none.
    package static func restoreCount() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let parent = try folder()
        defer { try? FileManager.default.removeItem(at: parent) }
        let root = parent.appendingPathComponent("0123456789abcdef", isDirectory: true)
        let ids = (1...600).map(Int64.init)
        func counts(_ cache: PromptCache) -> [Int] { cache.entries.map(\.restores) }
        try autoreleasepool {
            let cache = try canaryCache(root, ledger, build: "build-a")
            cache.settle(probe: noProbe)
            try saveState(cache, ids)
            try require(counts(cache) == [0], "A new entry counts \(counts(cache)) restores")
            for _ in 0..<2 { cache.touch(cache.candidates(for: ids)[0].slot) }
            try saveState(cache, ids)
            try require(
                counts(cache) == [2] && PromptCache.wire(cache.entries[0])["restores"] as? Int == 2, "Two restores count \(counts(cache))")
        }
        try autoreleasepool {
            let cache = try canaryCache(root, ledger, build: "build-a")
            cache.settle(probe: noProbe)
            try require(counts(cache) == [2], "After a restart two restores count \(counts(cache))")
        }
        let old = try JSONDecoder().decode(PromptCache.Entry.self, from: Data(#"{"tokens":600,"prefix":"x","used":1}"#.utf8))
        try require(old.restores == nil, "An entry from before the count has one")
    }

    /// With every slot taken, a tool loop's end replaces the loop's earlier one and leaves the turn's; the next turn's end
    /// replaces the turn's.
    package static func turnEnds() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let root = try folder()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = try canaryCache(root, ledger, build: "build-a")
        cache.settle(probe: noProbe)
        let chat = (1...3_000).map(Int64.init)
        func save(_ count: Int, kind: String?) throws {
            let (ids, logits) = (Array(chat.prefix(count)), [Float](repeating: 0.5, count: 1024))
            try cache.writeState(
                tokens: ids.map(Int.init), kind: kind, replacing: cache.extended(by: ids, kind: kind)?.slot,
                bytes: FamilyStateFile.bytes([], logits: logits)
            ) { try FamilyStateFile.write([], logits: logits, tokens: ids.map(Int.init), epoch: "fixture", to: $0) }
        }
        func kept() -> [String] { cache.entries.sorted { $0.tokens < $1.tokens }.map { "\($0.kind) \($0.tokens)" } }
        try save(600, kind: PromptCache.turnKind)
        try require(cache.hasFreeSlot, "One entry of two slots leaves none free")
        try save(800, kind: nil)
        try require(!cache.hasFreeSlot, "Two entries of two slots leave one free")
        try save(1_000, kind: nil)
        try require(kept() == ["turn 600", "prompt 1000"], "The loop's next end left \(kept())")
        try save(2_000, kind: PromptCache.turnKind)
        try require(kept() == ["prompt 1000", "turn 2000"], "The next turn's end left \(kept())")
        try require(
            cache.longest(for: chat.map(Int.init)) == 2_000 && cache.longest(for: chat.prefix(1_500).map(Int.init)) == 1_000
                && cache.longest(for: [7]) == 0, "The longest saved prefix is not the one kept")
    }

    /// A build of another arithmetic digest keeps an earlier build's folder when it reproduces the canary, under this
    /// build's key and with the saves readable. One it does not reproduce, one without a canary and one of other settings
    /// stay byte for byte as they are, the last two without a probe.
    package static func adoptsReproducedCanary() throws {
        let ledger = try MemoryLedger(ceiling: 2_000_000_000, transientMargin: 0)
        let saved = (1...600).map(Int64.init)
        let now = PromptCanary.epoch("settings", arithmetic: "now")
        for (what, probed, hasCanary, from, adopted) in [
            ("reproduced", canary(), true, "settings", true), ("reproduced, an earlier form of the key", canary(), true, "older", true),
            ("not reproduced", canary(perturbed: true), true, "settings", false), ("no canary", canary(), false, "settings", false),
            ("other settings", canary(), true, "another model", false),
        ] {
            let parent = try folder()
            let made = try folder()
            defer { for url in [parent, made] { try? FileManager.default.removeItem(at: url) } }
            let old = PromptCanary.epoch(from, arithmetic: "before")
            let source = parent.appendingPathComponent(String(old.prefix(16)), isDirectory: true)
            let target = parent.appendingPathComponent(String(now.prefix(16)), isDirectory: true)
            // Saved by another process (`adoptsEarlierKey`): a copy, its marker naming that build's arithmetic.
            try autoreleasepool {
                let a = try canaryCache(made.appendingPathComponent("0123456789abcdef"), ledger, build: "build-a", epoch: old)
                try saveState(a, saved, epoch: old)
                if hasCanary { idleCanary(a) }
                try FileManager.default.copyItem(at: a.root, to: source)
            }
            guard var marker = PromptCanary.marker(source) else { throw EngineError("\(what): the fixture has no marker") }
            marker.arithmetic = "before"
            try require(PromptCanary.write(marker, to: source) && (marker.canary != nil) == hasCanary, "\(what): the fixture's marker")
            let before = snapshot(source)
            var probes = 0
            let written = PromptCanary.adopt(
                target, epoch: now, arithmetic: "now", build: "build-b", settings: { _ in ["settings", "older"] }, log: { _ in }
            ) {
                probes += 1
                return probed
            }
            try require(probes == (hasCanary && from != "another model" ? 1 : 0), "\(what): \(probes) probes")
            guard adopted else {
                try require(
                    written == now && !before.isEmpty && snapshot(source) == before && !FileManager.default.fileExists(atPath: target.path),
                    "\(what): the earlier folder was changed or taken")
                continue
            }
            let mine = PromptCanary.marker(target)
            try require(
                written == old && !FileManager.default.fileExists(atPath: source.path) && mine?.arithmetic == "now"
                    && mine?.builds == ["build-a", "build-b"], "\(what): the folder was not kept: \(String(describing: mine))")
            try autoreleasepool {
                let b = try canaryCache(target, ledger, build: "build-b", epoch: written)
                b.settle(probe: noProbe)
                try require(try b.savesOff == nil && restores(b, saved, epoch: written), "\(what): the kept save was not restored")
            }
        }
    }
}
