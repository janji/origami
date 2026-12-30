import Darwin
import Foundation
import Metal
import OrigamiEngine

/// The commands that set up, serve and manage Origami: setup, serve, status, model, config, cache, verify,
/// uninstall. Each loads `Settings` itself; failures are `CLIError`s that `main` prints and maps to an exit status.
enum Commands {
    /// Stable provenance for HTTP observations, computed once at startup. Credentials are excluded before hashing;
    /// settings identify the startup configuration, not later per-request overrides or governor decisions.
    static func observationTags(
        _ settings: Settings, version: String, identity: String, context: Int
    ) throws -> [String: String] {
        func value<T>(_ item: T?) -> Any { item.map { $0 as Any } ?? NSNull() }
        // Settings.report is for people: its rounded GB amounts and joined path lists are not identities.
        let values: [String: Any] = [
            "model": value(settings.model),
            "data_dir": settings.dataDir.path, "memory_limit_bytes": value(settings.memoryLimit),
            "expert_memory_bytes": value(settings.expertMemory), "context_dir": value(settings.contextDir?.path),
            "hot_copy_bytes": value(settings.hotCopy), "hot_copy_dir": value(settings.hotCopyDir?.path),
            "models_dirs": settings.modelsDirs.map(\.path), "context": settings.context, "port": settings.port,
            "allow_fast": settings.allowFast, "quality": try JSONSerialization.jsonObject(with: JSONEncoder().encode(settings.quality)),
            "reasoning_effort": value(settings.reasoningEffort), "max_thinking_tokens": value(settings.maxThinkingTokens),
            "commands": settings.commands, "list_models": settings.listModels, "stopped": settings.stopped,
            "context_on_disk": value(settings.contextOnDisk), "status_messages": settings.statusMessages,
            "gpu_keepalive": value(settings.gpuKeepAlive),
            "prompt_reader": value(settings.promptReader?.path),
            "request_log": value(settings.requestLog?.path), "listen_lan": settings.listenLAN, "lan_open": settings.lanOpen,
            "prompt_cache_entries": settings.promptCacheEntries,
            "sampling_custom": settings.samplingCustom, "sampling_values": settings.samplingValues,
            "sampling_override": settings.samplingOverride, "reasoning_override": settings.reasoningOverride,
            "state_precision": settings.display("state_precision"),
        ]
        var tags = try ObservationProvenance.tags(settings: values, environment: ProcessInfo.processInfo.environment)
        tags.merge([
            "engine_version": version, "executable_sha256": try OrigamiRuntime.executableDigest(),
            "model_identity": identity, "model_identity_scope": "local_incarnation", "context_tier": String(context),
        ]) { $1 }
        return tags
    }
    static func gigabytes(_ bytes: UInt64) -> String { OrigamiPlan.gigabytes(bytes) }
    /// Installed RAM the way Apple sells it (binary gigabytes: 32 GB, not 34.4).
    static func ram(_ bytes: UInt64) -> String { String(format: "%.0f GB", Double(bytes) / 1_073_741_824) }

    /// The GGUF the settings name, for `serve`, `setup` and `verify`, or a clear next step.
    static func modelFile(_ settings: Settings) throws -> URL {
        func fail(_ why: String) -> CLIError { CLIError(why.prefix(1).uppercased() + why.dropFirst()) }
        guard let spec = settings.model else {
            throw CLIError("No model found. Run `origami setup` to download one, or name yours with `origami model add <file.gguf>`.")
        }
        if let why = ModelRegistry.entry(spec, settings: settings).flatMap(ModelRegistry.refusal) { throw CLIError(why) }
        guard let url = FamilySetup.named(settings) else {
            throw Models.locate(spec, settings: settings) == nil
                ? fail(missingModel(spec, settings: settings)) : CLIError(Models.notGGUF(spec))
        }
        guard FileManager.default.fileExists(atPath: url.path) else { throw fail(missingModel(spec, settings: settings)) }
        return url
    }

    // MARK: setup

    /// `origami setup`: the first-time wizard (`Wizard`) for a person, `--yes` or `--answer`; the setup of one model
    /// (`prepare`) for `--model`.
    static func setup(flags: [String: [String]], switches: Set<String>) async throws {
        if Wizard.applies(flags: flags, switches: switches) { return try await Wizard.run(flags: flags, switches: switches) }
        try prepare(flags: flags)
    }

    /// Checks the GGUF `--model` names, measures its drives and makes it the default.
    static func prepare(flags: [String: [String]]) throws {
        let settings = try Settings.load(flags: flags)
        guard settings.model != nil else {
            throw CLIError(
                "No model set. In a terminal, `origami setup` asks which to download; without one, add --yes to take every default, "
                    + "or name yours with --model <file.gguf>.")
        }
        let gguf = try modelFile(settings)
        // A GGUF given by path becomes the model: `status`, `doctor` and a service then use it; only once its setup
        // succeeded, so a GGUF Origami refuses never replaces the default that worked.
        try FamilySetup.setup(gguf, settings: settings)
        if try Settings.readConfig(settings.configFile)["model"] as? String != gguf.path,
            ModelRegistry.entry(settings.model, settings: settings) == nil
        {
            try Settings.write(["model": gguf.path], to: settings.configFile)
        }
    }

    // MARK: serve

    /// The server's own settings the page's fine tuning also sets (never through a preset).
    static let advancedServer = ["port", "trusted_proxy", "api_key"]

    /// The dashboard's Apply (`POST v1/config`): each value checked as `origami config set` checks it, all or nothing,
    /// written to the config file; `POST v1/reload` on the front then restarts the model with it.
    static func configWriter(_ settings: Settings, coordinateWiredMemory: Bool = false)
        -> @Sendable ([String: String]) throws -> [String: Any]
    {
        { values in
            let allowed =
                [
                    "model", "context", "expert_bits", "memory_limit", "expert_memory", "hot_copy", "context_dir", "quality",
                    "reasoning_effort",
                    "hot_copy_dir", "models_dirs", "listen", "lan_key", "sampling", "sampling_override", "reasoning_override",
                    "prompt_cache_entries",
                ] + SamplingDefaults.keys + Presets.advanced + advancedServer
            var stored: [String: Any?] = [:]
            for (key, text) in values.sorted(by: { $0.key < $1.key }) {
                guard allowed.contains(key) else { throw ServingFailure("\(key) is not set from the dashboard") }
                // An empty model is the automatic choice, an empty sampling value the model's own: the setting is removed. A
                // retired `expert_bits` is only ever removed (the Clear of a setting the model does not use).
                // An empty field of the page's fine tuning puts the default back.
                if (["model", "expert_bits"] + SamplingDefaults.keys + Presets.advanced + advancedServer).contains(key) && text.isEmpty {
                    stored.updateValue(nil, forKey: key)
                    continue
                }
                // A relative path would resolve against the server's working folder (/ under launchd).
                let folders =
                    key == "models_dirs"
                    ? ((try? JSONDecoder().decode([String].self, from: Data(text.utf8)))
                        ?? text.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
                    : ["context_dir", "hot_copy_dir", "request_log", "prompt_reader"].contains(key)
                        && !["auto", "off"].contains(text)
                        ? [text] : []
                if let relative = folders.first(where: { !$0.hasPrefix("/") && !$0.hasPrefix("~") }) {
                    throw ServingFailure("\(key) needs full paths, such as /Volumes/Fast/origami (not \(relative))")
                }
                do { stored.updateValue(try Settings.storedValue(key, text, current: settings), forKey: key) } catch let error as CLIError {
                    throw ServingFailure(error.description)
                }
            }
            // Checked against the model these settings run (the one in this save, else the configured one).
            var target = settings
            if let model = stored["model"] { target.model = model as? String }
            if let dir = stored["hot_copy_dir"].flatMap({ $0 }) as? String,
                let gguf = FamilySetup.gguf(target),
                Stores.volume(gguf).disk == Stores.volume(URL(fileURLWithPath: dir)).disk
            {
                throw ServingFailure(HotCopy.onModelDrive, status: 409)
            }
            // Validate the entire save before requesting administrator authorization or changing either setting.
            let previousModels = try ModelRegistry.entries(settings)
            var ceilingRaised = false
            if coordinateWiredMemory {
                guard let text = values["memory_limit"] else { throw ServingFailure("Choose a memory limit") }
                guard !["flag", "env"].contains(settings.sources["memory_limit"]) else {
                    throw ServingFailure("The memory limit is set by the command or environment that started Origami", status: 409)
                }
                if text != "auto", let bytes = Settings.parseBytes(text) {
                    let snapshot = WiredMemory.snapshot()
                    let plan = try WiredMemoryPolicy.plan(
                        requestedBudgetBytes: bytes, physicalMemoryBytes: snapshot.physicalMemoryBytes,
                        currentLimitMiB: snapshot.currentLimitMiB, defaultLimitBytes: snapshot.metalRecommendedBytes)
                    ceilingRaised = try WiredMemory.ensureCeiling(for: plan).raised
                }
            }
            let saved = stored.keys.sorted()
            do {
                try modelSettings(&stored, target: target)
                // What Origami left in the folders these named stays on the storage map.
                if !Set(saved).isDisjoint(with: ["hot_copy_dir", "context_dir"]) { Storage.remember(settings) }
                // A level means what it says: knobs set alone before are reset with it.
                if values["quality"] != nil { for knob in Settings.qualityKnobs { stored.updateValue(nil, forKey: knob) } }
                stored.merge(settings.lanKeyFor(stored)) { $1 }
                try Settings.write(stored, to: settings.configFile)
            } catch {
                let saveError = error
                do { try ModelRegistry.update(settings) { $0 = previousModels } } catch {
                    throw ServingFailure(
                        "Settings could not be saved or fully restored: \(saveError). Review the saved values before reloading."
                            + (ceilingRaised ? " The system GPU ceiling was raised; the running budget is unchanged." : ""), status: 500)
                }
                if ceilingRaised {
                    throw ServingFailure(
                        "The system GPU ceiling was raised, but settings could not be saved: \(saveError). The running budget is unchanged; retry the save.",
                        status: 500)
                }
                throw saveError
            }
            return [
                "saved": saved, "config_file": settings.configFile.path, "restart": true,
                "overridden": saved.filter { ["flag", "env"].contains(settings.sources[$0]) },
            ]
        }
    }

    /// After a `listen` or key change: where other devices open the dashboard, with the key, and when it applies.
    static func printLAN(flags: [String: [String]]) throws {
        let fresh = try Settings.load(flags: flags)
        guard fresh.listenLAN else { return print("Only this Mac reaches Origami (listen local) once origami serve restarts.") }
        let urls = Access.urls(port: fresh.port)
        print(
            "Other devices on this network open " + (urls.first ?? "this Mac's address") + (fresh.remoteKey.map { "#key=" + $0 } ?? "")
                + (urls.count > 1 ? " (or " + urls.dropFirst().joined(separator: ", ") + ")" : ""))
        print(
            fresh.remoteKey == nil
                ? "They need no key (lan_key off): anything on the network can use Origami, change its settings, stop it and start jobs."
                : "They need the key after #key= (\(fresh.apiKey != nil ? "api_key" : "lan_key")); programs on this Mac need \(fresh.apiKey != nil ? "it too (api_key)" : "none")."
                    + " The key travels in clear over plain HTTP: for TLS, see docs/integration.md#tls."
        )
        print("This takes effect when origami serve restarts; the dashboard on this Mac shows it with a QR code under Connect.")
    }

    /// A named model keeps its own width and sampling (`Settings.modelKeys` in its entry, which beat the file's keys): a
    /// change of them in `changes` goes there; independent global defaults remain in the file.
    static func modelSettings(_ changes: inout [String: Any?], target: Settings) throws {
        let keys = Settings.modelKeys.filter(changes.keys.contains)
        guard !keys.isEmpty, let name = target.model, ModelRegistry.entry(name, settings: target) != nil else { return }
        try ModelRegistry.update(target) { entries in
            for i in entries.indices where entries[i]["name"] as? String == name {
                for key in keys { entries[i][key] = (changes[key] ?? nil) ?? NSNull() }
            }
        }
        for key in keys { changes.removeValue(forKey: key) }
    }

    /// Stops this process as SIGTERM does (its own stop where it has one, else at once) when the process that started it
    /// is gone, however that ended.
    static func stopWithParent() {
        let parent = getppid()
        Thread.detachNewThread {
            while getppid() == parent { sleep(1) }
            kill(getpid(), SIGTERM)
        }
    }

    /// `serve`: the front that lists every model and runs the one asked for (`ModelFront`); with `single`
    /// (`--single-model`, what the front starts for each model) this one model in this process.
    static func serve(flags: [String: [String]], single: Bool) async throws {
        let settings = try Settings.load(flags: flags)
        guard single else { return try await ModelFront.serve(settings: settings, flags: flags) }
        stopWithParent()  // also while the model loads: a killed front never leaves its memory held
        // A GPU that stopped answering (`GPUWait`): its buffers may still be written, so this process ends once the
        // failed request has had its reply; the front starts the model again for the next request.
        GPUWait.log = { FileHandle.standardError.write(Data("\(ISO8601DateFormatter().string(from: Date())) origami: \($0)\n".utf8)) }
        GPUWait.onLost = { reason in
            FileHandle.standardError.write(Data("origami: \(reason); restarting the model\n".utf8))
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
                // An exit that waits on the stuck GPU work is cut short.
                DispatchQueue.global().asyncAfter(deadline: .now() + 10) { _exit(75) }
                exit(75)
            }
        }
        // A refresh of this model that has not finished (`origami refresh`): its copies are between two identities.
        if let pending = ModelRefresh.unfinished(data: settings.dataDir), Models.locate(settings.model, settings: settings)?.path == pending
        {
            throw CLIError(
                "`origami refresh` of \(pending) is unfinished: run `origami refresh --model \(pending)` to finish it, then serve the model."
                    + " If it cannot finish (a file it cannot write), delete \(ModelRefresh.journalURL(data: settings.dataDir).path) to give it up:"
                    + " the files keep their bytes; copies made for the files already rewritten are rebuilt")
        }
        try await serveFamily(settings: settings, flags: flags, gguf: modelFile(settings))
    }

    /// The epoch of a family model's saved prompts (`PromptCache`): the engine's arithmetic digest (`PromptCanary.epoch`),
    /// with `familySettings`.
    static func familyEpoch(_ gguf: GGUFSource, identity: String, context: Int, halfState: Bool) throws -> String {
        PromptCanary.epoch(
            familySettings(gguf, identity: identity, context: context, halfState: halfState)[0], arithmetic: ArithmeticDigest.family.value)
    }
    /// What else a saved prompt depends on: the hot copy's identity (the GGUF's key and the expert representation) and the
    /// GGUF's tensor table; then the same as builds before 3.7.1 keyed it, with the context's size. No saved byte depends
    /// on that size, so contexts share their saves; only one that keeps another number of slots (8K) has its own.
    static func familySettings(_ gguf: GGUFSource, identity: String, context: Int, halfState: Bool) -> [String] {
        let table = gguf.tensors.values.sorted { $0.name < $1.name }.map { "\($0.name):\($0.type):\($0.file):\($0.offset):\($0.length)" }
            .joined(separator: ",")
        // Half and f32 per-position states never share a folder (their saves differ in size and bits).
        return ["|entries-\(PromptCache.regularEntries(context: context))", "\(context)"].map {
            identity + table + $0 + (halfState ? "|state-f16" : "")
        }
    }

    /// `LocalHTTPConfiguration.shorten` for `prompt_reader`, or nil when it is off. Its tokenizer loads beside the model, so
    /// the server's start does not wait for it (a request that needs it does); when the file cannot be the reader (logged
    /// once), texts are read whole. `room`: the loaded engine's, asked for each request.
    static func shortening(
        _ settings: Settings, log: @escaping @Sendable (String) -> Void, room: @escaping @Sendable () -> PromptShortener.Room?
    ) -> (@Sendable (ServingRequest, Double, GenerationControl, () throws -> Void) throws -> (ServingRequest, [String: Any]))? {
        guard let reader = settings.promptReader else { return nil }
        final class Made: @unchecked Sendable {
            private let lock = NSLock()
            private var result: Result<PromptShortener, Error>?
            var value: Result<PromptShortener, Error>? {
                get { lock.withLock { result } }
                set { lock.withLock { result = newValue } }
            }
        }
        let made = Made()
        Task.detached {
            do {
                let shortener = try await PromptShortener.make(
                    reader: reader, support: settings.dataDir.appendingPathComponent("support", isDirectory: true),
                    file: settings.dataDir.appendingPathComponent("shortened.json"), log: log)
                made.value = .success(shortener)
                log("prompt reader: \(reader.lastPathComponent) shortens long texts for requests with origami_shorten")
            } catch {
                made.value = .failure(error)
                log("prompt_reader is not used: \(error)")
            }
        }
        return { request, share, control, willRead in
            // The first request after a start: its tokenizer is a few seconds away, and reading the text whole takes longer.
            while made.value == nil {
                try control.check()
                Thread.sleep(forTimeInterval: 0.05)
            }
            switch made.value {
            case .success(let shortener)?:
                return try shortener.serve(request, share: share, room: room(), control: control, willRead: willRead)
            case .failure(let error)?: return (request, ["skipped": "prompt_reader is not used: \(error)"])
            case nil: return (request, [:])  // not reached
            }
        }
    }

    /// Serves one GGUF: the engine reads the file as stored (dense weights resident, routed experts read on demand into the
    /// expert memory); the tokenizer and chat template come from the GGUF.
    static func serveFamily(settings: Settings, flags: [String: [String]], gguf url: URL) async throws {
        let initialSwapouts = swapoutBytes()
        let events = EventLog()
        let log: @Sendable (String) -> Void = { line in
            FileHandle.standardError.write(Data("\(ISO8601DateFormatter().string(from: Date())) origami: \(line)\n".utf8))
        }
        // What the dashboard's events list shows: the lines a person acts on, as they happen.
        let event: @Sendable (String) -> Void = { line in
            log(line)
            events.add(line)
        }
        let started = Date()
        var phases: [String] = []
        var phaseStarted = started
        /// Ends a phase of the load; the log names each once the server listens.
        func phase(_ name: String) {
            phases.append(String(format: "%@ %.1f s", name, Date().timeIntervalSince(phaseStarted)))
            phaseStarted = Date()
        }
        let gguf = try ExpertVariant.source(url, settings: settings)
        // A slice of the idle refresh that a crash left half written, before anything reads the files.
        try IdleRefresh.recover(gguf.files.map(gguf.url) + gguf.expertFiles.map(gguf.url))
        let geometry = try ModelGeometry(gguf: gguf)
        if let problem = ModelCompatibility.familyProblem(gguf, geometry) {
            throw CLIError("Origami cannot run \(url.lastPathComponent): \(problem)")
        }
        if let note = settings.qualityNote { log(note) }
        let support = settings.dataDir.appendingPathComponent("support/\(FamilySupport.key(gguf))", isDirectory: true)
        try FamilySupport.prepare(url, into: support)
        phase("model files")
        // Beside the weights: one waits for the processor, the other mostly for the drive.
        async let tokenizerLoad = { (try await TokenizerStack(modelDirectory: support), Date()) }()
        guard let device = MTLCreateSystemDefaultDevice() else { throw CLIError("No Metal device") }
        let weightsStarted = phaseStarted
        let weights = try FamilyWeights(gguf: gguf, device: device)
        phase("weights")
        let (tokenizer, tokenizerReady) = try await tokenizerLoad
        phase(String(format: "tokenizer %.1f s beside them, waited for", tokenizerReady.timeIntervalSince(weightsStarted)))
        let context = min(settings.context, geometry.context)
        let halfState = settings.halfState && geometry.family == .nemochonk
        if settings.halfState && !halfState { log("state_precision f16 is for Mistral 5 Nano and Flash; this model keeps f32") }
        log(
            "\(geometry.family.displayName) from \(url.path): \(geometry.layers) layers, \(geometry.experts) experts (\(geometry.expertsPerToken) per token)"
        )
        // A variant's (`model add <experts.gguf> --base`) experts are read from their file: the hot copy's drive is judged by it.
        let expertsNote = ExpertVariant.note(gguf)
        let expertsAt = gguf.expertFiles.first.map { URL(fileURLWithPath: $0) } ?? url
        if let expertsNote { event("experts: \(expertsNote)") }
        // Expert memory: the setting, else what memory_limit leaves, else what this Mac has free once the rest is loaded.
        if let note = settings.expertBitsNote { event("warning: " + note) }
        // The context's per-position state: in memory when the whole of it fits beside the model (`contextRoom`), else in
        // files on the context drive (with room for it and 10 GB more), which macOS pages like any file.
        let contextFolder = settings.promptCacheRoot.appendingPathComponent("family-context", isDirectory: true)
        // The memory governor's ledger: memory_limit, else OrigamiPlan's automatic memory, with its floor left free.
        let physical = ProcessInfo.processInfo.physicalMemory
        let host = try OrigamiHost.current()
        let automatic = OrigamiPlan.automaticMemory(host: host)
        // A measured memory limit (`origami tune --memory`, keyed as `Tuning.State` keys it): shown, and without memory_limit
        // served with unless stale.
        let history = Tuning.memoryHistory(settings)
        let tuningModel = FamilySupport.key(gguf)
        nonisolated(unsafe) let measuredMemory = Tuning.memoryAdvice(settings, key: Tuning.key(model: tuningModel, context: context))
        let (memoryLimit, memoryStart) = Tuning.memoryStart(settings, advice: measuredMemory, automatic: automatic)
        log(Tuning.memoryLine(settings, advice: measuredMemory, automatic: automatic))
        let ceiling = min(memoryLimit ?? automatic, OrigamiPlan.memoryCeiling(host: host))
        let floor =
            memoryLimit == nil
            ? WiredMemoryPolicy.automaticFloor(physicalMemoryBytes: physical)
            : physical - WiredMemoryPolicy.maximumBudgetBytes(physicalMemoryBytes: physical)
        let ledger = try MemoryLedger(
            ceiling: ceiling, transientMargin: 1, availableFloor: floor,
            budgetMode: memoryLimit == nil ? .automatic : .explicit)
        let model = try makeFamilyModel(
            weights, expertBudget: settings.expertMemory, memoryLimit: ceiling, context: context,
            contextFile: { bytes in
                let room = (try? OrigamiPlan.contextRoom(weights: weights, ceiling: ceiling)) ?? 0
                guard settings.contextOnDisk ?? (bytes > room) else { return nil }
                guard (try? FileManager.default.createDirectory(at: contextFolder, withIntermediateDirectories: true)) != nil,
                    Stores.volume(contextFolder).free >= bytes + 10_000_000_000
                else {
                    event(
                        "context: \(OrigamiPlan.gigabytes(bytes)) would go to disk, but \(contextFolder.path) has too little room; kept in memory"
                    )
                    return nil
                }
                event(
                    "context: \(OrigamiPlan.gigabytes(bytes)) kept in files in \(contextFolder.path) ("
                        + (settings.contextOnDisk == true ? "context_on_disk" : "it does not fit in memory beside the model") + ")")
                return contextFolder
            }, ledger: ledger, halfState: halfState, log: log)
        phase("memory and kernels")
        if halfState { event("context: keys and values kept in half (state_precision f16); replies differ slightly from f32's") }
        if let runner = model as? FamilyRunner, runner.contextOnDisk, !runner.countsFileState {
            event(
                "context: its files do not fit in memory beside the model, so macOS pages them in and out and replies are slow; a smaller context is faster"
            )
        }
        // The hot copy: the most-missed expert records (counted while serving, kept per model in the data folder) copied
        // to the data folder's drive (or `hot_copy_dir`), read alongside the model's (`HotCopy.place` sizes it). Nothing is
        // built before the server listens: a finished copy is attached now, and `HotCopyKeeper` builds or grows one in the
        // background after replies, attaching it between them.
        let key = FamilySupport.key(gguf)
        HotCopy.Records(gguf, geometry: geometry, url: url).note(settings, key: key)
        let family = settings.dataDir.appendingPathComponent("family/\(key)", isDirectory: true)
        let usesFile = family.appendingPathComponent("uses.json")
        if let line = ExpertVariant.seedCounts(settings.model, settings: settings) { event(line) }
        let uses = OrigamiEngine.HotCopy.loadUses(usesFile)
        let misses = OrigamiEngine.HotCopy.loadUses(family.appendingPathComponent("misses.json"))
        // A hot copy holds records as the slots read them.
        let identity = LocalModelIdentity.familyRepresentation(source: key)
        let routed =
            (model as? FamilyRunner).map { runner in
                geometry.moeLayers.reduce(UInt64(0)) { $0 + UInt64((runner.experts.bank($1)?.bytes.reduce(0, +) ?? 0) * geometry.experts) }
            } ?? 0
        // One place per drive chosen (`hot_copy_dir`, then `hot_copy_more`), each with its own copy and keeper (`HotCopyPlaces`).
        let placeSettings = HotCopy.placeSettings(settings)
        let hotFolders = placeSettings.map { FamilySetup.hotFolder($0, key: key) }
        let hotFolder = hotFolders[0]
        // The expert memory holds every routed expert (a Mac with more memory than the model's experts): no automatic copy.
        let resident = (model as? FamilyRunner).map { routed > 0 && $0.experts.budget >= routed } ?? false
        let places = HotCopy.places(settings, model: expertsAt, key: key, routed: routed, resident: resident)
        // A finished copy counts as room on its drive: else a copy that filled the drive would be removed at each start.
        var startCopies: [OrigamiEngine.HotCopy?] = []
        for (index, folder) in hotFolders.enumerated() {
            let found = OrigamiEngine.HotCopy.open(folder: folder, identity: identity, source: (model as? FamilyRunner)?.experts)
            switch places[index]({ $0.standardizedFileURL == folder.standardizedFileURL ? UInt64(found?.bytes ?? 0) : 0 }) {
            case .folder: startCopies.append(found)
            case .none(let state, let detail):
                startCopies.append(nil)
                // Disabled or temporarily unsuitable copies remain available for reuse or explicit deletion.
                if state == "not_connected" {
                    event("Hot copy: \(HotCopy.name(placeSettings[index].hotCopyDir ?? folder)) not connected.")
                } else {
                    log("hot copy\(index == 0 ? "" : " place \(index + 1)"): \(detail)")
                }
            }
        }
        // Drives not measured yet (or stale) are measured now, before the server listens: never during a request.
        // Seeded at a token's experts read at once, the copies' at the fastest place's rate.
        let speeds = FamilySetup.measureDrives(
            gguf, geometry: geometry, hot: hotFolder, more: Array(hotFolders.dropFirst()), settings: settings, log: log)
        phase("hot copy and drive speeds")
        let placeSpeeds = ([speeds.copy] + speeds.more).map { $0?.rate(depth: geometry.expertsPerToken) }
        let order = HotCopyPlaces.order(placeSpeeds)
        (model as? FamilyRunner)?.experts.seed(
            copy: order.lazy.compactMap { placeSpeeds[$0] }.first, model: speeds.model?.rate(depth: geometry.expertsPerToken),
            places: Dictionary(zip(hotFolders, placeSpeeds).compactMap { folder, rate in rate.map { (folder, $0) } }) { a, _ in a })
        let start = order.compactMap { startCopies[$0] }
        if !start.isEmpty, let runner = model as? FamilyRunner {
            runner.experts.attach(copies: start)
            for copy in start {
                log("hot copy: \(copy.keys.count) expert records (\(OrigamiPlan.gigabytes(copy.heldBytes))) from \(copy.folder.path)")
            }
        }
        let backend = FamilyServingBackend(
            model: model, tokenizer: tokenizer, stops: FamilySupport.stopTokens(gguf), version: version,
            fastAllowed: settings.allowFast)
        backend.log = log
        backend.event = event
        backend.usesFile = usesFile
        let projector: GGUFSource? =
            switch geometry.family {
            case .qwen: QwenVisionEncoder.find(beside: gguf.folder, hidden: geometry.hidden)
            case .deepseek: DeepSeekVisionEncoder.find(beside: gguf.folder, hidden: geometry.hidden)
            case .nemochonk: NemoChonkVisionEncoder.find(beside: gguf.folder, hidden: geometry.hidden)
            default: nil
            }
        if let vision = projector {
            backend.vision = vision
            log("images: read through \(vision.url(vision.files[0]).path)")
        }
        backend.earlierUses = uses
        backend.earlierMisses = misses
        let keeper = (model as? FamilyRunner).map { runner in
            HotCopyPlaces(
                source: runner.experts, identity: identity, places: places.indices.map { (places[$0], startCopies[$0]) },
                speeds: placeSpeeds, counts: (uses, misses),
                attach: { [weak backend] copies in backend?.attachHotCopies(copies, to: runner.experts) ?? false },
                idle: { [weak backend] in backend?.idle ?? false },
                withIdle: { [weak backend] work in try backend?.withIdleHotCopy(work) ?? false }, event: event)
        }
        backend.keeper = keeper
        if let keeper { HotCopy.shareDrives(settings, flags: flags, identity: identity, keeper: keeper) }
        // What `origami tune` keeps its measurements under for this model and context.
        // Tuning truncates its model key: `tuningModel` hashes the whole representation before that truncation.
        let tuning = Tuning.State(
            model: tuningModel, context: context, gpu: (try? OrigamiHost.current())?.gpuName ?? device.name, drives: [url, hotFolder])
        // The GPU keep-alive (`gpu_keepalive`): the setting, else auto (on outside Low Power Mode, read per reply).
        // Built either way, so a request can turn it on; one that cannot be made fails the start only when it is chosen.
        backend.keepAliveSetting = settings.gpuKeepAlive
        backend.keepAlive =
            backend.keepAliveSetting != false ? try RequestGPUKeepAlive(ledger: ledger) : try? RequestGPUKeepAlive(ledger: ledger)
        let measured = settings.memoryLimit == nil && memoryLimit != nil
        let leastBytes = (model as? FamilyRunner)?.minimumLimit ?? 0
        // A measured limit under the automatic ceiling: the pool starts there (`Tuning.memoryStart`), before the warm-up.
        if let runner = model as? FamilyRunner, let memoryStart, memoryStart + 250_000_000 < ledger.usableBytes {
            ledger.setUsable(memoryStart)
            runner.fitExperts()
        }
        // Saved prompts, one folder per epoch: the engine's arithmetic (shared by the builds whose
        // canary matches, `PromptCanary`), the GGUF (its tokenizer and template included) and the effective expert
        // representation. The support files written from the GGUF at each start do not enter it.
        let keyed = try familyEpoch(gguf, identity: identity, context: context, halfState: halfState)
        let root = settings.promptCacheRoot.appendingPathComponent(String(keyed.prefix(16)), isDirectory: true)
        let slots = PromptCache.regularEntries(context: context)
        let epoch = PromptCanary.adopt(
            root, epoch: keyed, arithmetic: ArithmeticDigest.family.value,
            settings: { fields in
                // Of any context that keeps as many slots: a folder with fewer or more would lose entries.
                guard let saved = fields["context"] as? Int, PromptCache.regularEntries(context: saved) == slots else { return [] }
                return familySettings(gguf, identity: identity, context: saved, halfState: halfState)
            }, log: log, probe: { try backend.canary() })
        let cacheLedger = try MemoryLedger(ceiling: 1 << 30, transientMargin: 1, availableFloor: 1)
        let cache = try PromptCache(
            root: root, epoch: epoch,
            entries: PromptCache.regularEntries(context: context, entries: settings.promptCacheEntries),
            // Not used any more; the initialiser still takes them.
            entryBytes: PromptCache.entryDiskBytes(context: 8192) * 2, ledger: cacheLedger, capacity: 8192,
            // Sibling epoch folders are any family model's: only this key's, with as many slots, are its other builds.
            sameModel: { folder in
                FamilySetup.epoch(folder).map {
                    $0["family_key"] as? String == key && ($0["context"] as? Int).map { PromptCache.regularEntries(context: $0) } == slots
                }
            }, build: PromptCanary.build, arithmetic: ArithmeticDigest.family.value)
        cache.log = log
        // A build the folder's canary does not list yet runs the probe now, before the warm-up and any request.
        cache.settle { try backend.canary() }
        if let off = cache.savesOff { log("prompt cache: off (\(off))") }
        if let note = cache.savesNote { log("prompt cache: \(note)") }
        if let note = cache.unusableNote { log("saved prompts: \(note)") }
        if let note = cache.canaryNote { log("saved prompts: \(note)") }
        FamilySetup.markEpoch(cache.root, model: ModelFront.listedID(settings), key: key, context: context)
        // Only the server that owns the data folder writes the usage counts back.
        if cache.shared { backend.usesFile = nil }
        backend.promptCache = cache
        backend.epoch = epoch
        // The empty pool warmed from the saved decode uses, most used first, until the first request (`FamilyServingBackend.warm`).
        if let runner = model as? FamilyRunner {
            backend.warm(runner.experts, keys: uses.sorted { ($0.value, $1.key) > ($1.value, $0.key) }.map(\.key)) { placed, seconds in
                if placed > 0 { log(String(format: "experts: %d records warmed from earlier replies in %.1f s", placed, seconds)) }
            }
            event(
                String(
                    format: "Expert cache target: %@ slots (%@), within the %@ budget.", runner.experts.slotCount.grouped,
                    OrigamiPlan.gigabytes(UInt64(runner.experts.poolBytes)),
                    settings.memoryLimit != nil ? "chosen" : measured ? "measured" : "automatic"))
        }
        // Counts kept from earlier runs: plan once now (the build waits for the warm-up and any request).
        keeper?.trigger()
        let idleRefresh = IdleRefresh.start(
            enabled: settings.idleRefresh, files: Refresh.expertFiles(gguf), folder: url.deletingLastPathComponent(),
            data: settings.dataDir, known: Refresh.published,
            host: .init(
                idle: { [weak backend] in backend?.idle == true && keeper?.keepers.contains { $0.building } != true },
                whileIdle: { [weak backend] work in try backend?.withIdleHotCopy(work) ?? false },
                rewritten: { [weak runner = model as? FamilyRunner] in
                    runner?.experts.modelDriveReads.restart()
                    Refresh.forgetSpeed(url, settings: settings)
                }), event: event)
        // Pressure or fresh swap temporarily lowers the chosen budget; automatic mode also follows free headroom.
        // After 20 quiet seconds it recovers, and the pool admits growth at the next safe layer boundary, even mid-reply.
        let governor = (model as? FamilyRunner).map { runner in
            MemoryGovernor(
                ledger: ledger,
                memory: OrigamiMemory(
                    cap: ceiling, start: ledger.usableBytes, floor: ledger.availableFloorBytes,
                    minimum: leastBytes),
                trim: { backend.trimExperts() }, log: log, history: history, keeps: settings.memoryLimit == nil,
                initialSwapouts: initialSwapouts, settles: 120, start: memoryStart,
                // A context in files: the GPU driver lets its pages go between requests and while a prompt is read, and
                // they then read as free.
                ownFileMemory: { [weak backend, weak runner] in runner?.ownFiles(idle: backend?.idle == true) ?? (0, true) })
        }
        governor?.start()
        var http = LocalHTTPConfiguration()
        http.port = UInt16(settings.port)
        http.applyContextLimits(context)
        http.log = log
        http.apiKey = settings.apiKey
        http.lan = settings.listenLAN
        http.model = ModelFront.listedID(settings)
        http.family = geometry.family
        http.observationTags = try observationTags(settings, version: version, identity: identity, context: context)
        http.configWriter = configWriter(settings)
        // `/v1/status` and `/v1/plan`, with where the experts are read from (`experts_from`).
        let status = FamilyStatus(
            settings: settings, model: model, backend: backend, url: url, gguf: gguf, geometry: geometry, keeper: keeper,
            events: events)
        // The Experts card: a drive or size saved (also from a front that forwarded it) and applied at once.
        http.hotCopy = { body in
            guard let keeper else { throw ServingFailure("This model has no hot copy", status: 404) }
            _ = try HotCopy.save(body, settings: (try? Settings.load(flags: flags)) ?? settings, model: expertsAt)
            var fresh = (try? Settings.load(flags: flags)) ?? settings
            // A place added, removed or moved takes a restart (one keeper per place); a size changes at once.
            let restart = HotCopy.restartNeeded(fresh, started: settings)
            if restart { fresh.hotCopyMore = settings.hotCopyMore }
            status.update(fresh)
            if body["build"] as? Bool == true { backend.releaseIdleHotCopyHold() }
            keeper.trigger(
                places: HotCopy.places(fresh, model: expertsAt, key: key, routed: routed, resident: resident),
                force: body["build"] as? Bool == true)
            if body["keep_when_idle"] != nil { HotCopy.shareDrives(fresh, flags: flags, identity: identity, keeper: keeper) }
            let rows = status.hotSources()
            return ["hot_copy": rows[0], "hot_copies": rows, "restart": restart]
        }
        http.statusReport = {
            var report = status.report()
            let memory = ledger.snapshot()
            let target = ledger.maximumUsableBytes
            let usable = memory.usableBytes ?? target
            report["memory"] = [
                "cap_bytes": ceiling, "budget_bytes": usable,
                "budget_mode": ledger.budgetMode.rawValue, "target_bytes": target,
                "temporarily_reduced": ledger.budgetMode == .explicit && usable < target,
                "reserved_bytes": memory.reserved, "footprint_bytes": memory.physicalFootprint,
                "available_bytes": memory.availableMemoryEstimate, "floor_bytes": ledger.availableFloorBytes,
            ].merging(Self.cutReport(governor, usable: usable)) { $1 }.merging(memory.ownersReport) { $1 }
            report["memory_admission"] = memoryAdmissionReport(memory)
            report["tuning"] = tuning.report
            report["memory_learned"] = history.summary(
                cap: ceiling, minimum: leastBytes, advice: measuredMemory ?? governor?.limitAdvice
            ).merging([
                "in_force": Tuning.memoryLine(settings, advice: measuredMemory, automatic: automatic)
            ]) { $1 }
            report["memory_pressure_cuts"] = governor?.pressureCuts ?? 0
            report["memory_pressure_cut_to"] = governor?.lowestPressureCut ?? NSNull()
            report["memory_budget_deficit_gb_seconds"] = governor?.budgetDeficitGBSeconds() ?? 0
            report["disk_budget"] = DiskBudget.shared.report
            return report
        }
        http.actions["/v1/memory/learned"] = { _ in
            history.reset()
            return ["reset": true]
        }
        http.planReport = { try status.preview($0) }
        let hotReads = ReadsSince()
        let review = DriveSpeedReview()
        let experts = (model as? FamilyRunner)?.experts
        let driveReads = DriveReadLog(data: settings.dataDir)
        // The prompt cache locks its own state; a row reads its last restore once (`takeRestore`).
        nonisolated(unsafe) let restores = cache
        http.requestTags = { seconds in
            // The engine's smoothed rate of each measured drive against the measured range (one reader to eight): a
            // drive read one record at a time is no contradiction of its deeper rates.
            if let experts {
                let now = experts.driveBandwidth
                let ratio = { (rate: Double, speed: DriveSpeed) in rate / min(max(rate, speed.rate(depth: 1)), speed.bytesPerSecond.max()!)
                }
                // Each copy place from its own lane (`DriveReview.places`), the model's drive from its smoothed rate.
                Calibrations.review(
                    review, settings: settings,
                    drives: [(gguf.folder, speeds.model.map { ratio(now.model, $0) })].compactMap { url, ratio in ratio.map { (url, $0) } }
                        + DriveReview.places(experts.hotCopySet, settings), log: log)
            }
            StatusSource.recordReads(
                driveReads, model: url.deletingLastPathComponent(), reads: experts?.modelDriveReads, keeper: keeper)
            return [
                "hot_copy": hotReads.moved(status.hotReads), "prompt_restore": restores.takeRestore() ?? NSNull(),
                "memory_budget_deficit_gb_seconds": governor?.budgetDeficitGBSeconds(last: seconds) ?? 0,
            ]
        }
        if let effort = settings.reasoningEffort { http.defaults.reasoningEffort = effort }
        http.defaults.maxThinkingTokens = settings.maxThinkingTokens
        http.defaults.reasoningOverride = settings.reasoningOverride
        http.defaults.commands = settings.commands
        http.defaults.statusMessages = settings.statusMessages
        // Forgiving: a stored level this model does not offer serves as its nearest offered one.
        http.defaults.quality = settings.quality.offered(by: geometry.family)
        if settings.quality.name != "custom", !QualityDial.offered(geometry.family).contains(settings.quality.name) {
            log(
                "quality \(settings.quality.name) is not offered by \(geometry.family.displayName); serving \(settings.quality.name(geometry.family))"
            )
        }
        http.defaults.recommendedSampling = SamplingDefaults.recommended(gguf.metadata, splitModes: geometry.family == .qwen)
        http.defaults.sampling = settings.sampling(http.defaults.recommendedSampling)
        http.defaults.samplingOverride = settings.samplingOverride
        let sticky = StickyQuality(file: settings.dataDir.appendingPathComponent("fast-mode.json"))
        http.stickyQuality = { sticky.level($0) }
        http.prompts = ChatCommands.prompts(keeper: { backend })
        if settings.commands {
            http.commands = ChatCommands.handler(
                report: { status.report() }, serving: { backend.status() }, keeper: { backend }, sticky: sticky,
                defaultQuality: http.defaults.quality, family: geometry.family)
        }
        if let folder = settings.requestLog {
            let recorder = try RequestRecorder(folder: folder)
            http.recordRequest = { row, units in
                recorder.record(expertsNote.map { row.merging(["experts": $0]) { $1 } } ?? row, units: units)
            }
            http.recordRequestTextUnits = settings.requestTexts
            log("request records in \(folder.path)")
        }
        http.shorten = shortening(settings, log: log) { .init(ledger: ledger, trim: { backend.trimExperts() }) }
        let httpLedger = try MemoryLedger(ceiling: http.admittedBytes + 2, transientMargin: 1, availableFloor: 1)
        let server = try LocalHTTPServer(configuration: http, backend: backend, ledger: httpLedger)
        do { try server.start() } catch {
            throw CLIError("Cannot listen on 127.0.0.1:\(settings.port) (\(error)); is another server using it? Pick one with --port.")
        }
        log(
            String(
                format: "ready in %.0f s on http://127.0.0.1:%d: %d-token context, quality %@", Date().timeIntervalSince(started),
                server.boundPort ?? 0, context,
                settings.allowFast ? "\(settings.display("quality")) unless a request chooses another" : "exact only (allow_fast false)"))
        phase("server")
        log("load: " + phases.joined(separator: ", "))
        let previousINT = signal(SIGINT, SIG_IGN)
        let previousTERM = signal(SIGTERM, SIG_IGN)
        let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        let terminate = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        interrupt.setEventHandler { server.stop() }
        terminate.setEventHandler { server.stop() }
        interrupt.resume()
        terminate.resume()
        defer {
            interrupt.cancel()
            terminate.cancel()
            signal(SIGINT, previousINT)
            signal(SIGTERM, previousTERM)
        }
        while !server.isStopped {
            // The saved prompts' canary, written while idle once something is saved (`PromptCache.canaryWhenIdle`), else at the stop.
            cache.canaryWhenIdle(idle: backend.idle, blocked: keeper?.keepers.contains { $0.building } == true) {
                try backend.canary(yielding: true)
            }
            try await Task.sleep(for: .milliseconds(200))
        }
        log("stopping")
        keeper?.stop(waiting: 3)
        idleRefresh?.stop(waiting: 3)
        if !server.stopAndJoin() { log("request cleanup or metrics persistence was still pending at shutdown") }
        cache.canaryAtStop { try backend.canary() }
        withExtendedLifetime((model, governor)) {}
    }

    /// The entry of `model add`. A GGUF is checked (headers only) and registered as stored; a GLM safetensors checkpoint is
    /// converted once into a GGUF in `folder` (`--to`, else the models folder), its experts in Q2_K (`--expert-bits 2`, the
    /// default) or Q4_K (`--expert-bits 4`); any other folder is refused.
    static func addFamilyModel(
        _ url: URL, gguf: Bool, name given: String?, derived: (String) throws -> String, into folder: URL,
        flags: [String: [String]], yes: Bool, lossy: Bool, taken: (_ name: String, _ path: String) throws -> Void
    ) throws -> [String: Any] {
        let report = try ModelCompatibility.check(local: url)
        if flags["expert-bits"] != nil, gguf || report.family != .glm {
            throw CLIError("--expert-bits is for converting a GLM-5.3-Flash checkpoint; otherwise it " + Settings.expertBitsRetired)
        }

        if gguf {
            guard report.verdict == .runs, let family = report.family else {
                throw CLIError("Origami cannot run \(url.lastPathComponent): \(report.reason)")
            }
            let name = try given ?? derived(GGUFSource.modelPrefix(url.lastPathComponent).replacingOccurrences(of: ".gguf", with: ""))
            try taken(name, url.path)
            return ["name": name, "path": url.path, "family": family.rawValue, "added": ISO8601DateFormatter().string(from: Date())]
        }
        guard let family = report.family, family != .qwen else {
            throw CLIError(
                report.family == .qwen
                    ? Models.notGGUF(url.lastPathComponent) : "Origami cannot run \(url.lastPathComponent): \(report.reason)")
        }
        guard family == .glm else {
            throw CLIError(
                "Origami converts GLM-5.3-Flash checkpoints; for \(family.displayName) use a GGUF (`origami inspect --family` shows which run)"
            )
        }
        let converter = try Models.familyConverter(url, bits: flags["expert-bits"]?.last ?? "2")
        let type = converter.expertType
        let name = try given ?? derived(url.lastPathComponent + "-" + GGUFQuant.name(type).lowercased())
        let target = folder.appendingPathComponent(name + ".gguf")
        try taken(name, target.path)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let free = Stores.volume(folder).free
        let need = Models.conversionNeeds(UInt64(converter.outputBytes))
        print(
            "\(url.lastPathComponent) is \(family.displayName). Origami converts it once into a GGUF with \(GGUFQuant.name(type)) experts and Q8_0 dense "
                + "matrices: \(gigabytes(UInt64(converter.outputBytes))) in \(target.path). The source is only read.")
        var agreed = false
        if let line = ModelCompatibility.lossLine(report) {
            print(line)
            guard Terminal.confirm("Convert it with this loss?", yes: lossy, flag: "--lossy") else {
                throw CLIError("Not added: \(url.lastPathComponent) was not converted (the conversion is lossy; pass --lossy to accept).")
            }
            agreed = true
        }
        guard free >= need else {
            throw CLIError(
                "Converting needs \(gigabytes(need)) free there, 10 GB to spare included (\(gigabytes(free)) now). "
                    + "Pass --to with a folder on a bigger drive: `origami model add <source> --to /Volumes/…`.")
        }
        guard Terminal.confirm("Convert it now? This reads the whole checkpoint once.", yes: yes || agreed) else {
            throw CLIError("Not added: \(url.lastPathComponent) was not converted.")
        }
        let steps = Terminal.steps("converting")
        let total = converter.outputBytes
        do {
            try interruptible { cancelled in try converter.convert(to: target, progress: { steps($0, total) }, cancelled: cancelled) }
        } catch let error as EngineError where error.code == "cancelled" {
            throw CLIError(
                "Stopped: the unfinished conversion \(target.lastPathComponent).partial was deleted (a GLM conversion cannot be resumed; the same command starts it again)"
            )
        }
        return [
            "name": name, "path": target.path, "family": family.rawValue, "converted_from": url.path,
            "added": ISO8601DateFormatter().string(from: Date()),
        ]
    }

    // MARK: status

    /// A cut in either mode for `/v1/status`'s `memory`: `temporarily_reduced` when the budget is well below what the governor
    /// climbs back to now (`recovery_target_bytes`, `SlowedBy.reduced`), and the last cut's
    /// reason and time (`last_cut`).
    static func cutReport(_ governor: MemoryGovernor?, usable: UInt64?) -> [String: Any] {
        guard let governor, let usable else { return [:] }
        let target = governor.target
        return [
            "recovery_target_bytes": target, "temporarily_reduced": SlowedBy.reduced(budget: Double(usable), target: Double(target)),
            "last_cut": governor.lastCut.map { ["reason": $0.reason, "at": ISO8601DateFormatter().string(from: $0.at)] } ?? NSNull(),
        ]
    }

    /// What runs now, from a server's `/v1/status` (`live`): the loaded model and its queue, memory now against its
    /// target with the cuts since load, the expert cache's hits and where misses were read, each copy's state, and the
    /// last request's prompt restore. None when no server answers.
    static func liveLines(_ live: [String: Any]) -> [String] {
        let state = live["status"] as? String ?? "unavailable"
        guard state != "unavailable" else { return [] }
        func percent(_ value: Any?) -> String { "\(Int((((value as? NSNumber)?.doubleValue ?? 0) * 100).rounded()))%" }
        func size(_ value: Any?) -> String { (value as? NSNumber).map { gigabytes($0.uint64Value) } ?? "?" }
        let model = (live["model"] as? [String: Any])?["name"] as? String ?? live["model"] as? String ?? "the model"
        let id = (live["model_id"] as? String).flatMap { $0 == ModelFront.setupID ? nil : $0 }
        let queue = live["queue"] as? [String: Any] ?? [:]
        let waiting = queue["queued"] as? Int ?? 0
        // `degraded` is the machine value; a person reads the dashboard's name for the state.
        let shown = state != "degraded" ? state : "drive gone"
        var lines = [
            (id.map { "\($0) (\(model))" } ?? model) + " loaded, \(shown)" + (queue["busy"] as? Bool == true ? ", replying" : "")
                + (waiting > 0 ? ", \(waiting) waiting" : "")
        ]
        switch state {
        case "loading":
            let loading = live["loading"] as? [String: Any]
            return [
                "loading \(model)" + ((loading?["seconds"] as? Int).map { " for \($0) s" } ?? "")
                    + ((loading?["line"] as? String).map { ": " + $0 } ?? "")
            ]
        case "stopped", "stopping": return ["\(state): no model loaded (`origami start` loads \(model))"]
        case "failed": return ["\(model) did not start: \(live["failure"] as? String ?? "see the server log")"]
        default: break
        }
        if let degraded = live["degraded"] as? String { lines.append(degraded + " (`origami stop` then `origami start` reloads it)") }
        if let memory = live["memory"] as? [String: Any], let budget = memory["budget_bytes"] {
            let cuts = live["memory_pressure_cuts"] as? Int ?? 0
            let cut = memory["last_cut"] as? [String: Any]
            let since = (cut?["at"] as? String).flatMap { ISO8601DateFormatter().date(from: $0) }
            let back = memory["recovery_target_bytes"] ?? memory["target_bytes"]
            lines.append(
                (memory["temporarily_reduced"] as? Bool != true
                    ? "memory: may use \(size(budget)) now" + (memory["cap_bytes"].map { ", its limit is \(size($0))" } ?? "")
                    : "memory: may use \(size(budget)) of \(size(back)) now"
                        + (cut != nil ? " (lower for now: macOS took memory back)" : " (growing as memory frees)"))
                    + "; "
                    + (cuts == 0
                        ? "macOS has not taken memory back since the model loaded"
                        : "macOS took memory back \(cuts) time\(cuts == 1 ? "" : "s") since the model loaded")
                    + ((cut?["reason"] as? String).map {
                        ", the last at \(since.map { $0.formatted(date: Calendar.current.isDateInToday($0) ? .omitted : .abbreviated, time: .shortened) } ?? "?") because "
                            + SlowReason.cutWhy($0)
                    } ?? ""))
        }
        let from = live["experts_from"] as? [String: Any] ?? [:]
        let split = from["split"] as? [String: Any] ?? [:]
        let sources = from["sources"] as? [[String: Any]] ?? []
        if (split["reads"] as? Int ?? 0) > 0 {
            let copies = sources.filter {
                ["hot", "more", "copy", "pack"].contains($0["role"] as? String ?? "") && $0["read_share"] != nil
            }
            lines.append(
                "expert reads: memory \(percent(split["memory"]))"
                    + copies.map { " · \($0["drive"] as? String ?? "copy") copy \(percent($0["read_share"]))" }.joined()
                    + " · model drive \(percent(split["model_drive"]))")
        }
        let copies = sources.filter { ["hot", "more"].contains($0["role"] as? String ?? "") }
        if !copies.isEmpty {
            lines.append(
                "copies: "
                    + copies.map {
                        "\($0["drive"] as? String ?? "?") \($0["state"] as? String ?? "?")"
                            + (($0["bytes"] as? NSNumber).map { " " + gigabytes($0.uint64Value) } ?? "")
                    }.joined(separator: ", "))
        }
        if let last = ((live["requests"] as? [String: Any])?["recent"] as? [[String: Any]])?.last,
            let restore = last["prompt_restore"] as? [String: Any], let wanted = restore["wanted"] as? Int
        {
            let restored = restore["restored"] as? Int ?? 0
            lines.append(
                "last request: \(restored) of \(wanted) prompt tokens reused from a saved copy"
                    + (restored < wanted
                        ? (restore["reason"] as? String).map { ", the rest read again because " + SlowReason.why($0) } ?? "" : ""))
        }
        if let last = ((live["requests"] as? [String: Any])?["recent"] as? [[String: Any]])?.last {
            let verdict = SlowReason.verdict(request: last, status: live)
            if verdict != "nothing unusual" { lines.append("last request: " + verdict) }
        }
        return lines
    }

    static func status(flags: [String: [String]], json: Bool) throws {
        let (lines, report) = try statusReport(flags: flags)
        // Whether it runs, what it serves and with how much memory first; each row keeps its indented lines.
        var blocks: [[String]] = []
        for line in lines {
            if line.hasPrefix(" "), !blocks.isEmpty { blocks[blocks.count - 1].append(line) } else { blocks.append([line]) }
        }
        let rank = ["Server": 0, "Slowed": 1, "Live": 2, "Model": 3, "Memory": 4]
        let ordered = blocks.enumerated().sorted {
            let (a, b) = (rank[String($0.element[0].prefix { $0 != " " })] ?? 5, rank[String($1.element[0].prefix { $0 != " " })] ?? 5)
            return a != b ? a < b : $0.offset < $1.offset
        }
        emit(ordered.flatMap(\.element), report, json)
    }

    static func statusReport(flags: [String: [String]]) throws -> (lines: [String], report: [String: Any]) {
        let settings = try Settings.load(flags: flags)
        var report: [String: Any] = ["version": version, "config_file": settings.configFile.path, "data_dir": settings.dataDir.path]
        report.merge(Tuning.reportFields(settings)) { $1 }
        let history = Tuning.memoryHistory(settings)
        // shortcut: without a loaded model the limit's margin over its budget is unknown, so this suggestion can be up to
        // that margin lower than the server's; pass the plan's budget cap if that ever matters.
        // The entry the running server looks up (its tuning key, which a move or refresh changes); with no server, the
        // newest for the configured model and context.
        let live = DashboardState.status(port: UInt16(clamping: settings.port), key: settings.apiKey)
        let running = (live["tuning"] as? [String: Any])?["key"] as? String
        let measured = Tuning.memoryAdvice(settings, key: running)
        let host = try? OrigamiHost.current()
        let line = Tuning.memoryLine(settings, advice: measured, automatic: host.map(OrigamiPlan.automaticMemory(host:)))
        let learned = history.summary(
            cap: .max, minimum: 0,
            advice: measured ?? settings.memoryLimit.flatMap { history.limitAdvice(limit: $0, cap: $0, minimum: 0) }
        ).merging(["in_force": line]) { $1 }
        report["memory_learned"] = learned
        var lines = ["Memory    " + line.dropFirst("memory: ".count)]
        let now = liveLines(live)
        lines += now.map { "Live      " + $0 }
        if !now.isEmpty { report["live"] = now }
        // What slows it down more than usual (`SlowedBy`), each with its fix on the next line; the notes that only explain its
        // speed are in the JSON.
        let slowed = live["slowed_by"] as? [[String: Any]] ?? []
        for item in slowed {
            lines += ["Slowed by " + (item["text"] as? String ?? ""), "          " + (item["fix"] as? String ?? "")]
        }
        if live["slowed_by"] != nil { report["slowed_by"] = slowed }
        if let notes = live["speed_notes"] { report["speed_notes"] = notes }
        if let advice = (learned["limit_advice"] as? [String: Any])?["text"] as? String { lines.append("Memory    " + advice) }
        if let host {
            lines.append("Mac       \(host.gpuName), \(ram(host.physicalMemory)) memory")
            lines += host.notes.map { "          \($0)" }
            report["mac"] = ["gpu": host.gpuName, "memory": host.physicalMemory]
        }
        report["drive_speeds"] = Calibrations.report(settings)
        lines += Calibrations.lines(settings).map { "Drive     " + $0 }
        // A retired `expert_bits` still set, and the smaller experts an earlier Origami made, which nothing reads now.
        if let note = settings.expertBitsNote { lines.append("Settings  " + note) }
        report["expert_bits_retired"] = settings.expertBitsNote ?? NSNull()
        let update = UpdateCheck.available(settings)
        if let update { lines.append("Update    " + UpdateCheck.line(update)) }
        report["update"] = UpdateCheck.notice(settings) ?? NSNull()
        let retired = Stores.retiredExperts(settings)
        for item in retired {
            lines.append(
                "Unused    \(item.path) (\(gigabytes(item.bytes))): smaller experts an earlier Origami made; nothing reads them now")
            lines.append("          delete: \(item.delete)   (or in the dashboard's Models view)")
        }
        report["unused_expert_files"] = retired.map { ["path": $0.path, "bytes": $0.bytes, "delete": $0.delete] }
        // The saved prompts, the settings file and the server, for every model.
        func finish() -> (lines: [String], report: [String: Any]) {
            let cacheRoot = settings.promptCacheRoot
            let cacheBytes =
                (FileManager.default.enumerator(at: cacheRoot, includingPropertiesForKeys: [.fileSizeKey])?.compactMap {
                    (try? ($0 as? URL)?.resourceValues(forKeys: [.fileSizeKey]))?.fileSize
                }.reduce(0, +)) ?? 0
            lines.append("Cache     prompt cache \(gigabytes(UInt64(cacheBytes))) in \(cacheRoot.path)")
            lines.append(
                "Settings  \(settings.configFile.path)\(FileManager.default.fileExists(atPath: settings.configFile.path) ? "" : " (none; defaults)")"
            )
            let server = serverState(settings)
            lines.append("Server    " + server + (server.hasPrefix("not running") ? ": `origami serve` starts it" : ""))
            report["server"] = server
            // A save skipped for space, or a hot copy that gave space back for one (`DiskBudget`), on the running server.
            if !server.hasPrefix("not ") {
                let budget = DashboardState.status(port: UInt16(settings.port), key: settings.apiKey)["disk_budget"]
                if let disk = DiskBudget.line(budget) { lines.append("Disk      " + disk) }
                if let grew = DiskBudget.growthLine(budget) { lines.append("Disk      " + grew) }
            }
            return (lines, report)
        }
        // A GGUF: its rows as `doctor` gives them (`FamilySetup.rows`).
        if let family = FamilySetup.named(settings) {
            let (rows, fields) = FamilySetup.rows(family, settings: settings, host: host)
            for row in rows {
                let label = row.label.prefix(1).uppercased() + row.label.dropFirst()
                lines.append(label.padding(toLength: 10, withPad: " ", startingAt: 0) + row.text)
                lines += row.more.map { "          " + $0 }
            }
            report.merge(fields) { $1 }
            return finish()
        }
        let added = ((try? ModelRegistry.entries(settings)) ?? []).compactMap { $0["name"] as? String }
        if settings.model == nil, !added.isEmpty {
            lines.append(
                "Model     no default model; added: \(added.joined(separator: ", ")) (pass --model <name>, or `origami model default <name>`)"
            )
        } else {
            do { _ = try modelFile(settings) } catch { lines.append("Model     \(error)") }
        }
        return finish()
    }

    // MARK: model

    /// `origami model list|add|replace|remove|default`: named models (`ModelRegistry`); `--model <name>` and the
    /// `model` setting accept a name. Removing a name never touches the model's files. `replace` adds a model under a
    /// name already registered, keeping that entry's settings.
    static func model(_ arguments: [String], flags: [String: [String]], switches: Set<String>) async throws {
        let settings = try Settings.load(flags: flags)
        let entries = try ModelRegistry.entries(settings)
        let usage =
            "Usage: origami model list | add <file.gguf|folder|org/repo> [--name <name>] [--to <folder>] [--expert-bits 2|4|8] | add <experts.gguf> --base <model> [--name <name>] | replace <name> <file.gguf|folder|org/repo> [--base <model>] | remove <name> | move <name> <folder> | default <name>"
        func named(_ name: String) throws -> [String: Any] {
            guard let entry = entries.first(where: { $0["name"] as? String == name }) else {
                throw CLIError("No model named \(name); `origami model list` shows them")
            }
            return entry
        }
        switch arguments.first ?? "list" {
        case "list":
            var lines: [String] = []
            let mounted = Storage.volumes()
            Storage.noteVolumes(settings, volumes: mounted)
            let relinks = Storage.relinks(settings, volumes: mounted)
            let aliases = ModelRegistry.aliases(entries, default: settings.model)
            for entry in entries {
                let name = entry["name"] as? String ?? "?"
                let path = entry["path"] as? String ?? "?"
                var line = (name == settings.model ? "* " : "  ") + name + "  " + path
                var bytes = ((entry["manifest"] as? [String: Any])?["bytes"] as? Int64).map { UInt64(max(0, $0)) }
                // A low-bit variant: its base's files and its experts file, each with its size.
                let experts = ExpertVariant.filesSummary(ExpertVariant.expertFiles(entry))
                if experts != nil, bytes == nil, let parts = try? GGUFSource.parts(URL(fileURLWithPath: path)) {
                    bytes = parts.files.reduce(UInt64(0)) {
                        $0 + UInt64(max(0, Models.fileSize(parts.folder.appendingPathComponent($1)) ?? 0))
                    }
                }
                // A low-bit variant: what it reads, not its base's size.
                if let read = ExpertVariant.familyBytes(entry) {
                    line +=
                        ", \(gigabytes(read)) read (the base's weights other than its experts, and the experts file \(experts?.text ?? "?"))"
                } else {
                    if let bytes { line += ", " + gigabytes(bytes) }
                    if let experts { line += " + \(gigabytes(experts.bytes)) experts file \(experts.text)" }
                }
                if let base = entry["base"] as? String { line += ", \(base) with low-bit experts (replies differ from exact)" }
                let gguf = Models.isGGUF(path)
                if let moved = relinks.first(where: { $0.setting == "model " + name }) {
                    line += "  (missing; at \(moved.to) on a renamed or remounted drive: `origami relink`)"
                } else if let drive = driveNotConnected(path) {
                    line += "  (drive \(drive) not connected)"
                } else if !FileManager.default.fileExists(atPath: gguf ? path : path + "/config.json") {
                    line += gguf ? "  (file missing)" : "  (folder missing)"
                }
                if let alias = aliases.first(where: { $0.value == name })?.key { line += "  (alias \(alias))" }
                lines.append(line)
                if let why = ModelRegistry.refusal(entry) { lines.append("    no longer runs: " + why) }
            }
            lines =
                lines.isEmpty
                ? [
                    "No models added; `origami model add <file.gguf>` names one, `origami setup` downloads one."
                        + (settings.model.map { " Origami serves \($0)." } ?? "")
                ]
                : lines + [
                    "", "* the default (`origami model default <name>` changes it)",
                    "alias: a request may name the family (qwen, glm, deepseek, nemochonk) instead; it means the default model of that family, else the one added last",
                ]
            let models = entries.map { entry in
                ModelRegistry.refusal(entry).map { why in entry.merging(["no_longer_runs": why]) { $1 } } ?? entry
            }
            emit(lines, ["default": settings.model ?? NSNull(), "models": models, "aliases": aliases], switches.contains("json"))
        case "standalone":
            throw CLIError(
                "`origami model standalone` was removed in 3.7.0: it copied the MLX base of a low-bit Qwen model, and MLX folders no longer run"
            )
        case "add", "replace":
            // `replace <name> <source>`: the add below, under that name, in place of its entry.
            var arguments = arguments
            var replacing: [String: Any]?
            if arguments.first == "replace" {
                guard arguments.count == 3, flags["name"] == nil else { throw CLIError.usage(usage) }
                replacing = try named(arguments[1])
                if flags["base"]?.last == arguments[1] { throw CLIError("\(arguments[1]) cannot be the base of its own replacement") }
                arguments = ["add", arguments[2]]
            }
            guard arguments.count == 2 else { throw CLIError.usage(usage) }
            func valid(_ name: String) throws -> String {
                guard name.range(of: "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", options: .regularExpression) != nil else {
                    throw CLIError.usage("A model name is letters, digits, '.', '_' and '-' (up to 64), e.g. --name flash-3bit")
                }
                return name
            }
            let given = try replacing?["name"] as? String ?? flags["name"]?.last.map(valid)
            // Where a download or conversion is written: --to <folder> (the dashboard's choice), else the models folder.
            let destination = flags["to"]?.last.map { URL(fileURLWithPath: Settings.expand($0), isDirectory: true) } ?? settings.modelsDir
            if destination.path.hasPrefix("/Volumes/"), !Stores.volume(destination).mounted {
                throw CLIError("\(Stores.driveName(destination.path)) is not connected; connect it or pass another --to folder")
            }
            // What `model replace` reports left behind is judged against what the old entry had before anything changed.
            let before = replacing.map { _ in Storage.map(settings, found: ([], "the command line does not search for models")) }
            /// After the new entry is saved: what the old one leaves behind, and the running server told.
            func afterReplace(_ entry: [String: Any]) async {
                guard let replacing, let before else { return }
                await Self.replaced(replacing, by: entry, before: before, settings: settings)
            }
            let spec = arguments[1]
            func derived(_ text: String) throws -> String {
                let base = (text.split(separator: "/").last.map(String.init) ?? "model")
                    .map { $0.isASCII && ($0.isLetter || $0.isNumber) || "._-".contains($0) ? $0 : "-" }
                return try valid(String(String(base).prefix(64)))
            }
            // Agreed to a conversion that quantizes weights a second time (`--lossy`, or asked and answered).
            var lossy = switches.contains("lossy")
            /// A name derived again for another copy (another path) would silently re-point the first: refused without --name,
            /// before anything is converted.
            func sameName(_ name: String, _ path: String) throws {
                // A replacement written over the files of the model it replaces (a conversion of the same name) is refused.
                if let old = replacing?["path"] as? String, path == old, !ExpertVariant.owns(path, settings: settings) {
                    throw CLIError("\(path) is \(name)'s own files already: replace it with another (a conversion: --to <another folder>)")
                }
                guard given == nil, let earlier = entries.first(where: { $0["name"] as? String == name })?["path"] as? String,
                    earlier != path
                else { return }
                throw CLIError(
                    "\(name) already names \(earlier); pass --name <another name> to add this copy too, or `origami model remove \(name)` first"
                )
            }
            let gguf = Models.isGGUF(Settings.expand(spec))
            var url =
                gguf
                ? URL(fileURLWithPath: Settings.expand(spec))
                : FileManager.default.fileExists(atPath: Settings.expand(spec) + "/config.json")
                    ? URL(fileURLWithPath: Settings.expand(spec), isDirectory: true) : Models.locate(spec, settings: settings)
            if spec.lowercased().hasSuffix(".gguf"), !FileManager.default.fileExists(atPath: Settings.expand(spec)) {
                let why = missingModel(spec, settings: settings)
                throw CLIError(why.prefix(1).uppercased() + why.dropFirst())
            }
            // Only `owner/repo` is offered as a download, and not when `owner` is a folder here: then both readings are
            // printed and nothing is assumed.
            let local = FileManager.default.currentDirectoryPath + "/" + spec
            if url == nil, spec.contains("/"), !"/~.".contains(spec.first!),
                spec.split(separator: "/", omittingEmptySubsequences: false).count != 2
                    || FileManager.default.fileExists(atPath: String(spec.prefix { $0 != "/" }))
            {
                throw CLIError(
                    "No model at \(local) (a .gguf file, or a checkpoint folder with its config.json)"
                        + (spec.split(separator: "/", omittingEmptySubsequences: false).count == 2
                            ? "; \(spec) may also mean the Hugging Face repo \(spec), not downloaded because ./\(spec.prefix { $0 != "/" }) is a folder here. Fix the path, or run the command from another folder to download that repo"
                            : ": fix the path"))
            }
            if url == nil, spec.contains("/"), !"/~.".contains(spec.first!) {
                let folder = destination.appendingPathComponent(spec.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
                // Known before a byte is fetched: a repo of GGUF files, a model Origami cannot use, a drive too small to
                // hold the download and its conversion (what an interrupted download or conversion holds there counts).
                let report = try Models.checkRepo(spec)
                guard report.family != .qwen else { throw CLIError(Models.notGGUF(spec)) }
                if report.verdict == .converts, let family = report.family {
                    let base = String(report.source.dropFirst(spec.count + 1))
                    let need = Models.conversionNeeds(
                        UInt64(max(0, report.totalBytes))
                            + (try Models.conversionBytes(hub: HubRepo(spec), base: base, family: family)))
                    let held = Storage.size(folder.path).allocated
                    let free = Stores.volume(destination).free
                    guard free + held >= need else {
                        throw CLIError(
                            "Downloading and converting \(spec) needs \(gigabytes(need)) free in \(destination.path), 10 GB to spare included (\(gigabytes(free)) now). "
                                + "Nothing was downloaded; pass --to with a folder on a bigger drive.")
                    }
                }
                // A conversion that quantizes weights a second time is named and agreed to before the download.
                if let line = ModelCompatibility.lossLine(report) {
                    print(line)
                    guard Terminal.confirm("Convert it with this loss once downloaded?", yes: lossy, flag: "--lossy") else {
                        throw CLIError("Not added: \(spec) was not downloaded (its conversion is lossy; pass --lossy to accept).")
                    }
                    lossy = true
                }
                guard Terminal.confirm("\(spec) is not on this Mac. Download it from Hugging Face?", yes: switches.contains("yes")) else {
                    throw CLIError("Not added: \(spec) was not downloaded.")
                }
                url = try await Models.download(repo: spec, settings: settings, into: flags["to"] == nil ? nil : folder)
            }
            guard let url else {
                throw CLIError("No model at \(spec): pass a .gguf file (`origami inspect --family <repo>` shows which run)")
            }
            // Low-bit experts from a GGUF on an exact GGUF already here: only an entry, its path the base's; nothing copied.
            if let base = flags["base"]?.last {
                let name = try given ?? derived(GGUFSource.modelPrefix(url.lastPathComponent).replacingOccurrences(of: ".gguf", with: ""))
                if replacing == nil, let earlier = entries.first(where: { $0["name"] as? String == name }), earlier["base"] == nil {
                    throw CLIError("\(name) already names a model; pass --name <another name>")
                }
                guard
                    var entry = try ExpertVariant.family(
                        experts: url, base: base, name: name, settings: settings, yes: switches.contains("yes"))
                else { throw CLIError(ExpertVariant.notABase(base, settings: settings)) }
                let kept = ExpertVariant.keepSettings(&entry, from: entries, always: replacing != nil)
                let replaced = try ModelRegistry.put(entry, settings: settings)
                var probe = settings
                probe.model = name
                let note = ExpertVariant.note(
                    try ExpertVariant.source(URL(fileURLWithPath: entry["path"] as! String), settings: probe))!
                print("\(replaced ? "Updated" : "Added") \(name): \(base) with \(note).")
                if let kept { print(kept) }
                await afterReplace(entry)
                print("Opt-in: \(base) itself stays exact. Serve it with `origami serve --model \(name)`.")
                if let line = ExpertVariant.seedCounts(name, settings: settings) {
                    print(line.prefix(1).uppercased() + line.dropFirst() + ".")
                }
                return
            }
            // A GGUF runs as stored; a GLM safetensors checkpoint converts once to a GGUF.
            var entry = try addFamilyModel(
                url, gguf: gguf, name: given, derived: derived, into: destination, flags: flags,
                yes: switches.contains("yes"), lossy: lossy, taken: sameName)
            let kept = ExpertVariant.keepSettings(&entry, from: entries, always: replacing != nil)
            let replaced = try ModelRegistry.put(entry, settings: settings)
            print(
                "\(replaced ? "Updated" : "Added") \(entry["name"]!): \(entry["path"]!). Serve it with `origami serve --model \(entry["name"]!)`, "
                    + "or make it the default: `origami model default \(entry["name"]!)`.")
            if let kept { print(kept) }
            await afterReplace(entry)
        case "remove":
            guard arguments.count == 2 else { throw CLIError.usage(usage) }
            let entry = try named(arguments[1])
            let path = entry["path"] as? String ?? "?"
            ModelRegistry.retire(entry, settings: settings)
            try ModelRegistry.update(settings) { $0.removeAll { $0["name"] as? String == arguments[1] } }
            if settings.model == arguments[1] { try Settings.write(["model": nil], to: settings.configFile) }
            if entry["base"] != nil, ExpertVariant.owns(path, settings: settings) {
                // Links and two small files that an earlier `model add --base` wrote; the links' targets stay.
                try? FileManager.default.removeItem(atPath: path)
                print(
                    "Removed \(arguments[1]) and its generated folder; \(entry["base"]!) and \(entry["experts"] ?? "the experts file") are untouched."
                )
            } else if entry["base"] != nil {
                print("Removed \(arguments[1]); \(entry["base"]!) and \(entry["experts"] ?? "the experts file") are untouched.")
            } else {
                print(
                    "Removed \(arguments[1]); its files in \(path) are untouched. Its hot copy and saved prompts stay too; the dashboard's Models view lists and deletes them."
                )
            }
        case "move":
            guard arguments.count == 3 else { throw CLIError.usage(usage) }
            _ = try named(arguments[1])
            try requireNoServer(settings, "model move")
            let all = Storage.items(settings, found: ([], "the command line does not search for models"))
            guard let item = all.first(where: { $0.role == "model" && $0.model == arguments[1] }) else {
                throw CLIError("\(arguments[1]) has no files of its own to move (a low-bit variant moves with its base)")
            }
            print(try move(item, to: Settings.expand(arguments[2]), settings: settings, items: all))
        case "default":
            guard arguments.count == 2 else { throw CLIError.usage(usage) }
            _ = try named(arguments[1])
            try Settings.write(["model": arguments[1]], to: settings.configFile)
            print("\(arguments[1]) is the default model; a running server loads it after a restart.")
        default: throw CLIError.usage(usage)
        }
    }

    /// `model replace`, once `new` is saved under `old`'s name: a Qwen variant's generated folder
    /// of links goes (as `model remove` removes it); what was kept for the old build's files and cannot serve the new one
    /// (hot copies and saved prompts, by fingerprint or GGUF key, and usage counts) is named with how to remove it,
    /// and so are the variants made on it; a server on the port loads a loaded old build's replacement after its reply.
    static func replaced(
        _ old: [String: Any], by new: [String: Any], before: (items: [Storage.Item], prompts: [SavedPrompts.Build]), settings: Settings
    ) async {
        let name = old["name"] as? String ?? "?"
        let manager = FileManager.default
        if old["base"] != nil, let path = old["path"] as? String, path != new["path"] as? String,
            ExpertVariant.owns(path, settings: settings)
        {
            try? manager.removeItem(atPath: path)
        }
        let after = Storage.map(settings, found: ([], "the command line does not search for models"))
        let kept = Set(after.items.filter { $0.model == name }.map(\.path) + after.prompts.filter { $0.model == name }.map(\.path))
        var left = before.items.filter { $0.model == name && $0.role != "model" && !kept.contains($0.path) }.map {
            "  \($0.role) \($0.path) (\(gigabytes($0.allocated))): delete it in the dashboard's Models view"
        }
        left += before.prompts.filter { $0.model == name && !kept.contains($0.path) }.map {
            "  saved prompts \($0.path) (\(gigabytes($0.bytes)), \($0.conversations) conversations): `origami cache prune` removes them"
        }
        // Usage counts, by the build's identity: a GGUF's key, an old MLX folder's fingerprint.
        func counts(_ entry: [String: Any]) -> [URL] {
            guard entry["family"] != nil else {
                return ((entry["manifest"] as? [String: Any])?["fingerprint"] as? String).map {
                    [settings.dataDir.appendingPathComponent("routing-\($0.prefix(12)).json")]
                } ?? []
            }
            guard let path = entry["path"] as? String, let parts = try? GGUFSource.parts(URL(fileURLWithPath: path)) else { return [] }
            let key = FamilySupport.key(folder: parts.folder, files: parts.files, experts: ExpertVariant.expertFiles(entry))
            return ["uses.json", "misses.json"].map { settings.dataDir.appendingPathComponent("family/\(key)/\($0)") }
        }
        let now = counts(new)
        for from in counts(old) where manager.fileExists(atPath: from.path) && !now.contains(from) {
            left.append("  usage counts \(from.path): delete the file; the new files are counted afresh")
        }
        print(
            left.isEmpty
                ? "Nothing kept for \(name)'s old files is left behind."
                : (["Left on disk for \(name)'s old files (each is keyed by those files, so the new ones cannot use it):"] + left)
                    .joined(separator: "\n"))
        let variants = ((try? ModelRegistry.entries(settings)) ?? []).filter { $0["base"] as? String == name }.compactMap {
            $0["name"] as? String
        }
        if !variants.isEmpty {
            print(
                "\(variants.joined(separator: ", ")) still read\(variants.count == 1 ? "s" : "") \(name)'s old files: replace "
                    + "\(variants.count == 1 ? "it" : "them") too (`origami model replace <name> <experts.gguf> --base \(name)`) before those files go."
            )
        }
        // A server on the port loads the new files in place of the old ones it runs (`POST v1/reload` with the model).
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(settings.port)/v1/reload")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 10
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let key = settings.apiKey { request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization") }
        request.httpBody = try? JSONSerialization.data(withJSONObject: ["model": name])
        guard let (data, response) = try? await URLSession.shared.data(for: request) else { return }
        let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        switch (response as? HTTPURLResponse)?.statusCode {
        case 202: print("The server on port \(settings.port) loads the new files of \(name) after its current reply.")
        case 200: print("The server on port \(settings.port) reads the new files the next time it loads \(name).")
        default:
            print(
                "The server on port \(settings.port) did not reload \(name) ("
                    + ((object["error"] as? [String: Any])?["message"] as? String ?? "HTTP error")
                    + "): `origami stop` then `origami start` loads the new files.")
        }
    }

    static func emit(_ lines: [String], _ report: [String: Any], _ json: Bool) {
        if json, let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]) {
            print(String(decoding: data, as: UTF8.self))
        } else {
            print(lines.joined(separator: "\n"))
        }
    }

    /// Asks a running server on the settings' port for its health, without blocking for long.
    static func serverState(_ settings: Settings) -> String {
        let port = settings.port
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
        request.timeoutInterval = 1
        if let key = settings.apiKey { request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization") }
        // Written by the URLSession callback before it signals; read only after that signal, never after a timeout.
        final class Box: @unchecked Sendable { var text = "not running on port" }
        let box = Box()
        let done = DispatchSemaphore(value: 0)
        URLSession.shared.dataTask(with: request) { data, response, _ in
            if (response as? HTTPURLResponse)?.statusCode == 401 {
                box.text = "running with another API key (api_key) on port"
            } else if let data, let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                box.text = "\(object["status"] ?? "?") on port"
            }
            done.signal()
        }.resume()
        guard done.wait(timeout: .now() + 1.5) == .success else { return "not answering on port \(port)" }
        return "\(box.text) \(port)"
    }

    /// For a command that needs a ready server: the state the server is in, and what to do, when it is not ready.
    static func requireReady(_ settings: Settings) throws {
        let state = serverState(settings)
        guard !state.hasPrefix("ready") else { return }
        let next =
            state.hasPrefix("not running")
            ? "start `origami serve` first" : state.hasPrefix("stopped") ? "run `origami start`" : "see `origami status`"
        throw CLIError("No ready Origami server: \(state); \(next)")
    }

    /// `origami stop` and `origami start`: the running server's Stop and unload and Start (`POST v1/stop`, `v1/start`),
    /// waiting until the model is unloaded, or runs (or fails to start) again.
    static func power(start: Bool, flags: [String: [String]]) async throws {
        let settings = try Settings.load(flags: flags)
        let port = settings.port
        func ask(_ path: String, post: Bool = false) async throws -> (code: Int, body: [String: Any]) {
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/" + path)!)
            request.timeoutInterval = 10
            if let key = settings.apiKey { request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization") }
            if post {
                request.httpMethod = "POST"
                request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                request.httpBody = Data("{}".utf8)
            }
            let (data, response) = try await URLSession.shared.data(for: request)
            return (
                (response as? HTTPURLResponse)?.statusCode ?? 0, (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
            )
        }
        let answer: (code: Int, body: [String: Any])
        do { answer = try await ask(start ? "v1/start" : "v1/stop", post: true) } catch {
            throw CLIError("No Origami server answers on port \(port); origami serve starts one")
        }
        guard [200, 202].contains(answer.code) else {
            if answer.code == 401 { throw CLIError("The server on port \(port) has another API key (api_key)") }
            if [404, 405].contains(answer.code) {
                throw CLIError(
                    "The server on port \(port) has no \(start ? "Start" : "Stop and unload") (an older Origami, or one serving --single-model)"
                )
            }
            throw CLIError(((answer.body["error"] as? [String: Any])?["message"] as? String) ?? "The server answered HTTP \(answer.code)")
        }
        let model = answer.body["model"] as? String ?? "the model"
        if start && answer.code == 200 { return print("Origami is not stopped (\(model)); origami doctor shows how it is.") }
        if start, answer.body["retried"] as? Bool == true {
            print("The last start failed (\(answer.body["failure"] as? String ?? "see the server's log")); starting \(model) again.")
        }
        if !start && answer.body["status"] as? String == "stopping" {
            print("Stopping: a running request gets up to \(answer.body["wait_seconds"] as? Int ?? 30) s to finish, then it is cancelled.")
        }
        // Until it is unloaded (a few seconds, or the wait), or runs or fails again (a load takes about a minute).
        let deadline = Date().addingTimeInterval(start ? 900 : 300)
        while Date() < deadline {
            try await Task.sleep(for: .milliseconds(500))
            guard let state = try? await ask("health").body else { continue }
            switch (start, state["status"] as? String) {
            case (false, "stopped"):
                print(
                    "Stopped: \(model) is unloaded"
                        + ((state["freed_bytes"] as? NSNumber).map { ", about \(OrigamiPlan.gigabytes($0.uint64Value)) back to macOS" }
                            ?? "")
                        + ". The dashboard still answers; origami start, or Start there, loads it again.")
                if let note = state["note"] as? String { print(note) }
                return
            case (true, "ready"): return print("Ready: \(model) runs again.")
            case (true, "failed"): throw CLIError(state["failure"] as? String ?? "\(model) did not start; the server's log says why")
            default: continue
            }
        }
        throw CLIError(
            start
                ? "\(model) is still loading; the dashboard shows when it is ready"
                : "The model is still unloading; origami doctor shows when it has stopped")
    }

    /// `origami store` (3.6 and earlier): what replaced it.
    static func store() -> CLIError { CLIError("`origami store` " + Settings.retired["stores"]!) }

    /// Moves a storage map item as the dashboard's Move does (`Storage.plan`, then `Storage.execute` with its journal), with
    /// progress on the terminal; Ctrl-C cancels a copy under way and puts everything back.
    static func move(_ item: Storage.Item, to folder: String, settings: Settings, items: [Storage.Item]) throws -> String {
        let plan = try Storage.plan(item, to: folder, settings: settings, items: items)
        print(
            plan.renames
                ? "Moving \(item.name) to \(plan.folder) (the same drive: renamed, nothing copied)."
                : "Moving \(item.name) to \(plan.folder): \(gigabytes(plan.bytes)) copied, read back and compared, then the original deleted. Ctrl-C cancels."
        )
        defer { Terminal.progress(nil) }
        return try interruptible { cancelled in
            try Storage.execute(
                plan, settings: settings,
                step: { text, fraction in Terminal.progress(text + (fraction.map { String(format: " %.0f%%", $0 * 100) } ?? "")) },
                cancelled: cancelled)
        }
    }
    /// Runs `body` with Ctrl-C (and a stop, SIGTERM) turned into a request it polls: what it does then is its own to undo.
    static func interruptible<T>(_ body: (@escaping @Sendable () -> Bool) throws -> T) rethrows -> T {
        let stop = StopFlag()
        let sources = [SIGINT, SIGTERM].map { number in
            let previous = signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
            source.setEventHandler { stop.raise() }
            source.resume()
            return (number, previous, source)
        }
        defer {
            for (number, previous, source) in sources {
                source.cancel()
                signal(number, previous)
            }
        }
        return try body { stop.isRaised }
    }

    final class StopFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var raised = false
        func raise() { lock.withLock { raised = true } }
        var isRaised: Bool { lock.withLock { raised } }
    }

    /// `origami move [list]` and `origami move recover [<id>]`: the moves a stop interrupted (their journals in
    /// `<data_dir>/moves`), and finishing or undoing them as the dashboard's Recover does.
    static func moves(_ arguments: [String], flags: [String: [String]]) throws {
        let settings = try Settings.load(flags: flags)
        let pending = MoveJournal.pending(settings).sorted { ($0["created"] as? Double ?? 0) < ($1["created"] as? Double ?? 0) }
        func line(_ record: [String: Any]) -> String {
            let from = ((record["pairs"] as? [[String: Any]])?.first?["from"] as? String) ?? "?"
            return
                "\(record["id"] as? String ?? "?")  \(record["name"] as? String ?? "?")  \(from) → \(record["folder"] as? String ?? "?")  ("
                + (record["phase"] as? String == "committed"
                    ? "moved; " + (record["rebind"] != nil ? "carry-over or " : "") + "cleanup left)"
                    : "stopped while \(record["phase"] as? String ?? "copying"))")
        }
        switch arguments.first ?? "list" {
        case "list":
            if pending.isEmpty { print("No interrupted moves.") }
            for record in pending { print(line(record)) }
            if !pending.isEmpty { print("`origami move recover` finishes or undoes them, with the server quit.") }
        case "recover":
            guard arguments.count <= 2 else { throw CLIError.usage("Usage: origami move recover [<id>]") }
            let chosen = pending.filter { arguments.count < 2 || $0["id"] as? String == arguments[1] }
            guard !chosen.isEmpty else {
                if arguments.count == 2 { throw CLIError("No interrupted move \(arguments[1]); `origami move list` shows them") }
                print("No interrupted moves.")
                return
            }
            try requireNoServer(settings, "move recover")
            var failed = 0
            for record in chosen {
                let name = record["name"] as? String ?? "?"
                do { print("\(name): " + (try MoveJournal.recover(record["id"] as? String ?? "", settings: settings)) + ".") } catch {
                    print("\(name): not recovered: \(error)")
                    failed += 1
                }
            }
            if failed > 0 { throw CLIError("\(failed) of \(chosen.count) moves not recovered; their journals are kept") }
        default: throw CLIError.usage("Usage: origami move list | recover [<id>]")
        }
    }

    /// `origami service install|remove`: the LaunchAgent of docs/integration.md, written to
    /// `~/Library/LaunchAgents/<label>.plist` and loaded (`launchctl bootstrap`), or unloaded and deleted. It runs this
    /// binary's `serve` with the setting options given and the `ORIGAMI_*` variables of this shell, logs to
    /// `~/Library/Logs/Origami/<label>.log`, and prints exactly what it wrote; a different plist there is replaced only
    /// with --yes. The job's program is the launcher (`Tools/launcher`, built beside this binary), copied once to a fixed
    /// place and never replaced: macOS ties the Removable Volumes permission to the program's file, so an upgrade of
    /// origami is not asked about again. `ORIGAMI_TEST_LAUNCHCTL` runs another program in place of launchctl (checks).
    static func service(_ arguments: [String], flags: [String: [String]], yes: Bool) throws {
        let label = flags["label"]?.last ?? "com.origami.serve"
        guard label.range(of: "^[A-Za-z0-9][A-Za-z0-9._-]*$", options: .regularExpression) != nil else {
            throw CLIError.usage("A label is letters, digits, '.', '_' and '-', such as com.origami.serve")
        }
        // HOME first: Foundation's home folder ignores it, and the checks give the command a home of its own.
        let home =
            ProcessInfo.processInfo.environment["HOME"].map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? FileManager.default.homeDirectoryForCurrentUser
        let plist = home.appendingPathComponent("Library/LaunchAgents/\(label).plist")
        let domain = "gui/\(getuid())"
        func launchctl(_ arguments: [String]) -> (status: Int32, output: String) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: ProcessInfo.processInfo.environment["ORIGAMI_TEST_LAUNCHCTL"] ?? "/bin/launchctl")
            process.arguments = arguments
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            guard (try? process.run()) != nil else { return (-1, "cannot run launchctl") }
            let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            process.waitUntilExit()
            return (process.terminationStatus, output.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        switch arguments.first {
        case "install":
            let settings = try Settings.load(flags: flags)
            guard var binary = Bundle.main.executableURL.map({ $0.resolvingSymlinksInPath().path }) else {
                throw CLIError("Cannot tell where this origami binary is")
            }
            // Installed by Homebrew: the version's folder goes at the next upgrade, its `opt` link stays.
            if let keg = binary.range(of: "/Cellar/origami/[^/]+/", options: .regularExpression) {
                binary.replaceSubrange(keg, with: "/opt/origami/")
            }
            let logs = home.appendingPathComponent("Library/Logs/Origami", isDirectory: true)
            let environment = ProcessInfo.processInfo.environment.filter { $0.key.hasPrefix("ORIGAMI_") }
            // Every setting option given is carried into the service's arguments, its folders made absolute the way
            // they read here (launchd starts the service in /).
            let folders: Set = [
                "model", "data-dir", "context-dir", "hot-copy-dir", "request-log", "prompt-reader", "models-dirs",
            ]
            // The launcher: the one copied before, else the one built beside this binary copied there; without either,
            // origami itself is the program (and an upgrade is asked about again).
            let launcher = home.appendingPathComponent("Library/Application Support/Origami Launcher/origami-launcher")
            let built = URL(fileURLWithPath: binary).deletingLastPathComponent().appendingPathComponent("origami-launcher")
            if !FileManager.default.fileExists(atPath: launcher.path), FileManager.default.isExecutableFile(atPath: built.path) {
                try FileManager.default.createDirectory(at: launcher.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.copyItem(at: built, to: launcher)
            }
            let launched = FileManager.default.isExecutableFile(atPath: launcher.path)
            var program = (launched ? [launcher.path] : []) + [binary, "serve"]
            for option in settingOptions {
                for value in (flags[option] ?? []).suffix(1) {
                    let key = option.replacingOccurrences(of: "-", with: "_")
                    let stored = try folders.contains(option) ? Settings.storedValue(key, value, current: settings) as? String : nil
                    program += ["--" + option, option == "config" ? Settings.expand(value) : stored ?? value]
                }
            }
            let contents: [String: Any] = [
                "Label": label, "ProgramArguments": program, "RunAtLoad": true, "KeepAlive": true, "ExitTimeOut": 180,
                "StandardErrorPath": logs.appendingPathComponent(label + ".log").path,
            ].merging(environment.isEmpty ? [:] : ["EnvironmentVariables": environment]) { $1 }
            let data = try PropertyListSerialization.data(fromPropertyList: contents, format: .xml, options: 0)
            if let existing = try? Data(contentsOf: plist), existing != data, !yes {
                throw CLIError("\(plist.path) holds a different service; `origami service install --yes` replaces it")
            }
            // launchd would create the log folder itself, readable by others.
            try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try FileManager.default.createDirectory(at: plist.deletingLastPathComponent(), withIntermediateDirectories: true)
            _ = launchctl(["bootout", domain + "/" + label])
            // launchd keeps the old job until its server has exited (up to ExitTimeOut); a bootstrap meanwhile fails.
            if launchctl(["print", domain + "/" + label]).status == 0 {
                print("Waiting for the running service to stop…")
                let deadline = Date().addingTimeInterval(190)
                while launchctl(["print", domain + "/" + label]).status == 0 {
                    guard Date() < deadline else {
                        throw CLIError("The running service \(label) did not stop within 190 s; run `origami service install` again")
                    }
                    Thread.sleep(forTimeInterval: 0.5)
                }
            }
            // It may hold a key from the shell: readable by this user only, and shown as "(set)".
            try StateFile.replacePrivate(plist, with: data)
            let secrets = Settings.secretKeys.map { "ORIGAMI_" + $0.uppercased() }.filter { environment[$0] != nil }
            var shown = contents
            if !secrets.isEmpty { shown["EnvironmentVariables"] = environment.merging(secrets.map { ($0, "(set)") }) { $1 } }
            let text = try PropertyListSerialization.data(fromPropertyList: shown, format: .xml, options: 0)
            print("Wrote \(plist.path):\n" + String(decoding: text, as: UTF8.self))
            if !secrets.isEmpty { print("It holds \(secrets.joined(separator: " and ")) from this shell, so only you can read it.") }
            let loaded = launchctl(["bootstrap", domain, plist.path])
            guard loaded.status == 0 else { throw CLIError("launchctl bootstrap \(domain) \(plist.path) failed: \(loaded.output)") }
            print(
                "Loaded: it starts now and at each login. `origami service remove\(flags["label"] == nil ? "" : " --label \(label)")` stops and deletes it."
            )
            let external =
                ([Models.locate(settings.model, settings: settings)?.path, settings.dataDir.path, settings.promptCacheRoot.path]
                + settings.hotCopyMore.map(\.folder.path) + [settings.hotCopyDir?.path]).compactMap { $0 }.filter {
                    $0.hasPrefix("/Volumes/")
                }
            if !external.isEmpty {
                print(
                    "Its files are on an external drive (\(external[0])): macOS may ask once to allow Removable Volumes for "
                        + (launched ? "origami-launcher" : "origami")
                        + "; allow it (System Settings › Privacy & Security › Files and Folders)"
                        + (launched
                            ? ". Keep \(launcher.path) where it is: an upgrade of origami is not asked about again."
                            : ", and again after replacing the binary (no origami-launcher was built beside it)."))
            }
        case "remove":
            let unloaded = launchctl(["bootout", domain + "/" + label])
            let existed = FileManager.default.fileExists(atPath: plist.path)
            if existed { try FileManager.default.removeItem(at: plist) }
            print(
                existed || unloaded.status == 0
                    ? "Removed the service \(label)\(existed ? " (\(plist.path))" : "")\(unloaded.status == 0 ? "; stopped" : "")."
                    : "No service \(label) is installed.")
        default: throw CLIError.usage("Usage: origami service install|remove [--label <label>] [--yes]")
        }
    }

    /// `origami relink`: the folders settings name on a drive renamed or mounted under another name (`Storage.relinks`),
    /// shown, then used once confirmed.
    static func relink(flags: [String: [String]], yes: Bool) throws {
        let settings = try Settings.load(flags: flags)
        let volumes = Storage.volumes()
        Storage.noteVolumes(settings, volumes: volumes)
        let found = Storage.relinks(settings, volumes: volumes)
        guard !found.isEmpty else {
            print("Nothing to relink: every folder the settings name is where they say, or no connected drive holds it.")
            return
        }
        print("On a drive renamed or mounted under another name:")
        for item in found { print("  \(item.setting): \(item.from)\n    is at \(item.to) (\(item.how))") }
        try requireNoServer(settings, "relink")
        guard Terminal.confirm("Use the new places?", yes: yes) else { throw CLIError("Nothing was changed (not confirmed).") }
        for line in try Storage.relink(found, settings: settings) { print(line) }
        Storage.noteVolumes(try Settings.load(flags: flags), volumes: volumes)
    }

    /// Subfolders of an earlier version's store that hold an Origami pack, further copy, Qwen hot copy (`hot/index.json`) or the
    /// 3- or 2-bit pack an earlier Origami made (`Stores.retiredExperts`), known by a header in
    /// Origami's store format: a folder that merely holds a file of that name is the user's.
    static func origamiFolders(in store: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: store, includingPropertiesForKeys: nil)) ?? []).filter { folder in
            ["pack.json", "mirror.json", "pack-3bit.json", "pack-2bit.json"].contains { name in
                (try? Data(contentsOf: folder.appendingPathComponent(name)))
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }?["format"] as? String == "origami-store-v1"
            } || interruptedBuild(folder)
                || (folder.lastPathComponent.range(of: "-[0-9a-f]{12}$", options: .regularExpression) != nil
                    && FileManager.default.fileExists(atPath: folder.appendingPathComponent("hot/index.json").path))
        }
    }
    /// A `<name>-<fingerprint12>` folder holding only an interrupted build's payloads (headers are written last).
    static func interruptedBuild(_ folder: URL) -> Bool {
        guard folder.lastPathComponent.range(of: "-[0-9a-f]{12}$", options: .regularExpression) != nil,
            let names = try? FileManager.default.contentsOfDirectory(atPath: folder.path), !names.isEmpty
        else { return false }
        return names.allSatisfy {
            $0 == "hot" || $0.range(of: "^(experts(-[23]bit)?|ple|mirror)\\.bin(\\.partial)?$", options: .regularExpression) != nil
        }
    }

    /// Origami's `<fingerprint12>-<context>` folders in the prompt-cache root; anything else there is the user's
    /// (context_dir may be a shared folder).
    static func cacheFolders(_ settings: Settings) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: settings.promptCacheRoot, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.lastPathComponent.range(of: "^[0-9a-f]{12}-[0-9]+$", options: .regularExpression) != nil }.sorted {
                $0.path < $1.path
            }
    }

    /// Refuses to delete files a running server may be using.
    /// Why the model `spec` names is not there, and what to do: its drive is not connected, no model has that name, or
    /// nothing is at that path.
    static func missingModel(_ spec: String, settings: Settings) -> String {
        let registered = ModelRegistry.entry(spec, settings: settings)?["path"] as? String
        let path = registered ?? Settings.expand(spec)
        if let drive = driveNotConnected(path) { return "no model at \(path): the drive \(drive) is not connected; connect it" }
        if registered != nil { return "no model file at \(path), where \(spec) was added: `origami model list` shows the names" }
        if !spec.contains("/"), !spec.hasPrefix("~"), !spec.hasPrefix(".") {
            return "no model named \(spec): `origami model list` shows the names, `origami model add <file.gguf>` adds one"
        }
        return spec.lowercased().hasSuffix(".gguf")
            ? "no model file at \(spec): fix the path"
            : "no model at \(spec): fix the path, or run `origami setup` (it can download the model)"
    }

    /// The name of the drive `path` is on when that drive is not mounted (`/Volumes/<name>` is not there).
    static func driveNotConnected(_ path: String) -> String? {
        let parts = URL(fileURLWithPath: path).pathComponents
        guard path.hasPrefix("/Volumes/"), parts.count > 2, !FileManager.default.fileExists(atPath: "/Volumes/" + parts[2]) else {
            return nil
        }
        return parts[2]
    }

    static func requireNoServer(_ settings: Settings, _ command: String) throws {
        let state = serverState(settings)
        guard state.hasPrefix("not running") else {
            throw CLIError(
                "An Origami server is \(state) and uses these files.\n"
                    + "Quit it (Ctrl-C where `origami serve` runs, or stop the service that runs it; `origami stop` leaves it running),\n"
                    + "then run `origami \(command)` again.")
        }
    }

    // MARK: config

    /// When a saved change to `key` applies (`Settings.appliesNow`, `appliesAtRestart`, else at the model's next load),
    /// for which model (`model`: saved in its entry), and what overrides it: an option or variable of this command, or of
    /// the server that answers on the port.
    static func appliesLine(_ key: String, model: String?, settings: Settings) -> String {
        var line =
            Settings.appliesNow.contains(key)
            ? "Applies now"
            : Settings.appliesAtRestart.contains(key)
                ? "Applies when `origami serve` starts again"
                : "Applies when the model next loads (the dashboard's Reload, or `origami stop` then `origami start`)"
        if let model { line += ", to \(model) only (saved for it in models.json)" }
        let option = "--" + key.replacingOccurrences(of: "_", with: "-")
        let variable = "ORIGAMI_" + key.uppercased()
        let server =
            (DashboardState.status(port: UInt16(clamping: settings.port), key: settings.apiKey)["settings"] as? [String: Any])?[key]
            as? [String: Any]
        if ["flag", "env"].contains(settings.sources[key]) {
            line += "; \(settings.sources[key] == "flag" ? option : variable) given here overrides it"
        } else if let source = server?["source"] as? String, ["flag", "env"].contains(source) {
            line +=
                "; the running server was started with \(source == "flag" ? option : variable), which overrides it until it starts without"
        }
        return line + "."
    }

    static func config(_ arguments: [String], flags: [String: [String]], json: Bool = false, yes: Bool = false) throws {
        let settings: Settings
        do { settings = try Settings.load(flags: flags) } catch let error as CLIError
            where arguments.first == "unset" && arguments.count == 2
        {
            // A value the settings refuse must not keep `unset` from removing it: the file's key goes without a full load.
            let url = Settings.configFile(flags: flags)
            guard try Settings.readConfig(url)[arguments[1]] != nil else { throw error }
            try Settings.write([arguments[1]: nil], to: url)
            return print("\(arguments[1]) removed from \(url.path)")
        }
        let file = try Settings.readConfig(settings.configFile)
        if !json, let note = settings.unknownKeysNote { FileHandle.standardError.write(Data("origami: warning: \(note)\n".utf8)) }
        let keys = Settings.keys.map(\.0)
        let effective = settings.display
        switch arguments.first {
        case nil:
            if json { return emit([], ["settings": settings.report, "config_file": settings.configFile.path], true) }
            print("Settings file: \(settings.configFile.path)\(file.isEmpty ? " (none; defaults)" : "")")
            print("`origami config set <key> <value>` changes a setting, `origami config unset <key>` resets it.\n")
            let from = [
                "file": "set in the settings file", "flag": "set by an option", "env": "set by an ORIGAMI_ environment variable",
                "model": "saved for this model (models.json)",
            ]
            for (key, meaning) in Settings.keys {
                print("\(key) = \(effective(key))" + (settings.sources[key].flatMap { from[$0] }.map { "   (\($0))" } ?? ""))
                // The meaning, wrapped under its key.
                var line = "   "
                for word in meaning.split(separator: " ") {
                    if line.count + word.count >= 110 {
                        print(line)
                        line = "   "
                    }
                    line += " " + word
                }
                print(line)
            }
        case "get":
            guard arguments.count == 2, keys.contains(arguments[1]) else {
                throw CLIError.usage("Usage: origami config get <\(keys.joined(separator: "|"))>")
            }
            print(effective(arguments[1]))
        case "set":
            if arguments.count >= 2, let why = Settings.retired[arguments[1]] { throw CLIError("\(arguments[1]) \(why)") }
            guard arguments.count >= 3, keys.contains(arguments[1]) else {
                throw CLIError.usage("Usage: origami config set <\(keys.joined(separator: "|"))> <value>")
            }
            let key = arguments[1]
            let text = arguments[2...].joined(separator: " ")
            let value = try Settings.storedValue(key, text, current: settings)
            if key == "hot_copy_dir", let dir = value as? String, let gguf = FamilySetup.gguf(settings),
                Stores.volume(gguf).disk == Stores.volume(URL(fileURLWithPath: dir)).disk
            {
                FileHandle.standardError.write(
                    Data("origami: note: \(HotCopy.onModelDrive); it is kept, and the hot copy stays off while it is set\n".utf8))
            }
            if ["hot_copy_dir", "hot_copy_more", "context_dir"].contains(key) { Storage.remember(settings) }
            // A new data folder leaves the old one's models, counts, tuning and saved prompts behind, unseen.
            let old = settings.dataDir
            let leaves =
                key == "data_dir" && URL(fileURLWithPath: value as? String ?? old.path).standardizedFileURL != old.standardizedFileURL
            if leaves, FileManager.default.fileExists(atPath: old.appendingPathComponent("models.json").path), !yes {
                throw CLIError(
                    "\(old.path) holds models.json: its models, counts, tuning and saved prompts stay there and Origami would no longer "
                        + "see them. To put a model on another drive, use `origami model add <source> --to /Volumes/…`; to change the "
                        + "data folder anyway, run this again with --yes")
            }
            var changes: [String: Any?] = [key: value]
            // A level means what it says: knobs set alone before are reset with it.
            if key == "quality" { for knob in Settings.qualityKnobs { changes.updateValue(nil, forKey: knob) } }
            try modelSettings(&changes, target: settings)
            let forModel = changes.keys.contains(key) ? nil : settings.model
            changes.merge(settings.lanKeyFor(changes)) { $1 }
            try Settings.write(changes, to: settings.configFile)
            // A quality level shows as stored (`faster` as `fast`).
            let shown = key == "quality" ? value as? String ?? text : text
            print("\(key) = \(Settings.secretKeys.contains(key) && !Settings.isOff(text) ? "(set)" : shown)")
            print(appliesLine(key, model: forModel, settings: settings))
            if key == "hot_copy_more" {
                let kept = Set(try Settings.copyPlaces(text).map(\.folder))
                removedPlaces(settings.hotCopyMore.map(\.folder).filter { !kept.contains($0) }, settings: settings, yes: yes)
            }
            if ["listen", "lan_key"].contains(key) || key == "api_key" && settings.listenLAN { try printLAN(flags: flags) }
            if leaves {
                let left = ((try? FileManager.default.contentsOfDirectory(atPath: old.path)) ?? []).filter { !$0.hasPrefix(".") }.sorted()
                if !left.isEmpty {
                    print(
                        "Left in \(old.path): \(left.joined(separator: ", ")); `origami config set data_dir \(old.path)` returns to them.")
                }
            }
        case "unset":
            // A retired setting can still be removed (`expert_bits` from the file and the named model's entry).
            guard arguments.count == 2,
                keys.contains(arguments[1]) || Settings.retired[arguments[1]] != nil || settings.unknownKeys.contains(arguments[1])
            else {
                throw CLIError.usage("Usage: origami config unset <key>")
            }
            if arguments[1] == "expert_bits", let name = settings.model, ModelRegistry.entry(name, settings: settings) != nil {
                try ModelRegistry.update(settings) { entries in
                    for i in entries.indices where entries[i]["name"] as? String == name { entries[i]["expert_bits"] = nil }
                }
            }
            if ["hot_copy_dir", "hot_copy_more", "context_dir"].contains(arguments[1]) { Storage.remember(settings) }
            var changes: [String: Any?] = [arguments[1]: nil]
            try modelSettings(&changes, target: settings)
            try Settings.write(changes, to: settings.configFile)
            print("\(arguments[1]) reset to its default")
            if arguments[1] == "hot_copy_more" { removedPlaces(settings.hotCopyMore.map(\.folder), settings: settings, yes: yes) }
        default: throw CLIError.usage("Usage: origami config [get|set|unset] <key> [value]")
        }
    }

    /// After `hot_copy_more` dropped the places `removed`: their copies of the configured model are deleted with `--yes`
    /// (the server stops reading one at its next start, or at once if its files go), else kept and named.
    private static func removedPlaces(_ removed: [URL], settings: Settings, yes: Bool) {
        guard !removed.isEmpty else { return }
        if yes {
            for folder in HotCopy.removeCopies(removed, settings: settings) { print("deleted the hot copy in \(folder.path)") }
        } else {
            let held = removed.compactMap { HotCopy.copyFolder(settings, place: $0) }.filter {
                FileManager.default.fileExists(atPath: $0.path)
            }
            for folder in held { print("kept the hot copy in \(folder.path); run the same command with --yes to delete it") }
        }
    }

    // MARK: cache

    /// The saved prompts per build (`SavedPrompts`), each in use, usable by this build or unusable with the reason; `prune`
    /// removes the unusable ones no server holds, also while a server runs, and `--all` every one with the model stopped.
    static func cache(_ arguments: [String], flags: [String: [String]], all: Bool, yes: Bool = false) throws {
        let settings = try Settings.load(flags: flags)
        let builds = Storage.map(settings, found: ([], nil)).prompts
        switch arguments.first {
        case nil:
            if builds.isEmpty { print("No saved prompts in \(settings.promptCacheRoot.path)") }
            let formatter = DateFormatter()
            formatter.dateStyle = .medium
            formatter.timeStyle = .short
            for build in builds {
                print(
                    "\(build.label)  \(gigabytes(build.bytes))"
                        + (build.used == .distantPast ? "" : "  last used \(formatter.string(from: build.used))") + "  \(build.state.text)")
            }
        case "prune":
            // This build's own saved prompts go only with no model loaded (`origami stop`), which loads none until `origami start`.
            if all {
                let state = serverState(settings)
                guard state.hasPrefix("not running") || state.hasPrefix("stopped") else {
                    throw CLIError(
                        "An Origami server is \(state), and its model uses these files or may load and use them.\n"
                            + "Run `origami stop` (no model loads until `origami start`), or quit it, then `origami cache prune --all` again."
                    )
                }
            }
            let result = SavedPrompts.prune(
                builds, all: all, yes: { _ in yes }, command: "`origami cache prune\(all ? " --all" : "") --yes`")
            for line in result.lines { print(line) }
            print(result.removed == 0 ? "Nothing removed." : "Freed \(gigabytes(result.freed))")
        default: throw CLIError.usage("Usage: origami cache [prune [--all] [--yes]]")
        }
    }

    // MARK: verify

    static func verify(flags: [String: [String]], deep: Bool) throws {
        let settings = try Settings.load(flags: flags)
        var failures = 0
        /// A hot copy: every record against its CRC32 (`HotCopy.verify`), and with `--deep` against the
        /// model's own bytes (`source`).
        func hotCopy(_ folder: URL, identity: String, source: HotCopySource) {
            guard
                var result = OrigamiEngine.HotCopy.verify(folder: folder, identity: identity, recordBytes: source.hotCopyRecordBytes)
            else { return }
            var compared: Int?
            if deep, result.problems.isEmpty, let copy = OrigamiEngine.HotCopy.open(folder: folder, identity: identity) {
                compared = copy.keys.count
                for key in copy.keys {
                    guard let count = source.hotCopyRecordBytes(key), let offset = copy.offsets[key] else { continue }
                    do {
                        let held = try copy.file.read(offset: offset, length: count)
                        var model = Data(count: count)
                        try model.withUnsafeMutableBytes { try source.readHotCopyRecord(key, into: $0.baseAddress!) }
                        // The server may have swapped this slot meanwhile: a difference counts only if the index still maps it there.
                        if held != model, OrigamiEngine.HotCopy.open(folder: folder, identity: identity)?.offsets[key] == offset,
                            try copy.file.read(offset: offset, length: count) != model
                        {
                            result.problems.append("record \(key) differs from the model's")
                        }
                    } catch { result.problems.append("record \(key): \(error)") }
                }
            }
            let unchecked = result.unchecked > 0 ? " (\(result.unchecked) written before checksums, not checked)" : ""
            if result.problems.isEmpty {
                print(
                    "Hot     \(folder.path): "
                        + (compared.map { "\($0) records equal to the model's" } ?? "\(result.checked) records OK\(unchecked)"))
            } else {
                failures += result.problems.count
                print(
                    "Hot     \(folder.path): \(result.problems.count) problem(s), first: \(result.problems[0]). Those records are read from the model instead; the server rebuilds the copy when its experts change."
                )
            }
        }
        let url = try modelFile(settings)
        let gguf = try ExpertVariant.source(url, settings: settings)
        let geometry = try ModelGeometry(gguf: gguf)
        let key = FamilySupport.key(gguf)
        let source = FamilySetup.RecordSizes(
            FamilyExperts.recordBytes(gguf, geometry: geometry), experts: geometry.experts, gguf: gguf)
        // Every place (`hot_copy_dir`, then `hot_copy_more`), as serving opens them.
        for place in HotCopy.placeSettings(settings) {
            hotCopy(
                FamilySetup.hotFolder(place, key: key), identity: LocalModelIdentity.familyRepresentation(source: key), source: source)
        }
        if failures > 0 { throw CLIError("verification found \(failures) problem(s)") }
    }

    // MARK: uninstall

    /// The data folder's `store`, where 3.6 and earlier kept Qwen's packs and hot copy.
    private static func homeStore(_ settings: Settings) -> URL { settings.dataDir.appendingPathComponent("store", isDirectory: true) }

    /// The real paths `uninstall` must leave: each registered model and the default one (not a variant's folder of links),
    /// and every weight file in `targets` with its folder, registered or not.
    private static func modelPlaces(_ settings: Settings, entries: [[String: Any]], in targets: [URL]) -> Set<String> {
        let variants = ExpertVariant.folder(settings)
        let named = entries.compactMap { $0["path"] as? String } + [settings.model.map(Settings.expand)].compactMap { $0 }
        var places = Set(named.filter { $0.hasPrefix("/") && !ExpertVariant.owns($0, settings: settings) }.compactMap(Folders.real))
        // Folders holding more than one model: a weight file directly in one is kept alone.
        let shared = Set([settings.dataDir, homeStore(settings), settings.promptCacheRoot, variants].compactMap { Folders.real($0.path) })
        for target in targets {
            // The target too: it may be a weight file itself.
            let inside = FileManager.default.enumerator(at: target, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? []
            for file in [target] + inside
            where ["gguf", "safetensors"].contains(file.pathExtension.lowercased()) {
                // A link's file too (a Hugging Face cache keeps the bytes beside its folder of links).
                let folder = file.deletingLastPathComponent()
                let links =
                    ExpertVariant.owns(folder.path, settings: settings)
                    ? [] : [Folders.real(folder.path).map { $0 + "/" + file.lastPathComponent }]
                for path in (links + [Folders.real(file.path)]).compactMap({ $0 }) {
                    let parent = (path as NSString).deletingLastPathComponent
                    places.insert(shared.contains(parent) ? path : parent)
                }
            }
        }
        return places
    }

    static func uninstall(flags: [String: [String]], yes: Bool) throws {
        let settings = try Settings.load(flags: flags)
        let manager = FileManager.default
        try requireNoServer(settings, "uninstall")
        // The default data folder is Origami's own; elsewhere (data_dir or context_dir may be a shared folder) only what it made goes.
        let own = settings.dataDir.path == Settings.defaultDataDir.path
        let home = homeStore(settings)
        // Every folder that may hold Origami's copies: the copy places (and the stores of an earlier version), each model's own copy places, and the
        // folders named before (`former-folders.json`, deleted below).
        let entries = (try? ModelRegistry.entries(settings)) ?? []
        let named =
            entries.flatMap { entry in
                [entry["hot_copy_dir"] as? String].compactMap { $0 }
                    + ((entry["hot_copy_more"] as? String).flatMap { try? Settings.copyPlaces($0) } ?? []).map(\.folder.path)
            } + Storage.formerFolders(settings)
        var places = settings.storeFolders.filter { $0 != home }
        for path in named where !places.contains(where: { $0.path == path }) { places.append(URL(fileURLWithPath: path)) }
        var targets = places.flatMap(origamiFolders(in:))
        targets += own ? [home] : origamiFolders(in: home)
        targets += own && settings.contextDir == nil ? [settings.promptCacheRoot] : cacheFolders(settings)
        targets += [
            settings.calibrationFile, settings.driveSpeedsFile, settings.configFile, ModelRegistry.file(settings),
            settings.dataDir.appendingPathComponent("fast-mode.json"),
        ]
        targets += ((try? manager.contentsOfDirectory(at: settings.dataDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.lastPathComponent.hasPrefix("routing-") && $0.pathExtension == "json" }
        targets += ["former-folders.json", "moving.json", "replies.jsonl"].map { settings.dataDir.appendingPathComponent($0) }
        targets.append(ExpertVariant.folder(settings))  // links and manifests only (`model add --base`)
        // Origami's own data folder: everything in it but the downloaded models; and the logs, which no setting moves, so
        // with another data folder they may be another server's.
        if own {
            targets.append(Settings.logDir)
            targets += ((try? manager.contentsOfDirectory(at: settings.dataDir, includingPropertiesForKeys: nil)) ?? []).filter {
                $0.standardizedFileURL.path != settings.modelsDir.standardizedFileURL.path
            }
        }
        // `family-<key>/hot` and `family-<key>/pack-<type>` in a copy place, each model's counts and
        // default hot copy in the data folder's `family/<key>`.
        func keyed(_ folder: URL, _ pattern: String) -> [URL] {
            ((try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []).filter {
                $0.lastPathComponent.range(of: pattern, options: .regularExpression) != nil
            }
        }
        let familyFolders = (places + (own ? [] : [home])).flatMap { keyed($0, "^family-[0-9a-f]{16}$") }
        targets += familyFolders.flatMap { base in
            keyed(base, "^(hot|pack-.+)$").filter {
                $0.lastPathComponent == "hot" || manager.fileExists(atPath: $0.appendingPathComponent("pack.json").path)
            }
        }
        targets += keyed(settings.dataDir.appendingPathComponent("family"), "^[0-9a-f]{16}$")
        // Model files are never deleted, wherever they are: a target that holds some goes without them.
        let models = modelPlaces(settings, entries: entries, in: targets)
        var kept: [String] = []
        func sparing(_ target: URL) -> [URL] {
            guard (try? manager.destinationOfSymbolicLink(atPath: target.path)) == nil, let path = Folders.real(target.path),
                models.contains(where: { $0 == path || $0.hasPrefix(path + "/") })
            else { return [target] }
            guard !models.contains(path) else {
                if !kept.contains(target.path) { kept.append(target.path) }
                return []
            }
            return ((try? manager.contentsOfDirectory(at: target, includingPropertiesForKeys: nil)) ?? []).flatMap(sparing)
        }
        targets = targets.flatMap(sparing)
        // A hot_copy_dir that is also an old store lists its folders twice: a second delete would fail.
        var seen = Set<String>()
        targets = targets.filter { manager.fileExists(atPath: $0.path) && seen.insert($0.standardizedFileURL.path).inserted }
        // One inside another goes with it.
        targets = targets.filter { target in !seen.contains { target.standardizedFileURL.path.hasPrefix($0 + "/") } }
        if !kept.isEmpty {
            print("These hold model files and are kept (delete them by hand if you no longer want them):")
            for path in kept { print("  \(path)") }
        }
        guard !targets.isEmpty else {
            print("Nothing to remove.")
            return
        }
        print("This deletes Origami's expert copies, prompt cache, measurements and settings:")
        for target in targets { print("  \(target.path)") }
        print(
            "Model weights are kept\(FileManager.default.fileExists(atPath: settings.modelsDir.path) ? " (downloads stay in \(settings.modelsDir.path))" : "")."
        )
        guard Terminal.confirm("Delete these?", yes: yes) else { throw CLIError("Nothing was deleted (not confirmed).") }
        var failed: [String] = []
        for target in targets {
            do { try manager.removeItem(at: target) } catch { failed.append("\(target.path) (\(error.localizedDescription))") }
        }
        // Their parent folders too, once empty (rmdir leaves a folder that still holds anything).
        for folder in familyFolders + [settings.dataDir.appendingPathComponent("family")] { rmdir(folder.path) }
        rmdir(home.path)
        if settings.contextDir == nil { rmdir(settings.promptCacheRoot.path) }
        guard failed.isEmpty else {
            throw CLIError(
                "Could not delete:\n  " + failed.joined(separator: "\n  ") + "\nCheck their permissions and delete them by hand.")
        }
        // What this leaves: the binary and the Hub bundle beside it, a LaunchAgent if one was made, the downloaded models.
        let binary = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent()
        let agent = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/LaunchAgents/com.origami.serve.plist")
        print(
            "Done. Left in place: the origami binary"
                + (binary.map { " and \($0.appendingPathComponent("swift-transformers_Hub.bundle").path)" } ?? " and its Hub bundle")
                + (manager.fileExists(atPath: agent.path) ? ", the LaunchAgent \(agent.path) (unload it first)" : "")
                + (manager.fileExists(atPath: settings.modelsDir.path) ? ", the downloaded models in \(settings.modelsDir.path)" : "")
                + (!own && manager.fileExists(atPath: Settings.logDir.path)
                    ? ", the logs in \(Settings.logDir.path) (another Origami may write there)" : "")
                + ". Delete them by hand to finish.")
    }
}
