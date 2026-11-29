import Foundation
import Metal
import ObjectiveC

/// `ORIGAMI_KERNEL_PROFILE=1` (debug, temporary): GPU time per kernel, per compute encoder, from counter samples at the
/// encoder's start and end (stage boundaries, which every Apple GPU takes; dispatch boundaries are not), and GPU time
/// per command-buffer label. Started before the engine makes its pipelines, it swaps Metal's compute-encoder, pipeline
/// and dispatch methods for ones that attach the samples and note each encoder's kernels (by function name); nothing
/// else changes, so commands, their order and every bit they compute are the same, and with the switch unset nothing is
/// swapped at all. An encoder holding several kernels is reported under their names joined by "+" (four at most, then
/// "more"), unless its encoding
/// code calls `split` between them. Bytes are what the encoding code notes (`note`): the weights and recurrent state a
/// kernel reads and writes, not its small activations. Totals since the start (`snapshot`) go into a request's phase
/// counters, so prompt and reply are split; a few spans whose command completes after a phase's end count in the next.
/// Each timed encoder costs some GPU microseconds, so small kernels read slower than they run unprofiled.
package final class KernelProfile: @unchecked Sendable {
    nonisolated(unsafe) package private(set) static var shared: KernelProfile?

    /// Starts the profile when `ORIGAMI_KERNEL_PROFILE` is 1 (once); says on standard error when this GPU cannot.
    package static func startFromEnvironment() {
        guard shared == nil, ProcessInfo.processInfo.environment["ORIGAMI_KERNEL_PROFILE"] == "1" else { return }
        do { try start() } catch { FileHandle.standardError.write(Data("origami: no kernel profile: \(error)\n".utf8)) }
    }
    /// Starts (or restarts, with empty totals) the profile. Pipelines made before the first start are "unnamed".
    @discardableResult package static func start() throws -> KernelProfile {
        guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("No Metal device") }
        let profile = try KernelProfile(device: device)
        try Swaps.install(device)
        shared = profile
        return profile
    }
    /// Stops counting; the swapped methods pass straight through from here on.
    package static func stop() { shared = nil }

    /// Ends `encoder` and opens a new one on `command` so the next kernel is timed alone; unprofiled, `encoder` itself.
    package static func split(_ encoder: MTLComputeCommandEncoder, _ command: MTLCommandBuffer) -> MTLComputeCommandEncoder {
        guard shared != nil else { return encoder }
        encoder.endEncoding()
        return command.makeComputeCommandEncoder() ?? encoder
    }
    /// Adds `bytes` to the encoder's kernel, and `detail` (a shape) to its name.
    package static func note(_ encoder: MTLComputeCommandEncoder, bytes: Int, detail: String? = nil) {
        guard shared != nil, let span = Span.of(encoder) else { return }
        span.bytes += bytes
        if let detail { span.detail = detail }
    }
    /// Adds `bytes` times the UInt32 at `count` (a GPU-written count, read when the command completes).
    package static func note(_ encoder: MTLComputeCommandEncoder, bytes: Int, times count: (MTLBuffer, Int), detail: String? = nil) {
        guard shared != nil, let span = Span.of(encoder) else { return }
        span.counted.append((count.0, count.1, bytes))
        if let detail { span.detail = detail }
    }

    private struct Totals {
        var seconds = 0.0, encoders = 0, dispatches = 0, bytes = 0
    }
    private let device: MTLDevice
    private let counters: MTLCounterSet
    private let lock = NSLock()
    private var samples: MTLCounterSampleBuffer?
    private var used = 0
    private var kernels: [String: Totals] = [:]
    private var labels: [String: (seconds: Double, commands: Int)] = [:]
    private var unresolved = 0
    /// GPU ticks to nanoseconds (both are nanoseconds on Apple GPUs; the ratio corrects a clock that is not).
    private let nanosecondsPerTick: Double
    private static let capacity = 4_096  // Metal's most samples (32 KB) a buffer

    private init(device: MTLDevice) throws {
        guard device.supportsCounterSampling(.atStageBoundary),
            let set = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
        else { throw EngineError("This GPU takes no timestamps at encoder boundaries") }
        self.device = device
        counters = set
        let (cpu0, gpu0) = device.sampleTimestamps()
        usleep(20_000)
        let (cpu1, gpu1) = device.sampleTimestamps()
        nanosecondsPerTick = gpu1 > gpu0 ? Double(cpu1 - cpu0) / Double(gpu1 - gpu0) : 1
    }

    /// Totals since the start: `kernel_seconds.<kernel>`, `kernel_encoders.<kernel>`, `kernel_dispatches.<kernel>`,
    /// `kernel_bytes.<kernel>` and `command_seconds.<label>` (labels without their numbers), with
    /// `kernel_profile_unresolved` spans whose samples Metal did not deliver. A phase's share goes into the request
    /// record through `phase`.
    package func snapshot() -> [String: Double] {
        lock.lock()
        defer { lock.unlock() }
        var values: [String: Double] = ["kernel_profile_unresolved": Double(unresolved)]
        for (name, t) in kernels {
            values["kernel_seconds." + name] = t.seconds
            values["kernel_encoders." + name] = Double(t.encoders)
            values["kernel_dispatches." + name] = Double(t.dispatches)
            values["kernel_bytes." + name] = Double(t.bytes)
        }
        for (label, t) in labels {
            values["command_seconds." + label] = t.seconds
            values["command_count." + label] = Double(t.commands)
        }
        return values
    }

    /// Most kernels a phase reports by name; the rest are summed under `other`. A request record holds at most 128 KB
    /// (`HTTPRequestMetrics`) and is dropped whole beyond it: a long prompt runs hundreds of kernel shapes.
    package static let reportedKernels = 40

    /// The phase's share of two snapshots (`snapshot`), keyed as `phase.<key>`: the `reportedKernels` kernels with the
    /// most GPU time (seconds, encoders and bytes; dispatches are left out), the rest as `kernel_*.other`, every command
    /// label, and the unresolved spans. Kernels that did not run in the phase are left out.
    package static func phase(_ now: [String: Double], since before: [String: Double], phase: String) -> [String: Double] {
        func delta(_ key: String) -> Double { max(0, (now[key] ?? 0) - (before[key] ?? 0)) }
        var result: [String: Double] = [:]
        let kernels = now.keys.filter { $0.hasPrefix("kernel_encoders.") }.map { String($0.dropFirst(16)) }
            .filter { delta("kernel_encoders." + $0) > 0 }
            .sorted { (delta("kernel_seconds." + $0), $1) > (delta("kernel_seconds." + $1), $0) }
        for (rank, name) in kernels.enumerated() {
            let shown = rank < reportedKernels ? name : "other"
            for part in ["seconds", "encoders", "bytes"] {
                result["\(phase).kernel_\(part).\(shown)", default: 0] += delta("kernel_\(part).\(name)")
            }
        }
        for key in now.keys where key.hasPrefix("command_") && delta(key) > 0 { result[phase + "." + key] = delta(key) }
        result[phase + ".kernel_profile_unresolved"] = delta("kernel_profile_unresolved")
        return result
    }

    /// The phase's share as serve-log lines: GPU time in timed encoders per `unit` over `tokens`, then the
    /// `reportedKernels` costliest kernels (ms per unit, encoders, GB/s of noted bytes) eight a line, then the command
    /// labels. A live run keeps them even when its request record is lost.
    package static func report(_ now: [String: Double], since before: [String: Double], phase: String, tokens: Int, unit: String)
        -> [String]
    {
        let values = Self.phase(now, since: before, phase: "p")
        let per = Double(max(1, tokens))
        func value(_ key: String) -> Double { values["p." + key] ?? 0 }
        // Costliest first, the rest summed last.
        let kernels = values.keys.filter { $0.hasPrefix("p.kernel_seconds.") }.map { String($0.dropFirst(17)) }
            .sorted {
                ($0 != "other" ? 1 : 0, value("kernel_seconds." + $0), $1) > ($1 != "other" ? 1 : 0, value("kernel_seconds." + $1), $0)
            }
        let total = kernels.reduce(0.0) { $0 + value("kernel_seconds." + $1) }
        let encoders = kernels.reduce(0.0) { $0 + value("kernel_encoders." + $1) }
        var lines = [
            String(
                format:
                    "kernel profile, %@ (%d %@s): %.2f ms of GPU a %@ in %.0f timed encoders a %@ (each adds about 10 µs), %.0f unresolved",
                phase, tokens, unit, total / per * 1e3, unit, encoders / per, unit, value("kernel_profile_unresolved"))
        ]
        let entries = kernels.map { name in
            let seconds = value("kernel_seconds." + name)
            return String(
                format: "%@ %.3f ms, %.1f enc, %.0f GB/s", name, seconds / per * 1e3, value("kernel_encoders." + name) / per,
                seconds > 0 ? value("kernel_bytes." + name) / seconds / 1e9 : 0)
        }
        for start in stride(from: 0, to: entries.count, by: 8) {
            lines.append("kernel profile, \(phase): " + entries[start..<min(start + 8, entries.count)].joined(separator: "; "))
        }
        let labels = values.keys.filter { $0.hasPrefix("p.command_seconds.") }.map { String($0.dropFirst(18)) }.sorted {
            (value("command_seconds." + $0), $1) > (value("command_seconds." + $1), $0)
        }
        if !labels.isEmpty {
            lines.append(
                "kernel profile, \(phase) commands: "
                    + labels.map {
                        String(
                            format: "%@ %.3f ms x%.0f", $0, value("command_seconds." + $0) / per * 1e3, value("command_count." + $0) / per)
                    }.joined(separator: "; "))
        }
        return lines
    }

    /// A compute pass sampled into a fresh pair of counter slots, and the span that will read them.
    fileprivate func pass(dispatchType: MTLDispatchType) -> (MTLComputePassDescriptor, Span)? {
        lock.lock()
        defer { lock.unlock() }
        if samples == nil || used + 2 > Self.capacity {
            let descriptor = MTLCounterSampleBufferDescriptor()
            descriptor.counterSet = counters
            descriptor.storageMode = .shared
            descriptor.sampleCount = Self.capacity
            guard let buffer = try? device.makeCounterSampleBuffer(descriptor: descriptor) else { return nil }
            samples = buffer
            used = 0
        }
        let pass = MTLComputePassDescriptor()
        pass.dispatchType = dispatchType
        pass.sampleBufferAttachments[0].sampleBuffer = samples
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = used
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = used + 1
        let span = Span(samples: samples!, index: used)
        used += 2
        return (pass, span)
    }

    /// The command's spans, once it completed.
    fileprivate func resolve(_ spans: [Span], command: MTLCommandBuffer) {
        var times: [(String, Double?, Span)] = []
        for span in spans {
            let name = (span.names.isEmpty ? "empty" : span.names.joined(separator: "+")) + (span.detail.map { " [\($0)]" } ?? "")
            var seconds: Double?
            if let data = try? span.samples.resolveCounterRange(span.index..<span.index + 2) {
                let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
                if t.count == 2, t[0] != MTLCounterErrorValue, t[1] != MTLCounterErrorValue, t[1] >= t[0] {
                    seconds = Double(t[1] - t[0]) * nanosecondsPerTick / 1e9
                }
            }
            for (buffer, offset, bytes) in span.counted where offset + 4 <= buffer.length {
                span.bytes += bytes * Int(buffer.contents().load(fromByteOffset: offset, as: UInt32.self))
            }
            times.append((name, seconds, span))
        }
        let label = (command.label ?? "unlabelled").split(separator: " ").filter { Int($0) == nil }.joined(separator: " ")
        lock.lock()
        defer { lock.unlock() }
        for (name, seconds, span) in times {
            var t = kernels[name, default: Totals()]
            t.seconds += seconds ?? 0
            t.encoders += 1
            t.dispatches += span.dispatches
            t.bytes += span.bytes
            kernels[name] = t
            if seconds == nil { unresolved += 1 }
        }
        if command.gpuStartTime > 0, command.gpuEndTime >= command.gpuStartTime {
            labels[label, default: (0, 0)].seconds += command.gpuEndTime - command.gpuStartTime
            labels[label, default: (0, 0)].commands += 1
        }
    }
}

/// One timed encoder: its counter slots, the kernels it dispatched (in order, repeats folded) and their noted bytes.
private final class Span {
    let samples: MTLCounterSampleBuffer
    let index: Int
    var names: [String] = []
    var current = "unnamed"
    var detail: String?
    var dispatches = 0
    var bytes = 0
    var counted: [(MTLBuffer, Int, Int)] = []
    init(samples: MTLCounterSampleBuffer, index: Int) {
        self.samples = samples
        self.index = index
    }
    static func of(_ encoder: AnyObject) -> Span? { objc_getAssociatedObject(encoder, &Keys.span) as? Span }
    /// Its kernels by name, each once in first-dispatch order and at most four: a prompt read's wave encoder runs hundreds
    /// of tiles, and a name per sequence made every one a new kilobyte-long kernel.
    func dispatched() {
        dispatches += 1
        guard !names.contains(current) else { return }
        if names.count < 4 { names.append(current) } else if names.last != "more" { names.append("more") }
    }
}
/// A command buffer's spans, resolved by its completed handler. Unchecked: spans are added only while the buffer is
/// encoded, and its completed handler reads them only after it was committed.
private final class CommandSpans: @unchecked Sendable {
    var spans: [Span] = []
}
private enum Keys {
    nonisolated(unsafe) static var span: UInt8 = 0
    nonisolated(unsafe) static var command: UInt8 = 0
    nonisolated(unsafe) static var name: UInt8 = 0
}

/// The swapped Objective-C methods, installed once per process for the device's own classes. Object results keep
/// Metal's ownership (`Unmanaged`): +1 from `new…`, autoreleased from the encoder factories.
private enum Swaps {
    nonisolated(unsafe) static var installed = false

    static func install(_ device: MTLDevice) throws {
        guard !installed else { return }
        guard let queue = device.makeCommandQueue(), let command = queue.makeCommandBuffer(),
            let plain = command.makeComputeCommandEncoder()
        else { throw EngineError("No Metal command buffer to profile") }
        let encoderClasses: [AnyClass] = {
            var classes: [AnyClass] = [object_getClass(plain)!]
            plain.endEncoding()
            let makers: [() -> MTLComputeCommandEncoder?] = [
                { command.makeComputeCommandEncoder(dispatchType: .concurrent) },
                { command.makeComputeCommandEncoder(descriptor: .init()) },
            ]
            for make in makers {
                guard let e = make() else { continue }
                let c: AnyClass = object_getClass(e)!
                if !classes.contains(where: { $0 == c }) { classes.append(c) }
                e.endEncoding()
            }
            return classes
        }()
        installed = true
        swapPipelines(object_getClass(device)!)
        swapEncoderFactories(object_getClass(command)!)
        for c in encoderClasses { swapEncoder(c) }
    }

    /// Names every pipeline made from here on after its function.
    static func swapPipelines(_ cls: AnyClass) {
        typealias Function = @convention(c) (AnyObject, Selector, AnyObject, OpaquePointer?) -> Unmanaged<AnyObject>?
        let byFunction = NSSelectorFromString("newComputePipelineStateWithFunction:error:")
        if let method = class_getInstanceMethod(cls, byFunction) {
            let original = unsafeBitCast(method_getImplementation(method), to: Function.self)
            let block: @convention(block) (AnyObject, AnyObject, OpaquePointer?) -> Unmanaged<AnyObject>? = { device, function, error in
                let result = original(device, byFunction, function, error)
                if let result, let name = (function as? MTLFunction)?.name { label(result.takeUnretainedValue(), name) }
                return result
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
        typealias Descriptor =
            @convention(c) (AnyObject, Selector, AnyObject, UInt, OpaquePointer?, OpaquePointer?) -> Unmanaged<
                AnyObject
            >?
        let byDescriptor = NSSelectorFromString("newComputePipelineStateWithDescriptor:options:reflection:error:")
        if let method = class_getInstanceMethod(cls, byDescriptor) {
            let original = unsafeBitCast(method_getImplementation(method), to: Descriptor.self)
            let block: @convention(block) (AnyObject, AnyObject, UInt, OpaquePointer?, OpaquePointer?) -> Unmanaged<AnyObject>? = {
                device, descriptor, options, reflection, error in
                let result = original(device, byDescriptor, descriptor, options, reflection, error)
                if let result, let name = (descriptor as? MTLComputePipelineDescriptor)?.computeFunction?.name {
                    label(result.takeUnretainedValue(), name)
                }
                return result
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
    }
    static func label(_ pipeline: AnyObject, _ name: String) {
        objc_setAssociatedObject(pipeline, &Keys.name, name, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }

    /// A profiled command buffer's compute encoders take a sampled pass; its completed handler resolves them.
    static func swapEncoderFactories(_ cls: AnyClass) {
        typealias Make = @convention(c) (AnyObject, Selector, AnyObject) -> Unmanaged<AnyObject>?
        let withDescriptor = NSSelectorFromString("computeCommandEncoderWithDescriptor:")
        guard let made = class_getInstanceMethod(cls, withDescriptor) else { return }
        let make = unsafeBitCast(method_getImplementation(made), to: Make.self)
        func timed(_ object: AnyObject, _ type: MTLDispatchType) -> Unmanaged<AnyObject>? {
            guard let profile = KernelProfile.shared, let command = object as? MTLCommandBuffer, command.status == .notEnqueued,
                let (pass, span) = profile.pass(dispatchType: type), let encoder = make(object, withDescriptor, pass)
            else { return nil }
            objc_setAssociatedObject(encoder.takeUnretainedValue(), &Keys.span, span, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
            if let spans = objc_getAssociatedObject(command, &Keys.command) as? CommandSpans {
                spans.spans.append(span)
            } else {
                let spans = CommandSpans()
                spans.spans.append(span)
                objc_setAssociatedObject(command, &Keys.command, spans, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
                command.addCompletedHandler { [weak profile] done in profile?.resolve(spans.spans, command: done) }
            }
            return encoder
        }
        typealias Plain = @convention(c) (AnyObject, Selector) -> Unmanaged<AnyObject>?
        let plain = NSSelectorFromString("computeCommandEncoder")
        if let method = class_getInstanceMethod(cls, plain) {
            let original = unsafeBitCast(method_getImplementation(method), to: Plain.self)
            let block: @convention(block) (AnyObject) -> Unmanaged<AnyObject>? = { object in
                timed(object, .serial) ?? original(object, plain)
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
        typealias Typed = @convention(c) (AnyObject, Selector, UInt) -> Unmanaged<AnyObject>?
        let typed = NSSelectorFromString("computeCommandEncoderWithDispatchType:")
        if let method = class_getInstanceMethod(cls, typed) {
            let original = unsafeBitCast(method_getImplementation(method), to: Typed.self)
            let block: @convention(block) (AnyObject, UInt) -> Unmanaged<AnyObject>? = { object, type in
                timed(object, MTLDispatchType(rawValue: type) ?? .serial) ?? original(object, typed, type)
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
    }

    /// A timed encoder's pipeline sets and dispatches name and count its kernels.
    static func swapEncoder(_ cls: AnyClass) {
        typealias Set = @convention(c) (AnyObject, Selector, AnyObject) -> Void
        let set = NSSelectorFromString("setComputePipelineState:")
        if let method = class_getInstanceMethod(cls, set) {
            let original = unsafeBitCast(method_getImplementation(method), to: Set.self)
            let block: @convention(block) (AnyObject, AnyObject) -> Void = { encoder, pipeline in
                if KernelProfile.shared != nil, let span = Span.of(encoder) {
                    span.current =
                        (pipeline as? MTLComputePipelineState)?.label ?? objc_getAssociatedObject(pipeline, &Keys.name) as? String
                        ?? "unnamed"
                }
                original(encoder, set, pipeline)
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
        typealias Sizes = @convention(c) (AnyObject, Selector, MTLSize, MTLSize) -> Void
        for name in ["dispatchThreadgroups:threadsPerThreadgroup:", "dispatchThreads:threadsPerThreadgroup:"] {
            let selector = NSSelectorFromString(name)
            guard let method = class_getInstanceMethod(cls, selector) else { continue }
            let original = unsafeBitCast(method_getImplementation(method), to: Sizes.self)
            let block: @convention(block) (AnyObject, MTLSize, MTLSize) -> Void = { encoder, a, b in
                if KernelProfile.shared != nil { Span.of(encoder)?.dispatched() }
                original(encoder, selector, a, b)
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
        typealias Indirect = @convention(c) (AnyObject, Selector, AnyObject, Int, MTLSize) -> Void
        let indirect = NSSelectorFromString("dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:")
        if let method = class_getInstanceMethod(cls, indirect) {
            let original = unsafeBitCast(method_getImplementation(method), to: Indirect.self)
            let block: @convention(block) (AnyObject, AnyObject, Int, MTLSize) -> Void = { encoder, buffer, offset, size in
                if KernelProfile.shared != nil { Span.of(encoder)?.dispatched() }
                original(encoder, indirect, buffer, offset, size)
            }
            method_setImplementation(method, imp_implementationWithBlock(block))
        }
    }
}
