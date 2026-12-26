import Accelerate
import Foundation
import Metal
import OrigamiEngine

private func ggufRequire(_ value: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String) throws {
    guard try value() else { throw EngineError(message()) }
}

/// `ORIGAMI_KERNEL_PROFILE` in a request record: a long prompt runs hundreds of kernel shapes, and a record past
/// `HTTPRequestMetrics`' 128 KB is dropped whole (the profile once lost a live request's record that way). Each phase
/// reports its 40 costliest kernels and the rest as `other` (`KernelProfile.phase`), so a record with a real profiled
/// kernel, 600 more kernels in each of two phases and the 178 ordinary counters reaches `RequestRecorder`'s file with its
/// `kernel_seconds` keys; the unbounded keys it used to carry would not.
func kernelProfileRequestRecord() throws {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        throw FixtureUnavailable(description: "no Metal device")
    }
    let profile = try KernelProfile.start()
    defer { KernelProfile.stop() }
    let library = try device.makeLibrary(
        source: "kernel void profile_record_touch(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] += 1u; }",
        options: nil)
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "profile_record_touch")!)
    guard let target = device.makeBuffer(length: 4096, options: .storageModeShared), let command = queue.makeCommandBuffer(),
        let e = command.makeComputeCommandEncoder()
    else { throw EngineError("No check command") }
    command.label = "profile-record 1"
    e.setComputePipelineState(pipeline)
    e.setBuffer(target, offset: 0, index: 0)
    e.dispatchThreads(MTLSize(width: 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    var real: [String: Double] = [:]
    for _ in 0..<100 where real["kernel_encoders.profile_record_touch"] == nil {
        usleep(10_000)
        real = profile.snapshot()
    }
    try ggufRequire(real["kernel_encoders.profile_record_touch"] == 1, "the profiled kernel is missing from \(real.keys.sorted())")
    var now = real
    for i in 0..<600 {
        let name = "kernel_mul_mm_batch_iq3_xxs_f32 [\(2560 + i)x640 tile]"
        // Shorter than any real kernel, so the real one ranks first.
        (now["kernel_seconds." + name], now["kernel_encoders." + name]) = (1e-9 * Double(i + 1), 2)
        (now["kernel_dispatches." + name], now["kernel_bytes." + name]) = (2, 1e9)
    }
    var counters: [String: Double] = [:]
    for i in 0..<178 { counters["generation.counter_\(i)_with_a_name_this_long"] = Double(i) * 1.5 }
    let bounded = counters.merging(KernelProfile.phase(now, since: [:], phase: "prefill_and_prepare")) { $1 }
        .merging(KernelProfile.phase(now, since: [:], phase: "generation")) { $1 }
    var unbounded = counters
    for phase in ["prefill_and_prepare", "generation"] { for (k, v) in now { unbounded[phase + "." + k] = v } }
    try ggufRequire(
        try JSONSerialization.data(withJSONObject: ["phase_counters": unbounded]).count > 128 * 1_024,
        "the unbounded profile keys fit a record: the fixture no longer shows the loss")
    let root = CheckFixtures.scratch.appendingPathComponent("profile-record-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let recorder = try RequestRecorder(folder: root)
    let metrics = HTTPRequestMetrics(scope: "check") { recorder.record($0, units: [:]) }
    let lifecycle = metrics.begin()
    lifecycle.fields(["phase_counters": bounded])
    metrics.finish(lifecycle, outcome: "completed")
    var rows: [[String: Any]] = []
    for _ in 0..<200 where rows.isEmpty {
        usleep(10_000)
        let files = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        for url in files where url.lastPathComponent.hasPrefix("requests-") {
            rows = String(decoding: (try? Data(contentsOf: url)) ?? Data(), as: UTF8.self).split(separator: "\n").compactMap {
                (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any]
            }
        }
    }
    let written = rows.first?["phase_counters"] as? [String: Double] ?? [:]
    try ggufRequire(!written.isEmpty, "the profiled request left no record")
    try ggufRequire(written["generation.kernel_encoders.profile_record_touch"] == 1, "the real kernel's counters are missing")
    try ggufRequire((written["generation.kernel_seconds.profile_record_touch"] ?? 0) > 0, "the real kernel has no GPU time")
    try ggufRequire(written["generation.command_count.profile-record"] == 1, "the command label is missing")
    let kernels = Set(written.keys.filter { $0.hasPrefix("generation.kernel_seconds.") })
    try ggufRequire(kernels.count == KernelProfile.reportedKernels + 1, "\(kernels.count) kernels reported, not 40 and other")
    try ggufRequire(written["generation.kernel_encoders.other"] == Double(2 * (601 - KernelProfile.reportedKernels)), "other's encoders")
    // The serve-log table of a phase (`KernelProfile.report`): a header, 41 kernels eight a line, the labels.
    let lines = KernelProfile.report(now, since: [:], phase: "reply", tokens: 10, unit: "token")
    try ggufRequire(
        lines.count == 1 + 6 + 1 && lines[0].hasPrefix("kernel profile, reply (10 tokens): ") && lines[1].contains("profile_record_touch")
            && lines[6].contains("other ") && lines[7].contains("profile-record"), "report lines \(lines)")
}
