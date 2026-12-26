import CExactIO
import Darwin
import Foundation
import Metal

/// The Mac Origami runs on, as far as planning needs it.
public struct OrigamiHost: Sendable {
    public let physicalMemory: UInt64
    /// Effective planning ceiling: a positive explicit macOS wired limit (within OS headroom), otherwise Metal's recommendation.
    public let workingSet: UInt64
    public let gpuName: String
    public let bfloatMatrices: Bool
    public let notes: [String]

    public static func current() throws -> OrigamiHost {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw EngineError("No Metal GPU found; Origami needs an Apple-silicon Mac", code: "device_unsupported")
        }
        var notes = try ModelContract.validate(device: device)
        var bfloat = ModelContract.supportsBFloatMatrices(device)
        // Runs the M1 kernels on a newer Mac, to compare or to rule the bfloat16 kernels out.
        if bfloat, ProcessInfo.processInfo.environment["ORIGAMI_NO_BFLOAT_MATRICES"] != nil {
            bfloat = false
            notes.append("bfloat16 matrix kernels disabled by ORIGAMI_NO_BFLOAT_MATRICES")
        }
        let physical = ProcessInfo.processInfo.physicalMemory
        // Metal may cache its recommendation in a long-lived front process. An explicit sysctl ceiling is read
        // fresh so an authorized increase becomes usable after model reload; zero keeps the advertised default.
        var raw: Int64 = 0
        var size = MemoryLayout<Int64>.size
        let status = sysctlbyname("iogpu.wired_limit_mb", &raw, &size, nil, 0)
        let signed = size == MemoryLayout<Int32>.size ? Int64(Int32(truncatingIfNeeded: raw)) : raw
        let explicit =
            status == 0 && [MemoryLayout<Int32>.size, MemoryLayout<Int64>.size].contains(size)
                && signed > 0 && signed <= Int64(Int32.max) ? UInt64(signed) : nil
        let working =
            explicit.map { min($0 * WiredMemoryPolicy.mebibyte, WiredMemoryPolicy.maximumBudgetBytes(physicalMemoryBytes: physical)) }
            ?? device.recommendedMaxWorkingSetSize
        return OrigamiHost(
            physicalMemory: physical, workingSet: working,
            gpuName: device.name, bfloatMatrices: bfloat, notes: notes)
    }
    public init(physicalMemory: UInt64, workingSet: UInt64, gpuName: String, bfloatMatrices: Bool, notes: [String] = []) {
        self.physicalMemory = physicalMemory
        self.workingSet = workingSet
        self.gpuName = gpuName
        self.bfloatMatrices = bfloatMatrices
        self.notes = notes
    }
}

/// Memory, in bytes. `cap` is the most the engine will use; `start` is what it uses now
/// (automatic mode fits a busy Mac; explicit mode starts lower only under real pressure).
/// `floor` is the available-memory reserve used by automatic mode.
public struct OrigamiMemory: Sendable, Codable {
    public let cap, start, floor, minimum: UInt64
    public init(cap: UInt64, start: UInt64, floor: UInt64, minimum: UInt64) {
        self.cap = cap
        self.start = start
        self.floor = floor
        self.minimum = minimum
    }
}

/// How much memory Origami may use on this Mac, for every model.
public enum OrigamiPlan {
    /// The longest context a setting may ask for; each model has its own limit below it.
    public static let maximumContext = ModelContract.maximumContext

    /// The automatic budget: 30% of RAM left to macOS and other apps (at least 4 GB, at most 24 GB), within the working set.
    public static func automaticMemory(host: OrigamiHost) -> UInt64 {
        let gb: UInt64 = 1_000_000_000
        let reserve = max(4 * gb, min(host.physicalMemory * 3 / 10, 24 * gb))
        return min(host.physicalMemory > reserve ? host.physicalMemory - reserve : 0, host.workingSet)
    }
    /// The most memory_limit may give Origami: Metal's working set, leaving the floor to macOS and other apps.
    public static func memoryCeiling(host: OrigamiHost) -> UInt64 {
        min(host.workingSet, WiredMemoryPolicy.maximumBudgetBytes(physicalMemoryBytes: host.physicalMemory))
    }
    public static func gigabytes(_ bytes: UInt64) -> String { String(format: "%.1f GB", Double(bytes) / 1e9) }
}

/// This Mac's free memory, this process's physical footprint, and what macOS has swapped out so far.
public func availableMemoryBytes() -> UInt64 { origami_available_memory() }
public func processFootprintBytes() -> UInt64 { origami_physical_footprint() }
public func swapoutBytes() -> UInt64 { origami_swapout_bytes() }
