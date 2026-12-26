import Foundation
import OrigamiEngine

/// A model this Mac cannot hold is refused naming what would fit; `memory_limit` may reach Metal's working set, or what
/// macOS must keep where that is less.
func planSmallMacs() throws {
    func require(_ value: Bool, _ message: @autoclosure () -> String) throws { if !value { throw EngineError(message()) } }
    for size in [8, 16, 24] as [UInt64] {
        let most = WiredMemoryPolicy.maximumBudgetBytes(physicalMemoryBytes: size << 30)
        try require(FamilyRunner.beyondThisMac(least: most, maximum: most) == nil, "\(size) GB: a family model that fits was refused")
        let text = FamilyRunner.beyondThisMac(least: most + 1_000_000_000, maximum: most)?.description ?? ""
        try require(
            text.hasPrefix("this model does not fit this Mac at this context") && text.contains(OrigamiPlan.gigabytes(most))
                && text.contains("smaller context") && text.contains("needs less memory"), "\(size) GB: the family refusal: \(text)")
        let floor = OrigamiHost(physicalMemory: size << 30, workingSet: size << 30, gpuName: "simulated", bfloatMatrices: true)
        try require(OrigamiPlan.memoryCeiling(host: floor) == most, "\(size) GB: the largest memory_limit leaves macOS too little")
    }
    let host = OrigamiHost(physicalMemory: 32 << 30, workingSet: 20 << 30, gpuName: "simulated", bfloatMatrices: true)
    try require(OrigamiPlan.memoryCeiling(host: host) == 20 << 30, "the largest memory_limit is not Metal's working set")
}
