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
    // A context stays in memory while the whole of it, with the copy a growing conversation makes, fits beside the model.
    let gb: UInt64 = 1_000_000_000
    let model = 4 * gb + FamilyRunner.baseWorkingBytes
    try require(
        OrigamiPlan.contextRoom(dense: 3 * gb, experts: gb, ceiling: model + 14 * gb) == 7 * gb, "the room for a context beside the model")
    try require(OrigamiPlan.contextRoom(dense: 3 * gb, experts: gb, ceiling: model + 6 * gb) == 3 * gb, "the room on a smaller Mac")
    for ceiling in [0, model - 1, model] {
        try require(OrigamiPlan.contextRoom(dense: 3 * gb, experts: gb, ceiling: ceiling) == 0, "room under the model's own size")
    }
    let host = OrigamiHost(physicalMemory: 32 << 30, workingSet: 20 << 30, gpuName: "simulated", bfloatMatrices: true)
    try require(OrigamiPlan.memoryCeiling(host: host) == 20 << 30, "the largest memory_limit is not Metal's working set")
}
