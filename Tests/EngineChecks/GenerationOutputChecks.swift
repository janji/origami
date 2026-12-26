import Foundation
import OrigamiEngine

func toolAnchorMarkerBoundaries() throws {
    let marker = "<｜DSML｜ calls>"
    // Every Unicode-scalar boundary can fall between decoded tokens.
    let scalars = Array(marker.unicodeScalars)
    for split in 0...scalars.count {
        var tracker = ToolCallAnchorTracker(openers: [], markers: [marker])
        let first = String(String.UnicodeScalarView(scalars.prefix(split)))
        let second = String(String.UnicodeScalarView(scalars.dropFirst(split)))
        let a = tracker.observe(token: 0, delta: "reasoning " + first)
        let b = tracker.observe(token: 1, delta: second + String(repeating: "arguments", count: 100))
        guard a == (split == scalars.count), b == !a,
            !tracker.observe(token: 2, delta: marker)
        else {
            throw EngineError("Tool anchor lost a split marker or captured twice")
        }
    }
    var partial = ToolCallAnchorTracker(openers: [42], markers: ["<tool_call>", "aab"])
    guard !partial.observe(token: 0, delta: "<tool_calX"),
        !partial.observe(token: 1, delta: "aaaa"), partial.observe(token: 2, delta: "b"),
        !partial.observe(token: 42, delta: "")
    else { throw EngineError("Tool anchor overlap matching failed") }
    var token = ToolCallAnchorTracker(openers: [42], markers: [])
    guard !token.observe(token: 41, delta: ""), token.observe(token: 42, delta: ""),
        !token.observe(token: 42, delta: "")
    else { throw EngineError("Single-token anchor matching failed") }
}
