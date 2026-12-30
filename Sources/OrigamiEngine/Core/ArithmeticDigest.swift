// Written by scripts/arithmetic-digest.py: do not edit by hand.

/// The SHA-256 over the sources that can change the bits of a saved state or of the logits computed from it: every
/// .swift, .metal, .c and .h file under `included` and not under `excluded` (the script says why each is there). Saved
/// prompts are keyed on it (`PromptCanary`), not on the executable; `arithmetic_digest_current` checks it is up to date.
public struct ArithmeticDigest: Sendable, Equatable {
    public let name: String
    public let value: String
    public static let family = ArithmeticDigest(
        name: "family", value: "97f431f4a698b3931477d346af2aec95246544db6abcc56954a9bd9b36fd5e24")
    public static let all = [family]
    package static let included = [
        "Sources/CExactIO/",
        "Sources/OrigamiEngine/Core/",
        "Sources/OrigamiEngine/Formats/",
        "Sources/OrigamiEngine/Models/",
        "Sources/OrigamiEngine/Conversation/",
        "Sources/OrigamiEngine/Family/",
        "Sources/OrigamiEngine/Streaming/QualityDial.swift",
    ]
    package static let excluded = [
        "Sources/OrigamiEngine/Core/ArithmeticDigest.swift",
        "Sources/OrigamiEngine/Core/CommandBudget.swift",
        "Sources/OrigamiEngine/Core/GPURetry.swift",
        "Sources/OrigamiEngine/Core/GPUWait.swift",
        "Sources/OrigamiEngine/Core/HostGuard.swift",
        "Sources/OrigamiEngine/Core/RequestGPUKeepAlive.swift",
        "Sources/OrigamiEngine/Models/DownloadResume.swift",
        "Sources/OrigamiEngine/Models/ModelCompatibility.swift",
        "Sources/OrigamiEngine/Models/ModelRefresh.swift",
        "Sources/OrigamiEngine/Models/VerifiedContentReceipt.swift",
        "Sources/OrigamiEngine/Models/LocalModelIdentity.swift",
        "Sources/OrigamiEngine/Models/TokenizerStack.swift",
        "Sources/OrigamiEngine/Conversation/PromptCache.swift",
        "Sources/OrigamiEngine/Conversation/PromptEncodingCache.swift",
        "Sources/OrigamiEngine/Conversation/PersistentCheckpointStore.swift",
        "Sources/OrigamiEngine/Family/FamilyGPUProfile.swift",
        "Sources/OrigamiEngine/Family/FamilyHostPhaseTiming.swift",
        "Sources/OrigamiEngine/Family/FamilyRouteTrace.swift",
        "Sources/OrigamiEngine/Family/FamilySupport.swift",
        "Sources/OrigamiEngine/Family/Streaming/FamilyEviction.swift",
        "Sources/OrigamiEngine/Family/Streaming/FamilyHedges.swift",
        "Sources/OrigamiEngine/Family/Streaming/FamilyHotCopySource.swift",
        "Sources/OrigamiEngine/Family/Streaming/FamilyPoolState.swift",
        "Sources/OrigamiEngine/Family/Streaming/FamilyPrefetchObservations.swift",
        "Sources/OrigamiEngine/Family/Streaming/FamilyPrefetchPolicy.swift",
    ]
}
