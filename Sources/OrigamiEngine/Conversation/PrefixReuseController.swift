package enum PrefixReuseController {
    /// How long a save of `bytes` may run before its drive is taken for stopped (ROADMAP R2): as a demand read of as
    /// many bytes at 1 GB/s (`ExpertReadStall`: 20 times that, at least its floor), so only a drive writing under
    /// 50 MB/s trips it.
    package static func saveBound(bytes: UInt64) -> Double { ExpertReadStall.bound(bytes: Int(clamping: bytes), bytesPerSecond: 1e9) }
}
