import Darwin
import Foundation
import OrigamiEngine

/// The drives and folders Origami may write expert copies to, and what is in them.
enum Stores {
    /// The volume a folder is on (statfs of its nearest existing ancestor): name, physical disk, space, and whether
    /// a /Volumes path is really mounted.
    struct Volume {
        let name: String
        /// Physical disk ("disk3"): two folders on one disk share its bandwidth.
        let disk: String
        let free: UInt64
        let total: UInt64
        let mounted: Bool
        /// The volume's UUID (nil for file systems without one): a drive's identity, whatever its mount path.
        let uuid: String?
    }
    private static let purgeableLock = NSLock()
    nonisolated(unsafe) private static var purgeableSpace: [String: (at: Date, bytes: UInt64)] = [:]  // under purgeableLock

    static func volume(_ url: URL) -> Volume {
        // Walk up to an existing ancestor: a store folder may not exist yet.
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path) && probe.path != "/" { probe = probe.deletingLastPathComponent() }
        var info = statfs()
        guard statfs(probe.path, &info) == 0 else { return Volume(name: "?", disk: "?", free: 0, total: 0, mounted: false, uuid: nil) }
        let device = withUnsafeBytes(of: info.f_mntfromname) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let mount = withUnsafeBytes(of: info.f_mntonname) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        // "/dev/disk3s3s1" -> "disk3": APFS volumes of one container share a disk number.
        let name = device.split(separator: "/").last.map(String.init) ?? device
        let wholeDisk = name.hasPrefix("disk") ? "disk" + name.dropFirst(4).prefix { $0.isNumber } : name
        // A store on an unplugged drive points into /Volumes, which then resolves to the boot volume.
        let mounted = !url.path.hasPrefix("/Volumes/") || mount.hasPrefix("/Volumes/")
        let plain = UInt64(info.f_bavail) * UInt64(info.f_bsize)
        // What macOS could purge takes milliseconds to ask for, and one status report asks some 30 times: kept 10 s per drive.
        let purgeable = purgeableLock.withLock { purgeableSpace[mount].flatMap { Date().timeIntervalSince($0.at) < 10 ? $0.bytes : nil } }
        let free =
            plain
            + (purgeable
                ?? { () -> UInt64 in
                    let bytes = max(PromptCache.freeDiskBytes(at: probe), plain) - plain
                    purgeableLock.withLock { purgeableSpace[mount] = (Date(), bytes) }
                    return bytes
                }())
        let isInternal = mount == "/" || mount == "/System/Volumes/Data"
        return Volume(
            name: isInternal ? "internal drive" : (mount as NSString).lastPathComponent, disk: wholeDisk,
            free: free, total: UInt64(info.f_blocks) * UInt64(info.f_bsize), mounted: mounted,
            uuid: (try? probe.resourceValues(forKeys: [.volumeUUIDStringKey]))?.volumeUUIDString)
    }

    /// The problem a store reports when its drive did not answer (macOS waiting on removable-volume permission).
    static let noAnswer =
        "drive did not answer within 10 s (macOS may be waiting for permission to read removable volumes; see Troubleshooting in the README)"

    /// Whether `url` (a file or folder) can be opened within `seconds`. Off /Volumes it always can; on a removable volume
    /// without macOS's permission, opening waits on a prompt nobody may see (a server started by launchd), so the
    /// attempt runs on its own thread and is abandoned after the timeout. Opening it is also what makes macOS ask.
    static func answers(_ url: URL, within seconds: Double = 10) -> Bool {
        guard url.path.hasPrefix("/Volumes/") else { return true }
        return Folders.timed(seconds, on: url.path, patient: true) { () -> Void in
            let fd = open(url.path, O_RDONLY)
            if fd >= 0 { close(fd) }
        } != nil
    }

    /// Where a model's file or folder stands, as the dashboard's model menu shows it: `checking` and `slow` are a check
    /// still waiting (under 3 s, longer), never a verdict; `missing` is said only by a drive that answered.
    enum Availability: String { case available, checking, slow, notConnected = "not_connected", noPermission = "no_permission", missing }

    /// Whether `path` opens now, waiting as long as its drive takes (a sleeping one wakes): its /Volumes drive is not
    /// mounted, macOS or the file's permissions refuse it, nothing is there, or it opens (`available`).
    static func probe(_ path: String) -> Availability {
        if path.hasPrefix("/Volumes/") {
            // An unplugged drive's path resolves to the boot volume (or nowhere): its mount point is not its own.
            var info = statfs()
            let mount = "/Volumes/" + driveName(path)
            guard statfs(mount, &info) == 0,
                withUnsafeBytes(of: info.f_mntonname, { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }).lowercased()
                    == mount.lowercased()
            else { return .notConnected }
        }
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            let error = errno
            return error == EPERM || error == EACCES ? .noPermission : .missing
        }
        close(fd)
        return .available
    }

    /// `probe` on its own thread, abandoned after `seconds` as `slow` (a drive waking, or macOS waiting on a permission
    /// prompt nobody may see), so a caller is never held longer.
    static func check(_ path: String, within seconds: Double) -> Availability {
        Folders.timed(seconds, on: path, patient: true) { probe(path) } ?? .slow
    }

    /// The drive a path is on, by name: "internal drive", or the volume's name under /Volumes.
    static func driveName(_ path: String) -> String {
        path.hasPrefix("/Volumes/") ? URL(fileURLWithPath: path).pathComponents.dropFirst(2).first ?? "?" : "internal drive"
    }

    /// Smaller experts an earlier Origami made (`expert_bits`, since removed), which nothing reads: Qwen's 3- and 2-bit
    /// packs (`pack-<n>bit.json` and its payload) in the stores, and GLM and DeepSeek's converted experts
    /// (`family-<key>/pack-<type>`) with the hot copies made of them (`hot-<type>`, also in the data folder). Each with
    /// its bytes and the command that deletes it; nothing is deleted here.
    static func retiredExperts(_ settings: Settings) -> [(path: String, bytes: UInt64, delete: String)] {
        let manager = FileManager.default
        func names(_ folder: URL) -> [String] { ((try? manager.contentsOfDirectory(atPath: folder.path)) ?? []).sorted() }
        func size(_ url: URL) -> UInt64 {
            let urls =
                manager.enumerator(at: url, includingPropertiesForKeys: [.totalFileAllocatedSizeKey]).map {
                    $0.compactMap { $0 as? URL }
                } ?? [url]
            return urls.reduce(0) {
                $0 + UInt64((try? $1.resourceValues(forKeys: [.totalFileAllocatedSizeKey]))?.totalFileAllocatedSize ?? 0)
            }
        }
        func quoted(_ path: String) -> String { "'" + path.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        var out: [(path: String, bytes: UInt64, delete: String)] = []
        var seen = Set<String>()
        for store in settings.storeFolders where seen.insert(store.standardizedFileURL.path).inserted {
            for folder in Commands.origamiFolders(in: store) {
                for header in ["pack-3bit.json", "pack-2bit.json"] {
                    let url = folder.appendingPathComponent(header)
                    guard let payload = (try? Settings.readConfig(url))?["expert_file"] as? String else { continue }
                    let files = [url] + (payload.contains("/") ? [] : [folder.appendingPathComponent(payload)])
                    out.append(
                        (url.path, files.reduce(0) { $0 + size($1) }, "rm " + files.map { quoted($0.path) }.joined(separator: " ")))
                }
            }
            for base in names(store) where base.range(of: "^family-[0-9a-f]{16}$", options: .regularExpression) != nil {
                let folder = store.appendingPathComponent(base, isDirectory: true)
                for name in names(folder)
                where name.hasPrefix("hot-")
                    || name.hasPrefix("pack-") && manager.fileExists(atPath: folder.appendingPathComponent(name + "/pack.json").path)
                {
                    let url = folder.appendingPathComponent(name, isDirectory: true)
                    out.append((url.path, size(url), "rm -r " + quoted(url.path)))
                }
            }
        }
        let family = settings.dataDir.appendingPathComponent("family", isDirectory: true)
        for key in names(family) {
            for name in names(family.appendingPathComponent(key)) where name.hasPrefix("hot-") {
                let url = family.appendingPathComponent(key + "/" + name, isDirectory: true)
                out.append((url.path, size(url), "rm -r " + quoted(url.path)))
            }
        }
        return out
    }
}

/// Serving's own reads against each measured drive, once per finished request: the "3x for 10 minutes" rule
/// (`DriveSpeedReview`, `Calibrations.review`) for the model's drive and every copy place.
final class DriveReview: @unchecked Sendable {
    let review = DriveSpeedReview()
    /// Each copy place against its drive's measurement, from its lane's smoothed rate per read.
    static func places(_ set: HotCopySet?, _ settings: Settings) -> [(URL, Double)] {
        (set?.laneRates ?? []).compactMap { place in
            Calibrations.speed(settings, place.folder).map { (place.folder, $0.perReadRatio(place.bytesPerSecond)) }
        }
    }
}

/// This Mac's drive measurements (`DriveSpeed`), in `<data_dir>/drive-speeds.json` keyed by volume UUID: taken at the
/// first start on a drive (before the server listens, so never during a request), by `origami setup` and `origami tune`,
/// again when four weeks old or when serving keeps disagreeing with them (`DriveSpeedReview`).
enum Calibrations {
    static func speed(_ settings: Settings, _ url: URL) -> DriveSpeed? {
        DriveSpeeds.key(url).flatMap { DriveSpeeds.read(settings.driveSpeedsFile)[$0] }
    }
    /// Serving's view against the measurements, once per finished request (`ratio`: observed over measured rate): a drive
    /// outside [1/3, 3] for ten minutes in a row (`DriveSpeedReview`) is forgotten, so the next start measures it again.
    static func review(_ review: DriveSpeedReview, settings: Settings, drives: [(URL, Double)], log: (String) -> Void) {
        for (url, ratio) in drives where review.observe(drive: url.path, ratio: ratio) {
            guard let key = DriveSpeeds.key(url) else { continue }
            DriveSpeeds.forget([key], in: settings.driveSpeedsFile)
            log("drive speed of \(Stores.volume(url).name) disagrees with serving's own reads; it is measured again at the next start")
        }
    }
    /// A copy place's drive, measured when the place is added rather than once it holds a copy (until then it had no
    /// files to read and came last in the places' order): a 256 MiB probe of random bytes written uncached in its folder,
    /// read as records are (the model's average record, `FamilySetup.measureDrives`), then deleted.
    static func measurePlace(_ folder: URL, settings: Settings, log: (String) -> Void) {
        let probe = folder.appendingPathComponent(".origami-drive-probe")
        defer { try? FileManager.default.removeItem(at: probe) }
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            guard FileManager.default.createFile(atPath: probe.path, contents: nil) else { return }
            let handle = try FileHandle(forWritingTo: probe)
            defer { try? handle.close() }
            _ = fcntl(handle.fileDescriptor, F_NOCACHE, 1)
            var chunk = Data(count: 8 << 20)
            chunk.withUnsafeMutableBytes { arc4random_buf($0.baseAddress, $0.count) }
            for _ in 0..<32 { try handle.write(contentsOf: chunk) }
            try handle.synchronize()
        } catch {
            log("drive speed of \(Stores.volume(folder).name) not measured: \(error)")
            return
        }
        if let url = FamilySetup.gguf(settings), let gguf = try? ExpertVariant.source(url, settings: settings),
            let geometry = try? ModelGeometry(gguf: gguf)
        {
            _ = FamilySetup.measureDrives(gguf, geometry: geometry, hot: folder, settings: settings, log: log)
        }
    }
    /// What `/v1/status`, `origami status` and `report` show: each measured drive, its rates and when.
    static func report(_ settings: Settings) -> [[String: Any]] {
        DriveSpeeds.read(settings.driveSpeedsFile).sorted { $0.key < $1.key }.map {
            $0.value.report.merging(["volume_uuid": $0.key, "stale": $0.value.stale()]) { $1 }
        }
    }
    /// The same in words, one line per drive (`origami status`, `origami doctor`).
    static func lines(_ settings: Settings) -> [String] {
        let all = DriveSpeeds.read(settings.driveSpeedsFile).values.sorted { $0.name < $1.name }
        guard !all.isEmpty else { return ["read speeds not measured yet (measured at the first start, or by `origami setup`)"] }
        let day = DateFormatter()
        day.dateFormat = "yyyy-MM-dd"
        return all.map { speed in
            "\(speed.name): " + speed.bytesPerSecond.map { String(format: "%.2f", $0 / 1e9) }.joined(separator: ", ")
                + " GB/s at \(speed.queueDepths.map(String.init).joined(separator: ", ")) readers, measured "
                + day.string(from: Date(timeIntervalSince1970: speed.measuredAt))
                + (speed.stale() ? " (stale: measured again at the next start)" : "")
        }
    }
}
