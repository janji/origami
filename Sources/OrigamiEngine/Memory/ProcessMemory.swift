import Darwin
import Foundation

/// Who holds this Mac's memory: each process's physical footprint (what Activity Monitor shows as its memory, Metal
/// buffers included), named as a person knows it, its app (an app's helpers counted with it). Processes of other users
/// do not answer and are left out.
public enum ProcessMemory {
    /// A process's physical footprint, or nil.
    public static func footprint(_ pid: pid_t) -> UInt64? {
        var info = rusage_info_v4()
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
        }
        return status == 0 ? info.ri_phys_footprint : nil
    }

    /// The name a person knows a process by: the outermost `.app` its executable is in, else the executable's name, or
    /// for one named by its version (`…/claude/versions/2.1.3`) the folder that names it. A script interpreter (node,
    /// Python, …) is named by the script it runs (`script`, from `arguments`: its argv), as `sessiond (node)`.
    public static func name(path: String, arguments: () -> [String] = { [] }) -> String {
        let parts = path.split(separator: "/")
        if let app = parts.first(where: { $0.hasSuffix(".app") }) {
            let name = String(app.dropLast(4))
            return name == "Python" ? script(arguments()).map { "\($0) (\(name))" } ?? name : name
        }
        let generic: Set<Substring> = ["versions", "bin", "sbin", "libexec", "current"]
        let name = String(parts.last { !($0.first?.isNumber ?? true) && !generic.contains($0) } ?? parts.last ?? "")
        let interpreter = ["node", "bun", "deno", "ruby", "perl", "php"].contains(name) || name.hasPrefix("python")
        return interpreter ? script(arguments()).map { "\($0) (\(name))" } ?? name : name
    }
    /// The script an interpreter's arguments (`argv`, the executable first) run: the first that is not an option and is a
    /// path or has an extension, without a script extension; a generic one (`server.js`, `index.js`, `main.py`) named by
    /// the nearest folder above it that is not a build or source folder. nil: none (code from stdin or `-c`).
    public static func script(_ arguments: [String]) -> String? {
        guard let file = arguments.dropFirst().first(where: { !$0.hasPrefix("-") && ($0.contains("/") || $0.contains(".")) }),
            let last = file.split(separator: "/").last
        else { return nil }
        let extensions: Set<String> = ["js", "mjs", "cjs", "ts", "py", "rb", "pl", "php"]
        let stem =
            last.split(separator: ".").count > 1 && extensions.contains(String(last.split(separator: ".").last!))
            ? String(last[..<last.lastIndex(of: ".")!]) : String(last)
        guard ["index", "main", "server", "cli", "app", "__main__"].contains(stem) else { return stem }
        let skip: Set<Substring> = ["dist", "bin", "lib", "src", "build", "out", "server", "..", ".", "node_modules"]
        return file.split(separator: "/").dropLast().last { !skip.contains($0) }.map(String.init) ?? stem
    }
    /// A process's arguments (`KERN_PROCARGS2`), or none when it does not answer (another user's).
    public static func arguments(_ pid: pid_t) -> [String] {
        var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
        var size = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > 4 else { return [] }
        var buffer = [UInt8](repeating: 0, count: size)
        guard sysctl(&mib, 3, &buffer, &size, nil, 0) == 0, size > 4 else { return [] }
        let count = Int(buffer.withUnsafeBytes { $0.loadUnaligned(as: Int32.self) })
        // argc, the executable's path, NUL padding, then the arguments (an empty argument is skipped: only names are read).
        return Array(
            buffer[4..<size].split(separator: 0).dropFirst().prefix(count).map { String(decoding: $0, as: UTF8.self) })
    }

    /// Every process that answers: pid, name and footprint.
    public static func all() -> [(pid: pid_t, name: String, bytes: UInt64)] {
        var pids = [pid_t](repeating: 0, count: Int(max(0, proc_listallpids(nil, 0))) + 64)
        let count = Int(proc_listallpids(&pids, Int32(pids.count * MemoryLayout<pid_t>.size)))
        return pids.prefix(max(0, min(count, pids.count))).compactMap { pid in
            var path = [UInt8](repeating: 0, count: 4096)  // PROC_PIDPATHINFO_MAXSIZE
            guard pid > 0, proc_pidpath(pid, &path, UInt32(path.count)) > 0, let bytes = footprint(pid) else { return nil }
            return (pid, name(path: String(decoding: path.prefix { $0 != 0 }, as: UTF8.self), arguments: { arguments(pid) }), bytes)
        }
    }

    /// The `count` largest apps other than `own` (Origami's own processes), by their processes' footprints together.
    public static func others(_ count: Int = 3, own: String = ProcessInfo.processInfo.processName) -> [(name: String, bytes: UInt64)] {
        var apps: [String: UInt64] = [:]
        for process in all() where process.name != own { apps[process.name, default: 0] += process.bytes }
        return apps.sorted { $0.value > $1.value }.prefix(count).map { ($0.key, $0.value) }
    }
}
