import Darwin
import Foundation

public enum GatewayLaunchError: LocalizedError, Sendable, Equatable {
    case binaryNotFound
    case launchFailed(String)

    public var errorDescription: String? {
        localizedDescription(locale: .zhCN)
    }

    public func localizedDescription(locale: MiraLocale) -> String {
        switch self {
        case .binaryNotFound:
            return locale == .enUS
                ? "Could not find `mira` binary (expected inside Mira.app/Contents/Helpers/mira, ~/.local/bin/mira, or PATH)"
                : "未找到 mira 可执行文件（请确认 Mira.app 内嵌核心、~/.local/bin/mira 或 PATH 中已安装）"
        case let .launchFailed(detail):
            return locale == .enUS
                ? "Failed to start background gateway: \(detail)"
                : "启动后台网关失败: \(detail)"
        }
    }
}

public enum GatewayLaunchOutcome: Sendable, Equatable {
    case alreadyListening
    case startedViaLaunchAgent(label: String)
    case spawned(binaryPath: String, logURL: URL, initialLogSize: UInt64)
}

/// Starts the background `mira serve` daemon detached from `Mira.app`,
/// so quitting `Mira.app` never terminates the background gateway.
public enum GatewayLauncher {
    public static func defaultLogURL(homeDirectory: URL = MiraConfig.realHomeDirectoryURL()) -> URL {
        homeDirectory
            .appendingPathComponent(".local", isDirectory: true)
            .appendingPathComponent("share", isDirectory: true)
            .appendingPathComponent("mira", isDirectory: true)
            .appendingPathComponent("mira.log", isDirectory: false)
    }

    /// Prioritizes bundle-matched `Contents/Helpers/mira` BEFORE external installs
    /// so app upgrades never run a mismatched older daemon binary.
    public static func locateMiraBinary(
        bundleURL: URL = Bundle.main.bundleURL,
        homeDirectory: URL = MiraConfig.realHomeDirectoryURL(),
        pathEnv: String? = ProcessInfo.processInfo.environment["PATH"],
        isExecutable: (String) -> Bool = { FileManager.default.isExecutableFile(atPath: $0) }
    ) -> String? {
        let home = homeDirectory.path
        let bundledBinary = bundleURL
            .appendingPathComponent("Contents/Helpers/mira")
            .path
        let candidates = [
            bundledBinary,
            "\(home)/.local/bin/mira",
            "\(home)/.cargo/bin/mira",
            "/opt/homebrew/bin/mira",
            "/usr/local/bin/mira",
        ]
        for path in candidates where isExecutable(path) {
            return path
        }
        if let pathEnv {
            for dir in pathEnv.split(separator: ":") {
                let full = "\(dir)/mira"
                if isExecutable(full) {
                    return full
                }
            }
        }
        return nil
    }

    /// Fast non-blocking TCP connect check to verify if something is already listening on `host:port`.
    public static func isPortListening(host: String, port: Int, timeoutMilliseconds: Int32 = 200) -> Bool {
        guard (1...65535).contains(port) else { return false }
        var hints = addrinfo()
        hints.ai_socktype = SOCK_STREAM
        hints.ai_family = AF_UNSPEC

        var res: UnsafeMutablePointer<addrinfo>?
        let status = getaddrinfo(host, String(port), &hints, &res)
        guard status == 0, let firstAddr = res else { return false }
        defer { freeaddrinfo(firstAddr) }

        var ptr: UnsafeMutablePointer<addrinfo>? = firstAddr
        while let addr = ptr {
            let fd = socket(addr.pointee.ai_family, addr.pointee.ai_socktype, addr.pointee.ai_protocol)
            if fd >= 0 {
                defer { close(fd) }
                let flags = fcntl(fd, F_GETFL, 0)
                _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
                let rc = connect(fd, addr.pointee.ai_addr, addr.pointee.ai_addrlen)
                if rc == 0 {
                    return true
                }
                if errno == EINPROGRESS {
                    var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                    if poll(&pfd, 1, timeoutMilliseconds) > 0 {
                        var soError: Int32 = 0
                        var len = socklen_t(MemoryLayout<Int32>.size)
                        if getsockopt(fd, SOL_SOCKET, SO_ERROR, &soError, &len) == 0 && soError == 0 {
                            return true
                        }
                    }
                }
            }
            ptr = addr.pointee.ai_next
        }
        return false
    }

    /// Reads the tail lines appended to `mira.log` after `fromOffset` (or the whole tail if `fromOffset == 0`).
    public static func readRecentLogTail(
        from logURL: URL = defaultLogURL(),
        afterOffset fromOffset: UInt64 = 0,
        maxLines: Int = 8,
        maxBytes: Int = 8192
    ) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: logURL) else { return nil }
        defer { try? handle.close() }

        let fileSize = (try? handle.seekToEnd()) ?? 0
        guard fileSize > fromOffset else { return nil }

        let startOffset: UInt64
        if fileSize - fromOffset > UInt64(maxBytes) {
            startOffset = fileSize - UInt64(maxBytes)
        } else {
            startOffset = fromOffset
        }
        try? handle.seek(toOffset: startOffset)
        guard let data = try? handle.readToEnd(),
              let text = String(data: data, encoding: .utf8)
        else {
            return nil
        }

        let lines = text
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !lines.isEmpty else { return nil }
        return lines.suffix(max(1, maxLines)).joined(separator: "\n")
    }

    /// Detects fatal startup error lines in a freshly appended log tail so UI fails fast instead of waiting 6s.
    public static func detectFatalStartupError(in logTail: String) -> String? {
        let patterns = [
            "address already in use",
            "panicked at",
            "permission denied",
            "failed to bind",
            "error:",
            "fatal:",
            "could not bind",
        ]
        let lines = logTail.components(separatedBy: .newlines)
        for line in lines.reversed() {
            let lower = line.lowercased()
            if patterns.contains(where: { lower.contains($0) }) {
                return line
            }
        }
        return nil
    }

    @discardableResult
    public static func startDetachedGateway(config: MiraConfig = .load()) throws -> GatewayLaunchOutcome {
        // Probe port before spawning to avoid double-spawning an already listening daemon.
        if isPortListening(host: config.host, port: config.port) {
            return .alreadyListening
        }

        let fm = FileManager.default
        let home = MiraConfig.realHomeDirectoryURL()

        // Prefer macOS LaunchAgent if installed by user.
        for label in ["local.mira.daemon", "local.mira.gateway"] {
            let plistURL = home
                .appendingPathComponent("Library/LaunchAgents/\(label).plist")
            if fm.fileExists(atPath: plistURL.path) {
                let uid = getuid()
                let kickstart = Process()
                kickstart.executableURL = URL(fileURLWithPath: "/bin/launchctl")
                // A managed service can already be running on a different port. Never kill it here.
                kickstart.arguments = ["kickstart", "gui/\(uid)/\(label)"]
                kickstart.standardOutput = FileHandle.nullDevice
                kickstart.standardError = FileHandle.nullDevice
                if (try? kickstart.run()) != nil {
                    kickstart.waitUntilExit()
                    if kickstart.terminationStatus == 0 {
                        return .startedViaLaunchAgent(label: label)
                    }
                }
            }
        }

        guard let binary = locateMiraBinary() else {
            throw GatewayLaunchError.binaryNotFound
        }

        let logURL = defaultLogURL(homeDirectory: home)
        let dataDir = logURL.deletingLastPathComponent()
        try? fm.createDirectory(at: dataDir, withIntermediateDirectories: true)
        let initialLogSize = (try? fm.attributesOfItem(atPath: logURL.path)[.size] as? UInt64) ?? 0

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        // Positional parameters prevent any shell interpolation of paths.
        proc.arguments = [
            "-c",
            "nohup \"$1\" serve >> \"$2\" 2>&1 </dev/null &",
            "mira-launcher",
            binary,
            logURL.path,
        ]
        var env = ProcessInfo.processInfo.environment
        let extraPaths = [
            "\(home.path)/.local/bin",
            "\(home.path)/.cargo/bin",
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ].joined(separator: ":")
        if let existing = env["PATH"], !existing.isEmpty {
            env["PATH"] = "\(extraPaths):\(existing)"
        } else {
            env["PATH"] = extraPaths
        }
        proc.environment = env
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
            proc.waitUntilExit()
            if proc.terminationStatus != 0 {
                let tail = readRecentLogTail(from: logURL, afterOffset: initialLogSize) ?? "exit \(proc.terminationStatus)"
                throw GatewayLaunchError.launchFailed(tail)
            }
            return .spawned(binaryPath: binary, logURL: logURL, initialLogSize: initialLogSize)
        } catch let err as GatewayLaunchError {
            throw err
        } catch {
            throw GatewayLaunchError.launchFailed(error.localizedDescription)
        }
    }
}
