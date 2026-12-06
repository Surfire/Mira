import Foundation

public enum GatewayLaunchError: LocalizedError, Sendable {
    case binaryNotFound
    case launchFailed(String)

    public var errorDescription: String? {
        switch self {
        case .binaryNotFound:
            return "未找到 mira 可执行文件（请确认 ~/.local/bin/mira 或 PATH 中已安装）"
        case let .launchFailed(detail):
            return "启动后台网关失败: \(detail)"
        }
    }
}

/// Starts the background `mira serve` daemon detached from `Mira.app`,
/// so quitting `Mira.app` never terminates the background gateway.
public enum GatewayLauncher {
    public static func locateMiraBinary() -> String? {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        let bundledBinary = Bundle.main.bundleURL
            .appendingPathComponent("Contents/Helpers/mira")
            .path
        let candidates = [
            "\(home)/.local/bin/mira",
            "\(home)/.cargo/bin/mira",
            "/opt/homebrew/bin/mira",
            "/usr/local/bin/mira",
            bundledBinary,
        ]
        for path in candidates where fm.isExecutableFile(atPath: path) {
            return path
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let full = "\(dir)/mira"
                if fm.isExecutableFile(atPath: full) {
                    return full
                }
            }
        }
        return nil
    }

    public static func startDetachedGateway() throws {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser

        // Prefer macOS LaunchAgent if installed by user.
        for label in ["local.mira.daemon", "local.mira.gateway"] {
            let plistURL = home
                .appendingPathComponent("Library/LaunchAgents/\(label).plist")
            if fm.fileExists(atPath: plistURL.path) {
                let uid = getuid()
                let kickstart = Process()
                kickstart.executableURL = URL(fileURLWithPath: "/bin/launchctl")
                kickstart.arguments = ["kickstart", "-k", "gui/\(uid)/\(label)"]
                kickstart.standardOutput = FileHandle.nullDevice
                kickstart.standardError = FileHandle.nullDevice
                if (try? kickstart.run()) != nil {
                    kickstart.waitUntilExit()
                    if kickstart.terminationStatus == 0 {
                        return
                    }
                }
            }
        }

        guard let binary = locateMiraBinary() else {
            throw GatewayLaunchError.binaryNotFound
        }

        let dataDir = home.appendingPathComponent(".local/share/mira", isDirectory: true)
        try? fm.createDirectory(at: dataDir, withIntermediateDirectories: true)
        let logPath = dataDir.appendingPathComponent("mira.log").path

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        // Positional parameters prevent any shell interpolation of paths.
        proc.arguments = [
            "-c",
            "nohup \"$1\" serve >> \"$2\" 2>&1 </dev/null &",
            "mira-launcher",
            binary,
            logPath,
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
        } catch {
            throw GatewayLaunchError.launchFailed(error.localizedDescription)
        }
    }
}
