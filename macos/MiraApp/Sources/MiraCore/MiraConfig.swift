import Foundation

/// Read-only runtime connection settings resolved from `~/.config/mira/mira.toml`.
/// Never mutates `mira.toml` or stores secrets in source code.
public struct MiraConfig: Sendable, Equatable {
    public let host: String
    public let port: Int
    public let apiKey: String
    public let defaultLocale: String
    public let configFilePath: String

    public static let defaultHost = "127.0.0.1"
    public static let defaultPort = 8003
    public static let defaultAPIKey = "mira"
    public static let defaultLocaleValue = "zh-CN"

    public init(
        host: String = Self.defaultHost,
        port: Int = Self.defaultPort,
        apiKey: String = Self.defaultAPIKey,
        defaultLocale: String = Self.defaultLocaleValue,
        configFilePath: String = Self.defaultConfigURL().path
    ) {
        self.host = Self.normalizedClientHost(host)
        self.port = (1...65535).contains(port) ? port : Self.defaultPort
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        self.apiKey = trimmedKey.isEmpty ? Self.defaultAPIKey : trimmedKey
        let trimmedLocale = defaultLocale.trimmingCharacters(in: .whitespacesAndNewlines)
        self.defaultLocale = trimmedLocale.isEmpty ? Self.defaultLocaleValue : trimmedLocale
        self.configFilePath = configFilePath
    }

    private var urlHost: String {
        if host.contains(":") && !host.hasPrefix("[") {
            return "[\(host)]"
        }
        return host
    }

    public var displayAddress: String {
        "\(urlHost):\(port)"
    }

    public var baseURL: URL {
        URL(string: "http://\(urlHost):\(port)") ?? URL(string: "http://127.0.0.1:8003")!
    }

    public func endpointURL(_ path: String) -> URL {
        let normalized = path.hasPrefix("/") ? path : "/\(path)"
        return URL(string: "http://\(urlHost):\(port)\(normalized)") ?? baseURL
    }

    /// Resolves the real user home directory even when invoked inside a sandboxed WidgetKit extension.
    public static func realHomeDirectoryURL() -> URL {
        if let pw = getpwuid(getuid()), let dir = pw.pointee.pw_dir {
            let path = String(cString: dir)
            if !path.isEmpty {
                return URL(fileURLWithPath: path, isDirectory: true)
            }
        }
        return FileManager.default.homeDirectoryForCurrentUser
    }

    public static func defaultConfigURL() -> URL {
        realHomeDirectoryURL()
            .appendingPathComponent(".config", isDirectory: true)
            .appendingPathComponent("mira", isDirectory: true)
            .appendingPathComponent("mira.toml", isDirectory: false)
    }

    public static func load(from url: URL? = nil) -> MiraConfig {
        let targetURL = url ?? defaultConfigURL()
        guard let content = try? String(contentsOf: targetURL, encoding: .utf8) else {
            return MiraConfig(configFilePath: targetURL.path)
        }
        return parse(toml: content, configFilePath: targetURL.path)
    }

    /// Minimal, zero-dependency TOML reader for the `[server]` table.
    public static func parse(toml: String, configFilePath: String = "") -> MiraConfig {
        var host = defaultHost
        var port = defaultPort
        var apiKey = defaultAPIKey
        var locale = defaultLocaleValue
        var currentSection = ""

        for rawLine in toml.components(separatedBy: .newlines) {
            let line = stripInlineComment(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }

            if line.hasPrefix("[") && line.hasSuffix("]") {
                let inner = line.dropFirst().dropLast().trimmingCharacters(in: .whitespacesAndNewlines)
                currentSection = inner
                continue
            }

            guard currentSection == "server" else { continue }
            guard let eqIdx = line.firstIndex(of: "=") else { continue }

            let key = line[..<eqIdx].trimmingCharacters(in: .whitespacesAndNewlines)
            let rawVal = line[line.index(after: eqIdx)...].trimmingCharacters(in: .whitespacesAndNewlines)

            switch key {
            case "host":
                if let parsed = parseStringValue(rawVal), !parsed.isEmpty {
                    host = parsed
                }
            case "port":
                if let parsed = Int(rawVal), (1...65535).contains(parsed) {
                    port = parsed
                }
            case "api_key":
                if let parsed = parseStringValue(rawVal), !parsed.isEmpty {
                    apiKey = parsed
                }
            case "default_locale":
                if let parsed = parseStringValue(rawVal), !parsed.isEmpty {
                    locale = parsed
                }
            default:
                break
            }
        }

        return MiraConfig(
            host: host,
            port: port,
            apiKey: apiKey,
            defaultLocale: locale,
            configFilePath: configFilePath
        )
    }

    private static func normalizedClientHost(_ raw: String) -> String {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("[") && trimmed.hasSuffix("]") && trimmed.count >= 2 {
            trimmed = String(trimmed.dropFirst().dropLast())
        }
        if trimmed.isEmpty || trimmed == "0.0.0.0" || trimmed == "::" {
            return defaultHost
        }
        return trimmed
    }

    private static func stripInlineComment(_ line: String) -> String {
        var inDoubleQuotes = false
        var inSingleQuotes = false
        var escaped = false
        var result = ""

        for ch in line {
            if escaped {
                result.append(ch)
                escaped = false
                continue
            }
            if ch == "\\" && inDoubleQuotes {
                result.append(ch)
                escaped = true
                continue
            }
            if ch == "\"" && !inSingleQuotes {
                inDoubleQuotes.toggle()
                result.append(ch)
                continue
            }
            if ch == "'" && !inDoubleQuotes {
                inSingleQuotes.toggle()
                result.append(ch)
                continue
            }
            if ch == "#" && !inDoubleQuotes && !inSingleQuotes {
                break
            }
            result.append(ch)
        }
        return result
    }

    private static func parseStringValue(_ raw: String) -> String? {
        guard raw.count >= 2 else { return nil }
        if raw.hasPrefix("\"") && raw.hasSuffix("\"") {
            let inner = String(raw.dropFirst().dropLast())
            return inner
                .replacingOccurrences(of: "\\\"", with: "\"")
                .replacingOccurrences(of: "\\\\", with: "\\")
        }
        if raw.hasPrefix("'") && raw.hasSuffix("'") {
            return String(raw.dropFirst().dropLast())
        }
        return nil
    }
}
