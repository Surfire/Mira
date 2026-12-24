import Foundation

public enum MiraAPIError: LocalizedError, Sendable, Equatable {
    case httpError(
        statusCode: Int,
        message: String,
        code: String? = nil,
        type: String? = nil,
        retryable: Bool = false,
        hint: String? = nil
    )
    case invalidResponse
    case invalidURL(String)

    public var statusCode: Int? {
        if case let .httpError(code, _, _, _, _, _) = self {
            return code
        }
        return nil
    }

    public var errorCode: String? {
        if case let .httpError(_, _, code, _, _, _) = self {
            return code
        }
        return nil
    }

    public var errorType: String? {
        if case let .httpError(_, _, _, type, _, _) = self {
            return type
        }
        return nil
    }

    public var isRetryable: Bool {
        switch self {
        case let .httpError(_, _, _, _, retryable, _):
            return retryable
        case .invalidResponse:
            return true
        case .invalidURL:
            return false
        }
    }

    public var hint: String? {
        if case let .httpError(_, _, _, _, _, hint) = self {
            let trimmed = hint?.trimmingCharacters(in: .whitespacesAndNewlines)
            return (trimmed?.isEmpty == false) ? trimmed : nil
        }
        return nil
    }

    public var errorDescription: String? {
        localizedDescription(locale: .zhCN)
    }

    public var recoverySuggestion: String? {
        hint
    }

    public func localizedDescription(locale: MiraLocale) -> String {
        let strings = MiraStrings(locale: locale)
        switch self {
        case let .httpError(code, msg, _, _, _, _):
            let trimmed = msg.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? "HTTP \(code)" : trimmed
        case .invalidResponse:
            return strings.text(.errorInvalidResponse)
        case let .invalidURL(path):
            return strings.errorInvalidURL(path)
        }
    }
}

private struct ErrorEnvelope: Decodable {
    struct Inner: Decodable {
        let message: String?
        let type: String?
        let code: String?
        let retryable: Bool?
        let hint: String?
    }
    let error: Inner?
}

public struct GpuShareStatus: Codable, Sendable, Equatable {
    public let ok: Bool
    public let gpuShare: Int
    public let effectiveGpuShare: Int?
    public let gpuShareMixed: Bool?

    public init(ok: Bool = true, gpuShare: Int, effectiveGpuShare: Int? = nil, gpuShareMixed: Bool? = nil) {
        self.ok = ok
        self.gpuShare = gpuShare
        self.effectiveGpuShare = effectiveGpuShare
        self.gpuShareMixed = gpuShareMixed
    }

    enum CodingKeys: String, CodingKey {
        case ok
        case gpuShare = "gpu_share"
        case effectiveGpuShare = "effective_gpu_share"
        case gpuShareMixed = "gpu_share_mixed"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.ok = try container.decodeIfPresent(Bool.self, forKey: .ok) ?? true
        self.gpuShare = try container.decodeIfPresent(Int.self, forKey: .gpuShare) ?? 100
        self.effectiveGpuShare = try container.decodeIfPresent(Int.self, forKey: .effectiveGpuShare)
        self.gpuShareMixed = try container.decodeIfPresent(Bool.self, forKey: .gpuShareMixed)
    }
}

public struct GpuShareUpdateResponse: Codable, Sendable, Equatable {
    public let ok: Bool
    public let gpuShare: Int
    public let applied: [String]
    public let skipped: [String]
    public let failed: [String]
    public let persisted: Bool

    public init(
        ok: Bool = true,
        gpuShare: Int,
        applied: [String] = [],
        skipped: [String] = [],
        failed: [String] = [],
        persisted: Bool = true
    ) {
        self.ok = ok
        self.gpuShare = gpuShare
        self.applied = applied
        self.skipped = skipped
        self.failed = failed
        self.persisted = persisted
    }

    enum CodingKeys: String, CodingKey {
        case ok
        case gpuShare = "gpu_share"
        case applied
        case skipped
        case failed
        case persisted
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.ok = try container.decodeIfPresent(Bool.self, forKey: .ok) ?? true
        self.gpuShare = try container.decodeIfPresent(Int.self, forKey: .gpuShare) ?? 100
        self.applied = try container.decodeIfPresent([String].self, forKey: .applied) ?? []
        self.skipped = try container.decodeIfPresent([String].self, forKey: .skipped) ?? []
        self.failed = try container.decodeIfPresent([String].self, forKey: .failed) ?? []
        self.persisted = try container.decodeIfPresent(Bool.self, forKey: .persisted) ?? false
    }
}

/// Thin loopback HTTP + SSE client for Mira's `/api/*` control plane.
/// Uses an ephemeral, proxy-bypassed `URLSession` so RAM stays minimal and system proxies never intercept `127.0.0.1`.
public final class MiraAPIClient: Sendable {
    public let config: MiraConfig
    private let restSession: URLSession
    private let sseSession: URLSession
    private let externalSession: URLSession

    public init(config: MiraConfig) {
        self.config = config

        let restConfig = URLSessionConfiguration.ephemeral
        restConfig.timeoutIntervalForRequest = 15
        restConfig.timeoutIntervalForResource = 45
        restConfig.connectionProxyDictionary = [:]
        restConfig.requestCachePolicy = .reloadIgnoringLocalCacheData
        restConfig.urlCache = nil
        self.restSession = URLSession(configuration: restConfig)

        let sseConfig = URLSessionConfiguration.ephemeral
        sseConfig.timeoutIntervalForRequest = 30
        sseConfig.timeoutIntervalForResource = 0
        sseConfig.connectionProxyDictionary = [:]
        sseConfig.requestCachePolicy = .reloadIgnoringLocalCacheData
        sseConfig.urlCache = nil
        self.sseSession = URLSession(configuration: sseConfig)

        let extConfig = URLSessionConfiguration.ephemeral
        extConfig.timeoutIntervalForRequest = 12
        extConfig.timeoutIntervalForResource = 20
        extConfig.requestCachePolicy = .reloadIgnoringLocalCacheData
        extConfig.urlCache = nil
        self.externalSession = URLSession(configuration: extConfig)
    }

    deinit {
        restSession.invalidateAndCancel()
        sseSession.invalidateAndCancel()
        externalSession.invalidateAndCancel()
    }

    public func isHealthy() async -> Bool {
        var req = URLRequest(url: config.endpointURL("/health"))
        req.timeoutInterval = 2.0
        do {
            let (_, resp) = try await restSession.data(for: req)
            return (resp as? HTTPURLResponse)?.statusCode == 200
        } catch {
            return false
        }
    }

    public func fetchOverview() async throws -> OverviewResponse {
        try await getJSON("/api/overview", timeout: 8)
    }

    public func fetchJobsList(limit: Int = 8) async throws -> JobsListResponse {
        try await getJSON("/api/jobs?limit=\(max(1, limit))", timeout: 6)
    }

    public func fetchActiveJobs() async throws -> [ActiveJob] {
        let list = try await fetchJobsList(limit: 5)
        return list.active.filter(\.isActive)
    }

    public func fetchJob(id: String) async throws -> ActiveJob {
        let encoded = id.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed.subtracting(CharacterSet(charactersIn: "/?#%"))) ?? id
        return try await getJSON("/api/jobs/\(encoded)", timeout: 5)
    }

    public func fetchVersion() async throws -> VersionInfo {
        try await getJSON("/api/version", timeout: 5)
    }

    public func checkForUpdates(force: Bool = true) async throws -> UpdateCheckResult {
        let path = force ? "/api/update/check?force=true" : "/api/update/check"
        return try await getJSON(path, timeout: 15)
    }

    /// Queries GitHub Releases API directly so "Check for Updates" works even when local `mira serve` is offline.
    public func checkGitHubReleaseDirect(
        currentVersion: String,
        repoSlug: String = "Surfire/Mira"
    ) async throws -> UpdateCheckResult {
        let fallbackURL = "https://github.com/\(repoSlug)/releases"
        guard let apiURL = URL(string: "https://api.github.com/repos/\(repoSlug)/releases/latest") else {
            throw MiraAPIError.invalidURL(repoSlug)
        }
        var req = URLRequest(url: apiURL)
        req.httpMethod = "GET"
        req.timeoutInterval = 12
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("Mira-macOS/\(currentVersion)", forHTTPHeaderField: "User-Agent")

        let (data, response) = try await externalSession.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw MiraAPIError.invalidResponse
        }
        if http.statusCode == 404 {
            return UpdateCheckResult(
                current: currentVersion.trimmingCharacters(in: CharacterSet(charactersIn: "vV")),
                latest: nil,
                updateAvailable: false,
                upToDate: true,
                releaseUrl: fallbackURL,
                releaseNotes: nil,
                status: "no_releases"
            )
        }
        try validateHTTP(response: response, data: data)
        return try Self.decodeGitHubReleaseUpdate(
            data: data,
            currentVersion: currentVersion,
            fallbackReleaseURL: fallbackURL
        )
    }

    public static func decodeGitHubReleaseUpdate(
        data: Data,
        currentVersion: String,
        fallbackReleaseURL: String = "https://github.com/Surfire/Mira/releases"
    ) throws -> UpdateCheckResult {
        struct GitHubRelease: Decodable {
            let tagName: String
            let htmlUrl: String?
            let body: String?

            enum CodingKeys: String, CodingKey {
                case tagName = "tag_name"
                case htmlUrl = "html_url"
                case body
            }
        }

        let release = try JSONDecoder().decode(GitHubRelease.self, from: data)
        let cleanCurrent = stripLeadingV(currentVersion)
        let cleanLatest = stripLeadingV(release.tagName)
        let hasUpdate = isNewerVersion(cleanLatest, than: cleanCurrent)
        return UpdateCheckResult(
            current: cleanCurrent,
            latest: cleanLatest,
            updateAvailable: hasUpdate,
            upToDate: !hasUpdate,
            releaseUrl: release.htmlUrl ?? fallbackReleaseURL,
            releaseNotes: release.body,
            status: hasUpdate ? "update_available" : "up_to_date"
        )
    }

    /// SemVer comparator supporting optional prerelease suffixes (`alpha`, `beta`, `rc`).
    public static func isNewerVersion(_ candidate: String, than current: String) -> Bool {
        let lhs = parseSemver(candidate)
        let rhs = parseSemver(current)
        if lhs.core != rhs.core {
            return lhs.core.lexicographicallyPrecedes(rhs.core) == false && lhs.core != rhs.core
        }
        // Equal core: GA (nil prerelease) is newer than any prerelease.
        switch (lhs.prerelease, rhs.prerelease) {
        case (nil, nil):
            return false
        case (nil, .some):
            return true
        case (.some, nil):
            return false
        case let (.some(lPre), .some(rPre)):
            let lParts = lPre.split(separator: ".")
            let rParts = rPre.split(separator: ".")
            for idx in 0..<max(lParts.count, rParts.count) {
                if idx >= lParts.count { return false }
                if idx >= rParts.count { return true }
                let lp = String(lParts[idx])
                let rp = String(rParts[idx])
                if lp == rp { continue }
                if let li = Int(lp), let ri = Int(rp) {
                    return li > ri
                }
                return lp > rp
            }
            return false
        }
    }

    private static func stripLeadingV(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("v") || trimmed.hasPrefix("V") {
            return String(trimmed.dropFirst())
        }
        return trimmed
    }

    private static func parseSemver(_ raw: String) -> (core: [Int], prerelease: String?) {
        let cleaned = stripLeadingV(raw)
        let parts = cleaned.split(separator: "-", maxSplits: 1)
        let coreParts = parts.first?.split(separator: ".").map { Int($0) ?? 0 } ?? [0, 0, 0]
        let padded = [
            coreParts.count > 0 ? coreParts[0] : 0,
            coreParts.count > 1 ? coreParts[1] : 0,
            coreParts.count > 2 ? coreParts[2] : 0,
        ]
        let prerelease = parts.count > 1 ? String(parts[1]).lowercased() : nil
        return (padded, prerelease)
    }

    public func unloadWSL() async throws {
        try await postAction("/api/wsl/unload", body: nil, timeout: 25)
    }

    public func wakeColab() async throws {
        try await postAction("/api/colab/wake", body: Data("{}".utf8), timeout: 30)
    }

    public func stopColab() async throws {
        try await postAction("/api/colab/stop", body: nil, timeout: 25)
    }

    public static func encodePathPreservingSlashes(_ raw: String) -> String {
        raw.split(separator: "/", omittingEmptySubsequences: false)
            .map { seg in
                String(seg).addingPercentEncoding(withAllowedCharacters: .urlPathAllowed.subtracting(CharacterSet(charactersIn: "/?#%"))) ?? String(seg)
            }
            .joined(separator: "/")
    }

    public func releaseModel(_ modelId: String) async throws {
        try await postAction("/api/models/\(Self.encodePathPreservingSlashes(modelId))/release", body: nil, timeout: 20)
    }

    public func loadModel(_ modelId: String) async throws {
        try await postAction("/api/models/\(Self.encodePathPreservingSlashes(modelId))/load", body: nil, timeout: 45)
    }

    public func setModelPinned(_ modelId: String, pinned: Bool) async throws {
        let payload = try JSONSerialization.data(withJSONObject: ["pinned": pinned])
        try await postAction("/api/models/\(Self.encodePathPreservingSlashes(modelId))/pin", body: payload, timeout: 10)
    }

    public static func clampGpuShare(_ value: Int) -> Int {
        min(max(value, 50), 100)
    }

    public func fetchGpuShare() async throws -> GpuShareStatus {
        try await getJSON("/api/llm/gpu-share", timeout: 5)
    }

    public func setGpuShare(_ gpuShare: Int) async throws -> GpuShareUpdateResponse {
        let clamped = Self.clampGpuShare(gpuShare)
        let payload = try JSONSerialization.data(withJSONObject: ["gpu_share": clamped])
        return try await postJSON("/api/llm/gpu-share", body: payload, timeout: 15)
    }

    public func cancelJob(_ jobId: String) async throws {
        let encoded = jobId.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed.subtracting(CharacterSet(charactersIn: "/?#%"))) ?? jobId
        try await postAction("/api/jobs/\(encoded)/cancel", body: nil, timeout: 10)
    }

    /// Streams live `TelemetrySnapshot` events from `GET /api/telemetry/stream`.
    public func telemetryStream() -> AsyncThrowingStream<TelemetrySnapshot, Error> {
        let request = makeRequest(path: "/api/telemetry/stream", method: "GET", timeout: 30, accept: "text/event-stream")
        let session = sseSession

        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await session.bytes(for: request)
                    guard let http = response as? HTTPURLResponse else {
                        throw MiraAPIError.invalidResponse
                    }
                    guard (200..<300).contains(http.statusCode) else {
                        throw MiraAPIError.httpError(
                            statusCode: http.statusCode,
                            message: "SSE HTTP \(http.statusCode)",
                            retryable: http.statusCode >= 500
                        )
                    }
                    for try await line in bytes.lines {
                        if Task.isCancelled { break }
                        if let snapshot = MiraSSEParser.decodeTelemetryLine(line) {
                            continuation.yield(snapshot)
                        }
                    }
                    continuation.finish()
                } catch {
                    if !Task.isCancelled {
                        continuation.finish(throwing: error)
                    } else {
                        continuation.finish()
                    }
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    private func makeRequest(
        path: String,
        method: String,
        timeout: TimeInterval,
        accept: String = "application/json"
    ) -> URLRequest {
        var req = URLRequest(url: config.endpointURL(path))
        req.httpMethod = method
        req.timeoutInterval = timeout
        req.setValue("Bearer \(config.apiKey)", forHTTPHeaderField: "Authorization")
        req.setValue(accept, forHTTPHeaderField: "Accept")
        return req
    }

    private func getJSON<T: Decodable>(_ path: String, timeout: TimeInterval) async throws -> T {
        let req = makeRequest(path: path, method: "GET", timeout: timeout)
        let (data, response) = try await restSession.data(for: req)
        try validateHTTP(response: response, data: data)
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func postAction(_ path: String, body: Data?, timeout: TimeInterval) async throws {
        var req = makeRequest(path: path, method: "POST", timeout: timeout)
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await restSession.data(for: req)
        try validateHTTP(response: response, data: data)
    }

    private func postJSON<T: Decodable>(_ path: String, body: Data?, timeout: TimeInterval) async throws -> T {
        var req = makeRequest(path: path, method: "POST", timeout: timeout)
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await restSession.data(for: req)
        try validateHTTP(response: response, data: data)
        return try JSONDecoder().decode(T.self, from: data)
    }

    public static func decodeAPIError(statusCode: Int, data: Data) -> MiraAPIError {
        let decoded = try? JSONDecoder().decode(ErrorEnvelope.self, from: data)
        let inner = decoded?.error
        let rawMsg = inner?.message ?? String(data: data, encoding: .utf8) ?? ""
        let cleanMsg = rawMsg.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanCode = inner?.code?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanType = inner?.type?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanHint = inner?.hint?.trimmingCharacters(in: .whitespacesAndNewlines)
        return .httpError(
            statusCode: statusCode,
            message: cleanMsg,
            code: (cleanCode?.isEmpty == false) ? cleanCode : nil,
            type: (cleanType?.isEmpty == false) ? cleanType : nil,
            retryable: inner?.retryable ?? false,
            hint: (cleanHint?.isEmpty == false) ? cleanHint : nil
        )
    }

    private func validateHTTP(response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else {
            throw MiraAPIError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            throw Self.decodeAPIError(statusCode: http.statusCode, data: data)
        }
    }
}
