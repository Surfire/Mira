import Foundation

public enum MiraAPIError: LocalizedError, Sendable {
    case httpError(statusCode: Int, message: String)
    case invalidResponse
    case invalidURL(String)

    public var errorDescription: String? {
        switch self {
        case let .httpError(code, msg):
            return msg.isEmpty ? "HTTP \(code)" : msg
        case .invalidResponse:
            return "网关响应异常"
        case let .invalidURL(path):
            return "无效请求路径: \(path)"
        }
    }
}

private struct ErrorEnvelope: Decodable {
    struct Inner: Decodable {
        let message: String?
    }
    let error: Inner?
}

/// Thin loopback HTTP + SSE client for Mira's `/api/*` control plane.
/// Uses an ephemeral, proxy-bypassed `URLSession` so RAM stays minimal and system proxies never intercept `127.0.0.1`.
public final class MiraAPIClient: Sendable {
    public let config: MiraConfig
    private let restSession: URLSession
    private let sseSession: URLSession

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
    }

    deinit {
        restSession.invalidateAndCancel()
        sseSession.invalidateAndCancel()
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

    public func fetchActiveJobs() async throws -> [ActiveJob] {
        let list: JobsListResponse = try await getJSON("/api/jobs?limit=5", timeout: 6)
        return list.active.filter(\.isActive)
    }

    public func fetchVersion() async throws -> VersionInfo {
        try await getJSON("/api/version", timeout: 5)
    }

    public func checkForUpdates(force: Bool = true) async throws -> UpdateCheckResult {
        let path = force ? "/api/update/check?force=true" : "/api/update/check"
        return try await getJSON(path, timeout: 15)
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
                        throw MiraAPIError.httpError(statusCode: http.statusCode, message: "SSE HTTP \(http.statusCode)")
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

    private func validateHTTP(response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else {
            throw MiraAPIError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            let decoded = try? JSONDecoder().decode(ErrorEnvelope.self, from: data)
            let msg = decoded?.error?.message ?? String(data: data, encoding: .utf8) ?? ""
            throw MiraAPIError.httpError(statusCode: http.statusCode, message: msg.trimmingCharacters(in: .whitespacesAndNewlines))
        }
    }
}
