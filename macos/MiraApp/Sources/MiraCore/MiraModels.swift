import Foundation

public struct MacMemoryTelemetry: Codable, Sendable, Equatable {
    public let totalGb: Double
    public let usedGb: Double
    public let wiredGb: Double
    public let compressedGb: Double
    public let freeGb: Double
    public let thermalState: String
    public let memoryPressure: String

    enum CodingKeys: String, CodingKey {
        case totalGb = "total_gb"
        case usedGb = "used_gb"
        case wiredGb = "wired_gb"
        case compressedGb = "compressed_gb"
        case freeGb = "free_gb"
        case thermalState = "thermal_state"
        case memoryPressure = "memory_pressure"
    }

    public init(
        totalGb: Double,
        usedGb: Double,
        wiredGb: Double,
        compressedGb: Double,
        freeGb: Double,
        thermalState: String,
        memoryPressure: String
    ) {
        self.totalGb = totalGb
        self.usedGb = usedGb
        self.wiredGb = wiredGb
        self.compressedGb = compressedGb
        self.freeGb = freeGb
        self.thermalState = thermalState
        self.memoryPressure = memoryPressure
    }

    public var usedRatio: Double {
        guard totalGb > 0 else { return 0 }
        return min(max(usedGb / totalGb, 0), 1)
    }

    public var usedPercentage: Int {
        Int((usedRatio * 100).rounded())
    }
}

public struct WslGpuTelemetry: Codable, Sendable, Equatable {
    public let enabled: Bool
    public let reachable: Bool
    public let activeJobId: String?
    public let gpuName: String?
    public let vramUsedMb: Double
    public let vramTotalMb: Double
    public let gpuUtilPct: Double
    public let tempC: Double
    public let powerW: Double
    public let updatedAt: String?

    enum CodingKeys: String, CodingKey {
        case enabled
        case reachable
        case activeJobId = "active_job_id"
        case gpuName = "gpu_name"
        case vramUsedMb = "vram_used_mb"
        case vramTotalMb = "vram_total_mb"
        case gpuUtilPct = "gpu_util_pct"
        case tempC = "temp_c"
        case powerW = "power_w"
        case updatedAt = "updated_at"
    }

    public init(
        enabled: Bool,
        reachable: Bool,
        activeJobId: String?,
        gpuName: String?,
        vramUsedMb: Double,
        vramTotalMb: Double,
        gpuUtilPct: Double,
        tempC: Double,
        powerW: Double,
        updatedAt: String?
    ) {
        self.enabled = enabled
        self.reachable = reachable
        self.activeJobId = activeJobId
        self.gpuName = gpuName
        self.vramUsedMb = vramUsedMb
        self.vramTotalMb = vramTotalMb
        self.gpuUtilPct = gpuUtilPct
        self.tempC = tempC
        self.powerW = powerW
        self.updatedAt = updatedAt
    }

    public var vramRatio: Double {
        guard vramTotalMb > 0 else { return 0 }
        return min(max(vramUsedMb / vramTotalMb, 0), 1)
    }

    public var shortGpuName: String {
        guard let raw = gpuName?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return "WSL CUDA"
        }
        return raw
            .replacingOccurrences(of: "NVIDIA GeForce ", with: "")
            .replacingOccurrences(of: "NVIDIA ", with: "")
    }
}

public struct ColabTelemetry: Codable, Sendable, Equatable {
    public let enabled: Bool
    public let state: String
    public let gpuModel: String?
    public let cuBalance: Double?
    public let cuToday: Double?
    public let profile: String?
    public let detail: String?

    enum CodingKeys: String, CodingKey {
        case enabled
        case state
        case gpuModel = "gpu_model"
        case cuBalance = "cu_balance"
        case cuToday = "cu_today"
        case profile
        case detail
    }

    public init(
        enabled: Bool,
        state: String,
        gpuModel: String?,
        cuBalance: Double?,
        cuToday: Double?,
        profile: String?,
        detail: String?
    ) {
        self.enabled = enabled
        self.state = state
        self.gpuModel = gpuModel
        self.cuBalance = cuBalance
        self.cuToday = cuToday
        self.profile = profile
        self.detail = detail
    }

    public var isAwakeOrWaking: Bool {
        let s = state.lowercased()
        return s == "ready" || s == "waking" || s == "starting" || s == "busy"
    }
}

public struct ModelStatusSnapshot: Codable, Sendable, Equatable, Identifiable {
    public let modelId: String
    public let port: Int
    public let service: String
    public let family: String
    public let maxMemory: String?
    public let state: String
    public let pinned: Bool
    public let inflight: Int
    public let thermalState: String?
    public let memoryPressure: String?
    public let activeRequests: Int?

    public var id: String { modelId }

    public init(
        modelId: String,
        port: Int = 8007,
        service: String = "splash",
        family: String = "",
        maxMemory: String? = nil,
        state: String = "loaded",
        pinned: Bool = false,
        inflight: Int = 0,
        thermalState: String? = nil,
        memoryPressure: String? = nil,
        activeRequests: Int? = nil
    ) {
        self.modelId = modelId
        self.port = port
        self.service = service
        self.family = family
        self.maxMemory = maxMemory
        self.state = state
        self.pinned = pinned
        self.inflight = inflight
        self.thermalState = thermalState
        self.memoryPressure = memoryPressure
        self.activeRequests = activeRequests
    }

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case port
        case service
        case family
        case maxMemory = "max_memory"
        case state
        case pinned
        case inflight
        case thermalState = "thermal_state"
        case memoryPressure = "memory_pressure"
        case activeRequests = "active_requests"
    }

    public var isLoaded: Bool {
        let s = state.lowercased()
        return s == "loaded" || s == "loading" || s == "warm"
    }

    public var displayName: String {
        if let slash = modelId.lastIndex(of: "/") {
            return String(modelId[modelId.index(after: slash)...])
        }
        return modelId
    }
}

public struct TelemetrySnapshot: Codable, Sendable, Equatable {
    public let ts: String
    public let mac: MacMemoryTelemetry
    public let models: [ModelStatusSnapshot]
    public let wsl: WslGpuTelemetry
    public let colab: ColabTelemetry

    public init(
        ts: String,
        mac: MacMemoryTelemetry,
        models: [ModelStatusSnapshot],
        wsl: WslGpuTelemetry,
        colab: ColabTelemetry
    ) {
        self.ts = ts
        self.mac = mac
        self.models = models
        self.wsl = wsl
        self.colab = colab
    }
}

public struct ActiveJob: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let modality: String
    public let node: String
    public let model: String
    public let status: String
    public let createdAt: String
    public let finishedAt: String?
    public let progressPct: Double?
    public let stepInfo: String?
    public let error: String?
    public let cleanupState: String?
    public let deliveryState: String?
    public let fetchRetryable: Bool?

    public init(
        id: String,
        modality: String,
        node: String,
        model: String,
        status: String,
        createdAt: String = "",
        finishedAt: String? = nil,
        progressPct: Double? = nil,
        stepInfo: String? = nil,
        error: String? = nil,
        cleanupState: String? = nil,
        deliveryState: String? = nil,
        fetchRetryable: Bool? = nil
    ) {
        self.id = id
        self.modality = modality
        self.node = node
        self.model = model
        self.status = status
        self.createdAt = createdAt
        self.finishedAt = finishedAt
        self.progressPct = progressPct
        self.stepInfo = stepInfo
        self.error = error
        self.cleanupState = cleanupState
        self.deliveryState = deliveryState
        self.fetchRetryable = fetchRetryable
    }

    enum CodingKeys: String, CodingKey {
        case id
        case modality
        case node
        case model
        case status
        case createdAt = "created_at"
        case finishedAt = "finished_at"
        case progressPct = "progress_pct"
        case stepInfo = "step_info"
        case error
        case cleanupState = "cleanup_state"
        case deliveryState = "delivery_state"
        case fetchRetryable = "fetch_retryable"
    }

    public var isActive: Bool {
        let s = status.lowercased()
        return s == "running" || s == "queued" || s == "paused" || s == "cancelling"
    }

    public var isPaused: Bool {
        status.lowercased() == "paused"
    }

    public var isCancelling: Bool {
        status.lowercased() == "cancelling"
    }

    public var normalizedProgress: Double {
        let raw = progressPct ?? 0
        return min(max(raw / 100.0, 0), 1)
    }

    public var shortModelName: String {
        if let slash = model.lastIndex(of: "/") {
            return String(model[model.index(after: slash)...])
        }
        return model
    }
}

public struct OverviewModalityStats: Codable, Sendable, Equatable {
    public let modality: String
    public let totalJobs: Int
    public let succeededJobs: Int
    public let totalCompletionTokens: Int?
    public let totalDurationMs: Int?
    public let totalGpuSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case modality
        case totalJobs = "total_jobs"
        case succeededJobs = "succeeded_jobs"
        case totalCompletionTokens = "total_completion_tokens"
        case totalDurationMs = "total_duration_ms"
        case totalGpuSeconds = "total_gpu_seconds"
    }
}

public struct OverviewSummary: Codable, Sendable, Equatable {
    public let totalJobs: Int?
    public let last24hJobs: Int?
    public let totalCompletionTokens: Int?
    public let totalGpuSeconds: Double?
    public let avgTokPerSec: Double?
    public let avgTtftMs: Double?
    public let byModality: [OverviewModalityStats]?
    public let last24hTokens: Int?
    public let last24hMediaCounts: WidgetMediaCounts?
    public let allTimeMediaCounts: WidgetMediaCounts?
    public let totalVoiceChars: Int?
    public let todayVoiceChars: Int?

    enum CodingKeys: String, CodingKey {
        case totalJobs = "total_jobs"
        case last24hJobs = "last_24h_jobs"
        case totalCompletionTokens = "total_completion_tokens"
        case totalGpuSeconds = "total_gpu_seconds"
        case avgTokPerSec = "avg_tok_per_sec"
        case avgTtftMs = "avg_ttft_ms"
        case byModality = "by_modality"
        case last24hTokens = "last_24h_tokens"
        case last24hMediaCounts = "last_24h_media_counts"
        case allTimeMediaCounts = "all_time_media_counts"
        case totalVoiceChars = "total_voice_chars"
        case todayVoiceChars = "today_voice_chars"
    }
}

public struct OverviewRecentJob: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let modality: String
    public let node: String
    public let model: String
    public let status: String
    public let createdAt: String
    public let durationMs: Int?
    public let error: String?
    public let deliveryState: String?
    public let fetchRetryable: Bool?

    public init(
        id: String,
        modality: String,
        node: String,
        model: String,
        status: String,
        createdAt: String = "",
        durationMs: Int? = nil,
        error: String? = nil,
        deliveryState: String? = nil,
        fetchRetryable: Bool? = nil
    ) {
        self.id = id
        self.modality = modality
        self.node = node
        self.model = model
        self.status = status
        self.createdAt = createdAt
        self.durationMs = durationMs
        self.error = error
        self.deliveryState = deliveryState
        self.fetchRetryable = fetchRetryable
    }

    enum CodingKeys: String, CodingKey {
        case id
        case modality
        case node
        case model
        case status
        case createdAt = "created_at"
        case durationMs = "duration_ms"
        case error
        case deliveryState = "delivery_state"
        case fetchRetryable = "fetch_retryable"
    }
}

public struct OverviewResponse: Codable, Sendable, Equatable {
    public let version: String?
    public let defaultLocale: String?
    public let defaultModel: String?
    public let maxHot: Int
    public let telemetry: TelemetrySnapshot
    public let activeJobs: [ActiveJob]
    public let recentJobs: [OverviewRecentJob]?
    public let summary: OverviewSummary?
    public let today: OverviewTodayStats?

    enum CodingKeys: String, CodingKey {
        case version
        case defaultLocale = "default_locale"
        case defaultModel = "default_model"
        case maxHot = "max_hot"
        case telemetry
        case activeJobs = "active_jobs"
        case recentJobs = "recent_jobs"
        case summary
        case today
    }
}

public struct JobsListResponse: Codable, Sendable, Equatable {
    public let active: [ActiveJob]
    public let history: [OverviewRecentJob]?

    public init(active: [ActiveJob], history: [OverviewRecentJob]? = nil) {
        self.active = active
        self.history = history
    }
}

public struct VersionInfo: Codable, Sendable, Equatable {
    public let name: String
    public let version: String
    public let sloganZh: String
    public let sloganEn: String
    public let repo: String
    public let license: String
    public let gitCommit: String?
    public let webHash: String?
    public let buildTime: String?

    enum CodingKeys: String, CodingKey {
        case name
        case version
        case sloganZh = "slogan_zh"
        case sloganEn = "slogan_en"
        case repo
        case license
        case gitCommit = "git_commit"
        case webHash = "web_hash"
        case buildTime = "build_time"
    }

    public init(
        name: String,
        version: String,
        sloganZh: String,
        sloganEn: String,
        repo: String,
        license: String,
        gitCommit: String? = nil,
        webHash: String? = nil,
        buildTime: String? = nil
    ) {
        self.name = name
        self.version = version
        self.sloganZh = sloganZh
        self.sloganEn = sloganEn
        self.repo = repo
        self.license = license
        self.gitCommit = gitCommit
        self.webHash = webHash
        self.buildTime = buildTime
    }

    public static var bundleAppVersion: String {
        (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .nonEmpty ?? "0.2.2"
    }

    public static let fallback = VersionInfo(
        name: "Mira",
        version: bundleAppVersion,
        sloganZh: "用爱与 Gemini 打造",
        sloganEn: "Crafted with ♥ and Gemini",
        repo: "https://github.com/Surfire/Mira",
        license: "MIT"
    )
}

private extension String {
    var nonEmpty: String? { isEmpty ? nil : self }
}

public struct UpdateCheckResult: Codable, Sendable, Equatable {
    public let current: String
    public let latest: String?
    public let updateAvailable: Bool
    public let upToDate: Bool
    public let releaseUrl: String
    public let releaseNotes: String?
    public let status: String

    public init(
        current: String,
        latest: String?,
        updateAvailable: Bool,
        upToDate: Bool,
        releaseUrl: String,
        releaseNotes: String?,
        status: String
    ) {
        self.current = current
        self.latest = latest
        self.updateAvailable = updateAvailable
        self.upToDate = upToDate
        self.releaseUrl = releaseUrl
        self.releaseNotes = releaseNotes
        self.status = status
    }

    enum CodingKeys: String, CodingKey {
        case current
        case latest
        case updateAvailable = "update_available"
        case upToDate = "up_to_date"
        case releaseUrl = "release_url"
        case releaseNotes = "release_notes"
        case status
    }
}

public enum MiraSSEParser {
    /// Extracts a `TelemetrySnapshot` JSON payload from a single SSE `data:` line.
    public static func decodeTelemetryLine(_ line: String) -> TelemetrySnapshot? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("data:") else { return nil }
        let payload = trimmed.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
        guard payload.hasPrefix("{"), let data = payload.data(using: .utf8) else {
            return nil
        }
        return try? JSONDecoder().decode(TelemetrySnapshot.self, from: data)
    }
}
