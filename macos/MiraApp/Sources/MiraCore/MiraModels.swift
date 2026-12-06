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
    }

    public var isActive: Bool {
        status == "running" || status == "queued"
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

public struct OverviewResponse: Codable, Sendable, Equatable {
    public let version: String?
    public let defaultLocale: String?
    public let defaultModel: String?
    public let maxHot: Int
    public let telemetry: TelemetrySnapshot
    public let activeJobs: [ActiveJob]

    enum CodingKeys: String, CodingKey {
        case version
        case defaultLocale = "default_locale"
        case defaultModel = "default_model"
        case maxHot = "max_hot"
        case telemetry
        case activeJobs = "active_jobs"
    }
}

public struct JobsListResponse: Codable, Sendable, Equatable {
    public let active: [ActiveJob]
}

public struct VersionInfo: Codable, Sendable, Equatable {
    public let name: String
    public let version: String
    public let sloganZh: String
    public let sloganEn: String
    public let repo: String
    public let license: String

    enum CodingKeys: String, CodingKey {
        case name
        case version
        case sloganZh = "slogan_zh"
        case sloganEn = "slogan_en"
        case repo
        case license
    }

    public init(
        name: String,
        version: String,
        sloganZh: String,
        sloganEn: String,
        repo: String,
        license: String
    ) {
        self.name = name
        self.version = version
        self.sloganZh = sloganZh
        self.sloganEn = sloganEn
        self.repo = repo
        self.license = license
    }

    public static let fallback = VersionInfo(
        name: "Mira",
        version: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.1.0-alpha.2",
        sloganZh: "用爱与 Gemini 打造",
        sloganEn: "Crafted with ♥ and Gemini",
        repo: "https://github.com/Surfire/Mira",
        license: "MIT"
    )
}

public struct UpdateCheckResult: Codable, Sendable, Equatable {
    public let current: String
    public let latest: String?
    public let updateAvailable: Bool
    public let upToDate: Bool
    public let releaseUrl: String
    public let releaseNotes: String?
    public let status: String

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
