import Foundation

/// Compact loaded-model summary emitted inside `~/.local/share/mira/widget-snapshot.json`.
public struct WidgetLoadedModel: Codable, Sendable, Equatable, Identifiable {
    public let modelId: String
    public let state: String
    public let pinned: Bool
    public let inflight: Int

    public var id: String { modelId }

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case state
        case pinned
        case inflight
    }

    public init(modelId: String, state: String = "loaded", pinned: Bool = false, inflight: Int = 0) {
        self.modelId = modelId
        self.state = state
        self.pinned = pinned
        self.inflight = inflight
    }

    public var displayName: String {
        if let slash = modelId.lastIndex(of: "/") {
            return String(modelId[modelId.index(after: slash)...])
        }
        return modelId
    }
}

/// Today's media output counts emitted inside `widget-snapshot.json`.
public struct WidgetMediaCounts: Codable, Sendable, Equatable {
    public let image: Int
    public let video: Int
    public let music: Int
    public let voice: Int

    public init(image: Int = 0, video: Int = 0, music: Int = 0, voice: Int = 0) {
        self.image = image
        self.video = video
        self.music = music
        self.voice = voice
    }

    public var total: Int {
        image + video + music + voice
    }

    enum CodingKeys: String, CodingKey {
        case image
        case video
        case music
        case voice
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.image = try c.decodeIfPresent(Int.self, forKey: .image) ?? 0
        self.video = try c.decodeIfPresent(Int.self, forKey: .video) ?? 0
        self.music = try c.decodeIfPresent(Int.self, forKey: .music) ?? 0
        self.voice = try c.decodeIfPresent(Int.self, forKey: .voice) ?? 0
    }
}

/// Local-calendar "today" aggregate returned by `/api/overview`,
/// matching the exact semantics of `~/.local/share/mira/widget-snapshot.json`
/// (`tokens` excludes voice characters; optional `all_time_media_counts` and `window` are additive in Wave 2).
public struct OverviewTodayStats: Codable, Sendable, Equatable {
    public let jobs: Int
    public let tokens: Int
    public let mediaCounts: WidgetMediaCounts
    public let allTimeMediaCounts: WidgetMediaCounts?
    public let window: String?

    enum CodingKeys: String, CodingKey {
        case jobs
        case tokens
        case mediaCounts = "media_counts"
        case allTimeMediaCounts = "all_time_media_counts"
        case window
    }

    public init(
        jobs: Int = 0,
        tokens: Int = 0,
        mediaCounts: WidgetMediaCounts = WidgetMediaCounts(),
        allTimeMediaCounts: WidgetMediaCounts? = nil,
        window: String? = nil
    ) {
        self.jobs = jobs
        self.tokens = tokens
        self.mediaCounts = mediaCounts
        self.allTimeMediaCounts = allTimeMediaCounts
        self.window = window
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.jobs = try c.decodeIfPresent(Int.self, forKey: .jobs) ?? 0
        self.tokens = try c.decodeIfPresent(Int.self, forKey: .tokens) ?? 0
        self.mediaCounts = try c.decodeIfPresent(WidgetMediaCounts.self, forKey: .mediaCounts) ?? WidgetMediaCounts()
        self.allTimeMediaCounts = try c.decodeIfPresent(WidgetMediaCounts.self, forKey: .allTimeMediaCounts)
        self.window = try c.decodeIfPresent(String.self, forKey: .window)
    }
}

/// Compact job record emitted inside `widget-snapshot.json` (`recent_jobs`, top 4).
public struct WidgetRecentJob: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let modality: String
    public let node: String
    public let model: String
    public let status: String
    public let createdAt: String
    public let durationMs: Int?

    enum CodingKeys: String, CodingKey {
        case id
        case modality
        case node
        case model
        case status
        case createdAt = "created_at"
        case durationMs = "duration_ms"
    }

    public init(
        id: String,
        modality: String,
        node: String,
        model: String,
        status: String,
        createdAt: String,
        durationMs: Int? = nil
    ) {
        self.id = id
        self.modality = modality
        self.node = node
        self.model = model
        self.status = status
        self.createdAt = createdAt
        self.durationMs = durationMs
    }

    public var shortModelName: String {
        if let slash = model.lastIndex(of: "/") {
            return String(model[model.index(after: slash)...])
        }
        return model
    }

    public var nodeLabel: String {
        switch node.lowercased() {
        case "mac_local", "mac":
            return "Mac"
        case "wsl_cuda", "wsl":
            return "WSL"
        case "colab", "colab_gate":
            return "Colab"
        default:
            return node
        }
    }

    public var formattedDuration: String? {
        guard let ms = durationMs, ms >= 0 else { return nil }
        if ms < 1000 {
            return "\(ms)ms"
        }
        let secs = Double(ms) / 1000.0
        if secs < 60 {
            return String(format: "%.1fs", secs)
        }
        let mins = Int(secs) / 60
        let rem = Int(secs) % 60
        return "\(mins)m\(rem)s"
    }
}

/// Unified snapshot model shared between `~/.local/share/mira/widget-snapshot.json`,
/// `/api/overview` fallback, and macOS `WidgetKit` timelines.
public struct WidgetSnapshot: Codable, Sendable, Equatable {
    public let updatedAt: String
    public let mac: MacMemoryTelemetry
    public let wsl: WslGpuTelemetry
    public let colab: ColabTelemetry
    public let loadedModels: [WidgetLoadedModel]
    public let todayJobs: Int
    public let todayTokens: Int
    public let mediaCounts: WidgetMediaCounts
    public let allTimeMediaCounts: WidgetMediaCounts?
    public let recentJobs: [WidgetRecentJob]
    public let isOnline: Bool

    enum CodingKeys: String, CodingKey {
        case updatedAt = "updated_at"
        case mac
        case wsl
        case colab
        case loadedModels = "loaded_models"
        case todayJobs = "today_jobs"
        case todayTokens = "today_tokens"
        case mediaCounts = "media_counts"
        case allTimeMediaCounts = "all_time_media_counts"
        case recentJobs = "recent_jobs"
    }

    public init(
        updatedAt: String,
        mac: MacMemoryTelemetry,
        wsl: WslGpuTelemetry,
        colab: ColabTelemetry,
        loadedModels: [WidgetLoadedModel],
        todayJobs: Int,
        todayTokens: Int,
        mediaCounts: WidgetMediaCounts,
        allTimeMediaCounts: WidgetMediaCounts? = nil,
        recentJobs: [WidgetRecentJob],
        isOnline: Bool = true
    ) {
        self.updatedAt = updatedAt
        self.mac = mac
        self.wsl = wsl
        self.colab = colab
        self.loadedModels = loadedModels
        self.todayJobs = todayJobs
        self.todayTokens = todayTokens
        self.mediaCounts = mediaCounts
        self.allTimeMediaCounts = allTimeMediaCounts
        self.recentJobs = recentJobs
        self.isOnline = isOnline
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.updatedAt = try c.decodeIfPresent(String.self, forKey: .updatedAt) ?? ""
        self.mac = try c.decode(MacMemoryTelemetry.self, forKey: .mac)
        self.wsl = try c.decode(WslGpuTelemetry.self, forKey: .wsl)
        self.colab = try c.decode(ColabTelemetry.self, forKey: .colab)
        self.loadedModels = try c.decodeIfPresent([WidgetLoadedModel].self, forKey: .loadedModels) ?? []
        self.todayJobs = try c.decodeIfPresent(Int.self, forKey: .todayJobs) ?? 0
        self.todayTokens = try c.decodeIfPresent(Int.self, forKey: .todayTokens) ?? 0
        self.mediaCounts = try c.decodeIfPresent(WidgetMediaCounts.self, forKey: .mediaCounts) ?? WidgetMediaCounts()
        self.allTimeMediaCounts = try c.decodeIfPresent(WidgetMediaCounts.self, forKey: .allTimeMediaCounts)
        self.recentJobs = try c.decodeIfPresent([WidgetRecentJob].self, forKey: .recentJobs) ?? []
        self.isOnline = true
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(updatedAt, forKey: .updatedAt)
        try c.encode(mac, forKey: .mac)
        try c.encode(wsl, forKey: .wsl)
        try c.encode(colab, forKey: .colab)
        try c.encode(loadedModels, forKey: .loadedModels)
        try c.encode(todayJobs, forKey: .todayJobs)
        try c.encode(todayTokens, forKey: .todayTokens)
        try c.encode(mediaCounts, forKey: .mediaCounts)
        try c.encodeIfPresent(allTimeMediaCounts, forKey: .allTimeMediaCounts)
        try c.encode(recentJobs, forKey: .recentJobs)
    }

    public func markedOffline() -> WidgetSnapshot {
        WidgetSnapshot(
            updatedAt: updatedAt,
            mac: mac,
            wsl: wsl,
            colab: colab,
            loadedModels: loadedModels,
            todayJobs: todayJobs,
            todayTokens: todayTokens,
            mediaCounts: mediaCounts,
            allTimeMediaCounts: allTimeMediaCounts,
            recentJobs: recentJobs,
            isOnline: false
        )
    }

    public var updatedDate: Date? {
        Self.parseRFC3339(updatedAt)
    }

    public var formattedTokens: String {
        Self.formatCompactCount(todayTokens)
    }

    public static func formatCompactCount(_ value: Int) -> String {
        if value >= 1_000_000 {
            return String(format: "%.1fM", Double(value) / 1_000_000.0)
        }
        if value >= 1_000 {
            return String(format: "%.1fk", Double(value) / 1_000.0)
        }
        return "\(max(0, value))"
    }

    public static func parseRFC3339(_ raw: String) -> Date? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let fractional = ISO8601DateFormatter()
        fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = fractional.date(from: trimmed) {
            return date
        }
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        return plain.date(from: trimmed)
    }

    /// Losslessly converts an HTTP `/api/overview` response into a `WidgetSnapshot`.
    public static func from(overview: OverviewResponse) -> WidgetSnapshot {
        let loaded = overview.telemetry.models
            .filter(\.isLoaded)
            .map {
                WidgetLoadedModel(
                    modelId: $0.modelId,
                    state: $0.state,
                    pinned: $0.pinned,
                    inflight: $0.inflight
                )
            }

        let todayJobs: Int
        let todayTokens: Int
        let mediaCounts: WidgetMediaCounts
        let allTimeMediaCounts: WidgetMediaCounts?

        if let today = overview.today {
            // Authoritative local-calendar "today" metrics from Rust ledger.
            todayJobs = today.jobs
            todayTokens = today.tokens
            mediaCounts = today.mediaCounts
            allTimeMediaCounts = today.allTimeMediaCounts ?? overview.summary?.allTimeMediaCounts
        } else {
            // Legacy daemon fallback (pre-`today` payload): prefer explicit rolling 24h fields
            // when present, falling back to cumulative `summary` only on older daemons.
            let cumulativeFromModalities: WidgetMediaCounts? = {
                guard let modalities = overview.summary?.byModality else { return nil }
                var imageCount = 0
                var videoCount = 0
                var musicCount = 0
                var voiceCount = 0
                for item in modalities {
                    switch item.modality.lowercased() {
                    case "image":
                        imageCount += item.succeededJobs
                    case "video":
                        videoCount += item.succeededJobs
                    case "music":
                        musicCount += item.succeededJobs
                    case "tts", "asr", "voice":
                        voiceCount += item.succeededJobs
                    default:
                        break
                    }
                }
                return WidgetMediaCounts(
                    image: imageCount,
                    video: videoCount,
                    music: musicCount,
                    voice: voiceCount
                )
            }()
            todayJobs = overview.summary?.last24hJobs ?? overview.summary?.totalJobs ?? 0
            todayTokens = overview.summary?.last24hTokens ?? overview.summary?.totalCompletionTokens ?? 0
            mediaCounts = overview.summary?.last24hMediaCounts ?? cumulativeFromModalities ?? WidgetMediaCounts()
            allTimeMediaCounts = overview.summary?.allTimeMediaCounts ?? cumulativeFromModalities
        }

        let recent: [WidgetRecentJob] = (overview.recentJobs ?? []).prefix(4).map {
            WidgetRecentJob(
                id: $0.id,
                modality: $0.modality,
                node: $0.node,
                model: $0.model,
                status: $0.status,
                createdAt: $0.createdAt,
                durationMs: $0.durationMs
            )
        }

        return WidgetSnapshot(
            updatedAt: overview.telemetry.ts,
            mac: overview.telemetry.mac,
            wsl: overview.telemetry.wsl,
            colab: overview.telemetry.colab,
            loadedModels: loaded,
            todayJobs: todayJobs,
            todayTokens: todayTokens,
            mediaCounts: mediaCounts,
            allTimeMediaCounts: allTimeMediaCounts,
            recentJobs: recent,
            isOnline: true
        )
    }

    /// Preview / Widget Gallery placeholder matching real Mira editorial proportions.
    public static let placeholder = WidgetSnapshot(
        updatedAt: "2026-12-06T05:15:00Z",
        mac: MacMemoryTelemetry(
            totalGb: 128.0,
            usedGb: 58.4,
            wiredGb: 26.2,
            compressedGb: 6.1,
            freeGb: 69.6,
            thermalState: "nominal",
            memoryPressure: "normal"
        ),
        wsl: WslGpuTelemetry(
            enabled: true,
            reachable: true,
            activeJobId: nil,
            gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
            vramUsedMb: 512.0,
            vramTotalMb: 16376.0,
            gpuUtilPct: 4.0,
            tempC: 36.0,
            powerW: 11.0,
            updatedAt: "2026-12-06T05:14:55Z"
        ),
        colab: ColabTelemetry(
            enabled: true,
            state: "sleeping",
            gpuModel: "G4 → H100 → A100",
            cuBalance: 2496.5,
            cuToday: 4.6,
            profile: "minimax-h3-studio",
            detail: "stopped"
        ),
        loadedModels: [
            WidgetLoadedModel(
                modelId: "incoai/Qwen4-35B-A3B-Splash",
                state: "loaded",
                pinned: true,
                inflight: 0
            ),
        ],
        todayJobs: 24,
        todayTokens: 8420,
        mediaCounts: WidgetMediaCounts(image: 3, video: 1, music: 2, voice: 1),
        recentJobs: [
            WidgetRecentJob(
                id: "llm-preview1",
                modality: "chat",
                node: "mac_local",
                model: "incoai/Qwen4-35B-A3B-Splash",
                status: "succeeded",
                createdAt: "2026-12-06T05:12:00Z",
                durationMs: 920
            ),
            WidgetRecentJob(
                id: "mus-preview2",
                modality: "music",
                node: "mac_local",
                model: "mlx-community/MiniMax-Music3-8bit",
                status: "succeeded",
                createdAt: "2026-12-06T05:08:00Z",
                durationMs: 81400
            ),
            WidgetRecentJob(
                id: "img-preview3",
                modality: "image",
                node: "colab",
                model: "colab/minimax-h3-image",
                status: "succeeded",
                createdAt: "2026-12-06T04:55:00Z",
                durationMs: 18400
            ),
        ],
        isOnline: true
    )

    /// Graceful offline fallback when `mira serve` is stopped and no snapshot exists.
    public static let offline = WidgetSnapshot(
        updatedAt: "",
        mac: MacMemoryTelemetry(
            totalGb: 0,
            usedGb: 0,
            wiredGb: 0,
            compressedGb: 0,
            freeGb: 0,
            thermalState: "unknown",
            memoryPressure: "normal"
        ),
        wsl: WslGpuTelemetry(
            enabled: false,
            reachable: false,
            activeJobId: nil,
            gpuName: nil,
            vramUsedMb: 0,
            vramTotalMb: 0,
            gpuUtilPct: 0,
            tempC: 0,
            powerW: 0,
            updatedAt: nil
        ),
        colab: ColabTelemetry(
            enabled: false,
            state: "offline",
            gpuModel: nil,
            cuBalance: nil,
            cuToday: nil,
            profile: nil,
            detail: "daemon stopped"
        ),
        loadedModels: [],
        todayJobs: 0,
        todayTokens: 0,
        mediaCounts: WidgetMediaCounts(),
        recentJobs: [],
        isOnline: false
    )
}

/// Zero-latency local file loader for `~/.local/share/mira/widget-snapshot.json`
/// with clean fallback to `http://127.0.0.1:8003/api/overview` and graceful offline state.
public enum WidgetSnapshotLoader {
    public static func defaultSnapshotURL() -> URL {
        MiraConfig.realHomeDirectoryURL()
            .appendingPathComponent(".local", isDirectory: true)
            .appendingPathComponent("share", isDirectory: true)
            .appendingPathComponent("mira", isDirectory: true)
            .appendingPathComponent("widget-snapshot.json", isDirectory: false)
    }

    public static func decodeSnapshot(from data: Data) throws -> WidgetSnapshot {
        try JSONDecoder().decode(WidgetSnapshot.self, from: data)
    }

    public static func loadLocalFile(from url: URL? = nil) -> WidgetSnapshot? {
        let target = url ?? defaultSnapshotURL()
        guard let data = try? Data(contentsOf: target) else { return nil }
        return try? decodeSnapshot(from: data)
    }

    public static func isFresh(_ snapshot: WidgetSnapshot, now: Date = .now, maxAgeSeconds: TimeInterval = 75) -> Bool {
        guard let updated = snapshot.updatedDate else { return false }
        let age = now.timeIntervalSince(updated)
        return age >= -120 && age <= maxAgeSeconds
    }

    private static let lastActionKey = "mira.widget.lastActionTimestamp"

    public static func markActionTriggered(at date: Date = .now) {
        UserDefaults.standard.set(date.timeIntervalSince1970, forKey: lastActionKey)
    }

    public static func lastActionDate() -> Date? {
        let ts = UserDefaults.standard.double(forKey: lastActionKey)
        return ts > 0 ? Date(timeIntervalSince1970: ts) : nil
    }

    public static func clearActionTimestamp() {
        UserDefaults.standard.removeObject(forKey: lastActionKey)
    }

    /// Returns true when a user-triggered interactive widget action happened after `snapshot.updatedDate`,
    /// requiring a live `/api/overview` fetch instead of serving the older local cache file.
    public static func isSupersededByAction(_ snapshot: WidgetSnapshot?, actionDate: Date?) -> Bool {
        guard let actionDate, let updated = snapshot?.updatedDate else { return false }
        return updated < actionDate
    }

    /// Loads the best available snapshot:
    /// 1. Fresh `~/.local/share/mira/widget-snapshot.json` (zero network latency) when not bypassed or superseded by a recent widget action.
    /// 2. Live `GET /api/overview` fallback if snapshot file is missing, stale, or older than the latest user action.
    /// 3. Offline snapshot (retaining last-known telemetry marked offline if file existed).
    public static func loadLive(
        config: MiraConfig = .load(),
        snapshotURL: URL? = nil,
        now: Date = .now,
        maxLocalAgeSeconds: TimeInterval = 75,
        bypassLocalCache: Bool = false,
        actionDateOverride: Date? = nil
    ) async -> WidgetSnapshot {
        let local = loadLocalFile(from: snapshotURL)
        let actionDate = actionDateOverride ?? lastActionDate()
        let supersededByAction = isSupersededByAction(local, actionDate: actionDate)
        if !bypassLocalCache, !supersededByAction, let local, isFresh(local, now: now, maxAgeSeconds: maxLocalAgeSeconds) {
            return local
        }

        let client = MiraAPIClient(config: config)
        if let overview = try? await client.fetchOverview() {
            return WidgetSnapshot.from(overview: overview)
        }

        if let local {
            return local.markedOffline()
        }
        return .offline
    }
}
