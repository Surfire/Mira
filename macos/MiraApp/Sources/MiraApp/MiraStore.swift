import Foundation
import MiraCore
import Observation
import WidgetKit

struct StatusBanner: Equatable {
    enum Tone {
        case info
        case success
        case warning
        case error
    }

    let message: String
    let tone: Tone
    let linkURL: URL?
    let linkLabel: String?
}

@MainActor
@Observable
final class MiraStore {
    private static let showMemDefaultsKey = "io.mira.studio.showMemoryInMenuBar"

    var config: MiraConfig
    var gatewayOnline: Bool = false
    var hasCompletedInitialProbe: Bool = false
    var sseConnected: Bool = false
    var telemetry: TelemetrySnapshot?
    var maxHot: Int = 2
    var activeJobs: [ActiveJob] = []
    var versionInfo: VersionInfo = .fallback
    var updateResult: UpdateCheckResult?
    var isCheckingUpdate: Bool = false
    var isRefreshing: Bool = false
    var isStartingGateway: Bool = false
    var busyActions: Set<String> = []
    var banner: StatusBanner?
    var isPopoverVisible: Bool = false

    var showMemoryInMenuBar: Bool {
        didSet {
            UserDefaults.standard.set(showMemoryInMenuBar, forKey: Self.showMemDefaultsKey)
        }
    }

    private var client: MiraAPIClient
    private var sseTask: Task<Void, Never>?
    private var jobsPollTask: Task<Void, Never>?
    private var bannerClearTask: Task<Void, Never>?
    private var started = false

    init(config: MiraConfig = .load()) {
        self.config = config
        self.client = MiraAPIClient(config: config)
        self.showMemoryInMenuBar = UserDefaults.standard.bool(forKey: Self.showMemDefaultsKey)
    }

    var hotModelsCount: Int {
        telemetry?.models.filter(\.isLoaded).count ?? 0
    }

    var displayVersion: String {
        let raw = versionInfo.version
        return raw.hasPrefix("v") ? raw : "v\(raw)"
    }

    func start() {
        guard !started else { return }
        started = true
        startStreams()
    }

    func stop() {
        sseTask?.cancel()
        sseTask = nil
        jobsPollTask?.cancel()
        jobsPollTask = nil
        bannerClearTask?.cancel()
        bannerClearTask = nil
        started = false
    }

    func reloadConfig() {
        let updated = MiraConfig.load()
        config = updated
        client = MiraAPIClient(config: updated)
        showBanner("已重新读取配置 (\(updated.displayAddress))", tone: .info)
        restartStreams()
    }

    func onPopoverVisibilityChanged(_ visible: Bool) {
        isPopoverVisible = visible
        if visible {
            Task { await refreshOverview(quiet: true) }
        }
    }

    func refreshAll() async {
        guard !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }
        await refreshOverview(quiet: false)
        await refreshVersion()
    }

    func refreshOverview(quiet: Bool) async {
        defer { hasCompletedInitialProbe = true }
        do {
            let overview = try await client.fetchOverview()
            gatewayOnline = true
            telemetry = overview.telemetry
            maxHot = max(overview.maxHot, 1)
            activeJobs = overview.activeJobs.filter(\.isActive)
            if let v = overview.version, !v.isEmpty, versionInfo.version != v {
                versionInfo = VersionInfo(
                    name: versionInfo.name,
                    version: v,
                    sloganZh: versionInfo.sloganZh,
                    sloganEn: versionInfo.sloganEn,
                    repo: versionInfo.repo,
                    license: versionInfo.license
                )
            }
        } catch {
            let healthy = await client.isHealthy()
            gatewayOnline = healthy
            if !healthy {
                sseConnected = false
                activeJobs = []
                if !quiet {
                    showBanner("无法连接到后台网关 \(config.displayAddress)", tone: .warning)
                }
            }
        }
    }

    func refreshVersion() async {
        if let info = try? await client.fetchVersion() {
            versionInfo = info
        }
    }

    func startGateway() async {
        guard !isStartingGateway else { return }
        isStartingGateway = true
        defer { isStartingGateway = false }

        do {
            try GatewayLauncher.startDetachedGateway()
            showBanner("正在启动后台网关…", tone: .info, autoClear: false)

            // Wait up to ~6 seconds for `127.0.0.1:8003/health` to become responsive.
            for _ in 0..<15 {
                try? await Task.sleep(for: .milliseconds(400))
                if await client.isHealthy() {
                    gatewayOnline = true
                    await refreshOverview(quiet: true)
                    await refreshVersion()
                    restartStreams()
                    showBanner("后台网关已就绪 (\(config.displayAddress))", tone: .success)
                    return
                }
            }
            showBanner("已拉起网关进程，请稍候点击刷新", tone: .warning)
        } catch {
            showBanner(error.localizedDescription, tone: .error, autoClear: false)
        }
    }

    func unloadWSL() async {
        let key = "wsl-unload"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        do {
            try await client.unloadWSL()
            await refreshOverview(quiet: true)
            WidgetCenter.shared.reloadAllTimelines()
            showBanner("已释放 WSL 显存", tone: .success)
        } catch {
            showBanner("释放显存失败: \(error.localizedDescription)", tone: .error)
        }
    }

    func toggleColab() async {
        let key = "colab"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        let stopping = telemetry?.colab.isAwakeOrWaking ?? false
        do {
            if stopping {
                try await client.stopColab()
                showBanner("已发送 Colab 休眠指令", tone: .success)
            } else {
                try await client.wakeColab()
                showBanner("已触发 Colab 唤醒", tone: .success)
            }
            await refreshOverview(quiet: true)
            WidgetCenter.shared.reloadAllTimelines()
        } catch {
            let verb = stopping ? "休眠" : "唤醒"
            showBanner("Colab \(verb)失败: \(error.localizedDescription)", tone: .error)
        }
    }

    func releaseOrLoadModel(_ model: ModelStatusSnapshot) async {
        let key = "model:\(model.modelId)"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        do {
            if model.isLoaded {
                try await client.releaseModel(model.modelId)
                showBanner("已释放 \(model.displayName)", tone: .success)
            } else {
                try await client.loadModel(model.modelId)
                showBanner("已加载 \(model.displayName)", tone: .success)
            }
            await refreshOverview(quiet: true)
            WidgetCenter.shared.reloadAllTimelines()
        } catch {
            let verb = model.isLoaded ? "释放" : "加载"
            showBanner("\(verb)失败: \(error.localizedDescription)", tone: .error)
        }
    }

    func togglePinModel(_ model: ModelStatusSnapshot) async {
        let key = "pin:\(model.modelId)"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        let targetPinned = !model.pinned
        do {
            try await client.setModelPinned(model.modelId, pinned: targetPinned)
            await refreshOverview(quiet: true)
            showBanner(targetPinned ? "已常驻 \(model.displayName)" : "已取消常驻 \(model.displayName)", tone: .success)
        } catch {
            showBanner("更新常驻状态失败: \(error.localizedDescription)", tone: .error)
        }
    }

    func cancelJob(_ job: ActiveJob) async {
        let key = "job:\(job.id)"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        do {
            try await client.cancelJob(job.id)
            await refreshOverview(quiet: true)
            showBanner("已请求取消作业 \(job.shortModelName)", tone: .info)
        } catch {
            showBanner("取消作业失败: \(error.localizedDescription)", tone: .error)
        }
    }

    func checkForUpdates(force: Bool = true) async {
        guard !isCheckingUpdate else { return }
        isCheckingUpdate = true
        defer { isCheckingUpdate = false }

        do {
            let result = try await client.checkForUpdates(force: force)
            updateResult = result
            if result.updateAvailable, let latest = result.latest {
                let latestTag = latest.hasPrefix("v") ? latest : "v\(latest)"
                showBanner(
                    "发现新版本 \(latestTag)（当前 v\(result.current)）",
                    tone: .info,
                    linkURL: URL(string: result.releaseUrl),
                    linkLabel: "前往发布页",
                    autoClear: false
                )
            } else if result.upToDate || result.status == "no_releases" || result.status == "up_to_date" {
                showBanner("已是最新版本 v\(result.current)", tone: .success, autoClear: true)
            } else {
                showBanner("检查更新失败，请检查网络连接", tone: .warning, autoClear: true)
            }
        } catch {
            showBanner("检查更新失败: \(error.localizedDescription)", tone: .warning, autoClear: true)
        }
    }

    func dismissBanner() {
        bannerClearTask?.cancel()
        banner = nil
    }

    private func showBanner(
        _ message: String,
        tone: StatusBanner.Tone,
        linkURL: URL? = nil,
        linkLabel: String? = nil,
        autoClear: Bool = true
    ) {
        bannerClearTask?.cancel()
        banner = StatusBanner(message: message, tone: tone, linkURL: linkURL, linkLabel: linkLabel)
        if autoClear {
            bannerClearTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(4))
                guard !Task.isCancelled else { return }
                self?.banner = nil
            }
        }
    }

    private func restartStreams() {
        sseTask?.cancel()
        jobsPollTask?.cancel()
        startStreams()
    }

    private func startStreams() {
        let apiClient = client

        sseTask = Task { [weak self] in
            guard let self else { return }
            await self.refreshOverview(quiet: true)
            await self.refreshVersion()

            var retrySeconds: Double = 2
            while !Task.isCancelled {
                do {
                    for try await snapshot in apiClient.telemetryStream() {
                        if Task.isCancelled { break }
                        self.gatewayOnline = true
                        self.sseConnected = true
                        self.telemetry = snapshot
                        retrySeconds = 2
                    }
                } catch {
                    self.sseConnected = false
                }

                if Task.isCancelled { break }

                // Fallback poll via `/api/overview` whenever SSE disconnects or backend restarts.
                await self.refreshOverview(quiet: true)
                try? await Task.sleep(for: .seconds(retrySeconds))
                retrySeconds = min(retrySeconds * 1.5, 8)
            }
        }

        jobsPollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let interval: Duration = (self.isPopoverVisible || !self.activeJobs.isEmpty || self.telemetry?.wsl.activeJobId != nil)
                    ? .seconds(2.5)
                    : .seconds(15)
                try? await Task.sleep(for: interval)
                if Task.isCancelled { break }
                guard self.gatewayOnline else { continue }
                if let jobs = try? await apiClient.fetchActiveJobs() {
                    self.activeJobs = jobs
                }
            }
        }
    }
}
