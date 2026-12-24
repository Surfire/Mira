import AppKit
import Foundation
import MiraCore
import Observation
import WidgetKit

public struct StatusBanner: Equatable, Sendable {
    public enum Tone: Sendable {
        case info
        case success
        case warning
        case error
    }

    public let message: String
    public let hint: String?
    public let tone: Tone
    public let isRetryable: Bool
    public let linkURL: URL?
    public let linkLabel: String?

    public init(
        message: String,
        tone: Tone,
        hint: String? = nil,
        isRetryable: Bool = false,
        linkURL: URL? = nil,
        linkLabel: String? = nil
    ) {
        self.message = message
        self.hint = hint
        self.tone = tone
        self.isRetryable = isRetryable
        self.linkURL = linkURL
        self.linkLabel = linkLabel
    }
}

@MainActor
@Observable
public final class MiraStore {
    public static let showMemDefaultsKey = "io.mira.studio.showMemoryInMenuBar"
    public static let globalHotkeyDefaultsKey = "io.mira.studio.globalHotkeyEnabled"
    public static let jobNotificationsDefaultsKey = "io.mira.studio.jobNotificationsEnabled"

    public var config: MiraConfig
    public var gatewayOnline: Bool = false {
        didSet {
            if gatewayOnline && !oldValue {
                onGatewayBecameOnline?()
            }
        }
    }
    public var hasCompletedInitialProbe: Bool = false
    public var sseConnected: Bool = false
    public var telemetry: TelemetrySnapshot?
    public var maxHot: Int = 2
    public var activeJobs: [ActiveJob] = []

    /// Separated client app version (`CFBundleShortVersionString`) vs live daemon version (`/api/overview`).
    public let appVersion: String
    public var daemonVersion: String?
    public var versionInfo: VersionInfo = .fallback

    public var updateResult: UpdateCheckResult?
    public var isCheckingUpdate: Bool = false
    public var isRefreshing: Bool = false
    public var isStartingGateway: Bool = false
    public var gpuShare: Int = 100
    public private(set) var effectiveGpuShare: Int?
    // Older gateways only report a configured target.
    public private(set) var gpuShareMixed: Bool?
    public private(set) var gpuShareUpdateError: String?
    @ObservationIgnored private var gpuShareReadVersion = 0
    public var gpuShareSupported: Bool = true
    public var isUpdatingGpuShare: Bool = false
    public var busyActions: Set<String> = []
    public var banner: StatusBanner?
    public var isPopoverVisible: Bool = false

    public var showMemoryInMenuBar: Bool {
        didSet {
            UserDefaults.standard.set(showMemoryInMenuBar, forKey: Self.showMemDefaultsKey)
            if showMemoryInMenuBar {
                flushDeferredTelemetryIfNeeded()
            }
        }
    }

    public var globalHotkeyEnabled: Bool {
        didSet {
            UserDefaults.standard.set(globalHotkeyEnabled, forKey: Self.globalHotkeyDefaultsKey)
            onGlobalHotkeyPreferenceChanged?(globalHotkeyEnabled)
        }
    }

    public var jobNotificationsEnabled: Bool {
        didSet {
            UserDefaults.standard.set(jobNotificationsEnabled, forKey: Self.jobNotificationsDefaultsKey)
            if jobNotificationsEnabled {
                notificationManager.requestAuthorizationIfNeeded()
            }
        }
    }

    @ObservationIgnored var onGatewayBecameOnline: (() -> Void)?
    @ObservationIgnored public var onGlobalHotkeyPreferenceChanged: ((Bool) -> Void)?
    @ObservationIgnored public var onLocaleChanged: ((MiraLocale) -> Void)?
    @ObservationIgnored public var onJobCompleted: ((CompletedJobEvent) -> Void)?
    @ObservationIgnored public let notificationManager: JobNotificationManager

    /// Stores the latest SSE telemetry while the popover is hidden and menu bar memory % is disabled,
    /// avoiding 3s SwiftUI body & `MenuBarWindowFitter` layout churn in the background.
    @ObservationIgnored private var deferredTelemetry: TelemetrySnapshot?
    @ObservationIgnored public private(set) var wakeReconnectCount: Int = 0
    @ObservationIgnored public private(set) var consecutiveOfflineFailures: Int = 0
    @ObservationIgnored public private(set) var reconnectResetCount: Int = 0
    @ObservationIgnored private var jobTracker = JobTransitionTracker()

    @ObservationIgnored private var client: MiraAPIClient
    @ObservationIgnored private var sseTask: Task<Void, Never>?
    @ObservationIgnored private var jobsPollTask: Task<Void, Never>?
    @ObservationIgnored private var bannerClearTask: Task<Void, Never>?
    @ObservationIgnored private var bannerRetryAction: (@MainActor () async -> Void)?
    @ObservationIgnored private var wakeObserver: NSObjectProtocol?
    @ObservationIgnored private var started = false

    /// Test hooks allowing deterministic SSE stream, offline probe, and GPU share injection without live network.
    @ObservationIgnored public var telemetryStreamFactory: (() -> AsyncThrowingStream<TelemetrySnapshot, Error>)?
    @ObservationIgnored public var lightweightProbeOverride: (() async -> Bool)?
    @ObservationIgnored public var fetchGpuShareOverride: (() async throws -> GpuShareStatus)?
    @ObservationIgnored public var setGpuShareOverride: ((Int) async throws -> GpuShareUpdateResponse)?

    public init(
        config: MiraConfig = .load(),
        appVersion: String = VersionInfo.bundleAppVersion,
        notificationManager: JobNotificationManager = JobNotificationManager()
    ) {
        self.config = config
        self.appVersion = appVersion
        self.client = MiraAPIClient(config: config)
        self.notificationManager = notificationManager
        self.showMemoryInMenuBar = UserDefaults.standard.bool(forKey: Self.showMemDefaultsKey)
        if UserDefaults.standard.object(forKey: Self.globalHotkeyDefaultsKey) == nil {
            self.globalHotkeyEnabled = true
        } else {
            self.globalHotkeyEnabled = UserDefaults.standard.bool(forKey: Self.globalHotkeyDefaultsKey)
        }
        if UserDefaults.standard.object(forKey: Self.jobNotificationsDefaultsKey) == nil {
            self.jobNotificationsEnabled = true
        } else {
            self.jobNotificationsEnabled = UserDefaults.standard.bool(forKey: Self.jobNotificationsDefaultsKey)
        }
    }

    public var locale: MiraLocale {
        MiraLocale.resolve(config.defaultLocale)
    }

    public var strings: MiraStrings {
        MiraStrings(locale: locale)
    }

    public var hotModelsCount: Int {
        telemetry?.models.filter(\.isLoaded).count ?? 0
    }

    public var telemetryUpdatedDate: Date? {
        guard let ts = telemetry?.ts else { return nil }
        return WidgetSnapshot.parseRFC3339(ts)
    }

    public func isTelemetryStale(now: Date = .now, maxAgeSeconds: TimeInterval = 45) -> Bool {
        guard let updated = telemetryUpdatedDate else { return false }
        return now.timeIntervalSince(updated) > maxAgeSeconds
    }

    public var displayAppVersion: String {
        Self.formattedVersionTag(appVersion)
    }

    public var displayDaemonVersion: String? {
        guard let daemonVersion, !daemonVersion.isEmpty else { return nil }
        return Self.formattedVersionTag(daemonVersion)
    }

    /// Primary version badge shown in header (prefers client `appVersion`).
    public var displayVersion: String {
        displayAppVersion
    }

    public var hasVersionMismatch: Bool {
        guard let daemon = daemonVersion, !daemon.isEmpty else { return false }
        return Self.stripV(daemon) != Self.stripV(appVersion)
    }

    public var shouldDeferTelemetryUpdates: Bool {
        !isPopoverVisible && !showMemoryInMenuBar && telemetry != nil
    }

    public var hasDeferredTelemetry: Bool {
        deferredTelemetry != nil
    }

    public func start() {
        guard !started else { return }
        started = true
        notificationManager.configureIfSupported()
        subscribeToSystemWake()
        startStreams()
    }

    /// Computes reconnect backoff in seconds.
    /// When the gateway is offline and the popover is hidden, stretches backoff (`10 -> 20 -> 30 -> 60s`)
    /// so macOS App Nap stays idle with zero background `URLSession` churn.
    nonisolated public static func offlineBackoffSeconds(
        consecutiveFailures: Int,
        gatewayOnline: Bool,
        isPopoverVisible: Bool
    ) -> Double {
        let failures = max(1, consecutiveFailures)
        if !gatewayOnline && !isPopoverVisible {
            let schedule: [Double] = [10, 20, 30, 60]
            return schedule[min(failures - 1, schedule.count - 1)]
        }
        return min(2.0 * pow(1.5, Double(failures - 1)), 8.0)
    }

    public func stop() {
        unsubscribeFromSystemWake()
        sseTask?.cancel()
        sseTask = nil
        jobsPollTask?.cancel()
        jobsPollTask = nil
        bannerClearTask?.cancel()
        bannerClearTask = nil
        sseConnected = false
        consecutiveOfflineFailures = 0
        started = false
    }

    public func reloadConfig() {
        let oldLocale = locale
        let updated = MiraConfig.load()
        config = updated
        client = MiraAPIClient(config: updated)
        if locale != oldLocale {
            onLocaleChanged?(locale)
        }
        showBanner(strings.bannerReloadedConfig(updated.displayAddress), tone: .info)
        restartStreams()
    }

    public func setPopoverVisible(_ visible: Bool) {
        let wasVisible = isPopoverVisible
        isPopoverVisible = visible
        if visible {
            flushDeferredTelemetryIfNeeded()
            let needsImmediateReconnect = !gatewayOnline || !sseConnected || consecutiveOfflineFailures > 0
            if needsImmediateReconnect {
                consecutiveOfflineFailures = 0
                if started {
                    restartStreams()
                    return
                }
            }
            if !wasVisible {
                Task { await refreshOverview(quiet: true) }
            }
        }
    }

    public func onPopoverVisibilityChanged(_ visible: Bool) {
        setPopoverVisible(visible)
    }

    /// Called on `NSWorkspace.didWakeNotification` to cancel backoff and reconnect SSE immediately (<1s).
    public func handleSystemWake() {
        wakeReconnectCount += 1
        consecutiveOfflineFailures = 0
        sseConnected = false
        guard started else { return }
        restartStreams()
    }

    /// Applies an incoming SSE `TelemetrySnapshot`, deferring SwiftUI observation updates
    /// while the popover is hidden and menu bar memory % is disabled.
    public func applyTelemetrySnapshot(_ snapshot: TelemetrySnapshot) {
        if !gatewayOnline {
            gatewayOnline = true
        }
        if shouldDeferTelemetryUpdates {
            deferredTelemetry = snapshot
        } else {
            deferredTelemetry = nil
            telemetry = snapshot
        }
    }

    public func flushDeferredTelemetryIfNeeded() {
        if let pending = deferredTelemetry {
            deferredTelemetry = nil
            telemetry = pending
        }
    }

    /// Runs a single SSE stream pass, guaranteeing `sseConnected` resets to `false`
    /// on BOTH normal EOF (daemon restart) and thrown errors.
    public func consumeTelemetryStreamOnce(_ stream: AsyncThrowingStream<TelemetrySnapshot, Error>) async -> Bool {
        var receivedAny = false
        defer {
            if self.sseConnected {
                self.sseConnected = false
            }
        }
        do {
            for try await snapshot in stream {
                if Task.isCancelled { break }
                receivedAny = true
                if !self.sseConnected {
                    self.sseConnected = true
                }
                self.applyTelemetrySnapshot(snapshot)
            }
        } catch {
            // `defer` handles `self.sseConnected = false` unconditionally.
        }
        return receivedAny
    }

    /// Processes active/recent job updates and triggers macOS completion notifications when a tracked job finishes.
    public func processJobUpdates(active: [ActiveJob], recent: [OverviewRecentJob] = []) {
        let filteredActive = active.filter(\.isActive)
        if activeJobs != filteredActive {
            activeJobs = filteredActive
        }

        let result = jobTracker.observe(activeJobs: filteredActive, recentJobs: recent)
        if !filteredActive.isEmpty && jobNotificationsEnabled {
            notificationManager.requestAuthorizationIfNeeded()
        }

        for event in result.completed {
            emitJobCompleted(event)
        }

        if !result.disappearedIds.isEmpty {
            let apiClient = client
            let ids = result.disappearedIds
            Task { [weak self] in
                for id in ids {
                    guard let self else { return }
                    if let finished = try? await apiClient.fetchJob(id: id) {
                        if let event = self.jobTracker.resolveFetchedJob(finished) {
                            self.emitJobCompleted(event)
                        }
                    } else {
                        self.jobTracker.clearDisappeared(id)
                    }
                }
            }
        }
    }

    private func emitJobCompleted(_ event: CompletedJobEvent) {
        onJobCompleted?(event)
        if jobNotificationsEnabled {
            notificationManager.deliver(event, strings: strings)
        }
    }

    public func refreshAll() async {
        guard !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }
        await refreshOverview(quiet: false)
        await refreshVersion()
        if gatewayOnline {
            await refreshGpuShare()
        }
    }

    public func refreshOverview(quiet: Bool) async {
        defer { hasCompletedInitialProbe = true }
        do {
            let overview = try await client.fetchOverview()
            gatewayOnline = true
            deferredTelemetry = nil
            telemetry = overview.telemetry
            maxHot = max(overview.maxHot, 1)
            processJobUpdates(active: overview.activeJobs, recent: overview.recentJobs ?? [])

            if let v = overview.version, !v.isEmpty {
                daemonVersion = v
                if versionInfo.version != v {
                    versionInfo = VersionInfo(
                        name: versionInfo.name,
                        version: v,
                        sloganZh: versionInfo.sloganZh,
                        sloganEn: versionInfo.sloganEn,
                        repo: versionInfo.repo,
                        license: versionInfo.license,
                        gitCommit: versionInfo.gitCommit,
                        webHash: versionInfo.webHash,
                        buildTime: versionInfo.buildTime
                    )
                }
            }
        } catch {
            let healthy = await client.isHealthy()
            gatewayOnline = healthy
            if !healthy {
                sseConnected = false
                activeJobs = []
                jobTracker.reset()
                if !quiet {
                    showBanner(strings.bannerCannotConnect(config.displayAddress), tone: .warning)
                }
            }
        }
    }

    public func refreshVersion() async {
        if let info = try? await client.fetchVersion() {
            versionInfo = info
            daemonVersion = info.version
        }
    }

    public var displayedGpuShare: Int? {
        guard gpuShareMixed != true else { return nil }
        return effectiveGpuShare ?? (gpuShareMixed == nil ? gpuShare : nil)
    }

    public func refreshGpuShare() async {
        guard !isUpdatingGpuShare else { return }
        await readGpuShare()
    }

    private func readGpuShare() async {
        guard gatewayOnline || fetchGpuShareOverride != nil else { return }
        gpuShareReadVersion &+= 1
        let readVersion = gpuShareReadVersion
        do {
            let status: GpuShareStatus
            if let override = fetchGpuShareOverride {
                status = try await override()
            } else {
                status = try await client.fetchGpuShare()
            }
            guard readVersion == gpuShareReadVersion, status.ok else { return }
            gpuShare = MiraAPIClient.clampGpuShare(status.gpuShare)
            effectiveGpuShare = status.effectiveGpuShare
            gpuShareMixed = status.gpuShareMixed
            gpuShareSupported = true
        } catch let MiraAPIError.httpError(statusCode, _, _, _, _, _) where statusCode == 404 {
            guard readVersion == gpuShareReadVersion else { return }
            gpuShareSupported = false
            gpuShare = 100
            effectiveGpuShare = nil
            gpuShareMixed = nil
        } catch {
            // Display the last known state if the gateway becomes temporarily unreachable.
        }
    }

    public func updateGpuShare(_ target: Int) async {
        let clamped = MiraAPIClient.clampGpuShare(target)
        guard !isUpdatingGpuShare else { return }
        guard gatewayOnline || setGpuShareOverride != nil else { return }

        gpuShareReadVersion &+= 1
        gpuShareUpdateError = nil
        isUpdatingGpuShare = true
        defer { isUpdatingGpuShare = false }

        do {
            let response: GpuShareUpdateResponse
            if let override = setGpuShareOverride {
                response = try await override(clamped)
            } else {
                response = try await client.setGpuShare(clamped)
            }
            if response.ok {
                gpuShare = MiraAPIClient.clampGpuShare(response.gpuShare)
                gpuShareSupported = true
            }

            // A write can change some engines even if others fail.
            effectiveGpuShare = nil
            if gpuShareMixed != nil { gpuShareMixed = false }
            await readGpuShare()

            var errors: [String] = []
            if !response.ok || !response.failed.isEmpty {
                errors.append(strings.text(.settingsEnergyApplyFailed))
            }
            if !response.persisted {
                errors.append(strings.text(.settingsEnergySaveFailed))
            }
            if errors.isEmpty {
                showBanner(strings.bannerGpuShareUpdated(gpuShare), tone: .success)
            } else {
                showGpuShareError(errors.joined(separator: " "))
            }
        } catch let MiraAPIError.httpError(statusCode, _, _, _, _, _) where statusCode == 404 {
            gpuShareSupported = false
        } catch {
            let message = strings.bannerGpuShareFailed(localizedErrorDetail(error))
            gpuShareUpdateError = message
            showErrorBanner(
                message,
                error: error,
                retryAction: { [weak self] in
                    await self?.updateGpuShare(target)
                }
            )
            await readGpuShare()
        }
    }

    private func showGpuShareError(_ message: String) {
        gpuShareUpdateError = message
        showBanner(message, tone: .error)
    }

    public func startGateway() async {
        guard !isStartingGateway else { return }
        isStartingGateway = true
        consecutiveOfflineFailures = 0
        defer { isStartingGateway = false }

        do {
            let outcome = try GatewayLauncher.startDetachedGateway(config: config)
            if outcome == .alreadyListening, await client.isHealthy() {
                gatewayOnline = true
                await refreshOverview(quiet: true)
                await refreshVersion()
                restartStreams()
                showBanner(strings.bannerGatewayReady(config.displayAddress), tone: .success)
                return
            }

            showBanner(strings.text(.bannerStartingGateway), tone: .info, autoClear: false)

            let spawnedLog: (url: URL, offset: UInt64)? = {
                if case let .spawned(_, logURL, initialSize) = outcome {
                    return (logURL, initialSize)
                }
                return nil
            }()

            // Poll up to ~6 seconds, but fail fast if `mira.log` records an early crash.
            for attempt in 0..<24 {
                try? await Task.sleep(for: .milliseconds(250))
                if await client.isHealthy() {
                    gatewayOnline = true
                    await refreshOverview(quiet: true)
                    await refreshVersion()
                    restartStreams()
                    showBanner(strings.bannerGatewayReady(config.displayAddress), tone: .success)
                    return
                }
                if attempt >= 2, let spawnedLog,
                   let tail = GatewayLauncher.readRecentLogTail(from: spawnedLog.url, afterOffset: spawnedLog.offset),
                   let fatal = GatewayLauncher.detectFatalStartupError(in: tail)
                {
                    showBanner(strings.bannerGatewayCrash(fatal), tone: .error, autoClear: false)
                    return
                }
            }

            if let spawnedLog,
               let tail = GatewayLauncher.readRecentLogTail(from: spawnedLog.url, afterOffset: spawnedLog.offset, maxLines: 2)
            {
                showBanner(strings.bannerGatewayCrash(tail), tone: .warning, autoClear: false)
            } else {
                showBanner(strings.text(.bannerGatewayStartedWait), tone: .warning)
            }
        } catch let launchErr as GatewayLaunchError {
            showBanner(launchErr.localizedDescription(locale: locale), tone: .error, autoClear: false)
        } catch {
            showBanner(error.localizedDescription, tone: .error, autoClear: false)
        }
    }

    public func unloadWSL() async {
        let key = "wsl-unload"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        do {
            try await client.unloadWSL()
            await refreshOverview(quiet: true)
            WidgetCenter.shared.reloadAllTimelines()
            showBanner(strings.text(.bannerWSLReleased), tone: .success)
        } catch {
            showErrorBanner(
                strings.bannerWSLReleaseFailed(localizedErrorDetail(error)),
                error: error,
                retryAction: { [weak self] in
                    await self?.unloadWSL()
                }
            )
        }
    }

    public func toggleColab() async {
        let key = "colab"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        let stopping = telemetry?.colab.isAwakeOrWaking ?? false
        do {
            if stopping {
                try await client.stopColab()
                showBanner(strings.text(.bannerColabSleepSent), tone: .success)
            } else {
                try await client.wakeColab()
                showBanner(strings.text(.bannerColabWakeSent), tone: .success)
            }
            await refreshOverview(quiet: true)
            WidgetCenter.shared.reloadAllTimelines()
        } catch {
            showErrorBanner(
                strings.bannerColabFailed(stopping: stopping, detail: localizedErrorDetail(error)),
                error: error,
                retryAction: { [weak self] in
                    await self?.toggleColab()
                }
            )
        }
    }

    public func releaseOrLoadModel(_ model: ModelStatusSnapshot) async {
        let key = "model:\(model.modelId)"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        do {
            if model.isLoaded {
                try await client.releaseModel(model.modelId)
            } else {
                try await client.loadModel(model.modelId)
            }
            showBanner(strings.bannerModelActionDone(wasLoaded: model.isLoaded, name: model.displayName), tone: .success)
            await refreshOverview(quiet: true)
            WidgetCenter.shared.reloadAllTimelines()
        } catch {
            showErrorBanner(
                strings.bannerModelActionFailed(wasLoaded: model.isLoaded, detail: localizedErrorDetail(error)),
                error: error,
                retryAction: { [weak self] in
                    await self?.releaseOrLoadModel(model)
                }
            )
        }
    }

    public func togglePinModel(_ model: ModelStatusSnapshot) async {
        let key = "pin:\(model.modelId)"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        let targetPinned = !model.pinned
        do {
            try await client.setModelPinned(model.modelId, pinned: targetPinned)
            await refreshOverview(quiet: true)
            showBanner(strings.bannerModelPinChanged(pinned: targetPinned, name: model.displayName), tone: .success)
        } catch {
            showErrorBanner(
                strings.bannerModelPinFailed(localizedErrorDetail(error)),
                error: error,
                retryAction: { [weak self] in
                    await self?.togglePinModel(model)
                }
            )
        }
    }

    public func cancelJob(_ job: ActiveJob) async {
        let key = "job:\(job.id)"
        guard !busyActions.contains(key) else { return }
        busyActions.insert(key)
        defer { busyActions.remove(key) }

        do {
            try await client.cancelJob(job.id)
            await refreshOverview(quiet: true)
            showBanner(strings.bannerJobCancelRequested(job.shortModelName), tone: .info)
        } catch {
            showErrorBanner(
                strings.bannerJobCancelFailed(localizedErrorDetail(error)),
                error: error,
                retryAction: { [weak self] in
                    await self?.cancelJob(job)
                }
            )
        }
    }

    /// Checks for updates via local gateway when online, falling back directly to GitHub Releases API
    /// so update checks work cleanly even when `mira serve` is stopped.
    public func checkForUpdates(force: Bool = true) async {
        guard !isCheckingUpdate else { return }
        isCheckingUpdate = true
        defer { isCheckingUpdate = false }

        do {
            let result: UpdateCheckResult
            if gatewayOnline, let localResult = try? await client.checkForUpdates(force: force) {
                result = localResult
            } else {
                result = try await client.checkGitHubReleaseDirect(currentVersion: appVersion)
            }
            updateResult = result

            if result.updateAvailable, let latest = result.latest {
                let latestTag = Self.formattedVersionTag(latest)
                showBanner(
                    strings.bannerUpdateAvailable(latestTag: latestTag, current: appVersion),
                    tone: .info,
                    linkURL: URL(string: result.releaseUrl),
                    linkLabel: strings.text(.bannerOpenReleasePage),
                    autoClear: false
                )
            } else if result.upToDate || result.status == "no_releases" || result.status == "up_to_date" {
                showBanner(strings.bannerUpToDate(current: result.current), tone: .success, autoClear: true)
            } else {
                showBanner(strings.text(.bannerUpdateCheckFailed), tone: .warning, autoClear: true)
            }
        } catch {
            showErrorBanner(
                strings.bannerUpdateFailed(localizedErrorDetail(error)),
                error: error,
                tone: .warning,
                autoClear: true,
                retryAction: { [weak self] in
                    await self?.checkForUpdates(force: force)
                }
            )
        }
    }

    public func localizedErrorDetail(_ error: Error) -> String {
        if let apiErr = error as? MiraAPIError {
            return apiErr.localizedDescription(locale: locale)
        }
        if let launchErr = error as? GatewayLaunchError {
            return launchErr.localizedDescription(locale: locale)
        }
        return error.localizedDescription
    }

    public func showErrorBanner(
        _ message: String,
        error: Error,
        tone: StatusBanner.Tone = .error,
        autoClear: Bool = true,
        retryAction: (@MainActor () async -> Void)? = nil
    ) {
        let suggestion = (error as? LocalizedError)?.recoverySuggestion?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let hint = (suggestion?.isEmpty == false) ? suggestion : nil
        let isRetryable = retryAction != nil && ((error as? MiraAPIError)?.isRetryable ?? false)
        showBanner(
            message,
            tone: tone,
            hint: hint,
            retryAction: isRetryable ? retryAction : nil,
            autoClear: autoClear
        )
    }

    public func showBanner(
        _ message: String,
        tone: StatusBanner.Tone,
        hint: String? = nil,
        retryAction: (@MainActor () async -> Void)? = nil,
        linkURL: URL? = nil,
        linkLabel: String? = nil,
        autoClear: Bool = true
    ) {
        bannerClearTask?.cancel()
        bannerRetryAction = retryAction
        let cleanHint = hint?.trimmingCharacters(in: .whitespacesAndNewlines)
        banner = StatusBanner(
            message: message,
            tone: tone,
            hint: (cleanHint?.isEmpty == false) ? cleanHint : nil,
            isRetryable: retryAction != nil,
            linkURL: linkURL,
            linkLabel: linkLabel
        )
        if autoClear {
            let durationSeconds = (cleanHint?.isEmpty == false || retryAction != nil) ? 6 : 4
            bannerClearTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(durationSeconds))
                guard !Task.isCancelled else { return }
                self?.banner = nil
                self?.bannerRetryAction = nil
            }
        }
    }

    public func retryBannerAction() async {
        guard let action = bannerRetryAction else { return }
        dismissBanner()
        await action()
    }

    public func dismissBanner() {
        bannerClearTask?.cancel()
        bannerRetryAction = nil
        banner = nil
    }

    // MARK: - Private Lifecycle

    private func subscribeToSystemWake() {
        unsubscribeFromSystemWake()
        wakeObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleSystemWake()
            }
        }
    }

    private func unsubscribeFromSystemWake() {
        if let wakeObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(wakeObserver)
            self.wakeObserver = nil
        }
    }

    private func restartStreams() {
        consecutiveOfflineFailures = 0
        reconnectResetCount += 1
        sseTask?.cancel()
        jobsPollTask?.cancel()
        startStreams()
    }

    private func performLightweightOfflineProbe() async -> Bool {
        if let override = lightweightProbeOverride {
            return await override()
        }
        let host = config.host
        let port = config.port
        return await Task.detached(priority: .utility) {
            GatewayLauncher.isPortListening(host: host, port: port, timeoutMilliseconds: 200)
        }.value
    }

    private func startStreams() {
        let apiClient = client

        sseTask = Task { [weak self] in
            guard let self else { return }
            if self.telemetryStreamFactory != nil {
                await self.refreshOverview(quiet: true)
                if self.gatewayOnline {
                    await self.refreshVersion()
                }
            } else if await self.performLightweightOfflineProbe() {
                await self.refreshOverview(quiet: true)
                if self.gatewayOnline {
                    self.consecutiveOfflineFailures = 0
                    await self.refreshVersion()
                }
            } else {
                self.gatewayOnline = false
                self.sseConnected = false
                self.hasCompletedInitialProbe = true
            }

            while !Task.isCancelled {
                // Offline fast-path: single lightweight TCP probe with long App Nap backoff (10 -> 20 -> 30 -> 60s)
                // when popover is hidden, avoiding 3x URLSession storms every 2-8s.
                if !self.gatewayOnline && self.telemetryStreamFactory == nil {
                    self.consecutiveOfflineFailures += 1
                    let delay = Self.offlineBackoffSeconds(
                        consecutiveFailures: self.consecutiveOfflineFailures,
                        gatewayOnline: false,
                        isPopoverVisible: self.isPopoverVisible
                    )
                    try? await Task.sleep(for: .seconds(delay))
                    if Task.isCancelled { break }

                    let listening = await self.performLightweightOfflineProbe()
                    if !listening {
                        self.gatewayOnline = false
                        self.sseConnected = false
                        self.hasCompletedInitialProbe = true
                        continue
                    }

                    await self.refreshOverview(quiet: true)
                    if self.gatewayOnline {
                        self.consecutiveOfflineFailures = 0
                        await self.refreshVersion()
                    } else {
                        continue
                    }
                }

                if Task.isCancelled { break }

                let stream = self.telemetryStreamFactory?() ?? apiClient.telemetryStream()
                let receivedAny = await self.consumeTelemetryStreamOnce(stream)
                if receivedAny {
                    self.consecutiveOfflineFailures = 0
                }

                if Task.isCancelled { break }

                // Fallback poll via `/api/overview` whenever an active SSE stream disconnects or daemon restarts.
                let shouldRefreshOverview: Bool
                if self.telemetryStreamFactory != nil {
                    shouldRefreshOverview = true
                } else {
                    shouldRefreshOverview = await self.performLightweightOfflineProbe()
                }
                if shouldRefreshOverview {
                    await self.refreshOverview(quiet: true)
                } else {
                    self.gatewayOnline = false
                    self.sseConnected = false
                    self.activeJobs = []
                    self.jobTracker.reset()
                }

                if Task.isCancelled { break }

                if self.gatewayOnline {
                    self.consecutiveOfflineFailures = 0
                    let delay = Self.offlineBackoffSeconds(
                        consecutiveFailures: 1,
                        gatewayOnline: true,
                        isPopoverVisible: self.isPopoverVisible
                    )
                    try? await Task.sleep(for: .seconds(delay))
                }
            }
        }

        jobsPollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let interval: Duration
                if !self.gatewayOnline && !self.isPopoverVisible {
                    interval = .seconds(60)
                } else if self.isPopoverVisible || !self.activeJobs.isEmpty || self.telemetry?.wsl.activeJobId != nil {
                    interval = .seconds(2.5)
                } else {
                    interval = .seconds(15)
                }
                try? await Task.sleep(for: interval)
                if Task.isCancelled { break }
                guard self.gatewayOnline else { continue }
                if let response = try? await apiClient.fetchJobsList(limit: 8) {
                    self.processJobUpdates(active: response.active, recent: response.history ?? [])
                }
            }
        }
    }

    private static func stripV(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("v") || trimmed.hasPrefix("V") {
            return String(trimmed.dropFirst())
        }
        return trimmed
    }

    private static func formattedVersionTag(_ raw: String) -> String {
        let clean = stripV(raw)
        return "v\(clean)"
    }
}
