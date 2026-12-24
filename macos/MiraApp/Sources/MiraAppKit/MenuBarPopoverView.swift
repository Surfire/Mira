import AppKit
import MiraCore
import SwiftUI
import UniformTypeIdentifiers

public struct MenuBarPopoverView: View {
    @Environment(\.colorScheme) private var colorScheme
    public var store: MiraStore
    public var onOpenStudio: () -> Void
    public var onOpenAbout: () -> Void
    public var onOpenSettings: () -> Void
    public var onQuitApp: () -> Void
    public var onDropFiles: (@MainActor @Sendable ([URL]) -> Void)?

    public init(
        store: MiraStore,
        onOpenStudio: @escaping () -> Void,
        onOpenAbout: @escaping () -> Void,
        onOpenSettings: @escaping () -> Void,
        onQuitApp: @escaping () -> Void,
        onDropFiles: (@MainActor @Sendable ([URL]) -> Void)? = nil
    ) {
        self.store = store
        self.onOpenStudio = onOpenStudio
        self.onOpenAbout = onOpenAbout
        self.onOpenSettings = onOpenSettings
        self.onQuitApp = onQuitApp
        self.onDropFiles = onDropFiles
    }

    private var palette: MiraPalette {
        MiraPalette(scheme: colorScheme)
    }

    private var strings: MiraStrings {
        store.strings
    }

    private var isOnline: Bool {
        store.gatewayOnline
    }

    @State private var measuredHeight: CGFloat = 0
    @State private var isDropTargeted: Bool = false

    public var body: some View {
        VStack(spacing: 0) {
            headerSection

            Divider()
                .overlay(palette.hairline)

            VStack(spacing: 10) {
                if store.hasCompletedInitialProbe && !isOnline {
                    offlineBanner
                }

                if let banner = store.banner {
                    inlineBannerView(banner)
                }

                computeNodesSection
                    .opacity(isOnline ? 1.0 : 0.55)
                    .disabled(!isOnline)

                hotModelsSection
                    .opacity(isOnline ? 1.0 : 0.55)
                    .disabled(!isOnline)

                if !store.activeJobs.isEmpty {
                    activeJobsSection
                }
            }
            .padding(12)
            .background(palette.canvasBg)

            Divider()
                .overlay(palette.hairline)

            footerSection
        }
        .frame(width: 340)
        .fixedSize(horizontal: false, vertical: true)
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(palette.amber, style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                    .background(palette.amberSoft.opacity(0.65), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        Label(strings.text(.dropFileHint), systemImage: "tray.and.arrow.down.fill")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(palette.inkPrimary)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .background(palette.surfaceBg, in: Capsule())
                    )
                    .padding(6)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDroppedProviders(providers)
        }
        .background(
            GeometryReader { proxy in
                Color.clear
                    .onAppear {
                        measuredHeight = proxy.size.height
                    }
                    .onChange(of: proxy.size.height) { _, newHeight in
                        measuredHeight = newHeight
                    }
            }
        )
        .background(MenuBarWindowFitter(targetWidth: 340, targetHeight: measuredHeight))
        .background(palette.sidebarBg.ignoresSafeArea())
        .onAppear {
            store.onPopoverVisibilityChanged(true)
        }
        .onDisappear {
            store.onPopoverVisibilityChanged(false)
        }
    }

    private func handleDroppedProviders(_ providers: [NSItemProvider]) -> Bool {
        guard let onDropFiles, !providers.isEmpty else { return false }
        let fileProviders = providers.filter { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }
        guard !fileProviders.isEmpty else { return false }

        for provider in fileProviders {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                let resolvedURL: URL? = {
                    if let data = item as? Data {
                        return URL(dataRepresentation: data, relativeTo: nil)
                    }
                    if let url = item as? URL {
                        return url
                    }
                    return nil
                }()
                if let url = resolvedURL {
                    Task { @MainActor in
                        onDropFiles([url])
                    }
                }
            }
        }
        return true
    }

    // MARK: - Header

    private var headerSection: some View {
        HStack(spacing: 8) {
            MiraEmblemView(size: 24)

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 6) {
                    Text("Mira")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundStyle(palette.inkPrimary)

                    Text(store.displayVersion)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(palette.inkSecondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(palette.wellBg, in: Capsule())
                }

                HStack(spacing: 5) {
                    Circle()
                        .fill(isOnline ? palette.green : palette.red)
                        .frame(width: 6, height: 6)

                    Text(store.config.displayAddress)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(palette.inkTertiary)

                    Text("·")
                        .foregroundStyle(palette.inkTertiary)

                    let isStale = isOnline && store.isTelemetryStale()
                    Text(
                        !isOnline
                            ? strings.text(.statusOffline)
                            : (isStale ? strings.text(.statusStale) : (store.sseConnected ? strings.text(.statusLive) : strings.text(.statusOnline)))
                    )
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(!isOnline ? palette.red : (isStale ? palette.amber : palette.green))

                    if (!isOnline || isStale), let updated = store.telemetryUpdatedDate {
                        Text(updated, format: .dateTime.hour(.twoDigits(amPM: .omitted)).minute(.twoDigits))
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.inkTertiary)
                    }
                }
            }

            Spacer(minLength: 4)

            Button {
                Task { await store.refreshAll() }
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)
                    .frame(width: 24, height: 24)
                    .background(palette.wellBg, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            .buttonStyle(.plain)
            .disabled(store.isRefreshing)
            .help(strings.text(.refreshTooltip))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(palette.sidebarBg)
    }

    private var offlineBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "bolt.slash.fill")
                .font(.system(size: 12))
                .foregroundStyle(palette.amber)

            VStack(alignment: .leading, spacing: 1) {
                Text(strings.text(.gatewayStoppedTitle))
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                Text(strings.listeningAddress(store.config.displayAddress))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
                if let updated = store.telemetryUpdatedDate {
                    Text(strings.lastUpdatedAt(updated.formatted(.dateTime.hour(.twoDigits(amPM: .omitted)).minute(.twoDigits))))
                        .font(.system(size: 9.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(palette.inkTertiary)
                }
            }

            Spacer(minLength: 4)

            Button {
                Task { await store.startGateway() }
            } label: {
                if store.isStartingGateway {
                    ProgressView()
                        .controlSize(.small)
                        .frame(width: 78, height: 22)
                } else {
                    Text(strings.text(.startGatewayButton))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(palette.ctaBg, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
            }
            .buttonStyle(.plain)
            .disabled(store.isStartingGateway)
        }
        .padding(9)
        .background(palette.amberSoft, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .strokeBorder(palette.amber.opacity(0.28), lineWidth: 1)
        )
    }

    private func inlineBannerView(_ banner: StatusBanner) -> some View {
        let fg: Color = switch banner.tone {
        case .success: palette.green
        case .warning: palette.amber
        case .error: palette.red
        case .info: palette.amber
        }
        let bg: Color = switch banner.tone {
        case .success: palette.greenSoft
        case .warning: palette.amberSoft
        case .error: palette.redSoft
        case .info: palette.amberSoft
        }
        let icon: String = switch banner.tone {
        case .success: "checkmark.circle.fill"
        case .warning: "exclamationmark.triangle.fill"
        case .error: "xmark.circle.fill"
        case .info: "sparkles"
        }

        return HStack(alignment: banner.hint == nil ? .center : .top, spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 11))
                .foregroundStyle(fg)
                .padding(.top, banner.hint == nil ? 0 : 1)

            VStack(alignment: .leading, spacing: 2) {
                Text(banner.message)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(palette.inkPrimary)
                    .lineLimit(2)

                if let hint = banner.hint, !hint.isEmpty {
                    Text(hint)
                        .font(.system(size: 10))
                        .foregroundStyle(palette.inkSecondary)
                        .lineLimit(2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            if banner.isRetryable {
                Button(strings.text(.bannerRetry)) {
                    Task { await store.retryBannerAction() }
                }
                .buttonStyle(.plain)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(fg)
            }

            if let url = banner.linkURL, let label = banner.linkLabel {
                Button(label) {
                    NSWorkspace.shared.open(url)
                }
                .buttonStyle(.plain)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(palette.amber)
            }

            Button {
                store.dismissBanner()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(palette.inkTertiary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(bg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    // MARK: - 3 Compute Nodes

    private var computeNodesSection: some View {
        VStack(alignment: .leading, spacing: 7) {
            sectionHeader(title: strings.text(.sectionComputeNodes), trailing: nil)

            macNodeCard
            wslNodeCard
            colabNodeCard
        }
    }

    private var macNodeCard: some View {
        let mac = store.telemetry?.mac
        let used = mac?.usedGb ?? 0
        let total = mac?.totalGb ?? 0
        let ratio = isOnline ? (mac?.usedRatio ?? 0) : 0
        let thermal: (text: String, color: Color, bg: Color) = isOnline
            ? thermalLabel(mac?.thermalState ?? "nominal")
            : (text: strings.text(.statusOffline), color: palette.inkTertiary, bg: palette.wellBg)
        let barColor = !isOnline ? palette.inkTertiary : (ratio > 0.88 ? palette.red : palette.amber)

        return nodeCardContainer {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: "laptopcomputer")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(isOnline ? palette.amber : palette.inkTertiary)

                    Text("Apple Silicon Mac")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(palette.inkPrimary)

                    Spacer(minLength: 4)

                    statusPill(
                        text: thermal.text,
                        fg: thermal.color,
                        bg: thermal.bg
                    )
                }

                MiraProgressBar(ratio: ratio, tint: barColor, track: palette.wellBg, height: 5)

                HStack {
                    Text(isOnline && total > 0 ? String(format: "%.1f / %.0f GB", used, total) : strings.text(.waitingTelemetry))
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(palette.inkPrimary)

                    Spacer()

                    if isOnline, let mac, total > 0 {
                        Text(strings.macFreeWired(freeGb: mac.freeGb, wiredGb: mac.wiredGb))
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.inkTertiary)
                    }
                }
            }
        }
    }

    private var wslNodeCard: some View {
        let wsl = store.telemetry?.wsl
        let enabled = wsl?.enabled ?? false
        let reachable = isOnline && (wsl?.reachable ?? false)
        let busy = store.busyActions.contains("wsl-unload")

        return nodeCardContainer {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: "cpu")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(reachable ? palette.green : palette.inkTertiary)

                    Text(wsl?.shortGpuName ?? "WSL CUDA")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(palette.inkPrimary)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if isOnline && enabled && reachable {
                        compactActionButton(
                            title: strings.text(.wslReleaseVRAM),
                            isBusy: busy,
                            accent: false
                        ) {
                            Task { await store.unloadWSL() }
                        }
                    } else {
                        statusPill(
                            text: enabled ? strings.text(.statusOffline) : strings.text(.wslDisabled),
                            fg: palette.inkTertiary,
                            bg: palette.wellBg
                        )
                    }
                }

                if let wsl, isOnline && enabled && reachable && wsl.vramTotalMb > 0 {
                    MiraProgressBar(
                        ratio: wsl.vramRatio,
                        tint: wsl.vramRatio > 0.88 ? palette.red : palette.green,
                        track: palette.wellBg,
                        height: 5
                    )

                    HStack {
                        Text(formatVRAM(usedMb: wsl.vramUsedMb, totalMb: wsl.vramTotalMb))
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.inkPrimary)

                        Spacer()

                        Text(String(format: "%.0f°C · %.0fW · %.0f%%", wsl.tempC, wsl.powerW, wsl.gpuUtilPct))
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.inkTertiary)
                    }
                } else {
                    Text(enabled ? strings.text(.wslStandbyHint) : strings.text(.wslNotEnabledHint))
                        .font(.system(size: 10.5))
                        .foregroundStyle(palette.inkTertiary)
                }
            }
        }
    }

    private var colabNodeCard: some View {
        let colab = store.telemetry?.colab
        let enabled = colab?.enabled ?? false
        let state = isOnline ? (colab?.state ?? (enabled ? "sleeping" : "disabled")) : "offline"
        let isAwake = isOnline && (colab?.isAwakeOrWaking ?? false)
        let busy = store.busyActions.contains("colab")
        let badge = colabStateLabel(state)

        return nodeCardContainer {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: "cloud.bolt.fill")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(isAwake ? palette.amber : palette.inkTertiary)

                    Text("Colab Elastic")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(palette.inkPrimary)

                    statusPill(text: badge.text, fg: badge.color, bg: badge.bg)

                    Spacer(minLength: 4)

                    if isOnline && enabled {
                        compactActionButton(
                            title: isAwake ? strings.text(.colabSleep) : strings.text(.colabWake),
                            isBusy: busy,
                            accent: !isAwake
                        ) {
                            Task { await store.toggleColab() }
                        }
                    }
                }

                HStack(spacing: 6) {
                    if let chain = colab?.gpuModel, !chain.isEmpty {
                        Text(chain)
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(palette.inkSecondary)
                            .lineLimit(1)
                    } else {
                        Text(enabled ? strings.text(.colabElasticHint) : strings.text(.colabNotEnabled))
                            .font(.system(size: 10.5))
                            .foregroundStyle(palette.inkTertiary)
                    }

                    Spacer(minLength: 4)

                    if let balance = colab?.cuBalance {
                        HStack(spacing: 4) {
                            Text(String(format: "%.1f CU", balance))
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(isOnline ? palette.amber : palette.inkTertiary)

                            if let today = colab?.cuToday, today > 0.01 {
                                Text(strings.colabToday(today))
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(palette.inkTertiary)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Hot Splash Models (Scroll-capped so many models never overflow notched screens)

    private var hotModelsSection: some View {
        let models = store.telemetry?.models ?? []

        return VStack(alignment: .leading, spacing: 6) {
            sectionHeader(
                title: strings.text(.sectionHotModels),
                trailing: strings.hotCount(isOnline ? store.hotModelsCount : 0, maxHot: store.maxHot)
            )

            if models.isEmpty {
                nodeCardContainer {
                    Text(isOnline ? strings.text(.noLocalModels) : strings.text(.gatewayOfflineLabel))
                        .font(.system(size: 11))
                        .foregroundStyle(palette.inkTertiary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else if models.count > 3 {
                ScrollView(.vertical, showsIndicators: true) {
                    VStack(spacing: 5) {
                        ForEach(models) { model in
                            modelRow(model)
                        }
                    }
                }
                .frame(maxHeight: 168)
            } else {
                VStack(spacing: 5) {
                    ForEach(models) { model in
                        modelRow(model)
                    }
                }
            }
        }
    }

    private func modelRow(_ model: ModelStatusSnapshot) -> some View {
        let isActionBusy = store.busyActions.contains("model:\(model.modelId)")
        let isPinBusy = store.busyActions.contains("pin:\(model.modelId)")

        return HStack(spacing: 6) {
            Circle()
                .fill((isOnline && model.isLoaded) ? palette.green : palette.inkTertiary.opacity(0.45))
                .frame(width: 6.5, height: 6.5)

            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 4) {
                    Text(model.displayName)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(palette.inkPrimary)
                        .lineLimit(1)
                        .truncationMode(.middle)

                    if model.pinned {
                        Image(systemName: "pin.fill")
                            .font(.system(size: 8.5))
                            .foregroundStyle(isOnline ? palette.amber : palette.inkTertiary)
                    }
                }

                Text(modelSubtitle(model))
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
            }
            .help(model.modelId)

            Spacer(minLength: 4)

            compactActionButton(
                title: model.isLoaded ? strings.text(.modelRelease) : strings.text(.modelLoad),
                isBusy: isActionBusy,
                accent: false
            ) {
                Task { await store.releaseOrLoadModel(model) }
            }
            .disabled(!isOnline || model.inflight > 0)
            .help(model.inflight > 0 ? strings.text(.modelInflightHelp) : (model.isLoaded ? strings.text(.modelReleaseHelp) : strings.text(.modelLoadHelp)))

            compactActionButton(
                title: model.pinned ? strings.text(.modelPinned) : strings.text(.modelPin),
                isBusy: isPinBusy,
                accent: isOnline && model.pinned
            ) {
                Task { await store.togglePinModel(model) }
            }
            .disabled(!isOnline)
            .help(model.pinned ? strings.text(.modelUnpinHelp) : strings.text(.modelPinHelp))
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6.5)
        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
        )
    }

    // MARK: - Active Jobs

    private var activeJobsSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionHeader(
                title: strings.text(.sectionActiveJobs),
                trailing: strings.activeJobsCount(store.activeJobs.count)
            )

            VStack(spacing: 6) {
                ForEach(store.activeJobs) { job in
                    activeJobRow(job)
                }
            }
        }
    }

    private func activeJobRow(_ job: ActiveJob) -> some View {
        let busy = store.busyActions.contains("job:\(job.id)")

        return nodeCardContainer {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Image(systemName: modalityIcon(job.modality))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.amber)

                    Text(job.shortModelName)
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(palette.inkPrimary)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if let pct = job.progressPct {
                        Text(String(format: "%.0f%%", pct))
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.amber)
                    }

                    compactActionButton(
                        title: job.isCancelling ? strings.text(.jobCancelling) : strings.text(.jobCancel),
                        isBusy: busy,
                        accent: false
                    ) {
                        Task { await store.cancelJob(job) }
                    }
                    .disabled(job.isCancelling)
                }

                MiraProgressBar(ratio: job.normalizedProgress, tint: palette.amber, track: palette.wellBg, height: 5)

                if let step = job.isPaused ? strings.text(.jobPaused) : job.stepInfo, !step.isEmpty {
                    Text(step)
                        .font(.system(size: 10))
                        .foregroundStyle(palette.inkTertiary)
                        .lineLimit(1)
                }
            }
        }
    }

    // MARK: - Footer

    private var footerSection: some View {
        VStack(spacing: 8) {
            Button(action: onOpenStudio) {
                HStack(spacing: 6) {
                    Image(systemName: "macwindow")
                        .font(.system(size: 12, weight: .semibold))
                    Text(strings.text(.openDesktopStudio))
                        .font(.system(size: 12.5, weight: .semibold))
                }
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 8)
                .background(palette.ctaBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .buttonStyle(.plain)

            HStack(spacing: 6) {
                secondaryFooterButton(title: strings.text(.openInBrowser), icon: "safari") {
                    NSWorkspace.shared.open(store.config.baseURL)
                }

                secondaryFooterButton(
                    title: store.isCheckingUpdate ? strings.text(.checkingUpdates) : strings.text(.checkForUpdates),
                    icon: "arrow.triangle.2.circlepath"
                ) {
                    Task { await store.checkForUpdates(force: true) }
                }
                .disabled(store.isCheckingUpdate)

                secondaryFooterButton(title: strings.text(.aboutMira), icon: "info.circle") {
                    onOpenAbout()
                }
            }

            Divider()
                .overlay(palette.hairline)

            HStack {
                Button(action: onOpenSettings) {
                    Label(strings.text(.settings), systemImage: "gearshape")
                        .font(.system(size: 11))
                        .foregroundStyle(palette.inkSecondary)
                }
                .buttonStyle(.plain)

                Spacer()

                Button(action: onQuitApp) {
                    Label(strings.text(.quitMira), systemImage: "power")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(palette.inkSecondary)
                }
                .buttonStyle(.plain)
                .help(strings.text(.quitMiraHelp))
            }
            .padding(.top, 1)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(palette.sidebarBg)
    }

    // MARK: - Reusable Editorial Primitives

    private func sectionHeader(title: String, trailing: String?) -> some View {
        HStack {
            Text(title)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(palette.inkTertiary)
            Spacer()
            if let trailing {
                Text(trailing)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
            }
        }
        .padding(.horizontal, 2)
    }

    private func nodeCardContainer<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        content()
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(palette.surfaceBorder, lineWidth: 1)
            )
    }

    private func statusPill(text: String, fg: Color, bg: Color) -> some View {
        Text(text)
            .font(.system(size: 9.5, weight: .semibold))
            .foregroundStyle(fg)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(bg, in: Capsule())
    }

    private func compactActionButton(
        title: String,
        isBusy: Bool,
        accent: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Group {
                if isBusy {
                    ProgressView()
                        .controlSize(.mini)
                        .frame(width: 28, height: 14)
                } else {
                    Text(title)
                        .font(.system(size: 10, weight: .semibold))
                }
            }
            .foregroundStyle(accent ? palette.amber : palette.inkPrimary)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(
                accent ? palette.amberSoft : palette.wellBg,
                in: RoundedRectangle(cornerRadius: 6, style: .continuous)
            )
        }
        .buttonStyle(.plain)
        .disabled(isBusy)
    }

    private func secondaryFooterButton(
        title: String,
        icon: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(spacing: 3) {
                Image(systemName: icon)
                    .font(.system(size: 11.5, weight: .medium))
                Text(title)
                    .font(.system(size: 10, weight: .medium))
                    .lineLimit(1)
            }
            .foregroundStyle(palette.inkSecondary)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 6)
            .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(palette.surfaceBorder, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Formatting Helpers

    private func thermalLabel(_ raw: String) -> (text: String, color: Color, bg: Color) {
        switch raw.lowercased() {
        case "nominal", "normal":
            return (strings.text(.thermalNominal), palette.green, palette.greenSoft)
        case "fair", "warning", "warn":
            return (strings.text(.thermalWarm), palette.amber, palette.amberSoft)
        case "serious", "critical":
            return (strings.text(.thermalHot), palette.red, palette.redSoft)
        default:
            return (raw, palette.inkSecondary, palette.wellBg)
        }
    }

    private func colabStateLabel(_ raw: String) -> (text: String, color: Color, bg: Color) {
        switch raw.lowercased() {
        case "ready":
            return (strings.text(.colabReady), palette.green, palette.greenSoft)
        case "waking", "starting":
            return (strings.text(.colabWaking), palette.amber, palette.amberSoft)
        case "busy":
            return (strings.text(.colabRunning), palette.amber, palette.amberSoft)
        case "sleeping", "stopped", "idle":
            return (strings.text(.colabSleeping), palette.inkSecondary, palette.wellBg)
        case "disabled":
            return (strings.text(.colabNotEnabled), palette.inkTertiary, palette.wellBg)
        case "offline":
            return (strings.text(.statusOffline), palette.inkTertiary, palette.wellBg)
        default:
            return (raw, palette.amber, palette.amberSoft)
        }
    }

    private func formatVRAM(usedMb: Double, totalMb: Double) -> String {
        let totalGb = totalMb / 1024.0
        if usedMb >= 1024.0 {
            return String(format: "%.1f / %.1f GB", usedMb / 1024.0, totalGb)
        }
        return String(format: "%.0f MiB / %.1f GB", usedMb, totalGb)
    }

    private func modelSubtitle(_ model: ModelStatusSnapshot) -> String {
        let stateText = switch model.state.lowercased() {
        case "loaded": strings.text(.modelLoaded)
        case "loading": strings.text(.modelLoading)
        case "released": strings.text(.modelReleased)
        default: model.state
        }
        var parts = [stateText, ":\(model.port)"]
        if let maxMem = model.maxMemory, !maxMem.isEmpty {
            parts.append(maxMem)
        }
        if model.inflight > 0 {
            parts.append(strings.modelInflight(model.inflight))
        }
        return parts.joined(separator: " · ")
    }

    private func modalityIcon(_ modality: String) -> String {
        switch modality.lowercased() {
        case "image": "photo"
        case "video": "film"
        case "music": "music.note"
        case "tts", "asr", "voice": "waveform"
        case "workflow": "terminal"
        default: "sparkles"
        }
    }
}

/// Synchronizes macOS `MenuBarExtra(.window)` panel height and backdrop so
/// dynamic banners/job cards never leave translucent top/bottom gaps.
private struct MenuBarWindowFitter: NSViewRepresentable {
    var targetWidth: CGFloat
    var targetHeight: CGFloat

    func makeNSView(context: Context) -> FittingHostView {
        let view = FittingHostView()
        view.targetWidth = targetWidth
        view.targetHeight = targetHeight
        return view
    }

    func updateNSView(_ nsView: FittingHostView, context: Context) {
        nsView.targetWidth = targetWidth
        nsView.targetHeight = targetHeight
        nsView.syncWindowIfNeeded()
    }

    final class FittingHostView: NSView {
        var targetWidth: CGFloat = 340
        var targetHeight: CGFloat = 0

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            syncWindowIfNeeded()
        }

        override func layout() {
            super.layout()
            syncWindowIfNeeded()
        }

        func syncWindowIfNeeded() {
            guard let window else { return }
            window.backgroundColor = MiraPalette.dynamicSidebarNSColor()
            guard targetHeight > 10 else { return }
            let desiredSize = NSSize(width: targetWidth, height: ceil(targetHeight))
            let currentContent = window.contentRect(forFrameRect: window.frame).size
            if abs(currentContent.height - desiredSize.height) > 0.5
                || abs(currentContent.width - desiredSize.width) > 0.5
            {
                DispatchQueue.main.async { [weak window] in
                    guard let window else { return }
                    let oldFrame = window.frame
                    let newFrameSize = window.frameRect(
                        forContentRect: NSRect(origin: .zero, size: desiredSize)
                    ).size
                    // Anchor top edge under the menu bar icon while resizing.
                    let newOriginY = oldFrame.maxY - newFrameSize.height
                    let newFrame = NSRect(
                        x: oldFrame.origin.x,
                        y: newOriginY,
                        width: newFrameSize.width,
                        height: newFrameSize.height
                    )
                    window.setFrame(newFrame, display: true, animate: false)
                }
            }
        }
    }
}
