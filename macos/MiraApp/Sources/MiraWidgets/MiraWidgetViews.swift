import AppIntents
import SwiftUI
import WidgetKit

// MARK: - Small Widget (MiraPulseWidget)

struct MiraPulseWidgetView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.widgetRenderingMode) private var renderingMode
    let entry: MiraWidgetEntry

    private var palette: MiraPalette { MiraPalette(scheme: colorScheme) }
    private var strings: MiraStrings { MiraStrings(locale: entry.locale) }
    private var snap: WidgetSnapshot { entry.snapshot }
    private var isTinted: Bool { renderingMode != .fullColor }

    private var macTint: Color {
        if !snap.isOnline { return palette.inkTertiary }
        let pressure = snap.mac.memoryPressure.lowercased()
        if pressure == "critical" || snap.mac.usedRatio >= 0.88 { return palette.red }
        if pressure == "warn" || snap.mac.usedRatio >= 0.75 { return palette.amber }
        return palette.amber
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Header: Concept A emblem + brand + live dot
            HStack(spacing: 6) {
                MiraEmblemView(size: 18)
                    .widgetAccentable()
                Text("Mira")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(palette.inkPrimary)
                Spacer(minLength: 4)
                Circle()
                    .fill(snap.isOnline ? palette.green : palette.inkTertiary)
                    .frame(width: 6, height: 6)
                    .widgetAccentable(snap.isOnline)
            }

            // Center: Unified Memory ring + Hot Splash model count
            HStack(spacing: 10) {
                ZStack {
                    MiraRingGauge(
                        ratio: snap.isOnline ? snap.mac.usedRatio : 0,
                        tint: macTint,
                        track: isTinted ? Color.primary.opacity(0.14) : palette.wellBg,
                        lineWidth: 6
                    )
                    .frame(width: 50, height: 50)
                    .widgetAccentable()

                    VStack(spacing: 0) {
                        Text(snap.isOnline ? "\(snap.mac.usedPercentage)%" : "--")
                            .font(.system(size: 12, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.inkPrimary)
                        Text("MEM")
                            .font(.system(size: 7.5, weight: .semibold))
                            .foregroundStyle(palette.inkTertiary)
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    if snap.isOnline && snap.mac.totalGb > 0 {
                        Text(String(format: "%.0f/%.0fG", snap.mac.usedGb, snap.mac.totalGb))
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(palette.inkPrimary)
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                    } else {
                        Text(strings.text(.widgetGatewayStopped))
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(palette.inkSecondary)
                    }

                    HStack(spacing: 4) {
                        Image(systemName: "flame.fill")
                            .font(.system(size: 9))
                            .foregroundStyle(snap.loadedModels.isEmpty ? palette.inkTertiary : palette.amber)
                            .widgetAccentable(!snap.loadedModels.isEmpty)
                        Text(strings.widgetHotCount(snap.loadedModels.count))
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundStyle(palette.inkSecondary)
                            .monospacedDigit()
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(isTinted ? Color.clear : palette.wellBg, in: Capsule())
                    .overlay(
                        Capsule()
                            .strokeBorder(isTinted ? Color.primary.opacity(0.18) : Color.clear, lineWidth: 0.75)
                    )
                }
            }

            Spacer(minLength: 0)

            // Footer: WSL & Colab node status dots
            HStack(spacing: 6) {
                nodeDotChip(label: "WSL", color: wslDotColor(snap: snap, palette: palette), active: snap.isOnline && snap.wsl.reachable)
                nodeDotChip(label: "Colab", color: colabDotColor(snap: snap, palette: palette), active: snap.isOnline && snap.colab.isAwakeOrWaking)
            }
        }
        .padding(2)
        .widgetURL(URL(string: "mira://overview"))
        .containerBackground(for: .widget) {
            if isTinted {
                Color.clear
            } else {
                palette.canvasBg
            }
        }
    }

    private func nodeDotChip(label: String, color: Color, active: Bool) -> some View {
        HStack(spacing: 4) {
            Circle()
                .fill(color)
                .frame(width: 6, height: 6)
                .widgetAccentable(active)
            Text(label)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 4)
        .padding(.horizontal, 6)
        .background(isTinted ? Color.clear : palette.surfaceBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .strokeBorder(isTinted ? Color.primary.opacity(0.16) : palette.surfaceBorder, lineWidth: 1)
        )
    }
}

// MARK: - Medium Widget (MiraNodesWidget)

struct MiraNodesWidgetView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.widgetRenderingMode) private var renderingMode
    let entry: MiraWidgetEntry

    private var palette: MiraPalette { MiraPalette(scheme: colorScheme) }
    private var strings: MiraStrings { MiraStrings(locale: entry.locale) }
    private var snap: WidgetSnapshot { entry.snapshot }
    private var isTinted: Bool { renderingMode != .fullColor }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Header: Emblem + title + today's Tokens & Media counts
            HStack(spacing: 6) {
                MiraEmblemView(size: 18)
                    .widgetAccentable()
                Text("Mira")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(palette.inkPrimary)

                Text(snap.isOnline ? strings.text(.widgetNodesTitle) : strings.text(.statusOffline))
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(snap.isOnline ? palette.inkSecondary : palette.red)

                Spacer(minLength: 4)

                HStack(spacing: 6) {
                    Label("\(snap.formattedTokens)", systemImage: "text.bubble")
                    Text("·")
                        .foregroundStyle(palette.inkTertiary)
                    Label("\(snap.mediaCounts.total)", systemImage: "sparkles")
                }
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.inkSecondary)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(isTinted ? Color.clear : palette.wellBg, in: Capsule())
                .overlay(
                    Capsule()
                        .strokeBorder(isTinted ? Color.primary.opacity(0.16) : Color.clear, lineWidth: 0.75)
                )
            }

            // 3 Compute Node Cards
            ThreeNodesRow(snapshot: snap, palette: palette, strings: strings, compact: false, isTinted: isTinted)

            // Footer micro-summary
            HStack(spacing: 8) {
                Text(strings.widgetTodayJobs(snap.todayJobs))
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)

                Text(
                    strings.widgetMediaBreakdown(
                        image: snap.mediaCounts.image,
                        video: snap.mediaCounts.video,
                        music: snap.mediaCounts.music,
                        voice: snap.mediaCounts.voice
                    )
                )
                .font(.system(size: 9.5, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.inkTertiary)
                .lineLimit(1)

                Spacer(minLength: 4)

                widgetTimestampView(snapshot: snap, now: entry.date, strings: strings, palette: palette)
            }
        }
        .padding(2)
        .widgetURL(URL(string: "mira://models"))
        .containerBackground(for: .widget) {
            if isTinted {
                Color.clear
            } else {
                palette.canvasBg
            }
        }
    }
}

// MARK: - Large Widget (MiraHubWidget)

struct MiraHubWidgetView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.widgetRenderingMode) private var renderingMode
    let entry: MiraWidgetEntry

    private var palette: MiraPalette { MiraPalette(scheme: colorScheme) }
    private var strings: MiraStrings { MiraStrings(locale: entry.locale) }
    private var snap: WidgetSnapshot { entry.snapshot }
    private var isTinted: Bool { renderingMode != .fullColor }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Header
            HStack(spacing: 7) {
                MiraEmblemView(size: 20)
                    .widgetAccentable()
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 5) {
                        Text("Mira Hub")
                            .font(.system(size: 13.5, weight: .bold))
                            .foregroundStyle(palette.inkPrimary)
                        Circle()
                            .fill(snap.isOnline ? palette.green : palette.red)
                            .frame(width: 6, height: 6)
                            .widgetAccentable(snap.isOnline)
                    }
                    Text(
                        snap.isOnline
                            ? strings.widgetHubSummary(jobs: snap.todayJobs, tokens: snap.formattedTokens, media: snap.mediaCounts.total)
                            : strings.text(.widgetHubOfflineSubtitle)
                    )
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)
                    .lineLimit(1)
                }

                Spacer(minLength: 4)

                widgetTimestampView(snapshot: snap, now: entry.date, strings: strings, palette: palette)

                Button(intent: RefreshMiraWidgetsIntent()) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(palette.inkSecondary)
                        .frame(width: 24, height: 24)
                        .background(isTinted ? Color.clear : palette.wellBg, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(isTinted ? Color.primary.opacity(0.16) : Color.clear, lineWidth: 0.75)
                        )
                }
                .buttonStyle(.plain)
            }

            // 3 Compute Nodes
            ThreeNodesRow(snapshot: snap, palette: palette, strings: strings, compact: true, isTinted: isTinted)

            // Recent Jobs list
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text(strings.text(.widgetRecentJobs))
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(palette.inkSecondary)
                    Spacer()
                    Text(strings.widgetHotModels(snap.loadedModels.count))
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(palette.inkTertiary)
                }

                if snap.recentJobs.isEmpty {
                    HStack(spacing: 6) {
                        Image(systemName: "tray")
                            .font(.system(size: 11))
                            .foregroundStyle(palette.inkTertiary)
                        Text(snap.isOnline ? strings.text(.widgetNoRecentJobs) : strings.text(.widgetStartDaemonHint))
                            .font(.system(size: 11))
                            .foregroundStyle(palette.inkTertiary)
                    }
                    .frame(maxWidth: .infinity, minHeight: 72, alignment: .center)
                    .background(isTinted ? Color.clear : palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(isTinted ? Color.primary.opacity(0.16) : palette.surfaceBorder, lineWidth: 1)
                    )
                } else {
                    VStack(spacing: 4) {
                        ForEach(snap.recentJobs.prefix(4)) { job in
                            recentJobRow(job)
                        }
                    }
                    .padding(7)
                    .background(isTinted ? Color.clear : palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(isTinted ? Color.primary.opacity(0.16) : palette.surfaceBorder, lineWidth: 1)
                    )
                }
            }

            Spacer(minLength: 0)

            // Interactive AppIntents & deep link actions
            HStack(spacing: 7) {
                Button(intent: ReleaseWSLVramIntent()) {
                    HStack(spacing: 4) {
                        Image(systemName: "memorychip")
                            .font(.system(size: 10))
                        Text(strings.text(.widgetReleaseWSL))
                            .font(.system(size: 10.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(palette.inkPrimary)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                    .padding(.horizontal, 6)
                    .background(isTinted ? Color.clear : palette.surfaceBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(isTinted ? Color.primary.opacity(0.18) : palette.surfaceBorder, lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)

                let isColabActive = snap.colab.isAwakeOrWaking
                Button(intent: ToggleColabIntent(shouldStop: isColabActive)) {
                    HStack(spacing: 4) {
                        Image(systemName: isColabActive ? "moon.zzz.fill" : "bolt.fill")
                            .font(.system(size: 10))
                            .foregroundStyle(isColabActive ? palette.inkSecondary : palette.amber)
                            .widgetAccentable(!isColabActive)
                        Text(isColabActive ? strings.text(.widgetSleepColab) : strings.text(.widgetWakeColab))
                            .font(.system(size: 10.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(palette.inkPrimary)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                    .padding(.horizontal, 6)
                    .background(isTinted ? Color.clear : palette.surfaceBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(isTinted ? Color.primary.opacity(0.18) : palette.surfaceBorder, lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)

                Link(destination: URL(string: "mira://overview")!) {
                    HStack(spacing: 4) {
                        Image(systemName: "arrow.up.right.square")
                            .font(.system(size: 10))
                        Text(strings.text(.widgetOpenStudio))
                            .font(.system(size: 10.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(isTinted ? palette.inkPrimary : .white)
                    .padding(.vertical, 6)
                    .padding(.horizontal, 10)
                    .background(isTinted ? Color.clear : palette.ctaBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(isTinted ? Color.primary.opacity(0.28) : Color.clear, lineWidth: 1)
                    )
                    .widgetAccentable()
                }
            }
        }
        .padding(2)
        .widgetURL(URL(string: "mira://overview"))
        .containerBackground(for: .widget) {
            if isTinted {
                Color.clear
            } else {
                palette.canvasBg
            }
        }
    }

    private func recentJobRow(_ job: WidgetRecentJob) -> some View {
        HStack(spacing: 6) {
            Image(systemName: modalityIcon(job.modality))
                .font(.system(size: 10))
                .foregroundStyle(palette.amber)
                .frame(width: 14)
                .widgetAccentable()

            Text(job.shortModelName)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(palette.inkPrimary)
                .lineLimit(1)
                .truncationMode(.middle)

            Spacer(minLength: 4)

            Text(job.nodeLabel)
                .font(.system(size: 9, weight: .semibold))
                .foregroundStyle(palette.inkSecondary)
                .padding(.horizontal, 5)
                .padding(.vertical, 1.5)
                .background(isTinted ? Color.clear : palette.wellBg, in: Capsule())
                .overlay(
                    Capsule()
                        .strokeBorder(isTinted ? Color.primary.opacity(0.14) : Color.clear, lineWidth: 0.5)
                )

            if let dur = job.formattedDuration {
                Text(dur)
                    .font(.system(size: 9.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(palette.inkTertiary)
                    .frame(minWidth: 34, alignment: .trailing)
            }

            Circle()
                .fill(jobStatusColor(job.status))
                .frame(width: 6, height: 6)
        }
        .padding(.vertical, 1.5)
    }

    private func modalityIcon(_ modality: String) -> String {
        switch modality.lowercased() {
        case "chat", "vision": return "bubble.left.fill"
        case "image": return "photo.fill"
        case "video": return "film.fill"
        case "music": return "music.note"
        case "tts", "asr", "voice": return "waveform"
        default: return "cpu"
        }
    }

    private func jobStatusColor(_ status: String) -> Color {
        switch status.lowercased() {
        case "succeeded", "completed": return palette.green
        case "running", "queued", "cancelling": return palette.amber
        case "failed", "error", "cancelled": return palette.red
        default: return palette.inkTertiary
        }
    }
}

// MARK: - Shared 3-Node Row

private struct ThreeNodesRow: View {
    let snapshot: WidgetSnapshot
    let palette: MiraPalette
    let strings: MiraStrings
    let compact: Bool
    let isTinted: Bool

    private var trackColor: Color {
        isTinted ? Color.primary.opacity(0.14) : palette.wellBg
    }

    private var cardBg: Color {
        isTinted ? Color.clear : palette.surfaceBg
    }

    private var cardBorder: Color {
        isTinted ? Color.primary.opacity(0.16) : palette.surfaceBorder
    }

    var body: some View {
        HStack(spacing: 7) {
            macCard
            wslCard
            colabCard
        }
    }

    private var macCard: some View {
        let mac = snapshot.mac
        return VStack(alignment: .leading, spacing: compact ? 4 : 5) {
            HStack(spacing: 4) {
                Circle()
                    .fill(snapshot.isOnline ? palette.green : palette.inkTertiary)
                    .frame(width: 6, height: 6)
                    .widgetAccentable(snapshot.isOnline)
                Text(strings.text(.widgetMacLocal))
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                    .lineLimit(1)
                Spacer(minLength: 2)
                if snapshot.isOnline {
                    Text("\(mac.usedPercentage)%")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(palette.amber)
                        .widgetAccentable()
                }
            }

            Text(
                snapshot.isOnline && mac.totalGb > 0
                    ? String(format: "%.1f / %.0f GB", mac.usedGb, mac.totalGb)
                    : strings.text(.statusOffline)
            )
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(palette.inkPrimary)
            .lineLimit(1)
            .minimumScaleFactor(0.8)

            MiraProgressBar(
                ratio: snapshot.isOnline ? mac.usedRatio : 0,
                tint: mac.usedRatio >= 0.85 ? palette.red : palette.amber,
                track: trackColor,
                height: 4.5
            )
            .widgetAccentable()

            Text("\(strings.widgetHotCount(snapshot.loadedModels.count)) · \(macPressureLabel(mac.memoryPressure, strings: strings))")
                .font(.system(size: 9.5))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
        }
        .padding(compact ? 7 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(cardBorder, lineWidth: 1)
        )
    }

    private var wslCard: some View {
        let wsl = snapshot.wsl
        let usedGb = wsl.vramUsedMb / 1024.0
        let totalGb = wsl.vramTotalMb / 1024.0
        let online = snapshot.isOnline && wsl.enabled && wsl.reachable

        return VStack(alignment: .leading, spacing: compact ? 4 : 5) {
            HStack(spacing: 4) {
                Circle()
                    .fill(wslDotColor(snap: snapshot, palette: palette))
                    .frame(width: 6, height: 6)
                    .widgetAccentable(online)
                Text("WSL CUDA")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                    .lineLimit(1)
                Spacer(minLength: 2)
                if online {
                    Text("\(Int(wsl.tempC.rounded()))°")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(palette.inkTertiary)
                }
            }

            Text(
                online && totalGb > 0
                    ? String(format: "%.1f / %.0f GB", usedGb, totalGb)
                    : (wsl.enabled ? strings.text(.widgetWslUnreachable) : strings.text(.wslDisabled))
            )
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(palette.inkPrimary)
            .lineLimit(1)
            .minimumScaleFactor(0.8)

            MiraProgressBar(
                ratio: online ? wsl.vramRatio : 0,
                tint: wsl.activeJobId != nil ? palette.amber : palette.green,
                track: trackColor,
                height: 4.5
            )
            .widgetAccentable(online)

            Text(online ? wsl.shortGpuName : strings.text(.widgetWslStandby))
                .font(.system(size: 9.5))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .padding(compact ? 7 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(cardBorder, lineWidth: 1)
        )
    }

    private var colabCard: some View {
        let colab = snapshot.colab
        let stateText = colabStateLabel(colab.state, enabled: colab.enabled, online: snapshot.isOnline, strings: strings)
        let cuText: String = {
            if let bal = colab.cuBalance {
                return String(format: "%.1f CU", bal)
            }
            return snapshot.isOnline ? "-- CU" : strings.text(.statusOffline)
        }()

        return VStack(alignment: .leading, spacing: compact ? 4 : 5) {
            HStack(spacing: 4) {
                Circle()
                    .fill(colabDotColor(snap: snapshot, palette: palette))
                    .frame(width: 6, height: 6)
                    .widgetAccentable(colab.isAwakeOrWaking)
                Text("Colab")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(stateText)
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(colab.isAwakeOrWaking ? palette.green : palette.inkSecondary)
            }

            Text(cuText)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.inkPrimary)
                .lineLimit(1)
                .minimumScaleFactor(0.8)

            MiraProgressBar(
                ratio: colab.isAwakeOrWaking ? 1.0 : 0.0,
                tint: colab.state.lowercased() == "ready" ? palette.green : palette.amber,
                track: trackColor,
                height: 4.5
            )
            .widgetAccentable(colab.isAwakeOrWaking)

            Text((colab.gpuModel?.isEmpty == false ? colab.gpuModel! : strings.text(.widgetColabCloudGPU)))
                .font(.system(size: 9.5))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .padding(compact ? 7 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(cardBorder, lineWidth: 1)
        )
    }
}

// MARK: - Formatting Helpers

@ViewBuilder
private func widgetTimestampView(
    snapshot: WidgetSnapshot,
    now: Date,
    strings: MiraStrings,
    palette: MiraPalette
) -> some View {
    if let updated = snapshot.updatedDate {
        let timeStr = updated.formatted(.dateTime.hour(.twoDigits(amPM: .omitted)).minute(.twoDigits))
        let isStale = snapshot.isOnline && !WidgetSnapshotLoader.isFresh(snapshot, now: now, maxAgeSeconds: 90)
        if !snapshot.isOnline {
            Text(strings.widgetOfflineAt(timeStr))
                .font(.system(size: 9.5, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.red)
                .lineLimit(1)
        } else if isStale {
            Text(strings.widgetStaleAt(timeStr))
                .font(.system(size: 9.5, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.amber)
                .lineLimit(1)
        } else {
            Text(timeStr)
                .font(.system(size: 9.5, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.inkTertiary)
                .lineLimit(1)
        }
    } else {
        Text(snapshot.isOnline ? "--:--" : strings.text(.statusOffline))
            .font(.system(size: 9.5, design: .monospaced))
            .foregroundStyle(snapshot.isOnline ? palette.inkTertiary : palette.red)
            .lineLimit(1)
    }
}

private func wslDotColor(snap: WidgetSnapshot, palette: MiraPalette) -> Color {
    guard snap.isOnline && snap.wsl.enabled && snap.wsl.reachable else {
        return palette.inkTertiary
    }
    return snap.wsl.activeJobId != nil ? palette.amber : palette.green
}

private func colabDotColor(snap: WidgetSnapshot, palette: MiraPalette) -> Color {
    guard snap.isOnline && snap.colab.enabled else {
        return palette.inkTertiary
    }
    switch snap.colab.state.lowercased() {
    case "ready":
        return palette.green
    case "waking", "starting", "busy":
        return palette.amber
    default:
        return palette.inkTertiary
    }
}

private func macPressureLabel(_ raw: String, strings: MiraStrings) -> String {
    switch raw.lowercased() {
    case "normal": return strings.text(.pressureNormal)
    case "warn", "warning": return strings.text(.pressureElevated)
    case "critical": return strings.text(.pressureCritical)
    default: return strings.text(.pressureIdle)
    }
}

private func colabStateLabel(_ state: String, enabled: Bool, online: Bool, strings: MiraStrings) -> String {
    guard online else { return strings.text(.statusOffline) }
    guard enabled else { return strings.text(.widgetColabClosed) }
    switch state.lowercased() {
    case "ready": return strings.text(.colabReady)
    case "waking", "starting": return strings.text(.colabWaking)
    case "busy": return strings.text(.colabRunning)
    case "sleeping", "stopped", "idle": return strings.text(.colabSleeping)
    default: return state
    }
}
