import AppIntents
import SwiftUI
import WidgetKit

// MARK: - Small Widget (MiraPulseWidget)

struct MiraPulseWidgetView: View {
    @Environment(\.colorScheme) private var colorScheme
    let entry: MiraWidgetEntry

    private var palette: WidgetPalette { WidgetPalette(scheme: colorScheme) }
    private var snap: WidgetSnapshot { entry.snapshot }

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
                WidgetEmblemView(size: 18)
                Text("Mira")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(palette.inkPrimary)
                Spacer(minLength: 4)
                Circle()
                    .fill(snap.isOnline ? palette.green : palette.inkTertiary)
                    .frame(width: 6, height: 6)
            }

            // Center: Unified Memory ring + Hot Splash model count
            HStack(spacing: 10) {
                ZStack {
                    WidgetRingGauge(
                        ratio: snap.isOnline ? snap.mac.usedRatio : 0,
                        tint: macTint,
                        track: palette.wellBg,
                        lineWidth: 6
                    )
                    .frame(width: 50, height: 50)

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
                        Text("网关已停止")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(palette.inkSecondary)
                    }

                    HStack(spacing: 4) {
                        Image(systemName: "flame.fill")
                            .font(.system(size: 9))
                            .foregroundStyle(snap.loadedModels.isEmpty ? palette.inkTertiary : palette.amber)
                        Text("\(snap.loadedModels.count) 热驻")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundStyle(palette.inkSecondary)
                            .monospacedDigit()
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(palette.wellBg, in: Capsule())
                }
            }

            Spacer(minLength: 0)

            // Footer: WSL & Colab node status dots
            HStack(spacing: 6) {
                nodeDotChip(label: "WSL", color: wslDotColor(snap: snap, palette: palette))
                nodeDotChip(label: "Colab", color: colabDotColor(snap: snap, palette: palette))
            }
        }
        .padding(2)
        .widgetURL(URL(string: "mira://overview"))
        .containerBackground(for: .widget) {
            palette.canvasBg
        }
    }

    private func nodeDotChip(label: String, color: Color) -> some View {
        HStack(spacing: 4) {
            Circle()
                .fill(color)
                .frame(width: 6, height: 6)
            Text(label)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 4)
        .padding(.horizontal, 6)
        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
        )
    }
}

// MARK: - Medium Widget (MiraNodesWidget)

struct MiraNodesWidgetView: View {
    @Environment(\.colorScheme) private var colorScheme
    let entry: MiraWidgetEntry

    private var palette: WidgetPalette { WidgetPalette(scheme: colorScheme) }
    private var snap: WidgetSnapshot { entry.snapshot }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Header: Emblem + title + today's Tokens & Media counts
            HStack(spacing: 6) {
                WidgetEmblemView(size: 18)
                Text("Mira")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(palette.inkPrimary)

                Text(snap.isOnline ? "三节点算力" : "离线")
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
                .background(palette.wellBg, in: Capsule())
            }

            // 3 Compute Node Cards
            ThreeNodesRow(snapshot: snap, palette: palette, compact: false)

            // Footer micro-summary
            HStack(spacing: 8) {
                Text("今日 \(snap.todayJobs) 作业")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)

                Text("图 \(snap.mediaCounts.image) · 视 \(snap.mediaCounts.video) · 乐 \(snap.mediaCounts.music) · 声 \(snap.mediaCounts.voice)")
                    .font(.system(size: 9.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(palette.inkTertiary)
                    .lineLimit(1)

                Spacer(minLength: 4)

                Text(formattedTime(entry.date))
                    .font(.system(size: 9.5, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
            }
        }
        .padding(2)
        .widgetURL(URL(string: "mira://models"))
        .containerBackground(for: .widget) {
            palette.canvasBg
        }
    }
}

// MARK: - Large Widget (MiraHubWidget)

struct MiraHubWidgetView: View {
    @Environment(\.colorScheme) private var colorScheme
    let entry: MiraWidgetEntry

    private var palette: WidgetPalette { WidgetPalette(scheme: colorScheme) }
    private var snap: WidgetSnapshot { entry.snapshot }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Header
            HStack(spacing: 7) {
                WidgetEmblemView(size: 20)
                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 5) {
                        Text("Mira Hub")
                            .font(.system(size: 13.5, weight: .bold))
                            .foregroundStyle(palette.inkPrimary)
                        Circle()
                            .fill(snap.isOnline ? palette.green : palette.red)
                            .frame(width: 6, height: 6)
                    }
                    Text(
                        snap.isOnline
                            ? "今日 \(snap.todayJobs) 作业 · \(snap.formattedTokens) tok · \(snap.mediaCounts.total) 媒体"
                            : "后台网关未运行 · 点击下方打开工坊"
                    )
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)
                    .lineLimit(1)
                }

                Spacer(minLength: 4)

                Button(intent: RefreshMiraWidgetsIntent()) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(palette.inkSecondary)
                        .frame(width: 24, height: 24)
                        .background(palette.wellBg, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                .buttonStyle(.plain)
            }

            // 3 Compute Nodes
            ThreeNodesRow(snapshot: snap, palette: palette, compact: true)

            // Recent Jobs list
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("最近作业")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(palette.inkSecondary)
                    Spacer()
                    Text("\(snap.loadedModels.count) 热驻模型")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(palette.inkTertiary)
                }

                if snap.recentJobs.isEmpty {
                    HStack(spacing: 6) {
                        Image(systemName: "tray")
                            .font(.system(size: 11))
                            .foregroundStyle(palette.inkTertiary)
                        Text(snap.isOnline ? "暂无近期作业记录" : "启动 mira serve 后自动同步作业")
                            .font(.system(size: 11))
                            .foregroundStyle(palette.inkTertiary)
                    }
                    .frame(maxWidth: .infinity, minHeight: 72, alignment: .center)
                    .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(palette.surfaceBorder, lineWidth: 1)
                    )
                } else {
                    VStack(spacing: 4) {
                        ForEach(snap.recentJobs.prefix(4)) { job in
                            recentJobRow(job)
                        }
                    }
                    .padding(7)
                    .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(palette.surfaceBorder, lineWidth: 1)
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
                        Text("释放 WSL 显存")
                            .font(.system(size: 10.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(palette.inkPrimary)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                    .padding(.horizontal, 6)
                    .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(palette.surfaceBorder, lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)

                let isColabActive = snap.colab.isAwakeOrWaking
                Button(intent: ToggleColabIntent(shouldStop: isColabActive)) {
                    HStack(spacing: 4) {
                        Image(systemName: isColabActive ? "moon.zzz.fill" : "bolt.fill")
                            .font(.system(size: 10))
                            .foregroundStyle(isColabActive ? palette.inkSecondary : palette.amber)
                        Text(isColabActive ? "休眠 Colab" : "唤醒 Colab")
                            .font(.system(size: 10.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(palette.inkPrimary)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                    .padding(.horizontal, 6)
                    .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(palette.surfaceBorder, lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)

                Link(destination: URL(string: "mira://overview")!) {
                    HStack(spacing: 4) {
                        Image(systemName: "arrow.up.right.square")
                            .font(.system(size: 10))
                        Text("打开工坊")
                            .font(.system(size: 10.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(.white)
                    .padding(.vertical, 6)
                    .padding(.horizontal, 10)
                    .background(palette.ctaBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
            }
        }
        .padding(2)
        .widgetURL(URL(string: "mira://overview"))
        .containerBackground(for: .widget) {
            palette.canvasBg
        }
    }

    private func recentJobRow(_ job: WidgetRecentJob) -> some View {
        HStack(spacing: 6) {
            Image(systemName: modalityIcon(job.modality))
                .font(.system(size: 10))
                .foregroundStyle(palette.amber)
                .frame(width: 14)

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
                .background(palette.wellBg, in: Capsule())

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
        case "running", "queued": return palette.amber
        case "failed", "error", "cancelled": return palette.red
        default: return palette.inkTertiary
        }
    }
}

// MARK: - Shared 3-Node Row

private struct ThreeNodesRow: View {
    let snapshot: WidgetSnapshot
    let palette: WidgetPalette
    let compact: Bool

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
                Text("Mac 本地")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                    .lineLimit(1)
                Spacer(minLength: 2)
                if snapshot.isOnline {
                    Text("\(mac.usedPercentage)%")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundStyle(palette.amber)
                }
            }

            Text(
                snapshot.isOnline && mac.totalGb > 0
                    ? String(format: "%.1f / %.0f GB", mac.usedGb, mac.totalGb)
                    : "离线"
            )
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(palette.inkPrimary)
            .lineLimit(1)
            .minimumScaleFactor(0.8)

            WidgetProgressBar(
                ratio: snapshot.isOnline ? mac.usedRatio : 0,
                tint: mac.usedRatio >= 0.85 ? palette.red : palette.amber,
                track: palette.wellBg,
                height: 4.5
            )

            Text("\(snapshot.loadedModels.count) 热驻 · \(macPressureLabel(mac.memoryPressure))")
                .font(.system(size: 9.5))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
        }
        .padding(compact ? 7 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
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

            Text(online && totalGb > 0 ? String(format: "%.1f / %.0f GB", usedGb, totalGb) : (wsl.enabled ? "未连通" : "未启用"))
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(palette.inkPrimary)
                .lineLimit(1)
                .minimumScaleFactor(0.8)

            WidgetProgressBar(
                ratio: online ? wsl.vramRatio : 0,
                tint: wsl.activeJobId != nil ? palette.amber : palette.green,
                track: palette.wellBg,
                height: 4.5
            )

            Text(online ? wsl.shortGpuName : "RTX 算力待机")
                .font(.system(size: 9.5))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .padding(compact ? 7 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
        )
    }

    private var colabCard: some View {
        let colab = snapshot.colab
        let stateText = colabStateLabel(colab.state, enabled: colab.enabled, online: snapshot.isOnline)
        let cuText: String = {
            if let bal = colab.cuBalance {
                return String(format: "%.1f CU", bal)
            }
            return snapshot.isOnline ? "-- CU" : "离线"
        }()

        return VStack(alignment: .leading, spacing: compact ? 4 : 5) {
            HStack(spacing: 4) {
                Circle()
                    .fill(colabDotColor(snap: snapshot, palette: palette))
                    .frame(width: 6, height: 6)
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

            WidgetProgressBar(
                ratio: colab.isAwakeOrWaking ? 1.0 : 0.0,
                tint: colab.state.lowercased() == "ready" ? palette.green : palette.amber,
                track: palette.wellBg,
                height: 4.5
            )

            Text((colab.gpuModel?.isEmpty == false ? colab.gpuModel! : "弹性云端 GPU"))
                .font(.system(size: 9.5))
                .foregroundStyle(palette.inkSecondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .padding(compact ? 7 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
        )
    }
}

// MARK: - Formatting Helpers

private func wslDotColor(snap: WidgetSnapshot, palette: WidgetPalette) -> Color {
    guard snap.isOnline && snap.wsl.enabled && snap.wsl.reachable else {
        return palette.inkTertiary
    }
    return snap.wsl.activeJobId != nil ? palette.amber : palette.green
}

private func colabDotColor(snap: WidgetSnapshot, palette: WidgetPalette) -> Color {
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

private func macPressureLabel(_ raw: String) -> String {
    switch raw.lowercased() {
    case "normal": return "平稳"
    case "warn", "warning": return "偏高"
    case "critical": return "紧张"
    default: return "待机"
    }
}

private func colabStateLabel(_ state: String, enabled: Bool, online: Bool) -> String {
    guard online else { return "离线" }
    guard enabled else { return "关闭" }
    switch state.lowercased() {
    case "ready": return "就绪"
    case "waking", "starting": return "唤醒中"
    case "busy": return "运行中"
    case "sleeping", "stopped", "idle": return "休眠"
    default: return state
    }
}

private func formattedTime(_ date: Date) -> String {
    let f = DateFormatter()
    f.dateFormat = "HH:mm"
    return f.string(from: date)
}
