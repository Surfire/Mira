import AppKit
import MiraCore
import SwiftUI

public struct AboutView: View {
    @Environment(\.colorScheme) private var colorScheme
    public var store: MiraStore

    public init(store: MiraStore) {
        self.store = store
    }

    private var palette: MiraPalette {
        MiraPalette(scheme: colorScheme)
    }

    private var strings: MiraStrings {
        store.strings
    }

    public var body: some View {
        VStack(spacing: 13) {
            MiraEmblemView(size: 72)
                .shadow(color: Color.black.opacity(colorScheme == .dark ? 0.35 : 0.12), radius: 10, y: 4)
                .padding(.top, 12)

            VStack(spacing: 5) {
                Text(store.versionInfo.name)
                    .font(.system(size: 22, weight: .bold))
                    .foregroundStyle(palette.inkPrimary)

                HStack(spacing: 6) {
                    Text("\(strings.text(.aboutAppVersion)) \(store.displayAppVersion)")
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(palette.amber)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(palette.amberSoft, in: Capsule())

                    if let daemonVer = store.displayDaemonVersion {
                        Text("\(strings.text(.aboutDaemonVersion)) \(daemonVer)")
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(store.hasVersionMismatch ? palette.amber : palette.inkSecondary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(palette.wellBg, in: Capsule())
                    }
                }
            }

            VStack(spacing: 3) {
                Text(strings.text(.aboutTagline))
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)

                Text(strings.isEnglish ? store.versionInfo.sloganEn : store.versionInfo.sloganZh)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                    .padding(.top, 4)

                Text(strings.isEnglish ? store.versionInfo.sloganZh : store.versionInfo.sloganEn)
                    .font(.system(size: 11.5))
                    .foregroundStyle(palette.inkTertiary)
            }
            .multilineTextAlignment(.center)

            if let result = store.updateResult {
                updateBadge(result)
            }

            HStack(spacing: 8) {
                Button {
                    Task { await store.checkForUpdates(force: true) }
                } label: {
                    HStack(spacing: 5) {
                        if store.isCheckingUpdate {
                            ProgressView().controlSize(.mini)
                        } else {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.system(size: 11))
                        }
                        Text(store.isCheckingUpdate ? strings.text(.checkingUpdates) : strings.text(.checkForUpdates))
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(palette.ctaBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                }
                .buttonStyle(.plain)
                .disabled(store.isCheckingUpdate)

                if let repoURL = URL(string: store.versionInfo.repo) {
                    Button {
                        NSWorkspace.shared.open(repoURL)
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "link")
                                .font(.system(size: 11))
                            Text("GitHub")
                                .font(.system(size: 11.5, weight: .medium))
                        }
                        .foregroundStyle(palette.inkPrimary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.top, 2)

            Spacer(minLength: 4)

            if let buildMeta = buildMetadataLabel {
                Text(buildMeta)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
                    .textSelection(.enabled)
            }

            HStack(spacing: 6) {
                Text("MIT License")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
                Text("·")
                    .foregroundStyle(palette.inkTertiary)
                Text(strings.text(.aboutNativeClient))
                    .font(.system(size: 10.5))
                    .foregroundStyle(palette.inkTertiary)
            }
            .padding(.bottom, 12)
        }
        .padding(.horizontal, 24)
        .frame(width: 356, height: 386)
        .background(palette.canvasBg)
    }

    private var buildMetadataLabel: String? {
        var parts: [String] = []
        if let commit = store.versionInfo.gitCommit?.trimmingCharacters(in: .whitespacesAndNewlines), !commit.isEmpty {
            parts.append("commit \(String(commit.prefix(8)))")
        }
        if let webHash = store.versionInfo.webHash?.trimmingCharacters(in: .whitespacesAndNewlines), !webHash.isEmpty {
            parts.append("web \(String(webHash.prefix(8)))")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private func updateBadge(_ result: UpdateCheckResult) -> some View {
        VStack(spacing: 4) {
            if result.updateAvailable, let latest = result.latest {
                HStack(spacing: 6) {
                    Image(systemName: "sparkles")
                        .foregroundStyle(palette.amber)
                    Text(strings.aboutNewVersionBadge(latest))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.inkPrimary)
                    if let url = URL(string: result.releaseUrl) {
                        Button(strings.text(.aboutDownload)) {
                            NSWorkspace.shared.open(url)
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.amber)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(palette.amberSoft, in: Capsule())

                Text(strings.text(.aboutBrewUpgradeHint))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
                    .textSelection(.enabled)
            } else if result.upToDate || result.status == "no_releases" || result.status == "up_to_date" {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(palette.green)
                    Text(strings.bannerUpToDate(current: result.current))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(palette.inkSecondary)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(palette.greenSoft, in: Capsule())
            } else {
                Text(strings.text(.aboutCannotReachReleases))
                    .font(.system(size: 11))
                    .foregroundStyle(palette.inkTertiary)
            }
        }
    }
}
