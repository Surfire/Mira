import AppKit
import MiraCore
import SwiftUI

struct AboutView: View {
    @Environment(\.colorScheme) private var colorScheme
    var store: MiraStore

    private var palette: MiraPalette {
        MiraPalette(scheme: colorScheme)
    }

    var body: some View {
        VStack(spacing: 14) {
            MiraEmblemView(size: 72)
                .shadow(color: Color.black.opacity(colorScheme == .dark ? 0.35 : 0.12), radius: 10, y: 4)
                .padding(.top, 12)

            VStack(spacing: 4) {
                Text(store.versionInfo.name)
                    .font(.system(size: 22, weight: .bold))
                    .foregroundStyle(palette.inkPrimary)

                Text(store.displayVersion)
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.amber)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 3)
                    .background(palette.amberSoft, in: Capsule())
            }

            VStack(spacing: 3) {
                Text("多节点、多模态个人本地 AI 算力中枢")
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(palette.inkSecondary)

                Text(store.versionInfo.sloganZh)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(palette.inkPrimary)
                    .padding(.top, 4)

                Text(store.versionInfo.sloganEn)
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
                        Text(store.isCheckingUpdate ? "检查中…" : "检查更新")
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

            HStack(spacing: 6) {
                Text("MIT License")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.inkTertiary)
                Text("·")
                    .foregroundStyle(palette.inkTertiary)
                Text("Native macOS Client")
                    .font(.system(size: 10.5))
                    .foregroundStyle(palette.inkTertiary)
            }
            .padding(.bottom, 12)
        }
        .padding(.horizontal, 24)
        .frame(width: 340, height: 356)
        .background(palette.canvasBg)
    }

    private func updateBadge(_ result: UpdateCheckResult) -> some View {
        Group {
            if result.updateAvailable, let latest = result.latest {
                HStack(spacing: 6) {
                    Image(systemName: "sparkles")
                        .foregroundStyle(palette.amber)
                    Text("发现新版本 v\(latest)")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.inkPrimary)
                    if let url = URL(string: result.releaseUrl) {
                        Button("下载") {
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
            } else if result.upToDate || result.status == "no_releases" || result.status == "up_to_date" {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(palette.green)
                    Text("已是最新版本 v\(result.current)")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(palette.inkSecondary)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(palette.greenSoft, in: Capsule())
            } else {
                Text("暂时无法连接 GitHub Releases")
                    .font(.system(size: 11))
                    .foregroundStyle(palette.inkTertiary)
            }
        }
    }
}
