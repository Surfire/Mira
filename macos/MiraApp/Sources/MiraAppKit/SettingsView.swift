import AppKit
import MiraCore
import SwiftUI

public struct SettingsView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Bindable public var store: MiraStore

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
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                MiraEmblemView(size: 28)
                VStack(alignment: .leading, spacing: 1) {
                    Text(strings.text(.settingsTitle))
                        .font(.system(size: 14, weight: .bold))
                        .foregroundStyle(palette.inkPrimary)
                    Text(strings.text(.settingsSubtitle))
                        .font(.system(size: 11))
                        .foregroundStyle(palette.inkTertiary)
                }
                Spacer()
            }

            VStack(alignment: .leading, spacing: 8) {
                rowItem(label: strings.text(.settingsGatewayAddress), value: store.config.baseURL.absoluteString, monospaced: true)
                rowItem(
                    label: strings.text(.settingsGatewayStatus),
                    value: store.gatewayOnline ? strings.onlineWithTransport(store.sseConnected) : strings.text(.statusOffline),
                    valueColor: store.gatewayOnline ? palette.green : palette.red
                )
                rowItem(label: strings.text(.settingsConfigFile), value: "~/.config/mira/mira.toml", monospaced: true)
            }
            .padding(11)
            .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(palette.surfaceBorder, lineWidth: 1)
            )

            VStack(alignment: .leading, spacing: 10) {
                Toggle(isOn: $store.showMemoryInMenuBar) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(strings.text(.settingsShowMemoryTitle))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(palette.inkPrimary)
                        Text(strings.text(.settingsShowMemorySubtitle))
                            .font(.system(size: 10.5))
                            .foregroundStyle(palette.inkTertiary)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $store.globalHotkeyEnabled) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(strings.text(.settingsGlobalHotkeyTitle))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(palette.inkPrimary)
                        Text(strings.text(.settingsGlobalHotkeySubtitle))
                            .font(.system(size: 10.5))
                            .foregroundStyle(palette.inkTertiary)
                    }
                }
                .toggleStyle(.switch)

                Toggle(isOn: $store.jobNotificationsEnabled) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(strings.text(.settingsNotificationsTitle))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(palette.inkPrimary)
                        Text(strings.text(.settingsNotificationsSubtitle))
                            .font(.system(size: 10.5))
                            .foregroundStyle(palette.inkTertiary)
                    }
                }
                .toggleStyle(.switch)
            }

            HStack(spacing: 8) {
                Button {
                    let url = URL(fileURLWithPath: store.config.configFilePath)
                    if FileManager.default.fileExists(atPath: url.path) {
                        NSWorkspace.shared.open(url)
                    } else {
                        NSWorkspace.shared.open(url.deletingLastPathComponent())
                    }
                } label: {
                    Label(strings.text(.settingsOpenConfig), systemImage: "doc.text")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(palette.inkPrimary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(palette.surfaceBorder, lineWidth: 1)
                        )
                }
                .buttonStyle(.plain)

                Button {
                    store.reloadConfig()
                } label: {
                    Label(strings.text(.settingsReloadConfig), systemImage: "arrow.clockwise")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(palette.ctaBg, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                }
                .buttonStyle(.plain)

                Spacer()
            }

            Spacer(minLength: 0)

            Text(strings.text(.settingsFooterHint))
                .font(.system(size: 10.5))
                .foregroundStyle(palette.inkTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(18)
        .frame(width: 420, height: 396)
        .background(palette.canvasBg)
    }

    private func rowItem(
        label: String,
        value: String,
        monospaced: Bool = false,
        valueColor: Color? = nil
    ) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 11.5))
                .foregroundStyle(palette.inkSecondary)
            Spacer()
            Text(value)
                .font(monospaced ? .system(size: 11.5, design: .monospaced) : .system(size: 11.5, weight: .medium))
                .foregroundStyle(valueColor ?? palette.inkPrimary)
                .textSelection(.enabled)
        }
    }
}
