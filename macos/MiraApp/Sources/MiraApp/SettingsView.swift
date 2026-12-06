import AppKit
import MiraCore
import SwiftUI

struct SettingsView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Bindable var store: MiraStore

    private var palette: MiraPalette {
        MiraPalette(scheme: colorScheme)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                MiraEmblemView(size: 28)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Mira 偏好设置")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundStyle(palette.inkPrimary)
                    Text("客户端只读消费 ~/.config/mira/mira.toml")
                        .font(.system(size: 11))
                        .foregroundStyle(palette.inkTertiary)
                }
                Spacer()
            }

            VStack(alignment: .leading, spacing: 8) {
                rowItem(label: "网关地址", value: store.config.baseURL.absoluteString, monospaced: true)
                rowItem(
                    label: "网关状态",
                    value: store.gatewayOnline ? "在线 (\(store.sseConnected ? "SSE 实时" : "轮询"))" : "离线",
                    valueColor: store.gatewayOnline ? palette.green : palette.red
                )
                rowItem(label: "配置文件", value: "~/.config/mira/mira.toml", monospaced: true)
            }
            .padding(11)
            .background(palette.surfaceBg, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(palette.surfaceBorder, lineWidth: 1)
            )

            Toggle(isOn: $store.showMemoryInMenuBar) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("在菜单栏显示 Mac 内存占比")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(palette.inkPrimary)
                    Text("关闭时仅显示极简星标，避免刘海屏拥挤")
                        .font(.system(size: 10.5))
                        .foregroundStyle(palette.inkTertiary)
                }
            }
            .toggleStyle(.switch)

            HStack(spacing: 8) {
                Button {
                    let url = URL(fileURLWithPath: store.config.configFilePath)
                    if FileManager.default.fileExists(atPath: url.path) {
                        NSWorkspace.shared.open(url)
                    } else {
                        NSWorkspace.shared.open(url.deletingLastPathComponent())
                    }
                } label: {
                    Label("打开配置文件", systemImage: "doc.text")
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
                    Label("重新加载配置", systemImage: "arrow.clockwise")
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

            Text("提示：关闭桌面工坊窗口将立即销毁 WebView 以回收内存；退出 Mira 客户端不会停止后台网关 mira serve。")
                .font(.system(size: 10.5))
                .foregroundStyle(palette.inkTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(18)
        .frame(width: 400, height: 300)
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
