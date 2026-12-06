import SwiftUI
import WidgetKit

struct MiraPulseWidget: Widget {
    let kind: String = "io.mira.widget.pulse"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: MiraWidgetTimelineProvider()) { entry in
            MiraPulseWidgetView(entry: entry)
        }
        .configurationDisplayName("Mira 脉搏")
        .description("实时查看本机统一内存、热驻 Splash 模型数与 WSL / Colab 节点状态。")
        .supportedFamilies([.systemSmall])
    }
}

struct MiraNodesWidget: Widget {
    let kind: String = "io.mira.widget.nodes"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: MiraWidgetTimelineProvider()) { entry in
            MiraNodesWidgetView(entry: entry)
        }
        .configurationDisplayName("Mira 三节点算力")
        .description("一览 Mac 内存、WSL 显存、Colab GPU 链路与 CU 余额，以及今日 Token 与媒体统计。")
        .supportedFamilies([.systemMedium])
    }
}

struct MiraHubWidget: Widget {
    let kind: String = "io.mira.widget.hub"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: MiraWidgetTimelineProvider()) { entry in
            MiraHubWidgetView(entry: entry)
        }
        .configurationDisplayName("Mira 算力中枢")
        .description("三节点监控、最近作业记录与一键释放 WSL 显存、唤醒/休眠 Colab 及打开工坊。")
        .supportedFamilies([.systemLarge])
    }
}

@main
struct MiraWidgetBundle: WidgetBundle {
    var body: some Widget {
        MiraPulseWidget()
        MiraNodesWidget()
        MiraHubWidget()
    }
}
