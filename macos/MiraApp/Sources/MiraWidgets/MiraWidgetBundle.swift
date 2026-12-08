import SwiftUI
import WidgetKit

struct MiraPulseWidget: Widget {
    let kind: String = "io.mira.widget.pulse"

    var body: some WidgetConfiguration {
        let strings = MiraStrings(localeCode: MiraConfig.load().defaultLocale)
        return StaticConfiguration(kind: kind, provider: MiraWidgetTimelineProvider()) { entry in
            MiraPulseWidgetView(entry: entry)
        }
        .configurationDisplayName(strings.text(.widgetPulseTitle))
        .description(
            strings.isEnglish
                ? "Monitor Mac unified memory, hot Splash models, and WSL / Colab node status at a glance."
                : "实时查看本机统一内存、热驻 Splash 模型数与 WSL / Colab 节点状态。"
        )
        .supportedFamilies([.systemSmall])
    }
}

struct MiraNodesWidget: Widget {
    let kind: String = "io.mira.widget.nodes"

    var body: some WidgetConfiguration {
        let strings = MiraStrings(localeCode: MiraConfig.load().defaultLocale)
        return StaticConfiguration(kind: kind, provider: MiraWidgetTimelineProvider()) { entry in
            MiraNodesWidgetView(entry: entry)
        }
        .configurationDisplayName(strings.isEnglish ? "Mira 3-Node Compute" : "Mira 三节点算力")
        .description(
            strings.isEnglish
                ? "View Mac memory, WSL VRAM, Colab GPU chain & CU balance, plus today's token and media counts."
                : "一览 Mac 内存、WSL 显存、Colab GPU 链路与 CU 余额，以及今日 Token 与媒体统计。"
        )
        .supportedFamilies([.systemMedium])
    }
}

struct MiraHubWidget: Widget {
    let kind: String = "io.mira.widget.hub"

    var body: some WidgetConfiguration {
        let strings = MiraStrings(localeCode: MiraConfig.load().defaultLocale)
        return StaticConfiguration(kind: kind, provider: MiraWidgetTimelineProvider()) { entry in
            MiraHubWidgetView(entry: entry)
        }
        .configurationDisplayName(strings.text(.widgetHubTitle))
        .description(
            strings.isEnglish
                ? "3-node telemetry, recent jobs, and one-click WSL VRAM release, Colab wake/sleep, and Studio launch."
                : "三节点监控、最近作业记录与一键释放 WSL 显存、唤醒/休眠 Colab 及打开工坊。"
        )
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
