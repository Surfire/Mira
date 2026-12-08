import AppIntents
import Foundation
import WidgetKit

/// Interactive widget intent: releases remote WSL CUDA VRAM via `POST /api/wsl/unload`.
struct ReleaseWSLVramIntent: AppIntent {
    static let title: LocalizedStringResource = "释放 WSL 显存"
    static let description = IntentDescription("卸载远端 WSL CUDA 节点上的模型并释放显存。")
    static let openAppWhenRun: Bool = false

    init() {}

    func perform() async throws -> some IntentResult {
        let client = MiraAPIClient(config: .load())
        try await client.unloadWSL()
        WidgetSnapshotLoader.markActionTriggered()
        WidgetCenter.shared.reloadAllTimelines()
        return .result()
    }
}

/// Interactive widget intent: wakes or stops the Colab GPU node via `/api/colab/wake` or `/api/colab/stop`.
struct ToggleColabIntent: AppIntent {
    static let title: LocalizedStringResource = "唤醒或休眠 Colab"
    static let description = IntentDescription("按需唤醒或休眠云端 Colab 弹性 GPU 节点。")
    static let openAppWhenRun: Bool = false

    @Parameter(title: "休眠节点")
    var shouldStop: Bool

    init() {
        self.shouldStop = false
    }

    init(shouldStop: Bool) {
        self.shouldStop = shouldStop
    }

    func perform() async throws -> some IntentResult {
        let client = MiraAPIClient(config: .load())
        if shouldStop {
            try await client.stopColab()
        } else {
            try await client.wakeColab()
        }
        WidgetSnapshotLoader.markActionTriggered()
        WidgetCenter.shared.reloadAllTimelines()
        return .result()
    }
}

/// Interactive widget intent: forces an immediate WidgetKit timeline refresh.
struct RefreshMiraWidgetsIntent: AppIntent {
    static let title: LocalizedStringResource = "刷新 Mira 桌面组件"
    static let description = IntentDescription("立即同步最新的 Mira 多节点遥测与作业状态。")
    static let openAppWhenRun: Bool = false

    init() {}

    func perform() async throws -> some IntentResult {
        WidgetSnapshotLoader.markActionTriggered()
        WidgetCenter.shared.reloadAllTimelines()
        return .result()
    }
}
