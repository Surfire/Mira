import AppIntents
import Foundation
import WidgetKit

/// Interactive widget intent: releases remote WSL CUDA VRAM via `POST /api/wsl/unload`.
struct ReleaseWSLVramIntent: AppIntent {
    static let title: LocalizedStringResource = "Release WSL VRAM / 释放 WSL 显存"
    static let description = IntentDescription("Unload remote WSL CUDA models and free GPU VRAM.")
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
    static let title: LocalizedStringResource = "Wake or Sleep Colab / 唤醒或休眠 Colab"
    static let description = IntentDescription("Wake or put the elastic Colab cloud GPU node to sleep on demand.")
    static let openAppWhenRun: Bool = false

    @Parameter(title: "Sleep Node")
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
    static let title: LocalizedStringResource = "Refresh Mira Widgets / 刷新桌面组件"
    static let description = IntentDescription("Sync the latest Mira multi-node telemetry and job status immediately.")
    static let openAppWhenRun: Bool = false

    init() {}

    func perform() async throws -> some IntentResult {
        WidgetSnapshotLoader.markActionTriggered()
        WidgetCenter.shared.reloadAllTimelines()
        return .result()
    }
}
