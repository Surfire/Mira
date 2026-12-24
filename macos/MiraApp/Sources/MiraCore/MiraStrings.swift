import Foundation

/// Supported native macOS client and WidgetKit locales aligned with `mira.toml` `[server].default_locale`.
public enum MiraLocale: String, Sendable, Equatable, CaseIterable {
    case zhCN = "zh-CN"
    case enUS = "en-US"

    public static func resolve(_ raw: String?) -> MiraLocale {
        guard let raw else { return .zhCN }
        let normalized = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        if normalized.hasPrefix("en") {
            return .enUS
        }
        return .zhCN
    }
}

/// Single-source bilingual string table shared by `MiraAppKit` and `MiraWidgets`.
public struct MiraStrings: Sendable, Equatable {
    public let locale: MiraLocale

    public init(locale: MiraLocale) {
        self.locale = locale
    }

    public init(localeCode: String?) {
        self.locale = MiraLocale.resolve(localeCode)
    }

    public var isEnglish: Bool { locale == .enUS }

    /// Exhaustive catalog of static string keys for automated parity testing.
    public enum Key: String, CaseIterable, Sendable {
        // Main Menu
        case menuAbout
        case menuCheckUpdates
        case menuSettings
        case menuHideMira
        case menuHideOthers
        case menuShowAll
        case menuQuitMira
        case menuEdit
        case menuUndo
        case menuRedo
        case menuCut
        case menuCopy
        case menuPaste
        case menuSelectAll
        case menuView
        case menuReloadStudio
        case menuOpenInBrowser
        case menuActualSize
        case menuZoomIn
        case menuZoomOut
        case menuWindow
        case menuMinimize
        case menuCloseWindow

        // Status & Header
        case statusLive
        case statusOnline
        case statusOffline
        case statusStale
        case statusPolling
        case statusRealtimeSSE
        case refreshTooltip
        case gatewayStoppedTitle
        case startGatewayButton
        case waitingTelemetry

        // Compute Nodes
        case sectionComputeNodes
        case thermalNominal
        case thermalWarm
        case thermalHot
        case wslReleaseVRAM
        case wslDisabled
        case wslStandbyHint
        case wslNotEnabledHint
        case colabWake
        case colabSleep
        case colabReady
        case colabWaking
        case colabRunning
        case colabSleeping
        case colabElasticHint
        case colabNotEnabled

        // Hot Models
        case sectionHotModels
        case noLocalModels
        case gatewayOfflineLabel
        case modelRelease
        case modelLoad
        case modelPinned
        case modelPin
        case modelLoaded
        case modelLoading
        case modelReleased
        case modelInflightHelp
        case modelReleaseHelp
        case modelLoadHelp
        case modelUnpinHelp
        case modelPinHelp

        // Active Jobs
        case sectionActiveJobs
        case jobCancel
        case jobPaused
        case jobCancelling

        // Footer
        case openDesktopStudio
        case openInBrowser
        case checkingUpdates
        case checkForUpdates
        case aboutMira
        case settings
        case quitMira
        case quitMiraHelp
        case dropFileHint

        // Settings
        case settingsTitle
        case settingsSubtitle
        case settingsGatewayAddress
        case settingsGatewayStatus
        case settingsConfigFile
        case settingsShowMemoryTitle
        case settingsShowMemorySubtitle
        case settingsGlobalHotkeyTitle
        case settingsGlobalHotkeySubtitle
        case settingsNotificationsTitle
        case settingsNotificationsSubtitle
        case settingsEnergyModeTitle
        case settingsEnergyModeSubtitle
        case settingsEnergyFull
        case settingsEnergyBalanced
        case settingsEnergyQuiet
        case settingsEnergyOfflineHint
        case settingsEnergyApplyFailed
        case settingsEnergySaveFailed
        case settingsOpenConfig
        case settingsReloadConfig
        case settingsFooterHint

        // About
        case aboutTagline
        case aboutDownload
        case aboutCannotReachReleases
        case aboutNativeClient
        case aboutDaemonVersion
        case aboutAppVersion
        case aboutBrewUpgradeHint

        // Studio Window & Toolbar & Offline HTML
        case toolbarReload
        case toolbarReloadTooltip
        case toolbarBrowser
        case toolbarBrowserTooltip
        case toolbarSettings
        case toolbarSettingsTooltip
        case alertOK
        case alertConfirm
        case alertCancel
        case offlinePageTitle
        case offlinePageRetry

        // Store Banners & Notifications
        case bannerStartingGateway
        case bannerGatewayStartedWait
        case bannerWSLReleased
        case bannerColabSleepSent
        case bannerColabWakeSent
        case bannerUpdateCheckFailed
        case bannerOpenReleasePage
        case bannerRetry
        case errorInvalidResponse
        case errorInvalidURL
        case notificationJobSucceededTitle
        case notificationJobFailedTitle

        // Widgets
        case widgetPulseTitle
        case widgetNodesTitle
        case widgetHubTitle
        case widgetGatewayStopped
        case widgetMacLocal
        case widgetWslUnreachable
        case widgetWslStandby
        case widgetColabClosed
        case widgetColabCloudGPU
        case widgetRecentJobs
        case widgetNoRecentJobs
        case widgetStartDaemonHint
        case widgetOpenStudio
        case widgetReleaseWSL
        case widgetWakeColab
        case widgetSleepColab
        case widgetHubOfflineSubtitle
        case pressureNormal
        case pressureElevated
        case pressureCritical
        case pressureIdle
    }

    public func text(_ key: Key) -> String {
        switch locale {
        case .zhCN: Self.zhTable[key]!
        case .enUS: Self.enTable[key]!
        }
    }

    // MARK: - Parameterized Formatters

    public func listeningAddress(_ addr: String) -> String {
        isEnglish ? "Listening at \(addr)" : "监听地址 \(addr)"
    }

    public func macFreeWired(freeGb: Double, wiredGb: Double) -> String {
        isEnglish
            ? String(format: "Free %.1f GB · Wired %.1fG", freeGb, wiredGb)
            : String(format: "空闲 %.1f GB · 联动 %.1fG", freeGb, wiredGb)
    }

    public func colabToday(_ cu: Double) -> String {
        isEnglish ? String(format: "Today %.1f", cu) : String(format: "今日 %.1f", cu)
    }

    public func hotCount(_ hot: Int, maxHot: Int) -> String {
        isEnglish ? "\(hot) / \(maxHot) hot" : "\(hot) / \(maxHot) 热驻"
    }

    public func activeJobsCount(_ count: Int) -> String {
        isEnglish ? "\(count) active" : "\(count) 进行中"
    }

    public func modelInflight(_ count: Int) -> String {
        isEnglish ? "\(count) req" : "请求 \(count)"
    }

    public func onlineWithTransport(_ sse: Bool) -> String {
        let mode = sse ? text(.statusRealtimeSSE) : text(.statusPolling)
        return "\(text(.statusOnline)) (\(mode))"
    }

    public func bannerReloadedConfig(_ address: String) -> String {
        isEnglish ? "Reloaded config (\(address))" : "已重新读取配置 (\(address))"
    }

    public func bannerCannotConnect(_ address: String) -> String {
        isEnglish ? "Cannot reach local gateway \(address)" : "无法连接到后台网关 \(address)"
    }

    public func bannerGatewayReady(_ address: String) -> String {
        isEnglish ? "Background gateway ready (\(address))" : "后台网关已就绪 (\(address))"
    }

    public func bannerGatewayCrash(_ detail: String) -> String {
        isEnglish ? "Gateway exited early: \(detail)" : "后台网关启动异常退出: \(detail)"
    }

    public func bannerWSLReleaseFailed(_ detail: String) -> String {
        isEnglish ? "Failed to release VRAM: \(detail)" : "释放显存失败: \(detail)"
    }

    public func bannerColabFailed(stopping: Bool, detail: String) -> String {
        if isEnglish {
            return "Colab \(stopping ? "sleep" : "wake") failed: \(detail)"
        }
        return "Colab \(stopping ? "休眠" : "唤醒")失败: \(detail)"
    }

    public func bannerModelActionDone(wasLoaded: Bool, name: String) -> String {
        if isEnglish {
            return wasLoaded ? "Released \(name)" : "Loaded \(name)"
        }
        return wasLoaded ? "已释放 \(name)" : "已加载 \(name)"
    }

    public func bannerModelActionFailed(wasLoaded: Bool, detail: String) -> String {
        if isEnglish {
            return "\(wasLoaded ? "Release" : "Load") failed: \(detail)"
        }
        return "\(wasLoaded ? "释放" : "加载")失败: \(detail)"
    }

    public func bannerModelPinChanged(pinned: Bool, name: String) -> String {
        if isEnglish {
            return pinned ? "Pinned \(name)" : "Unpinned \(name)"
        }
        return pinned ? "已常驻 \(name)" : "已取消常驻 \(name)"
    }

    public func bannerModelPinFailed(_ detail: String) -> String {
        isEnglish ? "Failed to update pin: \(detail)" : "更新常驻状态失败: \(detail)"
    }

    public func settingsEnergyStatus(target: Int, effective: Int?, mixed: Bool) -> String {
        if mixed {
            return isEnglish ? "Engines differ · Target \(target)%" : "引擎运行值不一致 · 目标 \(target)%"
        }
        if let effective {
            return isEnglish ? "Running \(effective)% · Target \(target)%" : "运行 \(effective)% · 目标 \(target)%"
        }
        return isEnglish ? "Running share unavailable · Target \(target)%" : "运行值不可用 · 目标 \(target)%"
    }

    public func bannerGpuShareUpdated(_ pct: Int) -> String {
        isEnglish ? "Saved Splash GPU share target of \(pct)%" : "已保存 Splash GPU 目标占比 \(pct)%"
    }

    public func bannerGpuShareFailed(_ detail: String) -> String {
        isEnglish ? "Failed to update GPU share: \(detail)" : "更新 GPU 占比失败: \(detail)"
    }

    public func bannerJobCancelRequested(_ name: String) -> String {
        isEnglish ? "Cancellation requested for \(name)" : "已请求取消作业 \(name)"
    }

    public func bannerJobCancelFailed(_ detail: String) -> String {
        isEnglish ? "Failed to cancel job: \(detail)" : "取消作业失败: \(detail)"
    }

    public func bannerUpdateAvailable(latestTag: String, current: String) -> String {
        let cur = current.hasPrefix("v") ? current : "v\(current)"
        if isEnglish {
            return "Update \(latestTag) available (current \(cur)) · brew upgrade --cask mira"
        }
        return "发现新版本 \(latestTag)（当前 \(cur)）· brew upgrade --cask mira"
    }

    public func bannerUpToDate(current: String) -> String {
        let cur = current.hasPrefix("v") ? current : "v\(current)"
        return isEnglish ? "Up to date (\(cur))" : "已是最新版本 \(cur)"
    }

    public func bannerUpdateFailed(_ detail: String) -> String {
        isEnglish ? "Update check failed: \(detail)" : "检查更新失败: \(detail)"
    }

    public func errorInvalidURL(_ path: String) -> String {
        "\(text(.errorInvalidURL)): \(path)"
    }

    public func aboutNewVersionBadge(_ latest: String) -> String {
        let tag = latest.hasPrefix("v") ? latest : "v\(latest)"
        return isEnglish ? "New version \(tag)" : "发现新版本 \(tag)"
    }

    public func offlinePageBody(address: String) -> String {
        if isEnglish {
            return "Click \"Start Gateway\" in the menu bar to confirm <code>\(address)</code> is online, then press ⌘R to reload."
        }
        return "请先在顶部菜单栏点击「启动后台网关」确认 <code>\(address)</code> 在线，然后按 ⌘R 刷新。"
    }

    public func bannerDropUnsupported(_ filename: String) -> String {
        isEnglish ? "Unsupported file type: \(filename)" : "不支持拖入该文件格式: \(filename)"
    }

    public func bannerDropRouted(kind: String, filename: String) -> String {
        if isEnglish {
            let target = kind == "audio" ? "Voice ASR" : "Image Studio"
            return "Sent \(filename) to \(target)"
        }
        let target = kind == "audio" ? "语音识别" : "图像参考"
        return "已发送 \(filename) 至\(target)"
    }

    public func widgetHotCount(_ count: Int) -> String {
        isEnglish ? "\(count) hot" : "\(count) 热驻"
    }

    public func widgetHotModels(_ count: Int) -> String {
        isEnglish ? "\(count) hot models" : "\(count) 热驻模型"
    }

    public func widgetTodayJobs(_ count: Int) -> String {
        isEnglish ? "\(count) jobs today" : "今日 \(count) 作业"
    }

    public func widgetMediaBreakdown(image: Int, video: Int, music: Int, voice: Int) -> String {
        if isEnglish {
            return "Img \(image) · Vid \(video) · Mus \(music) · Vox \(voice)"
        }
        return "图 \(image) · 视 \(video) · 乐 \(music) · 声 \(voice)"
    }

    public func widgetHubSummary(jobs: Int, tokens: String, media: Int) -> String {
        if isEnglish {
            return "\(jobs) jobs today · \(tokens) tok · \(media) media"
        }
        return "今日 \(jobs) 作业 · \(tokens) tok · \(media) 媒体"
    }

    public func lastUpdatedAt(_ time: String) -> String {
        isEnglish ? "Updated \(time)" : "更新于 \(time)"
    }

    public func widgetOfflineAt(_ time: String) -> String {
        isEnglish ? "Offline · \(time)" : "离线 · \(time)"
    }

    public func widgetStaleAt(_ time: String) -> String {
        isEnglish ? "Stale · \(time)" : "陈旧 · \(time)"
    }

    public func notificationJobBody(modality: String, model: String, error: String?) -> String {
        if let error, !error.isEmpty {
            return "\(model) (\(modality)) — \(error)"
        }
        return isEnglish ? "\(model) (\(modality)) finished." : "\(model) (\(modality)) 已完成。"
    }

    // MARK: - Lookup Tables

    public static let zhTable: [Key: String] = [
        .menuAbout: "关于 Mira",
        .menuCheckUpdates: "检查更新…",
        .menuSettings: "偏好设置…",
        .menuHideMira: "隐藏 Mira",
        .menuHideOthers: "隐藏其他",
        .menuShowAll: "全部显示",
        .menuQuitMira: "退出 Mira",
        .menuEdit: "编辑",
        .menuUndo: "撤销",
        .menuRedo: "重做",
        .menuCut: "剪切",
        .menuCopy: "拷贝",
        .menuPaste: "粘贴",
        .menuSelectAll: "全选",
        .menuView: "显示",
        .menuReloadStudio: "重新加载工坊",
        .menuOpenInBrowser: "在浏览器中打开",
        .menuActualSize: "实际大小",
        .menuZoomIn: "放大",
        .menuZoomOut: "缩小",
        .menuWindow: "窗口",
        .menuMinimize: "最小化",
        .menuCloseWindow: "关闭窗口",

        .statusLive: "实时",
        .statusOnline: "在线",
        .statusOffline: "离线",
        .statusStale: "数据陈旧",
        .statusPolling: "轮询",
        .statusRealtimeSSE: "SSE 实时",
        .refreshTooltip: "刷新状态",
        .gatewayStoppedTitle: "后台网关未运行",
        .startGatewayButton: "启动后台网关",
        .waitingTelemetry: "等待遥测…",

        .sectionComputeNodes: "算力节点",
        .thermalNominal: "正常",
        .thermalWarm: "温热",
        .thermalHot: "高温",
        .wslReleaseVRAM: "释放显存",
        .wslDisabled: "未启用",
        .wslStandbyHint: "待机 · 按需通过 SSH 拉起",
        .wslNotEnabledHint: "未在 mira.toml 中启用",
        .colabWake: "唤醒",
        .colabSleep: "休眠",
        .colabReady: "就绪",
        .colabWaking: "唤醒中",
        .colabRunning: "运行中",
        .colabSleeping: "休眠",
        .colabElasticHint: "按需弹性算力",
        .colabNotEnabled: "未启用",

        .sectionHotModels: "本地热驻模型",
        .noLocalModels: "未发现本地 Splash 模型",
        .gatewayOfflineLabel: "网关离线",
        .modelRelease: "释放",
        .modelLoad: "加载",
        .modelPinned: "已常驻",
        .modelPin: "常驻",
        .modelLoaded: "已加载",
        .modelLoading: "加载中",
        .modelReleased: "已释放",
        .modelInflightHelp: "存在进行中请求，暂不可释放",
        .modelReleaseHelp: "释放显存",
        .modelLoadHelp: "预加载到统一内存",
        .modelUnpinHelp: "点击取消常驻",
        .modelPinHelp: "固定在热驻槽位，避免 LRU 自动淘汰",

        .sectionActiveJobs: "当前任务",
        .jobCancel: "取消",
        .jobPaused: "已暂停",
        .jobCancelling: "取消中…",

        .openDesktopStudio: "打开 Mira 桌面工坊",
        .openInBrowser: "在浏览器打开",
        .checkingUpdates: "检查中…",
        .checkForUpdates: "检查更新",
        .aboutMira: "关于 Mira",
        .settings: "偏好设置",
        .quitMira: "退出 Mira",
        .quitMiraHelp: "退出桌面客户端（后台网关 mira serve 保持运行）",
        .dropFileHint: "松开以将图片或音频送入工坊",

        .settingsTitle: "Mira 偏好设置",
        .settingsSubtitle: "客户端只读消费 ~/.config/mira/mira.toml",
        .settingsGatewayAddress: "网关地址",
        .settingsGatewayStatus: "网关状态",
        .settingsConfigFile: "配置文件",
        .settingsShowMemoryTitle: "在菜单栏显示 Mac 内存占比",
        .settingsShowMemorySubtitle: "关闭时仅显示极简星标，避免刘海屏拥挤",
        .settingsGlobalHotkeyTitle: "全局快捷键 (⌘⇧M)",
        .settingsGlobalHotkeySubtitle: "在任意应用中快速呼出或隐藏 Mira 桌面工坊",
        .settingsNotificationsTitle: "作业完成系统通知",
        .settingsNotificationsSubtitle: "媒体与工作流作业完成或失败时推送 macOS 通知",
        .settingsEnergyModeTitle: "本地算力节能模式",
        .settingsEnergyModeSubtitle: "动态调节 Splash GPU 占比，降低风扇噪音与功耗",
        .settingsEnergyFull: "全速 100%",
        .settingsEnergyBalanced: "均衡 75%",
        .settingsEnergyQuiet: "静音 50%",
        .settingsEnergyOfflineHint: "网关离线或版本不支持，恢复在线后可实时调节",
        .settingsEnergyApplyFailed: "部分引擎未应用目标占比。",
        .settingsEnergySaveFailed: "目标占比未能保存。",
        .settingsOpenConfig: "打开配置文件",
        .settingsReloadConfig: "重新加载配置",
        .settingsFooterHint: "提示：关闭工坊窗口后 30 秒内可零延迟热恢复，超时自动销毁 WebView 回收内存；退出客户端不会停止后台网关 mira serve。",

        .aboutTagline: "多节点、多模态个人本地 AI 算力中枢",
        .aboutDownload: "下载",
        .aboutCannotReachReleases: "暂时无法连接 GitHub Releases",
        .aboutNativeClient: "Native macOS Client",
        .aboutDaemonVersion: "后台网关",
        .aboutAppVersion: "客户端",
        .aboutBrewUpgradeHint: "brew upgrade --cask mira",

        .toolbarReload: "重新加载",
        .toolbarReloadTooltip: "重新加载 (⌘R)",
        .toolbarBrowser: "在浏览器打开",
        .toolbarBrowserTooltip: "在系统浏览器中打开 Mira Studio",
        .toolbarSettings: "偏好设置",
        .toolbarSettingsTooltip: "偏好设置 (⌘,)",
        .alertOK: "好",
        .alertConfirm: "确认",
        .alertCancel: "取消",
        .offlinePageTitle: "无法连接到 Mira 后台网关",
        .offlinePageRetry: "立即重试",

        .bannerStartingGateway: "正在启动后台网关…",
        .bannerGatewayStartedWait: "已拉起网关进程，请稍候点击刷新",
        .bannerWSLReleased: "已释放 WSL 显存",
        .bannerColabSleepSent: "已发送 Colab 休眠指令",
        .bannerColabWakeSent: "已触发 Colab 唤醒",
        .bannerUpdateCheckFailed: "检查更新失败，请检查网络连接",
        .bannerOpenReleasePage: "前往发布页",
        .bannerRetry: "重试",
        .errorInvalidResponse: "网关响应异常",
        .errorInvalidURL: "无效请求路径",
        .notificationJobSucceededTitle: "Mira 作业已完成",
        .notificationJobFailedTitle: "Mira 作业失败",

        .widgetPulseTitle: "Mira 脉搏",
        .widgetNodesTitle: "三节点算力",
        .widgetHubTitle: "Mira 算力中枢",
        .widgetGatewayStopped: "网关已停止",
        .widgetMacLocal: "Mac 本地",
        .widgetWslUnreachable: "未连通",
        .widgetWslStandby: "RTX 算力待机",
        .widgetColabClosed: "关闭",
        .widgetColabCloudGPU: "弹性云端 GPU",
        .widgetRecentJobs: "最近作业",
        .widgetNoRecentJobs: "暂无近期作业记录",
        .widgetStartDaemonHint: "启动 mira serve 后自动同步作业",
        .widgetOpenStudio: "打开工坊",
        .widgetReleaseWSL: "释放 WSL 显存",
        .widgetWakeColab: "唤醒 Colab",
        .widgetSleepColab: "休眠 Colab",
        .widgetHubOfflineSubtitle: "后台网关未运行 · 点击下方打开工坊",
        .pressureNormal: "平稳",
        .pressureElevated: "偏高",
        .pressureCritical: "紧张",
        .pressureIdle: "待机",
    ]

    public static let enTable: [Key: String] = [
        .menuAbout: "About Mira",
        .menuCheckUpdates: "Check for Updates…",
        .menuSettings: "Settings…",
        .menuHideMira: "Hide Mira",
        .menuHideOthers: "Hide Others",
        .menuShowAll: "Show All",
        .menuQuitMira: "Quit Mira",
        .menuEdit: "Edit",
        .menuUndo: "Undo",
        .menuRedo: "Redo",
        .menuCut: "Cut",
        .menuCopy: "Copy",
        .menuPaste: "Paste",
        .menuSelectAll: "Select All",
        .menuView: "View",
        .menuReloadStudio: "Reload Studio",
        .menuOpenInBrowser: "Open in Browser",
        .menuActualSize: "Actual Size",
        .menuZoomIn: "Zoom In",
        .menuZoomOut: "Zoom Out",
        .menuWindow: "Window",
        .menuMinimize: "Minimize",
        .menuCloseWindow: "Close Window",

        .statusLive: "Live",
        .statusOnline: "Online",
        .statusOffline: "Offline",
        .statusStale: "Stale",
        .statusPolling: "Polling",
        .statusRealtimeSSE: "SSE Live",
        .refreshTooltip: "Refresh status",
        .gatewayStoppedTitle: "Gateway Stopped",
        .startGatewayButton: "Start Gateway",
        .waitingTelemetry: "Waiting for telemetry…",

        .sectionComputeNodes: "Compute Nodes",
        .thermalNominal: "Normal",
        .thermalWarm: "Warm",
        .thermalHot: "Hot",
        .wslReleaseVRAM: "Release VRAM",
        .wslDisabled: "Disabled",
        .wslStandbyHint: "Standby · wakes on demand via SSH",
        .wslNotEnabledHint: "Disabled in mira.toml",
        .colabWake: "Wake",
        .colabSleep: "Sleep",
        .colabReady: "Ready",
        .colabWaking: "Waking",
        .colabRunning: "Busy",
        .colabSleeping: "Asleep",
        .colabElasticHint: "On-demand elastic GPU",
        .colabNotEnabled: "Disabled",

        .sectionHotModels: "Local Hot Models",
        .noLocalModels: "No local Splash models found",
        .gatewayOfflineLabel: "Gateway offline",
        .modelRelease: "Release",
        .modelLoad: "Load",
        .modelPinned: "Pinned",
        .modelPin: "Pin",
        .modelLoaded: "Loaded",
        .modelLoading: "Loading",
        .modelReleased: "Released",
        .modelInflightHelp: "In-flight requests active; cannot release yet",
        .modelReleaseHelp: "Release unified memory",
        .modelLoadHelp: "Preload into unified memory",
        .modelUnpinHelp: "Click to unpin",
        .modelPinHelp: "Pin in hot slot to prevent LRU eviction",

        .sectionActiveJobs: "Active Jobs",
        .jobCancel: "Cancel",
        .jobPaused: "Paused",
        .jobCancelling: "Cancelling…",

        .openDesktopStudio: "Open Mira Studio",
        .openInBrowser: "Browser",
        .checkingUpdates: "Checking…",
        .checkForUpdates: "Updates",
        .aboutMira: "About",
        .settings: "Settings",
        .quitMira: "Quit Mira",
        .quitMiraHelp: "Quit desktop client (background mira serve keeps running)",
        .dropFileHint: "Drop image or audio to open in Studio",

        .settingsTitle: "Mira Settings",
        .settingsSubtitle: "Read-only client backed by ~/.config/mira/mira.toml",
        .settingsGatewayAddress: "Gateway URL",
        .settingsGatewayStatus: "Gateway Status",
        .settingsConfigFile: "Config File",
        .settingsShowMemoryTitle: "Show Mac Memory % in Menu Bar",
        .settingsShowMemorySubtitle: "Keep only the minimal star icon when off",
        .settingsGlobalHotkeyTitle: "Global Hotkey (⌘⇧M)",
        .settingsGlobalHotkeySubtitle: "Toggle Mira Studio window from any app",
        .settingsNotificationsTitle: "Job Completion Notifications",
        .settingsNotificationsSubtitle: "Send macOS notifications when media jobs finish or fail",
        .settingsEnergyModeTitle: "Local Energy Mode",
        .settingsEnergyModeSubtitle: "Adjust live Splash GPU share to reduce fan noise and heat",
        .settingsEnergyFull: "Full 100%",
        .settingsEnergyBalanced: "Balanced 75%",
        .settingsEnergyQuiet: "Quiet 50%",
        .settingsEnergyOfflineHint: "Gateway offline or unsupported; available when online",
        .settingsEnergyApplyFailed: "Some engines could not apply the target share.",
        .settingsEnergySaveFailed: "The target share could not be saved.",
        .settingsOpenConfig: "Open Config",
        .settingsReloadConfig: "Reload Config",
        .settingsFooterHint: "Tip: Studio stays warm for 30s after closing for instant reopen, then destroys WebView to keep idle RAM minimal. Quitting Mira leaves mira serve running.",

        .aboutTagline: "Multi-Node, Multimodal Personal Local AI Hub",
        .aboutDownload: "Download",
        .aboutCannotReachReleases: "Unable to reach GitHub Releases",
        .aboutNativeClient: "Native macOS Client",
        .aboutDaemonVersion: "Daemon",
        .aboutAppVersion: "App",
        .aboutBrewUpgradeHint: "brew upgrade --cask mira",

        .toolbarReload: "Reload",
        .toolbarReloadTooltip: "Reload Studio (⌘R)",
        .toolbarBrowser: "Open in Browser",
        .toolbarBrowserTooltip: "Open Mira Studio in default browser",
        .toolbarSettings: "Settings",
        .toolbarSettingsTooltip: "Settings (⌘,)",
        .alertOK: "OK",
        .alertConfirm: "Confirm",
        .alertCancel: "Cancel",
        .offlinePageTitle: "Cannot Connect to Mira Gateway",
        .offlinePageRetry: "Retry Now",

        .bannerStartingGateway: "Starting background gateway…",
        .bannerGatewayStartedWait: "Gateway process started; click Refresh shortly",
        .bannerWSLReleased: "Released WSL CUDA VRAM",
        .bannerColabSleepSent: "Sent Colab sleep command",
        .bannerColabWakeSent: "Triggered Colab wake",
        .bannerUpdateCheckFailed: "Update check failed; check network connection",
        .bannerOpenReleasePage: "Release Page",
        .bannerRetry: "Retry",
        .errorInvalidResponse: "Unexpected gateway response",
        .errorInvalidURL: "Invalid request path",
        .notificationJobSucceededTitle: "Mira Job Completed",
        .notificationJobFailedTitle: "Mira Job Failed",

        .widgetPulseTitle: "Mira Pulse",
        .widgetNodesTitle: "3-Node Compute",
        .widgetHubTitle: "Mira Hub",
        .widgetGatewayStopped: "Gateway Stopped",
        .widgetMacLocal: "Mac Local",
        .widgetWslUnreachable: "Unreachable",
        .widgetWslStandby: "RTX Standby",
        .widgetColabClosed: "Off",
        .widgetColabCloudGPU: "Elastic Cloud GPU",
        .widgetRecentJobs: "Recent Jobs",
        .widgetNoRecentJobs: "No recent jobs",
        .widgetStartDaemonHint: "Start mira serve to sync recent jobs",
        .widgetOpenStudio: "Open Studio",
        .widgetReleaseWSL: "Release VRAM",
        .widgetWakeColab: "Wake Colab",
        .widgetSleepColab: "Sleep Colab",
        .widgetHubOfflineSubtitle: "Gateway stopped · Open Studio below",
        .pressureNormal: "Normal",
        .pressureElevated: "Elevated",
        .pressureCritical: "Critical",
        .pressureIdle: "Idle",
    ]
}
