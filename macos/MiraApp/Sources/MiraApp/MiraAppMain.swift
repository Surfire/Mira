import AppKit
import MiraCore
import SwiftUI

@MainActor
final class MiraAppDelegate: NSObject, NSApplicationDelegate {
    let store: MiraStore
    let windowManager: AppWindowManager

    override init() {
        let store = MiraStore()
        self.store = store
        self.windowManager = AppWindowManager(store: store)
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        installMainMenu()
        store.start()

        if CommandLine.arguments.contains("--open-studio") {
            windowManager.openStudio()
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            windowManager.openStudio()
        }
        return true
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        for url in urls where url.scheme?.lowercased() == "mira" {
            let host = url.host?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            let pathTab = url.pathComponents.first(where: { $0 != "/" && !$0.isEmpty })
            let tab: String? = (host == "studio" || host == "open" || host.isEmpty) ? pathTab : host
            windowManager.openStudio(viewTab: tab)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        // Quit only the macOS desktop client; leave background `mira serve` running untouched.
        store.stop()
    }

    // MARK: - Native macOS Menu Bar (active when Studio / About / Settings window is open)

    private func installMainMenu() {
        let mainMenu = NSMenu(title: "MainMenu")

        // App Menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu(title: "Mira")
        appMenu.addItem(withTitle: "关于 Mira", action: #selector(menuOpenAbout(_:)), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: "检查更新…", action: #selector(menuCheckUpdates(_:)), keyEquivalent: "").target = self
        appMenu.addItem(.separator())

        let settingsItem = appMenu.addItem(withTitle: "偏好设置…", action: #selector(menuOpenSettings(_:)), keyEquivalent: ",")
        settingsItem.target = self
        appMenu.addItem(.separator())

        appMenu.addItem(withTitle: "隐藏 Mira", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(
            withTitle: "隐藏其他",
            action: #selector(NSApplication.hideOtherApplications(_:)),
            keyEquivalent: "h"
        )
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(withTitle: "全部显示", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "退出 Mira", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // Edit Menu (enables standard ⌘C / ⌘V / ⌘X / ⌘A / ⌘Z inside WKWebView inputs)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "编辑")
        editMenu.addItem(withTitle: "撤销", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = editMenu.addItem(withTitle: "重做", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "剪切", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷贝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "粘贴", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全选", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // View Menu (⌘R reload, open in browser, zoom)
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "显示")
        let reload = viewMenu.addItem(withTitle: "重新加载工坊", action: #selector(menuReloadStudio(_:)), keyEquivalent: "r")
        reload.target = self
        let openBrowser = viewMenu.addItem(withTitle: "在浏览器中打开", action: #selector(menuOpenInBrowser(_:)), keyEquivalent: "o")
        openBrowser.keyEquivalentModifierMask = [.command, .shift]
        openBrowser.target = self
        viewMenu.addItem(.separator())
        let actualSize = viewMenu.addItem(withTitle: "实际大小", action: #selector(menuResetZoom(_:)), keyEquivalent: "0")
        actualSize.target = self
        let zoomIn = viewMenu.addItem(withTitle: "放大", action: #selector(menuZoomIn(_:)), keyEquivalent: "+")
        zoomIn.target = self
        let zoomOut = viewMenu.addItem(withTitle: "缩小", action: #selector(menuZoomOut(_:)), keyEquivalent: "-")
        zoomOut.target = self
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        // Window Menu
        let windowItem = NSMenuItem()
        let windowMenu = NSMenu(title: "窗口")
        windowMenu.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windowItem.submenu = windowMenu
        mainMenu.addItem(windowItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = windowMenu
    }

    @objc private func menuOpenAbout(_ sender: Any?) {
        windowManager.openAbout()
    }

    @objc private func menuOpenSettings(_ sender: Any?) {
        windowManager.openSettings()
    }

    @objc private func menuCheckUpdates(_ sender: Any?) {
        windowManager.openAbout()
        Task { await store.checkForUpdates(force: true) }
    }

    @objc private func menuReloadStudio(_ sender: Any?) {
        windowManager.reloadStudio()
    }

    @objc private func menuOpenInBrowser(_ sender: Any?) {
        NSWorkspace.shared.open(store.config.baseURL)
    }

    @objc private func menuResetZoom(_ sender: Any?) {
        windowManager.resetZoom()
    }

    @objc private func menuZoomIn(_ sender: Any?) {
        windowManager.zoomIn()
    }

    @objc private func menuZoomOut(_ sender: Any?) {
        windowManager.zoomOut()
    }
}

@main
struct MiraApp: App {
    @NSApplicationDelegateAdaptor(MiraAppDelegate.self) private var delegate

    var body: some Scene {
        MenuBarExtra {
            MenuBarPopoverView(
                store: delegate.store,
                onOpenStudio: { delegate.windowManager.openStudio() },
                onOpenAbout: { delegate.windowManager.openAbout() },
                onOpenSettings: { delegate.windowManager.openSettings() },
                onQuitApp: { NSApp.terminate(nil) }
            )
        } label: {
            MenuBarLabelView(store: delegate.store)
        }
        .menuBarExtraStyle(.window)
    }
}

private struct MenuBarLabelView: View {
    var store: MiraStore
    private let iconImage: NSImage = MenuBarIconLoader.templateImage()

    var body: some View {
        HStack(spacing: 3) {
            Image(nsImage: iconImage)

            if !store.activeJobs.isEmpty {
                Image(systemName: "circle.fill")
                    .font(.system(size: 5))
                Text("\(store.activeJobs.count)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
            } else if store.showMemoryInMenuBar, let mac = store.telemetry?.mac, mac.totalGb > 0 {
                Text("\(mac.usedPercentage)%")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .monospacedDigit()
            }
        }
    }
}
