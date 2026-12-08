import AppKit
import MiraCore
import SwiftUI

@MainActor
public final class MiraAppDelegate: NSObject, NSApplicationDelegate {
    public let store: MiraStore
    public let windowManager: AppWindowManager
    public let hotkeyManager: GlobalHotkeyManager

    public override init() {
        let store = MiraStore()
        self.store = store
        self.windowManager = AppWindowManager(store: store)
        self.hotkeyManager = GlobalHotkeyManager()
        super.init()

        store.onGlobalHotkeyPreferenceChanged = { [weak self] enabled in
            self?.syncGlobalHotkey(enabled: enabled)
        }
        store.onLocaleChanged = { [weak self] _ in
            self?.installMainMenu()
        }
        store.notificationManager.onOpenJob = { [weak self] jobId in
            self?.windowManager.openStudio(jobId: jobId)
        }
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        installMainMenu()
        syncGlobalHotkey(enabled: store.globalHotkeyEnabled)
        store.start()

        if CommandLine.arguments.contains("--open-studio") {
            windowManager.openStudio()
        }
    }

    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            windowManager.openStudio()
        }
        return true
    }

    public func application(_ application: NSApplication, open urls: [URL]) {
        var fileURLs: [URL] = []
        for url in urls {
            if let deepLink = AppWindowManager.parseDeepLink(url) {
                windowManager.openStudio(viewTab: deepLink.tab, jobId: deepLink.jobId)
            } else if FileDropRouter.isSupportedFileURL(url) {
                fileURLs.append(url)
            }
        }
        if !fileURLs.isEmpty {
            windowManager.handleDroppedFileURLs(fileURLs)
        }
    }

    public func applicationWillTerminate(_ notification: Notification) {
        // Quit only the macOS desktop client; leave background `mira serve` running untouched.
        hotkeyManager.unregister()
        windowManager.shutdownForTermination()
        store.stop()
    }

    private func syncGlobalHotkey(enabled: Bool) {
        if enabled {
            hotkeyManager.register { [weak self] in
                self?.windowManager.toggleStudio()
            }
        } else {
            hotkeyManager.unregister()
        }
    }

    // MARK: - Native macOS Menu Bar (active when Studio / About / Settings window is open)

    public func installMainMenu() {
        let s = store.strings
        let mainMenu = NSMenu(title: "MainMenu")

        // App Menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu(title: "Mira")
        appMenu.addItem(withTitle: s.text(.menuAbout), action: #selector(menuOpenAbout(_:)), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: s.text(.menuCheckUpdates), action: #selector(menuCheckUpdates(_:)), keyEquivalent: "").target = self
        appMenu.addItem(.separator())

        let settingsItem = appMenu.addItem(withTitle: s.text(.menuSettings), action: #selector(menuOpenSettings(_:)), keyEquivalent: ",")
        settingsItem.target = self
        appMenu.addItem(.separator())

        appMenu.addItem(withTitle: s.text(.menuHideMira), action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(
            withTitle: s.text(.menuHideOthers),
            action: #selector(NSApplication.hideOtherApplications(_:)),
            keyEquivalent: "h"
        )
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(withTitle: s.text(.menuShowAll), action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: s.text(.menuQuitMira), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // Edit Menu (enables standard ⌘C / ⌘V / ⌘X / ⌘A / ⌘Z inside WKWebView inputs)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: s.text(.menuEdit))
        editMenu.addItem(withTitle: s.text(.menuUndo), action: Selector(("undo:")), keyEquivalent: "z")
        let redo = editMenu.addItem(withTitle: s.text(.menuRedo), action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: s.text(.menuCut), action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: s.text(.menuCopy), action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: s.text(.menuPaste), action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: s.text(.menuSelectAll), action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // View Menu (⌘R reload, open in browser, zoom)
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: s.text(.menuView))
        let reload = viewMenu.addItem(withTitle: s.text(.menuReloadStudio), action: #selector(menuReloadStudio(_:)), keyEquivalent: "r")
        reload.target = self
        let openBrowser = viewMenu.addItem(withTitle: s.text(.menuOpenInBrowser), action: #selector(menuOpenInBrowser(_:)), keyEquivalent: "o")
        openBrowser.keyEquivalentModifierMask = [.command, .shift]
        openBrowser.target = self
        viewMenu.addItem(.separator())
        let actualSize = viewMenu.addItem(withTitle: s.text(.menuActualSize), action: #selector(menuResetZoom(_:)), keyEquivalent: "0")
        actualSize.target = self
        let zoomIn = viewMenu.addItem(withTitle: s.text(.menuZoomIn), action: #selector(menuZoomIn(_:)), keyEquivalent: "+")
        zoomIn.target = self
        let zoomOut = viewMenu.addItem(withTitle: s.text(.menuZoomOut), action: #selector(menuZoomOut(_:)), keyEquivalent: "-")
        zoomOut.target = self
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        // Window Menu
        let windowItem = NSMenuItem()
        let windowMenu = NSMenu(title: s.text(.menuWindow))
        windowMenu.addItem(withTitle: s.text(.menuMinimize), action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: s.text(.menuCloseWindow), action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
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

public struct MenuBarLabelView: View {
    public var store: MiraStore
    private let iconImage: NSImage = MenuBarIconLoader.templateImage()

    public init(store: MiraStore) {
        self.store = store
    }

    public var body: some View {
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
