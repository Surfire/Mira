import AppKit
import MiraCore
import SwiftUI
import WebKit

private extension NSToolbarItem.Identifier {
    static let miraReload = NSToolbarItem.Identifier("io.mira.studio.toolbar.reload")
    static let miraBrowser = NSToolbarItem.Identifier("io.mira.studio.toolbar.browser")
    static let miraSettings = NSToolbarItem.Identifier("io.mira.studio.toolbar.settings")
}

/// Manages on-demand desktop windows (Studio WKWebView, About, Settings)
/// and dynamically switches `NSApp.activationPolicy` between `.regular` (window open)
/// and `.accessory` (menu bar only, `<35 MB` idle RAM).
@MainActor
final class AppWindowManager: NSObject {
    private let store: MiraStore
    private var studioWindow: NSWindow?
    private var webView: WKWebView?
    private var dragStrip: WindowDragStripView?
    private var aboutWindow: NSWindow?
    private var settingsWindow: NSWindow?
    private var pendingViewTab: String?

    init(store: MiraStore) {
        self.store = store
        super.init()
    }

    var hasVisibleDesktopWindow: Bool {
        studioWindow != nil || aboutWindow != nil || settingsWindow != nil
    }

    // MARK: - Studio Window (On-Demand WKWebView)

    func openStudio(viewTab: String? = nil) {
        if let tab = viewTab, !tab.isEmpty {
            pendingViewTab = Self.normalizedTabName(tab)
        }

        if let existing = studioWindow {
            promoteToRegularAndActivate(existing)
            if let tab = pendingViewTab {
                navigateStudioTab(tab)
                pendingViewTab = nil
            }
            return
        }

        let wv = createStudioWebView()
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 840),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "Mira Studio"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.toolbarStyle = .unifiedCompact
        window.isMovableByWindowBackground = false
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 960, height: 640)
        window.backgroundColor = MiraPalette.dynamicWindowNSColor()
        window.setFrameAutosaveName("MiraStudioMainWindow")
        if !window.setFrameUsingName("MiraStudioMainWindow") {
            window.center()
        }

        let toolbar = NSToolbar(identifier: NSToolbar.Identifier("io.mira.studio.toolbar"))
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        toolbar.showsBaselineSeparator = false
        window.toolbar = toolbar

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 840))
        wv.translatesAutoresizingMaskIntoConstraints = false
        container.addSubview(wv)
        NSLayoutConstraint.activate([
            wv.topAnchor.constraint(equalTo: container.topAnchor),
            wv.bottomAnchor.constraint(equalTo: container.bottomAnchor),
            wv.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            wv.trailingAnchor.constraint(equalTo: container.trailingAnchor),
        ])

        let strip = WindowDragStripView.install(
            in: container,
            leadingInset: WindowDragStripView.defaultLeadingInset,
            trailingInset: WindowDragStripView.defaultTrailingInset,
            height: WindowDragStripView.defaultHeight
        )

        window.contentView = container
        window.delegate = self

        self.webView = wv
        self.dragStrip = strip
        self.studioWindow = window

        let request = URLRequest(
            url: store.config.baseURL,
            cachePolicy: .reloadIgnoringLocalCacheData,
            timeoutInterval: 15
        )
        wv.load(request)

        promoteToRegularAndActivate(window)
    }

    func reloadStudio() {
        guard let webView else { return }
        if webView.url == nil || webView.url?.absoluteString == "about:blank" {
            webView.load(URLRequest(url: store.config.baseURL, cachePolicy: .reloadIgnoringLocalCacheData))
        } else {
            webView.reloadFromOrigin()
        }
    }

    func resetZoom() {
        webView?.pageZoom = 1.0
    }

    func zoomIn() {
        guard let webView else { return }
        webView.pageZoom = min(webView.pageZoom + 0.1, 2.0)
    }

    func zoomOut() {
        guard let webView else { return }
        webView.pageZoom = max(webView.pageZoom - 0.1, 0.7)
    }

    // MARK: - About Window

    func openAbout() {
        if let existing = aboutWindow {
            promoteToRegularAndActivate(existing)
            return
        }

        let hosting = NSHostingController(rootView: AboutView(store: store))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 340, height: 356),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "关于 Mira"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.backgroundColor = MiraPalette.dynamicWindowNSColor()
        window.contentViewController = hosting
        window.delegate = self
        window.center()

        aboutWindow = window
        promoteToRegularAndActivate(window)
    }

    // MARK: - Settings Window

    func openSettings() {
        if let existing = settingsWindow {
            promoteToRegularAndActivate(existing)
            return
        }

        let hosting = NSHostingController(rootView: SettingsView(store: store))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 400, height: 300),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "Mira 偏好设置"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.backgroundColor = MiraPalette.dynamicWindowNSColor()
        window.contentViewController = hosting
        window.delegate = self
        window.center()

        settingsWindow = window
        promoteToRegularAndActivate(window)
    }

    // MARK: - Private Helpers

    private func createStudioWebView() -> WKWebView {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()
        let cacheTypes: Set<String> = [WKWebsiteDataTypeDiskCache, WKWebsiteDataTypeMemoryCache]
        config.websiteDataStore.removeData(ofTypes: cacheTypes, modifiedSince: .distantPast) {}
        config.mediaTypesRequiringUserActionForPlayback = []
        config.preferences.isElementFullscreenEnabled = true

        let controller = WKUserContentController()
        controller.addUserScript(
            WKUserScript(
                source: WindowDragStripView.macOSClassInjectionScript,
                injectionTime: .atDocumentStart,
                forMainFrameOnly: true
            )
        )

        let tokenJSON = Self.jsStringLiteral(store.config.apiKey)
        let shellScript = """
        (function() {
          try {
            document.documentElement.classList.add('mira-macos-app');
            if (!document.getElementById('mira-macos-chrome-fallback') && document.head) {
              const style = document.createElement('style');
              style.id = 'mira-macos-chrome-fallback';
              style.textContent = `
                html.mira-macos-app .sidebar { padding-top: 38px; }
                html.mira-macos-app .canvas { padding-top: 40px; }
              `;
              document.head.insertBefore(style, document.head.firstChild);
            }
            const input = document.getElementById('api-key-input');
            const cfgToken = \(tokenJSON);
            if (input && cfgToken && (!input.value || input.value === 'splash')) {
              input.value = cfgToken;
            }
          } catch (_) {}
        })();
        """
        controller.addUserScript(
            WKUserScript(source: shellScript, injectionTime: .atDocumentEnd, forMainFrameOnly: true)
        )
        config.userContentController = controller

        let wv = WKWebView(frame: .zero, configuration: config)
        wv.navigationDelegate = self
        wv.uiDelegate = self
        wv.allowsBackForwardNavigationGestures = false
        wv.setValue(false, forKey: "drawsBackground")
        return wv
    }

    /// Destroys the Studio `WKWebView` cleanly so WebKit terminates the `WebContent` helper process
    /// and resident RAM drops back down to pure menu-bar levels (`<35 MB`).
    private func destroyStudioWebView() {
        dragStrip?.removeFromSuperview()
        dragStrip = nil
        guard let wv = webView else { return }
        wv.stopLoading()
        wv.pauseAllMediaPlayback(completionHandler: nil)
        wv.navigationDelegate = nil
        wv.uiDelegate = nil
        wv.configuration.userContentController.removeAllUserScripts()
        wv.removeFromSuperview()
        webView = nil
        URLCache.shared.removeAllCachedResponses()
    }

    private func promoteToRegularAndActivate(_ window: NSWindow) {
        // Close any open MenuBarExtra panel cleanly before focusing a desktop window.
        for panel in NSApp.windows where panel.isVisible && panel !== studioWindow && panel !== aboutWindow && panel !== settingsWindow {
            if String(describing: type(of: panel)).contains("MenuBarExtra") {
                panel.orderOut(nil)
            }
        }
        if NSApp.activationPolicy() != .regular {
            NSApp.setActivationPolicy(.regular)
        }
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    private func demoteToAccessoryIfIdle() {
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.hasVisibleDesktopWindow else { return }
            if NSApp.activationPolicy() != .accessory {
                NSApp.setActivationPolicy(.accessory)
            }
        }
    }

    private func navigateStudioTab(_ tab: String) {
        let tabJSON = Self.jsStringLiteral(tab)
        let script = "document.querySelector('[data-view=' + \(tabJSON) + ']')?.click();"
        webView?.evaluateJavaScript(script, completionHandler: nil)
    }

    private static func normalizedTabName(_ raw: String) -> String {
        switch raw.lowercased() {
        case "nodes", "workflows", "models":
            return "models"
        case "chat", "image", "video", "music", "voice", "overview":
            return raw.lowercased()
        default:
            return "overview"
        }
    }

    private static func jsStringLiteral(_ value: String) -> String {
        if let data = try? JSONEncoder().encode(value),
           let encoded = String(data: data, encoding: .utf8) {
            return encoded
        }
        return "\"\""
    }

    // MARK: - Toolbar Actions

    @objc private func toolbarReload(_ sender: Any?) {
        reloadStudio()
    }

    @objc private func toolbarOpenBrowser(_ sender: Any?) {
        NSWorkspace.shared.open(store.config.baseURL)
    }

    @objc private func toolbarOpenSettings(_ sender: Any?) {
        openSettings()
    }
}

// MARK: - NSWindowDelegate

extension AppWindowManager: NSWindowDelegate {
    func windowWillClose(_ notification: Notification) {
        guard let closed = notification.object as? NSWindow else { return }

        if closed === studioWindow {
            destroyStudioWebView()
            closed.toolbar = nil
            closed.contentView = nil
            closed.delegate = nil
            studioWindow = nil
            pendingViewTab = nil
        } else if closed === aboutWindow {
            closed.contentViewController = nil
            closed.delegate = nil
            aboutWindow = nil
        } else if closed === settingsWindow {
            closed.contentViewController = nil
            closed.delegate = nil
            settingsWindow = nil
        }

        demoteToAccessoryIfIdle()
    }
}

// MARK: - NSToolbarDelegate

extension AppWindowManager: NSToolbarDelegate {
    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, .miraReload, .miraBrowser, .miraSettings]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, .miraReload, .miraBrowser, .miraSettings]
    }

    func toolbar(
        _ toolbar: NSToolbar,
        itemForItemIdentifier itemIdentifier: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        let item = NSToolbarItem(itemIdentifier: itemIdentifier)
        switch itemIdentifier {
        case .miraReload:
            item.label = "重新加载"
            item.toolTip = "重新加载 (⌘R)"
            item.image = NSImage(systemSymbolName: "arrow.clockwise", accessibilityDescription: "Reload")
            item.target = self
            item.action = #selector(toolbarReload(_:))
        case .miraBrowser:
            item.label = "在浏览器打开"
            item.toolTip = "在系统浏览器中打开 Mira Studio"
            item.image = NSImage(systemSymbolName: "safari", accessibilityDescription: "Open in Browser")
            item.target = self
            item.action = #selector(toolbarOpenBrowser(_:))
        case .miraSettings:
            item.label = "偏好设置"
            item.toolTip = "偏好设置 (⌘,)"
            item.image = NSImage(systemSymbolName: "gearshape", accessibilityDescription: "Settings")
            item.target = self
            item.action = #selector(toolbarOpenSettings(_:))
        default:
            return nil
        }
        return item
    }
}

// MARK: - WKNavigationDelegate

extension AppWindowManager: WKNavigationDelegate {
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        if let tab = pendingViewTab {
            navigateStudioTab(tab)
            pendingViewTab = nil
        }
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction
    ) async -> WKNavigationActionPolicy {
        if navigationAction.shouldPerformDownload {
            return .download
        }
        guard let url = navigationAction.request.url else {
            return .allow
        }
        if let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" {
            let host = url.host?.lowercased() ?? ""
            let isLocal = host == "127.0.0.1" || host == "localhost" || host == "::1" || host == store.config.host.lowercased()
            if !isLocal {
                NSWorkspace.shared.open(url)
                return .cancel
            }
        }
        return .allow
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse
    ) async -> WKNavigationResponsePolicy {
        if !navigationResponse.canShowMIMEType {
            return .download
        }
        return .allow
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        let nsError = error as NSError
        if nsError.code == NSURLErrorCancelled { return }
        let address = store.config.displayAddress
        let html = """
        <!doctype html>
        <html lang="zh-CN">
        <head>
        <meta charset="utf-8" />
        <style>
          :root { color-scheme: light dark; }
          body {
            margin: 0; height: 100vh; display: grid; place-items: center;
            font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
            background: #FAF8F5; color: #1C1917;
          }
          @media (prefers-color-scheme: dark) {
            body { background: #1B1B1E; color: #F4F4F6; }
            .card { background: #232327 !important; border-color: rgba(255,255,255,.08) !important; }
            .muted { color: #A9A9B4 !important; }
          }
          .card {
            max-width: 380px; padding: 28px; border-radius: 14px; text-align: center;
            background: #FFFFFF; border: 1px solid rgba(28,25,23,.08);
          }
          h2 { margin: 0 0 8px; font-size: 17px; }
          .muted { margin: 0 0 18px; font-size: 13px; color: #57534E; line-height: 1.5; }
          a.btn {
            display: inline-block; padding: 8px 18px; border-radius: 8px;
            background: #C47619; color: #fff; text-decoration: none; font-size: 13px; font-weight: 600;
          }
        </style>
        </head>
        <body>
          <div class="card">
            <h2>无法连接到 Mira 后台网关</h2>
            <p class="muted">请先在顶部菜单栏点击「启动后台网关」确认 <code>\(address)</code> 在线，然后按 ⌘R 刷新。</p>
            <a class="btn" href="http://\(address)/">立即重试</a>
          </div>
        </body>
        </html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }
}

// MARK: - WKUIDelegate

extension AppWindowManager: WKUIDelegate {
    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo
    ) async -> [URL]? {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        let response = panel.runModal()
        return response == .OK ? panel.urls : nil
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo
    ) async {
        let alert = NSAlert()
        alert.messageText = "Mira Studio"
        alert.informativeText = message
        alert.addButton(withTitle: "好")
        alert.runModal()
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo
    ) async -> Bool {
        let alert = NSAlert()
        alert.messageText = "Mira Studio"
        alert.informativeText = message
        alert.addButton(withTitle: "确认")
        alert.addButton(withTitle: "取消")
        return alert.runModal() == .alertFirstButtonReturn
    }
}

// MARK: - WKDownloadDelegate

extension AppWindowManager: WKDownloadDelegate {
    func download(
        _ download: WKDownload,
        decideDestinationUsing response: URLResponse,
        suggestedFilename: String
    ) async -> URL? {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.canCreateDirectories = true
        let result = panel.runModal()
        return result == .OK ? panel.url : nil
    }
}
