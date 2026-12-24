import AppKit
import MiraCore
import SwiftUI
import WebKit

private extension NSToolbarItem.Identifier {
    static let miraReload = NSToolbarItem.Identifier("io.mira.studio.toolbar.reload")
    static let miraBrowser = NSToolbarItem.Identifier("io.mira.studio.toolbar.browser")
    static let miraSettings = NSToolbarItem.Identifier("io.mira.studio.toolbar.settings")
}

private final class SettingsHostingController: NSHostingController<SettingsView> {
    private var resizingWindow = false

    override func viewDidLayout() {
        super.viewDidLayout()
        fitWindowToContent()
    }

    func fitWindowToContent() {
        guard !resizingWindow, let window = view.window else { return }
        resizingWindow = true
        defer { resizingWindow = false }

        let size = view.fittingSize
        guard size.width > 0, size.height > 0 else { return }
        let frame = window.frame
        var fitted = window.frameRect(forContentRect: NSRect(origin: .zero, size: size))
        fitted.origin = NSPoint(x: frame.minX, y: frame.maxY - fitted.height)
        if abs(frame.width - fitted.width) >= 1 || abs(frame.height - fitted.height) >= 1 {
            window.setFrame(fitted, display: window.isVisible)
        }
    }
}

/// Subclass of `WKWebView` that delegates drops to Web Studio's native DOM handlers once loaded,
/// falling back to `FileDropRouter` -> `window.__miraReceiveDrop` when the live page is not ready.
@MainActor
final class MiraStudioWebView: WKWebView {
    enum DropRoute: Equatable {
        case passToWeb
        case handleNatively([URL])
    }

    var shouldPassDropsToWeb: (() -> Bool)?
    var onReceiveDroppedFileURLs: (([URL]) -> Void)?

    override init(frame: CGRect, configuration: WKWebViewConfiguration) {
        super.init(frame: frame, configuration: configuration)
        registerForDraggedTypes([.fileURL])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func resolveDropRoute(for pasteboard: NSPasteboard) -> DropRoute {
        if shouldPassDropsToWeb?() == true {
            return .passToWeb
        }
        let urls = extractSupportedFileURLs(from: pasteboard)
        return urls.isEmpty ? .passToWeb : .handleNatively(urls)
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        switch resolveDropRoute(for: sender.draggingPasteboard) {
        case .handleNatively:
            return .copy
        case .passToWeb:
            return super.draggingEntered(sender)
        }
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        switch resolveDropRoute(for: sender.draggingPasteboard) {
        case let .handleNatively(urls):
            onReceiveDroppedFileURLs?(urls)
            return true
        case .passToWeb:
            return super.performDragOperation(sender)
        }
    }

    private func extractSupportedFileURLs(from pasteboard: NSPasteboard) -> [URL] {
        guard let urls = pasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) as? [URL] else {
            return []
        }
        return urls.filter { FileDropRouter.isSupportedFileURL($0) }
    }
}

/// Manages on-demand desktop windows (Studio WKWebView, About, Settings),
/// a cancellable 30s warm-reopen teardown grace timer, file drops, and dynamic
/// `NSApp.activationPolicy` switching (`.regular` when open, `.accessory` when idle `<35 MB` RAM).
@MainActor
public final class AppWindowManager: NSObject {
    public static let defaultTeardownGraceInterval: TimeInterval = 30.0

    private let store: MiraStore
    public let teardownGraceInterval: TimeInterval

    private var studioWindow: NSWindow?
    private var webView: MiraStudioWebView?
    private var dragStrip: WindowDragStripView?
    private var aboutWindow: NSWindow?
    private var settingsWindow: NSWindow?
    private var teardownTask: Task<Void, Never>?

    public private(set) var pendingViewTab: String?
    public private(set) var pendingJobId: String?
    public private(set) var pendingDrops: [DroppedFilePayload] = []
    public var pendingDrop: DroppedFilePayload? { pendingDrops.first }
    private enum StudioPage { case loading, offline, ready }
    private var studioPage: StudioPage = .loading
    private var canRetryOnCurrentConnection = true
    public var isStudioURLReady: Bool { studioPage == .ready }

    /// Test hooks for deterministic unit verification without requiring a live gateway.
    public var activeStreamCheckOverride: (() async -> Bool)?
    public var onStudioTeardownCompleted: (() -> Void)?
    internal var studioWebViewForTesting: MiraStudioWebView? { webView }

    public init(
        store: MiraStore,
        teardownGraceInterval: TimeInterval = AppWindowManager.defaultTeardownGraceInterval
    ) {
        self.store = store
        self.teardownGraceInterval = teardownGraceInterval
        super.init()
        store.onGatewayBecameOnline = { [weak self] in
            self?.canRetryOnCurrentConnection = true
            self?.recoverOfflineStudio()
        }
    }

    public var hasVisibleDesktopWindow: Bool {
        (studioWindow?.isVisible ?? false)
            || (aboutWindow?.isVisible ?? false)
            || (settingsWindow?.isVisible ?? false)
    }

    public var hasStudioWindowInstance: Bool {
        studioWindow != nil
    }

    public var hasScheduledTeardown: Bool {
        teardownTask != nil
    }

    // MARK: - Deep Link Parsing

    nonisolated public static func parseDeepLink(_ url: URL) -> (tab: String?, jobId: String?)? {
        guard url.scheme?.lowercased() == "mira" else { return nil }
        let host = url.host?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        let pathParts = url.pathComponents.filter { $0 != "/" && !$0.isEmpty }

        if host == "jobs", let jobId = pathParts.first, !jobId.isEmpty {
            return (tab: nil, jobId: jobId)
        }
        if host == "studio" || host == "open" || host.isEmpty {
            if pathParts.first?.lowercased() == "jobs", pathParts.count >= 2 {
                return (tab: nil, jobId: pathParts[1])
            }
            return (tab: pathParts.first, jobId: nil)
        }
        return (tab: host, jobId: nil)
    }

    nonisolated public static func normalizedTabName(_ raw: String) -> String {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "nodes", "workflows", "models", "jobs":
            return "models"
        case "chat", "image", "video", "music", "voice", "overview":
            return raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        default:
            return "overview"
        }
    }

    /// Returns `true` ONLY when `url` is a real Studio HTTP(S) page matching `baseURL`'s host & port
    /// (never `nil`, `about:blank`, or inline offline error HTML).
    nonisolated public static func isStudioURL(_ url: URL?, matching baseURL: URL) -> Bool {
        guard let url,
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let urlHost = url.host?.lowercased(),
              let baseHost = baseURL.host?.lowercased()
        else {
            return false
        }
        let urlPort = url.port ?? (scheme == "https" ? 443 : 80)
        let baseScheme = baseURL.scheme?.lowercased() ?? "http"
        let basePort = baseURL.port ?? (baseScheme == "https" ? 443 : 80)
        return urlHost == baseHost && urlPort == basePort
    }

    /// Returns `true` if `WKWebView` should load `url` in-place; HTTP(S) URLs outside the exact
    /// Studio host & port are handed off to the system browser instead.
    nonisolated public static func shouldAllowInStudioNavigation(_ url: URL?, matching baseURL: URL) -> Bool {
        guard let url else { return true }
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
            return true
        }
        return isStudioURL(url, matching: baseURL)
    }

    /// Returns `true` only when WebKit requests microphone-only capture from a loopback origin
    /// (`127.0.0.1`, `localhost`, or `::1`). Camera access and non-loopback origins are always denied.
    nonisolated public static func shouldGrantMediaCapturePermission(
        host: String?,
        type: WKMediaCaptureType
    ) -> Bool {
        guard type == .microphone, let rawHost = host else {
            return false
        }
        var normalized = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if normalized.hasPrefix("[") && normalized.hasSuffix("]") {
            normalized = String(normalized.dropFirst().dropLast())
        }
        return normalized == "127.0.0.1" || normalized == "localhost" || normalized == "::1"
    }

    // MARK: - Studio Window (On-Demand WKWebView + 30s Warm Grace Period)

    public func toggleStudio() {
        if let existing = studioWindow, existing.isVisible, NSApp.isActive {
            existing.performClose(nil)
            return
        }
        openStudio()
    }

    public func openStudio(viewTab: String? = nil, jobId: String? = nil) {
        cancelTeardownTimer()

        if let jobId, !jobId.isEmpty {
            pendingJobId = jobId
        }
        if let tab = viewTab, !tab.isEmpty {
            pendingViewTab = Self.normalizedTabName(tab)
        }

        if let existing = studioWindow {
            promoteToRegularAndActivate(existing)
            if isStudioURLReady {
                flushPendingStudioActions()
            } else if let webView, !webView.isLoading, !Self.isStudioURL(webView.url, matching: store.config.baseURL) {
                loadStudioBaseURL(in: webView)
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
        canRetryOnCurrentConnection = true

        loadStudioBaseURL(in: wv)
        promoteToRegularAndActivate(window)
    }

    public func handleDroppedFileURLs(_ urls: [URL]) {
        let supportedURLs = urls.filter { FileDropRouter.isSupportedFileURL($0) }
        guard let first = supportedURLs.first else {
            if let unsupported = urls.first {
                store.showBanner(store.strings.bannerDropUnsupported(unsupported.lastPathComponent), tone: .warning)
            }
            return
        }

        Task { [weak self] in
            let encoded: Result<[DroppedFilePayload], Error> = await Task.detached(priority: .userInitiated) {
                Result { try FileDropRouter.encodeFiles(at: supportedURLs) }
            }.value

            guard let self else { return }
            switch encoded {
            case let .success(payloads) where !payloads.isEmpty:
                let firstPayload = payloads[0]
                self.pendingDrops = payloads
                // Audio drops route to Voice ASR; image drops preserve active Chat/Video/Image view
                // and let `window.__miraReceiveDrop` handle view routing without kicking users off Chat/Video.
                let targetTab: String? = firstPayload.kind == .audio ? "voice" : nil
                self.openStudio(viewTab: targetTab)
                if self.isStudioURLReady {
                    self.flushPendingStudioActions()
                }
                let filenameLabel = payloads.count == 1
                    ? firstPayload.filename
                    : "\(firstPayload.filename) (+\(payloads.count - 1))"
                self.store.showBanner(
                    self.store.strings.bannerDropRouted(kind: firstPayload.kind.rawValue, filename: filenameLabel),
                    tone: .success
                )
            case .success:
                self.store.showBanner(self.store.strings.bannerDropUnsupported(first.lastPathComponent), tone: .warning)
            case let .failure(err):
                self.store.showBanner(err.localizedDescription, tone: .error)
            }
        }
    }

    public func reloadStudio() {
        guard let webView else { return }
        if !Self.isStudioURL(webView.url, matching: store.config.baseURL) {
            loadStudioBaseURL(in: webView)
        } else {
            webView.reload()
        }
    }

    public func resetZoom() {
        webView?.pageZoom = 1.0
    }

    public func zoomIn() {
        guard let webView else { return }
        webView.pageZoom = min(webView.pageZoom + 0.1, 2.0)
    }

    public func zoomOut() {
        guard let webView else { return }
        webView.pageZoom = max(webView.pageZoom - 0.1, 0.7)
    }

    public func closeStudioWindow() {
        studioWindow?.close()
    }

    public func shutdownForTermination() {
        cancelTeardownTimer()
        destroyStudioWindowNow()
    }

    // MARK: - About Window

    public func openAbout() {
        if let existing = aboutWindow {
            promoteToRegularAndActivate(existing)
            return
        }

        let hosting = NSHostingController(rootView: AboutView(store: store))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 356, height: 386),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = store.strings.text(.aboutMira)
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

    public func openSettings() {
        if let existing = settingsWindow {
            promoteToRegularAndActivate(existing)
            return
        }

        let window = Self.makeSettingsWindow(store: store)
        window.delegate = self
        window.center()
        settingsWindow = window
        promoteToRegularAndActivate(window)
    }

    static func makeSettingsWindow(store: MiraStore) -> NSWindow {
        let hosting = SettingsHostingController(rootView: SettingsView(store: store))
        hosting.sizingOptions = .intrinsicContentSize
        let window = NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable]
        window.title = store.strings.text(.settingsTitle)
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.backgroundColor = MiraPalette.dynamicWindowNSColor()
        hosting.view.layoutSubtreeIfNeeded()
        hosting.fitWindowToContent()
        return window
    }

    // MARK: - Testable Navigation & Teardown Hooks

    /// Processes completion of a navigation load; preserves `pendingViewTab`/`pendingJobId`/`pendingDrop`
    /// when `url` is NOT the real Studio origin (e.g., inline offline error HTML `about:blank`).
    public func handleDidFinishNavigation(url: URL?) {
        guard Self.isStudioURL(url, matching: store.config.baseURL) else {
            if studioPage == .ready { studioPage = .loading }
            recoverOfflineStudio()
            return
        }
        studioPage = .ready
        flushPendingStudioActions()
    }

    public func scheduleStudioTeardownGraceTimer() {
        cancelTeardownTimer()
        let interval = max(0.01, teardownGraceInterval)
        teardownTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(interval))
            guard !Task.isCancelled, let self else { return }
            await self.evaluateAndPerformDeferredTeardown()
        }
    }

    public func cancelTeardownTimer() {
        teardownTask?.cancel()
        teardownTask = nil
    }

    private func evaluateAndPerformDeferredTeardown() async {
        teardownTask = nil
        guard let studioWindow else { return }
        // User reopened the window during the grace window.
        if studioWindow.isVisible { return }

        if await hasActiveStudioStream() {
            // Keep WebContent alive while an LLM/media stream is actively running; recheck after another grace window.
            scheduleStudioTeardownGraceTimer()
            return
        }

        destroyStudioWindowNow()
    }

    private func hasActiveStudioStream() async -> Bool {
        if let override = activeStreamCheckOverride {
            return await override()
        }
        guard let webView, isStudioURLReady else { return false }
        let script = "typeof window.__miraHasActiveStream === 'function' ? Boolean(window.__miraHasActiveStream()) : false;"
        let result = try? await webView.evaluateJavaScript(script)
        return (result as? Bool) ?? false
    }

    // MARK: - Private Helpers

    // A probe may already have succeeded while WebKit was rendering the offline page.
    // Consume that signal once, even if the next navigation also fails.
    private func recoverOfflineStudio() {
        guard studioPage == .offline, store.gatewayOnline, canRetryOnCurrentConnection,
              let window = studioWindow, window.isVisible, !window.isMiniaturized,
              let webView, !webView.isLoading else { return }
        canRetryOnCurrentConnection = false
        loadStudioBaseURL(in: webView)
    }

    private func loadStudioBaseURL(in webView: WKWebView) {
        studioPage = .loading
        // Rely on Wave 1 backend strong ETag + Cache-Control: must-revalidate (no destructive cache wipes).
        let request = URLRequest(
            url: store.config.baseURL,
            cachePolicy: .useProtocolCachePolicy,
            timeoutInterval: 15
        )
        webView.load(request)
    }

    private func createStudioWebView() -> MiraStudioWebView {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()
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

        // Same-origin Studio requests authenticate automatically via the gateway's
        // `HttpOnly; SameSite=Strict` `mira_session` cookie — never inject plaintext `api_key` into the DOM.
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
          } catch (_) {}
        })();
        """
        controller.addUserScript(
            WKUserScript(source: shellScript, injectionTime: .atDocumentEnd, forMainFrameOnly: true)
        )
        config.userContentController = controller

        let wv = MiraStudioWebView(frame: .zero, configuration: config)
        wv.navigationDelegate = self
        wv.uiDelegate = self
        wv.allowsBackForwardNavigationGestures = false
        wv.setValue(false, forKey: "drawsBackground")
        wv.shouldPassDropsToWeb = { [weak self] in
            self?.isStudioURLReady == true
        }
        wv.onReceiveDroppedFileURLs = { [weak self] urls in
            self?.handleDroppedFileURLs(urls)
        }
        return wv
    }

    /// Destroys the Studio `WKWebView` cleanly so WebKit terminates the `WebContent` helper process
    /// and resident RAM drops back down to pure menu-bar levels (`<35 MB`).
    private func destroyStudioWebView() {
        dragStrip?.removeFromSuperview()
        dragStrip = nil
        studioPage = .loading
        guard let wv = webView else { return }
        wv.shouldPassDropsToWeb = nil
        wv.onReceiveDroppedFileURLs = nil
        wv.stopLoading()
        wv.pauseAllMediaPlayback(completionHandler: nil)
        wv.navigationDelegate = nil
        wv.uiDelegate = nil
        wv.configuration.userContentController.removeAllUserScripts()
        wv.removeFromSuperview()
        webView = nil
    }

    private func destroyStudioWindowNow() {
        destroyStudioWebView()
        if let window = studioWindow {
            window.toolbar = nil
            window.contentView = nil
            window.delegate = nil
            studioWindow = nil
        }
        pendingViewTab = nil
        pendingJobId = nil
        pendingDrops = []
        onStudioTeardownCompleted?()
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

    private func flushPendingStudioActions() {
        if let jobId = pendingJobId {
            navigateStudioJob(jobId)
            pendingJobId = nil
        } else if let tab = pendingViewTab {
            navigateStudioTab(tab)
            pendingViewTab = nil
        }

        if !pendingDrops.isEmpty {
            let script = FileDropRouter.jsDispatchScript(for: pendingDrops)
            webView?.evaluateJavaScript(script, completionHandler: nil)
            pendingDrops = []
        }
    }

    private func navigateStudioTab(_ tab: String) {
        let tabJSON = FileDropRouter.jsonLiteral(tab)
        let script = """
        (function() {
          if (typeof window.__miraSwitchView === 'function') {
            window.__miraSwitchView(\(tabJSON));
          } else {
            document.querySelector('[data-view=' + \(tabJSON) + ']')?.click();
          }
        })();
        """
        webView?.evaluateJavaScript(script, completionHandler: nil)
    }

    private func navigateStudioJob(_ jobId: String) {
        let jobJSON = FileDropRouter.jsonLiteral(jobId)
        let script = """
        (function() {
          if (typeof window.__miraOpenJob === 'function') {
            window.__miraOpenJob(\(jobJSON));
          } else {
            document.querySelector('[data-view="overview"]')?.click();
          }
        })();
        """
        webView?.evaluateJavaScript(script, completionHandler: nil)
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
    public func windowDidBecomeKey(_ notification: Notification) {
        if notification.object as? NSWindow === studioWindow {
            recoverOfflineStudio()
        }
    }

    public func windowWillClose(_ notification: Notification) {
        guard let closed = notification.object as? NSWindow else { return }

        if closed === studioWindow {
            // Keep WebView warm during the 30s grace window for 0ms reopen, then destroy cleanly.
            scheduleStudioTeardownGraceTimer()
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
    public func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, .miraReload, .miraBrowser, .miraSettings]
    }

    public func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, .miraReload, .miraBrowser, .miraSettings]
    }

    public func toolbar(
        _ toolbar: NSToolbar,
        itemForItemIdentifier itemIdentifier: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        let strings = store.strings
        let item = NSToolbarItem(itemIdentifier: itemIdentifier)
        switch itemIdentifier {
        case .miraReload:
            item.label = strings.text(.toolbarReload)
            item.toolTip = strings.text(.toolbarReloadTooltip)
            item.image = NSImage(systemSymbolName: "arrow.clockwise", accessibilityDescription: strings.text(.toolbarReload))
            item.target = self
            item.action = #selector(toolbarReload(_:))
        case .miraBrowser:
            item.label = strings.text(.toolbarBrowser)
            item.toolTip = strings.text(.toolbarBrowserTooltip)
            item.image = NSImage(systemSymbolName: "safari", accessibilityDescription: strings.text(.toolbarBrowser))
            item.target = self
            item.action = #selector(toolbarOpenBrowser(_:))
        case .miraSettings:
            item.label = strings.text(.toolbarSettings)
            item.toolTip = strings.text(.toolbarSettingsTooltip)
            item.image = NSImage(systemSymbolName: "gearshape", accessibilityDescription: strings.text(.toolbarSettings))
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
    public func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard Self.isStudioURL(webView.url, matching: store.config.baseURL) else {
            handleDidFinishNavigation(url: webView.url)
            return
        }
        // WebKit can finish navigation before Studio's ES modules install the deep-link and drop handlers.
        webView.callAsyncJavaScript("""
            if (document.readyState !== 'complete') {
              await new Promise(resolve => window.addEventListener('load', () => resolve(), { once: true }));
            }
            """, in: nil, in: .page) { [weak self, weak webView] result in
            guard case .success = result, let self, let webView, webView === self.webView else { return }
            self.handleDidFinishNavigation(url: webView.url)
        }
    }

    public func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction
    ) async -> WKNavigationActionPolicy {
        if navigationAction.shouldPerformDownload {
            return .download
        }
        guard let url = navigationAction.request.url else {
            return .allow
        }
        if !Self.shouldAllowInStudioNavigation(url, matching: store.config.baseURL) {
            NSWorkspace.shared.open(url)
            return .cancel
        }
        return .allow
    }

    public func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse
    ) async -> WKNavigationResponsePolicy {
        if !navigationResponse.canShowMIMEType {
            return .download
        }
        return .allow
    }

    public func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    public func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    public func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        let nsError = error as NSError
        // A failed provisional navigation leaves the previous document (and drafts) intact.
        guard nsError.code != NSURLErrorCancelled, webView === self.webView, !isStudioURLReady else { return }
        studioPage = .offline
        let strings = store.strings
        let address = store.config.displayAddress
        let lang = store.locale.rawValue
        let html = """
        <!doctype html>
        <html lang="\(lang)">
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
            body { background: #1C1C1F; color: #F4F4F6; }
            .card { background: #232327 !important; border-color: rgba(255,255,255,.085) !important; }
            .muted { color: #B4B4BF !important; }
            a.btn { background: #A85E10 !important; }
          }
          .card {
            max-width: 380px; padding: 28px; border-radius: 14px; text-align: center;
            background: #FFFFFF; border: 1px solid rgba(28,25,23,.085);
          }
          h2 { margin: 0 0 8px; font-size: 17px; }
          .muted { margin: 0 0 18px; font-size: 13px; color: #524E49; line-height: 1.5; }
          a.btn {
            display: inline-block; padding: 8px 18px; border-radius: 8px;
            background: #9E5A0E; color: #fff; text-decoration: none; font-size: 13px; font-weight: 600;
          }
        </style>
        </head>
        <body>
          <div class="card">
            <h2>\(strings.text(.offlinePageTitle))</h2>
            <p class="muted">\(strings.offlinePageBody(address: address))</p>
            <a class="btn" href="http://\(address)/">\(strings.text(.offlinePageRetry))</a>
          </div>
        </body>
        </html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }
}

// MARK: - WKUIDelegate

extension AppWindowManager: WKUIDelegate {
    public func webView(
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

    public func webView(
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

    public func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo
    ) async {
        let alert = NSAlert()
        alert.messageText = "Mira Studio"
        alert.informativeText = message
        alert.addButton(withTitle: store.strings.text(.alertOK))
        alert.runModal()
    }

    public func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo
    ) async -> Bool {
        let alert = NSAlert()
        alert.messageText = "Mira Studio"
        alert.informativeText = message
        alert.addButton(withTitle: store.strings.text(.alertConfirm))
        alert.addButton(withTitle: store.strings.text(.alertCancel))
        return alert.runModal() == .alertFirstButtonReturn
    }

    public func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping @MainActor (WKPermissionDecision) -> Void
    ) {
        decisionHandler(Self.shouldGrantMediaCapturePermission(host: origin.host, type: type) ? .grant : .deny)
    }
}

// MARK: - WKDownloadDelegate

extension AppWindowManager: WKDownloadDelegate {
    public func download(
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
