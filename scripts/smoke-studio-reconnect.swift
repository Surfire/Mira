// Run via scripts/smoke-control-plane.py --isolated --studio on macOS.
// The parent supplies a private HOME, an isolated config and a loopback port.
import AppKit
import WebKit

let binary = URL(fileURLWithPath: CommandLine.arguments[1])
let config = CommandLine.arguments[2]
let base = URL(string: CommandLine.arguments[3])!

func startGateway() async throws -> Process {
    let process = Process()
    process.executableURL = binary
    process.arguments = ["--config", config, "serve"]
    process.standardOutput = FileHandle.nullDevice
    process.standardError = FileHandle.nullDevice
    try process.run()
    for _ in 0..<100 where process.isRunning {
        if let (_, response) = try? await URLSession.shared.data(from: base.appendingPathComponent("health")),
           (response as? HTTPURLResponse)?.statusCode == 200 {
            return process
        }
        try await Task.sleep(for: .milliseconds(100))
    }
    stopGateway(process)
    throw URLError(.cannotConnectToHost)
}

func stopGateway(_ process: Process) {
    guard process.isRunning else { return }
    process.terminate()
    for _ in 0..<100 where process.isRunning { Thread.sleep(forTimeInterval: 0.05) }
    if process.isRunning { kill(process.processIdentifier, SIGKILL) }
    process.waitUntilExit()
}

@MainActor
func checkStudio() async throws {
    _ = NSApplication.shared
    let config = WKWebViewConfiguration()
    config.websiteDataStore = .nonPersistent()
    let web = WKWebView(frame: CGRect(x: 0, y: 0, width: 1200, height: 800), configuration: config)
    func waitFor(_ condition: String) async throws {
        for _ in 0..<100 {
            if try await web.evaluateJavaScript("Boolean(\(condition))") as? Bool == true { return }
            try await Task.sleep(for: .milliseconds(100))
        }
        print("Studio did not reach \(condition)")
        throw URLError(.timedOut)
    }

    var gateway = try await startGateway()
    defer { stopGateway(gateway) }
    web.load(URLRequest(url: base))
    let live = "document.querySelector('#sse-indicator:not(.is-reconnecting) #sse-text')?.dataset.i18n === 'status.live'"
    try await waitFor("typeof window.__miraSwitchView === 'function' && (\(live))")
    _ = try await web.evaluateJavaScript("""
        document.querySelector('.nav-item[data-view="chat"]').click()
        document.querySelector('#chat-input').value = 'Unsent draft'
        window.originalPage = true
        """)
    try await waitFor("document.querySelector('#view-chat.active')")
    stopGateway(gateway)
    guard gateway.terminationStatus == 0 else { throw URLError(.networkConnectionLost) }
    try await waitFor("document.querySelector('#sse-indicator')?.classList.contains('is-reconnecting')")
    gateway = try await startGateway()
    try await waitFor(live)
    try await waitFor("""
        window.originalPage && document.querySelector('#view-chat.active') &&
        document.querySelector('#chat-input').value === 'Unsent draft'
        """)
    let status = try await web.callAsyncJavaScript(
        "return (await fetch('/api/overview')).status", arguments: [:], in: nil, contentWorld: .page
    )
    guard status as? Int == 200 else { throw URLError(.userAuthenticationRequired) }
}

Task { @MainActor in
    do {
        try await checkStudio()
        exit(0)
    } catch {
        print("Studio reconnect failed: \(error)")
        exit(1)
    }
}
RunLoop.main.run()
