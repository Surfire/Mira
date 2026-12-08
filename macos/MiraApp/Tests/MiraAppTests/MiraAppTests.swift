import AppKit
import Foundation
import Testing
import WebKit
@testable import MiraCore

@Test("Parses [server] section cleanly from mira.toml with inline comments and quotes")
func testParseServerConfig() {
    let sample = """
    # Mira config
    [server]
    host = "0.0.0.0" # bind all interfaces
    port = 9010
    api_key = "local-secret-token" # bearer
    default_locale = 'en-US'

    [nodes.wsl_cuda]
    host = "ignored-other-section"
    port = 1234
    """
    let cfg = MiraConfig.parse(toml: sample, configFilePath: "/tmp/mira.toml")
    // 0.0.0.0 must normalize to loopback 127.0.0.1 for client connections
    #expect(cfg.host == "127.0.0.1")
    #expect(cfg.port == 9010)
    #expect(cfg.apiKey == "local-secret-token")
    #expect(cfg.defaultLocale == "en-US")
    #expect(cfg.displayAddress == "127.0.0.1:9010")
}

@Test("Falls back to default 127.0.0.1:8003 and mira token when config is missing or empty")
func testDefaultFallbackConfig() {
    let cfg = MiraConfig.parse(toml: "# empty file\n")
    #expect(cfg.host == "127.0.0.1")
    #expect(cfg.port == 8003)
    #expect(cfg.apiKey == "mira")
    #expect(cfg.baseURL.absoluteString == "http://127.0.0.1:8003")
}

@Test("Constructs valid URLs for IPv6 loopback hosts and percent-encodes model paths safely")
func testIPv6AndPathEncodingSafety() {
    let ipv6 = MiraConfig(host: "::1", port: 8003, apiKey: "mira-test")
    #expect(ipv6.displayAddress == "[::1]:8003")
    #expect(ipv6.baseURL.absoluteString == "http://[::1]:8003")
    #expect(ipv6.endpointURL("/api/overview?force=true").absoluteString == "http://[::1]:8003/api/overview?force=true")

    let bracketed = MiraConfig(host: "[::1]", port: 8009, apiKey: "mira-test")
    #expect(bracketed.baseURL.absoluteString == "http://[::1]:8009")

    let encoded = MiraAPIClient.encodePathPreservingSlashes("org/model #1?v=2")
    #expect(encoded == "org/model%20%231%3Fv=2")
}

@Test("Decodes real Mira SSE telemetry snapshot and /api/overview JSON contract")
func testDecodeTelemetryAndOverview() throws {
    let sseLine = """
    data: {"ts":"2026-12-06T04:48:10Z","mac":{"total_gb":128.0,"used_gb":54.5,"wired_gb":22.1,"compressed_gb":4.0,"free_gb":73.5,"thermal_state":"nominal","memory_pressure":"normal"},"models":[{"model_id":"incoai/Qwen4-35B-A3B-Splash","port":8007,"service":"qwen4","family":"Qwen4-35B-A3B","max_memory":"52G","state":"loaded","pinned":true,"inflight":0,"thermal_state":"nominal","memory_pressure":"normal","active_requests":0}],"wsl":{"enabled":true,"reachable":true,"active_job_id":null,"gpu_name":"NVIDIA GeForce RTX 4070 Ti SUPER","vram_used_mb":416.0,"vram_total_mb":16376.0,"gpu_util_pct":2.0,"temp_c":34.0,"power_w":9.0,"updated_at":"2026-12-06T04:46:50Z"},"colab":{"enabled":true,"state":"sleeping","gpu_model":"G4 → H100 → A100","cu_balance":2496.5,"cu_today":4.6,"profile":"minimax-h3-studio","detail":"stopped"}}
    """
    let snap = try #require(MiraSSEParser.decodeTelemetryLine(sseLine))
    #expect(snap.mac.usedGb == 54.5)
    #expect(snap.mac.totalGb == 128.0)
    #expect(snap.models.count == 1)
    #expect(snap.models[0].displayName == "Qwen4-35B-A3B-Splash")
    #expect(snap.models[0].isLoaded)
    #expect(snap.models[0].pinned)
    #expect(snap.wsl.shortGpuName == "RTX 4070 Ti SUPER")
    #expect(snap.colab.cuBalance == 2496.5)
    #expect(!snap.colab.isAwakeOrWaking)

    // Non-data SSE lines should be ignored cleanly
    #expect(MiraSSEParser.decodeTelemetryLine("event: telemetry") == nil)
    #expect(MiraSSEParser.decodeTelemetryLine(": keepalive") == nil)
}

@Test("Decodes /api/version and /api/update/check payloads")
func testDecodeVersionAndUpdate() throws {
    let versionJSON = """
    {"name":"Mira","version":"0.1.0-alpha.2","slogan_zh":"用爱与 Gemini 打造","slogan_en":"Crafted with ♥ and Gemini","repo":"https://github.com/Surfire/Mira","license":"MIT"}
    """
    let v = try JSONDecoder().decode(VersionInfo.self, from: Data(versionJSON.utf8))
    #expect(v.version == "0.1.0-alpha.2")
    #expect(v.sloganZh == "用爱与 Gemini 打造")
    #expect(v.sloganEn == "Crafted with ♥ and Gemini")

    let updateJSON = """
    {"current":"0.1.0-alpha.2","latest":"0.2.0","update_available":true,"up_to_date":false,"release_url":"https://github.com/Surfire/Mira/releases","release_notes":"notes","status":"update_available"}
    """
    let u = try JSONDecoder().decode(UpdateCheckResult.self, from: Data(updateJSON.utf8))
    #expect(u.updateAvailable)
    #expect(u.latest == "0.2.0")
}

@Test("WindowDragStripView pins to top 32pt clearing traffic lights and never intercepts content below y=32pt")
@MainActor
func testWindowDragStripViewGeometryAndHitTesting() {
    let expectedNonFlipped = WindowDragStripView.expectedFrame(inContainerSize: CGSize(width: 1280, height: 840))
    #expect(expectedNonFlipped == CGRect(x: 76, y: 808, width: 1204, height: 32))

    let expectedFlipped = WindowDragStripView.expectedFrame(
        inContainerSize: CGSize(width: 1280, height: 840),
        isFlipped: true
    )
    #expect(expectedFlipped == CGRect(x: 76, y: 0, width: 1204, height: 32))

    let container = NSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 840))
    let webPlaceholder = NSView(frame: container.bounds)
    webPlaceholder.autoresizingMask = [.width, .height]
    container.addSubview(webPlaceholder)

    let strip = WindowDragStripView.install(in: container)
    container.layoutSubtreeIfNeeded()

    #expect(strip.mouseDownCanMoveWindow)
    #expect(strip.acceptsFirstMouse(for: nil))
    #expect(strip.frame == NSRect(x: 76, y: 808, width: 1204, height: 32))

    // Top-left traffic light zone (x < 76pt) must NOT hit the drag strip.
    #expect(container.hitTest(NSPoint(x: 24, y: 824)) === webPlaceholder)
    // Top drag strip zone (x >= 76pt, within top 32pt) MUST hit the drag strip.
    #expect(container.hitTest(NSPoint(x: 320, y: 824)) === strip)
    // Content below y = 32pt from top (y < 808) MUST pass straight through to the web content.
    #expect(container.hitTest(NSPoint(x: 320, y: 800)) === webPlaceholder)
    #expect(container.hitTest(NSPoint(x: 120, y: 400)) === webPlaceholder)

    // Resizing the window updates strip frame cleanly via Auto Layout.
    container.setFrameSize(NSSize(width: 960, height: 640))
    container.layoutSubtreeIfNeeded()
    #expect(strip.frame == NSRect(x: 76, y: 608, width: 884, height: 32))
}

@Test("Injects mira-macos-app class onto documentElement at .atDocumentStart in real WKWebView")
@MainActor
func testMacOSClassInjectionInWKWebView() async throws {
    final class LoadDelegate: NSObject, WKNavigationDelegate {
        var continuation: CheckedContinuation<Void, Never>?
        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            continuation?.resume()
            continuation = nil
        }
    }

    let config = WKWebViewConfiguration()
    config.userContentController.addUserScript(
        WKUserScript(
            source: WindowDragStripView.macOSClassInjectionScript,
            injectionTime: .atDocumentStart,
            forMainFrameOnly: true
        )
    )
    let webView = WKWebView(frame: NSRect(x: 0, y: 0, width: 640, height: 480), configuration: config)
    let delegate = LoadDelegate()
    webView.navigationDelegate = delegate

    await withCheckedContinuation { cont in
        delegate.continuation = cont
        webView.loadHTMLString("<!doctype html><html><head></head><body><main>Mira</main></body></html>", baseURL: nil)
    }

    let hasClass = try await webView.evaluateJavaScript("document.documentElement.classList.contains('mira-macos-app')") as? Bool
    #expect(hasClass == true)
}

@Test("Decodes ~/.local/share/mira/widget-snapshot.json 1:1 schema and checks freshness")
func testDecodeWidgetSnapshotJSON() throws {
    let json = """
    {
      "updated_at": "2026-12-06T05:15:13.809627+00:00",
      "mac": {
        "total_gb": 128.0,
        "used_gb": 69.85,
        "wired_gb": 40.65,
        "compressed_gb": 10.31,
        "free_gb": 58.15,
        "thermal_state": "nominal",
        "memory_pressure": "normal"
      },
      "wsl": {
        "enabled": true,
        "reachable": true,
        "active_job_id": null,
        "gpu_name": "NVIDIA GeForce RTX 4070 Ti SUPER",
        "vram_used_mb": 416.0,
        "vram_total_mb": 16376.0,
        "gpu_util_pct": 2.0,
        "temp_c": 34.0,
        "power_w": 8.99,
        "updated_at": "2026-12-06T04:46:50.124839+00:00"
      },
      "colab": {
        "enabled": true,
        "state": "sleeping",
        "gpu_model": "G4 → H100 → A100",
        "cu_balance": 2496.5,
        "cu_today": 4.6074,
        "profile": "minimax-h3-studio",
        "detail": "stopped"
      },
      "loaded_models": [
        {
          "model_id": "incoai/Qwen4-35B-A3B-Splash",
          "state": "loaded",
          "pinned": true,
          "inflight": 0
        }
      ],
      "today_jobs": 108,
      "today_tokens": 7661,
      "media_counts": {
        "image": 3,
        "video": 1,
        "music": 2,
        "voice": 1
      },
      "recent_jobs": [
        {
          "id": "llm-2df31161",
          "modality": "chat",
          "node": "mac_local",
          "model": "incoai/Qwen4-35B-A3B-Splash",
          "status": "succeeded",
          "created_at": "2026-12-06T05:12:31.214271+00:00",
          "duration_ms": 1014
        },
        {
          "id": "mus-3f93805c",
          "modality": "music",
          "node": "mac_local",
          "model": "mlx-community/MiniMax-Music3-8bit",
          "status": "succeeded",
          "created_at": "2026-12-06T05:06:40.604111+00:00",
          "duration_ms": 81643
        }
      ]
    }
    """

    let snap = try WidgetSnapshotLoader.decodeSnapshot(from: Data(json.utf8))
    #expect(snap.isOnline)
    #expect(snap.mac.usedPercentage == 55)
    #expect(snap.wsl.shortGpuName == "RTX 4070 Ti SUPER")
    #expect(snap.colab.cuBalance == 2496.5)
    #expect(snap.loadedModels.count == 1)
    #expect(snap.loadedModels[0].displayName == "Qwen4-35B-A3B-Splash")
    #expect(snap.todayJobs == 108)
    #expect(snap.todayTokens == 7661)
    #expect(snap.formattedTokens == "7.7k")
    #expect(snap.mediaCounts.total == 7)
    #expect(snap.recentJobs.count == 2)
    #expect(snap.recentJobs[0].nodeLabel == "Mac")
    #expect(snap.recentJobs[0].formattedDuration == "1.0s")
    #expect(snap.recentJobs[1].formattedDuration == "1m21s")

    let updatedDate = try #require(snap.updatedDate)
    #expect(WidgetSnapshotLoader.isFresh(snap, now: updatedDate.addingTimeInterval(10), maxAgeSeconds: 45))
    #expect(!WidgetSnapshotLoader.isFresh(snap, now: updatedDate.addingTimeInterval(120), maxAgeSeconds: 45))
    #expect(!snap.markedOffline().isOnline)
}

@Test("Converts /api/overview fallback response cleanly into WidgetSnapshot")
func testWidgetSnapshotFromOverviewFallback() throws {
    let overviewJSON = """
    {
      "version": "0.1.0-alpha.2",
      "default_locale": "zh-CN",
      "default_model": "incoai/Qwen4-35B-A3B-Splash",
      "max_hot": 2,
      "telemetry": {
        "ts": "2026-12-06T05:15:13Z",
        "mac": {"total_gb":128.0,"used_gb":64.0,"wired_gb":30.0,"compressed_gb":5.0,"free_gb":64.0,"thermal_state":"nominal","memory_pressure":"normal"},
        "models": [
          {"model_id":"incoai/Qwen4-35B-A3B-Splash","port":8007,"service":"qwen4","family":"Qwen4","max_memory":"52G","state":"loaded","pinned":false,"inflight":0,"thermal_state":"nominal","memory_pressure":"normal","active_requests":0},
          {"model_id":"incoai/Qwen3.8-27B-Splash","port":8001,"service":"qwen38","family":"Qwen3.8","max_memory":"44G","state":"released","pinned":false,"inflight":0,"thermal_state":"nominal","memory_pressure":"normal","active_requests":0}
        ],
        "wsl": {"enabled":true,"reachable":true,"active_job_id":null,"gpu_name":"NVIDIA GeForce RTX 4070 Ti SUPER","vram_used_mb":512.0,"vram_total_mb":16376.0,"gpu_util_pct":2.0,"temp_c":35.0,"power_w":9.0,"updated_at":"2026-12-06T05:15:00Z"},
        "colab": {"enabled":true,"state":"ready","gpu_model":"A100","cu_balance":2490.0,"cu_today":6.5,"profile":"minimax-h3-studio","detail":"running"}
      },
      "active_jobs": [],
      "summary": {
        "total_jobs": 42,
        "last_24h_jobs": 19,
        "total_completion_tokens": 12500,
        "by_modality": [
          {"modality":"image","total_jobs":4,"succeeded_jobs":4},
          {"modality":"video","total_jobs":2,"succeeded_jobs":1},
          {"modality":"music","total_jobs":3,"succeeded_jobs":3},
          {"modality":"tts","total_jobs":2,"succeeded_jobs":2},
          {"modality":"asr","total_jobs":1,"succeeded_jobs":1}
        ]
      },
      "recent_jobs": [
        {"id":"vid-1","modality":"video","node":"colab","model":"colab/minimax-h3-video","status":"succeeded","created_at":"2026-12-06T05:10:00Z","duration_ms":45200}
      ]
    }
    """

    let overview = try JSONDecoder().decode(OverviewResponse.self, from: Data(overviewJSON.utf8))
    let snap = WidgetSnapshot.from(overview: overview)

    #expect(snap.isOnline)
    #expect(snap.loadedModels.count == 1)
    #expect(snap.loadedModels[0].modelId == "incoai/Qwen4-35B-A3B-Splash")
    #expect(snap.todayJobs == 19)
    #expect(snap.todayTokens == 12500)
    #expect(snap.formattedTokens == "12.5k")
    #expect(snap.mediaCounts == WidgetMediaCounts(image: 4, video: 1, music: 3, voice: 3))
    #expect(snap.colab.isAwakeOrWaking)
    #expect(snap.recentJobs.count == 1)
    #expect(snap.recentJobs[0].nodeLabel == "Colab")
    #expect(snap.recentJobs[0].formattedDuration == "45.2s")
}

@Test("Loads fresh local widget-snapshot.json file without touching network")
func testWidgetSnapshotLocalFileLoad() async throws {
    let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }

    let now = Date()
    let iso = ISO8601DateFormatter()
    iso.formatOptions = [.withInternetDateTime]

    let fixture = WidgetSnapshot(
        updatedAt: iso.string(from: now),
        mac: WidgetSnapshot.placeholder.mac,
        wsl: WidgetSnapshot.placeholder.wsl,
        colab: WidgetSnapshot.placeholder.colab,
        loadedModels: WidgetSnapshot.placeholder.loadedModels,
        todayJobs: 12,
        todayTokens: 3450,
        mediaCounts: WidgetMediaCounts(image: 2, video: 0, music: 1, voice: 0),
        recentJobs: WidgetSnapshot.placeholder.recentJobs,
        isOnline: true
    )

    let fileURL = tempDir.appendingPathComponent("widget-snapshot.json")
    try JSONEncoder().encode(fixture).write(to: fileURL)

    // Point HTTP config to an unreachable port to prove local file path makes zero network calls.
    let deadConfig = MiraConfig(host: "127.0.0.1", port: 1)
    let loaded = await WidgetSnapshotLoader.loadLive(
        config: deadConfig,
        snapshotURL: fileURL,
        now: now.addingTimeInterval(5)
    )
    #expect(loaded.isOnline)
    #expect(loaded.todayJobs == 12)
    #expect(loaded.todayTokens == 3450)
    #expect(loaded.mediaCounts.total == 3)
}
