import AppKit
import Foundation
import Network
import SwiftUI
import Testing
import WebKit
@testable import MiraAppKit
@testable import MiraCore

// MARK: - Test Fixtures

private func sampleTelemetry(usedGb: Double = 54.5, ts: String = "2026-12-08T12:00:00Z") -> TelemetrySnapshot {
    TelemetrySnapshot(
        ts: ts,
        mac: MacMemoryTelemetry(
            totalGb: 128.0,
            usedGb: usedGb,
            wiredGb: 22.0,
            compressedGb: 4.0,
            freeGb: 128.0 - usedGb,
            thermalState: "nominal",
            memoryPressure: "normal"
        ),
        models: [
            ModelStatusSnapshot(
                modelId: "incoai/Qwen4-35B-A3B-Splash",
                port: 8007,
                service: "qwen4",
                family: "Qwen4-35B-A3B",
                maxMemory: "52G",
                state: "loaded",
                pinned: true,
                inflight: 0
            ),
        ],
        wsl: WslGpuTelemetry(
            enabled: true,
            reachable: true,
            activeJobId: nil,
            gpuName: "NVIDIA GeForce RTX 4070 Ti SUPER",
            vramUsedMb: 512,
            vramTotalMb: 16376,
            gpuUtilPct: 2,
            tempC: 35,
            powerW: 10,
            updatedAt: ts
        ),
        colab: ColabTelemetry(
            enabled: true,
            state: "sleeping",
            gpuModel: "G4 → H100 → A100",
            cuBalance: 2496.5,
            cuToday: 4.6,
            profile: "minimax-h3-studio",
            detail: "stopped"
        )
    )
}

// MARK: - 1. MiraConfig Suite

@Suite("MiraConfig")
struct MiraConfigTests {
    @Test("Parses [server] section cleanly from mira.toml with inline comments and quotes")
    func parseServerConfig() {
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
        #expect(cfg.host == "127.0.0.1")
        #expect(cfg.port == 9010)
        #expect(cfg.apiKey == "local-secret-token")
        #expect(cfg.defaultLocale == "en-US")
        #expect(cfg.displayAddress == "127.0.0.1:9010")
    }

    @Test("Falls back to default 127.0.0.1:8003, mira token, and zh-CN locale when config is empty")
    func defaultFallbackConfig() {
        let cfg = MiraConfig.parse(toml: "# empty file\n")
        #expect(cfg.host == "127.0.0.1")
        #expect(cfg.port == 8003)
        #expect(cfg.apiKey == "mira")
        #expect(cfg.defaultLocale == "zh-CN")
        #expect(cfg.baseURL.absoluteString == "http://127.0.0.1:8003")
    }

    @Test("Constructs valid URLs for IPv6 loopback hosts and normalizes bracketed addresses")
    func ipv6LoopbackNormalization() {
        let ipv6 = MiraConfig(host: "::1", port: 8003, apiKey: "mira-test")
        #expect(ipv6.displayAddress == "[::1]:8003")
        #expect(ipv6.baseURL.absoluteString == "http://[::1]:8003")
        #expect(ipv6.endpointURL("/api/overview?force=true").absoluteString == "http://[::1]:8003/api/overview?force=true")

        let bracketed = MiraConfig(host: "[::1]", port: 8009, apiKey: "mira-test")
        #expect(bracketed.baseURL.absoluteString == "http://[::1]:8009")

        let wildcard = MiraConfig(host: "::", port: 8003)
        #expect(wildcard.host == "127.0.0.1")
    }
}

// MARK: - 2. MiraAPIClient Suite

@Suite("MiraAPIClient")
struct MiraAPIClientTests {
    @Test("Percent-encodes model paths safely while preserving slashes")
    func pathEncodingSafety() {
        let encoded = MiraAPIClient.encodePathPreservingSlashes("org/model #1?v=2")
        #expect(encoded == "org/model%20%231%3Fv=2")
    }

    @Test("Decodes real Mira SSE telemetry snapshot and ignores non-data lines")
    func decodeSSETelemetryLine() throws {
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

        #expect(MiraSSEParser.decodeTelemetryLine("event: telemetry") == nil)
        #expect(MiraSSEParser.decodeTelemetryLine(": keepalive") == nil)
    }

    @Test("Decodes /api/version and /api/update/check payloads")
    func decodeVersionAndUpdatePayloads() throws {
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

    @Test("Decodes direct GitHub Releases payload and compares SemVer + prerelease versions")
    func directGitHubReleaseParsingAndSemver() throws {
        let ghJSON = """
        {"tag_name":"v0.2.0","html_url":"https://github.com/Surfire/Mira/releases/tag/v0.2.0","body":"Release notes"}
        """
        let available = try MiraAPIClient.decodeGitHubReleaseUpdate(
            data: Data(ghJSON.utf8),
            currentVersion: "0.1.0-rc.1"
        )
        #expect(available.updateAvailable)
        #expect(!available.upToDate)
        #expect(available.latest == "0.2.0")
        #expect(available.current == "0.1.0-rc.1")
        #expect(available.status == "update_available")

        let upToDate = try MiraAPIClient.decodeGitHubReleaseUpdate(
            data: Data(ghJSON.utf8),
            currentVersion: "0.2.0"
        )
        #expect(!upToDate.updateAvailable)
        #expect(upToDate.upToDate)

        #expect(MiraAPIClient.isNewerVersion("0.1.0", than: "0.1.0-rc.1"))
        #expect(MiraAPIClient.isNewerVersion("0.1.0-rc.2", than: "0.1.0-rc.1"))
        #expect(MiraAPIClient.isNewerVersion("0.1.0-rc.1", than: "0.1.0-alpha.2"))
        #expect(!MiraAPIClient.isNewerVersion("0.1.0-rc.1", than: "0.1.0"))
        #expect(!MiraAPIClient.isNewerVersion("0.1.0", than: "0.1.0"))
    }

    @Test("Decodes /api/llm/gpu-share GET/POST payloads with defaults and clamps out-of-range values")
    func decodeGpuSharePayloadsAndClamp() throws {
        let getJSON = """
        {"ok":true,"gpu_share":75}
        """
        let status = try JSONDecoder().decode(GpuShareStatus.self, from: Data(getJSON.utf8))
        #expect(status.ok)
        #expect(status.gpuShare == 75)

        #expect(status.effectiveGpuShare == nil)
        #expect(status.gpuShareMixed == nil)

        let live = try JSONDecoder().decode(GpuShareStatus.self, from: Data("""
        {"gpu_share":100,"effective_gpu_share":75,"gpu_share_mixed":false}
        """.utf8))
        #expect(live.gpuShare == 100)
        #expect(live.effectiveGpuShare == 75)
        #expect(live.gpuShareMixed == false)

        let mixed = try JSONDecoder().decode(GpuShareStatus.self, from: Data("""
        {"gpu_share":100,"effective_gpu_share":null,"gpu_share_mixed":true}
        """.utf8))
        #expect(mixed.effectiveGpuShare == nil)
        #expect(mixed.gpuShareMixed == true)

        let minimalGet = try JSONDecoder().decode(GpuShareStatus.self, from: Data("{}".utf8))
        #expect(minimalGet.ok)
        #expect(minimalGet.gpuShare == 100)

        let postJSON = """
        {"ok":true,"gpu_share":50,"applied":["qwen4"],"skipped":[],"failed":[],"persisted":true}
        """
        let updated = try JSONDecoder().decode(GpuShareUpdateResponse.self, from: Data(postJSON.utf8))
        #expect(updated.ok)
        #expect(updated.gpuShare == 50)
        #expect(updated.applied == ["qwen4"])
        #expect(updated.skipped.isEmpty)
        #expect(updated.failed.isEmpty)
        #expect(updated.persisted)

        #expect(MiraAPIClient.clampGpuShare(10) == 50)
        #expect(MiraAPIClient.clampGpuShare(50) == 50)
        #expect(MiraAPIClient.clampGpuShare(75) == 75)
        #expect(MiraAPIClient.clampGpuShare(120) == 100)
    }

    @Test("Decodes structured gateway error envelopes (code, type, retryable, hint) and localizes fallback errors")
    func decodesStructuredAPIErrorEnvelopesAndLocalizesFallbacks() {
        let retryableJSON = """
        {
          "error": {
            "message": "Upstream compute node is unavailable",
            "type": "service_unavailable",
            "code": "service_unavailable",
            "retryable": true,
            "hint": "Ensure the target compute node or local engine is enabled and ready"
          }
        }
        """
        let err503 = MiraAPIClient.decodeAPIError(statusCode: 503, data: Data(retryableJSON.utf8))
        #expect(err503.statusCode == 503)
        #expect(err503.errorType == "service_unavailable")
        #expect(err503.errorCode == "service_unavailable")
        #expect(err503.isRetryable == true)
        #expect(err503.hint == "Ensure the target compute node or local engine is enabled and ready")
        #expect(err503.recoverySuggestion == "Ensure the target compute node or local engine is enabled and ready")
        #expect(err503.localizedDescription(locale: .enUS) == "Upstream compute node is unavailable")

        let nonRetryableJSON = """
        {
          "error": {
            "message": "Invalid temperature parameter",
            "type": "invalid_request_error",
            "code": "bad_request",
            "retryable": false,
            "hint": "Verify request parameters and JSON schema"
          }
        }
        """
        let err400 = MiraAPIClient.decodeAPIError(statusCode: 400, data: Data(nonRetryableJSON.utf8))
        #expect(err400.statusCode == 400)
        #expect(err400.errorType == "invalid_request_error")
        #expect(err400.errorCode == "bad_request")
        #expect(err400.isRetryable == false)
        #expect(err400.recoverySuggestion == "Verify request parameters and JSON schema")

        let plainTextErr = MiraAPIClient.decodeAPIError(statusCode: 502, data: Data("Bad Gateway\n".utf8))
        #expect(plainTextErr.statusCode == 502)
        #expect(plainTextErr.localizedDescription(locale: .enUS) == "Bad Gateway")
        #expect(plainTextErr.isRetryable == false)
        #expect(plainTextErr.recoverySuggestion == nil)

        #expect(MiraAPIError.invalidResponse.localizedDescription(locale: .enUS) == "Unexpected gateway response")
        #expect(MiraAPIError.invalidResponse.localizedDescription(locale: .zhCN) == "网关响应异常")
        #expect(MiraAPIError.invalidResponse.isRetryable == true)

        #expect(MiraAPIError.invalidURL("/bad/path").localizedDescription(locale: .enUS) == "Invalid request path: /bad/path")
        #expect(MiraAPIError.invalidURL("/bad/path").localizedDescription(locale: .zhCN) == "无效请求路径: /bad/path")
        #expect(MiraAPIError.invalidURL("/bad/path").isRetryable == false)
    }
}

// MARK: - 3. MiraTheme Suite (Lumen Editorial 2.0 Bit-for-Bit Parity)

@Suite("MiraTheme")
struct MiraThemeTests {
    @Test("Matches canonical Lumen Editorial 2.0 Light and Dark hex tokens bit-for-bit")
    func canonicalLumenTokenParity() {
        // Light (Warm-Paper)
        #expect(MiraTokens.Light.sidebarBg == 0xF5F2ED)
        #expect(MiraTokens.Light.canvasBg == 0xFAF8F5)
        #expect(MiraTokens.Light.surfaceBg == 0xFFFFFF)
        #expect(MiraTokens.Light.wellBg == 0xF1EEE8)
        #expect(MiraTokens.Light.amber == 0xB46A1A)
        #expect(MiraTokens.Light.ctaBg == 0x9E5A0E)
        #expect(MiraTokens.Light.amberSoftAlpha == 0.12)
        #expect(MiraTokens.Light.green == 0x227641)
        #expect(MiraTokens.Light.red == 0xB8322A)
        #expect(MiraTokens.Light.textPrimary == 0x1C1917)
        #expect(MiraTokens.Light.textSecondary == 0x524E49)
        #expect(MiraTokens.Light.textTertiary == 0x6B655F)

        // Dark (Warm-Charcoal)
        #expect(MiraTokens.Dark.sidebarBg == 0x161618)
        #expect(MiraTokens.Dark.canvasBg == 0x1C1C1F)
        #expect(MiraTokens.Dark.surfaceBg == 0x232327)
        #expect(MiraTokens.Dark.wellBg == 0x2B2B30)
        #expect(MiraTokens.Dark.amber == 0xE09843)
        #expect(MiraTokens.Dark.ctaBg == 0xA85E10)
        #expect(MiraTokens.Dark.amberSoftAlpha == 0.16)
        #expect(MiraTokens.Dark.green == 0x52C47B)
        #expect(MiraTokens.Dark.red == 0xEA6A60)
        #expect(MiraTokens.Dark.textPrimary == 0xF4F4F6)
        #expect(MiraTokens.Dark.textSecondary == 0xB4B4BF)
        #expect(MiraTokens.Dark.textTertiary == 0x92929D)
    }

    @Test("Resolves dynamicWindowNSColor dark to #1C1C1F and light to #FAF8F5 with zero 1-bit seam")
    @MainActor
    func dynamicWindowNSColorZeroSeam() throws {
        func rgbHex(for color: NSColor, appearanceName: NSAppearance.Name) throws -> UInt32 {
            let appearance = try #require(NSAppearance(named: appearanceName))
            var resolved: NSColor?
            appearance.performAsCurrentDrawingAppearance {
                resolved = color.usingColorSpace(.sRGB)
            }
            let srgb = try #require(resolved)
            let r = UInt32((srgb.redComponent * 255.0).rounded())
            let g = UInt32((srgb.greenComponent * 255.0).rounded())
            let b = UInt32((srgb.blueComponent * 255.0).rounded())
            return (r << 16) | (g << 8) | b
        }

        let winColor = MiraPalette.dynamicWindowNSColor()
        #expect(try rgbHex(for: winColor, appearanceName: .darkAqua) == 0x1C1C1F)
        #expect(try rgbHex(for: winColor, appearanceName: .aqua) == 0xFAF8F5)

        let sidebarColor = MiraPalette.dynamicSidebarNSColor()
        #expect(try rgbHex(for: sidebarColor, appearanceName: .darkAqua) == 0x161618)
        #expect(try rgbHex(for: sidebarColor, appearanceName: .aqua) == 0xF5F2ED)
    }
}

// MARK: - 4. MiraStrings Bilingual Suite

@Suite("MiraStrings")
struct MiraStringsTests {
    @Test("All MiraStrings keys exist and are non-empty in both zh-CN and en-US")
    func allKeysPresentAndNonEmpty() {
        let zh = MiraStrings(locale: .zhCN)
        let en = MiraStrings(locale: .enUS)

        for key in MiraStrings.Key.allCases {
            #expect(!zh.text(key).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "Missing zh-CN for \(key)")
            #expect(!en.text(key).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "Missing en-US for \(key)")
        }
    }

    @Test("English (en-US) static table contains zero stray CJK characters")
    func englishTableContainsNoCJK() {
        let en = MiraStrings(locale: .enUS)
        for key in MiraStrings.Key.allCases {
            let value = en.text(key)
            let hasCJK = value.unicodeScalars.contains { scalar in
                (0x4E00...0x9FFF).contains(scalar.value)
            }
            #expect(!hasCJK, "Found stray CJK in en-US key \(key): \(value)")
        }
    }

    @Test("Resolves locale variants cleanly and formats parameterized bilingual strings")
    func localeResolutionAndFormatters() {
        #expect(MiraLocale.resolve("en-US") == .enUS)
        #expect(MiraLocale.resolve("en_US") == .enUS)
        #expect(MiraLocale.resolve("en") == .enUS)
        #expect(MiraLocale.resolve("zh-CN") == .zhCN)
        #expect(MiraLocale.resolve(nil) == .zhCN)

        let en = MiraStrings(locale: .enUS)
        let zh = MiraStrings(locale: .zhCN)
        #expect(en.hotCount(1, maxHot: 2) == "1 / 2 hot")
        #expect(zh.hotCount(1, maxHot: 2) == "1 / 2 热驻")
        #expect(en.bannerUpdateAvailable(latestTag: "v0.2.0", current: "0.1.0").contains("brew upgrade --cask mira"))
        #expect(zh.bannerUpdateAvailable(latestTag: "v0.2.0", current: "0.1.0").contains("brew upgrade --cask mira"))
    }
}

// MARK: - 5. GatewayLauncher Suite

@Suite("GatewayLauncher")
struct GatewayLauncherTests {
    @Test("Prioritizes bundle-matched Contents/Helpers/mira ahead of external binaries")
    func bundleHelperHasHighestPriority() {
        let bundleURL = URL(fileURLWithPath: "/Applications/Mira.app", isDirectory: true)
        let homeURL = URL(fileURLWithPath: "/tmp/mira-test-home", isDirectory: true)
        let bundled = "/Applications/Mira.app/Contents/Helpers/mira"
        let external = "/tmp/mira-test-home/.local/bin/mira"

        let chosen = GatewayLauncher.locateMiraBinary(
            bundleURL: bundleURL,
            homeDirectory: homeURL,
            pathEnv: "/opt/homebrew/bin",
            isExecutable: { $0 == bundled || $0 == external || $0 == "/opt/homebrew/bin/mira" }
        )
        #expect(chosen == bundled)
    }

    @Test("Falls back to ~/.local/bin/mira and PATH when bundled helper is absent")
    func fallbackBinarySearchOrder() {
        let bundleURL = URL(fileURLWithPath: "/Applications/Mira.app", isDirectory: true)
        let homeURL = URL(fileURLWithPath: "/tmp/mira-test-home", isDirectory: true)

        let fromLocal = GatewayLauncher.locateMiraBinary(
            bundleURL: bundleURL,
            homeDirectory: homeURL,
            pathEnv: "/custom/bin",
            isExecutable: { $0 == "/tmp/mira-test-home/.local/bin/mira" || $0 == "/custom/bin/mira" }
        )
        #expect(fromLocal == "/tmp/mira-test-home/.local/bin/mira")

        let fromPath = GatewayLauncher.locateMiraBinary(
            bundleURL: bundleURL,
            homeDirectory: homeURL,
            pathEnv: "/custom/bin",
            isExecutable: { $0 == "/custom/bin/mira" }
        )
        #expect(fromPath == "/custom/bin/mira")
    }

    @Test("Reads newly appended mira.log tail after offset and detects fatal startup errors")
    func logTailAndFatalCrashDetection() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let logURL = tempDir.appendingPathComponent("mira.log")
        let initial = "2026-12-08 old startup ok\n"
        try initial.write(to: logURL, atomically: true, encoding: .utf8)
        let offset = UInt64(initial.utf8.count)

        let appended = "starting mira serve...\nError: Address already in use (os error 48)\n"
        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(appended.utf8))
        try handle.close()

        let tail = try #require(GatewayLauncher.readRecentLogTail(from: logURL, afterOffset: offset))
        #expect(!tail.contains("old startup ok"))
        #expect(tail.contains("Address already in use"))

        let fatal = try #require(GatewayLauncher.detectFatalStartupError(in: tail))
        #expect(fatal.contains("Address already in use"))
    }
}

// MARK: - 6. MiraStore Suite

@Suite("MiraStore")
struct MiraStoreTests {
    @Test("Separates appVersion from daemonVersion and detects version mismatch")
    @MainActor
    func versionSeparationAndOfflineDefault() {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003, defaultLocale: "en-US"), appVersion: "0.2.0")
        #expect(!store.gatewayOnline)
        #expect(!store.sseConnected)
        #expect(store.displayAppVersion == "v0.2.0")
        #expect(store.displayDaemonVersion == nil)
        #expect(!store.hasVersionMismatch)
        #expect(store.locale == .enUS)

        store.daemonVersion = "0.1.0-rc.1"
        #expect(store.displayDaemonVersion == "v0.1.0-rc.1")
        #expect(store.hasVersionMismatch)
    }

    @Test("Resets sseConnected = false unconditionally when SSE stream exits normally via EOF")
    @MainActor
    func sseNormalEOFResetsConnectedFlag() async {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        let snap = sampleTelemetry()

        let eofStream = AsyncThrowingStream<TelemetrySnapshot, Error> { continuation in
            continuation.yield(snap)
            continuation.finish() // Normal EOF (no error thrown, e.g. daemon restart)
        }

        let received = await store.consumeTelemetryStreamOnce(eofStream)
        #expect(received)
        #expect(store.gatewayOnline)
        #expect(!store.sseConnected)
        #expect(store.telemetry == snap)
    }

    @Test("handleSystemWake clears sseConnected and increments wake reconnect counter")
    @MainActor
    func wakeFromSleepResetsConnection() {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        store.sseConnected = true
        let before = store.wakeReconnectCount

        store.handleSystemWake()
        #expect(!store.sseConnected)
        #expect(store.wakeReconnectCount == before + 1)
    }

    @Test("Defers background SSE telemetry when popover is hidden and showMemoryInMenuBar is false, flushing on open")
    @MainActor
    func defersTelemetryWhenHiddenAndFlushesOnPopoverOpen() {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        store.showMemoryInMenuBar = false
        store.isPopoverVisible = false

        let initial = sampleTelemetry(usedGb: 40.0, ts: "2026-12-08T12:00:00Z")
        store.applyTelemetrySnapshot(initial)
        // First snapshot populates baseline telemetry.
        #expect(store.telemetry?.mac.usedGb == 40.0)
        #expect(!store.hasDeferredTelemetry)

        // Subsequent SSE snapshots while hidden & memory-% disabled are deferred (zero SwiftUI churn).
        let backgroundUpdate = sampleTelemetry(usedGb: 62.5, ts: "2026-12-08T12:00:03Z")
        store.applyTelemetrySnapshot(backgroundUpdate)
        #expect(store.telemetry?.mac.usedGb == 40.0)
        #expect(store.hasDeferredTelemetry)

        // Opening popover flushes deferred snapshot immediately.
        store.flushDeferredTelemetryIfNeeded()
        #expect(store.telemetry?.mac.usedGb == 62.5)
        #expect(!store.hasDeferredTelemetry)

        // Enabling showMemoryInMenuBar disables deferral so live updates flow immediately.
        store.showMemoryInMenuBar = true
        let liveUpdate = sampleTelemetry(usedGb: 71.0, ts: "2026-12-08T12:00:06Z")
        store.applyTelemetrySnapshot(liveUpdate)
        #expect(store.telemetry?.mac.usedGb == 71.0)
        #expect(!store.hasDeferredTelemetry)
    }

    @Test("JobTransitionTracker emits deduplicated CompletedJobEvent with mira://jobs/<id> on active -> terminal transition")
    func jobTransitionTrackingAndDeduplication() throws {
        var tracker = JobTransitionTracker()
        let running = ActiveJob(
            id: "img-abc123",
            modality: "image",
            node: "wsl_cuda",
            model: "black-forest-labs/FLUX.2-dev",
            status: "running"
        )

        let step1 = tracker.observe(activeJobs: [running], recentJobs: [])
        #expect(step1.completed.isEmpty)
        #expect(step1.disappearedIds.isEmpty)
        #expect(tracker.trackedActive["img-abc123"] != nil)

        let finishedRecent = OverviewRecentJob(
            id: "img-abc123",
            modality: "image",
            node: "wsl_cuda",
            model: "black-forest-labs/FLUX.2-dev",
            status: "succeeded",
            durationMs: 4200
        )
        let step2 = tracker.observe(activeJobs: [], recentJobs: [finishedRecent])
        #expect(step2.completed.count == 1)
        let event = try #require(step2.completed.first)
        #expect(event.id == "img-abc123")
        #expect(event.succeeded)
        #expect(event.modelName == "FLUX.2-dev")
        #expect(event.deepLinkURL.absoluteString == "mira://jobs/img-abc123")

        // Repeating the same recent job never duplicates notifications.
        let step3 = tracker.observe(activeJobs: [], recentJobs: [finishedRecent])
        #expect(step3.completed.isEmpty)
    }

    @Test("JobTransitionTracker detects disappeared active jobs and resolves failed status on detail fetch")
    func jobTransitionDisappearedFetchResolution() throws {
        var tracker = JobTransitionTracker()
        let queued = ActiveJob(
            id: "vid-999",
            modality: "video",
            node: "colab",
            model: "colab/minimax-h3-video",
            status: "queued"
        )
        _ = tracker.observe(activeJobs: [queued], recentJobs: [])

        let gone = tracker.observe(activeJobs: [], recentJobs: [])
        #expect(gone.completed.isEmpty)
        #expect(gone.disappearedIds == ["vid-999"])

        let failedDetail = ActiveJob(
            id: "vid-999",
            modality: "video",
            node: "colab",
            model: "colab/minimax-h3-video",
            status: "failed",
            error: "CUDA OOM"
        )
        let maybeResolved = tracker.resolveFetchedJob(failedDetail)
        let resolved = try #require(maybeResolved)
        #expect(!resolved.succeeded)
        #expect(resolved.error == "CUDA OOM")
        let duplicate = tracker.resolveFetchedJob(failedDetail)
        #expect(duplicate == nil)
    }

    @Test("Uses 10->20->30->60s App Nap backoff when offline and hidden, resetting immediately on popover open and system wake")
    @MainActor
    func offlineBackoffScheduleAndWakePopoverReset() async {
        // Pure backoff schedule verification
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 1, gatewayOnline: false, isPopoverVisible: false) == 10)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 2, gatewayOnline: false, isPopoverVisible: false) == 20)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 3, gatewayOnline: false, isPopoverVisible: false) == 30)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 4, gatewayOnline: false, isPopoverVisible: false) == 60)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 9, gatewayOnline: false, isPopoverVisible: false) == 60)

        // Interactive fast backoff when popover is open or gateway was online
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 1, gatewayOnline: false, isPopoverVisible: true) == 2)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 2, gatewayOnline: false, isPopoverVisible: true) == 3)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 5, gatewayOnline: false, isPopoverVisible: true) == 8)
        #expect(MiraStore.offlineBackoffSeconds(consecutiveFailures: 1, gatewayOnline: true, isPopoverVisible: false) == 2)

        // Live task lifecycle with deterministic lightweight probe hook (no network)
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 1))
        var probeCount = 0
        store.lightweightProbeOverride = {
            probeCount += 1
            return false
        }

        store.start()
        defer { store.stop() }

        let initialDeadline = ContinuousClock.now + .seconds(2)
        while !(store.hasCompletedInitialProbe && store.consecutiveOfflineFailures >= 1), ContinuousClock.now < initialDeadline {
            try? await Task.sleep(for: .milliseconds(15))
        }
        #expect(!store.gatewayOnline)
        #expect(probeCount >= 1)
        #expect(store.consecutiveOfflineFailures >= 1)

        // Opening popover cancels 10-60s sleep, resets backoff, and immediately re-probes.
        let probesBeforeOpen = probeCount
        let resetsBeforeOpen = store.reconnectResetCount
        store.setPopoverVisible(true)
        #expect(store.reconnectResetCount == resetsBeforeOpen + 1)

        let openDeadline = ContinuousClock.now + .seconds(2)
        while probeCount <= probesBeforeOpen, ContinuousClock.now < openDeadline {
            try? await Task.sleep(for: .milliseconds(15))
        }
        #expect(probeCount > probesBeforeOpen)

        // Hiding popover and triggering system wake also resets backoff and immediately re-probes.
        store.setPopoverVisible(false)
        let backoffDeadline = ContinuousClock.now + .seconds(2)
        while store.consecutiveOfflineFailures < 1, ContinuousClock.now < backoffDeadline {
            try? await Task.sleep(for: .milliseconds(15))
        }

        let probesBeforeWake = probeCount
        let resetsBeforeWake = store.reconnectResetCount
        let wakesBefore = store.wakeReconnectCount
        store.handleSystemWake()
        #expect(store.wakeReconnectCount == wakesBefore + 1)
        #expect(store.reconnectResetCount == resetsBeforeWake + 1)

        let wakeDeadline = ContinuousClock.now + .seconds(2)
        while probeCount <= probesBeforeWake, ContinuousClock.now < wakeDeadline {
            try? await Task.sleep(for: .milliseconds(15))
        }
        #expect(probeCount > probesBeforeWake)
    }

    @Test("Syncs, updates, reverts on error, and degrades gracefully on 404 for Energy Mode gpu_share")
    @MainActor
    func energyModeGpuShareLifecycle() async {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003, defaultLocale: "en-US"))
        store.gatewayOnline = true
        #expect(store.gpuShare == 100)
        #expect(store.gpuShareSupported)

        // 1. Refresh from gateway
        var daemonShare = 75
        store.fetchGpuShareOverride = { GpuShareStatus(ok: true, gpuShare: daemonShare) }
        await store.refreshGpuShare()
        #expect(store.gpuShare == 75)
        #expect(store.displayedGpuShare == 75)
        #expect(store.gpuShareSupported)

        // 2. Successful update persists and shows success banner
        var requestedTarget: Int?
        store.setGpuShareOverride = { target in
            requestedTarget = target
            daemonShare = target
            return GpuShareUpdateResponse(ok: true, gpuShare: target, applied: ["qwen4"], persisted: true)
        }
        await store.updateGpuShare(50)
        #expect(requestedTarget == 50)
        #expect(store.gpuShare == 50)
        #expect(store.banner?.tone == .success)
        #expect(store.banner?.message == "Saved Splash GPU share target of 50%")

        // 3. Transient failure keeps the confirmed value and reports an error
        store.setGpuShareOverride = { _ in
            throw MiraAPIError.httpError(statusCode: 500, message: "splash busy")
        }
        await store.updateGpuShare(100)
        #expect(store.gpuShare == 50)
        #expect(store.gpuShareSupported)
        #expect(store.banner?.tone == .error)

        // 4. 404 on older daemon degrades gracefully and resets default to 100
        store.fetchGpuShareOverride = {
            throw MiraAPIError.httpError(statusCode: 404, message: "Not Found")
        }
        await store.refreshGpuShare()
        #expect(!store.gpuShareSupported)
        #expect(store.gpuShare == 100)
    }

    @Test("Surfaces recoverySuggestion, English localized fallbacks, and conditional retry on error banners")
    @MainActor
    func structuredErrorBannersRespectLocaleHintAndRetryable() async {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003, defaultLocale: "en-US"))
        store.gatewayOnline = true

        // 1. Retryable HTTP 503 error surfaces hint and enables Retry action
        var attempts = 0
        store.setGpuShareOverride = { target in
            attempts += 1
            if attempts == 1 {
                throw MiraAPIError.httpError(
                    statusCode: 503,
                    message: "Local engine offline",
                    code: "service_unavailable",
                    type: "service_unavailable",
                    retryable: true,
                    hint: "Ensure the target compute node or local engine is enabled and ready"
                )
            }
            return GpuShareUpdateResponse(ok: true, gpuShare: target, applied: ["qwen4"], persisted: true)
        }
        await store.updateGpuShare(75)
        #expect(store.banner?.tone == .error)
        #expect(store.banner?.message == "Failed to update GPU share: Local engine offline")
        #expect(store.banner?.hint == "Ensure the target compute node or local engine is enabled and ready")
        #expect(store.banner?.isRetryable == true)

        // Triggering banner retry executes the failed action again and succeeds
        await store.retryBannerAction()
        #expect(attempts == 2)
        #expect(store.gpuShare == 75)
        #expect(store.banner?.tone == .success)

        // 2. Non-retryable HTTP 400 error surfaces hint but omits Retry action
        store.setGpuShareOverride = { _ in
            throw MiraAPIError.httpError(
                statusCode: 400,
                message: "Invalid gpu_share",
                code: "bad_request",
                type: "invalid_request_error",
                retryable: false,
                hint: "Verify request parameters and JSON schema"
            )
        }
        await store.updateGpuShare(50)
        #expect(store.banner?.tone == .error)
        #expect(store.banner?.hint == "Verify request parameters and JSON schema")
        #expect(store.banner?.isRetryable == false)

        // 3. Invalid transport response uses English localized fallback when en-US is active
        store.setGpuShareOverride = { _ in
            throw MiraAPIError.invalidResponse
        }
        await store.updateGpuShare(50)
        #expect(store.banner?.tone == .error)
        #expect(store.banner?.message == "Failed to update GPU share: Unexpected gateway response")
        #expect(store.banner?.isRetryable == true)
    }

    @Test("Energy Mode reads live shares and lets users reapply the target after an incomplete update")
    @MainActor
    func energyModeGpuShareLiveState() async {
        let store = MiraStore(config: MiraConfig(host: "localhost", port: 1, defaultLocale: "en-US"))
        store.gatewayOnline = true
        var snapshot = GpuShareStatus(gpuShare: 100, effectiveGpuShare: 75, gpuShareMixed: false)
        var readCount = 0
        store.fetchGpuShareOverride = {
            readCount += 1
            return snapshot
        }

        await store.refreshGpuShare()
        #expect(store.gpuShare == 100)
        #expect(store.displayedGpuShare == 75)

        var applied: [Int] = []
        store.setGpuShareOverride = { target in
            applied.append(target)
            snapshot = GpuShareStatus(gpuShare: 100, gpuShareMixed: true)
            return GpuShareUpdateResponse(gpuShare: 100, applied: ["first"], failed: ["second"])
        }
        await store.updateGpuShare(100)
        #expect(applied == [100])
        #expect(readCount == 2)
        #expect(store.displayedGpuShare == nil)
        #expect(store.gpuShareMixed == true)
        #expect(store.banner?.tone == .error)
        #expect(store.gpuShareUpdateError?.contains("could not apply") == true)

        store.setGpuShareOverride = { target in
            applied.append(target)
            snapshot = GpuShareStatus(gpuShare: 100, effectiveGpuShare: 100, gpuShareMixed: false)
            return GpuShareUpdateResponse(gpuShare: 100, applied: ["first", "second"], persisted: false)
        }
        await store.updateGpuShare(100)
        #expect(readCount == 3)
        #expect(store.displayedGpuShare == 100)
        #expect(store.banner?.tone == .error)
        #expect(store.gpuShareUpdateError?.contains("could not be saved") == true)

        store.setGpuShareOverride = { target in
            applied.append(target)
            return GpuShareUpdateResponse(gpuShare: 100)
        }
        snapshot = GpuShareStatus(gpuShare: 100, effectiveGpuShare: 75, gpuShareMixed: false)
        await store.updateGpuShare(100)
        #expect(applied == [100, 100, 100])
        #expect(readCount == 4)
        #expect(store.displayedGpuShare == 75)
        #expect(store.banner?.tone == .success)
        #expect(store.banner?.message == "Saved Splash GPU share target of 100%")
        #expect(store.gpuShareUpdateError == nil)

        snapshot = GpuShareStatus(gpuShare: 100, gpuShareMixed: false)
        await store.refreshGpuShare()
        #expect(store.displayedGpuShare == nil)
    }
}

// MARK: - 7. StudioWindowController Suite

@Suite("StudioWindowController", .serialized)
struct StudioWindowControllerTests {
    @Test("Settings content fits the window in both locales and connection states",
          arguments: ["en-US", "zh-CN"], [true, false])
    @MainActor
    func settingsContentFitsWindow(locale: String, online: Bool) async throws {
        let store = MiraStore(config: MiraConfig(host: "localhost", port: 1, defaultLocale: locale))
        store.gatewayOnline = online
        store.gpuShareSupported = online
        store.fetchGpuShareOverride = { GpuShareStatus(ok: true, gpuShare: 100) }
        let window = AppWindowManager.makeSettingsWindow(store: store)
        defer { window.close() }

        let view = try #require(window.contentViewController?.view)
        view.layoutSubtreeIfNeeded()
        let contentSize = window.contentLayoutRect.size
        let fittedSize = view.fittingSize
        let top = window.frame.maxY
        #expect(fittedSize.width > 0 && fittedSize.height > 0)
        #expect(abs(contentSize.width - fittedSize.width) <= 1)
        #expect(abs(contentSize.height - fittedSize.height) <= 1)

        store.gatewayOnline = !online
        store.gpuShareSupported = !online
        await Task.yield()
        view.layoutSubtreeIfNeeded()
        let updatedHeight = view.fittingSize.height
        #expect(online ? updatedHeight > fittedSize.height : updatedHeight < fittedSize.height)
        #expect(abs(window.contentLayoutRect.height - updatedHeight) <= 1)
        #expect(abs(window.frame.maxY - top) <= 1)
    }

    @Test("Normalizes view tabs and parses mira:// deep links including mira://jobs/<id>")
    func tabNormalizationAndDeepLinks() throws {
        #expect(AppWindowManager.normalizedTabName("nodes") == "models")
        #expect(AppWindowManager.normalizedTabName("workflows") == "models")
        #expect(AppWindowManager.normalizedTabName("jobs") == "models")
        #expect(AppWindowManager.normalizedTabName("CHAT") == "chat")
        #expect(AppWindowManager.normalizedTabName("voice") == "voice")
        #expect(AppWindowManager.normalizedTabName("unknown-tab") == "overview")

        let jobLink = try #require(AppWindowManager.parseDeepLink(URL(string: "mira://jobs/mus-42")!))
        #expect(jobLink.jobId == "mus-42")
        #expect(jobLink.tab == nil)

        let tabLink = try #require(AppWindowManager.parseDeepLink(URL(string: "mira://studio/image")!))
        #expect(tabLink.tab == "image")
        #expect(tabLink.jobId == nil)

        let directLink = try #require(AppWindowManager.parseDeepLink(URL(string: "mira://models")!))
        #expect(directLink.tab == "models")
        #expect(directLink.jobId == nil)

        #expect(AppWindowManager.parseDeepLink(URL(string: "https://example.com")!) == nil)
    }

    @Test("Preserves pendingViewTab on inline offline error page and consumes only on real Studio URL")
    @MainActor
    func pendingViewTabPreservedOnOfflineErrorPage() {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        let manager = AppWindowManager(store: store, teardownGraceInterval: 0.05)

        let base = store.config.baseURL
        #expect(AppWindowManager.isStudioURL(URL(string: "http://127.0.0.1:8003/"), matching: base))
        #expect(AppWindowManager.isStudioURL(URL(string: "http://127.0.0.1:8003/?tab=chat"), matching: base))
        #expect(!AppWindowManager.isStudioURL(nil, matching: base))
        #expect(!AppWindowManager.isStudioURL(URL(string: "about:blank"), matching: base))
        #expect(!AppWindowManager.isStudioURL(URL(string: "file:///tmp/error.html"), matching: base))
        #expect(!AppWindowManager.isStudioURL(URL(string: "http://127.0.0.1:9999/"), matching: base))

        manager.openStudio(viewTab: "music")
        #expect(manager.pendingViewTab == "music")

        // Inline offline error page finishes at `about:blank` -> must NOT clear `pendingViewTab`.
        manager.handleDidFinishNavigation(url: URL(string: "about:blank"))
        #expect(manager.pendingViewTab == "music")
        #expect(!manager.isStudioURLReady)

        // Real Studio URL finishes -> consumes and clears `pendingViewTab`.
        manager.handleDidFinishNavigation(url: URL(string: "http://127.0.0.1:8003/"))
        #expect(manager.pendingViewTab == nil)
        #expect(manager.isStudioURLReady)

        manager.shutdownForTermination()
    }

    @Test("WebKit retries an offline opening on gateway recovery and leaves a live document intact",
          arguments: [false, true])
    @MainActor
    func studioRecoversOnGatewayReturn(hidden: Bool) async throws {
        func waitFor(_ condition: () -> Bool, sourceLocation: SourceLocation = #_sourceLocation) async throws {
            let deadline = ContinuousClock.now + .seconds(5)
            while !condition(), ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(20))
            }
            try #require(condition(), sourceLocation: sourceLocation)
        }

        // Fail real provisional navigations, then serve a page that records native actions.
        let parameters = NWParameters.tcp
        parameters.requiredInterfaceType = .loopback
        let listener = try NWListener(using: parameters)
        defer { listener.cancel() }
        @MainActor final class Page {
            var serving = false
            var rejected = 0

            func respond(to connection: NWConnection) {
                guard serving else {
                    rejected += 1
                    connection.cancel()
                    return
                }
                connection.start(queue: .main)
                connection.receive(minimumIncompleteLength: "GET /bridge.js ".utf8.count, maximumLength: 8192) { data, _, _, _ in
                    let module = data?.starts(with: "GET /bridge.js ".utf8) == true
                    let mime = module ? "text/javascript" : "text/html"
                    let body = module ? """
                    window.actions = [];
                    window.__miraOpenJob = id => actions.push(id);
                    window.__miraReceiveDrop = (kind, data, name) => actions.push(name);
                    window.addEventListener('load', () => document.title = 'ready');
                    """ : #"<textarea></textarea><script type="module">import "/bridge.js"</script>"#
                    let response = "HTTP/1.1 200 OK\r\nContent-Type: \(mime)\r\nConnection: close\r\n\r\n" + body
                    connection.send(content: Data(response.utf8), completion: .contentProcessed { _ in connection.cancel() })
                }
            }
        }
        let page = Page()
        listener.newConnectionHandler = { connection in
            Task { @MainActor in page.respond(to: connection) }
        }
        listener.start(queue: .main)
        try await waitFor { (listener.port?.rawValue ?? 0) > 0 }
        let port = try #require(listener.port)
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: Int(port.rawValue)))
        let manager = AppWindowManager(store: store)
        defer { manager.shutdownForTermination() }
        manager.openStudio(jobId: "job-42")
        let view = try #require(manager.studioWebViewForTesting)
        let image = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: image)
        defer { try? FileManager.default.removeItem(at: image) }
        manager.handleDroppedFileURLs([image])
        try await waitFor { manager.pendingDrop != nil && !view.isLoading && view.url?.absoluteString == "about:blank" }
        #expect(manager.pendingJobId == "job-42")
        #expect(!manager.isStudioURLReady)

        if hidden { manager.closeStudioWindow() }
        page.serving = true
        store.applyTelemetrySnapshot(sampleTelemetry())
        if hidden {
            #expect(!view.isLoading && manager.hasScheduledTeardown)
            #expect(manager.pendingJobId == "job-42")
            manager.openStudio()
        }
        try await waitFor { manager.isStudioURLReady && view.title == "ready" }
        let actions = try await view.evaluateJavaScript("window.actions") as? [String]
        #expect(actions == ["job-42", image.lastPathComponent])
        #expect(manager.pendingJobId == nil && manager.pendingDrops.isEmpty)

        _ = try await view.evaluateJavaScript("document.querySelector('textarea').value = 'draft'")
        store.gatewayOnline = false
        page.serving = false
        let rejected = page.rejected
        manager.reloadStudio()
        try await waitFor { page.rejected > rejected && !view.isLoading }
        #expect(manager.isStudioURLReady)
        page.serving = true
        store.applyTelemetrySnapshot(sampleTelemetry())
        #expect(!view.isLoading)
        let draft = try await view.evaluateJavaScript("document.querySelector('textarea').value") as? String
        #expect(draft == "draft")
    }

    @Test("Grace timer cancels on warm reopen and destroys Studio WebView after expiry when idle")
    @MainActor
    func teardownGraceTimerWarmReopenAndExpiry() async {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        let manager = AppWindowManager(store: store, teardownGraceInterval: 0.08)
        manager.activeStreamCheckOverride = { false }

        manager.openStudio()
        #expect(manager.hasStudioWindowInstance)

        // Simulate closing Studio: schedules grace timer while keeping window warm.
        manager.closeStudioWindow()
        #expect(manager.hasScheduledTeardown)
        #expect(manager.hasStudioWindowInstance)

        // Reopening within grace period cancels timer cleanly (0ms warm reopen).
        manager.openStudio()
        #expect(!manager.hasScheduledTeardown)
        #expect(manager.hasStudioWindowInstance)

        // Now close window and wait past grace period -> destroys Studio window & WebView.
        var tornDown = false
        manager.onStudioTeardownCompleted = { tornDown = true }
        manager.closeStudioWindow()
        #expect(manager.hasScheduledTeardown)

        let deadline = ContinuousClock.now + .seconds(2)
        while !(tornDown && !manager.hasStudioWindowInstance), ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }

        #expect(tornDown)
        #expect(!manager.hasStudioWindowInstance)
    }

    @Test("Grace timer keeps WebView alive when window.__miraHasActiveStream reports active stream")
    @MainActor
    func teardownGraceTimerProtectsActiveStream() async {
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        let manager = AppWindowManager(store: store, teardownGraceInterval: 0.05)
        var streamChecks = 0
        manager.activeStreamCheckOverride = {
            streamChecks += 1
            return true
        }

        manager.openStudio()
        manager.closeStudioWindow()
        #expect(manager.hasScheduledTeardown)

        let deadline = ContinuousClock.now + .seconds(2)
        while !(streamChecks >= 1 && manager.hasScheduledTeardown), ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }

        // Still alive and rescheduled because active stream is running!
        #expect(streamChecks >= 1)
        #expect(manager.hasStudioWindowInstance)
        #expect(manager.hasScheduledTeardown)

        manager.shutdownForTermination()
        #expect(!manager.hasStudioWindowInstance)
    }

    @Test("FileDropRouter classifies image/audio files and builds safe window.__miraReceiveDrop script")
    func fileDropRouterClassificationAndEncoding() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let imgURL = tempDir.appendingPathComponent("ref.png")
        let audURL = tempDir.appendingPathComponent("clip.wav")
        let txtURL = tempDir.appendingPathComponent("notes.txt")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: imgURL)
        try Data("RIFF".utf8).write(to: audURL)
        try Data("plain".utf8).write(to: txtURL)

        #expect(FileDropRouter.classify(url: imgURL)?.kind == .image)
        #expect(FileDropRouter.classify(url: audURL)?.kind == .audio)
        #expect(FileDropRouter.classify(url: txtURL) == nil)
        #expect(!FileDropRouter.isSupportedFileURL(txtURL))

        let imgPayload = try #require(try FileDropRouter.encodeFile(at: imgURL))
        #expect(imgPayload.kind == .image)
        #expect(imgPayload.filename == "ref.png")
        #expect(imgPayload.dataURL.hasPrefix("data:image/png;base64,"))

        let js = FileDropRouter.jsDispatchScript(for: imgPayload)
        #expect(js.contains("window.__miraReceiveDrop"))
        #expect(js.contains("\"image\""))
        #expect(js.contains("\"ref.png\""))
    }

    @Test("FileDropRouter classifies mp4/mov as audio and dispatches multi-image batches as JSON array")
    func fileDropRouterMp4MovAndMultiImageBatch() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let img1 = tempDir.appendingPathComponent("ref1.png")
        let img2 = tempDir.appendingPathComponent("ref2.jpg")
        let mp4 = tempDir.appendingPathComponent("interview.mp4")
        let mov = tempDir.appendingPathComponent("ScreenRecording.MOV")
        let txt = tempDir.appendingPathComponent("readme.txt")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: img1)
        try Data([0xFF, 0xD8, 0xFF]).write(to: img2)
        try Data("ftypmp42".utf8).write(to: mp4)
        try Data("ftypqt  ".utf8).write(to: mov)
        try Data("ignore".utf8).write(to: txt)

        let mp4Class = try #require(FileDropRouter.classify(url: mp4))
        #expect(mp4Class.kind == .audio)
        #expect(mp4Class.mimeType == "video/mp4")
        #expect(FileDropRouter.isSupportedFileURL(mp4))

        let movClass = try #require(FileDropRouter.classify(url: mov))
        #expect(movClass.kind == .audio)
        #expect(movClass.mimeType == "video/quicktime")
        #expect(FileDropRouter.isSupportedFileURL(mov))

        let imageBatch = try FileDropRouter.encodeFiles(at: [img1, txt, img2])
        #expect(imageBatch.count == 2)
        #expect(imageBatch.map(\.filename) == ["ref1.png", "ref2.jpg"])

        let batchJS = FileDropRouter.jsDispatchScript(for: imageBatch)
        #expect(batchJS.contains("window.__miraReceiveDrop(\"image\", ["))
        #expect(batchJS.contains("\"filename\":\"ref1.png\""))
        #expect(batchJS.contains("\"filename\":\"ref2.jpg\""))
        #expect(batchJS.contains("\"dataUrl\":\"data:image\\/png;base64,") || batchJS.contains("\"dataUrl\":\"data:image/png;base64,"))
        #expect(batchJS.contains("\"dataUrl\":\"data:image\\/jpeg;base64,") || batchJS.contains("\"dataUrl\":\"data:image/jpeg;base64,"))

        let audioBatch = try FileDropRouter.encodeFiles(at: [mp4, mov])
        #expect(audioBatch.count == 1)
        #expect(audioBatch[0].kind == .audio)
        #expect(audioBatch[0].filename == "interview.mp4")

        let audioJS = FileDropRouter.jsDispatchScript(for: audioBatch)
        #expect(audioJS.contains("window.__miraReceiveDrop(\"audio\", "))
        #expect(audioJS.contains("\"interview.mp4\""))
    }

    @Test("MiraStudioWebView passes drops to native DOM when Studio URL is ready and preserves multi-image batches when offline")
    @MainActor
    func studioWebViewDropPassthroughAndMultiImageRouting() async throws {
        final class MockDraggingInfo: NSObject, NSDraggingInfo {
            let pasteboard: NSPasteboard
            init(urls: [URL]) {
                let pb = NSPasteboard(name: NSPasteboard.Name("mira.test.drop.\(UUID().uuidString)"))
                pb.clearContents()
                pb.writeObjects(urls as [NSURL])
                self.pasteboard = pb
                super.init()
            }
            var draggingDestinationWindow: NSWindow? { nil }
            var draggingSourceOperationMask: NSDragOperation { .copy }
            var draggingLocation: NSPoint { .zero }
            var draggedImageLocation: NSPoint { .zero }
            var draggedImage: NSImage? { nil }
            var draggingPasteboard: NSPasteboard { pasteboard }
            var draggingSource: Any? { nil }
            var draggingSequenceNumber: Int { 1 }
            func slideDraggedImage(to screenPoint: NSPoint) {}
            override func namesOfPromisedFilesDropped(atDestination dropDestination: URL) -> [String]? { nil }
            var draggingFormation: NSDraggingFormation {
                get { .default }
                set {}
            }
            var animatesToDestination: Bool {
                get { false }
                set {}
            }
            var numberOfValidItemsForDrop: Int {
                get { 1 }
                set {}
            }
            func enumerateDraggingItems(
                options enumOpts: NSDraggingItemEnumerationOptions,
                for view: NSView?,
                classes classArray: [AnyClass],
                searchOptions: [NSPasteboard.ReadingOptionKey: Any],
                using block: (NSDraggingItem, Int, UnsafeMutablePointer<ObjCBool>) -> Void
            ) {}
            var springLoadingHighlight: NSSpringLoadingHighlight { .none }
            func resetSpringLoading() {}
        }

        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let img1 = tempDir.appendingPathComponent("first.png")
        let img2 = tempDir.appendingPathComponent("second.webp")
        let mp4 = tempDir.appendingPathComponent("voice.mp4")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: img1)
        try Data("RIFF".utf8).write(to: img2)
        try Data("ftypmp42".utf8).write(to: mp4)

        let wv = MiraStudioWebView(frame: NSRect(x: 0, y: 0, width: 640, height: 480), configuration: WKWebViewConfiguration())
        var interceptedURLs: [URL] = []
        wv.onReceiveDroppedFileURLs = { urls in
            interceptedURLs = urls
        }

        let dragInfo = MockDraggingInfo(urls: [img1, img2])

        // When Studio URL is NOT ready, native fallback intercepts and forwards ALL supported URLs.
        wv.shouldPassDropsToWeb = { false }
        #expect(wv.resolveDropRoute(for: dragInfo.draggingPasteboard) == .handleNatively([img1, img2]))
        #expect(wv.draggingEntered(dragInfo) == .copy)
        #expect(wv.performDragOperation(dragInfo))
        #expect(interceptedURLs == [img1, img2])

        // When Studio URL IS ready, drop passes through to WebView DOM (native bridge does NOT hijack).
        interceptedURLs = []
        wv.shouldPassDropsToWeb = { true }
        #expect(wv.resolveDropRoute(for: dragInfo.draggingPasteboard) == .passToWeb)
        #expect(interceptedURLs.isEmpty)

        // Verify AppWindowManager preserves multi-image drops without forcing a tab switch to "image",
        // and flips its real Studio WebView drop route to `.passToWeb` once the live Studio URL finishes loading.
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003))
        let manager = AppWindowManager(store: store, teardownGraceInterval: 0.05)
        defer { manager.shutdownForTermination() }

        manager.handleDroppedFileURLs([img1, img2])
        let imgDeadline = ContinuousClock.now + .seconds(2)
        while manager.pendingDrops.count < 2, ContinuousClock.now < imgDeadline {
            try? await Task.sleep(for: .milliseconds(15))
        }
        #expect(manager.pendingDrops.map(\.filename) == ["first.png", "second.webp"])
        #expect(manager.pendingViewTab == nil)
        #expect(manager.studioWebViewForTesting?.resolveDropRoute(for: dragInfo.draggingPasteboard) == .handleNatively([img1, img2]))

        // Verify mp4 routes as audio to the "voice" tab.
        manager.handleDroppedFileURLs([mp4])
        let audioDeadline = ContinuousClock.now + .seconds(2)
        while manager.pendingDrop?.filename != "voice.mp4", ContinuousClock.now < audioDeadline {
            try? await Task.sleep(for: .milliseconds(15))
        }
        #expect(manager.pendingDrop?.kind == .audio)
        #expect(manager.pendingViewTab == "voice")

        // Once Studio finishes loading on the live origin, drops delegate straight to Web DOM.
        manager.handleDidFinishNavigation(url: URL(string: "http://127.0.0.1:8003/"))
        #expect(manager.isStudioURLReady)
        #expect(manager.studioWebViewForTesting?.resolveDropRoute(for: dragInfo.draggingPasteboard) == .passToWeb)
    }

    @Test("Studio WKWebView omits plaintext apiKey from user scripts and rejects cross-port localhost navigation")
    @MainActor
    func studioWebViewNoPlaintextTokenAndStrictSameOriginPolicy() throws {
        let secret = "mira-secret-sentinel-token-9421"
        let store = MiraStore(config: MiraConfig(host: "127.0.0.1", port: 8003, apiKey: secret))
        let manager = AppWindowManager(store: store, teardownGraceInterval: 0.05)
        defer { manager.shutdownForTermination() }

        manager.openStudio()
        let wv = try #require(manager.studioWebViewForTesting)
        let scripts = wv.configuration.userContentController.userScripts.map(\.source)
        #expect(!scripts.isEmpty)

        for script in scripts {
            #expect(!script.contains(secret))
            #expect(!script.contains("api-key-input"))
        }
        #expect(scripts.contains { $0.contains("mira-macos-app") })
        #expect(scripts.contains { $0.contains("mira-macos-chrome-fallback") })

        // Drop passthrough tracks isStudioURLReady accurately.
        #expect(wv.shouldPassDropsToWeb?() == false)
        manager.handleDidFinishNavigation(url: URL(string: "http://127.0.0.1:8003/"))
        #expect(wv.shouldPassDropsToWeb?() == true)

        // Navigation policy strictly requires matching host AND port as baseURL.
        let base = store.config.baseURL
        #expect(AppWindowManager.shouldAllowInStudioNavigation(URL(string: "http://127.0.0.1:8003/"), matching: base))
        #expect(AppWindowManager.shouldAllowInStudioNavigation(URL(string: "http://127.0.0.1:8003/?view=chat"), matching: base))
        #expect(AppWindowManager.shouldAllowInStudioNavigation(URL(string: "about:blank"), matching: base))
        #expect(!AppWindowManager.shouldAllowInStudioNavigation(URL(string: "http://127.0.0.1:3000/"), matching: base))
        #expect(!AppWindowManager.shouldAllowInStudioNavigation(URL(string: "http://localhost:8003/"), matching: base))
        #expect(!AppWindowManager.shouldAllowInStudioNavigation(URL(string: "http://localhost:3000/"), matching: base))
        #expect(!AppWindowManager.shouldAllowInStudioNavigation(URL(string: "http://[::1]:8003/"), matching: base))
        #expect(!AppWindowManager.shouldAllowInStudioNavigation(URL(string: "https://example.com/"), matching: base))
    }

    @Test("WindowDragStripView pins to top 32pt clearing traffic lights and injects mira-macos-app into WKWebView")
    @MainActor
    func windowDragStripAndWKWebViewClassInjection() async throws {
        let expectedNonFlipped = WindowDragStripView.expectedFrame(inContainerSize: CGSize(width: 1280, height: 840))
        #expect(expectedNonFlipped == CGRect(x: 76, y: 808, width: 1204, height: 32))

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 840))
        let webPlaceholder = NSView(frame: container.bounds)
        webPlaceholder.autoresizingMask = [.width, .height]
        container.addSubview(webPlaceholder)

        let strip = WindowDragStripView.install(in: container)
        container.layoutSubtreeIfNeeded()
        #expect(strip.mouseDownCanMoveWindow)
        #expect(container.hitTest(NSPoint(x: 24, y: 824)) === webPlaceholder)
        #expect(container.hitTest(NSPoint(x: 320, y: 824)) === strip)
        #expect(container.hitTest(NSPoint(x: 320, y: 800)) === webPlaceholder)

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

    @Test("Grants WebKit media capture permission only for microphone on loopback origins")
    func mediaCapturePermissionLoopbackMicrophoneOnly() {
        // Loopback origins + microphone -> grant
        #expect(AppWindowManager.shouldGrantMediaCapturePermission(host: "127.0.0.1", type: .microphone))
        #expect(AppWindowManager.shouldGrantMediaCapturePermission(host: "localhost", type: .microphone))
        #expect(AppWindowManager.shouldGrantMediaCapturePermission(host: "::1", type: .microphone))
        #expect(AppWindowManager.shouldGrantMediaCapturePermission(host: "[::1]", type: .microphone))
        #expect(AppWindowManager.shouldGrantMediaCapturePermission(host: "LOCALHOST", type: .microphone))

        // Camera and camera+microphone -> deny even on loopback
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "127.0.0.1", type: .camera))
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "127.0.0.1", type: .cameraAndMicrophone))
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "localhost", type: .camera))
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "::1", type: .cameraAndMicrophone))

        // External, non-loopback, empty, and nil hosts -> deny even for microphone
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "example.com", type: .microphone))
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "198.51.100.2", type: .microphone))
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: "", type: .microphone))
        #expect(!AppWindowManager.shouldGrantMediaCapturePermission(host: nil, type: .microphone))
    }
}

// MARK: - 8. WidgetSnapshot Suite

@Suite("WidgetSnapshot")
struct WidgetSnapshotTests {
    @Test("Decodes ~/.local/share/mira/widget-snapshot.json 1:1 schema and checks freshness")
    func decodeWidgetSnapshotJSON() throws {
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
    func convertOverviewToWidgetSnapshot() throws {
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
    func localFileZeroNetworkLoad() async throws {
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

        let deadConfig = MiraConfig(host: "127.0.0.1", port: 1)
        let loaded = await WidgetSnapshotLoader.loadLive(
            config: deadConfig,
            snapshotURL: fileURL,
            now: now.addingTimeInterval(5),
            actionDateOverride: now.addingTimeInterval(-60)
        )
        #expect(loaded.isOnline)
        #expect(loaded.todayJobs == 12)
        #expect(loaded.todayTokens == 3450)
        #expect(loaded.mediaCounts.total == 3)
    }

    @Test("Bypasses fresh local widget-snapshot.json cache when user action timestamp is newer")
    func actionTimestampCacheBypass() async throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let baseTime = Date(timeIntervalSince1970: 1_796_500_000)
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]

        let fixture = WidgetSnapshot(
            updatedAt: iso.string(from: baseTime),
            mac: WidgetSnapshot.placeholder.mac,
            wsl: WidgetSnapshot.placeholder.wsl,
            colab: WidgetSnapshot.placeholder.colab,
            loadedModels: WidgetSnapshot.placeholder.loadedModels,
            todayJobs: 7,
            todayTokens: 900,
            mediaCounts: WidgetMediaCounts(),
            recentJobs: [],
            isOnline: true
        )

        let fileURL = tempDir.appendingPathComponent("widget-snapshot.json")
        try JSONEncoder().encode(fixture).write(to: fileURL)

        let newerActionDate = baseTime.addingTimeInterval(5)
        #expect(WidgetSnapshotLoader.isSupersededByAction(fixture, actionDate: newerActionDate))
        #expect(!WidgetSnapshotLoader.isSupersededByAction(fixture, actionDate: baseTime.addingTimeInterval(-5)))

        // With dead HTTP port + action newer than file timestamp, loader MUST bypass fresh file cache,
        // attempt live HTTP fetch, and gracefully return the cached snapshot marked offline.
        let deadConfig = MiraConfig(host: "127.0.0.1", port: 1)
        let loaded = await WidgetSnapshotLoader.loadLive(
            config: deadConfig,
            snapshotURL: fileURL,
            now: baseTime.addingTimeInterval(10),
            actionDateOverride: newerActionDate
        )
        #expect(!loaded.isOnline)
        #expect(loaded.todayJobs == 7)
    }

    @Test("Prefers /api/overview today 24h metrics over cumulative summary totals so widget refresh never jumps")
    func prefersOverviewTodayStatsOverCumulativeSummary() throws {
        let overviewJSON = """
        {
          "version": "0.2.1",
          "default_locale": "zh-CN",
          "default_model": "incoai/Qwen4-35B-A3B-Splash",
          "max_hot": 2,
          "telemetry": {
            "ts": "2026-12-10T05:15:13Z",
            "mac": {"total_gb":128.0,"used_gb":64.0,"wired_gb":30.0,"compressed_gb":5.0,"free_gb":64.0,"thermal_state":"nominal","memory_pressure":"normal"},
            "models": [],
            "wsl": {"enabled":true,"reachable":true,"active_job_id":null,"gpu_name":"RTX 4070 Ti SUPER","vram_used_mb":512.0,"vram_total_mb":16376.0,"gpu_util_pct":2.0,"temp_c":35.0,"power_w":9.0,"updated_at":"2026-12-10T05:15:00Z"},
            "colab": {"enabled":true,"state":"sleeping","gpu_model":"A100","cu_balance":2490.0,"cu_today":6.5,"profile":"minimax-h3-studio","detail":"stopped"}
          },
          "active_jobs": [],
          "summary": {
            "total_jobs": 500,
            "last_24h_jobs": 19,
            "total_completion_tokens": 987654,
            "by_modality": [
              {"modality":"image","total_jobs":80,"succeeded_jobs":75},
              {"modality":"video","total_jobs":20,"succeeded_jobs":18},
              {"modality":"music","total_jobs":15,"succeeded_jobs":14},
              {"modality":"tts","total_jobs":30,"succeeded_jobs":29}
            ]
          },
          "today": {
            "jobs": 7,
            "tokens": 4200,
            "media_counts": {
              "image": 2,
              "video": 0,
              "music": 1,
              "voice": 3
            }
          },
          "recent_jobs": []
        }
        """

        let overview = try JSONDecoder().decode(OverviewResponse.self, from: Data(overviewJSON.utf8))
        let snap = WidgetSnapshot.from(overview: overview)

        #expect(snap.todayJobs == 7)
        #expect(snap.todayTokens == 4200)
        #expect(snap.formattedTokens == "4.2k")
        #expect(snap.mediaCounts == WidgetMediaCounts(image: 2, video: 0, music: 1, voice: 3))

        // Zero-activity 24h window must still report 0 instead of falling back to cumulative summary.
        let zeroTodayJSON = overviewJSON.replacingOccurrences(
            of: """
            "today": {
                "jobs": 7,
                "tokens": 4200,
                "media_counts": {
                  "image": 2,
                  "video": 0,
                  "music": 1,
                  "voice": 3
                }
              }
            """,
            with: """
            "today": {
                "jobs": 0,
                "tokens": 0,
                "media_counts": {}
              }
            """
        )
        let zeroOverview = try JSONDecoder().decode(OverviewResponse.self, from: Data(zeroTodayJSON.utf8))
        let zeroSnap = WidgetSnapshot.from(overview: zeroOverview)
        #expect(zeroSnap.todayJobs == 0)
        #expect(zeroSnap.todayTokens == 0)
        #expect(zeroSnap.mediaCounts.total == 0)
    }

    @Test("Decodes legacy v0.2.1 JSON payloads cleanly without any Wave 2 optional keys")
    func legacyV021BackwardCompatibilityDecoding() throws {
        let legacyVersionJSON = """
        {"name":"Mira","version":"0.2.1","slogan_zh":"用爱与 Gemini 打造","slogan_en":"Crafted with ♥ and Gemini","repo":"https://github.com/Surfire/Mira","license":"MIT"}
        """
        let version = try JSONDecoder().decode(VersionInfo.self, from: Data(legacyVersionJSON.utf8))
        #expect(version.version == "0.2.1")
        #expect(version.gitCommit == nil)
        #expect(version.webHash == nil)
        #expect(version.buildTime == nil)

        let legacyJobsJSON = """
        {"active":[{"id":"img-legacy","modality":"image","node":"wsl_cuda","model":"black-forest-labs/FLUX.2-dev","status":"running","created_at":"2026-12-10T05:00:00Z","progress_pct":45.0,"step_info":"denoising"}]}
        """
        let jobs = try JSONDecoder().decode(JobsListResponse.self, from: Data(legacyJobsJSON.utf8))
        #expect(jobs.active.count == 1)
        #expect(jobs.history == nil)
        #expect(jobs.active[0].cleanupState == nil)
        #expect(jobs.active[0].deliveryState == nil)
        #expect(jobs.active[0].fetchRetryable == nil)

        let legacyOverviewJSON = """
        {
          "version": "0.2.1",
          "max_hot": 2,
          "telemetry": {
            "ts": "2026-12-10T05:15:13Z",
            "mac": {"total_gb":128.0,"used_gb":64.0,"wired_gb":30.0,"compressed_gb":5.0,"free_gb":64.0,"thermal_state":"nominal","memory_pressure":"normal"},
            "models": [],
            "wsl": {"enabled":true,"reachable":true,"active_job_id":null,"gpu_name":"RTX 4070 Ti SUPER","vram_used_mb":512.0,"vram_total_mb":16376.0,"gpu_util_pct":2.0,"temp_c":35.0,"power_w":9.0,"updated_at":"2026-12-10T05:15:00Z"},
            "colab": {"enabled":true,"state":"sleeping","gpu_model":"A100","cu_balance":2490.0,"cu_today":6.5,"profile":"minimax-h3-studio","detail":"stopped"}
          },
          "active_jobs": [],
          "today": {"jobs": 3, "tokens": 1200, "media_counts": {"image": 1, "video": 0, "music": 1, "voice": 0}},
          "recent_jobs": [{"id":"img-1","modality":"image","node":"wsl_cuda","model":"FLUX","status":"succeeded","created_at":"2026-12-10T05:10:00Z","duration_ms":3000}]
        }
        """
        let overview = try JSONDecoder().decode(OverviewResponse.self, from: Data(legacyOverviewJSON.utf8))
        #expect(overview.today?.jobs == 3)
        #expect(overview.today?.allTimeMediaCounts == nil)
        #expect(overview.today?.window == nil)
        #expect(overview.recentJobs?.first?.error == nil)
        #expect(overview.recentJobs?.first?.deliveryState == nil)
        #expect(overview.recentJobs?.first?.fetchRetryable == nil)

        let legacyWidgetJSON = """
        {
          "updated_at": "2026-12-10T05:15:13Z",
          "mac": {"total_gb":128.0,"used_gb":64.0,"wired_gb":30.0,"compressed_gb":5.0,"free_gb":64.0,"thermal_state":"nominal","memory_pressure":"normal"},
          "wsl": {"enabled":false,"reachable":false,"active_job_id":null,"gpu_name":null,"vram_used_mb":0,"vram_total_mb":0,"gpu_util_pct":0,"temp_c":0,"power_w":0,"updated_at":null},
          "colab": {"enabled":false,"state":"offline","gpu_model":null,"cu_balance":null,"cu_today":null,"profile":null,"detail":null},
          "loaded_models": [],
          "today_jobs": 3,
          "today_tokens": 1200,
          "media_counts": {"image": 1, "video": 0, "music": 1, "voice": 0},
          "recent_jobs": []
        }
        """
        let widget = try WidgetSnapshotLoader.decodeSnapshot(from: Data(legacyWidgetJSON.utf8))
        #expect(widget.todayJobs == 3)
        #expect(widget.allTimeMediaCounts == nil)
    }

    @Test("Decodes Wave 2 additive JSON payloads accurately across version, jobs, overview, and widget-snapshot")
    func wave2AdditivePayloadsDecoding() throws {
        let versionJSON = """
        {"name":"Mira","version":"0.2.2","slogan_zh":"用爱与 Gemini 打造","slogan_en":"Crafted with ♥ and Gemini","repo":"https://github.com/Surfire/Mira","license":"MIT","git_commit":"a1b2c3d4","web_hash":"9f8e7d6c","build_time":"2026-12-12T02:00:00Z"}
        """
        let version = try JSONDecoder().decode(VersionInfo.self, from: Data(versionJSON.utf8))
        #expect(version.gitCommit == "a1b2c3d4")
        #expect(version.webHash == "9f8e7d6c")
        #expect(version.buildTime == "2026-12-12T02:00:00Z")

        let jobsJSON = """
        {
          "active": [
            {
              "id": "vid-cancel-1",
              "modality": "video",
              "node": "wsl_cuda",
              "model": "Wan2.2",
              "status": "cancelling",
              "created_at": "2026-12-12T02:10:00Z",
              "progress_pct": 62.5,
              "step_info": "tearing down CUDA worker",
              "cleanup_state": "draining",
              "delivery_state": "pending",
              "fetch_retryable": false
            }
          ],
          "history": [
            {
              "id": "img-fail-2",
              "modality": "image",
              "node": "colab",
              "model": "colab/minimax-h3-image",
              "status": "failed",
              "created_at": "2026-12-12T02:05:00Z",
              "duration_ms": 14200,
              "error": "Remote artifact download timed out",
              "delivery_state": "fetch_failed",
              "fetch_retryable": true
            }
          ]
        }
        """
        let jobsList = try JSONDecoder().decode(JobsListResponse.self, from: Data(jobsJSON.utf8))
        #expect(jobsList.active.count == 1)
        #expect(jobsList.active[0].status == "cancelling")
        #expect(jobsList.active[0].isActive)
        #expect(jobsList.active[0].isCancelling)
        #expect(jobsList.active[0].cleanupState == "draining")
        #expect(jobsList.active[0].deliveryState == "pending")
        #expect(jobsList.active[0].fetchRetryable == false)

        let hist = try #require(jobsList.history?.first)
        #expect(hist.id == "img-fail-2")
        #expect(hist.error == "Remote artifact download timed out")
        #expect(hist.deliveryState == "fetch_failed")
        #expect(hist.fetchRetryable == true)

        let overviewJSON = """
        {
          "version": "0.2.2",
          "max_hot": 2,
          "telemetry": {
            "ts": "2026-12-12T02:15:00Z",
            "mac": {"total_gb":128.0,"used_gb":58.0,"wired_gb":24.0,"compressed_gb":5.0,"free_gb":70.0,"thermal_state":"nominal","memory_pressure":"normal"},
            "models": [],
            "wsl": {"enabled":true,"reachable":true,"active_job_id":null,"gpu_name":"RTX 4070 Ti SUPER","vram_used_mb":512.0,"vram_total_mb":16376.0,"gpu_util_pct":2.0,"temp_c":35.0,"power_w":9.0,"updated_at":"2026-12-12T02:14:50Z"},
            "colab": {"enabled":true,"state":"sleeping","gpu_model":"A100","cu_balance":2490.0,"cu_today":6.5,"profile":"minimax-h3-studio","detail":"stopped"}
          },
          "active_jobs": [],
          "summary": {
            "total_jobs": 320,
            "last_24h_jobs": 14,
            "total_completion_tokens": 250000,
            "last_24h_tokens": 9800,
            "last_24h_media_counts": {"image": 4, "video": 1, "music": 2, "voice": 3},
            "all_time_media_counts": {"image": 80, "video": 15, "music": 30, "voice": 50},
            "total_voice_chars": 42000,
            "today_voice_chars": 1800
          },
          "today": {
            "jobs": 5,
            "tokens": 3100,
            "media_counts": {"image": 2, "video": 0, "music": 1, "voice": 1},
            "all_time_media_counts": {"image": 80, "video": 15, "music": 30, "voice": 50},
            "window": "local_calendar_today"
          },
          "recent_jobs": []
        }
        """
        let overview = try JSONDecoder().decode(OverviewResponse.self, from: Data(overviewJSON.utf8))
        #expect(overview.today?.window == "local_calendar_today")
        #expect(overview.summary?.last24hTokens == 9800)
        #expect(overview.summary?.totalVoiceChars == 42000)
        #expect(overview.summary?.todayVoiceChars == 1800)

        let snap = WidgetSnapshot.from(overview: overview)
        #expect(snap.todayJobs == 5)
        #expect(snap.todayTokens == 3100)
        #expect(snap.mediaCounts == WidgetMediaCounts(image: 2, video: 0, music: 1, voice: 1))
        #expect(snap.allTimeMediaCounts == WidgetMediaCounts(image: 80, video: 15, music: 30, voice: 50))
        #expect(snap.updatedDate != nil)
    }

    @Test("ActiveJob.isActive treats running, queued, paused, and cancelling as active and terminal states as inactive")
    func activeJobIsActiveStates() {
        func makeJob(_ status: String) -> ActiveJob {
            ActiveJob(id: "j-\(status)", modality: "image", node: "mac_local", model: "FLUX", status: status)
        }
        #expect(makeJob("running").isActive)
        #expect(makeJob("queued").isActive)
        #expect(makeJob("paused").isActive)
        #expect(makeJob("paused").isPaused)
        #expect(!makeJob("running").isPaused)
        #expect(makeJob("cancelling").isActive)
        #expect(makeJob("cancelling").isCancelling)
        #expect(!makeJob("succeeded").isActive)
        #expect(!makeJob("failed").isActive)
        #expect(!makeJob("cancelled").isActive)
    }

    @Test("JobTransitionTracker propagates error from history/recent and FIFO-evicts oldest notifiedIds")
    func jobTrackerHistoryErrorAndFIFOEviction() throws {
        var tracker = JobTransitionTracker(maxNotifiedHistory: 3)

        // Track a job moving through cancelling -> failed via history/recent with error detail.
        let cancelling = ActiveJob(
            id: "job-1",
            modality: "video",
            node: "wsl_cuda",
            model: "Wan2.2",
            status: "cancelling"
        )
        let obs1 = tracker.observe(activeJobs: [cancelling], recentJobs: [])
        #expect(obs1.completed.isEmpty)
        #expect(tracker.trackedActive["job-1"] != nil)

        let failedRecent = OverviewRecentJob(
            id: "job-1",
            modality: "video",
            node: "wsl_cuda",
            model: "Wan2.2",
            status: "failed",
            durationMs: 9100,
            error: "CUDA worker aborted cleanly",
            deliveryState: "failed",
            fetchRetryable: false
        )
        let obs2 = tracker.observe(activeJobs: [], recentJobs: [failedRecent])
        let event = try #require(obs2.completed.first)
        #expect(!event.succeeded)
        #expect(event.error == "CUDA worker aborted cleanly")
        #expect(tracker.hasNotified("job-1"))

        // Complete 3 more jobs (job-2, job-3, job-4) so cap=3 deterministically evicts oldest ("job-1").
        for idx in 2...4 {
            let id = "job-\(idx)"
            _ = tracker.observe(
                activeJobs: [ActiveJob(id: id, modality: "image", node: "mac_local", model: "FLUX", status: "running")],
                recentJobs: []
            )
            _ = tracker.observe(
                activeJobs: [],
                recentJobs: [OverviewRecentJob(id: id, modality: "image", node: "mac_local", model: "FLUX", status: "succeeded")]
            )
        }

        #expect(tracker.notifiedCount == 3)
        #expect(!tracker.hasNotified("job-1"))
        #expect(tracker.hasNotified("job-2"))
        #expect(tracker.hasNotified("job-3"))
        #expect(tracker.hasNotified("job-4"))
    }

    @Test("WidgetSnapshotLoader treats 65s-old local snapshot as fresh under default 75s idle window")
    func widgetLoaderDefault75sIdleFreshnessWindow() throws {
        let base = Date(timeIntervalSince1970: 1_796_600_000)
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]

        let snap = WidgetSnapshot(
            updatedAt: iso.string(from: base),
            mac: WidgetSnapshot.placeholder.mac,
            wsl: WidgetSnapshot.placeholder.wsl,
            colab: WidgetSnapshot.placeholder.colab,
            loadedModels: [],
            todayJobs: 4,
            todayTokens: 500,
            mediaCounts: WidgetMediaCounts(),
            allTimeMediaCounts: WidgetMediaCounts(image: 10, video: 2, music: 3, voice: 4),
            recentJobs: [],
            isOnline: true
        )

        #expect(WidgetSnapshotLoader.isFresh(snap, now: base.addingTimeInterval(65)))
        #expect(!WidgetSnapshotLoader.isFresh(snap, now: base.addingTimeInterval(80)))
        #expect(snap.markedOffline().allTimeMediaCounts == WidgetMediaCounts(image: 10, video: 2, music: 3, voice: 4))
    }
}
