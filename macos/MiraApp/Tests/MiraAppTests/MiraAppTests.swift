import Foundation
import Testing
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

@Test("Falls back to default 127.0.0.1:8003 and splash token when config is missing or empty")
func testDefaultFallbackConfig() {
    let cfg = MiraConfig.parse(toml: "# empty file\n")
    #expect(cfg.host == "127.0.0.1")
    #expect(cfg.port == 8003)
    #expect(cfg.apiKey == "splash")
    #expect(cfg.baseURL.absoluteString == "http://127.0.0.1:8003")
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
