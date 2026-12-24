<p align="center">
  <img src="docs/brand/mira-logo.svg" width="72" height="72" alt="Mira Logo">
</p>

<h1 align="center">Mira</h1>

<p align="center">
  <strong>Personal Multi-Node, Multimodal Local AI Hub — a thin Rust control plane unifying Apple Silicon and ephemeral zero-resident CUDA GPUs.</strong><br>
  Never reimplement inference engines; orchestrate the best ones with zero hot-path tax. Unify local <code>Splash 1.8.2</code> 250+ tok/s 1M-context chat (<code>nvfp4</code> KV &amp; live Energy Mode), <code>Qwen3-TTS/ASR</code> multi-style voice cloning with auto-verification, <code>MiniMax-Music3</code> lossless FLAC music, ephemeral WSL/Linux <code>MiniMax-H3</code> image/video generation, and PEP 723 CUDA workflows inside one native <code>Mira.app</code>, Web Studio, and multimodal CLI / MCP server.
</p>

<p align="center">
  <a href="https://github.com/Surfire/Mira/releases/latest"><img src="https://img.shields.io/github/v/release/Surfire/Mira?style=flat-square&color=c47b29&label=Release" alt="Latest Release"></a>
  <a href="https://github.com/Surfire/Mira/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Surfire/Mira/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status"></a>
  <img src="https://img.shields.io/badge/Platform-macOS_14%2B_Apple_Silicon-1e293b?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/Stack-Rust_%2B_SwiftUI_%2B_Splash%2FMLX%2FCUDA-0f172a?style=flat-square" alt="Stack">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <strong>English</strong> ·
  <a href="README.md">简体中文</a> ·
  <a href="https://github.com/Surfire/Mira/wiki">Wiki Docs</a> ·
  <a href="docs/design.md">Architecture</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="https://github.com/Surfire/Mira/discussions">Discussions</a>
</p>

<p align="center">
  <a href="#30-second-quick-start">30-Second Start</a> ·
  <a href="#five-core-capabilities">Capabilities</a> ·
  <a href="#studio-gallery">Gallery</a> ·
  <a href="#multi-node-architecture">Architecture</a> ·
  <a href="#measured-benchmarks">Benchmarks</a> ·
  <a href="#four-hard-privacy-and-security-red-lines">Privacy</a> ·
  <a href="#build-from-source-and-verification">Build &amp; Docs</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/studio-overview-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/studio-overview-light.png">
    <img src="assets/readme/studio-overview-light.png" width="98%" alt="Mira Studio Compute Overview showing Apple Silicon unified memory, ephemeral WSL CUDA, and SQLite telemetry charts">
  </picture>
</p>

| **234–285 tok/s** · Native 1M Context | **298 MiB** · Zero-Resident WSL VRAM | **RTF 0.52** · Voice Clone + ASR Diff | **100% Local-First** · MIT Open Source |
| :---: | :---: | :---: | :---: |
| Splash 1.8.2 + Inco DFlash2 + `nvfp4` KV, p50 TTFT 31–72 ms | Idle-TTL teardown keeps desktop/gaming GPU free | Multi-style Qwen3-TTS + Qwen3-ASR + MiniMax-Music3 FLAC | Loopback `127.0.0.1` default, zero telemetry |

> **Source preview**  `v0.3.0-rc.1` brings unified model management, confirmed downloads and deletions, node-aware evaluation, and streaming ASR. See the [RC notes](CHANGELOG.md#v030-rc1). The download and Homebrew instructions below are for the stable channel. Benchmark figures reflect the listed engine and hardware. For build reports, include the version, commit, Web digest and local changes indicator from About Mira.

---

## 30-Second Quick Start

### 1. Install the Stable Release

- **Direct macOS App Download (Recommended · macOS 14+ Apple Silicon)**: Download **`Mira-macos-arm64.dmg`** from [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) (optionally verify via `SHA256SUMS.txt`), then drag **`Mira.app`** (bundled with the MenuBar app, `WidgetKit` desktop widgets, and embedded `mira` core binary) into `/Applications`.
  > If macOS Gatekeeper blocks first launch on a community build, run once in Terminal:
  > ```sh
  > xattr -dr com.apple.quarantine /Applications/Mira.app
  > ```
- **Homebrew Cask (Recommended · installs `Mira.app`, widgets & `mira` CLI in one step)**:
  ```sh
  brew install --cask --no-quarantine surfire/tap/mira
  ```
  > Upgrade with `brew upgrade --cask --no-quarantine mira`; uninstall while keeping configs/data with `brew uninstall --cask mira`.
- **Standalone CLI & Daemon Tarball**: Download **`mira-cli-macos-arm64.tar.gz`** from [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) (contains the `mira` single binary + `skills/mira/SKILL.md`) and extract it into `~/.local/bin` for headless or terminal-first usage.

### 2. Three-Step First Run

```sh
# 1. Install Splash for Apple Silicon LLM/VLM acceleration
brew install incoai/tap/splash

# 2. Generate default configuration (binds strictly to 127.0.0.1:8003)
mkdir -p ~/.config/mira
mira init-config > ~/.config/mira/mira.toml

# 3. Verify readiness and start the daemon (open http://127.0.0.1:8003/ or launch Mira.app)
mira diagnose && mira serve
```

### 3. One-Line Multimodal Tour

| Try this command | What Mira executes |
| :--- | :--- |
| `mira status` | Live telemetry across Apple Silicon unified memory, hot Splash models, and remote CUDA VRAM |
| `mira chat "Explain Apple Silicon unified memory in 3 bullets"` | Streams directly from local Splash (`Qwen4-35B-A3B-Splash`); add `--image` for vision |
| `mira image "warm ceramic vase in morning light" -o ./vase.png` | Ephemeral WSL `MiniMax-H3-Image` (6-step 1024×1024, supports `--ref` multi-reference edits) |
| `mira video "rain on neon window with soft thunder" -o ./rain.mp4` | 8-step video with **native 32 kHz stereo audio**; chain shots via `--from-last-frame` |
| `mira music "cozy acoustic guitar lo-fi" --instrumental -o ./lofi.flac` | Native Apple Silicon `MiniMax-Music3` MLX synthesis exported as lossless FLAC |
| `mira tts "Welcome to Mira" --verify-asr -o ./hello.wav` | Local `Qwen3-TTS` synthesis/cloning with automatic `Qwen3-ASR` transcript verification |
| `mira skill install --target auto` | Installs Mira's `SKILL.md` into Pi, Agents, Claude Code, and Codex |

<details>
<summary>Expand Full CLI Cheat Sheet</summary>

```sh
mira serve [--host 127.0.0.1] [--port 8003]              # Start Rust control plane & embedded Web Studio
mira diagnose [--fix] [--network] [--json]               # Check toolchain, Splash, config, node health & self-heal
mira daemon [install | uninstall | status | logs [-f]]   # Manage macOS LaunchAgent background daemon
mira mcp                                                 # Native stdio MCP JSON-RPC server (20 multimodal tools)
mira status [--json]                                     # Live multi-node telemetry & model residency
mira gpu-share [50..100] [--json]                         # Show the observed share or set the Splash target
mira chat "<prompt>" [--model ...] [--image FILE]        # Local Splash or optional cloud VLM chat/vision
mira char [list | show | save | anchor | delete]         # Manage character consistency profiles & 1024x1024 anchors
mira image "<prompt>" [--char ID] [--pose-ref IMG] [-o]  # T2I, character lock & multi-ref editing (<Picture 1..9>)
mira video "<prompt>" [--ref IMG] [--from-last-frame MP4]# Synced stereo A/V video, I2V continuation & Ref2V
mira music "<style>" [--lyrics-file ...] [-o OUT.flac]   # Local MiniMax-Music3 MLX music + FLAC/MP3/M4A/WAV export
mira tts "<text>" [--voice NAME] [--style ID] [--verify-asr] -o OUT # Multi-style voice clone/preset TTS + ASR diff
mira asr <media_file> [--srt] [-o OUT]                   # Local audio/video transcription & SRT export
mira jobs [list | get | wait | cancel | fetch]           # Manage async jobs & recover remote artifacts
mira enhance "<prompt>" [--modality image|video]         # Expand image/video prompts via warm local LLM
mira nodes [list | probe <id>]                           # Manage and probe local/SSH/cloud compute nodes
mira models [list|add|import|download-preview|download|test|compare|delete-plan|delete|default] # Unified model catalog and evaluation
mira run --node wsl [--input FILE] script.py [-- args]   # Execute PEP 723 Python CUDA workflow on WSL
mira cache [--prune]                                     # Inspect or LRU-prune remote model cache
mira skill [show | install --target auto|pi|agents|all]  # Print or install Agent SKILL.md
mira update [--json]                                     # Check GitHub Releases for newer versions
```

</details>

---

## Five Core Capabilities

### 01 · Thin Rust Control Plane + Adaptive Apple Silicon Arbiter
- **Zero-Hot-Path-Tax Single Binary**: Built on `Rust 2024 + axum + tokio + rusqlite (bundled)` with the same engineering discipline as [Lumen](https://github.com/Surfire/Lumen). The 95% streaming LLM/VLM proxy hot path never runs per-request disk walks or synchronous subprocesses; telemetry and ledger writes stay strictly asynchronous.
- **Hardware-Adaptive Splash, Native GGUF & Energy Mode**: Automatically discovers quantized weights in `~/models` and HuggingFace caches (including `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`), prefers official `incoai/Qwen4-35B-A3B-DFlash2` drafts (falling back to `RadixArk`), and probes host hardware plus `splash serve --help` capabilities at cold start to auto-enable Qwen4-exclusive **`nvfp4` KV** (1.71× capacity), Apple **M5+ 8-bit prefill activations**, and **8 concurrent decode lanes on ≥96 GB Macs**—while keeping M1–M4, `<96 GB` Macs, and Splash 1.7.x on safe defaults (all explicitly overridable in `mira.toml`)—alongside **persistent SSD KV caching** and live `100% / 75% / 50%` Energy Mode throttling.
- **Splash 1.9.0 / 1.9.1** supports capability-aware native GGUF discovery, including Muse Glimmer 1.5 30B. The gateway uses the model's available reasoning levels, vision projector, and draft model, and checks engine support before passing optional KV settings.
- **Deterministic `Arbiter` State Machine**: Enforces `max_hot` LRU residency limits, persistent `pinned_models` protection, strict in-flight request safety (never evicting an active stream), instant `POST /v1/memory/release` weight unloading, and configurable idle reclamation.

### 02 · Ephemeral Zero-Resident Remote WSL / Linux CUDA Node
- **Zero Permanent VRAM Hold**: For Windows WSL2 or Linux hosts with NVIDIA GPUs, Mira launches isolated `uv` PEP 723 CUDA scripts or an **on-demand Idle-TTL ComfyUI-GGUF runtime** over SSH. Once jobs finish and `idle_ttl` expires, process-group teardown guarantees clean release—dropping an RTX 4070 Ti SUPER straight back to **298 MiB** idle VRAM without disturbing desktop or gaming workloads.
- **MiniMax-H3 Image, Video & Ref2V on 16 GB VRAM**: Supports `MiniMax-H3-Image` (`Q4_K_M` + SageAttention + Plato's Key fast encoder, 6-step `1024×1024` & `<Picture 1..9>` multi-reference face preservation), `MiniMax-H3-Video` (8-step Turbo with native 32 kHz stereo audio and `--from-last-frame` shot continuation), `MiniMax-H3-Ref2V` (4-step character-consistent multi-ref video), plus `Z-Image-Turbo` and `Wan2.2-TI2V-5B`.
- **Programmable Workflows & Optional Elastic Cloud Gate**: Submit any custom PEP 723 Python CUDA pipeline via `mira run --node wsl script.py` with LRU-capped model caching, ModelScope/HF-Mirror resolution, and live `MIRA_PROGRESS` updates. Need temporary high-VRAM capacity? Optionally connect a generic local Colab HTTP Gate (explicit opt-in only, automatic idle shutdown, never triggered implicitly).

### 03 · Local Apple Silicon Voice Cloning, ASR Verification & Lossless Music
- **Multi-Style Voice Cloning + Automatic ASR Diff**: Runs isolated single-thread MLX `Qwen3-TTS` (multi-style personal voice cloning, prosody controls, and built-in CustomVoice presets at **RTF ~0.41–0.52**) paired with `Qwen3-ASR`. Enabling `--verify-asr` transcribes generated speech automatically, highlights character-level diffs, applies EBU R128 loudness normalization, and logs diagnostics to rotating `voice-{tts,asr}.log` files.
- **Offline Audio/Video Transcription**: Drop in `wav / mp3 / m4a / mp4 / mov` files for fast local transcription and timestamped `.srt` subtitle export.
- **Native MLX Music Studio**: Runs `MiniMax-Music3` natively on Apple Silicon with an integrated local-LLM AI Songwriter (`[Intro]/[Verse]/[Chorus]/[Bridge]/[Outro]` lyrics + style prompts), instrumental or vocal tracks, and lazy-cached **lossless FLAC**, `MP3 320k`, `M4A 256k`, or original `WAV` export.

### 04 · Unified OpenAI-Compatible API + Multimodal CLI + Agent Skill
- **Drop-In OpenAI Protocol Compatibility**: Exposes `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/images/generations`, `POST /v1/videos/generations`, `POST /v1/audio/speech`, and `POST /v1/audio/transcriptions` alongside control-plane APIs (`/v1/workflows/run`, `/api/catalog`, `/api/nodes`).
- **Built for Coding Agents**: Every generation subcommand follows a clean machine contract (live progress on `stderr`, final artifact path or `--json` on `stdout`, optional `--no-wait`). Running `mira skill install` equips Pi, Claude Code, Codex, and Agents to orchestrate full multimodal pipelines end to end.

### 05 · Native macOS MenuBar App, WidgetKit Widgets & Editorial Web Studio
- **Native SwiftUI `Mira.app` + `WidgetKit`**: Check cross-node memory, VRAM, thermals, loaded models, and daily job counts right from the macOS menu bar or desktop widgets powered by an atomic 5-second snapshot (`~/.local/share/mira/widget-snapshot.json`).
- **Lumen Editorial Web Studio**: Embedded directly inside the Rust binary (zero external frontend hosting), crafted with Editorial Warm-Paper Light (`#F5F2ED` / `#C47B29`) and Warm-Dark (`#161618` / `#E09843`) tokens, instant `zh-CN` / `en-US` switching, side-by-side model comparison, image lightbox, and video theater.
- **SQLite Compute Telemetry Ledger (`mira.db`)**: Persists latency, TTFT, tok/s, peak VRAM, and power metrics with automatic 72-hour high-frequency sample pruning and periodic WAL checkpoints.

---

## Studio Gallery

### Compute Overview & Live Telemetry Charts (Light & Dark Adaptive)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/studio-overview-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/studio-overview-light.png">
    <img src="assets/readme/studio-overview-light.png" width="96%" alt="Mira Studio Compute Overview with three node cards, KPI ribbon, resource curves, modality breakdown, and LLM performance chart">
  </picture>
</p>

### Chat & Vision Workbench (Warm-Dark Theme)

<p align="center">
  <img src="assets/readme/studio-chat-dark.png" width="96%" alt="Mira Studio Chat & Vision showing local Splash 278+ tok/s throughput, TTFT, and KV cache reuse badges">
</p>

### Unified Model Center & Residency Arbiter (Warm-Paper Light Theme)

<p align="center">
  <img src="assets/readme/studio-models-light.png" width="96%" alt="Mira Studio Model Center managing Apple Silicon Splash, Mac MLX, and remote WSL CUDA models with pin/load/release controls">
</p>

---

## Multi-Node Architecture

```mermaid
flowchart LR
    subgraph Clients["Clients & Agent Entrypoints"]
        App["Mira.app (SwiftUI + WidgetKit)"]
        Web["Embedded Web Studio (Lumen Editorial)"]
        CLI["mira CLI & Agent Skill"]
        SDK["OpenAI-Compatible SDKs"]
    end

    subgraph Core["Mira Rust Control Plane (127.0.0.1:8003)"]
        GW["axum Gateway & Bearer Auth"]
        Arb["Arbiter Residency Manager (max_hot LRU / Pinned)"]
        DB["SQLite Ledger (mira.db · WAL)"]
    end

    subgraph Nodes["Isolated Execution Nodes"]
        Mac["Node A: Apple Silicon Mac (Splash 1.8.2 / Qwen3-TTS & ASR / MiniMax-Music3 MLX)"]
        WSL["Node B: WSL / Linux CUDA (SSH + uv PEP 723 + Idle-TTL ComfyUI-GGUF)"]
        Cloud["Node C: Optional Elastic Cloud GPU (Generic Colab HTTP Gate)"]
    end

    App & Web & CLI & SDK --> GW
    GW --> Arb
    GW -.async write.-> DB
    Arb --> Mac
    GW --> WSL
    GW -.explicit opt-in.-> Cloud
```

---

## Measured Benchmarks

> **Test Hardware**: All figures below were measured end-to-end on real hardware — **Apple M5 Max (40-core GPU · 128 GB unified memory)** paired with **WSL2 NVIDIA RTX 4070 Ti SUPER (16 GB VRAM)** — with zero mocks or skipped decoding steps.

| Workload | Model & Runtime | Measured Throughput / Latency | Memory & Cache Behavior |
| :--- | :--- | :--- | :--- |
| **Local LLM Streaming** | `Qwen4-35B-A3B-4bit` (`Splash 1.8.2` + `Inco DFlash2` + adaptive `nvfp4`/`M5 auto`/8 lanes) | **242–366 tok/s** single-stream · **707.9 tok/s** 8-way code concurrency · **5,830 tok/s** 4.8K cold prefill · **39–61 ms** TTFT | Native **1M context** · **3.17M token** `nvfp4` KV capacity · live `gpu-share` Energy Mode |
| **WSL Image Gen & Edit** | `MiniMax-H3-Image` (16 GB `Q4_K_M` + SageAttention + Plato's Key) | `1024×1024` 6-step **~27–30s** warm (**~70–85s** cold) | Auto-releases to **298 MiB** idle VRAM after Idle-TTL |
| **WSL Synced A/V Video** | `MiniMax-H3-Video` (16 GB `Q4_K_M` + 8-step Turbo LoRA) | `832×480` 24fps 3s w/ **32 kHz stereo audio** in **~81–100s** | Process-group teardown guarantees zero orphan GPU memory |
| **Local Voice Cloning TTS** | `Qwen3-TTS` 1.7B 8-bit (Apple M5 Max MLX) | **RTF ~0.52** (~2× faster than real time) | Auto-unloads when idle; supports live `Qwen3-ASR` verification |

---

## Four Hard Privacy and Security Red Lines

Mira enforces privacy and operational safety as real engineering boundaries and CI gates:

1. **Loopback-Only by Default (`127.0.0.1:8003`)**: Never binds to public interfaces out of the box; remote access requires explicit user configuration (e.g., over a private Tailscale tunnel).
2. **Mandatory Bearer Token Auth**: Every `/v1/*` inference and workflow route requires `Authorization: Bearer <api_key>`, while `/api/*` control routes enforce strict loopback same-origin or valid Bearer auth.
3. **Zero Telemetry & Zero Silent Cloud Escalation**: Zero analytics or phone-home traffic. Prompts, cloned voice samples, and transcripts stay strictly on your local Apple Silicon machine unless you explicitly target a remote node.
4. **Automated Sanitization CI Gate (`scripts/check-sanitized.py`)**: Every PR and release runs a static privacy scanner blocking personal absolute paths, RFC1918/Tailscale IPs, private hostnames, or personal configs/voice assets from ever entering the repository. See [SECURITY.md](SECURITY.md).

---

## Build from Source and Verification

### Build Locally (Rust Core + macOS SwiftUI App)

```sh
# 1. Build the Rust control-plane binary
cargo build --release --locked

# 2. Bundle the native macOS MenuBar app & WidgetKit widgets (outputs dist/Mira.app)
MIRA_EMBED_DAEMON=1 bash scripts/build-macos-app.sh
open dist/Mira.app
```

### Verification Gates

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 -B scripts/test-asr-worker.py -v  # Requires NumPy
python3 -B scripts/check-i18n.py
python3 -B scripts/check-sanitized.py
python3 -B scripts/check-release-readiness.py --version 0.3.0-rc.1
swift test --package-path macos/MiraApp --scratch-path target/swift-macos
```

### Documentation Index

- **User Wiki**: [Wiki Home](wiki/Home.md) · [Getting Started](wiki/en-Getting-Started.md) · [Mac Splash & Models](wiki/en-Mac-Splash-and-Models.md) · [WSL & Cloud Nodes](wiki/en-WSL-and-Cloud-Nodes.md) · [CLI & Agent Skill](wiki/en-CLI-and-Agent-Skill.md) · [FAQ & Troubleshooting](wiki/en-FAQ-and-Troubleshooting.md)
- **Engineering & Releases**: [Architecture Design](docs/design.md) · [Releasing & RC Guide](docs/RELEASING.md) · [Engineering Guidelines](AGENTS.md) · [Contributing Guide](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)

---

## License & Trademark Notice

- **Source Code**: Licensed under the [MIT License](LICENSE).
- **Name & Official Branding**: The MIT License applies to the source code and does not grant trademark or branding rights. The **Mira** name and official logo/icon assets (`docs/brand/`) are reserved for official releases published from `Surfire/Mira`. Third-party forks or redistributions must use a distinct name and icon.
