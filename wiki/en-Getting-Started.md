> [← Back to Home](Home) · [简体中文版](zh-Getting-Started)

# Installation & Quick Start

This guide covers installing **Mira v0.2.3** on Apple Silicon macOS, initializing your first configuration, launching the embedded Web Studio, and enabling the native `Mira.app` MenuBar client and desktop widgets.

---

## 1. System Requirements

| Component | Recommended Spec | Notes |
| :--- | :--- | :--- |
| **Local Control Plane (Required)** | Apple Silicon Mac (M1–M5) · **macOS 14 Sonoma+** | Runs the Rust daemon, `Mira.app`, `WidgetKit` widgets, and local Splash / MLX workers |
| **Local LLM Engine (Recommended)** | `Splash` 1.8.2+ (1.7.x compatible) | Install via Homebrew: `brew install incoai/tap/splash` |
| **Remote CUDA Node (Optional)** | Windows WSL2 / Linux + NVIDIA GPU (16 GB+ VRAM recommended) | On-demand SSH + `uv` execution; releases VRAM to idle automatically |
| **Media Helper (Recommended)** | `ffmpeg` | Used for FLAC/MP3/M4A audio export and `--from-last-frame` video chaining |

---

## 2. Installation Options

### Option A: macOS DMG App Bundle (Recommended)
1. Download **`Mira-macos-arm64.dmg`** from [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) (optionally verify with `SHA256SUMS.txt`):
   ```sh
   shasum -a 256 -c SHA256SUMS.txt
   ```
2. Open the DMG and drag **`Mira.app`** into `/Applications`. It bundles the MenuBar app, `MiraWidgets.appex` desktop widgets, and the embedded `Contents/Helpers/mira` daemon binary.
3. Community builds are ad-hoc signed rather than notarized with a paid Apple Developer ID. If Gatekeeper blocks first launch, clear the quarantine attribute once:
   ```sh
   xattr -dr com.apple.quarantine /Applications/Mira.app
   ```

### Option B: Standalone CLI & Daemon Tarball
Ideal for terminal-first workflows or headless API serving:
1. Download **`mira-cli-macos-arm64.tar.gz`** from [GitHub Releases](https://github.com/Surfire/Mira/releases/latest).
2. Extract into a directory on your `PATH` (such as `~/.local/bin`):
   ```sh
   tar -xzf mira-cli-macos-arm64.tar.gz -C ~/.local/bin
   mira --version
   ```

### Option C: Build from Source
```sh
git clone https://github.com/Surfire/Mira.git
cd Mira
cargo build --release --locked
# Optional: build native SwiftUI MenuBar app & WidgetKit bundle
bash scripts/build-macos-app.sh
```

### Option D: Homebrew Cask (Recommended · installs `Mira.app`, Widgets & `mira` CLI)

```sh
brew install --cask --no-quarantine surfire/tap/mira

# Upgrade later
brew upgrade --cask --no-quarantine mira
```

> `--no-quarantine` skips the first-launch macOS Gatekeeper prompt on unsigned community builds, and Homebrew automatically links the bundled `mira` CLI onto your `PATH`.

---

## 3. Three-Step First Run

### Step 1: Install Splash & ffmpeg
```sh
brew install incoai/tap/splash ffmpeg
```

### Step 2: Generate `~/.config/mira/mira.toml`
```sh
mkdir -p ~/.config/mira
mira init-config > ~/.config/mira/mira.toml
```
Edit `~/.config/mira/mira.toml` and replace `[server].api_key` with your own local secret token:
```toml
[server]
host = "127.0.0.1"        # Keep loopback-only unless tunneled over a private VPN
port = 8003
api_key = "your-local-secret-token"
default_locale = "en-US"  # "zh-CN" or "en-US"
```

### Step 3: Diagnose and Start
```sh
mira diagnose
mira serve
```
Once running:
- Open **`http://127.0.0.1:8003/`** in your browser for **Mira Web Studio** (instant Light/Dark theme and Chinese/English language toggles).
- Or launch `/Applications/Mira.app` to monitor all compute nodes from the macOS menu bar.
- To add desktop widgets: right-click the macOS desktop → **Edit Widgets** → search **Mira** (reads `~/.local/share/mira/widget-snapshot.json`, updated atomically every 5s).

---

## 4. Directory Layout

| Path | Purpose |
| :--- | :--- |
| `~/.config/mira/mira.toml` | Primary configuration (bind address, API token, model roots, remote nodes) |
| `~/.config/mira/models.json` | Custom model catalog entries registered via Web Studio or CLI |
| `~/.local/share/mira/mira.db` | SQLite job & compute telemetry ledger (WAL mode, 72h sample pruning) |
| `~/.local/share/mira/outputs/` | Generated images, videos, music tracks, speech WAVs, and workflow artifacts |
| `~/.local/share/mira/voices/` | Private multi-style reference voice audio files for cloning (never uploaded) |
| `~/.local/share/mira/characters/` | Local character consistency profiles and 1024×1024 head anchors |
| `~/.local/share/mira/logs/` | Rotating logs for daemon, Splash, and voice workers (`voice-{tts,asr}.log`) |
| `~/.local/share/mira/widget-snapshot.json` | Atomic telemetry feed for macOS `WidgetKit` widgets |

---

**Next Recommended Guide**: [2. Mac Splash Engine, Arbiter & Local Audio →](en-Mac-Splash-and-Models)
