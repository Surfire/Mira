> [← Back to Home](Home) · [简体中文版](zh-Getting-Started)

# Installation & Quick Start

This guide covers **Mira v0.4.0** on Apple Silicon macOS.

---

## 1. System Requirements

| Component | Recommended Spec | Notes |
| :--- | :--- | :--- |
| **Local Control Plane (Required)** | Apple Silicon Mac (M1–M5) · **macOS 14 Sonoma+** | Runs the Rust daemon, `Mira.app`, `WidgetKit` widgets, and local Splash / MLX workers |
| **Local LLM Engine (Recommended)** | `Splash` 1.9.1 (1.7.x compatible) | Install via Homebrew: `brew install incoai/tap/splash` |
| **Remote CUDA Node (Optional)** | Windows WSL2 / Linux + NVIDIA GPU (16 GB+ VRAM recommended) | On-demand SSH + `uv` execution; releases VRAM to idle automatically |
| **Media Helper (Recommended)** | `ffmpeg` | Used for FLAC/MP3/M4A audio export and `--from-last-frame` video chaining |

---

## 2. Installation Options

### Option A: macOS DMG App Bundle (Recommended)
1. Download **`Mira-macos-arm64.dmg`** from [Stable releases](https://github.com/Surfire/Mira/releases/latest). To verify the complete set, put all release files and the checksum list in the same directory:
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
1. Download **`mira-cli-macos-arm64.tar.gz`** from [Stable releases](https://github.com/Surfire/Mira/releases/latest).
2. Extract into a directory on your `PATH` (such as `~/.local/bin`):
   ```sh
   mkdir -p ~/.local/bin
   tar -xzf mira-cli-macos-arm64.tar.gz -C ~/.local/bin
   ~/.local/bin/mira --version
   ```

### Option C: Build from Source
```sh
git clone https://github.com/Surfire/Mira.git
cd Mira
git switch --detach v0.4.0
cargo build --release --locked
# Optional: build native SwiftUI MenuBar app & WidgetKit bundle
MIRA_EMBED_DAEMON=1 bash scripts/build-macos-app.sh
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

### Step 2: Initialize the Configuration

```sh
mira diagnose --fix
```

If the configuration is missing, this creates `~/.config/mira/mira.toml` with a random API key and mode `0600`. It preserves existing configuration contents and keys, and tightens overly broad configuration permissions to `0600`. The gateway defaults to `127.0.0.1:8003` and the default language is `zh-CN`. Set `[server].default_locale` to `en-US` for English. Enable voice engines and remote nodes separately.

### Step 3: Start the Workbench

Open `Mira.app` and start the gateway from the menu-bar workbench. With a DMG installation, invoke the CLI at `/Applications/Mira.app/Contents/Helpers/mira`. You can also choose one of these terminal startup options.

- Run `mira serve` in the foreground and open `http://127.0.0.1:8003/` in a browser. Press `Ctrl+C` to stop it.
- Run `mira daemon install` to start a background LaunchAgent, then inspect it with `mira daemon status`. Run only one gateway on the configured port.

To add a widget, right-click the desktop, choose **Edit Widgets**, and search for **Mira**. Widgets read a local telemetry snapshot.

### Continue a Conversation in Studio

Open **Chat**, then use the sidebar to open, search, or pin conversations. Choose a model next to the composer. The same gateway reads existing SQLite conversations and saves new ones in the database configured by `[storage].ledger_db`. Anyone authorized to access the gateway can read its chat history. Keep this in mind before sharing its API key.

If you saved conversations in this browser while running an older version after a rollback, choose **Import local history** in the sidebar, review the prompt, and confirm. Reimporting identical content creates no duplicates, and conflicting conversations are saved separately. The original browser records stay in place. Importing can bring back previously deleted conversations. Conversations already in the SQLite ledger are available directly.

### Reconnect Local Studio After a Gateway Restart

Leave the local Studio page open. When the gateway becomes available again, Studio reconnects automatically and keeps the current view and draft in place. Reconnecting does not replay the original request. If a restart interrupted an operation, check the conversation or job history before resubmitting. Automatic session renewal requires a loopback address on the gateway host.

If the Mac window first opens offline, it loads when the gateway comes back. For evaluations started on this version, history and reports indicate cancellation due to a restart. Review the result before starting another run.

### Upgrade an Existing Installation

Save drafts from the old Studio page before upgrading. Reopen Studio after switching versions to load the new page.

1. Let active requests and jobs finish and quit Mira.app. Stop a foreground gateway in its terminal. For a background service, identify the service label, executable, and listening process before stopping it. Confirm the port is free.
2. Back up the old gateway's `mira.toml` and the SQLite ledger configured by `[storage].ledger_db`. Replace the app or CLI through its original installation channel. Keep your `mira.toml`, model paths, and data directory. If you use `local.mira.gateway`, reinstall it with the new CLI using `mira daemon install --bin /Applications/Mira.app/Contents/Helpers/mira`. Keep the original label of a custom LaunchAgent and point it at the new executable.
3. Run `mira --version`, `mira diagnose --json`, and `mira status --json` to check the CLI and the running gateway. For a LaunchAgent, also use `mira daemon status` to match the service to the listening process. If you installed the Agent Skill, run `mira skill install --target all` to refresh the local copies.

### Rotate an Existing API Key

1. Let active requests and jobs finish, then stop the gateway. Generate a new random key in your password manager and replace only `[server].api_key` in the configuration the gateway actually uses. Keep the file private with mode `0600`. Keep both keys in the password manager until verification is complete.
2. Restart the gateway using the same configuration. The CLI reads that file on its next invocation. In Mira.app, choose **Settings → Reload Config** or relaunch the app. Local Studio renews its session cookie automatically. If you previously entered an API Bearer Token in Studio settings, clear it for local automatic authentication or replace it if you need explicit authentication. Update other API clients and scripts through their usual secret storage.
3. From an interactive terminal, run this check against the local gateway. Change the port if yours differs. The prompts hide both keys and the check prints HTTP statuses only. It sends no cookies, so an active browser session cannot mask an invalid key.

   ```sh
   python3 - <<'PY'
   from getpass import getpass
   from http.client import HTTPConnection

   def probe(key=None):
       conn = HTTPConnection("127.0.0.1", 8003, timeout=5)
       try:
           headers = {"Authorization": f"Bearer {key}"} if key else {}
           conn.request("GET", "/api/version", headers=headers)
           return conn.getresponse().status
       finally:
           conn.close()

   statuses = (probe(), probe(getpass('Old key: ')), probe(getpass('New key: ')))
   print(*statuses)
   if statuses != (401, 401, 200):
       raise SystemExit(1)
   PY
   ```

   Expected output: `401 401 200` (no key, old key, new key). Remove the retired key from your password manager after verification.

## 4. Directory Layout

| Path | Purpose |
| :--- | :--- |
| `~/.config/mira/mira.toml` | Primary configuration (bind address, API token, model roots, remote nodes) |
| `~/.config/mira/models.json` | Custom model catalog entries registered via Web Studio or CLI |
| `~/.local/share/mira/mira.db` | SQLite job & compute telemetry ledger (WAL mode, 72h sample pruning) |
| `~/.local/share/mira/outputs/` | Generated images, videos, music tracks, speech WAVs, and workflow artifacts |
| `~/.local/share/mira/voices/` | Private multi-style reference voice audio files for cloning |
| `~/.local/share/mira/characters/` | Local character consistency profiles and 1024×1024 head anchors |
| `~/.local/share/mira/mira.log` | CLI LaunchAgent log (`mira daemon logs -f`) |
| `~/.local/share/mira/logs/` | Splash and voice worker logs (`voice-{tts,asr}.log`) |
| `~/.local/share/mira/widget-snapshot.json` | Atomic telemetry feed for macOS `WidgetKit` widgets |

---

**Next Recommended Guide**: [2. Mac Splash Engine, Arbiter & Local Audio →](en-Mac-Splash-and-Models)
