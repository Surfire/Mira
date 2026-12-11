---
name: mira
description: >-
  Orchestrate local Apple Silicon LLM/VLM/TTS/ASR/MLX models, ephemeral remote SSH/WSL CUDA
  workflows, and elastic Colab GPU/VLM gateways through the Mira personal AI hub (http://127.0.0.1:8003).
---

# Mira Agent Skill

Use Mira as the unified local control plane for Apple Silicon LLM/VLM/Voice/Music inference, ephemeral remote SSH/WSL CUDA image/video/Python workflows, and elastic Colab GPU & VLM routing.

**Always prefer the `mira` CLI or native `mira mcp` stdio server first** (progress and structured errors print to `stderr`; final artifact path or global `--json` prints to `stdout`). Global flags `--json`, `--host`, `--port`, and `--config` work before or after any subcommand, with semantic exit codes (`1` general/API, `2` usage/validation, `3` daemon unreachable, `4` auth failed). Fall back to direct HTTP calls on `http://127.0.0.1:8003` only when you need custom raw endpoints.

## Native MCP Server (`mira mcp`), Background Daemon & Self-Healing

- **Native stdio MCP (2024-11-05)**: Expose `mira_status`, `mira_models`, `mira_nodes`, `mira_chat`, `mira_enhance`, `mira_image`, `mira_characters`, `mira_video`, `mira_music`, `mira_tts`, `mira_asr`, `mira_colab_control`, and `mira_run_workflow` directly to Claude Desktop, Cursor, Codex, or Antigravity:
  ```json
  {
    "mcpServers": {
      "mira": {
        "command": "mira",
        "args": ["mcp"]
      }
    }
  }
  ```
- **macOS LaunchAgent Daemon & Diagnostics**:
  ```sh
  mira diagnose --fix               # Auto-init 0600 mira.toml, storage dirs & embedded Python workers
  mira daemon install               # Install & start ~/Library/LaunchAgents/local.mira.gateway.plist
  mira daemon status --json         # Inspect LaunchAgent PID, plist state, and live /health
  mira daemon logs -f               # Follow ~/.local/share/mira/mira.log
  mira completions zsh              # Emit zsh/bash/fish shell completions
  ```

## Default Node & Routing Policy (Important!)

- **Image generation, reference portrait editing, and video generation default to local WSL CUDA (`wsl_cuda`)**:
  - Default image/edit model: **`wsl/minimax-h3-image`** (6 steps, 1024×1024, single/multi-reference `<Picture 1..9>` high-fidelity face preservation, ~27–30s warm on a 16 GB+ RTX GPU; auto-releases VRAM after idle TTL).
  - Default video model: **`wsl/minimax-h3-video`** (8-step Turbo, 832×480 @ 24fps, 73 frames ~3.0s, **native 32 kHz stereo audio**, T2V & I2V `--ref` / `--from-last-frame`, ~81s warm).
  - Character-consistent multi-ref video: **`wsl/minimax-h3-ref2v`** (4-step Turbo, `<Picture 1..9>` + optional `--ref-audio <wav>`, **native 32 kHz stereo audio**, ~60–75s).
  - Custom community HuggingFace / ModelScope checkpoints and acceleration LoRAs are also supported via `--model` and `--lora`.
- **NEVER wake or route to Colab (`--node colab`, `--model colab/...`, or `mira colab wake`) unless the user explicitly asks for Colab.** Colab GPU capacity is often contended; always use WSL by default.
- **LLM/VLM chat, Music, TTS, and ASR default to local Apple Silicon Mac** (`Splash` / `MLX`).

## One-Line Multimodal CLI (Preferred for Agents)

```sh
# 1. Inspect live nodes, models, and voices
mira status --json
mira nodes list
mira models list
mira tts --list-voices

# 2. Text / Vision Chat & Stdin Piping (Local Apple Silicon Splash by default; Colab only if explicitly requested)
mira chat "用三句话总结量子纠缠"
echo "用一句话总结这段日志" | mira chat -
mira chat --image ./screenshot.png "描述这张截图里的布局问题"

# 3. Image Generation & High-Fidelity Multi-Reference Editing (Defaults to WSL wsl/minimax-h3-image, 6 steps)
mira image "warm editorial ceramic vase in morning sunlight" --out ./vase.png
mira image "change outfit to black leather jacket on a rainy Tokyo neon street, keep face identical" --ref ./portrait.jpg --out ./edited.png
# Multi-reference scene/two-person composite (<Picture 1>, <Picture 2>, ...):
mira image "<Picture 1> man and <Picture 2> woman talking in a warm sunlit cafe, natural 35mm film" --ref ./man.jpg --ref ./woman.jpg --out ./scene.png
# Character consistency workflow (single 1024x1024 face anchor + hard constraints + pose-only transfer):
mira char anchor alice --from ./raw_photo.jpg --crop upper --out ./alice_anchor_preview.png
mira char save alice --face ./alice_anchor_preview.png --constraint "approx 168 cm tall, slim athletic build, shoulder-length straight dark hair, NOT bulky"
mira image "full-body editorial street portrait in morning sunlight, wearing a beige trench coat" --char alice --width 960 --height 1280 --out ./alice_street.png
mira image "walking across a stone bridge, natural 35mm film" --char alice --pose-ref ./pose_ref.png --width 960 --height 1280 --out ./alice_pose.png
# Fast non-editing alternative on WSL:
mira image "minimalist poster" --model Tongyi-MAI/Z-Image-Turbo --out ./poster.png

# 4. Video Generation with Native 32 kHz Stereo Audio (Defaults to WSL wsl/minimax-h3-video, 8-step Turbo)
mira video "rain on neon window with soft thunder and distant traffic" --out ./rain.mp4
mira video "gentle smile and hair swaying in evening breeze, soft harbour ambience" --ref ./portrait.jpg --out ./portrait_vid.mp4
# Seamless shot continuation (auto-extracts last frame of shot1.mp4 via ffmpeg as opening frame):
mira video "camera pulls back slowly as character walks down the neon alley, footsteps and rain" --from-last-frame ./shot1.mp4 --out ./shot2.mp4
# Multi-character reference-to-video (4-step Turbo, <Picture 1..9> + optional --ref-audio voice anchor):
mira video "<Picture 1> woman and <Picture 2> man walking along sunlit riverside, warm laughter and breeze" --model wsl/minimax-h3-ref2v --ref ./woman.png --ref ./man.png --out ./ref2v.mp4
# 720P Diffusers alternative on WSL:
mira video "misty mountain valley at sunrise, slow aerial dolly" --model Wan-AI/Wan2.2-TI2V-5B-Diffusers --out ./wan22.mp4

# 5. Local Apple Silicon Music Generation (ACE-Step MLX + lossless FLAC/MP3/M4A export)
mira music "warm lo-fi acoustic guitar, gentle rain, cozy evening" --instrumental --duration 30 --out ./lofi.flac
mira music "粤语民谣，温柔女声，夜晚开车回家" --lyrics-file ./lyrics.txt --duration 60 --out ./song.flac

# 6. Local Voice Cloning TTS (with optional Qwen3-ASR verification) & Audio/Video ASR
mira tts "欢迎使用 Mira 本地多模态算力中枢" --voice Vivian --verify-asr --out ./hello.wav
mira asr ./meeting.mp3 --language Chinese --out ./transcript.txt
mira asr ./clip.mp4 --srt --out ./clip.srt

# 7. Prompt Enhancement, PEP 723 CUDA Workflows, Skill Sync & Explicit-Only Colab Control
mira enhance "雨夜东京街头" --modality video --target-model wsl/minimax-h3-video
mira run --node wsl ./my_cuda_script.py                  # Custom PEP 723 CUDA pipeline
mira skill install --target auto                         # Install this SKILL.md into Pi/Agents/Claude/Codex
# Only when the user explicitly requests Colab:
# mira image "..." --node colab --model colab/minimax-h3-image --out ./h3.png
# mira video "..." --node colab --model colab/minimax-h3-video --out ./rain.mp4
# mira colab stop                                        # Always stop Colab when finished!
```

Every command supports global `--json` (machine-readable stdout + structured error stderr), real-time SSE job streaming via `/api/jobs/{id}/events`, stdin piping (`-` or piped stdin on `chat`, `enhance`, `tts`), and `--no-wait` on async media commands.

## Character Consistency Rules (MiniMax-H3-Image & Ref2V)

Follow these field-verified rules whenever generating multi-shot or full-body consistent characters:
1. **One strong face anchor beats multiple face refs**: Keep exactly **one** primary face anchor per character (`mira char save <id> --face ...`). Passing 2–3 face photos of the same person introduces identity drift.
2. **Isolate pose/composition references**: Secondary pose or framing photos can hijack the subject's face. Use `--pose-ref <pose.png>` (which pins identity to `<Picture 1>` and explicitly instructs borrowing ONLY pose/framing from `<Picture 2>`), or run complex composition transfers in a dedicated pass.
3. **Reference resolution sets the likeness ceiling**: Avoid face anchors with a short edge `< 768px` for medium or full-body shots.
4. **Never crank `--steps` to fix blurry faces**: `minimax-h3-image` (6 steps) and `Z-Image-Turbo` (8 steps) are distilled models — high step counts (e.g. `--steps 40`) degrade sharpness and slow generation. Keep default steps and enlarge the canvas instead (e.g. `--width 960 --height 1280` or `1280x1280`).
5. **Two-pass upgrade from weak source photos**: Run `mira char anchor <role> --from <raw_photo> [--crop upper] [--apply]` to synthesize a crisp `1024x1024` close-up head anchor first, then use `--char <role>` (or `--char ./project/char_dir`) for full-body scenes.
6. **Quantify hard physical constraints**: Store concrete, measurable traits and explicit exclusions in the character profile (`--constraint "approx 168 cm, slim build, ... NOT ..."`), as vague adjectives alone drift across angles and outfits.

## Short-Drama Production Pipeline (Zero Cloud Cost, Local Mac + WSL)

When asked to produce an AI short drama / multi-shot story video with consistent characters and audio:
1. **Script & Storyboard (`mira chat`)**: Use local Apple Silicon Splash (`Qwen4-35B-A3B-Splash`) to draft the shot list (3s per shot, camera angles, dialogue, ambient Foley/soundscape).
2. **Character Profiles & Keyframes (`mira char` + `mira image`)**: Lock one `1024x1024` face anchor + hard constraints per role via `mira char anchor` / `mira char save`, then render shots with `--char <role>` (and `--pose-ref` when borrowing framing) or multi-character `<Picture 1>`, `<Picture 2>` tags.
3. **Animated Shots with Native 32 kHz Stereo Audio (`mira video`)**: Animate each keyframe via `--ref shot_keyframe.png`, and chain continuous shots via `--from-last-frame shot_prev.mp4`. Pass `--encoder 32b` only if a complex prompt needs the full 32B text encoder instead of the fast default Plato's Key vision encoder.
4. **Locked Character Voice & BGM (`mira tts` + `mira music`)**: Synthesize dialogue with a fixed cloned voice (`--voice <name> --verify-asr`) for multi-line consistency, generate mood-matched instrumental BGM (`--instrumental --duration 30`), and assemble final cuts + subtitles (`mira asr --srt`) with `ffmpeg`.
5. **Batch Queue Safety**: Submitting multiple `--no-wait` jobs is safe — WSL serializes GPU jobs cleanly in a cancellable queue and only starts the execution timeout after a job acquires the GPU.

## HTTP Endpoints Reference (Default: `http://127.0.0.1:8003`)

All `/v1/*` routes require `Authorization: Bearer <api_key>` (configured in `~/.config/mira/mira.toml`).
Control-plane `/api/*` routes accept either Bearer token or loopback same-origin requests.

- **LLM / VLM & Transparent Colab VLM Routing (OpenAI-compatible, zero hot-path overhead)**:
  - `GET /v1/models` — list discovered local Splash models plus `colab/<model>` (`owned_by: "colab-vlm"`, `on_demand: true` when sleeping) whenever the Colab node is enabled (zero synchronous network I/O on `/v1/models`).
  - `POST /v1/chat/completions` — streaming chat & vision:
    - Local Splash models default `reasoning_effort` to `"none"`.
    - Models prefixed with `colab/` (or matching a known Colab VLM model when not local) automatically serialize cold wake + VLM load (`wake_lock` -> `POST /_gate/wake` with configured `accelerator_order` / `fallback_timeout_secs` / `idle_timeout_min` -> wait `ready` -> `POST /_gate/vlm/load` -> wait VLM `ready`), then transparently stream-proxy to the Colab gate `/v1/chat/completions` (stripping `colab/` prefix) and record usage asynchronously in SQLite `mira.db`.
- **First-Class Compute Nodes (`local_mac` | `remote_ssh` | `colab_gate`)**:
  - `GET /api/nodes` — list all compute nodes (`mac_local` builtin + configured SSH CUDA & Colab Gate nodes) with live status, capabilities, defaults, and Colab GPU priority fields (`accelerator_order`, `fallback_timeout_secs`, `idle_timeout_min`).
  - `POST /api/nodes` — upsert a new node and atomically persist `[nodes.<id>]` into `~/.config/mira/mira.toml` while updating live runtime state.
  - `PUT /api/nodes/{id}` — update an existing node configuration live (including Colab `accelerator_order`, `fallback_timeout_secs` default `60`, and `idle_timeout_min` default `10`).
  - `DELETE /api/nodes/{id}` — remove a non-builtin node (refuses deleting `mac_local`).
  - `POST /api/nodes/probe` — test connectivity of a draft node JSON payload before saving (`nvidia-smi` + `uv --version` for `remote_ssh`; `/_gate/status` + workflows count for `colab_gate`; Splash + unified memory for `local_mac`).
  - `POST /api/nodes/{id}/probe` — probe a saved node and refresh live telemetry.
- **Elastic Colab Gate, ComfyUI Media Dispatch & VLM Lifecycle**:
  - `GET /api/colab/status` — live Colab gate state, GPU fallback chain, and CU balance.
  - `GET /api/colab/workflows` — discover active profile workflows (MiniMax-H3, custom ComfyUI workflows, etc.), accelerator candidates, and VLM state from an optional external Colab HTTP gate bridge.
  - `POST /api/colab/wake` / `POST /api/colab/stop` — wake (accepts optional `profile`, `accelerator_order`, `fallback_timeout_secs`, `idle_timeout_min`, defaulting to `[nodes.colab]` settings) or stop the Colab GPU VM (always stop when done; idle VMs also auto-release after `idle_timeout_min`).
  - `POST /api/colab/vlm/{action}` — manage the remote Colab VLM (`load`, `unload`, `sleep`, `wake`, or `status`).
  - `POST /api/colab/prepare` — spawn a tracked 0-CU background job (`prep-xxxxxxxx`) running the configured Colab cache prepare script (`MIRA_COLAB_PREPARE_SCRIPT`) with live SSE logs via `/api/jobs/{id}/events`.
  - **Colab Image & Video Dispatch (`node: "colab"` or `colab/` model prefix)**:
    - `POST /api/images/generate` & `POST /v1/images/generations` — `model: "colab/minimax-h3-image"` (6-step T2I or I2I image-edit when `input_image_base64` is provided via `/upload/image`).
    - `POST /api/videos/generate` & `POST /v1/videos/generations` — `model: "colab/minimax-h3-video"` (8-step Turbo LoRA synchronized stereo audio+video) and compatible custom ComfyUI checkpoints; supports `input_image_base64` for I2V.
    - Automatically wakes a sleeping Colab VM, best-effort sleeps the remote Colab VLM if occupying VRAM, fetches on-demand workflow weights (`/_gate/fetch`), auto-detects the VM's H3 CLIP encoder via `/object_info/CLIPLoader` (supporting both G4 `nvfp4` and A100/H100 `int8_convrot`), polls `/history/{prompt_id}`, downloads `output.{png,mp4}` + `metadata.json` into `~/.local/share/mira/outputs/<job_id>/`, records in SQLite `mira.db` (`node: "colab"`), and forwards `POST /api/jobs/{id}/cancel` to ComfyUI `POST /interrupt`.
- **Unified Native Model Catalog & Custom Model Management**:
  - `GET /api/catalog` (optional `?refresh_wsl=true`) — single-source-of-truth inventory merging Mac Splash (`arbiter`), Mac MLX cache (`~/.cache/mira/mac-mlx`), WSL CUDA cached models (zero-SSH cached default; refreshes on `?refresh_wsl=true`), Colab Drive SHA256-verified checkpoints (`cache-ready.json` + `/_gate/profiles`), and user-registered custom models (`~/.config/mira/models.json`).
  - `POST /api/catalog/add` — body `{ "node": "mac_local"|"wsl_cuda"|"colab", "modality": "chat"|"image"|"video"|"music"|"voice", "repo_or_url", "name", "default_steps", "default_guidance", "download_now" }`. Strictly validates repo/URL (no path traversal or shell metacharacters), persists atomically to `~/.config/mira/models.json`, and when `download_now: true` spawns a tracked ModelScope-first background download job (`dl-xxxxxxxx`) or 0-CU Colab cache sync.
  - `DELETE /api/catalog/item` (query `?node=...&id=...&delete_files=bool` or JSON body) — removes a custom entry from `~/.config/mira/models.json` and, when `delete_files=true` on `mac_local` or `wsl_cuda`, safely removes ONLY the validated model directory strictly anchored inside the node's cache root.
- **macOS WidgetKit Snapshot Feed**:
  - Background telemetry loop atomically writes `~/.local/share/mira/widget-snapshot.json` every 5 seconds (zero hot-path tax) with `{ updated_at, mac, wsl, colab, loaded_models, today_jobs, today_tokens, media_counts, recent_jobs }` for zero-latency desktop widgets.
- **AI Prompt Enhancer & Music AI Songwriter**:
  - `POST /api/prompts/enhance` — body `{ "prompt", "modality": "image"|"video", "target_model", "chat_model", "has_reference_image", "language" }`.
  - Uses a loaded local Splash model (`reasoning_effort: "none"`) with tailored system prompts for `Z-Image-Turbo`, `Wan2.2` (720P 24fps motion + negative prompt), and `MiniMax-H3` (synchronized audio+visual cinematic prompt).
  - Returns `{ "enhanced_prompt", "negative_prompt", "chat_model", "duration_ms" }`.
  - `POST /api/prompts/music` — body `{ "idea", "genre", "mood", "vocal", "tempo", "language", "chat_model" }`.
  - Uses local warm Splash (`reasoning_effort: "none"`, `max_tokens: 768`, `temperature: 0.75`) to craft a cohesive style prompt + structured `[Intro]/[Verse]/[Chorus]/[Bridge]/[Outro]` lyrics + `duration_sec` (`30` or `60`) + `instrumental` boolean.
  - Returns `{ "prompt", "lyrics", "duration_sec", "instrumental", "chat_model", "duration_ms" }`.
- **Overview Charts, Version & Auto-Update Check**:
  - `GET /api/overview/charts` — returns `{ "memory_series", "llm_series", "modality_counts" }` from SQLite `mira.db` (last 60 telemetry samples per node + last 20 streaming LLM jobs + modality breakdown; SQLite background writer prunes telemetry older than 72h and checkpoints WAL every 200 samples).
  - `GET /api/version` — returns `{ "name", "version", "slogan_zh", "slogan_en", "repo", "license" }`.
  - `GET /api/update/check` (optional `?force=true`, 15-min cache, 5s timeout) — checks GitHub Releases API (`Surfire/Mira`), compares SemVer cleanly, and returns `{ "current", "latest", "update_available", "up_to_date", "release_url", "release_notes", "status" }`.
- **Voice Cloning, ASR & Local MLX Music + Format Export**:
  - `GET /api/voices` — list cloned voice profiles (`~/.local/share/mira/voices/`) and CustomVoice presets.
  - `POST /v1/audio/speech` — OpenAI-compatible WAV synthesis (`voice`, `input`, `verify_asr`, `loudnorm`).
  - `POST /api/voice/synthesize` — returns JSON with `artifact_url`, `rtf`, and character-level ASR diff spans.
  - `POST /v1/audio/transcriptions` — multipart audio/video upload -> text + SRT.
  - `POST /v1/audio/music` / `POST /api/music/generate` — generate music locally on Apple Silicon MLX.
  - `GET /api/artifacts/{job_id}/{filename}?format=flac|mp3|m4a|wav` — lazy once-cached `ffmpeg` audio export (`flac` lossless default, `mp3` 320k, `m4a` 256k, `wav` original) with `Content-Disposition: attachment`.
- **Ephemeral Remote SSH/WSL CUDA Image & Video Generation (Zero Resident VRAM)**:
  - `POST /v1/images/generations` — async job (`prompt`, `model`, `width`, `height`, `steps`, `guidance`, `seed`, `lora`, `lora_scale`, `negative_prompt`).
  - `POST /v1/videos/generations` — async job (`prompt`, `model`, `width`, `height`, `num_frames`, `fps`, `steps`, `guidance`, `lora`, `lora_scale`).
  - Supports official checkpoints (`wsl/minimax-h3-image`, `wsl/minimax-h3-video`, `wsl/minimax-h3-ref2v` via ephemeral Idle-TTL ComfyUI-GGUF + SageAttention + Plato's Key on 16 GB+ GPUs with native 32 kHz stereo audio & multi-reference portrait editing; `Tongyi-MAI/Z-Image-Turbo`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers` via warm diffusers worker) as well as custom HuggingFace/ModelScope checkpoints and acceleration LoRAs.
- **Agent-Authored PEP 723 Python Workflow Sandbox**:
  - CLI: `mira run --node wsl [--input FILE ...] script.py [-- args...]`
  - HTTP: `POST /v1/workflows/run` with `{ "name", "script", "args" }`
  - Injected environment: `MIRA_OUT_DIR`, `MIRA_MODEL_CACHE`, `HF_HOME`, `MODELSCOPE_CACHE`, `HF_ENDPOINT`, `UV_CACHE_DIR`.
  - Print `MIRA_PROGRESS {"step": i, "total": n, "pct": p, "phase": "..."}` for live UI progress bars.
  - Process-group teardown runs automatically on completion, timeout, or `POST /api/jobs/<id>/cancel`, releasing 100% of GPU VRAM.

## CLI Quick Reference

```sh
mira --json status                                       # Live multi-node telemetry + model residency (global --json/--host/--port)
mira diagnose [--fix] [--network] [--json]               # Toolchain, API key, daemon, node readiness & self-healing
mira daemon [install|uninstall|status|logs [-f]]         # Manage macOS LaunchAgent (local.mira.gateway)
mira mcp                                                 # Native stdio MCP JSON-RPC 2.0 server (13 multimodal tools)
mira completions <zsh|bash|fish>                         # Lightweight shell completions
mira chat ["<prompt>"|-] [--model ...] [--image FILE]    # Local Splash or Colab LLM/VLM chat (supports piped stdin)
mira char [list|show|save|anchor|delete]                 # Manage local character profiles & 1024x1024 head anchors
mira image "<prompt>" [--char ID] [--pose-ref FILE] [-o] # Generate or edit an image (SSE progress stream)
mira video "<prompt>" [--char ID] [--ref FILE] [-o OUT]  # Generate T2V or I2V video (SSE progress stream)
mira music "<style>" [--lyrics ...] [-o OUT.flac]        # Local MLX music + FLAC/MP3/M4A/WAV export
mira tts ["<text>"|-] [--voice ...] [--verify-asr] [-o]  # Local voice-clone TTS (supports piped stdin)
mira asr <file> [--srt] [-o OUT]                         # Local Qwen3-ASR audio/video transcription
mira nodes [list|probe <id>]                             # List or probe compute nodes
mira models [list|add|delete]                            # Unified model catalog CRUD & background pulls
mira colab [status|wake|stop|vlm <action>|prepare]       # Elastic Colab GPU, VLM & 0-CU cache sync
mira enhance ["<prompt>"|-] [--modality image|video]     # Enrich image/video prompts via warm local LLM
mira run --node wsl my_pipeline.py [--json]              # Run PEP 723 CUDA workflow with live SSE logs
mira cache [--prune] [--json]                            # Inspect or prune remote SSH/WSL LRU cache
mira skill [show|install --target auto|pi|agents|all]    # Print or install Mira SKILL.md for agents
mira update [--json]                                     # Check GitHub Releases for a newer Mira version
```
