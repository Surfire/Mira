---
name: mira
description: >-
  Orchestrate local Apple Silicon LLM/VLM/TTS/ASR/Music models (Splash 1.9.0 / 1.9.1 & MLX), ephemeral
  remote SSH/WSL CUDA workflows, and elastic Colab GPU/VLM gateways through the Mira personal AI
  hub (http://127.0.0.1:8003).
---

# Mira Agent Skill

Source contract for `v0.3.0-rc.1`.

Use Mira as the unified local control plane for Apple Silicon LLM/VLM/Voice/Music inference (`Splash 1.9.0 / 1.9.1` + `MLX`), ephemeral remote SSH/WSL CUDA image/video/Python workflows, and explicit-only Colab GPU & VLM routing.

**Always prefer the `mira` CLI or native `mira mcp` stdio server first** (progress and structured errors print to `stderr`; final artifact path or global `--json` prints to `stdout`). Global flags `--json`, `--host`, `--port`, and `--config` work before or after any subcommand, with semantic exit codes (`1` general/API, `2` usage/validation, `3` daemon unreachable, `4` auth failed). Fall back to direct HTTP calls on `http://127.0.0.1:8003` only for custom raw endpoints.

## Native MCP Server (`mira mcp`), Daemon & Diagnostics

- **Native stdio MCP (2024-11-05, 20 multimodal tools)**: Exposes `mira_status`, `mira_models`, `mira_model_import`, `mira_model_delete_plan`, `mira_model_delete`, `mira_model_download_preview`, `mira_model_test`, `mira_eval_results`, `mira_nodes`, `mira_chat`, `mira_enhance`, `mira_image`, `mira_characters`, `mira_video`, `mira_music`, `mira_tts`, `mira_asr`, `mira_colab_control`, `mira_run_workflow`, and `mira_jobs` directly to Claude Desktop, Cursor, Codex, or Antigravity:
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
- **Daemon, Diagnostics & Logs**:
  ```sh
  mira diagnose --fix               # Auto-init 0600 mira.toml, storage dirs & embedded Python workers
  mira daemon install               # Install & start ~/Library/LaunchAgents/local.mira.gateway.plist
  mira daemon status --json         # Inspect LaunchAgent PID, plist state, and live /health
  mira daemon logs -f               # Follow daemon logs (~/.local/share/mira/logs/)
  mira completions zsh              # Emit zsh/bash/fish shell completions
  ```
  Troubleshooting logs live under `~/.local/share/mira/logs/`: `mira.err.log`, `splash-<service>.log`, `voice-tts.log`, and `voice-asr.log` (5 MiB rotating).

## Default Node & Routing Policy (Important!)

- **Image generation, reference portrait editing, and video generation default to local WSL CUDA (`wsl_cuda`)**:
  - Default image/edit model: **`wsl/minimax-h3-image`** (6 steps, 1024×1024, single/multi-reference `<Picture 1..9>` high-fidelity face preservation, ~27–30s warm on a 16 GB+ RTX GPU; auto-releases VRAM after idle TTL).
  - Default video model: **`wsl/minimax-h3-video`** (8-step Turbo, 832×480 @ 24fps, 73 frames ~3.0s, **native 32 kHz stereo audio**, T2V & I2V `--ref` / `--from-last-frame`, ~81s warm). Also supports `wsl/sulphur-3` Q4 and `Wan-AI/Wan2.2-TI2V-5B-Diffusers`.
  - Character-consistent multi-ref video: **`wsl/minimax-h3-ref2v`** (4-step Turbo, `<Picture 1..9>` + optional `--ref-audio <wav>`, **native 32 kHz stereo audio**, ~60–75s).
  - Custom community HuggingFace / ModelScope checkpoints and acceleration LoRAs are supported via `--model` and `--lora`.
- **NEVER wake or route to Colab (`--node colab`, `--model colab/...`, or `mira colab wake`) unless the user explicitly asks for Colab.** Colab GPU capacity is often contended; always use WSL by default.
- **LLM/VLM chat, Music (`MiniMax-Music3`), Voice Cloning TTS (`Qwen3-TTS`), and ASR (`Qwen3-ASR` + optional `Sherpa-ONNX SenseVoice` CPU streaming) default to local Apple Silicon Mac** (`Splash 1.9.0 / 1.9.1` + `MLX`):
  - Supports both **MLX** and **native GGUF v3** models (including **`Muse-Glimmer-1.5-30B`** official QAT `INT4-Q4_K` + `mmproj` + BF16 DFlash2 draft, community abliterated/quantized GGUF, and all Qwen/Flint/Inkling families). Splash 1.9.1 adapts `--kv-format nvfp4` (Qwen4-only), opt-in `--kv-format q4_gs32_zpf16` (Muse Glimmer + Splash 1.9.1+ only; default stays `int8`), M5+ `--activations auto`, adaptive `--max-memory`, up to **64 concurrent requests**, inline `image_url`/`video_url`, and live Energy Mode (`mira gpu-share 100|75|50`). Omitted `reasoning_effort` defaults to `"none"` on Qwen and `"low"` on Muse Glimmer 1.5 (`low`/`medium`/`high`/`xhigh`).
  - `[voice.asr]` supports optional zero-GPU-contention Phase B streaming (`streaming_backend = "auto" | "sherpa-onnx" | "qwen3-asr"`, `streaming_model_dir`, `streaming_threads = 1..=16`): when `sherpa-onnx` + SenseVoice-Small int8 are configured, `WS /v1/audio/transcriptions/stream` runs partials & finals on a dedicated CPU executor with cooperative session/epoch cancellation while batch `POST /v1/audio/transcriptions` stays on MLX `Qwen3-ASR`.

## One-Line Multimodal CLI (Preferred for Agents)

```sh
# 1. Inspect live nodes, models, voices & Energy Mode
mira status --json
mira nodes list
mira models list
mira gpu-share                                           # Show observed Splash GPU share when available
mira gpu-share 75                                        # Set the 75% target (100=Full, 50=Quiet)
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

# 5. Local Apple Silicon Music Generation (MiniMax-Music3 MLX + lossless FLAC/MP3/M4A export)
mira music "warm lo-fi acoustic guitar, gentle rain, cozy evening" --instrumental --duration 30 --out ./lofi.flac
mira music "粤语民谣，温柔女声，夜晚开车回家" --lyrics-file ./lyrics.txt --duration 60 --out ./song.flac

# 6. Multi-Style Voice Cloning TTS (Qwen3-TTS + Qwen3-ASR verification) & Audio/Video ASR
mira tts "欢迎使用 Mira 本地多模态算力中枢" --voice Vivian --instruct "温柔沉稳" --verify-asr --out ./hello.wav
mira tts "今天的状态非常棒！" --voice my_clone --style enthusiastic --temperature 0.85 --verify-asr --out ./line.wav
mira asr ./meeting.mp3 --language Chinese --out ./transcript.txt
mira asr ./clip.mp4 --srt --out ./clip.srt

# 7. Async Jobs Management, Prompt Enhancement, PEP 723 Workflows & Skill Sync
mira jobs list --modality video                          # Inspect active & recent async jobs
mira jobs wait <job_id> --out ./result.mp4               # Attach SSE stream and save primary artifact
mira jobs fetch <job_id> --out ./result.mp4              # Recover remote artifact for a fetch_failed job
mira jobs cancel <job_id>                                # Cancel running/queued job & release GPU VRAM
mira enhance "雨夜东京街头" --modality video --target-model wsl/minimax-h3-video
mira run --node wsl [--input ./src.png] ./my_cuda_script.py  # Custom PEP 723 CUDA pipeline
mira skill install --target auto                         # Install this SKILL.md into Pi/Agents/Claude/Codex
# Only when the user explicitly requests Colab:
# mira image "..." --node colab --model colab/minimax-h3-image --out ./h3.png
# mira video "..." --node colab --model colab/minimax-h3-video --out ./rain.mp4
# mira colab stop                                        # Always stop Colab when finished!
```

Every command supports global `--json` (machine-readable stdout + structured error stderr), real-time SSE job streaming via `/api/jobs/{id}/events`, stdin piping (`-` or piped stdin on `chat`, `enhance`, `tts`), and `--no-wait` on async media commands (follow up with `mira jobs` or MCP `mira_jobs`).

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
4. **Locked Character Voice & BGM (`mira tts` + `mira music`)**: Synthesize dialogue with a fixed cloned voice & mood style (`--voice <name> --style <mood> --verify-asr`) for multi-line consistency, generate mood-matched instrumental BGM (`--instrumental --duration 30`), and assemble final cuts + subtitles (`mira asr --srt`) with `ffmpeg`.
5. **Batch Queue Safety**: Submitting multiple `--no-wait` jobs is safe — WSL serializes GPU jobs cleanly in a cancellable queue and only starts the execution timeout after a job acquires the GPU. Track and collect them with `mira jobs` or MCP `mira_jobs`.

## Essential HTTP Endpoints (`http://127.0.0.1:8003`)

All `/v1/*` routes require `Authorization: Bearer <api_key>` (in `~/.config/mira/mira.toml`). `/api/*` accepts Bearer token or strict same-origin loopback session cookie.

- **OpenAI-Compatible Inference**: `GET /v1/models`, `GET /v1/models/{*id}`, `POST /v1/chat/completions` (default reasoning effort is model-specific, and emits `X-Mira-*` / SSE `mira_telemetry` KV/TTFT metrics), `POST /v1/vision/cache` (`cache://<sha256>` loopback image deduplication, 128 MiB LRU + `409 VISION_CACHE_MISS`), `POST /v1/chat/prefill` (foreground-preemptible background Prefix KV-Cache warmup with `X-Mira-Session-Id` superseding), `WS /v1/audio/transcriptions/stream` (streaming local PCM16 ASR with VAD, monotonic `stable_prefix`, and `auto_eos`/`eos`/`reset`), `POST /v1/images/generations`, `POST /v1/videos/generations`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `POST /v1/audio/music`, `POST /v1/workflows/run`.
- **Splash Control & Energy Mode**: `GET /api/models`, `POST /api/models/{id}/{pin|release|load}`, `GET /api/llm/gpu-share` reports the target `gpu_share`, the observed `effective_gpu_share` (null for mixed or unavailable observations), and `gpu_share_mixed`. Send `gpu_share` as an integer from `50` to `100` to `POST /api/llm/gpu-share` to apply and persist a target. Check `failed` and `persisted` before reporting success.
- **Jobs & Artifacts**: `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events` (SSE), `POST /api/jobs/{id}/cancel`, `POST /api/jobs/{id}/fetch` (retry remote artifact pull), `GET /api/artifacts/{job_id}/{filename}?format=flac|mp3|m4a|wav` (lazy cached `ffmpeg` export).
- **Catalog**: `GET/POST /api/catalog` lists or registers models. `POST /api/catalog/import` imports local weights in place. `DELETE /api/catalog/item` only unregisters. For file deletion, review `POST /api/catalog/delete-plan` and send the matching `plan_token` and `confirm=true` to `POST /api/catalog/delete-execute`. MCP uses `mira_model_delete_plan` and `mira_model_delete` for the same flow.
- **Downloads**: `mira models download` previews unless `--yes` is set. After reviewing the source, revision and files, specify those choices with `--source`, `--revision` and repeated `--file` when confirming. The MCP download tool is preview-only. API clients should send the preview's `manifest_digest` and selected files with `confirm=true` to `POST /api/catalog/download`. Controls live at `POST /api/catalog/download/{job_id}/{pause|resume|retry}`. Respect the transfer's reported capabilities and preview again if the file identity changes.
- **Evaluations**: `POST /api/eval/run`, `GET /api/eval/runs[/{id}]`, and `POST /api/eval/compare`. Runs identify a node and model. A comparison batch runs on one node. `quick` and `standard` use suite defaults. `scenario` requires a nonempty list, such as `reading`, `arithmetic`, or `logic`. Coding is unavailable and ASR checks connectivity only. Cloud wake is opt-in.
- **Diagnostics and nodes**: `GET /api/version` includes `git_commit`, `web_hash`, and `git_dirty` (boolean or null). `GET /api/gallery?compact=true` returns the Studio's lightweight list. Use `GET/POST /api/nodes`, `PUT/DELETE /api/nodes/{id}` and `POST /api/nodes/{id}/probe` for node configuration. Colab controls are under `/api/colab`.
- **Voice Profiles & Prompts**: `GET/POST /api/voices`, `POST /api/voice/synthesize` (supports `style`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `verify_asr`, `loudnorm`), `POST /api/prompts/enhance`, `POST /api/prompts/music`.
- **PEP 723 Sandbox Env**: Injected `MIRA_OUT_DIR`, `MIRA_MODEL_CACHE`, `HF_HOME`, `MODELSCOPE_CACHE`, `HF_ENDPOINT`, `UV_CACHE_DIR`; emit `MIRA_PROGRESS {"step":i,"total":n,"pct":p,"phase":"..."}` for live UI progress; process-group teardown releases 100% of GPU VRAM on exit/cancel/timeout.

## CLI Quick Reference

```sh
mira init-config                                         # Print starter configuration with a new key
mira serve                                              # Start the configured gateway and Web Studio
mira --json status                                       # Live multi-node telemetry + model residency
mira diagnose [--fix] [--network] [--json]               # Toolchain, API key, daemon, node readiness & self-healing
mira daemon [install|uninstall|status|logs [-f]]         # Manage macOS LaunchAgent (local.mira.gateway)
mira mcp                                                 # Native stdio MCP JSON-RPC 2.0 server (20 multimodal tools)
mira completions <zsh|bash|fish>                         # Lightweight shell completions
mira chat ["<prompt>"|-] [--model ...] [--image FILE] [--reasoning-effort low|medium|high|xhigh|none] # Local Splash or Colab LLM/VLM chat (supports piped stdin)
mira gpu-share [50..100] [--json]                        # Show observed Splash share or set the target
mira char [list|show|save|anchor|delete]                 # Manage local character profiles & 1024x1024 head anchors
mira image "<prompt>" [--char ID] [--pose-ref FILE] [-o] # Generate or edit an image (SSE progress stream)
mira video "<prompt>" [--char ID] [--ref FILE] [-o OUT]  # Generate T2V or I2V video (SSE progress stream)
mira music "<style>" [--lyrics ...] [-o OUT.flac]        # Local MiniMax-Music3 MLX + FLAC/MP3/M4A/WAV export
mira tts ["<text>"|-] [--voice ...] [--style ...] [-o]   # Local Qwen3-TTS voice cloning + ASR verification
mira asr <file> [--srt] [-o OUT]                         # Local Qwen3-ASR audio/video transcription
mira jobs [list|get|wait|cancel|fetch]                   # Manage async media/workflow jobs & recover artifacts
mira nodes [list|probe <id>]                             # List or probe compute nodes
mira models [list|add|import|download-preview|download|test|compare|delete-plan|delete|default] # Unified model center: catalog, previewed download, eval/compare & safe two-phase delete
mira colab [status|wake|stop|vlm <action>|prepare]       # Elastic Colab GPU, VLM & 0-CU cache sync
mira enhance ["<prompt>"|-] [--modality image|video]     # Enrich image/video prompts via warm local LLM
mira run --node wsl [--input FILE] my_pipeline.py        # Run PEP 723 CUDA workflow with live SSE logs
mira cache [--prune] [--json]                            # Inspect or prune remote SSH/WSL LRU cache
mira skill [show|install --target auto|pi|agents|claude|codex|all]    # Print or install Mira SKILL.md for agents
mira update [--json]                                     # Check GitHub Releases for a newer Mira version
```
