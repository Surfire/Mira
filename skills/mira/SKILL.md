---
name: mira
description: >-
  Orchestrate local Apple Silicon LLM/VLM/TTS/ASR/Music models (Splash 1.9.0–1.9.2 & MLX), ephemeral
  remote SSH/WSL CUDA workflows, and elastic Colab GPU/VLM gateways through the Mira personal AI
  hub (http://127.0.0.1:8003).
---

# Mira Agent Skill

CLI and MCP reference for Mira `v0.5.1`.

Use Mira as the unified local control plane for Apple Silicon LLM/VLM/Voice/Music inference (`Splash 1.9.0–1.9.2` + `MLX`), ephemeral remote SSH/WSL CUDA image/video/Python workflows, and explicit-only Colab GPU & VLM routing.

**Always prefer the `mira` CLI or native `mira mcp` stdio server first** (progress and structured errors print to `stderr`; final artifact path or global `--json` prints to `stdout`). Global flags `--json`, `--host`, `--port`, and `--config` work before or after any subcommand, with semantic exit codes (`1` general/API, `2` usage/validation, `3` daemon unreachable, `4` auth failed). Fall back to direct HTTP calls on `http://127.0.0.1:8003` only for custom raw endpoints.

Existing installations can use `mira diagnose --fix` to initialize missing files while preserving the existing configuration and key. Use a single gateway on the configured port. After key rotation, reload long-running clients and test the new Bearer token without a session cookie. Refresh the installed skill with the upgraded CLI.

已有安装可用 `mira diagnose --fix` 补齐缺失文件，保留原配置与密钥。同一配置端口只运行一个核心。升级 CLI 后，可执行 `mira skill install --target all` 刷新已安装的技能。模型下载和权重删除先预览再确认，云端任务须显式授权。

After a restart, check job history before resubmitting. New interrupted evaluations report `cancelled` with the restart reason. For job details and events, `404 job_not_found` ends tracking with unknown status. A temporary `503 ledger_unavailable` allows another read.

Local Studio reconnects after gateway restarts and preserves the current view and draft without replaying requests. Update explicit credentials after manual key rotation. Session renewal requires a loopback address. Save drafts before upgrading from an older version, then reopen Studio.

本机 Studio 会在网关重启后自动恢复实时连接，保留当前视图和草稿，不重发原请求。手动轮换密钥后更新显式配置的凭据，自动续期仅限本机回环地址。升级旧版前请保存草稿，切换后重新打开工作台。

Studio Chat can open existing conversations from the gateway's SQLite ledger. The sidebar supports search and pinning, and the model picker is next to the composer. Anyone authorized to access the gateway can read that history. Before upgrading, save drafts, stop the old gateway, and back up its configuration and the ledger configured by `[storage].ledger_db`.

Studio 对话可读取网关 SQLite 账本中已有的会话。侧栏支持搜索和置顶，模型选择位于输入框旁。能访问该网关的用户均可读取历史，请谨慎分享 API 密钥。升级前先保存草稿，再停止旧网关并备份配置与 `[storage].ledger_db` 指向的账本。

## Native MCP Server (`mira mcp`), Daemon & Diagnostics

- **Native stdio MCP (2024-11-05, lean 10 daily-driver tools by default + `--admin` for all 21 tools)**: Default `mira mcp` exposes compact-JSON `mira_status`, `mira_models`, `mira_chat` (multi-`image_paths`, `video_path`, `json_schema`/`json_object`), `mira_speak`, `mira_transcribe`, `mira_generate_image`, `mira_generate_video`, `mira_generate_music`, `mira_job_status`, and `mira_memory_release` directly to Claude Desktop, Cursor, Codex, or Antigravity. Pass `mira mcp --admin` to additionally expose `mira_model_import`, `mira_model_delete_plan`, `mira_model_delete`, `mira_model_download_preview`, `mira_model_test`, `mira_eval_results`, `mira_nodes`, `mira_enhance`, `mira_characters`, `mira_colab_control`, and `mira_run_workflow`:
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
  mira daemon logs -f               # Follow the CLI LaunchAgent log
  mira completions zsh              # Emit zsh/bash/fish shell completions
  ```
  The CLI LaunchAgent writes `mira.log` in the configured data directory (default `~/.local/share/mira`). The `logs/` subdirectory contains `splash-<service>.log` and the rotating `voice-tts.log` and `voice-asr.log` files.

## Default Node & Routing Policy (Important!)

- **Image generation, reference portrait editing, and video generation use local WSL CUDA (`wsl_cuda`)**:
  - MiniMax-H3 image/edit preset: **`wsl/minimax-h3-image`** (6 steps, 1024×1024, single/multi-reference `<Picture 1..9>` fast realistic editing; auto-releases VRAM after idle TTL).
  - NoctQ V4 image/edit preset: **`wsl/noctq-v4`** (Qwen-Image-2.1 7B INT8 + Qwen3-VL-8B, 25 steps, `CFG=3.0`, out-of-the-box uncensored + native `--negative` prompt + up to 16 reference images; shares ComfyUI `:18189` with automatic VRAM cleanup across model switches).
  - Local Mac image generation (`mac_local`) is retired; Mac handles `LLM / VLM / TTS / ASR / MLX-Music (MiniMax-Music3)` only.
  - MiniMax-H3 video preset: **`wsl/minimax-h3-video`** (8-step Turbo, 832×480 @ 24fps, 73 frames ~3.0s, **native 32 kHz stereo audio**, T2V & I2V `--ref` / `--from-last-frame`). Also supports `wsl/sulphur-3` Q4 and `Wan-AI/Wan2.2-TI2V-5B-Diffusers`.
  - Character-consistent multi-ref video: **`wsl/minimax-h3-ref2v`** (4-step Turbo, `<Picture 1..9>` + optional `--ref-audio <wav>`, **native 32 kHz stereo audio**).
  - Custom community HuggingFace / ModelScope checkpoints and LoRA adapters (single or stacked up to 3) are supported via `--model`, `--lora`, and `--lora-scale`. Always discover installed remote LoRAs and their trigger words live via `mira loras list --json` (or MCP `mira_models` with `include_loras: true`) instead of guessing filenames.
- The selected SSH node supplies the default image/video models. The starter configuration uses Z-Image-Turbo and Wan2.2-TI2V-5B. Pass `--node` and `--model` when a recipe requires a specific model.
- **NEVER wake or route to Colab (`--node colab`, `--model colab/...`, or `mira colab wake`) unless the user explicitly asks for Colab.** Colab GPU capacity is often contended; always use WSL by default.
- **LLM/VLM chat, Music (`MiniMax-Music3`), Voice Cloning TTS (`Qwen3-TTS`), and ASR (`Qwen3-ASR` + optional `Sherpa-ONNX SenseVoice` CPU streaming) default to local Apple Silicon Mac** (`Splash 1.9.0–1.9.2` + `MLX`):
  - Supports both **MLX** and **native GGUF v3** models (including **`Muse-Glimmer-1.5-30B`** official QAT `INT4-Q4_K` + `mmproj` + BF16 DFlash2 draft, community abliterated/quantized GGUF, and all Qwen/Flint/Inkling families). Splash 1.9.1 / 1.9.2 adapts `--kv-format nvfp4` (Qwen4-only), `--kv-format q4_gs32_zpf16` (Muse Glimmer + Splash 1.9.1+), M5+ `--activations auto` (keeping `bf16` default on Inkling-2), optional `[llm].persistent_cache = false` opt-out (avoids on-disk `splash-replies`), adaptive `--max-memory`, up to **64 concurrent requests**, inline `image_url`/`video_url`, and live Energy Mode (`mira gpu-share 100|75|50`). Omitted `reasoning_effort` defaults to `"none"` on Qwen and `"low"` on Muse Glimmer 1.5 (`low`/`medium`/`high`/`xhigh`).
  - `[voice.asr]` supports optional zero-GPU-contention Phase B streaming (`streaming_backend = "auto" | "sherpa-onnx" | "qwen3-asr"`, `streaming_model_dir`, `streaming_threads = 1..=16`): when `sherpa-onnx` + SenseVoice-Small int8 are configured, `WS /v1/audio/transcriptions/stream` runs partials & finals on a dedicated CPU executor with cooperative session/epoch cancellation while batch `POST /v1/audio/transcriptions` stays on MLX `Qwen3-ASR`.

## One-Line Multimodal CLI (Preferred for Agents)

```sh
# 1. Inspect live nodes, models, installed LoRAs, voices & Energy Mode
mira status --json
mira nodes list
mira models list
mira loras list --model wsl/minimax-h3-image --matched-only --json  # Discover matching LoRAs + trigger_words (compact)
mira loras list --model wsl/minimax-h3-video --matched-only --refresh # Force fresh SSH scan of remote ComfyUI/models/loras/
mira gpu-share                                           # Show observed Splash GPU share when available
mira gpu-share 75                                        # Set the 75% target (100=Full, 50=Quiet)
mira tts --list-voices

# 2. Text / Vision / Video Chat, File & Stdin Piping, Structured JSON, Sessions & Batch (Local Apple Silicon Splash by default; auto-wakes loopback gateway unless --no-autostart or MIRA_NO_AUTOSTART=1)
mira chat "用三句话总结量子纠缠"
git diff | mira chat --stdin -f src/lib.rs "audit this diff"
mira chat --image ./before.png --image ./after.png "对比两张截图的布局差异"
mira chat --video ./clip.mp4 "总结这段视频的关键动作"
mira chat --json-schema ./schema.json "提取结构化字段"
mira chat --session sprint-review "总结本次评审" && mira chat -c "补充风险项"
cat prompts.jsonl | mira batch --system "你是严谨的代码审计员" -j 4 --json-object > out.jsonl

# 3. Image Generation & High-Fidelity Multi-Reference Editing (WSL wsl/minimax-h3-image & wsl/noctq-v4)
mira image --node wsl_cuda --model wsl/minimax-h3-image "warm editorial ceramic vase in morning sunlight" --out ./vase.png
mira image --node wsl_cuda --model wsl/noctq-v4 --steps 25 --guidance 3.0 --negative "blurry face, plastic skin, artifacts" "natural 85mm DSLR full-body portrait in soft window light" --width 1152 --height 1728 --out ./noctq.png
# Fast 6-step NoctQ V4 (~12s/image) with Qwen-Image-2.1 acceleration LoRA:
mira image --node wsl_cuda --model wsl/noctq-v4 --steps 6 --guidance 1.0 --lora "qwen-image-2.1/p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors:1.0" --char alice "full-body sunlit studio portrait" --width 1152 --height 1728 --out ./noctq_fast.png
# Multi-person composite using native repeatable/comma-separated `--char` (prefer wsl/noctq-v4 25-step with Qwen3-VL-8B to avoid cross-identity bleed):
mira image --node wsl_cuda --model wsl/noctq-v4 --steps 25 --guidance 3.0 "two friends sitting on a sunlit cafe bench: on the left is <Picture 1>, on the right is <Picture 2>" --char alice --char bob --width 1600 --height 1200 --out ./duo.png
# Three characters with shorthand comma-separated `--char`:
mira image --node wsl_cuda --model wsl/noctq-v4 --steps 25 --guidance 3.0 "three friends smiling at a wooden cafe table: left <Picture 1>, center <Picture 2>, right <Picture 3>" --char alice,bob,carol --width 1600 --height 1088 --out ./trio.png
mira image --node wsl_cuda --model wsl/minimax-h3-image "change outfit to black leather jacket on a rainy Tokyo neon street, keep face identical" --ref ./portrait.jpg --out ./edited.png
# Multi-reference scene/two-person composite (<Picture 1>, <Picture 2>, ...):
mira image --node wsl_cuda --model wsl/minimax-h3-image "<Picture 1> man and <Picture 2> woman talking in a warm sunlit cafe, natural 35mm film" --ref ./man.jpg --ref ./woman.jpg --out ./scene.png
# Character consistency workflow (single 1024x1024 face anchor + hard constraints + pose-only transfer; supports 1..9 roles via `--char`, MCP `characters: [...]`, or HTTP `characters: [...]`):
mira char anchor alice --from ./raw_photo.jpg --crop upper --out ./alice_anchor_preview.png
mira char save alice --face ./alice_anchor_preview.png --constraint "approx 168 cm tall, slim athletic build, shoulder-length straight dark hair, NOT bulky"
mira image --node wsl_cuda --model wsl/minimax-h3-image "full-body editorial street portrait in morning sunlight, wearing a beige trench coat" --char alice --width 960 --height 1280 --out ./alice_street.png
mira image --node wsl_cuda --model wsl/minimax-h3-image "walking across a stone bridge, natural 35mm film" --char alice --pose-ref ./pose_ref.png --width 960 --height 1280 --out ./alice_pose.png
# Fast non-editing alternative on WSL:
mira image --node wsl_cuda "minimalist poster" --model Tongyi-MAI/Z-Image-Turbo --out ./poster.png

# 4. Video Generation with Native 32 kHz Stereo Audio (WSL wsl/minimax-h3-video, 8-step Turbo)
mira video --node wsl_cuda --model wsl/minimax-h3-video "rain on neon window with soft thunder and distant traffic" --out ./rain.mp4
mira video --node wsl_cuda --model wsl/minimax-h3-video "gentle smile and hair swaying in evening breeze, soft harbour ambience" --ref ./portrait.jpg --out ./portrait_vid.mp4
# Seamless shot continuation (auto-extracts last frame of shot1.mp4 via ffmpeg as opening frame):
mira video --node wsl_cuda --model wsl/minimax-h3-video "camera pulls back slowly as character walks down the neon alley, footsteps and rain" --from-last-frame ./shot1.mp4 --out ./shot2.mp4
# Multi-character reference-to-video (4-step Turbo, native `--char` or `--ref` <Picture 1..9> + optional --ref-audio voice anchor):
mira video --node wsl_cuda "<Picture 1> and <Picture 2> walking along sunlit riverside, warm laughter and breeze" --model wsl/minimax-h3-ref2v --char alice,bob --out ./ref2v.mp4
# 720P Diffusers alternative on WSL:
mira video --node wsl_cuda "misty mountain valley at sunrise, slow aerial dolly" --model Wan-AI/Wan2.2-TI2V-5B-Diffusers --out ./wan22.mp4

# 5. Local Apple Silicon Music Generation (MiniMax-Music3 MLX + lossless FLAC/MP3/M4A export)
mira music "warm lo-fi acoustic guitar, gentle rain, cozy evening" --instrumental --duration 30 --out ./lofi.flac
mira music "粤语民谣，温柔女声，夜晚开车回家" --lyrics-file ./lyrics.txt --duration 60 --out ./song.flac

# 6. Multi-Style Voice Cloning TTS (Qwen3-TTS + Qwen3-ASR verification + macOS --play) & Audio/Video ASR
mira tts "欢迎使用 Mira 本地多模态算力中枢" --voice Vivian --instruct "温柔沉稳" --verify-asr --play --out ./hello.wav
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
mira skill install --target auto                         # Install this SKILL.md into Pi/Agents/Claude/Codex/Antigravity
# Only when the user explicitly requests Colab:
# mira image "..." --node colab --model colab/minimax-h3-image --out ./h3.png
# mira video "..." --node colab --model colab/minimax-h3-video --out ./rain.mp4
# mira colab stop                                        # Always stop Colab when finished!
```

Every command supports global `--json` (machine-readable stdout + structured error stderr), real-time SSE job streaming via `/api/jobs/{id}/events`, stdin piping (`-` or piped stdin on `chat`, `enhance`, `tts`), and `--no-wait` on async media commands (follow up with `mira jobs` or MCP `mira_jobs`).

## LoRA Discovery, Stacking & Same-Seed A/B Comparison (Image & Video)

Mira treats the remote `ComfyUI/models/loras/` directory as the **single source of truth** (subfolders such as `h3-image/`, `h3-video/`, `h3-ref2v/` map to target models by default, while any `.safetensors` file in any folder can be selected freely). Never hardcode or guess LoRA filenames:

1. **Discover available LoRAs & trigger words first**:
   - CLI: `mira loras list --model <target_model> --matched-only --json` (omit `--matched-only` to see cross-scope LoRAs; pass `--refresh` after adding new `.safetensors` files).
   - MCP: call `mira_models` with `{"node": "wsl_cuda", "include_loras": true, "model": "<target_model>", "matched_only": true}`.
   - HTTP: `GET /api/loras?node=wsl_cuda&model=<target_model>&matched_only=true[&refresh=true]`.
   - Each entry returns `id` (relative path to pass to `--lora`), `scope`, `size_mb`, `title`, `recommended_scale`, `matched`, and `trigger_words`.
2. **Apply 1 or up to 3 stacked LoRAs**:
   - If `trigger_words` is non-empty, include the relevant trigger word(s) in your prompt.
   - Single LoRA (CLI): `mira image --node wsl_cuda --model wsl/minimax-h3-image "..." --lora h3-image/<name>.safetensors --lora-scale 1.0 --out ./out.png`
   - Stacked LoRAs (CLI, up to 3): `--lora "h3-image/<loraA>.safetensors:0.8,h3-image/<loraB>.safetensors:0.85"` (when stacking 2+ LoRAs, prefer balanced `0.75–0.85` scales rather than maxing every slot at `1.0` to preserve prompt adherence).
   - MCP (`mira_generate_image` / `mira_generate_video`): pass `"lora"` + `"lora_scale"`, or structured `"loras": [{"name": "...", "scale": 0.85}, ...]`.
   - On `wsl/minimax-h3-ref2v`, prefer `h3-ref2v/*` LoRAs; Mira preserves `MiniMaxH3SigmaShift` automatically when custom LoRAs are attached.
3. **Fair Same-Seed A/B Comparison**:
   - Always pin an explicit positive `--seed <N>` (never `-1`) and keep prompt, resolution, steps, and reference images identical between baseline (no `--lora`) and LoRA runs; optionally pass `compare_group` via HTTP/MCP so Studio links the pair for 1-click side-by-side comparison.

## Character Consistency Rules (MiniMax-H3-Image & Ref2V)

Follow these field-verified rules whenever generating multi-shot or full-body consistent characters:
1. **One strong face anchor beats multiple face refs**: Keep exactly **one** primary face anchor per character (`mira char save <id> --face ...`). Passing 2–3 face photos of the same person introduces identity drift.
2. **Isolate pose/composition references**: Secondary pose or framing photos can hijack the subject's face. Use `--pose-ref <pose.png>` (which pins identity to `<Picture 1>` and explicitly instructs borrowing ONLY pose/framing from `<Picture 2>`), or run complex composition transfers in a dedicated pass.
3. **Reference resolution sets the likeness ceiling**: Avoid face anchors with a short edge `< 768px` for medium or full-body shots.
4. **Never crank `--steps` on distilled models, and use high canvas for full-body**: `minimax-h3-image` (6 steps) and `Z-Image-Turbo` (8 steps) are distilled models — high step counts (e.g. `--steps 40`) degrade sharpness and slow generation. By contrast, `wsl/noctq-v4` is a full 25-step Qwen-Image-2.1 model (default `--steps 25 --guidance 3.0`, or `--lora qwen-image-2.1/p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors` for 6-step speed). For full-body shots on 16×-stride models, enlarge the canvas (`--width 1152 --height 1728` or `1280×1920`) instead of `832×1216` so faces get sufficient latent tokens.
5. **Two-pass upgrade from weak source photos**: Run `mira char anchor <role> --from <raw_photo> [--crop upper] [--apply]` to synthesize a crisp `1024x1024` close-up head anchor first, then use `--char <role>` (or `--char ./project/char_dir`) for full-body scenes.
6. **Quantify hard physical constraints**: Store concrete, measurable traits and explicit exclusions in the character profile (`--constraint "approx 168 cm, slim build, ... NOT ..."`), as vague adjectives alone drift across angles and outfits.

## Short-Drama Production Pipeline (Zero Cloud Cost, Local Mac + WSL)

When asked to produce an AI short drama / multi-shot story video with consistent characters and audio:
1. **Script & Storyboard (`mira chat`)**: Use local Apple Silicon Splash (`Qwen4-35B-A3B-Splash`) to draft the shot list (3s per shot, camera angles, dialogue, ambient Foley/soundscape).
2. **Character Profiles & Keyframes (`mira char` + `mira image`)**: Lock one `1024x1024` face anchor + hard constraints per role via `mira char anchor` / `mira char save`, then render shots with `--char <role>` (and `--pose-ref` when borrowing framing) or multi-character `<Picture 1>`, `<Picture 2>` tags.
3. **Animated Shots with Native 32 kHz Stereo Audio (`mira video`)**: Animate each keyframe via `--ref shot_keyframe.png`, and chain continuous shots via `--from-last-frame shot_prev.mp4`. Pass `--encoder 32b` only if a complex prompt needs the full 32B text encoder instead of the fast default Plato's Key vision encoder.
4. **Locked Character Voice & BGM (`mira tts` + `mira music`)**: Synthesize dialogue with a fixed cloned voice & mood style (`--voice <name> --style <mood> --verify-asr`) for multi-line consistency, generate mood-matched instrumental BGM (`--instrumental --duration 30`), and assemble final cuts + subtitles (`mira asr --srt`) with `ffmpeg`.
5. **Batch Queue Safety & Zero-Delay Waiting**: Submitting multiple `--no-wait` jobs is safe — WSL serializes GPU jobs cleanly in a cancellable queue and only starts the execution timeout after a job acquires the GPU. Always wait and collect outputs via `mira jobs wait <job_id> --out <path>` (real-time SSE, zero polling delay, automatic auth) or omit `--no-wait` on single jobs — never hand-write `sleep 30` + `curl` polling loops or embed Bearer tokens in shell commands.

## Essential HTTP Endpoints (`http://127.0.0.1:8003`)

All `/v1/*` routes require `Authorization: Bearer <api_key>` (in `~/.config/mira/mira.toml`). `/api/*` accepts Bearer token or strict same-origin loopback session cookie.

- **OpenAI-Compatible Inference**: `GET /v1/models`, `GET /v1/models/{*id}`, `POST /v1/chat/completions` (default reasoning effort is model-specific, and emits `X-Mira-*` / SSE `mira_telemetry` KV/TTFT metrics), `POST /v1/vision/cache` (`cache://<sha256>` loopback image deduplication, 128 MiB LRU + `409 VISION_CACHE_MISS`), `POST /v1/chat/prefill` (foreground-preemptible background Prefix KV-Cache warmup with `X-Mira-Session-Id` superseding), `WS /v1/audio/transcriptions/stream` (streaming local PCM16 ASR with VAD, monotonic `stable_prefix`, and `auto_eos`/`eos`/`reset`), `POST /v1/images/generations`, `POST /v1/videos/generations`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `POST /v1/audio/music`, `POST /v1/workflows/run`.
- **Splash Control & Energy Mode**: `GET /api/models`, `POST /api/models/{id}/{pin|release|load}`, `GET /api/llm/gpu-share` reports the target `gpu_share`, the observed `effective_gpu_share` (null for mixed or unavailable observations), and `gpu_share_mixed`. Send `gpu_share` as an integer from `50` to `100` to `POST /api/llm/gpu-share` to apply and persist a target. Check `failed` and `persisted` before reporting success.
- **Jobs & Artifacts**: `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events` (SSE), `POST /api/jobs/{id}/cancel`, `POST /api/jobs/{id}/fetch` (retry remote artifact pull), `GET /api/artifacts/{job_id}/{filename}?format=flac|mp3|m4a|wav` (lazy cached `ffmpeg` export).
- **Catalog**: `GET/POST /api/catalog` lists or registers models. `POST /api/catalog/import` imports local weights in place. `DELETE /api/catalog/item` only unregisters. For file deletion, review `POST /api/catalog/delete-plan` and send the matching `plan_token` and `confirm=true` to `POST /api/catalog/delete-execute`. MCP uses `mira_model_delete_plan` and `mira_model_delete` for the same flow. For CLI file deletion, get a plan with `mira models delete-plan <ID> --delete-files` and use its token in `mira models delete <ID> --delete-files --plan-token <TOKEN> --yes`. Without `--yes`, the command only previews. To unregister, use `mira models delete <ID> --yes` without a token.
- **Downloads**: `mira models download` previews unless `--yes` is set. After reviewing the source, revision and files, specify those choices with `--source`, `--revision` and repeated `--file` when confirming. The MCP download tool is preview-only. API clients should send the preview's `manifest_digest` and selected files with `confirm=true` to `POST /api/catalog/download`. Controls live at `POST /api/catalog/download/{job_id}/{pause|resume|retry}`. Respect the transfer's reported capabilities and preview again if the file identity changes.
- **Evaluations**: `POST /api/eval/run`, `GET /api/eval/runs[/{id}]`, and `POST /api/eval/compare`. Runs identify a node and model. A comparison batch runs on one node. `quick` and `standard` use suite defaults. `scenario` requires a nonempty list, such as `reading`, `arithmetic`, or `logic`. Coding is unavailable and ASR checks connectivity only. Cloud wake is opt-in.
- **Gallery & LoRAs**: `GET /api/gallery?compact=true` returns the Studio's lightweight list (including `lora`, `lora_scale`, `loras`, and `compare_group`). `GET /api/loras?node=wsl_cuda[&model=...][&matched_only=true][&refresh=true]` discovers installed remote LoRA `.safetensors` files and optional sibling `.meta.json` trigger words with a 60s cache.
- **Diagnostics and nodes**: `GET /api/version` includes `git_commit`, `web_hash`, and `git_dirty` (boolean or null). Use `GET/POST /api/nodes`, `PUT/DELETE /api/nodes/{id}` and `POST /api/nodes/{id}/probe` for node configuration. Colab controls are under `/api/colab`.
- **Voice Profiles & Prompts**: `GET/POST /api/voices`, `POST /api/voice/synthesize` (supports `style`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `verify_asr`, `loudnorm`), `POST /api/prompts/enhance`, `POST /api/prompts/music`.
- **PEP 723 Sandbox Env**: Injected `MIRA_OUT_DIR`, `MIRA_MODEL_CACHE`, `HF_HOME`, `MODELSCOPE_CACHE`, `HF_ENDPOINT`, `UV_CACHE_DIR`; emit `MIRA_PROGRESS {"step":i,"total":n,"pct":p,"phase":"..."}` for live UI progress; process-group teardown releases 100% of GPU VRAM on exit/cancel/timeout.

## CLI Quick Reference

```sh
mira init-config                                         # Print starter configuration with a new key
mira serve                                              # Start the configured gateway and Web Studio
mira --json status                                       # Live multi-node telemetry + model residency
mira diagnose [--fix] [--network] [--json]               # Toolchain, API key, daemon, node readiness & self-healing
mira daemon [install [--bin PATH]|uninstall|status|logs [-f]]         # Manage macOS LaunchAgent (local.mira.gateway)
mira mcp [--admin]                                       # Native stdio MCP JSON-RPC 2.0 server (10 lean tools; --admin for full catalog/eval/Colab tools)
mira completions <zsh|bash|fish>                         # Lightweight shell completions
mira chat ["<prompt>"|-] [--image FILE]... [--video FILE] [-f FILE]... [--json-schema JSON|FILE|--json-object] [-c|--session ID] # Local Splash or Colab multimodal LLM/VLM chat (auto-uses /v1/vision/cache <=8MiB)
mira batch [--input FILE] [--system TEXT] [--json-schema JSON|FILE] [-j 4] # Concurrent JSONL batch inference with shared /v1/chat/prefill warmup
mira gpu-share [50..100] [--json]                        # Show observed Splash share or set the target
mira char [list|show|save|anchor|delete]                 # Manage local character profiles & 1024x1024 head anchors
mira image "<prompt>" [--char ID[,ID2...]] [--pose-ref FILE] [-o OUT] # Generate or edit an image (single/multi-char, SSE progress stream)
mira video "<prompt>" [--char ID[,ID2...]] [--ref FILE] [-o OUT]  # Generate T2V, I2V, or multi-char Ref2V video (SSE progress stream)
mira music "<style>" [--lyrics ...] [-o OUT.flac]        # Local MiniMax-Music3 MLX + FLAC/MP3/M4A/WAV export
mira tts ["<text>"|-] [--voice ...] [--style ...] [--play] [-o OUT] # Local Qwen3-TTS voice cloning + ASR verification (+ macOS afplay)
mira asr <file> [--srt] [-o OUT]                         # Local Qwen3-ASR audio/video transcription
mira jobs [list|get|wait|cancel|fetch]                   # Manage async media/workflow jobs & recover artifacts
mira nodes [list|probe <id>]                             # List or probe compute nodes
mira models [list|add|import|download-preview|download|test|compare|delete-plan|delete|default] # Unified model center: catalog, previewed download, eval/compare & safe two-phase delete
mira loras [list] [--node wsl_cuda] [--model ID] [--matched-only] [--refresh] [--json] # Discover installed remote LoRAs and trigger words from disk
mira colab [status|wake|stop|vlm <action>|prepare]       # Elastic Colab GPU, VLM & 0-CU cache sync
mira enhance ["<prompt>"|-] [--modality image|video]     # Enrich image/video prompts via warm local LLM
mira run --node wsl [--input FILE] my_pipeline.py        # Run PEP 723 CUDA workflow with live SSE logs
mira cache [--prune] [--json]                            # Inspect or prune remote SSH/WSL LRU cache
mira skill [show|install --target auto|pi|agents|claude|codex|antigravity|all] # Print or install Mira SKILL.md for agents
mira update [--json]                                     # Check GitHub Releases for a newer Mira version
```
