> [← Back to Home](Home) · [简体中文版](zh-CLI-and-Agent-Skill)

# Multimodal CLI, OpenAI API & Agent Skill

Mira's CLI and HTTP API are built for developers and AI coding agents alike: live progress streams to `stderr`, while final artifact paths or structured `--json` print cleanly to `stdout`.

---

## 1. Everyday Multimodal CLI Recipes

### 1. Chat & Vision (Local Apple Silicon Splash)
```sh
mira chat "Summarize Rust ownership rules in 3 bullet points"
mira chat --image ./ui-layout.png "Review spacing and alignment in this layout"
mira chat --model incoai/Qwen3.8-27B-Splash --temperature 0.3 "Audit this SQL index plan"
```

### 2. Image Generation & Multi-Reference Editing (WSL MiniMax-H3)
```sh
# Text-to-image (6-step 1024x1024)
mira image --node wsl_cuda --model wsl/minimax-h3-image "warm editorial ceramic vase in morning sunlight, 35mm film" -o ./vase.png

# Single-reference high-fidelity portrait edit
mira image --node wsl_cuda --model wsl/minimax-h3-image "change outfit to navy denim jacket on a rainy Tokyo street, keep face identical" \
  --ref ./portrait.jpg -o ./edited.png

# Multi-reference two-person scene (<Picture 1>, <Picture 2> tags)
mira image --node wsl_cuda --model wsl/minimax-h3-image "<Picture 1> man and <Picture 2> woman talking in a sunlit cafe, shallow depth of field" \
  --ref ./person_a.jpg --ref ./person_b.jpg -o ./cafe_scene.png
```

### 3. Synced Audio+Video Generation, Shot Continuation & Ref2V
```sh
# 8-step Turbo with native 32 kHz stereo audio
mira video --node wsl_cuda --model wsl/minimax-h3-video "raindrops on neon window at night, gentle thunder and distant traffic" -o ./shot1.mp4

# Image-to-video opening frame (I2V)
mira video --node wsl_cuda --model wsl/minimax-h3-video "gentle breeze through hair, natural smile, evening harbor ambience" \
  --ref ./keyframe.png -o ./shot_i2v.mp4

# Seamless shot continuation (auto-extracts last frame via ffmpeg)
mira video --node wsl_cuda --model wsl/minimax-h3-video "camera pulls back slowly as character walks down the wet neon alley, footsteps and rain" \
  --from-last-frame ./shot1.mp4 -o ./shot2.mp4

# 4-step character-consistent Ref2V (optional --ref-audio voice anchor)
mira video --node wsl_cuda --model wsl/minimax-h3-video "<Picture 1> woman and <Picture 2> man strolling along a sunlit river, laughter and breeze" \
  --model wsl/minimax-h3-ref2v --ref ./char1.png --ref ./char2.png -o ./ref2v.mp4
```

### 4. Local Music, Voice Cloning & Transcription
```sh
# Native Apple Silicon MLX music exported as lossless FLAC
mira music "warm lo-fi acoustic guitar, gentle rain, cozy evening" --instrumental --duration 30 -o ./lofi.flac
mira music "soft indie folk female vocal, acoustic guitar" --lyrics-file ./lyrics.txt --duration 60 -o ./song.flac

# Multi-style voice cloning / preset TTS with Qwen3-ASR auto-verification
mira tts --list-voices
mira tts "Welcome to Mira local multimodal AI hub" --voice narrator --style natural --verify-asr -o ./hello.wav

# Offline audio/video transcription & SRT subtitles
mira asr ./recording.mp3 --language English -o ./transcript.txt
mira asr ./video.mp4 --srt -o ./video.srt
```

### 5. Energy Mode, Character Profiles, Async Jobs & Model Catalog
```sh
mira gpu-share                                           # Show current Splash GPU share (50-100%)
mira gpu-share 75                                        # Live Energy Mode (100 Full / 75 Balanced / 50 Quiet)
mira char anchor alice --from ./raw.jpg --crop upper -o ./alice_head.png
mira char save alice --face ./alice_head.png --constraint "approx 168cm, slim build"
mira enhance "rainy Tokyo alley at midnight" --modality video --target-model wsl/minimax-h3-video
mira image "minimalist architectural study" --no-wait --json
mira jobs list --modality image                          # List, wait, cancel, or recover async jobs
mira models list
mira models download --node mac_local --modality music mlx-community/MiniMax-Music3-4bit
mira models download --node mac_local --modality music mlx-community/MiniMax-Music3-4bit --yes
```

Model registration leaves weights untouched. Preview with `mira models download-preview` or run `mira models download` without `--yes`. When confirming, specify the reviewed source, revision and filenames with `--source`, `--revision` and repeated `--file`. To delete weights, run `mira models delete-plan <ID> --delete-files` and review the plan. Then run `mira models delete <ID> --delete-files --plan-token <TOKEN> --yes` using the token from that plan. Omitting `--yes` previews the deletion. To unregister only, run `mira models delete <ID> --yes` without a token.

Use `mira models test <model-id> --suite scenario --scenario reading` for a single scenario or `mira models compare <id-a> <id-b> --node mac_local` for a same-node comparison. Run history is indexed by node and model. The suite does not execute generated code. ASR checks connectivity only. Cloud wake requires `--allow-cloud-wake`.

---

## 2. Programmable PEP 723 CUDA Workflow Sandbox

Run custom PyTorch, Diffusers, or media scripts on your remote WSL GPU without managing permanent virtual environments—just include a PEP 723 inline script header:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "pillow"]
# ///
import json, os
from pathlib import Path

out = Path(os.environ["MIRA_OUT_DIR"])
print("MIRA_PROGRESS " + json.dumps({"step": 1, "total": 1, "pct": 100, "phase": "done"}))
(out / "result.json").write_text(json.dumps({"ok": True}))
```

Execute and retrieve outputs automatically:
```sh
mira run --node wsl --input ./source.png ./my_pipeline.py -- --scale 2
```
Mira automatically injects `MIRA_OUT_DIR`, `MIRA_MODEL_CACHE`, `HF_HOME`, `MODELSCOPE_CACHE`, `HF_ENDPOINT`, and `UV_CACHE_DIR`, and tears down the entire remote process group on completion, timeout, or cancellation.

---

## 3. OpenAI-Compatible HTTP API Reference

Default base URL: `http://127.0.0.1:8003`. All `/v1/*` routes require `Authorization: Bearer <api_key>`:

| Endpoint | Purpose |
| :--- | :--- |
| `GET /v1/models` | List discovered local Splash models (and enabled remote models) |
| `POST /v1/chat/completions` | Streaming & non-streaming chat/vision completions (OpenAI SDK compatible) |
| `POST /v1/images/generations` | Async image generation and multi-reference editing |
| `POST /v1/videos/generations` | Async video generation (T2V, I2V, Ref2V) |
| `POST /v1/audio/speech` | OpenAI-compatible speech synthesis (`verify_asr`, `loudnorm`) |
| `POST /v1/audio/transcriptions` | Multipart audio/video transcription with SRT export |
| `WS /v1/audio/transcriptions/stream` | Streaming PCM transcription with partial and final results |
| `POST /v1/audio/music` | Local Apple Silicon MLX music synthesis |
| `POST /v1/workflows/run` | Submit PEP 723 Python CUDA workflows |
| `GET /api/overview` / `/api/overview/charts` | Live multi-node telemetry and chart series |
| `GET/POST /api/llm/gpu-share` | Inspect the target and any observable running share, or set a target from `50..=100` |
| `GET/POST /api/catalog`, `DELETE /api/catalog/item` | Inspect, register or unregister models |
| `POST /api/catalog/download-preview` → `POST /api/catalog/download` | Review files, then confirm with `confirm=true`, the selected files and the preview's `manifest_digest` |
| `POST /api/catalog/delete-plan` → `POST /api/catalog/delete-execute` | Review a deletion plan, then submit its `plan_token` and `confirm=true` |
| `POST /api/eval/run`, `GET /api/eval/runs`, `POST /api/eval/compare` | Start a run, inspect history or compare models |
| `GET /api/version`, `GET /api/gallery?compact=true` | Build fingerprint and the optional lightweight gallery |

---

## 4. Native `mira mcp` Server & One-Click Agent Skill

Mira's stdio **MCP (2024-11-05)** server exposes **20 tools** to agents and editors. The available tools are `mira_status`, `mira_models`, `mira_model_import`, `mira_model_delete_plan`, `mira_model_delete`, `mira_model_download_preview`, `mira_model_test`, `mira_eval_results`, `mira_nodes`, `mira_chat`, `mira_enhance`, `mira_image`, `mira_characters`, `mira_video`, `mira_music`, `mira_tts`, `mira_asr`, `mira_colab_control`, `mira_run_workflow`, `mira_jobs`.

```sh
mira mcp                           # Start stdio MCP JSON-RPC server
mira skill install --target auto   # Auto-detects Pi, Agents, Claude Code, and Codex
mira skill show                    # Print embedded SKILL.md to stdout
```

Once installed, agents can orchestrate end-to-end multimodal pipelines—scripting, reference keyframes, chained video shots, verified voiceovers, and lossless soundtracks—on the configured Mac and WSL nodes. Cloud execution requires explicit opt-in.

---

**Next Recommended Guide**: [5. FAQ, Troubleshooting & Security →](en-FAQ-and-Troubleshooting)
