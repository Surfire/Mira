---
name: mira
description: >-
  Orchestrate local Apple Silicon LLM/VLM/TTS/ASR models and ephemeral remote WSL/CUDA
  image/video/Python workflows through the Mira personal AI hub (http://127.0.0.1:8003).
---

# Mira Agent Skill

Use Mira when running local LLM/VLM inference, voice cloning + ASR verification, or ephemeral CUDA image/video/custom Python workflows on the remote GPU node.

## Endpoints (Default: `http://127.0.0.1:8003`)

All `/v1/*` routes require `Authorization: Bearer <api_key>` (configured in `~/.config/mira/mira.toml`).

- **LLM / VLM (OpenAI-compatible, zero hot-path overhead)**:
  - `GET /v1/models` — list discovered local Splash models
  - `POST /v1/chat/completions` — streaming chat & vision (`reasoning_effort` defaults to `"none"`)
- **Voice Cloning & ASR**:
  - `GET /api/voices` — list cloned voice profiles (`~/.local/share/mira/voices/`) and CustomVoice presets
  - `POST /v1/audio/speech` — OpenAI-compatible WAV synthesis (`voice`, `input`, `verify_asr`, `loudnorm`)
  - `POST /api/voice/synthesize` — returns JSON with `artifact_url`, `rtf`, and character-level ASR diff spans
  - `POST /v1/audio/transcriptions` — multipart audio/video upload -> text + SRT
- **Ephemeral WSL CUDA Image & Video Generation (Zero Resident VRAM)**:
  - `POST /v1/images/generations` — async job (`prompt`, `model`, `width`, `height`, `steps`, `guidance`, `seed`, `lora`, `lora_scale`, `negative_prompt`)
  - `POST /v1/videos/generations` — async job (`prompt`, `model`, `width`, `height`, `num_frames`, `fps`, `steps`, `guidance`, `lora`, `lora_scale`)
  - Supports official checkpoints (`Tongyi-MAI/Z-Image-Turbo`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers`) as well as custom or uncensored HuggingFace/ModelScope checkpoints and acceleration LoRAs.
- **Agent-Authored PEP 723 Python Workflow Sandbox**:
  - CLI: `mira run --node wsl [--input FILE ...] script.py [-- args...]`
  - HTTP: `POST /v1/workflows/run` with `{ "name", "script", "args" }`
  - Environment injected automatically inside the remote job:
    - `MIRA_OUT_DIR`: write images/videos/JSON here; Mira pulls all files back to `~/.local/share/mira/outputs/<job_id>/`.
    - `MIRA_MODEL_CACHE`, `HF_HOME`, `MODELSCOPE_CACHE`, `HF_ENDPOINT`, `UV_CACHE_DIR`: shared LRU-managed caches.
    - Print `MIRA_PROGRESS {"step": i, "total": n, "pct": p, "phase": "..."}` for live UI progress bars.
  - Process-group teardown runs automatically on completion, timeout, or `POST /api/jobs/<id>/cancel`, releasing 100% of GPU VRAM.

## CLI Quick Reference

```sh
mira status                         # Live 3-node telemetry + model residency
mira diagnose                       # Toolchain & config readiness check
mira run --node wsl my_pipeline.py  # Run PEP 723 CUDA workflow & pull outputs
mira cache                          # Inspect WSL LRU model cache
mira cache --prune                  # Enforce configured cache size limit
```
