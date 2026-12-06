---
name: mira
description: >-
  Orchestrate local Apple Silicon LLM/VLM/TTS/ASR/MLX models, ephemeral remote SSH/WSL CUDA
  workflows, and elastic Colab GPU/VLM gateways through the Mira personal AI hub (http://127.0.0.1:8003).
---

# Mira Agent Skill

Use Mira as the unified local control plane for Apple Silicon LLM/VLM/Voice/Music inference, ephemeral remote SSH/WSL CUDA image/video/Python workflows, and elastic Colab GPU & VLM routing.

## Endpoints (Default: `http://127.0.0.1:8003`)

All `/v1/*` routes require `Authorization: Bearer <api_key>` (configured in `~/.config/mira/mira.toml`).
Control-plane `/api/*` routes accept either Bearer token or loopback same-origin requests.

- **LLM / VLM & Transparent Colab VLM Routing (OpenAI-compatible, zero hot-path overhead)**:
  - `GET /v1/models` — list discovered local Splash models plus `colab/<model>` (e.g. `colab/qwen3.8-27b-heretic`) whenever the Colab gate is cached as `ready` (zero synchronous network I/O on `/v1/models`).
  - `POST /v1/chat/completions` — streaming chat & vision:
    - Local Splash models default `reasoning_effort` to `"none"`.
    - Models prefixed with `colab/` (or matching a known Colab VLM model when not local) transparently stream-proxy to the Colab gate `/v1/chat/completions` (stripping `colab/` prefix) and record usage asynchronously in SQLite `mira.db`.
- **First-Class Compute Nodes (`local_mac` | `remote_ssh` | `colab_gate`)**:
  - `GET /api/nodes` — list all compute nodes (`mac_local` builtin + configured SSH CUDA & Colab Gate nodes) with live status, capabilities, and defaults.
  - `POST /api/nodes` — upsert a new node and atomically persist `[nodes.<id>]` into `~/.config/mira/mira.toml` while updating live runtime state.
  - `PUT /api/nodes/{id}` — update an existing node configuration live.
  - `DELETE /api/nodes/{id}` — remove a non-builtin node (refuses deleting `mac_local`).
  - `POST /api/nodes/probe` — test connectivity of a draft node JSON payload before saving (`nvidia-smi` + `uv --version` for `remote_ssh`; `/_gate/status` + workflows count for `colab_gate`; Splash + unified memory for `local_mac`).
  - `POST /api/nodes/{id}/probe` — probe a saved node and refresh live telemetry.
- **Elastic Colab Gate & VLM Lifecycle**:
  - `GET /api/colab/status` — live Colab gate state, GPU fallback chain, and CU balance.
  - `GET /api/colab/workflows` — discover active profile workflows (MiniMax-H3, Sulphur-3, etc.), accelerator candidates, and VLM state from Colab gate.
  - `POST /api/colab/wake` / `POST /api/colab/stop` — wake or stop the Colab GPU VM (always stop when done to avoid wasting CU).
  - `POST /api/colab/vlm/{action}` — manage the remote Colab VLM (`load`, `unload`, `sleep`, `wake`, or `status`).
- **AI Prompt Enhancer**:
  - `POST /api/prompts/enhance` — body `{ "prompt", "modality": "image"|"video", "target_model", "chat_model", "has_reference_image", "language" }`.
  - Uses a loaded local Splash model (`reasoning_effort: "none"`) with tailored system prompts for `Z-Image-Turbo`, `Wan2.2` (720P 24fps motion + negative prompt), and `MiniMax-H3 / Sulphur-3` (synchronized audio+visual cinematic prompt).
  - Returns `{ "enhanced_prompt", "negative_prompt", "chat_model", "duration_ms" }`.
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
  - Supports official checkpoints (`Tongyi-MAI/Z-Image-Turbo`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers`) as well as custom HuggingFace/ModelScope checkpoints and acceleration LoRAs.
- **Agent-Authored PEP 723 Python Workflow Sandbox**:
  - CLI: `mira run --node wsl [--input FILE ...] script.py [-- args...]`
  - HTTP: `POST /v1/workflows/run` with `{ "name", "script", "args" }`
  - Injected environment: `MIRA_OUT_DIR`, `MIRA_MODEL_CACHE`, `HF_HOME`, `MODELSCOPE_CACHE`, `HF_ENDPOINT`, `UV_CACHE_DIR`.
  - Print `MIRA_PROGRESS {"step": i, "total": n, "pct": p, "phase": "..."}` for live UI progress bars.
  - Process-group teardown runs automatically on completion, timeout, or `POST /api/jobs/<id>/cancel`, releasing 100% of GPU VRAM.

## CLI Quick Reference

```sh
mira status                         # Live multi-node telemetry + model residency
mira diagnose                       # Toolchain & config readiness check
mira run --node wsl my_pipeline.py  # Run PEP 723 CUDA workflow & pull outputs
mira cache                          # Inspect remote SSH/WSL LRU model cache
mira cache --prune                  # Enforce configured cache size limit
```
