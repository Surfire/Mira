# Mira Architecture & Design Blueprint (v2.0)

Mira is a personal multi-node, multimodal local AI hub built as a thin, single-binary Rust control plane (`Rust 2024 + tokio + axum + rusqlite + rust-embed`) with an embedded Editorial Web Studio.

## 1. Core Principles (Adapted from Lumen)

1. **Thin Control Plane, Zero Engine Reimplementation**: Delegate execution to best-in-class engines (`Splash` for Apple Silicon LLM/VLM, `MLX-Audio` for Qwen3-TTS voice cloning, `Qwen3-ASR` for transcription/verification, ephemeral `uv` CUDA scripts on remote WSL/Linux GPUs, and an optional external OpenAI/ComfyUI-compatible Colab HTTP Gate bridge for elastic Colab GPUs).
2. **Zero Hot-Path Tax**: Streaming LLM/VLM requests flow directly with zero per-request disk walks or extra subprocess overhead.
3. **Single Source of Truth**: Disk + live engine `/status` govern model residency; bundled SQLite (`mira.db`) governs job history and compute telemetry.
4. **Strict Separation of Open-Source Code & Private Runtime State**: All personal paths, SSH hostnames, API keys, voice references, and generated media live strictly under `~/.config/mira/` and `~/.local/share/mira/`.

## 2. Three-Node Compute Topology

- **Node A (Local Apple Silicon Mac)**: Adaptive Splash LLM/VLM (`pinned` / `max_hot=2` LRU / `POST /v1/memory/release` / `--idle-release 10m`) + isolated lightweight Python workers for Qwen3-TTS voice cloning (with optional `verify_asr` round-trip check) and Qwen3-ASR transcription.
- **Node B (Ephemeral WSL / Linux CUDA GPU)**: Zero permanent ComfyUI or resident server footprint. On-demand SSH + `uv run` execution with:
  - Shared LRU-capped disk model cache (`~/.cache/mira/models`);
  - Short warm window (`--idle-ttl 3m`) for batch runs, then complete process teardown releasing 100% VRAM;
  - **Agent-authored workflow sandbox** (`POST /v1/workflows/run` / `mira run --node wsl script.py`) supporting PEP 723 inline dependencies, live SSE logs, live `nvidia-smi` telemetry, and automatic artifact retrieval.
- **Node C (Elastic Cloud GPU / Colab)**: Integrates with an optional external Colab HTTP Gate bridge (compatible with any OpenAI/ComfyUI Colab bridge implementing `/_gate/*` + `/v1/*`) for wake/sleep lifecycle, Compute Unit (CU) budget tracking, and graceful fallback routing when high-VRAM GPUs are unavailable.

## 3. Compute Telemetry & SQLite Ledger

- **Live SSE Telemetry**: Mac unified memory/thermal/Splash tok/s & DFlash2 acceptance, WSL `nvidia-smi` VRAM/power/temperature during active runs, and Colab GPU/CU budget state.
- **Per-Job Ledger (`mira.db`)**: Tracks modality, node, model/workflow, latency/TTFT, tokens/steps, peak VRAM, GPU-seconds, estimated CU, and output artifact paths.

## 4. Embedded Multimodal Workbench (`Lumen` Editorial Tokens)

Six integrated views compiled into the Rust binary via `rust-embed` (Light `#F5F2ED/#FAF8F5/#FFFFFF/#C47B29`, Dark `#161618/#1C1C1F/#232327/#E09843`, `zh-CN` / `en-US` i18n):
1. **Overview**: Three-node live telemetry, active jobs, Pin/Release/Wake controls.
2. **Chat & VLM**: Streaming chat + vision + live TTFT / tok/s / side-by-side model benchmarking.
3. **Image Studio**: Multi-node profile routing, live step/VRAM progress, local gallery.
4. **Video Studio**: Async job queue, Colab wake/fallback handling, inline playback.
5. **Voice Studio**: Reference-audio voice cloning, batch synthesis, loudness normalization, automatic ASR omission/misread verification, and drag-and-drop ASR transcription.
6. **Models & Workflows**: Adaptive local model management, WSL LRU cache cleanup, and replayable Agent workflow history.

## 5. Phased Roadmap

- **Phase 0**: Clean MIT repository scaffold, Rust crate, CI, i18n & sanitization checks.
- **Phase 1**: Rust daemon (`axum + tokio + rusqlite`), adaptive Splash gateway, Qwen3-TTS + Qwen3-ASR workers, Web Workbench v1.
- **Phase 2**: Ephemeral WSL CUDA runner (`uv` + LRU cache + Agent workflow sandbox), `nvidia-smi` telemetry, Image/Video Studio.
- **Phase 3**: Colab gate integration + CU ledger, `mira mcp` + Agent Skills, optional thin SwiftUI `MenuBarExtra` shell (`Mira.app`).
