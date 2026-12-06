<p align="left">
  <img src="docs/brand/mira-favicon.svg" alt="Mira" width="56" height="56" />
</p>

# Mira

> **Personal Multi-Node, Multimodal Local AI Hub (MIT Open Source)** — A lightweight Rust control plane orchestrating Apple Silicon (LLM / VLM / voice-clone TTS / ASR), ephemeral on-demand CUDA runners (WSL / Linux GPU), and elastic cloud GPUs (Colab), with a built-in workbench and compute ledger.

[简体中文](README.md) · [Architecture Design](docs/design.md) · [Releasing & RC Guide](docs/RELEASING.md) · [Engineering Guidelines](AGENTS.md) · [Security](SECURITY.md)

---

## Philosophy

* **Thin control plane, never reimplement inference engines**: Reuse best-in-class engines (`Splash`, `MLX-Audio`, `Qwen3-ASR`, ephemeral `uv` CUDA runners, and `comfy-colab-kit`) across clean process/HTTP/SSH boundaries.
* **Single-binary Rust core**: Shares the `Rust 2024 + rusqlite (bundled) + clap` engineering DNA of [Lumen](https://github.com/Surfire/Lumen) — low resident footprint, zero Python dependency tangles, zero hot-path tax.
* **Multi-node on-demand orchestration & memory arbitration**:
  * **Local Mac**: Adaptive disk model discovery, `max_hot` LRU residency, instant `POST /v1/memory/release` eviction, and idle weight release;
  * **Ephemeral WSL / CUDA Runner**: Zero permanent server footprint, zero ComfyUI plugin rot — SSH + `uv run` with LRU-capped model cache and an **agent-programmable Python workflow runner** for image and video pipelines;
  * **Elastic Cloud GPU**: On-demand Colab wake, Compute Unit (CU) ledger tracking, and graceful fallback routing.
* **Built-in Multimodal Workbench & Telemetry Ledger**: Chat/VLM tuning, Image & Video Studio, Voice Cloning (with automatic ASR verification), and live cross-node VRAM/power/CU monitoring.

## Quick Start

```sh
cargo build --release --locked
mkdir -p ~/.config/mira
./target/release/mira init-config > ~/.config/mira/mira.toml
./target/release/mira diagnose
./target/release/mira serve              # Open http://127.0.0.1:8003/ for the built-in Workbench
./target/release/mira status             # Live three-node telemetry & model residency
./target/release/mira image "warm ceramic vase in sunlight" -o ./vase.png
./target/release/mira tts "Hello Mira" --verify-asr -o ./hello.wav
./target/release/mira skill install      # Install Mira SKILL.md for Pi / Agents / Claude / Codex
./target/release/mira run --node wsl workflow.py   # Run ephemeral PEP 723 CUDA workflow on WSL
```

## Roadmap

- [x] **Phase 0**: MIT repository scaffold, Rust crate, CI & sanitization gates
- [x] **Phase 1**: Rust daemon (`axum + tokio + rusqlite`), adaptive Splash gateway + Arbiter property tests, isolated Qwen3-TTS / Qwen3-ASR workers (`verify_asr`), embedded Lumen Editorial Web Workbench
- [x] **Phase 2**: Ephemeral WSL CUDA runner (`uv run --script`, ModelScope/HF mirror resolution, LRU cache, Agent workflow sandbox), live `nvidia-smi` telemetry, Image & Video Studio
- [x] **Phase 3**: Elastic Colab ComfyUI/VLM gate & CU ledger, Unified Model Center, native SwiftUI `Mira.app` + `WidgetKit` desktop widgets, multimodal CLI & Agent Skill (`mira image/video/music/tts/asr/chat/skill`), GitHub Actions CI/Release/RC pipeline

## License

[MIT](LICENSE) © 2026 Surfire
