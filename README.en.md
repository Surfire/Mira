# Mira

> **Personal Multi-Node, Multimodal Local AI Hub (MIT Open Source)** — A lightweight Rust control plane orchestrating Apple Silicon (LLM / VLM / voice-clone TTS / ASR), ephemeral on-demand CUDA runners (WSL / Linux GPU), and elastic cloud GPUs (Colab), with a built-in workbench and compute ledger.

[简体中文](README.md) · [Architecture Design](docs/design.md) · [Engineering Guidelines](AGENTS.md) · [Security](SECURITY.md)

---

## Philosophy

* **Thin control plane, never reimplement inference engines**: Reuse best-in-class engines (`Splash`, `MLX-Audio`, `Qwen3-ASR`, ephemeral `uv` CUDA runners, and `comfy-colab-kit`) across clean process/HTTP/SSH boundaries.
* **Single-binary Rust core**: Shares the `Rust 2024 + rusqlite (bundled) + clap` engineering DNA of [Lumen](https://github.com/Surfire/Lumen) — low resident footprint, zero Python dependency tangles, zero hot-path tax.
* **Multi-node on-demand orchestration & memory arbitration**:
  * **Local Mac**: Adaptive disk model discovery, `max_hot` LRU residency, instant `POST /v1/memory/release` eviction, and idle weight release;
  * **Ephemeral WSL / CUDA Runner**: Zero permanent server footprint, zero ComfyUI plugin rot — SSH + `uv run` with LRU-capped model cache and an **agent-programmable Python workflow runner** for image and video pipelines;
  * **Elastic Cloud GPU**: On-demand Colab wake, Compute Unit (CU) ledger tracking, and graceful fallback routing.
* **Built-in Multimodal Workbench & Telemetry Ledger**: Chat/VLM tuning, Image & Video Studio, Voice Cloning (with automatic ASR verification), and live cross-node VRAM/power/CU monitoring.

## Quick Start (Phase 0 Skeleton)

```sh
cargo test --locked
cargo run -- init-config > ~/.config/mira/mira.toml
cargo run -- diagnose
```

## License

[MIT](LICENSE) © 2026 Surfire
