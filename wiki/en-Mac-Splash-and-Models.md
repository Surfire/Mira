> [← Back to Home](Home) · [简体中文版](zh-Mac-Splash-and-Models)

# Mac Splash Engine, Arbiter & Local Audio

On Apple Silicon, Mira acts as a zero-hot-path-tax control plane orchestrating isolated local engines for LLM/VLM serving (`Splash`), voice cloning & transcription (`Qwen3-TTS` / `Qwen3-ASR`), and native MLX music synthesis (`MiniMax-Music3`).

---

## 1. Adaptive Model Discovery & Splash 1.8.2

Instead of maintaining fragile manual model registries, Mira treats your local disk plus each engine's live `/status` endpoint as the single source of truth:

```toml
[llm]
engine = "splash"
splash_bin = "splash"
models_root = "~/models"
hf_cache = "~/.cache/huggingface/hub"
default_model = "incoai/Qwen4-35B-A3B-Splash"
max_hot = 2
idle_release = "10m"
pinned_models = ["incoai/Qwen4-35B-A3B-Splash"]
# Optional Splash 1.8+ explicit overrides (leave commented for hardware- & Splash-adaptive defaults across M1–M5+ and Splash 1.7.x–1.8.x):
# kv_format = "auto"             # Adaptive default: nvfp4 on Qwen4 with Splash 1.8.2+; explicit "int8"|"bf16"|"nvfp4"
# activations = "adaptive"       # Adaptive default: auto (8-bit prefill) on Apple M5+ only; M1–M4 keep Splash default; explicit "auto"|"bf16"
# gpu_share = 100                # Live Energy Mode throttling (50..=100)
# max_concurrent_requests = 4    # Adaptive default: 8 lanes on >=96 GB Macs, 4 otherwise; explicit 1..=8
```

### Discovery & Splash 1.8.2 Acceleration
- Mira automatically scans `models_root`, `~/.cache/huggingface/hub`, and Splash's native `~/Library/Application Support/Splash/models` directory for valid `config.json`, `tokenizer.json`, `tokenizer_config.json`, and non-empty `.safetensors` / `.gguf` weights (covering `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Flint`, and `Inkling-2-Mini`).
- **Official Inco DFlash2 Draft Priority**: For `Qwen4-35B-A3B`, Mira prefers `incoai/Qwen4-35B-A3B-DFlash2` across all HF caches before falling back to `RadixArk/Qwen4-35B-A3B-Dflash2`, alongside **persistent SSD KV caching**; models without a local draft still launch cleanly.
- **Live Energy Mode (`gpu-share`)**: Switch between **100% Full**, **75% Balanced**, and **50% Quiet** via `mira gpu-share`, macOS `Mira.app` Settings, or Web Studio's Model Center—forwarded live to running Splash 1.8+ servers (`POST /v1/gpu-share`) and persisted atomically to `mira.toml`.
- On Apple M5 Max (128 GB unified memory), zero-config adaptive tuning automatically activates `Splash 1.8.2` + `Inco DFlash2` + `nvfp4` KV + `activations=auto` + 8 concurrent lanes—measured at **242–366 tok/s** single-stream, **5,830 tok/s** 4.8K cold prefill, and **707.9 tok/s** aggregate across 8 concurrent code streams (`162 ms` TTFT).

---

## 2. Deterministic `Arbiter` Memory Arbitration

Every local Splash instance is governed by Mira's deterministic `Arbiter` state machine (backed by property tests):

1. **`max_hot` LRU Eviction**: Limits concurrent `Loaded` unpinned models to `max_hot` (default `2`). Loading another model automatically evicts the least-recently-used idle model via `POST /v1/memory/release`.
2. **Persistent `pinned_models`**: Pin any daily-driver model in Web Studio's Model Center; Mira atomically persists `pinned_models` into `mira.toml` so pinned models survive restarts and are immune to LRU and idle eviction.
3. **In-Flight Request Protection**: A model serving active streams is never evicted until all in-flight requests complete.
4. **Idle Reclamation (`idle_release`)**: Accepts human durations (`30s`, `5m`, `10m`, `1h`; `0` disables). Unpinned idle models automatically release their weights after the timeout to keep unified memory free.

---

## 3. Local Voice Cloning (Qwen3-TTS) & ASR Verification (Qwen3-ASR)

Voice workers run in isolated Python virtual environments so ML audio dependencies never collide with other runtimes:

```toml
[voice.tts]
enabled = false                         # Enable after preparing your local Python venv
python_bin = "~/.local/share/mira/venvs/tts/bin/python"
clone_model_dir = "~/models/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
custom_voice_model_dir = "~/models/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
idle_unload = "10m"
default_temperature = 0.78

[voice.asr]
enabled = false                         # Enable after preparing your local Python venv
python_bin = "~/.local/share/mira/venvs/asr/bin/python"
model_id = "~/models/mlx-community/Qwen3-ASR-1.7B-4bit"
idle_unload = "10m"
```

### Multi-Style Voice Cloning & Automatic Diff Check
- Record directly in Web Studio (**Voice → Voice Profiles**, local loopback mic capture) or upload clean 5–15s reference clips to create multi-style voices (`natural`, `warm`, `enthusiastic`, etc.) stored strictly locally under `~/.local/share/mira/voices/`.
- Both TTS and ASR workers pin all MLX calls to a single persistent worker thread with rotating logs under `~/.local/share/mira/logs/voice-{tts,asr}.log`. Synthesize with style selection and `--verify-asr`:
  ```sh
  mira tts "Welcome to Mira local AI hub" --voice narrator --style natural --verify-asr -o ./hello.wav
  ```
- On Apple M5 Max, `Qwen3-TTS` 1.7B 8-bit runs at **RTF ~0.41–0.52**. With `--verify-asr`, `Qwen3-ASR` verifies each candidate automatically, highlights character-level diffs, selects the best verified winner, and applies EBU R128 loudness normalization.

---

## 4. Native Apple Silicon Music Studio (MiniMax-Music3 MLX)

- Generate vocal or instrumental songs locally on Apple Silicon via Web Studio (**Music**) or `mira music` using `MiniMax-Music3` (`8-bit`, `MXFP8`, or `4-bit`).
- Weights download automatically into `~/.cache/mira/mac-mlx` (ModelScope-first mirror resolution).
- Built-in **AI Songwriter** uses your warm local Splash model to expand a one-line idea into cohesive style tags plus structured `[Intro]/[Verse]/[Chorus]/[Bridge]/[Outro]` lyrics.
- Lazy-cached `ffmpeg` export delivers **lossless FLAC** (default), `MP3 320k`, `M4A 256k`, or original `WAV`:
  ```sh
  mira music "warm acoustic indie folk, 94 BPM" --instrumental --duration 30 -o ./folk.flac
  ```

---

**Next Recommended Guide**: [3. Ephemeral WSL CUDA & Elastic Cloud Nodes →](en-WSL-and-Cloud-Nodes)
