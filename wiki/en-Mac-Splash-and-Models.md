> [← Back to Home](Home) · [简体中文版](zh-Mac-Splash-and-Models)

# Mac Splash Engine, Arbiter & Local Audio

On Apple Silicon, Mira acts as a zero-hot-path-tax control plane orchestrating isolated local engines for LLM/VLM serving (`Splash`), voice cloning & transcription (`Qwen3-TTS` / `Qwen3-ASR`), and native MLX music synthesis (`MiniMax-Music3`).

---

## 1. Adaptive Model Discovery & Splash 1.7.8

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
```

### How Discovery Works
- Mira automatically scans `models_root`, `~/.cache/huggingface/hub`, and Splash 1.7.8's native `~/Library/Application Support/Splash/models` directory for valid `config.json`, `tokenizer.json`, `tokenizer_config.json`, and non-empty `.safetensors` / `.gguf` weights.
- When a matching **DFlash2 speculative draft snapshot** is present in `hf_cache` (e.g., `Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`), Mira attaches it automatically alongside `--activations auto --weights auto` and **persistent SSD KV caching**; models without a local draft still launch cleanly without being skipped.
- On Apple M5 Max (128 GB unified memory), `Qwen4-35B-A3B-4bit` + `DFlash2` achieves **~234–285 tok/s** average decode, **~2,238–3,264 tok/s** prefill, **31–72 ms** p50 TTFT, **1M native context**, and **96.7%** multi-turn KV cache reuse.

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
default_temperature = 0.55

[voice.asr]
enabled = false                         # Enable after preparing your local Python venv
python_bin = "~/.local/share/mira/venvs/asr/bin/python"
model_id = "~/models/mlx-community/Qwen3-ASR-1.7B-4bit"
idle_unload = "10m"
```

### Voice Cloning & Automatic Diff Check
- Place clean 5–15s reference audio clips (`.wav` + matching transcript `.txt`) in `~/.local/share/mira/voices/` (strictly local, never committed or uploaded).
- Select the voice in Web Studio or via CLI with `--verify-asr`:
  ```sh
  mira tts "Welcome to Mira local AI hub" --voice narrator --verify-asr -o ./hello.wav
  ```
- On Apple M5 Max, `Qwen3-TTS` 1.7B 8-bit runs at **RTF ~0.52** (~2× faster than real time). When `--verify-asr` is enabled, `Qwen3-ASR` automatically verifies the output and highlights any character-level discrepancies alongside EBU R128 loudness normalization.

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
