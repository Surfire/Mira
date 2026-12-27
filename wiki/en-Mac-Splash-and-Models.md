> [← Back to Home](Home) · [简体中文版](zh-Mac-Splash-and-Models)

# Mac Splash Engine, Arbiter & Local Audio

On Apple Silicon, Mira acts as a zero-hot-path-tax control plane orchestrating isolated local engines for LLM/VLM serving (`Splash`), voice cloning & transcription (`Qwen3-TTS` / `Qwen3-ASR`), and native MLX music synthesis (`MiniMax-Music3`).

---

## 1. Adaptive Model Discovery & Splash 1.9.0–1.9.2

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
# Optional Splash 1.8+ / 1.9.2 explicit overrides (leave commented for hardware- & Splash-adaptive defaults across M1–M5+ and Splash 1.7.x–1.9.2):
# kv_format = "auto"             # Adaptive default: nvfp4 on Qwen4, q4_gs32_zpf16 on Muse Glimmer (1.9.1+); explicit "int8"|"bf16"|"nvfp4"|"q4_gs32_zpf16"
# activations = "adaptive"       # Adaptive default: auto on Apple M5+ (preserving bf16 on Inkling-2); M1–M4 keep Splash default; explicit "auto"|"bf16"
# gpu_share = 100                # Live Energy Mode throttling (50..=100)
# max_concurrent_requests = 4    # Adaptive default: 4 lanes on >=96 GB Macs; explicit 1..=64 on Splash 1.9+
# max_memory = "44G"             # Optional override; adaptive by host unified memory when omitted
# max_context = "auto"           # Optional override; defaults to model native context window
# persistent_cache = true        # Keep --persistent-cache on by default; set false to avoid writing unencrypted splash-replies / prefix tokens to SSD
```

### Discovery, Native GGUF & Splash 1.9.2 Acceleration
- Mira automatically scans `models_root`, `~/.cache/huggingface/hub`, and Splash's native `~/Library/Application Support/Splash/models` directory for both **MLX checkpoints** and **native GGUF v3 weights** (by real architecture metadata, never filename alone), covering **`Qwen4-35B-A3B`**, **`Muse-Glimmer-1.5-30B`** (official QAT `INT4-Q4_K`, community abliterated/quantized GGUF, and MLX), **`Qwen3.8-Flash-Next`**, **`Qwen3.8-27B`**, **`Qwen3.6-35B-A3B`**, **`Qwen3.5-122B-A10B`**, **`Flint`**, and **`Inkling-2-Mini`**.
- **Zero-Copy GGUF Assembly & Completeness Guards**: GGUF targets pass directly to Splash via `--model-dir <target.gguf>`, `--mmproj <projector.gguf>`, and `--draft-model <assistant-dir>` without fabricating `config.json`/`tokenizer.json` or duplicating weights. Companion `mmproj-*`, `dflash-*`, `mtp-*`, `imatrix*`, and `DFlash2DraftModel` directories are never listed as standalone chat models; incomplete split shards, sidecar temp files (`.aria2`/`.part`), and preallocated sparse downloads (`SEEK_HOLE`) are skipped until complete. When a vision-capable GGUF lacks a compatible `mmproj` (e.g., text-only community weights), it remains usable for text and the Model Center honestly labels it `Text only · no mmproj`.
- **Per-Family `reasoning_effort` & Official DFlash2 Drafts**: `Qwen4-35B-A3B` prefers `incoai/Qwen4-35B-A3B-DFlash2` (falling back to `RadixArk`) and defaults omitted `reasoning_effort` to `"none"`; **`Muse-Glimmer-1.5-30B`** pairs local or cached BF16 `meta-models/Muse-Glimmer-1.5-30B-assistant` drafts, exposes official tiers `low`/`medium`/`high`/`xhigh` (defaulting omitted requests to `"low"`, never mislabeling `low` as "thinking off"), and supports native `image_url`, `video_url`, `tool_calls`, and `json_schema` structured outputs via Splash.
- **Live Energy Mode (`gpu-share`)**: Switch between **100% Full**, **75% Balanced**, and **50% Quiet** via `mira gpu-share`, macOS `Mira.app` Settings, or Web Studio's Model Center—forwarded live to running Splash 1.8+ servers (`POST /v1/gpu-share`) and persisted atomically to `mira.toml`.
- Model Center separates registration, in-place import, and confirmed file downloads. Check the source, revision and file selection in the download preview. Use pause or resume when the transfer supports it. File deletion requires a reviewed plan. Use `mira models test` for quick, scenario, or standard evaluation and `mira models compare` for models on the same node.
- `mira gpu-share` displays the observed Splash share when available. If engines disagree, it reports a mixed state and the target. `mira gpu-share 75` applies and saves a 75% target. Check the result before treating the target as applied to every engine.
- The [candidate measurements](https://github.com/Surfire/Mira/blob/main/README.en.md#measured-benchmarks) describe the eight-client run on warmed Splash 1.9.1 and Qwen4-35B-A3B-Splash.

### Comparing throughput across restarts

Check the effective share with `mira gpu-share`. Time model loading through the first response separately. Warm up the same model with a fixed set of requests, then alternate runs with matching prompts, output lengths, concurrency and cache reuse. Report p95 time to first nonempty text and total completion tokens divided by elapsed wall time.

When results vary, compare counter deltas from the local Splash `/status` endpoint within each process. Look at `gpu_share.paused_ms`, `model_timing.decode.total_gpu_ms`, `scheduler.decode_batches`, `metrics.accepted_draft_tokens`, `metrics.drafted_tokens` and `cache.reused_tokens`. Counters reset at restart. Record unrelated requests, memory pressure and thermal state so that shared load and differences in draft acceptance are visible.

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
- With `--verify-asr`, `Qwen3-ASR` verifies each candidate automatically, highlights character-level diffs, selects the best verified winner, and applies EBU R128 loudness normalization.

### Batch and Streaming Transcription

`mira asr <FILE> --language English --srt -o ./transcript.srt` runs batch transcription through local Qwen3-ASR. The CLI language hint defaults to `Chinese`. For streaming, use the Voice workbench or connect to `/v1/audio/transcriptions/stream` with Bearer authentication. Set the streaming backend with `[voice.asr].streaming_backend`, which defaults to `auto`. With a configured SenseVoice model, streaming can run on the CPU through Sherpa-ONNX. Batch requests continue to use Qwen3-ASR.

Automatic endpointing splits continuous speech as it approaches 60 seconds and returns a `final` event for each segment. In manual mode, send `eos` before each segment reaches 60 seconds. Exceeding that limit returns `utterance_too_long`. Use batch transcription for long recordings.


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
