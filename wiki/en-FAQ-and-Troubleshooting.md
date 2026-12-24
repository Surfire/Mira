> [← Back to Home](Home) · [简体中文版](zh-FAQ-and-Troubleshooting)

# FAQ, Troubleshooting & Security

Common solutions for installation, model discovery, WSL VRAM reclamation, local audio tooling, and privacy verification.

---

## 1. First Launch & Access

### Q1: macOS Gatekeeper says `Mira.app` cannot be verified or is damaged
Community releases are ad-hoc signed rather than notarized with a paid Apple Developer ID. Clear the quarantine flag once in Terminal:
```sh
xattr -dr com.apple.quarantine /Applications/Mira.app
```

### Q2: Requests to `/v1/*` return `401 Unauthorized`
- Check `[server].api_key` in `~/.config/mira/mira.toml`.
- OpenAI SDKs and HTTP clients must send `Authorization: Bearer <api_key>`.
- Inside Web Studio, click the gear icon in the bottom-left sidebar to update the stored Bearer token.

### Q3: Port `8003` is already in use
Identify what is listening. If a Mira gateway is already running, use it or stop it first. A port override on the same configuration still shares the job ledger. For two gateways, use separate configuration files and ports, and give the second configuration its own `[storage].ledger_db`. If another application holds the port, change `[server].port` before starting Mira.


---

## 2. Local Mac Models & Splash

### Q4: I downloaded a model, why doesn't `mira models list` show it?
Adaptive discovery (`src/discovery.rs`) verifies runnable Splash layouts:
1. The model directory resides under `[llm].models_root` (default `~/models`), `~/.cache/huggingface/hub`, or Splash's native `~/Library/Application Support/Splash/models`.
2. It contains `config.json`, `tokenizer.json`, `tokenizer_config.json`, and non-empty `.safetensors` or `.gguf` weights.
3. For optional DFlash2 speculative decoding, place the matching draft snapshot under `[llm].hf_cache` (default `~/.cache/huggingface/hub`); models without a local draft are still discovered and runnable.
4. Run `mira diagnose --json` to inspect exact skip reasons for any ignored directory.

### Q5: Unified memory looks high or Mac fans are noisy—how do I tune it?
- **Live quiet / power-saving mode (Splash 1.8+)**: Run `mira gpu-share 75` (Balanced) or `mira gpu-share 50` (Quiet), or toggle Energy Mode in `Mira.app` Settings / Web Studio Model Center without restarting the model.
- **Instant weight eviction**: In Web Studio (**Nodes & Workflows → Model Center**), click **Release** on any loaded model (invokes `POST /v1/memory/release` for instant weight eviction).
- Lower `max_hot = 1` or shorten `idle_release = "5m"` in `mira.toml`, keeping only your daily-driver model in `pinned_models`; for Qwen4, set `kv_format = "nvfp4"` for 1.71× KV capacity.
- In the **Voice** tab, click **Unload Voice** to immediately release TTS/ASR memory. Inspect `~/.local/share/mira/logs/voice-tts.log` and `voice-asr.log` for worker diagnostics.

---

## 3. WSL CUDA & VRAM Reclamation

### Q6: `mira nodes probe wsl_cuda` fails
1. Test non-interactive SSH directly from your Mac:
   ```sh
   ssh -o BatchMode=yes <ssh_host> "nvidia-smi --query-gpu=name --format=csv,noheader && uv --version"
   ```
2. If SSH prompts for a password, configure key-based login (`ssh-copy-id`).
3. If `uv` is not found in non-interactive shells, ensure `~/.local/bin` is on the remote `PATH` or set `uv_bin` explicitly under `[nodes.wsl_cuda]`.

### Q7: Why does WSL VRAM stay warm briefly after a job finishes?
- The temporary ComfyUI-GGUF runtime stays warm until `idle_ttl` expires (default `3m`), then releases its allocations. Other processes can still hold VRAM.
- Need the GPU immediately for gaming or another workload? Click **Release** on the WSL card in Overview to tear down the process group right away.

---

## 4. Audio, Video & Ledger Maintenance

### Q8: FLAC music export or `--from-last-frame` video chaining reports missing `ffmpeg`
Install `ffmpeg` via Homebrew:
```sh
brew install ffmpeg
```

### Q9: Will `mira.db` grow unbounded over months of operation?
No. Mira's background ledger writer automatically prunes high-frequency telemetry samples older than 72 hours and runs `PRAGMA wal_checkpoint(PASSIVE)` every 200 samples.

---

## 5. Security & Privacy Checklist

Studio chat history is stored in the gateway's SQLite ledger. Anyone authorized to access the gateway can read that history. Share the API key carefully and keep ledger backups private.

1. **Keep personal state outside Git**: `~/.config/mira/mira.toml`, `~/.local/share/mira/mira.db`, and `~/.local/share/mira/voices/` stay strictly under your local home directory.
2. **Run the sanitization gate before every PR**:
   ```sh
   python3 -B scripts/check-sanitized.py
   ```
3. **Report vulnerabilities privately**: Use [GitHub Security Advisories](https://github.com/Surfire/Mira/security/advisories/new) instead of public issues.

---

**Back**: [← Wiki Home](Home)
