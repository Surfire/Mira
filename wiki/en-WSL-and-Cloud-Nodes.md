> [← Back to Home](Home) · [简体中文版](zh-WSL-and-Cloud-Nodes)

# Ephemeral WSL CUDA & Elastic Cloud Nodes

If you have a Windows desktop with WSL2 or a Linux workstation carrying an NVIDIA GPU, Mira orchestrates it as an **ephemeral zero-resident CUDA node**: starts image, video and Python workloads on demand and tears down the temporary process group after `idle_ttl`.

---

## 1. Remote WSL2 / Linux Prerequisites

Only three lightweight prerequisites are needed on the remote host (no permanent background server):

1. **Passwordless SSH**: Configure an SSH alias in `~/.ssh/config` (e.g., `my-wsl-gpu`) and verify `ssh my-wsl-gpu nvidia-smi` succeeds non-interactively.
2. **Install `uv`**:
   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. **Verify NVIDIA GPU Access**: Confirm `nvidia-smi` (or `/usr/lib/wsl/lib/nvidia-smi` on WSL2) reports GPU memory and power cleanly.

---

## 2. Registering the WSL Node in Mira

Add the node interactively via Web Studio (**Nodes & Workflows → Compute Nodes → `+ Add Compute Node`**) with built-in connectivity probing, or edit `~/.config/mira/mira.toml`:

```toml
[nodes.wsl_cuda]
enabled = true
kind = "ssh-ephemeral-cuda"
label = "WSL CUDA GPU"
ssh_host = "my-wsl-gpu"
model_cache_dir = "~/.cache/mira/models"
model_cache_max_gb = 80
idle_ttl = "3m"
hf_endpoint = "https://hf-mirror.com"
default_image_model = "wsl/minimax-h3-image"
default_video_model = "wsl/minimax-h3-video"
```

Verify connectivity from your Mac:
```sh
mira nodes probe wsl_cuda
mira status
```

If a completed job reports `fetch_failed`, restore local write access or connectivity and use `mira jobs fetch <job-id>` while the remote files are still available. Studio also offers **Retry Fetch** in the task drawer. A successful fetch updates workflow history without running the script again.

---

## 3. Ephemeral Idle-TTL ComfyUI-GGUF & MiniMax-H3

Mira runs `MiniMax-H3` workflows inside an **isolated on-demand Idle-TTL ComfyUI-GGUF runtime** on 16 GB+ GPUs while strictly preserving **zero permanent VRAM residency**:

| Model ID | Workload | Defaults & Highlights |
| :--- | :--- | :--- |
| **`wsl/noctq-v4`** | High-fidelity single/multi-character portraits & editing | Qwen-Image-2.1 7B INT8 + Qwen3-VL-8B; 25-step `CFG 3.0` (or ~8.5–18s with 6-step LoRA), auto `int8` KV cache & adaptive multi-ref resolution |
| **`wsl/minimax-h3-image`** | Text-to-image & multi-ref editing | 6-step `1024×1024`, `Q4_K_M` + SageAttention + Plato's Key, native `--char a,b,c` & `<Picture 1..9>` reference tags |
| **`wsl/minimax-h3-video`** | Synced A/V T2V / I2V / continuation | 8-step Turbo, `832×480` 24fps 3s, **native 32 kHz stereo audio**, `--from-last-frame` |
| **`wsl/minimax-h3-ref2v`** | Multi-character consistent video | 4-step Turbo, native `--char a,b` / `<Picture 1..9>` + optional `--ref-audio` anchor |
| **`Tongyi-MAI/Z-Image-Turbo`** | Rapid text-to-image | 8-step `uv` Diffusers pipeline |
| **`Wan-AI/Wan2.2-TI2V-5B-Diffusers`** | 720P high-detail video | 40-step Diffusers with automatic anti-artifact negative prompt |

### Automatic VRAM Release & LRU Disk Cache
- **Process-Group Teardown**: After the last queued job finishes and remains idle for `idle_ttl` (default `3m`)—or immediately when you click **Release** in Overview—Mira tears down the ephemeral process group and re-probes `nvidia-smi`.
- Inspect cache usage under the configured remote node's `model_cache_dir`. Pruning follows the node's `model_cache_max_gb` and protects weights used by active jobs or shared by other entries.
  ```sh
  mira cache           # Inspect remote disk usage
  mira cache --prune   # Prune oldest models above model_cache_max_gb
  ```

---

## 4. Optional: Elastic Cloud GPU Gate (Generic Colab HTTP Gate)

When an occasional job requires higher VRAM than your local desktop GPU, you can optionally point Mira to a local Colab HTTP Gate service:

```toml
[nodes.colab]
enabled = false                         # Disabled by default; opt-in only
kind = "colab-gate"
base_url = "http://127.0.0.1:18788"
fallback_node = "wsl_cuda"
accelerator_order = ["G4", "H100", "A100"]
fallback_timeout_secs = 60
idle_timeout_min = 10
```

### Explicit Opt-In Policy
- **Never wakes silently**: Default `mira image`, `mira video`, and `mira chat` commands stay strictly on local Apple Silicon and WSL nodes.
- Explicit cloud requests can wake the gate. Use `--node colab`, a `colab/...` model, `mira colab wake`, or **Wake** in Web Studio.
- Run `mira colab stop` as soon as you finish to stop billing immediately; idle sessions also auto-stop after `idle_timeout_min`.

---

**Next Recommended Guide**: [4. Multimodal CLI, OpenAI API & Agent Skill →](en-CLI-and-Agent-Skill)
