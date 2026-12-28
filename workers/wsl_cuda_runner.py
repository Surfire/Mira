#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5.0",
#   "torchao>=0.10.0",
#   "diffusers>=0.36.0",
#   "transformers>=4.49.0",
#   "accelerate>=1.3.0",
#   "safetensors>=0.4.5",
#   "sentencepiece>=0.2.0",
#   "protobuf>=4.25.0",
#   "pillow>=10.4.0",
#   "imageio>=2.36.0",
#   "imageio-ffmpeg>=0.5.1",
#   "peft>=0.14.0",
#   "modelscope>=1.22.0",
#   "ftfy>=6.2.0",
# ]
# ///
"""Ephemeral & Warm Idle-TTL CUDA Runner executed on-demand over SSH via `uv run --script`.

Two execution modes:
1. Warm Idle-TTL Server (`--serve --port 18091 --idle-ttl 180`):
   - Keeps the active FP8/INT8-quantized DiT transformer resident in VRAM across
     consecutive image/video generations so follow-up runs start in <0.2s instead
     of paying ~25s of cold Python/CUDA/safetensors load every time.
   - Quantizes heavy transformers with torchao FP8/INT8 on <=18GB GPUs to eliminate
     Windows/WSL2 WDDM Shared Memory spill (4x-6x faster on RTX 4070 Ti Super!).
   - Automatically unloads and exits after `--idle-ttl` seconds (or `POST /shutdown`)
     so idle WSL retains 0 processes and 0 extra VRAM.
2. One-shot CLI mode (`--task image|video ...`): backward-compatible standalone run.
"""

from __future__ import annotations

import argparse
import base64
import gc
import inspect
import io
import json
import math
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Zero-weight linear latent-to-RGB projection matrices (4-ch SD/SDXL & 16-ch Flux/Z-Image/Wan).
_LATENT_RGB_FACTORS_4 = (
    (0.298, 0.207, 0.208),
    (0.187, 0.286, 0.173),
    (-0.158, 0.189, 0.264),
    (-0.184, -0.271, -0.473),
)

_LATENT_RGB_FACTORS_16 = (
    (-0.0346, 0.0244, 0.0681),
    (0.0034, 0.0210, 0.0687),
    (0.0275, -0.0668, -0.0433),
    (-0.0174, 0.0160, 0.0617),
    (0.0859, 0.0721, 0.0329),
    (0.0004, 0.0383, 0.0115),
    (0.0405, 0.0861, 0.0915),
    (-0.0236, -0.0185, -0.0259),
    (-0.0245, 0.0250, 0.1180),
    (0.1008, 0.0755, -0.0421),
    (-0.0515, 0.0201, 0.0011),
    (0.0428, -0.0012, -0.0036),
    (0.0817, 0.0765, 0.0749),
    (-0.1264, -0.0522, -0.1102),
    (-0.0280, -0.0881, -0.0499),
    (-0.1262, -0.0982, -0.0778),
)


def encode_latent_preview_data_url(
    latents: Any,
    width: int = 0,
    height: int = 0,
    max_edge: int = 256,
    max_bytes: int = 10_000,
) -> str | None:
    """Convert a diffusion latent tensor into a tiny (<10KB, <=256px) JPEG data URL.
    Strictly best-effort: never raises so preview errors can never fail generation."""
    try:
        if latents is None:
            return None
        import numpy as np
        from PIL import Image

        arr = latents.detach().float().cpu().numpy() if hasattr(latents, "detach") else np.asarray(latents, dtype=np.float32)
        if arr.ndim == 5:
            # (B, C, T, H, W) -> first frame (C, H, W)
            arr = arr[0, :, 0, :, :]
        elif arr.ndim == 4:
            # (B, C, H, W) -> (C, H, W)
            arr = arr[0]
        elif arr.ndim == 3:
            # Could be (C, H, W) or packed sequence (B, Seq, C)
            if arr.shape[0] <= 32 and arr.shape[1] >= 8 and arr.shape[2] >= 8:
                pass  # already (C, H, W)
            else:
                seq_arr = arr[0]  # (Seq, C)
                seq_len, ch = seq_arr.shape
                if seq_len <= 0 or ch <= 0:
                    return None
                if width > 0 and height > 0:
                    ratio = float(width) / float(height)
                    w_lat = max(1, int(round(math.sqrt(seq_len * ratio))))
                    h_lat = max(1, seq_len // w_lat)
                    if w_lat * h_lat != seq_len:
                        side = int(math.isqrt(seq_len))
                        w_lat, h_lat = side, side
                else:
                    side = int(math.isqrt(seq_len))
                    w_lat, h_lat = side, side
                if w_lat * h_lat == 0:
                    return None
                arr = seq_arr[: w_lat * h_lat].reshape(h_lat, w_lat, ch).transpose(2, 0, 1)
        else:
            return None

        if arr.ndim != 3 or arr.shape[1] < 2 or arr.shape[2] < 2:
            return None

        ch = arr.shape[0]
        if ch == 16:
            factors = np.asarray(_LATENT_RGB_FACTORS_16, dtype=np.float32)
            rgb = np.einsum("chw,cd->hwd", arr, factors)
        elif ch == 4:
            factors = np.asarray(_LATENT_RGB_FACTORS_4, dtype=np.float32)
            rgb = np.einsum("chw,cd->hwd", arr, factors)
        elif ch >= 3:
            rgb = arr[:3].transpose(1, 2, 0)
        else:
            rgb = np.repeat(arr[:1].transpose(1, 2, 0), 3, axis=2)

        rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=-1.0)
        lo, hi = np.percentile(rgb, (2.0, 98.0))
        span = float(hi - lo)
        if span < 1e-5:
            lo = float(rgb.min())
            hi = float(rgb.max())
            span = float(hi - lo)
        if span < 1e-5:
            rgb_u8 = np.full(rgb.shape, 128, dtype=np.uint8)
        else:
            norm = np.clip((rgb - lo) / span, 0.0, 1.0)
            rgb_u8 = (norm * 255.0).astype(np.uint8)

        img = Image.fromarray(rgb_u8, mode="RGB")
        # Gently resize to <= max_edge while preserving aspect ratio
        if max(img.width, img.height) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        elif max(img.width, img.height) < 128:
            scale = min(2.0, float(max_edge) / float(max(img.width, img.height)))
            img = img.resize(
                (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
                Image.Resampling.BILINEAR,
            )

        for quality, edge in ((68, max_edge), (48, min(max_edge, 192)), (36, 128)):
            cur = img
            if max(cur.width, cur.height) > edge:
                cur = img.copy()
                cur.thumbnail((edge, edge), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            cur.save(buf, format="JPEG", quality=quality, optimize=True)
            jpeg_bytes = buf.getvalue()
            if len(jpeg_bytes) <= max_bytes or quality == 36:
                b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                return f"data:image/jpeg;base64,{b64}"
        return None
    except Exception:
        return None

WAN_DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, artwork, "
    "painting, picture, still, overall gray, worst quality, low quality, JPEG compression residue, "
    "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "morphing limbs, fused fingers, still picture, cluttered background, three legs, walking backwards"
)

EmitFn = Callable[[str], None]


def default_emit(line: str) -> None:
    print(line, flush=True)


def emit_progress(step: int, total: int, phase: str, emit: EmitFn = default_emit) -> None:
    pct = round((step / total) * 100.0, 1) if total > 0 else 0.0
    emit(
        f"MIRA_PROGRESS {json.dumps({'step': step, 'total': total, 'pct': pct, 'phase': phase}, ensure_ascii=False)}"
    )


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.parent / f".tmp-{path.name}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fp:
            fp.write(content)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_model_source(model_id: str, emit: EmitFn = default_emit) -> tuple[str, bool]:
    """Resolve local path or download via ModelScope CDN first, falling back to HF.
    Returns (resolved_path_or_repo, downloaded_new)."""
    local = Path(os.path.expanduser(model_id))
    if local.exists():
        return str(local), False

    explicit_ms = model_id.startswith("modelscope:")
    repo_id = model_id.removeprefix("modelscope:").removeprefix("hf:")
    prefer_ms = explicit_ms or os.environ.get("MIRA_PREFER_MODELSCOPE", "1") == "1"

    if prefer_ms and "/" in repo_id:
        ms_cache = Path(
            os.environ.get(
                "MODELSCOPE_CACHE",
                os.path.expanduser("~/.cache/mira/models/modelscope"),
            )
        )
        cached_direct = ms_cache / "models" / repo_id
        if cached_direct.is_dir() and (cached_direct / "model_index.json").is_file():
            emit(f"[mira-cuda] using cached ModelScope checkpoint: {cached_direct}")
            return str(cached_direct), False

        probe_url = f"https://www.modelscope.cn/api/v1/models/{repo_id}"
        available_on_ms = explicit_ms
        if not available_on_ms:
            try:
                req = urllib.request.Request(probe_url, headers={"User-Agent": "Mira/0.1"})
                with urllib.request.urlopen(req, timeout=6) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                        available_on_ms = data.get("Code") == 200
            except Exception:
                available_on_ms = False

        if available_on_ms:
            try:
                from modelscope import snapshot_download

                emit_progress(0, 100, f"downloading {repo_id} via ModelScope", emit)
                emit(f"[mira-cuda] resolving {repo_id} via ModelScope domestic mirror...")
                t0 = time.monotonic()
                local_dir = snapshot_download(
                    repo_id,
                    cache_dir=str(ms_cache),
                    ignore_file_pattern=["*.pdf", "*.md", "assets/*"],
                )
                emit(f"[mira-cuda] ModelScope ready in {time.monotonic() - t0:.1f}s -> {local_dir}")
                return str(local_dir), True
            except Exception as exc:
                emit(f"[mira-cuda] ModelScope download fallback to HF_ENDPOINT: {exc}")

    return repo_id, False


def quantize_transformer_for_16gb(pipe: Any, quant_mode: str, emit: EmitFn) -> bool:
    """Apply FP8/INT8 weight-only quantization to transformer on <=18GB GPUs to eliminate
    WSL2/Windows WDDM Shared Memory spill and unlock full Ada Lovelace Tensor Core speed."""
    if quant_mode == "none":
        return False
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if quant_mode == "auto" and total_vram_gb > 18.0:
        return False

    target = getattr(pipe, "transformer", None)
    if target is None:
        return False

    try:
        from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

        t0 = time.monotonic()
        major, minor = torch.cuda.get_device_capability(0)
        use_fp8 = quant_mode == "fp8" or (quant_mode == "auto" and (major, minor) >= (8, 9))
        cfg = Float8WeightOnlyConfig() if use_fp8 else Int8WeightOnlyConfig()
        label = "FP8" if use_fp8 else "INT8"
        # Quantize directly on CUDA (sub-2s vs ~28s on CPU), then release back to CPU for offload hook
        target.to("cuda")
        quantize_(target, cfg)
        target.to("cpu")
        torch.cuda.empty_cache()
        emit(f"[mira-cuda] quantized transformer to {label} on CUDA in {time.monotonic() - t0:.2f}s (zero WDDM spill)")
        return True
    except Exception as exc:
        emit(f"[mira-cuda] torchao quantization skipped ({exc}); using bf16")
        return False


def configure_vram_strategy(pipe: Any, quantized: bool, offload: str, emit: EmitFn) -> None:
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if offload == "group" and hasattr(pipe, "enable_group_offload"):
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=2,
            use_stream=True,
        )
    elif offload == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
    elif total_vram_gb <= 20.0 and hasattr(pipe, "enable_model_cpu_offload"):
        # With FP8/INT8 transformer (~5-6GB), model_cpu_offload moves text_encoder off GPU
        # and runs transformer 100% natively in VRAM with 6-8GB headroom (zero PCIe thrashing!).
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    emit(f"[mira-cuda] VRAM strategy ready (total={total_vram_gb:.1f}GB, quantized={quantized}, offload={offload})")


def _resolve_local_lora_file(lora: str) -> Path | None:
    direct = Path(os.path.expanduser(lora))
    if direct.is_file():
        return direct
    if "\x00" in lora or lora.startswith("/") or ".." in Path(lora).parts:
        return None
    comfy_loras = Path(os.path.expanduser("~/.cache/mira/comfyui-h3/ComfyUI/models/loras"))
    for cand in (comfy_loras / lora, comfy_loras / f"{lora}.safetensors"):
        try:
            resolved = cand.resolve()
            if resolved.is_file() and comfy_loras.resolve() in resolved.parents:
                return resolved
        except OSError:
            continue
    return None


def _parse_diffusers_loras(req: dict[str, Any]) -> list[tuple[str, float]]:
    default_scale = float(req.get("lora_scale", 1.0))
    structured = req.get("loras")
    out: list[tuple[str, float]] = []
    if isinstance(structured, list) and structured:
        for item in structured[:3]:
            if isinstance(item, dict) and str(item.get("name") or "").strip():
                sc = float(item["scale"]) if item.get("scale") is not None else default_scale
                out.append((str(item["name"]).strip(), round(max(-2.0, min(2.0, sc)), 3)))
        if out:
            return out
    legacy = str(req.get("lora") or "").strip()
    if not legacy:
        return []
    for part in legacy.split(",")[:3]:
        tok = part.strip()
        if not tok:
            continue
        sc = default_scale
        if ":" in tok:
            head, tail = tok.rsplit(":", 1)
            try:
                sc = float(tail.strip())
                tok = head.strip()
            except ValueError:
                pass
        if tok:
            out.append((tok, round(max(-2.0, min(2.0, sc)), 3)))
    return out


def load_lora_if_requested(pipe: Any, loras: list[tuple[str, float]], emit: EmitFn) -> None:
    if not loras:
        return
    for idx, (lora, lora_scale) in enumerate(loras):
        emit(f"[mira-cuda] loading LoRA #{idx + 1}: {lora} (scale={lora_scale})")
        lora_path = _resolve_local_lora_file(lora)
        adapter_name = f"mira_lora_{idx}"
        if lora_path is not None:
            pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name, adapter_name=adapter_name)
        else:
            resolved, _ = resolve_model_source(lora, emit)
            pipe.load_lora_weights(resolved, adapter_name=adapter_name)
    if len(loras) > 1 and hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(
                [f"mira_lora_{i}" for i in range(len(loras))],
                adapter_weights=[sc for _, sc in loras],
            )
        except Exception:
            pass
    if hasattr(pipe, "fuse_lora"):
        try:
            pipe.fuse_lora(lora_scale=loras[0][1] if len(loras) == 1 else 1.0)
        except Exception:
            pass


class WarmCudaEngine:
    """Holds at most one hot pipeline in VRAM and auto-exits after `idle_ttl` seconds."""

    def __init__(self, idle_ttl: int) -> None:
        self.idle_ttl = max(0, idle_ttl)
        self._lock = threading.Lock()
        self._pipe: Any = None
        self._key: tuple[str, str, str, float, str] | None = None
        self._last_used = time.monotonic()
        self._busy = False
        self._shutdown_cb: Callable[[], None] | None = None

    def attach_shutdown(self, cb: Callable[[], None]) -> None:
        self._shutdown_cb = cb
        if self.idle_ttl > 0:
            t = threading.Thread(target=self._idle_watchdog, daemon=True)
            t.start()

    def _idle_watchdog(self) -> None:
        while True:
            time.sleep(5)
            should_exit = False
            with self._lock:
                if not self._busy and (time.monotonic() - self._last_used) >= self.idle_ttl:
                    self._unload_locked()
                    should_exit = True
            if should_exit:
                print(f"[mira-cuda] idle for {self.idle_ttl}s; exiting warm worker to free 100% VRAM", flush=True)
                if self._shutdown_cb:
                    self._shutdown_cb()
                os._exit(0)

    def _unload_locked(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            self._key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def status(self, touch: bool = False) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            idle_for = round(now - self._last_used, 1)
            if touch:
                self._last_used = now
            remaining = (
                max(0.0, round(self.idle_ttl - (0.0 if touch else idle_for), 1))
                if self.idle_ttl > 0
                else 0.0
            )
            return {
                "ok": True,
                "busy": self._busy,
                "loaded_task": self._key[0] if self._key else None,
                "loaded_model": self._key[1] if self._key else None,
                "idle_secs": 0.0 if touch else idle_for,
                "ttl_remaining_secs": remaining,
                "idle_ttl_secs": self.idle_ttl,
            }

    def _ensure_pipeline_locked(
        self,
        task: str,
        model_id: str,
        loras: list[tuple[str, float]],
        quant_mode: str,
        offload: str,
        input_image: str,
        emit: EmitFn,
    ) -> tuple[Any, float, bool]:
        lora_key = "|".join(f"{n}:{s:.3f}" for n, s in loras)
        key = (task, model_id, lora_key, 0.0, quant_mode)
        if self._pipe is not None and self._key == key:
            emit(f"[mira-cuda] WARM HIT: reusing resident {model_id} (0.0s load)")
            return self._pipe, 0.0, False

        if self._pipe is not None:
            emit(f"[mira-cuda] switching model: unloading {self._key[1] if self._key else 'previous'}")
            self._unload_locked()

        t_load = time.monotonic()
        emit_progress(0, 100, f"resolving {model_id}", emit)
        resolved, downloaded_new = resolve_model_source(model_id, emit)

        emit_progress(5, 100, f"loading {model_id}", emit)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        lower = model_id.lower()
        pipe = None

        if task == "image":
            from diffusers import AutoPipelineForText2Image, DiffusionPipeline

            if "z-image" in lower:
                try:
                    from diffusers import ZImagePipeline

                    pipe = ZImagePipeline.from_pretrained(resolved, torch_dtype=dtype)
                except Exception as exc:
                    emit(f"[mira-cuda] ZImagePipeline fallback: {exc}")
            if pipe is None:
                try:
                    pipe = AutoPipelineForText2Image.from_pretrained(resolved, torch_dtype=dtype)
                except Exception:
                    pipe = DiffusionPipeline.from_pretrained(resolved, torch_dtype=dtype)
        else:
            from diffusers import DiffusionPipeline

            if "wan" in lower:
                try:
                    from diffusers import AutoencoderKLWan, WanPipeline

                    vae = AutoencoderKLWan.from_pretrained(resolved, subfolder="vae", torch_dtype=torch.float32)
                    pipe = WanPipeline.from_pretrained(resolved, vae=vae, torch_dtype=dtype)
                except Exception as exc:
                    emit(f"[mira-cuda] WanPipeline fallback: {exc}")
            if pipe is None:
                pipe = DiffusionPipeline.from_pretrained(resolved, torch_dtype=dtype)

        load_lora_if_requested(pipe, loras, emit)
        quantized = quantize_transformer_for_16gb(pipe, quant_mode, emit)
        configure_vram_strategy(pipe, quantized, offload, emit)

        load_sec = round(time.monotonic() - t_load, 2)
        emit(f"[mira-cuda] model loaded in {load_sec}s")
        self._pipe = pipe
        self._key = key
        return pipe, load_sec, downloaded_new

    def _resolve_active_pipe(self, base_pipe: Any, task: str, model_id: str, has_ref: bool, emit: EmitFn) -> Any:
        """Share already-loaded (and FP8-quantized / offloaded) components for I2I / I2V without re-casting."""
        if not has_ref:
            return base_pipe
        lower = model_id.lower()

        def attach_offload_meta(target: Any) -> Any:
            for attr in ("_all_hooks", "_offload_gpu_id", "_offload_device"):
                if hasattr(base_pipe, attr):
                    setattr(target, attr, getattr(base_pipe, attr))
            return target

        if task == "image":
            if "z-image" in lower:
                try:
                    from diffusers import ZImageImg2ImgPipeline

                    emit("[mira-cuda] activating ZImageImg2ImgPipeline (zero-copy shared weights)")
                    return attach_offload_meta(ZImageImg2ImgPipeline(**base_pipe.components))
                except Exception as exc:
                    emit(f"[mira-cuda] ZImageImg2ImgPipeline direct init failed ({exc}); trying AutoPipelineForImage2Image")
            try:
                from diffusers import AutoPipelineForImage2Image

                return attach_offload_meta(AutoPipelineForImage2Image.from_pipe(base_pipe))
            except Exception as exc:
                emit(f"[mira-cuda] AutoPipelineForImage2Image.from_pipe skipped ({exc}); using base pipe")
                return base_pipe
        if "wan" in lower:
            try:
                from diffusers import WanImageToVideoPipeline

                expand_ts = bool(getattr(base_pipe.config, "expand_timesteps", False))
                sig_init = inspect.signature(WanImageToVideoPipeline.__init__)
                init_kwargs = {k: v for k, v in base_pipe.components.items() if k in sig_init.parameters}
                if "expand_timesteps" in sig_init.parameters:
                    init_kwargs["expand_timesteps"] = expand_ts
                emit(f"[mira-cuda] activating WanImageToVideoPipeline (zero-copy shared weights, expand_timesteps={expand_ts})")
                return attach_offload_meta(WanImageToVideoPipeline(**init_kwargs))
            except Exception as exc:
                emit(f"[mira-cuda] WanImageToVideoPipeline direct init failed ({exc}); using base pipe")
        return base_pipe

    def run_job(self, req: dict[str, Any], emit: EmitFn = default_emit) -> dict[str, Any]:
        with self._lock:
            self._busy = True
            self._last_used = time.monotonic()
            try:
                task = str(req["task"])
                model_id = str(req["model"])
                lower_model = model_id.lower()
                prompt = str(req["prompt"])
                neg = str(req.get("negative_prompt") or "").strip()
                if task == "video" and "wan" in lower_model and not neg:
                    neg = WAN_DEFAULT_NEGATIVE_PROMPT
                width = int(req.get("width", 1024 if task == "image" else 1280))
                height = int(req.get("height", 1024 if task == "image" else 704))
                steps = int(req.get("steps", 8 if task == "image" else 40))
                guidance = float(req.get("guidance", 0.0 if task == "image" else 5.0))
                seed_raw = int(req.get("seed", -1))
                num_frames = int(req.get("num_frames", 49))
                fps = int(req.get("fps", 24))
                parsed_loras = _parse_diffusers_loras(req)
                lora = (
                    parsed_loras[0][0]
                    if len(parsed_loras) == 1
                    else ", ".join(f"{n}:{s:g}" for n, s in parsed_loras)
                )
                lora_scale = parsed_loras[0][1] if parsed_loras else float(req.get("lora_scale", 1.0))
                compare_group = str(req.get("compare_group") or "").strip()
                input_image = str(req.get("input_image") or "")
                input_image_b64 = str(req.get("input_image_base64") or "")
                strength = float(req.get("strength", 0.65))
                quant_mode = str(req.get("quant") or "auto")
                offload = str(req.get("offload") or "auto")
                out_dir = Path(str(req["out_dir"]))
                out_dir.mkdir(parents=True, exist_ok=True)

                # Snap Wan2.2 dimensions cleanly to VAE 32px spatial stride and 4k+1 temporal stride
                if task == "video" and "wan" in lower_model:
                    width = max(256, (width // 32) * 32)
                    height = max(256, (height // 32) * 32)
                    num_frames = max(9, ((num_frames - 1) // 4) * 4 + 1)

                ref_path: Path | None = None
                if input_image_b64:
                    raw_b64 = input_image_b64.split(",", 1)[1] if "," in input_image_b64 else input_image_b64
                    img_bytes = base64.b64decode(raw_b64)
                    ref_path = out_dir / "ref.png"
                    tmp_ref = out_dir / f".tmp-{ref_path.name}"
                    from io import BytesIO
                    from PIL import Image

                    try:
                        Image.open(BytesIO(img_bytes)).convert("RGB").save(tmp_ref)
                        os.replace(tmp_ref, ref_path)
                    except Exception:
                        tmp_ref.unlink(missing_ok=True)
                        raise
                    input_image = str(ref_path)
                elif input_image and Path(input_image).is_file():
                    ref_path = out_dir / "ref.png"
                    tmp_ref = out_dir / f".tmp-{ref_path.name}"
                    from PIL import Image

                    try:
                        Image.open(input_image).convert("RGB").save(tmp_ref)
                        os.replace(tmp_ref, ref_path)
                    except Exception:
                        tmp_ref.unlink(missing_ok=True)
                        raise

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA GPU is not available")
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base_pipe, load_sec, downloaded_new = self._ensure_pipeline_locked(
                    task, model_id, parsed_loras, quant_mode, offload, input_image, emit
                )
                pipe = self._resolve_active_pipe(base_pipe, task, model_id, bool(input_image), emit)

                seed = seed_raw if seed_raw >= 0 else int(time.time() * 1000) % (2**31 - 1)
                generator = torch.Generator(device="cpu").manual_seed(seed)

                last_preview_ts = [0.0]

                def step_cb(_p: Any, step_index: int, _t: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
                    emit_progress(step_index + 1, steps, f"step {step_index + 1}/{steps}", emit)
                    try:
                        now = time.monotonic()
                        if (step_index == 0 or (step_index + 1) % 2 == 0) and (now - last_preview_ts[0]) >= 0.4:
                            latents = cb_kwargs.get("latents")
                            data_url = encode_latent_preview_data_url(latents, width=width, height=height)
                            if data_url:
                                last_preview_ts[0] = now
                                emit(f"MIRA_PREVIEW {data_url}")
                    except Exception:
                        pass
                    return cb_kwargs

                sig = inspect.signature(pipe.__call__)
                kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "generator": generator,
                }
                if task == "video":
                    kwargs["num_frames"] = num_frames
                if neg and "negative_prompt" in sig.parameters and "z-image" not in lower_model:
                    kwargs["negative_prompt"] = neg
                if input_image and "image" in sig.parameters:
                    from PIL import Image, ImageOps

                    ref_pil = ImageOps.fit(
                        Image.open(input_image).convert("RGB"),
                        (width, height),
                        method=Image.Resampling.LANCZOS,
                    )
                    kwargs["image"] = ref_pil
                    if "strength" in sig.parameters:
                        kwargs["strength"] = max(0.05, min(1.0, strength))
                if "callback_on_step_end" in sig.parameters:
                    kwargs["callback_on_step_end"] = step_cb
                    if "callback_on_step_end_tensor_inputs" in sig.parameters:
                        kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

                emit_progress(0, steps, f"generating ({steps} steps)", emit)
                t_gen = time.monotonic()
                with torch.inference_mode():
                    result = pipe(**kwargs)
                gen_sec = round(time.monotonic() - t_gen, 2)

                if task == "image":
                    out_file = out_dir / "output.png"
                    tmp_file = out_dir / f".tmp-{out_file.name}"
                    try:
                        result.images[0].save(tmp_file)
                        os.replace(tmp_file, out_file)
                    except Exception:
                        tmp_file.unlink(missing_ok=True)
                        raise
                else:
                    from diffusers.utils import export_to_video

                    out_file = out_dir / "output.mp4"
                    tmp_file = out_dir / f".tmp-{out_file.name}"
                    try:
                        export_to_video(result.frames[0], str(tmp_file), fps=fps)
                        os.replace(tmp_file, out_file)
                    except Exception:
                        tmp_file.unlink(missing_ok=True)
                        raise

                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                meta = {
                    "modality": task,
                    "model": model_id,
                    "prompt": prompt,
                    "negative_prompt": neg,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "guidance": guidance,
                    "seed": seed,
                    "lora": lora,
                    "lora_scale": lora_scale,
                    "loras": [{"name": n, "scale": s} for n, s in parsed_loras],
                    "compare_group": compare_group or None,
                    "quant": quant_mode,
                    "has_input_image": bool(input_image),
                    "strength": round(strength, 2) if (input_image and task == "image") else None,
                    "warm_hit": load_sec == 0.0,
                    "downloaded_new": downloaded_new,
                    "load_sec": load_sec,
                    "gen_sec": gen_sec,
                    "peak_vram_mb": peak_vram_mb,
                    "artifact": out_file.name,
                }
                if ref_path is not None:
                    meta["input_image_artifact"] = ref_path.name
                if task == "video":
                    meta["num_frames"] = num_frames
                    meta["fps"] = fps
                _atomic_write_text(
                    out_dir / "metadata.json",
                    json.dumps(meta, ensure_ascii=False, indent=2),
                )
                emit_progress(steps, steps, "completed", emit)
                emit(
                    f"[mira-cuda] {task} saved to {out_file} in {gen_sec}s "
                    f"(load={load_sec}s, peak_alloc={peak_vram_mb} MiB, warm_hit={load_sec == 0.0})"
                )
                return meta
            finally:
                self._busy = False
                self._last_used = time.monotonic()


def serve_warm(host: str, port: int, idle_ttl: int) -> None:
    engine = WarmCudaEngine(idle_ttl=idle_ttl)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, engine.status(touch=True))
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise ValueError("negative Content-Length")
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": f"invalid Content-Length: {exc}"})
                return
            body = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/unload":
                engine.unload()
                self._send_json(200, {"ok": True})
                return
            if self.path == "/shutdown":
                engine.unload()
                self._send_json(200, {"ok": True, "shutting_down": True})
                threading.Thread(target=lambda: (time.sleep(0.2), os._exit(0)), daemon=True).start()
                return
            if self.path == "/run":
                try:
                    req = json.loads(body.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("request body must be a JSON object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._send_json(400, {"ok": False, "error": f"invalid JSON payload: {exc}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit_line(line: str) -> None:
                    self.wfile.write((line + "\n").encode("utf-8"))
                    self.wfile.flush()

                try:
                    meta = engine.run_job(req, emit=emit_line)
                    emit_line(f"MIRA_DONE {json.dumps(meta, ensure_ascii=False)}")
                except Exception as exc:
                    emit_line(f"MIRA_ERROR {exc}")
                self.close_connection = True
                return
            self._send_json(404, {"error": "not found"})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    engine.attach_shutdown(lambda: server.shutdown())
    print(f"[mira-cuda] warm server listening on http://{host}:{port} (idle_ttl={idle_ttl}s)", flush=True)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mira Ephemeral / Warm CUDA Runner")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--idle-ttl", type=int, default=180)
    parser.add_argument("--task", choices=["image", "video"])
    parser.add_argument("--model", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--lora", default="")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--input-image", default="")
    parser.add_argument("--strength", type=float, default=0.7)
    parser.add_argument("--quant", choices=["auto", "fp8", "int8", "none"], default="auto")
    parser.add_argument("--offload", choices=["auto", "model", "group", "sequential", "none"], default="auto")
    args = parser.parse_args()

    if args.serve:
        serve_warm(args.host, args.port, args.idle_ttl)
        return

    if not args.task or not args.model or not args.prompt:
        parser.error("--task, --model, and --prompt are required in one-shot mode")

    engine = WarmCudaEngine(idle_ttl=0)
    engine.run_job(
        {
            "task": args.task,
            "model": args.model,
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "guidance": args.guidance,
            "seed": args.seed,
            "num_frames": args.num_frames,
            "fps": args.fps,
            "lora": args.lora,
            "lora_scale": args.lora_scale,
            "input_image": args.input_image,
            "strength": args.strength,
            "quant": args.quant,
            "offload": args.offload,
            "out_dir": os.environ.get("MIRA_OUT_DIR", "."),
        }
    )
    engine.unload()


if __name__ == "__main__":
    main()
