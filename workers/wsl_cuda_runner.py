#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5.0",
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
"""Ephemeral CUDA runner executed on-demand over SSH via `uv run --script`.

Zero permanent daemon footprint: resolves models via domestic ModelScope CDN first
(falling back seamlessly to HF_ENDPOINT / HuggingFace for community or uncensored
checkpoints), streams `MIRA_PROGRESS` JSON lines for live UI telemetry, writes
generated images or videos into `MIRA_OUT_DIR`, and exits cleanly so 100% of GPU
VRAM is freed immediately.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch


def emit_progress(step: int, total: int, phase: str) -> None:
    pct = round((step / total) * 100.0, 1) if total > 0 else 0.0
    print(
        f"MIRA_PROGRESS {json.dumps({'step': step, 'total': total, 'pct': pct, 'phase': phase}, ensure_ascii=False)}",
        flush=True,
    )


def resolve_model_source(model_id: str) -> str:
    """Resolve local path or download via domestic ModelScope CDN first, falling back to HF."""
    local = Path(os.path.expanduser(model_id))
    if local.exists():
        return str(local)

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
        # Fast path: check if already downloaded in ModelScope cache
        cached_direct = ms_cache / "models" / repo_id
        if cached_direct.is_dir() and (cached_direct / "model_index.json").is_file():
            print(f"[mira-cuda] using cached ModelScope checkpoint: {cached_direct}", flush=True)
            return str(cached_direct)

        # Probe ModelScope availability with short timeout before attempting snapshot_download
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

                emit_progress(0, 100, f"downloading {repo_id} via ModelScope")
                print(f"[mira-cuda] resolving {repo_id} via ModelScope domestic mirror...", flush=True)
                t0 = time.monotonic()
                local_dir = snapshot_download(
                    repo_id,
                    cache_dir=str(ms_cache),
                    ignore_file_pattern=["*.pdf", "*.md", "assets/*"],
                )
                print(
                    f"[mira-cuda] ModelScope ready in {time.monotonic() - t0:.1f}s -> {local_dir}",
                    flush=True,
                )
                return str(local_dir)
            except Exception as exc:
                print(f"[mira-cuda] ModelScope download fallback to HF_ENDPOINT: {exc}", flush=True)

    return repo_id


def configure_vram_offload(pipe: Any, mode: str = "auto") -> None:
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if mode == "group" and hasattr(pipe, "enable_group_offload"):
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=2,
            use_stream=True,
        )
    elif mode == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
    elif (mode in ("auto", "model") and total_vram_gb <= 20.0) and hasattr(
        pipe, "enable_model_cpu_offload"
    ):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()


def load_lora_if_requested(pipe: Any, lora: str | None, lora_scale: float) -> None:
    if not lora:
        return
    print(f"[mira-cuda] loading LoRA: {lora} (scale={lora_scale})", flush=True)
    lora_path = Path(os.path.expanduser(lora))
    if lora_path.is_file():
        pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
    else:
        resolved = resolve_model_source(lora)
        pipe.load_lora_weights(resolved)
    if hasattr(pipe, "fuse_lora"):
        try:
            pipe.fuse_lora(lora_scale=lora_scale)
        except Exception:
            pass


def run_image(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    from diffusers import AutoPipelineForText2Image, DiffusionPipeline
    from PIL import Image

    model_id = args.model
    emit_progress(0, args.steps, f"resolving {model_id}")
    t_load = time.monotonic()
    resolved = resolve_model_source(model_id)

    emit_progress(0, args.steps, f"loading {model_id} to GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = None
    lower = model_id.lower()
    if "z-image" in lower:
        try:
            from diffusers import ZImagePipeline

            pipe = ZImagePipeline.from_pretrained(resolved, torch_dtype=dtype)
        except Exception as exc:
            print(f"[mira-cuda] ZImagePipeline fallback to DiffusionPipeline: {exc}", flush=True)

    if pipe is None:
        if args.input_image:
            from diffusers import AutoPipelineForImage2Image

            pipe = AutoPipelineForImage2Image.from_pretrained(resolved, torch_dtype=dtype)
        else:
            try:
                pipe = AutoPipelineForText2Image.from_pretrained(resolved, torch_dtype=dtype)
            except Exception:
                pipe = DiffusionPipeline.from_pretrained(resolved, torch_dtype=dtype)

    load_lora_if_requested(pipe, args.lora, args.lora_scale)
    configure_vram_offload(pipe, args.offload)

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    load_sec = round(time.monotonic() - t_load, 2)
    print(f"[mira-cuda] image model loaded in {load_sec}s (VRAM total={total_vram_gb:.1f}GB)", flush=True)

    seed = args.seed if args.seed >= 0 else int(time.time() * 1000) % (2**31 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def step_cb(_pipe: Any, step_index: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        emit_progress(step_index + 1, args.steps, f"step {step_index + 1}/{args.steps}")
        return cb_kwargs

    sig = inspect.signature(pipe.__call__)
    kwargs: dict[str, Any] = {
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
        "generator": generator,
    }
    if args.negative_prompt and "negative_prompt" in sig.parameters and "z-image" not in lower:
        kwargs["negative_prompt"] = args.negative_prompt
    if args.input_image and "image" in sig.parameters:
        kwargs["image"] = Image.open(args.input_image).convert("RGB").resize((args.width, args.height))
        if "strength" in sig.parameters:
            kwargs["strength"] = args.strength
    if "callback_on_step_end" in sig.parameters:
        kwargs["callback_on_step_end"] = step_cb

    t_gen = time.monotonic()
    result = pipe(**kwargs)
    gen_sec = round(time.monotonic() - t_gen, 2)
    image = result.images[0]
    out_file = out_dir / "output.png"
    image.save(out_file)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    meta = {
        "modality": "image",
        "model": model_id,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": seed,
        "lora": args.lora,
        "load_sec": load_sec,
        "gen_sec": gen_sec,
        "peak_vram_mb": peak_vram_mb,
        "artifact": out_file.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    emit_progress(args.steps, args.steps, "completed")
    print(f"[mira-cuda] image saved to {out_file} in {gen_sec}s (peak_alloc={peak_vram_mb} MiB)", flush=True)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def run_video(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    from diffusers import DiffusionPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    model_id = args.model
    emit_progress(0, args.steps, f"resolving {model_id}")
    t_load = time.monotonic()
    resolved = resolve_model_source(model_id)

    emit_progress(0, args.steps, f"loading {model_id} to GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    lower = model_id.lower()
    pipe = None

    if "wan" in lower:
        try:
            from diffusers import AutoencoderKLWan, WanPipeline

            vae = AutoencoderKLWan.from_pretrained(resolved, subfolder="vae", torch_dtype=torch.float32)
            pipe = WanPipeline.from_pretrained(resolved, vae=vae, torch_dtype=dtype)
        except Exception as exc:
            print(f"[mira-cuda] WanPipeline fallback to DiffusionPipeline: {exc}", flush=True)

    if pipe is None:
        pipe = DiffusionPipeline.from_pretrained(resolved, torch_dtype=dtype)

    load_lora_if_requested(pipe, args.lora, args.lora_scale)
    configure_vram_offload(pipe, args.offload)

    load_sec = round(time.monotonic() - t_load, 2)
    print(f"[mira-cuda] video model loaded in {load_sec}s", flush=True)

    seed = args.seed if args.seed >= 0 else int(time.time() * 1000) % (2**31 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def step_cb(_pipe: Any, step_index: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        emit_progress(step_index + 1, args.steps, f"step {step_index + 1}/{args.steps}")
        return cb_kwargs

    sig = inspect.signature(pipe.__call__)
    kwargs: dict[str, Any] = {
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "num_frames": args.num_frames,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
        "generator": generator,
    }
    if args.negative_prompt and "negative_prompt" in sig.parameters:
        kwargs["negative_prompt"] = args.negative_prompt
    if args.input_image and "image" in sig.parameters:
        kwargs["image"] = Image.open(args.input_image).convert("RGB").resize((args.width, args.height))
    if "callback_on_step_end" in sig.parameters:
        kwargs["callback_on_step_end"] = step_cb

    t_gen = time.monotonic()
    result = pipe(**kwargs)
    gen_sec = round(time.monotonic() - t_gen, 2)
    frames = result.frames[0]
    out_file = out_dir / "output.mp4"
    export_to_video(frames, str(out_file), fps=args.fps)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    meta = {
        "modality": "video",
        "model": model_id,
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": seed,
        "lora": args.lora,
        "load_sec": load_sec,
        "gen_sec": gen_sec,
        "peak_vram_mb": peak_vram_mb,
        "artifact": out_file.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    emit_progress(args.steps, args.steps, "completed")
    print(f"[mira-cuda] video saved to {out_file} in {gen_sec}s (peak_alloc={peak_vram_mb} MiB)", flush=True)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Mira Ephemeral CUDA Runner")
    parser.add_argument("--task", choices=["image", "video"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--guidance", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--num-frames", type=int, default=33)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--lora", default="")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--input-image", default="")
    parser.add_argument("--strength", type=float, default=0.7)
    parser.add_argument("--offload", choices=["auto", "model", "group", "sequential", "none"], default="auto")
    args = parser.parse_args()

    out_dir = Path(os.environ.get("MIRA_OUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available in this Python environment")

    if args.task == "image":
        run_image(args, out_dir)
    else:
        run_video(args, out_dir)


if __name__ == "__main__":
    main()
