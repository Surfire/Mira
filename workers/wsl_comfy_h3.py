#!/usr/bin/env python3
"""Ephemeral on-demand WSL ComfyUI-GGUF worker for MiniMax-H3-Image, MiniMax-H3-Video & Sulphur-3.

Designed for 16 GB VRAM GPUs (e.g., RTX 4070 Ti SUPER) using Q4_K_M GGUF weights:
- Automatically releases any resident diffusers warm worker (port 18091) before starting.
- Starts an isolated ComfyUI instance (port 18189) with --lowvram and an automatic idle-TTL watchdog
  so VRAM returns to 0 MB after inactivity (no permanent resident footprint).
- Supports MiniMax-H3-Image (6-step T2I & Reference Portrait Image-Edit),
  MiniMax-H3-Video (8-step Turbo synchronized stereo audio+video, T2V & I2V),
  and Sulphur-3 (uncensored synchronized stereo audio+video, T2V & I2V).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

COMFY_PORT = 18189
WARM_DIFFUSERS_PORT = 18091
COMFY_BASE = f"http://127.0.0.1:{COMFY_PORT}"
COMFY_ROOT = Path(os.path.expanduser("~/.cache/mira/comfyui-h3"))
COMFY_DIR = COMFY_ROOT / "ComfyUI"
COMFY_PYTHON = COMFY_ROOT / ".venv" / "bin" / "python"
STATE_DIR = Path("/tmp/mira-comfy-h3")
PGID_FILE = STATE_DIR / "pgid"
LAST_USED_FILE = STATE_DIR / "last_used"
SERVER_LOG = STATE_DIR / "comfyui.log"
WATCHDOG_SCRIPT = STATE_DIR / "idle_watchdog.py"

DEFAULT_CLIP_GGUF = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
DEFAULT_IMAGE_UNET = "MiniMax-H3-Image-Pruned-Q4_K_M.gguf"
DEFAULT_VIDEO_UNET = "minimax_h3_fl2va_pruned-Q4_K.gguf"
DEFAULT_SULPHUR_UNET = "Sulphur-3-Q4_K_M.gguf"
DEFAULT_IMAGE_VAE = "minimax_h3_image_vae_fp16.safetensors"
DEFAULT_VIDEO_VAE_FP16 = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_VIDEO_VAE_INT8 = "minimax_h3_video_vae_int8_convrot.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
DEFAULT_TURBO_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"


def emit_progress(step: int, total: int, pct: float, phase: str) -> None:
    payload = {"step": step, "total": total, "pct": round(pct, 1), "phase": phase}
    print(f"MIRA_PROGRESS {json.dumps(payload, ensure_ascii=False)}", flush=True)


def touch_last_used() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LAST_USED_FILE.write_text(str(time.time()), encoding="utf-8")


def http_json(url: str, data: dict | None = None, timeout: float = 30.0) -> dict:
    raw = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if raw is not None else {}
    req = urllib.request.Request(url, data=raw, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def comfy_alive() -> bool:
    try:
        http_json(f"{COMFY_BASE}/system_stats", timeout=2.0)
        return True
    except Exception:
        return False


def stop_diffusers_warm_worker() -> None:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{WARM_DIFFUSERS_PORT}/shutdown",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=2.5).read()
        time.sleep(0.5)
    except Exception:
        pass
    pgid_file = Path("/tmp/mira-warm/pgid")
    if pgid_file.exists():
        try:
            pgid = int(pgid_file.read_text().strip())
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(0.5)
        except Exception:
            pass
        pgid_file.unlink(missing_ok=True)


def ensure_comfy_server(idle_ttl_secs: int) -> None:
    if comfy_alive():
        touch_last_used()
        print("[mira-wsl-h3] ComfyUI-GGUF server already warm on :18189", flush=True)
        return

    if not COMFY_PYTHON.is_file() or not (COMFY_DIR / "main.py").is_file():
        raise RuntimeError(
            f"ComfyUI-GGUF runtime not installed at {COMFY_ROOT}. "
            "Please install ComfyUI + ComfyUI-GGUF into ~/.cache/mira/comfyui-h3."
        )

    emit_progress(2, 100, 2.0, "freeing existing WSL VRAM")
    stop_diffusers_warm_worker()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    touch_last_used()
    emit_progress(5, 100, 5.0, "starting ephemeral WSL ComfyUI-GGUF")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["CUDA_MODULE_LOADING"] = "LAZY"
    env["PYTHONUNBUFFERED"] = "1"

    log_fp = open(SERVER_LOG, "ab")
    proc = subprocess.Popen(
        [
            str(COMFY_PYTHON),
            str(COMFY_DIR / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(COMFY_PORT),
            "--lowvram",
            "--reserve-vram",
            "1.5",
            "--disable-auto-launch",
            "--dont-print-server",
        ],
        cwd=str(COMFY_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    PGID_FILE.write_text(str(proc.pid), encoding="utf-8")

    # Spawn a tiny idle-TTL watchdog so VRAM is always released after inactivity.
    watchdog_code = f"""import json, os, signal, time, urllib.request
from pathlib import Path
pgid = {proc.pid}
ttl = {max(60, int(idle_ttl_secs))}
last_file = Path({str(LAST_USED_FILE)!r})
pgid_file = Path({str(PGID_FILE)!r})
while True:
    time.sleep(15)
    try:
        os.kill(pgid, 0)
    except ProcessLookupError:
        break
    try:
        q = json.loads(urllib.request.urlopen("http://127.0.0.1:{COMFY_PORT}/queue", timeout=2).read())
        if q.get("queue_running") or q.get("queue_pending"):
            last_file.write_text(str(time.time()), encoding="utf-8")
            continue
    except Exception:
        pass
    try:
        last_ts = float(last_file.read_text().strip())
    except Exception:
        last_ts = 0.0
    if time.time() - last_ts >= ttl:
        try:
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(1.0)
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass
        pgid_file.unlink(missing_ok=True)
        break
"""
    WATCHDOG_SCRIPT.write_text(watchdog_code, encoding="utf-8")
    subprocess.Popen(
        [sys.executable, str(WATCHDOG_SCRIPT)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = SERVER_LOG.read_text(errors="replace")[-1200:] if SERVER_LOG.exists() else ""
            raise RuntimeError(f"ComfyUI exited early (rc={proc.returncode}): {tail}")
        if comfy_alive():
            touch_last_used()
            print("[mira-wsl-h3] ComfyUI-GGUF server ready on :18189", flush=True)
            return
        time.sleep(1.0)
    raise RuntimeError("timed out waiting for WSL ComfyUI-GGUF to become ready on :18189")


def pick_option(node_class: str, input_key: str, preferred: list[str]) -> str | None:
    try:
        info = http_json(f"{COMFY_BASE}/object_info/{node_class}", timeout=10.0)
        opts = info[node_class]["input"]["required"][input_key][0]
        if not isinstance(opts, list):
            return None
    except Exception:
        return None
    for cand in preferred:
        if cand in opts:
            return cand
    return opts[0] if opts else None


def upload_reference_image(image_bytes: bytes, filename: str = "mira_ref.png") -> str:
    boundary = f"----MiraRef{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(filename)[0] or "image/png"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode()
    )
    body.extend(image_bytes)
    body.extend(f"\r\n--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n')
    body.extend(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        f"{COMFY_BASE}/upload/image",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    name = data.get("name")
    if not name:
        raise RuntimeError(f"ComfyUI /upload/image returned unexpected response: {data}")
    return str(name)


def align_32(v: int, lo: int, hi: int) -> int:
    v = max(lo, min(hi, int(v)))
    return max(lo, (v // 32) * 32)


def quantize_h3_frames(frames: int) -> int:
    n = max(5, int(frames))
    return n + (5 - (n % 17)) % 17


def resolve_clip_node() -> tuple[str, dict]:
    gguf_clip = pick_option(
        "CLIPLoaderGGUF",
        "clip_name",
        [DEFAULT_CLIP_GGUF],
    )
    if gguf_clip:
        return (
            "CLIPLoaderGGUF",
            {"clip_name": gguf_clip, "type": "minimax"},
        )
    st_clip = pick_option(
        "CLIPLoader",
        "clip_name",
        [
            "qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        ],
    )
    if st_clip:
        return (
            "CLIPLoader",
            {"clip_name": st_clip, "type": "minimax", "device": "default"},
        )
    raise RuntimeError(
        f"MiniMax-H3 text encoder not found in {COMFY_DIR / 'models/text_encoders'} "
        f"(expected {DEFAULT_CLIP_GGUF})."
    )


def resolve_unet_node(preferred_ggufs: list[str], preferred_safetensors: list[str]) -> tuple[str, dict, str]:
    gguf_unet = pick_option("UnetLoaderGGUF", "unet_name", preferred_ggufs)
    if gguf_unet and gguf_unet in preferred_ggufs:
        aria2_marker = COMFY_DIR / "models" / "unet" / f"{gguf_unet}.aria2"
        if aria2_marker.exists():
            raise RuntimeError(
                f"{gguf_unet} is still downloading on WSL ({aria2_marker.name} present). "
                "Please wait for the background download to finish before running this model."
            )
        return ("UnetLoaderGGUF", {"unet_name": gguf_unet}, gguf_unet)
    st_unet = pick_option("UNETLoader", "unet_name", preferred_safetensors)
    if st_unet and st_unet in preferred_safetensors:
        return ("UNETLoader", {"unet_name": st_unet, "weight_dtype": "default"}, st_unet)
    raise RuntimeError(
        f"Requested diffusion model not found in ComfyUI models/unet or models/diffusion_models "
        f"(expected one of {preferred_ggufs + preferred_safetensors})."
    )


def build_image_graph(payload: dict, remote_input_image: str | None) -> tuple[dict, str, dict]:
    prompt = str(payload.get("prompt", "")).strip()
    steps = int(payload.get("steps") or 6)
    if steps == 8:
        # Map default Z-Image-Turbo 8 steps cleanly when user switches preset without editing steps.
        steps = 6
    steps = max(1, min(50, steps))
    seed = int(payload.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)
    width = align_32(int(payload.get("width") or 1024), 512, 2048)
    height = align_32(int(payload.get("height") or 1024), 512, 2048)

    clip_cls, clip_inputs = resolve_clip_node()
    unet_cls, unet_inputs, chosen_unet = resolve_unet_node(
        [
            DEFAULT_IMAGE_UNET,
            "MiniMax-H3-Image-Pruned-Q5_K_M.gguf",
            "MiniMax-H3-Image-Pruned-Q4_K_S.gguf",
            "MiniMax-H3-Image-Pruned-Q3_K_M.gguf",
        ],
        ["minimax_h3_image_pruned_int8_convrot.safetensors"],
    )
    vae_name = pick_option("VAELoader", "vae_name", [DEFAULT_IMAGE_VAE])
    if not vae_name:
        raise RuntimeError(f"Missing Image VAE {DEFAULT_IMAGE_VAE} in ComfyUI/models/vae/")

    meta = {
        "model": payload.get("model") or "wsl/minimax-h3-image",
        "unet": chosen_unet,
        "clip": clip_inputs.get("clip_name"),
        "vae": vae_name,
        "steps": steps,
        "seed": seed,
        "width": width,
        "height": height,
        "mode": "image-edit" if remote_input_image else "image-t2i",
        "node": "wsl_cuda",
        "prompt": prompt,
    }

    if remote_input_image:
        graph = {
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "mira_wsl/edit", "images": ["42", 0]},
            },
            "29": {"class_type": unet_cls, "inputs": unet_inputs},
            "30": {"class_type": clip_cls, "inputs": clip_inputs},
            "31": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            "45": {"class_type": "LoadImage", "inputs": {"image": remote_input_image}},
            "48": {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "resize_type": "scale to multiple",
                    "resize_type.multiple": 32,
                    "scale_method": "area",
                    "input": ["45", 0],
                },
            },
            "50": {"class_type": "GetImageSize", "inputs": {"image": ["48", 0]}},
            "43": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": prompt}},
            "32": {
                "class_type": "MiniMaxH3ImageConditioning",
                "inputs": {
                    "prompt": ["43", 0],
                    "width": ["50", 0],
                    "height": ["50", 1],
                    "clip": ["30", 0],
                    "vae": ["31", 0],
                    "images.image_1": ["48", 0],
                },
            },
            "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["32", 0]}},
            "38": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "model": ["29", 0],
                    "positive": ["32", 0],
                    "negative": ["33", 0],
                    "latent_image": ["32", 1],
                },
            },
            "42": {"class_type": "VAEDecode", "inputs": {"samples": ["38", 0], "vae": ["31", 0]}},
        }
        return graph, "9", meta

    graph = {
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "mira_wsl/image", "images": ["23:8", 0]},
        },
        "23:1": {"class_type": unet_cls, "inputs": unet_inputs},
        "23:2": {"class_type": clip_cls, "inputs": clip_inputs},
        "23:3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "23:24": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": prompt}},
        "23:5": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": {
                "prompt": ["23:24", 0],
                "width": width,
                "height": height,
                "clip": ["23:2", 0],
                "vae": ["23:3", 0],
            },
        },
        "23:6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["23:5", 0]}},
        "23:7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["23:1", 0],
                "positive": ["23:5", 0],
                "negative": ["23:6", 0],
                "latent_image": ["23:5", 1],
            },
        },
        "23:8": {"class_type": "VAEDecode", "inputs": {"samples": ["23:7", 0], "vae": ["23:3", 0]}},
    }
    return graph, "9", meta


def build_video_graph(payload: dict, remote_first_frame: str | None) -> tuple[dict, str, dict]:
    prompt = str(payload.get("prompt", "")).strip()
    model_id = str(payload.get("model") or "wsl/minimax-h3-video")
    is_sulphur = "sulphur" in model_id.lower()

    width = align_32(int(payload.get("width") or 960), 320, 1280)
    height = align_32(int(payload.get("height") or 544), 320, 1280)
    q_frames = quantize_h3_frames(int(payload.get("num_frames") or 90))
    seconds = round(q_frames / 24.0, 4)

    raw_steps = int(payload.get("steps") or 8)
    use_turbo = raw_steps == 0 or raw_steps == 40 or raw_steps <= 12
    turbo_steps = 8 if raw_steps in (0, 40) else max(4, min(12, raw_steps))
    full_steps = 20 if use_turbo else max(13, min(50, raw_steps))
    effective_steps = turbo_steps if use_turbo else full_steps

    seed = int(payload.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)

    clip_cls, clip_inputs = resolve_clip_node()
    if is_sulphur:
        unet_cls, unet_inputs, chosen_unet = resolve_unet_node(
            [
                DEFAULT_SULPHUR_UNET,
                "Sulphur-3-Q5_K_M.gguf",
                "Sulphur-3-Q4_K_S.gguf",
                "Sulphur-3-Q3_K_M.gguf",
            ],
            ["s3.safetensors"],
        )
    else:
        unet_cls, unet_inputs, chosen_unet = resolve_unet_node(
            [
                DEFAULT_VIDEO_UNET,
                "MiniMax-H3-FL2VA-Q4_K_M.gguf",
                "minimax_h3_fl2va_pruned-Q5_0.gguf",
                "minimax_h3_fl2va_pruned-Q3_K.gguf",
            ],
            ["minimax_h3_fl2va_pruned_int8_convrot.safetensors"],
        )

    video_vae = pick_option("VAELoader", "vae_name", [DEFAULT_VIDEO_VAE_FP16, DEFAULT_VIDEO_VAE_INT8])
    audio_vae = pick_option("VAELoader", "vae_name", [DEFAULT_AUDIO_VAE])
    if not video_vae or not audio_vae:
        raise RuntimeError(
            f"Missing video/audio VAE in ComfyUI/models/vae/ (video={video_vae}, audio={audio_vae})"
        )

    turbo_lora = pick_option("LoraLoaderModelOnly", "lora_name", [DEFAULT_TURBO_LORA])
    if use_turbo and turbo_lora != DEFAULT_TURBO_LORA:
        use_turbo = False
        effective_steps = full_steps

    meta = {
        "model": model_id,
        "unet": chosen_unet,
        "clip": clip_inputs.get("clip_name"),
        "video_vae": video_vae,
        "audio_vae": audio_vae,
        "turbo": use_turbo,
        "steps": effective_steps,
        "seed": seed,
        "width": width,
        "height": height,
        "num_frames": q_frames,
        "fps": 24,
        "mode": "video-i2v" if remote_first_frame else "video-t2v",
        "node": "wsl_cuda",
        "prompt": prompt,
    }

    graph = {
        "92": {
            "class_type": "SaveVideo",
            "inputs": {
                "filename_prefix": "mira_wsl/video",
                "format": "auto",
                "format.codec": "auto",
                "codec": "auto",
                "video": ["140:130", 0],
            },
        },
        "140:119": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae}},
        "140:120": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae}},
        "140:121": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["140:125", 0], "vae": ["140:120", 0]},
        },
        "140:122": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["140:125", 0], "vae": ["140:119", 0]},
        },
        "140:123": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "140:124": {
            "class_type": "BasicScheduler",
            "inputs": {
                "scheduler": "simple",
                "steps": ["140:136", 0],
                "denoise": 1,
                "model": ["140:135", 0],
            },
        },
        "140:125": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["140:129", 0],
                "guider": ["140:126", 0],
                "sampler": ["140:123", 0],
                "sigmas": ["140:124", 0],
                "latent_image": ["140:131", 1],
            },
        },
        "140:126": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["140:135", 0], "conditioning": ["140:131", 0]},
        },
        "140:127": {"class_type": unet_cls, "inputs": unet_inputs},
        "140:128": {"class_type": clip_cls, "inputs": clip_inputs},
        "140:129": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "140:130": {
            "class_type": "CreateVideo",
            "inputs": {
                "fps": 24,
                "bit_depth": 8,
                "color_space": "sRGB",
                "codec": "none",
                "images": ["140:122", 0],
                "audio": ["140:121", 0],
            },
        },
        "140:131": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": ["140:132", 1],
                "clip": ["140:128", 0],
                "vae": ["140:119", 0],
            },
        },
        "140:132": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17",
                "values.a": ["140:133", 0],
            },
        },
        "140:133": {"class_type": "PrimitiveFloat", "inputs": {"value": seconds}},
        "140:134": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": turbo_lora or DEFAULT_TURBO_LORA,
                "strength_model": 1.0,
                "model": ["140:127", 0],
            },
        },
        "140:135": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ["140:139", 0],
                "on_false": ["140:127", 0],
                "on_true": ["140:134", 0],
            },
        },
        "140:136": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ["140:139", 0],
                "on_false": ["140:137", 0],
                "on_true": ["140:138", 0],
            },
        },
        "140:137": {"class_type": "PrimitiveInt", "inputs": {"value": full_steps}},
        "140:138": {"class_type": "PrimitiveInt", "inputs": {"value": turbo_steps}},
        "140:139": {"class_type": "PrimitiveBoolean", "inputs": {"value": use_turbo}},
    }

    if remote_first_frame:
        graph["first_frame"] = {
            "class_type": "LoadImage",
            "inputs": {"image": remote_first_frame},
        }
        graph["first_frame_scaled"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["first_frame", 0],
                "upscale_method": "area",
                "width": width,
                "height": height,
                "crop": "center",
            },
        }
        graph["140:131"]["inputs"]["first_frame"] = ["first_frame_scaled", 0]

    custom_lora = str(payload.get("lora") or "").strip()
    if custom_lora:
        lora_name = custom_lora if "." in Path(custom_lora).name else f"{custom_lora}.safetensors"
        graph["custom_lora_0"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": lora_name,
                "strength_model": float(payload.get("lora_scale") or 1.0),
                "model": ["140:135", 0],
            },
        }
        graph["140:124"]["inputs"]["model"] = ["custom_lora_0", 0]
        graph["140:126"]["inputs"]["model"] = ["custom_lora_0", 0]

    return graph, "92", meta


def extract_output_file(history_entry: dict, target_node: str) -> tuple[str, str, str]:
    outputs = history_entry.get("outputs", {})
    node_out = outputs.get(target_node) or {}
    for bucket in ("images", "videos", "gifs", "audio"):
        items = node_out.get(bucket)
        if isinstance(items, list) and items:
            first = items[0]
            return (
                str(first.get("filename", "")),
                str(first.get("subfolder", "")),
                str(first.get("type", "output")),
            )
    for out in outputs.values():
        if not isinstance(out, dict):
            continue
        for bucket in ("videos", "images", "gifs"):
            items = out.get(bucket)
            if isinstance(items, list) and items:
                first = items[0]
                return (
                    str(first.get("filename", "")),
                    str(first.get("subfolder", "")),
                    str(first.get("type", "output")),
                )
    raise RuntimeError(f"ComfyUI completed without output files: {outputs}")


def main() -> int:
    out_dir = Path(os.environ.get("MIRA_OUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)

    payload_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("job_payload.json")
    if not payload_path.is_file():
        payload_path = Path(os.path.dirname(os.path.abspath(__file__))) / "job_payload.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))

    task = str(payload.get("task") or "image").lower()
    idle_ttl = int(payload.get("idle_ttl_secs") or 300)

    def handle_sigterm(_signum, _frame):
        try:
            urllib.request.urlopen(
                urllib.request.Request(f"{COMFY_BASE}/interrupt", data=b"{}", method="POST"),
                timeout=3,
            ).read()
        except Exception:
            pass
        sys.exit(143)

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    ensure_comfy_server(idle_ttl)

    remote_ref = None
    b64_img = str(payload.get("input_image_base64") or "").strip()
    if b64_img:
        if b64_img.startswith("data:") and "," in b64_img:
            b64_img = b64_img.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_img)
        emit_progress(12, 100, 12.0, "uploading reference image to WSL ComfyUI")
        remote_ref = upload_reference_image(img_bytes, f"mira_ref_{uuid.uuid4().hex[:8]}.png")

    emit_progress(18, 100, 18.0, "building MiniMax-H3 GGUF graph")
    if task == "video":
        graph, target_node, meta = build_video_graph(payload, remote_ref)
    else:
        graph, target_node, meta = build_image_graph(payload, remote_ref)

    client_id = f"mira-wsl-{uuid.uuid4().hex[:8]}"
    print(f"[mira-wsl-h3] submitting {meta['mode']} ({meta['unet']}, steps={meta['steps']})", flush=True)
    resp = http_json(f"{COMFY_BASE}/prompt", {"prompt": graph, "client_id": client_id}, timeout=30.0)
    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI rejected prompt: {resp}")

    emit_progress(25, 100, 25.0, f"running {meta['unet']} on RTX 4070 Ti SUPER")
    started = time.time()
    last_log_pos = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0

    while True:
        touch_last_used()
        # Surface incremental ComfyUI sampling progress lines if present.
        if SERVER_LOG.exists():
            size = SERVER_LOG.stat().st_size
            if size > last_log_pos:
                with open(SERVER_LOG, "rb") as fp:
                    fp.seek(last_log_pos)
                    chunk = fp.read(min(size - last_log_pos, 16384)).decode("utf-8", errors="replace")
                    last_log_pos = fp.tell()
                for line in chunk.splitlines():
                    s = line.strip()
                    if any(k in s for k in ("Error", "Exception", "OOM", "Traceback", "Prompt executed", "Loading")):
                        print(f"[comfyui] {s}", flush=True)

        hist = http_json(f"{COMFY_BASE}/history/{prompt_id}", timeout=15.0)
        entry = hist.get(prompt_id)
        if entry:
            status_obj = entry.get("status") or {}
            if status_obj.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status_obj, ensure_ascii=False)}")
            if status_obj.get("completed") or entry.get("outputs"):
                break

        elapsed = time.time() - started
        est_pct = min(92.0, 25.0 + (elapsed / (180.0 if task == "video" else 45.0)) * 65.0)
        emit_progress(int(est_pct), 100, est_pct, f"sampling ({int(elapsed)}s)")
        time.sleep(1.5)

    filename, subfolder, ftype = extract_output_file(entry, target_node)
    ext = Path(filename).suffix.lower() or (".mp4" if task == "video" else ".png")
    out_file = out_dir / f"output{ext}"

    qs = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": ftype})
    with urllib.request.urlopen(f"{COMFY_BASE}/view?{qs}", timeout=120) as r, open(out_file, "wb") as f:
        shutil.copyfileobj(r, f)

    meta["elapsed_sec"] = round(time.time() - started, 2)
    meta["output_file"] = out_file.name
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    touch_last_used()
    emit_progress(100, 100, 100.0, "completed")
    print(f"[mira-wsl-h3] saved {out_file} ({out_file.stat().st_size / 1e6:.2f} MB) in {meta['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
