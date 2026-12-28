#!/usr/bin/env python3
"""Ephemeral on-demand WSL ComfyUI-GGUF worker for MiniMax-H3 & Sulphur-3.

Designed for 16 GB VRAM GPUs (e.g., RTX 4070 Ti SUPER) using Q4_K_M GGUF weights:
- Automatically releases any resident diffusers warm worker (port 18091) before starting.
- Starts an isolated ComfyUI instance (port 18189) with --lowvram, optional SageAttention
  acceleration (auto-detected), and an automatic idle-TTL watchdog so VRAM returns to idle.
- Supports Plato's Key fast vision text encoders (Qwen3.5-2B/4B + pk_lora_vision) with seamless
  fallback to native Qwen3-VL-32B Q4_K_M (selectable via payload "encoder": "auto"|"fast"|"32b").
- Supports:
  * MiniMax-H3-Image (6-step T2I & single/multi-reference portrait/scene editing <Picture 1..N>)
  * MiniMax-H3-Video FL2VA (8-step Turbo synchronized 32 kHz stereo audio+video, T2V & I2V)
  * MiniMax-H3-Ref2VA (4-step Turbo multi-reference image + optional reference audio video)
  * Sulphur-3 (synchronized 32 kHz stereo audio+video, T2V & I2V)
- Streams real ComfyUI execution stages and sampling step counts over stdlib WebSocket (/ws).
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import random
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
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
FAMILY_STATE_FILE = STATE_DIR / "last_family"
SERVER_LOG = STATE_DIR / "comfyui.log"
WATCHDOG_SCRIPT = STATE_DIR / "idle_watchdog.py"
SAGE_CACHE_FILE = STATE_DIR / "sage_attention.json"

DEFAULT_CLIP_GGUF = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
DEFAULT_IMAGE_UNET = "MiniMax-H3-Image-Pruned-Q4_K_M.gguf"
DEFAULT_NOCTQ_UNET = "NoctQ_V4_int8_convrot.safetensors"
DEFAULT_NOCTQ_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
DEFAULT_NOCTQ_VAE = "qwen_image_2.1_vae_bf16.safetensors"
DEFAULT_NOCTQ_NEGATIVE = (
    "artifacts, gpt-image, washed-out colors, low quality, low resolution, AI slop, "
    "deviantart, sloppy lines, rough sketch, blurry, indistinct, missing fingers, "
    "badly drawn hands, wrong number of fingers"
)
DEFAULT_VIDEO_UNET = "minimax_h3_fl2va_pruned-Q4_K.gguf"
DEFAULT_REF2V_UNET = "minimax_h3_ref2va_pruned-Q4_K.gguf"
DEFAULT_SULPHUR_UNET = "Sulphur-3-Q4_K_M.gguf"
DEFAULT_IMAGE_VAE = "minimax_h3_image_vae_fp16.safetensors"
DEFAULT_VIDEO_VAE_FP16 = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_VIDEO_VAE_INT8 = "minimax_h3_video_vae_int8_convrot.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
DEFAULT_TURBO_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
DEFAULT_REF2V_TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"

# Ordered fast Plato's Key Vision pairs: (text_encoder folder/file prefix, projection key filename)
FAST_PLATOS_KEY_PAIRS = [
    ("Qwen3.5-2B", "minimax_h3_32b_pk_lora_vision_qwen3.5_2b.safetensors"),
    ("Qwen3.5-4B", "minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors"),
    ("qwen3.5_2b", "minimax_h3_32b_pk_lora_vision_qwen3.5_2b.safetensors"),
    ("qwen3.5_4b", "minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors"),
]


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


def _is_local_tcp_port_listening(port: int) -> bool | None:
    """Check Linux /proc/net/tcp{,6} for a LISTEN (0A) socket on `port`.

    Returns True/False on Linux, or None when /proc/net/tcp is unavailable.
    Avoids multi-second SYN blackhole timeouts on WSL2 mirrored loopback when
    a dormant worker port (e.g. :18091) is not listening.
    """
    target_hex = f":{port:04X}"
    found_proc = False
    for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            text = Path(proc_file).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        found_proc = True
        for line in text.splitlines()[1:]:
            cols = line.split()
            if (
                len(cols) >= 4
                and cols[3].upper() == "0A"
                and cols[1].upper().endswith(target_hex)
            ):
                return True
    return False if found_proc else None


def comfy_alive() -> bool:
    if _is_local_tcp_port_listening(COMFY_PORT) is False:
        return False
    try:
        http_json(f"{COMFY_BASE}/system_stats", timeout=2.0)
        return True
    except Exception:
        return False


def _sage_cache_fingerprint() -> str:
    parts = [str(COMFY_PYTHON)]
    try:
        parts.append(str(COMFY_PYTHON.stat().st_mtime_ns))
    except OSError:
        pass
    venv_lib = COMFY_ROOT / ".venv" / "lib"
    if venv_lib.is_dir():
        for sp in sorted(venv_lib.glob("python*/site-packages")):
            try:
                parts.append(f"{sp.name}:{sp.stat().st_mtime_ns}")
            except OSError:
                pass
    return "|".join(parts)


def has_sage_attention() -> bool:
    fingerprint = _sage_cache_fingerprint()
    try:
        if SAGE_CACHE_FILE.is_file():
            cached = json.loads(SAGE_CACHE_FILE.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("fingerprint") == fingerprint
                and isinstance(cached.get("has_sage"), bool)
            ):
                return cached["has_sage"]
    except Exception:
        pass

    has_sage = False
    try:
        r = subprocess.run(
            [
                str(COMFY_PYTHON),
                "-c",
                "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sageattention') else 1)",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        has_sage = r.returncode == 0
    except Exception:
        has_sage = False

    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        SAGE_CACHE_FILE.write_text(
            json.dumps({"fingerprint": fingerprint, "has_sage": has_sage}),
            encoding="utf-8",
        )
    except Exception:
        pass
    return has_sage


def release_diffusers_vram() -> bool:
    """Soft-release VRAM held by warm diffusers worker (:18091) via POST /unload.
    Keeps the Python/CUDA runtime warm at ~0 VRAM until idle_ttl self-exit,
    only falling back to process shutdown/kill if soft release fails or times out.
    Fast-paths via /proc/net/tcp when :18091 is not listening to avoid WSL2
    mirrored-network SYN blackhole timeouts (~10.5s/job)."""
    pgid_file = Path("/tmp/mira-warm/pgid")
    if _is_local_tcp_port_listening(WARM_DIFFUSERS_PORT) is False:
        if pgid_file.exists():
            try:
                pgid = int(pgid_file.read_text().strip())
                os.kill(pgid, 0)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(0.5)
            except ProcessLookupError:
                pass
            except Exception:
                pass
            pgid_file.unlink(missing_ok=True)
        return True

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{WARM_DIFFUSERS_PORT}/unload",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            if 200 <= resp.status < 300:
                resp.read()
                print("[mira-wsl-h3] soft-unloaded diffusers VRAM on :18091 (kept warm)", flush=True)
                return True
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, ConnectionRefusedError):
            return True
    except Exception:
        pass

    # Fallback: hard shutdown / SIGTERM only when soft /unload failed or timed out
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
    if pgid_file.exists():
        try:
            pgid = int(pgid_file.read_text().strip())
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(0.5)
        except Exception:
            pass
        pgid_file.unlink(missing_ok=True)
    return False


stop_diffusers_warm_worker = release_diffusers_vram


def ensure_comfy_server(idle_ttl_secs: int) -> None:
    if comfy_alive():
        release_diffusers_vram()
        touch_last_used()
        print("[mira-wsl-h3] ComfyUI-GGUF server already warm on :18189", flush=True)
        return

    if not COMFY_PYTHON.is_file() or not (COMFY_DIR / "main.py").is_file():
        raise RuntimeError(
            f"ComfyUI-GGUF runtime not installed at {COMFY_ROOT}. "
            "Please install ComfyUI + ComfyUI-GGUF into ~/.cache/mira/comfyui-h3."
        )

    emit_progress(2, 100, 2.0, "freeing existing WSL VRAM")
    release_diffusers_vram()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    touch_last_used()
    use_sage = has_sage_attention()
    attn_label = "SageAttention" if use_sage else "PyTorch Attention"
    emit_progress(5, 100, 5.0, f"starting ephemeral WSL ComfyUI ({attn_label})")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["CUDA_MODULE_LOADING"] = "LAZY"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        str(COMFY_PYTHON),
        str(COMFY_DIR / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        str(COMFY_PORT),
        "--lowvram",
        "--reserve-vram",
        "1.2",
        "--preview-method",
        "auto",
        "--disable-auto-launch",
        "--dont-print-server",
    ]
    if use_sage:
        cmd.append("--use-sage-attention")

    log_fp = open(SERVER_LOG, "ab")
    proc = subprocess.Popen(
        cmd,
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
            print(f"[mira-wsl-h3] ComfyUI-GGUF server ready on :18189 ({attn_label})", flush=True)
            return
        time.sleep(0.35)
    raise RuntimeError("timed out waiting for WSL ComfyUI-GGUF to become ready on :18189")


def has_node(node_class: str) -> bool:
    try:
        info = http_json(f"{COMFY_BASE}/object_info/{node_class}", timeout=5.0)
        return isinstance(info, dict) and node_class in info
    except Exception:
        return False


def resolve_qwen_image21_ref_policy(ref_count: int) -> tuple[int, str | None]:
    """Select (reference_resolution, kv_cache_dtype) for Qwen-Image-2.1 / NoctQ V4.

    Lossless BF16 KVCache consumes ~4.26 GB per 1024px reference image, which overflows
    16 GB VRAM at 3+ refs and triggers severe PCIe thrashing (~2.7x slower at 4 refs).
    Enabling QwenImage21Cache(dtype="int8") halves KV cache size at ~BF16 accuracy, and
    adaptive ref resolution for 3+ refs keeps UNet + KVCache fully resident in VRAM.
    """
    if ref_count <= 1:
        return 1024, None
    if ref_count == 2:
        return 1024, "int8"
    if ref_count <= 4:
        return 768, "int8"
    return 640, "int8"


def list_node_options(node_class: str, input_key: str) -> list[str]:
    try:
        info = http_json(f"{COMFY_BASE}/object_info/{node_class}", timeout=10.0)
        opts = info[node_class]["input"]["required"][input_key][0]
        return opts if isinstance(opts, list) else []
    except Exception:
        return []


def pick_option(node_class: str, input_key: str, preferred: list[str]) -> str | None:
    opts = list_node_options(node_class, input_key)
    if not opts:
        return None
    for cand in preferred:
        if cand in opts:
            return cand
    return opts[0]


def decode_b64_payload(raw: str) -> bytes:
    s = raw.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def dedup_ref_filename(image_bytes: bytes) -> str:
    ext = ".png"
    if len(image_bytes) >= 3 and image_bytes[:3] == b"\xff\xd8\xff":
        ext = ".jpg"
    elif len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        ext = ".webp"
    return f"{hashlib.sha256(image_bytes).hexdigest()}{ext}"


def upload_reference_image(image_bytes: bytes, filename: str | None = None) -> str:
    target_name = filename or dedup_ref_filename(image_bytes)
    cached_input = COMFY_DIR / "input" / target_name
    try:
        if cached_input.is_file() and len(image_bytes) > 0 and cached_input.stat().st_size == len(image_bytes):
            return target_name
    except OSError:
        pass

    boundary = f"----MiraRef{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(target_name)[0] or "image/png"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="image"; filename="{target_name}"\r\n'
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


def save_reference_audio(audio_bytes: bytes, filename: str) -> str:
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    target = input_dir / filename
    tmp_target = input_dir / f".tmp-{filename}"
    try:
        with open(tmp_target, "wb") as fp:
            fp.write(audio_bytes)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_target, target)
    except Exception:
        tmp_target.unlink(missing_ok=True)
        raise
    return filename


def align_32(v: int, lo: int, hi: int) -> int:
    v = max(lo, min(hi, int(v)))
    return max(lo, min(hi, ((v + 16) // 32) * 32))


def inspect_image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Zero-dependency PNG/JPEG/WebP/GIF header dimension reader."""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return (w, h) if w > 0 and h > 0 else None
    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        return (w, h) if w > 0 and h > 0 else None
    if len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X":
            w = 1 + (data[24] | (data[25] << 8) | (data[26] << 16))
            h = 1 + (data[27] | (data[28] << 8) | (data[29] << 16))
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h) if w > 0 and h > 0 else None
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        n = len(data)
        while i + 3 < n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD9, 0xDA):
                break
            if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                continue
            if i + 1 >= n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and seg_len >= 7:
                h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                return (w, h) if w > 0 and h > 0 else None
            i += seg_len
    return None


def compute_ref_cap_dimensions(
    ref_w: int,
    ref_h: int,
    max_edge: int = 1536,
    min_short_preserve: int = 768,
    hard_cap: int = 2048,
) -> tuple[int, int] | None:
    """Return 32-aligned downscaled `(w, h)` when a reference image exceeds `max_edge`, else None."""
    if ref_w <= 0 or ref_h <= 0:
        return None
    long_side = max(ref_w, ref_h)
    short_side = min(ref_w, ref_h)
    effective_max = max_edge
    if short_side >= min_short_preserve:
        needed_for_short = int((min_short_preserve * long_side + short_side - 1) // short_side)
        effective_max = min(hard_cap, max(max_edge, needed_for_short))
    if long_side <= effective_max:
        return None
    scale = effective_max / float(long_side)
    tw = align_32(round(ref_w * scale), 512, hard_cap)
    th = align_32(round(ref_h * scale), 512, hard_cap)
    if tw >= ref_w and th >= ref_h:
        return None
    return (tw, th)


def resolve_auto_single_ref_canvas(
    ref_w: int, ref_h: int, min_short_edge: int = 1024, max_edge: int = 2048
) -> tuple[int, int]:
    """Preserve single-reference aspect ratio while guaranteeing short edge >= 1024px."""
    if ref_w <= 0 or ref_h <= 0:
        return (min_short_edge, min_short_edge)
    short = float(min(ref_w, ref_h))
    long_side = float(max(ref_w, ref_h))
    scale = (min_short_edge / short) if short < min_short_edge else 1.0
    if long_side * scale > max_edge:
        scale = max_edge / long_side
    return (
        align_32(round(ref_w * scale), 512, max_edge),
        align_32(round(ref_h * scale), 512, max_edge),
    )


def quantize_h3_frames(frames: int) -> int:
    n = max(5, int(frames))
    return n + (5 - (n % 17)) % 17


def _is_download_incomplete(path: Path) -> bool:
    if path.is_dir():
        return any(path.glob("*.aria2"))
    return path.with_name(f"{path.name}.aria2").exists()


def resolve_clip_node(encoder_pref: str = "auto") -> tuple[str, dict, str]:
    pref = (encoder_pref or "auto").strip().lower()
    want_fast = pref in ("auto", "fast", "plato", "2b", "4b")

    if want_fast:
        te_opts = list_node_options("PlatosKeyHFTextEncoderLoader", "text_encoder")
        key_opts = list_node_options("PlatosKeyHFTextEncoderLoader", "key_file")
        if te_opts and key_opts:
            for te_prefix, key_name in FAST_PLATOS_KEY_PAIRS:
                if pref == "4b" and "4b" not in te_prefix.lower():
                    continue
                if pref == "2b" and "2b" not in te_prefix.lower():
                    continue
                matched_te = next(
                    (
                        o
                        for o in te_opts
                        if not o.startswith("hf:")
                        and te_prefix.lower() in o.lower()
                    ),
                    None,
                )
                if not matched_te or key_name not in key_opts:
                    continue
                te_path = COMFY_DIR / "models" / "text_encoders" / matched_te
                key_path = COMFY_DIR / "models" / "clip_projections" / key_name
                if _is_download_incomplete(te_path) or _is_download_incomplete(key_path):
                    continue
                return (
                    "PlatosKeyHFTextEncoderLoader",
                    {
                        "text_encoder": matched_te,
                        "key_file": key_name,
                        "strength": 1.0,
                        "dtype": "bf16",
                        "offload_to_cpu": True,
                        "encoder_device": "auto",
                        "unload_after_encode": False,
                        "inject_token0_sink": True,
                    },
                    f"plato:{matched_te}+{key_name}",
                )

    gguf_clip = pick_option("CLIPLoaderGGUF", "clip_name", [DEFAULT_CLIP_GGUF])
    if gguf_clip:
        return (
            "CLIPLoaderGGUF",
            {"clip_name": gguf_clip, "type": "minimax"},
            gguf_clip,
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
            st_clip,
        )
    raise RuntimeError(
        f"MiniMax-H3 text encoder not found in {COMFY_DIR / 'models/text_encoders'} "
        f"(expected {DEFAULT_CLIP_GGUF} or Qwen3.5 Plato's Key)."
    )


IMAGE_GPU_LORA_BUDGET_BYTES = 750 * 1024 * 1024
VIDEO_GPU_LORA_BUDGET_BYTES = 450 * 1024 * 1024


def resolve_unet_node(
    preferred_ggufs: list[str],
    preferred_safetensors: list[str],
    *,
    patch_on_device: bool = True,
) -> tuple[str, dict, str]:
    adv_unet = pick_option("UnetLoaderGGUFAdvanced", "unet_name", preferred_ggufs)
    if adv_unet and adv_unet in preferred_ggufs:
        aria2_marker = COMFY_DIR / "models" / "unet" / f"{adv_unet}.aria2"
        if aria2_marker.exists():
            raise RuntimeError(
                f"{adv_unet} is still downloading on WSL ({aria2_marker.name} present). "
                "Please wait for the background download to finish before running this model."
            )
        return (
            "UnetLoaderGGUFAdvanced",
            {
                "unet_name": adv_unet,
                "dequant_dtype": "default",
                "patch_dtype": "bfloat16",
                "patch_on_device": bool(patch_on_device),
            },
            adv_unet,
        )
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
        "Requested diffusion model not found in ComfyUI models/unet or models/diffusion_models "
        f"(expected one of {preferred_ggufs + preferred_safetensors})."
    )


def resolve_requested_loras_with_sizes(
    requested_loras: list[tuple[str, float]],
) -> tuple[list[tuple[str, float]], int]:
    """Resolve requested LoRAs against live ComfyUI options and sum their `.safetensors` sizes."""
    if not requested_loras:
        return [], 0
    available = list_node_options("LoraLoaderModelOnly", "lora_name")
    loras_root = COMFY_DIR / "models" / "loras"
    resolved_list: list[tuple[str, float]] = []
    total_bytes = 0
    for raw_name, scale in requested_loras:
        resolved = resolve_comfy_lora_name(raw_name, available)
        resolved_list.append((resolved, scale))
        try:
            st = (loras_root / resolved.replace("\\", "/")).stat()
            total_bytes += int(st.st_size)
        except OSError:
            pass
    return resolved_list, total_bytes


MAX_CUSTOM_LORAS = 3


def _validate_lora_relpath(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned:
        return ""
    if "\x00" in cleaned or cleaned.startswith("/") or cleaned.startswith("~"):
        raise ValueError(f"invalid LoRA name '{raw}': absolute paths are not allowed")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"invalid LoRA name '{raw}': path traversal is not allowed")
    return "/".join(parts)


def parse_requested_loras(payload: dict) -> list[tuple[str, float]]:
    """Parse structured `loras` array or legacy `lora` string (supports `a.safetensors:0.8,b.safetensors:1.0`)."""
    raw_default = payload.get("lora_scale")
    try:
        default_scale = float(raw_default) if raw_default is not None else 1.0
    except (TypeError, ValueError):
        default_scale = 1.0
    if not (default_scale == default_scale):  # NaN check
        default_scale = 1.0
    default_scale = max(-2.0, min(2.0, default_scale))

    out: list[tuple[str, float]] = []
    seen: set[str] = set()

    def add_item(raw_name: str, raw_scale: float) -> None:
        if len(out) >= MAX_CUSTOM_LORAS:
            return
        name = _validate_lora_relpath(raw_name)
        if not name:
            return
        key = name.lower()
        if key in seen:
            return
        seen.add(key)
        scale = max(-2.0, min(2.0, raw_scale)) if (raw_scale == raw_scale) else default_scale
        out.append((name, round(scale, 3)))

    structured = payload.get("loras")
    if isinstance(structured, list) and structured:
        for item in structured:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            try:
                sc = float(item.get("scale")) if item.get("scale") is not None else default_scale
            except (TypeError, ValueError):
                sc = default_scale
            add_item(name, sc)
        if out:
            return out

    legacy = str(payload.get("lora") or "").strip()
    if not legacy:
        return []
    for part in legacy.split(","):
        token = part.strip()
        if not token:
            continue
        sc = default_scale
        if ":" in token:
            head, tail = token.rsplit(":", 1)
            try:
                sc = float(tail.strip())
                token = head.strip()
            except ValueError:
                pass
        add_item(token, sc)
    return out


def resolve_comfy_lora_name(raw_name: str, available: list[str]) -> str:
    """Resolve a user-supplied LoRA relative path or stem against ComfyUI's live LoraLoaderModelOnly options."""
    cleaned = _validate_lora_relpath(raw_name)
    candidates = [cleaned]
    if "." not in Path(cleaned).name:
        candidates.append(f"{cleaned}.safetensors")

    if not available:
        return candidates[-1]

    avail_norm = [(opt, opt.replace("\\", "/")) for opt in available]
    for cand in candidates:
        for orig, norm in avail_norm:
            if norm == cand:
                return orig
    for cand in candidates:
        low = cand.lower()
        for orig, norm in avail_norm:
            if norm.lower() == low:
                return orig
    # Allow unique basename match (e.g. `H3_Image_Fidelity_E10` -> `h3-image/H3_Image_Fidelity_E10.safetensors`)
    if "/" not in cleaned:
        for cand in candidates:
            low = cand.lower()
            matches = [orig for orig, norm in avail_norm if Path(norm).name.lower() == low]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise RuntimeError(
                    f"Ambiguous LoRA name '{raw_name}' matched multiple files: {', '.join(matches)}; pass the subfolder path."
                )
    raise RuntimeError(
        f"LoRA '{raw_name}' not found in ComfyUI/models/loras/ ({len(available)} available). Run `mira loras list` to inspect installed LoRAs."
    )


def attach_custom_loras(
    graph: dict,
    upstream_ref: list,
    requested_loras: list[tuple[str, float]],
    node_labels: dict[str, str],
    *,
    already_resolved: bool = False,
) -> tuple[list, list[dict]]:
    """Chain up to MAX_CUSTOM_LORAS LoraLoaderModelOnly nodes onto `upstream_ref`."""
    if not requested_loras:
        return upstream_ref, []
    available = [] if already_resolved else list_node_options("LoraLoaderModelOnly", "lora_name")
    current_ref = upstream_ref
    applied: list[dict] = []
    for idx, (raw_name, scale) in enumerate(requested_loras):
        resolved = raw_name if already_resolved else resolve_comfy_lora_name(raw_name, available)
        node_id = f"custom_lora_{idx}"
        graph[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": resolved,
                "strength_model": scale,
                "model": current_ref,
            },
        }
        node_labels[node_id] = f"loading LoRA {Path(resolved).name}"
        current_ref = [node_id, 0]
        applied.append({"name": resolved.replace("\\", "/"), "scale": scale})
    return current_ref, applied


def format_lora_summary(applied: list[dict]) -> str:
    if not applied:
        return ""
    if len(applied) == 1:
        return str(applied[0]["name"])
    return ", ".join(f"{item['name']}:{item['scale']:g}" for item in applied)


def is_qwen_image21_model(model: str) -> bool:
    low = str(model or "").strip().lower()
    return (
        "noctq" in low
        or "noct-q" in low
        or "qwen-image-2.1" in low
        or "qwen_image_2.1" in low
    )


def maybe_free_comfy_vram_on_family_switch(target_family: str) -> None:
    """Unload cached ComfyUI models when switching across distinct model families (H3 <-> Qwen-Image-2.1)."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    prev = ""
    try:
        if FAMILY_STATE_FILE.is_file():
            prev = FAMILY_STATE_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        prev = ""
    if prev and prev != target_family:
        print(
            f"[mira-wsl-h3] switching ComfyUI family {prev} -> {target_family}; freeing VRAM cache",
            flush=True,
        )
        try:
            req = urllib.request.Request(
                f"{COMFY_BASE}/free",
                data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                resp.read()
        except Exception as exc:
            print(f"[mira-wsl-h3] /free before family switch returned non-fatal warning: {exc}", flush=True)
    try:
        FAMILY_STATE_FILE.write_text(target_family, encoding="utf-8")
    except OSError:
        pass


def build_qwen_image21_graph(
    payload: dict,
    remote_input_images: list[str],
    ref_dims: list[tuple[int, int] | None] | None = None,
) -> tuple[dict, str, dict, dict[str, str]]:
    prompt = str(payload.get("prompt", "")).strip()
    steps = int(payload.get("steps") or 25)
    steps = max(1, min(60, steps))
    raw_guidance = payload.get("guidance")
    guidance = max(0.0, float(raw_guidance)) if raw_guidance is not None else 3.0
    seed = int(payload.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)

    has_explicit_neg = bool(payload.get("has_explicit_negative_prompt", False))
    raw_neg = str(payload.get("negative_prompt") or "")
    if has_explicit_neg:
        neg_prompt = raw_neg.strip()
    elif raw_neg.strip():
        neg_prompt = raw_neg.strip()
    elif guidance > 1.0:
        neg_prompt = DEFAULT_NOCTQ_NEGATIVE
    else:
        neg_prompt = ""

    raw_w = payload.get("width")
    raw_h = payload.get("height")
    if "explicit_size" in payload:
        explicit_size = bool(payload.get("explicit_size"))
    else:
        explicit_size = (raw_w is not None and int(raw_w) != 1024) or (
            raw_h is not None and int(raw_h) != 1024
        )
    use_cond_latent = len(remote_input_images) == 1 and not explicit_size
    if use_cond_latent and ref_dims and ref_dims[0] is not None:
        width, height = resolve_auto_single_ref_canvas(ref_dims[0][0], ref_dims[0][1], 1024, 2048)
    else:
        width = align_32(int(raw_w or 1024), 512, 2048)
        height = align_32(int(raw_h or 1024), 512, 2048)

    unet_name = pick_option(
        "UNETLoader",
        "unet_name",
        [
            DEFAULT_NOCTQ_UNET,
            "NoctQ_V3_base_int8_convrot.safetensors",
            "qwen_image_2.1_int8_convrot.safetensors",
        ],
    )
    if not unet_name:
        raise RuntimeError(
            f"Missing NoctQ V4 diffusion model ({DEFAULT_NOCTQ_UNET}) in ComfyUI/models/diffusion_models/"
        )
    clip_name = pick_option(
        "CLIPLoader",
        "clip_name",
        [DEFAULT_NOCTQ_CLIP, "qwen3vl_8b_w4a8.safetensors"],
    )
    if not clip_name:
        raise RuntimeError(
            f"Missing Qwen-Image-2.1 text encoder ({DEFAULT_NOCTQ_CLIP}) in ComfyUI/models/text_encoders/"
        )
    vae_name = pick_option("VAELoader", "vae_name", [DEFAULT_NOCTQ_VAE])
    if not vae_name:
        raise RuntimeError(
            f"Missing Qwen-Image-2.1 VAE ({DEFAULT_NOCTQ_VAE}) in ComfyUI/models/vae/"
        )

    requested_loras = parse_requested_loras(payload)
    mode = (
        "qwen21-multi-ref"
        if len(remote_input_images) > 1
        else ("qwen21-edit" if remote_input_images else "qwen21-t2i")
    )
    meta = {
        "model": payload.get("model") or "wsl/noctq-v4",
        "unet": unet_name,
        "unet_loader": "UNETLoader",
        "clip": clip_name,
        "vae": vae_name,
        "steps": steps,
        "guidance": guidance,
        "seed": seed,
        "width": width,
        "height": height,
        "ref_count": len(remote_input_images),
        "mode": mode,
        "node": "wsl_cuda",
        "prompt": prompt,
        "negative_prompt": neg_prompt,
    }
    compare_group = str(payload.get("compare_group") or "").strip()
    if compare_group:
        meta["compare_group"] = compare_group

    node_labels = {
        "1": "loading NoctQ V4 diffusion model",
        "2": "loading Qwen3-VL-8B encoder",
        "3": "loading Qwen-Image-2.1 VAE",
        "4": "encoding prompt & references",
        "6": "sampling image",
        "7": "decoding image VAE",
        "8": "saving image",
    }

    ref_res, kv_dtype = resolve_qwen_image21_ref_policy(len(remote_input_images))
    cond_inputs: dict = {
        "clip": ["2", 0],
        "prompt": prompt,
        "negative_prompt": neg_prompt,
        "resolution": ref_res,
    }
    meta["ref_resolution"] = ref_res
    if remote_input_images:
        cond_inputs["vae"] = ["3", 0]

    graph: dict = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": cond_inputs},
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": guidance,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["4", 1],
                "latent_image": ["4", 2] if use_cond_latent else ["5", 0],
            },
        },
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "8": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "mira_wsl/noctq", "images": ["7", 0]},
        },
    }
    if not use_cond_latent:
        graph["5"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }

    for idx, img_name in enumerate(remote_input_images[:16], start=1):
        load_id = f"ref_load_{idx}"
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
        cond_inputs[f"images.image_{idx}"] = [load_id, 0]
        node_labels[load_id] = f"loading reference image {idx}"

    model_ref, applied_loras = attach_custom_loras(graph, ["1", 0], requested_loras, node_labels)
    if kv_dtype and has_node("QwenImage21Cache"):
        graph["qwen_kv_cache"] = {
            "class_type": "QwenImage21Cache",
            "inputs": {
                "model": model_ref,
                "device": "auto",
                "dtype": kv_dtype,
            },
        }
        node_labels["qwen_kv_cache"] = f"enabling {kv_dtype} KV cache"
        model_ref = ["qwen_kv_cache", 0]
        meta["kv_cache_dtype"] = kv_dtype
    graph["6"]["inputs"]["model"] = model_ref
    if applied_loras:
        meta["lora"] = format_lora_summary(applied_loras)
        meta["lora_scale"] = applied_loras[0]["scale"]
        meta["loras"] = applied_loras

    return graph, "8", meta, node_labels


def build_image_graph(
    payload: dict,
    remote_input_images: list[str],
    ref_dims: list[tuple[int, int] | None] | None = None,
) -> tuple[dict, str, dict, dict[str, str]]:
    prompt = str(payload.get("prompt", "")).strip()
    steps = int(payload.get("steps") or 6)
    steps = max(1, min(50, steps))
    raw_guidance = payload.get("guidance")
    guidance = max(0.0, float(raw_guidance)) if raw_guidance is not None else 1.0
    seed = int(payload.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)
    raw_w = payload.get("width")
    raw_h = payload.get("height")
    if "explicit_size" in payload:
        explicit_size = bool(payload.get("explicit_size"))
    else:
        explicit_size = (raw_w is not None and int(raw_w) != 1024) or (
            raw_h is not None and int(raw_h) != 1024
        )
    if (
        len(remote_input_images) == 1
        and not explicit_size
        and ref_dims
        and ref_dims[0] is not None
    ):
        width, height = resolve_auto_single_ref_canvas(ref_dims[0][0], ref_dims[0][1], 1024, 2048)
    else:
        width = align_32(int(raw_w or 1024), 512, 2048)
        height = align_32(int(raw_h or 1024), 512, 2048)

    if steps > 12:
        print(
            f"[mira-wsl-h3] WARNING: MiniMax-H3-Image is a 6-step distilled model; steps={steps} may blur faces/details. Use default 6 steps and increase canvas width/height instead.",
            flush=True,
        )
    if ref_dims:
        for idx, dims in enumerate(ref_dims, start=1):
            if dims is not None and min(dims[0], dims[1]) < 768:
                print(
                    f"[mira-wsl-h3] WARNING: reference image #{idx} is {dims[0]}x{dims[1]} (short edge < 768px); face likeness may degrade on full-body shots.",
                    flush=True,
                )

    requested_loras = parse_requested_loras(payload)
    resolved_loras, total_lora_bytes = resolve_requested_loras_with_sizes(requested_loras)
    use_gpu_lora_patch = total_lora_bytes <= IMAGE_GPU_LORA_BUDGET_BYTES

    clip_cls, clip_inputs, clip_label = resolve_clip_node(str(payload.get("encoder") or "auto"))
    unet_cls, unet_inputs, chosen_unet = resolve_unet_node(
        [
            DEFAULT_IMAGE_UNET,
            "MiniMax-H3-Image-Pruned-Q5_K_M.gguf",
            "MiniMax-H3-Image-Pruned-Q4_K_S.gguf",
            "MiniMax-H3-Image-Pruned-Q3_K_M.gguf",
        ],
        ["minimax_h3_image_pruned_int8_convrot.safetensors"],
        patch_on_device=use_gpu_lora_patch,
    )
    vae_name = pick_option("VAELoader", "vae_name", [DEFAULT_IMAGE_VAE])
    if not vae_name:
        raise RuntimeError(f"Missing Image VAE {DEFAULT_IMAGE_VAE} in ComfyUI/models/vae/")

    mode = (
        "image-multi-ref"
        if len(remote_input_images) > 1
        else ("image-edit" if remote_input_images else "image-t2i")
    )
    meta = {
        "model": payload.get("model") or "wsl/minimax-h3-image",
        "unet": chosen_unet,
        "unet_loader": unet_cls,
        "lora_patch_mode": (
            ("gpu_bf16" if use_gpu_lora_patch else "cpu_bf16")
            if unet_cls == "UnetLoaderGGUFAdvanced"
            else "cpu_fp32"
        ),
        "clip": clip_label,
        "vae": vae_name,
        "steps": steps,
        "guidance": guidance,
        "seed": seed,
        "width": width,
        "height": height,
        "ref_count": len(remote_input_images),
        "mode": mode,
        "node": "wsl_cuda",
        "prompt": prompt,
    }
    compare_group = str(payload.get("compare_group") or "").strip()
    if compare_group:
        meta["compare_group"] = compare_group

    node_labels = {
        "29": "loading diffusion model",
        "30": "loading text encoder",
        "31": "loading image VAE",
        "32": "encoding prompt & references",
        "38": "sampling image",
        "42": "decoding image VAE",
        "9": "saving image",
    }

    cond_inputs: dict = {
        "prompt": ["43", 0],
        "width": width,
        "height": height,
        "clip": ["30", 0],
        "vae": ["31", 0],
    }

    graph: dict = {
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "mira_wsl/edit" if remote_input_images else "mira_wsl/image",
                "images": ["42", 0],
            },
        },
        "29": {"class_type": unet_cls, "inputs": unet_inputs},
        "30": {"class_type": clip_cls, "inputs": clip_inputs},
        "31": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "43": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": prompt}},
        "32": {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs},
        "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["32", 0]}},
        "38": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": guidance,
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

    for idx, img_name in enumerate(remote_input_images[:9], start=1):
        load_id = f"ref_load_{idx}"
        resize_id = f"ref_resize_{idx}"
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
        dims = ref_dims[idx - 1] if (ref_dims and idx - 1 < len(ref_dims)) else None
        capped = compute_ref_cap_dimensions(dims[0], dims[1]) if dims else None
        if capped is not None:
            graph[resize_id] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": [load_id, 0],
                    "upscale_method": "area",
                    "width": capped[0],
                    "height": capped[1],
                    "crop": "disabled",
                },
            }
        else:
            graph[resize_id] = {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "resize_type": "scale to multiple",
                    "resize_type.multiple": 32,
                    "scale_method": "area",
                    "input": [load_id, 0],
                },
            }
        cond_inputs[f"images.image_{idx}"] = [resize_id, 0]
        node_labels[load_id] = f"loading reference image {idx}"

    model_ref, applied_loras = attach_custom_loras(
        graph, ["29", 0], resolved_loras, node_labels, already_resolved=True
    )
    graph["38"]["inputs"]["model"] = model_ref
    if applied_loras:
        meta["lora"] = format_lora_summary(applied_loras)
        meta["lora_scale"] = applied_loras[0]["scale"]
        meta["loras"] = applied_loras

    return graph, "9", meta, node_labels


def build_video_graph(
    payload: dict, remote_ref_images: list[str], remote_ref_audio: str | None
) -> tuple[dict, str, dict, dict[str, str]]:
    prompt = str(payload.get("prompt", "")).strip()
    model_id = str(payload.get("model") or "wsl/minimax-h3-video")
    low_id = model_id.lower()
    is_sulphur = "sulphur" in low_id
    is_ref2v = "ref2v" in low_id or "r2v" in low_id

    width = align_32(int(payload.get("width") or 832), 320, 1280)
    height = align_32(int(payload.get("height") or 480), 320, 1280)
    raw_fps = payload.get("fps")
    fps = max(1, min(60, int(raw_fps))) if raw_fps is not None and int(raw_fps) > 0 else 24
    q_frames = quantize_h3_frames(int(payload.get("num_frames") or 73))
    seconds = round(q_frames / float(fps), 4)

    default_turbo_steps = 4 if is_ref2v else 8
    raw_steps = int(payload.get("steps") or default_turbo_steps)
    use_turbo = raw_steps == 0 or raw_steps == 40 or raw_steps <= 12
    turbo_steps = default_turbo_steps if raw_steps in (0, 40) else max(4, min(12, raw_steps))
    full_steps = 20 if use_turbo else max(13, min(50, raw_steps))
    effective_steps = turbo_steps if use_turbo else full_steps

    seed = int(payload.get("seed", -1))
    if seed < 0:
        seed = random.randint(1, 2**31 - 1)

    requested_loras = parse_requested_loras(payload)
    resolved_loras, total_lora_bytes = resolve_requested_loras_with_sizes(requested_loras)
    use_gpu_lora_patch = total_lora_bytes <= VIDEO_GPU_LORA_BUDGET_BYTES

    clip_cls, clip_inputs, clip_label = resolve_clip_node(str(payload.get("encoder") or "auto"))
    if is_sulphur:
        unet_cls, unet_inputs, chosen_unet = resolve_unet_node(
            [
                DEFAULT_SULPHUR_UNET,
                "Sulphur-3-Q5_K_M.gguf",
                "Sulphur-3-Q4_K_S.gguf",
                "Sulphur-3-Q3_K_M.gguf",
            ],
            ["s3.safetensors"],
            patch_on_device=use_gpu_lora_patch,
        )
    elif is_ref2v:
        unet_cls, unet_inputs, chosen_unet = resolve_unet_node(
            [
                DEFAULT_REF2V_UNET,
                "MiniMax-H3-Ref2VA-Q4_K_M.gguf",
                "minimax_h3_ref2va_pruned-Q5_0.gguf",
                "minimax_h3_ref2va_pruned-Q3_K.gguf",
            ],
            ["minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
            patch_on_device=use_gpu_lora_patch,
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
            patch_on_device=use_gpu_lora_patch,
        )

    video_vae = pick_option("VAELoader", "vae_name", [DEFAULT_VIDEO_VAE_FP16, DEFAULT_VIDEO_VAE_INT8])
    audio_vae = pick_option("VAELoader", "vae_name", [DEFAULT_AUDIO_VAE])
    if not video_vae or not audio_vae:
        raise RuntimeError(
            f"Missing video/audio VAE in ComfyUI/models/vae/ (video={video_vae}, audio={audio_vae})"
        )

    wanted_lora = DEFAULT_REF2V_TURBO_LORA if is_ref2v else DEFAULT_TURBO_LORA
    turbo_lora = pick_option("LoraLoaderModelOnly", "lora_name", [wanted_lora])
    if use_turbo and turbo_lora != wanted_lora:
        use_turbo = False
        effective_steps = full_steps

    mode = (
        "video-ref2v"
        if is_ref2v
        else ("video-i2v" if remote_ref_images else "video-t2v")
    )
    meta = {
        "model": model_id,
        "unet": chosen_unet,
        "unet_loader": unet_cls,
        "lora_patch_mode": (
            ("gpu_bf16" if use_gpu_lora_patch else "cpu_bf16")
            if unet_cls == "UnetLoaderGGUFAdvanced"
            else "cpu_fp32"
        ),
        "clip": clip_label,
        "video_vae": video_vae,
        "audio_vae": audio_vae,
        "turbo": use_turbo,
        "steps": effective_steps,
        "seed": seed,
        "width": width,
        "height": height,
        "num_frames": q_frames,
        "fps": fps,
        "ref_count": len(remote_ref_images),
        "has_ref_audio": bool(remote_ref_audio),
        "mode": mode,
        "node": "wsl_cuda",
        "prompt": prompt,
    }
    compare_group = str(payload.get("compare_group") or "").strip()
    if compare_group:
        meta["compare_group"] = compare_group

    node_labels = {
        "140:119": "loading video VAE",
        "140:120": "loading audio VAE",
        "140:127": "loading video DiT",
        "140:128": "loading text encoder",
        "140:131": "encoding prompt & references",
        "140:125": "sampling video & stereo audio",
        "140:121": "decoding stereo audio VAE",
        "140:122": "decoding video VAE",
        "140:130": "muxing video & audio",
        "92": "saving MP4",
    }

    graph: dict = {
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
        "140:123": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler" if (is_ref2v and use_turbo) else "res_multistep"},
        },
        "140:124": {
            "class_type": "BasicScheduler",
            "inputs": {
                "scheduler": "simple",
                "steps": ["140:136", 0],
                "denoise": 1,
                "model": ["140:140", 0] if is_ref2v else ["140:135", 0],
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
            "inputs": {
                "model": ["140:140", 0] if is_ref2v else ["140:135", 0],
                "conditioning": ["140:131", 0],
            },
        },
        "140:127": {"class_type": unet_cls, "inputs": unet_inputs},
        "140:128": {"class_type": clip_cls, "inputs": clip_inputs},
        "140:129": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "140:130": {
            "class_type": "CreateVideo",
            "inputs": {
                "fps": fps,
                "bit_depth": 8,
                "color_space": "sRGB",
                "codec": "none",
                "images": ["140:122", 0],
                "audio": ["140:121", 0],
            },
        },
        "140:132": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": f"max(5, round(a * {fps})) + (5 - (max(5, round(a * {fps})) % 17)) % 17",
                "values.a": ["140:133", 0],
            },
        },
        "140:133": {"class_type": "PrimitiveFloat", "inputs": {"value": seconds}},
        "140:134": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": turbo_lora or wanted_lora,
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

    if is_ref2v:
        graph["140:140"] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["140:135", 0],
                "shift_video": 12.0,
                "shift_audio": 3.0,
            },
        }
        ref_inputs: dict = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": ["140:132", 1],
            "ref_image_size": "match",
            "clip": ["140:128", 0],
            "vae": ["140:119", 0],
            "audio_vae": ["140:120", 0],
        }
        for idx, img_name in enumerate(remote_ref_images[:9], start=1):
            load_id = f"r2v_img_{idx}"
            graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
            ref_inputs[f"ref_images.ref_image_{idx}"] = [load_id, 0]
        if remote_ref_audio:
            graph["r2v_audio_1"] = {
                "class_type": "LoadAudio",
                "inputs": {"audio": remote_ref_audio},
            }
            ref_inputs["ref_audios.ref_audio_1"] = ["r2v_audio_1", 0]
        graph["140:131"] = {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": ref_inputs,
        }
    else:
        graph["140:131"] = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": ["140:132", 1],
                "clip": ["140:128", 0],
                "vae": ["140:119", 0],
            },
        }
        if remote_ref_images:
            graph["first_frame"] = {
                "class_type": "LoadImage",
                "inputs": {"image": remote_ref_images[0]},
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

    model_ref, applied_loras = attach_custom_loras(
        graph, ["140:135", 0], resolved_loras, node_labels, already_resolved=True
    )
    if applied_loras:
        if is_ref2v:
            # Preserve MiniMaxH3SigmaShift (140:140) downstream of custom LoRAs on Ref2VA.
            graph["140:140"]["inputs"]["model"] = model_ref
        else:
            graph["140:124"]["inputs"]["model"] = model_ref
            graph["140:126"]["inputs"]["model"] = model_ref
        meta["lora"] = format_lora_summary(applied_loras)
        meta["lora_scale"] = applied_loras[0]["scale"]
        meta["loras"] = applied_loras

    return graph, "92", meta, node_labels


def _sniff_preview_mime(img_bytes: bytes, fmt_hint: int | None = None) -> str | None:
    if len(img_bytes) >= 3 and img_bytes[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(img_bytes) >= 8 and img_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(img_bytes) >= 12 and img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP":
        return "image/webp"
    if fmt_hint == 1:
        return "image/jpeg"
    if fmt_hint == 2:
        return "image/png"
    return None


def extract_comfy_binary_preview(data: bytes, max_bytes: int = 262_144) -> str | None:
    """Decode ComfyUI binary WebSocket preview frame into a data URL.

    ComfyUI binary protocol:
    - event_type == 1 (PREVIEW_IMAGE): [type:u32be, format:u32be, img_bytes...]
      where format 1 = JPEG, 2 = PNG.
    - event_type == 4 (PREVIEW_IMAGE_WITH_METADATA): [type:u32be, meta_len:u32be, meta_json, img_bytes...].
    """
    if not data or len(data) <= 8:
        return None
    try:
        event_type, second = struct.unpack(">II", data[:8])
        if event_type == 1:
            img_bytes = data[8:]
            fmt_hint = second
        elif event_type == 4:
            meta_len = second
            offset = 8 + meta_len
            if offset >= len(data):
                return None
            img_bytes = data[offset:]
            fmt_hint = None
        else:
            return None
        if not img_bytes or len(img_bytes) > max_bytes:
            return None
        mime = _sniff_preview_mime(img_bytes, fmt_hint)
        if not mime:
            return None
        return f"data:{mime};base64,{base64.b64encode(img_bytes).decode('ascii')}"
    except Exception:
        return None


class ComfyWsProgressWatcher:
    """Zero-dependency stdlib RFC 6455 WebSocket listener for live ComfyUI stage, step, and preview updates."""

    def __init__(self, client_id: str, node_labels: dict[str, str]):
        self.client_id = client_id
        self.node_labels = node_labels
        self.prompt_id: str | None = None
        self.stop_event = threading.Event()
        self.done_event = threading.Event()
        self.has_live_event = False
        self.last_phase = ""
        self.last_preview_ts = 0.0
        self.sock: socket.socket | None = None
        self.thread: threading.Thread | None = None
        self._rx_buf = bytearray()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        if self._rx_buf:
            take = min(n, len(self._rx_buf))
            buf.extend(self._rx_buf[:take])
            del self._rx_buf[:take]
        while len(buf) < n and not self.stop_event.is_set():
            assert self.sock is not None
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("ws closed")
            buf.extend(chunk)
        return bytes(buf)

    def _read_frame(self) -> tuple[bool, int, bytes] | None:
        hdr = self._recv_exact(2)
        if len(hdr) < 2:
            return None
        fin = bool(hdr[0] & 0x80)
        opcode = hdr[0] & 0x0F
        masked = bool(hdr[1] & 0x80)
        length = hdr[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask_key = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length)
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def _handle_binary(self, payload: bytes) -> None:
        try:
            now = time.monotonic()
            if (now - self.last_preview_ts) < 0.4:
                return
            data_url = extract_comfy_binary_preview(payload)
            if data_url:
                self.last_preview_ts = now
                self.has_live_event = True
                print(f"MIRA_PREVIEW {data_url}", flush=True)
        except Exception:
            pass

    def _run(self) -> None:
        try:
            sock = socket.create_connection(("127.0.0.1", COMFY_PORT), timeout=5.0)
            self.sock = sock
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            path = f"/ws?clientId={urllib.parse.quote(self.client_id)}"
            handshake = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{COMFY_PORT}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            )
            sock.sendall(handshake.encode("ascii"))
            resp = b""
            while b"\r\n\r\n" not in resp:
                part = sock.recv(1024)
                if not part:
                    return
                resp += part
            header_bytes, leftover = resp.split(b"\r\n\r\n", 1)
            if b"101" not in header_bytes.split(b"\r\n", 1)[0]:
                return
            if leftover:
                self._rx_buf.extend(leftover)
            sock.settimeout(2.0)

            frag_opcode: int | None = None
            frag_buf: bytearray | None = None
            while not self.stop_event.is_set():
                try:
                    frame = self._read_frame()
                except socket.timeout:
                    continue
                if frame is None:
                    break
                fin, opcode, data = frame
                if opcode == 0x8:  # close
                    break
                if opcode == 0x9:  # ping -> pong (control frame; keep frag_buf intact)
                    try:
                        if len(data) < 126:
                            mask = os.urandom(4)
                            masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
                            sock.sendall(bytes([0x8A, 0x80 | len(data)]) + mask + masked)
                    except Exception:
                        pass
                    continue
                if opcode == 0xA:  # pong (control frame; keep frag_buf intact)
                    continue
                if opcode in (0x1, 0x2):  # text or binary frame
                    if fin:
                        frag_opcode = None
                        frag_buf = None
                        msg_opcode = opcode
                        msg_bytes = data
                    else:
                        frag_opcode = opcode
                        frag_buf = bytearray(data)
                        continue
                elif opcode == 0x0:  # continuation frame
                    if frag_buf is None or frag_opcode is None:
                        continue
                    frag_buf.extend(data)
                    if not fin:
                        continue
                    msg_opcode = frag_opcode
                    msg_bytes = bytes(frag_buf)
                    frag_opcode = None
                    frag_buf = None
                else:  # unknown opcode
                    frag_opcode = None
                    frag_buf = None
                    continue

                if msg_opcode == 0x2:
                    self._handle_binary(msg_bytes)
                    continue
                try:
                    msg = json.loads(msg_bytes.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                self._handle_msg(msg)
        except Exception:
            pass

    def _handle_msg(self, msg: dict) -> None:
        mtype = msg.get("type")
        d = msg.get("data") or {}
        pid = d.get("prompt_id")
        if self.prompt_id and pid and pid != self.prompt_id:
            return
        if mtype == "executing":
            node = d.get("node")
            if node is None:
                self.done_event.set()
                return
            label = self.node_labels.get(str(node))
            if label and label != self.last_phase:
                self.has_live_event = True
                self.last_phase = label
                pct = (
                    22.0
                    if "load" in label or "encoding" in label
                    else (90.0 if "decoding" in label or "muxing" in label else (96.0 if "saving" in label else 30.0))
                )
                emit_progress(int(pct), 100, pct, label)
        elif mtype in ("execution_success", "execution_error", "execution_interrupted"):
            self.done_event.set()
        elif mtype == "progress":
            val = int(d.get("value") or 0)
            mx = max(1, int(d.get("max") or 1))
            self.has_live_event = True
            pct = 26.0 + (val / mx) * 62.0
            phase = f"sampling step {val}/{mx}"
            self.last_phase = phase
            emit_progress(val, mx, pct, phase)
        elif mtype == "progress_state":
            nodes = d.get("nodes") or {}
            for nid, st in nodes.items():
                if st.get("state") == "running":
                    val = int(st.get("value") or 0)
                    mx = int(st.get("max") or 0)
                    if mx > 1 and val > 0:
                        self.has_live_event = True
                        pct = 26.0 + (val / mx) * 62.0
                        phase = f"sampling step {val}/{mx}"
                        if phase != self.last_phase:
                            self.last_phase = phase
                            emit_progress(val, mx, pct, phase)
                        break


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
    idle_ttl = int(payload.get("idle_ttl_secs") or 600)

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

    raw_refs: list[str] = []
    if isinstance(payload.get("input_images_base64"), list):
        for item in payload["input_images_base64"]:
            if isinstance(item, str) and item.strip():
                raw_refs.append(item.strip())
    legacy_ref = str(payload.get("input_image_base64") or "").strip()
    if legacy_ref and legacy_ref not in raw_refs:
        raw_refs.insert(0, legacy_ref)

    remote_refs: list[str] = []
    ref_dims: list[tuple[int, int] | None] = []
    if raw_refs:
        emit_progress(12, 100, 12.0, f"uploading {len(raw_refs)} reference image(s)")
        for b64_img in raw_refs[:9]:
            img_bytes = decode_b64_payload(b64_img)
            ref_dims.append(inspect_image_dimensions(img_bytes))
            remote_refs.append(upload_reference_image(img_bytes))

    remote_ref_audio: str | None = None
    b64_audio = str(payload.get("input_audio_base64") or "").strip()
    if b64_audio:
        audio_bytes = decode_b64_payload(b64_audio)
        remote_ref_audio = save_reference_audio(
            audio_bytes, f"mira_ref_audio_{uuid.uuid4().hex[:8]}.wav"
        )

    model_name = str(payload.get("model") or "")
    if task == "video":
        maybe_free_comfy_vram_on_family_switch("h3_video")
        emit_progress(18, 100, 18.0, "building MiniMax-H3 video graph")
        graph, target_node, meta, node_labels = build_video_graph(
            payload, remote_refs, remote_ref_audio
        )
    elif is_qwen_image21_model(model_name):
        maybe_free_comfy_vram_on_family_switch("qwen_image21")
        emit_progress(18, 100, 18.0, "building NoctQ V4 (Qwen-Image-2.1) graph")
        graph, target_node, meta, node_labels = build_qwen_image21_graph(
            payload, remote_refs, ref_dims
        )
    else:
        maybe_free_comfy_vram_on_family_switch("h3_image")
        emit_progress(18, 100, 18.0, "building MiniMax-H3 graph")
        graph, target_node, meta, node_labels = build_image_graph(payload, remote_refs, ref_dims)

    prompt_id = str(uuid.uuid4())
    client_id = f"mira-wsl-{uuid.uuid4().hex[:8]}"
    ws_watcher = ComfyWsProgressWatcher(client_id, node_labels)
    ws_watcher.prompt_id = prompt_id
    ws_watcher.start()
    time.sleep(0.15)

    lora_note = f", loras={meta['lora']}" if meta.get("lora") else ""
    print(
        f"[mira-wsl-h3] submitting {meta['mode']} ({meta['unet']}, clip={meta['clip']}, steps={meta['steps']}{lora_note})",
        flush=True,
    )
    try:
        resp = http_json(
            f"{COMFY_BASE}/prompt",
            {"prompt_id": prompt_id, "prompt": graph, "client_id": client_id},
            timeout=30.0,
        )
        prompt_id = resp.get("prompt_id") or prompt_id
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected prompt: {resp}")
        ws_watcher.prompt_id = prompt_id

        emit_progress(20, 100, 20.0, f"running {meta['unet']} on RTX 4070 Ti SUPER")
        started = time.time()
        last_log_pos = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0

        while True:
            touch_last_used()
            if SERVER_LOG.exists():
                size = SERVER_LOG.stat().st_size
                if size > last_log_pos:
                    with open(SERVER_LOG, "rb") as fp:
                        fp.seek(last_log_pos)
                        chunk = fp.read(min(size - last_log_pos, 16384)).decode("utf-8", errors="replace")
                        last_log_pos = fp.tell()
                    for line in chunk.splitlines():
                        s = line.strip()
                        if any(k in s for k in ("Error", "Exception", "OOM", "Traceback", "Prompt executed", "Plato")):
                            print(f"[comfyui] {s}", flush=True)

            hist = http_json(f"{COMFY_BASE}/history/{prompt_id}", timeout=15.0)
            entry = hist.get(prompt_id)
            if entry:
                status_obj = entry.get("status") or {}
                if status_obj.get("status_str") == "error":
                    raise RuntimeError(
                        f"ComfyUI execution error: {json.dumps(status_obj, ensure_ascii=False)}"
                    )
                if status_obj.get("completed") or entry.get("outputs"):
                    break

            if not ws_watcher.has_live_event:
                elapsed = time.time() - started
                est_pct = min(90.0, 22.0 + (elapsed / (120.0 if task == "video" else 25.0)) * 65.0)
                emit_progress(int(est_pct), 100, est_pct, f"running ({int(elapsed)}s)")
            if ws_watcher.done_event.is_set():
                time.sleep(0.05)
            else:
                ws_watcher.done_event.wait(timeout=1.0)
    finally:
        ws_watcher.stop()

    filename, subfolder, ftype = extract_output_file(entry, target_node)
    ext = Path(filename).suffix.lower() or (".mp4" if task == "video" else ".png")
    out_file = out_dir / f"output{ext}"
    tmp_file = out_dir / f".tmp-{out_file.name}"

    qs = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": ftype})
    try:
        with urllib.request.urlopen(f"{COMFY_BASE}/view?{qs}", timeout=120) as r, open(tmp_file, "wb") as f:
            shutil.copyfileobj(r, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, out_file)
    except Exception:
        tmp_file.unlink(missing_ok=True)
        raise

    meta["elapsed_sec"] = round(time.time() - started, 2)
    meta["output_file"] = out_file.name
    meta_file = out_dir / "metadata.json"
    tmp_meta = out_dir / f".tmp-{meta_file.name}"
    try:
        with open(tmp_meta, "w", encoding="utf-8") as mf:
            mf.write(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
        os.replace(tmp_meta, meta_file)
    except Exception:
        tmp_meta.unlink(missing_ok=True)
        raise
    touch_last_used()
    emit_progress(100, 100, 100.0, "completed")
    print(
        f"[mira-wsl-h3] saved {out_file} ({out_file.stat().st_size / 1e6:.2f} MB) in {meta['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
