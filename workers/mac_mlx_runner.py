#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx>=0.26.0",
#   "modelscope>=1.22.0",
#   "huggingface_hub>=0.28.0",
#   "numpy>=1.26.0",
#   "soundfile>=0.12.1",
#   "pillow>=10.4.0",
# ]
# ///
"""Ephemeral & Warm Idle-TTL Apple Silicon MLX runner for Music, Image, and Video.

Two execution modes:
1. Warm Idle-TTL Loopback Server (`--serve --port <port> --idle-ttl <secs>`):
   - Keeps isolated Music3 / mflux workers warm in memory across consecutive calls
     so 2nd+ generations skip cold Python + multi-GB weight reload.
   - Exposes `/health`, `/run`, `/unload`, and `/shutdown` on `127.0.0.1`.
   - Background idle-TTL watchdog unloads cached models, runs `mx.clear_cache()`,
     and exits cleanly so 100% of Apple Silicon unified memory is returned when idle.
2. One-shot CLI mode (`--task music|image|video ...`): 100% backward-compatible.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

try:
    import mlx.core as mx
except Exception:
    mx = None  # type: ignore[assignment]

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


def clear_mlx_cache() -> None:
    gc.collect()
    if mx is None:
        return
    try:
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def _find_local_hf_snapshot(repo_id: str) -> Path | None:
    if "/" not in repo_id:
        return None
    cache_name = f"models--{repo_id.replace('/', '--')}"
    roots: list[Path] = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(os.path.expanduser(hf_home)))
    default_mira_hf = Path(os.path.expanduser("~/.cache/mira/mac-mlx/hf"))
    if default_mira_hf not in roots:
        roots.append(default_mira_hf)
    default_hf = Path(os.path.expanduser("~/.cache/huggingface"))
    if default_hf not in roots:
        roots.append(default_hf)

    def _is_valid_snapshot(snap: Path) -> bool:
        if not snap.is_dir():
            return False
        if any(snap.glob("*.incomplete")):
            return False
        return (
            any(snap.glob("*.safetensors"))
            or (snap / "model_index.json").is_file()
            or (snap / "config.json").is_file()
        )

    for root in roots:
        repo_dir = root / "hub" / cache_name
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                rev = ref_main.read_text(encoding="utf-8").strip()
                if rev:
                    cand = snapshots_dir / rev
                    if _is_valid_snapshot(cand):
                        return cand
            except OSError:
                pass
        try:
            snaps = sorted(
                (p for p in snapshots_dir.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for cand in snaps:
                if _is_valid_snapshot(cand):
                    return cand
        except OSError:
            continue
    return None


def resolve_weights(model_id: str, emit: EmitFn = default_emit) -> str:
    local = Path(os.path.expanduser(model_id))
    if local.exists():
        return str(local)

    explicit_ms = model_id.startswith("modelscope:")
    explicit_hf = model_id.startswith("hf:")
    repo_id = model_id.removeprefix("modelscope:").removeprefix("hf:")

    ms_cache = Path(
        os.environ.get(
            "MODELSCOPE_CACHE",
            os.path.expanduser("~/.cache/mira/mac-mlx/modelscope"),
        )
    )
    direct_cached = ms_cache / "models" / repo_id
    if direct_cached.is_dir() and any(direct_cached.glob("*.safetensors")):
        emit(f"[mac-mlx] using cached ModelScope weights: {direct_cached}")
        return str(direct_cached)

    # Check local HuggingFace cache BEFORE blocking up to 6s on ModelScope HTTP API!
    if not explicit_ms:
        hf_snap = _find_local_hf_snapshot(repo_id)
        if hf_snap is not None:
            emit(f"[mac-mlx] using cached HF weights: {hf_snap}")
            return str(hf_snap)

    if (explicit_ms or (not explicit_hf and os.environ.get("MIRA_PREFER_MODELSCOPE", "1") == "1")) and "/" in repo_id:
        try:
            req = urllib.request.Request(
                f"https://www.modelscope.cn/api/v1/models/{repo_id}",
                headers={"User-Agent": "Mira/0.1"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if data.get("Code") == 200:
                    from modelscope import snapshot_download

                    emit_progress(5, 100, f"downloading {repo_id} via ModelScope", emit)
                    emit(f"[mac-mlx] downloading {repo_id} via ModelScope domestic CDN...")
                    t0 = time.monotonic()
                    path = snapshot_download(repo_id, cache_dir=str(ms_cache))
                    emit(f"[mac-mlx] ModelScope ready in {time.monotonic() - t0:.1f}s -> {path}")
                    return str(path)
        except Exception as exc:
            emit(f"[mac-mlx] ModelScope probe/download fallback to HF_ENDPOINT: {exc}")

    return repo_id


def ensure_isolated_venv(name: str, packages: list[str], emit: EmitFn = default_emit) -> Path:
    cache_root = Path(os.environ.get("MIRA_MAC_CACHE", os.path.expanduser("~/.cache/mira/mac-mlx")))
    venv_dir = cache_root / "venvs" / name
    py_bin = venv_dir / "bin" / "python"
    stamp = venv_dir / ".mira_packages.json"
    uv_bin = shutil.which("uv") or "/opt/homebrew/bin/uv"

    if py_bin.is_file() and stamp.is_file():
        try:
            if json.loads(stamp.read_text()) == packages:
                return py_bin
        except Exception:
            pass

    emit_progress(10, 100, f"preparing isolated MLX env ({name})", emit)
    emit(f"[mac-mlx] bootstrapping isolated venv {venv_dir}...")
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if not py_bin.is_file():
        subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_dir)], check=True)
    subprocess.run(
        [uv_bin, "pip", "install", "--python", str(py_bin), *packages],
        check=True,
    )
    stamp.write_text(json.dumps(packages))
    return py_bin


_MUSIC3_WARM_SUBWORKER = r"""
import gc, json, os, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_audio.music.utils import load_model
from mlx_audio.music.generate import generate_music

def _clear():
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()

cached_path = None
cached_model = None

print("MIRA_SUB_READY", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        cmd = req.get("cmd", "run")
        if cmd == "unload":
            cached_model = None
            cached_path = None
            _clear()
            print("MIRA_SUB_DONE {}", flush=True)
            continue
        model_path = str(req["model_path"])
        t_load = time.monotonic()
        if cached_model is not None and cached_path == model_path:
            load_sec = 0.0
            warm_hit = True
            print(f"[mac-mlx] WARM HIT: reusing resident Music3 model (0.0s load)", flush=True)
        else:
            if cached_model is not None:
                cached_model = None
                cached_path = None
                _clear()
            print(f"[mac-mlx] loading Music3 weights into Apple Silicon unified memory...", flush=True)
            cached_model = load_model(model_path)
            cached_path = model_path
            load_sec = round(time.monotonic() - t_load, 2)
            warm_hit = False
            print(f"[mac-mlx] Music3 weights loaded in {load_sec}s", flush=True)

        t_gen = time.monotonic()
        seed = int(req.get("seed", -1))
        eff_seed = seed if seed >= 0 else int(time.time() * 1000) % (2**31 - 1)
        out_wav = Path(str(req["out_wav"]))
        tmp_wav = out_wav.parent / f".tmp-{out_wav.name}"
        try:
            generate_music(
                caption=str(req["prompt"]),
                lyrics=str(req.get("lyrics") or "[Instrumental]"),
                model=cached_model,
                duration=float(req.get("duration", 30)),
                steps=int(req.get("steps", 30)),
                seed=eff_seed,
                output_path=tmp_wav,
                verbose=False,
            )
            os.replace(tmp_wav, out_wav)
        except Exception:
            tmp_wav.unlink(missing_ok=True)
            raise
        gen_sec = round(time.monotonic() - t_gen, 2)
        print(
            "MIRA_SUB_DONE " + json.dumps({"load_sec": load_sec, "gen_sec": gen_sec, "warm_hit": warm_hit, "seed": eff_seed}),
            flush=True,
        )
    except Exception as exc:
        print("MIRA_SUB_ERR " + str(exc).replace("\n", " "), flush=True)
"""

_MFLUX_WARM_SUBWORKER = r"""
import gc, inspect, json, os, subprocess, sys, time
from pathlib import Path
try:
    import mlx.core as mx
except Exception:
    mx = None

def _clear():
    gc.collect()
    if mx is None:
        return
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()

def _load_mflux_pipe(model_name: str):
    Flux1 = None
    ModelConfig = None
    for mod_path in ("mflux.models.flux.variants.txt2img.flux", "mflux.flux.flux", "mflux"):
        try:
            m = __import__(mod_path, fromlist=["Flux1"])
            if hasattr(m, "Flux1"):
                Flux1 = getattr(m, "Flux1")
                break
        except Exception:
            continue
    for mod_path in ("mflux.models.common.config.model_config", "mflux.config.model_config", "mflux"):
        try:
            m = __import__(mod_path, fromlist=["ModelConfig"])
            if hasattr(m, "ModelConfig"):
                ModelConfig = getattr(m, "ModelConfig")
                break
        except Exception:
            continue
    if Flux1 is None:
        raise NotImplementedError("mflux Flux1 API unavailable")
    if hasattr(Flux1, "from_name"):
        sig = inspect.signature(Flux1.from_name)
        kw = {}
        if "quantize" in sig.parameters:
            kw["quantize"] = 8
        return Flux1.from_name(model_name, **kw)
    if ModelConfig is not None and hasattr(ModelConfig, "from_name"):
        cfg = ModelConfig.from_name(model_name)
        return Flux1(model_config=cfg, quantize=8)
    raise NotImplementedError("mflux loader unsupported for model")

cached_key = None
cached_pipe = None

print("MIRA_SUB_READY", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        cmd = req.get("cmd", "run")
        if cmd == "unload":
            cached_pipe = None
            cached_key = None
            _clear()
            print("MIRA_SUB_DONE {}", flush=True)
            continue

        model_name = str(req["model"])
        prompt = str(req["prompt"])
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        steps = int(req.get("steps", 8))
        seed = int(req.get("seed", -1))
        eff_seed = seed if seed >= 0 else int(time.time() * 1000) % (2**31 - 1)
        out_png_path = Path(str(req["out_png"]))
        tmp_png_path = out_png_path.parent / f".tmp-{out_png_path.name}"
        tmp_png = str(tmp_png_path)

        used_inproc = False
        load_sec = 0.0
        warm_hit = False
        t_gen = time.monotonic()
        try:
            t_load = time.monotonic()
            if cached_pipe is not None and cached_key == model_name:
                warm_hit = True
                print(f"[mac-mlx] WARM HIT: reusing resident mflux pipeline ({model_name}, 0.0s load)", flush=True)
            else:
                if cached_pipe is not None:
                    cached_pipe = None
                    cached_key = None
                    _clear()
                cached_pipe = _load_mflux_pipe(model_name)
                cached_key = model_name
                load_sec = round(time.monotonic() - t_load, 2)
                print(f"[mac-mlx] mflux pipeline loaded in {load_sec}s", flush=True)

            t_gen = time.monotonic()
            sig = inspect.signature(cached_pipe.generate_image)
            kw = {
                "seed": eff_seed,
                "prompt": prompt,
                "num_inference_steps": steps,
                "width": width,
                "height": height,
            }
            filtered = {k: v for k, v in kw.items() if k in sig.parameters}
            image = cached_pipe.generate_image(**filtered)
            if hasattr(image, "save"):
                image.save(path=tmp_png) if "path" in inspect.signature(image.save).parameters else image.save(tmp_png)
            else:
                raise NotImplementedError("unexpected mflux image output object")
            os.replace(tmp_png_path, out_png_path)
            used_inproc = True
        except Exception as inproc_exc:
            tmp_png_path.unlink(missing_ok=True)
            print(f"[mac-mlx] mflux in-memory cache fallback to mflux.cli ({inproc_exc})", flush=True)
            cached_pipe = None
            cached_key = None
            _clear()
            cli_cmd = [
                sys.executable,
                "-m",
                "mflux.cli",
                "--model",
                model_name,
                "--prompt",
                prompt,
                "--width",
                str(width),
                "--height",
                str(height),
                "--steps",
                str(steps),
                "--output",
                tmp_png,
            ]
            if seed >= 0:
                cli_cmd.extend(["--seed", str(seed)])
            t_gen = time.monotonic()
            try:
                subprocess.run(cli_cmd, check=True)
                os.replace(tmp_png_path, out_png_path)
            except Exception:
                tmp_png_path.unlink(missing_ok=True)
                raise

        gen_sec = round(time.monotonic() - t_gen, 2)
        print(
            "MIRA_SUB_DONE " + json.dumps({"load_sec": load_sec, "gen_sec": gen_sec, "warm_hit": warm_hit and used_inproc, "seed": eff_seed}),
            flush=True,
        )
    except Exception as exc:
        print("MIRA_SUB_ERR " + str(exc).replace("\n", " "), flush=True)
"""

_H3_IMAGE_WARM_SUBWORKER = r"""
import gc, inspect, json, os, subprocess, sys, time
from pathlib import Path
try:
    import mlx.core as mx
except Exception:
    mx = None

def _clear():
    gc.collect()
    if mx is None:
        return
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()

def _load_h3_image_pipe(model_name: str):
    PipelineCls = None
    resolve_fn = None
    for mod_path in (
        "minimax_h3_mlx.pipeline",
        "minimax_h3_mlx",
        "minimax_h3_image_mlx.pipeline",
        "minimax_h3_image_mlx",
    ):
        try:
            m = __import__(mod_path, fromlist=["Pipeline", "MiniMaxH3Pipeline", "MiniMaxH3ImagePipeline"])
            for attr in ("Pipeline", "MiniMaxH3Pipeline", "MiniMaxH3ImagePipeline"):
                if hasattr(m, attr):
                    PipelineCls = getattr(m, attr)
                    break
            if PipelineCls is not None:
                break
        except Exception:
            continue
    for mod_path in (
        "minimax_h3_mlx.weights",
        "minimax_h3_mlx",
        "minimax_h3_image_mlx.weights",
        "minimax_h3_image_mlx",
    ):
        try:
            m = __import__(mod_path, fromlist=["resolve", "resolve_weights"])
            for attr in ("resolve", "resolve_weights"):
                if hasattr(m, attr) and callable(getattr(m, attr)):
                    resolve_fn = getattr(m, attr)
                    break
            if resolve_fn is not None:
                break
        except Exception:
            continue
    if PipelineCls is None:
        raise NotImplementedError("minimax-h3-image-mlx Pipeline API unavailable")
    weights = resolve_fn(model_name) if resolve_fn is not None else model_name
    if hasattr(PipelineCls, "from_pretrained"):
        return PipelineCls.from_pretrained(weights)
    sig = inspect.signature(PipelineCls.__init__)
    params = list(sig.parameters.keys())
    kw = {}
    if "stream" in sig.parameters:
        kw["stream"] = False
    if len(params) >= 2:
        return PipelineCls(weights, **kw)
    return PipelineCls(**kw)

def _invoke_h3_pipe(pipe, prompt: str, width: int, height: int, steps: int, eff_seed: int):
    fn = getattr(pipe, "generate", None) or getattr(pipe, "generate_image", None) or pipe
    sig = inspect.signature(fn)
    params = sig.parameters
    kw = {}
    if "width" in params:
        kw["width"] = width
    if "height" in params:
        kw["height"] = height
    if "size" in params and "width" not in params:
        kw["size"] = (width, height)
    if "seed" in params:
        kw["seed"] = eff_seed
    if "steps" in params:
        kw["steps"] = steps
    elif "num_inference_steps" in params:
        kw["num_inference_steps"] = steps
    if "prompt" in params:
        return fn(prompt=prompt, **kw)
    return fn(prompt, **kw)

cached_key = None
cached_pipe = None

print("MIRA_SUB_READY", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        cmd = req.get("cmd", "run")
        if cmd == "unload":
            cached_pipe = None
            cached_key = None
            _clear()
            print("MIRA_SUB_DONE {}", flush=True)
            continue

        model_name = str(req["model"])
        raw_model = str(req.get("raw_model") or model_name)
        prompt = str(req["prompt"])
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        steps = int(req.get("steps", 6))
        seed = int(req.get("seed", -1))
        eff_seed = seed if seed >= 0 else int(time.time() * 1000) % (2**31 - 1)
        out_png_path = Path(str(req["out_png"]))
        tmp_png_path = out_png_path.parent / f".tmp-{out_png_path.name}"
        tmp_png = str(tmp_png_path)
        cli_bin = str(req.get("cli_bin") or (Path(sys.executable).parent / "minimax-h3-mlx"))

        used_inproc = False
        load_sec = 0.0
        warm_hit = False
        t_gen = time.monotonic()
        try:
            t_load = time.monotonic()
            if cached_pipe is not None and cached_key == model_name:
                warm_hit = True
                print(f"[mac-mlx] WARM HIT: reusing resident MiniMax-H3-Image pipeline ({raw_model}, 0.0s load)", flush=True)
            else:
                if cached_pipe is not None:
                    cached_pipe = None
                    cached_key = None
                    _clear()
                print(f"[mac-mlx] loading MiniMax-H3-Image weights into Apple Silicon unified memory...", flush=True)
                cached_pipe = _load_h3_image_pipe(model_name)
                cached_key = model_name
                load_sec = round(time.monotonic() - t_load, 2)
                print(f"[mac-mlx] MiniMax-H3-Image pipeline loaded in {load_sec}s", flush=True)

            t_gen = time.monotonic()
            result = _invoke_h3_pipe(cached_pipe, prompt, width, height, steps, eff_seed)
            img = getattr(result, "image", None)
            if img is None and getattr(result, "images", None):
                img = result.images[0]
            if img is None:
                img = result
            if hasattr(img, "save"):
                save_sig = inspect.signature(img.save)
                if "path" in save_sig.parameters:
                    img.save(path=tmp_png)
                else:
                    img.save(tmp_png)
            else:
                raise NotImplementedError("unexpected MiniMax-H3-Image output object")
            os.replace(tmp_png_path, out_png_path)
            used_inproc = True
        except Exception as inproc_exc:
            tmp_png_path.unlink(missing_ok=True)
            print(f"[mac-mlx] MiniMax-H3-Image in-memory cache fallback to CLI ({inproc_exc})", flush=True)
            cached_pipe = None
            cached_key = None
            _clear()
            cli_cmd = [
                cli_bin,
                prompt,
                "--size",
                f"{width}x{height}",
                "--weights",
                raw_model,
                "-o",
                tmp_png,
            ]
            if seed >= 0:
                cli_cmd.extend(["--seed", str(seed)])
            t_gen = time.monotonic()
            try:
                subprocess.run(cli_cmd, check=True)
                os.replace(tmp_png_path, out_png_path)
            except Exception:
                tmp_png_path.unlink(missing_ok=True)
                raise

        gen_sec = round(time.monotonic() - t_gen, 2)
        print(
            "MIRA_SUB_DONE " + json.dumps({"load_sec": load_sec, "gen_sec": gen_sec, "warm_hit": warm_hit and used_inproc, "seed": eff_seed}),
            flush=True,
        )
    except Exception as exc:
        print("MIRA_SUB_ERR " + str(exc).replace("\n", " "), flush=True)
"""


class PersistentVenvWorker:
    """Manages a persistent JSON-line worker process inside an isolated modality venv."""

    def __init__(self, key: str, py_bin: Path, worker_code: str) -> None:
        self.key = key
        self.py_bin = py_bin
        self.worker_code = worker_code
        self.proc: subprocess.Popen[str] | None = None

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_started(self, emit: EmitFn) -> None:
        if self.is_alive():
            return
        self.stop()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            [str(self.py_bin), "-u", "-c", self.worker_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                self.stop()
                raise RuntimeError(f"warm {self.key} subworker exited during startup (rc={rc})")
            stripped = line.rstrip("\r\n")
            if stripped == "MIRA_SUB_READY":
                break
            emit(stripped)

    def call(self, payload: dict[str, Any], emit: EmitFn) -> dict[str, Any]:
        self.ensure_started(emit)
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                self.stop()
                raise RuntimeError(f"warm {self.key} subworker exited unexpectedly (rc={rc})")
            stripped = line.rstrip("\r\n")
            if stripped.startswith("MIRA_SUB_DONE "):
                return json.loads(stripped[len("MIRA_SUB_DONE ") :])
            if stripped.startswith("MIRA_SUB_ERR "):
                raise RuntimeError(stripped[len("MIRA_SUB_ERR ") :])
            emit(stripped)

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.write(json.dumps({"cmd": "unload"}) + "\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass


def _run_subprocess_streaming(
    cmd: list[str],
    emit: EmitFn,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        emit(line.rstrip("\r\n"))
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


class WarmMacMlxEngine:
    """Holds at most one warm Apple Silicon MLX worker in unified memory and auto-exits after `idle_ttl`."""

    def __init__(self, idle_ttl: int) -> None:
        self.idle_ttl = max(0, idle_ttl)
        self._lock = threading.Lock()
        self._last_used = time.monotonic()
        self._busy = False
        self._loaded_task: str | None = None
        self._loaded_model: str | None = None
        self._subworker: PersistentVenvWorker | None = None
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
                print(
                    f"[mac-mlx] idle for {self.idle_ttl}s; exiting warm worker to free 100% unified memory",
                    flush=True,
                )
                if self._shutdown_cb:
                    self._shutdown_cb()
                os._exit(0)

    def _unload_locked(self) -> None:
        if self._subworker is not None:
            self._subworker.stop()
            self._subworker = None
        self._loaded_task = None
        self._loaded_model = None
        clear_mlx_cache()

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
                "loaded_task": self._loaded_task,
                "loaded_model": self._loaded_model,
                "idle_secs": 0.0 if touch else idle_for,
                "ttl_remaining_secs": remaining,
                "idle_ttl_secs": self.idle_ttl,
            }

    def _ensure_subworker_locked(
        self, key: str, py_bin: Path, code: str
    ) -> PersistentVenvWorker:
        if self._subworker is not None and self._subworker.key == key and self._subworker.is_alive():
            return self._subworker
        if self._subworker is not None:
            self._unload_locked()
        self._subworker = PersistentVenvWorker(key, py_bin, code)
        return self._subworker

    def run_job(self, req: dict[str, Any], emit: EmitFn = default_emit) -> dict[str, Any]:
        with self._lock:
            self._busy = True
            self._last_used = time.monotonic()
            try:
                task = str(req.get("task") or "").strip().lower()
                model = str(req.get("model") or "").strip()
                prompt = str(req.get("prompt") or "")
                if task not in ("music", "image", "video"):
                    raise ValueError(f"unsupported task: {task}")
                if not model or not prompt:
                    raise ValueError("model and prompt are required")

                out_dir = Path(str(req.get("out_dir") or os.environ.get("MIRA_OUT_DIR", ".")))
                out_dir.mkdir(parents=True, exist_ok=True)

                if task == "music":
                    return self._run_music_locked(req, model, prompt, out_dir, emit)
                if task == "image":
                    return self._run_image_locked(req, model, prompt, out_dir, emit)
                return self._run_video_locked(req, model, prompt, out_dir, emit)
            finally:
                self._busy = False
                self._last_used = time.monotonic()

    def _run_music_locked(
        self,
        req: dict[str, Any],
        model: str,
        prompt: str,
        out_dir: Path,
        emit: EmitFn,
    ) -> dict[str, Any]:
        lyrics = str(req.get("lyrics") or "[Instrumental]")
        duration = int(req.get("duration", 30))
        steps = int(req.get("steps", 30))
        seed = int(req.get("seed", -1))

        model_path = resolve_weights(model, emit)
        py_bin = ensure_isolated_venv(
            "mlx-music3",
            [
                "mlx-audio @ git+https://github.com/Blaizzy/mlx-audio.git@784b29e2691a93ca7483147d86f61859dfaa6296",
                "soundfile",
            ],
            emit,
        )
        out_wav = out_dir / "music.wav"
        emit_progress(30, 100, "generating stereo music on Apple Silicon MLX", emit)
        emit(f"[mac-mlx] running MiniMax-Music3 ({duration}s, {steps} steps)...")

        warm_hit = False
        load_sec = 0.0
        eff_seed = seed
        t0 = time.monotonic()
        if self.idle_ttl > 0:
            try:
                worker = self._ensure_subworker_locked("mlx-music3", py_bin, _MUSIC3_WARM_SUBWORKER)
                res = worker.call(
                    {
                        "cmd": "run",
                        "model_path": model_path,
                        "prompt": prompt,
                        "lyrics": lyrics,
                        "duration": duration,
                        "steps": steps,
                        "seed": seed,
                        "out_wav": str(out_wav),
                    },
                    emit,
                )
                load_sec = float(res.get("load_sec", 0.0))
                gen_sec = float(res.get("gen_sec", round(time.monotonic() - t0, 2)))
                warm_hit = bool(res.get("warm_hit", False))
                eff_seed = int(res.get("seed", seed))
                self._loaded_task = "music"
                self._loaded_model = model
            except Exception as exc:
                emit(f"[mac-mlx] warm Music3 subworker fallback to CLI ({exc})")
                self._unload_locked()
                tmp_wav = out_dir / f".tmp-{out_wav.name}"
                cmd = [
                    str(py_bin),
                    "-m",
                    "mlx_audio.music.generate",
                    "--model",
                    model_path,
                    "--caption",
                    prompt,
                    "--lyrics",
                    lyrics,
                    "--duration",
                    str(duration),
                    "--steps",
                    str(steps),
                    "--output",
                    str(tmp_wav),
                ]
                if seed >= 0:
                    cmd.extend(["--seed", str(seed)])
                try:
                    _run_subprocess_streaming(cmd, emit)
                    os.replace(tmp_wav, out_wav)
                except Exception:
                    tmp_wav.unlink(missing_ok=True)
                    raise
                gen_sec = round(time.monotonic() - t0, 2)
        else:
            tmp_wav = out_dir / f".tmp-{out_wav.name}"
            cmd = [
                str(py_bin),
                "-m",
                "mlx_audio.music.generate",
                "--model",
                model_path,
                "--caption",
                prompt,
                "--lyrics",
                lyrics,
                "--duration",
                str(duration),
                "--steps",
                str(steps),
                "--output",
                str(tmp_wav),
            ]
            if seed >= 0:
                cmd.extend(["--seed", str(seed)])
            try:
                _run_subprocess_streaming(cmd, emit)
                os.replace(tmp_wav, out_wav)
            except Exception:
                tmp_wav.unlink(missing_ok=True)
                raise
            gen_sec = round(time.monotonic() - t0, 2)

        meta = {
            "modality": "music",
            "model": model,
            "prompt": prompt,
            "lyrics": lyrics,
            "duration_sec": duration,
            "steps": steps,
            "seed": eff_seed,
            "warm_hit": warm_hit,
            "load_sec": load_sec,
            "gen_sec": gen_sec,
            "artifact": out_wav.name,
        }
        _atomic_write_text(
            out_dir / "metadata.json",
            json.dumps(meta, ensure_ascii=False, indent=2),
        )
        emit_progress(100, 100, "completed", emit)
        emit(
            f"[mac-mlx] music saved to {out_wav} in {gen_sec}s (load={load_sec}s, warm_hit={warm_hit})"
        )
        return meta

    def _run_image_locked(
        self,
        req: dict[str, Any],
        model: str,
        prompt: str,
        out_dir: Path,
        emit: EmitFn,
    ) -> dict[str, Any]:
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        steps = int(req.get("steps", 30))
        seed = int(req.get("seed", -1))

        out_png = out_dir / "output.png"
        lower = model.lower()
        t0 = time.monotonic()
        warm_hit = False
        load_sec = 0.0
        eff_seed = seed

        is_h3_image = "minimax-h3" in lower or "h3-image" in lower
        if is_h3_image:
            py_bin = ensure_isolated_venv(
                "minimax-h3-image-mlx",
                ["git+https://github.com/felix-ab/minimax-h3-image-mlx"],
                emit,
            )
            model_path = resolve_weights(model, emit)
            emit_progress(25, 100, f"generating with {model} on Apple Silicon MLX", emit)
            cli_bin = py_bin.parent / "minimax-h3-mlx"
            if self.idle_ttl > 0:
                try:
                    worker = self._ensure_subworker_locked(
                        "minimax-h3-image-mlx", py_bin, _H3_IMAGE_WARM_SUBWORKER
                    )
                    res = worker.call(
                        {
                            "cmd": "run",
                            "model": model_path,
                            "raw_model": model,
                            "prompt": prompt,
                            "width": width,
                            "height": height,
                            "steps": steps,
                            "seed": seed,
                            "out_png": str(out_png),
                            "cli_bin": str(cli_bin),
                        },
                        emit,
                    )
                    load_sec = float(res.get("load_sec", 0.0))
                    gen_sec = float(res.get("gen_sec", round(time.monotonic() - t0, 2)))
                    warm_hit = bool(res.get("warm_hit", False))
                    eff_seed = int(res.get("seed", seed))
                    self._loaded_task = "image"
                    self._loaded_model = model
                except Exception as exc:
                    emit(f"[mac-mlx] warm MiniMax-H3-Image subworker fallback to CLI ({exc})")
                    self._unload_locked()
                    tmp_png = out_dir / f".tmp-{out_png.name}"
                    cmd = [
                        str(cli_bin),
                        prompt,
                        "--size",
                        f"{width}x{height}",
                        "--weights",
                        model,
                        "-o",
                        str(tmp_png),
                    ]
                    if seed >= 0:
                        cmd.extend(["--seed", str(seed)])
                    try:
                        _run_subprocess_streaming(cmd, emit)
                        os.replace(tmp_png, out_png)
                    except Exception:
                        tmp_png.unlink(missing_ok=True)
                        raise
                    gen_sec = round(time.monotonic() - t0, 2)
            else:
                if self._subworker is not None:
                    self._unload_locked()
                tmp_png = out_dir / f".tmp-{out_png.name}"
                cmd = [
                    str(cli_bin),
                    prompt,
                    "--size",
                    f"{width}x{height}",
                    "--weights",
                    model,
                    "-o",
                    str(tmp_png),
                ]
                if seed >= 0:
                    cmd.extend(["--seed", str(seed)])
                try:
                    _run_subprocess_streaming(cmd, emit)
                    os.replace(tmp_png, out_png)
                except Exception:
                    tmp_png.unlink(missing_ok=True)
                    raise
                gen_sec = round(time.monotonic() - t0, 2)
        else:
            py_bin = ensure_isolated_venv("mflux", ["mflux>=0.10.0"], emit)
            emit_progress(25, 100, f"generating with mflux ({model})", emit)
            if self.idle_ttl > 0:
                try:
                    worker = self._ensure_subworker_locked("mflux", py_bin, _MFLUX_WARM_SUBWORKER)
                    res = worker.call(
                        {
                            "cmd": "run",
                            "model": model,
                            "prompt": prompt,
                            "width": width,
                            "height": height,
                            "steps": steps,
                            "seed": seed,
                            "out_png": str(out_png),
                        },
                        emit,
                    )
                    load_sec = float(res.get("load_sec", 0.0))
                    gen_sec = float(res.get("gen_sec", round(time.monotonic() - t0, 2)))
                    warm_hit = bool(res.get("warm_hit", False))
                    eff_seed = int(res.get("seed", seed))
                    self._loaded_task = "image"
                    self._loaded_model = model
                except Exception as exc:
                    emit(f"[mac-mlx] warm mflux subworker fallback to CLI ({exc})")
                    self._unload_locked()
                    tmp_png = out_dir / f".tmp-{out_png.name}"
                    cmd = [
                        str(py_bin),
                        "-m",
                        "mflux.cli",
                        "--model",
                        model,
                        "--prompt",
                        prompt,
                        "--width",
                        str(width),
                        "--height",
                        str(height),
                        "--steps",
                        str(steps),
                        "--output",
                        str(tmp_png),
                    ]
                    if seed >= 0:
                        cmd.extend(["--seed", str(seed)])
                    try:
                        _run_subprocess_streaming(cmd, emit)
                        os.replace(tmp_png, out_png)
                    except Exception:
                        tmp_png.unlink(missing_ok=True)
                        raise
                    gen_sec = round(time.monotonic() - t0, 2)
            else:
                tmp_png = out_dir / f".tmp-{out_png.name}"
                cmd = [
                    str(py_bin),
                    "-m",
                    "mflux.cli",
                    "--model",
                    model,
                    "--prompt",
                    prompt,
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--steps",
                    str(steps),
                    "--output",
                    str(tmp_png),
                ]
                if seed >= 0:
                    cmd.extend(["--seed", str(seed)])
                try:
                    _run_subprocess_streaming(cmd, emit)
                    os.replace(tmp_png, out_png)
                except Exception:
                    tmp_png.unlink(missing_ok=True)
                    raise
                gen_sec = round(time.monotonic() - t0, 2)

        meta: dict[str, Any] = {
            "modality": "image",
            "model": model,
            "prompt": prompt,
            "width": width,
            "height": height,
            "warm_hit": warm_hit,
            "load_sec": load_sec,
            "gen_sec": gen_sec,
            "artifact": out_png.name,
        }
        if not is_h3_image:
            meta["steps"] = steps
        if eff_seed >= 0:
            meta["seed"] = eff_seed

        unsupported_keys = (
            ("steps", "guidance", "negative_prompt", "strength", "lora", "lora_scale")
            if is_h3_image
            else ("guidance", "negative_prompt", "strength", "lora", "lora_scale")
        )
        ignored_params = {
            k: req[k]
            for k in unsupported_keys
            if k in req and req[k] is not None and req[k] != ""
        }
        if ignored_params:
            meta["ignored_params"] = ignored_params

        _atomic_write_text(
            out_dir / "metadata.json",
            json.dumps(meta, ensure_ascii=False, indent=2),
        )
        emit_progress(100, 100, "completed", emit)
        emit(
            f"[mac-mlx] image saved to {out_png} in {gen_sec}s (load={load_sec}s, warm_hit={warm_hit})"
        )
        return meta

    def _run_video_locked(
        self,
        req: dict[str, Any],
        model: str,
        prompt: str,
        out_dir: Path,
        emit: EmitFn,
    ) -> dict[str, Any]:
        # Free any warm Music3/mflux subworker before heavy video synthesis
        if self._subworker is not None:
            self._unload_locked()

        model_path = resolve_weights(model, emit)
        cache_root = Path(os.environ.get("MIRA_MAC_CACHE", os.path.expanduser("~/.cache/mira/mac-mlx")))
        repo_dir = cache_root / "repos" / "minimax-h3-mlx"
        if not repo_dir.is_dir():
            repo_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/PipeNetwork/minimax-h3-mlx", str(repo_dir)],
                check=True,
            )
        req_file = repo_dir / "requirements.txt"
        pkgs = ["mlx", "safetensors", "transformers", "huggingface_hub", "numpy", "pillow", "imageio", "imageio-ffmpeg"]
        if req_file.is_file():
            pkgs = ["-r", str(req_file)]
        py_bin = ensure_isolated_venv("minimax-h3-mlx", pkgs, emit)
        out_mp4 = out_dir / "output.mp4"
        tmp_mp4 = out_dir / f".tmp-{out_mp4.name}"
        emit_progress(25, 100, f"generating video+audio with {model} on Apple Silicon MLX", emit)

        t0 = time.monotonic()
        cmd = [
            str(py_bin),
            str(repo_dir / "scripts" / "generate.py"),
            prompt,
            "-o",
            str(tmp_mp4),
        ]
        env = os.environ.copy()
        env["MINIMAX_H3_WEIGHTS"] = model_path
        try:
            _run_subprocess_streaming(cmd, emit, cwd=str(repo_dir), env=env)
            os.replace(tmp_mp4, out_mp4)
        except Exception:
            tmp_mp4.unlink(missing_ok=True)
            raise
        gen_sec = round(time.monotonic() - t0, 2)
        meta: dict[str, Any] = {
            "modality": "video",
            "model": model,
            "prompt": prompt,
            "gen_sec": gen_sec,
            "artifact": out_mp4.name,
        }
        ignored_params = {
            k: req[k]
            for k in ("width", "height", "num_frames", "fps", "steps", "guidance", "seed", "negative_prompt", "lora", "lora_scale")
            if k in req and req[k] is not None and req[k] != "" and not (k == "seed" and int(req[k]) < 0)
        }
        if ignored_params:
            meta["ignored_params"] = ignored_params
        _atomic_write_text(
            out_dir / "metadata.json",
            json.dumps(meta, ensure_ascii=False, indent=2),
        )
        emit_progress(100, 100, "completed", emit)
        emit(f"[mac-mlx] video saved to {out_mp4} in {gen_sec}s")
        return meta


def serve_warm(host: str, port: int, idle_ttl: int) -> None:
    engine = WarmMacMlxEngine(idle_ttl=idle_ttl)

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
    print(f"[mac-mlx] warm server listening on http://{host}:{port} (idle_ttl={idle_ttl}s)", flush=True)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mira Mac Apple Silicon MLX Runner")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18092)
    parser.add_argument("--idle-ttl", type=int, default=300)
    parser.add_argument("--task", choices=["music", "image", "video"])
    parser.add_argument("--model", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=-1)
    args = parser.parse_args()

    if args.serve:
        serve_warm(args.host, args.port, args.idle_ttl)
        return

    if not args.task or not args.model or not args.prompt:
        parser.error("--task, --model, and --prompt are required in one-shot mode")

    engine = WarmMacMlxEngine(idle_ttl=0)
    engine.run_job(
        {
            "task": args.task,
            "model": args.model,
            "prompt": args.prompt,
            "lyrics": args.lyrics,
            "duration": args.duration,
            "width": args.width,
            "height": args.height,
            "num_frames": args.num_frames,
            "steps": args.steps,
            "seed": args.seed,
            "out_dir": os.environ.get("MIRA_OUT_DIR", "."),
        }
    )
    engine.unload()


if __name__ == "__main__":
    main()
