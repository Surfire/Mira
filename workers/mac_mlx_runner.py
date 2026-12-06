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
"""Ephemeral Apple Silicon MLX runner for local Music, Image, and Video generation.

Zero permanent memory footprint: resolves quantized MLX weights from ModelScope
domestic CDN first (falling back to HF_ENDPOINT), delegates to the specialized
isolated MLX tool/venv per modality, writes artifacts into `MIRA_OUT_DIR`, and
exits cleanly so 100% of Apple Silicon unified memory is returned immediately.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def emit_progress(step: int, total: int, phase: str) -> None:
    pct = round((step / total) * 100.0, 1) if total > 0 else 0.0
    print(
        f"MIRA_PROGRESS {json.dumps({'step': step, 'total': total, 'pct': pct, 'phase': phase}, ensure_ascii=False)}",
        flush=True,
    )


def resolve_weights(model_id: str) -> str:
    local = Path(os.path.expanduser(model_id))
    if local.exists():
        return str(local)

    repo_id = model_id.removeprefix("modelscope:").removeprefix("hf:")
    ms_cache = Path(
        os.environ.get(
            "MODELSCOPE_CACHE",
            os.path.expanduser("~/.cache/mira/mac-mlx/modelscope"),
        )
    )
    direct_cached = ms_cache / "models" / repo_id
    if direct_cached.is_dir() and any(direct_cached.glob("*.safetensors")):
        print(f"[mac-mlx] using cached ModelScope weights: {direct_cached}", flush=True)
        return str(direct_cached)

    if os.environ.get("MIRA_PREFER_MODELSCOPE", "1") == "1" and "/" in repo_id:
        try:
            req = urllib.request.Request(
                f"https://www.modelscope.cn/api/v1/models/{repo_id}",
                headers={"User-Agent": "Mira/0.1"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if data.get("Code") == 200:
                    from modelscope import snapshot_download

                    emit_progress(5, 100, f"downloading {repo_id} via ModelScope")
                    print(f"[mac-mlx] downloading {repo_id} via ModelScope domestic CDN...", flush=True)
                    t0 = time.monotonic()
                    path = snapshot_download(repo_id, cache_dir=str(ms_cache))
                    print(f"[mac-mlx] ModelScope ready in {time.monotonic() - t0:.1f}s -> {path}", flush=True)
                    return str(path)
        except Exception as exc:
            print(f"[mac-mlx] ModelScope probe/download fallback to HF_ENDPOINT: {exc}", flush=True)

    return repo_id


def ensure_isolated_venv(name: str, packages: list[str]) -> Path:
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

    emit_progress(10, 100, f"preparing isolated MLX env ({name})")
    print(f"[mac-mlx] bootstrapping isolated venv {venv_dir}...", flush=True)
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if not py_bin.is_file():
        subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_dir)], check=True)
    subprocess.run(
        [uv_bin, "pip", "install", "--python", str(py_bin), *packages],
        check=True,
    )
    stamp.write_text(json.dumps(packages))
    return py_bin


def run_music(args: argparse.Namespace, out_dir: Path) -> None:
    model_path = resolve_weights(args.model)
    py_bin = ensure_isolated_venv(
        "mlx-music3",
        [
            "mlx-audio @ git+https://github.com/Blaizzy/mlx-audio.git@784b29e2691a93ca7483147d86f61859dfaa6296",
            "soundfile",
        ],
    )
    out_wav = out_dir / "music.wav"
    emit_progress(30, 100, "generating stereo music on Apple Silicon MLX")

    t0 = time.monotonic()
    cmd = [
        str(py_bin),
        "-m",
        "mlx_audio.music.generate",
        "--model",
        model_path,
        "--caption",
        args.prompt,
        "--lyrics",
        args.lyrics or "[Instrumental]",
        "--duration",
        str(args.duration),
        "--steps",
        str(args.steps),
        "--output",
        str(out_wav),
    ]
    if args.seed >= 0:
        cmd.extend(["--seed", str(args.seed)])

    print(f"[mac-mlx] running MiniMax-Music3 ({args.duration}s, {args.steps} steps)...", flush=True)
    subprocess.run(cmd, check=True)
    gen_sec = round(time.monotonic() - t0, 2)

    meta = {
        "modality": "music",
        "model": args.model,
        "prompt": args.prompt,
        "lyrics": args.lyrics,
        "duration_sec": args.duration,
        "steps": args.steps,
        "seed": args.seed,
        "gen_sec": gen_sec,
        "artifact": out_wav.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    emit_progress(100, 100, "completed")
    print(f"[mac-mlx] music saved to {out_wav} in {gen_sec}s", flush=True)


def run_image(args: argparse.Namespace, out_dir: Path) -> None:
    out_png = out_dir / "output.png"
    lower = args.model.lower()
    t0 = time.monotonic()

    if "minimax-h3" in lower or "h3-image" in lower:
        py_bin = ensure_isolated_venv(
            "minimax-h3-image-mlx",
            ["git+https://github.com/felix-ab/minimax-h3-image-mlx"],
        )
        emit_progress(25, 100, f"generating with {args.model} on Apple Silicon MLX")
        cli_bin = py_bin.parent / "minimax-h3-mlx"
        cmd = [
            str(cli_bin),
            args.prompt,
            "--size",
            f"{args.width}x{args.height}",
            "--weights",
            args.model,
            "-o",
            str(out_png),
        ]
        if args.seed >= 0:
            cmd.extend(["--seed", str(args.seed)])
        subprocess.run(cmd, check=True)
    else:
        py_bin = ensure_isolated_venv("mflux", ["mflux>=0.10.0"])
        emit_progress(25, 100, f"generating with mflux ({args.model})")
        cmd = [
            str(py_bin),
            "-m",
            "mflux.cli",
            "--model",
            args.model,
            "--prompt",
            args.prompt,
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--steps",
            str(args.steps),
            "--output",
            str(out_png),
        ]
        if args.seed >= 0:
            cmd.extend(["--seed", str(args.seed)])
        subprocess.run(cmd, check=True)

    gen_sec = round(time.monotonic() - t0, 2)
    meta = {
        "modality": "image",
        "model": args.model,
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "seed": args.seed,
        "gen_sec": gen_sec,
        "artifact": out_png.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    emit_progress(100, 100, "completed")
    print(f"[mac-mlx] image saved to {out_png} in {gen_sec}s", flush=True)


def run_video(args: argparse.Namespace, out_dir: Path) -> None:
    model_path = resolve_weights(args.model)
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
    py_bin = ensure_isolated_venv("minimax-h3-mlx", pkgs)
    out_mp4 = out_dir / "output.mp4"
    emit_progress(25, 100, f"generating video+audio with {args.model} on Apple Silicon MLX")

    t0 = time.monotonic()
    cmd = [
        str(py_bin),
        str(repo_dir / "scripts" / "generate.py"),
        args.prompt,
        "-o",
        str(out_mp4),
    ]
    env = os.environ.copy()
    env["MINIMAX_H3_WEIGHTS"] = model_path
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    gen_sec = round(time.monotonic() - t0, 2)
    meta = {
        "modality": "video",
        "model": args.model,
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "num_frames": args.num_frames,
        "steps": args.steps,
        "gen_sec": gen_sec,
        "artifact": out_mp4.name,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    emit_progress(100, 100, "completed")
    print(f"[mac-mlx] video saved to {out_mp4} in {gen_sec}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mira Mac Apple Silicon MLX Runner")
    parser.add_argument("--task", choices=["music", "image", "video"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=-1)
    args = parser.parse_args()

    out_dir = Path(os.environ.get("MIRA_OUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "music":
        run_music(args, out_dir)
    elif args.task == "image":
        run_image(args, out_dir)
    else:
        run_video(args, out_dir)


if __name__ == "__main__":
    main()
