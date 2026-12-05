#!/usr/bin/env python3
"""Isolated loopback HTTP worker for local MLX-Audio Qwen3-TTS voice cloning & custom voices.

Runs strictly inside its own dedicated Python virtual environment so ML dependencies
never pollute the Rust control plane or other workers. Supports lazy model loading
and automatic idle memory release.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model


class TtsRuntime:
    def __init__(
        self,
        clone_model_dir: str,
        custom_voice_model_dir: str,
        idle_unload_secs: int,
    ) -> None:
        self.clone_model_dir = clone_model_dir
        self.custom_voice_model_dir = custom_voice_model_dir
        self.idle_unload_secs = max(0, idle_unload_secs)
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._last_used = time.monotonic()

        if self.idle_unload_secs > 0:
            t = threading.Thread(target=self._idle_watchdog, daemon=True)
            t.start()

    def _idle_watchdog(self) -> None:
        while True:
            time.sleep(15)
            with self._lock:
                if (
                    self._models
                    and self.idle_unload_secs > 0
                    and (time.monotonic() - self._last_used) >= self.idle_unload_secs
                ):
                    self._unload_locked()

    def _unload_locked(self) -> None:
        if not self._models:
            return
        self._models.clear()
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        print("[tts-worker] unloaded TTS models and cleared Metal cache", flush=True)

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "loaded_modes": sorted(self._models.keys()),
                "idle_secs": round(time.monotonic() - self._last_used, 1),
            }

    def _get_model_locked(self, mode: str) -> Any:
        if mode in self._models:
            return self._models[mode]
        model_dir = (
            self.clone_model_dir if mode == "clone" else self.custom_voice_model_dir
        )
        if not model_dir or not Path(model_dir).exists():
            raise RuntimeError(f"TTS model directory not configured or missing for mode={mode}: {model_dir}")
        # Keep at most one TTS checkpoint resident at a time
        if self._models:
            self._unload_locked()
        t0 = time.monotonic()
        print(f"[tts-worker] loading mode={mode} from {model_dir}", flush=True)
        model = load_model(model_path=model_dir)
        self._models[mode] = model
        print(
            f"[tts-worker] loaded mode={mode} in {time.monotonic() - t0:.2f}s",
            flush=True,
        )
        return model

    def synthesize(self, req: dict[str, Any]) -> dict[str, Any]:
        text = str(req.get("text") or "").strip()
        if not text:
            raise ValueError("text must not be empty")
        mode = str(req.get("mode") or "clone").lower()
        if mode not in ("clone", "custom"):
            raise ValueError(f"unsupported TTS mode: {mode}")

        output_path = Path(str(req["output_path"]))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        language = str(req.get("language") or "chinese")
        temperature = float(req.get("temperature", 0.55))
        max_tokens = int(req.get("max_tokens", 1400))
        seed = req.get("seed")
        loudnorm = bool(req.get("loudnorm", True))

        with self._lock:
            self._last_used = time.monotonic()
            model = self._get_model_locked(mode)
            if seed is not None:
                mx.random.seed(int(seed))

            t0 = time.monotonic()
            parts: list[np.ndarray] = []
            sample_rate = 24000

            if mode == "clone":
                ref_audio = str(req.get("ref_audio") or "").strip()
                ref_text = str(req.get("ref_text") or "").strip()
                if not ref_audio or not Path(ref_audio).is_file():
                    raise ValueError(f"ref_audio not found: {ref_audio}")
                gen = model.generate(
                    text=text,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    lang_code=language,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    verbose=False,
                )
            else:
                speaker = str(req.get("speaker") or "Vivian")
                instruct = req.get("instruct")
                if hasattr(model, "generate_custom_voice"):
                    sig = inspect.signature(model.generate_custom_voice)
                    kwargs: dict[str, Any] = {
                        "text": text,
                        "speaker": speaker,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if "language" in sig.parameters:
                        kwargs["language"] = language
                    elif "lang_code" in sig.parameters:
                        kwargs["lang_code"] = language
                    if instruct and "instruct" in sig.parameters:
                        kwargs["instruct"] = str(instruct)
                    if "verbose" in sig.parameters:
                        kwargs["verbose"] = False
                    gen = model.generate_custom_voice(**kwargs)
                else:
                    kwargs = {
                        "text": text,
                        "voice": speaker,
                        "lang_code": language,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "verbose": False,
                    }
                    if instruct:
                        kwargs["instruct"] = str(instruct)
                    gen = model.generate(**kwargs)

            for chunk in gen:
                mx.eval(chunk.audio)
                if getattr(chunk, "sample_rate", None):
                    sample_rate = int(chunk.sample_rate)
                arr = np.asarray(chunk.audio, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    parts.append(arr)

            if not parts:
                raise RuntimeError("TTS engine produced zero audio samples")

            audio = np.concatenate(parts)
            duration_sec = float(audio.size) / float(sample_rate)
            pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

            with tempfile.NamedTemporaryFile(
                suffix=".wav", dir=str(output_path.parent), delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)

            try:
                with wave.open(str(tmp_path), "wb") as wf:
                    wf.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                    wf.writeframes(pcm)

                ffmpeg_bin = shutil.which("ffmpeg")
                if loudnorm and ffmpeg_bin:
                    subprocess.run(
                        [
                            ffmpeg_bin,
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(tmp_path),
                            "-af",
                            "loudnorm=I=-18:TP=-2:LRA=9",
                            "-ar",
                            str(sample_rate),
                            str(output_path),
                        ],
                        check=True,
                    )
                    tmp_path.unlink(missing_ok=True)
                else:
                    os.replace(tmp_path, output_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            elapsed_sec = time.monotonic() - t0
            self._last_used = time.monotonic()
            rtf = elapsed_sec / duration_sec if duration_sec > 0 else 0.0
            return {
                "ok": True,
                "output_path": str(output_path),
                "duration_sec": round(duration_sec, 3),
                "elapsed_sec": round(elapsed_sec, 3),
                "rtf": round(rtf, 3),
                "sample_rate": sample_rate,
            }


def make_handler(runtime: TtsRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, runtime.status())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                if self.path == "/unload":
                    runtime.unload()
                    self._send(200, {"ok": True})
                elif self.path == "/synthesize":
                    req = json.loads(body.decode("utf-8"))
                    res = runtime.synthesize(req)
                    self._send(200, res)
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(500, {"ok": False, "error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--clone-model-dir", default="")
    parser.add_argument("--custom-voice-model-dir", default="")
    parser.add_argument("--idle-unload-secs", type=int, default=600)
    args = parser.parse_args()

    runtime = TtsRuntime(
        clone_model_dir=args.clone_model_dir,
        custom_voice_model_dir=args.custom_voice_model_dir,
        idle_unload_secs=args.idle_unload_secs,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[tts-worker] listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
