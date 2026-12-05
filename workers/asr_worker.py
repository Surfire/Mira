#!/usr/bin/env python3
"""Isolated loopback HTTP worker for local MLX-Audio Qwen3-ASR transcription & verification.

Runs inside the dedicated ASR virtual environment, loads the model lazily, and
releases Metal memory after idle timeout.
"""

from __future__ import annotations

import argparse
import gc
import json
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
from mlx_audio.stt.utils import load_model


def _probe_wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return float(frames) / float(rate) if rate > 0 else 0.0
    except Exception:
        return 0.0


class AsrRuntime:
    def __init__(self, model_path: str, idle_unload_secs: int) -> None:
        self.model_path = model_path
        self.idle_unload_secs = max(0, idle_unload_secs)
        self._lock = threading.Lock()
        self._model: Any = None
        self._last_used = time.monotonic()

        if self.idle_unload_secs > 0:
            t = threading.Thread(target=self._idle_watchdog, daemon=True)
            t.start()

    def _idle_watchdog(self) -> None:
        while True:
            time.sleep(15)
            with self._lock:
                if (
                    self._model is not None
                    and self.idle_unload_secs > 0
                    and (time.monotonic() - self._last_used) >= self.idle_unload_secs
                ):
                    self._unload_locked()

    def _unload_locked(self) -> None:
        if self._model is None:
            return
        self._model = None
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        print("[asr-worker] unloaded ASR model and cleared Metal cache", flush=True)

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "loaded": self._model is not None,
                "idle_secs": round(time.monotonic() - self._last_used, 1),
            }

    def _get_model_locked(self) -> Any:
        if self._model is None:
            t0 = time.monotonic()
            print(f"[asr-worker] loading {self.model_path}", flush=True)
            self._model = load_model(self.model_path)
            print(
                f"[asr-worker] loaded in {time.monotonic() - t0:.2f}s",
                flush=True,
            )
        return self._model

    def transcribe(self, req: dict[str, Any]) -> dict[str, Any]:
        audio_path = Path(str(req.get("audio_path") or ""))
        if not audio_path.is_file():
            raise ValueError(f"audio_path does not exist: {audio_path}")

        language = str(req.get("language") or "Chinese")
        converted_tmp: Path | None = None
        input_path = audio_path

        # Convert non-WAV containers (mp3/m4a/mp4/mov/ogg/webm) cleanly to 16k mono WAV
        if audio_path.suffix.lower() != ".wav":
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    converted_tmp = Path(tmp.name)
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(audio_path),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(converted_tmp),
                    ],
                    check=True,
                )
                input_path = converted_tmp

        try:
            duration_sec = _probe_wav_duration(input_path)
            with self._lock:
                self._last_used = time.monotonic()
                model = self._get_model_locked()
                t0 = time.monotonic()
                if language.lower() in ("auto", ""):
                    res = model.generate(str(input_path))
                else:
                    res = model.generate(str(input_path), language=language)
                elapsed_sec = time.monotonic() - t0
                self._last_used = time.monotonic()

            text = str(getattr(res, "text", "") or "").strip()
            raw_segments = getattr(res, "segments", None) or []
            segments: list[dict[str, Any]] = []
            for seg in raw_segments:
                if isinstance(seg, dict):
                    segments.append(
                        {
                            "start": float(seg.get("start", 0.0)),
                            "end": float(seg.get("end", 0.0)),
                            "text": str(seg.get("text", "")),
                        }
                    )
            if not segments and text:
                segments.append(
                    {"start": 0.0, "end": round(duration_sec, 3), "text": text}
                )
            rtf = elapsed_sec / duration_sec if duration_sec > 0 else 0.0
            return {
                "ok": True,
                "text": text,
                "segments": segments,
                "duration_sec": round(duration_sec, 3),
                "elapsed_sec": round(elapsed_sec, 3),
                "rtf": round(rtf, 3),
            }
        finally:
            if converted_tmp is not None:
                converted_tmp.unlink(missing_ok=True)


def make_handler(runtime: AsrRuntime) -> type[BaseHTTPRequestHandler]:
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
                elif self.path == "/transcribe":
                    req = json.loads(body.decode("utf-8"))
                    res = runtime.transcribe(req)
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
    parser.add_argument("--model", required=True)
    parser.add_argument("--idle-unload-secs", type=int, default=600)
    args = parser.parse_args()

    runtime = AsrRuntime(
        model_path=args.model,
        idle_unload_secs=args.idle_unload_secs,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[asr-worker] listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
