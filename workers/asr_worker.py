#!/usr/bin/env python3
"""Isolated loopback HTTP worker for local MLX-Audio Qwen3-ASR transcription & verification.

Runs inside the dedicated ASR virtual environment, loads the model lazily, and
releases Metal memory after idle timeout.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import shutil
import signal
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
    def __init__(
        self,
        model_path: str,
        idle_unload_secs: int,
        idle_check_interval: float | None = None,
    ) -> None:
        self.model_path = model_path
        self.idle_unload_secs = max(0, idle_unload_secs)
        self._state_lock = threading.Lock()
        # Route all MLX operations through a single persistent OS thread so MLX
        # streams and thread-local Metal/compiler state remain pinned to one thread.
        self._mlx_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mlx-worker",
        )
        self._model: Any = None
        self._loaded = False
        self._last_used = time.monotonic()
        self._in_flight = 0
        self._stop_event = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._idle_check_interval = (
            float(idle_check_interval)
            if idle_check_interval is not None
            else (
                min(15.0, max(0.1, float(self.idle_unload_secs) / 2.0))
                if self.idle_unload_secs > 0
                else 15.0
            )
        )

        if self.idle_unload_secs > 0:
            self._watchdog_thread = threading.Thread(
                target=self._idle_watchdog,
                name="asr-idle-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _idle_watchdog(self) -> None:
        while not self._stop_event.wait(self._idle_check_interval):
            with self._state_lock:
                should_check = (
                    self._loaded
                    and self._in_flight == 0
                    and self.idle_unload_secs > 0
                    and (time.monotonic() - self._last_used) >= self.idle_unload_secs
                )
            if should_check:
                try:
                    self._mlx_executor.submit(self._idle_unload_if_expired_mlx).result()
                except RuntimeError:
                    return
                except Exception as exc:
                    print(f"[asr-worker] idle unload error: {exc}", flush=True)

    def _idle_unload_if_expired_mlx(self) -> None:
        if self._model is None or self.idle_unload_secs <= 0:
            return
        with self._state_lock:
            expired = (
                self._in_flight == 0
                and (time.monotonic() - self._last_used) >= self.idle_unload_secs
            )
        if expired:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self._model is None:
            return
        self._model = None
        with self._state_lock:
            self._loaded = False
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        print("[asr-worker] unloaded ASR model and cleared Metal cache", flush=True)

    def unload(self) -> None:
        self._mlx_executor.submit(self._unload_locked).result()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=2.0)
        try:
            self._mlx_executor.submit(self._unload_locked).result(timeout=10.0)
        except Exception:
            pass
        self._mlx_executor.shutdown(wait=True, cancel_futures=True)

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "status": "ok",
                "loaded": self._loaded,
                "idle_secs": round(time.monotonic() - self._last_used, 1),
            }

    def _get_model_locked(self) -> Any:
        if self._model is None:
            t0 = time.monotonic()
            print(f"[asr-worker] loading {self.model_path}", flush=True)
            self._model = load_model(self.model_path)
            with self._state_lock:
                self._loaded = True
            print(
                f"[asr-worker] loaded in {time.monotonic() - t0:.2f}s",
                flush=True,
            )
        return self._model

    def _transcribe_mlx(
        self, input_path: str, language: str
    ) -> tuple[str, list[dict[str, Any]], float]:
        with self._state_lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            model = self._get_model_locked()
            t0 = time.monotonic()
            if language.lower() in ("auto", ""):
                res = model.generate(input_path)
            else:
                res = model.generate(input_path, language=language)
            elapsed_sec = time.monotonic() - t0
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
            return text, segments, elapsed_sec
        finally:
            with self._state_lock:
                self._in_flight -= 1
                self._last_used = time.monotonic()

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
            text, segments, elapsed_sec = self._mlx_executor.submit(
                self._transcribe_mlx, str(input_path), language
            ).result()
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
    server.daemon_threads = True
    shutting_down = threading.Event()

    def _handle_sigterm(signum: int, frame: Any) -> None:
        if not shutting_down.is_set():
            shutting_down.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    print(f"[asr-worker] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.shutdown()


if __name__ == "__main__":
    main()
