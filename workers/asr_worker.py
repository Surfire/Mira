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
import math
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from scipy.signal import resample_poly as _resample_poly
except ImportError:  # pragma: no cover
    _resample_poly = None

try:
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    load_model = None  # type: ignore[assignment]


_LANGUAGE_ALIASES: dict[str, str] = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-hans": "Chinese",
    "zh-tw": "Chinese",
    "zh-hant": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "ja": "Japanese",
    "ja-jp": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "ko-kr": "Korean",
    "korean": "Korean",
}


def _normalize_language(raw: str) -> str | None:
    stripped = (raw or "").strip()
    if not stripped:
        return None
    key = stripped.lower().replace("_", "-")
    if key == "auto":
        return None
    return _LANGUAGE_ALIASES.get(key, stripped)


def _pcm16le_to_float32_16k(
    pcm_bytes: bytes, sample_rate: int = 16000
) -> tuple[np.ndarray, float]:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    usable_len = len(pcm_bytes) & ~1
    if usable_len <= 0:
        return np.empty(0, dtype=np.float32), 0.0
    num_samples = usable_len // 2
    audio_sec = float(num_samples) / float(sample_rate)
    audio_np = (
        np.frombuffer(memoryview(pcm_bytes)[:usable_len], dtype=np.dtype("<i2")).astype(
            np.float32
        )
        / 32768.0
    )
    if sample_rate != 16000:
        g = math.gcd(16000, sample_rate)
        up = 16000 // g
        down = sample_rate // g
        if _resample_poly is not None and max(up, down) <= 1024:
            audio_np = _resample_poly(audio_np, up, down).astype(np.float32, copy=False)
        else:
            target_len = max(1, int(round(num_samples * 16000.0 / float(sample_rate))))
            x_old = np.linspace(0.0, 1.0, num=num_samples, endpoint=False, dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float64)
            audio_np = np.interp(x_new, x_old, audio_np).astype(np.float32)
    return audio_np, audio_sec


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
        self._streaming_backends: dict[
            str, Callable[[np.ndarray, str | None, bool], tuple[str, float]]
        ] = {}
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
        if mx is not None:
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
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
            if load_model is None:
                raise RuntimeError("mlx_audio is required to load ASR models")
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

    def register_streaming_backend(
        self,
        model_name: str,
        backend_fn: Callable[[np.ndarray, str | None, bool], tuple[str, float]],
    ) -> None:
        """Phase B extension hook for dedicated streaming backends (e.g. Sherpa/Paraformer)."""
        key = model_name.strip().lower()
        if key:
            self._streaming_backends[key] = backend_fn

    def _transcribe_mlx(
        self, input_path: str, language: str
    ) -> tuple[str, list[dict[str, Any]], float]:
        with self._state_lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            model = self._get_model_locked()
            norm_lang = _normalize_language(language)
            t0 = time.monotonic()
            if norm_lang is None:
                res = model.generate(input_path)
            else:
                res = model.generate(input_path, language=norm_lang)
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

    def _transcribe_pcm_mlx(
        self, audio_np: np.ndarray, norm_lang: str | None
    ) -> tuple[str, float]:
        with self._state_lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            model = self._get_model_locked()
            t0 = time.monotonic()
            if norm_lang is None:
                res = model.generate(audio_np)
            else:
                res = model.generate(audio_np, language=norm_lang)
            elapsed_sec = time.monotonic() - t0
            text = str(getattr(res, "text", "") or "").strip()
            return text, elapsed_sec
        finally:
            with self._state_lock:
                self._in_flight -= 1
                self._last_used = time.monotonic()

    def transcribe_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        language: str = "auto",
        partial: bool = False,
        model: str = "auto",
    ) -> dict[str, Any]:
        audio_np, audio_sec = _pcm16le_to_float32_16k(pcm_bytes, sample_rate)
        if audio_np.size == 0:
            return {
                "ok": True,
                "text": "",
                "asr_ms": 0,
                "audio_ms": 0,
            }
        norm_lang = _normalize_language(language)
        model_key = (model or "").strip().lower()
        backend_fn = (
            self._streaming_backends.get(model_key)
            if model_key and model_key != "auto"
            else None
        )
        if backend_fn is not None:
            text, elapsed_sec = backend_fn(audio_np, norm_lang, partial)
        else:
            text, elapsed_sec = self._mlx_executor.submit(
                self._transcribe_pcm_mlx, audio_np, norm_lang
            ).result()
        return {
            "ok": True,
            "text": text,
            "asr_ms": int(elapsed_sec * 1000),
            "audio_ms": int(audio_sec * 1000),
        }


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
            route = urlsplit(self.path).path
            if route == "/health":
                self._send(200, runtime.status())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            try:
                if route == "/unload":
                    runtime.unload()
                    self._send(200, {"ok": True})
                elif route == "/transcribe":
                    req = json.loads((raw_body or b"{}").decode("utf-8"))
                    res = runtime.transcribe(req)
                    self._send(200, res)
                elif route == "/transcribe_pcm":
                    qs = parse_qs(parsed.query, keep_blank_values=True)
                    language = qs.get("language", ["auto"])[0]
                    sr_raw = qs.get("sample_rate", ["16000"])[0]
                    try:
                        sample_rate = int(sr_raw)
                    except ValueError:
                        self._send(
                            400,
                            {
                                "ok": False,
                                "error": f"invalid sample_rate: {sr_raw!r}",
                            },
                        )
                        return
                    if not (8000 <= sample_rate <= 48000):
                        self._send(
                            400,
                            {
                                "ok": False,
                                "error": f"sample_rate {sample_rate} out of range 8000..=48000",
                            },
                        )
                        return
                    partial_raw = qs.get("partial", ["false"])[0].strip().lower()
                    partial = partial_raw in ("1", "true", "yes")
                    model_name = (qs.get("model", ["auto"])[0] or "").strip() or "auto"
                    res = runtime.transcribe_pcm(
                        raw_body,
                        sample_rate=sample_rate,
                        language=language,
                        partial=partial,
                        model=model_name,
                    )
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
