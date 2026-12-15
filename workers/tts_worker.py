#!/usr/bin/env python3
"""Isolated loopback HTTP worker for local MLX-Audio Qwen3-TTS voice cloning & custom voices.

Runs strictly inside its own dedicated Python virtual environment so ML dependencies
never pollute the Rust control plane or other workers. Supports lazy model loading
and automatic idle memory release.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import os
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
import numpy as np
from mlx_audio.tts.utils import load_model


class TtsRuntime:
    def __init__(
        self,
        clone_model_dir: str,
        custom_voice_model_dir: str,
        idle_unload_secs: int,
        idle_check_interval: float | None = None,
    ) -> None:
        self.clone_model_dir = clone_model_dir
        self.custom_voice_model_dir = custom_voice_model_dir
        self.idle_unload_secs = max(0, idle_unload_secs)
        self._state_lock = threading.Lock()
        # Route all MLX operations through a single persistent OS thread so MLX's
        # thread-local Metal/compiler state never tears down per HTTP request.
        self._mlx_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mlx-worker",
        )
        self._models: dict[str, Any] = {}
        self._loaded_modes: tuple[str, ...] = ()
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
                name="tts-idle-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _idle_watchdog(self) -> None:
        while not self._stop_event.wait(self._idle_check_interval):
            with self._state_lock:
                should_check = (
                    bool(self._loaded_modes)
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
                    print(f"[tts-worker] idle unload error: {exc}", flush=True)

    def _idle_unload_if_expired_mlx(self) -> None:
        if not self._models or self.idle_unload_secs <= 0:
            return
        with self._state_lock:
            expired = (
                self._in_flight == 0
                and (time.monotonic() - self._last_used) >= self.idle_unload_secs
            )
        if expired:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if not self._models:
            return
        self._models.clear()
        with self._state_lock:
            self._loaded_modes = ()
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        print("[tts-worker] unloaded TTS models and cleared Metal cache", flush=True)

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
                "loaded_modes": list(self._loaded_modes),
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
        with self._state_lock:
            self._loaded_modes = tuple(sorted(self._models.keys()))
        print(
            f"[tts-worker] loaded mode={mode} in {time.monotonic() - t0:.2f}s",
            flush=True,
        )
        return model

    @staticmethod
    def _supports_kwarg(sig: inspect.Signature, name: str) -> bool:
        if name in sig.parameters:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    @classmethod
    def _attach_prosody_kwargs(
        cls,
        sig: inspect.Signature,
        kwargs: dict[str, Any],
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float | None,
    ) -> None:
        if top_p is not None and cls._supports_kwarg(sig, "top_p"):
            kwargs["top_p"] = top_p
        if top_k is not None and cls._supports_kwarg(sig, "top_k"):
            kwargs["top_k"] = top_k
        if repetition_penalty is not None and cls._supports_kwarg(
            sig, "repetition_penalty"
        ):
            kwargs["repetition_penalty"] = repetition_penalty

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
        temp_raw = req.get("temperature")
        temperature = float(temp_raw) if temp_raw is not None else 0.78
        top_p_raw = req.get("top_p")
        top_p = float(top_p_raw) if top_p_raw is not None else None
        top_k_raw = req.get("top_k")
        top_k = int(top_k_raw) if top_k_raw is not None else None
        rep_pen_raw = req.get("repetition_penalty")
        repetition_penalty = (
            float(rep_pen_raw) if rep_pen_raw is not None else None
        )
        max_tokens = int(req.get("max_tokens", 1400))
        seed = req.get("seed")
        loudnorm = bool(req.get("loudnorm", True))

        ref_audio = ""
        ref_text = ""
        speaker = ""
        instruct: Any = None
        if mode == "clone":
            ref_audio = str(req.get("ref_audio") or "").strip()
            ref_text = str(req.get("ref_text") or "").strip()
            if not ref_audio or not Path(ref_audio).is_file():
                raise ValueError(f"ref_audio not found: {ref_audio}")
        else:
            speaker = str(req.get("speaker") or "Vivian")
            instruct = req.get("instruct")

        t0 = time.monotonic()
        parts, sample_rate = self._mlx_executor.submit(
            self._synthesize_mlx,
            mode=mode,
            text=text,
            language=language,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
            seed=seed,
            ref_audio=ref_audio,
            ref_text=ref_text,
            speaker=speaker,
            instruct=instruct,
        ).result()

        # Run WAV encoding & CPU ffmpeg loudnorm OUTSIDE the MLX thread so GPU is never blocked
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
                        "loudnorm=I=-16:TP=-1.5:LRA=11",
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
        rtf = elapsed_sec / duration_sec if duration_sec > 0 else 0.0
        return {
            "ok": True,
            "output_path": str(output_path),
            "duration_sec": round(duration_sec, 3),
            "elapsed_sec": round(elapsed_sec, 3),
            "rtf": round(rtf, 3),
            "sample_rate": sample_rate,
        }

    def _synthesize_mlx(
        self,
        *,
        mode: str,
        text: str,
        language: str,
        temperature: float,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float | None,
        max_tokens: int,
        seed: Any,
        ref_audio: str,
        ref_text: str,
        speaker: str,
        instruct: Any,
    ) -> tuple[list[np.ndarray], int]:
        parts: list[np.ndarray] = []
        sample_rate = 24000
        with self._state_lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            model = self._get_model_locked(mode)
            if seed is not None:
                mx.random.seed(int(seed))

            if mode == "clone":
                sig = inspect.signature(model.generate)
                kwargs: dict[str, Any] = {
                    "text": text,
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                    "lang_code": language,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "verbose": False,
                }
                self._attach_prosody_kwargs(
                    sig, kwargs, top_p, top_k, repetition_penalty
                )
                gen = model.generate(**kwargs)
            else:
                if hasattr(model, "generate_custom_voice"):
                    sig = inspect.signature(model.generate_custom_voice)
                    kwargs = {
                        "text": text,
                        "speaker": speaker,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if "language" in sig.parameters:
                        kwargs["language"] = language
                    elif "lang_code" in sig.parameters:
                        kwargs["lang_code"] = language
                    if instruct and self._supports_kwarg(sig, "instruct"):
                        kwargs["instruct"] = str(instruct)
                    if self._supports_kwarg(sig, "verbose"):
                        kwargs["verbose"] = False
                    self._attach_prosody_kwargs(
                        sig, kwargs, top_p, top_k, repetition_penalty
                    )
                    gen = model.generate_custom_voice(**kwargs)
                else:
                    sig = inspect.signature(model.generate)
                    kwargs = {
                        "text": text,
                        "voice": speaker,
                        "lang_code": language,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "verbose": False,
                    }
                    if instruct and self._supports_kwarg(sig, "instruct"):
                        kwargs["instruct"] = str(instruct)
                    self._attach_prosody_kwargs(
                        sig, kwargs, top_p, top_k, repetition_penalty
                    )
                    gen = model.generate(**kwargs)

            for chunk in gen:
                mx.eval(chunk.audio)
                if getattr(chunk, "sample_rate", None):
                    sample_rate = int(chunk.sample_rate)
                # Copy into an independent NumPy buffer so no MLX array escapes this thread.
                arr = np.array(chunk.audio, dtype=np.float32, copy=True).reshape(-1)
                if arr.size > 0:
                    parts.append(arr)
            return parts, sample_rate
        finally:
            with self._state_lock:
                self._in_flight -= 1
                self._last_used = time.monotonic()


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
    server.daemon_threads = True
    shutting_down = threading.Event()

    def _handle_sigterm(signum: int, frame: Any) -> None:
        if not shutting_down.is_set():
            shutting_down.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    print(f"[tts-worker] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.shutdown()


if __name__ == "__main__":
    main()
