#!/usr/bin/env python3
"""Isolated loopback HTTP worker for local ASR transcription & streaming.

Supports:
  - Phase A (MLX-Audio Qwen3-ASR) on a dedicated Metal single-thread executor
    for batch `/transcribe`, TTS verification, and fallback/explicit streaming.
  - Phase B (optional Sherpa-ONNX SenseVoice-Small int8) on a completely
    decoupled CPU single-thread executor for zero-GPU-contention `/transcribe_pcm`
    streaming alongside live Splash VLM inference.
  - Strict pre-read Content-Length caps (6 MiB PCM / 1 MiB JSON), bounded 1024-session
    LRU generation/sequence staleness eviction, `POST /cancel`, client disconnect
    detection (`MSG_PEEK`), and mid-stream MLX token abort (`stream=True`).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
import errno
import gc
import inspect
import json
import math
import os
import platform
import select
import shutil
import signal
import socket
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

try:
    import sherpa_onnx as _default_sherpa_onnx
except ImportError:  # pragma: no cover
    _default_sherpa_onnx = None  # type: ignore[assignment]


MAX_PCM_BODY_BYTES = 6 * 1024 * 1024  # 6 MiB (60s @ 48 kHz mono PCM16LE = 5.49 MiB)
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_TRACKED_SESSIONS = 1024
PARTIAL_SLIDING_WINDOW_SECS = 10.0
MAX_PARTIAL_SAMPLES_16K = 160_000  # Bounded 10.0s @ 16 kHz sliding tail window
DEFAULT_IDLE_UNLOAD_SECS = 600
HIGH_MEM_THRESHOLD_BYTES = 64 * 1024 * 1024 * 1024  # 64 GiB

_SHERPA_ALIASES = frozenset({"sherpa-onnx", "sherpa", "sensevoice", "sense-voice"})
_MLX_ALIASES = frozenset({"qwen3-asr", "mlx"})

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
    "yue": "Cantonese",
    "zh-hk": "Cantonese",
    "zh-yue": "Cantonese",
    "cantonese": "Cantonese",
}

_SHERPA_SENSEVOICE_LANG_MAP: dict[str, str] = {
    "auto": "auto",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "zh-tw": "zh",
    "zh-hant": "zh",
    "chinese": "zh",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "ja": "ja",
    "ja-jp": "ja",
    "japanese": "ja",
    "ko": "ko",
    "ko-kr": "ko",
    "korean": "ko",
    "yue": "yue",
    "zh-hk": "yue",
    "zh-yue": "yue",
    "cantonese": "yue",
}


def _detect_total_memory_bytes() -> int:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=1.0
            )
            return max(0, int(out.decode("utf-8").strip()))
        except Exception:
            pass
    return 0


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in (
        "arm64",
        "aarch64",
    )


def resolve_effective_idle_unload_secs(
    idle_unload_secs: int,
    *,
    total_mem_bytes: int | None = None,
    is_apple_silicon: bool | None = None,
) -> int:
    """Keep warm voice residency on >=64 GiB Apple Silicon unless a shorter non-default TTL was set."""
    configured = max(0, int(idle_unload_secs))
    mem = (
        _detect_total_memory_bytes()
        if total_mem_bytes is None
        else max(0, int(total_mem_bytes))
    )
    apple_si = (
        _is_apple_silicon() if is_apple_silicon is None else bool(is_apple_silicon)
    )
    if (
        apple_si
        and mem >= HIGH_MEM_THRESHOLD_BYTES
        and configured >= DEFAULT_IDLE_UNLOAD_SECS
    ):
        return 0
    return configured


def _normalize_language(raw: str) -> str | None:
    stripped = (raw or "").strip()
    if not stripped:
        return None
    key = stripped.lower().replace("_", "-")
    if key == "auto":
        return None
    return _LANGUAGE_ALIASES.get(key, stripped)


def _normalize_sherpa_sensevoice_language(raw: str | None) -> str:
    """Map normalized or raw language strings cleanly to Sherpa SenseVoice (`zh`/`en`/`ja`/`ko`/`yue`/`auto`)."""
    if raw is None:
        return "auto"
    key = raw.strip().lower().replace("_", "-")
    if not key:
        return "auto"
    return _SHERPA_SENSEVOICE_LANG_MAP.get(key, "auto")


def _normalize_streaming_backend_choice(raw: str) -> str:
    key = (raw or "").strip().lower()
    if not key or key == "auto":
        return "auto"
    if key in _SHERPA_ALIASES:
        return "sherpa-onnx"
    if key in _MLX_ALIASES:
        return "qwen3-asr"
    raise ValueError(
        f"invalid streaming_backend {raw!r}; expected 'auto', 'sherpa-onnx', or 'qwen3-asr'"
    )


def _normalize_streaming_provider(raw: str) -> str:
    key = (raw or "").strip().lower() or "cpu"
    if key in ("cpu", "coreml"):
        return key
    raise ValueError(f"invalid streaming_provider {raw!r}; expected 'cpu' or 'coreml'")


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


def _is_socket_disconnected(sock: socket.socket | None) -> bool:
    """Non-blocking check whether the client TCP socket has closed (FIN/RST)."""
    if sock is None:
        return False
    try:
        if sock.fileno() < 0:
            return True
    except Exception:
        return True

    if hasattr(socket, "MSG_DONTWAIT") and hasattr(socket, "MSG_PEEK"):
        try:
            peeked = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            return peeked == b""
        except BlockingIOError:
            return False
        except InterruptedError:
            return False
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                return False
            return True

    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        peeked = sock.recv(1, socket.MSG_PEEK)
        return peeked == b""
    except (BlockingIOError, InterruptedError, ValueError):
        return False
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
            return False
        return True


def _parse_strict_non_negative_int(raw: Any, field_name: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"invalid {field_name}: {raw!r}")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str):
        s = raw.strip()
        if not s or "_" in s or s[0] == "+":
            raise ValueError(f"invalid {field_name}: {raw!r}")
        val = int(s, 10)
    else:
        raise ValueError(f"invalid {field_name}: {raw!r}")
    if val < 0:
        raise ValueError(f"{field_name} must be non-negative, got {val}")
    return val


class _CancelledDecode(Exception):
    """Internal control-flow signal when a queued or in-flight decode is cancelled."""


class _SessionCancelState:
    __slots__ = ("min_valid_gen", "latest_partial_seq")

    def __init__(self) -> None:
        self.min_valid_gen: int = 0
        self.latest_partial_seq: dict[int, int] = {}

    def prune_generations(self) -> None:
        if self.latest_partial_seq:
            stale = [g for g in self.latest_partial_seq if g < self.min_valid_gen]
            for g in stale:
                del self.latest_partial_seq[g]
            while len(self.latest_partial_seq) > 8:
                oldest = min(self.latest_partial_seq)
                del self.latest_partial_seq[oldest]


class _RequestCancelCtx:
    """Shared cancellation handle between an HTTP handler thread and an executor worker."""

    __slots__ = (
        "session_id",
        "gen",
        "req_seq",
        "partial",
        "event",
        "_lock",
        "_sock",
        "_active",
        "_aborted",
    )

    def __init__(
        self,
        session_id: str | None,
        gen: int | None,
        req_seq: int | None,
        partial: bool,
        sock: socket.socket | None,
    ) -> None:
        self.session_id = session_id
        self.gen = gen
        self.req_seq = req_seq
        self.partial = partial
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._sock = sock
        self._active = True
        self._aborted = False

    def mark_aborted(self) -> None:
        self._aborted = True
        self.event.set()

    def detach_http_handler(self) -> None:
        with self._lock:
            self._active = False
            self._sock = None
        self.event.set()

    def should_abort(self, runtime: AsrRuntime) -> bool:
        if self._aborted:
            return True
        if runtime.is_cancelled(self.session_id, self.gen, self.req_seq, self.partial):
            self.mark_aborted()
            return True
        with self._lock:
            sock = self._sock if self._active else None
        if sock is not None and _is_socket_disconnected(sock):
            self.mark_aborted()
            return True
        return False


def _detect_sense_voice_files(model_dir: Path) -> tuple[Path, Path] | None:
    if not model_dir.is_dir():
        return None
    tokens_path = model_dir / "tokens.txt"
    if not tokens_path.is_file() or tokens_path.stat().st_size <= 0:
        return None
    for candidate_name in ("model.int8.onnx", "model.onnx"):
        candidate = model_dir / candidate_name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate, tokens_path
    return None


def _detect_silero_vad_file(model_dir: Path) -> Path | None:
    """Detect an optional Silero VAD ONNX file placed alongside SenseVoice."""
    if not model_dir.is_dir():
        return None
    search_dirs = (model_dir, model_dir / "vad")
    candidate_names = (
        "silero_vad.onnx",
        "silero_vad.int8.onnx",
        "silero-vad.onnx",
    )
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in candidate_names:
            cand = directory / name
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
    return None


class SileroVadBackend:
    """Per-session Sherpa-ONNX Silero VAD classifier with automatic EnergyVad fallback."""

    def __init__(
        self,
        vad_onnx_path: Path,
        sherpa_module: Any = None,
        max_sessions: int = MAX_TRACKED_SESSIONS,
    ) -> None:
        self.vad_onnx_path = vad_onnx_path
        self._sherpa_mod = (
            sherpa_module if sherpa_module is not None else _default_sherpa_onnx
        )
        self._max_sessions = max(1, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[int, Any]] = OrderedDict()

    @classmethod
    def is_supported_by_module(cls, sherpa_module: Any) -> bool:
        return (
            sherpa_module is not None
            and hasattr(sherpa_module, "VadModelConfig")
            and hasattr(sherpa_module, "VoiceActivityDetector")
        )

    def _create_detector(self, silence_end_ms: int) -> Any:
        if not self.is_supported_by_module(self._sherpa_mod):
            raise RuntimeError("sherpa_onnx VadModelConfig/VoiceActivityDetector unavailable")
        cfg = self._sherpa_mod.VadModelConfig()
        cfg.sample_rate = 16000
        cfg.num_threads = 1
        cfg.provider = "cpu"
        cfg.silero_vad.model = str(self.vad_onnx_path)
        cfg.silero_vad.threshold = 0.45
        cfg.silero_vad.min_speech_duration = 0.06
        cfg.silero_vad.min_silence_duration = max(
            0.20, min(3.0, float(silence_end_ms) / 1000.0)
        )
        cfg.silero_vad.window_size = 512
        cfg.silero_vad.max_speech_duration = 60.0
        return self._sherpa_mod.VoiceActivityDetector(
            cfg, buffer_size_in_seconds=60.0
        )

    def remove_session(self, session_id: str) -> None:
        sid = (session_id or "").strip()
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def classify_pcm_frames(
        self,
        session_id: str,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        silence_end_ms: int = 650,
        reset: bool = False,
    ) -> list[bool]:
        sid = (session_id or "").strip() or "_stateless"
        clamped_silence = max(200, min(3000, int(silence_end_ms)))
        usable_len = len(pcm_bytes) & ~1
        frame_samples = max(1, (sample_rate * 20) // 1000)
        frame_bytes = frame_samples * 2

        with self._lock:
            entry = self._sessions.get(sid)
            if entry is None or entry[0] != clamped_silence:
                detector = self._create_detector(clamped_silence)
                self._sessions[sid] = (clamped_silence, detector)
            else:
                detector = entry[1]
                if reset and hasattr(detector, "reset"):
                    detector.reset()
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

            if usable_len < frame_bytes:
                return []

            num_frames = usable_len // frame_bytes
            audio_16k, _ = _pcm16le_to_float32_16k(
                pcm_bytes[: num_frames * frame_bytes], sample_rate
            )
            samples_per_20ms_16k = 320
            decisions: list[bool] = []
            for idx in range(num_frames):
                start = idx * samples_per_20ms_16k
                end = min(audio_16k.size, start + samples_per_20ms_16k)
                sub = (
                    audio_16k[start:end]
                    if end > start
                    else np.zeros(samples_per_20ms_16k, dtype=np.float32)
                )
                detector.accept_waveform(sub)
                active = bool(detector.is_speech_detected())
                while not bool(detector.empty()):
                    active = True
                    detector.pop()
                decisions.append(active)
            return decisions


class SherpaSenseVoiceBackend:
    """Lazy-loaded Sherpa-ONNX SenseVoice-Small CPU/CoreML streaming backend.

    Runs strictly on a dedicated single-thread CPU executor (`_cpu_executor`) so
    streaming ASR never contends with Metal GPU / MLX / Splash VLM inference.
    Caches per-language recognizers (`zh`/`en`/`ja`/`ko`/`yue`/`auto`) so per-request
    `language` is always honored.
    """

    def __init__(
        self,
        model_dir: Path,
        onnx_path: Path,
        tokens_path: Path,
        num_threads: int = 4,
        provider: str = "cpu",
        idle_unload_secs: int = 600,
        sherpa_module: Any = None,
        max_cached_languages: int = 4,
    ) -> None:
        self.model_dir = model_dir
        self.onnx_path = onnx_path
        self.tokens_path = tokens_path
        self.num_threads = max(1, min(16, int(num_threads)))
        self.provider = _normalize_streaming_provider(provider)
        self.idle_unload_secs = max(0, int(idle_unload_secs))
        self._max_cached_languages = max(1, int(max_cached_languages))
        self._sherpa_mod = (
            sherpa_module if sherpa_module is not None else _default_sherpa_onnx
        )
        self._lock = threading.Lock()
        self._recognizers: OrderedDict[str, Any] = OrderedDict()
        self._loaded = False
        self._in_flight = 0
        self._last_used = time.monotonic()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    @property
    def last_used(self) -> float:
        with self._lock:
            return self._last_used

    def should_check_idle_unload(self) -> bool:
        with self._lock:
            return (
                self._loaded
                and self._in_flight == 0
                and self.idle_unload_secs > 0
                and (time.monotonic() - self._last_used) >= self.idle_unload_secs
            )

    def _get_recognizer_locked(self, sherpa_lang: str) -> Any:
        lang_code = _normalize_sherpa_sensevoice_language(sherpa_lang)
        cached = self._recognizers.get(lang_code)
        if cached is not None:
            self._recognizers.move_to_end(lang_code)
            return cached

        if self._sherpa_mod is None:
            raise RuntimeError("sherpa_onnx is not installed")
        while len(self._recognizers) >= self._max_cached_languages:
            self._recognizers.popitem(last=False)

        t0 = time.monotonic()
        print(
            f"[asr-worker] loading Phase B sherpa-onnx SenseVoice {self.onnx_path} "
            f"(provider={self.provider}, threads={self.num_threads}, language={lang_code})",
            flush=True,
        )
        rec = self._sherpa_mod.OfflineRecognizer.from_sense_voice(
            model=str(self.onnx_path),
            tokens=str(self.tokens_path),
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            debug=False,
            provider=self.provider,
            language=lang_code,
            use_itn=True,
        )
        self._recognizers[lang_code] = rec
        with self._lock:
            self._loaded = True
        print(
            f"[asr-worker] loaded Phase B sherpa-onnx (language={lang_code}) "
            f"in {time.monotonic() - t0:.2f}s",
            flush=True,
        )
        return rec

    def unload_on_executor(self) -> None:
        if not self._recognizers:
            return
        self._recognizers.clear()
        with self._lock:
            self._loaded = False
        gc.collect()
        print("[asr-worker] unloaded Phase B sherpa-onnx SenseVoice model", flush=True)

    def idle_unload_if_expired_on_executor(self) -> None:
        if not self._recognizers or self.idle_unload_secs <= 0:
            return
        with self._lock:
            expired = (
                self._in_flight == 0
                and (time.monotonic() - self._last_used) >= self.idle_unload_secs
            )
        if expired:
            self.unload_on_executor()

    def transcribe_on_executor(
        self,
        audio_np: np.ndarray,
        norm_lang: str | None,
        _partial: bool,
        cancel_ctx: _RequestCancelCtx | None = None,
        runtime: AsrRuntime | None = None,
    ) -> tuple[str, float]:
        if cancel_ctx is not None and runtime is not None and cancel_ctx.should_abort(runtime):
            raise _CancelledDecode()
        sherpa_lang = _normalize_sherpa_sensevoice_language(norm_lang)
        with self._lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            rec = self._get_recognizer_locked(sherpa_lang)
            if (
                cancel_ctx is not None
                and runtime is not None
                and cancel_ctx.should_abort(runtime)
            ):
                raise _CancelledDecode()
            t0 = time.monotonic()
            stream = rec.create_stream()
            stream.accept_waveform(16000, audio_np)
            rec.decode_stream(stream)
            elapsed_sec = time.monotonic() - t0
            result = getattr(stream, "result", None)
            text = str(getattr(result, "text", "") or "").strip()
            return text, elapsed_sec
        finally:
            with self._lock:
                self._in_flight -= 1
                self._last_used = time.monotonic()


def _model_supports_stream_kwarg(generate_fn: Any) -> bool:
    try:
        sig = inspect.signature(generate_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "stream":
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class AsrRuntime:
    def __init__(
        self,
        model_path: str,
        idle_unload_secs: int,
        idle_check_interval: float | None = None,
        streaming_backend: str = "auto",
        streaming_model_dir: str = "",
        streaming_threads: int = 4,
        streaming_provider: str = "cpu",
        sherpa_module: Any = None,
        max_tracked_sessions: int = MAX_TRACKED_SESSIONS,
        total_mem_bytes: int | None = None,
        is_apple_silicon: bool | None = None,
    ) -> None:
        self.model_path = model_path
        self._total_mem_bytes = (
            _detect_total_memory_bytes()
            if total_mem_bytes is None
            else max(0, int(total_mem_bytes))
        )
        self._is_apple_silicon = (
            _is_apple_silicon()
            if is_apple_silicon is None
            else bool(is_apple_silicon)
        )
        self.configured_idle_unload_secs = max(0, int(idle_unload_secs))
        self.idle_unload_secs = resolve_effective_idle_unload_secs(
            self.configured_idle_unload_secs,
            total_mem_bytes=self._total_mem_bytes,
            is_apple_silicon=self._is_apple_silicon,
        )
        self.requested_streaming_backend = _normalize_streaming_backend_choice(
            streaming_backend
        )
        self.streaming_threads = max(1, min(16, int(streaming_threads)))
        self.streaming_provider = _normalize_streaming_provider(streaming_provider)
        self._max_tracked_sessions = max(1, int(max_tracked_sessions))

        self._state_lock = threading.Lock()
        # Route all MLX operations through a single persistent OS thread so MLX
        # streams and thread-local Metal/compiler state remain pinned to one thread.
        self._mlx_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mlx-worker",
        )
        # Completely decoupled CPU single-thread executor for Phase B Sherpa-ONNX
        # so streaming ASR never waits on or contends with MLX / Metal GPU work.
        self._cpu_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="cpu-asr-worker",
        )

        self._model: Any = None
        self._loaded = False
        self._mlx_disabled = False
        self._last_used = time.monotonic()
        self._in_flight = 0

        self._cancel_lock = threading.Lock()
        self._sessions: OrderedDict[str, _SessionCancelState] = OrderedDict()
        self._active_contexts: set[_RequestCancelCtx] = set()

        self._streaming_backends: dict[
            str, Callable[[np.ndarray, str | None, bool], tuple[str, float]]
        ] = {}
        self._sherpa_backend: SherpaSenseVoiceBackend | None = None
        self._silero_vad: SileroVadBackend | None = None
        self._active_streaming_backend = "qwen3-asr"
        self._configure_phase_b_backend(
            streaming_model_dir=streaming_model_dir,
            sherpa_module=sherpa_module,
        )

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

    def _configure_phase_b_backend(
        self,
        streaming_model_dir: str,
        sherpa_module: Any = None,
    ) -> None:
        if self.requested_streaming_backend == "qwen3-asr":
            self._active_streaming_backend = "qwen3-asr"
            return

        mod = sherpa_module if sherpa_module is not None else _default_sherpa_onnx
        raw_dir = (streaming_model_dir or "").strip()
        if mod is None:
            print(
                "[asr-worker] warning: Phase B sherpa_onnx is not installed; "
                "falling back to Phase A qwen3-asr for streaming",
                flush=True,
            )
            self._active_streaming_backend = "qwen3-asr"
            return

        if not raw_dir:
            print(
                "[asr-worker] warning: Phase B --streaming-model-dir is unset; "
                "falling back to Phase A qwen3-asr for streaming",
                flush=True,
            )
            self._active_streaming_backend = "qwen3-asr"
            return

        expanded_dir = Path(raw_dir).expanduser()
        detected = _detect_sense_voice_files(expanded_dir)
        if detected is None:
            print(
                f"[asr-worker] warning: Phase B SenseVoice model files (model.int8.onnx/model.onnx + tokens.txt) "
                f"not found in {expanded_dir}; falling back to Phase A qwen3-asr",
                flush=True,
            )
            self._active_streaming_backend = "qwen3-asr"
            return

        onnx_path, tokens_path = detected
        max_cached_langs = 4 if self._total_mem_bytes >= HIGH_MEM_THRESHOLD_BYTES else 2
        self._sherpa_backend = SherpaSenseVoiceBackend(
            model_dir=expanded_dir,
            onnx_path=onnx_path,
            tokens_path=tokens_path,
            num_threads=self.streaming_threads,
            provider=self.streaming_provider,
            idle_unload_secs=self.idle_unload_secs,
            sherpa_module=mod,
            max_cached_languages=max_cached_langs,
        )
        self._active_streaming_backend = "sherpa-onnx"
        for alias in _SHERPA_ALIASES:
            self._streaming_backends[alias] = self._invoke_sherpa_registered

        vad_onnx = _detect_silero_vad_file(expanded_dir)
        if vad_onnx is not None and SileroVadBackend.is_supported_by_module(mod):
            self._silero_vad = SileroVadBackend(
                vad_onnx_path=vad_onnx,
                sherpa_module=mod,
                max_sessions=self._max_tracked_sessions,
            )
            print(
                f"[asr-worker] detected Silero VAD alongside SenseVoice: {vad_onnx}",
                flush=True,
            )

    def _is_mlx_configured_and_available(self) -> bool:
        return (
            bool(self.model_path and self.model_path.strip())
            and (load_model is not None)
            and not self._mlx_disabled
        )

    def _disable_mlx_on_load_error(self, exc: BaseException) -> None:
        with self._state_lock:
            self._mlx_disabled = True
        print(
            f"[asr-worker] warning: Phase A Qwen3-ASR failed to load ({exc}); "
            "falling back to Phase B sherpa-onnx",
            flush=True,
        )

    def classify_vad(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        session_id: str | None = None,
        silence_end_ms: int = 650,
        reset: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            vad = self._silero_vad
        if vad is None:
            return {
                "ok": True,
                "backend": "energy",
                "fallback": True,
                "frames": [],
            }
        try:
            frames = vad.classify_pcm_frames(
                session_id=session_id or "",
                pcm_bytes=pcm_bytes,
                sample_rate=sample_rate,
                silence_end_ms=silence_end_ms,
                reset=reset,
            )
            return {
                "ok": True,
                "backend": "silero-vad",
                "frames": frames,
            }
        except Exception as exc:
            with self._state_lock:
                self._silero_vad = None
            print(
                f"[asr-worker] warning: Silero VAD failed ({exc}); "
                "falling back to EnergyVad",
                flush=True,
            )
            return {
                "ok": True,
                "backend": "energy",
                "fallback": True,
                "frames": [],
            }
    def _disable_phase_b_on_load_error(self, exc: BaseException) -> None:
        with self._state_lock:
            if self._sherpa_backend is None and self._active_streaming_backend == "qwen3-asr":
                return
            self._sherpa_backend = None
            self._active_streaming_backend = "qwen3-asr"
            for alias in _SHERPA_ALIASES:
                if self._streaming_backends.get(alias) == self._invoke_sherpa_registered:
                    self._streaming_backends.pop(alias, None)
        print(
            f"[asr-worker] warning: Phase B sherpa-onnx failed to load ({exc}); "
            "falling back to Phase A qwen3-asr",
            flush=True,
        )

    def _invoke_sherpa_registered(
        self, audio_np: np.ndarray, norm_lang: str | None, partial: bool
    ) -> tuple[str, float]:
        backend = self._sherpa_backend
        if backend is None:
            return self._mlx_executor.submit(
                self._transcribe_pcm_mlx, audio_np, norm_lang, None
            ).result()
        return self._cpu_executor.submit(
            backend.transcribe_on_executor, audio_np, norm_lang, partial, None, None
        ).result()

    def _touch_session_locked(self, session_id: str) -> _SessionCancelState:
        state = self._sessions.get(session_id)
        if state is not None:
            self._sessions.move_to_end(session_id)
            return state
        state = _SessionCancelState()
        self._sessions[session_id] = state
        while len(self._sessions) > self._max_tracked_sessions:
            self._sessions.popitem(last=False)
        return state

    def cancel_session(
        self, session_id: str, min_valid_gen: int | None = None
    ) -> int:
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id is required")
        with self._cancel_lock:
            state = self._touch_session_locked(sid)
            if min_valid_gen is None:
                target_gen = state.min_valid_gen + 1
            else:
                target_gen = max(state.min_valid_gen, int(min_valid_gen))
            state.min_valid_gen = target_gen
            state.prune_generations()
            for ctx in list(self._active_contexts):
                if ctx.session_id == sid and (
                    ctx.gen is None or ctx.gen < target_gen
                ):
                    ctx.mark_aborted()
        vad = self._silero_vad
        if vad is not None and min_valid_gen is not None and min_valid_gen >= (2**62):
            vad.remove_session(sid)
        return target_gen

    def _record_and_check_stale(
        self,
        session_id: str | None,
        gen: int | None,
        req_seq: int | None,
        partial: bool,
    ) -> bool:
        if not session_id:
            return False
        with self._cancel_lock:
            state = self._touch_session_locked(session_id)
            if gen is not None:
                if gen < state.min_valid_gen:
                    return True
                if gen > state.min_valid_gen:
                    state.min_valid_gen = gen
                    state.prune_generations()
                    for ctx in list(self._active_contexts):
                        if ctx.session_id == session_id and (
                            ctx.gen is not None and ctx.gen < gen
                        ):
                            ctx.mark_aborted()
                if partial and req_seq is not None:
                    prev_seq = state.latest_partial_seq.get(gen)
                    if prev_seq is not None and req_seq < prev_seq:
                        return True
                    if prev_seq is None or req_seq > prev_seq:
                        state.latest_partial_seq[gen] = req_seq
                        state.prune_generations()
                        for ctx in list(self._active_contexts):
                            if (
                                ctx.session_id == session_id
                                and ctx.partial
                                and ctx.gen == gen
                                and ctx.req_seq is not None
                                and ctx.req_seq < req_seq
                            ):
                                ctx.mark_aborted()
            return False

    def is_cancelled(
        self,
        session_id: str | None,
        gen: int | None,
        req_seq: int | None,
        partial: bool,
    ) -> bool:
        if not session_id:
            return False
        with self._cancel_lock:
            state = self._sessions.get(session_id)
            if state is None:
                return False
            if gen is not None and gen < state.min_valid_gen:
                return True
            if partial and gen is not None and req_seq is not None:
                latest = state.latest_partial_seq.get(gen)
                if latest is not None and req_seq < latest:
                    return True
            return False

    def _idle_watchdog(self) -> None:
        while not self._stop_event.wait(self._idle_check_interval):
            with self._state_lock:
                should_check_mlx = (
                    self._loaded
                    and self._in_flight == 0
                    and self.idle_unload_secs > 0
                    and (time.monotonic() - self._last_used) >= self.idle_unload_secs
                )
                sherpa = self._sherpa_backend
            if should_check_mlx:
                try:
                    self._mlx_executor.submit(self._idle_unload_if_expired_mlx).result()
                except RuntimeError:
                    return
                except Exception as exc:
                    print(f"[asr-worker] idle unload error: {exc}", flush=True)
            if sherpa is not None and sherpa.should_check_idle_unload():
                try:
                    self._cpu_executor.submit(
                        sherpa.idle_unload_if_expired_on_executor
                    ).result()
                except RuntimeError:
                    return
                except Exception as exc:
                    print(f"[asr-worker] Phase B idle unload error: {exc}", flush=True)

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
        sherpa = self._sherpa_backend
        if sherpa is not None:
            self._cpu_executor.submit(sherpa.unload_on_executor).result()
        vad = self._silero_vad
        if vad is not None:
            vad.clear_all()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=2.0)
        with self._cancel_lock:
            for ctx in list(self._active_contexts):
                ctx.mark_aborted()
        vad = self._silero_vad
        if vad is not None:
            vad.clear_all()
        try:
            self._mlx_executor.submit(self._unload_locked).result(timeout=10.0)
        except Exception:
            pass
        sherpa = self._sherpa_backend
        if sherpa is not None:
            try:
                self._cpu_executor.submit(sherpa.unload_on_executor).result(timeout=5.0)
            except Exception:
                pass
        self._cpu_executor.shutdown(wait=True, cancel_futures=True)
        self._mlx_executor.shutdown(wait=True, cancel_futures=True)

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            mlx_loaded = self._loaded
            mlx_last = self._last_used
            streaming_backend = self._active_streaming_backend
            sherpa = self._sherpa_backend
            vad_backend = "silero-vad" if self._silero_vad is not None else "energy"
        if streaming_backend == "sherpa-onnx" and sherpa is not None:
            streaming_loaded = sherpa.is_loaded
            last_used = max(mlx_last, sherpa.last_used)
        else:
            streaming_loaded = mlx_loaded
            last_used = mlx_last
        return {
            "status": "ok",
            "loaded": mlx_loaded,
            "idle_secs": round(max(0.0, time.monotonic() - last_used), 1),
            "idle_unload_secs": self.idle_unload_secs,
            "streaming_backend": streaming_backend,
            "streaming_loaded": streaming_loaded,
            "two_tier_final_backend": (
                "qwen3-asr"
                if self._is_mlx_configured_and_available()
                else streaming_backend
            ),
            "vad_backend": vad_backend,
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
        self,
        audio_np: np.ndarray,
        norm_lang: str | None,
        cancel_ctx: _RequestCancelCtx | None = None,
    ) -> tuple[str, float]:
        if cancel_ctx is not None and cancel_ctx.should_abort(self):
            raise _CancelledDecode()
        with self._state_lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            model = self._get_model_locked()
            if cancel_ctx is not None and cancel_ctx.should_abort(self):
                raise _CancelledDecode()
            t0 = time.monotonic()
            gen_fn = model.generate
            if _model_supports_stream_kwarg(gen_fn):
                res_or_iter = (
                    gen_fn(audio_np, stream=True)
                    if norm_lang is None
                    else gen_fn(audio_np, language=norm_lang, stream=True)
                )
            else:
                res_or_iter = (
                    gen_fn(audio_np)
                    if norm_lang is None
                    else gen_fn(audio_np, language=norm_lang)
                )

            if isinstance(res_or_iter, Iterator):
                pieces: list[str] = []
                try:
                    for item in res_or_iter:
                        if cancel_ctx is not None and cancel_ctx.should_abort(self):
                            raise _CancelledDecode()
                        seg_text = getattr(item, "text", None)
                        if seg_text:
                            pieces.append(str(seg_text))
                finally:
                    close_fn = getattr(res_or_iter, "close", None)
                    if callable(close_fn):
                        close_fn()
                elapsed_sec = time.monotonic() - t0
                text = "".join(pieces).strip()
            else:
                elapsed_sec = time.monotonic() - t0
                if cancel_ctx is not None and cancel_ctx.should_abort(self):
                    raise _CancelledDecode()
                text = str(getattr(res_or_iter, "text", "") or "").strip()
            return text, elapsed_sec
        finally:
            with self._state_lock:
                self._in_flight -= 1
                self._last_used = time.monotonic()

    def _resolve_pcm_route(
        self, model_key: str, partial: bool
    ) -> tuple[
        str,
        SherpaSenseVoiceBackend | None,
        Callable[[np.ndarray, str | None, bool], tuple[str, float]] | None,
    ]:
        with self._state_lock:
            sherpa = self._sherpa_backend
            active_default = self._active_streaming_backend
            custom_map = dict(self._streaming_backends)
        mlx_avail = self._is_mlx_configured_and_available()

        if not model_key or model_key == "auto":
            if partial:
                if active_default == "sherpa-onnx" and sherpa is not None:
                    return "sherpa-onnx", sherpa, None
                if mlx_avail:
                    return "qwen3-asr", None, None
                if sherpa is not None:
                    return "sherpa-onnx", sherpa, None
                return "qwen3-asr", None, None
            # Two-Tier finalization (`partial=False`): automatically upgrade to Qwen3-ASR-1.7B
            # on Metal when configured & available, gracefully falling back to SenseVoice otherwise.
            if mlx_avail:
                return "qwen3-asr", None, None
            if sherpa is not None:
                return "sherpa-onnx", sherpa, None
            return "qwen3-asr", None, None

        if model_key in _MLX_ALIASES:
            return "qwen3-asr", None, None

        custom_fn = custom_map.get(model_key)
        if custom_fn is not None and custom_fn != self._invoke_sherpa_registered:
            label = "sherpa-onnx" if model_key in _SHERPA_ALIASES else model_key
            return label, None, custom_fn

        if model_key in _SHERPA_ALIASES and sherpa is not None:
            return "sherpa-onnx", sherpa, None

        if mlx_avail:
            return "qwen3-asr", None, None
        if sherpa is not None:
            return "sherpa-onnx", sherpa, None
        return "qwen3-asr", None, None

    def _await_future_with_cancel(
        self,
        future: Future[tuple[str, float]],
        cancel_ctx: _RequestCancelCtx,
    ) -> tuple[str, float]:
        future.add_done_callback(lambda _f: cancel_ctx.event.set())
        while not future.done():
            cancel_ctx.event.wait(timeout=0.05)
            cancel_ctx.event.clear()
            if future.done():
                break
            if cancel_ctx.should_abort(self):
                future.cancel()
                raise _CancelledDecode()
        return future.result()

    def transcribe_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        language: str = "auto",
        partial: bool = False,
        model: str = "auto",
        session_id: str | None = None,
        gen: int | None = None,
        req_seq: int | None = None,
        client_sock: socket.socket | None = None,
    ) -> dict[str, Any]:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        model_key = (model or "").strip().lower()
        backend_label, sherpa, custom_fn = self._resolve_pcm_route(
            model_key, partial=partial
        )

        if self._record_and_check_stale(session_id, gen, req_seq, partial):
            return {
                "ok": False,
                "cancelled": True,
                "reason": "stale_or_cancelled",
                "backend": backend_label,
            }
        if _is_socket_disconnected(client_sock):
            return {
                "ok": False,
                "cancelled": True,
                "reason": "stale_or_cancelled",
                "backend": backend_label,
            }

        usable_len = len(pcm_bytes) & ~1
        if usable_len <= 0:
            return {
                "ok": True,
                "text": "",
                "asr_ms": 0,
                "audio_ms": 0,
                "backend": backend_label,
            }

        total_audio_sec = float(usable_len // 2) / float(sample_rate)
        if partial:
            # Bound partial decode to a 10-second sliding tail window (<= 160,000 samples @ 16kHz)
            # for both Sherpa SenseVoice and Qwen3-ASR to eliminate O(N^2) lag on long utterances.
            max_window_samples = max(
                1, int(round(PARTIAL_SLIDING_WINDOW_SECS * float(sample_rate)))
            )
            max_window_bytes = max_window_samples * 2
            if usable_len > max_window_bytes:
                pcm_slice = pcm_bytes[usable_len - max_window_bytes : usable_len]
            else:
                pcm_slice = pcm_bytes[:usable_len]
            audio_np, _ = _pcm16le_to_float32_16k(pcm_slice, sample_rate)
            if audio_np.size > MAX_PARTIAL_SAMPLES_16K:
                audio_np = audio_np[-MAX_PARTIAL_SAMPLES_16K:]
        else:
            audio_np, _ = _pcm16le_to_float32_16k(pcm_bytes[:usable_len], sample_rate)

        if audio_np.size == 0:
            return {
                "ok": True,
                "text": "",
                "asr_ms": 0,
                "audio_ms": 0,
                "backend": backend_label,
            }
        norm_lang = _normalize_language(language)

        cancel_ctx = _RequestCancelCtx(
            session_id=session_id,
            gen=gen,
            req_seq=req_seq,
            partial=partial,
            sock=client_sock,
        )
        with self._cancel_lock:
            self._active_contexts.add(cancel_ctx)

        try:
            if cancel_ctx.should_abort(self):
                raise _CancelledDecode()

            if custom_fn is not None:
                def _run_custom() -> tuple[str, float]:
                    if cancel_ctx.should_abort(self):
                        raise _CancelledDecode()
                    return custom_fn(audio_np, norm_lang, partial)

                fut = self._cpu_executor.submit(_run_custom)
                text, elapsed_sec = self._await_future_with_cancel(fut, cancel_ctx)
            elif sherpa is not None:
                fut = self._cpu_executor.submit(
                    sherpa.transcribe_on_executor,
                    audio_np,
                    norm_lang,
                    partial,
                    cancel_ctx,
                    self,
                )
                try:
                    text, elapsed_sec = self._await_future_with_cancel(fut, cancel_ctx)
                except _CancelledDecode:
                    raise
                except Exception as exc:
                    if sherpa.is_loaded or not self._is_mlx_configured_and_available():
                        raise
                    # Graceful runtime fallback if Phase B fails to load on first call
                    self._disable_phase_b_on_load_error(exc)
                    backend_label = "qwen3-asr"
                    cancel_ctx.event.clear()
                    fut_mlx = self._mlx_executor.submit(
                        self._transcribe_pcm_mlx, audio_np, norm_lang, cancel_ctx
                    )
                    text, elapsed_sec = self._await_future_with_cancel(
                        fut_mlx, cancel_ctx
                    )
            else:
                fut_mlx = self._mlx_executor.submit(
                    self._transcribe_pcm_mlx, audio_np, norm_lang, cancel_ctx
                )
                try:
                    text, elapsed_sec = self._await_future_with_cancel(
                        fut_mlx, cancel_ctx
                    )
                except _CancelledDecode:
                    raise
                except Exception as exc:
                    with self._state_lock:
                        mlx_was_loaded = self._loaded
                        fallback_sherpa = self._sherpa_backend
                    if (
                        mlx_was_loaded
                        or fallback_sherpa is None
                        or model_key in _MLX_ALIASES
                    ):
                        raise
                    # Graceful Two-Tier fallback to SenseVoice if Qwen3-ASR fails to load!
                    self._disable_mlx_on_load_error(exc)
                    backend_label = "sherpa-onnx"
                    cancel_ctx.event.clear()
                    fut_cpu = self._cpu_executor.submit(
                        fallback_sherpa.transcribe_on_executor,
                        audio_np,
                        norm_lang,
                        partial,
                        cancel_ctx,
                        self,
                    )
                    text, elapsed_sec = self._await_future_with_cancel(
                        fut_cpu, cancel_ctx
                    )

            return {
                "ok": True,
                "text": text,
                "asr_ms": int(elapsed_sec * 1000),
                "audio_ms": int(total_audio_sec * 1000),
                "backend": backend_label,
            }
        except _CancelledDecode:
            return {
                "ok": False,
                "cancelled": True,
                "reason": "stale_or_cancelled",
                "backend": backend_label,
            }
        finally:
            cancel_ctx.detach_http_handler()
            with self._cancel_lock:
                self._active_contexts.discard(cancel_ctx)


def make_handler(runtime: AsrRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(
            self, code: int, payload: dict[str, Any], close_conn: bool = False
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if close_conn:
                self.close_connection = True
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if close_conn:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True

        def do_GET(self) -> None:
            route = urlsplit(self.path).path
            if route == "/health":
                self._send(200, runtime.status())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path

            if self.headers.get("Transfer-Encoding") is not None:
                self._send(
                    400,
                    {
                        "ok": False,
                        "error": "Transfer-Encoding is not supported; Content-Length required",
                    },
                    close_conn=True,
                )
                return

            raw_cl = self.headers.get("Content-Length")
            if raw_cl is None:
                length = 0
            else:
                try:
                    length = _parse_strict_non_negative_int(raw_cl, "Content-Length")
                except ValueError as exc:
                    self._send(
                        400,
                        {"ok": False, "error": str(exc)},
                        close_conn=True,
                    )
                    return

            max_body = (
                MAX_PCM_BODY_BYTES
                if route in ("/transcribe_pcm", "/vad")
                else MAX_JSON_BODY_BYTES
            )
            if length > max_body:
                self._send(
                    413,
                    {
                        "ok": False,
                        "error": f"payload too large: {length} bytes exceeds limit of {max_body} bytes",
                    },
                    close_conn=True,
                )
                return

            raw_body = self.rfile.read(length) if length > 0 else b""
            try:
                if route == "/unload":
                    runtime.unload()
                    self._send(200, {"ok": True})
                elif route == "/cancel":
                    qs = parse_qs(parsed.query, keep_blank_values=True)
                    body_obj: dict[str, Any] = {}
                    if raw_body.strip():
                        try:
                            decoded = json.loads(raw_body.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            self._send(
                                400,
                                {"ok": False, "error": f"invalid JSON body: {exc}"},
                            )
                            return
                        if not isinstance(decoded, dict):
                            self._send(
                                400,
                                {
                                    "ok": False,
                                    "error": "JSON body must be an object",
                                },
                            )
                            return
                        body_obj = decoded

                    qs_sid = (qs.get("session_id", [""])[0] or "").strip()
                    body_sid = str(body_obj.get("session_id") or "").strip()
                    session_id = qs_sid or body_sid
                    if not session_id:
                        self._send(
                            400,
                            {"ok": False, "error": "missing session_id"},
                        )
                        return

                    gen_val: int | None = None
                    qs_gen_raw = qs.get("gen", [""])[0].strip() if "gen" in qs else ""
                    if qs_gen_raw:
                        try:
                            gen_val = _parse_strict_non_negative_int(qs_gen_raw, "gen")
                        except ValueError as exc:
                            self._send(400, {"ok": False, "error": str(exc)})
                            return
                    elif "gen" in body_obj and body_obj["gen"] is not None:
                        try:
                            gen_val = _parse_strict_non_negative_int(
                                body_obj["gen"], "gen"
                            )
                        except ValueError as exc:
                            self._send(400, {"ok": False, "error": str(exc)})
                            return

                    min_valid_gen = runtime.cancel_session(session_id, gen_val)
                    self._send(
                        200,
                        {
                            "ok": True,
                            "session_id": session_id,
                            "min_valid_gen": min_valid_gen,
                        },
                    )
                elif route == "/transcribe":
                    req = json.loads((raw_body or b"{}").decode("utf-8"))
                    res = runtime.transcribe(req)
                    self._send(200, res)
                elif route == "/vad":
                    qs = parse_qs(parsed.query, keep_blank_values=True)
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
                    sil_raw = qs.get("silence_end_ms", ["650"])[0]
                    try:
                        silence_end_ms = int(sil_raw)
                    except ValueError:
                        self._send(
                            400,
                            {
                                "ok": False,
                                "error": f"invalid silence_end_ms: {sil_raw!r}",
                            },
                        )
                        return
                    session_id_opt = (qs.get("session_id", [""])[0] or "").strip() or None
                    reset_raw = qs.get("reset", ["false"])[0].strip().lower()
                    reset_flag = reset_raw in ("1", "true", "yes")
                    res = runtime.classify_vad(
                        raw_body,
                        sample_rate=sample_rate,
                        session_id=session_id_opt,
                        silence_end_ms=silence_end_ms,
                        reset=reset_flag,
                    )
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

                    session_id_opt = (qs.get("session_id", [""])[0] or "").strip() or None
                    gen_opt: int | None = None
                    if "gen" in qs and qs["gen"][0].strip():
                        try:
                            gen_opt = _parse_strict_non_negative_int(
                                qs["gen"][0], "gen"
                            )
                        except ValueError as exc:
                            self._send(400, {"ok": False, "error": str(exc)})
                            return

                    req_seq_opt: int | None = None
                    if "req_seq" in qs and qs["req_seq"][0].strip():
                        try:
                            req_seq_opt = _parse_strict_non_negative_int(
                                qs["req_seq"][0], "req_seq"
                            )
                        except ValueError as exc:
                            self._send(400, {"ok": False, "error": str(exc)})
                            return

                    res = runtime.transcribe_pcm(
                        raw_body,
                        sample_rate=sample_rate,
                        language=language,
                        partial=partial,
                        model=model_name,
                        session_id=session_id_opt,
                        gen=gen_opt,
                        req_seq=req_seq_opt,
                        client_sock=self.connection,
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
    parser.add_argument("--streaming-backend", default="auto")
    parser.add_argument("--streaming-model-dir", default="")
    parser.add_argument("--streaming-threads", type=int, default=4)
    parser.add_argument("--streaming-provider", default="cpu")
    args = parser.parse_args()

    runtime = AsrRuntime(
        model_path=args.model,
        idle_unload_secs=args.idle_unload_secs,
        streaming_backend=args.streaming_backend,
        streaming_model_dir=args.streaming_model_dir,
        streaming_threads=args.streaming_threads,
        streaming_provider=args.streaming_provider,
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
