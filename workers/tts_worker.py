#!/usr/bin/env python3
"""Isolated loopback HTTP worker for local MLX-Audio TTS (Qwen3-TTS & MOSS-TTS).

Runs strictly inside its own dedicated Python virtual environment so ML dependencies
never pollute the Rust control plane or other workers. Supports lazy model loading,
cached MOSS reference audio prompt codes, and automatic idle memory release.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import os
import platform
import queue
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]

try:
    from mlx_audio.tts.utils import load_model
except ImportError:  # pragma: no cover
    load_model = None  # type: ignore[assignment]

try:
    from mlx_audio.tts.utils import load_audio as _mlx_load_audio
except ImportError:  # pragma: no cover
    _mlx_load_audio = None  # type: ignore[assignment]


STREAM_SAMPLE_RATE = 24000
STREAM_WAV_UNKNOWN_SIZE = 0xFFFFFFFF
DEFAULT_IDLE_UNLOAD_SECS = 600
HIGH_MEM_THRESHOLD_BYTES = 64 * 1024 * 1024 * 1024  # 64 GiB
DEFAULT_STREAMING_INTERVAL_SECS = 0.24  # 3 codec frames @ 12.5 Hz = 240ms chunks
DEFAULT_MOSS_FIRST_CHUNK_FRAMES = 3
MAX_REF_CACHE_ENTRIES = 16

_SENTENCE_CLOSERS = frozenset('”’"\')）】》]')
_SENTENCE_HARD_PUNCTS = frozenset("。！？!?")
_CLAUSE_SOFT_PUNCTS = frozenset("；;，,")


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


def build_streaming_wav_header(
    sample_rate: int = STREAM_SAMPLE_RATE,
    channels: int = 1,
    bits_per_sample: int = 16,
) -> bytes:
    """Build a 44-byte streaming PCM WAV header with 0xFFFFFFFF RIFF and data chunk sizes."""
    bytes_per_sample = bits_per_sample // 8
    block_align = channels * bytes_per_sample
    byte_rate = sample_rate * block_align
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        STREAM_WAV_UNKNOWN_SIZE,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM format
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        STREAM_WAV_UNKNOWN_SIZE,
    )


def _split_oversized_clause(segment: str, max_chars: int = 120) -> list[str]:
    text = segment.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in _CLAUSE_SOFT_PUNCTS and len(buf) >= 32:
            piece = "".join(buf).strip()
            if piece:
                out.append(piece)
            buf.clear()
    tail = "".join(buf).strip()
    if tail:
        if out and len(tail) < 8:
            out[-1] = f"{out[-1]}{tail}"
        else:
            out.append(tail)
    return out or [text]


def split_tts_sentences(text: str) -> list[str]:
    """Split text into sentence/clause units on `。！？.!?\n` without breaking decimals like `0.25s` or `v0.5.0`."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    for raw_line in re.split(r"\n+", cleaned):
        line = raw_line.strip()
        if not line:
            continue
        n = len(line)
        start = 0
        idx = 0
        while idx < n:
            ch = line[idx]
            is_break = False
            if ch in _SENTENCE_HARD_PUNCTS:
                is_break = True
            elif ch == ".":
                prev_is_digit = idx > 0 and line[idx - 1].isascii() and line[idx - 1].isdigit()
                next_is_digit = (
                    (idx + 1) < n
                    and line[idx + 1].isascii()
                    and line[idx + 1].isdigit()
                )
                # Avoid splitting inside decimals/versions (0.25s, v0.5.0) or mid-token ASCII paths/domains.
                next_is_ascii_word = (
                    (idx + 1) < n
                    and line[idx + 1].isascii()
                    and (line[idx + 1].isalnum() or line[idx + 1] == "_")
                )
                if not (prev_is_digit and next_is_digit) and not next_is_ascii_word:
                    is_break = True

            if is_break:
                end = idx + 1
                while end < n and (
                    line[end] in _SENTENCE_HARD_PUNCTS or line[end] == "."
                ):
                    end += 1
                while end < n and line[end] in _SENTENCE_CLOSERS:
                    end += 1
                seg = line[start:end].strip()
                if seg:
                    sentences.extend(_split_oversized_clause(seg))
                start = end
                idx = end
                continue
            idx += 1

        if start < n:
            rem = line[start:].strip()
            if rem:
                sentences.extend(_split_oversized_clause(rem))

    # Merge any degenerate punctuation-only fragment onto its neighbor.
    merged: list[str] = []
    for seg in sentences:
        has_content = any(c.isalnum() or ("\u4e00" <= c <= "\u9fff") for c in seg)
        if not has_content and merged:
            merged[-1] = f"{merged[-1]}{seg}"
        else:
            merged.append(seg)
    return merged or [cleaned]


class _StreamingPcmNormalizer:
    """Stateful resampler (-> 24 kHz mono) + fast zero-lookahead peak-safe NumPy gain normalizer."""

    PEAK_CEILING = 0.89125  # ~ -1.0 dBFS true-peak margin
    TARGET_RMS = 0.16  # ~ -16 dBFS conversational speech target
    MIN_ACTIVE_RMS = 0.003
    MIN_GAIN = 0.5
    MAX_GAIN = 2.5

    def __init__(
        self,
        loudnorm: bool = True,
        target_sample_rate: int = STREAM_SAMPLE_RATE,
    ) -> None:
        self.loudnorm = bool(loudnorm)
        self.target_sample_rate = int(target_sample_rate)
        self._running_gain: float | None = None
        self._prev_applied_gain: float = 1.0
        self._carry_48k: np.ndarray | None = None

    def _resample_to_target(self, arr: np.ndarray, src_rate: int) -> np.ndarray:
        if arr.size == 0 or src_rate <= 0 or src_rate == self.target_sample_rate:
            return arr
        if src_rate == self.target_sample_rate * 2:
            if self._carry_48k is not None and self._carry_48k.size > 0:
                arr = np.concatenate((self._carry_48k, arr))
                self._carry_48k = None
            even_len = arr.size & ~1
            if arr.size > even_len:
                self._carry_48k = arr[even_len:].copy()
            if even_len == 0:
                return np.empty(0, dtype=np.float32)
            return arr[:even_len].reshape(-1, 2).mean(axis=1).astype(np.float32, copy=False)

        out_len = max(
            1, int(round(float(arr.size) * float(self.target_sample_rate) / float(src_rate)))
        )
        if arr.size == 1:
            return np.full(out_len, float(arr[0]), dtype=np.float32)
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False, dtype=np.float64)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    def _encode_normalized(self, arr: np.ndarray) -> bytes:
        if arr.size == 0:
            return b""
        if not self.loudnorm:
            return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

        peak = float(np.max(np.abs(arr)))
        if peak <= 1e-6:
            return np.zeros(arr.size, dtype="<i2").tobytes()

        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms >= self.MIN_ACTIVE_RMS:
            desired = float(
                np.clip(self.TARGET_RMS / rms, self.MIN_GAIN, self.MAX_GAIN)
            )
            smoothed = (
                desired
                if self._running_gain is None
                else (0.35 * desired + 0.65 * self._running_gain)
            )
            self._running_gain = smoothed
        else:
            # Never boost background breath/silence noise above 1.0x.
            smoothed = (
                min(1.0, self._running_gain)
                if self._running_gain is not None
                else 1.0
            )

        peak_limit = self.PEAK_CEILING / peak
        safe_gain = min(smoothed, peak_limit)
        start_gain = min(self._prev_applied_gain, peak_limit)

        if abs(safe_gain - start_gain) > 1e-3 and arr.size > 1:
            ramp_len = min(64, arr.size)
            scaled = arr * np.float32(safe_gain)
            ramp = np.linspace(
                start_gain, safe_gain, num=ramp_len, dtype=np.float32
            )
            scaled[:ramp_len] = arr[:ramp_len] * ramp
        else:
            scaled = arr * np.float32(safe_gain)

        self._prev_applied_gain = safe_gain
        return (np.clip(scaled, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    def process_chunk(self, arr: np.ndarray, src_rate: int) -> bytes:
        resampled = self._resample_to_target(arr, src_rate)
        return self._encode_normalized(resampled)

    def flush(self) -> bytes:
        if self._carry_48k is None or self._carry_48k.size == 0:
            return b""
        carry = self._carry_48k
        self._carry_48k = None
        return self._encode_normalized(carry)


class TtsRuntime:
    def __init__(
        self,
        clone_model_dir: str,
        custom_voice_model_dir: str,
        idle_unload_secs: int,
        moss_model_dir: str = "",
        moss_default_ref_audio: str = "",
        idle_check_interval: float | None = None,
        total_mem_bytes: int | None = None,
        is_apple_silicon: bool | None = None,
        max_loaded_models: int | None = None,
    ) -> None:
        self.clone_model_dir = clone_model_dir
        self.custom_voice_model_dir = custom_voice_model_dir
        self.moss_model_dir = moss_model_dir
        self.moss_default_ref_audio = moss_default_ref_audio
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
        self.max_loaded_models = (
            max(1, int(max_loaded_models))
            if max_loaded_models is not None
            else (2 if self._total_mem_bytes >= HIGH_MEM_THRESHOLD_BYTES else 1)
        )
        self._state_lock = threading.Lock()
        # Route all MLX operations through a single persistent OS thread so MLX's
        # thread-local Metal/compiler state never tears down per HTTP request.
        self._mlx_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mlx-worker",
        )
        self._models: OrderedDict[str, Any] = OrderedDict()
        self._moss_ref_cache: OrderedDict[tuple[str, str, int, int, float], Any] = (
            OrderedDict()
        )
        self._qwen_ref_cache: OrderedDict[tuple[str, str, int, int, int], Any] = (
            OrderedDict()
        )
        self._qwen_icl_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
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

    @staticmethod
    def _clear_mlx_cache() -> None:
        if mx is None:
            return
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()

    def _persist_model_prompt_cache_locked(self, model: Any) -> None:
        icl = getattr(model, "_icl_cache", None)
        if not isinstance(icl, dict) or not icl:
            return
        for k, v in icl.items():
            self._qwen_icl_cache[k] = v
            self._qwen_icl_cache.move_to_end(k)
        while len(self._qwen_icl_cache) > MAX_REF_CACHE_ENTRIES:
            self._qwen_icl_cache.popitem(last=False)

    def _restore_model_prompt_cache_locked(self, model: Any) -> None:
        icl = getattr(model, "_icl_cache", None)
        if isinstance(icl, dict) and self._qwen_icl_cache:
            icl.update(self._qwen_icl_cache)

    def _unload_locked(self) -> None:
        if (
            not self._models
            and not self._moss_ref_cache
            and not self._qwen_ref_cache
            and not self._qwen_icl_cache
        ):
            return
        self._models.clear()
        self._moss_ref_cache.clear()
        self._qwen_ref_cache.clear()
        self._qwen_icl_cache.clear()
        with self._state_lock:
            self._loaded_modes = ()
        gc.collect()
        self._clear_mlx_cache()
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
                "idle_unload_secs": self.idle_unload_secs,
                "max_loaded_models": self.max_loaded_models,
            }

    def _model_dir_for_mode(self, mode: str) -> str:
        if mode == "clone":
            return self.clone_model_dir
        if mode == "custom":
            return self.custom_voice_model_dir
        if mode == "moss":
            return self.moss_model_dir
        raise ValueError(f"unsupported TTS mode: {mode}")

    def _get_model_locked(self, mode: str) -> Any:
        if mode in self._models:
            self._models.move_to_end(mode)
            return self._models[mode]
        model_dir = self._model_dir_for_mode(mode)
        if not model_dir or not Path(model_dir).exists():
            raise RuntimeError(
                f"TTS model directory not configured or missing for mode={mode}: {model_dir}"
            )
        if load_model is None:
            raise RuntimeError("mlx_audio is required to load TTS models")

        # Evict only LRU model(s) beyond max_loaded_models; preserve reference prompt caches!
        evicted_any = False
        while len(self._models) >= self.max_loaded_models:
            evicted_mode, evicted_model = self._models.popitem(last=False)
            self._persist_model_prompt_cache_locked(evicted_model)
            del evicted_model
            evicted_any = True
            print(
                f"[tts-worker] evicted LRU mode={evicted_mode} "
                f"(max_loaded_models={self.max_loaded_models}, ref caches retained)",
                flush=True,
            )
        if evicted_any:
            gc.collect()
            self._clear_mlx_cache()

        t0 = time.monotonic()
        print(f"[tts-worker] loading mode={mode} from {model_dir}", flush=True)
        model = load_model(model_path=model_dir)
        if mode == "moss":
            self._pin_local_moss_audio_tokenizer(model, model_dir)
        else:
            self._restore_model_prompt_cache_locked(model)
        self._models[mode] = model
        with self._state_lock:
            self._loaded_modes = tuple(self._models.keys())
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

    @staticmethod
    def _is_moss_nano(model: Any) -> bool:
        cfg = getattr(model, "config", None)
        if getattr(cfg, "model_type", "") == "moss_tts_nano":
            return True
        return "moss_tts_nano" in type(model).__module__

    @staticmethod
    def _resolve_local_hf_snapshot(repo_id: str, model_dir: str = "") -> str | None:
        raw = str(repo_id or "").strip()
        if not raw:
            return None
        direct = Path(raw).expanduser()
        if direct.is_dir():
            return str(direct)
        if model_dir:
            sibling = Path(model_dir) / "audio_tokenizer"
            if sibling.is_dir() and (sibling / "config.json").is_file():
                return str(sibling)
        if "/" not in raw:
            return None

        hub_roots: list[Path] = []
        if os.environ.get("HF_HUB_CACHE"):
            hub_roots.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
        if os.environ.get("HF_HOME"):
            hub_roots.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
        hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

        repo_folder = f"models--{raw.replace('/', '--')}"
        for hub in hub_roots:
            repo_dir = hub / repo_folder
            if not repo_dir.is_dir():
                continue
            candidates: list[Path] = []
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                try:
                    rev = ref_main.read_text(encoding="utf-8").strip()
                    if rev:
                        candidates.append(repo_dir / "snapshots" / rev)
                except OSError:
                    pass
            snaps = repo_dir / "snapshots"
            if snaps.is_dir():
                candidates.extend(sorted(snaps.iterdir(), reverse=True))
            for cand in candidates:
                if (
                    cand.is_dir()
                    and (cand / "config.json").is_file()
                    and any(cand.glob("*.safetensors"))
                ):
                    return str(cand)
        return None

    @classmethod
    def _pin_local_moss_audio_tokenizer(cls, model: Any, model_dir: str) -> None:
        cfg = getattr(model, "config", None)
        repo_id = getattr(cfg, "audio_tokenizer_pretrained_name_or_path", None)
        if not repo_id:
            return
        local_dir = cls._resolve_local_hf_snapshot(str(repo_id), model_dir=model_dir)
        if local_dir and local_dir != str(repo_id):
            cfg.audio_tokenizer_pretrained_name_or_path = local_dir
            print(
                f"[tts-worker] pinned offline MOSS audio tokenizer: {local_dir}",
                flush=True,
            )

    @staticmethod
    def _estimate_moss_nano_max_frames(text: str, requested_max_tokens: int) -> int:
        # MOSS-TTS-Nano runs at 12.5 Hz (0.08s/frame). Bounding max_new_frames
        # proportionally to text length catches occasional short-phrase EOS misses
        # early (~5s instead of 30s) without ever clipping normal speech.
        units = 0.0
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
                units += 1.0
            elif ch.isalnum():
                units += 0.28
        max_secs = max(2.6, units * 0.45 + 1.4)
        est_frames = int(round(max_secs * 12.5))
        return max(32, min(int(requested_max_tokens), est_frames))

    @staticmethod
    def _trim_ref_audio_if_needed(
        ref_audio: str,
        max_secs: float = 6.0,
        target_secs: float = 5.5,
    ) -> tuple[str, Path | None]:
        src = Path(ref_audio)
        if src.suffix.lower() == ".wav":
            try:
                with wave.open(str(src), "rb") as wf:
                    sr = wf.getframerate()
                    nframes = wf.getnframes()
                    if sr > 0 and (float(nframes) / float(sr)) <= max_secs:
                        return ref_audio, None
                    keep_frames = max(1, int(target_secs * sr))
                    params = wf.getparams()
                    raw = wf.readframes(keep_frames)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                with wave.open(str(tmp_path), "wb") as out_wf:
                    out_wf.setparams(
                        (
                            params.nchannels,
                            params.sampwidth,
                            params.framerate,
                            0,
                            params.comptype,
                            params.compname,
                        )
                    )
                    out_wf.writeframes(raw)
                return str(tmp_path), tmp_path
            except Exception:
                pass

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        ref_audio,
                        "-t",
                        f"{target_secs:.2f}",
                        "-ac",
                        "1",
                        "-ar",
                        "48000",
                        str(tmp_path),
                    ],
                    check=True,
                )
                return str(tmp_path), tmp_path
            except Exception:
                tmp_path.unlink(missing_ok=True)
        return ref_audio, None

    def _get_moss_prompt_codes_locked(
        self,
        model: Any,
        ref_audio: str,
        max_ref_secs: float,
    ) -> Any:
        st = Path(ref_audio).stat()
        cache_key = (
            self.moss_model_dir,
            ref_audio,
            int(st.st_mtime_ns),
            int(st.st_size),
            float(max_ref_secs),
        )
        cached = self._moss_ref_cache.get(cache_key)
        if cached is not None:
            self._moss_ref_cache.move_to_end(cache_key)
            return cached

        target_secs = min(5.5, max_ref_secs)
        trimmed_path, tmp_path = self._trim_ref_audio_if_needed(
            ref_audio, max_secs=max_ref_secs, target_secs=target_secs
        )
        try:
            t0 = time.monotonic()
            codes = model.encode_reference_audio(trimmed_path)
            if mx is not None:
                mx.eval(codes)
            shape_desc = tuple(getattr(codes, "shape", ()))
            print(
                f"[tts-worker] encoded MOSS ref_audio ({Path(ref_audio).name}) "
                f"shape={shape_desc} in {time.monotonic() - t0:.2f}s",
                flush=True,
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        while len(self._moss_ref_cache) >= MAX_REF_CACHE_ENTRIES:
            self._moss_ref_cache.popitem(last=False)
        self._moss_ref_cache[cache_key] = codes
        return codes

    def _get_qwen_ref_audio_locked(self, model: Any, ref_audio: str) -> Any:
        """Return pre-decoded MLX reference waveform when supported by Qwen3-TTS ICL cache."""
        if _mlx_load_audio is None or not isinstance(
            getattr(model, "_icl_cache", None), dict
        ):
            return ref_audio
        st = Path(ref_audio).stat()
        sr = int(getattr(model, "sample_rate", STREAM_SAMPLE_RATE) or STREAM_SAMPLE_RATE)
        cache_key = (
            self.clone_model_dir,
            ref_audio,
            int(st.st_mtime_ns),
            int(st.st_size),
            sr,
        )
        cached = self._qwen_ref_cache.get(cache_key)
        if cached is not None:
            self._qwen_ref_cache.move_to_end(cache_key)
            return cached

        wav_mx = _mlx_load_audio(ref_audio, sample_rate=sr)
        if mx is not None:
            mx.eval(wav_mx)
        while len(self._qwen_ref_cache) >= MAX_REF_CACHE_ENTRIES:
            self._qwen_ref_cache.popitem(last=False)
        self._qwen_ref_cache[cache_key] = wav_mx
        return wav_mx

    def _parse_tts_request(
        self, req: dict[str, Any], *, require_output_path: bool
    ) -> dict[str, Any]:
        text = str(req.get("text") or "").strip()
        if not text:
            raise ValueError("text must not be empty")
        mode = str(req.get("mode") or "clone").lower()
        if mode not in ("clone", "custom", "moss"):
            raise ValueError(f"unsupported TTS mode: {mode}")

        output_path: Path | None = None
        if require_output_path:
            raw_out = req.get("output_path")
            if not raw_out:
                raise ValueError("output_path is required")
            output_path = Path(str(raw_out))
            output_path.parent.mkdir(parents=True, exist_ok=True)

        language = str(req.get("language") or "chinese")
        temp_raw = req.get("temperature")
        default_temp = 0.8 if mode == "moss" else 0.78
        temperature = float(temp_raw) if temp_raw is not None else default_temp
        top_p_raw = req.get("top_p")
        top_p = float(top_p_raw) if top_p_raw is not None else None
        top_k_raw = req.get("top_k")
        top_k = int(top_k_raw) if top_k_raw is not None else None
        rep_pen_raw = req.get("repetition_penalty")
        repetition_penalty = (
            float(rep_pen_raw) if rep_pen_raw is not None else None
        )
        default_max_tokens = 375 if mode == "moss" else 1400
        max_tokens_raw = req.get("max_tokens")
        max_tokens = (
            int(max_tokens_raw) if max_tokens_raw is not None else default_max_tokens
        )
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
        elif mode == "moss":
            ref_audio = (
                str(req.get("ref_audio") or "").strip()
                or self.moss_default_ref_audio.strip()
            )
            ref_text = str(req.get("ref_text") or "").strip()
            if ref_audio and not Path(ref_audio).is_file():
                raise ValueError(f"ref_audio not found: {ref_audio}")
        else:
            speaker = str(req.get("speaker") or "Vivian")
            instruct = req.get("instruct")

        return {
            "text": text,
            "mode": mode,
            "output_path": output_path,
            "language": language,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "max_tokens": max_tokens,
            "seed": seed,
            "loudnorm": loudnorm,
            "ref_audio": ref_audio,
            "ref_text": ref_text,
            "speaker": speaker,
            "instruct": instruct,
        }

    @staticmethod
    def _chunk_to_mono_float32(
        chunk: Any, default_sr: int = STREAM_SAMPLE_RATE
    ) -> tuple[np.ndarray, int]:
        audio_obj = getattr(chunk, "audio", chunk)
        if mx is not None and hasattr(mx, "eval") and not isinstance(
            audio_obj, np.ndarray
        ):
            try:
                mx.eval(audio_obj)
            except Exception:
                pass
        sr = int(getattr(chunk, "sample_rate", None) or default_sr)
        arr = np.array(audio_obj, dtype=np.float32, copy=True)
        if arr.ndim == 2:
            if arr.shape[1] <= 8 and arr.shape[0] >= arr.shape[1]:
                arr = arr.mean(axis=1)
            elif arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.reshape(-1)
        else:
            arr = arr.reshape(-1)
        return arr, sr

    def synthesize(self, req: dict[str, Any]) -> dict[str, Any]:
        params = self._parse_tts_request(req, require_output_path=True)
        output_path: Path = params["output_path"]

        t0 = time.monotonic()
        parts, sample_rate = self._mlx_executor.submit(
            self._synthesize_mlx,
            mode=params["mode"],
            text=params["text"],
            language=params["language"],
            temperature=params["temperature"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            repetition_penalty=params["repetition_penalty"],
            max_tokens=params["max_tokens"],
            seed=params["seed"],
            ref_audio=params["ref_audio"],
            ref_text=params["ref_text"],
            speaker=params["speaker"],
            instruct=params["instruct"],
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
            if params["loudnorm"] and ffmpeg_bin:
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

    def _build_sentence_generator_locked(
        self,
        model: Any,
        *,
        mode: str,
        sentence: str,
        language: str,
        temperature: float,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float | None,
        max_tokens: int,
        ref_audio: str,
        ref_text: str,
        speaker: str,
        instruct: Any,
        stream: bool,
    ) -> Any:
        if mode == "clone":
            sig = inspect.signature(model.generate)
            ref_arg = self._get_qwen_ref_audio_locked(model, ref_audio)
            kwargs: dict[str, Any] = {
                "text": sentence,
                "ref_audio": ref_arg,
                "ref_text": ref_text,
                "lang_code": language,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "verbose": False,
            }
            if stream and self._supports_kwarg(sig, "stream"):
                kwargs["stream"] = True
                if self._supports_kwarg(sig, "streaming_interval"):
                    kwargs["streaming_interval"] = DEFAULT_STREAMING_INTERVAL_SECS
            self._attach_prosody_kwargs(
                sig, kwargs, top_p, top_k, repetition_penalty
            )
            return model.generate(**kwargs)

        if mode == "moss":
            is_nano = self._is_moss_nano(model)
            sig = inspect.signature(model.generate)
            eff_max_tokens = (
                self._estimate_moss_nano_max_frames(sentence, max_tokens)
                if is_nano
                else max_tokens
            )
            kwargs = {
                "text": sentence,
                "stream": bool(stream),
                "max_tokens": eff_max_tokens,
                "temperature": temperature,
            }
            if stream:
                if self._supports_kwarg(sig, "streaming_interval"):
                    kwargs["streaming_interval"] = DEFAULT_STREAMING_INTERVAL_SECS
                if self._supports_kwarg(sig, "streaming_first_chunk_frames"):
                    kwargs["streaming_first_chunk_frames"] = (
                        DEFAULT_MOSS_FIRST_CHUNK_FRAMES
                    )
            self._attach_prosody_kwargs(
                sig, kwargs, top_p, top_k, repetition_penalty
            )
            if ref_audio:
                if hasattr(model, "encode_reference_audio") and self._supports_kwarg(
                    sig, "prompt_audio_codes"
                ):
                    max_ref_secs = 6.0 if is_nano else 15.0
                    kwargs["prompt_audio_codes"] = self._get_moss_prompt_codes_locked(
                        model, ref_audio, max_ref_secs=max_ref_secs
                    )
                else:
                    kwargs["ref_audio"] = ref_audio
                kwargs["mode"] = "voice_clone"
            else:
                if is_nano:
                    raise ValueError(
                        "MOSS-TTS-Nano requires reference audio: select a cloned voice "
                        "or set [voice.tts].moss_default_ref_audio in mira.toml"
                    )
                kwargs["mode"] = "generation"

            if not stream:
                return model.generate(**kwargs)

            # Set stream=True for MOSS-TTS; transparently fall back per-sentence if an older/Nano
            # checkpoint raises NotImplementedError before emitting its first streaming frame.
            def _moss_stream_iter() -> Iterator[Any]:
                gen_iter = model.generate(**kwargs)
                it = iter(gen_iter)
                try:
                    first = next(it)
                except StopIteration:
                    return
                except NotImplementedError:
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs["stream"] = False
                    fallback_kwargs.pop("streaming_interval", None)
                    fallback_kwargs.pop("streaming_first_chunk_frames", None)
                    yield from model.generate(**fallback_kwargs)
                    return
                yield first
                yield from it

            return _moss_stream_iter()

        # mode == "custom"
        if hasattr(model, "generate_custom_voice"):
            sig = inspect.signature(model.generate_custom_voice)
            kwargs = {
                "text": sentence,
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
            if stream and self._supports_kwarg(sig, "stream"):
                kwargs["stream"] = True
                if self._supports_kwarg(sig, "streaming_interval"):
                    kwargs["streaming_interval"] = DEFAULT_STREAMING_INTERVAL_SECS
            self._attach_prosody_kwargs(
                sig, kwargs, top_p, top_k, repetition_penalty
            )
            return model.generate_custom_voice(**kwargs)

        sig = inspect.signature(model.generate)
        kwargs = {
            "text": sentence,
            "voice": speaker,
            "lang_code": language,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "verbose": False,
        }
        if instruct and self._supports_kwarg(sig, "instruct"):
            kwargs["instruct"] = str(instruct)
        if stream and self._supports_kwarg(sig, "stream"):
            kwargs["stream"] = True
            if self._supports_kwarg(sig, "streaming_interval"):
                kwargs["streaming_interval"] = DEFAULT_STREAMING_INTERVAL_SECS
        self._attach_prosody_kwargs(
            sig, kwargs, top_p, top_k, repetition_penalty
        )
        return model.generate(**kwargs)

    def synthesize_stream(
        self,
        req: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> Iterator[bytes]:
        """Yield a 44-byte streaming 24 kHz PCM16LE WAV header followed immediately by live PCM chunks.

        Splits long texts into sentences/clauses and pipelines MLX GPU generation on `_mlx_executor`
        ahead of CPU resampling/peak-safe NumPy gain normalization and HTTP socket writes.
        """
        params = self._parse_tts_request(req, require_output_path=False)
        sentences = split_tts_sentences(params["text"])
        if not sentences:
            raise ValueError("text must not be empty")

        # Fail fast with clean 400/500 before HTTP 200 headers if model_dir is unconfigured/missing.
        model_dir = self._model_dir_for_mode(params["mode"])
        if not model_dir or not Path(model_dir).exists():
            raise RuntimeError(
                f"TTS model directory not configured or missing for mode={params['mode']}: {model_dir}"
            )

        stop_ev = cancel_event if cancel_event is not None else threading.Event()
        item_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=32)

        def _put_with_cancel(tag: str, payload: Any) -> bool:
            while not stop_ev.is_set():
                try:
                    item_q.put((tag, payload), timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _produce_mlx() -> None:
            with self._state_lock:
                self._in_flight += 1
                self._last_used = time.monotonic()
            model: Any = None
            try:
                if stop_ev.is_set():
                    return
                model = self._get_model_locked(params["mode"])
                if params["mode"] == "moss" and not params["ref_audio"] and self._is_moss_nano(model):
                    raise ValueError(
                        "MOSS-TTS-Nano requires reference audio: select a cloned voice "
                        "or set [voice.tts].moss_default_ref_audio in mira.toml"
                    )
                if params["seed"] is not None and mx is not None:
                    mx.random.seed(int(params["seed"]))

                if not _put_with_cancel("ready", None):
                    return

                default_sr = int(
                    getattr(model, "sample_rate", STREAM_SAMPLE_RATE)
                    or STREAM_SAMPLE_RATE
                )
                for sentence in sentences:
                    if stop_ev.is_set():
                        break
                    gen = self._build_sentence_generator_locked(
                        model,
                        mode=params["mode"],
                        sentence=sentence,
                        language=params["language"],
                        temperature=params["temperature"],
                        top_p=params["top_p"],
                        top_k=params["top_k"],
                        repetition_penalty=params["repetition_penalty"],
                        max_tokens=params["max_tokens"],
                        ref_audio=params["ref_audio"],
                        ref_text=params["ref_text"],
                        speaker=params["speaker"],
                        instruct=params["instruct"],
                        stream=True,
                    )
                    try:
                        for chunk in gen:
                            if stop_ev.is_set():
                                break
                            arr, sr = self._chunk_to_mono_float32(
                                chunk, default_sr=default_sr
                            )
                            if arr.size > 0 and not _put_with_cancel(
                                "chunk", (arr, sr)
                            ):
                                break
                    finally:
                        close_fn = getattr(gen, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass
                if model is not None:
                    self._persist_model_prompt_cache_locked(model)
            except BaseException as exc:
                _put_with_cancel("error", exc)
            finally:
                with self._state_lock:
                    self._in_flight -= 1
                    self._last_used = time.monotonic()
                _put_with_cancel("eof", None)

        self._mlx_executor.submit(_produce_mlx)

        # Wait for model load / initial validation before committing HTTP 200 streaming headers.
        first_tag, first_payload = item_q.get()
        if first_tag == "error":
            stop_ev.set()
            raise first_payload
        if first_tag == "eof":
            return

        normalizer = _StreamingPcmNormalizer(
            loudnorm=params["loudnorm"],
            target_sample_rate=STREAM_SAMPLE_RATE,
        )

        def _stream_gen() -> Iterator[bytes]:
            try:
                yield build_streaming_wav_header(
                    sample_rate=STREAM_SAMPLE_RATE,
                    channels=1,
                    bits_per_sample=16,
                )
                while True:
                    tag, payload = item_q.get()
                    if tag == "chunk":
                        arr, sr = payload
                        pcm_bytes = normalizer.process_chunk(arr, sr)
                        if pcm_bytes:
                            yield pcm_bytes
                    elif tag == "error":
                        raise payload
                    elif tag == "eof":
                        tail = normalizer.flush()
                        if tail:
                            yield tail
                        break
            finally:
                stop_ev.set()

        return _stream_gen()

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
            if seed is not None and mx is not None:
                mx.random.seed(int(seed))

            if mode == "clone":
                sig = inspect.signature(model.generate)
                ref_arg = self._get_qwen_ref_audio_locked(model, ref_audio)
                kwargs: dict[str, Any] = {
                    "text": text,
                    "ref_audio": ref_arg,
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
            elif mode == "moss":
                is_nano = self._is_moss_nano(model)
                sig = inspect.signature(model.generate)
                eff_max_tokens = (
                    self._estimate_moss_nano_max_frames(text, max_tokens)
                    if is_nano
                    else max_tokens
                )
                kwargs = {
                    "text": text,
                    "stream": False,
                    "max_tokens": eff_max_tokens,
                    "temperature": temperature,
                }
                self._attach_prosody_kwargs(
                    sig, kwargs, top_p, top_k, repetition_penalty
                )
                if ref_audio:
                    if hasattr(model, "encode_reference_audio") and self._supports_kwarg(
                        sig, "prompt_audio_codes"
                    ):
                        max_ref_secs = 6.0 if is_nano else 15.0
                        kwargs["prompt_audio_codes"] = self._get_moss_prompt_codes_locked(
                            model, ref_audio, max_ref_secs=max_ref_secs
                        )
                    else:
                        kwargs["ref_audio"] = ref_audio
                    kwargs["mode"] = "voice_clone"
                else:
                    if is_nano:
                        raise ValueError(
                            "MOSS-TTS-Nano requires reference audio: select a cloned voice "
                            "or set [voice.tts].moss_default_ref_audio in mira.toml"
                        )
                    kwargs["mode"] = "generation"

                def _collect_gen(gen_iter: Any) -> tuple[list[np.ndarray], int]:
                    out_parts: list[np.ndarray] = []
                    sr = sample_rate
                    for chunk in gen_iter:
                        arr, sr = self._chunk_to_mono_float32(
                            chunk, default_sr=sr
                        )
                        if arr.size > 0:
                            out_parts.append(arr)
                    return out_parts, sr

                parts, sample_rate = _collect_gen(model.generate(**kwargs))
                if is_nano and parts:
                    total_samples = sum(p.size for p in parts)
                    dur_s = float(total_samples) / float(sample_rate)
                    ceiling_s = float(eff_max_tokens) / 12.5
                    # If MOSS-TTS-Nano hit the frame ceiling without EOS, retry once with a fresh seed.
                    if dur_s >= (ceiling_s - 0.20):
                        retry_seed = (int(seed) if seed is not None else 102515) + 101
                        if mx is not None:
                            mx.random.seed(retry_seed)
                        print(
                            f"[tts-worker] MOSS-TTS-Nano hit ceiling ({dur_s:.2f}s >= {ceiling_s:.2f}s); "
                            f"retrying once with seed={retry_seed}",
                            flush=True,
                        )
                        retry_parts, retry_sr = _collect_gen(model.generate(**kwargs))
                        if retry_parts:
                            retry_samples = sum(p.size for p in retry_parts)
                            if retry_samples < total_samples:
                                parts, sample_rate = retry_parts, retry_sr
                return parts, sample_rate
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
                arr, sample_rate = self._chunk_to_mono_float32(
                    chunk, default_sr=sample_rate
                )
                if arr.size > 0:
                    parts.append(arr)
            self._persist_model_prompt_cache_locked(model)
            return parts, sample_rate
        finally:
            with self._state_lock:
                self._in_flight -= 1
                self._last_used = time.monotonic()


def make_handler(runtime: TtsRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True

        def _write_http_chunk(self, chunk: bytes) -> None:
            if not chunk:
                return
            header = f"{len(chunk):x}\r\n".encode("ascii")
            self.wfile.write(header)
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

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
                elif self.path == "/synthesize_stream":
                    try:
                        req = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        self._send(
                            400,
                            {"ok": False, "error": f"invalid JSON body: {exc}"},
                        )
                        return
                    if not isinstance(req, dict):
                        self._send(
                            400,
                            {"ok": False, "error": "JSON body must be an object"},
                        )
                        return

                    cancel_ev = threading.Event()
                    try:
                        stream_iter = runtime.synthesize_stream(
                            req, cancel_event=cancel_ev
                        )
                    except ValueError as exc:
                        self._send(400, {"ok": False, "error": str(exc)})
                        return
                    except Exception as exc:
                        self._send(500, {"ok": False, "error": str(exc)})
                        return

                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Accel-Buffering", "no")
                        self.end_headers()
                        self.wfile.flush()

                        for chunk in stream_iter:
                            self._write_http_chunk(chunk)
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        cancel_ev.set()
                        self.close_connection = True
                    except Exception as exc:
                        cancel_ev.set()
                        self.close_connection = True
                        print(
                            f"[tts-worker] synthesize_stream aborted mid-stream: {exc}",
                            flush=True,
                        )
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
    parser.add_argument("--moss-model-dir", default="")
    parser.add_argument("--moss-default-ref-audio", default="")
    parser.add_argument("--idle-unload-secs", type=int, default=600)
    args = parser.parse_args()

    runtime = TtsRuntime(
        clone_model_dir=args.clone_model_dir,
        custom_voice_model_dir=args.custom_voice_model_dir,
        moss_model_dir=args.moss_model_dir,
        moss_default_ref_audio=args.moss_default_ref_audio,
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
