#!/usr/bin/env python3
"""Live end-to-end verification for Mira Low-Latency Upgrade (Tracks M1-M4).

Pure Python 3 stdlib (zero third-party dependencies). Tests against a live Mira
daemon backed by real Splash 1.8.2 and local Qwen3-ASR:
  - M1: Vision Byte Cache (raw/JSON upload, dedup hit, 409 miss, 10-turn >=85% reduction + KV hit)
  - M2: /v1/chat/prefill (TTFT reduction >=40%, foreground preemption, same-session superseding)
  - M3: WS /v1/audio/transcriptions/stream (VAD, <500ms partial, monotonic stable_prefix, final,
        batch /v1/audio/transcriptions parity, abrupt disconnect recovery)
  - M4: reasoning_effort pass-through ("none" vs "low"), non-stream & stream telemetry headers,
        and trailing SSE mira_telemetry event right before data: [DONE]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import random
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import zlib
from pathlib import Path
from typing import Any


def _resolve_api_key(cli_key: str | None) -> str:
    if cli_key:
        return cli_key
    env_key = os.environ.get("MIRA_API_KEY")
    if env_key:
        return env_key
    cfg_path = Path.home() / ".config" / "mira" / "mira.toml"
    if cfg_path.is_file():
        in_server = False
        for line in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("["):
                in_server = s == "[server]"
            elif in_server and s.startswith("api_key"):
                _, _, rhs = s.partition("=")
                val = rhs.split("#", 1)[0].strip().strip("\"'")
                if val:
                    return val
    return "mira"


class HttpClient:
    """Lightweight pure-stdlib HTTP/1.1 client with header capture and SSE streaming."""

    def __init__(self, base_url: str, api_key: str) -> None:
        parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"unsupported URL scheme: {parsed.scheme}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def request_raw(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        auth: bool = True,
        timeout: float = 180.0,
    ) -> tuple[int, dict[str, str], bytes]:
        hdrs: dict[str, str] = {}
        if auth:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if headers:
            hdrs.update(headers)
        conn = self._connect(timeout)
        try:
            conn.request(method, f"{self.base_path}{path}", body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        auth: bool = True,
        timeout: float = 180.0,
    ) -> tuple[int, dict[str, str], dict[str, Any], int]:
        hdrs = dict(extra_headers or {})
        body: bytes | None = None
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        status, resp_headers, raw = self.request_raw(
            method, path, body=body, headers=hdrs, auth=auth, timeout=timeout
        )
        text = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text) if text.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw": text}
        return status, resp_headers, parsed, len(body or b"")

    def stream_chat(
        self,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        hdrs = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            hdrs.update(extra_headers)
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        conn = self._connect(timeout)
        t0 = time.monotonic()
        first_any_delta_ms: float | None = None
        first_visible_delta_ms: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] = {}
        events: list[str] = []
        mira_telemetry: dict[str, Any] | None = None
        mira_telemetry_index: int | None = None
        done_index: int | None = None
        try:
            conn.request("POST", f"{self.base_path}/v1/chat/completions", body=body, headers=hdrs)
            resp = conn.getresponse()
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if status != 200:
                err_raw = resp.read().decode("utf-8", errors="replace")
                return {
                    "status": status,
                    "headers": resp_headers,
                    "error": err_raw,
                    "req_bytes": len(body),
                }
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                item = line[5:].strip()
                if not item:
                    continue
                idx = len(events)
                events.append(item)
                if item == "[DONE]":
                    done_index = idx
                    continue
                try:
                    chunk = json.loads(item)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk.get("mira_telemetry"), dict):
                    mira_telemetry = chunk["mira_telemetry"]
                    mira_telemetry_index = idx
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if rc:
                        if first_any_delta_ms is None:
                            first_any_delta_ms = (time.monotonic() - t0) * 1000.0
                        reasoning_parts.append(rc)
                    if ct:
                        now_ms = (time.monotonic() - t0) * 1000.0
                        if first_any_delta_ms is None:
                            first_any_delta_ms = now_ms
                        if first_visible_delta_ms is None:
                            first_visible_delta_ms = now_ms
                        content_parts.append(ct)
            total_ms = (time.monotonic() - t0) * 1000.0
            return {
                "status": status,
                "headers": resp_headers,
                "req_bytes": len(body),
                "ttft_ms": round(first_any_delta_ms or total_ms, 1),
                "first_visible_ms": round(first_visible_delta_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "content": "".join(content_parts),
                "reasoning": "".join(reasoning_parts),
                "usage": usage,
                "mira_telemetry": mira_telemetry,
                "mira_telemetry_index": mira_telemetry_index,
                "done_index": done_index,
                "event_count": len(events),
            }
        finally:
            conn.close()


class StdlibWebSocket:
    """Minimal RFC 6455 client over stdlib socket (supports masked binary/text/ping/close)."""

    def __init__(
        self,
        base_url: str,
        path_and_query: str,
        api_key: str,
        timeout: float = 30.0,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
        use_tls = parsed.scheme in ("https", "wss")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        full_path = f"{parsed.path.rstrip('/')}{path_and_query}"

        raw_sock = socket.create_connection((host, port), timeout=timeout)
        if use_tls:
            ctx = ssl.create_default_context()
            raw_sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = raw_sock
        self._buf = bytearray()
        self._send_lock = threading.Lock()
        self.closed = False

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1(
                (ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")
            ).digest()
        ).decode("ascii")

        req = (
            f"GET {full_path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"Authorization: Bearer {api_key}\r\n"
            f"\r\n"
        ).encode("ascii")
        self.sock.sendall(req)

        while b"\r\n\r\n" not in self._buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed unexpectedly")
            self._buf.extend(chunk)

        hdr_end = self._buf.index(b"\r\n\r\n")
        raw_hdr = bytes(self._buf[:hdr_end]).decode("iso-8859-1")
        del self._buf[: hdr_end + 4]
        lines = raw_hdr.split("\r\n")
        status_line = lines[0]
        if "101" not in status_line:
            raise RuntimeError(f"WebSocket upgrade rejected: {status_line}")
        hdr_map: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdr_map[k.strip().lower()] = v.strip()
        if hdr_map.get("sec-websocket-accept") != expected_accept:
            raise RuntimeError("WebSocket Sec-WebSocket-Accept mismatch")

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket EOF")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self._send_lock:
            self.sock.sendall(bytes(header) + masked)

    def send_binary(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv(self, timeout: float = 30.0) -> tuple[str, Any] | None:
        self.sock.settimeout(timeout)
        frag_opcode: int | None = None
        frag_buf = bytearray()
        while True:
            try:
                b0, b1 = self._read_exact(2)
            except (EOFError, TimeoutError, socket.timeout, OSError):
                return None
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask_key = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # close
                self.closed = True
                return None
            if opcode == 0x9:  # ping -> pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x0:  # continuation
                frag_buf.extend(payload)
                if fin:
                    op = frag_opcode or 0x1
                    data = bytes(frag_buf)
                    frag_opcode = None
                    frag_buf.clear()
                    if op == 0x1:
                        return ("text", data.decode("utf-8", errors="replace"))
                    return ("binary", data)
                continue
            if not fin:
                frag_opcode = opcode
                frag_buf = bytearray(payload)
                continue
            if opcode == 0x1:
                return ("text", payload.decode("utf-8", errors="replace"))
            if opcode == 0x2:
                return ("binary", payload)

    def close(self, abrupt: bool = False) -> None:
        if not abrupt and not self.closed:
            try:
                self._send_frame(0x8, b"")
            except OSError:
                pass
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


def make_synthetic_png(
    width: int,
    height: int,
    seed: int,
    base_rgb: tuple[int, int, int],
    noise_amp: int = 96,
) -> bytes:
    """Create a valid high-entropy RGB PNG (~150-300KB at 256x256..384x384) using pure stdlib."""
    rng = random.Random(seed)
    br, bg, bb = base_rgb
    rows: list[bytes] = []
    # Build deterministic high-entropy scanlines with subtle color bias so PNG is realistic & non-trivial.
    for y in range(height):
        row = bytearray(1 + width * 3)
        row[0] = 0  # PNG filter type None
        # Generate pseudo-random bytes per row quickly via getrandbits
        raw_noise = rng.getrandbits(width * 24).to_bytes(width * 3, "little")
        stripe = ((y // 16) % 2) * 20
        for x in range(width):
            i = x * 3
            off = 1 + i
            r = (br + stripe + (raw_noise[i] % noise_amp)) & 0xFF
            g = (bg + (raw_noise[i + 1] % noise_amp)) & 0xFF
            b = (bb + (raw_noise[i + 2] % noise_amp)) & 0xFF
            row[off] = r
            row[off + 1] = g
            row[off + 2] = b
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )


def make_unique_context(nonce: str, words: int = 450) -> str:
    """Generate a high-entropy unique system context block so prefill work is cleanly measurable."""
    rng = random.Random(nonce)
    vocab = [
        "telemetry", "scheduler", "pipeline", "snapshot", "matrix", "latency",
        "context", "kvcache", "runtime", "gateway", "preempt", "vision",
        "encoder", "decoder", "horizon", "quantum", "adapter", "routing",
        "stream", "buffer", "signal", "anchor", "vector", "kernel",
    ]
    parts = [f"SessionNonce={nonce}."]
    for i in range(words):
        parts.append(f"{vocab[rng.randrange(len(vocab))]}-{i:03d}-{rng.randrange(1000, 9999)}")
    return " ".join(parts)


def make_wav_from_pcm16(pcm: bytes, sample_rate: int = 16000) -> bytes:
    data_size = len(pcm)
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + pcm


def build_multipart_audio(filename: str, wav_bytes: bytes, language: str = "zh") -> tuple[bytes, str]:
    boundary = f"----MiraSmokeBoundary{uuid.uuid4().hex}"
    body = bytearray()
    for field_name, val in [("language", language), ("model", "qwen3-asr")]:
        body.extend(f"--{boundary}\r\n".encode("ascii"))
        body.extend(
            f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n{val}\r\n'.encode("utf-8")
        )
    body.extend(f"--{boundary}\r\n".encode("ascii"))
    body.extend(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    body.extend(wav_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _pick_macos_say_voice() -> str | None:
    try:
        out = subprocess.check_output(["say", "-v", "?"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    zh_voices: list[str] = []
    for line in out.splitlines():
        if "zh_CN" in line:
            name = line.split("zh_CN", 1)[0].strip()
            if name:
                zh_voices.append(name)
    for preferred in ("Tingting", "Eddy", "Reed", "Flo", "Sandy"):
        for v in zh_voices:
            if v.lower().startswith(preferred.lower()):
                return v
    return zh_voices[0] if zh_voices else None


def synthesize_bilingual_pcm16(sample_rate: int = 16000) -> bytes:
    """Synthesize a ~10s mixed Chinese+English 16kHz mono PCM16 clip with 500ms lead + 1000ms tail silence."""
    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not say_bin or not ffmpeg_bin:
        raise RuntimeError("macOS 'say' and 'ffmpeg' are required to synthesize live ASR speech")

    voice = _pick_macos_say_voice()
    # Continuous bilingual sentence (~9-10s with 500ms lead + 1000ms tail silence)
    script = (
        "今天我们来测试 Mira 低延迟实时语音识别系统，支持中文和 English 混合输入，"
        "在说话过程中持续输出稳定字幕，并在停顿后自动完成最终转写。"
    )
    with tempfile.TemporaryDirectory(prefix="mira-smoke-asr-") as tmpdir:
        aiff_path = Path(tmpdir) / "speech.aiff"
        pcm_path = Path(tmpdir) / "speech.pcm"
        cmd = [say_bin, "-o", str(aiff_path), "-r", "185"]
        if voice:
            cmd.extend(["-v", voice])
        cmd.append(script)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            [
                ffmpeg_bin,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(aiff_path),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "s16le",
                str(pcm_path),
            ],
            check=True,
        )
        speech_pcm = pcm_path.read_bytes()

    lead_silence = bytes((sample_rate * 500 // 1000) * 2)
    tail_silence = bytes((sample_rate * 1000 // 1000) * 2)
    return lead_silence + speech_pcm + tail_silence


def synthesize_short_pcm16(sample_rate: int = 16000) -> bytes:
    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not say_bin or not ffmpeg_bin:
        raise RuntimeError("macOS 'say' and 'ffmpeg' are required")
    voice = _pick_macos_say_voice()
    with tempfile.TemporaryDirectory(prefix="mira-smoke-short-") as tmpdir:
        aiff_path = Path(tmpdir) / "short.aiff"
        pcm_path = Path(tmpdir) / "short.pcm"
        cmd = [say_bin, "-o", str(aiff_path), "-r", "200"]
        if voice:
            cmd.extend(["-v", voice])
        cmd.append("你好世界，测试恢复成功。")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            [
                ffmpeg_bin,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(aiff_path),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "s16le",
                str(pcm_path),
            ],
            check=True,
        )
        speech_pcm = pcm_path.read_bytes()
    lead = bytes((sample_rate * 200 // 1000) * 2)
    tail = bytes((sample_rate * 400 // 1000) * 2)
    return lead + speech_pcm + tail


def run_track_m1(client: HttpClient, model: str) -> dict[str, Any]:
    print("\n=== Track M1: Vision Byte Cache + 10-Turn 2-Image Reduction + Live Splash KV Hit ===")
    run_nonce = uuid.uuid4().hex[:12]
    img1 = make_synthetic_png(256, 256, seed=101 + int(run_nonce[:4], 16), base_rgb=(180, 40, 40))
    img2 = make_synthetic_png(256, 256, seed=202 + int(run_nonce[4:8], 16), base_rgb=(40, 80, 190))
    print(f"  Generated synthetic PNGs: img1={len(img1)} B, img2={len(img2)} B")
    assert 150_000 <= len(img1) <= 350_000, f"img1 size out of range: {len(img1)}"
    assert 150_000 <= len(img2) <= 350_000, f"img2 size out of range: {len(img2)}"

    # 1. Raw binary upload (hit=false), then re-upload (hit=true)
    status, _, raw1 = client.request_raw(
        "POST", "/v1/vision/cache", body=img1, headers={"Content-Type": "image/png"}
    )
    assert status == 200, f"raw upload failed: {status} {raw1!r}"
    r1 = json.loads(raw1.decode("utf-8"))
    exp_sha1 = hashlib.sha256(img1).hexdigest()
    assert r1["hit"] is False, f"expected hit=false on first upload, got {r1}"
    assert r1["sha256"] == exp_sha1 and r1["key"] == f"cache://{exp_sha1}"
    assert r1["bytes"] == len(img1)

    status, _, raw1b = client.request_raw(
        "POST", "/v1/vision/cache", body=img1, headers={"Content-Type": "image/png"}
    )
    assert status == 200
    r1b = json.loads(raw1b.decode("utf-8"))
    assert r1b["hit"] is True and r1b["key"] == r1["key"], f"expected hit=true on re-upload: {r1b}"

    # 2. JSON upload (hit=false)
    img2_b64 = base64.b64encode(img2).decode("ascii")
    status, _, r2, upload2_bytes = client.request_json(
        "POST", "/v1/vision/cache", {"data_b64": img2_b64, "mime": "image/png"}
    )
    assert status == 200, f"JSON upload failed: {status} {r2}"
    exp_sha2 = hashlib.sha256(img2).hexdigest()
    assert r2["hit"] is False and r2["key"] == f"cache://{exp_sha2}" and r2["bytes"] == len(img2)
    print(f"  Upload checks OK: raw(hit=false->true), json(hit=false), keys={r1['key'][:20]}..., {r2['key'][:20]}...")

    # 3. Verify 409 VISION_CACHE_MISS with exact missing_keys
    missing_key = "cache://" + ("deadbeef" * 8)
    status, _, miss_body, _ = client.request_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "stream": False,
            "max_tokens": 8,
            "reasoning_effort": "none",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe"},
                        {"type": "image_url", "image_url": {"url": missing_key}},
                    ],
                }
            ],
        },
    )
    assert status == 409, f"expected 409 on missing cache key, got {status}: {miss_body}"
    err_obj = miss_body.get("error") or {}
    assert err_obj.get("code") == "VISION_CACHE_MISS", f"unexpected error code: {miss_body}"
    assert err_obj.get("missing_keys") == [missing_key], f"missing_keys mismatch: {miss_body}"
    print(f"  409 VISION_CACHE_MISS check OK: missing_keys={err_obj['missing_keys']}")

    # 4. 10-turn append-only 2-image session
    img1_uri = f"data:image/png;base64,{base64.b64encode(img1).decode('ascii')}"
    img2_uri = f"data:image/png;base64,{img2_b64}"

    cached_messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"You are a concise visual assistant. Session={run_nonce}."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Turn 1: Note both images and reply with two words."},
                {"type": "image_url", "image_url": {"url": r1["key"]}},
                {"type": "image_url", "image_url": {"url": r2["key"]}},
            ],
        },
    ]
    inline_messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"You are a concise visual assistant. Session={run_nonce}."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Turn 1: Note both images and reply with two words."},
                {"type": "image_url", "image_url": {"url": img1_uri}},
                {"type": "image_url", "image_url": {"url": img2_uri}},
            ],
        },
    ]

    total_cached_chat_bytes = 0
    total_inline_chat_bytes = 0
    cached_tokens_per_turn: list[int] = []
    min_vision_hits = 999

    for turn in range(1, 11):
        if turn > 1:
            q = f"Turn {turn}: Reply with just the number {turn}."
            cached_messages.append({"role": "user", "content": q})
            inline_messages.append({"role": "user", "content": q})

        cached_payload = {
            "model": model,
            "stream": False,
            "max_tokens": 12,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "messages": cached_messages,
        }
        inline_payload = {
            "model": model,
            "stream": False,
            "max_tokens": 12,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "messages": inline_messages,
        }
        inline_bytes = len(json.dumps(inline_payload, separators=(",", ":")).encode("utf-8"))
        total_inline_chat_bytes += inline_bytes

        status, hdrs, resp_json, sent_bytes = client.request_json(
            "POST", "/v1/chat/completions", cached_payload
        )
        assert status == 200, f"M1 turn {turn} failed ({status}): {resp_json}"
        total_cached_chat_bytes += sent_bytes

        v_hits = int(hdrs.get("x-mira-vision-cache-hits", "0"))
        min_vision_hits = min(min_vision_hits, v_hits)
        assert v_hits >= 2, f"turn {turn}: expected X-Mira-Vision-Cache-Hits >= 2, got {v_hits}"

        usage = resp_json.get("usage") or {}
        ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        cached_tokens_per_turn.append(ct)

        reply = ((resp_json.get("choices") or [{}])[0].get("message") or {}).get("content") or "OK"
        cached_messages.append({"role": "assistant", "content": reply})
        inline_messages.append({"role": "assistant", "content": reply})

    upload_total_bytes = len(img1) + upload2_bytes
    chat_reduction_pct = (1.0 - total_cached_chat_bytes / total_inline_chat_bytes) * 100.0
    e2e_reduction_pct = (
        1.0 - (total_cached_chat_bytes + upload_total_bytes) / total_inline_chat_bytes
    ) * 100.0
    max_cached_tokens = max(cached_tokens_per_turn[1:]) if len(cached_tokens_per_turn) > 1 else 0

    print(
        f"  10-turn bytes: inline={total_inline_chat_bytes:,} B | "
        f"cached_chat={total_cached_chat_bytes:,} B ({chat_reduction_pct:.2f}% reduction) | "
        f"with_uploads={total_cached_chat_bytes + upload_total_bytes:,} B ({e2e_reduction_pct:.2f}% reduction)"
    )
    print(f"  Vision cache hits/turn >= {min_vision_hits} | cached_tokens turns 1..10 = {cached_tokens_per_turn}")

    assert chat_reduction_pct >= 85.0, f"chat reduction {chat_reduction_pct:.2f}% < 85%"
    assert e2e_reduction_pct >= 85.0, f"end-to-end reduction (with uploads) {e2e_reduction_pct:.2f}% < 85%"
    assert max_cached_tokens > 0, f"expected live Splash cached_tokens > 0, got {cached_tokens_per_turn}"

    return {
        "img1_bytes": len(img1),
        "img2_bytes": len(img2),
        "inline_10turn_bytes": total_inline_chat_bytes,
        "cached_10turn_bytes": total_cached_chat_bytes,
        "cached_plus_uploads_bytes": total_cached_chat_bytes + upload_total_bytes,
        "chat_reduction_pct": round(chat_reduction_pct, 2),
        "e2e_reduction_pct": round(e2e_reduction_pct, 2),
        "min_vision_cache_hits": min_vision_hits,
        "cached_tokens_turns": cached_tokens_per_turn,
    }


def _upload_png(client: HttpClient, png_bytes: bytes) -> str:
    status, _, raw = client.request_raw(
        "POST", "/v1/vision/cache", body=png_bytes, headers={"Content-Type": "image/png"}
    )
    assert status == 200, f"vision cache upload failed: {status} {raw!r}"
    return json.loads(raw.decode("utf-8"))["key"]


def run_track_m2(client: HttpClient, model: str) -> dict[str, Any]:
    print("\n=== Track M2: Prefill TTFT Acceleration (>=40%) + Preemption + Superseding ===")
    nonce_a = uuid.uuid4().hex
    nonce_b = uuid.uuid4().hex

    # Use 384x384 synthetic PNGs (~260-320KB each) + ~600-word unique context so vision + prompt
    # encoding takes measurable time (~600-1500ms unwarmed) on Apple Silicon Splash 1.8.2.
    img_a1 = make_synthetic_png(320, 320, seed=int(nonce_a[:6], 16), base_rgb=(170, 50, 50))
    img_a2 = make_synthetic_png(320, 320, seed=int(nonce_a[6:12], 16), base_rgb=(50, 170, 50))
    img_b1 = make_synthetic_png(320, 320, seed=int(nonce_b[:6], 16), base_rgb=(50, 50, 170))
    img_b2 = make_synthetic_png(320, 320, seed=int(nonce_b[6:12], 16), base_rgb=(170, 140, 40))

    key_a1 = _upload_png(client, img_a1)
    key_a2 = _upload_png(client, img_a2)
    key_b1 = _upload_png(client, img_b1)
    key_b2 = _upload_png(client, img_b2)

    ctx_a = make_unique_context(nonce_a, words=650)
    ctx_b = make_unique_context(nonce_b, words=650)

    prefix_a = [
        {"role": "system", "content": ctx_a},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect both attached frames carefully."},
                {"type": "image_url", "image_url": {"url": key_a1}},
                {"type": "image_url", "image_url": {"url": key_a2}},
            ],
        },
    ]
    prefix_b = [
        {"role": "system", "content": ctx_b},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect both attached frames carefully."},
                {"type": "image_url", "image_url": {"url": key_b1}},
                {"type": "image_url", "image_url": {"url": key_b2}},
            ],
        },
    ]
    followup_user = {"role": "user", "content": "Answer in 5 words: are both frames visible?"}

    # 1. Measure UNWARMED streaming TTFT (Pair A, no prior prefill)
    unwarmed = client.stream_chat(
        {
            "model": model,
            "stream": True,
            "max_tokens": 20,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "messages": prefix_a + [followup_user],
        }
    )
    assert unwarmed["status"] == 200, f"unwarmed chat failed: {unwarmed}"
    unwarmed_ttft = float(unwarmed["ttft_ms"])
    unwarmed_cached = int(
        ((unwarmed.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    print(
        f"  Unwarmed Pair A: client_ttft={unwarmed_ttft:.1f}ms "
        f"server_ttft={(unwarmed.get('mira_telemetry') or {}).get('ttft_ms')}ms "
        f"cached_tokens={unwarmed_cached}"
    )

    # 2. Warm Pair B via POST /v1/chat/prefill, then immediately send streaming chat
    pf_status, _, pf_json, _ = client.request_json(
        "POST",
        "/v1/chat/prefill",
        {
            "model": model,
            "reasoning_effort": "none",
            "messages": prefix_b,
        },
        extra_headers={"X-Mira-Session-Id": f"m2-warm-{nonce_b[:8]}"},
    )
    assert pf_status == 200, f"prefill failed ({pf_status}): {pf_json}"
    assert pf_json.get("ok") is True, f"prefill ok!=true: {pf_json}"
    assert (pf_json.get("prompt_tokens") or 0) > 0, f"prefill prompt_tokens missing: {pf_json}"
    assert pf_json.get("vision_cache_hits") == 2, f"prefill vision_cache_hits != 2: {pf_json}"
    print(
        f"  Prefill Pair B OK: prefill_ms={pf_json.get('prefill_ms')}ms "
        f"prompt_tokens={pf_json.get('prompt_tokens')} vision_cache_hits={pf_json.get('vision_cache_hits')}"
    )

    warmed = client.stream_chat(
        {
            "model": model,
            "stream": True,
            "max_tokens": 20,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "messages": prefix_b + [followup_user],
        }
    )
    assert warmed["status"] == 200, f"warmed chat failed: {warmed}"
    warmed_ttft = float(warmed["ttft_ms"])
    warmed_cached = int(
        ((warmed.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    warmed_prompt_tokens = int(
        (warmed.get("usage") or {}).get("prompt_tokens")
        or pf_json.get("prompt_tokens")
        or 0
    )
    kv_hit_rate_pct = round(
        (warmed_cached / max(warmed_prompt_tokens, 1)) * 100.0, 1
    )
    ttft_speedup_ratio = round(unwarmed_ttft / max(warmed_ttft, 0.1), 2)
    ttft_reduction_pct = (1.0 - warmed_ttft / max(unwarmed_ttft, 1.0)) * 100.0
    print(
        f"  Warmed Pair B:   client_ttft={warmed_ttft:.1f}ms (cold={unwarmed_ttft:.1f}ms, "
        f"speedup={ttft_speedup_ratio:.2f}x, reduction={ttft_reduction_pct:.1f}%) "
        f"server_ttft={(warmed.get('mira_telemetry') or {}).get('ttft_ms')}ms "
        f"kv_hit={warmed_cached}/{warmed_prompt_tokens} ({kv_hit_rate_pct:.1f}%)"
    )
    assert warmed_cached > 0, f"expected cached_tokens > 0 after prefill, got {warmed}"
    assert ttft_reduction_pct >= 40.0, (
        f"TTFT reduction {ttft_reduction_pct:.1f}% < 40% "
        f"(unwarmed={unwarmed_ttft:.1f}ms, warmed={warmed_ttft:.1f}ms)"
    )

    # 3. Idle Baseline Foreground TTFT vs Live Foreground Preemption TTFT
    idle_nonce = uuid.uuid4().hex[:6]
    idle_fg = client.stream_chat(
        {
            "model": model,
            "stream": True,
            "max_tokens": 12,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"Nonce {idle_nonce}: reply 'PONG'."}],
        }
    )
    assert idle_fg["status"] == 200, f"idle baseline foreground failed: {idle_fg}"
    idle_fg_ttft_ms = float(idle_fg["ttft_ms"])

    preempt_result: dict[str, Any] = {}
    fg_result: dict[str, Any] = {}
    preempt_passed = False
    for attempt in range(2):
        nonce_c = uuid.uuid4().hex
        img_c1 = make_synthetic_png(384, 384, seed=int(nonce_c[:6], 16), base_rgb=(120, 40, 160))
        img_c2 = make_synthetic_png(384, 384, seed=int(nonce_c[6:12], 16), base_rgb=(40, 160, 140))
        key_c1 = _upload_png(client, img_c1)
        key_c2 = _upload_png(client, img_c2)
        heavy_ctx = make_unique_context(nonce_c, words=1800)

        pf_holder: dict[str, Any] = {}

        def _bg_prefill() -> None:
            t_pf = time.monotonic()
            st, _, js, _ = client.request_json(
                "POST",
                "/v1/chat/prefill",
                {
                    "model": model,
                    "reasoning_effort": "none",
                    "messages": [
                        {"role": "system", "content": heavy_ctx},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Warm these images."},
                                {"type": "image_url", "image_url": {"url": key_c1}},
                                {"type": "image_url", "image_url": {"url": key_c2}},
                            ],
                        },
                    ],
                },
                extra_headers={"X-Mira-Session-Id": f"preempt-{nonce_c[:8]}"},
            )
            pf_holder["status"] = st
            pf_holder["json"] = js
            pf_holder["elapsed_ms"] = round((time.monotonic() - t_pf) * 1000.0, 1)

        th = threading.Thread(target=_bg_prefill, daemon=True)
        th.start()
        time.sleep(0.03 if attempt == 0 else 0.015)

        t_fg = time.monotonic()
        fg = client.stream_chat(
            {
                "model": model,
                "stream": True,
                "max_tokens": 12,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": f"Nonce {nonce_c[:6]}: reply 'PONG'."}],
            }
        )
        fg_elapsed_ms = round((time.monotonic() - t_fg) * 1000.0, 1)
        th.join(timeout=30.0)

        preempt_result = pf_holder
        fg_result = {"status": fg["status"], "ttft_ms": fg.get("ttft_ms"), "elapsed_ms": fg_elapsed_ms}
        assert fg["status"] == 200, f"foreground failed during preemption: {fg}"
        pf_st = pf_holder.get("status")
        pf_js = pf_holder.get("json") or {}
        if pf_st == 202 and (
            (pf_js.get("cancelled") is True and pf_js.get("reason") == "preempted_by_foreground")
            or (pf_js.get("skipped") is True and pf_js.get("reason") == "foreground_busy")
        ):
            preempt_passed = True
            break

    concurrent_fg_ttft_ms = float(fg_result.get("ttft_ms") or 0.0)
    fg_ttft_delta_ms = round(concurrent_fg_ttft_ms - idle_fg_ttft_ms, 1)
    print(
        f"  Live preemption check: prefill_status={preempt_result.get('status')} "
        f"prefill_body={preempt_result.get('json')} ({preempt_result.get('elapsed_ms')}ms) | "
        f"idle_fg_ttft={idle_fg_ttft_ms:.1f}ms vs concurrent_fg_ttft={concurrent_fg_ttft_ms:.1f}ms "
        f"(delta={fg_ttft_delta_ms:+.1f}ms) | fg={fg_result}"
    )
    assert preempt_passed, f"expected prefill preemption/skip (202), got {preempt_result}"

    # 4. Same-session superseding (3 rapid prefills on same X-Mira-Session-Id)
    sess_id = f"supersede-{uuid.uuid4().hex[:8]}"
    sup_results: list[dict[str, Any]] = [{} for _ in range(3)]
    threads: list[threading.Thread] = []
    for idx in range(3):
        nonce_s = uuid.uuid4().hex
        img_s = make_synthetic_png(384, 384, seed=int(nonce_s[:6], 16), base_rgb=(80 + idx * 40, 90, 120))
        key_s = _upload_png(client, img_s)
        ctx_s = make_unique_context(nonce_s, words=1400)

        def _run_sup(i: int, ks: str, cs: str) -> None:
            st, _, js, _ = client.request_json(
                "POST",
                "/v1/chat/prefill",
                {
                    "model": model,
                    "reasoning_effort": "none",
                    "messages": [
                        {"role": "system", "content": cs},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"Frame {i}"},
                                {"type": "image_url", "image_url": {"url": ks}},
                            ],
                        },
                    ],
                },
                extra_headers={"X-Mira-Session-Id": sess_id},
            )
            sup_results[i] = {"idx": i, "status": st, "json": js}

        t = threading.Thread(target=_run_sup, args=(idx, key_s, ctx_s), daemon=True)
        threads.append(t)
        t.start()
        if idx < 2:
            time.sleep(0.035)

    for t in threads:
        t.join(timeout=60.0)

    superseded_count = sum(
        1
        for r in sup_results
        if r.get("status") == 202
        and (r.get("json") or {}).get("cancelled") is True
        and (r.get("json") or {}).get("reason") == "superseded"
    )
    ok_count = sum(1 for r in sup_results if r.get("status") == 200 and (r.get("json") or {}).get("ok") is True)
    print(f"  Same-session superseding: ok={ok_count}, superseded={superseded_count}, details={sup_results}")
    assert ok_count >= 1, f"expected latest prefill to succeed: {sup_results}"
    assert sup_results[-1].get("status") == 200, f"expected last prefill (#2) to succeed: {sup_results}"
    assert superseded_count >= 1, f"expected >=1 earlier prefill superseded: {sup_results}"

    return {
        "unwarmed_ttft_ms": unwarmed_ttft,
        "warmed_ttft_ms": warmed_ttft,
        "ttft_reduction_pct": round(ttft_reduction_pct, 1),
        "ttft_speedup_ratio": ttft_speedup_ratio,
        "prefill_ms": pf_json.get("prefill_ms"),
        "prefill_prompt_tokens": pf_json.get("prompt_tokens"),
        "warmed_prompt_tokens": warmed_prompt_tokens,
        "warmed_cached_tokens": warmed_cached,
        "kv_hit_rate_pct": kv_hit_rate_pct,
        "preemption_status": preempt_result.get("status"),
        "preemption_reason": (preempt_result.get("json") or {}).get("reason"),
        "idle_fg_ttft_ms": idle_fg_ttft_ms,
        "concurrent_fg_ttft_ms": concurrent_fg_ttft_ms,
        "fg_ttft_delta_ms": fg_ttft_delta_ms,
        "fg_ttft_ms": fg_result.get("ttft_ms"),
        "supersede_ok": ok_count,
        "supersede_cancelled": superseded_count,
    }


def run_track_m3(client: HttpClient, base_url: str, api_key: str) -> dict[str, Any]:
    print("\n=== Track M3: Live Streaming Local ASR (WS /v1/audio/transcriptions/stream) ===")
    pcm = synthesize_bilingual_pcm16(16000)
    duration_s = len(pcm) / (16000 * 2)
    print(f"  Synthesized bilingual 16kHz PCM16 clip: {len(pcm):,} bytes ({duration_s:.2f}s)")
    wav_bytes = make_wav_from_pcm16(pcm, 16000)

    # 1. Batch POST /v1/audio/transcriptions (also warms Qwen3-ASR model!)
    mp_body, mp_ct = build_multipart_audio("smoke_bilingual.wav", wav_bytes, language="zh")
    t_batch = time.monotonic()
    st_batch, _, raw_batch = client.request_raw(
        "POST",
        "/v1/audio/transcriptions",
        body=mp_body,
        headers={"Content-Type": mp_ct},
        timeout=180.0,
    )
    batch_ms = round((time.monotonic() - t_batch) * 1000.0, 1)
    assert st_batch == 200, f"batch /v1/audio/transcriptions failed ({st_batch}): {raw_batch!r}"
    batch_json = json.loads(raw_batch.decode("utf-8"))
    batch_text = (batch_json.get("text") or "").strip()
    print(f"  Batch POST /v1/audio/transcriptions OK ({batch_ms}ms): {batch_text!r}")
    assert len(batch_text) >= 10, f"unexpectedly short batch transcript: {batch_json}"

    # 2. Live real-time 100ms-paced WS streaming
    ws = StdlibWebSocket(
        base_url,
        "/v1/audio/transcriptions/stream?language=zh&sample_rate=16000&auto_eos=true&partial_interval_ms=250&silence_end_ms=650",
        api_key,
        timeout=30.0,
    )

    events: list[tuple[float, dict[str, Any]]] = []
    recv_done = threading.Event()
    finals: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    def _receiver() -> None:
        while True:
            item = ws.recv(timeout=20.0)
            if item is None:
                break
            kind, payload = item
            if kind != "text":
                continue
            now = time.monotonic()
            msg = json.loads(payload)
            events.append((now, msg))
            mtype = msg.get("type")
            if mtype == "final":
                finals.append(msg)
            elif mtype == "error":
                errors.append(msg)
        recv_done.set()

    recv_thread = threading.Thread(target=_receiver, daemon=True)
    recv_thread.start()

    frame_bytes = 3200  # 100ms at 16kHz mono PCM16
    t_stream_start = time.monotonic()
    for idx, off in enumerate(range(0, len(pcm), frame_bytes)):
        chunk = pcm[off : off + frame_bytes]
        ws.send_binary(chunk)
        next_due = t_stream_start + (idx + 1) * 0.100
        sleep_s = next_due - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)

    t_send_finished = time.monotonic()
    t_eos_sent: float | None = None

    # Wait briefly for auto_eos final; if silence_end didn't trigger yet, send explicit eos
    deadline = time.monotonic() + 3.0
    while not finals and time.monotonic() < deadline:
        time.sleep(0.05)
    if not finals:
        t_eos_sent = time.monotonic()
        ws.send_text(json.dumps({"type": "eos"}))
        deadline = time.monotonic() + 10.0
        while not finals and time.monotonic() < deadline:
            time.sleep(0.05)

    ws.close()
    recv_thread.join(timeout=5.0)

    assert not errors, f"WS ASR emitted errors: {errors}"

    vad_starts = [(ts, m) for ts, m in events if m.get("type") == "vad" and m.get("state") == "speech_start"]
    vad_ends = [(ts, m) for ts, m in events if m.get("type") == "vad" and m.get("state") == "speech_end"]
    partials = [(ts, m) for ts, m in events if m.get("type") == "partial"]
    final_events = [(ts, m) for ts, m in events if m.get("type") == "final"]
    assert vad_starts, f"expected vad speech_start event; got {[m for _, m in events]}"
    assert partials, f"expected >=1 partial event; got {[m for _, m in events]}"
    assert finals and final_events, f"expected >=1 final event; got {[m for _, m in events]}"

    first_speech_ts = vad_starts[0][0]
    first_partial_ts = partials[0][0]
    first_partial_latency_ms = round((first_partial_ts - first_speech_ts) * 1000.0, 1)

    non_empty_partials = [(ts, m) for ts, m in partials if (m.get("text") or "").strip()]
    assert non_empty_partials, (
        f"expected >=1 non-empty partial transcript; got partials={[m for _, m in partials]}"
    )
    first_non_empty_partial_ms = round(
        (non_empty_partials[0][0] - first_speech_ts) * 1000.0, 1
    )

    partial_asr_samples = sorted(
        int(m["asr_ms"]) for _, m in partials if m.get("asr_ms") is not None
    )
    if partial_asr_samples:
        mid = len(partial_asr_samples) // 2
        median_partial_asr_ms = (
            float(partial_asr_samples[mid])
            if len(partial_asr_samples) % 2 == 1
            else round((partial_asr_samples[mid - 1] + partial_asr_samples[mid]) / 2.0, 1)
        )
        partial_asr_ms_stats: dict[str, Any] = {
            "median": median_partial_asr_ms,
            "min": partial_asr_samples[0],
            "max": partial_asr_samples[-1],
        }
    else:
        partial_asr_ms_stats = {"median": None, "min": None, "max": None}

    last_final_ts, last_final_msg = final_events[-1]
    prior_vad_ends = [ts for ts, _ in vad_ends if ts <= last_final_ts]
    if prior_vad_ends:
        final_trigger_ts = prior_vad_ends[-1]
    elif t_eos_sent is not None and t_eos_sent <= last_final_ts:
        final_trigger_ts = t_eos_sent
    else:
        final_trigger_ts = t_send_finished
    final_wall_ms = round(max(0.0, (last_final_ts - final_trigger_ts) * 1000.0), 1)
    final_asr_ms = int(last_final_msg.get("asr_ms") or 0)
    stream_backend = str(
        last_final_msg.get("backend")
        or (partials[-1][1].get("backend") if partials else "")
        or "unknown"
    )

    # Verify strict monotonicity of stable_prefix within each utterance (between finals/resets)
    prev_prefix = ""
    monotonic_pairs = 0
    for _, m in events:
        if m.get("type") == "final":
            prev_prefix = ""
        elif m.get("type") == "partial":
            sp = str(m.get("stable_prefix") or "")
            assert sp.startswith(prev_prefix), (
                f"stable_prefix non-monotonic: {prev_prefix!r} -> {sp!r}"
            )
            prev_prefix = sp
            monotonic_pairs += 1

    final_text = " ".join((f.get("text") or "").strip() for f in finals if (f.get("text") or "").strip())
    print(
        f"  WS stream OK [{stream_backend}]: vad_starts={len(vad_starts)}, partials={len(partials)} "
        f"(non_empty={len(non_empty_partials)}), finals={len(finals)}, "
        f"first_non_empty_partial={first_non_empty_partial_ms}ms (first_any={first_partial_latency_ms}ms), "
        f"partial_asr_ms={partial_asr_ms_stats}, final_asr_ms={final_asr_ms}ms, final_wall_ms={final_wall_ms}ms"
    )
    print(f"  Stream final text: {final_text!r}")

    assert first_partial_latency_ms < 500.0, (
        f"first partial latency {first_partial_latency_ms}ms >= 500ms"
    )
    assert first_non_empty_partial_ms < 500.0, (
        f"first non-empty partial latency {first_non_empty_partial_ms}ms >= 500ms"
    )
    assert len(final_text) >= 10, f"unexpectedly short streaming final text: {finals}"
    # Verify both Chinese and English content were recognized in live speech
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in final_text)
    has_latin = any(ch.isascii() and ch.isalpha() for ch in final_text)
    assert has_cjk, f"expected Chinese characters in final transcript: {final_text!r}"
    assert has_latin, f"expected English characters in bilingual transcript: {final_text!r}"

    # 3. Abrupt mid-stream WS disconnect + clean recovery on next connection
    short_pcm = synthesize_short_pcm16(16000)
    ws_abrupt = StdlibWebSocket(
        base_url,
        "/v1/audio/transcriptions/stream?language=zh&sample_rate=16000&auto_eos=true",
        api_key,
        timeout=15.0,
    )
    for off in range(0, min(len(pcm), 16000 * 2 * 1), frame_bytes):  # 1s of speech
        ws_abrupt.send_binary(pcm[off : off + frame_bytes])
        time.sleep(0.05)
    ws_abrupt.close(abrupt=True)
    time.sleep(0.2)

    ws_rec = StdlibWebSocket(
        base_url,
        "/v1/audio/transcriptions/stream?language=zh&sample_rate=16000&auto_eos=false",
        api_key,
        timeout=20.0,
    )
    for off in range(0, len(short_pcm), frame_bytes):
        ws_rec.send_binary(short_pcm[off : off + frame_bytes])
    ws_rec.send_text(json.dumps({"type": "eos"}))
    rec_final: dict[str, Any] | None = None
    for _ in range(50):
        item = ws_rec.recv(timeout=15.0)
        if item is None:
            break
        if item[0] == "text":
            msg = json.loads(item[1])
            if msg.get("type") == "final":
                rec_final = msg
                break
    ws_rec.close()
    assert rec_final is not None and (rec_final.get("text") or "").strip(), (
        f"post-disconnect recovery failed: {rec_final}"
    )
    print(f"  Abrupt disconnect recovery OK: final={rec_final.get('text')!r}")

    return {
        "backend": stream_backend,
        "clip_duration_s": round(duration_s, 2),
        "batch_ms": batch_ms,
        "batch_text": batch_text,
        "vad_starts": len(vad_starts),
        "partials_count": len(partials),
        "non_empty_partials_count": len(non_empty_partials),
        "finals_count": len(finals),
        "first_partial_latency_ms": first_partial_latency_ms,
        "first_non_empty_partial_ms": first_non_empty_partial_ms,
        "partial_asr_ms": partial_asr_ms_stats,
        "final_asr_ms": final_asr_ms,
        "final_wall_ms": final_wall_ms,
        "monotonic_partials_checked": monotonic_pairs,
        "final_text": final_text,
        "recovery_text": rec_final.get("text"),
    }


def run_track_m4(client: HttpClient, model: str) -> dict[str, Any]:
    print("\n=== Track M4: reasoning_effort Pass-Through + KV/TTFT Telemetry ===")
    nonce = uuid.uuid4().hex[:10]

    # 1. Stream reasoning_effort="none" vs "low"
    s_none = client.stream_chat(
        {
            "model": model,
            "stream": True,
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"Nonce {nonce}: What is 23 * 17? Reply with number only."}],
        }
    )
    assert s_none["status"] == 200, f"M4 stream none failed: {s_none}"
    assert not s_none["reasoning"], f"expected empty reasoning for effort=none, got {s_none['reasoning']!r}"

    s_low = client.stream_chat(
        {
            "model": model,
            "stream": True,
            "max_tokens": 96,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": f"Nonce {nonce}: What is 23 * 17? Think briefly then answer."}],
        }
    )
    assert s_low["status"] == 200, f"M4 stream low failed: {s_low}"
    assert len(s_low["reasoning"].strip()) > 0, (
        f"expected non-empty delta.reasoning_content for reasoning_effort='low', got {s_low}"
    )

    # Check stream HTTP headers + usage.prompt_tokens_details.cached_tokens + mira_telemetry right before [DONE]
    for label, res in [("stream_none", s_none), ("stream_low", s_low)]:
        hdrs = res["headers"]
        for req_hdr in ("x-mira-vision-cache-hits", "x-mira-queue-load-ms", "x-mira-upstream-ms"):
            assert req_hdr in hdrs, f"{label}: missing header {req_hdr} in {hdrs}"
            int(hdrs[req_hdr])
        ptd = (res.get("usage") or {}).get("prompt_tokens_details") or {}
        assert "cached_tokens" in ptd, f"{label}: missing usage.prompt_tokens_details.cached_tokens in {res}"
        telem = res.get("mira_telemetry")
        assert isinstance(telem, dict), f"{label}: missing mira_telemetry event: {res}"
        assert res["done_index"] is not None and res["mira_telemetry_index"] == res["done_index"] - 1, (
            f"{label}: expected mira_telemetry immediately before [DONE] "
            f"(telem_idx={res['mira_telemetry_index']}, done_idx={res['done_index']})"
        )
        for k in ("upstream_ms", "ttft_ms", "first_visible_ms", "queue_load_ms", "vision_cache_hits", "cached_tokens"):
            assert k in telem, f"{label}: missing key {k} in mira_telemetry={telem}"

    print(
        f"  Stream reasoning_effort='none': reasoning_len=0, content={s_none['content'].strip()!r}, "
        f"telemetry={s_none['mira_telemetry']}"
    )
    print(
        f"  Stream reasoning_effort='low':  reasoning_len={len(s_low['reasoning'])}, "
        f"content={s_low['content'].strip()!r}, telemetry={s_low['mira_telemetry']}"
    )

    # 2. Non-stream HTTP headers (including cached_tokens on repeated prompt)
    ns_payload = {
        "model": model,
        "stream": False,
        "max_tokens": 16,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": f"Telemetry check {nonce}."},
            {"role": "user", "content": "Say OK."},
        ],
    }
    st1, hdrs1, _, _ = client.request_json("POST", "/v1/chat/completions", ns_payload)
    assert st1 == 200
    st2, hdrs2, _, _ = client.request_json("POST", "/v1/chat/completions", ns_payload)
    assert st2 == 200
    for req_hdr in (
        "x-mira-upstream-ms",
        "x-mira-ttft-ms",
        "x-mira-vision-cache-hits",
        "x-mira-cached-tokens",
        "x-mira-queue-load-ms",
    ):
        assert req_hdr in hdrs2, f"non-stream missing header {req_hdr} in {hdrs2}"
        int(hdrs2[req_hdr])
    print(
        f"  Non-stream headers OK: upstream={hdrs2['x-mira-upstream-ms']}ms "
        f"ttft={hdrs2['x-mira-ttft-ms']}ms vision_hits={hdrs2['x-mira-vision-cache-hits']} "
        f"cached_tokens={hdrs2['x-mira-cached-tokens']}"
    )

    return {
        "stream_none_reasoning_chars": len(s_none["reasoning"]),
        "stream_low_reasoning_chars": len(s_low["reasoning"]),
        "stream_low_telemetry": s_low["mira_telemetry"],
        "stream_headers": {
            "x-mira-upstream-ms": s_low["headers"]["x-mira-upstream-ms"],
            "x-mira-queue-load-ms": s_low["headers"]["x-mira-queue-load-ms"],
            "x-mira-vision-cache-hits": s_low["headers"]["x-mira-vision-cache-hits"],
        },
        "non_stream_headers": {
            "x-mira-upstream-ms": hdrs2["x-mira-upstream-ms"],
            "x-mira-ttft-ms": hdrs2["x-mira-ttft-ms"],
            "x-mira-vision-cache-hits": hdrs2["x-mira-vision-cache-hits"],
            "x-mira-cached-tokens": hdrs2["x-mira-cached-tokens"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mira Low-Latency Live Smoke Test (Tracks M1-M4)")
    parser.add_argument(
        "--url",
        default=os.environ.get("MIRA_BASE_URL", "http://127.0.0.1:8003"),
        help="Mira daemon base URL (default: $MIRA_BASE_URL or http://127.0.0.1:8003)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Mira Bearer API key (default: $MIRA_API_KEY or ~/.config/mira/mira.toml)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit Splash model ID (default: incoai/Qwen4-35B-A3B-Splash or first available)",
    )
    parser.add_argument(
        "--skip-asr",
        action="store_true",
        help="Skip Track M3 streaming ASR checks",
    )
    args = parser.parse_args()

    api_key = _resolve_api_key(args.api_key)
    client = HttpClient(args.url, api_key)

    st, _, health, _ = client.request_json("GET", "/health", auth=False)
    assert st == 200 and health.get("status") == "ok", f"unhealthy daemon: {st} {health}"

    st, _, models_resp, _ = client.request_json("GET", "/v1/models")
    assert st == 200, f"/v1/models failed: {st} {models_resp}"
    model_ids = [m["id"] for m in (models_resp.get("data") or [])]
    assert model_ids, f"no models available: {models_resp}"
    if args.model:
        model = args.model
    elif "incoai/Qwen4-35B-A3B-Splash" in model_ids:
        model = "incoai/Qwen4-35B-A3B-Splash"
    else:
        model = model_ids[0]
    print(f"Connected to {args.url} | model={model}")

    summary: dict[str, Any] = {"url": args.url, "model": model}
    summary["m1"] = run_track_m1(client, model)
    summary["m2"] = run_track_m2(client, model)
    if not args.skip_asr:
        summary["m3"] = run_track_m3(client, args.url, api_key)
    summary["m4"] = run_track_m4(client, model)

    print("\n=== ALL LOW-LATENCY LIVE SMOKE CHECKS PASSED ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
