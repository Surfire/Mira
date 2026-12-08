#!/usr/bin/env python3
"""Real end-to-end Phase 1 smoke test against a live Mira daemon on 127.0.0.1:8003."""

from __future__ import annotations

import base64
import json
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

def _resolve_api_key() -> str:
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


BASE = os.environ.get("MIRA_BASE_URL", "http://127.0.0.1:8003")
API_KEY = _resolve_api_key()


def req_json(method: str, path: str, body: dict | None = None, auth: bool = True, timeout: float = 120.0) -> tuple[int, dict]:
    headers = {}
    if auth:
        headers["Authorization"] = f"Bearer {API_KEY}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, json.loads(raw) if raw.startswith("{") else {"raw": raw}


def make_solid_png(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (220, 60, 40)) -> bytes:
    """Create a valid minimal RGB PNG using stdlib zlib (zero external deps)."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def stream_chat(model: str, messages: list[dict], max_tokens: int = 128) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    text = []
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        assert resp.status == 200, f"expected 200, got {resp.status}"
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            item = line[5:].strip()
            if not item or item == "[DONE]":
                continue
            chunk = json.loads(item)
            if chunk.get("usage", {}).get("completion_tokens"):
                completion_tokens = int(chunk["usage"]["completion_tokens"])
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = (time.monotonic() - t0) * 1000.0
                    text.append(piece)
    elapsed = time.monotonic() - t0
    decode_sec = max(0.01, elapsed - (ttft or 0.0) / 1000.0)
    tps = completion_tokens / decode_sec if completion_tokens else 0.0
    return {
        "text": "".join(text),
        "ttft_ms": round(ttft or 0.0, 1),
        "elapsed_s": round(elapsed, 2),
        "tokens": completion_tokens,
        "tok_s": round(tps, 1),
    }


def main() -> None:
    print("1. Auth boundary & /health + /v1/models check...")
    code, _ = req_json("GET", "/v1/models", auth=False)
    assert code == 401, f"expected 401 without bearer token, got {code}"

    code, health = req_json("GET", "/health", auth=False)
    assert code == 200 and health.get("status") == "ok", f"bad health: {health}"

    code, models_resp = req_json("GET", "/v1/models")
    assert code == 200
    model_ids = [m["id"] for m in models_resp["data"]]
    print("   Discovered models:", model_ids)
    assert len(model_ids) >= 1, "no local models discovered"

    primary = "incoai/Qwen4-35B-A3B-Splash" if "incoai/Qwen4-35B-A3B-Splash" in model_ids else model_ids[0]

    print(f"2. Streaming LLM speed check on {primary}...")
    # Warm call first if model was idle-released
    _ = stream_chat(primary, [{"role": "user", "content": "Say OK."}], max_tokens=16)
    res = stream_chat(
        primary,
        [{"role": "user", "content": "Count from 1 to 60 separated by spaces, nothing else."}],
        max_tokens=180,
    )
    print(f"   LLM warm result: ttft={res['ttft_ms']}ms tokens={res['tokens']} speed={res['tok_s']} tok/s")
    assert res["tokens"] >= 30 and res["tok_s"] > 50, f"unexpected LLM speed: {res}"

    print(f"3. VLM vision check on {primary}...")
    b64 = base64.b64encode(make_solid_png(64, 64, (230, 30, 30))).decode("ascii")
    vres = stream_chat(
        primary,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single dominant color is this solid square? Reply with one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        max_tokens=32,
    )
    print(f"   VLM answer: {vres['text'].strip()!r} (ttft={vres['ttft_ms']}ms)")
    assert "red" in vres["text"].lower() or "红" in vres["text"], f"unexpected VLM output: {vres}"

    if len(model_ids) >= 3:
        print("4. 3-model switching & max_hot=2 LRU eviction check...")
        for mid in model_ids[:3]:
            r = stream_chat(mid, [{"role": "user", "content": "Reply with 'pong' only."}], max_tokens=16)
            print(f"   {mid} -> {r['text'].strip()!r} ({r['elapsed_s']}s)")
        _, h2 = req_json("GET", "/health", auth=False)
        loaded = [m for m, info in h2["model_states"].items() if info["state"] == "loaded"]
        print(f"   Loaded after 3-model rotation (max_hot={h2['max_hot']}): {loaded}")
        assert len(loaded) <= h2["max_hot"], f"max_hot violated: {loaded}"

    print("5. Voice TTS cloning + ASR auto-verification check...")
    code, vlist = req_json("GET", "/api/voices")
    assert code == 200
    voices = vlist.get("voices") or []
    clone_voices = [v["id"] for v in voices if v["mode"] == "clone"]
    chosen_voice = clone_voices[0] if clone_voices else "Vivian"
    print(f"   Using voice={chosen_voice} (cloned_available={len(clone_voices)})")
    code, tts_res = req_json(
        "POST",
        "/api/voice/synthesize",
        {
            "input": "欢迎来到米拉本地多模态算力中枢，今天天气真不错。",
            "voice": chosen_voice,
            "language": "chinese",
            "verify_asr": True,
            "loudnorm": True,
            "max_retries": 1,
        },
        timeout=240.0,
    )
    assert code == 200, f"TTS failed ({code}): {tts_res}"
    print(
        f"   TTS OK: dur={tts_res['duration_sec']}s rtf={tts_res['rtf']} "
        f"asr_sim={tts_res.get('verification', {}).get('similarity')} "
        f"recognized={tts_res.get('verification', {}).get('recognized_text')!r}"
    )
    assert Path(tts_res["artifact_path"]).is_file()
    assert tts_res.get("verification", {}).get("similarity", 0.0) >= 0.75

    print("6. Overview & SQLite ledger check...")
    code, ov = req_json("GET", "/api/overview")
    assert code == 200
    assert ov["summary"]["total_jobs"] >= 3, f"expected >=3 recorded jobs, got {ov['summary']}"
    print(
        f"   Ledger OK: total_jobs={ov['summary']['total_jobs']} "
        f"mac_mem={ov['telemetry']['mac']['used_gb']}/{ov['telemetry']['mac']['total_gb']}GB"
    )
    print("PHASE 1 SMOKE PASSED!")


if __name__ == "__main__":
    main()
