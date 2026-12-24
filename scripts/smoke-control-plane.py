#!/usr/bin/env python3
"""Zero-GPU control-plane smoke harness for Mira (live or isolated ephemeral daemon).

Verifies control-plane endpoints without requiring GPUs, real user assets, or touching port 8003:
  - /health
  - /api/version (Bearer auth + git_commit + git_dirty + web_hash + build_time)
  - /api/overview (windows, telemetry, voice-token separation)
  - /api/overview/charts
  - /api/nodes (media_capabilities)
  - /api/jobs (strict active filtering + history)
  - /api/jobs/{id} (SQLite ledger fallback)
  - /api/jobs/{id}/events (late-SSE immediate close < 2s)
  - /api/jobs/{id}/fetch (auth 401, invalid id 400, missing id 404)
  - /api/telemetry/stream (first live SSE frame, graceful SIGTERM with subscribers in isolated mode)
  - /api/gallery + ?thumb=1 (HTTP 200 JPEG) + Range 206 on original
  - /api/eval/{run,compare} (request compatibility and validation without inference)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from contextlib import contextmanager
from http.client import HTTPResponse
from pathlib import Path
from typing import Any, Iterator

ACTIVE_STATUSES = {"running", "queued", "cancelling"}
REQUIRED_ACTIVE_JOB_FIELDS = ("id", "modality", "node", "model", "status", "created_at")


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


OPENER = _no_proxy_opener()


def make_solid_png(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (196, 123, 41)) -> bytes:
    """Create a valid minimal RGB PNG using stdlib zlib (zero external deps)."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def req_raw(
    base_url: str,
    method: str,
    path: str,
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    data: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(f"{base_url}{path}", headers=headers, method=method, data=data)
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as e:
        hdrs = {k.lower(): v for k, v in e.headers.items()}
        return e.code, hdrs, e.read()


def req_json(
    base_url: str,
    method: str,
    path: str,
    token: str | None = None,
    timeout: float = 10.0,
    payload: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    code, _, body = req_raw(
        base_url,
        method,
        path,
        token=token,
        timeout=timeout,
        extra_headers={"Content-Type": "application/json"} if payload is not None else None,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
    )
    text = body.decode("utf-8", errors="replace")
    try:
        return code, json.loads(text)
    except json.JSONDecodeError:
        return code, {"raw": text}


def seed_isolated_env(root: Path, port: int, token: str) -> tuple[Path, dict[str, str], dict[str, str]]:
    """Create isolated temp HOME, config, seeded SQLite ledger, and PNG artifact."""
    home_dir = root / "home"
    data_dir = root / "data"
    outputs_dir = root / "outputs"
    voices_dir = root / "voices"
    models_dir = root / "empty-models"
    hf_dir = root / "empty-hf"
    for d in (home_dir, data_dir, outputs_dir, voices_dir, models_dir, hf_dir):
        d.mkdir(parents=True, exist_ok=True)

    db_path = data_dir / "mira.db"
    cfg_path = root / "mira.toml"
    cfg_text = (
        f"[server]\n"
        f'host = "127.0.0.1"\n'
        f"port = {port}\n"
        f'api_key = "{token}"\n'
        f'default_locale = "en-US"\n\n'
        f"[storage]\n"
        f'data_dir = "{data_dir}"\n'
        f'outputs_dir = "{outputs_dir}"\n'
        f'voices_dir = "{voices_dir}"\n'
        f'ledger_db = "{db_path}"\n\n'
        f"[llm]\n"
        f'models_root = "{models_dir}"\n'
        f'hf_cache = "{hf_dir}"\n'
        f"max_hot = 1\n"
    )
    cfg_path.write_text(cfg_text, encoding="utf-8")

    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    img_job_id = "img-smoke-01"
    chat_job_id = "llm-smoke-02"
    tts_job_id = "tts-smoke-03"

    img_dir = outputs_dir / img_job_id
    img_dir.mkdir(parents=True, exist_ok=True)
    (img_dir / "output.png").write_bytes(make_solid_png(64, 64))
    (img_dir / "metadata.json").write_text(
        json.dumps({"prompt": "editorial warm studio lamp", "width": 64, "height": 64}),
        encoding="utf-8",
    )

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                modality TEXT NOT NULL,
                node TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                duration_ms INTEGER,
                ttft_ms INTEGER,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                tok_per_sec REAL,
                rtf REAL,
                peak_vram_mb REAL,
                avg_power_w REAL,
                gpu_seconds REAL,
                estimated_cu REAL,
                artifact_path TEXT,
                summary TEXT,
                error TEXT,
                delivery_state TEXT,
                remote_handle TEXT,
                request_mode TEXT,
                queue_load_ms INTEGER,
                first_visible_ms INTEGER,
                output_chars INTEGER
            );
            """
        )
        conn.execute(
            """
            INSERT INTO jobs (
                id, modality, node, model, status, created_at, finished_at, duration_ms,
                artifact_path, summary, delivery_state, request_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                img_job_id,
                "image",
                "wsl_cuda",
                "wsl/minimax-h3-image",
                "succeeded",
                now_iso,
                now_iso,
                3200,
                f"/api/artifacts/{img_job_id}/output.png",
                "seeded smoke image",
                "local",
                "async",
            ),
        )
        conn.execute(
            """
            INSERT INTO jobs (
                id, modality, node, model, status, created_at, finished_at, duration_ms,
                ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, summary, request_mode, output_chars
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_job_id,
                "chat",
                "mac_local",
                "incoai/Qwen4-35B-A3B-Splash",
                "succeeded",
                now_iso,
                now_iso,
                840,
                110,
                40,
                150,
                96.5,
                "seeded smoke chat",
                "stream",
                600,
            ),
        )
        conn.execute(
            """
            INSERT INTO jobs (
                id, modality, node, model, status, created_at, finished_at, duration_ms,
                completion_tokens, rtf, summary, output_chars
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tts_job_id,
                "tts",
                "mac_local",
                "Qwen3-TTS-1.7B",
                "succeeded",
                now_iso,
                now_iso,
                1100,
                500,
                0.32,
                "seeded smoke tts",
                120,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    env = os.environ.copy()
    env["HOME"] = str(home_dir)
    env["XDG_CONFIG_HOME"] = str(home_dir / ".config")
    env["XDG_DATA_HOME"] = str(home_dir / ".local" / "share")
    env.pop("MIRA_API_KEY", None)
    env.pop("MIRA_BASE_URL", None)

    seeded = {
        "image_job_id": img_job_id,
        "chat_job_id": chat_job_id,
        "tts_job_id": tts_job_id,
    }
    return cfg_path, env, seeded


def wait_for_health(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"mira daemon exited early (code={proc.returncode}): {stderr_out}")
        try:
            code, data = req_json(base_url, "GET", "/health", token=None, timeout=1.5)
            if code == 200 and isinstance(data, dict) and data.get("status") == "ok":
                return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.15)
    raise RuntimeError(f"timed out waiting for {base_url}/health ({last_err})")


@contextmanager
def telemetry_subscription(base_url: str, token: str, timeout_s: float = 6.0) -> Iterator[HTTPResponse]:
    req = urllib.request.Request(
        f"{base_url}/api/telemetry/stream",
        headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream"},
        method="GET",
    )
    t0 = time.monotonic()
    with OPENER.open(req, timeout=timeout_s) as resp:
        assert resp.status == 200, f"/api/telemetry/stream expected 200, got {resp.status}"
        for raw_line in resp:
            if time.monotonic() - t0 > timeout_s:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                payload = json.loads(line[5:].strip())
                for k in ("ts", "mac", "wsl", "colab", "models"):
                    assert k in payload, f"telemetry SSE frame missing '{k}'"
                yield resp
                return
    raise AssertionError("did not receive initial SSE frame from /api/telemetry/stream")


def check_late_job_sse(base_url: str, token: str, job_id: str) -> tuple[float, str, dict[str, Any]]:
    req = urllib.request.Request(
        f"{base_url}/api/jobs/{job_id}/events",
        headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream"},
        method="GET",
    )
    t0 = time.monotonic()
    event_name = ""
    data_payload: dict[str, Any] | None = None
    with OPENER.open(req, timeout=5.0) as resp:
        assert resp.status == 200, f"/api/jobs/{job_id}/events expected 200, got {resp.status}"
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_payload = json.loads(line[5:].strip())
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"late-SSE for terminal job '{job_id}' took {elapsed:.2f}s (expected <2s)"
    assert event_name in ("done", "error"), f"expected terminal SSE event done/error, got {event_name!r}"
    assert data_payload is not None, f"missing SSE data payload for job '{job_id}'"
    return elapsed, event_name, data_payload


def run_checks(base_url: str, token: str, seeded: dict[str, str] | None) -> list[str]:
    passed: list[str] = []

    # 1. /health (unauthenticated)
    code, health = req_json(base_url, "GET", "/health", token=None)
    assert code == 200 and health.get("status") == "ok", f"/health failed: {code} {health}"
    passed.append("health")

    # 2. /api/version (auth + build fingerprint)
    code, _ = req_json(base_url, "GET", "/api/version", token=None)
    assert code == 401, f"/api/version without token expected 401, got {code}"
    code, ver = req_json(base_url, "GET", "/api/version", token=token)
    assert code == 200, f"/api/version failed: {code} {ver}"
    for key in ("name", "version", "slogan_zh", "slogan_en", "repo", "license", "git_commit", "web_hash", "build_time"):
        assert isinstance(ver.get(key), str) and ver[key], f"/api/version missing/empty '{key}': {ver}"
    assert "git_dirty" in ver and (ver["git_dirty"] is None or isinstance(ver["git_dirty"], bool)), (
        f"/api/version expected a boolean or null git_dirty: {ver}"
    )
    source_state = {True: "dirty", False: "clean", None: "unknown"}[ver["git_dirty"]]
    passed.append(f"version({ver['version']}@{ver['git_commit']},{source_state})")

    # 3. /api/overview (windows & voice-token separation)
    code, ov = req_json(base_url, "GET", "/api/overview", token=token)
    assert code == 200, f"/api/overview failed: {code} {ov}"
    assert isinstance(ov.get("max_hot"), int), f"bad max_hot: {ov.get('max_hot')}"
    telem = ov.get("telemetry") or {}
    for k in ("ts", "mac", "wsl", "colab", "models"):
        assert k in telem, f"/api/overview.telemetry missing '{k}'"
    today = ov.get("today") or {}
    for k in ("jobs", "tokens", "media_counts"):
        assert k in today, f"/api/overview.today missing '{k}'"
    summary = ov.get("summary") or {}
    if seeded is not None:
        assert today["tokens"] == 150, f"voice-token separation failed: expected today.tokens==150, got {today['tokens']}"
        assert (summary.get("today_voice_chars") or 0) >= 120, f"expected today_voice_chars>=120, got {summary}"
    passed.append("overview")

    # 4. /api/overview/charts
    code, charts = req_json(base_url, "GET", "/api/overview/charts", token=token)
    assert code == 200, f"/api/overview/charts failed: {code} {charts}"
    for k in ("memory_series", "llm_series", "modality_counts"):
        assert isinstance(charts.get(k), list), f"/api/overview/charts missing list '{k}'"
    passed.append("overview/charts")

    # 5. /api/nodes (media_capabilities)
    code, nodes_resp = req_json(base_url, "GET", "/api/nodes", token=token)
    assert code == 200, f"/api/nodes failed: {code} {nodes_resp}"
    node_list = nodes_resp.get("nodes")
    assert isinstance(node_list, list) and len(node_list) >= 1, f"empty /api/nodes: {nodes_resp}"
    for node in node_list:
        caps = node.get("media_capabilities")
        assert isinstance(caps, dict) and isinstance(caps.get("image"), dict) and isinstance(caps.get("video"), dict), (
            f"node '{node.get('id')}' missing media_capabilities: {node}"
        )
    passed.append(f"nodes({len(node_list)})")

    # 6. /api/jobs (active filtering)
    code, jobs_resp = req_json(base_url, "GET", "/api/jobs", token=token)
    assert code == 200, f"/api/jobs failed: {code} {jobs_resp}"
    active_jobs = jobs_resp.get("active")
    history_jobs = jobs_resp.get("history")
    assert isinstance(active_jobs, list), f"/api/jobs.active not list: {jobs_resp}"
    assert isinstance(history_jobs, list), f"/api/jobs.history not list: {jobs_resp}"
    for aj in active_jobs:
        assert str(aj.get("status", "")).lower() in ACTIVE_STATUSES, f"non-active job leaked into /api/jobs.active: {aj}"
    passed.append(f"jobs(active={len(active_jobs)},history={len(history_jobs)})")

    # 7. /api/jobs/{id} (ledger fallback) & 8. /api/jobs/{id}/events (late-SSE immediate close <2s)
    target_job_id = seeded["image_job_id"] if seeded else (history_jobs[0]["id"] if history_jobs else None)
    if target_job_id:
        code, detail = req_json(base_url, "GET", f"/api/jobs/{target_job_id}", token=token)
        assert code == 200, f"/api/jobs/{target_job_id} failed: {code} {detail}"
        for field in REQUIRED_ACTIVE_JOB_FIELDS:
            assert isinstance(detail.get(field), str), f"/api/jobs/{target_job_id} missing str '{field}': {detail}"
        passed.append("jobs/{id}")

        elapsed, ev_kind, _ = check_late_job_sse(base_url, token, target_job_id)
        passed.append(f"jobs/{{id}}/events({ev_kind},{elapsed * 1000:.0f}ms)")
    else:
        code, _ = req_json(base_url, "GET", "/api/jobs/nonexistent-smoke-job-999", token=token)
        assert code == 404, f"expected 404 for unknown job, got {code}"
        passed.append("jobs/{id}(404-only)")

    # 9. /api/jobs/{id}/fetch (auth 401 / invalid 400 / missing 404)
    code, _ = req_json(base_url, "POST", "/api/jobs/nonexistent-smoke-job-999/fetch", token=None)
    assert code == 401, f"/api/jobs/{{id}}/fetch without token expected 401, got {code}"
    code, _ = req_json(base_url, "POST", "/api/jobs/bad$id/fetch", token=token)
    assert code == 400, f"/api/jobs/bad$id/fetch expected 400, got {code}"
    code, _ = req_json(base_url, "POST", "/api/jobs/nonexistent-smoke-job-999/fetch", token=token)
    assert code == 404, f"/api/jobs/nonexistent/fetch expected 404, got {code}"
    passed.append("jobs/{id}/fetch(401/400/404)")

    # 10. /api/telemetry/stream (first live SSE frame)
    with telemetry_subscription(base_url, token):
        passed.append("telemetry/stream")

    # 11. /api/gallery + ?thumb=1 (HTTP 200 JPEG) + Range 206 on original
    code, gal = req_json(base_url, "GET", "/api/gallery", token=token)
    assert code == 200, f"/api/gallery failed: {code} {gal}"
    items = gal.get("items")
    assert isinstance(items, list), f"/api/gallery.items not list: {gal}"
    thumb_item = next((i for i in items if isinstance(i.get("thumb_url"), str) and i["thumb_url"]), None)
    if seeded is not None:
        assert thumb_item is not None, f"expected seeded image item with thumb_url in /api/gallery: {items}"
    if thumb_item is not None:
        thumb_url = thumb_item["thumb_url"]
        media_url = thumb_item["media_url"]
        assert thumb_url.endswith("?thumb=1"), f"unexpected thumb_url: {thumb_url}"

        code, hdrs, body = req_raw(base_url, "GET", thumb_url, token=token)
        assert code == 200, f"{thumb_url} expected 200, got {code}"
        ctype = hdrs.get("content-type", "")
        assert "image/jpeg" in ctype, f"{thumb_url} expected image/jpeg Content-Type, got {ctype!r}"
        assert body.startswith(b"\xff\xd8\xff"), f"{thumb_url} body does not start with JPEG SOI magic"

        code, hdrs, part = req_raw(
            base_url,
            "GET",
            media_url,
            token=token,
            extra_headers={"Range": "bytes=0-15"},
        )
        assert code == 206, f"Range request on {media_url} expected 206, got {code}"
        assert "content-range" in hdrs, f"Range 206 missing Content-Range header: {hdrs}"
        assert len(part) == 16, f"Range bytes=0-15 expected 16 bytes, got {len(part)}"
        passed.append("gallery(thumb=200-jpeg,range=206)")
    else:
        passed.append("gallery(empty)")

    # 12. Eval requests reach model resolution without starting inference or waking cloud nodes.
    missing_model = "mira-smoke-missing-llm"
    eval_checks = (
        ("run", {"model_id": missing_model, "suite": "quick"}, 404, "model_not_found"),
        ("run", {"model_id": missing_model, "suite": "standard", "scenarios": None}, 404, "model_not_found"),
        ("run", {"model_id": missing_model, "suite": "quick", "scenarios": []}, 404, "model_not_found"),
        ("run", {"model_id": missing_model, "suite": "scenario", "scenarios": ["reading", "arithmetic", "logic"]}, 404, "model_not_found"),
        ("run", {"model_id": missing_model, "suite": "scenario", "scenarios": []}, 400, "invalid_eval_scenarios"),
        ("run", {"model_id": missing_model, "suite": "scenario", "scenarios": ["unknown"]}, 400, "invalid_eval_scenarios"),
        ("compare", {"model_ids": [missing_model, f"{missing_model}-2"], "scenarios": None}, 404, "model_not_found"),
        ("run", {"node": "colab", "model_id": f"colab/{missing_model}"}, 403, "cloud_wake_blocked"),
    )
    for endpoint, payload, expected_status, expected_code in eval_checks:
        code, response = req_json(base_url, "POST", f"/api/eval/{endpoint}", token=token, payload=payload)
        assert code == expected_status and response.get("error", {}).get("code") == expected_code, (
            f"/api/eval/{endpoint} {payload} expected {expected_status}/{expected_code}, got {code}: {response}"
        )
    passed.append("eval(request-contract)")

    return passed


def resolve_mira_bin(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"specified --bin not found: {p}")
        return p
    repo_root = Path(__file__).resolve().parents[1]
    for candidate in (
        repo_root / "target" / "debug" / "mira",
        repo_root / "target" / "release" / "mira",
    ):
        if candidate.is_file():
            return candidate
    found = shutil.which("mira")
    if found:
        return Path(found)
    raise FileNotFoundError("could not find mira binary; pass --bin target/debug/mira")


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-GPU Mira control-plane smoke harness")
    parser.add_argument("--base-url", default="http://127.0.0.1:8003", help="Target Mira base URL (non-isolated mode)")
    parser.add_argument("--token", default=os.environ.get("MIRA_API_KEY", ""), help="Bearer API token")
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Launch a temporary isolated mira daemon on an ephemeral localhost port and tear it down on exit",
    )
    parser.add_argument("--bin", dest="mira_bin", default=None, help="Path to mira binary (used with --isolated)")
    parser.add_argument("--studio", action="store_true", help="Also verify local Studio reconnect in WebKit (macOS, requires --isolated)")
    args = parser.parse_args()
    if args.studio and (not args.isolated or sys.platform != "darwin"):
        parser.error("--studio requires --isolated on macOS")

    if not args.isolated:
        if not args.token:
            print("error: --token (or MIRA_API_KEY) is required in live mode; or use --isolated", file=sys.stderr)
            return 2
        passed = run_checks(args.base_url.rstrip("/"), args.token, seeded=None)
        print(f"CONTROL-PLANE SMOKE PASSED ({len(passed)} checks): " + ", ".join(passed))
        return 0

    mira_bin = resolve_mira_bin(args.mira_bin)
    port = pick_ephemeral_port()
    token = "smoke-isolated-token"
    base_url = f"http://127.0.0.1:{port}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="mira-smoke-cp-"))
    proc: subprocess.Popen[bytes] | None = None
    provider = socket.socket()
    try:
        cfg_path, env, seeded = seed_isolated_env(tmp_dir, port, token)
        if args.studio:
            script = Path(__file__).with_name("smoke-studio-reconnect.swift")
            subprocess.run(["swift", script, mira_bin.resolve(), cfg_path, base_url], env=env, check=True)


        def launch() -> subprocess.Popen[bytes]:
            return subprocess.Popen(
                [str(mira_bin), "--config", str(cfg_path), "--port", str(port), "serve"],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )

        proc = launch()
        wait_for_health(base_url, proc)
        passed = run_checks(base_url, token, seeded=seeded)
        if args.studio:
            passed.append("Studio reconnect (WebKit)")
        if os.name == "posix":
            # Keep the first evaluation in an HTTP request without loading a model.
            provider.bind(("127.0.0.1", 0))
            provider.listen(1)
            provider.settimeout(5.0)
            code, node = req_json(
                base_url, "POST", "/api/nodes", token=token,
                payload={"id": "smoke", "kind": "openai_provider", "enabled": True,
                         "base_url": f"http://127.0.0.1:{provider.getsockname()[1]}/v1"},
            )
            assert code == 200, node
            code, batch = req_json(
                base_url, "POST", "/api/eval/compare", token=token,
                payload={"node": "smoke", "model_ids": ["first", "second"]},
            )
            assert code == 202, batch
            ids = batch["run_ids"]
            assert len(ids) == 2
            upstream, _ = provider.accept()
            # The app and Studio both keep a telemetry subscription open across daemon restarts.
            with upstream, telemetry_subscription(base_url, token) as app, telemetry_subscription(base_url, token) as studio:
                for job_id, status in zip(ids, ("running", "queued")):
                    code, detail = req_json(base_url, "GET", f"/api/jobs/{job_id}", token=token)
                    assert code == 200 and detail["status"] == status, detail
                proc.terminate()
                code = proc.wait(timeout=5.0)
                assert code == 0, f"daemon exited with code {code} after SIGTERM"
                # Reading through the final HTTP chunk detects a reset or truncated SSE response.
                app.read()
                studio.read()
            passed.append("SIGTERM(telemetry EOF)")
            proc = launch()
            wait_for_health(base_url, proc)
            for job_id in ids:
                for path in ("/api/jobs", "/api/eval/runs"):
                    code, detail = req_json(base_url, "GET", f"{path}/{job_id}", token=token)
                    assert code == 200 and detail["status"] == "cancelled", detail
                    assert detail["error"] == "interrupted by daemon restart", detail
                _, kind, event = check_late_job_sse(base_url, token, job_id)
                assert kind == "error" and event["data"]["status"] == "cancelled", event
            passed.append("eval(restart running + queued)")
        print(f"CONTROL-PLANE SMOKE PASSED [isolated:{port}] ({len(passed)} checks): " + ", ".join(passed))
        return 0
    finally:
        provider.close()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
