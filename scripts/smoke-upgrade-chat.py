#!/usr/bin/env python3
"""Lightweight upgrade smoke test for Mira Studio chat UI and SQLite session CRUD."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

REQUIRED_HTML_MARKERS = ("chat-rail", "btn-chat-model-a", "chat-model-popover")


def resolve_api_key(explicit: str | None) -> str:
    if explicit:
        return explicit
    if env_key := os.environ.get("MIRA_API_KEY"):
        return env_key
    cfg = Path.home() / ".config" / "mira" / "mira.toml"
    if cfg.is_file():
        in_server = False
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("["):
                in_server = s == "[server]"
            elif in_server and s.startswith("api_key"):
                val = s.partition("=")[2].split("#", 1)[0].strip().strip("\"'")
                if val:
                    return val
    return "mira"


class Client:
    def __init__(self, base_url: str, api_key: str, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def req(
        self, method: str, path: str, body: dict[str, Any] | None = None, auth: bool = False
    ) -> tuple[int, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if auth and self.api_key else {}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")

    def req_json(
        self, method: str, path: str, body: dict[str, Any] | None = None, auth: bool = False
    ) -> tuple[int, dict[str, Any]]:
        status, raw = self.req(method, path, body=body, auth=auth)
        payload = json.loads(raw) if raw.strip() else {}
        assert isinstance(payload, dict), f"{method} {path} returned non-object JSON"
        return status, payload


def delete_session(client: Client, sid: str, ver: int | None) -> int:
    """Delete cleanly, supporting servers with or without expected_updated_at_ms."""
    status, _ = client.req("DELETE", f"/api/chat/sessions/{sid}", auth=True)
    if status in (200, 204):
        return status
    if status in (400, 409, 422) and ver is not None:
        qs = urllib.parse.urlencode({"expected_updated_at_ms": ver})
        status, _ = client.req("DELETE", f"/api/chat/sessions/{sid}?{qs}", auth=True)
    return status


def run_smoke(base_url: str, api_key: str, timeout: float) -> None:
    c = Client(base_url, api_key, timeout)

    status, _ = c.req("GET", "/health")
    assert status == 200, f"GET /health -> {status}"

    status, ver = c.req_json("GET", "/api/version", auth=True)
    assert status == 200 and ver.get("version") and ver.get("web_hash"), f"/api/version -> {status} {ver}"
    print(f"[ok] /health & /api/version -> v{ver['version']} (web_hash={ver['web_hash']})")

    status, html = c.req("GET", "/")
    assert status == 200, f"GET / -> {status}"
    missing = [m for m in REQUIRED_HTML_MARKERS if m not in html]
    assert not missing, f"GET / missing Studio chat markers: {missing}"
    print(f"[ok] GET / HTML markers present: {', '.join(REQUIRED_HTML_MARKERS)}")

    status, listed = c.req_json("GET", "/api/chat/sessions", auth=True)
    assert status == 200 and isinstance(listed.get("sessions"), list), f"list sessions -> {status}"
    print(f"[ok] GET /api/chat/sessions -> {len(listed['sessions'])} existing session(s)")

    sid = f"smoke-chat-{uuid.uuid4().hex[:12]}"
    created, updated_at_ms = False, None
    try:
        upsert = {
            "title": "Smoke Upgrade Chat",
            "model_id": "",
            "compare_model_id": "",
            "pinned": False,
            "turns": [
                {"role": "user", "text": "smoke ping"},
                {"role": "assistant", "text": "smoke pong"},
            ],
        }
        status, put_res = c.req_json("PUT", f"/api/chat/sessions/{sid}", upsert, auth=True)
        assert status == 200, f"PUT session -> {status}: {put_res}"
        created = True
        updated_at_ms = put_res.get("session", {}).get("updated_at_ms")

        status, got = c.req_json("GET", f"/api/chat/sessions/{sid}", auth=True)
        sess = got.get("session") or {}
        assert status == 200 and sess.get("title") == "Smoke Upgrade Chat" and len(sess.get("turns") or []) == 2, (
            f"GET created session mismatch -> {status}: {got}"
        )
        updated_at_ms = updated_at_ms or sess.get("updated_at_ms")

        patch: dict[str, Any] = {"title": "Smoke Upgrade Chat (Patched)", "pinned": True}
        if updated_at_ms is not None:
            patch["expected_updated_at_ms"] = updated_at_ms
        status, patch_res = c.req_json("PATCH", f"/api/chat/sessions/{sid}", patch, auth=True)
        assert status == 200, f"PATCH session -> {status}: {patch_res}"
        updated_at_ms = patch_res.get("session", {}).get("updated_at_ms") or updated_at_ms

        status, after = c.req_json("GET", f"/api/chat/sessions/{sid}", auth=True)
        ps = after.get("session") or {}
        assert status == 200 and ps.get("title") == "Smoke Upgrade Chat (Patched)" and ps.get("pinned") is True, (
            f"PATCH did not persist -> {status}: {ps}"
        )

        del_status = delete_session(c, sid, updated_at_ms)
        assert del_status in (200, 204), f"DELETE session -> {del_status}"
        created = False

        status, _ = c.req("GET", f"/api/chat/sessions/{sid}", auth=True)
        assert status == 404, f"deleted session expected 404, got {status}"
        print("[ok] chat session CRUD roundtrip (PUT -> GET -> PATCH -> DELETE -> 404) passed")
    finally:
        if created:
            delete_session(c, sid, updated_at_ms)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=os.environ.get("MIRA_BASE_URL", "http://127.0.0.1:8003"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args()
    try:
        run_smoke(args.base_url, resolve_api_key(args.api_key), args.timeout)
    except Exception as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
