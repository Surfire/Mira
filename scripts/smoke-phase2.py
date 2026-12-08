#!/usr/bin/env python3
"""Real end-to-end Phase 2 smoke test for the ephemeral WSL CUDA runner & workflow sandbox."""

from __future__ import annotations

import json
import os
import time
import urllib.request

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


def req_json(method: str, path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    headers = {"Authorization": f"Bearer {API_KEY}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_job(job_id: str, timeout_s: float = 1800.0) -> dict:
    deadline = time.monotonic() + timeout_s
    seen = 0
    while time.monotonic() < deadline:
        job = req_json("GET", f"/api/jobs/{job_id}")
        logs = job.get("logs") or []
        for line in logs[seen:]:
            print(f"   [{job_id}] {line}", flush=True)
        seen = len(logs)
        if job["status"] not in ("running", "queued"):
            return job
        time.sleep(2.0)
    raise TimeoutError(f"job {job_id} timed out")


def main() -> None:
    print("1. WSL GPU idle probe check...")
    gpu_before = req_json("GET", "/api/wsl/probe")
    print(f"   Idle GPU: {gpu_before}")
    assert gpu_before.get("reachable"), f"WSL GPU unreachable: {gpu_before}"

    print("2. Agent PEP 723 workflow sandbox test on WSL...")
    wf_script = """# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
import json, os, subprocess
from pathlib import Path

out = Path(os.environ["MIRA_OUT_DIR"])
gpu = subprocess.check_output(
    ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"]
).decode().strip()
(out / "agent_result.json").write_text(json.dumps({"ok": True, "gpu": gpu}, indent=2))
print("MIRA_PROGRESS " + json.dumps({"step": 1, "total": 1, "pct": 100, "phase": "done"}))
print("Workflow verified GPU:", gpu)
"""
    sub = req_json("POST", "/v1/workflows/run", {"name": "smoke-agent-wf.py", "script": wf_script})
    job = wait_job(sub["job_id"], timeout_s=180.0)
    assert job["status"] == "succeeded", f"workflow failed: {job}"
    assert any(a.endswith("agent_result.json") for a in job["artifacts"]), f"missing artifact: {job}"
    print("   Workflow artifacts:", job["artifacts"])

    if os.environ.get("MIRA_SMOKE_IMAGE", "1") == "1":
        print("3. Ephemeral WSL CUDA image generation test...")
        img_sub = req_json(
            "POST",
            "/v1/images/generations",
            {
                "prompt": "A warm editorial photograph of a ceramic coffee cup on a sunlit wooden desk, shallow depth of field, 35mm lens",
                "model": os.environ.get("MIRA_IMAGE_MODEL", "Tongyi-MAI/Z-Image-Turbo"),
                "width": 768,
                "height": 768,
                "steps": 8,
                "guidance": 0.0,
                "seed": 42,
            },
        )
        img_job = wait_job(img_sub["job_id"], timeout_s=1800.0)
        assert img_job["status"] == "succeeded", f"image generation failed: {img_job}"
        assert any(a.endswith(".png") for a in img_job["artifacts"]), f"missing png: {img_job}"
        print("   Image artifacts:", img_job["artifacts"])

    print("4. Post-job VRAM teardown & LRU cache inspection...")
    time.sleep(2.0)
    gpu_after = req_json("GET", "/api/wsl/probe")
    print(f"   Post-job GPU VRAM: {gpu_after['vram_used_mb']} / {gpu_after['vram_total_mb']} MiB")
    assert gpu_after["vram_used_mb"] < 1500, f"VRAM not released cleanly: {gpu_after}"

    cache = req_json("GET", "/api/wsl/cache?prune=false")
    print(f"   WSL LRU cache: {cache['total_gb']} / {cache['max_gb']} GB ({len(cache['entries'])} models)")
    print("PHASE 2 SMOKE PASSED!")


if __name__ == "__main__":
    main()
