#!/usr/bin/env python3
"""Read-only upstream freshness audit for Mira's core runtime and Rust dependencies.

Checks installed/locked versions against upstream releases/registries:
  - incoai/splash      (local binary --version vs GitHub Releases)
  - uv                 (local binary --version vs GitHub Releases)
  - Voice venv Python  (mlx, mlx-audio, huggingface-hub vs PyPI JSON API)
  - Cargo.lock crates  (direct dependencies vs crates.io API)

Pure Python 3 stdlib, zero external dependencies, read-only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import pathlib
import re
import shlex
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

ROOT = pathlib.Path(__file__).resolve().parents[1]
USER_AGENT = "mira-check-upstream/1.0 (https://github.com/Surfire/Mira)"

VOICE_PACKAGES = ("mlx", "mlx-audio", "huggingface-hub")
RUST_DIRECT_CRATES = (
    "axum",
    "tokio",
    "reqwest",
    "rusqlite",
    "clap",
    "tower-http",
    "rust-embed",
    "serde_json",
    "toml",
)

STATUS_UP_TO_DATE = "UP_TO_DATE"
STATUS_UPDATE_AVAILABLE = "UPDATE_AVAILABLE"
STATUS_MAJOR_AVAILABLE = "MAJOR_AVAILABLE"
STATUS_UNAVAILABLE = "UNAVAILABLE"

VERSION_NUM_RE = re.compile(r"v?(\d+(?:\.\d+){1,3})")
STRICT_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


@dataclass
class CheckItem:
    component: str
    category: str
    installed: str | None
    latest: str | None
    status: str
    note: str = ""
    latest_compatible: str | None = None
    latest_major: str | None = None
    upgrade_cmd: str | None = None


def parse_version_tuple(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    m = VERSION_NUM_RE.search(raw.strip())
    if not m:
        return None
    parts = [int(p) for p in m.group(1).split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def normalize_version(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip()
    m = VERSION_NUM_RE.search(text)
    return m.group(1) if m else text


def is_semver_compatible(current: tuple[int, ...], candidate: tuple[int, ...]) -> bool:
    """Cargo caret semantics: 0.x.y is breaking on x bump; >=1.0.0 is breaking on major bump."""
    if current[0] == 0:
        return candidate[0] == 0 and candidate[1] == current[1]
    return candidate[0] == current[0]


def compare_versions(installed: str, latest: str, *, use_cargo_semver: bool = False) -> str:
    cur = parse_version_tuple(installed)
    lat = parse_version_tuple(latest)
    if cur is None or lat is None:
        return STATUS_UP_TO_DATE if normalize_version(installed) == normalize_version(latest) else STATUS_UPDATE_AVAILABLE
    if lat <= cur:
        return STATUS_UP_TO_DATE
    if use_cargo_semver:
        return STATUS_UPDATE_AVAILABLE if is_semver_compatible(cur, lat) else STATUS_MAJOR_AVAILABLE
    if lat[0] > cur[0]:
        return STATUS_MAJOR_AVAILABLE
    return STATUS_UPDATE_AVAILABLE


def load_mira_config(config_path: pathlib.Path) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    raw = config_path.read_text(encoding="utf-8")
    if tomllib is not None:
        try:
            return tomllib.loads(raw)
        except Exception:
            return {}
    # Minimal stdlib fallback for Python 3.9/3.10 covering [llm] and [voice.*]
    data: dict[str, Any] = {}
    section = ""
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
            continue
        if "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if section == "llm" and key == "splash_bin":
            data.setdefault("llm", {})["splash_bin"] = val
        elif section in ("voice.tts", "voice.asr") and key in ("python_bin", "enabled"):
            sub = section.split(".", 1)[1]
            entry = data.setdefault("voice", {}).setdefault(sub, {})
            entry[key] = (val.lower() == "true") if key == "enabled" else val
    return data


def http_get_json(url: str, timeout: float, *, extra_headers: dict[str, str] | None = None) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ssl.SSLError, TimeoutError, ConnectionError, OSError) as exc:
            last_exc = exc
            # Do not retry HTTP 4xx/5xx status responses
            if isinstance(exc, urllib.error.HTTPError):
                raise
            if attempt == 0:
                continue
    assert last_exc is not None
    raise last_exc


def run_capture(cmd: list[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return 127, "command not found"
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except Exception as exc:
        return 1, str(exc)
    out = (proc.stdout or "").strip()
    if not out and proc.stderr:
        out = proc.stderr.strip()
    return proc.returncode, out


def resolve_executable(spec: str | None, fallback_name: str) -> str | None:
    if spec:
        expanded = os.path.expanduser(spec)
        if os.sep in expanded:
            return expanded if pathlib.Path(expanded).is_file() else None
        return shutil.which(expanded)
    return shutil.which(fallback_name)


def github_headers() -> dict[str, str]:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def check_github_binary(
    component: str,
    repo: str,
    exe_path: str | None,
    version_args: list[str],
    upgrade_cmd: str,
    timeout: float,
) -> CheckItem:
    if not exe_path:
        return CheckItem(
            component=component,
            category="runtime",
            installed=None,
            latest=None,
            status=STATUS_UNAVAILABLE,
            note="binary not installed or not on PATH",
        )

    rc, out = run_capture([exe_path, *version_args], timeout=min(timeout, 5.0))
    installed = normalize_version(out) if rc == 0 else None
    if not installed:
        return CheckItem(
            component=component,
            category="runtime",
            installed=None,
            latest=None,
            status=STATUS_UNAVAILABLE,
            note=f"failed to read version: {out[:80]}",
        )

    url = f"https://api.github.com/repos/{repo}/releases/latest"
    try:
        payload = http_get_json(url, timeout=timeout, extra_headers=github_headers())
        latest = normalize_version(str(payload.get("tag_name") or payload.get("name") or ""))
        if not latest:
            raise ValueError("missing tag_name in release payload")
    except Exception as exc:
        return CheckItem(
            component=component,
            category="runtime",
            installed=installed,
            latest=None,
            status=STATUS_UNAVAILABLE,
            note=f"GitHub API error: {exc}",
        )

    status = compare_versions(installed, latest, use_cargo_semver=False)
    cmd = upgrade_cmd if status in (STATUS_UPDATE_AVAILABLE, STATUS_MAJOR_AVAILABLE) else None
    note = ""
    if status == STATUS_MAJOR_AVAILABLE:
        note = "major release available"
    elif status == STATUS_UPDATE_AVAILABLE:
        note = "newer release available"
    return CheckItem(
        component=component,
        category="runtime",
        installed=installed,
        latest=latest,
        status=status,
        note=note,
        upgrade_cmd=cmd,
    )


def discover_voice_venvs(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """Return deduplicated (label, python_bin) pairs configured in mira.toml."""
    voice = cfg.get("voice") if isinstance(cfg.get("voice"), dict) else {}
    by_path: dict[str, list[str]] = {}
    for sub in ("tts", "asr"):
        entry = voice.get(sub)
        if not isinstance(entry, dict):
            continue
        if entry.get("enabled") is False:
            continue
        py_raw = entry.get("python_bin")
        if not isinstance(py_raw, str) or not py_raw.strip():
            continue
        resolved = resolve_executable(py_raw.strip(), "python3")
        # Preserve venv bin/python symlink via abspath (never .resolve(), which loses pyvenv.cfg).
        key = os.path.abspath(resolved) if resolved else os.path.abspath(os.path.expanduser(py_raw.strip()))
        by_path.setdefault(key, []).append(sub)
    results: list[tuple[str, str]] = []
    for py_path, roles in by_path.items():
        label = "voice-" + "/".join(roles)
        results.append((label, py_path))
    return results


def read_python_packages(python_bin: str, packages: tuple[str, ...], timeout: float) -> tuple[dict[str, str | None], str | None]:
    if not pathlib.Path(python_bin).is_file():
        return {}, "configured python_bin not found"
    probe = (
        "import importlib.metadata as m, json, sys\n"
        "pkgs = json.loads(sys.argv[1])\n"
        "out = {}\n"
        "for p in pkgs:\n"
        "    try:\n"
        "        out[p] = m.version(p)\n"
        "    except m.PackageNotFoundError:\n"
        "        out[p] = None\n"
        "print(json.dumps(out))\n"
    )
    rc, out = run_capture([python_bin, "-c", probe, json.dumps(list(packages))], timeout=min(timeout, 8.0))
    if rc != 0:
        return {}, f"venv probe failed: {out[:80]}"
    try:
        parsed = json.loads(out)
        return {k: (str(v) if v is not None else None) for k, v in parsed.items()}, None
    except Exception as exc:
        return {}, f"invalid probe json: {exc}"


def fetch_pypi_latest(pkg: str, timeout: float) -> tuple[str | None, str | None]:
    url = f"https://pypi.org/pypi/{pkg}/json"
    try:
        payload = http_get_json(url, timeout=timeout)
        info = payload.get("info") or {}
        ver = info.get("version")
        if not ver:
            return None, "missing version in PyPI payload"
        return str(ver).strip(), None
    except Exception as exc:
        return None, f"PyPI API error: {exc}"


def parse_cargo_lock_versions(lock_path: pathlib.Path, crate_names: tuple[str, ...]) -> dict[str, str | None]:
    if not lock_path.is_file():
        return {name: None for name in crate_names}
    text = lock_path.read_text(encoding="utf-8")
    versions: dict[str, list[str]] = {name: [] for name in crate_names}
    for name in crate_names:
        pattern = rf'(?ms)^\[\[package\]\]\s*\nname\s*=\s*"{re.escape(name)}"\s*\nversion\s*=\s*"([^"]+)"'
        versions[name] = re.findall(pattern, text)
    # Pick highest version if duplicate lockfile entries exist
    result: dict[str, str | None] = {}
    for name, found in versions.items():
        if not found:
            result[name] = None
            continue
        found.sort(key=lambda v: parse_version_tuple(v) or (0, 0, 0))
        result[name] = found[-1]
    return result


def check_crate(crate: str, installed: str | None, timeout: float) -> CheckItem:
    if not installed:
        return CheckItem(
            component=crate,
            category="rust",
            installed=None,
            latest=None,
            status=STATUS_UNAVAILABLE,
            note="not found in Cargo.lock",
        )

    cur_tuple = parse_version_tuple(installed)
    url = f"https://crates.io/api/v1/crates/{crate}"
    try:
        payload = http_get_json(url, timeout=timeout)
        raw_versions = payload.get("versions") or []
        stable_versions: list[tuple[tuple[int, ...], str]] = []
        for entry in raw_versions:
            if not isinstance(entry, dict) or entry.get("yanked"):
                continue
            num = str(entry.get("num") or "").strip()
            if not STRICT_SEMVER_RE.match(num):
                continue
            vt = parse_version_tuple(num)
            if vt is not None:
                stable_versions.append((vt, num))
        if not stable_versions:
            fallback = str((payload.get("crate") or {}).get("max_stable_version") or "").strip()
            if not fallback:
                raise ValueError("no stable versions in crates.io response")
            vt = parse_version_tuple(fallback)
            if vt is None:
                raise ValueError(f"unparseable version {fallback}")
            stable_versions.append((vt, fallback))
    except Exception as exc:
        return CheckItem(
            component=crate,
            category="rust",
            installed=installed,
            latest=None,
            status=STATUS_UNAVAILABLE,
            note=f"crates.io API error: {exc}",
        )

    stable_versions.sort(key=lambda pair: pair[0])
    overall_tuple, overall_ver = stable_versions[-1]
    compat_candidates = [
        pair for pair in stable_versions if cur_tuple is not None and is_semver_compatible(cur_tuple, pair[0])
    ]
    compat_ver = compat_candidates[-1][1] if compat_candidates else installed
    compat_tuple = compat_candidates[-1][0] if compat_candidates else cur_tuple

    has_safe_update = cur_tuple is not None and compat_tuple is not None and compat_tuple > cur_tuple
    has_major_update = cur_tuple is not None and overall_tuple > cur_tuple and not is_semver_compatible(cur_tuple, overall_tuple)

    if has_safe_update:
        note = "safe patch/minor update"
        if has_major_update:
            note += f" (major {overall_ver} also available)"
        return CheckItem(
            component=crate,
            category="rust",
            installed=installed,
            latest=compat_ver,
            latest_compatible=compat_ver,
            latest_major=overall_ver if has_major_update else None,
            status=STATUS_UPDATE_AVAILABLE,
            note=note,
            upgrade_cmd=f"cargo update -p {crate}",
        )

    if has_major_update:
        return CheckItem(
            component=crate,
            category="rust",
            installed=installed,
            latest=overall_ver,
            latest_compatible=compat_ver,
            latest_major=overall_ver,
            status=STATUS_MAJOR_AVAILABLE,
            note="breaking major update (requires Cargo.toml bump)",
            upgrade_cmd=f"# breaking: review & bump {crate} = \"{overall_ver}\" in Cargo.toml",
        )

    return CheckItem(
        component=crate,
        category="rust",
        installed=installed,
        latest=overall_ver,
        latest_compatible=compat_ver,
        status=STATUS_UP_TO_DATE,
    )


def format_table(items: list[CheckItem]) -> str:
    headers = ("COMPONENT", "CATEGORY", "INSTALLED", "LATEST", "STATUS", "NOTE")
    rows = [
        (
            it.component,
            it.category,
            it.installed or "-",
            it.latest or "-",
            it.status,
            it.note,
        )
        for it in items
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, col in enumerate(row):
            if idx < 5:  # keep NOTE flexible without inflating table width
                widths[idx] = max(widths[idx], len(col))

    def fmt_row(cols: tuple[str, ...]) -> str:
        padded = [cols[i].ljust(widths[i]) for i in range(5)]
        line = "  ".join(padded)
        if cols[5]:
            line += f"  {cols[5]}"
        return line.rstrip()

    lines = [
        fmt_row(headers),
        "  ".join("-" * w for w in widths[:5]) + "  " + "-" * 24,
    ]
    lines.extend(fmt_row(r) for r in rows)
    return "\n".join(lines)


def build_summary(items: list[CheckItem]) -> dict[str, int]:
    counts = {
        "total": len(items),
        STATUS_UP_TO_DATE: 0,
        STATUS_UPDATE_AVAILABLE: 0,
        STATUS_MAJOR_AVAILABLE: 0,
        STATUS_UNAVAILABLE: 0,
    }
    for it in items:
        counts[it.status] = counts.get(it.status, 0) + 1
    return counts


def should_fail_strict(items: list[CheckItem]) -> bool:
    for it in items:
        if it.component == "incoai/splash" and it.status in (STATUS_UPDATE_AVAILABLE, STATUS_MAJOR_AVAILABLE):
            return True
        if it.status == STATUS_UPDATE_AVAILABLE:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only upstream freshness audit for Mira (splash, uv, voice venv, Cargo.lock crates)."
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    parser.add_argument("--timeout", type=float, default=8.0, help="Network/probe timeout in seconds (default: 8)")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if incoai/splash is outdated or any safe patch/minor update is available",
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path.home() / ".config" / "mira" / "mira.toml",
        help="Optional path to mira.toml for splash_bin and voice venv discovery",
    )
    args = parser.parse_args()

    timeout = max(1.0, float(args.timeout))
    cfg = load_mira_config(args.config)
    llm_cfg = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
    splash_spec = llm_cfg.get("splash_bin") if isinstance(llm_cfg.get("splash_bin"), str) else None
    splash_bin = resolve_executable(splash_spec, "splash")
    uv_bin = resolve_executable(None, "uv")
    uv_upgrade = "brew upgrade uv" if (uv_bin and ("Cellar" in uv_bin or "/homebrew/" in uv_bin)) else "uv self update"

    voice_venvs = discover_voice_venvs(cfg)
    lock_versions = parse_cargo_lock_versions(ROOT / "Cargo.lock", RUST_DIRECT_CRATES)

    # Probe local voice venvs synchronously (fast local subprocess) before parallel network calls
    venv_probes: list[tuple[str, str, dict[str, str | None], str | None]] = []
    for label, py_bin in voice_venvs:
        installed_map, err = read_python_packages(py_bin, VOICE_PACKAGES, timeout=timeout)
        venv_probes.append((label, py_bin, installed_map, err))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        splash_fut = pool.submit(
            check_github_binary,
            "incoai/splash",
            "incoai/splash",
            splash_bin,
            ["--version"],
            "brew upgrade incoai/tap/splash",
            timeout,
        )
        uv_fut = pool.submit(
            check_github_binary,
            "uv",
            "astral-sh/uv",
            uv_bin,
            ["--version"],
            uv_upgrade,
            timeout,
        )
        pypi_futs: dict[str, concurrent.futures.Future[tuple[str | None, str | None]]] = {}
        if venv_probes:
            for pkg in VOICE_PACKAGES:
                pypi_futs[pkg] = pool.submit(fetch_pypi_latest, pkg, timeout)
        crate_futs = {
            crate: pool.submit(check_crate, crate, lock_versions.get(crate), timeout)
            for crate in RUST_DIRECT_CRATES
        }

        items: list[CheckItem] = [splash_fut.result(), uv_fut.result()]

        if venv_probes:
            pypi_results = {pkg: fut.result() for pkg, fut in pypi_futs.items()}
            for label, py_bin, installed_map, probe_err in venv_probes:
                if probe_err:
                    items.append(
                        CheckItem(
                            component=label,
                            category="voice-venv",
                            installed=None,
                            latest=None,
                            status=STATUS_UNAVAILABLE,
                            note=probe_err,
                        )
                    )
                    continue
                for pkg in VOICE_PACKAGES:
                    installed_ver = installed_map.get(pkg)
                    latest_ver, fetch_err = pypi_results[pkg]
                    comp = f"{pkg} ({label})"
                    if not installed_ver:
                        items.append(
                            CheckItem(
                                component=comp,
                                category="voice-venv",
                                installed=None,
                                latest=latest_ver,
                                status=STATUS_UNAVAILABLE,
                                note="not installed in venv",
                            )
                        )
                        continue
                    if fetch_err or not latest_ver:
                        items.append(
                            CheckItem(
                                component=comp,
                                category="voice-venv",
                                installed=installed_ver,
                                latest=None,
                                status=STATUS_UNAVAILABLE,
                                note=fetch_err or "missing PyPI version",
                            )
                        )
                        continue
                    status = compare_versions(installed_ver, latest_ver, use_cargo_semver=False)
                    cmd = (
                        f"uv pip install --python {shlex.quote(py_bin)} -U {pkg}"
                        if status in (STATUS_UPDATE_AVAILABLE, STATUS_MAJOR_AVAILABLE)
                        else None
                    )
                    note = "major release available" if status == STATUS_MAJOR_AVAILABLE else (
                        "newer release available" if status == STATUS_UPDATE_AVAILABLE else ""
                    )
                    items.append(
                        CheckItem(
                            component=comp,
                            category="voice-venv",
                            installed=installed_ver,
                            latest=latest_ver,
                            status=status,
                            note=note,
                            upgrade_cmd=cmd,
                        )
                    )

        for crate in RUST_DIRECT_CRATES:
            items.append(crate_futs[crate].result())

    summary = build_summary(items)
    upgrade_commands: list[str] = []
    seen_cmds: set[str] = set()
    for it in items:
        if it.upgrade_cmd and it.upgrade_cmd not in seen_cmds:
            seen_cmds.add(it.upgrade_cmd)
            upgrade_commands.append(it.upgrade_cmd)

    # Preserve privacy hygiene note: never write user paths into repo artifacts; stdout only.
    if args.json:
        payload = {
            "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "strict": args.strict,
            "voice_venvs_configured": len(venv_probes),
            "summary": summary,
            "items": [asdict(it) for it in items],
            "upgrade_commands": upgrade_commands,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_table(items))
        if not venv_probes:
            print("\nNote: no enabled [voice.tts]/[voice.asr] python_bin configured in mira.toml; voice venv checks skipped.")
        print(
            f"\nSummary: {summary[STATUS_UP_TO_DATE]} up-to-date, "
            f"{summary[STATUS_UPDATE_AVAILABLE]} safe update(s), "
            f"{summary[STATUS_MAJOR_AVAILABLE]} major update(s), "
            f"{summary[STATUS_UNAVAILABLE]} unavailable."
        )
        if upgrade_commands:
            print("\nSuggested upgrade commands:")
            for cmd in upgrade_commands:
                print(f"  {cmd}")

    if args.strict and should_fail_strict(items):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
