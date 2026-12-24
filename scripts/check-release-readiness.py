#!/usr/bin/env python3
"""Verify Mira release readiness across manifests, Agent SKILL/MCP parity, docs, wiki, and live release artifacts.

Aligned with Lumen's standardized 5-stage release readiness discipline.

Usage:
  python3 -B scripts/check-release-readiness.py
  python3 -B scripts/check-release-readiness.py --version 0.2.2
  python3 -B scripts/check-release-readiness.py --version 0.2.2 --post-release
  python3 -B scripts/check-release-readiness.py --self-test
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?$")
REPO_SLUG = "Surfire/Mira"
TAP_CASK_URL = "https://raw.githubusercontent.com/Surfire/homebrew-tap/main/Casks/mira.rb"
WIKI_REPO_URL = "https://github.com/Surfire/Mira.wiki.git"

REQUIRED_RELEASE_ASSETS = (
    "Mira-macos-arm64.dmg",
    "Mira-macos-arm64.zip",
    "mira-cli-macos-arm64.tar.gz",
    "mira-update.json",
    "SHA256SUMS.txt",
)

KEY_CLI_COMMANDS_IN_SKILL = (
    "status",
    "diagnose",
    "daemon",
    "mcp",
    "chat",
    "gpu-share",
    "char",
    "image",
    "video",
    "music",
    "tts",
    "asr",
    "jobs",
    "nodes",
    "models",
    "colab",
    "enhance",
    "run",
    "cache",
    "skill",
    "update",
)


def read_text(rel: str, *, root: pathlib.Path = ROOT) -> str:
    return (root / rel).read_text(encoding="utf-8")


def parse_cargo_pkg_version(rel: str, *, root: pathlib.Path = ROOT) -> str:
    m = re.search(r'(?ms)^\[package\]\s+.*?^version\s*=\s*"([^"]+)"', read_text(rel, root=root))
    if not m:
        raise RuntimeError(f"Could not find [package] version in {rel}")
    return m.group(1)


def parse_lock_pkg_version(rel: str, pkg_name: str, *, root: pathlib.Path = ROOT) -> str:
    pattern = rf'(?ms)^\[\[package\]\]\s*\nname\s*=\s*"{re.escape(pkg_name)}"\s*\nversion\s*=\s*"([^"]+)"'
    m = re.search(pattern, read_text(rel, root=root))
    if not m:
        raise RuntimeError(f"Could not find [[package]] {pkg_name} version in {rel}")
    return m.group(1)


def parse_build_script_fallback_version(text: str) -> str | None:
    m = re.search(r'(?m)^\s*VERSION="([^"]+)"\s*$', text)
    return m.group(1) if m else None


def parse_mcp_tool_names(mcp_rs_text: str) -> list[str]:
    start = mcp_rs_text.find("pub fn tool_definitions()")
    end = mcp_rs_text.find("fn is_known_tool(", start if start != -1 else 0)
    section = mcp_rs_text[start:end] if start != -1 and end != -1 else mcp_rs_text
    seen: list[str] = []
    for m in re.finditer(r'"name"\s*:\s*"(mira_[a-z0-9_]+)"', section):
        name = m.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def check_skill_and_mcp_parity(
    *,
    skill_text: str | None = None,
    mcp_text: str | None = None,
    cli_mod_text: str | None = None,
) -> list[str]:
    errors: list[str] = []
    skill = skill_text if skill_text is not None else read_text("skills/mira/SKILL.md")
    mcp = mcp_text if mcp_text is not None else read_text("src/cli/mcp.rs")
    cli_mod = cli_mod_text if cli_mod_text is not None else read_text("src/cli/mod.rs")

    tools = parse_mcp_tool_names(mcp)
    if not tools:
        errors.append("Could not extract any MCP tool definitions from src/cli/mcp.rs")
        return errors

    missing_tools = [t for t in tools if t not in skill]
    if missing_tools:
        errors.append(
            f"skills/mira/SKILL.md is missing MCP tool(s) defined in src/cli/mcp.rs: {missing_tools}"
        )

    expected_count = len(tools)
    for m in re.finditer(r"(\d+)\s+multimodal tools", skill):
        claimed = int(m.group(1))
        if claimed != expected_count:
            errors.append(
                f"skills/mira/SKILL.md claims '{claimed} multimodal tools', but src/cli/mcp.rs defines {expected_count}"
            )

    missing_cmds = [cmd for cmd in KEY_CLI_COMMANDS_IN_SKILL if f"mira {cmd}" not in skill and f"mira --json {cmd}" not in skill]
    if missing_cmds:
        errors.append(f"skills/mira/SKILL.md is missing CLI quick-reference entries for: {missing_cmds}")

    for label, body in (
        ("skills/mira/SKILL.md", skill),
        ("src/cli/mod.rs", cli_mod),
        ("src/cli/mcp.rs", mcp),
    ):
        if "ace-step" in body.lower():
            errors.append(f"{label} still references legacy 'ACE-Step' instead of 'MiniMax-Music3'")

    return errors


ALLOWED_TOP_LEVEL_PERMISSION_LEVELS = frozenset({"read", "none"})


def _strip_yaml_comment(line: str) -> str:
    return line.split("#", 1)[0].rstrip()


def _extract_job_header(workflow_text: str, job_name: str) -> str | None:
    jobs_match = re.search(r"(?m)^jobs:\s*$", workflow_text)
    if not jobs_match:
        return None
    jobs_section = workflow_text[jobs_match.end() :]
    marker = f"\n  {job_name}:\n"
    start = jobs_section.find(marker)
    if start < 0:
        return None
    rest = jobs_section[start + len(marker) :]
    next_job = re.search(r"(?m)^  [A-Za-z0-9_-]+:\s*$", rest)
    job_block = rest[: next_job.start()] if next_job else rest
    steps_match = re.search(r"(?m)^    steps:\s*$", job_block)
    return job_block[: steps_match.start()] if steps_match else job_block


def _extract_job_permissions(workflow_text: str, job_name: str) -> dict[str, str]:
    header = _extract_job_header(workflow_text, job_name)
    if header is None:
        return {}
    lines = header.splitlines()
    perms: dict[str, str] = {}
    i = 0
    while i < len(lines):
        clean = _strip_yaml_comment(lines[i])
        m = re.match(r"^    permissions\s*:(.*)$", clean)
        if not m:
            i += 1
            continue
        inline = m.group(1).strip()
        if inline.startswith("{") and inline.endswith("}"):
            inner = inline[1:-1].strip()
            if inner:
                for part in inner.split(","):
                    if ":" in part:
                        scope, level = (p.strip() for p in part.split(":", 1))
                        perms[scope] = level
            i += 1
            continue
        i += 1
        while i < len(lines):
            sub_clean = _strip_yaml_comment(lines[i])
            if not sub_clean.strip():
                i += 1
                continue
            if not lines[i].startswith("      "):
                break
            entry_m = re.match(r"^\s+([A-Za-z0-9_-]+)\s*:\s*([A-Za-z0-9_-]+)\s*$", sub_clean)
            if entry_m:
                perms[entry_m.group(1)] = entry_m.group(2)
            i += 1
    return perms


def check_workflow_top_level_permissions(name: str, text: str) -> list[str]:
    """Verify a GitHub Actions workflow declares explicit read-only top-level permissions."""
    lines = text.splitlines()
    found = False
    errors: list[str] = []

    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = _strip_yaml_comment(raw)
        m = re.match(r"^permissions\s*:(.*)$", stripped)
        if not m:
            i += 1
            continue

        found = True
        inline = m.group(1).strip()
        if inline:
            if inline in ("read-all", "{}"):
                pass
            elif inline == "write-all":
                errors.append(f"{name}: top-level permissions must not use 'write-all'")
            elif inline.startswith("{") and inline.endswith("}"):
                inner = inline[1:-1].strip()
                if inner:
                    for part in inner.split(","):
                        if ":" not in part:
                            errors.append(f"{name}: malformed top-level permission entry {part.strip()!r}")
                            continue
                        scope, level = (p.strip() for p in part.split(":", 1))
                        if level not in ALLOWED_TOP_LEVEL_PERMISSION_LEVELS:
                            errors.append(
                                f"{name}: top-level permission '{scope}: {level}' is not read-only "
                                f"(allowed: {sorted(ALLOWED_TOP_LEVEL_PERMISSION_LEVELS)})"
                            )
            else:
                errors.append(f"{name}: unsupported top-level permissions value {inline!r}")
            i += 1
            continue

        entries = 0
        i += 1
        while i < len(lines):
            sub_raw = lines[i]
            sub_clean = _strip_yaml_comment(sub_raw)
            if not sub_clean.strip():
                i += 1
                continue
            if not sub_raw.startswith((" ", "\t")):
                break
            entry_m = re.match(r"^\s+([A-Za-z0-9_-]+)\s*:\s*([A-Za-z0-9_-]+)\s*$", sub_clean)
            if not entry_m:
                errors.append(f"{name}: malformed top-level permission line: {sub_raw.strip()!r}")
            else:
                entries += 1
                scope, level = entry_m.group(1), entry_m.group(2)
                if level not in ALLOWED_TOP_LEVEL_PERMISSION_LEVELS:
                    errors.append(
                        f"{name}: top-level permission '{scope}: {level}' is not read-only "
                        f"(allowed: {sorted(ALLOWED_TOP_LEVEL_PERMISSION_LEVELS)})"
                    )
            i += 1
        if entries == 0:
            errors.append(f"{name}: top-level permissions block is empty")

    if not found:
        errors.append(f"{name}: missing explicit top-level 'permissions:' block")
    return errors


def check_workflow_permissions(
    *,
    root: pathlib.Path = ROOT,
    workflow_texts: dict[str, str] | None = None,
) -> list[str]:
    """Verify every workflow under .github/workflows/ enforces least-privilege token scopes."""
    errors: list[str] = []
    if workflow_texts is None:
        wf_dir = root / ".github/workflows"
        files = sorted(p for p in wf_dir.iterdir() if p.is_file() and p.suffix in (".yml", ".yaml"))
        if not files:
            return ["No workflow files found under .github/workflows/"]
        workflow_texts = {f".github/workflows/{p.name}": p.read_text(encoding="utf-8") for p in files}

    for name, text in sorted(workflow_texts.items()):
        errors.extend(check_workflow_top_level_permissions(name, text))
        if name.endswith("/release.yml") or name == "release.yml":
            build_perms = _extract_job_permissions(text, "build-macos")
            if any(level == "write" for level in build_perms.values()):
                errors.append(f"{name}: build-macos job must not request write permissions ({build_perms})")
            publish_perms = _extract_job_permissions(text, "publish")
            if publish_perms.get("contents") != "write":
                errors.append(f"{name}: publish job must declare 'contents: write' (found {publish_perms})")

    return errors


def run_cmd(cmd: list[str], *, cwd: pathlib.Path = ROOT) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return proc.returncode, out.strip()


def changelog_version_heading(text: str, *, development: bool) -> str:
    headings = iter(re.findall(r"(?m)^##[ \t]+(.+)$", text))
    first = next(headings, "").strip()
    if development and first == "Unreleased / 未发布":
        return next(headings, "").strip()
    return first


def check_preflight(version: str, *, development: bool = False) -> list[str]:
    errors: list[str] = []
    is_prerelease = "-" in version

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Version consistency across Rust & macOS build manifests
    build_sh = read_text("scripts/build-macos-app.sh")
    checks = [
        ("Cargo.toml", parse_cargo_pkg_version("Cargo.toml")),
        ("Cargo.lock (mira)", parse_lock_pkg_version("Cargo.lock", "mira")),
        ("scripts/build-macos-app.sh fallback VERSION", parse_build_script_fallback_version(build_sh) or "MISSING"),
    ]
    for label, actual in checks:
        expect(actual == version, f"Version mismatch in {label}: expected {version}, found {actual}")

    # The release workflow passes an explicit version and requires a versioned first section.
    first_h2 = changelog_version_heading(read_text("CHANGELOG.md"), development=development)
    expect(
        re.match(rf"^v?{re.escape(version)}(?:\s|$)", first_h2) is not None,
        f"CHANGELOG.md expected '## v{version}', found '## {first_h2}'",
    )

    # 3. Agent SKILL.md <-> CLI & MCP parity
    errors.extend(check_skill_and_mcp_parity())

    # 3b. GitHub Actions workflow least-privilege token permissions policy
    errors.extend(check_workflow_permissions())

    # 4. Script syntax, JS syntax, i18n & sanitization gates
    syntax_checks = [
        (["bash", "-n", "scripts/build-macos-app.sh"], "scripts/build-macos-app.sh"),
        (["sh", "-n", "scripts/package-release.sh"], "scripts/package-release.sh"),
        (["sh", "-n", "scripts/sync-wiki.sh"], "scripts/sync-wiki.sh"),
        ([sys.executable, "-B", "scripts/check-i18n.py"], "scripts/check-i18n.py"),
        ([sys.executable, "-B", "scripts/check-sanitized.py"], "scripts/check-sanitized.py"),
    ]
    for cmd, label in syntax_checks:
        rc, out = run_cmd(cmd)
        expect(rc == 0, f"{label} failed:\n{out}")

    py_files = [
        *(str(p.relative_to(ROOT)) for p in sorted((ROOT / "scripts").glob("*.py"))),
        *(str(p.relative_to(ROOT)) for p in sorted((ROOT / "workers").glob("*.py"))),
    ]
    rc, out = run_cmd([sys.executable, "-B", "-m", "py_compile", *py_files])
    expect(rc == 0, f"py_compile failed:\n{out}")

    if shutil.which("node"):
        for js_path in sorted((ROOT / "web/js").glob("*.js")):
            rel = str(js_path.relative_to(ROOT))
            rc, out = run_cmd(["node", "--check", rel])
            expect(rc == 0, f"JS syntax check failed for {rel}: {out}")

    # 5. GA-only public docs & bilingual Wiki version synchronization
    if not is_prerelease:
        vtag = f"v{version}"
        wiki_versioned_files = (
            "wiki/Home.md",
            "wiki/_Footer.md",
            "wiki/zh-Getting-Started.md",
            "wiki/en-Getting-Started.md",
        )
        for rel in wiki_versioned_files:
            txt = read_text(rel)
            expect(vtag in txt, f"{rel} does not mention {vtag}")

        # Verify README image links exist on disk
        for doc in ("README.md", "README.en.md"):
            txt = read_text(doc)
            for ref in sorted(set(re.findall(r'(?:src|srcset)="(assets/[^"]+)"', txt))):
                expect((ROOT / ref).is_file(), f"Broken README asset reference in {doc}: {ref}")

    return errors


def http_get_bytes(url: str, *, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mira-release-readiness"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def check_post_release(version: str) -> list[str]:
    errors: list[str] = []
    is_prerelease = "-" in version
    tag = f"v{version}"

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Live GitHub Release assets & SHA-256 parity
    rc, out = run_cmd(["gh", "release", "view", tag, "-R", REPO_SLUG, "--json", "tagName,isPrerelease,assets"])
    if rc != 0:
        errors.append(f"GitHub Release {tag} not found or inaccessible via gh:\n{out}")
        return errors

    rel_data = json.loads(out)
    expect(rel_data.get("tagName") == tag, f"Release tag mismatch: {rel_data.get('tagName')} != {tag}")
    expect(
        bool(rel_data.get("isPrerelease")) == is_prerelease,
        f"Release prerelease flag mismatch: {rel_data.get('isPrerelease')} != {is_prerelease}",
    )

    assets = {a["name"]: a.get("url", "") for a in rel_data.get("assets", [])}
    for req_asset in REQUIRED_RELEASE_ASSETS:
        expect(req_asset in assets, f"GitHub Release {tag} missing required asset: {req_asset}")

    manifest_sha: str | None = None
    if "mira-update.json" in assets and "SHA256SUMS.txt" in assets:
        try:
            manifest_raw = http_get_bytes(
                f"https://github.com/{REPO_SLUG}/releases/download/{tag}/mira-update.json"
            )
            manifest = json.loads(manifest_raw.decode("utf-8"))
            expect(
                str(manifest.get("version", "")).strip() == version,
                f"mira-update.json version '{manifest.get('version')}' != '{version}'",
            )
            manifest_sha = str(manifest.get("sha256", "")).strip().lower()
            expect(
                bool(re.fullmatch(r"[0-9a-f]{64}", manifest_sha)),
                f"Invalid sha256 in mira-update.json: {manifest_sha!r}",
            )

            sums_text = http_get_bytes(
                f"https://github.com/{REPO_SLUG}/releases/download/{tag}/SHA256SUMS.txt"
            ).decode("utf-8")
            expected_line = f"{manifest_sha}  Mira-macos-arm64.zip"
            expect(
                expected_line in sums_text.splitlines(),
                f"SHA256SUMS.txt missing expected entry '{expected_line}'",
            )
        except Exception as exc:
            errors.append(f"Failed verifying release manifest/checksums for {tag}: {exc}")

    # 2. GA-only Homebrew Tap Cask & live GitHub Wiki sync verification
    if not is_prerelease:
        try:
            cask_text = http_get_bytes(TAP_CASK_URL).decode("utf-8")
            m_ver = re.search(r'(?m)^\s*version\s+"([^"]+)"', cask_text)
            m_sha = re.search(r'(?m)^\s*sha256\s+"([^"]+)"', cask_text)
            cask_ver = m_ver.group(1) if m_ver else "MISSING"
            cask_sha = m_sha.group(1).lower() if m_sha else "MISSING"
            expect(
                cask_ver == version,
                f"Surfire/homebrew-tap Casks/mira.rb version '{cask_ver}' != '{version}'",
            )
            if manifest_sha:
                expect(
                    cask_sha == manifest_sha,
                    f"Surfire/homebrew-tap Casks/mira.rb sha256 '{cask_sha}' != '{manifest_sha}'",
                )
        except Exception as exc:
            errors.append(f"Failed checking Surfire/homebrew-tap Casks/mira.rb: {exc}")

        with tempfile.TemporaryDirectory(prefix="mira-wiki-check-") as tmp:
            wiki_dir = pathlib.Path(tmp) / "wiki"
            rc, out = run_cmd(["git", "clone", "--depth", "1", WIKI_REPO_URL, str(wiki_dir)])
            if rc != 0:
                errors.append(f"Failed cloning live GitHub Wiki ({WIKI_REPO_URL}): {out}")
            else:
                for local_page in sorted((ROOT / "wiki").glob("*.md")):
                    live_page = wiki_dir / local_page.name
                    if not live_page.is_file():
                        errors.append(f"Live GitHub Wiki missing page: {local_page.name}")
                    elif live_page.read_text(encoding="utf-8") != local_page.read_text(encoding="utf-8"):
                        errors.append(
                            f"Live GitHub Wiki page '{local_page.name}' is out of sync with repo wiki/{local_page.name} (run: sh scripts/sync-wiki.sh --push)"
                        )

    return errors


def run_self_test() -> int:
    notes = "## Unreleased / 未发布\n### Changes\n## v0.2.3\n"
    assert changelog_version_heading(notes, development=True) == "v0.2.3"
    assert changelog_version_heading(notes, development=False) == "Unreleased / 未发布"
    assert changelog_version_heading("## Unreleased / 未发布", development=True) == ""
    assert changelog_version_heading("## v0.2.4-rc.1", development=False) == "v0.2.4-rc.1"
    sample_mcp = '''
pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({ "name": "mira_status" }),
        json!({ "name": "mira_jobs" }),
    ]
}
fn is_known_tool(name: &str) -> bool { false }
'''
    assert parse_mcp_tool_names(sample_mcp) == ["mira_status", "mira_jobs"]

    good_skill = "2 multimodal tools: mira_status, mira_jobs\n" + "\n".join(
        f"mira {c}" for c in KEY_CLI_COMMANDS_IN_SKILL
    )
    assert check_skill_and_mcp_parity(skill_text=good_skill, mcp_text=sample_mcp, cli_mod_text="MiniMax-Music3") == []

    bad_skill = "1 multimodal tools: mira_status\nACE-Step\n"
    errs = check_skill_and_mcp_parity(skill_text=bad_skill, mcp_text=sample_mcp, cli_mod_text="MiniMax-Music3")
    assert any("mira_jobs" in e for e in errs), f"Expected missing mira_jobs error, got {errs}"
    assert any("claims '1 multimodal tools'" in e for e in errs), f"Expected tool count mismatch, got {errs}"
    assert any("ACE-Step" in e for e in errs), f"Expected ACE-Step error, got {errs}"

    assert parse_build_script_fallback_version('  VERSION="0.2.2"\n') == "0.2.2"

    # Workflow permissions policy positive & negative fixtures
    good_ci = "name: CI\non: [push]\npermissions:\n  contents: read\njobs:\n  verify:\n    runs-on: macos-15\n    steps: []\n"
    good_rel = (
        "name: Release\non: [push]\npermissions:\n  contents: read\njobs:\n"
        "  build-macos:\n    runs-on: macos-15\n    steps: []\n"
        "  publish:\n    permissions:\n      contents: write\n    runs-on: ubuntu-latest\n    steps: []\n"
    )
    assert check_workflow_permissions(workflow_texts={"ci.yml": good_ci, "release.yml": good_rel}) == []

    missing_perms = "name: CI\non: [push]\njobs:\n  verify:\n    runs-on: macos-15\n    steps: []\n"
    missing_errs = check_workflow_top_level_permissions("ci.yml", missing_perms)
    assert any("missing explicit top-level 'permissions:'" in e for e in missing_errs), missing_errs

    top_write = "name: Release\non: [push]\npermissions:\n  contents: write\njobs:\n  build-macos:\n    runs-on: macos-15\n    steps: []\n"
    top_write_errs = check_workflow_top_level_permissions("release.yml", top_write)
    assert any("not read-only" in e for e in top_write_errs), top_write_errs

    write_all = "name: Bad\non: [push]\npermissions: write-all\njobs:\n  verify:\n    runs-on: ubuntu-latest\n"
    write_all_errs = check_workflow_top_level_permissions("bad.yml", write_all)
    assert any("write-all" in e for e in write_all_errs), write_all_errs

    bad_build_rel = good_rel.replace(
        "  build-macos:\n    runs-on: macos-15\n",
        "  build-macos:\n    permissions:\n      contents: write\n    runs-on: macos-15\n",
    )
    build_write_errs = check_workflow_permissions(workflow_texts={"release.yml": bad_build_rel})
    assert any("build-macos job must not request write permissions" in e for e in build_write_errs), build_write_errs

    print("OK: check-release-readiness.py self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Mira release readiness and post-release sync.")
    parser.add_argument("--version", help="Expected semantic version (defaults to Cargo.toml package version)")
    parser.add_argument(
        "--post-release",
        action="store_true",
        help="Also verify live GitHub Release assets, SHA-256 parity, Homebrew tap cask, and live GitHub Wiki sync",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic unit self-tests for parser and parity checks",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    version = args.version or parse_cargo_pkg_version("Cargo.toml")
    if not SEMVER_RE.match(version):
        print(f"ERROR: invalid semantic version '{version}'", file=sys.stderr)
        return 2

    mode = "prerelease" if "-" in version else "GA"
    development = not args.version and not args.post_release
    if development:
        mode = "development"
    errors = check_preflight(version, development=development)
    if args.post_release:
        errors.extend(check_post_release(version))

    if errors:
        print(f"FAIL: Mira release readiness check ({version}, {mode}) found {len(errors)} issue(s):", file=sys.stderr)
        for idx, err in enumerate(errors, 1):
            print(f"  {idx}. {err}", file=sys.stderr)
        return 1

    scope = "preflight + post-release" if args.post_release else "preflight"
    print(f"OK: Mira release readiness check passed ({version}, {mode}, {scope}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
