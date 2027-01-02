#!/usr/bin/env python3
"""Verify via GitHub API whether the exact Git tree already passed Mira CI or local macOS attestation.

Used by:
- `.github/workflows/ci.yml` (`ci-scope` / `check-local-macos`): path-scopes `pull_request`
  and `push` to `refs/heads/main`, skips redundant cloud `macos` runner on `pull_request`
  when the repository owner posted a valid `mira/local-macos-verified` Commit Status
  matching the exact checked-out merge tree (`HEAD^{tree}`), and deduplicates `linux` /
  `macos` jobs on `push` to `refs/heads/main` when the identical Git tree already passed
  required CI steps on a merged PR head.
- `.github/workflows/release.yml` (`verify-release-ci`): skips duplicate fmt/clippy/test/swift/asr
  gates when the exact commit tree already passed CI `verify-scripts`, `linux`, and `macos`
  (or a valid owner `mira/local-macos-verified` Commit Status for `macos`).

Fails safe / fail-closed: on any API/network error, missing token, untrusted creator,
tree mismatch, or ambiguous state, it runs full cloud CI / release verification gates.

Usage:
  python3 -B scripts/check-verified-ci.py --self-test
  python3 -B scripts/check-verified-ci.py check-local-macos \\
    --repo Surfire/Mira \\
    --event-name pull_request \\
    --head-sha "$PR_HEAD_SHA" \\
    --force-cloud-macos false
  python3 -B scripts/check-verified-ci.py verify-release-ci \\
    --repo Surfire/Mira \\
    --sha "$(git rev-parse HEAD)" \\
    --require "linux=Step A|Step B" \\
    --require "macos=Step C|Step D" \\
    --force-full false
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

ApiGetter = Callable[[str, str], object]

LOCAL_MACOS_STATUS_CONTEXT = "mira/local-macos-verified"
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
ZERO_SHA = "0" * 40

DEFAULT_LINUX_STEPS = [
    "Test the ASR worker",
    "Verify Rust formatting, lints, and tests",
]
DEFAULT_MACOS_STEPS = [
    "Verify macOS Rust compilation",
    "Run macOS SwiftUI client tests",
]


def write_outputs(path: str | None, values: dict[str, str]) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            for k, v in values.items():
                fh.write(f"{k}={v}\n")
    for k, v in values.items():
        print(f"{k}={v}")


def gh_api_json(endpoint: str, token: str) -> object:
    api_base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    url = f"{api_base}/{endpoint.lstrip('/')}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "mira-ci-helper",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_job_requirements(specs: list[str]) -> list[tuple[str, list[str]]]:
    parsed: list[tuple[str, list[str]]] = []
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"invalid --require spec (expected 'job=step1|step2'): {raw!r}")
        job_name, steps_raw = raw.split("=", 1)
        job_name = job_name.strip()
        steps = [s.strip() for s in steps_raw.split("|") if s.strip()]
        if not job_name or not steps:
            raise ValueError(f"invalid --require spec (empty job or steps): {raw!r}")
        parsed.append((job_name, steps))
    return parsed


def job_passed_steps(
    repo: str,
    sha: str,
    job_name: str,
    required_steps: list[str],
    token: str,
    *,
    api_get: ApiGetter = gh_api_json,
) -> int | None:
    encoded_job = urllib.parse.quote(job_name, safe="")
    checks_data = api_get(
        f"repos/{repo}/commits/{sha}/check-runs?check_name={encoded_job}&per_page=20",
        token,
    )
    if not isinstance(checks_data, dict):
        return None
    for run in checks_data.get("check_runs", []):
        if not isinstance(run, dict):
            continue
        if run.get("name") != job_name:
            continue
        if run.get("status") != "completed" or run.get("conclusion") != "success":
            continue
        job_id = run.get("id")
        if not isinstance(job_id, int):
            continue
        job_data = api_get(f"repos/{repo}/actions/jobs/{job_id}", token)
        if not isinstance(job_data, dict):
            continue
        step_status = {
            s.get("name"): (s.get("status"), s.get("conclusion"))
            for s in job_data.get("steps", [])
            if isinstance(s, dict)
        }
        if all(step_status.get(req) == ("completed", "success") for req in required_steps):
            return job_id
    return None


def find_tree_equivalent_commits(
    repo: str,
    sha: str,
    local_tree: str,
    token: str,
    *,
    api_get: ApiGetter = gh_api_json,
) -> list[str]:
    candidates: list[str] = [sha]
    try:
        pulls = api_get(f"repos/{repo}/commits/{sha}/pulls", token)
        if isinstance(pulls, list):
            for pr in pulls:
                if not isinstance(pr, dict):
                    continue
                if pr.get("merge_commit_sha") != sha:
                    continue
                base = pr.get("base") or {}
                head = pr.get("head") or {}
                head_sha = head.get("sha")
                if base.get("ref") != "main" or not head_sha:
                    continue
                head_commit = api_get(f"repos/{repo}/git/commits/{head_sha}", token)
                head_tree = (
                    (head_commit.get("tree") or {}).get("sha")
                    if isinstance(head_commit, dict)
                    else None
                )
                if head_tree == local_tree and head_sha not in candidates:
                    candidates.append(head_sha)
    except Exception as exc:
        print(f"Warning: could not query associated PRs for {sha}: {exc}", file=sys.stderr)
    return candidates


find_candidate_shas = find_tree_equivalent_commits


def _normalize_repo_path(path: str) -> str:
    p = path.strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def classify_changed_paths(paths: list[str]) -> tuple[bool, bool, bool, str]:
    """Classify changed repo-relative paths into (run_scripts, run_linux, run_macos, reason).

    Fail-closed: empty input or any unrecognized path enables all jobs.
    `run_scripts` is always True so fast static/i18n/sanitization checks always run.
    """
    normalized = [_normalize_repo_path(p) for p in paths if p and p.strip()]
    normalized = [p for p in normalized if p]
    if not normalized:
        return True, True, True, "No changed paths detected; running all CI jobs (fail-closed)."

    run_scripts = True
    run_linux = False
    run_macos = False
    unknown_paths: list[str] = []

    for path in normalized:
        # Full-scope triggers: CI workflow, Cargo/Rust toolchain, shared Rust core & integration tests.
        if (
            path == ".github/workflows/ci.yml"
            or path.startswith(".cargo/")
            or path in ("rust-toolchain", "rust-toolchain.toml", "Cargo.toml", "Cargo.lock", "build.rs")
            or path.startswith("src/")
            or path.startswith("tests/")
        ):
            run_linux = True
            run_macos = True
            continue

        # macOS SwiftUI / Widget client only.
        if path.startswith("macos/"):
            run_macos = True
            continue

        # Embedded web/locales/skills/workers/config and ASR worker test run in Linux CI
        # (macOS CI only runs `cargo check` + `swift test`, not `build-macos-app.sh`).
        if (
            path.startswith("workers/")
            or path.startswith("web/")
            or path.startswith("locales/")
            or path.startswith("skills/")
            or path in ("mira.example.toml", "scripts/test-asr-worker.py")
        ):
            run_linux = True
            continue

        # Docs, site, wiki, markdown, static assets, non-ASR scripts, and other .github files.
        if (
            path.startswith("docs/")
            or path.startswith("wiki/")
            or path.startswith("site/")
            or path.startswith("assets/")
            or path.startswith("scripts/")
            or path.startswith(".github/")
            or path.endswith(".md")
            or path.startswith("LICENSE")
            or path in (".gitignore", ".editorconfig")
        ):
            continue

        # Unknown path: fail closed to full CI.
        run_linux = True
        run_macos = True
        unknown_paths.append(path)

    if unknown_paths:
        sample = ", ".join(unknown_paths[:3])
        return (
            run_scripts,
            True,
            True,
            f"Unrecognized changed path(s) ({sample}); running all CI jobs (fail-closed).",
        )

    parts = [f"run_scripts={run_scripts}", f"run_linux={run_linux}", f"run_macos={run_macos}"]
    return (
        run_scripts,
        run_linux,
        run_macos,
        f"Path-scoped {len(normalized)} changed file(s) -> {', '.join(parts)}.",
    )


def get_changed_paths(
    event_name: str,
    base_sha: str,
    head_sha: str,
    *,
    cwd: str | None = None,
) -> list[str] | None:
    """Resolve changed file paths for pull_request or push events.

    Returns None on workflow_dispatch, missing/zero base SHA, or git diff error (fail-closed).
    """
    if event_name not in ("pull_request", "push"):
        return None
    base = (base_sha or "").strip()
    head = (head_sha or "").strip()
    if not base or not head or base == ZERO_SHA or head == ZERO_SHA:
        return None
    if not SHA40_RE.fullmatch(base) or not SHA40_RE.fullmatch(head):
        return None

    diff_range = f"{base}...{head}" if event_name == "pull_request" else f"{base}..{head}"
    repo_root = cwd or str(pathlib.Path(__file__).resolve().parents[1])
    try:
        out = subprocess.check_output(
            ["git", "diff", "--name-only", diff_range],
            cwd=repo_root,
            text=True,
            stderr=subprocess.PIPE,
        )
    except Exception as exc:
        print(f"Warning: git diff --name-only {diff_range} failed ({exc}); failing closed.", file=sys.stderr)
        return None

    lines = [line.strip() for line in out.splitlines() if line.strip()]
    return lines if lines else None


def decide_ci_scope(
    repo: str,
    event_name: str,
    ref: str,
    head_sha: str,
    local_tree: str,
    token: str,
    *,
    pr_head_sha: str = "",
    force_cloud_macos: bool = False,
    changed_paths: list[str] | None = None,
    linux_steps: list[str] | None = None,
    macos_steps: list[str] | None = None,
    api_get: ApiGetter = gh_api_json,
) -> tuple[dict[str, str], str]:
    """Compute CI job enablement (run_scripts, run_linux, run_macos) with fail-closed dedup."""
    if event_name == "workflow_dispatch":
        return (
            {
                "run_scripts": "true",
                "run_linux": "true",
                "run_macos": "true",
                "local_macos_attested": "false",
            },
            "workflow_dispatch requested; running all CI jobs.",
        )

    reasons: list[str] = []
    if changed_paths is None:
        run_scripts, run_linux, run_macos = True, True, True
        reasons.append("Changed paths unavailable; running all CI jobs (fail-closed).")
    else:
        run_scripts, run_linux, run_macos, path_reason = classify_changed_paths(changed_paths)
        reasons.append(path_reason)

    local_macos_attested = False

    if event_name == "pull_request" and run_macos:
        keep_macos, mac_reason = decide_local_macos_ci(
            repo,
            event_name,
            pr_head_sha or head_sha,
            local_tree,
            token,
            force_cloud_macos=force_cloud_macos,
            api_get=api_get,
        )
        run_macos = keep_macos
        local_macos_attested = not keep_macos
        reasons.append(mac_reason)

    if (
        event_name == "push"
        and ref == "refs/heads/main"
        and (run_linux or run_macos)
        and token
        and repo
        and SHA40_RE.fullmatch(head_sha or "")
        and SHA40_RE.fullmatch(local_tree or "")
    ):
        req_linux = linux_steps if linux_steps is not None else list(DEFAULT_LINUX_STEPS)
        req_macos = macos_steps if macos_steps is not None else list(DEFAULT_MACOS_STEPS)
        candidates = find_candidate_shas(repo, head_sha, local_tree, token, api_get=api_get)

        if run_linux and req_linux:
            for cand in candidates:
                try:
                    job_id = job_passed_steps(
                        repo, cand, "linux", req_linux, token, api_get=api_get
                    )
                    if job_id is not None:
                        run_linux = False
                        reasons.append(
                            f"Skipping linux on push/main: tree {local_tree[:12]} already passed "
                            f"linux#{job_id}@{cand[:12]}."
                        )
                        break
                except Exception as exc:
                    print(
                        f"Warning: push/main linux check lookup failed at {cand[:12]}: {exc}",
                        file=sys.stderr,
                    )

        if run_macos and req_macos:
            matched_macos = False
            for cand in candidates:
                try:
                    job_id = job_passed_steps(
                        repo, cand, "macos", req_macos, token, api_get=api_get
                    )
                    if job_id is not None:
                        run_macos = False
                        matched_macos = True
                        reasons.append(
                            f"Skipping macos on push/main: tree {local_tree[:12]} already passed "
                            f"macos#{job_id}@{cand[:12]}."
                        )
                        break
                except Exception as exc:
                    print(
                        f"Warning: push/main macos check lookup failed at {cand[:12]}: {exc}",
                        file=sys.stderr,
                    )
            if not matched_macos:
                for cand in candidates:
                    ok, detail = check_local_macos_attestation(
                        repo, cand, local_tree, token, api_get=api_get
                    )
                    if ok:
                        run_macos = False
                        local_macos_attested = True
                        reasons.append(
                            f"Skipping macos on push/main: {detail} (same tree {local_tree[:12]})."
                        )
                        break

    outputs = {
        "run_scripts": "true" if run_scripts else "false",
        "run_linux": "true" if run_linux else "false",
        "run_macos": "true" if run_macos else "false",
        "local_macos_attested": "true" if local_macos_attested else "false",
    }
    return outputs, " ".join(reasons)


def parse_repo_owner(repo: str) -> str | None:
    if not isinstance(repo, str) or repo.count("/") != 1:
        return None
    owner, name = repo.split("/", 1)
    if not owner or not name or any(ch.isspace() for ch in repo):
        return None
    return owner


def extract_tree_sha(description: object) -> str | None:
    if not isinstance(description, str):
        return None
    tree_tokens = [tok for tok in description.split() if tok.startswith("tree=")]
    if len(tree_tokens) != 1:
        return None
    candidate = tree_tokens[0][len("tree=") :]
    return candidate if SHA40_RE.fullmatch(candidate) else None


def check_local_macos_attestation(
    repo: str,
    commit_sha: str,
    expected_tree: str,
    token: str,
    *,
    context: str = LOCAL_MACOS_STATUS_CONTEXT,
    api_get: ApiGetter = gh_api_json,
) -> tuple[bool, str]:
    repo_owner = parse_repo_owner(repo)
    if not repo_owner:
        return False, f"Invalid repository slug {repo!r}"
    if not isinstance(commit_sha, str) or not SHA40_RE.fullmatch(commit_sha):
        return False, f"Invalid commit SHA {commit_sha!r}"
    if not isinstance(expected_tree, str) or not SHA40_RE.fullmatch(expected_tree):
        return False, f"Invalid expected Git tree SHA {expected_tree!r}"

    try:
        statuses = api_get(f"repos/{repo}/commits/{commit_sha}/statuses?per_page=100", token)
    except Exception as exc:
        return False, f"Commit status API lookup failed for {commit_sha[:12]}: {exc}"

    if not isinstance(statuses, list):
        return False, f"Unexpected commit statuses payload type for {commit_sha[:12]}"

    newest = None
    for entry in statuses:
        if isinstance(entry, dict) and entry.get("context") == context:
            newest = entry
            break

    if newest is None:
        return False, f"No '{context}' commit status found on {commit_sha[:12]}"

    state = newest.get("state")
    if state != "success":
        return False, f"Newest '{context}' status on {commit_sha[:12]} has state {state!r} (expected 'success')"

    creator = newest.get("creator")
    if not isinstance(creator, dict):
        return False, f"Newest '{context}' status on {commit_sha[:12]} is missing creator metadata"

    creator_login = creator.get("login")
    creator_type = creator.get("type")
    if (
        not isinstance(creator_login, str)
        or not creator_login
        or creator_login.lower() != repo_owner.lower()
        or creator_type != "User"
    ):
        return (
            False,
            f"Untrusted '{context}' creator login={creator_login!r} type={creator_type!r} "
            f"(expected owner={repo_owner!r} type='User')",
        )

    attested_tree = extract_tree_sha(newest.get("description"))
    if attested_tree is None:
        return (
            False,
            f"Newest '{context}' status on {commit_sha[:12]} missing valid 'tree=<40-hex>' token",
        )

    if attested_tree != expected_tree:
        return (
            False,
            f"Attested tree {attested_tree[:12]} != checked-out tree {expected_tree[:12]} "
            "(stale PR base or tree mismatch)",
        )

    return (
        True,
        f"Verified owner '{creator_login}' '{context}' status on {commit_sha[:12]} "
        f"matching tree {expected_tree[:12]}",
    )


def decide_local_macos_ci(
    repo: str,
    event_name: str,
    head_sha: str,
    local_tree: str,
    token: str,
    *,
    force_cloud_macos: bool = False,
    api_get: ApiGetter = gh_api_json,
) -> tuple[bool, str]:
    """Return (run_macos, reason). Fails closed (run_macos=True) on any mismatch or error."""
    if event_name != "pull_request":
        return True, f"Event {event_name!r} is not 'pull_request'; running cloud macOS CI."
    if force_cloud_macos:
        return True, "PR carries 'force-cloud-macos' label; running cloud macOS CI."
    if not token:
        return True, "Missing GITHUB_TOKEN; running cloud macOS CI."
    if not repo or not head_sha:
        return True, "Missing repository or PR head SHA; running cloud macOS CI."

    ok, detail = check_local_macos_attestation(
        repo, head_sha, local_tree, token, api_get=api_get
    )
    if ok:
        return False, f"{detail}; skipping redundant cloud macOS CI on pull_request."
    return True, f"{detail}; running cloud macOS CI."


def verify_all_jobs(
    repo: str,
    sha: str,
    local_tree: str,
    requirements: list[tuple[str, list[str]]],
    token: str,
    *,
    api_get: ApiGetter = gh_api_json,
) -> tuple[bool, str]:
    if not requirements:
        return False, "No required jobs specified; running full verification gates."

    candidates = find_tree_equivalent_commits(repo, sha, local_tree, token, api_get=api_get)
    matched: list[str] = []

    for job_name, required_steps in requirements:
        found_label: str | None = None
        for cand in candidates:
            try:
                job_id = job_passed_steps(
                    repo, cand, job_name, required_steps, token, api_get=api_get
                )
                if job_id is not None:
                    found_label = f"{job_name}#{job_id}@{cand[:12]}"
                    break
            except Exception as exc:
                print(
                    f"Warning: check lookup failed for job '{job_name}' at {cand[:12]}: {exc}",
                    file=sys.stderr,
                )
        if found_label is None and job_name == "macos":
            for cand in candidates:
                ok, detail = check_local_macos_attestation(
                    repo, cand, local_tree, token, api_get=api_get
                )
                if ok:
                    found_label = f"macos:local-status@{cand[:12]}"
                    break
                print(
                    f"Info: local macOS attestation not satisfied at {cand[:12]}: {detail}",
                    file=sys.stderr,
                )
        if found_label is None:
            return (
                False,
                f"No verified CI job '{job_name}' with required steps {required_steps} "
                f"found for tree {local_tree[:12]}; running full verification gates.",
            )
        matched.append(found_label)

    return (
        True,
        f"Exact Git tree {local_tree[:12]} already passed all required CI jobs "
        f"({', '.join(matched)}); skipping duplicate fmt/clippy/test/swift/asr gates.",
    )


def cmd_ci_scope(args: argparse.Namespace) -> int:
    event_name = (args.event_name or "").strip()
    ref = (args.ref or "").strip()
    base_sha = (args.base_sha or "").strip()
    head_sha = (args.head_sha or "").strip()
    pr_head_sha = (args.pr_head_sha or "").strip()
    force_cloud = str(args.force_cloud_macos).lower() in ("1", "true", "yes")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""

    local_tree = (args.tree or "").strip()
    if not local_tree:
        try:
            local_tree = subprocess.check_output(
                ["git", "rev-parse", "HEAD^{tree}"],
                cwd=str(pathlib.Path(__file__).resolve().parents[1]),
                text=True,
            ).strip()
        except Exception as exc:
            print(
                f"Warning: could not resolve checked-out Git tree HEAD^{{tree}} ({exc}).",
                file=sys.stderr,
            )
            local_tree = ""

    changed_paths = get_changed_paths(event_name, base_sha, head_sha)
    linux_steps = [s.strip() for s in (args.linux_steps or "").split("|") if s.strip()] or list(DEFAULT_LINUX_STEPS)
    macos_steps = [s.strip() for s in (args.macos_steps or "").split("|") if s.strip()] or list(DEFAULT_MACOS_STEPS)

    outputs, reason = decide_ci_scope(
        args.repo,
        event_name,
        ref,
        head_sha,
        local_tree,
        token,
        pr_head_sha=pr_head_sha,
        force_cloud_macos=force_cloud,
        changed_paths=changed_paths,
        linux_steps=linux_steps,
        macos_steps=macos_steps,
    )
    print(reason, file=sys.stderr)
    write_outputs(args.github_output, outputs)
    return 0


def cmd_check_local_macos(args: argparse.Namespace) -> int:
    def emit(run_macos: bool, reason: str) -> int:
        print(reason, file=sys.stderr)
        write_outputs(
            args.github_output,
            {
                "run_macos": "true" if run_macos else "false",
                "local_macos_attested": "false" if run_macos else "true",
            },
        )
        return 0

    event_name = (args.event_name or "").strip()
    force_cloud = str(args.force_cloud_macos).lower() in ("1", "true", "yes")
    if event_name != "pull_request":
        return emit(True, f"Event {event_name!r} is not 'pull_request'; running cloud macOS CI.")
    if force_cloud:
        return emit(True, "PR carries 'force-cloud-macos' label; running cloud macOS CI.")

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token or not args.repo or not args.head_sha:
        return emit(True, "Missing GITHUB_TOKEN/repo/head_sha; running cloud macOS CI.")

    local_tree = (args.tree or "").strip()
    if not local_tree:
        try:
            local_tree = subprocess.check_output(
                ["git", "rev-parse", "HEAD^{tree}"],
                cwd=str(pathlib.Path(__file__).resolve().parents[1]),
                text=True,
            ).strip()
        except Exception as exc:
            return emit(
                True,
                f"Could not resolve checked-out Git tree HEAD^{{tree}} ({exc}); running cloud macOS CI.",
            )

    run_macos, reason = decide_local_macos_ci(
        args.repo,
        event_name,
        args.head_sha,
        local_tree,
        token,
        force_cloud_macos=force_cloud,
    )
    return emit(run_macos, reason)


def cmd_verify_release_ci(args: argparse.Namespace) -> int:
    def emit(skip: bool, reason: str) -> int:
        print(reason, file=sys.stderr)
        write_outputs(args.github_output, {"skip_tests": "true" if skip else "false"})
        return 0

    if str(args.force_full).lower() in ("1", "true", "yes"):
        return emit(False, "force_full_checks requested; running full verification gates.")

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token or not args.repo or not args.sha:
        return emit(False, "Missing GITHUB_TOKEN/repo/sha; running full verification gates.")

    try:
        requirements = parse_job_requirements(args.require or [])
    except ValueError as exc:
        return emit(False, f"{exc}; running full verification gates.")

    if not requirements:
        return emit(False, "No --require specs provided; running full verification gates.")

    try:
        local_tree = subprocess.check_output(
            ["git", "rev-parse", f"{args.sha}^{{tree}}"],
            cwd=str(pathlib.Path(__file__).resolve().parents[1]),
            text=True,
        ).strip()
    except Exception as exc:
        return emit(
            False,
            f"Could not resolve local Git tree for {args.sha} ({exc}); running full gates.",
        )

    skip, reason = verify_all_jobs(args.repo, args.sha, local_tree, requirements, token)
    return emit(skip, reason)


def run_self_test() -> int:
    # 1. Spec parsing
    reqs = parse_job_requirements(["linux=Step A|Step B", "macos=Step C"])
    assert reqs == [("linux", ["Step A", "Step B"]), ("macos", ["Step C"])]
    for bad in ("linux", "linux=", "=Step A", "linux=|||"):
        try:
            parse_job_requirements([bad])
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    # 2. Both linux and macos passed on exact commit SHA -> skip_tests=True
    def fake_api_all_pass(endpoint: str, _token: str) -> object:
        if endpoint.endswith("/pulls"):
            return []
        if "check_name=linux" in endpoint:
            return {"check_runs": [{"id": 101, "name": "linux", "status": "completed", "conclusion": "success"}]}
        if "check_name=macos" in endpoint:
            return {"check_runs": [{"id": 102, "name": "macos", "status": "completed", "conclusion": "success"}]}
        if endpoint.endswith("/actions/jobs/101"):
            return {
                "steps": [
                    {"name": "Step A", "status": "completed", "conclusion": "success"},
                    {"name": "Step B", "status": "completed", "conclusion": "success"},
                ]
            }
        if endpoint.endswith("/actions/jobs/102"):
            return {
                "steps": [
                    {"name": "Step C", "status": "completed", "conclusion": "success"},
                ]
            }
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    ok, msg = verify_all_jobs("Surfire/Mira", "aaaa1111", "tree9999", reqs, "tok", api_get=fake_api_all_pass)
    assert ok, f"Expected skip=True, got False: {msg}"
    assert "linux#101@aaaa1111" in msg and "macos#102@aaaa1111" in msg

    # 3. Missing one required step in linux -> skip_tests=False
    def fake_api_missing_step(endpoint: str, _token: str) -> object:
        if endpoint.endswith("/actions/jobs/101"):
            return {
                "steps": [
                    {"name": "Step A", "status": "completed", "conclusion": "success"},
                    {"name": "Step B", "status": "completed", "conclusion": "skipped"},
                ]
            }
        return fake_api_all_pass(endpoint, _token)

    ok, _ = verify_all_jobs("Surfire/Mira", "aaaa1111", "tree9999", reqs, "tok", api_get=fake_api_missing_step)
    assert not ok, "Expected skip=False when a required step was skipped"

    # 4. macos job failed -> skip_tests=False
    def fake_api_macos_fail(endpoint: str, _token: str) -> object:
        if "check_name=macos" in endpoint:
            return {"check_runs": [{"id": 102, "name": "macos", "status": "completed", "conclusion": "failure"}]}
        return fake_api_all_pass(endpoint, _token)

    ok, _ = verify_all_jobs("Surfire/Mira", "aaaa1111", "tree9999", reqs, "tok", api_get=fake_api_macos_fail)
    assert not ok, "Expected skip=False when macos job failed"

    # 5. Merge commit has no check runs, but PR head with identical tree SHA passed -> skip_tests=True
    def fake_api_pr_head(endpoint: str, _token: str) -> object:
        if endpoint == "repos/Surfire/Mira/commits/merge222/pulls":
            return [
                {
                    "merge_commit_sha": "merge222",
                    "base": {"ref": "main"},
                    "head": {"sha": "head3333"},
                }
            ]
        if endpoint == "repos/Surfire/Mira/git/commits/head3333":
            return {"tree": {"sha": "tree9999"}}
        if "/commits/merge222/check-runs" in endpoint:
            return {"check_runs": []}
        if "/commits/head3333/check-runs" in endpoint:
            return fake_api_all_pass(endpoint.replace("head3333", "aaaa1111"), _token)
        return fake_api_all_pass(endpoint, _token)

    ok, msg = verify_all_jobs("Surfire/Mira", "merge222", "tree9999", reqs, "tok", api_get=fake_api_pr_head)
    assert ok, f"Expected skip=True via matching PR head tree, got False: {msg}"
    assert "head3333" in msg

    # 6. PR head with mismatched tree SHA -> skip_tests=False
    def fake_api_pr_tree_mismatch(endpoint: str, _token: str) -> object:
        if endpoint == "repos/Surfire/Mira/git/commits/head3333":
            return {"tree": {"sha": "different_tree"}}
        return fake_api_pr_head(endpoint, _token)

    ok, _ = verify_all_jobs("Surfire/Mira", "merge222", "tree9999", reqs, "tok", api_get=fake_api_pr_tree_mismatch)
    assert not ok, "Expected skip=False when PR head tree SHA differs"

    # 7. API error fails safe -> skip_tests=False
    def fake_api_error(_endpoint: str, _token: str) -> object:
        raise urllib.error.URLError("simulated network error")

    ok, _ = verify_all_jobs("Surfire/Mira", "aaaa1111", "tree9999", reqs, "tok", api_get=fake_api_error)
    assert not ok, "Expected fail-safe skip=False on API error"

    # 8. Local macOS attestation tree token parsing
    tree_a = "a" * 40
    tree_b = "b" * 40
    head_sha = "1" * 40
    merge_sha = "2" * 40
    assert extract_tree_sha(f"tree={tree_a} arch=arm64 macOS=15.4 42s") == tree_a
    assert extract_tree_sha(f"arch=arm64 tree={tree_a}") == tree_a
    assert extract_tree_sha(f"tree={tree_a[:39]} arch=arm64") is None
    assert extract_tree_sha(f"tree={tree_a.upper()} arch=arm64") is None
    assert extract_tree_sha(f"notree={tree_a} arch=arm64") is None
    assert extract_tree_sha(f"tree={tree_a} tree={tree_b}") is None
    assert extract_tree_sha(None) is None

    def make_status(
        *,
        state: str = "success",
        context: str = LOCAL_MACOS_STATUS_CONTEXT,
        login: str = "Surfire",
        creator_type: str = "User",
        description: str | None = None,
    ) -> dict[str, object]:
        return {
            "state": state,
            "context": context,
            "description": description
            if description is not None
            else f"tree={tree_a} arch=arm64 macOS=15.4 38s",
            "creator": {"login": login, "type": creator_type},
        }

    # 9. Valid owner User status on pull_request with exact tree -> skip cloud macOS (run_macos=False)
    def fake_statuses_valid(endpoint: str, _token: str) -> object:
        assert endpoint == f"repos/Surfire/Mira/commits/{head_sha}/statuses?per_page=100"
        return [
            make_status(context="other/context", state="failure"),
            make_status(login="surfire"),  # case-insensitive owner match
            make_status(state="failure"),  # older failure must not override newest success
        ]

    run_macos, msg = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=fake_statuses_valid
    )
    assert not run_macos, f"Expected run_macos=False for valid owner attestation, got True: {msg}"

    # 10. Newest matching status is failure while older is success -> fail closed (run_macos=True)
    def fake_statuses_newest_failed(_endpoint: str, _token: str) -> object:
        return [make_status(state="failure"), make_status(state="success")]

    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=fake_statuses_newest_failed
    )
    assert run_macos, "Expected run_macos=True when newest local-macos status is failure"

    # 11. Untrusted creator (non-owner login) -> fail closed (run_macos=True)
    def fake_statuses_wrong_owner(_endpoint: str, _token: str) -> object:
        return [make_status(login="external-forker")]

    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=fake_statuses_wrong_owner
    )
    assert run_macos, "Expected run_macos=True for non-owner creator"

    # 12. Non-User creator type (Bot / Organization) -> fail closed (run_macos=True)
    for bad_type in ("Bot", "Organization", ""):
        def fake_statuses_bad_type(_endpoint: str, _token: str, t: str = bad_type) -> object:
            return [make_status(creator_type=t)]

        run_macos, _ = decide_local_macos_ci(
            "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=fake_statuses_bad_type
        )
        assert run_macos, f"Expected run_macos=True for creator.type={bad_type!r}"

    # 13. Stale PR base (tree mismatch) -> fail closed (run_macos=True)
    def fake_statuses_tree_mismatch(_endpoint: str, _token: str) -> object:
        return [make_status(description=f"tree={tree_b} arch=arm64 macOS=15.4 38s")]

    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=fake_statuses_tree_mismatch
    )
    assert run_macos, "Expected run_macos=True when attested tree differs from checked-out merge tree"

    # 14. force-cloud-macos label forces cloud macOS even with valid attestation
    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira",
        "pull_request",
        head_sha,
        tree_a,
        "tok",
        force_cloud_macos=True,
        api_get=fake_statuses_valid,
    )
    assert run_macos, "Expected run_macos=True when force-cloud-macos label is set"

    # 15. push to main and workflow_dispatch NEVER skip cloud macOS
    for non_pr_event in ("push", "workflow_dispatch", "schedule"):
        run_macos, _ = decide_local_macos_ci(
            "Surfire/Mira",
            non_pr_event,
            head_sha,
            tree_a,
            "tok",
            api_get=fake_statuses_valid,
        )
        assert run_macos, f"Expected run_macos=True for event {non_pr_event!r}"

    # 16. API error / malformed payload / missing token fail closed (run_macos=True)
    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=fake_api_error
    )
    assert run_macos, "Expected run_macos=True on API error"
    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "tok", api_get=lambda _e, _t: {"bad": True}
    )
    assert run_macos, "Expected run_macos=True on non-list statuses payload"
    run_macos, _ = decide_local_macos_ci(
        "Surfire/Mira", "pull_request", head_sha, tree_a, "", api_get=fake_statuses_valid
    )
    assert run_macos, "Expected run_macos=True when GITHUB_TOKEN is missing"

    # 17. verify-release-ci accepts valid Owner local macOS status when linux CI passed (direct SHA & PR head)
    def fake_release_with_local_macos(endpoint: str, _token: str) -> object:
        if endpoint == f"repos/Surfire/Mira/commits/{merge_sha}/pulls":
            return [
                {
                    "merge_commit_sha": merge_sha,
                    "base": {"ref": "main"},
                    "head": {"sha": head_sha},
                }
            ]
        if endpoint == f"repos/Surfire/Mira/git/commits/{head_sha}":
            return {"tree": {"sha": tree_a}}
        if f"/commits/{merge_sha}/check-runs" in endpoint:
            if "check_name=linux" in endpoint:
                return {"check_runs": [{"id": 101, "name": "linux", "status": "completed", "conclusion": "success"}]}
            return {"check_runs": []}
        if f"/commits/{head_sha}/check-runs" in endpoint:
            return {"check_runs": []}
        if endpoint == f"repos/Surfire/Mira/commits/{merge_sha}/statuses?per_page=100":
            return []
        if endpoint == f"repos/Surfire/Mira/commits/{head_sha}/statuses?per_page=100":
            return [make_status()]
        if endpoint.endswith("/actions/jobs/101"):
            return {
                "steps": [
                    {"name": "Step A", "status": "completed", "conclusion": "success"},
                    {"name": "Step B", "status": "completed", "conclusion": "success"},
                ]
            }
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    ok, msg = verify_all_jobs(
        "Surfire/Mira", merge_sha, tree_a, reqs, "tok", api_get=fake_release_with_local_macos
    )
    assert ok, f"Expected release skip=True via local macOS attestation, got False: {msg}"
    assert f"macos:local-status@{head_sha[:12]}" in msg

    # 18. verify-release-ci rejects untrusted local macOS status and never substitutes for linux
    def fake_release_untrusted_local(endpoint: str, _token: str) -> object:
        if endpoint == f"repos/Surfire/Mira/commits/{head_sha}/statuses?per_page=100":
            return [make_status(login="other-user")]
        return fake_release_with_local_macos(endpoint, _token)

    ok, _ = verify_all_jobs(
        "Surfire/Mira", merge_sha, tree_a, reqs, "tok", api_get=fake_release_untrusted_local
    )
    assert not ok, "Expected release skip=False when local macOS status creator is not repo owner"

    def fake_release_missing_linux(endpoint: str, _token: str) -> object:
        if "check_name=linux" in endpoint:
            return {"check_runs": []}
        return fake_release_with_local_macos(endpoint, _token)

    ok, _ = verify_all_jobs(
        "Surfire/Mira", merge_sha, tree_a, reqs, "tok", api_get=fake_release_missing_linux
    )
    assert not ok, "Expected release skip=False when linux CI did not pass"

    # 19. Path classification (classify_changed_paths)
    # Docs/wiki/site/markdown/license/.gitignore-only -> scripts only
    rs, rl, rm, _ = classify_changed_paths(["README.md", "docs/RELEASING.md", "wiki/Home.md", "site/index.html", "LICENSE", ".gitignore"])
    assert (rs, rl, rm) == (True, False, False), f"Expected docs-only (T,F,F), got {(rs, rl, rm)}"

    # Scripts-only (non-ASR) -> scripts only
    rs, rl, rm, _ = classify_changed_paths(["scripts/dev-install.sh", "scripts/publish-local-macos.sh"])
    assert (rs, rl, rm) == (True, False, False), f"Expected scripts-only (T,F,F), got {(rs, rl, rm)}"

    # ASR worker test script -> linux
    rs, rl, rm, _ = classify_changed_paths(["scripts/test-asr-worker.py"])
    assert (rs, rl, rm) == (True, True, False), f"Expected asr-test (T,T,F), got {(rs, rl, rm)}"

    # macos/ only -> scripts + macos
    rs, rl, rm, _ = classify_changed_paths(["macos/MiraApp/Sources/MiraApp/App.swift"])
    assert (rs, rl, rm) == (True, False, True), f"Expected macos-only (T,F,T), got {(rs, rl, rm)}"

    # workers/ or web/ only -> scripts + linux (not macos)
    rs, rl, rm, _ = classify_changed_paths(["workers/asr_worker.py", "web/app.js"])
    assert (rs, rl, rm) == (True, True, False), f"Expected workers/web-only (T,T,F), got {(rs, rl, rm)}"

    # Rust core / Cargo.toml / build.rs -> all true
    for rust_path in ("src/main.rs", "Cargo.toml", "Cargo.lock", "build.rs", "tests/contract_compat.rs"):
        rs, rl, rm, _ = classify_changed_paths([rust_path])
        assert (rs, rl, rm) == (True, True, True), f"Expected {rust_path} -> (T,T,T), got {(rs, rl, rm)}"

    # CI workflow / toolchain -> all true
    for ci_path in (".github/workflows/ci.yml", ".cargo/config.toml", "rust-toolchain.toml"):
        rs, rl, rm, _ = classify_changed_paths([ci_path])
        assert (rs, rl, rm) == (True, True, True), f"Expected {ci_path} -> (T,T,T), got {(rs, rl, rm)}"

    # Empty or unknown path -> fail-closed all true
    assert classify_changed_paths([])[:3] == (True, True, True)
    assert classify_changed_paths(["unknown_dir/foo.txt"])[:3] == (True, True, True)

    # 20. decide_ci_scope: workflow_dispatch always runs all
    out, _ = decide_ci_scope(
        "Surfire/Mira", "workflow_dispatch", "refs/heads/main", merge_sha, tree_a, "tok",
        changed_paths=["README.md"], api_get=fake_api_all_pass,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"]) == ("true", "true", "true")

    # 21. decide_ci_scope: PR with docs-only skips linux & macos without API call
    out, _ = decide_ci_scope(
        "Surfire/Mira", "pull_request", "refs/pull/1/merge", merge_sha, tree_a, "tok",
        pr_head_sha=head_sha, changed_paths=["docs/guide.md"], api_get=fake_api_error,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"]) == ("true", "false", "false")

    # 22. decide_ci_scope: PR with Rust change + owner local macOS attestation skips macos, keeps linux
    out, _ = decide_ci_scope(
        "Surfire/Mira", "pull_request", "refs/pull/1/merge", merge_sha, tree_a, "tok",
        pr_head_sha=head_sha, changed_paths=["src/main.rs"], api_get=fake_statuses_valid,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"], out["local_macos_attested"]) == (
        "true", "true", "false", "true"
    )

    # 23. decide_ci_scope: PR with force-cloud-macos keeps macos even with valid attestation
    out, _ = decide_ci_scope(
        "Surfire/Mira", "pull_request", "refs/pull/1/merge", merge_sha, tree_a, "tok",
        pr_head_sha=head_sha, force_cloud_macos=True, changed_paths=["macos/MiraApp/Package.swift"],
        api_get=fake_statuses_valid,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"]) == ("true", "false", "true")

    # 24. decide_ci_scope: push/main deduplicates linux & macos via same-tree merged PR head
    def fake_push_main_dedup(endpoint: str, _token: str) -> object:
        if endpoint == f"repos/Surfire/Mira/commits/{merge_sha}/pulls":
            return [{"merge_commit_sha": merge_sha, "base": {"ref": "main"}, "head": {"sha": head_sha}}]
        if endpoint == f"repos/Surfire/Mira/git/commits/{head_sha}":
            return {"tree": {"sha": tree_a}}
        if f"/commits/{merge_sha}/check-runs" in endpoint:
            return {"check_runs": []}
        if f"/commits/{head_sha}/check-runs" in endpoint:
            if "check_name=linux" in endpoint:
                return {"check_runs": [{"id": 201, "name": "linux", "status": "completed", "conclusion": "success"}]}
            return {"check_runs": []}
        if endpoint == f"repos/Surfire/Mira/commits/{merge_sha}/statuses?per_page=100":
            return []
        if endpoint == f"repos/Surfire/Mira/commits/{head_sha}/statuses?per_page=100":
            return [make_status()]
        if endpoint.endswith("/actions/jobs/201"):
            return {
                "steps": [
                    {"name": s, "status": "completed", "conclusion": "success"}
                    for s in DEFAULT_LINUX_STEPS
                ]
            }
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    out, msg = decide_ci_scope(
        "Surfire/Mira", "push", "refs/heads/main", merge_sha, tree_a, "tok",
        changed_paths=["src/main.rs"], api_get=fake_push_main_dedup,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"], out["local_macos_attested"]) == (
        "true", "false", "false", "true"
    ), f"Expected push/main dedup (T,F,F,T), got {out} ({msg})"

    # 25. decide_ci_scope: push/main fails closed on tree mismatch or API error
    def fake_push_main_tree_mismatch(endpoint: str, _token: str) -> object:
        if endpoint == f"repos/Surfire/Mira/git/commits/{head_sha}":
            return {"tree": {"sha": tree_b}}
        return fake_push_main_dedup(endpoint, _token)

    out, _ = decide_ci_scope(
        "Surfire/Mira", "push", "refs/heads/main", merge_sha, tree_a, "tok",
        changed_paths=["src/main.rs"], api_get=fake_push_main_tree_mismatch,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"]) == ("true", "true", "true")

    out, _ = decide_ci_scope(
        "Surfire/Mira", "push", "refs/heads/main", merge_sha, tree_a, "tok",
        changed_paths=["src/main.rs"], api_get=fake_api_error,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"]) == ("true", "true", "true")

    # 26. decide_ci_scope: missing/None changed_paths fails closed to all-true
    out, _ = decide_ci_scope(
        "Surfire/Mira", "push", "refs/heads/main", merge_sha, tree_a, "",
        changed_paths=None, api_get=fake_api_error,
    )
    assert (out["run_scripts"], out["run_linux"], out["run_macos"]) == ("true", "true", "true")

    # 27. get_changed_paths fails closed on zero base SHA or non-PR/push events
    assert get_changed_paths("push", ZERO_SHA, merge_sha) is None
    assert get_changed_paths("workflow_dispatch", head_sha, merge_sha) is None

    print("OK: check-verified-ci.py self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mira CI and release verification helper (fail-closed)."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic unit self-tests for CI verification logic",
    )
    sub = parser.add_subparsers(dest="command")

    p_scope = sub.add_parser("ci-scope")
    p_scope.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p_scope.add_argument("--event-name", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    p_scope.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    p_scope.add_argument("--base-sha", default=os.environ.get("BASE_SHA", ""))
    p_scope.add_argument("--head-sha", default=os.environ.get("HEAD_SHA", ""))
    p_scope.add_argument("--pr-head-sha", default=os.environ.get("PR_HEAD_SHA", ""))
    p_scope.add_argument("--force-cloud-macos", default=os.environ.get("FORCE_CLOUD_MACOS", "false"))
    p_scope.add_argument("--linux-steps", default="|".join(DEFAULT_LINUX_STEPS))
    p_scope.add_argument("--macos-steps", default="|".join(DEFAULT_MACOS_STEPS))
    p_scope.add_argument("--tree", default="", help="Optional override for HEAD^{tree} (for testing)")
    p_scope.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))

    p_local = sub.add_parser("check-local-macos")
    p_local.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p_local.add_argument("--event-name", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    p_local.add_argument("--head-sha", default=os.environ.get("PR_HEAD_SHA", ""))
    p_local.add_argument("--force-cloud-macos", default=os.environ.get("FORCE_CLOUD_MACOS", "false"))
    p_local.add_argument("--tree", default="", help="Optional override for HEAD^{tree} (for testing)")
    p_local.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))

    p_rel = sub.add_parser("verify-release-ci")
    p_rel.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p_rel.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""))
    p_rel.add_argument(
        "--require",
        action="append",
        required=True,
        help="Required job and pipe-separated step names: 'job=Step 1|Step 2'",
    )
    p_rel.add_argument("--force-full", default="false")
    p_rel.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))

    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    if args.command == "ci-scope":
        return cmd_ci_scope(args)
    if args.command == "check-local-macos":
        return cmd_check_local_macos(args)
    if args.command == "verify-release-ci":
        return cmd_verify_release_ci(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
