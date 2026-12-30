#!/usr/bin/env python3
"""Verify via GitHub API whether the exact Git tree already passed Mira CI.

Used by `.github/workflows/release.yml` to skip duplicate fmt/clippy/test/swift/asr
gates when the exact commit tree already passed CI `linux` and `macos` jobs.

Fails safe: on any API/network error, missing token, or ambiguous state, it emits
`skip_tests=false` so Release runs the full verification gates.

Usage:
  python3 -B scripts/check-verified-ci.py --self-test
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
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

ApiGetter = Callable[[str, str], object]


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
        found: tuple[str, int] | None = None
        for cand in candidates:
            try:
                job_id = job_passed_steps(
                    repo, cand, job_name, required_steps, token, api_get=api_get
                )
                if job_id is not None:
                    found = (cand, job_id)
                    break
            except Exception as exc:
                print(
                    f"Warning: check lookup failed for job '{job_name}' at {cand[:12]}: {exc}",
                    file=sys.stderr,
                )
        if found is None:
            return (
                False,
                f"No verified CI job '{job_name}' with required steps {required_steps} "
                f"found for tree {local_tree[:12]}; running full verification gates.",
            )
        cand, job_id = found
        matched.append(f"{job_name}#{job_id}@{cand[:12]}")

    return (
        True,
        f"Exact Git tree {local_tree[:12]} already passed all required CI jobs "
        f"({', '.join(matched)}); skipping duplicate fmt/clippy/test/swift/asr gates.",
    )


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

    print("OK: check-verified-ci.py self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mira release CI deduplication helper (fail-safe)."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic unit self-tests for CI verification logic",
    )
    sub = parser.add_subparsers(dest="command")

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
    if args.command == "verify-release-ci":
        return cmd_verify_release_ci(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
