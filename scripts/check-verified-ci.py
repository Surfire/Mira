#!/usr/bin/env python3
"""Verify via GitHub API whether the exact Git tree already passed Mira CI or local macOS attestation.

Used by:
- `.github/workflows/ci.yml` (`check-local-macos`): skips redundant cloud `macos` runner
  on `pull_request` when the repository owner posted a valid `mira/local-macos-verified`
  Commit Status matching the exact checked-out merge tree (`HEAD^{tree}`).
- `.github/workflows/release.yml` (`verify-release-ci`): skips duplicate fmt/clippy/test/swift/asr
  gates when the exact commit tree already passed CI `linux` and `macos` (or a valid
  owner `mira/local-macos-verified` Commit Status for `macos`).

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
    if args.command == "check-local-macos":
        return cmd_check_local_macos(args)
    if args.command == "verify-release-ci":
        return cmd_verify_release_ci(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
