#!/usr/bin/env bash
# Local-first macOS verification and optional GitHub Commit Status attestation for Mira.
#
# Runs the full macOS + static CI verification suite on Apple Silicon macOS.
# With --attest, posts an owner-authenticated, tree-bound `mira/local-macos-verified`
# GitHub Commit Status so pull_request CI can skip redundant cloud macOS runners.
#
# Usage:
#   scripts/local-verify-macos.sh
#   scripts/local-verify-macos.sh --attest
#   scripts/local-verify-macos.sh --attest --push
#   scripts/local-verify-macos.sh --attest --repo Surfire/Mira

set -euo pipefail

ATTEST=0
PUSH=0
REPO_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: scripts/local-verify-macos.sh [OPTIONS]

Run Mira's full macOS + static verification suite locally.

Options:
  --attest            Post `mira/local-macos-verified` GitHub Commit Status after 100% pass
                      (requires macOS, clean git working tree, and authenticated `gh`).
  --push              Push current non-main branch to `origin` AFTER 100% pass (before --attest).
  --repo OWNER/REPO   Override GitHub repository slug (defaults to `origin` remote).
  -h, --help          Show this help message.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --attest)
      ATTEST=1
      shift
      ;;
    --push)
      PUSH=1
      shift
      ;;
    --repo)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "error: --repo requires an OWNER/REPO argument" >&2
        exit 2
      fi
      REPO_OVERRIDE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Hard safety invariant 1: macOS only.
if [ "$(uname -s)" != "Darwin" ]; then
  echo "error: scripts/local-verify-macos.sh requires macOS (Darwin), found '$(uname -s)'" >&2
  exit 1
fi

# Ensure rustup cargo bin is discoverable in non-login shells.
if ! command -v cargo >/dev/null 2>&1 && [ -d "${HOME}/.cargo/bin" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

for tool in git cargo swift node python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: required tool '$tool' not found in PATH" >&2
    exit 1
  fi
done

if ! cargo nextest --version >/dev/null 2>&1; then
  echo "error: cargo-nextest is required (install via 'brew install cargo-nextest' or 'cargo install cargo-nextest --locked')" >&2
  exit 1
fi

resolve_repo_slug() {
  if [ -n "$REPO_OVERRIDE" ]; then
    printf '%s\n' "$REPO_OVERRIDE"
    return 0
  fi
  local remote_url
  remote_url="$(git remote get-url origin 2>/dev/null || true)"
  if [[ "$remote_url" =~ ^https?://github\.com/([^/]+/[^/]+?)(\.git)?/?$ ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
    return 0
  fi
  if [[ "$remote_url" =~ ^git@github\.com:([^/]+/[^/]+?)(\.git)?$ ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
    return 0
  fi
  if command -v gh >/dev/null 2>&1; then
    gh repo view --json nameWithOwner -q .nameWithOwner 2>/dev/null && return 0
  fi
  echo "error: unable to determine GitHub OWNER/REPO from 'origin' remote; pass --repo OWNER/REPO" >&2
  return 1
}

# Hard safety invariant 2: --push must never push directly to main/master or detached HEAD.
CURRENT_BRANCH=""
if [ "$PUSH" -eq 1 ]; then
  CURRENT_BRANCH="$(git symbolic-ref --quiet --short HEAD || true)"
  if [ -z "$CURRENT_BRANCH" ]; then
    echo "error: --push cannot be used on a detached HEAD; checkout a feature branch first" >&2
    exit 1
  fi
  if [ "$CURRENT_BRANCH" = "main" ] || [ "$CURRENT_BRANCH" = "master" ]; then
    echo "error: --push refuses to push directly to protected branch '${CURRENT_BRANCH}'; use a feature branch" >&2
    exit 1
  fi
fi

# Hard safety invariant 3: --attest requires clean working tree and authenticated gh CLI.
REPO_SLUG=""
START_HEAD=""
START_TREE=""
if [ "$ATTEST" -eq 1 ]; then
  if [ -n "$(git status --porcelain)" ]; then
    echo "error: --attest requires a clean git working tree (commit or stash all changes first)" >&2
    git status --short >&2
    exit 1
  fi
  if ! command -v gh >/dev/null 2>&1; then
    echo "error: --attest requires GitHub CLI ('gh') in PATH" >&2
    exit 1
  fi
  if ! gh auth status >/dev/null 2>&1; then
    echo "error: --attest requires an authenticated 'gh' session (run 'gh auth login')" >&2
    exit 1
  fi
  REPO_SLUG="$(resolve_repo_slug)"
  START_HEAD="$(git rev-parse HEAD)"
  START_TREE="$(git rev-parse 'HEAD^{tree}')"
fi

SWIFT_TEST_LOG=""
cleanup() {
  if [ -n "${SWIFT_TEST_LOG:-}" ] && [ -f "$SWIFT_TEST_LOG" ]; then
    rm -f "$SWIFT_TEST_LOG"
  fi
}
trap cleanup EXIT

START_TS="$(date +%s)"

echo "==> [1/6] Shell, JS, Python, i18n, sanitization, release-readiness & verified-ci checks"
bash -n scripts/build-macos-app.sh
bash -n scripts/local-verify-macos.sh
bash -n scripts/dev-install.sh
bash -n scripts/publish-local-macos.sh
sh -n scripts/package-release.sh
sh -n scripts/sync-wiki.sh
for f in web/app.js web/js/*.js; do
  node --check "$f"
done
python3 -B -m py_compile scripts/*.py workers/*.py
python3 -B scripts/check-i18n.py
python3 -B scripts/check-sanitized.py
python3 -B scripts/check-release-readiness.py --self-test
python3 -B scripts/check-release-readiness.py
python3 -B scripts/check-verified-ci.py --self-test
scripts/dev-install.sh --self-test
scripts/publish-local-macos.sh --self-test

echo "==> [2/6] cargo fmt --check"
cargo fmt --check

echo "==> [3/6] cargo clippy --locked --all-targets -- -D warnings"
cargo clippy --locked --all-targets -- -D warnings

echo "==> [4/6] cargo nextest run --locked"
cargo nextest run --locked

echo "==> [5/6] cargo test --locked --doc"
cargo test --locked --doc

echo "==> [6/6] swift test (with 0-test guard)"
SWIFT_TEST_LOG="$(mktemp)"
swift test --package-path macos/MiraApp --scratch-path target/swift-macos 2>&1 | tee "$SWIFT_TEST_LOG"
if ! grep -Eq 'Test run with [1-9][0-9]* tests?' "$SWIFT_TEST_LOG"; then
  echo "error: Swift Testing did not execute any tests (guarding against silent 0-test pass)" >&2
  exit 1
fi
rm -f "$SWIFT_TEST_LOG"
SWIFT_TEST_LOG=""

END_TS="$(date +%s)"
ELAPSED=$((END_TS - START_TS))
echo "==> All Mira macOS + static verification gates passed in ${ELAPSED}s."

if [ "$PUSH" -eq 1 ]; then
  BRANCH_NOW="$(git symbolic-ref --quiet --short HEAD || true)"
  if [ -z "$BRANCH_NOW" ] || [ "$BRANCH_NOW" = "main" ] || [ "$BRANCH_NOW" = "master" ]; then
    echo "error: refusing to push branch '${BRANCH_NOW:-<detached>}'" >&2
    exit 1
  fi
  echo "==> Pushing branch '${BRANCH_NOW}' to origin..."
  git push -u origin "HEAD:refs/heads/${BRANCH_NOW}"
fi

if [ "$ATTEST" -eq 1 ]; then
  # Re-verify tree cleanliness and HEAD/tree immutability to prevent TOCTOU drift.
  if [ -n "$(git status --porcelain)" ]; then
    echo "error: working tree became dirty during verification; refusing to attest" >&2
    git status --short >&2
    exit 1
  fi
  HEAD_SHA="$(git rev-parse HEAD)"
  TREE_SHA="$(git rev-parse 'HEAD^{tree}')"
  if [ "$HEAD_SHA" != "$START_HEAD" ] || [ "$TREE_SHA" != "$START_TREE" ]; then
    echo "error: HEAD or Git tree changed during verification; refusing to attest" >&2
    exit 1
  fi

  ARCH="$(uname -m)"
  MACOS_VER="$(sw_vers -productVersion)"
  DESCRIPTION="tree=${TREE_SHA} arch=${ARCH} macOS=${MACOS_VER} ${ELAPSED}s"
  if [ "${#DESCRIPTION}" -gt 140 ]; then
    DESCRIPTION="${DESCRIPTION:0:140}"
  fi

  echo "==> Posting GitHub Commit Status 'mira/local-macos-verified' on ${REPO_SLUG}@${HEAD_SHA:0:12}..."
  if ! gh api -X POST "repos/${REPO_SLUG}/statuses/${HEAD_SHA}" \
    -f state="success" \
    -f context="mira/local-macos-verified" \
    -f description="${DESCRIPTION}" >/dev/null; then
    echo "error: failed to post Commit Status (ensure commit ${HEAD_SHA:0:12} is pushed to ${REPO_SLUG}, or re-run with --attest --push)" >&2
    exit 1
  fi
  echo "OK: attested ${REPO_SLUG}@${HEAD_SHA:0:12} (${DESCRIPTION})"
fi
