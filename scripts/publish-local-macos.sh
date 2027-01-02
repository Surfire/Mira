#!/usr/bin/env bash
# Local Apple Silicon fast-track RC packager & GitHub Prerelease publisher for Mira.
#
# Builds & packages macOS artifacts locally via scripts/package-release.sh (~60s on
# Apple Silicon), validates SHA256SUMS.txt & mira-update.json version parity, and
# (unless --dry-run) publishes to the GitHub prerelease tag via `gh release create/upload`.
#
# By default, refuses GA tags (no '-' prerelease suffix) so GA stays cloud-reproducible
# via `.github/workflows/release.yml` unless `--allow-ga` is explicitly passed.
#
# Usage:
#   scripts/publish-local-macos.sh v0.6.1-rc.1
#   scripts/publish-local-macos.sh v0.6.1-rc.1 --dry-run
#   scripts/publish-local-macos.sh v0.6.1-rc.1 --skip-tests --repo Surfire/Mira
#   scripts/publish-local-macos.sh --self-test

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF_PATH="${BASH_SOURCE[0]}"

TAG=""
DRY_RUN=0
SKIP_TESTS=0
ALLOW_GA=0
SELF_TEST=0
REPO_SLUG="Surfire/Mira"
DIST_DIR=""
NOTES_TEXT=""

usage() {
  cat <<'EOF'
Usage: scripts/publish-local-macos.sh <tag> [OPTIONS]
       scripts/publish-local-macos.sh --self-test

Build, package, verify, and publish a local Apple Silicon macOS prerelease for Mira.

Options:
  --dry-run           Build, package, and validate checksums/manifest locally without
                      creating or uploading a GitHub Release.
  --skip-tests        Skip running `scripts/local-verify-macos.sh` before packaging.
  --allow-ga          Allow publishing a non-prerelease (GA) tag locally (default refuses
                      GA tags so GA releases stay cloud-reproducible via release.yml).
  --repo OWNER/REPO   Target GitHub repository (default: Surfire/Mira).
  --dist-dir DIR      Output directory for packaged release assets (default: dist/release-<tag>).
  --notes TEXT        Optional release summary notes.
  --self-test         Run deterministic offline self-tests (safe on Linux & macOS).
  -h, --help          Show this help message.
EOF
}

validate_tag() {
  local tag="$1"
  [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]
}

is_prerelease_tag() {
  local tag="$1"
  local ver="${tag#v}"
  [[ "$ver" == *-* ]]
}

render_release_body() {
  local tag="$1"
  local is_pre="$2"
  local signed="$3"
  local notes="$4"
  local kind="Release"
  if [ "$is_pre" = "true" ]; then
    kind="Prerelease"
  fi
  printf '### Mira %s (%s)\n\n' "$kind" "$tag"
  if [ -n "$notes" ]; then
    printf '%s\n\n' "$notes"
  fi
  if [ "$is_pre" = "true" ]; then
    printf '> **Prerelease (`%s`)**: This release candidate / preview is intended for verification before `%s` GA and is not published to Homebrew stable channels.\n\n' "$tag" "${tag%%-*}"
  fi
  cat <<'ASSETS'
#### macOS (Apple Silicon `arm64`, macOS 14+)
- **Desktop App + MenuBar + Desktop Widgets**: `Mira-macos-arm64.dmg` (drag-and-drop installer) / `Mira-macos-arm64.zip`
- **Standalone CLI & Control-Plane Daemon**: `mira-cli-macos-arm64.tar.gz` (includes `mira` binary + `skills/mira/SKILL.md`)
- **Update Feed & Checksums**: `mira-update.json`, `SHA256SUMS.txt`
ASSETS
  if [ "$signed" != "true" ]; then
    cat <<'BODY'

> **First-launch note (Community ad-hoc build)**:
> Open Terminal once after dragging `Mira.app` to `/Applications`:
> ```sh
> xattr -dr com.apple.quarantine /Applications/Mira.app
> ```
BODY
  fi
}

run_self_test() {
  # 1. Tag validation
  validate_tag "v0.6.1-rc.1" || { echo "FAIL: valid rc tag rejected" >&2; exit 1; }
  validate_tag "v0.6.1" || { echo "FAIL: valid GA tag rejected" >&2; exit 1; }
  if validate_tag "0.6.1"; then echo "FAIL: missing v prefix accepted" >&2; exit 1; fi
  if validate_tag "v0.6"; then echo "FAIL: non-semver tag accepted" >&2; exit 1; fi

  # 2. Prerelease detection
  is_prerelease_tag "v0.6.1-rc.1" || { echo "FAIL: rc tag not detected as prerelease" >&2; exit 1; }
  if is_prerelease_tag "v0.6.1"; then echo "FAIL: GA tag detected as prerelease" >&2; exit 1; fi

  # 3. GA guard rejects GA tags unless --allow-ga is passed
  if bash "$SELF_PATH" "v0.6.1" --dry-run >/dev/null 2>&1; then
    echo "FAIL: GA tag was not rejected without --allow-ga" >&2
    exit 1
  fi

  # 4. Missing tag and unknown flags fail cleanly
  if bash "$SELF_PATH" >/dev/null 2>&1; then
    echo "FAIL: missing tag should fail" >&2
    exit 1
  fi
  if bash "$SELF_PATH" "v0.6.1-rc.1" --bogus-flag >/dev/null 2>&1; then
    echo "FAIL: unknown flag should fail" >&2
    exit 1
  fi

  # 5. Release body formatting
  local body
  body="$(render_release_body "v0.6.1-rc.1" "true" "false" "Fast RC test")"
  grep -Fq "### Mira Prerelease (v0.6.1-rc.1)" <<<"$body" || { echo "FAIL: missing prerelease header" >&2; exit 1; }
  grep -Fq "Fast RC test" <<<"$body" || { echo "FAIL: missing custom notes" >&2; exit 1; }
  grep -Fq "xattr -dr com.apple.quarantine" <<<"$body" || { echo "FAIL: missing ad-hoc note" >&2; exit 1; }

  local signed_body
  signed_body="$(render_release_body "v0.6.1" "false" "true" "")"
  grep -Fq "### Mira Release (v0.6.1)" <<<"$signed_body" || { echo "FAIL: missing GA header" >&2; exit 1; }
  if grep -Fq "xattr -dr com.apple.quarantine" <<<"$signed_body"; then
    echo "FAIL: signed GA body should not include ad-hoc quarantine note" >&2
    exit 1
  fi

  echo "OK: publish-local-macos.sh self-test passed."
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --allow-ga)
      ALLOW_GA=1
      shift
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --repo)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "error: --repo requires an OWNER/REPO argument" >&2
        exit 2
      fi
      REPO_SLUG="$2"
      shift 2
      ;;
    --dist-dir)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "error: --dist-dir requires a directory argument" >&2
        exit 2
      fi
      DIST_DIR="$2"
      shift 2
      ;;
    --notes)
      if [ $# -lt 2 ]; then
        echo "error: --notes requires a text argument" >&2
        exit 2
      fi
      NOTES_TEXT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [ -n "$TAG" ]; then
        echo "error: unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      TAG="$1"
      shift
      ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then
  run_self_test
fi

if [ -z "$TAG" ]; then
  echo "error: release tag is required (e.g. v0.6.1-rc.1)" >&2
  usage >&2
  exit 2
fi

if ! validate_tag "$TAG"; then
  echo "error: invalid release tag '$TAG' (expected vX.Y.Z or vX.Y.Z-rc.N)" >&2
  exit 2
fi

VERSION="${TAG#v}"
IS_PRERELEASE="false"
if is_prerelease_tag "$TAG"; then
  IS_PRERELEASE="true"
fi

if [ "$IS_PRERELEASE" != "true" ] && [ "$ALLOW_GA" -ne 1 ]; then
  echo "error: '$TAG' is a GA release tag; GA releases stay cloud-reproducible via .github/workflows/release.yml." >&2
  echo "       Pass --allow-ga only if you explicitly intend to publish a GA release from this Mac." >&2
  exit 1
fi

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "error: scripts/publish-local-macos.sh requires macOS Apple Silicon (Darwin arm64), found '$(uname -s) $(uname -m)'" >&2
  exit 1
fi

cd "$ROOT"

if [ -z "$DIST_DIR" ]; then
  DIST_DIR="$ROOT/dist/release-${TAG}"
fi

START_TS="$(date +%s)"

echo "==> [1/4] Verifying release readiness for v${VERSION}..."
python3 -B scripts/check-release-readiness.py --version "$VERSION"

if [ "$SKIP_TESTS" -ne 1 ]; then
  echo "==> [2/4] Running local macOS verification suite..."
  bash scripts/local-verify-macos.sh
else
  echo "==> [2/4] Skipping local-verify-macos.sh (--skip-tests)"
fi

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/mira-local-publish.XXXXXXXX")"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

NOTES_FILE="$TMP_WORK/release-notes.txt"
if [ -n "$NOTES_TEXT" ]; then
  printf '%s\n' "$NOTES_TEXT" > "$NOTES_FILE"
else
  printf 'Mira %s (macOS 14+ Apple Silicon)\n' "$TAG" > "$NOTES_FILE"
fi

SIGNED="false"
if [ -n "${MIRA_SIGN_IDENTITY:-}" ] && [ "${MIRA_ALLOW_UNSIGNED:-0}" != "1" ]; then
  SIGNED="true"
fi

echo "==> [3/4] Packaging macOS release artifacts into ${DIST_DIR} (signed=${SIGNED})..."
rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"
if [ "$SIGNED" = "true" ]; then
  MIRA_RELEASE_META=1 sh scripts/package-release.sh "$DIST_DIR" "$NOTES_FILE"
else
  MIRA_RELEASE_META=1 MIRA_ALLOW_UNSIGNED=1 sh scripts/package-release.sh "$DIST_DIR" "$NOTES_FILE"
fi

echo "==> Verifying SHA256SUMS.txt and mira-update.json parity..."
(cd "$DIST_DIR" && shasum -a 256 -c SHA256SUMS.txt)
python3 - "$DIST_DIR" "$VERSION" <<'PY'
import json
import pathlib
import re
import sys

dist_dir = pathlib.Path(sys.argv[1])
expected_version = sys.argv[2]
manifest = json.loads((dist_dir / "mira-update.json").read_text(encoding="utf-8"))
actual_version = str(manifest.get("version", "")).strip()
sha256 = str(manifest.get("sha256", "")).strip().lower()
if actual_version != expected_version:
    raise SystemExit(f"error: mira-update.json version '{actual_version}' != expected '{expected_version}'")
if not re.fullmatch(r"[0-9a-f]{64}", sha256):
    raise SystemExit(f"error: invalid sha256 in mira-update.json: {sha256!r}")
sums = (dist_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
expected_entry = f"{sha256}  Mira-macos-arm64.zip"
if expected_entry not in sums:
    raise SystemExit(f"error: SHA256SUMS.txt missing expected entry: {expected_entry}")
print(f"OK: validated mira-update.json (v{actual_version}, {sha256[:12]}...)")
PY

ls -lh "$DIST_DIR"

if [ "$DRY_RUN" -eq 1 ]; then
  ELAPSED=$(( $(date +%s) - START_TS ))
  echo "==> [4/4] --dry-run enabled; skipping GitHub Release publish (${ELAPSED}s)."
  exit 0
fi

echo "==> [4/4] Publishing ${TAG} to ${REPO_SLUG} via gh..."
if ! command -v gh >/dev/null 2>&1; then
  echo "error: GitHub CLI ('gh') is required to publish (or use --dry-run)" >&2
  exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
  echo "error: 'gh' is not authenticated (run 'gh auth login')" >&2
  exit 1
fi

RELEASE_BODY_FILE="$TMP_WORK/release-body.md"
render_release_body "$TAG" "$IS_PRERELEASE" "$SIGNED" "$NOTES_TEXT" > "$RELEASE_BODY_FILE"

ASSET_FILES=(
  "$DIST_DIR/Mira-macos-arm64.dmg"
  "$DIST_DIR/Mira-macos-arm64.zip"
  "$DIST_DIR/mira-cli-macos-arm64.tar.gz"
  "$DIST_DIR/mira-update.json"
  "$DIST_DIR/SHA256SUMS.txt"
)

if gh release view "$TAG" -R "$REPO_SLUG" >/dev/null 2>&1; then
  gh release upload "$TAG" "${ASSET_FILES[@]}" --clobber -R "$REPO_SLUG"
  if [ "$IS_PRERELEASE" = "true" ]; then
    gh release edit "$TAG" --prerelease --notes-file "$RELEASE_BODY_FILE" -R "$REPO_SLUG"
  else
    gh release edit "$TAG" --prerelease=false --notes-file "$RELEASE_BODY_FILE" -R "$REPO_SLUG"
  fi
else
  if [ "$IS_PRERELEASE" = "true" ]; then
    gh release create "$TAG" "${ASSET_FILES[@]}" --verify-tag --prerelease --title "Mira $TAG" --notes-file "$RELEASE_BODY_FILE" -R "$REPO_SLUG"
  else
    gh release create "$TAG" "${ASSET_FILES[@]}" --verify-tag --title "Mira $TAG" --notes-file "$RELEASE_BODY_FILE" -R "$REPO_SLUG"
  fi
fi

ELAPSED=$(( $(date +%s) - START_TS ))
echo "==> Published ${TAG} to ${REPO_SLUG} in ${ELAPSED}s."
