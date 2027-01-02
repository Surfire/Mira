#!/usr/bin/env bash
# Fast local Apple Silicon real-device iteration loop for Mira.app (~15-25s incremental).
#
# Incrementally builds dist/Mira.app via scripts/build-macos-app.sh, installs to
# /Applications/Mira.app (or --app-dir), clears quarantine, verifies codesign,
# registers LaunchServices/WidgetKit plugins, and relaunches Mira.app.
#
# Usage:
#   scripts/dev-install.sh
#   scripts/dev-install.sh --no-launch
#   scripts/dev-install.sh --app-dir /Applications/Mira.app --dry-run
#   scripts/dev-install.sh --self-test

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF_PATH="${BASH_SOURCE[0]}"

NO_LAUNCH=0
APP_DIR="/Applications/Mira.app"
BUILD_DAEMON=0
DRY_RUN=0
SELF_TEST=0

usage() {
  cat <<'EOF'
Usage: scripts/dev-install.sh [OPTIONS]

Incrementally build Mira.app, install to /Applications/Mira.app, clear quarantine,
and relaunch Mira.app for fast local macOS testing.

Options:
  --no-launch         Install without launching Mira.app afterwards.
  --app-dir PATH      Target .app install path (default: /Applications/Mira.app).
  --build-daemon      Force rebuilding & embedding the Rust `mira` daemon binary.
  --dry-run           Print planned steps without building, installing, or launching.
  --self-test         Run deterministic offline self-tests (safe on Linux & macOS).
  -h, --help          Show this help message.
EOF
}

validate_app_dir() {
  local p="$1"
  [ -n "$p" ] && [ "$p" != "/" ] && [[ "$p" == *.app ]]
}

run_self_test() {
  validate_app_dir "/Applications/Mira.app" || { echo "FAIL: default app-dir rejected" >&2; exit 1; }
  if validate_app_dir "/"; then echo "FAIL: root path accepted" >&2; exit 1; fi
  if validate_app_dir "/Applications/Mira"; then echo "FAIL: non-.app path accepted" >&2; exit 1; fi
  if validate_app_dir ""; then echo "FAIL: empty path accepted" >&2; exit 1; fi

  local dry_out
  dry_out="$(bash "$SELF_PATH" --dry-run --no-launch --app-dir /tmp/MiraTest.app)"
  grep -Fq "build-macos-app.sh" <<<"$dry_out" || { echo "FAIL: dry-run missing build step" >&2; exit 1; }
  grep -Fq "/tmp/MiraTest.app" <<<"$dry_out" || { echo "FAIL: dry-run missing app-dir" >&2; exit 1; }
  grep -Fq "skipping launch (--no-launch)" <<<"$dry_out" || { echo "FAIL: dry-run missing --no-launch note" >&2; exit 1; }

  if bash "$SELF_PATH" --app-dir /tmp/NotAnApp --dry-run >/dev/null 2>&1; then
    echo "FAIL: invalid --app-dir should fail" >&2
    exit 1
  fi
  if bash "$SELF_PATH" --unknown-flag >/dev/null 2>&1; then
    echo "FAIL: unknown flag should fail" >&2
    exit 1
  fi

  echo "OK: dev-install.sh self-test passed."
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --no-launch)
      NO_LAUNCH=1
      shift
      ;;
    --app-dir)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "error: --app-dir requires a path ending in .app" >&2
        exit 2
      fi
      APP_DIR="$2"
      shift 2
      ;;
    --build-daemon)
      BUILD_DAEMON=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then
  run_self_test
fi

if ! validate_app_dir "$APP_DIR"; then
  echo "error: --app-dir must be a non-root path ending in '.app' (got '$APP_DIR')" >&2
  exit 2
fi

STAGED_APP="$ROOT/dist/Mira.app"
EMBED_MODE="${MIRA_EMBED_DAEMON:-auto}"
if [ "$BUILD_DAEMON" -eq 1 ]; then
  EMBED_MODE="1"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] MIRA_EMBED_DAEMON=${EMBED_MODE} bash scripts/build-macos-app.sh"
  echo "[dry-run] quit running Mira (if active)"
  echo "[dry-run] rm -rf ${APP_DIR} && ditto ${STAGED_APP} ${APP_DIR}"
  echo "[dry-run] xattr -dr com.apple.quarantine ${APP_DIR}"
  echo "[dry-run] codesign --verify --deep --strict ${APP_DIR}"
  echo "[dry-run] lsregister -f ${APP_DIR} && pluginkit -a ${APP_DIR}/Contents/PlugIns/MiraWidgets.appex"
  if [ "$NO_LAUNCH" -eq 1 ]; then
    echo "[dry-run] skipping launch (--no-launch)"
  else
    echo "[dry-run] open -a ${APP_DIR}"
  fi
  exit 0
fi

if [ "$(uname -s)" != "Darwin" ]; then
  echo "error: scripts/dev-install.sh requires macOS (Darwin), found '$(uname -s)'" >&2
  exit 1
fi

cd "$ROOT"
START_TS="$(date +%s)"

echo "==> [1/4] Incrementally building Mira.app (MIRA_EMBED_DAEMON=${EMBED_MODE})..."
MIRA_EMBED_DAEMON="$EMBED_MODE" bash scripts/build-macos-app.sh

if [ ! -d "$STAGED_APP" ]; then
  echo "error: expected built app at $STAGED_APP" >&2
  exit 1
fi

echo "==> [2/4] Stopping running Mira.app (if active)..."
if pgrep -x Mira >/dev/null 2>&1; then
  osascript -e 'tell application "Mira" to quit' >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6; do
    pgrep -x Mira >/dev/null 2>&1 || break
    sleep 0.25
  done
  if pgrep -x Mira >/dev/null 2>&1; then
    pkill -x Mira >/dev/null 2>&1 || true
    sleep 0.25
  fi
fi

echo "==> [3/4] Installing to ${APP_DIR} and clearing quarantine..."
mkdir -p "$(dirname "$APP_DIR")"
rm -rf "$APP_DIR"
ditto "$STAGED_APP" "$APP_DIR"
xattr -dr com.apple.quarantine "$APP_DIR" 2>/dev/null || true
codesign --verify --deep --strict "$APP_DIR"

LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ -x "$LSREGISTER" ]; then
  "$LSREGISTER" -f "$APP_DIR" >/dev/null 2>&1 || true
fi
if command -v pluginkit >/dev/null 2>&1 && [ -d "$APP_DIR/Contents/PlugIns/MiraWidgets.appex" ]; then
  pluginkit -a "$APP_DIR/Contents/PlugIns/MiraWidgets.appex" >/dev/null 2>&1 || true
fi

if [ "$NO_LAUNCH" -eq 1 ]; then
  ELAPSED=$(( $(date +%s) - START_TS ))
  echo "==> [4/4] Installed ${APP_DIR} in ${ELAPSED}s (--no-launch)."
else
  echo "==> [4/4] Launching ${APP_DIR}..."
  open -a "$APP_DIR"
  ELAPSED=$(( $(date +%s) - START_TS ))
  echo "==> Ready: ${APP_DIR} launched in ${ELAPSED}s."
fi
