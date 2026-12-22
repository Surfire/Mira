#!/bin/sh
set -eu

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOKS_DIR="$REPO_ROOT/.githooks"

if [ ! -d "$HOOKS_DIR" ]; then
  printf 'error: hooks directory not found: %s\n' "$HOOKS_DIR" >&2
  exit 1
fi

for hook in "$HOOKS_DIR"/*; do
  if [ -f "$hook" ]; then
    chmod +x "$hook"
  fi
done

git -C "$REPO_ROOT" config core.hooksPath .githooks
printf 'Installed Git hooks (core.hooksPath=%s)\n' "$(git -C "$REPO_ROOT" config --get core.hooksPath)"
