#!/usr/bin/env sh
# Sync wiki/*.md in this repository to the GitHub Wiki repository (Surfire/Mira.wiki.git).
#
# Usage:
#   sh scripts/sync-wiki.sh            # Dry-run: clone wiki repo, stage changes, show diff (no push)
#   sh scripts/sync-wiki.sh --push     # Commit and push changes to GitHub Wiki
#   sh scripts/sync-wiki.sh --push -m "docs(wiki): publish bilingual Mira v0.2.2 Wiki"
#
# Note: GitHub requires initializing the Wiki tab once in the web UI (create the first page)
# before https://github.com/Surfire/Mira.wiki.git can be cloned.

set -eu

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
WIKI_SRC="$REPO_ROOT/wiki"
WIKI_URL="${MIRA_WIKI_URL:-https://github.com/Surfire/Mira.wiki.git}"
PUSH=0
COMMIT_MSG="docs(wiki): sync bilingual Mira Wiki"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --push)
      PUSH=1
      shift
      ;;
    -m|--message)
      if [ "$#" -lt 2 ]; then
        echo "Error: $1 requires a commit message" >&2
        exit 1
      fi
      COMMIT_MSG="$2"
      shift 2
      ;;
    --url)
      if [ "$#" -lt 2 ]; then
        echo "Error: $1 requires a git URL" >&2
        exit 1
      fi
      WIKI_URL="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [ ! -d "$WIKI_SRC" ]; then
  echo "Error: wiki source directory not found at $WIKI_SRC" >&2
  exit 1
fi

TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/mira-wiki-sync.XXXXXX")
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "Cloning $WIKI_URL ..."
if ! git clone --depth 1 "$WIKI_URL" "$TMP_DIR/repo"; then
  echo "" >&2
  echo "Failed to clone $WIKI_URL." >&2
  echo "If this is the first time publishing the Wiki, open https://github.com/Surfire/Mira/wiki" >&2
  echo "and create a placeholder Home page once to initialize the GitHub Wiki Git repository." >&2
  exit 1
fi

# Remove stale top-level .md files in wiki repo before copying current source pages.
find "$TMP_DIR/repo" -maxdepth 1 -type f -name '*.md' -delete
cp "$WIKI_SRC"/*.md "$TMP_DIR/repo/"

cd "$TMP_DIR/repo"
git add -A

if git diff --cached --quiet; then
  echo "Wiki is already up to date. Nothing to commit."
  exit 0
fi

echo "Pending Wiki changes:"
git status --short
git diff --cached --stat

if [ "$PUSH" -eq 1 ]; then
  git commit -m "$COMMIT_MSG"
  git push origin HEAD
  echo "Successfully pushed Wiki to $WIKI_URL"
else
  echo ""
  echo "Dry-run complete (nothing pushed). Re-run with '--push' to publish."
fi
