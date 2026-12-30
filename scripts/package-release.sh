#!/bin/sh
# Package a clean macOS release bundle (Mira.app DMG/ZIP), standalone CLI tarball,
# SHA256SUMS, and update metadata (aligned with GitHub Releases + Homebrew Cask distribution).
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: MIRA_SIGN_IDENTITY=... [MIRA_NOTARY_PROFILE=...] $0 OUTPUT_DIRECTORY RELEASE_NOTES.txt" >&2
    echo "   or: MIRA_ALLOW_UNSIGNED=1 $0 OUTPUT_DIRECTORY RELEASE_NOTES.txt" >&2
    exit 2
fi

ALLOW_UNSIGNED="${MIRA_ALLOW_UNSIGNED:-0}"
if [ "$ALLOW_UNSIGNED" = "1" ]; then
    unset MIRA_SIGN_IDENTITY MIRA_SIGN_KEYCHAIN MIRA_NOTARY_PROFILE
else
    : "${MIRA_SIGN_IDENTITY:?Set MIRA_SIGN_IDENTITY (or MIRA_ALLOW_UNSIGNED=1 for community ad-hoc build)}"
fi

mkdir -p "$1"
out=$(cd "$1" && pwd -P)
absolute_path() { /usr/bin/python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=True))' "$1"; }
notes=$(absolute_path "$2")

cd "$(dirname "$0")/.."
[ "$(uname -m)" = arm64 ] || { echo "Package releases on Apple Silicon (arm64)." >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/mira-release.XXXXXXXX")
trap 'rm -rf "$work"' EXIT

echo "==> Building Rust release binary (mira)..."
root=$(pwd -P)
cargo_home=${CARGO_HOME:-"$HOME/.cargo"}
# Official releases always embed exact git SHA, dirty status, and UTC RFC3339 build timestamp.
export MIRA_RELEASE_META="${MIRA_RELEASE_META:-1}"
# Dependency panic locations also embed source paths. Keep each map a single
# rustc argument even when the checkout or Cargo cache contains spaces.
/usr/bin/python3 - "$HOME" "$cargo_home" "$root" <<'PY'
import json, os, sys

maps = [
    f"--remap-path-prefix={path}={dest}"
    for source, dest in zip(sys.argv[1:], ("home", "cargo", "."))
    for path in sorted({os.path.abspath(source), os.path.realpath(source)})
]
args = ["cargo", "build", "--release", "--locked"]
env = os.environ
if "CARGO_ENCODED_RUSTFLAGS" in env or "RUSTFLAGS" in env:
    sep = "\x1f"
    flags = env.get("CARGO_ENCODED_RUSTFLAGS", sep.join(env.get("RUSTFLAGS", "").split()))
    env["CARGO_ENCODED_RUSTFLAGS"] = sep.join(([flags] if flags else []) + maps)
else:
    args += ["--config", "build.rustflags=" + json.dumps(maps, ensure_ascii=False)]
os.execvp("cargo", args)
PY
daemon_bin="$root/target/release/mira"
[ -x "$daemon_bin" ] || { echo "error: missing Rust binary at $daemon_bin" >&2; exit 1; }

app="$work/Mira.app"
MIRA_EMBED_DAEMON=1 MIRA_BUILD_APP_DIR="$app" bash scripts/build-macos-app.sh

cli_stage="$work/mira-cli"
mkdir -p "$cli_stage/skills/mira" "$cli_stage/workers"
cp "$daemon_bin" "$cli_stage/mira"
chmod +x "$cli_stage/mira"
cp workers/*.py "$cli_stage/workers/"
chmod +x "$cli_stage"/workers/*.py
cp skills/mira/SKILL.md "$cli_stage/skills/mira/SKILL.md"
cp README.md LICENSE "$cli_stage/"

# Check both distribution inputs before anything can be submitted for notarization.
/usr/bin/python3 - "$work" "$HOME" "$cargo_home" "$root" <<'PY'
import os, sys
from pathlib import Path

stage = Path(sys.argv[1])
prefixes = {os.fsencode(p) for s in sys.argv[1:] for p in (os.path.abspath(s), os.path.realpath(s))}
for path in stage.rglob("*"):
    if path.is_file():
        data = path.read_bytes()
        if any(prefix in data for prefix in prefixes):
            raise SystemExit(f"error: private build path in {path.relative_to(stage)}")
PY

# Notarize public Developer ID app bundle before creating DMG and computing published digests.
if [ "$ALLOW_UNSIGNED" != "1" ] && [ -n "${MIRA_NOTARY_PROFILE:-}" ]; then
    /usr/bin/ditto -c -k --keepParent "$app" "$work/notarize.zip"
    xcrun notarytool submit "$work/notarize.zip" --keychain-profile "$MIRA_NOTARY_PROFILE" --wait
    xcrun stapler staple "$app"
fi

# Package clean drag-and-drop DMG (and sign + notarize + staple in Path A).
dmg_stage="$work/dmg-root"
mkdir -p "$dmg_stage"
/usr/bin/ditto "$app" "$dmg_stage/Mira.app"
ln -s /Applications "$dmg_stage/Applications"
dmg_path="$work/Mira-macos-arm64.dmg"
/usr/bin/hdiutil create -volname "Mira" -srcfolder "$dmg_stage" -ov -format UDZO "$dmg_path" >/dev/null
if [ "$ALLOW_UNSIGNED" != "1" ] && [ -n "${MIRA_SIGN_IDENTITY:-}" ]; then
    if [ -n "${MIRA_SIGN_KEYCHAIN:-}" ]; then
        /usr/bin/codesign --force --sign "$MIRA_SIGN_IDENTITY" --timestamp --keychain "$MIRA_SIGN_KEYCHAIN" "$dmg_path"
    else
        /usr/bin/codesign --force --sign "$MIRA_SIGN_IDENTITY" --timestamp "$dmg_path"
    fi
    if [ -n "${MIRA_NOTARY_PROFILE:-}" ]; then
        xcrun notarytool submit "$dmg_path" --keychain-profile "$MIRA_NOTARY_PROFILE" --wait
        xcrun stapler staple "$dmg_path"
    fi
fi

# Package standalone CLI/daemon tarball (for headless / SSH / CLI-only users).
if [ "$ALLOW_UNSIGNED" != "1" ] && [ -n "${MIRA_SIGN_IDENTITY:-}" ]; then
    if [ -n "${MIRA_SIGN_KEYCHAIN:-}" ]; then
        /usr/bin/codesign --force --sign "$MIRA_SIGN_IDENTITY" --options runtime --timestamp --keychain "$MIRA_SIGN_KEYCHAIN" "$cli_stage/mira"
    else
        /usr/bin/codesign --force --sign "$MIRA_SIGN_IDENTITY" --options runtime --timestamp "$cli_stage/mira"
    fi
else
    /usr/bin/codesign --force --sign - "$cli_stage/mira"
fi
COPYFILE_DISABLE=1 /usr/bin/tar -czf "$work/mira-cli-macos-arm64.tar.gz" \
    --uid 0 --gid 0 --numeric-owner -C "$cli_stage" .

# Build deterministic ZIP of Mira.app and generate mira-update.json.
/usr/bin/python3 - "$work" "$notes" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import stat
import sys
import zipfile

work, notes = map(Path, sys.argv[1:])
app = work / "Mira.app"
archive = work / "Mira-macos-arm64.zip"
with zipfile.ZipFile(archive, "w") as zf:
    # Fixed timestamps, sorted UTF-8 paths, no host xattrs; preserve modes and symlinks.
    for path in [app, *sorted(app.rglob("*"))]:
        mode = path.lstat().st_mode
        entry = zipfile.ZipInfo(
            path.relative_to(work).as_posix() + ("/" if stat.S_ISDIR(mode) else "")
        )
        entry.create_system = 3  # UNIX
        entry.external_attr = mode << 16
        if stat.S_ISLNK(mode):
            zf.writestr(entry, os.fsencode(os.readlink(path)))
        elif stat.S_ISDIR(mode):
            zf.writestr(entry, b"")
        else:
            entry.compress_type = zipfile.ZIP_DEFLATED
            with path.open("rb") as src, zf.open(entry, "w") as dst:
                shutil.copyfileobj(src, dst)

digest = hashlib.sha256()
with archive.open("rb") as stream:
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)

info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
version = str(info["CFBundleShortVersionString"]).strip()
build = str(info["CFBundleVersion"]).strip()
prerelease = "-" in version
manifest = {
    "version": version,
    "build": build,
    "prerelease": prerelease,
    "sha256": digest.hexdigest(),
    "url": f"https://github.com/Surfire/Mira/releases/download/v{version}/{archive.name}",
    "notes": notes.read_text(encoding="utf-8").strip(),
}
(work / "mira-update.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(f"{archive.name} SHA-256: {manifest['sha256']}")
PY

assets="Mira-macos-arm64.dmg Mira-macos-arm64.zip mira-cli-macos-arm64.tar.gz mira-update.json"

# Generate SHA256SUMS.txt over bare filenames so `shasum -a 256 -c` verifies cleanly anywhere.
(cd "$work" && /usr/bin/shasum -a 256 $assets > SHA256SUMS.txt)

for asset in $assets SHA256SUMS.txt; do
    mv -f "$work/$asset" "$out/$asset"
done
printf 'Release assets (%s): %s\n' "$([ "$ALLOW_UNSIGNED" = "1" ] && echo "ad-hoc" || echo "signed")" "$out"
