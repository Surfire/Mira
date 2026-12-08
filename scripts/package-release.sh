#!/bin/sh
# Package a clean macOS release bundle (Mira.app DMG/ZIP), standalone CLI tarball,
# SHA256SUMS, and update feed (aligned with Lumen's Path A / Path B release pipeline).
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: MIRA_SIGN_IDENTITY=... MIRA_MANIFEST_KEY=... $0 OUTPUT_DIRECTORY RELEASE_NOTES.txt" >&2
    echo "   or: MIRA_ALLOW_UNSIGNED=1 $0 OUTPUT_DIRECTORY RELEASE_NOTES.txt" >&2
    exit 2
fi

ALLOW_UNSIGNED="${MIRA_ALLOW_UNSIGNED:-0}"
if [ "$ALLOW_UNSIGNED" = "1" ]; then
    unset MIRA_SIGN_IDENTITY MIRA_SIGN_KEYCHAIN MIRA_NOTARY_PROFILE
else
    : "${MIRA_SIGN_IDENTITY:?Set MIRA_SIGN_IDENTITY (or MIRA_ALLOW_UNSIGNED=1 for community ad-hoc build)}"
    : "${MIRA_MANIFEST_KEY:?Set MIRA_MANIFEST_KEY to the PEM private key of the app signing identity}"
fi

mkdir -p "$1"
out=$(cd "$1" && pwd -P)
absolute_path() { /usr/bin/python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=True))' "$1"; }
notes=$(absolute_path "$2")
key=
if [ "$ALLOW_UNSIGNED" != "1" ]; then
    key=$(absolute_path "$MIRA_MANIFEST_KEY")
fi

cd "$(dirname "$0")/.."
[ "$(uname -m)" = arm64 ] || { echo "Package releases on Apple Silicon (arm64)." >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/mira-release.XXXXXXXX")
trap 'rm -rf "$work"' EXIT

echo "==> Building Rust release binary (mira)..."
cargo build --release --locked
daemon_bin="$(pwd -P)/target/release/mira"
[ -x "$daemon_bin" ] || { echo "error: missing Rust binary at $daemon_bin" >&2; exit 1; }

app="$work/Mira.app"
MIRA_EMBED_DAEMON=1 MIRA_BUILD_APP_DIR="$app" bash scripts/build-macos-app.sh

# Notarize public Developer ID releases before computing published digests.
if [ "$ALLOW_UNSIGNED" != "1" ] && [ -n "${MIRA_NOTARY_PROFILE:-}" ]; then
    /usr/bin/ditto -c -k --keepParent "$app" "$work/notarize.zip"
    xcrun notarytool submit "$work/notarize.zip" --keychain-profile "$MIRA_NOTARY_PROFILE" --wait
    xcrun stapler staple "$app"
fi

# Package clean drag-and-drop DMG before ZIP archive generation.
dmg_stage="$work/dmg-root"
mkdir -p "$dmg_stage"
/usr/bin/ditto "$app" "$dmg_stage/Mira.app"
ln -s /Applications "$dmg_stage/Applications"
/usr/bin/hdiutil create -volname "Mira" -srcfolder "$dmg_stage" -ov -format UDZO "$work/Mira-macos-arm64.dmg" >/dev/null

# Package standalone CLI/daemon tarball (for headless / SSH / CLI-only users).
cli_stage="$work/mira-cli"
mkdir -p "$cli_stage/skills/mira" "$cli_stage/workers"
cp "$daemon_bin" "$cli_stage/mira"
chmod +x "$cli_stage/mira"
if [ "$ALLOW_UNSIGNED" != "1" ] && [ -n "${MIRA_SIGN_IDENTITY:-}" ]; then
    if [ -n "${MIRA_SIGN_KEYCHAIN:-}" ]; then
        /usr/bin/codesign --force --sign "$MIRA_SIGN_IDENTITY" --options runtime --timestamp --keychain "$MIRA_SIGN_KEYCHAIN" "$cli_stage/mira"
    else
        /usr/bin/codesign --force --sign "$MIRA_SIGN_IDENTITY" --options runtime --timestamp "$cli_stage/mira"
    fi
else
    /usr/bin/codesign --force --sign - "$cli_stage/mira"
fi
cp workers/*.py "$cli_stage/workers/"
chmod +x "$cli_stage"/workers/*.py
cp skills/mira/SKILL.md "$cli_stage/skills/mira/SKILL.md"
cp README.md LICENSE "$cli_stage/"
COPYFILE_DISABLE=1 tar -czf "$work/mira-cli-macos-arm64.tar.gz" -C "$cli_stage" .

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
if [ "$ALLOW_UNSIGNED" != "1" ]; then
    # OpenSSL rejects keys that do not match the leaf certificate of the actual signed bundle.
    /usr/bin/codesign -d --extract-certificates="$work/cert-" "$app"
    /usr/bin/openssl x509 -inform DER -in "$work/cert-0" -out "$work/leaf.pem"
    /usr/bin/openssl cms -sign -binary -nodetach -md sha256 -outform DER \
        -signer "$work/leaf.pem" -inkey "$key" -in "$work/mira-update.json" -out "$work/mira-update.json.cms"
    assets="$assets mira-update.json.cms"
fi

# Generate SHA256SUMS.txt over bare filenames so `shasum -a 256 -c` verifies cleanly anywhere.
(cd "$work" && /usr/bin/shasum -a 256 $assets > SHA256SUMS.txt)

for asset in $assets SHA256SUMS.txt; do
    mv -f "$work/$asset" "$out/$asset"
done
printf 'Release assets (%s): %s\n' "$([ "$ALLOW_UNSIGNED" = "1" ] && echo "ad-hoc" || echo "signed")" "$out"
