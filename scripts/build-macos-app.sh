#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_DIR="$ROOT/macos/MiraApp"
SCRATCH_DIR="$ROOT/target/swift-macos"
WIDGET_BUILD_DIR="$ROOT/target/xcode-widgets"
WIDGET_PROJECT="$PKG_DIR/MiraWidgets.xcodeproj"
WIDGET_ENTITLEMENTS="$PKG_DIR/Sources/MiraWidgets/MiraWidgets.entitlements"
APP_ENTITLEMENTS="$PKG_DIR/MiraApp.entitlements"
DIST_DIR="$ROOT/dist"
APP_NAME="Mira.app"
APP_DIR="${MIRA_BUILD_APP_DIR:-$DIST_DIR/$APP_NAME}"
BRAND_DIR="$ROOT/docs/brand"
EMBED_DAEMON="${MIRA_EMBED_DAEMON:-auto}"
SIGN_IDENTITY="${MIRA_SIGN_IDENTITY:--}"
SIGN_KEYCHAIN="${MIRA_SIGN_KEYCHAIN:-}"

INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --install)
      INSTALL=1
      ;;
    -h|--help)
      echo "Usage: bash scripts/build-macos-app.sh [--install]"
      echo "  --install   Install dist/Mira.app to /Applications/Mira.app"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

VERSION="${MIRA_VERSION:-$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "$ROOT/Cargo.toml" 2>/dev/null || true)}"
if [[ -z "$VERSION" ]]; then
  VERSION="0.6.0"
fi

compute_bundle_version() {
  python3 - "$1" <<'PY'
import re, sys
ver = sys.argv[1].strip().lstrip("vV")
m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:-(.+))?$", ver)
if not m:
    print("10000")
    raise SystemExit(0)
major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
pre = (m.group(4) or "").lower()
if not pre:
    stage = 99
else:
    pm = re.match(r"^(alpha|beta|rc)[.-]?(\d+)?", pre)
    if pm:
        base = {"alpha": 10, "beta": 30, "rc": 50}[pm.group(1)]
        num = min(int(pm.group(2) or 0), 19)
        stage = base + num
    else:
        stage = 1
print(major * 1_000_000 + minor * 10_000 + patch * 100 + stage)
PY
}

if [[ -n "${MIRA_BUILD_NUMBER:-}" && "${MIRA_BUILD_NUMBER}" =~ ^[0-9]+$ ]]; then
  BUILD_VERSION="$MIRA_BUILD_NUMBER"
else
  BUILD_VERSION="$(compute_bundle_version "$VERSION")"
fi

echo "==> Building Mira.app v${VERSION} (build ${BUILD_VERSION}, release)..."
mkdir -p "$SCRATCH_DIR" "$(dirname "$APP_DIR")"

swift build \
  -c release \
  --package-path "$PKG_DIR" \
  --scratch-path "$SCRATCH_DIR"

BIN_DIR="$(swift build -c release --show-bin-path --package-path "$PKG_DIR" --scratch-path "$SCRATCH_DIR")"
BIN_PATH="$BIN_DIR/Mira"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "error: built binary not found at $BIN_PATH" >&2
  exit 1
fi

echo "==> Building MiraWidgets.appex v${VERSION} (Release)..."
WIDGET_APPEX=""
if command -v xcodebuild >/dev/null 2>&1 && [[ -d "$WIDGET_PROJECT" ]]; then
  mkdir -p "$WIDGET_BUILD_DIR"
  xcodebuild \
    -project "$WIDGET_PROJECT" \
    -target MiraWidgets \
    -configuration Release \
    -quiet \
    SYMROOT="$WIDGET_BUILD_DIR" \
    OBJROOT="$WIDGET_BUILD_DIR/Intermediates" \
    MARKETING_VERSION="$VERSION" \
    CURRENT_PROJECT_VERSION="$BUILD_VERSION" \
    CODE_SIGN_IDENTITY="-" \
    CODE_SIGNING_ALLOWED=YES \
    CODE_SIGNING_REQUIRED=NO \
    ARCHS="$(uname -m)" \
    ONLY_ACTIVE_ARCH=YES \
    build
  WIDGET_APPEX="$WIDGET_BUILD_DIR/Release/MiraWidgets.appex"
  if [[ ! -d "$WIDGET_APPEX" ]]; then
    echo "error: built widget extension not found at $WIDGET_APPEX" >&2
    exit 1
  fi
else
  echo "error: xcodebuild or $WIDGET_PROJECT not found; cannot build MiraWidgets.appex" >&2
  exit 1
fi

echo "==> Assembling $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources" "$APP_DIR/Contents/PlugIns"

cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/Mira"
chmod +x "$APP_DIR/Contents/MacOS/Mira"
printf 'APPL????' > "$APP_DIR/Contents/PkgInfo"

DAEMON_BIN="$ROOT/target/release/mira"
if [[ "$EMBED_DAEMON" == "1" && ! -x "$DAEMON_BIN" ]]; then
  echo "==> Building Rust daemon binary ($DAEMON_BIN)..."
  cargo build --release --locked --manifest-path "$ROOT/Cargo.toml"
fi
if [[ "$EMBED_DAEMON" != "0" && -x "$DAEMON_BIN" ]]; then
  mkdir -p "$APP_DIR/Contents/Helpers"
  cp "$DAEMON_BIN" "$APP_DIR/Contents/Helpers/mira"
  chmod +x "$APP_DIR/Contents/Helpers/mira"
fi

ditto "$WIDGET_APPEX" "$APP_DIR/Contents/PlugIns/MiraWidgets.appex"

if [[ -n "${MIRA_BUILD_APP_DIR:-}" ]]; then
  # Remove Mach-O debug maps only from the staged copies, before signing.
  xcrun strip -S -no_code_signature_warning "$APP_DIR/Contents/MacOS/Mira" \
    "$APP_DIR/Contents/PlugIns/MiraWidgets.appex/Contents/MacOS/MiraWidgets"
fi

if [[ ! -f "$BRAND_DIR/Mira.icns" ]]; then
  echo "error: missing app icon at $BRAND_DIR/Mira.icns" >&2
  exit 1
fi
cp "$BRAND_DIR/Mira.icns" "$APP_DIR/Contents/Resources/Mira.icns"

if [[ -d "$ROOT/workers" ]]; then
  mkdir -p "$APP_DIR/Contents/Resources/workers"
  cp "$ROOT"/workers/*.py "$APP_DIR/Contents/Resources/workers/"
  chmod +x "$APP_DIR"/Contents/Resources/workers/*.py
fi

SVG_MENUBAR="$BRAND_DIR/mira-menubar-template.svg"
PNG_MENUBAR_1X="$BRAND_DIR/MenuBarIcon.png"
PNG_MENUBAR_2X="$BRAND_DIR/MenuBarIcon@2x.png"
if [[ -f "$PNG_MENUBAR_1X" && -f "$PNG_MENUBAR_2X" ]]; then
  echo "==> Copying pre-rendered MenuBar template icons (18x18 & 36x36)..."
  cp "$PNG_MENUBAR_1X" "$APP_DIR/Contents/Resources/MenuBarIcon.png"
  cp "$PNG_MENUBAR_2X" "$APP_DIR/Contents/Resources/MenuBarIcon@2x.png"
else
  if [[ ! -f "$SVG_MENUBAR" ]]; then
    echo "error: missing menu bar template SVG at $SVG_MENUBAR" >&2
    exit 1
  fi

  echo "==> Rendering MenuBar template icons (18x18 & 36x36)..."
  if command -v rsvg-convert >/dev/null 2>&1; then
    rsvg-convert -w 18 -h 18 "$SVG_MENUBAR" -o "$APP_DIR/Contents/Resources/MenuBarIcon.png"
    rsvg-convert -w 36 -h 36 "$SVG_MENUBAR" -o "$APP_DIR/Contents/Resources/MenuBarIcon@2x.png"
  elif command -v qlmanage >/dev/null 2>&1 && command -v sips >/dev/null 2>&1; then
    TMP_RENDER="$(mktemp -d)"
    trap 'rm -rf "$TMP_RENDER"' EXIT
    qlmanage -t -s 72 -o "$TMP_RENDER" "$SVG_MENUBAR" >/dev/null 2>&1
    RENDERED_PNG="$TMP_RENDER/$(basename "$SVG_MENUBAR").png"
    sips -z 36 36 "$RENDERED_PNG" --out "$APP_DIR/Contents/Resources/MenuBarIcon@2x.png" >/dev/null
    sips -z 18 18 "$RENDERED_PNG" --out "$APP_DIR/Contents/Resources/MenuBarIcon.png" >/dev/null
  else
    echo "error: neither pre-rendered MenuBarIcon PNGs, rsvg-convert, nor qlmanage+sips is available" >&2
    exit 1
  fi
fi

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>zh_CN</string>
  <key>CFBundleDisplayName</key>
  <string>Mira</string>
  <key>CFBundleExecutable</key>
  <string>Mira</string>
  <key>CFBundleIconFile</key>
  <string>Mira</string>
  <key>CFBundleIdentifier</key>
  <string>io.mira.studio</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Mira</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${BUILD_VERSION}</string>
  <key>LSApplicationCategoryType</key>
  <string>public.app-category.developer-tools</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Mira uses your microphone to record voice cloning reference clips locally on your Mac. Audio never leaves your device.</string>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
  <key>CFBundleURLTypes</key>
  <array>
    <dict>
      <key>CFBundleTypeRole</key>
      <string>Viewer</string>
      <key>CFBundleURLName</key>
      <string>io.mira.studio.url</string>
      <key>CFBundleURLSchemes</key>
      <array>
        <string>mira</string>
      </array>
    </dict>
  </array>
</dict>
</plist>
PLIST

plutil -lint "$APP_DIR/Contents/Info.plist" >/dev/null

CODESIGN_ARGS=(--force --sign "$SIGN_IDENTITY")
APP_CODESIGN_ARGS=("${CODESIGN_ARGS[@]}")
if [[ "$SIGN_IDENTITY" != "-" ]]; then
  CODESIGN_ARGS+=(--options runtime --timestamp)
  if [[ -n "$SIGN_KEYCHAIN" ]]; then
    CODESIGN_ARGS+=(--keychain "$SIGN_KEYCHAIN")
  fi
  if [[ ! -f "$APP_ENTITLEMENTS" ]]; then
    echo "error: missing app entitlements at $APP_ENTITLEMENTS" >&2
    exit 1
  fi
  plutil -lint "$APP_ENTITLEMENTS" >/dev/null
  APP_CODESIGN_ARGS=("${CODESIGN_ARGS[@]}" --entitlements "$APP_ENTITLEMENTS")
fi

echo "==> Codesigning $APP_DIR (identity=${SIGN_IDENTITY}, inside-out)..."
if [[ -x "$APP_DIR/Contents/Helpers/mira" ]]; then
  codesign "${CODESIGN_ARGS[@]}" "$APP_DIR/Contents/Helpers/mira"
fi
codesign "${CODESIGN_ARGS[@]}" --entitlements "$WIDGET_ENTITLEMENTS" "$APP_DIR/Contents/PlugIns/MiraWidgets.appex"
codesign "${APP_CODESIGN_ARGS[@]}" "$APP_DIR"
codesign --verify --deep --strict "$APP_DIR"

echo "==> Built: $APP_DIR"
du -sh "$APP_DIR" "$APP_DIR/Contents/PlugIns/MiraWidgets.appex"

if [[ "$INSTALL" -eq 1 ]]; then
  TARGET_APP="/Applications/$APP_NAME"
  echo "==> Installing to $TARGET_APP..."
  rm -rf "$TARGET_APP"
  ditto "$APP_DIR" "$TARGET_APP"
  codesign --verify --deep --strict "$TARGET_APP"
  LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
  if [[ -x "$LSREGISTER" ]]; then
    "$LSREGISTER" -f "$TARGET_APP" >/dev/null 2>&1 || true
    sleep 0.5
  fi
  if command -v pluginkit >/dev/null 2>&1; then
    pluginkit -a "$TARGET_APP/Contents/PlugIns/MiraWidgets.appex" >/dev/null 2>&1 || true
  fi
  echo "==> Installed: $TARGET_APP"
fi
