# Contributing to Mira

Thank you for your interest in **Mira**! Questions, architecture feedback, and workflow recipes are always welcome in [GitHub Discussions](https://github.com/Surfire/Mira/discussions).

## Prerequisites

- **Hardware & OS**: Apple Silicon Mac (`arm64`), **macOS 14 Sonoma** or newer
- **Rust Toolchain**: Pinned in [`rust-toolchain.toml`](rust-toolchain.toml) (Rust 2024 edition with `rustfmt` and `clippy`; auto-selected by `rustup`)
- **macOS App & Widgets**: Xcode Command Line Tools (`xcode-select --install`) for `swift`, `codesign`, `hdiutil`, `iconutil`, plus `librsvg` (`rsvg-convert`) and `ffmpeg` (`brew install ffmpeg librsvg`)
- **Python 3**: Python 3.11+ for verification scripts (`check-i18n.py`, `check-sanitized.py`, `smoke-*.py`) and isolated worker scripts under `workers/`
- **Optional Runtime Engines** (for live end-to-end verification):
  - `Splash` (`brew install incoai/tap/splash`) for local Apple Silicon LLM/VLM serving
  - Remote WSL2 / Linux CUDA host with passwordless SSH, NVIDIA drivers, and `uv`

## Local Development Setup

```sh
# 1. Build and run the Rust control plane
cargo build --locked
cargo run -- diagnose
cargo run -- serve

# 2. Build and launch the native macOS MenuBar app + WidgetKit bundle
bash scripts/build-macos-app.sh
open target/Mira.app

# 3. Run SwiftUI client tests
swift test --package-path macos/MiraApp --scratch-path target/swift-macos
```

## Engineering & MIT Axiomatic Design Principles

Before implementing a new feature, node adapter, config schema change, or API route, read [AGENTS.md](AGENTS.md) and check four design gates:

1. **Stay a Thin Control Plane**: Never reimplement inference engines inside Rust or merge conflicting Python ML dependencies into a single monolithic venv. Keep engines isolated behind clean HTTP / SSH / process boundaries.
2. **FR ↔ DP Independence**: Ensure new config fields, SQLite tables, or Web Studio controls do not couple unrelated functional requirements.
3. **Zero Hot-Path Tax**: Never add per-request disk walks, synchronous subprocess spawns, or blocking locks onto the 95% streaming LLM/VLM proxy hot path.
4. **Anchored Boundaries & Minimum Information Content**: Enforce eviction (`POST /v1/memory/release`), process-group teardown, loopback isolation, Bearer authentication, and privacy checks at real OS/protocol boundaries. Prefer smart defaults and progressive disclosure over config sprawl.

## Verification Gates

Run all relevant gates locally before opening a pull request (matching [`.github/workflows/ci.yml`](.github/workflows/ci.yml) using the Rust toolchain pinned in [`rust-toolchain.toml`](rust-toolchain.toml)):

```sh
# Rust formatting, lints, and deterministic unit/property tests
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked

# Shell, JS, Python syntax, bilingual i18n parity, privacy sanitization, and release readiness
bash -n scripts/build-macos-app.sh
sh -n scripts/package-release.sh
sh -n scripts/sync-wiki.sh
for f in web/app.js web/js/*.js; do node --check "$f"; done
python3 -B -m py_compile scripts/*.py workers/*.py
python3 -B scripts/check-i18n.py
python3 -B scripts/check-sanitized.py
python3 -B scripts/check-release-readiness.py --self-test
python3 -B scripts/check-release-readiness.py

# macOS SwiftUI client tests
swift test --package-path macos/MiraApp --scratch-path target/swift-macos
```

For runtime changes affecting local endpoints or remote WSL execution, also verify against live endpoints with `scripts/smoke-phase1.py` and `scripts/smoke-phase2.py`. Never mock out the unit under test to fake a passing regression test.

## Privacy & Sanitization Rules

- **Never commit personal data**: Do not commit personal macOS home paths, private LAN/Tailscale IP addresses or MagicDNS hostnames, personal `mira.toml` / `mira.db` files, cloned voice recordings, API tokens, or screenshots captured from a personal database.
- **Keep bilingual UI strings in sync**: Any Web Studio UI key added to `locales/zh-CN.json` must also be added to `locales/en-US.json` (enforced by `scripts/check-i18n.py`).
- **Editorial Design Parity**: Follow the Lumen Warm-Paper Light (`#F5F2ED` / `#C47B29`) and Warm-Dark (`#161618` / `#E09843`) palette with `4/8/12/16/24px` spacing in `web/` and `macos/MiraApp/`.

## Pull Request & Security Policy

- Keep PRs cohesive and scoped to one clear fix or feature, with regression tests that fail without the fix.
- Please report security or privacy vulnerabilities privately through GitHub Security Advisories as described in [SECURITY.md](SECURITY.md) rather than opening a public issue.

## License & Branding

By contributing to Mira, you agree that your contributions are licensed under the [MIT License](LICENSE). The **Mira** name and official logo/icon assets (`docs/brand/`) remain reserved for official releases from `Surfire/Mira`.
