# Mira Engineering & Anti-Over-Defense Guidelines

This repository implements **Mira**, a personal multi-node, multimodal local AI hub built with a Rust control-plane core (`src/`), an embedded lightweight Web Studio (`web/`), and isolated external inference engines/workers (`Splash`, `MLX-Audio`, `Qwen3-ASR`, ephemeral `WSL CUDA`, and `Colab`).

## 6 Anti-Over-Defense Red Lines (Mandatory)

1. **Never reimplement inference engines; stay a thin, reliable control plane.**
   - Delegate inference to specialized engines (`Splash`, `mlx-audio`, `Qwen3-ASR`, ephemeral `uv` CUDA scripts, optional Colab HTTP gate) over clean HTTP/SSH/process boundaries.
   - Never merge conflicting Python ML dependencies into the Rust core or into a single monolithic venv.

2. **Guard ONLY real security, privacy, and resource boundaries; zero hot-path tax.**
   - Non-negotiable boundaries: loopback/Tailscale network isolation, Bearer token verification on API routes, zero leakage of private configs/voices/IPs/paths into the public MIT repo, and never evicting an in-flight model or leaving orphan GPU processes after cancellation.
   - Outside those boundaries, never add per-request disk walks, synchronous subprocesses, or unnecessary locks onto the 95% hot path (streaming LLM/VLM proxy).

3. **Single source of truth; no split-brain state.**
   - Disk + live engine `/status` are authoritative for model residency; SQLite (`mira.db`) is authoritative for job history and compute telemetry ledgers. Never maintain competing manual lists alongside adaptive discovery.

4. **Obey task scope and Non-Goals strictly.**
   - Keep each phase cohesive and verifiable. Do not add speculative abstractions, extra config flags, or unrequested background daemons.

5. **Deletion and simplification are encouraged.**
   - Prefer deleting brittle glue and collapsing duplicate routes over layering more wrappers.

6. **Real verification & regression tests only.**
   - Core state machines (`arbiter`, `jobs`, `discovery`) must have deterministic unit and property tests.
   - Runtime changes must be verified against real local endpoints via `scripts/smoke-*.py`; never fake passes by mocking the unit under test.

## MIT Axiomatic Design Gate (Mandatory for New Features & Architecture Changes)

Before implementing any new feature, schema change, node adapter, or API contract:
1. **FR <-> DP Independence**: Does any config field, state table, or UI control couple unrelated requirements?
2. **Zero Hot-Path Tax**: Does a low-frequency feature (telemetry, discovery, remote wake) add latency to warm LLM streaming?
3. **Minimum Information Content**: Can smart defaults + progressive disclosure solve the need without cluttering the UI or config?
4. **Anchored Boundaries**: Are eviction, cancellation, and privacy checks enforced at real OS/protocol boundaries (`POST /v1/memory/release`, process-group teardown, `check-sanitized.py`)?

## Design System Parity (`Lumen` Editorial Tokens)

- Follow the Editorial Warm-Paper Light (`#F5F2ED` / `#FAF8F5` / `#FFFFFF` / `#C47B29`) and Warm-Dark (`#161618` / `#1C1C1F` / `#232327` / `#E09843`) palette with strict `4/8/12/16/24px` spacing and bilingual `zh-CN` / `en-US` localization verified by `scripts/check-i18n.py`.

## Verification & Release Gates

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 -B scripts/check-i18n.py
python3 -B scripts/check-sanitized.py
python3 -B scripts/check-release-readiness.py
swift test --package-path macos/MiraApp --scratch-path target/swift-macos
```

### macOS Local-First CI Verification

- Developers and AI agents on Apple Silicon macOS should run `scripts/local-verify-macos.sh --attest` (or `scripts/local-verify-macos.sh --attest --push` on a non-`main` feature branch) when pushing or opening PRs.
- It executes the full macOS + static verification suite locally (on a clean working tree) and posts an owner-authenticated, exact-tree-bound `mira/local-macos-verified` Commit Status (`tree=<HEAD^{tree}>`).
- On `pull_request`, `.github/workflows/ci.yml` verifies this status fail-closed via `scripts/check-verified-ci.py check-local-macos` and skips the redundant cloud `macos` runner (`0s` macOS queue time). Apply the `force-cloud-macos` PR label to force a cloud macOS run; pushes to `main` always run cloud `macos` to keep release caches warm.

- Every **RC / GA release** MUST follow the 5-stage checklist in [docs/RELEASING.md](docs/RELEASING.md) (syncing `skills/mira/SKILL.md`, `CHANGELOG.md`, `README*`, and bilingual `wiki/*.md`, passing `scripts/check-release-readiness.py` preflight before tagging, and running `scripts/sync-wiki.sh --push` + `check-release-readiness.py --post-release` after GA publish).
