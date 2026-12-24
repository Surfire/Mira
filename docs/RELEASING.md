# 发布与分发指南（Releasing Mira）

Mira 对齐 [Lumen](https://github.com/Surfire/Lumen) 的双轨标准化发布流水线，支持 **RC 预发布验证（`vX.Y.Z-rc.N`）** 与 **GA 正式发版（`vX.Y.Z`）**，同时兼容 **Path B（无开发者账号社区分发）** 与 **Path A（Apple Developer ID 签名 + 公证）**，共用 [`.github/workflows/release.yml`](../.github/workflows/release.yml)、[`scripts/package-release.sh`](../scripts/package-release.sh)、[`scripts/check-release-readiness.py`](../scripts/check-release-readiness.py) 与 [`scripts/sync-wiki.sh`](../scripts/sync-wiki.sh)。

> **强制铁律**：任何 **RC / GA 正式发布**在打 tag 推送前，必须先跑通自动化门禁 [`scripts/check-release-readiness.py`](../scripts/check-release-readiness.py)，并将完整发布包清单呈交项目维护者明确确认后方可放行，**禁止未经确认自动打标发布**。

---

## 一、标准化五阶段发版强门禁 Checklist（每次发版逐项打钩）

### 阶段 1：代码、版本号与本机实机验证（RC & GA 必做）
- [ ] **上游核心组件新鲜度巡检**（发版前先核对运行态依赖是否滞后或引入新参数）：
  - 运行 `python3 -B scripts/check-upstream.py`（可加 `--json` 或 `--strict`），检查 `splash`、`mlx` / `mlx-audio`、`uv` 以及 `Cargo.lock` 直接依赖的新鲜度；
  - 执行 `cargo update --dry-run` 确认补丁/次版本更新范围，避免无意引入破坏性大版本升级；
  - 若 `splash` 有新版本，核对 `splash serve --help` 新增或变更的 CLI 参数与 [`src/arbiter.rs`](../src/arbiter.rs) 中的探测/上限逻辑是否对齐。
- [ ] **3 处版本号同步一致**（`CFBundleVersion` 由 [`scripts/build-macos-app.sh`](../scripts/build-macos-app.sh) 自动派生单调整数）：
  - [`Cargo.toml`](../Cargo.toml)（`[package].version`）
  - [`Cargo.lock`](../Cargo.lock)（`[[package]] name = "mira"`，执行 `cargo check` 同步）
  - [`scripts/build-macos-app.sh`](../scripts/build-macos-app.sh)（回退 `VERSION="..."` 与 `Cargo.toml` 保持一致）
- [ ] **全量编译与静态/单元测试门禁全绿**：
  ```sh
  cargo fmt --check
  cargo clippy --locked --all-targets -- -D warnings
  cargo test --locked
  python3 -B -m py_compile scripts/*.py workers/*.py
  python3 -B scripts/check-i18n.py
  python3 -B scripts/check-sanitized.py
  swift test --package-path macos/MiraApp --scratch-path target/swift-macos
  ```
- [ ] **本机端到端实机验证（不可用 Mock 替代）**：
  - 切换前确认工作台无进行中的请求，任务队列无排队或运行中的任务，再退出 Mira.app。若旧核心为独立进程，核对可执行路径和监听 PID，向该核心发送 SIGTERM 并确认端口已释放。
  - 使用 `cargo build --release --locked && MIRA_EMBED_DAEMON=1 bash scripts/build-macos-app.sh --install` 安装 App 和内嵌核心。
  - 单独切换常驻服务。CLI 管理的标签为 `local.mira.gateway`，可用 `mira daemon install --bin /Applications/Mira.app/Contents/Helpers/mira` 指向新版核心。已有 `local.mira.daemon` 的环境沿用现有标签，核对其可执行路径后重启。
  - 启动 Mira.app 前后，确认 LaunchAgent PID 与配置端口的监听 PID 一致（`launchctl print` 和 `lsof -nP -iTCP:<端口> -sTCP:LISTEN`），并核对该进程的可执行路径。跑通 `mira diagnose --json`、`mira status --json` 与 `scripts/smoke-control-plane.py`。
  - 涉及 Splash / 语音 / 媒体引擎或 API 改动时，对真实本地 Splash、TTS/ASR 连续请求及新端点完成实机验证，确认无新增崩溃报告（`~/Library/Logs/DiagnosticReports/`）与测试日志泄漏（`~/.local/share/mira/logs/`）。

### 阶段 2：Agent Skill、CLI/MCP 契约与双语文档同步（GA 正式版必做）
- [ ] **[`CHANGELOG.md`](../CHANGELOG.md)**：开发阶段允许顶部保留 `## Unreleased / 未发布`，无参数预检仍核对其下首个版本。RC 与 GA 均须将未发布内容整理到顶部 `## v<X.Y.Z>`，显式 `--version` 和发布后预检要求该版本排在首位。
- [ ] **[`skills/mira/SKILL.md`](../skills/mira/SKILL.md)**：核对所有 `mira` CLI 子命令、全部 MCP 工具清单与数量（`src/cli/mcp.rs`）、核心路由红线及排障日志路径，保持高信噪比精简；在构建二进制前完成更新以确保 `include_str!` 内嵌最新 Skill。
- [ ] **[`README.md`](../README.md) & [`README.en.md`](../README.en.md)**：同步版本亮点、Splash / MLX / WSL 实测指标、CLI 速查表与构建验证命令。
- [ ] **双语 Wiki [`wiki/*.md`](../wiki/Home.md)**：同步更新 `Home.md`、`_Footer.md`、`{zh,en}-Getting-Started.md` 及对应功能指南（确保版本号、默认参数与 CLI 示例全部与当前版本一致，不留旧版本号）。

### 阶段 3：发版前自动化预检 + 人工确认放行（不可跳过）
- [ ] 运行发版前自动校验脚本，**0 报错**：
  ```sh
  python3 -B scripts/check-release-readiness.py --version <X.Y.Z>
  ```
- [ ] （可选但推荐）本机干跑校验完整打包链与 SHA-256：
  ```sh
  printf 'Release notes preview\n' > /tmp/mira-notes.txt
  MIRA_ALLOW_UNSIGNED=1 sh scripts/package-release.sh /tmp/mira-dist /tmp/mira-notes.txt
  (cd /tmp/mira-dist && shasum -a 256 -c SHA256SUMS.txt)
  ```
- [ ] 汇总发布摘要（改动范围、门禁与实机 E2E 指标、Release Notes 草稿）交由维护者明确确认 **「确认发布」**。

### 阶段 4：合并、打标与流水线监控
- [ ] 合并至 `main` 并推送 `origin/main`；确保工作区干净。
- [ ] **避免 `macos-15` 槽位抢占**：若 `origin/main` 刚触发重复的 `CI` push run 且同树已通过 PR/本地验证，可取消重复的 `ci.yml` run（`Release` 工作流会再跑全套门禁）或待其完成后再推 Tag：
  ```sh
  gh run list --workflow=ci.yml --branch main --limit 3
  # 如需释放 macos-15 槽位：
  gh run cancel <run_id>
  ```
- [ ] 在 `origin/main` 对应提交上打附注标签并推送，触发 [`.github/workflows/release.yml`](../.github/workflows/release.yml)：
  ```sh
  git tag -a v<X.Y.Z> <main_sha> -m "Mira v<X.Y.Z>: <summary>"
  git push origin v<X.Y.Z>
  ```
  - 预发布标签含 `-`（如 `v0.2.2-rc.1`）自动标记为 **Prerelease** 并安全跳过 `Surfire/homebrew-tap` 稳定通道同步。
  - GA 正式标签（如 `v0.2.2`）自动发布正式 GitHub Release 并同步 `Surfire/homebrew-tap/Casks/mira.rb`。
- [ ] 确认 `Release` 工作流的 `build-macos` 和 `publish` 成功。RC 确认跳过 Homebrew Cask 同步，GA 确认同步成功。

### 阶段 5：发版后收尾与线上复核

- [ ] **RC 与 GA** 均下载 5 项附件到同一目录并运行 `shasum -a 256 -c SHA256SUMS.txt`。
- [ ] 运行 `python3 -B scripts/check-release-readiness.py --version <版本> --post-release`。RC 校验发布类型、附件及更新清单。GA 先完成以下发布同步，线上复核会同时检查 Homebrew Tap 和 Wiki。
- [ ] 视需要用完整双语 Release Notes 润色 GitHub Release 正文（确保附件清单与实际产物一致）。
- [ ] **仅 GA 推送同步线上 GitHub Wiki**：
  ```sh
  sh scripts/sync-wiki.sh --push -m "docs(wiki): publish bilingual Mira v<X.Y.Z> Wiki"
  ```
- [ ] **仅 GA 同步本机各 Agent Skill 目录**（使 Pi / Agents / Claude Code / Codex 立刻使用新版 `SKILL.md`）：
  ```sh
  mira skill install --target all
  ```

---

## 二、产物清单（macOS Apple Silicon `arm64`）

每次发布均会自动校验并上传以下 5 项附件：
- `Mira-macos-arm64.dmg` — 拖拽安装镜像（内含 `Mira.app`、`MiraWidgets.appex` 桌面小组件以及内嵌的 `Contents/Helpers/mira` 后台核心；Path A 下自动完成 DMG 签名、公证与 `xcrun stapler staple`）
- `Mira-macos-arm64.zip` — 确定性打包 ZIP（供 Homebrew Cask 与校验使用）
- `mira-cli-macos-arm64.tar.gz` — 独立 CLI / 守护进程压缩包（含 `mira` 二进制、`workers/*.py` 与 `skills/mira/SKILL.md`）
- `mira-update.json` — 版本元数据清单（含 `version`、`build`、`prerelease`、`sha256`、`url`、`notes`）
- `SHA256SUMS.txt` — 全部产物的 SHA-256 校验文件

### 社区无签名构建（Path B）首次启动说明
拖拽 `Mira.app` 至 `/Applications` 后，若 macOS 提示“无法验证开发者/已损坏”，在终端执行一次：
```sh
xattr -dr com.apple.quarantine /Applications/Mira.app
```
或通过 Homebrew Cask 一步安装并跳过隔离属性：
```sh
brew install --cask --no-quarantine surfire/tap/mira
```

---

## 三、升级到 Path A（Developer ID 签名 + 公证，零流程改动）

在 GitHub Repository Secrets 配置以下密钥后，`release.yml` 自动切换至 Path A（对 `Mira.app`、`MiraWidgets.appex`、`Contents/Helpers/mira`、CLI 二进制与 `Mira-macos-arm64.dmg` 进行签名与公证装订）：

| Secret | 用途 |
| :--- | :--- |
| `APPLE_CERT_P12_BASE64` | Base64 编码的 Developer ID `.p12` 证书 |
| `APPLE_CERT_PASSWORD` | `.p12` 导入密码 |
| `MIRA_SIGN_IDENTITY` | 签名身份名称（如 `Developer ID Application: ...`） |
| `APPLE_NOTARY_KEY_ID` / `APPLE_NOTARY_ISSUER_ID` / `APPLE_NOTARY_KEY_P8` | （可选）启用 `xcrun notarytool` 对 `Mira.app` 与 `Mira-macos-arm64.dmg` 自动公证与 `stapler staple` 装订 |
| `HOMEBREW_TAP_DEPLOY_KEY` | （推荐 · 永不过期）`Surfire/homebrew-tap` 专属可写 SSH Deploy Key 私钥，GA 发版自动同步 `Casks/mira.rb` |
| `HOMEBREW_TAP_TOKEN` | （可选回退）具备 `Surfire/homebrew-tap` 写权限的 PAT，未设置 Deploy Key 时使用 |
