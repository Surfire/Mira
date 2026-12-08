# 发布与分发指南（Releasing Mira）

Mira 对齐 [Lumen](https://github.com/Surfire/Lumen) 的双轨发布流水线，支持 **RC 预发布验证（`vX.Y.Z-rc.N`）** 与 **GA 正式发版（`vX.Y.Z`）**，同时兼容 **Path B（无开发者账号社区分发）** 与 **Path A（Apple Developer ID 签名 + 公证）**，共用同一套 GitHub Actions 工作流（[`.github/workflows/release.yml`](../.github/workflows/release.yml)）与打包脚本（[`scripts/package-release.sh`](../scripts/package-release.sh)）。

---

## 1. RC 预发布与 GA 正式版流程

版本号统一以 [`Cargo.toml`](../Cargo.toml) 中的 `version` 为单一真相源。[`scripts/build-macos-app.sh`](../scripts/build-macos-app.sh) 会自动写入 `CFBundleShortVersionString`，并由版本号派生单调递增的纯数字 `CFBundleVersion`（同步写入 `Mira.app/Contents/Info.plist` 与 `MiraWidgets.appex`）。

### 发布 RC 预发布版（例如 `v0.1.0-rc.1`）
1. 将 [`Cargo.toml`](../Cargo.toml) 的 `version` 更新为 `0.1.0-rc.1`，并执行 `cargo check` 同步 [`Cargo.lock`](../Cargo.lock)。
2. 提交并推送分支与标签（或在 GitHub Actions 手动运行 `Release` 工作流并填写 `tag`）：
   ```sh
   git tag v0.1.0-rc.1
   git push origin main
   git push origin v0.1.0-rc.1
   ```
3. `Release` 工作流检测到版本号包含 `-`（如 `-rc.1`、`-alpha.2`、`-beta.1`）后会自动：
   - 执行全套门禁：`cargo fmt/clippy/test`、`py_compile`、`check-i18n.py`、`check-sanitized.py`、`swift test` 以及标签与 `Cargo.toml` 版本一致性校验；
   - 打包并上传全部产物，将 GitHub Release 标记为 **Prerelease**，并在发布说明顶部加入 RC 验证提示；
   - **安全跳过** `Surfire/homebrew-tap` 稳定通道同步（避免污染正式版用户）。

### 发布 GA 正式版（例如 `v0.1.0`）
1. RC 验证通过后，将 [`Cargo.toml`](../Cargo.toml) 更新为 `0.1.0`，同步 [`Cargo.lock`](../Cargo.lock)，提交并打标签：
   ```sh
   git tag v0.1.0
   git push origin main
   git push origin v0.1.0
   ```
2. 工作流自动产出正式版 GitHub Release（`prerelease: false`），并被 Mira 内置的更新检查（`/api/update/check`、`mira update` 以及 `Mira.app` 离线直连 GitHub Releases API）识别；若已配置 `HOMEBREW_TAP_DEPLOY_KEY` 或 `HOMEBREW_TAP_TOKEN` 且 `Surfire/homebrew-tap` 中存在 `Casks/mira.rb`，会自动同步最新版本号与 SHA-256。用户可直接通过 Homebrew 升级：
   ```sh
   brew upgrade --cask mira
   ```

---

## 2. 产物清单（macOS Apple Silicon `arm64`）

每次发布均会自动校验并上传以下附件：
- `Mira-macos-arm64.dmg` — 拖拽安装镜像（内含 `Mira.app`、`MiraWidgets.appex` 桌面小组件以及内嵌的 `Contents/Helpers/mira` 后台核心；Path A 下自动完成 DMG 签名、公证与 `xcrun stapler staple`）
- `Mira-macos-arm64.zip` — 确定性打包 ZIP（供 Homebrew Cask 与校验使用）
- `mira-cli-macos-arm64.tar.gz` — 独立 CLI / 守护进程压缩包（含 `mira` 二进制与 `skills/mira/SKILL.md`）
- `mira-update.json` — 版本元数据清单（含 `version`、`build`、`prerelease`、`sha256`、`url`、`notes`）
- `SHA256SUMS.txt` — 全部产物的 SHA-256 校验文件

### 社区无签名构建（Path B）首次启动说明
拖拽 `Mira.app` 至 `/Applications` 后，若 macOS 提示“无法验证开发者/已损坏”，在终端执行一次：
```sh
xattr -dr com.apple.quarantine /Applications/Mira.app
```

---

## 3. 升级到 Path A（Developer ID 签名 + 公证，零流程改动）

在 GitHub Repository Secrets 配置以下密钥后，`release.yml` 自动切换至 Path A（对 `Mira.app`、`MiraWidgets.appex`、`Contents/Helpers/mira`、CLI 二进制与 `Mira-macos-arm64.dmg` 进行签名与公证装订）：

| Secret | 用途 |
| :--- | :--- |
| `APPLE_CERT_P12_BASE64` | Base64 编码的 Developer ID `.p12` 证书 |
| `APPLE_CERT_PASSWORD` | `.p12` 导入密码 |
| `MIRA_SIGN_IDENTITY` | 签名身份名称（如 `Developer ID Application: ...`） |
| `APPLE_NOTARY_KEY_ID` / `APPLE_NOTARY_ISSUER_ID` / `APPLE_NOTARY_KEY_P8` | （可选）启用 `xcrun notarytool` 对 `Mira.app` 与 `Mira-macos-arm64.dmg` 自动公证与 `stapler staple` 装订 |
| `HOMEBREW_TAP_DEPLOY_KEY` | （推荐 · 永不过期）`Surfire/homebrew-tap` 专属可写 SSH Deploy Key 私钥，GA 发版自动同步 `Casks/mira.rb` |
| `HOMEBREW_TAP_TOKEN` | （可选回退）具备 `Surfire/homebrew-tap` 写权限的 PAT，未设置 Deploy Key 时使用 |

---

## 4. 本机干跑校验

在本地 Apple Silicon Mac 上随时可干跑验证完整打包链：

```sh
printf 'Release notes preview\n' > /tmp/mira-notes.txt
MIRA_ALLOW_UNSIGNED=1 sh scripts/package-release.sh /tmp/mira-dist /tmp/mira-notes.txt
(cd /tmp/mira-dist && shasum -a 256 -c SHA256SUMS.txt)
```
