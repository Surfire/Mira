> [← 返回首页](Home) · [English Version](en-Getting-Started)

# 快速安装与首次启动

本指南适用于 Apple Silicon macOS 上的 **Mira v0.4.0**。

---

## 一、系统要求

| 组件 | 推荐要求 | 说明 |
| :--- | :--- | :--- |
| **本机控制面（必选）** | Apple Silicon Mac（M1–M5）· **macOS 14 Sonoma+** | 运行 Rust 核心守护进程、`Mira.app` 菜单栏端、`WidgetKit` 小组件与本地 Splash / MLX 引擎 |
| **本地 LLM 引擎（推荐）** | `Splash` 1.9.1（兼容 1.7.x） | 通过 Homebrew 安装/升级：`brew install incoai/tap/splash` |
| **远端 CUDA 节点（可选）** | Windows WSL2 / Linux + NVIDIA GPU（16 GB+ 显存推荐） | 通过免密 SSH + `uv` 按需调度，空闲后释放 Mira 占用的显存 |
| **媒体工具（推荐）** | `ffmpeg` | 用于 FLAC/MP3/M4A 音频转码与 `--from-last-frame` 视频尾帧提取 |

---

## 二、安装方式

### 方式 A：直接下载 macOS 桌面应用 DMG（推荐）
1. 前往 [GitHub 稳定版](https://github.com/Surfire/Mira/releases/latest) 下载 **`Mira-macos-arm64.dmg`**。若要验证全部附件，将其与同页 `SHA256SUMS.txt` 放在同一目录：
   ```sh
   shasum -a 256 -c SHA256SUMS.txt
   ```
2. 打开镜像，将 **`Mira.app`** 拖入 `/Applications`。应用内已完整打包菜单栏客户端、`MiraWidgets.appex` 桌面小组件与 `Contents/Helpers/mira` 核心二进制。
3. 社区构建未使用付费 Apple Developer ID 公证；如首次打开提示“无法验证开发者”，在终端执行一次：
   ```sh
   xattr -dr com.apple.quarantine /Applications/Mira.app
   ```

### 方式 B：独立 CLI / 守护进程压缩包
适合习惯终端或仅需后台 API 与 Agent Skill 的用户：
1. 从 [GitHub 稳定版](https://github.com/Surfire/Mira/releases/latest) 下载 **`mira-cli-macos-arm64.tar.gz`**。
2. 解压并将 `mira` 放入 `PATH`（例如 `~/.local/bin`）：
   ```sh
   mkdir -p ~/.local/bin
   tar -xzf mira-cli-macos-arm64.tar.gz -C ~/.local/bin
   ~/.local/bin/mira --version
   ```

### 方式 C：从源码编译
```sh
git clone https://github.com/Surfire/Mira.git
cd Mira
git switch --detach v0.4.0
cargo build --release --locked
# 可选：构建原生 macOS 菜单栏应用与桌面小组件
MIRA_EMBED_DAEMON=1 bash scripts/build-macos-app.sh
```

### 方式 D：Homebrew Cask（推荐 · 一步装齐 `Mira.app` + 小组件 + `mira` CLI）

```sh
brew install --cask --no-quarantine surfire/tap/mira

# 后续升级
brew upgrade --cask --no-quarantine mira
```

> `--no-quarantine` 可免去社区自签名构建首次打开时的 macOS Gatekeeper 拦截；同时 Homebrew 会自动把内置 `mira` CLI 软链到 `PATH` 中。

---

## 三、三步完成首次配置

### 第 1 步：安装 Splash 与基础工具
```sh
brew install incoai/tap/splash ffmpeg
```

### 第 2 步：初始化配置

```sh
mira diagnose --fix
```

缺少配置时，命令会生成带随机密钥的 `~/.config/mira/mira.toml`，权限为 `0600`。已有配置和密钥会保留，过宽的配置权限可收紧至 `0600`。默认监听 `127.0.0.1:8003`，界面语言为 `zh-CN`，可在配置中改为 `en-US`。语音和远端节点需单独启用。

### 第 3 步：启动工作台

打开 `Mira.app`，在菜单栏工作台启动核心。DMG 用户可用 `/Applications/Mira.app/Contents/Helpers/mira` 执行 CLI 命令。也可以通过以下两种终端方式之一启动。

- 前台使用 `mira serve`，浏览器打开 `http://127.0.0.1:8003/`。按 `Ctrl+C` 停止。
- 常驻使用 `mira daemon install`，然后运行 `mira daemon status` 查看 LaunchAgent。两种方式使用同一端口时只能运行一个核心。

右键桌面 → **编辑小组件** → 搜索 **Mira**，可添加使用本机遥测快照的小组件。

### 在 Studio 中继续对话

打开 **对话**，从侧栏选择已有会话，或使用搜索查找并置顶常用会话。在输入框旁选择要使用的模型。已有 SQLite 会话和新保存的对话都由同一网关读取，数据库路径由 `[storage].ledger_db` 配置。拥有该网关访问权限的用户均可读取历史，分享 API 密钥前请确认这一点。

如果回退期间曾在当前浏览器中保存对话，在侧栏选择 **导入本地历史**，再核对并确认。重复导入相同内容不会创建副本，内容冲突时保留为独立会话。浏览器里的原记录会保留，导入也可能恢复以前删除过的会话。已存在于 SQLite 账本中的会话可直接打开。

### 网关重启后恢复本机 Studio

保留已打开的本机 Studio 页面。网关重新可用后，工作台会自动恢复实时连接，保留当前视图和草稿，不重发原请求。若操作在重启时中断，重新提交前先检查对话或任务历史。自动续期仅适用于在网关本机通过回环地址打开的 Studio。

Mac 首次打开遇到网关离线时，窗口会在网关恢复后自动加载。此版本提交的评测若因重启中断，任务历史与评测报告会标明取消原因。如需继续，请核对记录后重新发起。

### 从旧版升级

升级前先保存旧工作台里的草稿。完成切换后，重新打开 Studio 以加载新版页面。

1. 等当前请求与任务结束，再退出 Mira.app。旧核心若是前台进程，用原终端停止。若是常驻服务，核对服务标签、可执行路径和监听进程后停止旧核心，并确认端口释放。
2. 备份旧网关实际使用的 `mira.toml` 与 `[storage].ledger_db` 指向的 SQLite 账本。通过原安装渠道替换 App 或 CLI。保留 `mira.toml`、已配置的模型路径和数据目录。已有 `local.mira.gateway` 的环境可用新版 `mira daemon install --bin /Applications/Mira.app/Contents/Helpers/mira` 重新安装服务。自建 LaunchAgent 沿用其标签并指向新版核心。
3. 执行 `mira --version`、`mira diagnose --json` 和 `mira status --json`，确认 CLI 和运行中的核心版本。使用 LaunchAgent 时，额外通过 `mira daemon status` 核对服务与监听进程。已安装 Agent Skill 的用户可运行 `mira skill install --target all` 刷新本机副本。

### 轮换已有 API 密钥

1. 等当前请求与任务结束，再停止核心。在密码管理器生成新的随机密钥，只替换核心实际使用的配置文件中的 `[server].api_key`。配置文件权限保持为 `0600`。验证完成前，把新旧密钥都保存在密码管理器中。
2. 用同一份配置重启核心。CLI 下次执行时会读取该配置。在 Mira.app 中选择 **设置 → 重新加载配置**，或重新打开应用。本机 Studio 会自动更新会话 Cookie。如果曾在 Studio 设置中填写 API Bearer Token，使用本机自动认证时清空该字段，需要显式认证时填入新密钥。其他 API 客户端和脚本通过原有的密钥存储更新。
3. 在交互式终端中运行以下检查。若本机核心使用其他端口，请修改端口。输入密钥时终端不回显，检查只输出 HTTP 状态码。请求不带 Cookie，已有的浏览器会话不会掩盖无效密钥。

   ```sh
   python3 - <<'PY'
   from getpass import getpass
   from http.client import HTTPConnection

   def probe(key=None):
       conn = HTTPConnection("127.0.0.1", 8003, timeout=5)
       try:
           headers = {"Authorization": f"Bearer {key}"} if key else {}
           conn.request("GET", "/api/version", headers=headers)
           return conn.getresponse().status
       finally:
           conn.close()

   statuses = (probe(), probe(getpass('旧密钥：')), probe(getpass('新密钥：')))
   print(*statuses)
   if statuses != (401, 401, 200):
       raise SystemExit(1)
   PY
   ```

   预期输出为 `401 401 200`，依次对应无密钥、旧密钥、新密钥。验证通过后，从密码管理器移除旧密钥。

## 四、数据目录约定

Mira 严格隔离配置、模型权重与产出资产，不会污染仓库目录：

| 路径 | 用途 |
| :--- | :--- |
| `~/.config/mira/mira.toml` | 主配置文件（监听端口、API Token、模型路径、远端节点） |
| `~/.config/mira/models.json` | 通过 Web Studio 或 CLI 注册的自定义模型清单 |
| `~/.local/share/mira/mira.db` | SQLite 任务与算力遥测账本（WAL 模式，自动保留 72h 采样） |
| `~/.local/share/mira/outputs/` | 生图、生视频、音乐、配音与工作流输出归档 |
| `~/.local/share/mira/voices/` | 个人多风格声音克隆参考音频目录 |
| `~/.local/share/mira/characters/` | 角色一致性档案与 1024×1024 头部锚点目录 |
| `~/.local/share/mira/mira.log` | CLI LaunchAgent 日志（`mira daemon logs -f`） |
| `~/.local/share/mira/logs/` | Splash 与语音 Worker 日志（`voice-{tts,asr}.log`） |
| `~/.local/share/mira/widget-snapshot.json` | `WidgetKit` 桌面小组件零延迟快照 |

---

**下一步推荐阅读**：[2. Mac Splash 引擎、显存仲裁与本地音视频 →](zh-Mac-Splash-and-Models)
