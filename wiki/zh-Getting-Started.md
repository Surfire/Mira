> [← 返回首页](Home) · [English Version](en-Getting-Started)

# 快速安装与首次启动

本指南介绍如何在 Apple Silicon Mac 上安装 **Mira v0.2.3**、完成首次配置文件初始化、启动内置 Web Studio 与原生菜单栏客户端 `Mira.app`。

---

## 一、系统要求

| 组件 | 推荐要求 | 说明 |
| :--- | :--- | :--- |
| **本机控制面（必选）** | Apple Silicon Mac（M1–M5）· **macOS 14 Sonoma+** | 运行 Rust 核心守护进程、`Mira.app` 菜单栏端、`WidgetKit` 小组件与本地 Splash / MLX 引擎 |
| **本地 LLM 引擎（推荐）** | `Splash` 1.8.2+（兼容 1.7.x） | 通过 Homebrew 安装/升级：`brew install incoai/tap/splash` |
| **远端 CUDA 节点（可选）** | Windows WSL2 / Linux + NVIDIA GPU（16 GB+ 显存推荐） | 通过免密 SSH + `uv` 按需调度，任务结束自动归零显存 |
| **媒体工具（推荐）** | `ffmpeg` | 用于 FLAC/MP3/M4A 音频转码与 `--from-last-frame` 视频尾帧提取 |

---

## 二、安装方式

### 方式 A：直接下载 macOS 桌面应用 DMG（推荐）
1. 前往 [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) 下载 **`Mira-macos-arm64.dmg`**（可配合同页 `SHA256SUMS.txt` 校验）：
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
1. 从 [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) 下载 **`mira-cli-macos-arm64.tar.gz`**。
2. 解压并将 `mira` 放入 `PATH`（例如 `~/.local/bin`）：
   ```sh
   tar -xzf mira-cli-macos-arm64.tar.gz -C ~/.local/bin
   mira --version
   ```

### 方式 C：从源码编译
```sh
git clone https://github.com/Surfire/Mira.git
cd Mira
cargo build --release --locked
# 可选：构建原生 macOS 菜单栏应用与桌面小组件
bash scripts/build-macos-app.sh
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

### 第 2 步：初始化 `~/.config/mira/mira.toml`
```sh
mkdir -p ~/.config/mira
mira init-config > ~/.config/mira/mira.toml
```
打开 `~/.config/mira/mira.toml`，至少修改 `[server].api_key` 为你自己的本地随机口令：
```toml
[server]
host = "127.0.0.1"        # 建议始终保持回环地址
port = 8003
api_key = "your-local-secret-token"
default_locale = "zh-CN"  # 可选 "zh-CN" 或 "en-US"
```

### 第 3 步：环境自检并启动服务
```sh
mira diagnose
mira serve
```
启动成功后：
- 浏览器访问 **`http://127.0.0.1:8003/`** 进入内置 **Mira Web Studio**（支持右上/左下即时切换深浅主题与中英文）。
- 或直接打开 `/Applications/Mira.app`，即可在菜单栏查看三节点实时状态并一键唤出工作台。
- 若需添加 macOS 桌面小组件：右键桌面 → **编辑小组件** → 搜索 **Mira** 添加即可（由后台每 5 秒原子更新的 `~/.local/share/mira/widget-snapshot.json` 驱动）。

---

## 四、数据目录约定

Mira 严格隔离配置、模型权重与产出资产，不会污染仓库目录：

| 路径 | 用途 |
| :--- | :--- |
| `~/.config/mira/mira.toml` | 主配置文件（监听端口、API Token、模型路径、远端节点） |
| `~/.config/mira/models.json` | 通过 Web Studio 或 CLI 注册的自定义模型清单 |
| `~/.local/share/mira/mira.db` | SQLite 任务与算力遥测账本（WAL 模式，自动保留 72h 采样） |
| `~/.local/share/mira/outputs/` | 生图、生视频、音乐、配音与工作流输出归档 |
| `~/.local/share/mira/voices/` | 个人多风格声音克隆参考音频目录（永不上传） |
| `~/.local/share/mira/characters/` | 角色一致性档案与 1024×1024 头部锚点目录 |
| `~/.local/share/mira/logs/` | 守护进程、Splash 与语音 Worker 独立滚动日志（`voice-{tts,asr}.log`） |
| `~/.local/share/mira/widget-snapshot.json` | `WidgetKit` 桌面小组件零延迟快照 |

---

**下一步推荐阅读**：[2. Mac Splash 引擎、显存仲裁与本地音视频 →](zh-Mac-Splash-and-Models)
