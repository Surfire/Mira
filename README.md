<p align="center">
  <img src="docs/brand/mira-logo.svg" width="72" height="72" alt="Mira Logo">
</p>

<h1 align="center">Mira</h1>

<p align="center">
  <strong>个人多节点、多模态本地 AI 算力中枢 —— 超轻 Rust 控制面，统一编排本机 Apple Silicon 与按需零常驻 CUDA 显卡。</strong><br>
  不重造推理引擎，只做零热路径税的薄控制面：把本机 <code>Splash 1.8.2</code> 百 tok/s 对话与 1M 长上下文（支持 <code>nvfp4</code> KV 与实时 Energy Mode）、<code>Qwen3-TTS/ASR</code> 多风格声音克隆核字、<code>MiniMax-Music3</code> 无损音乐、远程 WSL/Linux 按需零常驻 <code>MiniMax-H3</code> 音画生图生视频与 PEP 723 脚本沙箱，收拢进一个原生 <code>Mira.app</code> + Web 工作台 + 多模态 CLI / MCP 里。
</p>

<p align="center">
  <a href="https://github.com/Surfire/Mira/releases/latest"><img src="https://img.shields.io/github/v/release/Surfire/Mira?style=flat-square&color=c47b29&label=Release" alt="Latest Release"></a>
  <a href="https://github.com/Surfire/Mira/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Surfire/Mira/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status"></a>
  <img src="https://img.shields.io/badge/Platform-macOS_14%2B_Apple_Silicon-1e293b?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/Stack-Rust_%2B_SwiftUI_%2B_Splash%2FMLX%2FCUDA-0f172a?style=flat-square" alt="Stack">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <strong>简体中文</strong> ·
  <a href="README.en.md">English</a> ·
  <a href="https://github.com/Surfire/Mira/wiki">使用指南 Wiki</a> ·
  <a href="docs/design.md">架构设计</a> ·
  <a href="CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/Surfire/Mira/discussions">社区讨论</a>
</p>

<p align="center">
  <a href="#30-秒快速上手">30 秒上手</a> ·
  <a href="#五大核心痛点与能力">核心能力</a> ·
  <a href="#界面预览">界面预览</a> ·
  <a href="#多节点架构">架构拓扑</a> ·
  <a href="#实测性能表现">实测基准</a> ·
  <a href="#4-条硬性隐私与安全底线">隐私底线</a> ·
  <a href="#源码构建与验证门禁">源码与文档</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/studio-overview-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/studio-overview-light.png">
    <img src="assets/readme/studio-overview-light.png" width="98%" alt="Mira Studio 算力总览：Apple Silicon 统一内存、WSL 按需独显与 SQLite 账本走势">
  </picture>
</p>

| **234–285 tok/s** · 1M 上下文直连 | **298 MiB** · WSL 闲置零常驻显存 | **RTF 0.52** · 声音克隆 + ASR 核字 | **100% 本地优先** · MIT 开源零订阅 |
| :---: | :---: | :---: | :---: |
| Splash 1.8.2 + Inco DFlash2 + `nvfp4` KV，p50 TTFT 31–72 ms | Idle-TTL 自动卸载，不抢日常桌面与游戏显存 | Qwen3-TTS 多风格克隆 + Qwen3-ASR + MiniMax-Music3 FLAC | 默认仅绑 `127.0.0.1`，零遥测上报 |

> **源码候选版**　`v0.3.0-rc.1` 包含统一模型管理、预览确认下载与删除、节点级评测和实时 ASR。[查看候选版变更](CHANGELOG.md#v030-rc1)。下方下载与 Homebrew 命令对应稳定通道。实测数字对应表内列出的引擎与硬件。排查构建差异时，请记录「关于 Mira」中的版本、提交、Web 摘要和本地修改标记。

---

## 30 秒快速上手

### 1. 安装稳定版

- **桌面端直装（推荐 · macOS 14+ Apple Silicon）**：前往 [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) 下载 **`Mira-macos-arm64.dmg`**（可配合同页 `SHA256SUMS.txt` 校验），将 **`Mira.app`**（内含菜单栏控制端、`WidgetKit` 桌面小组件与内嵌 `mira` 核心）拖入 `/Applications`。
  > 首次打开社区构建若提示“无法验证开发者”，在终端执行一次：
  > ```sh
  > xattr -dr com.apple.quarantine /Applications/Mira.app
  > ```
- **Homebrew Cask（推荐 · 一步装齐 `Mira.app` + 小组件 + `mira` CLI）**：
  ```sh
  brew install --cask --no-quarantine surfire/tap/mira
  ```
  > 升级使用 `brew upgrade --cask --no-quarantine mira`；卸载保留配置使用 `brew uninstall --cask mira`。
- **独立 CLI / 守护进程压缩包**：从 [GitHub Releases](https://github.com/Surfire/Mira/releases/latest) 下载 **`mira-cli-macos-arm64.tar.gz`**（内含 `mira` 单二进制与 `skills/mira/SKILL.md`），解压放入 `~/.local/bin` 即可无界面纯终端使用。

### 2. 三步完成首次启动

```sh
# 1. 安装 Apple Silicon 本地 LLM/VLM 推理引擎 Splash
brew install incoai/tap/splash

# 2. 生成默认配置文件（默认仅监听 127.0.0.1:8003）
mkdir -p ~/.config/mira
mira init-config > ~/.config/mira/mira.toml

# 3. 环境自检并启动服务（浏览器打开 http://127.0.0.1:8003/ 或直接启动 Mira.app）
mira diagnose && mira serve
```

### 3. 一行命令体验全模态能力

| 试着运行 | 立即完成什么 |
| :--- | :--- |
| `mira status` | 查看本机 Mac 统一内存、热驻 Splash 模型与远端 CUDA 显存实时遥测 |
| `mira chat "用三句话解释统一内存架构"` | 直连本机 Splash（`Qwen4-35B-A3B-Splash`）流式问答，支持 `--image` 识图 |
| `mira image "晨光中的陶艺花瓶" -o ./vase.png` | 按需调度 WSL `MiniMax-H3-Image`（6 步 1024×1024，支持 `--ref` 多图参考编辑） |
| `mira video "雨夜霓虹窗景与轻雷声" -o ./rain.mp4` | 生成带 **32 kHz 原生立体声**的 8 步视频，支持 `--from-last-frame` 无缝续镜 |
| `mira music "雨夜原声吉他 Lo-Fi" --instrumental -o ./lofi.flac` | Apple Silicon 原生 `MiniMax-Music3` MLX 作曲并导出无损 FLAC |
| `mira tts "欢迎使用 Mira" --verify-asr -o ./hello.wav` | 本地 `Qwen3-TTS` 配音/声音克隆，并自动调用 `Qwen3-ASR` 复听核字 |
| `mira skill install --target auto` | 一键为 Pi / Agents / Claude Code / Codex 安装 Mira Agent Skill |

<details>
<summary>展开完整 CLI 命令速查表</summary>

```sh
mira serve [--host 127.0.0.1] [--port 8003]              # 启动 Rust 控制面与内置 Web Studio
mira diagnose [--fix] [--network] [--json]               # 检查工具链、Splash、配置与节点连通性并自愈
mira daemon [install | uninstall | status | logs [-f]]   # 管理 macOS LaunchAgent 后台守护进程
mira mcp                                                 # 原生 stdio MCP JSON-RPC 服务端（20 项多模态工具）
mira status [--json]                                     # 实时多节点遥测与模型热驻状态
mira gpu-share [50..100] [--json]                         # 查看 Splash 运行占比，或设置目标占比
mira chat "<prompt>" [--model ...] [--image FILE]        # 本机 Splash 或可选云端 VLM 对话/识图
mira char [list | show | save | anchor | delete]         # 管理角色一致性档案与 1024×1024 头部锚点
mira image "<prompt>" [--char ID] [--pose-ref IMG] [-o]  # 文生图、角色一致与高保真多图参考编辑 (<Picture 1..9>)
mira video "<prompt>" [--ref IMG] [--from-last-frame MP4]# 音画同步视频生成、I2V 续镜与 Ref2V 角色一致
mira music "<style>" [--lyrics-file ...] [-o OUT.flac]   # 本机 MiniMax-Music3 MLX 音乐与 FLAC/MP3/M4A/WAV 导出
mira tts "<text>" [--voice NAME] [--style ID] [--verify-asr] -o OUT # 多风格声音克隆/预设配音 + ASR 逐字校验
mira asr <media_file> [--srt] [-o OUT]                   # 本地音视频转写与 SRT 字幕导出
mira jobs [list | get | wait | cancel | fetch]           # 管理异步生成任务与远程产物恢复拉取
mira enhance "<prompt>" [--modality image|video]         # 调用热驻本机 LLM 扩写生图/生视频提示词
mira nodes [list | probe <id>]                           # 管理并探测本机/SSH/弹性云端算力节点
mira models [list|add|import|download-preview|download|test|compare|delete-plan|delete|default] # 统一模型中心：发现、预览下载、实测对比与两阶段安全卸载
mira run --node wsl [--input FILE] script.py [-- args]   # 在 WSL 按需运行 PEP 723 Python CUDA 工作流
mira cache [--prune]                                     # 查看或按 LRU 清理远端模型缓存
mira skill [show | install --target auto|pi|agents|all]  # 查看或一键安装 Agent SKILL.md
mira update [--json]                                     # 检查 GitHub Releases 新版本
```

</details>

---

## 五大核心痛点与能力

### 01 · 极薄 Rust 控制面 + Apple Silicon 自适应显存仲裁
- **零热路径税的单二进制核心**：基于 `Rust 2024 + axum + tokio + rusqlite (bundled)`，与 [Lumen](https://github.com/Surfire/Lumen) 同源的工程纪律——流式 LLM/VLM 代理路径零同步子进程、零逐请求磁盘遍历，遥测与账本全异步落盘。
- **Splash 1.9.1 硬件自适应加速、原生 GGUF 与 Energy Mode**：自动发现 `~/models` 与 HuggingFace 缓存中的 MLX 与原生 GGUF 权重（覆盖 `Qwen4-35B-A3B`、`Muse-Glimmer-1.5-30B`、`Qwen3.8-Flash-Next`、`Qwen3.8-27B`、`Qwen3.6-35B-A3B`、`Flint`、`Inkling-2-Mini` 等家族）；无需为 GGUF 伪造 `config.json`/`tokenizer.json`，直接复用 Splash 原生 `--model-dir <gguf>`、`--mmproj`、`--draft-model`（自动识别分片、视觉投影、DFlash2 草稿并拦截未完成稀疏下载）；按本机芯片代际、统一内存与 Splash 能力自动适配 Qwen4 原生 **`nvfp4` KV**（1.71× 容量）、Glimmer 可选 **`q4_gs32_zpf16` 4-bit KV**（Splash 1.9.1+，默认保持 INT8）、Apple **M5+ 8-bit 激活预填充加速**及高内存 **8 路并发解码**（旧芯片/小内存机型与旧版 Splash 自动保持安全默认值，所有参数均可在 `mira.toml` 显式覆盖），并支持跨会话 **SSD 持久化 KV 缓存**与实时 `100% / 75% / 50%` 节能降噪档位。
- **确定性 `Arbiter` 状态机**：统一管理 `max_hot` LRU 热驻上限、`pinned_models` 常驻锁保护（重启持久化）、在途请求防驱逐（绝不打断正在生成的流）、`POST /v1/memory/release` 秒级释放权重与空闲自动回收。

### 02 · 远程 WSL / Linux CUDA 零常驻按需算力节点
- **不养常驻进程，闲置瞬间归零**：针对拥有独立 N 卡的 Windows WSL2 / Linux 主机，Mira 通过 SSH 按需拉起隔离的 `uv` PEP 723 CUDA 脚本或 **Idle-TTL 临时 ComfyUI-GGUF 运行时**；任务结束超过 `idle_ttl` 后按进程组彻底回收，RTX 4070 Ti SUPER 显存自动回落至 **298 MiB** 空闲态，零常驻显存占用。
- **16 GB 显存跑满 MiniMax-H3 音画与编辑**：支持 `MiniMax-H3-Image`（Q4_K_M + SageAttention + Plato's Key 极速编码器，6 步 1024×1024 与 `<Picture 1..9>` 多图人物一致性编辑）、`MiniMax-H3-Video`（8 步 Turbo 带原生 32 kHz 立体声与 `--from-last-frame` 无缝续镜）、`MiniMax-H3-Ref2V`（4 步多角色一致视频）以及 `Z-Image-Turbo` / `Wan2.2-TI2V-5B`。
- **可编程工作流与可选云端弹性网关**：除内置预设外，Agent 与开发者可通过 `mira run --node wsl script.py` 直接提交任意 PEP 723 Python CUDA 管线（受控 LRU 缓存、ModelScope/HF-Mirror 镜像优先、实时 `MIRA_PROGRESS` 进度条）；如需临时大显存，还可选配通用的本地 Colab HTTP Gate（按需唤醒、闲置自动停机、显式指定才触发，绝不静默消耗额度）。

### 03 · Apple Silicon 本地声音克隆、ASR 核字与无损音乐工坊
- **多风格声音克隆 + ASR 自动复听**：隔离单常驻 MLX 线程运行 `Qwen3-TTS`（支持多风格参考音色克隆、韵律参数调节与内置 CustomVoice 预设，RTF **~0.41–0.52**）与 `Qwen3-ASR`；开启 `--verify-asr` 后自动回听合成音频并输出字符级 Diff 差异，配合 EBU R128 响度归一化与独立滚动日志（`voice-{tts,asr}.log`），保证长旁白稳定零吞字错字。
- **本地音视频转写**：拖入 `wav / mp3 / m4a / mp4 / mov` 一键生成纯文本与精准时间轴 `.srt` 字幕，100% 离线执行。
- **Apple Silicon 原生音乐创作**：内置 `MiniMax-Music3` MLX 运行时，支持内置本地 LLM 一键「AI 作曲写词」（生成 `[Intro]/[Verse]/[Chorus]/[Bridge]/[Outro]` 结构化歌词与曲风提示），支持纯音乐与多语种人声，并按需懒缓存导出 **无损 FLAC**、`MP3 320k`、`M4A 256k` 或原始 `WAV`。

### 04 · 统一 OpenAI 兼容 API + 多模态 CLI + Agent Skill
- **无缝对接现有 AI 客户端与框架**：提供标准 OpenAI 协议端点（`GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/images/generations`、`POST /v1/videos/generations`、`POST /v1/audio/speech`、`POST /v1/audio/transcriptions`）以及控制面接口（`/v1/workflows/run`、`/api/catalog`、`/api/nodes`）。
- **为 Coding Agent 而生的 CLI 与 Skill**：每条生成命令均遵循「进度走 `stderr`、最终产物路径或 `--json` 走 `stdout`」的机器友好契约，并支持 `--no-wait` 队列提交。执行 `mira skill install` 即可把完整能力地图写入 Pi、Claude Code、Codex 与通用 Agent 目录，让代理自主串联「写剧本 → 多图定妆 → 续镜视频 → 配音配乐」全流程。

### 05 · 原生 macOS 菜单栏客户端、WidgetKit 桌面小组件与 Editorial 工作台
- **原生 SwiftUI 菜单栏 `Mira.app` + `WidgetKit`**：常驻菜单栏秒查三节点内存/显存/温度、热驻模型与今日任务统计；后台每 5 秒原子写入 `~/.local/share/mira/widget-snapshot.json` 驱动零延迟 macOS 桌面小组件。
- **Lumen Editorial 双主题 Web Studio**：内嵌于单一二进制中（零外部前端部署），完整遵循 Warm-Paper 浅色（`#F5F2ED` / `#C47B29`）与 Warm-Dark 深色（`#161618` / `#E09843`）设计语言，支持中英双语即时切换、双模型同题测速对比、图片灯箱与视频放映台。
- **SQLite 算力与任务账本（`mira.db`）**：自动记录每次任务的耗时、TTFT、tok/s、峰值显存与功耗曲线，后台自动清理 72 小时前高频遥测样本并周期执行 WAL Checkpoint，长期运行不膨胀。

---

## 界面预览

### 算力总览与实时遥测图表（浅色 / 深色自动适配）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/studio-overview-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/studio-overview-light.png">
    <img src="assets/readme/studio-overview-light.png" width="96%" alt="Mira Studio 算力总览：三节点状态卡片、KPI 指标带、资源趋势、模态分布与文本推理走势">
  </picture>
</p>

### 对话与识图工作台（Warm-Dark 深色主题）

<p align="center">
  <img src="assets/readme/studio-chat-dark.png" width="96%" alt="Mira Studio 对话与识图：本机 Splash 278+ tok/s 实时速率、TTFT 与 KV Cache 复用率展示">
</p>

### 统一模型中心与热驻仲裁（Warm-Paper 浅色主题）

<p align="center">
  <img src="assets/readme/studio-models-light.png" width="96%" alt="Mira Studio 模型中心：统一管理本机 Splash、Mac MLX 与远端 WSL CUDA 模型及常驻锁定">
</p>

---

## 多节点架构

```mermaid
flowchart LR
    subgraph Clients["客户端与代理入口"]
        App["Mira.app (SwiftUI + WidgetKit)"]
        Web["内置 Web Studio (Lumen Editorial)"]
        CLI["mira CLI & Agent Skill"]
        SDK["OpenAI 兼容客户端"]
    end

    subgraph Core["Mira Rust 控制面 (127.0.0.1:8003)"]
        GW["axum 网关 & Bearer 鉴权"]
        Arb["Arbiter 显存仲裁 (max_hot LRU / Pinned)"]
        DB["SQLite 账本 (mira.db · WAL)"]
    end

    subgraph Nodes["多节点隔离执行层"]
        Mac["Node A: Apple Silicon Mac (Splash 1.8.2 / Qwen3-TTS & ASR / MiniMax-Music3 MLX)"]
        WSL["Node B: WSL / Linux CUDA (SSH + uv PEP 723 + Idle-TTL ComfyUI-GGUF)"]
        Cloud["Node C: 可选弹性云端 GPU (通用 Colab HTTP Gate)"]
    end

    App & Web & CLI & SDK --> GW
    GW --> Arb
    GW -.异步落盘.-> DB
    Arb --> Mac
    GW --> WSL
    GW -.显式触发.-> Cloud
```

---

## 实测性能表现

> **实测平台说明**：以下数据均在 **Apple M5 Max（40 核 GPU · 128 GB 统一内存）** 与 **WSL2 NVIDIA RTX 4070 Ti SUPER（16 GB 显存）** 实机端到端测量获得，未做任何 Mock 或跳过解码阶段。

| 工作负载 | 模型与引擎配置 | 实测指标 | 显存 / 缓存表现 |
| :--- | :--- | :--- | :--- |
| **本地 LLM 流式对话** | `Qwen4-35B-A3B-4bit`（`Splash 1.9.1` + `Inco DFlash2` + 自适应 `nvfp4`/`M5 auto`/8 槽） | 9 项基准中位 **352.5 tok/s**（219–486 tok/s） · 8 路并发 **707.9 tok/s** · TTFT **36 ms** | 原生 **1M 上下文** · `nvfp4` KV 容量 **3.17M tokens** · 支持实时 `gpu-share` 降噪 |
| **本地原生 GGUF 多模态对话** | `Muse-Glimmer-1.5-30B` QAT `INT4-Q4_K` GGUF（`Splash 1.9.1` + `mmproj` + BF16 DFlash2） | 9 项基准中位 **152.4 tok/s**（57–190 tok/s） · 2 路并发 **147.5 tok/s** · TTFT **134 ms** · 支持 `image_url` / `video_url` | 实占 **19.6 GB** · 原生 **1M 上下文**（INT8 KV 容量 **3.69M tokens**，可选 `q4_gs32_zpf16`） |
| **WSL 文生图 / 多图编辑** | `MiniMax-H3-Image`（16 GB `Q4_K_M` + SageAttention + Plato's Key） | `1024×1024` 6 步热态 **~27–30s**（冷启动 **~70–85s**） | 超过 Idle-TTL 后自动释放回 **298 MiB** 空闲显存 |
| **WSL 音画同步视频** | `MiniMax-H3-Video`（16 GB `Q4_K_M` + 8 步 Turbo LoRA） | `832×480` 24fps 3 秒（含 **32 kHz 立体声**）**~81–100s** | 进程组级清理，任务结束归零不留孤儿显存 |
| **本地语音合成与克隆** | `Qwen3-TTS` 1.7B 8-bit（Apple M5 Max MLX） | **RTF ~0.52**（约 2× 快于实时语速） | 闲置自动卸载，支持 Qwen3-ASR 同步复听核字 |

---

## 4 条硬性隐私与安全底线

Mira 把本地隐私隔离与算力边界直接落实为代码和 CI 门禁，而非口头承诺：

1. **默认仅绑定回环地址（`127.0.0.1:8003`）**：开箱绝不向公网或局域网裸奔暴露；如需跨设备访问，需用户显式修改监听地址并配合 Tailscale 等私网隧道。
2. **强制 Bearer Token 边界**：所有 `/v1/*` 推理与工作流接口均强制校验 `Authorization: Bearer <api_key>`，管理面 `/api/*` 严格限制于同源回环或合法 Token。
3. **零遥测、零静默云端回传**：不采集任何埋点或使用统计；本机提示词、个人声音克隆样本与转写文本始终留在本机 Apple Silicon，云端弹性节点仅在用户显式指定时才会唤醒。
4. **自动化脱敏 CI 门禁（`scripts/check-sanitized.py`）**：仓库内置静态扫描门禁，拦截任何个人绝对路径、内网/Tailscale IP、私密主机名或私人声音/配置文件混入提交记录；详见 [SECURITY.md](SECURITY.md)。

---

## 源码构建与验证门禁

### 从源码编译（Rust + macOS SwiftUI App）

```sh
# 1. 编译 Rust 核心二进制
cargo build --release --locked

# 2. 打包原生 macOS 菜单栏应用与桌面小组件（生成 dist/Mira.app）
MIRA_EMBED_DAEMON=1 bash scripts/build-macos-app.sh
open dist/Mira.app
```

### 本地质量与隐私验证门禁

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
python3 -B scripts/test-asr-worker.py -v  # 需要 NumPy
python3 -B scripts/check-i18n.py
python3 -B scripts/check-sanitized.py
python3 -B scripts/check-release-readiness.py --version 0.3.0-rc.1
swift test --package-path macos/MiraApp --scratch-path target/swift-macos
```

### 进阶文档索引

- **使用指南 Wiki**：[Wiki 首页](wiki/Home.md) · [快速入门与安装](wiki/zh-Getting-Started.md) · [Mac Splash 与模型仲裁](wiki/zh-Mac-Splash-and-Models.md) · [WSL 与云端弹性节点](wiki/zh-WSL-and-Cloud-Nodes.md) · [CLI 与 Agent Skill](wiki/zh-CLI-and-Agent-Skill.md) · [常见问题与排查](wiki/zh-FAQ-and-Troubleshooting.md)
- **工程与发版**：[架构设计文档](docs/design.md) · [发版与 RC 指南](docs/RELEASING.md) · [工程规范 AGENTS.md](AGENTS.md) · [贡献指南 CONTRIBUTING.md](CONTRIBUTING.md) · [安全策略 SECURITY.md](SECURITY.md) · [更新日志 CHANGELOG.md](CHANGELOG.md)

---

## 开源协议与商标声明

- **源代码许可**：本仓库源代码基于 [MIT License](LICENSE) 开源。
- **名称与品牌保留**：MIT 协议仅授权源代码使用，不包含商标或品牌授权。**“Mira”** 名称及官方 Logo/图标资产（`docs/brand/` 等）仅限本仓库（`Surfire/Mira`）的官方发行版使用；第三方分支或衍生分发版应使用独立名称与图标。
