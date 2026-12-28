<p align="center">
  <img src="https://raw.githubusercontent.com/Surfire/Mira/main/docs/brand/mira-logo.svg" width="64" height="64" alt="Mira Logo">
</p>

<h1 align="center">Mira Wiki (v0.6.0)</h1>

<p align="center">
  <strong>简体中文使用文档</strong> · <strong>English Documentation</strong><br>
  macOS 14+ Apple Silicon · Rust 极薄控制面 · Splash / MLX / 零常驻 WSL CUDA 多节点个人 AI 算力中枢
</p>

<p align="center">
  <a href="#-简体中文文档导航">简体中文导航</a> ·
  <a href="#-english-documentation">English Guide</a> ·
  <a href="zh-CLI-and-Agent-Skill">CLI 与 Agent Skill</a> ·
  <a href="en-CLI-and-Agent-Skill">CLI &amp; Skill (EN)</a> ·
  <a href="https://github.com/Surfire/Mira/releases/latest">稳定版 / Stable releases</a> ·
  <a href="https://github.com/Surfire/Mira/discussions">Discussions</a>
</p>

---

## 🇨🇳 简体中文文档导航

**Mira v0.6.0** 新增 **WSL `wsl/noctq-v4` 双引擎并存 + `int8` KV 缓存与 10.5s 假超时消除**、**原生单/多人角色参数（`--char a,b,c` / `characters`）**、**通用远端 LoRA Studio 多槽叠加**与 **Studio 精密动效 Phase 0+1**，并精简下线 Mac 本地生图（完整保留 Splash 1.9.2、69.6ms 流式 TTS、双层听写与作曲）。

| 主题分类 | 文档页面 | 你将了解 |
| :--- | :--- | :--- |
| **入门必读** | [1. 快速安装与首次启动](zh-Getting-Started) | DMG 桌面端与 CLI 压缩包安装、Gatekeeper 放行、`Splash` 安装、`mira init-config` / `diagnose` / `serve` 与 `Mira.app` 小组件 |
| **本机 Mac 算力** | [2. Mac Splash 引擎、显存仲裁与本地音视频](zh-Mac-Splash-and-Models) | Splash 1.8.2 及 1.9.x 能力探测、原生 GGUF 与 Energy Mode、`Arbiter` LRU/常驻锁、`Qwen3-TTS/ASR` 多风格声音克隆与 `MiniMax-Music3` MLX |
| **远端与弹性 GPU** | [3. WSL CUDA 零常驻节点与弹性云端网关](zh-WSL-and-Cloud-Nodes) | SSH 免密与 `uv` 环境、Idle-TTL 临时 ComfyUI-GGUF（MiniMax-H3 生图/视频/Ref2V）、LRU 缓存与可选通用 Colab HTTP Gate |
| **命令行与代理** | [4. 多模态 CLI、OpenAI API 与 Agent Skill](zh-CLI-and-Agent-Skill) | 全模态单行命令、原生 20 工具 `mira mcp`、`mira char` / `mira jobs` / `mira gpu-share`、PEP 723 脚本沙箱、OpenAI 兼容端点与 `mira skill install` |
| **排障与安全** | [5. 常见问题排查与安全隐私边界](zh-FAQ-and-Troubleshooting) | 端口/鉴权排查、Splash 模型未被发现、WSL 显存回收检查、TTS/ASR 核字调优、SQLite 账本维护与隐私红线 |

> 💡 **快速自检提示**：遇到任何配置或环境疑问，先在终端执行 `mira diagnose` 与 `mira status`，大多数路径、引擎与节点连通问题都会直接给出明确提示。

---

## 🇺🇸 English Documentation

**Mira v0.6.0** introduces **dual-engine WSL `wsl/noctq-v4` with `int8` KV caching & 10.5s stall removal**, **native single & multi-character parameters (`--char a,b,c` / `characters`)**, **generic remote LoRA Studio & stacking**, and **Web Studio Motion Phase 0+1**, while retiring Mac local image gen (retaining Splash 1.9.2, 69.6ms streaming TTS, two-tier ASR, and music).

| Category | Guide | What You Will Learn |
| :--- | :--- | :--- |
| **Start Here** | [1. Installation & Quick Start](en-Getting-Started) | macOS DMG & standalone CLI installs, Gatekeeper note, `Splash` setup, `mira init-config` / `diagnose` / `serve`, and `Mira.app` widgets |
| **Local Mac Node** | [2. Mac Splash Engine, Arbiter & Local Audio](en-Mac-Splash-and-Models) | Splash 1.8.2 and 1.9.x capability detection, native GGUF and Energy Mode, `Arbiter` LRU/pinning, multi-style `Qwen3-TTS/ASR`, and `MiniMax-Music3` MLX |
| **Remote & Cloud** | [3. Ephemeral WSL CUDA & Elastic Cloud Nodes](en-WSL-and-Cloud-Nodes) | Passwordless SSH & `uv`, Idle-TTL ComfyUI-GGUF (MiniMax-H3 image/video/Ref2V), LRU cache, and optional generic Colab HTTP Gate |
| **CLI & Agents** | [4. Multimodal CLI, OpenAI API & Agent Skill](en-CLI-and-Agent-Skill) | One-line multimodal commands, native 20-tool `mira mcp`, `mira char` / `mira jobs` / `mira gpu-share`, PEP 723 sandbox, OpenAI endpoints, and `mira skill install` |
| **Help & Safety** | [5. FAQ, Troubleshooting & Security](en-FAQ-and-Troubleshooting) | Port/Bearer auth checks, Splash model discovery, WSL VRAM teardown verification, TTS/ASR tips, SQLite maintenance, and privacy red lines |

> 💡 **Quick Tip**: Run `mira diagnose` and `mira status` first whenever something looks off—Mira inspects your config, local engines, SQLite ledger, and node reachability in one shot.
