<p align="left">
  <img src="docs/brand/mira-favicon.svg" alt="Mira" width="56" height="56" />
</p>

# Mira

> **个人多节点、多模态本地 AI 中枢（MIT 开源）** —— 以超轻 Rust 核心统一编排本机 Apple Silicon（LLM / VLM / 声音克隆 TTS / ASR）、零常驻按需 CUDA 节点（WSL / Linux GPU）与云端弹性 GPU（Colab），自带内置工作台与算力消耗账本。

[English](README.en.md) · [架构设计文档](docs/design.md) · [发版与 RC 指南](docs/RELEASING.md) · [工程规范](AGENTS.md) · [安全与隐私](SECURITY.md)

---

## 核心理念

* **不重造推理引擎，只做极薄控制面**：100% 复用各领域最强现成引擎（Apple Silicon 上的 `Splash`、`MLX-Audio`、`Qwen3-ASR`；远程 GPU 上的按需 `uv` CUDA 工作流与 `comfy-colab-kit`）。
* **单二进制 Rust 核心**：与 [Lumen](https://github.com/Surfire/Lumen) 同源的 `Rust 2024 + rusqlite (bundled) + clap` 工程基因，常驻内存极低、零外部 Python 依赖污染、热路径零税。
* **多节点按需与显存仲裁**：
  * **本机 Mac**：自适应模型发现、`max_hot` LRU 热驻 + `POST /v1/memory/release` 秒级释放权重与闲置自动回收；
  * **远程 WSL / CUDA 节点**：零常驻服务、无 ComfyUI 插件腐烂，基于 SSH + `uv run` 按需拉取权重（受控 LRU 缓存）并支持 **Agent 自主编写并提交生图/生视频 Python 工作流**；
  * **云端弹性 GPU**：接入 Colab 唤醒状态机、CU 消耗追踪与抢卡失败优雅降级。
* **内置全模态工作台 + 算力账本**：浏览器直达对话/识图调优、生图、生视频、个人声音克隆配音（含 ASR 自动复听核字）与三节点实时显存/功耗/CU 监控。

## 快速开始

```sh
cargo build --release --locked
mkdir -p ~/.config/mira
./target/release/mira init-config > ~/.config/mira/mira.toml
./target/release/mira diagnose
./target/release/mira serve              # 打开 http://127.0.0.1:8003/ 进入内置工作台
./target/release/mira status             # 查看三节点实时算力与模型驻留状态
./target/release/mira image "晨光中的陶艺花瓶" -o ./vase.png
./target/release/mira tts "你好 Mira" --verify-asr -o ./hello.wav
./target/release/mira skill install      # 一键为 Pi / Agents / Claude / Codex 安装 Mira Skill
./target/release/mira run --node wsl workflow.py   # 在 WSL 按需运行 PEP 723 CUDA 工作流
```

## 路线图

- [x] **Phase 0**：开源仓库骨架、Rust 工程与 CI 门禁、双语规范、架构定稿
- [x] **Phase 1**：Rust 核心守护进程（`axum + tokio + rusqlite`）、自适应 Splash 网关、`Arbiter` 属性测试、Qwen3-TTS 声音克隆 + Qwen3-ASR 自动复听、Lumen Editorial 风格 Web 工作台
- [x] **Phase 2**：WSL / CUDA 无常驻按需运行器（`uv` + ModelScope/HF 镜像优先 + LRU 权重缓存 + Agent 工作流沙箱）、`nvidia-smi` 实时遥测与 Image/Video 工作台
- [x] **Phase 3**：Colab 弹性算力与 ComfyUI/VLM 调度、统一模型中心、原生 SwiftUI 菜单栏客户端 `Mira.app` + `WidgetKit` 桌面小组件、全模态 CLI 与 Agent Skill（`mira image/video/music/tts/asr/chat/skill`）、CI/Release/RC 自动发版流水线

## License

[MIT](LICENSE) © 2026 Surfire
