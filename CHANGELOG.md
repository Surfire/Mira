# 更新日志 / Changelog

本文档记录 **Mira** 的重要版本里程碑与工程变更。

---

## v0.1.0（GA 正式版）

### Apple Silicon 核心控制面与 Splash 1.7.8 性能升级
- **Splash 1.7.8 持久化 KV 缓存与 M5 自适应加速**：默认启用跨会话 SSD 持久化 KV 缓存与 `--activations auto --weights auto`（实测 `Qwen4-35B-A3B-4bit` + `DFlash2` 在 M5 Max 上均速 `234–285 tok/s`、p50 TTFT `31–72 ms`、多轮缓存复用率 `96.7%`），完善 `timings.predicted_per_second` 准确提取。
- **确定性 `Arbiter` 显存仲裁与持久化常驻锁**：关闭 Splash 内置抢占释放，统一由 Mira `Arbiter` 按 `idle_release` 策略精确回收空闲权重；支持在 Web Studio 与配置间原子持久化 `pinned_models`，重启后保持常驻保护且严守在途请求防驱逐边界。
- **SQLite 账本与遥测写入优化**：高频遥测写入节流并建立 `(node, id DESC)` 覆盖索引，72 小时自动裁剪历史采样并每 200 次写入执行 `WAL` 被动检查点，保障长期常驻零膨胀。

### 远程 WSL / Linux CUDA 零常驻按需引擎
- **Idle-TTL 临时 ComfyUI-GGUF 运行时**：支持在 16 GB 显存显卡（如 RTX 4070 Ti SUPER）上按需拉起隔离的 `MiniMax-H3-Image`（6 步 1024×1024，支持 `<Picture 1..9>` 多图人物一致性编辑）、`MiniMax-H3-Video`（8 步 Turbo 带原生 32 kHz 立体声与 `--from-last-frame` 无缝续镜）及 `MiniMax-H3-Ref2V`（4 步多角色一致视频）。
- **Plato's Key 极速编码与 SageAttention**：默认启用轻量视觉/文本编码器与 SageAttention 加速（6 步生图/编辑热态 `~27–30s`，8 步有声视频 `~81–100s`），支持 WebSocket 实时进度回传、取消中断与任务结束超 Idle-TTL 后自动释放回 `298 MiB` 空闲显存（并主动复探显存状态刷新总览）。
- **默认本地 WSL 路由策略**：生图与生视频默认直路由至本机 WSL CUDA 节点，云端弹性节点仅在显式指定 `--node colab` 或手动唤醒时才触发，绝不静默消耗云端额度。

### Web Studio、品牌文档与双语 Wiki
- **图库灯箱与交互打磨**：生图工坊新增应用内图片灯箱（支持键盘左右切图、一键「设为参考图」、参数详情与下载），并与内置模型目录芯片保持单一真相源同步。
- **Lumen 级双语首页与完整 Wiki**：重构中英文 `README.md` / `README.en.md`，新增 13 篇中英双语 Wiki 指南、`CHANGELOG.md`、`CONTRIBUTING.md` 及完全脱敏的深浅双色 Web Studio 实机截图。

---

## v0.1.0-rc.1（首个候选发布版）

### Phase 0–1：Rust 控制面骨架、本机 LLM 网关与语音工坊
- 建立 MIT 开源仓库骨架、`Rust 2024 + axum + tokio + rusqlite (bundled) + clap` 单二进制守护进程与 CI 门禁（`cargo fmt/clippy/test`、`check-i18n.py`、`check-sanitized.py`）。
- 实现自适应本机磁盘模型发现（自动匹配 `DFlash2` 草稿权重）、`ArbiterCore` 属性测试、OpenAI 兼容流式代理与内嵌 Lumen Editorial 双语 Web Studio（Warm-Paper Light / Warm-Dark）。
- 接入隔离的 `Qwen3-TTS`（个人声音克隆与 CustomVoice 预设，RTF `~0.52`）与 `Qwen3-ASR`（自动复听字符级 Diff 校验与 `.srt` 字幕导出）。

### Phase 2：WSL / Linux CUDA 无常驻按需执行器
- 基于 SSH + `uv run --script` 实现 PEP 723 Python CUDA 工作流沙箱，支持 ModelScope / HF-Mirror 镜像优先、受控 LRU 磁盘权重缓存（`mira cache --prune`）、`MIRA_PROGRESS` 实时进度条与进程组级取消清理。
- 接入 `nvidia-smi` 实时显存/温度/功耗遥测及内置 `Z-Image-Turbo` / `Wan2.2-TI2V-5B` 预设。

### Phase 3：原生 macOS 客户端、音乐工坊、统一模型中心与发版流水线
- 新增 Apple Silicon 本地 `MiniMax-Music3` MLX 音乐工坊、本地 LLM「AI 作曲写词」以及按需懒缓存的 `FLAC / MP3 320k / M4A 256k / WAV` 音频导出。
- 新增统一模型目录（`GET/POST/DELETE /api/catalog`）与一等算力节点管理向导（`/api/nodes` + 连通性探测）。
- 上线原生 SwiftUI 菜单栏应用 `Mira.app` 与 `WidgetKit` 桌面小组件（5 秒原子快照 `widget-snapshot.json`），消除菜单栏弹窗玻璃缝隙并强制 `no-store` 缓存头保证内置 UI 始终最新。
- 补齐全模态单行 CLI（`mira chat/image/video/music/tts/asr/enhance/nodes/models/run/skill/update`）与一键 Agent Skill 安装器（`mira skill install`）。
- 建立 GitHub Actions CI 与双轨发版流水线（`.github/workflows/ci.yml` & `release.yml`），自动打包 `Mira-macos-arm64.dmg`、`Mira-macos-arm64.zip`、`mira-cli-macos-arm64.tar.gz` 与 `SHA256SUMS.txt`（并在 `macos-15` 运行器预装 `ffmpeg` 与 `librsvg`）。
