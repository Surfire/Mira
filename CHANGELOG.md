# 更新日志 / Changelog

本文档记录 **Mira** 的重要版本里程碑与工程变更。

---

## v0.6.0

- **WSL `wsl/noctq-v4` 双引擎并存与显存/延迟深度优化**：接入 `wsl/noctq-v4`（Qwen-Image-2.1 7B INT8 + Qwen3-VL-8B），复用既有 WSL ComfyUI `:18189` 并在跨模型家族切换时自动 `/free` 释放显存（`H3-Image ↔ NoctQ V4 ↔ H3-Video` 零 OOM）；新增 Linux `/proc/net/tcp{,6}` 端口监听秒判，消除 WSL2 mirrored 网络访问未监听 `:18091` 导致的 **10.5 秒**假超时黑洞；多参考图自动挂载 ComfyUI 原生 `QwenImage21Cache(device="auto", dtype="int8")`（老版本优雅降级）并按参考图数量自适应调整参考分辨率（1–2 图 `1024`、3–4 图 `768`、5+ 图 `640`）。RTX 4070 Ti SUPER 16 GB 实测：单人 6 步 `22.1s → 11.8s`（1.9×）、三人 25 步 `77.6s → 48.6s`（KV 显存 `12.8 GB → 3.75 GB`）、三人 6 步 LoRA **`8.5s`**、四人 25 步 `171.3s → 60.7s`（2.8×，消除显存换页）、四人 6 步 LoRA **`18.0s`**。
- **原生单人 + 多人角色参数（CLI / MCP / HTTP 全链路）**：`mira image` 与 `mira video` 的 `--char` 原生支持单人、重复与逗号分隔（如 `--char alice --char bob` 或 `--char alice,bob,carol`，最多 9 个参考槽位），MCP（`mira_generate_image` / `mira_generate_video`）与 HTTP API（`/api/images/generate`、`/v1/images/generations`、`/api/videos/generate`、`/v1/videos/generations`）同步支持 `character` + `characters: [...]`；自动按序注入 `<Picture 1..N>` 与自然序数映射、合并去重各角色负向词、动态平移 `--pose-ref` 隔离槽位（及视频 `--from-last-frame` 偏移），HTTP 边界严格以 `validate_character_id` 拦截路径穿越（返回 `400`）。
- **通用远端 LoRA Studio、多槽叠加与同 Seed A/B 对比**：以远端 `ComfyUI/models/loras/` 为唯一事实源（60s 缓存、按模型 `--matched-only` 过滤、自动读取同目录 `.meta.json` 触发词与推荐权重），支持最多 3 个 LoRA 叠加（`a:0.8,b:0.85` 或结构化 `loras` 数组）及 `compare_group` 同 Seed 并排对比，贯通 `mira loras list`、MCP、HTTP API 与 Web Studio。
- **Web Studio 精密动效体系（Phase 0 + Phase 1）与下线 Mac 本地生图**：新增零外部依赖原生 ES 模块 `web/js/motion.js`（符合严格 CSP、`prefers-reduced-motion` 与离屏自动停帧），落地真实 SSE 驱动的校准算力导轨进度条与删除磁盘文件 / 唤醒 Colab 的 0.8s 匀速长按安全确认；精简下线 `mac_local` 本地生图管线（保留 Apple Silicon 本地 LLM / VLM / TTS / ASR / `MiniMax-Music3`），显式或回退至 `mac_local` 的生图请求返回明确 HTTP `400`。
- **Dual-engine WSL `wsl/noctq-v4` & major latency/VRAM wins**: Added `wsl/noctq-v4` (Qwen-Image-2.1 7B INT8 + Qwen3-VL-8B) sharing the existing WSL ComfyUI `:18189` instance with automatic cross-family `/free` VRAM unloading; added Linux `/proc/net/tcp{,6}` fast port detection to eliminate the **10.5s** WSL2 mirrored-network SYN timeout on dormant `:18091`; auto-attached ComfyUI's native `QwenImage21Cache(device="auto", dtype="int8")` (with capability probe fallback) plus adaptive multi-reference resolution (`1024` for 1–2 refs, `768` for 3–4, `640` for 5+). Measured on RTX 4070 Ti SUPER 16 GB: solo 6-step `22.1s → 11.8s`, 3-ref 25-step `77.6s → 48.6s` (`12.8 GB → 3.75 GB` KV), 3-ref 6-step LoRA **`8.5s`**, 4-ref 25-step `171.3s → 60.7s` (eliminated VRAM thrashing), and 4-ref 6-step LoRA **`18.0s`**.
- **Native single & multi-character parameters across CLI, MCP, and HTTP API**: Upgraded `mira image` / `mira video` `--char` to support repeatable and comma-separated character profiles (`--char alice --char bob` / `--char alice,bob,carol`, up to 9 refs) and added `character` + `characters: [...]` to MCP and HTTP image/video endpoints; automatically binds ordered `<Picture 1..N>` + natural ordinals, merges deduplicated negative prompts, shifts `--pose-ref` and video `--from-last-frame` slots cleanly, and enforces strict `validate_character_id` path-traversal rejection (`400`) on HTTP boundaries.
- **Generic Remote LoRA Studio, multi-LoRA stacking & same-seed A/B**: Added disk-authoritative LoRA discovery (`mira loras list`, MCP `include_loras=true`, `GET /api/loras`, Web Studio LoRA picker) with `--matched-only`, sibling `.meta.json` trigger words, up to 3 stacked LoRAs, and `compare_group` same-seed A/B linking.
- **Web Studio Motion Phase 0 + Phase 1 & Mac local image retirement**: Added zero-dependency CSP-safe `web/js/motion.js` with SSE-driven calibrated rail progress and 0.8s hold-to-confirm safety gates for destructive file deletes and Colab wake; retired Mac local image generation (`mac_local` image returns HTTP `400`) while keeping Apple Silicon LLM/VLM/TTS/ASR/`MiniMax-Music3`.

---

## v0.5.1

- **Splash 1.9.2 适配与持久化缓存隐私开关**：新增 `[llm].persistent_cache` 可选开关（默认开启，设为 `false` 时省略 `--persistent-cache`，避免在 SSD 落盘未加密 `splash-replies` 与跨重启明文前缀 token），并在用户 `extra_args` 含 `--max-cache-disk 0` 时自动抑制 `--persistent-cache` 以避免 Splash 1.9.2 拒启；`resolve_activations` 在 M5+ 自适应模式下为 `Inkling-2` 家族保留 Splash 1.9.2 的 `bf16` 质量默认（其余模型保持 `auto` 加速，显式覆盖始终生效）；`src/gateway/api_eval.rs` 补齐对 Splash 1.9.x `/status`（含 schema v9）中 `memory_actual.current_bytes` 与 `metrics.draft_acceptance_rate` 的准确采集。
- **M5 Max 128 GB 实机升级收益（Splash 1.9.1 → 1.9.2）**：`Muse-Glimmer-1.5-30B-INT4-Q4_K`（`reasoning_effort=low`）16.7K 预填充提速 **+62.9%**（`694 → 1131 tok/s`）、4 并发聚合吞吐 **+65.5%**、4 并发中位首字 **-46.6%**、写代码解码 **+19.8%** 且省内存 **1.10 GiB**；`Qwen4-35B-A3B-Splash` 4 并发首字 **-21.4%**、20K 预填充 **+14.0%**（`6824 → 7778 tok/s`）、Metal 内存省 **4.03 GiB**。
- **Splash 1.9.2 compatibility, persistent-cache privacy opt-out & live `/status` metrics**: Added optional `[llm].persistent_cache` (defaults to `true`; set `false` to disable `--persistent-cache` and avoid persisting unencrypted `splash-replies` / prefix tokens on SSD) and automatically suppressed `--persistent-cache` when `extra_args` specifies `--max-cache-disk 0` (which Splash 1.9.2 rejects); updated M5+ adaptive `resolve_activations` to preserve Splash 1.9.2's `bf16` default for `Inkling-2` while keeping `auto` for Qwen/Muse Glimmer; fixed `api_eval.rs` to read Splash 1.9.x `/status` (including schema v9) `memory_actual.current_bytes` and `metrics.draft_acceptance_rate`.

---

## v0.5.0

- **69.6ms 实时流式 TTS + 双层精准实时 ASR + 语音常驻**：`workers/tts_worker.py` 新增 `POST /synthesize_stream`（24 kHz 流式 WAV 帧、分句接力、零前瞻峰值限幅、克隆声纹缓存）并接入 `POST /v1/audio/speech`（`stream: true` 零落盘透传，M5 Max 实测首块音频 **69.6ms**）；`workers/asr_worker.py` 与 `src/gateway/asr_stream.rs` 升级为双层接力听写——`partial=true` 走 CPU SenseVoice 10s 滑窗（**56ms**，真正透传语种），`partial=false` 停顿定稿自动升级 `Qwen3-ASR-1.7B`（**284ms**，彻底根治中英混杂误识别与长语音 $O(N^2)$ 卡顿），支持 Silero-VAD，64 GiB+ Mac 默认语音常驻（单点收口于 Rust 且尊重用户显式 TTL）。
- **1 秒实时草图预览 + WSL 软切显存 + Mac H3 常驻 + 图库索引分页**：Diffusers 线性 latent→RGB 与 ComfyUI 二进制 WS 预览帧通过临时 `MIRA_PREVIEW`（严格白名单 `jpeg`/`png`/`webp` 且不落盘 SQLite）经既有 SSE 实时渲染；ComfyUI 改为 WS `executing(node=None)` 即时取图并按 SHA-256 去重参考图；Diffusers ↔ ComfyUI 切换改用软释放显存（`:18091/unload` + `:18189/free` + `/system_stats` 轮询）保留进程热态，显式 `unload_before` 保持全量硬清理；Mac `MiniMax-H3-Image-8bit` 接入 `PersistentVenvWorker` 常驻子进程；图库新增 `GalleryMetaCache`、完成时异步缩略图预生成以及 `offset`/`q`/`modality=all` 分页搜索。
- **万能对话页 + 纯 Rust 文档提取（#39）+ 隔离沙箱 Artifacts + `⌘K` 全文搜**：新增零外部依赖纯 Rust `src/doc_extract.rs` 与 `POST /api/chat/extract`（支持 PDF / DOCX / XLSX / PPTX / CSV / 代码提取与流式防解压炸弹预算护栏）；新增独立隔离 CSP 宿主页 `GET /artifact-sandbox`（`sandbox allow-scripts; default-src 'none'` + `nonce` 握手）支持 HTML/JS/SVG/Mermaid 真交互预览；对话框放开全文件拖放（文档提取 + 音频自动转写）、内联实时麦克风听写、回复流式朗读、对话内 `/image` `/music` 进度卡片、消息悬停编辑分叉（`‹ 1/2 ›`）与 `⌘K` 全文搜索历史对话正文及图库。
- **Sub-250ms streaming TTS, two-tier speculative ASR & warm voice residency**: Added chunked `POST /synthesize_stream` (24 kHz streaming WAV, sentence pipelining, causal peak-safe gain, persistent clone prompt caches) wired into `POST /v1/audio/speech` (`stream: true`, measured **69.6ms** first PCM chunk on M5 Max); upgraded live WS ASR to two-tier SenseVoice CPU 10s sliding partials (**56ms**, honoring per-request language) + `Qwen3-ASR-1.7B` Metal final calibration (**284ms**), plus Silero-VAD support and Rust-centralized 64 GiB+ warm residency.
- **1s live latent previews, WSL soft VRAM switch, warm Mac H3 & paginated gallery**: Streamed bounded `MIRA_PREVIEW` (`jpeg`/`png`/`webp` only, ephemeral SSE, never stored in SQLite) from Diffusers and ComfyUI; added instant ComfyUI completion wakeup + SHA-256 reference dedup; replaced mutual `SIGKILL` in Diffusers↔ComfyUI handoffs with soft VRAM release + `/system_stats` polling (keeping full teardown for explicit `unload_before`); added warm `PersistentVenvWorker` for Mac `MiniMax-H3-Image-8bit`; added `GalleryMetaCache`, commit-time async thumbnails, and `offset`/`q`/`modality=all` gallery pagination.
- **Universal Chat Studio, pure-Rust document extraction (#39), sandboxed Artifacts & full-text `⌘K`**: Added zero-new-crate pure-Rust `POST /api/chat/extract` (PDF/DOCX/XLSX/PPTX/CSV/code with strict per-cell/stream amplification budgets); added isolated CSP `GET /artifact-sandbox` host with nonce handshake for interactive HTML/JS/SVG/Mermaid previews; unlocked all-file drag-drop, inline WS mic dictation, streaming Read-Aloud, inline `/image`/`/music` SSE job cards, user turn edit-and-branch (`‹ 1/2 ›`), and full-text SQLite `turns_json` + gallery `⌘K` search.

---

## v0.4.0

- **本地推理引擎解封印与签名权限修补**：网关绑定后在后台自动预热 `pinned_models`（停机时通过 `CancellationToken` 干净取消）并保护常驻模型免遭闲置驱逐；Splash 1.9.1 持久化前缀缓存自动扩容至 `--max-cache-disk 64G`（剩余磁盘 `>= 150 GiB`）与 `--cache-history-spacing 4K`；`Muse-Glimmer-1.5-30B` 自动启用原生 `--kv-format q4_gs32_zpf16`；完整本地模型默认加 `--offline` + `HF_HUB_OFFLINE=1`；大内存默认并发通道由 `8` 回调至 `4` 消除冷启校准耗时；补齐 `MiraApp.entitlements` Hardened Runtime 麦克风权限。
- **单端口本地 + 云端统一网关与零配置发现**：新增 `~/.config/mira/secrets.json`（`0600` 原子写入、origin 绑定防跨源泄露、API 仅回显掩码）；内置 **OpenAI / DeepSeek / Google AI Studio（`/v1beta/openai`）/ OpenRouter / 自定义** OpenAI 兼容预设，通过 `<provider_id>/<model_id>` 透明流式转发并记录 Token/TTFT 账本，聚合进 `/v1/models` 与 Studio 选择器，严格保证本地模型优先且绝不静默回退云端；新增零密钥 `GET /.well-known/mira.json` 发现端点、非回环绑定才启用的 macOS Bonjour `_mira._tcp` 广播，以及模型/节点页云端预设弹窗与一键复制 Lumen/OpenAI 配置。
- **CLI 协处理器升级、精简 MCP 与前端零卡顿**：`mira chat` 支持多图 `--image`（自动走 `/v1/vision/cache`）、`--video`、多 `-f/--file`、`--json-schema`/`--json-object`、`-c/--continue` 与 `--session`；新增 `mira batch`（共享 prefill + 顺序流式 JSONL）与 `mira tts --play`；动作命令支持本机回环懒唤醒（只读命令豁免）；`mira skill install` 增加 `antigravity` 目标；`mira mcp` 默认精简为 10 个高频工具（`--admin` 开启全量）；Studio 修复流式同步读 `scrollHeight`、切页 SWR 缓存、模型表首刷 FNV-1a 行哈希及长列表 `content-visibility: auto`。
- **Local engine unleash & macOS mic entitlement**: Added cancellable background `pinned_models` pre-warming on daemon startup and pinned alias protection in `reap_idle_models`; auto-enabled `--max-cache-disk 64G` (when `>= 150 GiB` free), `--cache-history-spacing 4K`, `Muse-Glimmer-1.5-30B` native `--kv-format q4_gs32_zpf16`, and `--offline` for complete local models on Splash 1.9.1+; lowered adaptive default concurrency lanes from `8` to `4`; added `macos/MiraApp/MiraApp.entitlements` (`com.apple.security.device.audio-input`) for Hardened Runtime builds.
- **Single-port unified local + cloud gateway & discovery**: Added isolated `0600` `secrets.json` storage with origin-bound secret reuse protection and masked API output; added OpenAI, DeepSeek, Google AI Studio (`/v1beta/openai`), OpenRouter, and custom OpenAI-compatible presets with zero-hot-path-tax `<provider_id>/<model_id>` streaming proxy, ledger telemetry, unified `/v1/models` aggregation, exact local model precedence, and zero silent local-to-cloud fallback; added zero-secret `GET /.well-known/mira.json`, non-loopback macOS Bonjour `_mira._tcp` advertisement, and Studio Cloud Provider wizard + 1-click Lumen/OpenAI config copy.
- **CLI coprocessor upgrades, lean MCP & zero-jank Studio**: Upgraded `mira chat` with repeatable `--image` (using `/v1/vision/cache`), `--video`, repeatable `-f/--file`, `--json-schema`/`--json-object`, and `-c/--continue`/`--session`; added `mira batch` (shared prefill + ordered streaming JSONL) and `mira tts --play`; added loopback auto-wake for action commands (exempting read-only commands); added `antigravity` to `mira skill install`; trimmed default `mira mcp` to 10 daily-driver tools (`--admin` for full catalog/eval/Colab tools); eliminated Web Studio streaming layout thrash, added tab-switch SWR caching, FNV-1a `data-row-hash`, and `content-visibility: auto`.

---

## v0.3.3

- **对话会话与历史导入按第一性原理简化**：`/api/chat/sessions/{id}` 的 `PUT` / `PATCH` / `DELETE` 将 `expected_updated_at_ms` 改为可选（单用户默认直接更新/删除，显式传入版本号时仍支持乐观锁校验），并合并为单条缓存 SQL；旧浏览器 `localStorage` 仅在确实存在非空且未入库的历史会话时才展示「导入本地历史」按钮，消除空会话常驻按钮噪音与多跳冲突副本分支；同时清理旧版对话顶栏遗留样式与死文案。
- **CI 流水线瘦身提速**：将跨平台 Rust `clippy` 与全量单元测试下沉至 `ubuntu-latest`（改用 `Swatinem/rust-cache@v2`），`macos-15` 仅执行原生 `cargo check` 与 SwiftUI 测试，按需通过 `workflow_dispatch` 干跑打包，按分支自动取消重复排队，根治主线 macOS 队列长时间排队取消问题；同时补齐 `src/cli/daemon.rs` 的 Linux `#[cfg]` 门控。
- **升级回归自动化**：新增纯标准库 `scripts/smoke-upgrade-chat.py`，一键验收 `/health`、`/api/version`、Studio 对话侧栏与内嵌模型选择器 DOM 标记以及 SQLite 会话 CRUD 闭环与自动清理。
- **First-principles chat session & import simplification**: Made `expected_updated_at_ms` optional on `PUT` / `PATCH` / `DELETE /api/chat/sessions/{id}` (last-write-wins for single-user workflows while keeping opt-in CAS when supplied) and collapsed SQLite updates into single cached statements. The browser history import button now appears only when legacy `localStorage` actually holds non-empty unimported conversations, removing permanent button noise, conflict-copy loops, and dead CSS/locale keys.
- **Lean, fast CI pipeline**: Moved cross-platform `cargo clippy` and `cargo test` onto `ubuntu-latest` with `Swatinem/rust-cache@v2`, kept `macos-15` focused on macOS `cargo check` and SwiftUI tests, made unsigned DMG/ZIP packaging opt-in via `workflow_dispatch`, enabled per-branch concurrency cancellation, and gated macOS-only LaunchAgent helpers in `src/cli/daemon.rs` for clean Linux Clippy builds.
- **Automated chat upgrade smoke**: Added stdlib-only `scripts/smoke-upgrade-chat.py` to verify `/health`, `/api/version`, Studio chat workspace markers, and a clean SQLite session CRUD round-trip.

---

## v0.3.2

- Studio 对话新增可折叠会话栏、搜索与置顶，并在输入框旁提供模型选择。可直接打开已有 SQLite 历史，也可按需手动导入浏览器里的会话。
- 网关重启后，已打开的本机 Studio 自动恢复实时连接，保留当前视图和草稿，无需手动重载页面。连接恢复不会重发原请求。
- Mac 首次打开工作台时若网关离线，网关上线后会自动加载。新提交的评测及对比任务被重启中断时，账本和对应报告会标明原因。
- 任务详情缺失时，工作台停止追踪并显示状态未知。读取账本临时失败时继续查询，不把断线当成任务失败。
- 手动轮换 API 密钥后请更新显式配置的凭据，自动续期仅限本机回环地址。从旧版升级前先保存草稿，切换后重新打开工作台。
- Studio Chat adds a collapsible sidebar for search and pinned conversations, with a model picker next to the composer. Open existing SQLite history directly or import conversations from the browser when needed.
- Open local Studio pages reconnect automatically after a gateway restart. The current view and draft stay in place, and reconnecting does not replay the original request.
- A Mac Studio window first opened offline loads when the gateway returns. New runs and comparisons interrupted by a restart record the reason in history and the matching reports.
- Studio stops tracking a confirmed missing job and reports its status as unknown. Temporary history errors remain retryable.
- Update credentials after manual API key rotation. Session renewal requires a loopback address. Save drafts before upgrading from an older version, then reopen Studio.

---

## v0.3.1

- 修复 Mira.app 和 Studio 保持实时订阅时，网关重启可能一直等不到旧连接结束的问题。收到停止信号后，网关会结束被动订阅，已有 HTTP 请求可继续完成，随后清理引擎并写回账本。
- 总览复用账本中相同时间窗的统计，分别计算本地自然日和滚动 24 小时。统计声音数量时，跳过逐个样式的音频文件检查。无需迁移数据库。
- Studio 在节点刷新失败时保留已有列表。对话失败时显示可操作的提示，保留新草稿。删除预览失效后要求重新核对，上传超出限制的语音返回 HTTP 413。
- 补充双语密钥轮换指引和重启后性能对比方法。升级保留原有配置和密钥。Linux 快速检查与 macOS 原生检查并行，修复 Rust 1.101 的三处 Clippy 警告。

---

## v0.3.0

从 0.2.3 升级可使用下方候选版中列出的模型管理、评测、流式语音及工作流恢复功能。请先备份配置和任务账本，停止正在使用该账本的旧网关，再替换应用并启动新版。已有配置请保留，缺少配置时可运行 `mira diagnose --fix`。

### 正式版修复与迁移

- 通过 CLI 删除模型文件时，先运行 `mira models delete-plan <ID> --delete-files`，再将核对过的令牌传给 `mira models delete <ID> --delete-files --plan-token <TOKEN> --yes`。旧脚本仅传 `--yes` 将被拒绝。解除登记不需要令牌。原位导入 MLX 模型时，删除计划保留不属于该模型的文件。
- 同一任务账本只能由一个网关执行启动恢复。另一个端口上的重复实例不会重置在途任务。桌面端启动后台网关时保留已运行的常驻进程。
- 流式转写自动模式对连续长语音分段返回结果。手动模式每段应在 60 秒内发送 `eos`，超长会返回 `utterance_too_long` 并断开连接，避免只返回末尾内容。
- 评测要求实际执行节点与选定节点一致。评测节点不可用时不向备用节点派发，常规媒体任务保留原有回退策略。
- 同步中英文安装指南、CLI 帮助与 Agent Skill。安装和升级时保留已有配置和密钥。

---

## v0.3.0-rc.1

### 模型管理与评测

- 模型中心统一查看本机、SSH 与 Colab 模型，支持原位导入和设置本机默认模型。登记模型只修改目录。下载先预览来源、版本和文件，Web 确认与重试保留已核对的文件身份。暂停和恢复按传输端实际能力提供，重新打开工作台仍可看到已暂停任务。
- 删除权重前先预览计划，再确认执行。旧的 `DELETE /api/catalog/item` 只解除登记。删除和远端缓存清理校验当前文件状态，并保护在用及共享权重。
- Web、CLI、MCP 统一支持快速、指定场景和标准评测。默认不唤醒云节点，指定场景需提供非空列表。新版套件不执行生成的代码，旧报告可读。新评测与历史按算力节点和模型区分，同批对比在同一节点运行，ASR 项仅检查连通性。
- 新增模型下载预览、测试和对比的 CLI 命令。MCP 提供 20 项工具，涵盖原位导入、删除计划与执行、下载预览、模型测试及评测结果。

### 本机推理与工作台

- 适配 Splash 1.9.0 / 1.9.1 的能力探测、原生 GGUF 及 Muse Glimmer 1.5 30B。按模型家族选择默认思考档位，按引擎能力启用视觉、视频、草稿与 KV 缓存选项。GGUF 扫描复用已解析的文件头，首次发现与刷新在后台执行，展示可使用最近的快照。
- 提供独立的视觉输入缓存与可被前台请求抢占的对话预填充接口。实时 ASR 使用 PCM WebSocket，支持语音活动检测与发言结束。配置 SenseVoice 后，可将流式转写交给独立 CPU 执行器，批量转写仍由 Qwen3-ASR 处理。语音工作台增加本机 MOSS-TTS-Nano 选项。
- 工作台读取失败时保留已加载数据并支持单独重试。图库可请求轻量列表，默认响应和完整元数据仍可读取。尚未配置对话模型时保留文本草稿与附件。
- WSL 作业的产物取回失败后，可重试取回。成功后，工作流历史和任务详情会同步显示成功，无需重新运行脚本。
- Energy Mode 区分已配置目标与 Splash 运行值。运行值不一致或暂不可用时保留目标信息，应用或保存未完成时可以重试相同档位。
- 重复启动 Mira 遇到端口冲突时，不再把运行中的任务误记为已取消。`mira daemon status` 只读取常驻服务自身的状态和进程号。
- 在 macOS 上保存模型或节点设置时，临时配置文件和写入后的 `mira.toml` 仅允许当前用户读写，避免因系统默认权限扩大读取范围。
- macOS 设置窗口随内容变化调整尺寸。「关于 Mira」显示构建提交、Web 摘要与已知的本地修改状态。CI 与发布验证包含 ASR Worker 测试。

---

## v0.2.3

### Apple Silicon 硬件与 Splash 引擎能力自适应调优
- **硬件画像与引擎能力单次探测（零热路径税）**：`Arbiter` 在冷启动阶段通过 `sysctl`（`OnceLock`）自动识别本机 Apple Silicon 代际（`M1`–`M5+` / 非 Apple CPU）与统一内存容量，并单次探测 `<splash_bin> serve --help` 真实支持的 CLI 标志（缓存复用），确保同一安装包在不同 Mac 芯片、不同内存规格及 Splash 1.7.x / 1.8.2+ 上均零配置安全自适应。
- **三轴正交自适应策略 + 显式配置优先**：
  - **KV 缓存（`kv_format`）**：当本机 Splash 支持 `nvfp4` 且模型为 `Qwen4-35B-A3B` 时默认启用原生 `--kv-format nvfp4`（约 0.58× `int8` 内存）；旧版 Splash 或其他模型家族自动跳过，配置 `kv_format = "int8"|"bf16"` 可随时覆盖。
  - **M5+ 激活加速（`activations`）**：仅在检测到 **Apple M5 及更新芯片**且 Splash 支持 `--activations` 时自动启用 `--activations auto`（M5 Max 上 4.8K 冷预填充提速 **+22.5%** 至 `~5,830 tok/s`，单步解码再降 6–16%）；M1–M4 与其他 CPU 保持 Splash 默认精度，不强行启用无效选项。
  - **高内存高并发槽位（`max_concurrent_requests`）**：新增可选 `[llm].max_concurrent_requests`（`1..=8` 边界校验与去重透传）；未配置时，仅在 **≥96 GB 统一内存**且 Splash 支持该参数时自动启用 `8` 并发槽（M5 Max 128 GB 上 8 路并发最慢 TTFT 从 `3.49s` 降至 **`257 ms`**、8 路代码并发聚合吞吐达 **`707.9 tok/s`** 且零权重换出），小内存机型保持 Splash 默认 `4` 槽避免额外内存开销。

---

## v0.2.2

### 语音工坊 MLX 单线程稳定性根治与多风格声音克隆工作室
- **MLX 语音 Worker 单线程亲和加固与轮转日志**：将 `tts_worker.py` 与 `asr_worker.py` 全部 MLX 加载、推理、卸载与空闲回收操作固定至单一常驻 `mlx-worker` 线程（并将纯 NumPy/Python 产物拷贝出线程），彻底根治 Python 3.14 线程销毁 `SIGSEGV`（`CompilerCache::~CompilerCache`）与 MLX 0.32 `Stream(gpu, 2)` 跨线程报错，同时保持 `/health` 非阻塞及 `ffmpeg`/WAV CPU 后处理零阻塞；`src/voice.rs` 接入 `PYTHONUNBUFFERED=1` 与 5 MiB 轮转日志（`<data_dir>/logs/voice-{tts,asr}.log`）。
- **多风格声音克隆工作室与表现力控制**：新增多风格声音档案管理（`/api/voice/profiles`）、语调/节奏/情绪韵律参数控制（`top_p`/`top_k`/`repetition_penalty`）、本地化平坦动态与 ASR 核字告警、对齐 `default_tts_temperature = 0.78`，以及 macOS `WKWebView` 回环域原生麦克风录制授权与 CLI/MCP 对齐。

### Splash 1.8.2 深度集成与 Energy Mode（`gpu_share`）全栈联动
- **新一代草稿权重、`nvfp4` KV 与模型家族扩展**：`discovery` 支持有序草稿候选列表，`Qwen4-35B-A3B` 跨缓存优先选用官方 `incoai/Qwen4-35B-A3B-DFlash2` 并自动回退至 `RadixArk`；移除 `Qwen4-35B-A3B` 硬编码 `--activations auto` 以启用 Splash 1.8.2 原生 `bf16` 默认值；新增 `Qwen3.8-Flash-Next` 支持及 `[llm]` 可选 `kv_format`（`nvfp4` 严格限定于 `Qwen4-35B-A3B`）、`activations`、`gpu_share` 配置与 Splash 1.7.x 零破坏向后兼容。
- **全栈实时功耗档位（Energy Mode）与测试日志隔离**：落地零热路径税 `AtomicU8` `gpu_share` 控制与并发 `POST /v1/gpu-share` 扇出（兼容 `200`/`202`）、鉴权保护 `GET/POST /api/llm/gpu-share` + 原子 TOML 持久化、`GET /api/models` 增量字段、`mira gpu-share [50..100]` CLI，以及 macOS 设置页与 Web Studio 模型中心三档（`100% / 75% / 50%`）快捷切换；修复 `Arbiter` 单元测试向真实 `~/.local/share/mira/logs/` 泄漏日志的问题。

### 角色一致性、流式 CLI/MCP、全链路性能与可观测性升级
- **多模态创作与节点预设**：新增角色一致性档案（`mira char` / `--pose-ref` 隔离与画幅/步数护栏）、WSL `Sulphur-3 Q4` 视频预设、最终节点视频能力校验、多 Colab 节点路由及解耦显存锁的异步产物拉取重试恢复；恢复 `POST /v1/` 路由并支持 Anthropic `x-api-key` 头。
- **流式 CLI/MCP 与控制面韧性**：新增 `mira chat` 实时流式输出、原子流式产物下载、`mira jobs` CLI 与 `mira_jobs` MCP 工具；实现 `Arbiter` 发现合并与 RAII 在途租约、`single-shot` 作业终态原子提交、多模态主产物统一筛选；新增晚到 SSE 补帧、懒加载图库缩略图、拆分 TTFT/生成延迟遥测、统一 2h 双轴内存趋势图与构建摘要；补齐契约兼容测试与 CI 冒烟门禁。

---

## v0.2.1

### 安全边界收口、并发竞态消除与零拷贝热路径加固
- **严格同端口同源会话 + 统一鉴权/CORS 中间件**：收紧 `mira_session` Cookie 仅在无 `Origin` 或严格同 `(scheme, host, port)` 时放行，移除跨端口 `Access-Control-Allow-Credentials: true` 并修复非 UTF-8 `Host`/`Origin` 的 Fail-Open 缺陷；为 `/api/*` 与 `/v1/*` 统一接入 `OPTIONS` 预检与鉴权中间件；代理转发到 Splash/Colab 前强制剥离 `Cookie` 与入站 `Authorization` 凭据。
- **`Arbiter` 探活不变量与多节点状态一致性**：新增 `ArbiterCore::sync_probed_state` 防止无锁 3 秒探活将 `Releasing` 覆盖回 `Loaded` 或将活跃 `inflight` 覆盖回 `Released`；修复 SSH 探测失败早退漏写离线遥测导致 `fallback_node` 永不触发的问题；补齐 `WslRunner` 失败早退 SQLite 落库、Colab `stop`/`unload`/`sleep` 显存租约锁（忙返 `409 Conflict`）及排队/声明式取消监听；本机与远端模型拉取接入进程组回收，彻底杜绝孤儿下载进程。
- **LLM/VLM 顶层 `RawValue` 零拷贝改写与全链路提速**：启用 `serde_json` `raw_value` 零拷贝透传 `messages` 大包体，短名/默认思考参数改写无需再反序列化数十 MB 多图请求；`VisionPartProbe` 仅慢路径扫描且首个命中即短路；`VoiceManager::compute_text_diff` 改用线性空间 Hirschberg LCS 并经 `spawn_blocking` 移出 Tokio 线程，同时为 ASR 补齐 `--idle-unload-secs`；SQLite 新增 `idx_jobs_status_modality` 索引并单锁合并 `/api/overview` 与 24h `today` 统计；远程 GPU 遥测升级为单条流式 `nvidia-smi -l 2` 管道 + 20s SQLite 节流；`wsl_comfy_h3.py` 改用零 PyTorch 导入的 `find_spec` 缓存探测 `sageattention` 并真实透传 `guidance`/`fps` 与画幅尺寸。

### 长文对话、Web Studio 与 CLI / MCP / macOS 原生体验打磨
- **解除长文截断与块级增量流式渲染**：Web Studio `Max Tokens` 默认改为留空（自动不限，最高支持 1M 原生上下文，手填上限扩至 `131072`），多轮上下文窗口扩至 48 条并支持 60k 字符落盘与 `1.8M` 预算渐进裁剪（保留深度思考与 A/B 对比记录）；实现块级增量 Markdown 渲染并去除 `data-copy-code` 双倍源码拷贝；修复 SSE 尾行冲刷、流内 `error` 帧捕获、`watchJobEvents` 闪断误杀后台任务及 ASR 核字 `missing`/`extra` 高亮；生图/生视频多参考图去重（体积减半）；内存趋势图升级为真实时间戳 X 轴对齐，模型中心支持多台 `remote_ssh` 动态选择。
- **CLI / MCP 协议与节点编辑修复**：`mira cache --prune` 对齐 `POST /api/wsl/cache` 与 `size_mb`；`mira run --input` 与 MCP `mira_run_workflow` 自动将沙箱外本地文件编码为 `content_base64` 并透传自定义节点及错误状态；修复 `mira nodes probe`、`mira diagnose` 离线假绿与 `PUT /api/nodes/{id}` 部分更新抹除可选字段的问题。
- **macOS 原生客户端与小组件**：`MiraStudioWebView` 就绪时原生放行 Web 多文件/分区拖拽并补齐 `mp4`/`mov` 音频与多图数组桥接；移除 `WKUserScript` 明文 Token 注入并收紧严格同端口站内导航；网关离线且菜单栏隐藏时改用单探针 10→60s 指数退避恢复 App Nap；桌面小组件与 `/api/overview` 统一近 24h `today` 口径（Swift Testing 增至 36 项全绿）。

---

## v0.2.0

### 零信任本地边界、进程组生命周期与显存仲裁加固
- **开箱零配置同源会话 + 严格本地安全边界**：同源 loopback 访问自动签发 `HttpOnly; SameSite=Strict` 会话 Cookie，彻底消除首次启动 `/v1/*` 401；强化 `Host`/`Origin` URL 解析校验（拦截 `localhost.evil.com` 与 DNS Rebinding）、收紧 loopback CORS、全量静态资源注入严格 `CSP`、`/api/artifacts/*` 强制鉴权与 `canonicalize` 防符号链接逃逸，并禁止 `GET /api/wsl/cache?prune=true` 写副作用。
- **远程 SSH 与工作流沙箱加固**：封堵 `uv_bin`/`nvidia_smi_bin`/`model_cache_dir`/`safe_name` 多点 Shell 命令注入（全量字符白名单 + `shell_quote` + stdin JSON 传参，移除 `eval echo`）；将 `WorkflowInputFile.path` 锚定在 `outputs_dir`/`voices_dir` 沙箱内；默认优先加载 SHA/字节校验的内置 `workers_embed`。
- **零孤儿进程与单源显存租约**：补齐 Unix `SIGTERM` + `SIGINT` 优雅关闭与全子进程组（`process_group(0)` + `kill_on_drop`）回收及 SQLite 退出刷盘栅栏；新增 `ArbiterCore::Releasing` 原子过渡态修复快路径驱逐竞态与短名 `manual_release` 绕过；引入 `ColabGpuLease` 读写租约锁彻底根除 Colab VLM 与 ComfyUI 并发抢杀 OOM。

### 100x 核心控制面与多节点管线性能跃迁
- **零税热路径代理与微秒级内核遥测**：`proxy_to_splash` 去除入口磁盘扫描并实现单遍局部解析（`ProxyBodyParsed`），跳过大体积多模态 JSON DOM 重编码；`InstrumentedStream` 改用 8KB 固定环形字节缓冲与首个有效 delta TTFT 提取；macOS 原生接入 `libc::host_statistics64` 替代派生 `vm_stat` 子进程，并彻底消灭闲置 5 秒轮询写盘与 `fsync`。
- **并发仲裁、非阻塞账本与零拷贝媒体流**：`Arbiter` 多端口探活改用 `join_all` 并发与 50ms 指数退避，`parking_lot` 消除锁中毒级联 panic；SQLite 开启 WAL/mmap/`prepare_cached`/`spawn_blocking` 并补齐 `idx_workflows_job_id`；`src/web.rs` 启用 `Bytes::from_static` 与强 `ETag` (`304`)；`/api/artifacts` 升级为 `ReaderStream` HTTP `206 Range` 零拷贝分片拖拽播放与单飞转码锁。
- **SSH ControlMaster、Mac MLX 热驻留池与 Colab 韧性**：远程 SSH 全链路启用 `ControlMaster=auto/ControlPersist=120` 连接池与流式 `ssh -> tar` 零堆内存产物拉取；`mac_mlx_runner.py` 新增 `--serve --idle-ttl` 热驻留服务消除连续生曲/生图冷启动；`tts_worker.py` 将 `ffmpeg loudnorm` 移出推理锁外且 `verify_asr` 仅归一化终选音频；修复 WSL Warm Worker Idle-TTL 竞态与 ComfyUI RFC 6455 WS 分片重组；Colab 增加 3 次瞬态网络容错与真实 `estimated_cu` 核算。

### 模块化架构、多节点路由、CLI 2.0 与原生 `mira mcp`
- **核心垂直拆解与多节点路由**：将巨型单文件垂直拆解为 `src/gateway/*`（11 模块）、`src/colab/*`（5 模块）、`src/wsl/*`（4 模块，per-node `gpu_lock` 支持多台 `remote_ssh` 并行）与 `src/cli/*`（7 模块，`src/main.rs` 精简至 34 行）；新增 `CapabilityRouter` 激活 `RoutingConfig` 与 `fallback_node`；落地结构化 `MiraError` 信封与分层 `16MB/160MB` BodyLimit；补全 OpenAI `GET /v1/models/{*id}` 无冷启、同步生图返回及音频 `response_format`。
- **原生 stdio `mira mcp` 与 POSIX CLI 2.0**：交付零依赖 MCP `2024-11-05` JSON-RPC 服务端（暴露 12 项多节点工具）、`mira daemon install|uninstall|status|logs`（LaunchAgent 闭环）、`mira diagnose --fix` 一键自愈、全局 `--json`/stdin 管道/语义退出码、SSE 实时进度流及 `mira completions`。

### Web Studio 2.0（Zero-Build ESM）与 Lumen Editorial 2.0 审美重铸
- **零构建原生 ESM 与旗舰级创作台**：将 3,542 行 `web/app.js` 零构建拆分为 13 个原生 ES Modules（`web/js/*.js`）；指纹级增量 DOM 彻底根除 3 秒 SSE 菜单打断；重铸 Chat & VLM（思考链独立折叠、rAF 节流安全 Markdown 与代码复制、停止生成、智能滚动锁、真并行 A/B 对比、多会话本地持久化、粘贴与拖拽识图）；新增 9 图参考上传器、全局 `⌘K` 指挥面板、Toast + 5 秒撤销软删（0 处阻塞弹窗）与 100% 双语（454 组键全量校验）。
- **Lumen Editorial 2.0 视觉工艺**：确立单源 [docs/brand/tokens.json](docs/brand/tokens.json) 贯通 Web 与 macOS，全量校准 WCAG AA 对比度；引入 `--font-display` 出版级衬线标题与 `tabular-nums`；升级 Monotone Cubic 平滑双轴 SVG 图表与交互十字准星 Tooltip；删除冗余 `.modality-strip` 与 32px 伪分割线、化解模型中心「药丸汤」并补齐 `960px` 64px 紧凑图标侧栏与微呼吸动效。

### macOS 原生客户端（`MiraAppKit`）、Sonoma 小组件与发版打磨
- **架构与原生交互闭环**：合并重复色板与折纸星标至单源 `MiraCore/MiraTheme.swift`，接入双语 `MiraStrings.swift`，抽取可测试 `MiraAppKit` 令 `swift test` 覆盖 **31 项测试（8 个 `@Suite`）**；新增休眠唤醒秒连 SSE、`⌘⇧M` 全局唤起、`UNUserNotificationCenter` 作业通知、文件拖拽投喂、30s WebView 热恢复宽限、优先同版本内置 `Contents/Helpers/mira`、`WidgetKit` Sonoma/Sequoia `.vibrant`/`.accented` 桌面材质适配，并清理无消费方的 `mira-update.json.cms` 死产物与递增 `CFBundleVersion`。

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
