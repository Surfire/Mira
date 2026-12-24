# 更新日志 / Changelog

本文档记录 **Mira** 的重要版本里程碑与工程变更。

---

## Unreleased / 未发布

### 模型管理、评测与工作台可靠性
- Web、CLI、MCP 共用评测场景约定，兼容旧请求。新版套件不在宿主机执行生成代码，历史报告仍可读取。节点与模型共同标识评测对象，ASR 结果仅表示连通性。
- 添加模型区分仅登记与预览下载。确认时核对文件清单，暂停与恢复以传输端应答为准。旧删除接口仅移除登记，删除文件需预览计划并确认。
- GGUF 扫描复用文件头，展示请求可先使用最近快照，手动刷新仍重新扫描。账本等读取失败时保留已有内容并可重试，空库支持保留对话草稿。
- macOS 设置窗口按内容调整尺寸。关于页区分本地修改构建，持续集成与发布前检查加入 ASR Worker 用例。

### 统一模型中心：预览式下载控制、模型测试与多模型对比中心
- **两阶段下载预览与实时传输控制（`web/`, `src/cli/nodes.rs`, `src/cli/mcp.rs`）**：添加模型弹窗升级为两阶段预览流程（`POST /api/catalog/download-preview` → 展示目标目录、磁盘剩余与预计大小、协议/Gated 标识、自定义代码告警及默认推荐量化勾选 → `POST /api/catalog/download` 显式确认启动）；实时下载进度条接入 SSE 字节、速率（`MB/s`）、ETA、阶段标识及暂停/继续/重试/取消控制。
- **模型测试与同节点多模型对比中心（`web/`, `src/cli/nodes.rs`, `src/cli/mcp.rs`）**：模型中心每行展示「最后实测」紧凑通过率/速率徽标、一键「测试」入口与多选「对比已选模型」；测试中心弹窗支持快速验证/指定场景/标准基准与思考档位选择，展示逐用例 TTFT、解码 tok/s、推理/正文 Token、峰值内存、并发争用告警（`contended`）与同节点横向对比表；模型详情抽屉同步展示近期历史实测记录；新增 CLI `mira models download-preview|download|test|compare` 与 3 项 MCP 工具（`mira_model_download_preview`、`mira_model_test`、`mira_eval_results`，总计 20 项）。

### Muse Glimmer 1.5 30B 原生支持与 Splash 1.9.1 深度适配
- **纯 Rust 有界 GGUF v3 元数据发现与完整性门禁（`src/gguf.rs`, `src/discovery.rs`）**：基于真实架构元数据（`muse-glimmer` 6656/52 及 MLX `muse_glimmer_text`）自动识别官方 QAT `INT4-Q4_K`、社区去审查/量化 GGUF 与兼容 MLX 权重，生成独立稳定的 `OWNER/REPO:VARIANT` ID；原生透传 `--model-dir <gguf>`、`--mmproj` 与本机/缓存 BF16 `DFlash2DraftModel` 目录，零伪造配置与零权重复制；自动识别分片并屏蔽 `mmproj`/`dflash`/`mtp`/`imatrix` 辅助文件，结合 OS 级稀疏洞检查（`SEEK_HOLE`）与临时标记拦截未完成下载，全部既有 Qwen/ASR/TTS 路径与 ID 100% 向后兼容。
- **Splash 1.9.0 / 1.9.1 能力探测与自适应内存/上下文（`src/arbiter.rs`, `src/config.rs`）**：新增 `splash --version`、`--mmproj`、`--kv-format q4_gs32_zpf16` 能力探测（缓存复用、零热路径税）；Glimmer 严禁套用 Qwen4 专用 PLE/NVFP4 参数，默认保持 INT8 KV，支持 Splash 1.9.1+ 显式选配 `kv_format = "q4_gs32_zpf16"` 以及 `[llm].max_memory` / `max_context` 设备自适应与覆盖。
- **按家族对齐 `reasoning_effort` 与模型中心如实展示（`src/gateway/proxy_llm.rs`, `src/catalog.rs`, `web/js/`, CLI/MCP）**：`Muse-Glimmer-1.5-30B` 缺省请求与预填充改用真实支持的 `"low"` 档位（保留显式 `low`/`medium`/`high`/`xhigh` 与 Qwen `"none"` 向后兼容），Web Studio 思考深度下拉随所选模型动态切换且不将 `low` 误标为关闭思考；模型中心展示量化、准确文件大小、实际 Splash 后端版本、视觉/视频与缺 `mmproj` 文本降级状态及 Draft 状态；CLI `mira chat` 与 MCP `mira_chat` 新增 `--reasoning-effort` / `reasoning_effort`。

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
