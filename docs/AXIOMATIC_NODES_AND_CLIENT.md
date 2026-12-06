# Mira 架构评审与下一代客户端蓝图（MIT Axiomatic Review & Client Architecture）

> 本文档包含两部分：
> - **Part A**：针对「`comfy-colab-kit` 核心能力迁移 + 一等算力节点（Compute Nodes）」的正式 **MIT Axiomatic Design 评审**（依据 `mit-axiomatic-review` 规范与仓库 `AGENTS.md` 六条反过度防御红线）。
> - **Part B**：下一阶段 **Background Gateway + CLI + Agent SKILL + 原生 macOS 客户端（Lumen 风格）+ 菜单栏 + 桌面小组件** 的可落地架构蓝图与分阶段里程碑。

---

## Part A — MIT Axiomatic Design 正式评审：算力节点一等公民化与 `comfy-colab-kit` 迁移

### 1. Verdict（结论）

**Decoupled（条件解耦 / 可进入编码，须先落实 4 项最小修复约束）** —— 将节点注册表抽象为 `local_mac` / `remote_ssh` / `colab_gate` 三类一等算力节点、并通过配置/遥测驱动路由与按需 VLM 代理，符合 Mira「极薄控制面」定位；但现存代码在 `src/wsl.rs`、`src/colab.rs`、`src/config.rs` 与 `src/gateway.rs` 中存在 **启动快照分脑（Split-Brain）**、**节点 `kind` 命名漂移**、**热路径分支前置顺序风险** 及 **向导表单信息密度过高** 4 个耦合隐患，按下列最小修复落实后即可零债合入。

---

### 2. Passed / Good Convergence（已达成的良好收敛）

1. **红线 1 边界清晰（Control Plane vs. Inference Engine）**：Colab 运行时、Drive/tmpfs 权重准备、ComfyUI 图执行与 vLLM/FlashInfer 内核缓存仍完全保留在外部 `comfy-colab-kit` Gate（`127.0.0.1:18788`）内；Mira 仅通过 `GET /_gate/status`、`GET /_gate/profiles`、`POST /_gate/wake|stop`、`POST /_gate/vlm/*` 及 OpenAI `/v1/chat/completions` 进行薄代理与遥测汇总，未向 Rust 核心引入任何 Python/ML 依赖。
2. **异步非阻塞 SQLite 账本通道**：`src/ledger.rs` 中的 `Ledger` 已采用有界 `mpsc::channel(512)` + 独立 `mira-ledger-writer` 写线程，使 `InflightGuard::finish`（`src/gateway.rs`）与 Colab VLM 流式完成后的指标落库与请求热路径解耦。
3. **懒转码单目录复用**：音频格式导出（`?format=flac|mp3|m4a|wav`）在原输出目录 `~/.local/share/mira/outputs/<job_id>/` 内惰性生成旁路缓存，使既有 `DELETE /api/jobs/{id}` 自动完成全变体清理，无需额外索引表或后台 GC 守护进程。

---

### 3. FR ↔ DP 独立性矩阵（功能需求 vs. 设计参数边界）

| 能力域 | 功能需求 (FR) | 归属层级 | 设计参数 / 实现机制 (DP) | 禁止耦合 / 禁止迁移项 |
|---|---|---|---|---|
| **节点生命周期与配置** | 增删改查、持久化与连通性探测 `local_mac` / `remote_ssh` / `colab_gate` | **Mira 控制面** (`src/nodes.rs`, `src/config.rs`, `src/gateway.rs`) | `[nodes.<id>]` in `~/.config/mira/mira.toml` + `RwLock<MiraConfig>` 运行时共享视图 + `/api/nodes*` | 禁止把运行态状态（`state` / `cu_balance` / `vram_used`）回写 `mira.toml` |
| **Colab VM 与模型缓存** | 0-CU CPU Drive 准备、tmpfs 115 GB 权重调度、G4→H100→A100 抢卡与 ComfyUI 执行 | **外部 `comfy-colab-kit` Gate** (`127.0.0.1:18788`) | `minimax_colab.py prepare` + `/_gate/wake` + `/_gate/fetch` + `session.json` | **严禁**把 Colab CLI/Drive HTTP v3 Range 下载器或 ComfyUI 节点管理重写进 Rust |
| **Colab 工作流与 VLM 生命周期** | 在 Mira Studio 查看可用 Colab 工作流、按需 Load/Sleep/Wake/Unload 27B Heretic VLM | **Mira 薄代理** (`src/colab.rs`, `src/gateway.rs`) | `GET /api/colab/workflows` 透传 `/_gate/profiles` + `/_gate/status`；`POST /api/colab/vlm/{load\|unload\|sleep\|wake}` 透传 `/_gate/vlm/{action}`（`status` 从 `/_gate/status` 的 `vlm` 字段读取） | **严禁**在 Mira 内重建第二套 Colab 状态机或硬编码 workflow JSON 模板 |
| **Pi / Chat 透明 VLM 路由** | 以同一 `127.0.0.1:8003/v1` 入口访问本地 Splash 与远端 `colab/qwen3.8-27b-heretic` | **Mira 网关** (`src/gateway.rs`) | `GET /v1/models` 读 `TelemetryHub` 缓存拼接；`POST /v1/chat/completions` 按 `colab/` 前缀前置分流至 `{base_url}/v1/chat/completions` | **严禁**让 `/v1/models` 同步阻塞等待 `/_gate/status` 或把本地 Splash 逻辑污染到 VLM 分支 |
| **本地 LLM 热驻与显存仲裁** | Mac 端 Splash 35B+ 模型按需拉起、`max_hot` LRU、Pin 与秒级释放 | **Mira `Arbiter`** (`src/arbiter.rs`) | `ArbiterCore` 纯状态机 + `POST /v1/memory/release` | 禁止让 `colab_gate` 或 `remote_ssh` 任务参与本地 `ArbiterCore` 的 `max_hot` 计数 |
| **多节点算力账本** | 统一记录跨节点延迟、TTFT、tok/s、峰值显存、GPU-s 与估算 CU | **Mira `Ledger`** (`src/ledger.rs`) | `~/.local/share/mira/mira.db` 异步写入 `jobs` / `telemetry_samples` | 禁止修改外部 `vpipe-colab/cu_ledger.json`（只读外部参考，单向消费） |

---

### 4. Zero Hot-Path Tax 分析（95% 热路径 vs. 5% 低频路径）

Mira 的 **95% 热路径** 是本机 Apple Silicon 上的 `POST /v1/chat/completions` 流式代理（`proxy_to_splash` in `src/gateway.rs`）与 `GET /v1/models` 模型列举。

1. **前置分支零开销（`proxy_to_splash` 分流点）**：
   - 现有 `src/gateway.rs` 在解析 JSON 请求体后立即调用 `state.arbiter.resolve_spec(&resolved_model)`，若未命中则直接返回 `404`。
   - **架构要求**：必须在 `arbiter.resolve_spec()` **之前** 先检查请求 `model` 是否匹配 `colab/<id>`（或已启用 `colab_gate` 节点缓存公布的 VLM 模型名且非本地 Splash 模型）。命中后立刻转入独立函数 `proxy_to_colab_vlm(...)`，确保：
     - 本地 Splash 路径多出的开销仅为一次内存字符串前缀判断（`< 50 ns`），**不触碰** `ColabClient`、**不查询** `TelemetryHub` 写锁、**不访问**磁盘。
     - `proxy_to_colab_vlm` 不得复用 Splash 专属参数注入（如强行插入 `reasoning_effort: "none"`），应仅剥离 `colab/` 前缀后原样流式透传，由远端 `vLLM` 按客户端 `extra_body` / `chat_template_kwargs` 自行处理。
2. **`RwLock<MiraConfig>` 锁粒度纪律**：
   - 将 `AppState.cfg` 升级为 `Arc<RwLock<MiraConfig>>`（建议 `std::sync::RwLock` 而非长持 `tokio::sync::RwLock`）后，**严禁跨 `.await` 持有读锁或写锁**。
   - 每次请求仅在入口处同步读取并拷贝极小切片（如 `api_key` 字符串或目标 `NodeConfig`）后立即 drop guard；对 `proxy_to_splash` 而言，Splash 地址与端口已在 `Arbiter` 内部维护，热路径甚至无需读取 `[nodes]`。
3. **`GET /v1/models` 零网络阻塞**：
   - `/v1/models` 只能读取 `TelemetryHub::latest_snapshot()` 中由后台任务缓存的 `colab` 状态（仅当 `state == "ready"` 时追加 `colab/<vlm_id>`），**绝不允许**在 `/v1/models` 处理函数内对 `127.0.0.1:18788` 发起同步/超时 HTTP 探测（否则当 Gate 未启动时每次客户端拉取模型列表都会卡死 1.5s）。
4. **后台探针去抖与按需触发**：
   - `TelemetryHub::spawn_background`（`src/telemetry.rs`）每 3s 仅在存在 SSE 订阅者或尚无初始快照时采集；`ColabClient::query_cli_balance`（`src/colab.rs`）已对 `colab usage` 子进程做 120s 缓存，后台探测禁止每 3s `force_cu = true`（仅显式点击刷新或 `/api/colab/status` / `stop` 后强制刷新）。

---

### 5. Single Source of Truth & Minimum Information Content

#### 三源边界（杜绝 Split-Brain）

| 数据域 | 唯一权威源 (Single Source of Truth) | 存储位置 | 生命周期与同步策略 |
|---|---|---|---|
| **节点拓扑与用户偏好** | `mira.toml` + 内存 `RwLock<MiraConfig>` | `~/.config/mira/mira.toml` | `POST/PUT/DELETE /api/nodes` 原子写入（同目录临时文件 + `rename`）并同步更新内存与 `TelemetryHub` 启用标志 |
| **作业历史与算力账本** | SQLite `mira.db` | `~/.local/share/mira/mira.db` | 仅由 `Ledger` 单写线程写入；Colab VLM 完成后异步补记 `node="colab"`, `modality`, `ttft_ms`, `tok_per_sec` |
| **Colab 运行态与账户余额** | Colab Gate 实时响应 + `colab usage` + Gate 本地文件 | `http://127.0.0.1:18788/_gate/status`、`~/.local/share/vpipe-colab/{session.json,cu_ledger.json}` | **严格只读消费**：Mira 永不写入 `session.json` 或 `cu_ledger.json`，亦不将实时 `state`/`cu_balance` 写回 `mira.toml` |

#### 最小信息量原则（Minimum Information Content）

- **`+ 添加算力节点` 两步渐进披露**：向导 Step 2 不应平铺 9 个技术参数（`id`、`idle_ttl`、`model_cache_dir`、`model_cache_max_gb`、`hf_endpoint`、`default_image_model`、`default_video_model` 等）。默认仅展示 2–3 个必填核心字段（`label` + `ssh_host` 或 `base_url`，`id` 由 `label` 自动生成 slug），其余缓存上限、镜像源与默认模型折叠进 `<details>`「高级配置」并填充合理默认值。
- **内置节点不可破坏性**：`mac_local` 在 `GET /api/nodes` 返回 `builtin: true`，前后端均禁止删除或修改其 `kind`。

---

### 6. Must-Fix Violations（须优先落实的耦合/边界修复）

| # | Phase / Location | Axiom Violated | Concrete Issue (with evidence) | Minimal Fix |
|---|---|---|---|---|
| 1 | `src/wsl.rs:166`, `src/colab.rs:40`, `src/telemetry.rs:140-141` | **Independence (Split-Brain)** | `WslRunner::new` 与 `ColabClient::new` 在进程启动时一次性 clone `Option<NodeConfig>`（并硬编码键名 `"wsl_cuda"` / `"colab"`）；`TelemetryHub::new` 同样只在启动时固定 `wsl_enabled` / `colab_enabled` 布尔值。节点 CRUD 修改或新增第二个 `remote_ssh` 节点后运行时完全不会生效。 | 让 `WslRunner` / `ColabClient` 持有共享 `Arc<RwLock<MiraConfig>>`（按请求瞬时读取目标 `node_id` 配置并立即释放锁），并在节点 CRUD 成功后通知 `TelemetryHub` 刷新节点启用状态。 |
| 2 | `mira.example.toml:42,53` vs. `src/nodes.rs` 新 API 契约 | **Information & SSOT** | 现存 `mira.example.toml` 使用 `kind = "ssh-ephemeral-cuda"` 与 `"colab-gate"`，而新 `NodeView` 契约定义为 `"local_mac" \| "remote_ssh" \| "colab_gate"`。若未做规范化映射，既有用户的 `~/.config/mira/mira.toml` 将被拒绝或产生双枚举分支。 | 在 `src/nodes.rs`（及 `NodeConfig` 反序列化辅助）中统一将 `"ssh-ephemeral-cuda"` 规范化为 `"remote_ssh"`、`"colab-gate"` 规范化为 `"colab_gate"`，输出统一采用规范值。 |
| 3 | `src/config.rs` / `src/nodes.rs` 持久化写入 | **Real Boundaries & SSOT** | `Cargo.toml` 仅锁定 `toml = "0.8"`（无 `toml_edit`）。若用局部 struct 回写或只序列化 `[nodes]`，会覆盖用户现有 `[server]` / `[llm]` / `[voice]` / `[routing]` 配置。 | 读取现有 `mira.toml` 解析为完整 `toml::Table`（保留所有顶层 section 与未知扩展键），仅更新/删除 `table["nodes"]`，再经同目录临时文件 + `fs::rename` 原子替换。 |
| 4 | `src/gateway.rs` (`POST /api/nodes/probe`, `GET /api/artifacts`) | **Real Boundaries** | 交互式 `probe` 接收未保存的草稿 `ssh_host` / `base_url`：若未校验 `ssh_host`（如以 `-` 开头或含空白/shell 元字符），可能触发 SSH 参数注入；`base_url` 若不限制 scheme 则有非 HTTP SSRF 风险；音频 `?format=` 若不做白名单枚举则可能传给 `ffmpeg` 非法参数。 | 边界强校验：`ssh_host` 仅允许 `[A-Za-z0-9._:@-]` 且禁止以 `-` 开头；`base_url` 仅允许 `http://` / `https://`；`format` 严格匹配 `wav \| flac \| mp3 \| m4a` 枚举。 |

### 7. Deferred Tech Debt（非阻塞，后续跟踪）

- **多远程 SSH 节点并存调度**：当前 `WslRunner` 仅维护单个 `gpu_lock` 与单一 `wsl_cuda` 遥测槽位；当用户添加多台 `remote_ssh` 节点时，后续应将 `gpu_lock` 与 `TelemetryHub` 遥测改为按 `node_id` 索引的 `HashMap<String, ...>`。
- **提示词增强器 (`POST /api/prompts/enhance`) 模型并发保护**：当本机内存仅够 `max_hot = 1` 时，若先调用本地 Splash 优化提示词，随即将任务发往本地或远端生图，无须额外处理；但若未来在本机跑本地生图/TTS，需确保 Prompt Enhancer 在结束后正常释放 `InflightGuard`，以免阻断后续 `Arbiter` 淘汰。

---

## Part B — 下一阶段架构蓝图：Gateway + CLI + Agent SKILL + 原生 macOS 客户端与桌面组件

本蓝图对应 Roadmap Item 2：**将 Mira 演进为「后台常驻网关 + CLI + Agent SKILL + Lumen 风格原生 macOS 客户端 + 系统菜单栏 + 桌面小组件」的统一个人 AI 底座**，核心约束是在 Apple Silicon 跑 **35B+ 大模型（`Splash`）与语音栈** 时，客户端自身必须把常驻内存税压到最低。

### 1. 技术路线对比与选型结论

| 维度 | 方案 A：原生 SwiftUI (`MenuBarExtra` + 按需 `WKWebView`/原生混合) | 方案 B：Tauri v2 (`Rust + WKWebView + tray-icon`) | 方案 C：Electron |
|---|---|---|---|
| **后台驻留 RAM（仅菜单栏活跃）** | **~18–35 MB**（无任何 WebView 实例常驻） | ~90–160 MB（通常需维持隐藏 WebView 或 IPC 运行时） | ~300–500 MB+（独立 Chromium + Node 进程） |
| **macOS `WidgetKit` 支持** | **原生一等支持**（同一 Xcode 工程内建 Widget Extension + `AppIntents`） | 不原生支持，仍需维护独立 Swift/Xcode Widget Extension 并手写 App Group 桥接 | 不原生支持 |
| **Web Studio 资产复用** | **100% 零成本复用**（打开主窗口时按需挂载 `WKWebView` 指向 `127.0.0.1:8003`，关闭窗口即释放 WebContent 进程） | 可复用 `web/`，但多一层 Tauri IPC 桥与构建链 | 复用但内存税完全不可接受 |
| **Lumen 视觉与系统融合** | 原生毛玻璃（`.ultraThinMaterial`）、SF Symbols、系统主题自动联动、快捷键与深链极顺滑 | 需跨平台抽象层模拟 macOS 托盘与窗口行为 | 非原生观感，耗电高 |

> **选型结论**：**采用方案 A —— 原生 SwiftUI 薄壳（`Mira.app`）+ 现有 Rust 守护进程（`mira serve` LaunchAgent）**。
> - **核心优势**：日常仅挂在菜单栏时，macOS 客户端内存占用低于 35 MB，为 35B+ LLM / MLX-TTS / ASR 腾出最大统一内存余量；需要完整多模态工作台时一键拉起主窗口，关闭主窗口后自动销毁重型 `WKWebView` 进程而不断开后台网关。
> - **Zero Split-Brain 原则**：`Mira.app` **不内嵌 Rust 逻辑、不直接读写 `mira.db` 或 `mira.toml`**，而是作为 `127.0.0.1:8003` 的一等消费端，与 CLI、Web Studio、Agent SKILL 共享完全一致的 REST + SSE 契约。

---

### 2. 统一契约收敛：Gateway + CLI + SKILL + Client 四端同源

```mermaid
flowchart TB
    subgraph Surfaces["四端消费界面（无重复业务逻辑）"]
        CLI["mira CLI\n(status / nodes / enhance / run)"]
        SKILL["Agent SKILL & MCP\n(skills/mira/SKILL.md)"]
        WEB["Web Studio\n(rust-embed web/)"]
        MAC["Mira.app 原生壳\n(MenuBarExtra + Shell + WidgetKit)"]
    end

    subgraph Core["单一后台网关（LaunchAgent: 127.0.0.1:8003）"]
        V1["/v1/* OpenAI 兼容端点\n(Bearer Auth / 零税热路径)"]
        API["/api/* 控制面 + SSE 端点\n(/overview, /nodes, /jobs, /telemetry/stream)"]
        ARB["Arbiter + Node Runners + Ledger\n(Splash / MLX / SSH-uv / Colab Gate)"]
    end

    CLI --> V1
    CLI --> API
    SKILL --> V1
    SKILL --> API
    WEB --> API
    MAC --> API
    V1 --> ARB
    API --> ARB
```

#### CLI 收敛补齐清单（复用 `/api/*` 与 `/v1/*`，不在客户端复制逻辑）

| 新增/扩展命令 | 对应后端契约 | 说明 |
|---|---|---|
| `mira daemon install \| uninstall \| status \| logs` | `~/Library/LaunchAgents/local.mira.gateway.plist` | 一键安装/启停后台 `mira serve` 守护进程（开机自启、崩溃自动拉起、日志落 `~/.local/share/mira/mira.log`），不再依赖手动终端前台运行。 |
| `mira nodes list \| probe <id> \| rm <id>` | `GET /api/nodes`, `POST /api/nodes/{id}/probe`, `DELETE /api/nodes/{id}` | CLI 与 Web Studio 使用同一节点管理 API。 |
| `mira enhance --modality image\|video [--model ...] "<prompt>"` | `POST /api/prompts/enhance` | 让脚本与 Agent 可直接复用同一套本地 Splash 提示词优化器。 |
| `mira colab status \| wake \| stop \| vlm <load\|sleep\|wake\|unload>` | `/api/colab/*` | 从终端与 Agent 一键控制 Colab 与 27B Heretic VLM。 |
| `mira run --node <node_id> script.py` | `POST /v1/workflows/run` | 将原本仅限 `"wsl"` 的参数泛化为任意已配置 `remote_ssh` 节点 ID。 |

#### Agent `SKILL.md` 收敛定位

- `skills/mira/SKILL.md` 继续作为外部 Agent（Pi / Claude / Codex / Antigravity）的唯一能力清单，直接指向 `http://127.0.0.1:8003` 的 `/v1/*` 与 `/api/*`（节点探测、`prompts/enhance`、Colab VLM `colab/qwen3.8-27b-heretic`、`?format=flac` 音频导出），不单独引入另一套私有协议。

---

### 3. 系统菜单栏（`MenuBarExtra` / `NSStatusItem`）UX 规格

定位：**1 秒扫视全局算力 + 3 步内完成高频显存/节点操作**，遵循 Lumen Editorial 色板（Light `#F5F2ED / #FFFFFF / #C47B29`，Dark `#161618 / #232327 / #E09843`）与 `4/8/12/16/24px` 间距。

1. **顶部状态栏图标（Menu Bar Item）**：
   - 默认：`Mira` 单色 SF Symbol + 极简状态点（空闲绿/灰、有运行中作业显示微动进度环或 `Mem XX%` 紧缩文本，可在偏好中开关数字显示以防刘海屏拥挤）。
2. **弹出面板（Popover，建议宽 `360px`）自上而下四个紧凑分区**：
   - **① 三节点健康胶囊（Node Health Pills）**：
     - **Mac 本机 (`local_mac`)**：统一内存进度条（`used / total GB`）、热状态与内存压力标签（`nominal / warning`）。
     - **远端 GPU (`remote_ssh`)**：节点名称、可达状态灯、实时 `VRAM used/total`、温度/功耗（无任务时显示 `待机 · 按需`）。
     - **Colab 弹性节点 (`colab_gate`)**：状态胶囊（`sleeping` / `waking` / `ready`）、GPU 型号或回退链（`G4 → H100 → A100`）、剩余 `CU` 余额与今日消耗 `cu_today`。
   - **② 热驻 Splash 模型区（Hot Models）**：
     - 展示当前 `max_hot` 槽位（例如 `2/2`）与已加载/已固定（`pinned`）的本地模型徽章。
     - 每个热驻模型提供一键 **`释放`（Release -> `POST /api/models/{id}/release`）** 与 **`固定/取消固定`（Pin -> `POST /api/models/{id}/pin`）**，立即回收数十 GB 统一内存。
   - **③ 活跃作业进度条（Active Jobs）**：
     - 订阅 `/api/telemetry/stream` 与 `/api/jobs/{id}/events` SSE：仅在有队列/运行中作业时展开（**无作业时零占位折叠**），展示模态图标、模型名、进度百分比、当前阶段文字与一键 **`取消`（`POST /api/jobs/{id}/cancel`）**。
   - **④ 快捷操作底栏（Quick Actions）**：
     - 一键 **`唤醒 / 休眠 Colab`**（按当前 `state` 动态切换 `POST /api/colab/wake` 或 `/api/colab/stop`）+ VLM 快捷开关（当 Colab `ready` 时显示）。
     - **`打开 Mira 客户端`**（拉起完整原生壳窗口） / **`在浏览器中打开 Web Studio`**（打开 `http://127.0.0.1:8003/`）。
     - 底部细条显示网关连接状态（`127.0.0.1:8003 · 在线` 或 `守护进程未运行 -> 一键启动`）。

---

### 4. macOS 桌面小组件（`WidgetKit`）规格

**数据管道与零税设计**：
- `WidgetKit` 扩展运行在沙盒独立进程中，**不保持长连接 SSE**。
- 由常驻 `Mira.app` 菜单栏宿主在以下时机将紧凑 JSON 快照（`< 4 KB`）写入共享 **App Group 容器**（`group.dev.mira.shared/widget_snapshot.json`），并调用 `WidgetCenter.shared.reloadAllTimelines()`：
  1. 作业完成或状态变更时（如从 `running` -> `succeeded`、Colab `sleeping` <-> `ready`、模型加载/释放）；
  2. 用户通过小组件 `AppIntent` 触发操作后；
  3. 兜底 `TimelineProvider` 每 15 分钟刷新一次（若宿主关闭且沙盒开启 `network.client`，可直接请求一次 `GET http://127.0.0.1:8003/api/overview`）。

| 尺寸 | 组件名称 | 视觉布局与字段 | 交互能力（macOS 14+ `AppIntents`） |
|---|---|---|---|
| **Small** (`systemSmall`) | **Live Compute Pulse** | 顶部 `Mira` 状态圆点 + 节点缩写；中部 **Mac 统一内存环形/条形仪表**（`used / total GB`）与当前热驻模型数（如 `1/2 Hot`）；底部两枚极简指示点显示 `WSL` 与 `Colab` 在线/就绪状态。 | 点击整体通过深链 `mira://overview` 唤起客户端或展开菜单栏。 |
| **Medium** (`systemMedium`) | **Multi-Node & Daily Output** | 左侧三列横向微仪表（Mac Mem %、WSL VRAM / 待机、Colab 状态与 CU 余额）；右侧展示 **今日产出统计**（来自 `GET /api/ledger/summary`：生成 Token 总量、平均 `tok/s`、今日生图/生视频/配音数）。 | 左侧点击跳 `mira://nodes`，右侧点击跳 `mira://studio`。 |
| **Large** (`systemLarge`) | **Recent Jobs & Quick Actions** | 上半部延续三节点紧凑状态条；中部列出 **最近 4–5 条作业**（来自 `GET /api/jobs?limit=5`：模态徽章、模型名、耗时/状态）；底部固定 **3 枚 `AppIntent` 快捷按钮**：`释放 Mac 模型`、`唤醒/休眠 Colab`、`打开工作台`。 | 3 枚按钮在桌面原地执行 `POST /api/models/{id}/release` 或 `POST /api/colab/wake\|stop`，执行后秒级回写快照刷新组件，无需切出当前工作窗口。 |

---

### 5. 原生客户端壳（Lumen-style Desktop Shell）核心设计

1. **混合架构（Native Chrome + On-Demand Web Studio）**：
   - **原生外壳**：SwiftUI `NavigationSplitView` + 原生窗口标题栏/毛玻璃侧边栏 + 全局快捷键（如 `⌘⇧M` 唤起/隐藏窗口、`⌘K` 快速切换视图与模型）+ 系统通知（长耗时 Video/Workflow 完成时推送 macOS `UNUserNotificationCenter` 通知）。
   - **内容画布**：首阶段直接内嵌轻量按需 `WKWebView` 挂载 `http://127.0.0.1:8003/`（自动注入配置中的 Bearer Token 或同源 loopback 凭证），并支持 URL Scheme 深链（`mira://chat`、`mira://image`、`mira://video`、`mira://nodes`）直达对应 Tab。
   - **零残余内存回收**：用户点击关闭主窗口 `⌘W` 时，仅隐藏应用并**在 30 秒宽限期后销毁 `WKWebView` 实例**，确保后台常驻内存回落至纯 `MenuBarExtra` 水平（`< 35 MB`）。
   - **未来渐进原生化**：对话视图（Chat）与总览视图（Overview）可在后续按需替换为原生 SwiftUI（共享同一 `/api/*` 与 `/v1/*` 契约），而重交互的图像/视频/语音画廊继续留在嵌入 Web Studio 中，避免双端 UI 维护爆炸。

---

### 6. 分阶段实施里程碑（Phased Milestones）

| 阶段 | 核心交付物 | 验收标准（Real Verification） |
|---|---|---|
| **Phase 3A：后台守护与菜单栏托盘** (`Daemon + MenuBarExtra + CLI`) | 1. `mira daemon install\|status\|logs`（macOS LaunchAgent 模板）。<br>2. CLI 补齐 `mira nodes` / `mira enhance` / `mira colab` / `mira run --node <id>`。<br>3. SwiftUI `Mira.app` 纯菜单栏形态（三节点状态、热驻模型 Release/Pin、活跃作业 SSE 进度、Colab 一键 Wake/Stop）。 | 1. 终端退出或注销重登后 `127.0.0.1:8003/health` 自动可用。<br>2. `Mira.app` 仅菜单栏驻留时活动监视器 RSS `< 40 MB`。<br>3. 点击菜单栏 Release 后 `GET /api/models` 显示模型状态变为 `released`、Mac 统一内存即时下降。 |
| **Phase 3B：Lumen 风格桌面客户端壳** (`Desktop Shell`) | 1. `Mira.app` 主窗口（Lumen 暖纸浅/暖暗双主题联动 + 原生快捷键 + `mira://` 深链）。<br>2. 按需 `WKWebView` 容器（窗口关闭后释放 WebContent 进程）+ 作业完成系统通知。 | 1. 打开主窗口完整渲染 6 大工作台、SSE 实时刷新、视频灯箱与文件下载正常。<br>2. 关闭主窗口 30s 后 WebContent 进程退出，后台网关与菜单栏 SSE 保持不断线。 |
| **Phase 3C：macOS 桌面小组件** (`WidgetKit + AppIntents`) | 1. `MiraWidgetExtension`（Small / Medium / Large 三尺寸）。<br>2. App Group 快照桥接与 SSE 触发刷新。<br>3. Large 尺寸 `AppIntents`（Release / Wake-Stop Colab / Open Studio）。 | 1. 在 macOS 桌面添加 Small/Medium/Large 小组件均正确显示实时节点数据。<br>2. 点击 Large 小组件「释放模型」或「休眠 Colab」按钮，无需打开主窗口即可完成真实 API 调用并刷新桌面卡片状态。 |
