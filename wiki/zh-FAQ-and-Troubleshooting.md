> [← 返回首页](Home) · [English Version](en-FAQ-and-Troubleshooting)

# 常见问题排查与安全隐私边界

本页整理了安装、模型发现、WSL 显存回收、语音核字与隐私边界相关的高频排查步骤。

---

## 一、首次启动与桌面端问题

### Q1：打开 `Mira.app` 时 macOS 提示“无法验证开发者”或“已损坏”
开源社区构建未使用付费 Apple Developer ID 公证，在终端执行一次解除隔离标记即可：
```sh
xattr -dr com.apple.quarantine /Applications/Mira.app
```

### Q2：访问 `http://127.0.0.1:8003/` 或调用 `/v1/*` 提示 `401 Unauthorized`
- 检查 `~/.config/mira/mira.toml` 中的 `[server].api_key`。
- 第三方 OpenAI 客户端访问 `/v1/*` 时必须在请求头携带 `Authorization: Bearer <api_key>`。
- 在 Web Studio 左下角齿轮图标（设置）中也可随时更新浏览器端缓存的 Bearer Token。

### Q3：端口 `8003` 被占用怎么办？
先确认监听进程。若已有 Mira 网关，使用该服务或先停止原服务。同一配置即使换端口仍会使用同一份任务账本。需要并行运行时，使用不同的配置文件和端口，并在第二份配置的 `[storage].ledger_db` 指定独立账本。若端口被其他应用占用，修改 `[server].port` 后启动 Mira。


---

## 二、Mac 本地模型与 Splash 排查

### Q4：下载了模型，但 `mira models list` 或 `mira diagnose` 里没发现？
Mira 的自动模型发现（`src/discovery.rs`）要求模型目录具备完整的 Splash 可运行结构：
1. 目录位于 `[llm].models_root`（默认 `~/models`）、`~/.cache/huggingface/hub` 或 Splash 原生目录 `~/Library/Application Support/Splash/models` 下。
2. 目录内包含 `config.json`、`tokenizer.json`、`tokenizer_config.json` 与非空 `.safetensors` / `.gguf` 权重文件。
3. 若需启用 DFlash2 投机解码加速，对应的草稿模型快照位于 `[llm].hf_cache`（默认 `~/.cache/huggingface/hub`）；无草稿权重也能正常发现与运行。
4. 运行 `mira diagnose --json` 可直接查看被跳过目录的具体原因（`skipped` 字段）。

### Q5：本机内存占用偏高或风扇声较大，如何调整？
- **即时降噪/省电（Splash 1.8+）**：执行 `mira gpu-share 75`（均衡）或 `mira gpu-share 50`（静音），或在 `Mira.app` 设置页 / Web Studio 模型中心一键切换，无需重启模型。
- **秒级释放显存**：在 Web Studio「算力与工作流 → 模型中心」点击对应模型的 **释放** 按钮（底层调用 `POST /v1/memory/release` 秒级释放权重）。
- 调小 `mira.toml` 中的 `max_hot = 1` 或缩短 `idle_release = "5m"`，仅对每日必用主力模型保留 `pinned_models`；Qwen4 模型可开启 `kv_format = "nvfp4"` 扩大 1.71× KV 容量。
- 语音引擎可在「语音」页点击 **释放语音内存** 立即卸载 TTS/ASR 权重；若需排查语音 Worker 异常，直接查看 `~/.local/share/mira/logs/voice-tts.log` 与 `voice-asr.log`。

---

## 三、WSL CUDA 与显存回收排查

### Q6：`mira nodes probe wsl_cuda` 失败
1. 在 Mac 终端直接测试：`ssh -o BatchMode=yes <ssh_host> "nvidia-smi --query-gpu=name --format=csv,noheader && uv --version"`。
2. 若提示需要密码，请重新配置 SSH 公钥免密登录（`ssh-copy-id`）。
3. 若提示 `uv: command not found`，确认远端非交互式 Shell 的 `PATH` 包含 `~/.local/bin`，或在 `[nodes.wsl_cuda]` 中显式填写 `uv_bin`。

### Q7：任务完成后 WSL 显存为什么还在使用？
- 临时 ComfyUI-GGUF 运行时会保温至 `idle_ttl`（默认 `3m`）。到期后释放该运行时占用的显存，其他进程的占用由节点自身管理。
- 如果你想立刻释放去打游戏或跑其他程序，直接点击总览页 WSL 卡片上的 **释放** 按钮即可立即终止进程组并刷新显存读数。

---

## 四、语音、音乐与账本维护

### Q8：音乐导出 FLAC 或视频 `--from-last-frame` 报错找不到 `ffmpeg`
安装 `ffmpeg` 并确保其在 `PATH` 中：
```sh
brew install ffmpeg
```

### Q9：长期运行后 `mira.db` 会无限变大吗？
不会。Mira 后台写入线程内置 72 小时高频遥测自动裁剪与每 200 次采样的 `PRAGMA wal_checkpoint(PASSIVE)`，任务历史元数据体积极小，可安心长期常驻。

---

## 五、安全与隐私自查

Studio 对话历史存放在网关的 SQLite 账本中。有权限访问该网关的用户可以读取历史，请谨慎分享 API 密钥，并将账本备份视为私有数据。

1. **绝不提交个人文件**：`~/.config/mira/mira.toml`、`~/.local/share/mira/mira.db` 与 `~/.local/share/mira/voices/` 永远位于用户主目录而非 Git 仓库。
2. **贡献代码前必跑脱敏门禁**：
   ```sh
   python3 -B scripts/check-sanitized.py
   ```
3. **发现安全或隐私边界问题**：请通过 [GitHub Security Advisories](https://github.com/Surfire/Mira/security/advisories/new) 私密报告，切勿在公开 Issue 中披露利用细节。

---

**返回**：[← Wiki 首页](Home)
