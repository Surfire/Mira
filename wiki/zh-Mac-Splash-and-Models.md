> [← 返回首页](Home) · [English Version](en-Mac-Splash-and-Models)

# Mac Splash 引擎、显存仲裁与本地音视频

Mira 在本机 Apple Silicon 上采用「零热路径税的控制面 + 隔离推理引擎」设计，统一编排本地 LLM/VLM（`Splash`）、声音克隆与转写（`Qwen3-TTS` / `Qwen3-ASR`）以及本地 MLX 音乐创作（`MiniMax-Music3`）。

---

## 一、自适应模型发现与 Splash 1.9.0–1.9.2

Mira 不会要求你手工维护一份容易过时的模型清单，而是以磁盘目录与实时 `/status` 为单一真相源：

```toml
[llm]
engine = "splash"
splash_bin = "splash"
models_root = "~/models"
hf_cache = "~/.cache/huggingface/hub"
default_model = "incoai/Qwen4-35B-A3B-Splash"
max_hot = 2
idle_release = "10m"
pinned_models = ["incoai/Qwen4-35B-A3B-Splash"]
# Splash 1.8+ / 1.9.2 可选显式覆盖（留空即启用硬件与 Splash 能力自适应，向下兼容 M1–M4、小内存与 Splash 1.7.x–1.9.2）：
# kv_format = "auto"             # 默认自适应：Qwen4 用 nvfp4，Muse Glimmer 用 q4_gs32_zpf16（1.9.1+）；可显式指定 "int8"|"bf16"|"nvfp4"|"q4_gs32_zpf16"
# activations = "adaptive"       # 默认自适应：Apple M5+ 自动启用 auto（Inkling-2 自动保持 bf16 默认）；M1–M4 保持 Splash 默认；可显式指定 "auto"|"bf16"
# gpu_share = 100                # 节能降噪档位（50..=100），支持运行时实时切换
# max_concurrent_requests = 4    # 默认自适应：>=96 GB 内存默认 4 槽；Splash 1.9+ 可显式指定 1..=64
# max_memory = "44G"             # 可选内存上限覆盖；留空时按本机统一内存自适应
# max_context = "auto"           # 可选上下文上限覆盖；默认使用模型原生窗口
# persistent_cache = true        # 默认开启 --persistent-cache；设为 false 可避免在 SSD 落盘未加密 splash-replies / 前缀 token 缓存
```

### 自动探测、原生 GGUF 与 Splash 1.9.2 加速机制
- Mira 自动扫描 `models_root`、`~/.cache/huggingface/hub` 以及 Splash 原生目录 `~/Library/Application Support/Splash/models`，基于真实架构元数据（而非仅文件名）同时发现 **MLX 检查点**与**原生 GGUF v3 权重**，覆盖 **`Qwen4-35B-A3B`**、**`Muse-Glimmer-1.5-30B`**（官方 QAT `INT4-Q4_K`、社区去审查/量化 GGUF 及兼容 MLX）、**`Qwen3.8-Flash-Next`**、**`Qwen3.8-27B`**、**`Qwen3.6-35B-A3B`**、**`Qwen3.5-122B-A10B`**、**`Flint`** 与 **`Inkling-2-Mini`**。
- **原生 GGUF 零拷贝装配与完整性门禁**：GGUF 模型直接透传 `--model-dir <target.gguf>`、`--mmproj <projector.gguf>` 与 `--draft-model <assistant目录>`，无需伪造 `config.json`/`tokenizer.json` 或复制权重。`mmproj-*`、`dflash-*`、`mtp-*`、`imatrix*` 与 `DFlash2DraftModel` 目录绝不误列为独立聊天模型；残缺分片、临时下载标记（`.aria2`/`.part`）以及预分配稀疏文件（`SEEK_HOLE`）在下载完成前自动跳过。若视觉家族 GGUF 缺少兼容 `mmproj`（如纯文本社区权重），仍保留文本可用并在模型中心如实标注「仅文本 · 缺 mmproj」。
- **按家族区分 `reasoning_effort` 与官方 DFlash2 草稿**：`Qwen4-35B-A3B` 优先匹配 `incoai/Qwen4-35B-A3B-DFlash2`（回退 `RadixArk`），省略 `reasoning_effort` 时默认 `"none"`；**`Muse-Glimmer-1.5-30B`** 自动关联本机或缓存中的 BF16 `meta-models/Muse-Glimmer-1.5-30B-assistant` 草稿，提供官方 `low`/`medium`/`high`/`xhigh` 四档（缺省默认 `"low"`，界面标为「快速 · 低思考」而非关闭思考），并复用 Splash 原生 `image_url`、`video_url`、`tool_calls` 与 `json_schema` 结构化输出。
- **Energy Mode 实时节能降噪**：通过 `mira gpu-share 100|75|50`、macOS `Mira.app` 设置页或 Web Studio 模型中心一键调节 GPU 占比，实时透传至运行中的 Splash 1.8+ 实例（`POST /v1/gpu-share`）并原子写回 `mira.toml`。
- 模型中心区分登记、原位导入与确认下载。确认前查看来源、版本和所选文件，传输支持时可暂停或恢复。删除权重需先核对删除计划。用 `mira models test` 运行快速、指定场景或标准评测，或用 `mira models compare` 比较同节点模型。
- `mira gpu-share` 优先显示可观测的 Splash 运行占比。引擎运行值不一致时会显示混合状态和目标。`mira gpu-share 75` 应用并保存 75% 的目标，请通过返回结果确认实际应用情况。
- 候选包在预热 Splash 1.9.1 和 Qwen4-35B-A3B-Splash 上的 8 路并发结果见[项目首页的实测范围](https://github.com/Surfire/Mira#实测性能表现)。

### 如何比较重启前后的吞吐

先通过 `mira gpu-share` 确认实际占比。单独记录加载模型到首次响应的时间。用同一模型和固定请求集预热，保持提示词、输出长度、并发数和缓存命中量一致，再交错测量。每轮分别报告首段非空文本的 p95 和总输出 token 数除以实际耗时。

若数值波动，比较 Splash 本地 `/status` 在同一进程内的计数增量。重点查看 `gpu_share.paused_ms`、`model_timing.decode.total_gpu_ms`、`scheduler.decode_batches`、`metrics.accepted_draft_tokens`、`metrics.drafted_tokens` 和 `cache.reused_tokens`。重启后计数会重置。标记测试期间的其他请求、内存压力和温度状态，避免把共享负载或不同的推测解码接受率算成版本差异。

---

## 二、`Arbiter` 显存仲裁状态机

为了防止多个大权重同时常驻拖垮统一内存，所有本机 Splash 实例均受 `Arbiter` 确定性状态机管理：

1. **`max_hot` LRU 驱逐**：同时处于 `Loaded` 状态的非锁定模型不超过 `max_hot`（默认 `2`）。加载新模型超出上限时，自动按最近最少使用顺序对最旧空闲模型调用 `POST /v1/memory/release` 秒级释放权重。
2. **`pinned_models` 常驻锁**：在 Web Studio 模型中心点击「常驻（Pin）」即可将核心主力模型锁定，并原子写回 `mira.toml`；被锁定的模型不受 LRU 与空闲回收影响。
3. **在途请求保护（In-Flight Safety）**：正在输出流式响应的模型绝不会被驱逐或释放，直到当前所有请求完成。
4. **空闲自动回收（`idle_release`）**：支持 `30s` / `5m` / `10m` / `1h` 等可读格式（`0` 表示禁用）。未锁定的热驻模型闲置超时后自动卸载权重，保持 Mac 长时间冷静省电。

---

## 三、本地语音克隆（Qwen3-TTS）与自动复听（Qwen3-ASR）

语音引擎通过独立的 Python 虚拟环境隔离运行，避免与系统或 MLX 依赖互相污染：

```toml
[voice.tts]
enabled = false                         # 按需配置本地 Python 虚拟环境后开启
python_bin = "~/.local/share/mira/venvs/tts/bin/python"
clone_model_dir = "~/models/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
custom_voice_model_dir = "~/models/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
idle_unload = "10m"
default_temperature = 0.78

[voice.asr]
enabled = false                         # 按需配置本地 Python 虚拟环境后开启
python_bin = "~/.local/share/mira/venvs/asr/bin/python"
model_id = "~/models/mlx-community/Qwen3-ASR-1.7B-4bit"
idle_unload = "10m"
```

### 多风格声音克隆与自动核字
- 可在 Web Studio「语音 → 声音档案」通过本机麦克风录音或上传 5–15 秒干净参考音频创建多风格音色（`natural` / `warm` / `enthusiastic` 等），所有样本留在本机 `~/.local/share/mira/voices/` 永不上传。
- TTS 与 ASR Worker 均采用单一常驻 MLX 推理线程并输出滚动日志至 `~/.local/share/mira/logs/voice-{tts,asr}.log`；通过 CLI 选择音色、风格并开启 **ASR 复听核字**（`--verify-asr`）：
  ```sh
  mira tts "欢迎使用 Mira 本地多模态算力中枢" --voice narrator --style natural --verify-asr -o ./hello.wav
  ```
- 开启 `--verify-asr` 后自动复听并输出字符级 Diff 差异，支持自动重试选优与 EBU R128 响度归一化。

### 批量与实时转写

`mira asr <FILE> --language English --srt -o ./transcript.srt` 使用本机 Qwen3-ASR 批量转写。CLI 的语言提示默认是 `Chinese`。实时转写从工作台语音页使用，或以 Bearer 鉴权连接 `/v1/audio/transcriptions/stream`。流式后端在 `[voice.asr].streaming_backend` 中设置，默认 `auto`。配置了可用的 SenseVoice 模型时可走 Sherpa-ONNX CPU 推理，批量请求仍使用 Qwen3-ASR。

自动断句模式下，连续语音接近 60 秒时会切段并返回该段的 `final`。手动模式下，请在每段满 60 秒前发送 `eos`。超出单段上限时返回 `utterance_too_long`。长录音建议使用批量转写。


---

## 四、本地 Apple Silicon 音乐工坊（MiniMax-Music3 MLX）

- 在 Web Studio「音乐」页或执行 `mira music` 即可在 Apple Silicon 本机原生运行 `MiniMax-Music3`（支持 `8-bit`、`MXFP8`、`4-bit` 量化）。
- 首次运行时自动优先从国内 ModelScope 镜像缓存权重至 `~/.cache/mira/mac-mlx`，无需手动配置代理。
- 内置「✨ AI 作曲写词」按钮：调用本机热驻 Splash LLM 根据一句话灵感生成风格标签与 `[Intro]/[Verse]/[Chorus]/[Bridge]/[Outro]` 结构化歌词。
- 支持通过 `ffmpeg` 按需懒缓存导出 **无损 FLAC（默认）**、`MP3 320k`、`M4A 256k` 或原始 `WAV`：
  ```sh
  mira music "warm acoustic indie folk, 94 BPM" --instrumental --duration 30 -o ./folk.flac
  ```

---

**下一步推荐阅读**：[3. WSL CUDA 零常驻节点与弹性云端网关 →](zh-WSL-and-Cloud-Nodes)
