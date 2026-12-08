> [← 返回首页](Home) · [English Version](en-Mac-Splash-and-Models)

# Mac Splash 引擎、显存仲裁与本地音视频

Mira 在本机 Apple Silicon 上采用「零热路径税的控制面 + 隔离推理引擎」设计，统一编排本地 LLM/VLM（`Splash`）、声音克隆与转写（`Qwen3-TTS` / `Qwen3-ASR`）以及本地 MLX 音乐创作（`MiniMax-Music3`）。

---

## 一、自适应模型发现与 Splash 1.7.8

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
```

### 自动探测机制
- Mira 自动扫描 `models_root`、`~/.cache/huggingface/hub` 以及 Splash 1.7.8 原生目录 `~/Library/Application Support/Splash/models` 中包含有效 `config.json`、`tokenizer.json`、`tokenizer_config.json` 与 `.safetensors` / `.gguf` 权重的模型目录。
- 若 `hf_cache` 中存在对应的 **DFlash2 投机解码草稿模型**（例如 `Qwen4-35B-A3B`、`Qwen3.8-27B`、`Qwen3.6-35B-A3B` 等家族），Mira 会自动挂载并注入 `--activations auto --weights auto` 与持久化 SSD KV 缓存；若无草稿权重也能正常直接启动，不再跳过模型。
- 在 Apple M5 Max（128 GB 统一内存）上，实测 `Qwen4-35B-A3B-4bit` + `DFlash2` 解码均速 **~234–285 tok/s**、预填充 **~2,238–3,264 tok/s**、p50 TTFT **31–72 ms**，原生支持 **1M 上下文**且多轮对话缓存复用率达 **96.7%**。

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
default_temperature = 0.55

[voice.asr]
enabled = false                         # 按需配置本地 Python 虚拟环境后开启
python_bin = "~/.local/share/mira/venvs/asr/bin/python"
model_id = "~/models/mlx-community/Qwen3-ASR-1.7B-4bit"
idle_unload = "10m"
```

### 使用个人声音克隆
- 将干净的 5–15 秒人声参考样本（`.wav` + 同名参考文本 `.txt`）放入 `~/.local/share/mira/voices/`（该目录永远留在本机，绝不纳入版本控制）。
- 在 Web Studio「语音」页或通过 CLI 选择该音色并勾选 **ASR 复听核字**（`--verify-asr`）与 **响度归一化**：
  ```sh
  mira tts "欢迎使用 Mira 本地多模态算力中枢" --voice narrator --verify-asr -o ./hello.wav
  ```
- Apple M5 Max 上 `Qwen3-TTS` 1.7B 8-bit 实测 **RTF ~0.52**（接近实时速度的 2 倍），若 ASR 核字发现漏字/错字会自动展示字符级 Diff 并支持重试。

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
