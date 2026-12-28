> [← 返回首页](Home) · [English Version](en-WSL-and-Cloud-Nodes)

# WSL CUDA 零常驻节点与弹性云端网关

如果你手头有一台配备 NVIDIA 显卡的 Windows 台式机（WSL2）或 Linux 主机，Mira 可以把它接入为 **零常驻按需 CUDA 节点**：平时不占一丁点显存，发起生图、生视频或自定义 Python CUDA 脚本时瞬间拉起，任务结束并超过 `idle_ttl` 后彻底清理进程组、把显存归还给桌面或游戏。

---

## 一、远端 WSL2 / Linux 主机前置准备

在远端主机完成以下 3 项最小准备即可（无需维护常驻守护进程）：

1. **配置 SSH 免密登录**：在 Mac 的 `~/.ssh/config` 中定义主机别名（例如 `my-wsl-gpu`），确保 `ssh my-wsl-gpu nvidia-smi` 无需输入密码即可返回显卡信息。
2. **安装 `uv`**：
   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. **验证 NVIDIA 驱动与 CUDA 可见性**：WSL2 下确认 `/usr/lib/wsl/lib/nvidia-smi` 或 `nvidia-smi` 可正常输出显存与功耗。

---

## 二、在 Mira 中接入 WSL 节点

你可以在 Web Studio「算力与工作流 → 算力节点 → `+ 添加算力节点`」通过引导向导完成配置与在线连通性测试，或直接编辑 `~/.config/mira/mira.toml`：

```toml
[nodes.wsl_cuda]
enabled = true
kind = "ssh-ephemeral-cuda"
label = "WSL CUDA GPU"
ssh_host = "my-wsl-gpu"
model_cache_dir = "~/.cache/mira/models"
model_cache_max_gb = 80
idle_ttl = "3m"
hf_endpoint = "https://hf-mirror.com"
default_image_model = "wsl/minimax-h3-image"
default_video_model = "wsl/minimax-h3-video"
```

保存后在终端验证：
```sh
mira nodes probe wsl_cuda
mira status
```

当远端计算完成但产物取回失败（`fetch_failed`）时，先恢复本地写入权限或网络连接。在远端文件仍可用时，执行 `mira jobs fetch <job-id>`，或从工作台的任务抽屉选择「重新取回」。成功后，工作流历史会随任务状态更新，无需重新运行脚本。

---

## 三、零常驻 Idle-TTL ComfyUI-GGUF 与 MiniMax-H3

Mira 通过隔离的 **Idle-TTL 临时 ComfyUI-GGUF 运行时**在 16 GB+ 显存的 WSL 显卡上原生运行 `MiniMax-H3` 系列，并严格守住**零常驻显存**边界：

| 模型 ID | 适用任务 | 默认参数与特性 |
| :--- | :--- | :--- |
| **`wsl/noctq-v4`** | 高一致性单人/多人肖像与多图编辑 | Qwen-Image-2.1 7B INT8 + Qwen3-VL-8B；默认 25 步 `CFG 3.0`（或挂 6 步加速 LoRA 仅需 ~8.5–18s），多图自动启用 `int8` KV 缓存与自适应参考分辨率 |
| **`wsl/minimax-h3-image`** | 文生图 / 单图与多图人物一致性编辑 | 6 步 `1024×1024`，`Q4_K_M` + SageAttention + Plato's Key，支持 `--char a,b,c` 与 `<Picture 1..9>` 参考标签 |
| **`wsl/minimax-h3-video`** | 音画同步 T2V / I2V / 镜头衔接 | 8 步 Turbo，`832×480` 24fps 3 秒，**原生 32 kHz 立体声**，支持 `--from-last-frame` |
| **`wsl/minimax-h3-ref2v`** | 多角色参考一致视频 | 4 步 Turbo，原生 `--char a,b` / `<Picture 1..9>` 多图输入 + 可选 `--ref-audio` 声线锚定 |
| **`Tongyi-MAI/Z-Image-Turbo`** | 极速文生图 | 8 步 `uv` Diffusers 轻量管线 |
| **`Wan-AI/Wan2.2-TI2V-5B-Diffusers`** | 720P 精品视频 | 40 步 Diffusers，自动注入高质量负向提示词 |

### 显存回收与 LRU 磁盘缓存
- **进程组级自动回收**：所有排队任务执行完毕并静默超过 `idle_ttl`（默认 `3m`），或点击总览页「释放」按钮后，Mira 会终止临时推理进程组并复探 `nvidia-smi`，确认节点显存状态。
- 按配置的远端节点查看其 `model_cache_dir` 占用。清理以该节点的 `model_cache_max_gb` 为准，保护活跃任务使用的权重及共享文件。
  ```sh
  mira cache           # 查看远端缓存占用明细
  mira cache --prune   # 按 LRU 裁剪至上限以内
  ```

---

## 四、可选：弹性云端 GPU 网关（通用 Colab HTTP Gate）

若偶发任务需要超过本机独显容量的临时大显存（例如 2K 生图或高帧数视频），你可以选配一个运行在本机回环端口的通用 Colab HTTP Gate：

```toml
[nodes.colab]
enabled = false                         # 默认关闭；仅需时启用
kind = "colab-gate"
base_url = "http://127.0.0.1:18788"
fallback_node = "wsl_cuda"
accelerator_order = ["G4", "H100", "A100"]
fallback_timeout_secs = 60
idle_timeout_min = 10
```

### 显式触发原则（防止静默消耗云端额度）
- **默认绝不自动唤醒 Colab**：常规 `mira image` / `mira video` / `mira chat` 始终优先本机 Mac 与 WSL 节点。
- 只有当你显式传入 `--node colab`、`--model colab/...` 或在总览页手动点击「唤醒」时，Mira 才会按 `accelerator_order` 尝试拉起远端 GPU。
- 任务结束后建议立即执行 `mira colab stop` 停机（归零计费）；即便忘记手动停机，远端也会在超过 `idle_timeout_min` 后自动休眠释放。

---

**下一步推荐阅读**：[4. 多模态 CLI、OpenAI API 与 Agent Skill →](zh-CLI-and-Agent-Skill)
