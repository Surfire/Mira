> [← 返回首页](Home) · [English Version](en-CLI-and-Agent-Skill)

# 多模态 CLI、OpenAI API 与 Agent Skill

Mira 的命令行与 HTTP 协议专为开发者和 AI Coding Agent 设计：进度日志全部输出到 `stderr`，最终产物路径或结构化 `--json` 输出到 `stdout`，天然适配管道脚本与自动化代理编排。

---

## 一、全模态单行 CLI 常用配方

### 1. 对话与识图（本机 Splash）
```sh
mira chat "用三句话总结 Rust 所有权的核心约束"
mira chat --image ./ui-layout.png "检查这张界面的留白与对齐问题"
mira chat --model incoai/Qwen3.8-27B-Splash --temperature 0.3 "审查这段 SQL 索引设计"
```

### 2. 生图与多图人物一致性编辑（WSL MiniMax-H3）
```sh
# 文生图（6 步 1024×1024）
mira image --node wsl_cuda --model wsl/minimax-h3-image "晨光中的陶艺花瓶，温暖纸面质感，35mm 胶片" -o ./vase.png

# 单参考图人物保真编辑
mira image --node wsl_cuda --model wsl/minimax-h3-image "换上深蓝色牛仔夹克，置身雨夜东京街头，严格保持人物五官一致" --ref ./portrait.jpg -o ./edited.png

# 多参考图双人场景合成（使用 <Picture 1>、<Picture 2> 标签）
mira image --node wsl_cuda --model wsl/minimax-h3-image "<Picture 1> 男士与 <Picture 2> 女士在阳光咖啡馆交谈，自然景深" \
  --ref ./person_a.jpg --ref ./person_b.jpg -o ./cafe_scene.png
```

### 3. 音画同步视频生成、续镜与 Ref2V
```sh
# 8 步 Turbo 带原生 32 kHz 立体声环境音
mira video --node wsl_cuda --model wsl/minimax-h3-video "雨滴打在霓虹玻璃窗上，远处传来轻雷与柔和车流声" -o ./shot1.mp4

# 图生视频（首帧图 I2V）
mira video --node wsl_cuda --model wsl/minimax-h3-video "微风轻拂发丝，人物自然微笑，海港傍晚环境音" --ref ./keyframe.png -o ./shot_i2v.mp4

# 无缝镜头延续（自动用 ffmpeg 提取上一镜头尾帧作为新首帧）
mira video --node wsl_cuda --model wsl/minimax-h3-video "镜头缓慢后拉，主角沿湿润雨巷向前走去，清晰脚步声与雨声" \
  --from-last-frame ./shot1.mp4 -o ./shot2.mp4

# 4 步多参考角色一致视频（Ref2V，可选 --ref-audio 锚定声线）
mira video --node wsl_cuda --model wsl/minimax-h3-video "<Picture 1> 女主角与 <Picture 2> 男主角在河畔散步，自然风声与笑声" \
  --model wsl/minimax-h3-ref2v --ref ./char1.png --ref ./char2.png -o ./ref2v.mp4
```

### 4. 本地音乐、声音克隆与转写
```sh
# Apple Silicon 本地 MLX 作曲并导出无损 FLAC
mira music "warm lo-fi acoustic guitar, gentle rain, cozy night" --instrumental --duration 30 -o ./lofi.flac
mira music "温柔民谣女声，傍晚微风与木吉他" --lyrics-file ./lyrics.txt --duration 60 -o ./song.flac

# 声音克隆多风格配音 + Qwen3-ASR 自动复听核字
mira tts --list-voices
mira tts "欢迎使用 Mira 多节点本地算力中枢" --voice narrator --style natural --verify-asr -o ./hello.wav

# 本地音视频转写与 SRT 字幕导出
mira asr ./recording.mp3 --language Chinese -o ./transcript.txt
mira asr ./video.mp4 --srt -o ./video.srt
```

### 5. 节能模式、角色档案、异步任务与模型管理
```sh
mira gpu-share                                           # 查看当前 Splash GPU 占比（50-100%）
mira gpu-share 75                                        # 实时切换节能模式（100 满血 / 75 均衡 / 50 静音）
mira char anchor alice --from ./raw.jpg --crop upper -o ./alice_head.png
mira char save alice --face ./alice_head.png --constraint "approx 168cm, slim build"
mira enhance "雨夜东京街头" --modality video --target-model wsl/minimax-h3-video
mira image "minimalist architectural study" --no-wait --json
mira jobs list --modality image                          # 查看/等待/取消/补拉异步任务
mira models list
mira models download --node mac_local --modality music mlx-community/MiniMax-Music3-4bit
mira models download --node mac_local --modality music mlx-community/MiniMax-Music3-4bit --yes
```

添加模型只登记。用 `mira models download-preview` 或不带 `--yes` 的 `mira models download` 查看文件。确认时用 `--source`、`--revision` 和可重复的 `--file` 指明核对过的来源、版本与文件。删除权重前，运行 `mira models delete-plan <ID> --delete-files` 并核对返回的计划。确认时运行 `mira models delete <ID> --delete-files --plan-token <TOKEN> --yes`，使用该计划返回的令牌。省略 `--yes` 时只预览。仅解除登记可用 `mira models delete <ID> --yes`，无需令牌。

用 `mira models test <model-id> --suite scenario --scenario reading` 跑指定场景，或用 `mira models compare <id-a> <id-b> --node mac_local` 做同节点对比。历史按节点与模型区分。评测不执行生成代码，ASR 仅检查连通性，云节点须显式允许唤醒。

---

## 二、Agent 可编程 PEP 723 CUDA 工作流沙箱

当你希望运行任意自定义 PyTorch / Diffusers / 图像处理脚本时，无需手动配置远端虚拟环境，直接提交包含 PEP 723 依赖头的 Python 文件：

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "pillow"]
# ///
import json, os
from pathlib import Path

out = Path(os.environ["MIRA_OUT_DIR"])
print("MIRA_PROGRESS " + json.dumps({"step": 1, "total": 1, "pct": 100, "phase": "done"}))
(out / "result.json").write_text(json.dumps({"ok": True}))
```

执行并自动拉回产物：
```sh
mira run --node wsl --input ./source.png ./my_pipeline.py -- --scale 2
```
Mira 会自动注入 `MIRA_OUT_DIR`、`MIRA_MODEL_CACHE`、`HF_HOME`、`MODELSCOPE_CACHE`、`HF_ENDPOINT` 与 `UV_CACHE_DIR`，在任务完成、超时或取消后自动按进程组释放全部 GPU 显存。

---

## 三、OpenAI 兼容 HTTP API 速查

默认监听 `http://127.0.0.1:8003`，所有 `/v1/*` 接口要求 `Authorization: Bearer <api_key>`：

| 端点 | 用途 |
| :--- | :--- |
| `GET /v1/models` | 列出所有自动发现的本机 Splash 模型（及启用的远端模型） |
| `POST /v1/chat/completions` | 流式/非流式文本与多模态识图补全（兼容 OpenAI SDK） |
| `POST /v1/images/generations` | 异步生图与参考编辑任务 |
| `POST /v1/videos/generations` | 异步视频生成任务 |
| `POST /v1/audio/speech` | OpenAI 兼容语音合成（支持 `verify_asr` 与 `loudnorm`） |
| `POST /v1/audio/transcriptions` | Multipart 音视频转写与 SRT 输出 |
| `WS /v1/audio/transcriptions/stream` | PCM 流式转写，返回中间结果与终稿 |
| `POST /v1/audio/music` | 本地 MLX 音乐生成 |
| `POST /v1/workflows/run` | 提交 PEP 723 Python CUDA 工作流 |
| `GET /api/overview` / `/api/overview/charts` | 三节点实时遥测与趋势图表数据 |
| `GET/POST /api/llm/gpu-share` | 查看目标与可观测运行占比，或设置 `50..=100` 的目标 |
| `GET/POST /api/catalog`、`DELETE /api/catalog/item` | 查询模型目录、登记或解除登记 |
| `POST /api/catalog/download-preview` → `POST /api/catalog/download` | 确认时提交 `confirm=true`、选中文件和预览的 `manifest_digest` |
| `POST /api/catalog/delete-plan` → `POST /api/catalog/delete-execute` | 查看删除计划后提交其 `plan_token` 并设 `confirm=true` |
| `POST /api/eval/run`、`GET /api/eval/runs`、`POST /api/eval/compare` | 发起评测、查看历史或对比模型 |
| `GET /api/version`、`GET /api/gallery?compact=true` | 查看构建信息或按需获取轻量图库列表 |

---

## 四、原生 `mira mcp` 服务与一键安装 Agent Skill

Mira 的 stdio **MCP（2024-11-05）** 服务端提供 **20 项工具**，包括 `mira_status`, `mira_models`, `mira_model_import`, `mira_model_delete_plan`, `mira_model_delete`, `mira_model_download_preview`, `mira_model_test`, `mira_eval_results`, `mira_nodes`, `mira_chat`, `mira_enhance`, `mira_image`, `mira_characters`, `mira_video`, `mira_music`, `mira_tts`, `mira_asr`, `mira_colab_control`, `mira_run_workflow`, `mira_jobs`。

```sh
mira mcp                           # 启动 stdio MCP JSON-RPC 服务端
mira skill install --target auto   # 自动探测并安装至 Pi / Agents / Claude / Codex
mira skill show                    # 在终端预览内置 SKILL.md 内容
```

安装后，Agent 即可直接调用 `mira` CLI 完成「写剧本 → 生成角色参考图 → 续镜视频 → 配音核字 → 作曲配乐」的端到端自动化工作流。

---

**下一步推荐阅读**：[5. 常见问题排查与安全隐私边界 →](zh-FAQ-and-Troubleshooting)
