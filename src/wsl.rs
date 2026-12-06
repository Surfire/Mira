use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex as AsyncMutex;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::jobs::JobRegistry;
use crate::ledger::{JobRecord, Ledger, WorkflowRecord};
use crate::telemetry::{TelemetryHub, WslGpuTelemetry};

#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_img_width")]
    pub width: u32,
    #[serde(default = "default_img_height")]
    pub height: u32,
    #[serde(default = "default_img_steps")]
    pub steps: u32,
    #[serde(default)]
    pub guidance: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default = "default_lora_scale")]
    pub lora_scale: f32,
}

fn default_img_width() -> u32 {
    1024
}
fn default_img_height() -> u32 {
    1024
}
fn default_img_steps() -> u32 {
    9
}
fn default_lora_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct VideoGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_vid_width")]
    pub width: u32,
    #[serde(default = "default_vid_height")]
    pub height: u32,
    #[serde(default = "default_vid_frames")]
    pub num_frames: u32,
    #[serde(default = "default_vid_fps")]
    pub fps: u32,
    #[serde(default = "default_vid_steps")]
    pub steps: u32,
    #[serde(default = "default_vid_guidance")]
    pub guidance: f32,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default = "default_lora_scale")]
    pub lora_scale: f32,
}

fn default_vid_width() -> u32 {
    832
}
fn default_vid_height() -> u32 {
    480
}
fn default_vid_frames() -> u32 {
    49
}
fn default_vid_fps() -> u32 {
    16
}
fn default_vid_steps() -> u32 {
    20
}
fn default_vid_guidance() -> f32 {
    5.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkflowRunRequest {
    #[serde(default = "default_workflow_name")]
    pub name: String,
    pub script: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "default_workflow_modality")]
    pub modality: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Optional local input files to upload into remote job workspace (`filename -> base64` or local path via CLI).
    #[serde(default)]
    pub input_files: Vec<WorkflowInputFile>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkflowInputFile {
    pub name: String,
    pub path: String,
}

fn default_workflow_name() -> String {
    "agent-workflow.py".to_string()
}
fn default_workflow_modality() -> String {
    "workflow".to_string()
}
fn default_timeout_secs() -> u64 {
    1800
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslCacheEntry {
    pub name: String,
    pub size_mb: f64,
    pub mtime: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslCacheReport {
    pub cache_dir: String,
    pub max_gb: u64,
    pub total_gb: f64,
    pub entries: Vec<WslCacheEntry>,
    pub pruned: Vec<String>,
}

pub struct WslRunner {
    node_name: String,
    node_cfg: Option<NodeConfig>,
    workers_dir: PathBuf,
    outputs_dir: PathBuf,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
    telemetry: Arc<TelemetryHub>,
    /// Serialize heavy GPU runs on single 16 GB RTX card so jobs never OOM each other.
    gpu_lock: AsyncMutex<()>,
}

impl WslRunner {
    pub fn new(
        cfg: &MiraConfig,
        jobs: Arc<JobRegistry>,
        ledger: Arc<Ledger>,
        telemetry: Arc<TelemetryHub>,
    ) -> Arc<Self> {
        let node_cfg = cfg.nodes.get("wsl_cuda").cloned();
        Arc::new(Self {
            node_name: "wsl_cuda".to_string(),
            node_cfg,
            workers_dir: cfg.resolve_workers_dir(),
            outputs_dir: expand_tilde(&cfg.storage.outputs_dir),
            jobs,
            ledger,
            telemetry,
            gpu_lock: AsyncMutex::new(()),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.node_cfg
            .as_ref()
            .map(|c| c.enabled && c.ssh_host.as_deref().is_some_and(|h| !h.is_empty()))
            .unwrap_or(false)
    }

    fn require_cfg(&self) -> Result<(&NodeConfig, &str)> {
        let cfg = self
            .node_cfg
            .as_ref()
            .filter(|c| c.enabled)
            .ok_or_else(|| anyhow!("WSL CUDA node is not enabled in mira.toml"))?;
        let host = cfg
            .ssh_host
            .as_deref()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| anyhow!("nodes.wsl_cuda.ssh_host is not configured"))?;
        Ok((cfg, host))
    }

    fn nvidia_smi_expr(cfg: &NodeConfig) -> String {
        if let Some(custom) = &cfg.nvidia_smi_bin {
            return custom.clone();
        }
        "if [ -x /usr/lib/wsl/lib/nvidia-smi ]; then echo /usr/lib/wsl/lib/nvidia-smi; else command -v nvidia-smi; fi".to_string()
    }

    fn uv_bin_expr(cfg: &NodeConfig) -> String {
        if let Some(custom) = &cfg.uv_bin {
            return custom.clone();
        }
        "if [ -x \"$HOME/.local/bin/uv\" ]; then echo \"$HOME/.local/bin/uv\"; else command -v uv; fi".to_string()
    }

    /// Lightweight idle/active GPU telemetry probe without launching any Python or GPU workload.
    pub async fn probe_gpu(&self, active_job_id: Option<String>) -> WslGpuTelemetry {
        let Ok((cfg, host)) = self.require_cfg() else {
            return WslGpuTelemetry {
                enabled: false,
                ..Default::default()
            };
        };
        let nvsmi_resolve = Self::nvidia_smi_expr(cfg);
        let remote_cmd = format!(
            "NVSMI=$({nvsmi_resolve}); [ -n \"$NVSMI\" ] && \"$NVSMI\" --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits"
        );
        let out = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                host,
                &remote_cmd,
            ])
            .output()
            .await;

        let Ok(out) = out else {
            return WslGpuTelemetry {
                enabled: true,
                reachable: false,
                active_job_id,
                updated_at: Some(Utc::now().to_rfc3339()),
                ..Default::default()
            };
        };
        if !out.status.success() {
            return WslGpuTelemetry {
                enabled: true,
                reachable: false,
                active_job_id,
                updated_at: Some(Utc::now().to_rfc3339()),
                ..Default::default()
            };
        }
        let line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let snap = parse_nvidia_smi_csv(&line, active_job_id);
        self.telemetry.update_wsl(snap.clone());
        snap
    }

    pub async fn inspect_cache(&self, prune: bool) -> Result<WslCacheReport> {
        let (cfg, host) = self.require_cfg()?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let max_gb = cfg.model_cache_max_gb.unwrap_or(80);
        let py = format!(
            r#"python3 -c '
import json, os, shutil
from pathlib import Path
root = Path(os.path.expanduser({cache_dir:?}))
max_bytes = {max_gb} * (1024**3)
entries = []
seen_inodes = set()

def scan_dir(d, label, extra_paths=None):
    size = 0
    latest = int(d.stat().st_mtime)
    for p in d.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                st = p.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    size += st.st_size
                latest = max(latest, int(st.st_mtime))
        except OSError:
            pass
    entries.append(dict(name=label, path=str(d), extra_paths=extra_paths or [], size_bytes=size, mtime=latest))

hub = root / "hf" / "hub"
if hub.is_dir():
    for d in hub.iterdir():
        if d.is_dir() and d.name.startswith("models--"):
            scan_dir(d, d.name)

ms_models = root / "modelscope" / "models"
if ms_models.is_dir():
    for owner in ms_models.iterdir():
        if not owner.is_dir() or "--" in owner.name or owner.name.startswith("."):
            continue
        for repo in owner.iterdir():
            if repo.is_dir() and not repo.name.startswith("."):
                mirror_snap = ms_models / f"{{owner.name}}--{{repo.name}}"
                extra = [str(mirror_snap)] if mirror_snap.is_dir() else []
                scan_dir(repo, f"modelscope/{{owner.name}}/{{repo.name}}", extra)

entries.sort(key=lambda e: e["mtime"])
total = sum(e["size_bytes"] for e in entries)
pruned = []
if {prune_flag}:
    for e in list(entries):
        if total <= max_bytes:
            break
        shutil.rmtree(e["path"], ignore_errors=True)
        for ep in e.get("extra_paths", []):
            shutil.rmtree(ep, ignore_errors=True)
        total -= e["size_bytes"]
        pruned.append(e["name"])
        entries.remove(e)
entries.sort(key=lambda e: e["size_bytes"], reverse=True)
print(json.dumps(dict(
    cache_dir=str(root),
    max_gb={max_gb},
    total_gb=round(total / (1024**3), 2),
    entries=[dict(name=e["name"], size_mb=round(e["size_bytes"] / (1024**2), 1), mtime=e["mtime"]) for e in entries],
    pruned=pruned,
)))
'"#,
            prune_flag = if prune { "True" } else { "False" }
        );
        let out = Command::new("ssh")
            .args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, &py])
            .output()
            .await
            .context("ssh cache inspection failed")?;
        if !out.status.success() {
            return Err(anyhow!(
                "remote cache inspection failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let report: WslCacheReport = serde_json::from_slice(&out.stdout)
            .context("failed to parse remote cache report JSON")?;
        Ok(report)
    }

    /// Spawn a standardized image generation job on WSL using `workers/wsl_cuda_runner.py`.
    pub fn spawn_image_job(self: &Arc<Self>, req: ImageGenRequest) -> Result<String> {
        let (cfg, _) = self.require_cfg()?;
        let runner_path = self.workers_dir.join("wsl_cuda_runner.py");
        let script = fs::read_to_string(&runner_path)
            .with_context(|| format!("missing {}", runner_path.display()))?;
        let model = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .or_else(|| cfg.default_image_model.clone())
            .unwrap_or_else(|| "Tongyi-MAI/Z-Image-Turbo".to_string());
        let guidance = req.guidance.unwrap_or_else(|| {
            if model.to_ascii_lowercase().contains("turbo") {
                0.0
            } else {
                3.5
            }
        });

        let mut args = vec![
            "--task".to_string(),
            "image".to_string(),
            "--model".to_string(),
            model.clone(),
            "--prompt".to_string(),
            req.prompt.clone(),
            "--width".to_string(),
            req.width.to_string(),
            "--height".to_string(),
            req.height.to_string(),
            "--steps".to_string(),
            req.steps.to_string(),
            "--guidance".to_string(),
            guidance.to_string(),
        ];
        if let Some(neg) = req.negative_prompt.filter(|s| !s.trim().is_empty()) {
            args.push("--negative-prompt".to_string());
            args.push(neg);
        }
        if let Some(seed) = req.seed {
            args.push("--seed".to_string());
            args.push(seed.to_string());
        }
        if let Some(lora) = req.lora.filter(|s| !s.trim().is_empty()) {
            args.push("--lora".to_string());
            args.push(lora);
            args.push("--lora-scale".to_string());
            args.push(req.lora_scale.to_string());
        }

        self.spawn_workflow_job(WorkflowRunRequest {
            name: "wsl_cuda_runner.py (image)".to_string(),
            script,
            args,
            modality: "image".to_string(),
            model: Some(model),
            timeout_secs: 1800,
            input_files: Vec::new(),
        })
    }

    /// Spawn a standardized video generation job on WSL using `workers/wsl_cuda_runner.py`.
    pub fn spawn_video_job(self: &Arc<Self>, req: VideoGenRequest) -> Result<String> {
        let (cfg, _) = self.require_cfg()?;
        let runner_path = self.workers_dir.join("wsl_cuda_runner.py");
        let script = fs::read_to_string(&runner_path)
            .with_context(|| format!("missing {}", runner_path.display()))?;
        let model = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .or_else(|| cfg.default_video_model.clone())
            .unwrap_or_else(|| "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_string());

        let mut args = vec![
            "--task".to_string(),
            "video".to_string(),
            "--model".to_string(),
            model.clone(),
            "--prompt".to_string(),
            req.prompt.clone(),
            "--width".to_string(),
            req.width.to_string(),
            "--height".to_string(),
            req.height.to_string(),
            "--num-frames".to_string(),
            req.num_frames.to_string(),
            "--fps".to_string(),
            req.fps.to_string(),
            "--steps".to_string(),
            req.steps.to_string(),
            "--guidance".to_string(),
            req.guidance.to_string(),
        ];
        if let Some(neg) = req.negative_prompt.filter(|s| !s.trim().is_empty()) {
            args.push("--negative-prompt".to_string());
            args.push(neg);
        }
        if let Some(seed) = req.seed {
            args.push("--seed".to_string());
            args.push(seed.to_string());
        }
        if let Some(lora) = req.lora.filter(|s| !s.trim().is_empty()) {
            args.push("--lora".to_string());
            args.push(lora);
            args.push("--lora-scale".to_string());
            args.push(req.lora_scale.to_string());
        }

        self.spawn_workflow_job(WorkflowRunRequest {
            name: "wsl_cuda_runner.py (video)".to_string(),
            script,
            args,
            modality: "video".to_string(),
            model: Some(model),
            timeout_secs: 3600,
            input_files: Vec::new(),
        })
    }

    /// Spawn an arbitrary Agent-authored PEP 723 Python workflow on WSL with full isolation,
    /// live SSE logs, live `nvidia-smi` telemetry, artifact retrieval, and 100% VRAM cleanup.
    pub fn spawn_workflow_job(self: &Arc<Self>, req: WorkflowRunRequest) -> Result<String> {
        let _ = self.require_cfg()?;
        let prefix = match req.modality.as_str() {
            "image" => "img",
            "video" => "vid",
            _ => "wf",
        };
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);
        let model_label = req.model.clone().unwrap_or_else(|| req.name.clone());
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            req.modality.clone(),
            self.node_name.clone(),
            model_label,
        );

        let runner = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            runner.execute_workflow(jid, req, cancel_rx).await;
        });
        Ok(job_id)
    }

    async fn execute_workflow(
        self: Arc<Self>,
        job_id: String,
        req: WorkflowRunRequest,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        let Ok((cfg, host)) = self.require_cfg() else {
            self.jobs.finish_job(
                &job_id,
                "failed",
                Vec::new(),
                Some("WSL node disabled".to_string()),
            );
            return;
        };
        let cfg = cfg.clone();
        let host = host.to_string();

        self.jobs
            .set_progress(&job_id, 1.0, "waiting for WSL GPU slot".to_string());
        let _gpu_guard = self.gpu_lock.lock().await;

        let created_at = Utc::now().to_rfc3339();
        let wf_id = format!("wfr-{}", &Uuid::new_v4().to_string()[..8]);
        let model_label = req.model.clone().unwrap_or_else(|| req.name.clone());
        let started = Instant::now();

        let local_out_dir = self.outputs_dir.join(&job_id);
        if let Err(err) = fs::create_dir_all(&local_out_dir) {
            self.jobs
                .finish_job(&job_id, "failed", Vec::new(), Some(err.to_string()));
            return;
        }
        let _ = fs::write(local_out_dir.join("workflow.py"), &req.script);

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: req.modality.clone(),
                node: self.node_name.clone(),
                model: model_label.clone(),
                status: "running".to_string(),
                created_at: created_at.clone(),
                finished_at: None,
                duration_ms: None,
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: None,
                estimated_cu: None,
                artifact_path: Some(local_out_dir.to_string_lossy().into_owned()),
                summary: Some(req.name.clone()),
                error: None,
            })
            .await;

        self.ledger
            .record_workflow(WorkflowRecord {
                id: wf_id.clone(),
                job_id: job_id.clone(),
                name: req.name.clone(),
                node: self.node_name.clone(),
                script_source: req.script.clone(),
                args_json: serde_json::to_string(&req.args).unwrap_or_else(|_| "[]".to_string()),
                status: "running".to_string(),
                created_at: created_at.clone(),
                duration_ms: None,
                artifact_dir: Some(local_out_dir.to_string_lossy().into_owned()),
            })
            .await;

        let remote_dir = format!("/tmp/mira-jobs/{job_id}");
        let remote_out = format!("{remote_dir}/out");
        let remote_pid = format!("{remote_dir}/pgid");
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let hf_endpoint = cfg
            .hf_endpoint
            .clone()
            .unwrap_or_else(|| "https://hf-mirror.com".to_string());

        // 1. Prepare remote workspace and upload script (+ optional input files)
        self.jobs
            .set_progress(&job_id, 3.0, "syncing workflow to WSL".to_string());
        let setup_cmd = format!("mkdir -p {remote_out} && cat > {remote_dir}/workflow.py");
        let upload_res = async {
            let mut ssh = Command::new("ssh")
                .args([
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=8",
                    &host,
                    &setup_cmd,
                ])
                .stdin(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context("failed to spawn ssh upload")?;
            if let Some(mut stdin) = ssh.stdin.take() {
                stdin.write_all(req.script.as_bytes()).await?;
                stdin.shutdown().await?;
            }
            let out = ssh.wait_with_output().await?;
            if !out.status.success() {
                return Err(anyhow!(
                    "upload failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            for input in &req.input_files {
                let bytes = fs::read(&input.path)
                    .with_context(|| format!("failed to read input file {}", input.path))?;
                let safe_name = PathBuf::from(&input.name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("input.bin")
                    .to_string();
                let mut fssh = Command::new("ssh")
                    .args([
                        "-o",
                        "BatchMode=yes",
                        &host,
                        &format!("cat > {remote_dir}/{safe_name}"),
                    ])
                    .stdin(Stdio::piped())
                    .spawn()?;
                if let Some(mut stdin) = fssh.stdin.take() {
                    stdin.write_all(&bytes).await?;
                    stdin.shutdown().await?;
                }
                let fout = fssh.wait_with_output().await?;
                if !fout.status.success() {
                    return Err(anyhow!("failed uploading input {safe_name}"));
                }
            }
            Ok::<(), anyhow::Error>(())
        }
        .await;

        if let Err(err) = upload_res {
            self.fail_job(
                &job_id,
                &wf_id,
                &req,
                &model_label,
                &created_at,
                started,
                err.to_string(),
            )
            .await;
            return;
        }

        // 2. Spawn concurrent 2-second nvidia-smi poller
        let peak_vram = Arc::new(tokio::sync::Mutex::new(0.0f64));
        let power_samples = Arc::new(tokio::sync::Mutex::new(Vec::<f64>::new()));
        let (poll_stop_tx, mut poll_stop_rx) = tokio::sync::watch::channel(false);
        let poll_runner = Arc::clone(&self);
        let poll_jid = job_id.clone();
        let poll_peak = Arc::clone(&peak_vram);
        let poll_power = Arc::clone(&power_samples);
        let poller = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            loop {
                tokio::select! {
                    _ = poll_stop_rx.changed() => break,
                    _ = interval.tick() => {
                        let snap = poll_runner.probe_gpu(Some(poll_jid.clone())).await;
                        if snap.reachable {
                            let mut pk = poll_peak.lock().await;
                            if snap.vram_used_mb > *pk {
                                *pk = snap.vram_used_mb;
                            }
                            if snap.power_w > 0.0 {
                                poll_power.lock().await.push(snap.power_w);
                            }
                            poll_runner.jobs.emit_telemetry(&poll_jid, serde_json::json!({
                                "vram_used_mb": snap.vram_used_mb,
                                "vram_total_mb": snap.vram_total_mb,
                                "gpu_util_pct": snap.gpu_util_pct,
                                "temp_c": snap.temp_c,
                                "power_w": snap.power_w,
                            }));
                        }
                    }
                }
            }
        });

        // 3. Execute workflow remotely inside its own session/process-group via `setsid`
        self.jobs
            .set_progress(&job_id, 5.0, "running on WSL RTX GPU".to_string());
        let uv_expr = Self::uv_bin_expr(&cfg);
        let escaped_args: String = req
            .args
            .iter()
            .map(|a| shell_quote(a))
            .collect::<Vec<_>>()
            .join(" ");

        let prefer_ms = if hf_endpoint.contains("hf-mirror") {
            "1"
        } else {
            "0"
        };
        let uv_index_export = if hf_endpoint.contains("hf-mirror") {
            "export UV_DEFAULT_INDEX='https://pypi.tuna.tsinghua.edu.cn/simple';"
        } else {
            ""
        };
        let remote_exec = format!(
            "set -euo pipefail; \
             export PATH=\"$HOME/.local/bin:/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH\"; \
             CACHE_ROOT=$(eval echo {cache_dir}); \
             export MIRA_MODEL_CACHE=\"$CACHE_ROOT\"; \
             export HF_HOME=\"$CACHE_ROOT/hf\"; \
             export MODELSCOPE_CACHE=\"$CACHE_ROOT/modelscope\"; \
             export UV_CACHE_DIR=\"$CACHE_ROOT/uv\"; \
             export HF_ENDPOINT={hf_ep}; \
             export MIRA_PREFER_MODELSCOPE={prefer_ms}; \
             {uv_index_export} \
             export MIRA_OUT_DIR={remote_out}; \
             export MIRA_JOB_DIR={remote_dir}; \
             export PYTHONUNBUFFERED=1; \
             mkdir -p \"$HF_HOME\" \"$MODELSCOPE_CACHE\" \"$UV_CACHE_DIR\" \"$MIRA_OUT_DIR\"; \
             UV_BIN=$({uv_expr}); \
             cd {remote_dir}; \
             setsid bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ \"$UV_BIN\" run --script {remote_dir}/workflow.py {escaped_args}",
            cache_dir = shell_quote(&cache_dir),
            hf_ep = shell_quote(&hf_endpoint),
        );

        let mut child = match Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                &host,
                &remote_exec,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(err) => {
                let _ = poll_stop_tx.send(true);
                let _ = poller.await;
                self.fail_job(
                    &job_id,
                    &wf_id,
                    &req,
                    &model_label,
                    &created_at,
                    started,
                    format!("failed to start ssh workflow: {err}"),
                )
                .await;
                return;
            }
        };

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let jobs_out = Arc::clone(&self.jobs);
        let jid_out = job_id.clone();
        let stdout_task = tokio::spawn(async move {
            if let Some(out) = stdout {
                let mut lines = BufReader::new(out).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
                        && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                    {
                        let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let phase = val
                            .get("phase")
                            .and_then(|v| v.as_str())
                            .unwrap_or("running")
                            .to_string();
                        jobs_out.set_progress(&jid_out, pct, phase);
                    }
                    jobs_out.push_log(&jid_out, line);
                }
            }
        });

        let jobs_err = Arc::clone(&self.jobs);
        let jid_err = job_id.clone();
        let stderr_task = tokio::spawn(async move {
            if let Some(err) = stderr {
                let mut lines = BufReader::new(err).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    jobs_err.push_log(&jid_err, format!("[stderr] {line}"));
                }
            }
        });

        let timeout = Duration::from_secs(req.timeout_secs.max(30));
        let mut cancelled = false;
        let mut timed_out = false;
        let exit_status = tokio::select! {
            status = child.wait() => status.ok(),
            _ = cancel_rx.changed() => {
                cancelled = true;
                let _ = child.kill().await;
                None
            }
            _ = tokio::time::sleep(timeout) => {
                timed_out = true;
                let _ = child.kill().await;
                None
            }
        };

        // Guarantee remote process group teardown so 100% VRAM is freed even on cancel/timeout
        let kill_cmd = format!(
            "if [ -f {remote_pid} ]; then PGID=$(cat {remote_pid}); kill -TERM -$PGID 2>/dev/null || true; sleep 1; kill -KILL -$PGID 2>/dev/null || true; fi"
        );
        let _ = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                &host,
                &kill_cmd,
            ])
            .output()
            .await;

        let _ = stdout_task.await;
        let _ = stderr_task.await;
        let _ = poll_stop_tx.send(true);
        let _ = poller.await;

        // Refresh idle GPU state to verify VRAM release
        let _ = self.probe_gpu(None).await;

        // 4. Retrieve artifacts back to Mac and clean remote temp dir
        let mut artifacts: Vec<String> = Vec::new();
        if !cancelled && !timed_out && exit_status.is_some_and(|s| s.success()) {
            self.jobs
                .set_progress(&job_id, 96.0, "pulling artifacts from WSL".to_string());
            let pull = Command::new("ssh")
                .args([
                    "-o",
                    "BatchMode=yes",
                    &host,
                    &format!("tar -C {remote_out} -cf - ."),
                ])
                .output()
                .await;
            if let Ok(out) = pull
                && out.status.success()
                && !out.stdout.is_empty()
                && let Ok(mut untar) = Command::new("tar")
                    .args(["-C", &local_out_dir.to_string_lossy(), "-xf", "-"])
                    .stdin(Stdio::piped())
                    .spawn()
            {
                if let Some(mut stdin) = untar.stdin.take() {
                    let _ = stdin.write_all(&out.stdout).await;
                    let _ = stdin.shutdown().await;
                }
                let _ = untar.wait().await;
            }
            if let Ok(entries) = fs::read_dir(&local_out_dir) {
                let mut names: Vec<String> = entries
                    .filter_map(|e| e.ok())
                    .filter(|e| e.path().is_file())
                    .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
                    .filter(|n| n != "workflow.py")
                    .collect();
                names.sort();
                artifacts = names
                    .into_iter()
                    .map(|n| format!("/api/artifacts/{job_id}/{n}"))
                    .collect();
            }
        }

        // Always remove remote temp workspace
        let _ = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                &host,
                &format!("rm -rf {remote_dir}"),
            ])
            .output()
            .await;

        // Enforce remote LRU cache cap in background if configured
        if cfg.model_cache_max_gb.unwrap_or(0) > 0 {
            let _ = self.inspect_cache(true).await;
        }

        let elapsed = started.elapsed().as_secs_f64();
        let duration_ms = (elapsed * 1000.0) as i64;
        let pk = *peak_vram.lock().await;
        let pw_vec = power_samples.lock().await;
        let avg_pw = if pw_vec.is_empty() {
            None
        } else {
            Some((pw_vec.iter().sum::<f64>() / pw_vec.len() as f64 * 10.0).round() / 10.0)
        };

        let (final_status, err_msg) = if cancelled {
            ("cancelled", Some("cancelled by user".to_string()))
        } else if timed_out {
            (
                "failed",
                Some(format!("timed out after {}s", req.timeout_secs)),
            )
        } else if exit_status.is_some_and(|s| s.success()) {
            ("succeeded", None)
        } else {
            (
                "failed",
                Some(format!(
                    "remote workflow exited with {:?}",
                    exit_status.and_then(|s| s.code())
                )),
            )
        };

        info!(
            job_id,
            status = final_status,
            elapsed_s = elapsed,
            peak_vram_mb = pk,
            artifacts = artifacts.len(),
            "WSL job finished"
        );
        self.jobs
            .finish_job(&job_id, final_status, artifacts.clone(), err_msg.clone());

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: req.modality.clone(),
                node: self.node_name.clone(),
                model: model_label,
                status: final_status.to_string(),
                created_at: created_at.clone(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(duration_ms),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: if pk > 0.0 { Some(pk) } else { None },
                avg_power_w: avg_pw,
                gpu_seconds: Some((elapsed * 100.0).round() / 100.0),
                estimated_cu: None,
                artifact_path: artifacts
                    .first()
                    .cloned()
                    .or_else(|| Some(local_out_dir.to_string_lossy().into_owned())),
                summary: Some(req.name.clone()),
                error: err_msg,
            })
            .await;

        self.ledger
            .record_workflow(WorkflowRecord {
                id: wf_id,
                job_id,
                name: req.name,
                node: self.node_name.clone(),
                script_source: req.script,
                args_json: serde_json::to_string(&req.args).unwrap_or_else(|_| "[]".to_string()),
                status: final_status.to_string(),
                created_at,
                duration_ms: Some(duration_ms),
                artifact_dir: Some(local_out_dir.to_string_lossy().into_owned()),
            })
            .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn fail_job(
        &self,
        job_id: &str,
        wf_id: &str,
        req: &WorkflowRunRequest,
        model_label: &str,
        created_at: &str,
        started: Instant,
        error: String,
    ) {
        warn!(job_id, %error, "WSL job failed");
        self.jobs
            .finish_job(job_id, "failed", Vec::new(), Some(error.clone()));
        let duration_ms = started.elapsed().as_millis() as i64;
        self.ledger
            .record_job(JobRecord {
                id: job_id.to_string(),
                modality: req.modality.clone(),
                node: self.node_name.clone(),
                model: model_label.to_string(),
                status: "failed".to_string(),
                created_at: created_at.to_string(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(duration_ms),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: None,
                estimated_cu: None,
                artifact_path: None,
                summary: Some(req.name.clone()),
                error: Some(error),
            })
            .await;
        self.ledger
            .record_workflow(WorkflowRecord {
                id: wf_id.to_string(),
                job_id: job_id.to_string(),
                name: req.name.clone(),
                node: self.node_name.clone(),
                script_source: req.script.clone(),
                args_json: serde_json::to_string(&req.args).unwrap_or_else(|_| "[]".to_string()),
                status: "failed".to_string(),
                created_at: created_at.to_string(),
                duration_ms: Some(duration_ms),
                artifact_dir: None,
            })
            .await;
    }
}

pub fn shell_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "'\"'\"'"))
}

pub fn parse_nvidia_smi_csv(line: &str, active_job_id: Option<String>) -> WslGpuTelemetry {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 6 {
        return WslGpuTelemetry {
            enabled: true,
            reachable: false,
            active_job_id,
            updated_at: Some(Utc::now().to_rfc3339()),
            ..Default::default()
        };
    }
    let parse_f = |s: &str| -> f64 { s.parse::<f64>().unwrap_or(0.0) };
    WslGpuTelemetry {
        enabled: true,
        reachable: true,
        active_job_id,
        gpu_name: Some(parts[0].to_string()),
        vram_total_mb: parse_f(parts[1]),
        vram_used_mb: parse_f(parts[2]),
        gpu_util_pct: parse_f(parts[3]),
        temp_c: parse_f(parts[4]),
        power_w: parse_f(parts[5]),
        updated_at: Some(Utc::now().to_rfc3339()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_csv_output() {
        let line = "NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 612, 42, 58, 185.40";
        let snap = parse_nvidia_smi_csv(line, Some("img-1234".into()));
        assert!(snap.reachable);
        assert_eq!(
            snap.gpu_name.as_deref(),
            Some("NVIDIA GeForce RTX 4070 Ti SUPER")
        );
        assert_eq!(snap.vram_total_mb, 16376.0);
        assert_eq!(snap.vram_used_mb, 612.0);
        assert_eq!(snap.gpu_util_pct, 42.0);
        assert_eq!(snap.temp_c, 58.0);
        assert_eq!(snap.power_w, 185.4);
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(shell_quote("a'b"), "'a'\"'\"'b'");
    }
}
