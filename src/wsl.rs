use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::{MiraConfig, NodeConfig, expand_tilde, parse_duration_secs};
use crate::jobs::JobRegistry;
use crate::ledger::{JobRecord, Ledger, WorkflowRecord};
use crate::telemetry::{TelemetryHub, WslGpuTelemetry};

const WSL_WARM_PORT: u16 = 18091;
const WSL_COMFY_H3_PORT: u16 = 18189;
const WSL_POST_IDLE_PROBE_GRACE_SECS: u64 = 15;
const WSL_WARM_VRAM_THRESHOLD_MB: f64 = 1024.0;
const WSL_MIN_FREE_DISK_GB: u64 = 20;

/// Build standard OpenSSH CLI arguments with ControlMaster connection pooling
/// and explicit `-- <host>` option-injection protection.
pub fn ssh_base_args(host: &str, connect_timeout_secs: u64) -> Vec<String> {
    let ctrl_dir = expand_tilde("~/.cache/mira");
    let _ = fs::create_dir_all(&ctrl_dir);
    let ctrl_path = ctrl_dir.join("ssh-ctrl-%C");
    vec![
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        format!("ConnectTimeout={}", connect_timeout_secs.max(1)),
        "-o".to_string(),
        "ControlMaster=auto".to_string(),
        "-o".to_string(),
        "ControlPersist=120".to_string(),
        "-o".to_string(),
        format!("ControlPath={}", ctrl_path.to_string_lossy()),
        "--".to_string(),
        host.to_string(),
    ]
}

pub(crate) fn ssh_command(host: &str, connect_timeout_secs: u64, remote_cmd: &str) -> Command {
    let mut cmd = Command::new("ssh");
    cmd.args(ssh_base_args(host, connect_timeout_secs));
    cmd.arg(remote_cmd);
    cmd
}

/// Stream remote artifacts directly from `ssh ... "tar -C <remote_out> -cf - ."`
/// into local `tar -C <local_out_dir> -xf -` using `tokio::io::copy` (zero full-file RAM buffering).
async fn stream_remote_artifacts(
    host: &str,
    remote_out: &str,
    local_out_dir: &std::path::Path,
) -> Result<()> {
    let remote_tar = format!("tar -C {} -cf - .", shell_quote(remote_out));
    let mut ssh_child = ssh_command(host, 10, &remote_tar)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn ssh artifact stream")?;

    let mut tar_child = Command::new("tar")
        .args(["-C", &local_out_dir.to_string_lossy(), "-xf", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn local tar extractor")?;

    let mut ssh_stdout = ssh_child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("missing ssh stdout pipe"))?;
    let mut tar_stdin = tar_child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("missing tar stdin pipe"))?;

    let copy_res = tokio::io::copy(&mut ssh_stdout, &mut tar_stdin).await;
    let _ = tar_stdin.shutdown().await;
    drop(tar_stdin);
    drop(ssh_stdout);

    let (ssh_out, tar_out) =
        tokio::join!(ssh_child.wait_with_output(), tar_child.wait_with_output());
    let ssh_out = ssh_out.context("ssh artifact stream wait failed")?;
    let tar_out = tar_out.context("local tar wait failed")?;

    if !ssh_out.status.success() {
        return Err(anyhow!(
            "remote tar stream failed: {}",
            String::from_utf8_lossy(&ssh_out.stderr).trim()
        ));
    }
    copy_res.context("failed streaming remote tar into local tar")?;
    if !tar_out.status.success() {
        return Err(anyhow!(
            "local tar extract failed: {}",
            String::from_utf8_lossy(&tar_out.stderr).trim()
        ));
    }
    Ok(())
}

fn parse_df_avail_gb(stdout: &str) -> Option<u64> {
    stdout.lines().rev().find_map(|line| {
        let digits: String = line.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            None
        } else {
            digits.parse::<u64>().ok()
        }
    })
}

struct GpuTelemetryPoller {
    stop_tx: tokio::sync::watch::Sender<bool>,
    handle: JoinHandle<()>,
    peak_vram: Arc<tokio::sync::Mutex<f64>>,
    power_samples: Arc<tokio::sync::Mutex<Vec<f64>>>,
}

impl GpuTelemetryPoller {
    async fn stop(self) -> (f64, Option<f64>) {
        let _ = self.stop_tx.send(true);
        let _ = self.handle.await;
        let pk = *self.peak_vram.lock().await;
        let pw_vec = self.power_samples.lock().await;
        let avg_pw = if pw_vec.is_empty() {
            None
        } else {
            Some((pw_vec.iter().sum::<f64>() / pw_vec.len() as f64 * 10.0).round() / 10.0)
        };
        (pk, avg_pw)
    }
}

pub fn post_idle_probe_delay_secs(
    idle_ttl_raw: Option<&str>,
    default_secs: u64,
    min_secs: u64,
) -> u64 {
    let ttl = match idle_ttl_raw {
        Some(raw) if !raw.trim().is_empty() => parse_duration_secs(raw, default_secs),
        _ => default_secs,
    };
    ttl.max(min_secs)
        .saturating_add(WSL_POST_IDLE_PROBE_GRACE_SECS)
}

pub fn is_wsl_h3_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("wsl/minimax-h3")
        || lower.starts_with("wsl/sulphur")
        || lower.contains("minimax-h3")
        || lower.contains("sulphur-3")
        || lower.contains("sulphur3")
}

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
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub guidance: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default = "default_lora_scale")]
    pub lora_scale: f32,
    #[serde(default)]
    pub input_image_base64: Option<String>,
    #[serde(default)]
    pub input_images_base64: Vec<String>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub encoder: Option<String>,
}

fn default_img_width() -> u32 {
    1024
}
fn default_img_height() -> u32 {
    1024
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
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub num_frames: Option<u32>,
    #[serde(default = "default_vid_fps")]
    pub fps: u32,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default = "default_vid_guidance")]
    pub guidance: f32,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default = "default_lora_scale")]
    pub lora_scale: f32,
    #[serde(default)]
    pub input_image_base64: Option<String>,
    #[serde(default)]
    pub input_images_base64: Vec<String>,
    #[serde(default)]
    pub input_audio_base64: Option<String>,
    #[serde(default)]
    pub encoder: Option<String>,
}

fn default_vid_fps() -> u32 {
    24
}
fn default_vid_guidance() -> f32 {
    5.0
}

pub(crate) fn resolve_wsl_image_defaults(model: &str, steps: Option<u32>) -> u32 {
    if let Some(s) = steps
        && s > 0
    {
        return s;
    }
    if is_wsl_h3_model(model) { 6 } else { 8 }
}

pub(crate) fn resolve_wsl_video_defaults(
    model: &str,
    width: Option<u32>,
    height: Option<u32>,
    num_frames: Option<u32>,
    steps: Option<u32>,
) -> (u32, u32, u32, u32) {
    let h3 = is_wsl_h3_model(model);
    let low = model.to_ascii_lowercase();
    let is_ref2v = low.contains("ref2v") || low.contains("r2v");
    let w = width
        .filter(|&v| v > 0)
        .unwrap_or(if h3 { 832 } else { 1280 });
    let h = height
        .filter(|&v| v > 0)
        .unwrap_or(if h3 { 480 } else { 704 });
    let frames = num_frames
        .filter(|&v| v > 0)
        .unwrap_or(if h3 { 73 } else { 49 });
    let st = steps.filter(|&v| v > 0).unwrap_or(if is_ref2v {
        4
    } else if h3 {
        8
    } else {
        40
    });
    (w, h, frames, st)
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
    #[serde(default)]
    pub input_files: Vec<WorkflowInputFile>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkflowInputFile {
    pub name: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub content_base64: Option<String>,
    #[serde(skip)]
    pub inline_bytes: Option<Vec<u8>>,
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
    config: Arc<RwLock<MiraConfig>>,
    workers_dir: PathBuf,
    outputs_dir: PathBuf,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
    telemetry: Arc<TelemetryHub>,
    gpu_lock: AsyncMutex<()>,
    idle_probe_gen: AtomicU64,
    cached_report: RwLock<Option<WslCacheReport>>,
}

impl WslRunner {
    pub fn new(
        config: Arc<RwLock<MiraConfig>>,
        jobs: Arc<JobRegistry>,
        ledger: Arc<Ledger>,
        telemetry: Arc<TelemetryHub>,
    ) -> Arc<Self> {
        let (workers_dir, outputs_dir) = {
            let guard = config.read().unwrap();
            (
                guard.resolve_workers_dir(),
                expand_tilde(&guard.storage.outputs_dir),
            )
        };
        Arc::new(Self {
            config,
            workers_dir,
            outputs_dir,
            jobs,
            ledger,
            telemetry,
            gpu_lock: AsyncMutex::new(()),
            idle_probe_gen: AtomicU64::new(0),
            cached_report: RwLock::new(None),
        })
    }

    pub fn configured_idle_ttl(&self) -> Option<String> {
        self.active_node().and_then(|(_, cfg)| cfg.idle_ttl)
    }

    pub fn cancel_pending_idle_probes(&self) {
        self.idle_probe_gen.fetch_add(1, Ordering::SeqCst);
    }

    /// Schedule a single generation-guarded GPU re-probe after the remote worker's `idle_ttl`
    /// elapses so dashboard/widget VRAM telemetry returns to idle without periodic idle SSH polling.
    pub fn schedule_post_idle_probe(self: &Arc<Self>, delay_secs: u64) {
        let token = self.idle_probe_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(delay_secs)).await;
            if runner.idle_probe_gen.load(Ordering::SeqCst) != token {
                return;
            }
            if !runner.is_enabled() {
                return;
            }
            let Ok(_gpu_guard) = runner.gpu_lock.try_lock() else {
                return;
            };
            drop(_gpu_guard);
            let _ = runner.probe_gpu(None).await;
        });
    }

    pub fn arm_post_idle_probe_if_warm(
        self: &Arc<Self>,
        snap: &WslGpuTelemetry,
        idle_ttl_raw: Option<&str>,
        default_secs: u64,
        min_secs: u64,
    ) {
        if snap.reachable && snap.vram_used_mb > WSL_WARM_VRAM_THRESHOLD_MB {
            let delay = post_idle_probe_delay_secs(idle_ttl_raw, default_secs, min_secs);
            self.schedule_post_idle_probe(delay);
        } else {
            self.cancel_pending_idle_probes();
        }
    }

    pub fn cached_cache_report(&self) -> Option<WslCacheReport> {
        self.cached_report.read().unwrap().clone()
    }

    fn active_node(&self) -> Option<(String, NodeConfig)> {
        let guard = self.config.read().unwrap();
        crate::nodes::active_remote_ssh_node(&guard)
    }

    pub fn is_enabled(&self) -> bool {
        self.active_node()
            .is_some_and(|(_, c)| c.enabled && c.ssh_host.as_deref().is_some_and(|h| !h.is_empty()))
    }

    fn require_cfg(&self) -> Result<(String, NodeConfig, String)> {
        let (id, cfg) = self
            .active_node()
            .filter(|(_, c)| c.enabled)
            .ok_or_else(|| anyhow!("WSL CUDA node is not enabled in mira.toml"))?;
        let host = cfg
            .ssh_host
            .as_deref()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| anyhow!("nodes.{id}.ssh_host is not configured"))?
            .to_string();
        Ok((id, cfg, host))
    }

    pub(crate) fn nvidia_smi_expr(cfg: &NodeConfig) -> String {
        if let Some(custom) = &cfg.nvidia_smi_bin
            && let Ok(valid) = crate::nodes::validate_remote_path_or_bin("nvidia_smi_bin", custom)
        {
            return format!("printf '%s' {}", shell_quote(&valid));
        }
        "if [ -x /usr/lib/wsl/lib/nvidia-smi ]; then echo /usr/lib/wsl/lib/nvidia-smi; else command -v nvidia-smi; fi".to_string()
    }

    pub(crate) fn uv_bin_expr(cfg: &NodeConfig) -> String {
        if let Some(custom) = &cfg.uv_bin
            && let Ok(valid) = crate::nodes::validate_remote_path_or_bin("uv_bin", custom)
        {
            return format!("printf '%s' {}", shell_quote(&valid));
        }
        "if [ -x \"$HOME/.local/bin/uv\" ]; then echo \"$HOME/.local/bin/uv\"; else command -v uv; fi".to_string()
    }

    pub async fn probe_gpu(&self, active_job_id: Option<String>) -> WslGpuTelemetry {
        let Ok((_, cfg, host)) = self.require_cfg() else {
            return WslGpuTelemetry {
                enabled: false,
                ..Default::default()
            };
        };
        let nvsmi_resolve = Self::nvidia_smi_expr(&cfg);
        let remote_cmd = format!(
            "NVSMI=$({nvsmi_resolve}); [ -n \"$NVSMI\" ] && \"$NVSMI\" --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits"
        );
        let out = ssh_command(&host, 5, &remote_cmd).output().await;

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

    /// Immediately shut down any warm WSL worker (both diffusers :18091 and ComfyUI-H3 :18189)
    /// and verify VRAM drops back to idle.
    pub async fn unload_warm_worker(&self) -> Result<WslGpuTelemetry> {
        self.cancel_pending_idle_probes();
        let (_, _, host) = self.require_cfg()?;
        let cmd = format!(
            "curl -fsS --max-time 3 -X POST http://127.0.0.1:{WSL_WARM_PORT}/shutdown >/dev/null 2>&1 || true; \
             curl -fsS --max-time 3 -X POST http://127.0.0.1:{WSL_COMFY_H3_PORT}/interrupt >/dev/null 2>&1 || true; \
             for f in /tmp/mira-warm/pgid /tmp/mira-comfy-h3/pgid; do \
               if [ -f \"$f\" ]; then PGID=$(cat \"$f\"); kill -TERM -$PGID 2>/dev/null || true; sleep 0.4; kill -KILL -$PGID 2>/dev/null || true; rm -f \"$f\"; fi; \
             done"
        );
        let _ = ssh_command(&host, 5, &cmd).output().await;
        tokio::time::sleep(Duration::from_millis(400)).await;
        Ok(self.probe_gpu(None).await)
    }

    pub async fn inspect_cache(&self, prune: bool) -> Result<WslCacheReport> {
        let (_, cfg, host) = self.require_cfg()?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let cache_dir = crate::nodes::validate_remote_path_or_bin("model_cache_dir", &cache_dir)?;
        let max_gb = cfg.model_cache_max_gb.unwrap_or(80);
        let stdin_payload = serde_json::to_vec(&serde_json::json!({
            "cache_dir": cache_dir,
            "max_gb": max_gb,
            "prune": prune,
        }))?;
        let py = r#"python3 -c '
import json, os, shutil, sys
from pathlib import Path
cfg = json.load(sys.stdin)
root = Path(os.path.expanduser(cfg["cache_dir"]))
max_gb = int(cfg["max_gb"])
do_prune = bool(cfg["prune"])
max_bytes = max_gb * (1024**3)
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
                mirror_snap = ms_models / f"{owner.name}--{repo.name}"
                extra = [str(mirror_snap)] if mirror_snap.is_dir() else []
                scan_dir(repo, f"modelscope/{owner.name}/{repo.name}", extra)

entries.sort(key=lambda e: e["mtime"])
total = sum(e["size_bytes"] for e in entries)
pruned = []
if do_prune:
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
    max_gb=max_gb,
    total_gb=round(total / (1024**3), 2),
    entries=[dict(name=e["name"], size_mb=round(e["size_bytes"] / (1024**2), 1), mtime=e["mtime"]) for e in entries],
    pruned=pruned,
)))
'"#;
        let mut child = ssh_command(&host, 8, py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("ssh cache inspection failed")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&stdin_payload).await?;
            stdin.shutdown().await?;
        }
        let out = child
            .wait_with_output()
            .await
            .context("ssh cache inspection wait failed")?;
        if !out.status.success() {
            return Err(anyhow!(
                "remote cache inspection failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let report: WslCacheReport = serde_json::from_slice(&out.stdout)
            .context("failed to parse remote cache report JSON")?;
        *self.cached_report.write().unwrap() = Some(report.clone());
        Ok(report)
    }

    /// Safely delete a single validated model directory strictly anchored inside remote `model_cache_dir`.
    pub async fn delete_cached_model(&self, model_id: &str) -> Result<bool> {
        let trimmed = model_id.trim();
        if trimmed.is_empty()
            || trimmed.contains("..")
            || trimmed.contains('\0')
            || trimmed.starts_with('/')
            || trimmed.starts_with('\\')
        {
            return Err(anyhow!("invalid WSL model id '{model_id}'"));
        }
        let (_, cfg, host) = self.require_cfg()?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let payload = serde_json::json!({
            "cache_dir": cache_dir,
            "target": trimmed,
        })
        .to_string();

        let py = r#"python3 -c '
import json, os, shutil, sys
from pathlib import Path

req = json.loads(sys.stdin.read())
root = Path(os.path.expanduser(req["cache_dir"])).resolve()
raw = req["target"].strip()
if not raw or ".." in raw or "\x00" in raw or raw.startswith("/"):
    raise SystemExit("invalid target")

candidates = []
hub = root / "hf" / "hub"
ms_models = root / "modelscope" / "models"

if raw.startswith("models--"):
    candidates.append(hub / raw)
elif raw.startswith("modelscope/"):
    rel = raw[len("modelscope/"):]
    parts = [p for p in rel.split("/") if p]
    if len(parts) == 2:
        candidates.append(ms_models / parts[0] / parts[1])
        candidates.append(ms_models / f"{parts[0]}--{parts[1]}")
elif "/" in raw:
    parts = [p for p in raw.split("/") if p]
    if len(parts) == 2:
        candidates.append(ms_models / parts[0] / parts[1])
        candidates.append(ms_models / f"{parts[0]}--{parts[1]}")
        candidates.append(hub / f"models--{parts[0]}--{parts[1]}")

deleted = False
for c in candidates:
    if not c.exists():
        continue
    resolved = c.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        continue
    if resolved == root or resolved == hub or resolved == ms_models:
        continue
    shutil.rmtree(resolved, ignore_errors=False)
    deleted = True

print(json.dumps({"deleted": deleted}))
'"#;

        let mut child = ssh_command(&host, 8, py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("failed to spawn ssh for WSL cache deletion")?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let out = child
            .wait_with_output()
            .await
            .context("ssh cache deletion failed")?;
        if !out.status.success() {
            return Err(anyhow!(
                "remote cache deletion failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let parsed: serde_json::Value = serde_json::from_slice(&out.stdout)
            .context("invalid JSON response from remote cache deletion")?;
        let deleted = parsed
            .get("deleted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if deleted {
            let _ = self.inspect_cache(false).await;
        }
        Ok(deleted)
    }

    /// Spawn a tracked background model download job on WSL (ModelScope-first domestic mirror, HF fallback).
    pub fn spawn_download_job(self: &Arc<Self>, repo_or_url: String) -> Result<String> {
        let (_, cfg, host) = self.require_cfg()?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let cfg_clone = cfg.clone();
        let hf_endpoint = cfg
            .hf_endpoint
            .clone()
            .unwrap_or_else(|| "https://hf-mirror.com".to_string());
        let uv_expr = Self::uv_bin_expr(&cfg);

        let job_id = format!("dl-{}", &Uuid::new_v4().to_string()[..8]);
        let mut cancel_rx = self.jobs.create_job(
            job_id.clone(),
            "download".to_string(),
            "wsl_cuda".to_string(),
            repo_or_url.clone(),
        );
        let runner = Arc::clone(self);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            let created_at = Utc::now().to_rfc3339();
            let started = Instant::now();
            runner
                .ensure_remote_disk_space(Some(&job_id_bg), &cfg_clone, &host, WSL_MIN_FREE_DISK_GB)
                .await;
            runner.jobs.set_progress(
                &job_id_bg,
                5.0,
                format!("downloading {repo_or_url} on WSL (ModelScope-first)"),
            );
            let payload = serde_json::json!({
                "repo": repo_or_url,
                "cache_dir": cache_dir,
                "hf_endpoint": hf_endpoint,
            })
            .to_string();

            let script = r#"import json, os, sys, time, urllib.request
from pathlib import Path

req = json.loads(sys.stdin.read())
raw = req["repo"].strip()
root = Path(os.path.expanduser(req["cache_dir"]))
ms_cache = root / "modelscope"
hf_cache = root / "hf"
ms_cache.mkdir(parents=True, exist_ok=True)
hf_cache.mkdir(parents=True, exist_ok=True)
os.environ["MODELSCOPE_CACHE"] = str(ms_cache)
os.environ["HF_HOME"] = str(hf_cache)
os.environ["HF_ENDPOINT"] = req.get("hf_endpoint") or "https://hf-mirror.com"

def progress(pct, phase):
    print(f"MIRA_PROGRESS {json.dumps({'step': int(pct), 'total': 100, 'pct': pct, 'phase': phase}, ensure_ascii=False)}", flush=True)

if raw.startswith("https://") or raw.startswith("http://"):
    from urllib.parse import urlparse
    parsed = urlparse(raw)
    fname = Path(parsed.path).name or "model.safetensors"
    dest_dir = ms_cache / "models" / "custom" / Path(fname).stem
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / fname
    progress(15, f"downloading {fname}")
    urllib.request.urlretrieve(raw, dest)
    progress(100, "completed")
    print(f"[mira-dl] saved {dest}", flush=True)
    sys.exit(0)

repo_id = raw.removeprefix("modelscope:").removeprefix("hf:")
explicit_hf = raw.startswith("hf:")
used_ms = False
if not explicit_hf and "/" in repo_id:
    try:
        probe = urllib.request.Request(f"https://www.modelscope.cn/api/v1/models/{repo_id}", headers={"User-Agent": "Mira/0.1"})
        with urllib.request.urlopen(probe, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8", errors="ignore"))
            if data.get("Code") == 200:
                from modelscope import snapshot_download
                progress(20, f"downloading {repo_id} via ModelScope")
                print(f"[mira-dl] downloading {repo_id} via ModelScope...", flush=True)
                p = snapshot_download(repo_id, cache_dir=str(ms_cache))
                progress(100, "completed")
                print(f"[mira-dl] ModelScope ready -> {p}", flush=True)
                used_ms = True
    except Exception as exc:
        print(f"[mira-dl] ModelScope fallback to HF mirror: {exc}", flush=True)

if not used_ms:
    from huggingface_hub import snapshot_download
    progress(25, f"downloading {repo_id} via {os.environ['HF_ENDPOINT']}")
    print(f"[mira-dl] downloading {repo_id} via {os.environ['HF_ENDPOINT']}...", flush=True)
    p = snapshot_download(repo_id, cache_dir=str(hf_cache / "hub"))
    progress(100, "completed")
    print(f"[mira-dl] HF ready -> {p}", flush=True)
"#;

            let remote_cmd = format!(
                "UV_BIN={uv_expr}; if [ -x \"$UV_BIN\" ]; then \"$UV_BIN\" run --with modelscope --with huggingface_hub python3 -c {py}; else python3 -c {py}; fi",
                py = shell_quote(script),
            );
            let child_res = ssh_command(&host, 10, &remote_cmd)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn();

            let mut child = match child_res {
                Ok(c) => c,
                Err(err) => {
                    let msg = format!("failed to start WSL download: {err}");
                    runner
                        .jobs
                        .finish_job(&job_id_bg, "failed", Vec::new(), Some(msg));
                    return;
                }
            };
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(payload.as_bytes()).await;
                let _ = stdin.shutdown().await;
            }

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let j_out = Arc::clone(&runner.jobs);
            let id_out = job_id_bg.clone();
            let t_out = tokio::spawn(async move {
                if let Some(s) = stdout {
                    let mut lines = BufReader::new(s).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
                            && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                        {
                            let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            let phase = val
                                .get("phase")
                                .and_then(|v| v.as_str())
                                .unwrap_or("downloading")
                                .to_string();
                            j_out.set_progress(&id_out, pct, phase);
                        }
                        j_out.push_log(&id_out, line);
                    }
                }
            });
            let j_err = Arc::clone(&runner.jobs);
            let id_err = job_id_bg.clone();
            let t_err = tokio::spawn(async move {
                if let Some(s) = stderr {
                    let mut lines = BufReader::new(s).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        j_err.push_log(&id_err, line);
                    }
                }
            });

            let mut cancelled = false;
            let exit_ok = tokio::select! {
                st = child.wait() => st.map(|s| s.success()).unwrap_or(false),
                _ = cancel_rx.changed() => {
                    cancelled = true;
                    let _ = child.kill().await;
                    false
                }
            };
            let _ = t_out.await;
            let _ = t_err.await;

            let (status, err) = if cancelled {
                (
                    "cancelled".to_string(),
                    Some("cancelled by user".to_string()),
                )
            } else if exit_ok {
                let _ = runner.inspect_cache(false).await;
                ("succeeded".to_string(), None)
            } else {
                (
                    "failed".to_string(),
                    Some("WSL model download failed".to_string()),
                )
            };
            runner
                .jobs
                .finish_job(&job_id_bg, &status, Vec::new(), err.clone());
            runner
                .ledger
                .record_job(JobRecord {
                    id: job_id_bg,
                    modality: "download".to_string(),
                    node: "wsl_cuda".to_string(),
                    model: repo_or_url,
                    status,
                    created_at,
                    finished_at: Some(Utc::now().to_rfc3339()),
                    duration_ms: Some(started.elapsed().as_millis() as i64),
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
                    summary: Some("wsl-download".to_string()),
                    error: err,
                })
                .await;
        });

        Ok(job_id)
    }

    /// Spawn a standardized image job using the warm Idle-TTL CUDA worker on WSL.
    pub fn spawn_image_job(self: &Arc<Self>, req: ImageGenRequest) -> Result<String> {
        let (_, cfg, _) = self.require_cfg()?;
        let model = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .or_else(|| cfg.default_image_model.clone())
            .unwrap_or_else(|| "Tongyi-MAI/Z-Image-Turbo".to_string());
        let steps = resolve_wsl_image_defaults(&model, req.steps);
        let guidance = req.guidance.unwrap_or_else(|| {
            if is_wsl_h3_model(&model) {
                1.0
            } else if model.to_ascii_lowercase().contains("turbo") {
                0.0
            } else {
                3.5
            }
        });
        if let Some(ref b64) = req.input_image_base64
            && b64.len() > 16 * 1024 * 1024
        {
            return Err(anyhow!("reference image exceeds 16 MB limit"));
        }
        if req.input_images_base64.len() > 9 {
            return Err(anyhow!("at most 9 reference images are supported"));
        }
        for img in &req.input_images_base64 {
            if img.len() > 16 * 1024 * 1024 {
                return Err(anyhow!("reference image exceeds 16 MB limit"));
            }
        }
        let primary_ref = req
            .input_image_base64
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| req.input_images_base64.first().cloned())
            .unwrap_or_default();
        let payload = serde_json::json!({
            "task": "image",
            "model": model,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt.unwrap_or_default(),
            "width": req.width,
            "height": req.height,
            "steps": steps,
            "guidance": guidance,
            "seed": req.seed.unwrap_or(-1),
            "lora": req.lora.unwrap_or_default(),
            "lora_scale": req.lora_scale,
            "input_image_base64": primary_ref,
            "input_images_base64": req.input_images_base64,
            "strength": req.strength.unwrap_or(0.65),
            "encoder": req.encoder.unwrap_or_else(|| "auto".to_string()),
            "quant": "auto",
            "offload": "auto",
        });
        if is_wsl_h3_model(&model) {
            return self.spawn_comfy_h3_job("image", model, payload, 1800);
        }
        self.spawn_warm_media_job("image", model, payload, 1800)
    }

    /// Spawn a standardized video job using the warm Idle-TTL CUDA worker on WSL.
    pub fn spawn_video_job(self: &Arc<Self>, req: VideoGenRequest) -> Result<String> {
        let (_, cfg, _) = self.require_cfg()?;
        let model = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .or_else(|| cfg.default_video_model.clone())
            .unwrap_or_else(|| "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_string());
        if let Some(ref b64) = req.input_image_base64
            && b64.len() > 16 * 1024 * 1024
        {
            return Err(anyhow!("reference image exceeds 16 MB limit"));
        }
        if req.input_images_base64.len() > 9 {
            return Err(anyhow!("at most 9 reference images are supported"));
        }
        for img in &req.input_images_base64 {
            if img.len() > 16 * 1024 * 1024 {
                return Err(anyhow!("reference image exceeds 16 MB limit"));
            }
        }
        if let Some(ref aud) = req.input_audio_base64
            && aud.len() > 16 * 1024 * 1024
        {
            return Err(anyhow!("reference audio exceeds 16 MB limit"));
        }
        let (width, height, num_frames, steps) =
            resolve_wsl_video_defaults(&model, req.width, req.height, req.num_frames, req.steps);
        let primary_ref = req
            .input_image_base64
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| req.input_images_base64.first().cloned())
            .unwrap_or_default();
        let payload = serde_json::json!({
            "task": "video",
            "model": model,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt.unwrap_or_default(),
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": req.fps,
            "steps": steps,
            "guidance": req.guidance,
            "seed": req.seed.unwrap_or(-1),
            "lora": req.lora.unwrap_or_default(),
            "lora_scale": req.lora_scale,
            "input_image_base64": primary_ref,
            "input_images_base64": req.input_images_base64,
            "input_audio_base64": req.input_audio_base64.unwrap_or_default(),
            "encoder": req.encoder.unwrap_or_else(|| "auto".to_string()),
            "quant": "auto",
            "offload": "auto",
        });
        if is_wsl_h3_model(&model) {
            return self.spawn_comfy_h3_job("video", model, payload, 3600);
        }
        self.spawn_warm_media_job("video", model, payload, 3600)
    }

    fn spawn_comfy_h3_job(
        self: &Arc<Self>,
        modality: &str,
        model: String,
        mut payload: serde_json::Value,
        timeout_secs: u64,
    ) -> Result<String> {
        let (node_id, cfg, _) = self.require_cfg()?;
        let prefix = if modality == "image" { "img" } else { "vid" };
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);

        let worker_path = self.workers_dir.join("wsl_comfy_h3.py");
        let script = fs::read_to_string(&worker_path)
            .with_context(|| format!("missing {}", worker_path.display()))?;

        let ttl_secs = parse_duration_secs(cfg.idle_ttl.as_deref().unwrap_or("5m"), 300).max(60);
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("idle_ttl_secs".to_string(), serde_json::json!(ttl_secs));
        }

        let payload_bytes = serde_json::to_vec(&payload)?;

        let wf_req = WorkflowRunRequest {
            name: format!("wsl-h3-{modality}"),
            script,
            args: vec!["job_payload.json".to_string()],
            input_files: vec![WorkflowInputFile {
                name: "job_payload.json".to_string(),
                path: String::new(),
                content_base64: None,
                inline_bytes: Some(payload_bytes),
            }],
            modality: modality.to_string(),
            model: Some(model.clone()),
            timeout_secs,
        };

        let cancel_rx = self
            .jobs
            .create_job(job_id.clone(), modality.to_string(), node_id, model);
        let runner = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            runner
                .execute_workflow_inner(jid, wf_req, cancel_rx, false, true)
                .await;
        });
        Ok(job_id)
    }

    fn spawn_warm_media_job(
        self: &Arc<Self>,
        modality: &str,
        model: String,
        payload: serde_json::Value,
        timeout_secs: u64,
    ) -> Result<String> {
        let (node_id, _, _) = self.require_cfg()?;
        let prefix = if modality == "image" { "img" } else { "vid" };
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);
        let cancel_rx =
            self.jobs
                .create_job(job_id.clone(), modality.to_string(), node_id, model.clone());
        let runner = Arc::clone(self);
        let jid = job_id.clone();
        let modality_str = modality.to_string();
        tokio::spawn(async move {
            runner
                .execute_warm_media(jid, modality_str, model, payload, timeout_secs, cancel_rx)
                .await;
        });
        Ok(job_id)
    }

    fn start_gpu_poller(self: &Arc<Self>, job_id: String) -> GpuTelemetryPoller {
        let peak_vram = Arc::new(tokio::sync::Mutex::new(0.0f64));
        let power_samples = Arc::new(tokio::sync::Mutex::new(Vec::<f64>::new()));
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let poll_runner = Arc::clone(self);
        let poll_peak = Arc::clone(&peak_vram);
        let poll_power = Arc::clone(&power_samples);
        let handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            loop {
                tokio::select! {
                    _ = stop_rx.changed() => break,
                    _ = interval.tick() => {
                        let snap = poll_runner.probe_gpu(Some(job_id.clone())).await;
                        if snap.reachable {
                            let mut pk = poll_peak.lock().await;
                            if snap.vram_used_mb > *pk {
                                *pk = snap.vram_used_mb;
                            }
                            if snap.power_w > 0.0 {
                                poll_power.lock().await.push(snap.power_w);
                            }
                            poll_runner.jobs.emit_telemetry(&job_id, serde_json::json!({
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
        GpuTelemetryPoller {
            stop_tx,
            handle,
            peak_vram,
            power_samples,
        }
    }

    /// Check available remote disk space (`df -BG`) before model downloads or warm runs;
    /// if below `min_free_gb`, auto-prune the remote LRU model cache before proceeding.
    async fn ensure_remote_disk_space(
        &self,
        job_id: Option<&str>,
        cfg: &NodeConfig,
        host: &str,
        min_free_gb: u64,
    ) {
        let raw_cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let Ok(cache_dir) =
            crate::nodes::validate_remote_path_or_bin("model_cache_dir", &raw_cache_dir)
        else {
            return;
        };
        let df_cmd = format!(
            "DIR={dir}; case \"$DIR\" in \"~\") DIR=\"$HOME\";; \"~/\"*) DIR=\"$HOME/${{DIR#~/}}\";; esac; \
             mkdir -p \"$DIR\" 2>/dev/null || true; \
             df -BG \"$DIR\" 2>/dev/null | awk 'NR==2 {{gsub(/[^0-9]/,\"\",$4); print $4}}'",
            dir = shell_quote(&cache_dir),
        );
        let Ok(out) = ssh_command(host, 5, &df_cmd).output().await else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let Some(avail_gb) = parse_df_avail_gb(&stdout) else {
            return;
        };
        if avail_gb < min_free_gb {
            let msg = format!(
                "[mira-wsl] low remote disk space ({avail_gb} GB free < {min_free_gb} GB); auto-pruning LRU model cache before download"
            );
            warn!(avail_gb, min_free_gb, "{}", msg);
            if let Some(jid) = job_id {
                self.jobs.push_log(jid, msg);
            }
            if let Ok(report) = self.inspect_cache(true).await
                && !report.pruned.is_empty()
                && let Some(jid) = job_id
            {
                self.jobs.push_log(
                    jid,
                    format!(
                        "[mira-wsl] pruned {} cached model(s): {}",
                        report.pruned.len(),
                        report.pruned.join(", ")
                    ),
                );
            }
        }
    }

    async fn ensure_warm_worker(
        &self,
        job_id: &str,
        cfg: &NodeConfig,
        host: &str,
        cancel_rx: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Result<()> {
        if *cancel_rx.borrow() {
            return Err(anyhow!("cancelled by user"));
        }
        // Fast check: is warm worker already alive on WSL?
        let health_cmd = format!("curl -fsS --max-time 2 http://127.0.0.1:{WSL_WARM_PORT}/health");
        let check = ssh_command(host, 5, &health_cmd).output().await;
        if let Ok(out) = check
            && out.status.success()
        {
            self.jobs.push_log(
                job_id,
                "[mira-wsl] warm CUDA worker already hot (0s boot)".to_string(),
            );
            return Ok(());
        }

        // Ensure ComfyUI-H3 (:18189) releases VRAM before starting diffusers warm worker (:18091).
        let _ = ssh_command(
            host,
            5,
            "if [ -f /tmp/mira-comfy-h3/pgid ]; then PGID=$(cat /tmp/mira-comfy-h3/pgid); kill -TERM -$PGID 2>/dev/null || true; sleep 0.4; kill -KILL -$PGID 2>/dev/null || true; rm -f /tmp/mira-comfy-h3/pgid; fi",
        )
        .output()
        .await;

        if *cancel_rx.borrow() {
            return Err(anyhow!("cancelled by user"));
        }

        // Upload latest wsl_cuda_runner.py and launch detached warm server with idle_ttl
        self.jobs
            .set_progress(job_id, 2.0, "starting warm WSL CUDA worker".to_string());
        let runner_path = self.workers_dir.join("wsl_cuda_runner.py");
        let script = fs::read_to_string(&runner_path)
            .with_context(|| format!("missing {}", runner_path.display()))?;

        let mut up = ssh_command(
            host,
            8,
            "mkdir -p /tmp/mira-warm && cat > /tmp/mira-warm/runner.py",
        )
        .stdin(Stdio::piped())
        .spawn()?;
        if let Some(mut stdin) = up.stdin.take() {
            stdin.write_all(script.as_bytes()).await?;
            stdin.shutdown().await?;
        }
        let up_out = up.wait_with_output().await?;
        if !up_out.status.success() {
            return Err(anyhow!("failed to upload warm CUDA runner"));
        }

        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let hf_endpoint = cfg
            .hf_endpoint
            .clone()
            .unwrap_or_else(|| "https://hf-mirror.com".to_string());
        let idle_ttl = parse_duration_secs(cfg.idle_ttl.as_deref().unwrap_or("3m"), 180).max(30);
        let uv_expr = Self::uv_bin_expr(cfg);
        let prefer_ms = if hf_endpoint.contains("hf-mirror") {
            "1"
        } else {
            "0"
        };
        let uv_idx = if hf_endpoint.contains("hf-mirror") {
            "export UV_DEFAULT_INDEX='https://pypi.tuna.tsinghua.edu.cn/simple';"
        } else {
            ""
        };

        let start_cmd = format!(
            "export PATH=\"$HOME/.local/bin:/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH\"; \
             CACHE_ROOT={cache_dir}; case \"$CACHE_ROOT\" in \"~\") CACHE_ROOT=\"$HOME\";; \"~/\"*) CACHE_ROOT=\"$HOME/${{CACHE_ROOT#~/}}\";; esac; \
             export MIRA_MODEL_CACHE=\"$CACHE_ROOT\"; \
             export HF_HOME=\"$CACHE_ROOT/hf\"; \
             export MODELSCOPE_CACHE=\"$CACHE_ROOT/modelscope\"; \
             export UV_CACHE_DIR=\"$CACHE_ROOT/uv\"; \
             export HF_ENDPOINT={hf_ep}; \
             export MIRA_PREFER_MODELSCOPE={prefer_ms}; \
             {uv_idx} \
             export PYTHONUNBUFFERED=1; \
             mkdir -p \"$HF_HOME\" \"$MODELSCOPE_CACHE\" \"$UV_CACHE_DIR\" /tmp/mira-warm; \
             UV_BIN=$({uv_expr}); \
             nohup setsid bash -c 'echo $$ > /tmp/mira-warm/pgid; exec \"$@\"' _ \
               \"$UV_BIN\" run --script /tmp/mira-warm/runner.py --serve --port {WSL_WARM_PORT} --idle-ttl {idle_ttl} \
               >/tmp/mira-warm/worker.log 2>&1 </dev/null &",
            cache_dir = shell_quote(&cache_dir),
            hf_ep = shell_quote(&hf_endpoint),
        );

        let _ = ssh_command(host, 8, &start_cmd).output().await?;

        // Wait up to 180s for uv/torchao install & server boot (cancel-aware)
        let deadline = Instant::now() + Duration::from_secs(180);
        while Instant::now() < deadline {
            if *cancel_rx.borrow() {
                let _ = self.unload_warm_worker().await;
                return Err(anyhow!("cancelled by user"));
            }
            tokio::select! {
                hc = ssh_command(host, 4, &health_cmd).output() => {
                    if let Ok(o) = hc
                        && o.status.success()
                    {
                        self.jobs.push_log(
                            job_id,
                            format!("[mira-wsl] warm CUDA worker ready (idle_ttl={idle_ttl}s)"),
                        );
                        return Ok(());
                    }
                }
                _ = cancel_rx.changed() => {
                    let _ = self.unload_warm_worker().await;
                    return Err(anyhow!("cancelled by user"));
                }
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                _ = cancel_rx.changed() => {
                    let _ = self.unload_warm_worker().await;
                    return Err(anyhow!("cancelled by user"));
                }
            }
        }
        Err(anyhow!(
            "timed out waiting for warm WSL CUDA worker to boot"
        ))
    }

    async fn execute_warm_media(
        self: Arc<Self>,
        job_id: String,
        modality: String,
        model_label: String,
        mut payload: serde_json::Value,
        timeout_secs: u64,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        let Ok((node_name, cfg, host)) = self.require_cfg() else {
            self.jobs.finish_job(
                &job_id,
                "failed",
                Vec::new(),
                Some("WSL disabled".to_string()),
            );
            return;
        };

        if self.gpu_lock.try_lock().is_err() {
            self.jobs
                .set_status(&job_id, "queued", "queued for WSL GPU slot".to_string());
        }
        let _gpu_guard = tokio::select! {
            g = self.gpu_lock.lock() => g,
            _ = cancel_rx.changed() => {
                self.jobs.finish_job(
                    &job_id,
                    "cancelled",
                    Vec::new(),
                    Some("cancelled while queued".to_string()),
                );
                return;
            }
        };
        self.cancel_pending_idle_probes();
        self.jobs
            .set_status(&job_id, "running", "preparing warm WSL worker".to_string());
        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let local_out_dir = self.outputs_dir.join(&job_id);
        if let Err(err) = fs::create_dir_all(&local_out_dir) {
            self.jobs
                .finish_job(&job_id, "failed", Vec::new(), Some(err.to_string()));
            return;
        }

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: modality.clone(),
                node: node_name.clone(),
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
                summary: Some(format!("warm-wsl {modality}")),
                error: None,
            })
            .await;

        self.ensure_remote_disk_space(Some(&job_id), &cfg, &host, WSL_MIN_FREE_DISK_GB)
            .await;

        if let Err(err) = self
            .ensure_warm_worker(&job_id, &cfg, &host, &mut cancel_rx)
            .await
        {
            let status = if *cancel_rx.borrow() || err.to_string().contains("cancelled") {
                "cancelled"
            } else {
                "failed"
            };
            self.jobs
                .finish_job(&job_id, status, Vec::new(), Some(err.to_string()));
            return;
        }

        let remote_out = format!("/tmp/mira-jobs/{job_id}/out");
        payload["out_dir"] = serde_json::Value::String(remote_out.clone());
        let body_json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());

        // Start 2s nvidia-smi telemetry poller
        let poller = self.start_gpu_poller(job_id.clone());

        let remote_call = format!(
            "mkdir -p {remote_out} && curl -fsS -N --no-buffer -X POST http://127.0.0.1:{WSL_WARM_PORT}/run -H 'Content-Type: application/json' --data-binary @-"
        );
        let mut child = match ssh_command(&host, 8, &remote_call)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(err) => {
                let _ = poller.stop().await;
                self.jobs
                    .finish_job(&job_id, "failed", Vec::new(), Some(err.to_string()));
                return;
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(body_json.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }

        let done_ok = Arc::new(tokio::sync::Mutex::new(false));
        let downloaded_new = Arc::new(tokio::sync::Mutex::new(false));
        let run_err = Arc::new(tokio::sync::Mutex::new(None::<String>));

        let stdout = child.stdout.take();
        let j_out = Arc::clone(&self.jobs);
        let id_out = job_id.clone();
        let d_ok = Arc::clone(&done_ok);
        let dl_new = Arc::clone(&downloaded_new);
        let r_err = Arc::clone(&run_err);
        let t_out = tokio::spawn(async move {
            if let Some(s) = stdout {
                let mut lines = BufReader::new(s).lines();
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
                        j_out.set_progress(&id_out, pct, phase);
                    } else if let Some(rest) = line.strip_prefix("MIRA_DONE ") {
                        *d_ok.lock().await = true;
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                            && val.get("downloaded_new").and_then(|v| v.as_bool()) == Some(true)
                        {
                            *dl_new.lock().await = true;
                        }
                    } else if let Some(rest) = line.strip_prefix("MIRA_ERROR ") {
                        *r_err.lock().await = Some(rest.to_string());
                    }
                    j_out.push_log(&id_out, line);
                }
            }
        });

        let mut cancelled = false;
        let mut timed_out = false;
        let _exit_status = tokio::select! {
            st = child.wait() => st.ok(),
            _ = cancel_rx.changed() => {
                cancelled = true;
                let _ = child.kill().await;
                // On user cancel, kill warm worker so GPU stops immediately
                let _ = self.unload_warm_worker().await;
                None
            }
            _ = tokio::time::sleep(Duration::from_secs(timeout_secs)) => {
                timed_out = true;
                let _ = child.kill().await;
                let _ = self.unload_warm_worker().await;
                None
            }
        };

        let _ = t_out.await;
        let (pk, avg_pw) = poller.stop().await;

        let succeeded = !cancelled && !timed_out && *done_ok.lock().await;
        let mut artifacts = Vec::new();
        if succeeded {
            if let Err(err) = stream_remote_artifacts(&host, &remote_out, &local_out_dir).await {
                warn!(job_id, %err, "streaming remote warm artifacts failed");
            }
            if let Ok(entries) = fs::read_dir(&local_out_dir) {
                let mut names: Vec<String> = entries
                    .filter_map(|e| e.ok())
                    .filter(|e| e.path().is_file())
                    .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
                    .collect();
                names.sort();
                artifacts = names
                    .into_iter()
                    .map(|n| format!("/api/artifacts/{job_id}/{n}"))
                    .collect();
            }
        }

        // Clean only temp job dir (keep warm worker hot until idle_ttl!)
        let _ = ssh_command(&host, 5, &format!("rm -rf /tmp/mira-jobs/{job_id}"))
            .output()
            .await;

        // Only run LRU cache prune when a new model was actually downloaded
        if *downloaded_new.lock().await && cfg.model_cache_max_gb.unwrap_or(0) > 0 {
            let _ = self.inspect_cache(true).await;
        }
        let post_snap = self.probe_gpu(None).await;
        self.arm_post_idle_probe_if_warm(&post_snap, cfg.idle_ttl.as_deref(), 180, 30);

        let elapsed = started.elapsed().as_secs_f64();
        let err_msg = if cancelled {
            Some("cancelled by user".to_string())
        } else if timed_out {
            Some(format!("timed out after {timeout_secs}s"))
        } else if !succeeded {
            r_err_clone(&run_err)
                .await
                .or_else(|| Some("remote warm worker failed".to_string()))
        } else {
            None
        };
        let final_status = if cancelled {
            "cancelled"
        } else if succeeded {
            "succeeded"
        } else {
            "failed"
        };

        info!(
            job_id,
            modality,
            status = final_status,
            elapsed_s = elapsed,
            peak_vram_mb = pk,
            "WSL warm media job finished"
        );
        self.jobs
            .finish_job(&job_id, final_status, artifacts.clone(), err_msg.clone());
        let primary_art = artifacts
            .iter()
            .find(|a| a.ends_with(".png") || a.ends_with(".mp4") || a.ends_with(".wav"))
            .cloned()
            .or_else(|| artifacts.first().cloned());

        self.ledger
            .record_job(JobRecord {
                id: job_id,
                modality,
                node: node_name,
                model: model_label,
                status: final_status.to_string(),
                created_at,
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some((elapsed * 1000.0) as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: if pk > 0.0 { Some(pk) } else { None },
                avg_power_w: avg_pw,
                gpu_seconds: Some((elapsed * 100.0).round() / 100.0),
                estimated_cu: None,
                artifact_path: primary_art,
                summary: Some("warm-wsl".to_string()),
                error: err_msg,
            })
            .await;
    }

    /// Spawn an arbitrary Agent-authored PEP 723 Python workflow on WSL with full isolation.
    pub fn spawn_workflow_job(self: &Arc<Self>, req: WorkflowRunRequest) -> Result<String> {
        let (node_id, _, _) = self.require_cfg()?;
        let job_id = format!("wf-{}", &Uuid::new_v4().to_string()[..8]);
        let model_label = req.model.clone().unwrap_or_else(|| req.name.clone());
        let cancel_rx =
            self.jobs
                .create_job(job_id.clone(), req.modality.clone(), node_id, model_label);

        let runner = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            runner
                .execute_workflow_inner(jid, req, cancel_rx, true, false)
                .await;
        });
        Ok(job_id)
    }

    async fn execute_workflow_inner(
        self: Arc<Self>,
        job_id: String,
        req: WorkflowRunRequest,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
        unload_before: bool,
        use_system_python: bool,
    ) {
        let Ok((node_name, cfg, host)) = self.require_cfg() else {
            self.jobs.finish_job(
                &job_id,
                "failed",
                Vec::new(),
                Some("WSL node disabled".to_string()),
            );
            return;
        };

        if self.gpu_lock.try_lock().is_err() {
            self.jobs
                .set_status(&job_id, "queued", "queued for WSL GPU slot".to_string());
        } else {
            self.jobs
                .set_progress(&job_id, 1.0, "acquiring WSL GPU slot".to_string());
        }
        let _gpu_guard = tokio::select! {
            g = self.gpu_lock.lock() => g,
            _ = cancel_rx.changed() => {
                self.jobs.finish_job(
                    &job_id,
                    "cancelled",
                    Vec::new(),
                    Some("cancelled while queued".to_string()),
                );
                return;
            }
        };
        self.cancel_pending_idle_probes();
        self.jobs
            .set_status(&job_id, "running", "syncing workflow to WSL".to_string());

        // Free warm worker VRAM before running an arbitrary custom GPU workflow
        if unload_before {
            let _ = self.unload_warm_worker().await;
        }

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
                node: node_name.clone(),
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
                node: node_name.clone(),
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

        self.jobs
            .set_progress(&job_id, 3.0, "syncing workflow to WSL".to_string());
        let setup_cmd = format!("mkdir -p {remote_out} && cat > {remote_dir}/workflow.py");
        let upload_res = async {
            let mut ssh = ssh_command(&host, 8, &setup_cmd)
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
            let (allowed_outputs, allowed_voices) = {
                let guard = self.config.read().unwrap();
                (
                    expand_tilde(&guard.storage.outputs_dir),
                    expand_tilde(&guard.storage.voices_dir),
                )
            };
            for input in &req.input_files {
                let bytes = if let Some(ref raw) = input.inline_bytes {
                    raw.clone()
                } else if let Some(ref b64) = input.content_base64 {
                    decode_workflow_base64(b64)?
                } else {
                    let safe_path = resolve_sandboxed_input_path(
                        &input.path,
                        &allowed_outputs,
                        &allowed_voices,
                    )?;
                    fs::read(&safe_path).with_context(|| {
                        format!("failed to read input file {}", safe_path.display())
                    })?
                };
                let safe_name = sanitize_remote_filename(&input.name)?;
                let remote_target = format!("{remote_dir}/{safe_name}");
                let mut fssh =
                    ssh_command(&host, 8, &format!("cat > {}", shell_quote(&remote_target)))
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

        let poller = self.start_gpu_poller(job_id.clone());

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
        let exec_invocation = if use_system_python {
            format!(
                "setsid -w bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ python3 {remote_dir}/workflow.py {escaped_args}"
            )
        } else {
            format!(
                "UV_BIN=$({uv_expr}); setsid -w bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ \"$UV_BIN\" run --script {remote_dir}/workflow.py {escaped_args}"
            )
        };
        let remote_exec = format!(
            "set -euo pipefail; \
             export PATH=\"$HOME/.local/bin:/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH\"; \
             CACHE_ROOT={cache_dir}; case \"$CACHE_ROOT\" in \"~\") CACHE_ROOT=\"$HOME\";; \"~/\"*) CACHE_ROOT=\"$HOME/${{CACHE_ROOT#~/}}\";; esac; \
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
             cd {remote_dir}; \
             {exec_invocation}",
            cache_dir = shell_quote(&cache_dir),
            hf_ep = shell_quote(&hf_endpoint),
        );

        let mut child = match ssh_command(&host, 8, &remote_exec)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(err) => {
                let _ = poller.stop().await;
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
            _ = cancel_rx.changed() => { cancelled = true; let _ = child.kill().await; None }
            _ = tokio::time::sleep(timeout) => { timed_out = true; let _ = child.kill().await; None }
        };

        let kill_cmd = format!(
            "if [ -f {remote_pid} ]; then PGID=$(cat {remote_pid}); kill -TERM -$PGID 2>/dev/null || true; sleep 1; kill -KILL -$PGID 2>/dev/null || true; fi"
        );
        let _ = ssh_command(&host, 5, &kill_cmd).output().await;

        let _ = stdout_task.await;
        let _ = stderr_task.await;
        let (pk, avg_pw) = poller.stop().await;
        let post_snap = self.probe_gpu(None).await;
        self.arm_post_idle_probe_if_warm(&post_snap, cfg.idle_ttl.as_deref(), 300, 60);

        let mut artifacts: Vec<String> = Vec::new();
        if !cancelled && !timed_out && exit_status.is_some_and(|s| s.success()) {
            if let Err(err) = stream_remote_artifacts(&host, &remote_out, &local_out_dir).await {
                warn!(job_id, %err, "streaming remote workflow artifacts failed");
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

        let _ = ssh_command(&host, 5, &format!("rm -rf {remote_dir}"))
            .output()
            .await;

        let elapsed = started.elapsed().as_secs_f64();
        let duration_ms = (elapsed * 1000.0) as i64;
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

        let primary_art = artifacts
            .iter()
            .find(|a| {
                a.ends_with(".png")
                    || a.ends_with(".jpg")
                    || a.ends_with(".mp4")
                    || a.ends_with(".wav")
            })
            .cloned()
            .or_else(|| artifacts.first().cloned());

        self.jobs
            .finish_job(&job_id, final_status, artifacts.clone(), err_msg.clone());
        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: req.modality.clone(),
                node: node_name.clone(),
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
                artifact_path: primary_art,
                summary: Some(req.name.clone()),
                error: err_msg,
            })
            .await;
        self.ledger
            .record_workflow(WorkflowRecord {
                id: wf_id,
                job_id,
                name: req.name,
                node: node_name,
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
        let node_name = self
            .active_node()
            .map(|(id, _)| id)
            .unwrap_or_else(|| "wsl_cuda".to_string());
        self.ledger
            .record_job(JobRecord {
                id: job_id.to_string(),
                modality: req.modality.clone(),
                node: node_name.clone(),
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
                node: node_name,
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

async fn r_err_clone(err: &Arc<tokio::sync::Mutex<Option<String>>>) -> Option<String> {
    err.lock().await.clone()
}

pub fn shell_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "'\"'\"'"))
}

pub(crate) fn sanitize_remote_filename(raw: &str) -> Result<String> {
    let base = PathBuf::from(raw.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    if base.is_empty() || base.len() > 128 {
        return Err(anyhow!("invalid workflow input filename '{raw}'"));
    }
    if base.starts_with('.') || base.starts_with('-') {
        return Err(anyhow!(
            "workflow input filename '{raw}' must not start with '.' or '-'"
        ));
    }
    if !base
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(anyhow!(
            "workflow input filename '{raw}' contains forbidden characters"
        ));
    }
    Ok(base)
}

pub(crate) fn resolve_sandboxed_input_path(
    raw: &str,
    outputs_dir: &std::path::Path,
    voices_dir: &std::path::Path,
) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("workflow input path must not be empty"));
    }
    let candidate = expand_tilde(trimmed);
    let canon = fs::canonicalize(&candidate)
        .with_context(|| format!("workflow input path not found: {trimmed}"))?;
    let allowed = [outputs_dir, voices_dir]
        .into_iter()
        .filter_map(|dir| fs::canonicalize(dir).ok())
        .any(|root| canon.starts_with(&root));
    if !allowed {
        return Err(anyhow!(
            "workflow input path '{trimmed}' is outside Mira's allowed outputs/voices directories"
        ));
    }
    if !canon.is_file() {
        return Err(anyhow!("workflow input path '{trimmed}' is not a file"));
    }
    Ok(canon)
}

fn decode_workflow_base64(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = trimmed
        .split_once(";base64,")
        .map(|(_, b)| b)
        .unwrap_or(trimmed);
    let mut out = Vec::with_capacity(payload.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    for b in payload.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val: u32 = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(anyhow!("invalid base64 byte in workflow input")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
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

    #[test]
    fn detects_wsl_h3_and_sulphur_models() {
        assert!(is_wsl_h3_model("wsl/minimax-h3-image"));
        assert!(is_wsl_h3_model("wsl/minimax-h3-video"));
        assert!(is_wsl_h3_model("wsl/sulphur-3"));
        assert!(!is_wsl_h3_model("Tongyi-MAI/Z-Image-Turbo"));
        assert!(!is_wsl_h3_model("Wan-AI/Wan2.2-TI2V-5B-Diffusers"));
    }

    #[test]
    fn resolves_model_specific_wsl_defaults_without_overriding_explicit_args() {
        assert_eq!(resolve_wsl_image_defaults("wsl/minimax-h3-image", None), 6);
        assert_eq!(
            resolve_wsl_image_defaults("wsl/minimax-h3-image", Some(10)),
            10
        );
        assert_eq!(
            resolve_wsl_image_defaults("Tongyi-MAI/Z-Image-Turbo", None),
            8
        );
        assert_eq!(
            resolve_wsl_video_defaults("wsl/minimax-h3-video", None, None, None, None),
            (832, 480, 73, 8)
        );
        assert_eq!(
            resolve_wsl_video_defaults(
                "wsl/minimax-h3-video",
                Some(960),
                Some(544),
                Some(90),
                Some(12)
            ),
            (960, 544, 90, 12)
        );
        assert_eq!(
            resolve_wsl_video_defaults("wsl/minimax-h3-ref2v", None, None, None, None),
            (832, 480, 73, 4)
        );
        assert_eq!(
            resolve_wsl_video_defaults("Wan-AI/Wan2.2-TI2V-5B-Diffusers", None, None, None, None),
            (1280, 704, 49, 40)
        );
    }

    #[test]
    fn computes_post_idle_probe_delay_with_floor_and_grace() {
        assert_eq!(post_idle_probe_delay_secs(Some("10m"), 300, 60), 615);
        assert_eq!(post_idle_probe_delay_secs(Some("10s"), 300, 60), 75);
        assert_eq!(post_idle_probe_delay_secs(None, 180, 30), 195);
        assert_eq!(post_idle_probe_delay_secs(Some(""), 300, 60), 315);
    }

    #[test]
    fn enforces_workflow_input_filename_and_sandbox_boundaries() {
        assert_eq!(
            sanitize_remote_filename("frame_01.png").unwrap(),
            "frame_01.png"
        );
        assert!(sanitize_remote_filename("foo;id").is_err());
        assert!(sanitize_remote_filename(".hidden").is_err());
        assert!(sanitize_remote_filename("-opt").is_err());

        let root = std::env::temp_dir().join(format!("mira-wsl-sandbox-{}", Uuid::new_v4()));
        let out_dir = root.join("outputs");
        let voices_dir = root.join("voices");
        let secret_dir = root.join("secrets");
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&voices_dir).unwrap();
        fs::create_dir_all(&secret_dir).unwrap();

        let ok_file = out_dir.join("ok.png");
        let secret_file = secret_dir.join("id_ed25519");
        fs::write(&ok_file, b"png").unwrap();
        fs::write(&secret_file, b"PRIVATE").unwrap();

        assert!(
            resolve_sandboxed_input_path(ok_file.to_str().unwrap(), &out_dir, &voices_dir).is_ok()
        );
        assert!(
            resolve_sandboxed_input_path(secret_file.to_str().unwrap(), &out_dir, &voices_dir)
                .is_err()
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ssh_base_args_enables_controlmaster_and_option_separator() {
        let args = ssh_base_args("my-wsl-gpu", 7);
        assert!(args.windows(2).any(|w| w == ["-o", "BatchMode=yes"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ConnectTimeout=7"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ControlMaster=auto"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ControlPersist=120"]));
        assert!(
            args.iter().any(|a| {
                a.starts_with("ControlPath=") && a.ends_with("/.cache/mira/ssh-ctrl-%C")
            })
        );
        assert_eq!(&args[args.len() - 2..], &["--", "my-wsl-gpu"]);
    }

    #[test]
    fn parses_df_available_gb_output() {
        assert_eq!(parse_df_avail_gb("142\n"), Some(142));
        assert_eq!(parse_df_avail_gb("15G\n"), Some(15));
        assert_eq!(parse_df_avail_gb(""), None);
    }
}
