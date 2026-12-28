use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::{MiraConfig, NodeConfig, expand_tilde, parse_duration_secs};
use crate::jobs::{JobRegistry, JobTaskGuard};
use crate::ledger::{JobRecord, Ledger, RemoteFetchHandle, WorkflowRecord, validate_safe_job_id};
use crate::telemetry::{TelemetryHub, WslGpuTelemetry};

use super::cache::{WSL_MIN_FREE_DISK_GB, WslCacheReport};
use super::ssh::{
    decode_workflow_base64, nvidia_smi_expr_for, parse_nvidia_smi_csv,
    resolve_sandboxed_input_path, sanitize_remote_filename, shell_quote, ssh_command,
    stream_remote_artifacts, upload_files_batch, uv_bin_expr_for,
};

const WSL_WARM_PORT: u16 = 18091;
const WSL_COMFY_H3_PORT: u16 = 18189;
const WSL_POST_IDLE_PROBE_GRACE_SECS: u64 = 15;
const WSL_WARM_VRAM_THRESHOLD_MB: f64 = 1024.0;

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

pub(crate) fn effective_idle_ttl_secs(cfg: &NodeConfig, default_secs: u64, min_secs: u64) -> u64 {
    let raw = cfg.idle_ttl.as_deref().map(str::trim).unwrap_or("");
    let ttl = if raw.is_empty() {
        default_secs
    } else {
        parse_duration_secs(raw, default_secs)
    };
    ttl.max(min_secs)
}

pub(crate) fn build_gpu_stream_remote_cmd(cfg: &NodeConfig) -> String {
    let nvsmi_resolve = nvidia_smi_expr_for(cfg);
    format!(
        "NVSMI=$({nvsmi_resolve}); [ -n \"$NVSMI\" ] && exec \"$NVSMI\" --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits -l 2"
    )
}

/// Soft-release VRAM held by ComfyUI (:18189) via `POST /free` while keeping the Python/CUDA
/// runtime warm until its idle TTL; polls `/system_stats` briefly (up to ~3s) so diffusers does not
/// race ComfyUI's asynchronous model-free flag, and falls back to process kill if `/free` fails.
pub(crate) fn build_soft_release_comfy_cmd() -> String {
    format!(
        "if curl -fsS --max-time 2 http://127.0.0.1:{WSL_COMFY_H3_PORT}/system_stats >/dev/null 2>&1; then \
           if curl -fsS --max-time 10 -X POST http://127.0.0.1:{WSL_COMFY_H3_PORT}/free \
             -H 'Content-Type: application/json' \
             -d '{{\"unload_models\":true,\"free_memory\":true}}' >/dev/null 2>&1; then \
             for _i in 1 2 3 4 5 6 7 8 9 10 11 12; do \
               curl -fsS --max-time 2 http://127.0.0.1:{WSL_COMFY_H3_PORT}/system_stats \
                 | python3 -c 'import json,sys; d=json.load(sys.stdin); devs=d.get(\"devices\") or []; sys.exit(0 if (not devs or devs[0].get(\"torch_vram_total\",0)<=536870912 or (devs[0].get(\"vram_total\",0)>0 and devs[0].get(\"vram_free\",0)>=devs[0].get(\"vram_total\",0)*0.70)) else 1)' >/dev/null 2>&1 && break; \
               sleep 0.25; \
             done || true; \
           else \
             if [ -f /tmp/mira-comfy-h3/pgid ]; then PGID=$(cat /tmp/mira-comfy-h3/pgid); kill -TERM -$PGID 2>/dev/null || true; sleep 0.4; kill -KILL -$PGID 2>/dev/null || true; rm -f /tmp/mira-comfy-h3/pgid; fi; \
           fi; \
         fi"
    )
}

/// Single-round-trip preflight for warm diffusers jobs: soft-release ComfyUI VRAM (if running)
/// and check whether `:18091` is already warm and healthy.
pub(crate) fn build_warm_preflight_cmd() -> String {
    format!(
        "{}; curl -fsS --max-time 2 http://127.0.0.1:{WSL_WARM_PORT}/health",
        build_soft_release_comfy_cmd()
    )
}

pub(crate) fn handle_wsl_worker_line(
    jobs: &JobRegistry,
    job_id: &str,
    line: &str,
    last_step: &mut Option<u32>,
    last_total: &mut Option<u32>,
) -> Option<serde_json::Value> {
    if let Some((data_url, step, total)) =
        crate::jobs::parse_mira_preview_line(line, *last_step, *last_total)
    {
        jobs.emit_preview(job_id, data_url, step, total);
        return None;
    }
    if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
    {
        if let Some(s) = val.get("step").and_then(|v| v.as_u64()) {
            *last_step = Some(s as u32);
        }
        if let Some(t) = val.get("total").and_then(|v| v.as_u64()) {
            *last_total = Some(t as u32);
        }
        let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let phase = val
            .get("phase")
            .and_then(|v| v.as_str())
            .unwrap_or("running")
            .to_string();
        jobs.set_progress(job_id, pct, phase);
        jobs.push_log(job_id, line.to_string());
        return Some(val);
    }
    jobs.push_log(job_id, line.to_string());
    None
}

pub fn is_wsl_h3_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("wsl/minimax-h3")
        || lower.starts_with("wsl/sulphur")
        || lower.contains("minimax-h3")
        || lower.contains("sulphur-3")
        || lower.contains("sulphur3")
}

pub fn is_wsl_qwen_image_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.starts_with("wsl/noctq")
        || lower.contains("noctq")
        || lower.contains("noct-q")
        || lower.contains("qwen-image-2.1")
        || lower.contains("qwen_image_2.1")
}

pub fn is_wsl_comfy_image_model(model: &str) -> bool {
    is_wsl_h3_model(model) || is_wsl_qwen_image_model(model)
}

pub fn is_ref2v_model(model: &str) -> bool {
    let low = model.trim().to_ascii_lowercase();
    low.contains("ref2v") || low.contains("r2v")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub job_id: String,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub role: Option<String>, // "image" (default) | "last_frame"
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
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    /// Explicitly preserve requested width/height even for single-reference 1024x1024 edits.
    #[serde(default)]
    pub explicit_size: Option<bool>,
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
    pub loras: Vec<super::loras::LoraSpec>,
    #[serde(default)]
    pub compare_group: Option<String>,
    #[serde(default)]
    pub character: Option<String>,
    #[serde(default)]
    pub characters: Vec<String>,
    #[serde(default)]
    pub input_image_base64: Option<String>,
    #[serde(default)]
    pub input_images_base64: Vec<String>,
    #[serde(default)]
    pub ref_artifacts: Vec<ArtifactRef>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub encoder: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub sync: Option<bool>,
}

impl ImageGenRequest {
    pub fn effective_explicit_size(&self) -> bool {
        self.explicit_size
            .unwrap_or_else(|| self.width.is_some() || self.height.is_some())
    }

    pub fn resolved_dimensions(&self) -> (u32, u32) {
        (
            self.width.filter(|&v| v > 0).unwrap_or(1024),
            self.height.filter(|&v| v > 0).unwrap_or(1024),
        )
    }

    /// Count unique non-empty reference images supplied via `input_image_base64` / `input_images_base64`.
    pub fn reference_image_count(&self) -> usize {
        let mut refs: Vec<&str> = Vec::new();
        if let Some(ref primary) = self.input_image_base64 {
            let trimmed = primary.trim();
            if !trimmed.is_empty() {
                refs.push(trimmed);
            }
        }
        for r in &self.input_images_base64 {
            let trimmed = r.trim();
            if !trimmed.is_empty() && !refs.contains(&trimmed) {
                refs.push(trimmed);
            }
        }
        refs.len()
    }

    pub fn has_reference_images(&self) -> bool {
        self.reference_image_count() > 0
    }

    pub fn has_lora(&self) -> bool {
        self.lora.as_deref().is_some_and(|s| !s.trim().is_empty())
            || self.loras.iter().any(|l| !l.name.trim().is_empty())
    }

    pub fn has_negative_prompt(&self) -> bool {
        self.negative_prompt
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn has_explicit_encoder(&self) -> bool {
        self.encoder
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    }

    /// Inspect requested steps and reference image dimensions for consistency warnings.
    pub fn collect_guardrail_warnings(
        &self,
        resolved_model: &str,
        resolved_steps: u32,
    ) -> Vec<String> {
        let mut warnings = Vec::new();
        if let Some(w) =
            crate::characters::check_distilled_image_steps_warning(resolved_model, resolved_steps)
        {
            warnings.push(w);
        }
        let mut refs: Vec<&str> = Vec::new();
        if !self.input_images_base64.is_empty() {
            for r in &self.input_images_base64 {
                if !r.trim().is_empty() {
                    refs.push(r.as_str());
                }
            }
        }
        if let Some(ref primary) = self.input_image_base64 {
            let trimmed = primary.trim();
            if !trimmed.is_empty() && !refs.iter().any(|r| r.trim() == trimmed) {
                refs.insert(0, primary.as_str());
            }
        }
        for (idx, b64) in refs.iter().enumerate() {
            if let Some(dims) = crate::characters::inspect_base64_image_dimensions(b64)
                && let Some(w) = crate::characters::check_ref_resolution_warning(
                    &format!("reference image #{}", idx + 1),
                    dims,
                )
            {
                warnings.push(w);
            }
        }
        warnings
    }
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
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub guidance: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default)]
    pub lora_scale: Option<f32>,
    #[serde(default)]
    pub loras: Vec<super::loras::LoraSpec>,
    #[serde(default)]
    pub compare_group: Option<String>,
    #[serde(default)]
    pub character: Option<String>,
    #[serde(default)]
    pub characters: Vec<String>,
    #[serde(default)]
    pub input_image_base64: Option<String>,
    #[serde(default)]
    pub input_images_base64: Vec<String>,
    #[serde(default)]
    pub ref_artifacts: Vec<ArtifactRef>,
    #[serde(default)]
    pub input_audio_base64: Option<String>,
    #[serde(default)]
    pub encoder: Option<String>,
}

impl VideoGenRequest {
    pub fn resolved_fps(&self) -> u32 {
        self.fps.filter(|&v| v > 0).unwrap_or(24)
    }

    pub fn resolved_guidance(&self) -> f32 {
        self.guidance.filter(|v| v.is_finite()).unwrap_or(5.0)
    }

    pub fn resolved_lora_scale(&self) -> f32 {
        self.lora_scale.filter(|v| v.is_finite()).unwrap_or(1.0)
    }

    /// Count unique non-empty reference images supplied via `input_image_base64` / `input_images_base64`.
    pub fn reference_image_count(&self) -> usize {
        let mut refs: Vec<&str> = Vec::new();
        if let Some(ref primary) = self.input_image_base64 {
            let trimmed = primary.trim();
            if !trimmed.is_empty() {
                refs.push(trimmed);
            }
        }
        for r in &self.input_images_base64 {
            let trimmed = r.trim();
            if !trimmed.is_empty() && !refs.contains(&trimmed) {
                refs.push(trimmed);
            }
        }
        refs.len()
    }

    pub fn has_reference_images(&self) -> bool {
        self.reference_image_count() > 0
    }

    pub fn has_input_audio(&self) -> bool {
        self.input_audio_base64
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn has_lora(&self) -> bool {
        self.lora.as_deref().is_some_and(|s| !s.trim().is_empty())
            || self.loras.iter().any(|l| !l.name.trim().is_empty())
    }

    pub fn has_negative_prompt(&self) -> bool {
        self.negative_prompt
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn has_explicit_encoder(&self) -> bool {
        self.encoder
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    }

    pub fn has_explicit_non_default_fps(&self) -> bool {
        self.fps.is_some_and(|v| v > 0 && v != 24)
    }

    pub fn has_explicit_non_default_guidance(&self) -> bool {
        self.guidance
            .is_some_and(|v| v.is_finite() && (v - 5.0).abs() > 1e-4)
    }
}

pub(crate) fn resolve_wsl_image_defaults(model: &str, steps: Option<u32>) -> u32 {
    if let Some(s) = steps
        && s > 0
    {
        return s;
    }
    if is_wsl_qwen_image_model(model) {
        25
    } else if is_wsl_h3_model(model) {
        6
    } else {
        8
    }
}

pub(crate) fn resolve_wsl_video_defaults(
    model: &str,
    width: Option<u32>,
    height: Option<u32>,
    num_frames: Option<u32>,
    steps: Option<u32>,
) -> (u32, u32, u32, u32) {
    let h3 = is_wsl_h3_model(model);
    let is_ref2v = is_ref2v_model(model);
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
    pub node: Option<String>,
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

#[derive(Debug)]
pub enum WslRemoteFetchError {
    Expired(String),
    Transient(anyhow::Error),
}

#[derive(Default)]
struct NodeLocks {
    gpu: Arc<AsyncMutex<()>>,
    cache: Arc<AsyncMutex<()>>,
}

pub struct WslRunner {
    pub(crate) config: Arc<RwLock<MiraConfig>>,
    workers_dir: PathBuf,
    outputs_dir: PathBuf,
    pub(crate) jobs: Arc<JobRegistry>,
    pub(crate) ledger: Arc<Ledger>,
    telemetry: Arc<TelemetryHub>,
    node_locks: parking_lot::Mutex<HashMap<String, NodeLocks>>,
    /// Per-node post-idle probe generation counters.
    idle_probe_gens: parking_lot::Mutex<HashMap<String, Arc<AtomicU64>>>,
    cached_reports: RwLock<HashMap<String, WslCacheReport>>,
}

const REMOTE_REF_MAX_EDGE: u32 = 1536;
const REMOTE_REF_MIN_SHORT_PRESERVE: u32 = 768;
const REMOTE_REF_HARD_MAX_EDGE: u32 = 2048;
const REMOTE_REF_MAX_BYTES: usize = 1_500_000;

/// Compute the target long-edge cap for an oversized remote reference image while keeping
/// the short edge `>= 768px` whenever the original short edge was `>= 768px` (up to 2048px).
fn compute_remote_ref_max_edge(w: u32, h: u32) -> Option<u32> {
    if w == 0 || h == 0 {
        return None;
    }
    let long_side = w.max(h);
    let short_side = w.min(h);
    let mut effective_max = REMOTE_REF_MAX_EDGE;
    if short_side >= REMOTE_REF_MIN_SHORT_PRESERVE {
        let needed_for_short =
            (REMOTE_REF_MIN_SHORT_PRESERVE as u64 * long_side as u64).div_ceil(short_side as u64);
        effective_max =
            (needed_for_short as u32).clamp(REMOTE_REF_MAX_EDGE, REMOTE_REF_HARD_MAX_EDGE);
    }
    if long_side > effective_max {
        Some(effective_max)
    } else {
        None
    }
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn transcode_ref_image_to_jpeg(bytes: &[u8], max_edge: Option<u32>) -> Option<Vec<u8>> {
    let dir =
        std::env::temp_dir().join(format!("mira-ref-opt-{}", &Uuid::new_v4().to_string()[..8]));
    fs::create_dir_all(&dir).ok()?;
    let _guard = TempDirGuard(dir.clone());

    let in_ext = if bytes.len() >= 3 && bytes[..3] == [0xFF, 0xD8, 0xFF] {
        "jpg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else {
        "png"
    };
    let in_path = dir.join(format!("in.{in_ext}"));
    let out_path = dir.join("out.jpg");
    fs::write(&in_path, bytes).ok()?;

    let ok = if cfg!(target_os = "macos") {
        let mut cmd = std::process::Command::new("/usr/bin/sips");
        if let Some(edge) = max_edge {
            cmd.args(["-Z", &edge.to_string()]);
        }
        cmd.args([
            "-s",
            "format",
            "jpeg",
            "-s",
            "formatOptions",
            "92",
            in_path.to_str()?,
            "--out",
            out_path.to_str()?,
        ]);
        cmd.stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    } else {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args(["-y", "-loglevel", "error", "-i", in_path.to_str()?]);
        if let Some(edge) = max_edge {
            cmd.args([
                "-vf",
                &format!(
                    "scale='min({edge},iw)':'min({edge},ih)':force_original_aspect_ratio=decrease"
                ),
            ]);
        }
        cmd.args(["-frames:v", "1", "-q:v", "2", out_path.to_str()?]);
        cmd.stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    if !ok {
        return None;
    }
    let out = fs::read(&out_path).ok()?;
    if out.is_empty() { None } else { Some(out) }
}

fn normalize_single_remote_ref(raw_b64: &str) -> (String, Option<String>) {
    let trimmed = raw_b64.trim();
    if trimmed.is_empty() {
        return (String::new(), None);
    }
    let Ok(bytes) = decode_workflow_base64(trimmed) else {
        return (trimmed.to_string(), None);
    };
    let orig_dims = crate::characters::inspect_image_dimensions(&bytes);
    let resize_edge = orig_dims.and_then(|(w, h)| compute_remote_ref_max_edge(w, h));
    let oversized_bytes = bytes.len() > REMOTE_REF_MAX_BYTES;
    if resize_edge.is_none() && !oversized_bytes {
        return (trimmed.to_string(), None);
    }
    let Some(transcoded) = transcode_ref_image_to_jpeg(&bytes, resize_edge) else {
        return (trimmed.to_string(), None);
    };
    if resize_edge.is_none() && transcoded.len() >= bytes.len() {
        return (trimmed.to_string(), None);
    }
    let new_dims = crate::characters::inspect_image_dimensions(&transcoded);
    let dim_note = match (orig_dims, new_dims) {
        (Some((ow, oh)), Some((nw, nh))) => format!("{ow}x{oh} -> {nw}x{nh}"),
        _ => "compressed".to_string(),
    };
    let note = format!(
        "{dim_note} ({:.2} MB -> {:.2} MB)",
        bytes.len() as f64 / (1024.0 * 1024.0),
        transcoded.len() as f64 / (1024.0 * 1024.0),
    );
    (
        crate::gateway::api_media::encode_base64_standard(&transcoded),
        Some(note),
    )
}

/// Deduplicate `input_image_base64` / `input_images_base64` on H3 payloads and downscale/compress
/// oversized reference images (>1536px or >1.5 MB) before SSH upload & ComfyUI DiT conditioning.
fn optimize_comfy_h3_payload_refs(payload: &mut serde_json::Value) -> Vec<String> {
    let mut raw_refs: Vec<String> = Vec::new();
    if let Some(arr) = payload
        .get("input_images_base64")
        .and_then(|v| v.as_array())
    {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty())
                && !raw_refs.iter().any(|existing| existing == s)
            {
                raw_refs.push(s.to_string());
            }
        }
    }
    if let Some(primary) = payload
        .get("input_image_base64")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !raw_refs.iter().any(|existing| existing == primary)
    {
        raw_refs.insert(0, primary.to_string());
    }
    if raw_refs.is_empty() {
        return Vec::new();
    }

    let mut notes = Vec::new();
    let mut normalized = Vec::with_capacity(raw_refs.len());
    for (idx, raw) in raw_refs.into_iter().enumerate() {
        let (opt_b64, note) = normalize_single_remote_ref(&raw);
        if let Some(n) = note {
            notes.push(format!("[mira:ref] optimized ref #{}: {n}", idx + 1));
        }
        normalized.push(opt_b64);
    }

    if let Some(obj) = payload.as_object_mut() {
        if normalized.len() == 1 {
            obj.insert(
                "input_image_base64".to_string(),
                serde_json::json!(normalized[0]),
            );
            obj.insert("input_images_base64".to_string(), serde_json::json!([]));
        } else {
            // Avoid duplicating ref #1 twice across `input_image_base64` and `input_images_base64`.
            obj.insert("input_image_base64".to_string(), serde_json::json!(""));
            obj.insert(
                "input_images_base64".to_string(),
                serde_json::json!(normalized),
            );
        }
    }
    notes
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
            node_locks: parking_lot::Mutex::new(HashMap::new()),
            idle_probe_gens: parking_lot::Mutex::new(HashMap::new()),
            cached_reports: RwLock::new(HashMap::new()),
        })
    }

    pub(crate) fn node_gpu_lock(&self, node_id: &str) -> Arc<AsyncMutex<()>> {
        let mut locks = self.node_locks.lock();
        Arc::clone(&locks.entry(node_id.to_string()).or_default().gpu)
    }

    pub(super) fn node_cache_lock(&self, node_id: &str) -> Arc<AsyncMutex<()>> {
        let mut locks = self.node_locks.lock();
        Arc::clone(&locks.entry(node_id.to_string()).or_default().cache)
    }

    // Each worker is registered before this wait. Subsequent prunes see that
    // active job, so never hold the maintenance lock during a job or GPU wait.
    pub(crate) async fn wait_for_cache_maintenance(&self, node_id: &str) {
        drop(self.node_cache_lock(node_id).lock_owned().await);
    }

    fn node_idle_gen(&self, node_id: &str) -> Arc<AtomicU64> {
        let mut map = self.idle_probe_gens.lock();
        Arc::clone(
            map.entry(node_id.to_string())
                .or_insert_with(|| Arc::new(AtomicU64::new(0))),
        )
    }

    pub(crate) fn store_cached_report(&self, node_id: &str, report: WslCacheReport) {
        self.cached_reports
            .write()
            .unwrap()
            .insert(node_id.to_string(), report);
    }

    pub fn configured_idle_ttl(&self) -> Option<String> {
        self.active_node().and_then(|(_, cfg)| cfg.idle_ttl)
    }

    pub fn cancel_pending_idle_probes(&self) {
        if let Some((id, _)) = self.active_node() {
            self.cancel_pending_idle_probes_for(&id);
        }
    }

    pub(crate) fn cancel_pending_idle_probes_for(&self, node_id: &str) {
        self.node_idle_gen(node_id).fetch_add(1, Ordering::SeqCst);
    }

    /// Schedule a single generation-guarded GPU re-probe after the remote worker's `idle_ttl`
    /// elapses so dashboard/widget VRAM telemetry returns to idle without periodic idle SSH polling.
    pub fn schedule_post_idle_probe(self: &Arc<Self>, delay_secs: u64) {
        let Some((node_id, _)) = self.active_node() else {
            return;
        };
        self.schedule_post_idle_probe_for(node_id, delay_secs);
    }

    pub(crate) fn schedule_post_idle_probe_for(self: &Arc<Self>, node_id: String, delay_secs: u64) {
        let gen_counter = self.node_idle_gen(&node_id);
        let token = gen_counter.fetch_add(1, Ordering::SeqCst) + 1;
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(delay_secs)).await;
            if gen_counter.load(Ordering::SeqCst) != token {
                return;
            }
            if runner.require_cfg_for(Some(&node_id)).is_err() {
                return;
            }
            let lock = runner.node_gpu_lock(&node_id);
            let Ok(_gpu_guard) = lock.try_lock() else {
                return;
            };
            drop(_gpu_guard);
            let _ = runner.probe_gpu_for_node(Some(&node_id), None).await;
        });
    }

    pub fn arm_post_idle_probe_if_warm(
        self: &Arc<Self>,
        snap: &WslGpuTelemetry,
        idle_ttl_raw: Option<&str>,
        default_secs: u64,
        min_secs: u64,
    ) {
        if let Some((node_id, _)) = self.active_node() {
            self.arm_post_idle_probe_if_warm_for(
                &node_id,
                snap,
                idle_ttl_raw,
                default_secs,
                min_secs,
            );
        }
    }

    pub(crate) fn arm_post_idle_probe_if_warm_for(
        self: &Arc<Self>,
        node_id: &str,
        snap: &WslGpuTelemetry,
        idle_ttl_raw: Option<&str>,
        default_secs: u64,
        min_secs: u64,
    ) {
        if snap.reachable && snap.vram_used_mb > WSL_WARM_VRAM_THRESHOLD_MB {
            let delay = post_idle_probe_delay_secs(idle_ttl_raw, default_secs, min_secs);
            self.schedule_post_idle_probe_for(node_id.to_string(), delay);
        } else {
            self.cancel_pending_idle_probes_for(node_id);
        }
    }

    pub fn cached_cache_report(&self) -> Option<WslCacheReport> {
        let guard = self.cached_reports.read().unwrap();
        if let Some((active_id, _)) = self.active_node()
            && let Some(rep) = guard.get(&active_id)
        {
            return Some(rep.clone());
        }
        guard.values().next().cloned()
    }

    fn active_node(&self) -> Option<(String, NodeConfig)> {
        let guard = self.config.read().unwrap();
        crate::nodes::active_remote_ssh_node(&guard)
    }

    pub fn is_enabled(&self) -> bool {
        self.active_node()
            .is_some_and(|(_, c)| c.enabled && c.ssh_host.as_deref().is_some_and(|h| !h.is_empty()))
    }

    /// Resolve a specific `remote_ssh` node ID when provided, or the primary active remote SSH node.
    pub(crate) fn require_cfg_for(
        &self,
        requested_node: Option<&str>,
    ) -> Result<(String, NodeConfig, String)> {
        let guard = self.config.read().unwrap();
        let resolved = match requested_node.map(str::trim).filter(|s| !s.is_empty()) {
            Some(req_id) => {
                crate::nodes::remote_ssh_node_by_id(&guard, req_id).ok_or_else(|| {
                    anyhow!(
                        "remote_ssh node '{req_id}' is not configured or is disabled in mira.toml"
                    )
                })?
            }
            None => crate::nodes::active_remote_ssh_node(&guard)
                .filter(|(_, c)| c.enabled)
                .ok_or_else(|| anyhow!("WSL CUDA node is not enabled in mira.toml"))?,
        };
        let (id, cfg) = resolved;
        let host = cfg
            .ssh_host
            .as_deref()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| anyhow!("nodes.{id}.ssh_host is not configured"))?
            .to_string();
        Ok((id, cfg, host))
    }

    pub(crate) fn nvidia_smi_expr(cfg: &NodeConfig) -> String {
        nvidia_smi_expr_for(cfg)
    }

    pub(crate) fn uv_bin_expr(cfg: &NodeConfig) -> String {
        uv_bin_expr_for(cfg)
    }

    pub async fn probe_gpu(&self, active_job_id: Option<String>) -> WslGpuTelemetry {
        self.probe_gpu_for_node(None, active_job_id).await
    }

    pub async fn probe_gpu_for_node(
        &self,
        node_id: Option<&str>,
        active_job_id: Option<String>,
    ) -> WslGpuTelemetry {
        let Ok((resolved_id, cfg, host)) = self.require_cfg_for(node_id) else {
            return WslGpuTelemetry {
                enabled: false,
                ..Default::default()
            };
        };
        let is_primary = self
            .active_node()
            .is_some_and(|(active_id, _)| active_id == resolved_id);
        let nvsmi_resolve = Self::nvidia_smi_expr(&cfg);
        let remote_cmd = format!(
            "NVSMI=$({nvsmi_resolve}); [ -n \"$NVSMI\" ] && \"$NVSMI\" --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits"
        );
        let out = ssh_command(&host, 5, &remote_cmd).output().await;

        let Ok(out) = out else {
            let snap = WslGpuTelemetry {
                enabled: true,
                reachable: false,
                active_job_id,
                updated_at: Some(Utc::now().to_rfc3339()),
                ..Default::default()
            };
            self.telemetry
                .update_wsl_for_node(&resolved_id, snap.clone(), is_primary);
            return snap;
        };
        if !out.status.success() {
            let snap = WslGpuTelemetry {
                enabled: true,
                reachable: false,
                active_job_id,
                updated_at: Some(Utc::now().to_rfc3339()),
                ..Default::default()
            };
            self.telemetry
                .update_wsl_for_node(&resolved_id, snap.clone(), is_primary);
            return snap;
        }
        let line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let snap = parse_nvidia_smi_csv(&line, active_job_id);
        self.telemetry
            .update_wsl_for_node(&resolved_id, snap.clone(), is_primary);
        snap
    }

    /// Fast connectivity probe for `CapabilityRouter` fallback decisions.
    pub async fn quick_reachability_check(&self, node_id: &str) -> bool {
        let Ok((_, _, host)) = self.require_cfg_for(Some(node_id)) else {
            return false;
        };
        matches!(
            tokio::time::timeout(
                Duration::from_secs(3),
                ssh_command(&host, 2, "true").output()
            )
            .await,
            Ok(Ok(out)) if out.status.success()
        )
    }

    /// Re-stream a previously completed job's remote `/tmp/mira-jobs/{job_id}/out` artifacts
    /// without acquiring the GPU lock. Distinguishes missing/expired remote directories from
    /// transient SSH/transfer errors.
    pub async fn fetch_remote_job_artifacts(
        &self,
        node_id: &str,
        job_id: &str,
        local_out_dir: &Path,
    ) -> std::result::Result<(), WslRemoteFetchError> {
        if !validate_safe_job_id(job_id) {
            return Err(WslRemoteFetchError::Transient(anyhow!(
                "invalid job_id '{job_id}'"
            )));
        }
        let (resolved_id, _, host) = self
            .require_cfg_for(Some(node_id))
            .map_err(WslRemoteFetchError::Transient)?;
        let remote_out = format!("/tmp/mira-jobs/{job_id}/out");
        let check_cmd = format!(
            "if [ -d {dir} ]; then echo EXISTS; else echo MISSING; fi",
            dir = shell_quote(&remote_out)
        );
        let check_out = ssh_command(&host, 8, &check_cmd)
            .output()
            .await
            .map_err(|err| WslRemoteFetchError::Transient(anyhow!("SSH check failed: {err}")))?;
        if !check_out.status.success() {
            return Err(WslRemoteFetchError::Transient(anyhow!(
                "SSH check failed: {}",
                String::from_utf8_lossy(&check_out.stderr).trim()
            )));
        }
        let marker = String::from_utf8_lossy(&check_out.stdout)
            .trim()
            .to_string();
        if marker != "EXISTS" {
            return Err(WslRemoteFetchError::Expired(format!(
                "remote output directory for job '{job_id}' is no longer present on '{resolved_id}'"
            )));
        }
        stream_remote_artifacts(&host, &remote_out, local_out_dir)
            .await
            .map_err(WslRemoteFetchError::Transient)
    }

    /// Best-effort cleanup of `/tmp/mira-jobs/{validated_job_id}` on a remote SSH node.
    pub async fn cleanup_remote_job_dir(&self, node_id: &str, job_id: &str) {
        if !validate_safe_job_id(job_id) {
            return;
        }
        let Ok((_, _, host)) = self.require_cfg_for(Some(node_id)) else {
            return;
        };
        let remote_dir = format!("/tmp/mira-jobs/{job_id}");
        let _ = ssh_command(&host, 5, &format!("rm -rf {}", shell_quote(&remote_dir)))
            .output()
            .await;
    }

    /// Spawn a non-blocking best-effort cleanup of `/tmp/mira-jobs/{validated_job_id}` (e.g. on job delete).
    pub fn spawn_best_effort_remote_cleanup(self: &Arc<Self>, node_id: String, job_id: String) {
        if !validate_safe_job_id(&job_id) {
            return;
        }
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            runner.cleanup_remote_job_dir(&node_id, &job_id).await;
        });
    }

    /// Immediately shut down any warm remote SSH worker (both diffusers :18091 and ComfyUI-H3 :18189)
    /// and verify VRAM drops back to idle.
    pub async fn unload_warm_worker(&self) -> Result<WslGpuTelemetry> {
        self.unload_warm_worker_for_node(None).await
    }

    async fn teardown_warm_worker_checked(&self, node_id: Option<&str>) -> bool {
        let Ok((resolved_id, _, host)) = self.require_cfg_for(node_id) else {
            return false;
        };
        self.cancel_pending_idle_probes_for(&resolved_id);
        let cmd = format!(
            "curl -fsS --max-time 3 -X POST http://127.0.0.1:{WSL_WARM_PORT}/shutdown >/dev/null 2>&1 || true; \
             curl -fsS --max-time 3 -X POST http://127.0.0.1:{WSL_COMFY_H3_PORT}/interrupt >/dev/null 2>&1 || true; \
             for f in /tmp/mira-warm/pgid /tmp/mira-comfy-h3/pgid; do \
               if [ -f \"$f\" ]; then PGID=$(cat \"$f\"); kill -TERM -$PGID 2>/dev/null || true; sleep 0.4; kill -KILL -$PGID 2>/dev/null || true; rm -f \"$f\"; fi; \
             done"
        );
        matches!(
            ssh_command(&host, 5, &cmd).output().await,
            Ok(out) if out.status.success()
        )
    }

    pub async fn unload_warm_worker_for_node(
        &self,
        node_id: Option<&str>,
    ) -> Result<WslGpuTelemetry> {
        let (resolved_id, _, _) = self.require_cfg_for(node_id)?;
        let _ = self.teardown_warm_worker_checked(Some(&resolved_id)).await;
        tokio::time::sleep(Duration::from_millis(400)).await;
        Ok(self.probe_gpu_for_node(Some(&resolved_id), None).await)
    }

    /// Spawn a standardized image job on the requested (or default) remote SSH CUDA node.
    pub fn spawn_image_job(self: &Arc<Self>, req: ImageGenRequest) -> Result<String> {
        let target_node = req.node.clone();
        self.spawn_image_job_on_node(target_node.as_deref(), req)
    }

    pub fn spawn_image_job_on_node(
        self: &Arc<Self>,
        node_id: Option<&str>,
        req: ImageGenRequest,
    ) -> Result<String> {
        let (resolved_node_id, cfg, _) = self.require_cfg_for(node_id)?;
        let model = req
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .or_else(|| cfg.default_image_model.clone())
            .unwrap_or_else(|| "Tongyi-MAI/Z-Image-Turbo".to_string());
        let steps = resolve_wsl_image_defaults(&model, req.steps);
        let explicit_size = req.effective_explicit_size();
        let (width, height) = req.resolved_dimensions();
        let guardrail_warnings = req.collect_guardrail_warnings(&model, steps);
        let guidance = req.guidance.unwrap_or_else(|| {
            if is_wsl_qwen_image_model(&model) {
                3.0
            } else if is_wsl_h3_model(&model) {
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
            .or_else(|| {
                req.input_images_base64
                    .iter()
                    .find(|s| !s.trim().is_empty())
                    .cloned()
            })
            .unwrap_or_default();
        let normalized_loras = super::loras::normalize_requested_loras(
            req.lora.as_deref(),
            req.lora_scale,
            &req.loras,
        )?;
        let lora_summary = super::loras::format_lora_summary(&normalized_loras);
        let primary_lora_scale = normalized_loras
            .first()
            .map(|l| l.scale)
            .unwrap_or(req.lora_scale);
        let has_explicit_negative_prompt = req.negative_prompt.is_some();
        let payload = serde_json::json!({
            "task": "image",
            "model": model,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt.unwrap_or_default(),
            "has_explicit_negative_prompt": has_explicit_negative_prompt,
            "width": width,
            "height": height,
            "explicit_size": explicit_size,
            "steps": steps,
            "guidance": guidance,
            "seed": req.seed.unwrap_or(-1),
            "lora": lora_summary,
            "lora_scale": primary_lora_scale,
            "loras": normalized_loras,
            "compare_group": req.compare_group.unwrap_or_default(),
            "input_image_base64": primary_ref,
            "input_images_base64": req.input_images_base64,
            "strength": req.strength.unwrap_or(0.65),
            "encoder": req.encoder.unwrap_or_else(|| "auto".to_string()),
            "quant": "auto",
            "offload": "auto",
        });
        let job_id = if is_wsl_comfy_image_model(&model) {
            self.spawn_comfy_h3_job(&resolved_node_id, "image", model, payload, 1800)?
        } else {
            self.spawn_warm_media_job(&resolved_node_id, "image", model, payload, 1800)?
        };
        for w in guardrail_warnings {
            self.jobs.push_log(&job_id, format!("[mira:warn] {w}"));
        }
        Ok(job_id)
    }

    /// Spawn a standardized video job on the requested (or default) remote SSH CUDA node.
    pub fn spawn_video_job(self: &Arc<Self>, req: VideoGenRequest) -> Result<String> {
        let target_node = req.node.clone();
        self.spawn_video_job_on_node(target_node.as_deref(), req)
    }

    pub fn spawn_video_job_on_node(
        self: &Arc<Self>,
        node_id: Option<&str>,
        req: VideoGenRequest,
    ) -> Result<String> {
        let (resolved_node_id, cfg, _) = self.require_cfg_for(node_id)?;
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
            .or_else(|| {
                req.input_images_base64
                    .iter()
                    .find(|s| !s.trim().is_empty())
                    .cloned()
            })
            .unwrap_or_default();
        let fps = req.resolved_fps();
        let guidance = req.resolved_guidance();
        let lora_scale = req.resolved_lora_scale();
        let normalized_loras =
            super::loras::normalize_requested_loras(req.lora.as_deref(), lora_scale, &req.loras)?;
        let lora_summary = super::loras::format_lora_summary(&normalized_loras);
        let primary_lora_scale = normalized_loras
            .first()
            .map(|l| l.scale)
            .unwrap_or(lora_scale);
        let payload = serde_json::json!({
            "task": "video",
            "model": model,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt.unwrap_or_default(),
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
            "steps": steps,
            "guidance": guidance,
            "seed": req.seed.unwrap_or(-1),
            "lora": lora_summary,
            "lora_scale": primary_lora_scale,
            "loras": normalized_loras,
            "compare_group": req.compare_group.unwrap_or_default(),
            "input_image_base64": primary_ref,
            "input_images_base64": req.input_images_base64,
            "input_audio_base64": req.input_audio_base64.unwrap_or_default(),
            "encoder": req.encoder.unwrap_or_else(|| "auto".to_string()),
            "quant": "auto",
            "offload": "auto",
        });
        if is_wsl_h3_model(&model) {
            return self.spawn_comfy_h3_job(&resolved_node_id, "video", model, payload, 3600);
        }
        self.spawn_warm_media_job(&resolved_node_id, "video", model, payload, 3600)
    }

    fn spawn_comfy_h3_job(
        self: &Arc<Self>,
        node_id: &str,
        modality: &str,
        model: String,
        mut payload: serde_json::Value,
        timeout_secs: u64,
    ) -> Result<String> {
        let (resolved_id, cfg, _) = self.require_cfg_for(Some(node_id))?;
        let prefix = if modality == "image" { "img" } else { "vid" };
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);

        let worker_path = self.workers_dir.join("wsl_comfy_h3.py");
        let script = fs::read_to_string(&worker_path)
            .with_context(|| format!("missing {}", worker_path.display()))?;

        let ttl_secs = effective_idle_ttl_secs(&cfg, 300, 60);
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("idle_ttl_secs".to_string(), serde_json::json!(ttl_secs));
        }

        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            modality.to_string(),
            resolved_id.clone(),
            model.clone(),
        );
        let runner = Arc::clone(self);
        let jid = job_id.clone();
        let modality_owned = modality.to_string();
        tokio::spawn(async move {
            let (payload, ref_notes) = tokio::task::spawn_blocking(move || {
                let mut p = payload;
                let notes = optimize_comfy_h3_payload_refs(&mut p);
                (p, notes)
            })
            .await
            .unwrap_or_else(|_| (serde_json::json!({}), Vec::new()));
            for note in ref_notes {
                runner.jobs.push_log(&jid, note);
            }
            let payload_bytes = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
            let wf_req = WorkflowRunRequest {
                name: format!("wsl-h3-{modality_owned}"),
                script,
                node: Some(resolved_id.clone()),
                args: vec!["job_payload.json".to_string()],
                input_files: vec![WorkflowInputFile {
                    name: "job_payload.json".to_string(),
                    path: String::new(),
                    content_base64: None,
                    inline_bytes: Some(payload_bytes),
                }],
                modality: modality_owned,
                model: Some(model),
                timeout_secs,
            };
            runner
                .execute_workflow_inner(resolved_id, jid, wf_req, cancel_rx, false, true)
                .await;
        });
        Ok(job_id)
    }

    fn spawn_warm_media_job(
        self: &Arc<Self>,
        node_id: &str,
        modality: &str,
        model: String,
        payload: serde_json::Value,
        timeout_secs: u64,
    ) -> Result<String> {
        let (resolved_id, _, _) = self.require_cfg_for(Some(node_id))?;
        let prefix = if modality == "image" { "img" } else { "vid" };
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            modality.to_string(),
            resolved_id.clone(),
            model.clone(),
        );
        let runner = Arc::clone(self);
        let jid = job_id.clone();
        let modality_str = modality.to_string();
        tokio::spawn(async move {
            runner
                .execute_warm_media(
                    resolved_id,
                    jid,
                    modality_str,
                    model,
                    payload,
                    timeout_secs,
                    cancel_rx,
                )
                .await;
        });
        Ok(job_id)
    }

    fn start_gpu_poller(self: &Arc<Self>, node_id: String, job_id: String) -> GpuTelemetryPoller {
        let peak_vram = Arc::new(tokio::sync::Mutex::new(0.0f64));
        let power_samples = Arc::new(tokio::sync::Mutex::new(Vec::<f64>::new()));
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let poll_runner = Arc::clone(self);
        let poll_peak = Arc::clone(&peak_vram);
        let poll_power = Arc::clone(&power_samples);
        let handle = tokio::spawn(async move {
            let Ok((resolved_id, cfg, host)) = poll_runner.require_cfg_for(Some(&node_id)) else {
                return;
            };
            let is_primary = poll_runner
                .active_node()
                .is_some_and(|(active_id, _)| active_id == resolved_id);
            let remote_cmd = build_gpu_stream_remote_cmd(&cfg);
            let mut backoff_secs = 2u64;

            loop {
                if *stop_rx.borrow() {
                    break;
                }
                let child_res = ssh_command(&host, 5, &remote_cmd)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .kill_on_drop(true)
                    .spawn();

                let mut child = match child_res {
                    Ok(c) => c,
                    Err(_) => {
                        poll_runner.telemetry.update_wsl_for_node(
                            &resolved_id,
                            WslGpuTelemetry {
                                enabled: true,
                                reachable: false,
                                active_job_id: Some(job_id.clone()),
                                updated_at: Some(Utc::now().to_rfc3339()),
                                ..Default::default()
                            },
                            is_primary,
                        );
                        tokio::select! {
                            _ = stop_rx.changed() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = (backoff_secs * 2).min(10);
                        continue;
                    }
                };

                let Some(stdout) = child.stdout.take() else {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    break;
                };
                let mut lines = BufReader::new(stdout).lines();

                loop {
                    tokio::select! {
                        _ = stop_rx.changed() => {
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            return;
                        }
                        line_res = lines.next_line() => {
                            match line_res {
                                Ok(Some(raw_line)) => {
                                    let trimmed = raw_line.trim();
                                    if trimmed.is_empty() {
                                        continue;
                                    }
                                    let snap = parse_nvidia_smi_csv(trimmed, Some(job_id.clone()));
                                    poll_runner.telemetry.update_wsl_for_node(
                                        &resolved_id,
                                        snap.clone(),
                                        is_primary,
                                    );
                                    if snap.reachable {
                                        backoff_secs = 2;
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
                                Ok(None) | Err(_) => break,
                            }
                        }
                    }
                }

                let _ = child.kill().await;
                let _ = child.wait().await;
                if *stop_rx.borrow() {
                    break;
                }
                poll_runner.telemetry.update_wsl_for_node(
                    &resolved_id,
                    WslGpuTelemetry {
                        enabled: true,
                        reachable: false,
                        active_job_id: Some(job_id.clone()),
                        updated_at: Some(Utc::now().to_rfc3339()),
                        ..Default::default()
                    },
                    is_primary,
                );
                tokio::select! {
                    _ = stop_rx.changed() => break,
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                }
                backoff_secs = (backoff_secs * 2).min(10);
            }
        });
        GpuTelemetryPoller {
            stop_tx,
            handle,
            peak_vram,
            power_samples,
        }
    }

    async fn ensure_warm_worker(
        &self,
        node_id: &str,
        job_id: &str,
        cfg: &NodeConfig,
        host: &str,
        cancel_rx: &mut tokio::sync::watch::Receiver<bool>,
        cleanup_ok: &mut bool,
    ) -> Result<()> {
        if *cancel_rx.borrow() {
            return Err(anyhow!("cancelled by user"));
        }
        // Single-round-trip preflight: soft-release ComfyUI (:18189) VRAM if active (keeping it warm)
        // AND check whether warm diffusers worker (:18091) is already alive.
        let preflight_cmd = build_warm_preflight_cmd();
        let health_cmd = format!("curl -fsS --max-time 2 http://127.0.0.1:{WSL_WARM_PORT}/health");
        let check = ssh_command(host, 12, &preflight_cmd).output().await;
        if let Ok(out) = check
            && out.status.success()
        {
            self.jobs.push_log(
                job_id,
                format!("[mira-wsl:{node_id}] warm CUDA worker already hot (0s boot)"),
            );
            return Ok(());
        }

        if *cancel_rx.borrow() {
            return Err(anyhow!("cancelled by user"));
        }

        // Upload latest wsl_cuda_runner.py and launch detached warm server with idle_ttl
        self.jobs.set_progress(
            job_id,
            2.0,
            format!("starting warm CUDA worker on {node_id}"),
        );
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
        let idle_ttl = effective_idle_ttl_secs(cfg, 180, 30);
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
                *cleanup_ok = self.teardown_warm_worker_checked(Some(node_id)).await;
                return Err(anyhow!("cancelled by user"));
            }
            tokio::select! {
                hc = ssh_command(host, 4, &health_cmd).output() => {
                    if let Ok(o) = hc
                        && o.status.success()
                    {
                        self.jobs.push_log(
                            job_id,
                            format!("[mira-wsl:{node_id}] warm CUDA worker ready (idle_ttl={idle_ttl}s)"),
                        );
                        return Ok(());
                    }
                }
                _ = cancel_rx.changed() => {
                    *cleanup_ok = self.teardown_warm_worker_checked(Some(node_id)).await;
                    return Err(anyhow!("cancelled by user"));
                }
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                _ = cancel_rx.changed() => {
                    *cleanup_ok = self.teardown_warm_worker_checked(Some(node_id)).await;
                    return Err(anyhow!("cancelled by user"));
                }
            }
        }
        Err(anyhow!(
            "timed out waiting for warm CUDA worker on '{node_id}' to boot"
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn finalize_warm_job(
        &self,
        node_name: &str,
        job_id: &str,
        modality: &str,
        model_label: &str,
        created_at: &str,
        started: Instant,
        final_status: &str,
        artifacts: Vec<String>,
        primary_art: Option<String>,
        peak_vram_mb: Option<f64>,
        avg_power_w: Option<f64>,
        gpu_seconds: Option<f64>,
        err_msg: Option<String>,
        cleanup_ok: bool,
        delivery_state: Option<String>,
        remote_handle: Option<String>,
    ) {
        let elapsed = started.elapsed().as_secs_f64();
        let cancelled_late = final_status != "cancelled" && self.jobs.is_cancel_requested(job_id);
        let (
            effective_status,
            effective_artifacts,
            effective_primary,
            effective_err,
            effective_delivery,
            effective_handle,
        ) = if cancelled_late {
            (
                "cancelled",
                Vec::new(),
                None,
                err_msg.or_else(|| Some("cancelled by user".to_string())),
                None,
                None,
            )
        } else {
            (
                final_status,
                artifacts,
                primary_art,
                err_msg,
                delivery_state,
                remote_handle,
            )
        };
        let fetch_retryable = if effective_delivery.as_deref() == Some("fetch_failed")
            && effective_handle.is_some()
        {
            Some(true)
        } else {
            None
        };

        info!(
            job_id,
            node = node_name,
            modality,
            status = effective_status,
            delivery_state = ?effective_delivery,
            elapsed_s = elapsed,
            peak_vram_mb = ?peak_vram_mb,
            cleanup_ok,
            "remote SSH warm media job finished"
        );
        if let Err(commit_err) = self
            .ledger
            .record_job_commit(JobRecord {
                id: job_id.to_string(),
                modality: modality.to_string(),
                node: node_name.to_string(),
                model: model_label.to_string(),
                status: effective_status.to_string(),
                created_at: created_at.to_string(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some((elapsed * 1000.0) as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb,
                avg_power_w,
                gpu_seconds,
                estimated_cu: None,
                artifact_path: effective_primary,
                summary: Some("warm-wsl".to_string()),
                error: effective_err.clone(),
                delivery_state: effective_delivery.clone(),
                remote_handle: effective_handle,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            warn!(job_id, %commit_err, "failed to commit remote SSH warm media job record");
        }
        self.jobs.finish_job_with_delivery(
            job_id,
            effective_status,
            effective_artifacts,
            effective_err,
            cleanup_ok,
            effective_delivery,
            fetch_retryable,
        );
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_warm_media(
        self: Arc<Self>,
        target_node_id: String,
        job_id: String,
        modality: String,
        model_label: String,
        mut payload: serde_json::Value,
        timeout_secs: u64,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let mut guard = JobTaskGuard::new(
            Arc::clone(&self.jobs),
            Arc::clone(&self.ledger),
            job_id.clone(),
            modality.clone(),
            target_node_id.clone(),
            model_label.clone(),
            created_at.clone(),
            started,
        );

        let Ok((node_name, cfg, host)) = self.require_cfg_for(Some(&target_node_id)) else {
            self.finalize_warm_job(
                &target_node_id,
                &job_id,
                &modality,
                &model_label,
                &created_at,
                started,
                "failed",
                Vec::new(),
                None,
                None,
                None,
                None,
                Some(format!("remote SSH node '{target_node_id}' disabled")),
                true,
                None,
                None,
            )
            .await;
            guard.disarm();
            return;
        };

        if *cancel_rx.borrow() {
            self.finalize_warm_job(
                &node_name,
                &job_id,
                &modality,
                &model_label,
                &created_at,
                started,
                "cancelled",
                Vec::new(),
                None,
                None,
                None,
                None,
                Some("cancelled while queued".to_string()),
                true,
                None,
                None,
            )
            .await;
            guard.disarm();
            return;
        }

        let gpu_lock = self.node_gpu_lock(&node_name);
        if gpu_lock.try_lock().is_err() {
            self.jobs.set_status(
                &job_id,
                "queued",
                format!("queued for {node_name} GPU slot"),
            );
        }
        let gpu_guard = tokio::select! {
            g = async {
                self.wait_for_cache_maintenance(&node_name).await;
                gpu_lock.lock().await
            } => g,
            _ = cancel_rx.changed() => {
                self.finalize_warm_job(
                    &node_name,
                    &job_id,
                    &modality,
                    &model_label,
                    &created_at,
                    started,
                    "cancelled",
                    Vec::new(),
                    None,
                    None,
                    None,
                    None,
                    Some("cancelled while queued".to_string()),
                    true,
                    None,
                    None,
                )
                .await;
                guard.disarm();
                return;
            }
        };
        if *cancel_rx.borrow() {
            drop(gpu_guard);
            self.finalize_warm_job(
                &node_name,
                &job_id,
                &modality,
                &model_label,
                &created_at,
                started,
                "cancelled",
                Vec::new(),
                None,
                None,
                None,
                None,
                Some("cancelled by user".to_string()),
                true,
                None,
                None,
            )
            .await;
            guard.disarm();
            return;
        }
        self.cancel_pending_idle_probes_for(&node_name);
        self.jobs.set_status(
            &job_id,
            "running",
            format!("preparing warm worker on {node_name}"),
        );
        let local_out_dir = self.outputs_dir.join(&job_id);
        if let Err(err) = fs::create_dir_all(&local_out_dir) {
            drop(gpu_guard);
            self.finalize_warm_job(
                &node_name,
                &job_id,
                &modality,
                &model_label,
                &created_at,
                started,
                "failed",
                Vec::new(),
                None,
                None,
                None,
                None,
                Some(err.to_string()),
                true,
                None,
                None,
            )
            .await;
            guard.disarm();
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
                artifact_path: None,
                summary: Some(format!("warm-ssh {modality}")),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;

        self.ensure_remote_disk_space(&node_name, &job_id, &cfg, &host, WSL_MIN_FREE_DISK_GB)
            .await;

        let mut cleanup_ok = true;
        if let Err(err) = self
            .ensure_warm_worker(
                &node_name,
                &job_id,
                &cfg,
                &host,
                &mut cancel_rx,
                &mut cleanup_ok,
            )
            .await
        {
            drop(gpu_guard);
            let status = if *cancel_rx.borrow() || err.to_string().contains("cancelled") {
                "cancelled"
            } else {
                "failed"
            };
            self.finalize_warm_job(
                &node_name,
                &job_id,
                &modality,
                &model_label,
                &created_at,
                started,
                status,
                Vec::new(),
                None,
                None,
                None,
                None,
                Some(err.to_string()),
                cleanup_ok,
                None,
                None,
            )
            .await;
            guard.disarm();
            return;
        }

        let remote_out = format!("/tmp/mira-jobs/{job_id}/out");
        payload["out_dir"] = serde_json::Value::String(remote_out.clone());
        let body_json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());

        let poller = self.start_gpu_poller(node_name.clone(), job_id.clone());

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
                let (pk, avg_pw) = poller.stop().await;
                drop(gpu_guard);
                self.finalize_warm_job(
                    &node_name,
                    &job_id,
                    &modality,
                    &model_label,
                    &created_at,
                    started,
                    "failed",
                    Vec::new(),
                    None,
                    if pk > 0.0 { Some(pk) } else { None },
                    avg_pw,
                    None,
                    Some(err.to_string()),
                    true,
                    None,
                    None,
                )
                .await;
                guard.disarm();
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
                let mut last_step: Option<u32> = None;
                let mut last_total: Option<u32> = None;
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(rest) = line.strip_prefix("MIRA_DONE ") {
                        *d_ok.lock().await = true;
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                            && val.get("downloaded_new").and_then(|v| v.as_bool()) == Some(true)
                        {
                            *dl_new.lock().await = true;
                        }
                        j_out.push_log(&id_out, line);
                        continue;
                    }
                    if let Some(rest) = line.strip_prefix("MIRA_ERROR ") {
                        *r_err.lock().await = Some(rest.to_string());
                        j_out.push_log(&id_out, line);
                        continue;
                    }
                    let _ = handle_wsl_worker_line(
                        &j_out,
                        &id_out,
                        &line,
                        &mut last_step,
                        &mut last_total,
                    );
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
                let _ = child.wait().await;
                cleanup_ok = self.teardown_warm_worker_checked(Some(&node_name)).await;
                None
            }
            _ = tokio::time::sleep(Duration::from_secs(timeout_secs)) => {
                timed_out = true;
                let _ = child.kill().await;
                let _ = child.wait().await;
                cleanup_ok = self.teardown_warm_worker_checked(Some(&node_name)).await;
                None
            }
        };

        let _ = t_out.await;
        let (pk, avg_pw) = poller.stop().await;
        if !cancelled && *cancel_rx.borrow() {
            cancelled = true;
        }

        let inference_ok = !cancelled && !timed_out && *done_ok.lock().await;

        if cleanup_ok && *downloaded_new.lock().await && cfg.model_cache_max_gb.unwrap_or(0) > 0 {
            self.auto_prune_cache(&node_name, &job_id).await;
        }

        // Decouple GPU lock from network artifact transfer, post-job GPU probe, and remote cleanup.
        drop(gpu_guard);
        {
            let probe_runner = Arc::clone(&self);
            let probe_node = node_name.clone();
            let idle_ttl_raw = cfg.idle_ttl.clone();
            tokio::spawn(async move {
                let lock = probe_runner.node_gpu_lock(&probe_node);
                let Ok(_idle_check) = lock.try_lock() else {
                    return;
                };
                drop(_idle_check);
                let post_snap = probe_runner
                    .probe_gpu_for_node(Some(&probe_node), None)
                    .await;
                probe_runner.arm_post_idle_probe_if_warm_for(
                    &probe_node,
                    &post_snap,
                    idle_ttl_raw.as_deref(),
                    180,
                    30,
                );
            });
        }

        let mut fetch_ok = false;
        let mut fetch_err: Option<String> = None;
        let mut artifacts = Vec::new();
        let mut primary_art: Option<String> = None;
        if inference_ok {
            self.jobs.set_progress(
                &job_id,
                95.0,
                format!("fetching artifacts from {node_name}"),
            );
            if let Err(err) = stream_remote_artifacts(&host, &remote_out, &local_out_dir).await {
                warn!(job_id, node = %node_name, %err, "streaming remote warm artifacts failed");
                fetch_err = Some(format!("artwork generated, remote fetch failed: {err}"));
            } else {
                let (collected, primary) = crate::gateway::artifacts::collect_job_artifacts(
                    &job_id,
                    &modality,
                    &local_out_dir,
                );
                artifacts = collected;
                primary_art = primary;
                if primary_art.is_none() {
                    fetch_err = Some(format!(
                        "artwork generated, remote fetch failed: remote warm worker finished without a valid {modality} media artifact"
                    ));
                } else {
                    fetch_ok = true;
                }
            }
        }

        if !cancelled && (*cancel_rx.borrow() || self.jobs.is_cancel_requested(&job_id)) {
            cancelled = true;
            artifacts.clear();
            primary_art = None;
        }

        // Preserve `/tmp/mira-jobs/{job_id}` when inference succeeded but fetch failed so `/fetch` can recover it.
        // Run cleanup asynchronously off the critical path so artifacts and SSE completion land immediately.
        if should_clean_remote_job_dir(cancelled, timed_out, inference_ok, fetch_ok) {
            self.spawn_best_effort_remote_cleanup(node_name.clone(), job_id.clone());
        } else {
            self.jobs.push_log(
                &job_id,
                format!(
                    "[mira-wsl] preserved remote output at /tmp/mira-jobs/{job_id} for fetch retry"
                ),
            );
        }

        let elapsed = started.elapsed().as_secs_f64();
        let (final_status, err_msg, delivery_state, remote_handle) = if cancelled {
            (
                "cancelled",
                Some("cancelled by user".to_string()),
                None,
                None,
            )
        } else if timed_out {
            (
                "failed",
                Some(format!("timed out after {timeout_secs}s")),
                None,
                None,
            )
        } else if inference_ok && fetch_ok {
            ("succeeded", None, Some("local".to_string()), None)
        } else if inference_ok {
            let handle = RemoteFetchHandle::WslTmp {
                node_id: node_name.clone(),
                job_id: job_id.clone(),
            }
            .to_json_string();
            (
                "failed",
                fetch_err.or_else(|| {
                    Some("artwork generated, remote fetch failed: unknown transfer error".into())
                }),
                Some("fetch_failed".to_string()),
                handle,
            )
        } else {
            (
                "failed",
                r_err_clone(&run_err)
                    .await
                    .or_else(|| Some("remote warm worker failed".to_string())),
                None,
                None,
            )
        };
        if final_status != "succeeded" {
            artifacts.clear();
            primary_art = None;
        } else {
            crate::gateway::artifacts::invalidate_gallery_meta_cache(&job_id);
            crate::gateway::artifacts::spawn_pregenerate_thumbnail_from_url(
                self.outputs_dir.clone(),
                job_id.clone(),
                primary_art.as_deref(),
            );
        }

        self.finalize_warm_job(
            &node_name,
            &job_id,
            &modality,
            &model_label,
            &created_at,
            started,
            final_status,
            artifacts,
            primary_art,
            if pk > 0.0 { Some(pk) } else { None },
            avg_pw,
            Some((elapsed * 100.0).round() / 100.0),
            err_msg,
            cleanup_ok,
            delivery_state,
            remote_handle,
        )
        .await;
        guard.disarm();
    }

    /// Spawn an arbitrary Agent-authored PEP 723 Python workflow on a remote SSH node with full isolation.
    pub fn spawn_workflow_job(self: &Arc<Self>, req: WorkflowRunRequest) -> Result<String> {
        let target_node = req.node.clone();
        self.spawn_workflow_job_on_node(target_node.as_deref(), req)
    }

    pub fn spawn_workflow_job_on_node(
        self: &Arc<Self>,
        node_id: Option<&str>,
        req: WorkflowRunRequest,
    ) -> Result<String> {
        let (resolved_id, _, _) = self.require_cfg_for(node_id)?;
        let job_id = format!("wf-{}", &Uuid::new_v4().to_string()[..8]);
        let model_label = req.model.clone().unwrap_or_else(|| req.name.clone());
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            req.modality.clone(),
            resolved_id.clone(),
            model_label,
        );

        let runner = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            runner
                .execute_workflow_inner(resolved_id, jid, req, cancel_rx, true, false)
                .await;
        });
        Ok(job_id)
    }

    async fn execute_workflow_inner(
        self: Arc<Self>,
        target_node_id: String,
        job_id: String,
        req: WorkflowRunRequest,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
        unload_before: bool,
        use_system_python: bool,
    ) {
        let created_at = Utc::now().to_rfc3339();
        let wf_id = format!("wfr-{}", &Uuid::new_v4().to_string()[..8]);
        let model_label = req.model.clone().unwrap_or_else(|| req.name.clone());
        let started = Instant::now();
        let mut guard = JobTaskGuard::new(
            Arc::clone(&self.jobs),
            Arc::clone(&self.ledger),
            job_id.clone(),
            req.modality.clone(),
            target_node_id.clone(),
            model_label.clone(),
            created_at.clone(),
            started,
        );

        let Ok((node_name, cfg, host)) = self.require_cfg_for(Some(&target_node_id)) else {
            self.fail_job(
                &target_node_id,
                &job_id,
                &wf_id,
                &req,
                &model_label,
                &created_at,
                started,
                "failed",
                format!("remote SSH node '{target_node_id}' disabled"),
                true,
            )
            .await;
            guard.disarm();
            return;
        };

        if *cancel_rx.borrow() {
            self.fail_job(
                &node_name,
                &job_id,
                &wf_id,
                &req,
                &model_label,
                &created_at,
                started,
                "cancelled",
                "cancelled while queued".to_string(),
                true,
            )
            .await;
            guard.disarm();
            return;
        }

        let gpu_lock = self.node_gpu_lock(&node_name);
        if gpu_lock.try_lock().is_err() {
            self.jobs.set_status(
                &job_id,
                "queued",
                format!("queued for {node_name} GPU slot"),
            );
        } else {
            self.jobs
                .set_progress(&job_id, 1.0, format!("acquiring {node_name} GPU slot"));
        }
        let gpu_guard = tokio::select! {
            g = async {
                self.wait_for_cache_maintenance(&node_name).await;
                gpu_lock.lock().await
            } => g,
            _ = cancel_rx.changed() => {
                self.fail_job(
                    &node_name,
                    &job_id,
                    &wf_id,
                    &req,
                    &model_label,
                    &created_at,
                    started,
                    "cancelled",
                    "cancelled while queued".to_string(),
                    true,
                )
                .await;
                guard.disarm();
                return;
            }
        };
        if *cancel_rx.borrow() {
            drop(gpu_guard);
            self.fail_job(
                &node_name,
                &job_id,
                &wf_id,
                &req,
                &model_label,
                &created_at,
                started,
                "cancelled",
                "cancelled by user".to_string(),
                true,
            )
            .await;
            guard.disarm();
            return;
        }
        self.cancel_pending_idle_probes_for(&node_name);
        self.jobs.set_status(
            &job_id,
            "running",
            format!("syncing workflow to {node_name}"),
        );

        if unload_before {
            let _ = self.unload_warm_worker_for_node(Some(&node_name)).await;
        }

        let local_out_dir = self.outputs_dir.join(&job_id);
        if let Err(err) = fs::create_dir_all(&local_out_dir) {
            drop(gpu_guard);
            self.fail_job(
                &node_name,
                &job_id,
                &wf_id,
                &req,
                &model_label,
                &created_at,
                started,
                "failed",
                err.to_string(),
                true,
            )
            .await;
            guard.disarm();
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
                artifact_path: None,
                summary: Some(req.name.clone()),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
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
            .set_progress(&job_id, 3.0, format!("syncing workflow to {node_name}"));
        let upload_res = async {
            let (allowed_outputs, allowed_voices) = {
                let guard = self.config.read().unwrap();
                (
                    expand_tilde(&guard.storage.outputs_dir),
                    expand_tilde(&guard.storage.voices_dir),
                )
            };
            let mut staged_inputs: Vec<(String, Vec<u8>)> =
                Vec::with_capacity(req.input_files.len());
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
                staged_inputs.push((safe_name, bytes));
            }
            let mut batch: Vec<(&str, &[u8])> = Vec::with_capacity(1 + staged_inputs.len());
            batch.push(("workflow.py", req.script.as_bytes()));
            for (name, bytes) in &staged_inputs {
                batch.push((name.as_str(), bytes.as_slice()));
            }
            upload_files_batch(&host, &remote_dir, &remote_out, &batch).await
        }
        .await;

        if let Err(err) = upload_res {
            drop(gpu_guard);
            let status = if *cancel_rx.borrow() {
                "cancelled"
            } else {
                "failed"
            };
            self.fail_job(
                &node_name,
                &job_id,
                &wf_id,
                &req,
                &model_label,
                &created_at,
                started,
                status,
                err.to_string(),
                true,
            )
            .await;
            guard.disarm();
            return;
        }

        let poller = self.start_gpu_poller(node_name.clone(), job_id.clone());

        self.jobs
            .set_progress(&job_id, 5.0, format!("running on {node_name} GPU"));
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
                drop(gpu_guard);
                let status = if *cancel_rx.borrow() {
                    "cancelled"
                } else {
                    "failed"
                };
                self.fail_job(
                    &node_name,
                    &job_id,
                    &wf_id,
                    &req,
                    &model_label,
                    &created_at,
                    started,
                    status,
                    err.to_string(),
                    true,
                )
                .await;
                guard.disarm();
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
                let mut last_step: Option<u32> = None;
                let mut last_total: Option<u32> = None;
                while let Ok(Some(line)) = lines.next_line().await {
                    let _ = handle_wsl_worker_line(
                        &jobs_out,
                        &jid_out,
                        &line,
                        &mut last_step,
                        &mut last_total,
                    );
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
        let mut cleanup_ok = true;
        let exit_status = tokio::select! {
            status = child.wait() => status.ok(),
            _ = cancel_rx.changed() => {
                cancelled = true;
                let _ = child.kill().await;
                let _ = child.wait().await;
                None
            }
            _ = tokio::time::sleep(timeout) => {
                timed_out = true;
                let _ = child.kill().await;
                let _ = child.wait().await;
                None
            }
        };

        let clean_exit = !cancelled && !timed_out && exit_status.is_some_and(|s| s.success());
        if !clean_exit {
            let kill_cmd = format!(
                "if [ -f {remote_pid} ]; then PGID=$(cat {remote_pid}); kill -TERM -$PGID 2>/dev/null || true; sleep 1; kill -KILL -$PGID 2>/dev/null || true; fi"
            );
            let kill_ok = matches!(
                ssh_command(&host, 5, &kill_cmd).output().await,
                Ok(out) if out.status.success()
            );
            if cancelled || timed_out {
                cleanup_ok = kill_ok;
            }
        }

        let _ = stdout_task.await;
        let _ = stderr_task.await;
        let (pk, avg_pw) = poller.stop().await;

        // Decouple GPU lock from network artifact transfer, post-job GPU probe, and remote cleanup.
        drop(gpu_guard);
        {
            let probe_runner = Arc::clone(&self);
            let probe_node = node_name.clone();
            let idle_ttl_raw = cfg.idle_ttl.clone();
            tokio::spawn(async move {
                let lock = probe_runner.node_gpu_lock(&probe_node);
                let Ok(_idle_check) = lock.try_lock() else {
                    return;
                };
                drop(_idle_check);
                let post_snap = probe_runner
                    .probe_gpu_for_node(Some(&probe_node), None)
                    .await;
                probe_runner.arm_post_idle_probe_if_warm_for(
                    &probe_node,
                    &post_snap,
                    idle_ttl_raw.as_deref(),
                    300,
                    60,
                );
            });
        }

        if !cancelled && *cancel_rx.borrow() {
            cancelled = true;
        }

        let inference_ok = !cancelled && !timed_out && exit_status.is_some_and(|s| s.success());
        let mut artifacts: Vec<String> = Vec::new();
        let mut primary_art: Option<String> = None;
        let mut fetch_ok = false;
        let mut fetch_err: Option<String> = None;
        if inference_ok {
            self.jobs.set_progress(
                &job_id,
                95.0,
                format!("fetching artifacts from {node_name}"),
            );
            if let Err(err) = stream_remote_artifacts(&host, &remote_out, &local_out_dir).await {
                warn!(job_id, node = %node_name, %err, "streaming remote workflow artifacts failed");
                fetch_err = Some(format!("artwork generated, remote fetch failed: {err}"));
            } else {
                let (collected, primary) = crate::gateway::artifacts::collect_job_artifacts(
                    &job_id,
                    &req.modality,
                    &local_out_dir,
                );
                artifacts = collected;
                primary_art = primary;
                if matches!(req.modality.as_str(), "image" | "video") && primary_art.is_none() {
                    fetch_err = Some(format!(
                        "artwork generated, remote fetch failed: remote workflow produced no valid {} artifact",
                        req.modality
                    ));
                } else {
                    fetch_ok = true;
                }
            }
        }

        let elapsed = started.elapsed().as_secs_f64();
        let duration_ms = (elapsed * 1000.0) as i64;
        if !cancelled && self.jobs.is_cancel_requested(&job_id) {
            cancelled = true;
            artifacts.clear();
            primary_art = None;
        }

        // Preserve `/tmp/mira-jobs/{job_id}` when inference succeeded but fetch failed so `/fetch` can recover it.
        // Run cleanup asynchronously off the critical path so artifacts and SSE completion land immediately.
        if should_clean_remote_job_dir(cancelled, timed_out, inference_ok, fetch_ok) {
            self.spawn_best_effort_remote_cleanup(node_name.clone(), job_id.clone());
        } else {
            self.jobs.push_log(
                &job_id,
                format!("[mira-wsl] preserved remote output at {remote_dir} for fetch retry"),
            );
        }

        let (final_status, err_msg, delivery_state, remote_handle) = if cancelled {
            (
                "cancelled",
                Some("cancelled by user".to_string()),
                None,
                None,
            )
        } else if timed_out {
            (
                "failed",
                Some(format!("timed out after {}s", req.timeout_secs)),
                None,
                None,
            )
        } else if inference_ok && fetch_ok {
            ("succeeded", None, Some("local".to_string()), None)
        } else if inference_ok {
            let handle = RemoteFetchHandle::WslTmp {
                node_id: node_name.clone(),
                job_id: job_id.clone(),
            }
            .to_json_string();
            (
                "failed",
                fetch_err.or_else(|| {
                    Some("artwork generated, remote fetch failed: unknown transfer error".into())
                }),
                Some("fetch_failed".to_string()),
                handle,
            )
        } else {
            (
                "failed",
                Some(format!(
                    "remote workflow exited with {:?}",
                    exit_status.and_then(|s| s.code())
                )),
                None,
                None,
            )
        };
        if final_status != "succeeded" {
            artifacts.clear();
            primary_art = None;
        } else {
            crate::gateway::artifacts::invalidate_gallery_meta_cache(&job_id);
            crate::gateway::artifacts::spawn_pregenerate_thumbnail_from_url(
                self.outputs_dir.clone(),
                job_id.clone(),
                primary_art.as_deref(),
            );
        }
        let fetch_retryable =
            if delivery_state.as_deref() == Some("fetch_failed") && remote_handle.is_some() {
                Some(true)
            } else {
                None
            };

        self.ledger
            .record_workflow(WorkflowRecord {
                id: wf_id,
                job_id: job_id.clone(),
                name: req.name.clone(),
                node: node_name.clone(),
                script_source: req.script,
                args_json: serde_json::to_string(&req.args).unwrap_or_else(|_| "[]".to_string()),
                status: final_status.to_string(),
                created_at: created_at.clone(),
                duration_ms: Some(duration_ms),
                artifact_dir: Some(local_out_dir.to_string_lossy().into_owned()),
            })
            .await;
        if let Err(commit_err) = self
            .ledger
            .record_job_commit(JobRecord {
                id: job_id.clone(),
                modality: req.modality,
                node: node_name,
                model: model_label,
                status: final_status.to_string(),
                created_at,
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
                summary: Some(req.name),
                error: err_msg.clone(),
                delivery_state: delivery_state.clone(),
                remote_handle,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            warn!(job_id, %commit_err, "failed to commit remote SSH workflow job record");
        }
        self.jobs.finish_job_with_delivery(
            &job_id,
            final_status,
            artifacts,
            err_msg,
            cleanup_ok,
            delivery_state,
            fetch_retryable,
        );
        guard.disarm();
    }

    #[allow(clippy::too_many_arguments)]
    async fn fail_job(
        &self,
        node_name: &str,
        job_id: &str,
        wf_id: &str,
        req: &WorkflowRunRequest,
        model_label: &str,
        created_at: &str,
        started: Instant,
        status: &str,
        error: String,
        cleanup_ok: bool,
    ) {
        let effective_status = if status == "cancelled" || self.jobs.is_cancel_requested(job_id) {
            "cancelled"
        } else {
            status
        };
        warn!(job_id, node = node_name, status = effective_status, %error, "remote SSH job finished unsuccessfully");
        let duration_ms = started.elapsed().as_millis() as i64;
        self.ledger
            .record_workflow(WorkflowRecord {
                id: wf_id.to_string(),
                job_id: job_id.to_string(),
                name: req.name.clone(),
                node: node_name.to_string(),
                script_source: req.script.clone(),
                args_json: serde_json::to_string(&req.args).unwrap_or_else(|_| "[]".to_string()),
                status: effective_status.to_string(),
                created_at: created_at.to_string(),
                duration_ms: Some(duration_ms),
                artifact_dir: None,
            })
            .await;
        if let Err(commit_err) = self
            .ledger
            .record_job_commit(JobRecord {
                id: job_id.to_string(),
                modality: req.modality.clone(),
                node: node_name.to_string(),
                model: model_label.to_string(),
                status: effective_status.to_string(),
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
                error: Some(error.clone()),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            warn!(job_id, %commit_err, "failed to commit failed remote SSH workflow job record");
        }
        self.jobs.finish_job_with_cleanup(
            job_id,
            effective_status,
            Vec::new(),
            Some(error),
            cleanup_ok,
        );
    }
}

fn should_clean_remote_job_dir(
    cancelled: bool,
    timed_out: bool,
    inference_ok: bool,
    fetch_ok: bool,
) -> bool {
    cancelled || timed_out || !inference_ok || fetch_ok
}

async fn r_err_clone(err: &Arc<tokio::sync::Mutex<Option<String>>>) -> Option<String> {
    err.lock().await.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::Arbiter;
    use crate::nodes::KIND_REMOTE_SSH;

    #[test]
    fn effective_idle_ttl_secs_respects_node_override_and_floor() {
        let mut cfg = NodeConfig::default();
        assert_eq!(effective_idle_ttl_secs(&cfg, 300, 60), 300);

        cfg.idle_ttl = Some("10m".to_string());
        assert_eq!(effective_idle_ttl_secs(&cfg, 300, 60), 600);

        cfg.idle_ttl = Some("15s".to_string());
        assert_eq!(effective_idle_ttl_secs(&cfg, 300, 60), 60);

        cfg.idle_ttl = Some("".to_string());
        assert_eq!(effective_idle_ttl_secs(&cfg, 180, 30), 180);
    }

    #[test]
    fn build_gpu_stream_remote_cmd_uses_streaming_loop_interval() {
        let cfg = NodeConfig {
            nvidia_smi_bin: Some("/usr/lib/wsl/lib/nvidia-smi".to_string()),
            ..Default::default()
        };
        let cmd = build_gpu_stream_remote_cmd(&cfg);
        assert!(cmd.contains("exec \"$NVSMI\""), "cmd was: {cmd}");
        assert!(cmd.contains("--format=csv,noheader,nounits -l 2"));
        assert!(cmd.contains("/usr/lib/wsl/lib/nvidia-smi"));
    }

    #[tokio::test]
    async fn probe_gpu_for_node_writes_unreachable_to_primary_telemetry_on_failure() {
        let dir = std::env::temp_dir().join(format!("mira-wsl-probe-fail-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_REMOTE_SSH.to_string(),
                // Invalid local address that fails SSH quickly under BatchMode=yes
                ssh_host: Some("mira_no_such_user@127.0.0.1".to_string()),
                ..Default::default()
            },
        );

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), true, false);
        telemetry.update_wsl(WslGpuTelemetry {
            enabled: true,
            reachable: true,
            gpu_name: Some("RTX 4070 Ti SUPER".to_string()),
            vram_total_mb: 16376.0,
            vram_used_mb: 512.0,
            ..Default::default()
        });
        assert!(telemetry.current_wsl().reachable);

        let jobs = JobRegistry::new();
        let runner = WslRunner::new(
            Arc::new(RwLock::new(cfg)),
            jobs,
            ledger,
            Arc::clone(&telemetry),
        );

        let snap = runner.probe_gpu_for_node(Some("wsl_cuda"), None).await;
        assert!(
            !snap.reachable,
            "unreachable host must return reachable=false"
        );
        let cached = telemetry.current_wsl();
        assert!(
            !cached.reachable,
            "primary TelemetryHub must be updated to reachable=false on SSH probe failure"
        );
        assert!(cached.updated_at.is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn wsl_early_return_queued_cancel_and_mkdir_failure_commit_to_ledger() {
        let dir = std::env::temp_dir().join(format!("mira-wsl-early-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("mira_no_such_user@127.0.0.1".to_string()),
                ..Default::default()
            },
        );

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), true, false);
        let jobs = JobRegistry::new();
        let runner = WslRunner::new(
            Arc::new(RwLock::new(cfg)),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            telemetry,
        );

        // Hold per-node GPU lock so both warm media and workflow jobs queue and cancel deterministically.
        let gpu_lock = runner.node_gpu_lock("wsl_cuda");
        let held = gpu_lock.lock().await;

        let img_id = runner
            .spawn_image_job_on_node(
                Some("wsl_cuda"),
                crate::wsl::ImageGenRequest {
                    prompt: "queued cancel image".into(),
                    node: Some("wsl_cuda".into()),
                    negative_prompt: None,
                    model: Some("Tongyi-MAI/Z-Image-Turbo".into()),
                    width: Some(512),
                    height: Some(512),
                    explicit_size: None,
                    steps: Some(4),
                    guidance: Some(0.0),
                    seed: None,
                    lora: None,
                    lora_scale: 1.0,
                    loras: Vec::new(),
                    compare_group: None,
                    character: None,
                    characters: Vec::new(),
                    input_image_base64: None,
                    input_images_base64: Vec::new(),
                    ref_artifacts: Vec::new(),
                    strength: None,
                    encoder: None,
                    response_format: None,
                    sync: None,
                },
            )
            .unwrap();
        let wf_id = runner
            .spawn_workflow_job_on_node(
                Some("wsl_cuda"),
                crate::wsl::WorkflowRunRequest {
                    name: "queued-wf".into(),
                    script: "print('hi')".into(),
                    node: Some("wsl_cuda".into()),
                    args: Vec::new(),
                    input_files: Vec::new(),
                    modality: "workflow".into(),
                    model: None,
                    timeout_secs: 60,
                },
            )
            .unwrap();

        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(jobs.cancel_job(&img_id));
        assert!(jobs.cancel_job(&wf_id));

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let done_img = jobs
                .get(&img_id)
                .is_some_and(|j| crate::jobs::is_terminal_status(&j.status));
            let done_wf = jobs
                .get(&wf_id)
                .is_some_and(|j| crate::jobs::is_terminal_status(&j.status));
            if done_img && done_wf {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert_eq!(jobs.get(&img_id).unwrap().status, "cancelled");
        assert_eq!(jobs.get(&wf_id).unwrap().status, "cancelled");
        assert_eq!(
            ledger
                .get_job(&img_id)
                .unwrap()
                .expect("warm media queued cancel must commit to SQLite")
                .status,
            "cancelled"
        );
        assert_eq!(
            ledger
                .get_job(&wf_id)
                .unwrap()
                .expect("workflow queued cancel must commit to SQLite")
                .status,
            "cancelled"
        );

        drop(held);

        // Also test create_dir_all failure (outputs_dir is a regular file) for warm media
        let blocker_file = dir.join("not-a-dir");
        fs::write(&blocker_file, b"file").unwrap();
        let mut cfg2 = MiraConfig::default();
        cfg2.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg2.storage.outputs_dir = blocker_file.to_string_lossy().into_owned();
        cfg2.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg2.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("mira_no_such_user@127.0.0.1".to_string()),
                ..Default::default()
            },
        );
        let arbiter2 = Arbiter::new(cfg2.llm.clone());
        let telemetry2 = TelemetryHub::new(arbiter2, Arc::clone(&ledger), true, false);
        let runner2 = WslRunner::new(
            Arc::new(RwLock::new(cfg2)),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            telemetry2,
        );
        let img_fail_id = runner2
            .spawn_image_job_on_node(
                Some("wsl_cuda"),
                crate::wsl::ImageGenRequest {
                    prompt: "mkdir fail image".into(),
                    node: Some("wsl_cuda".into()),
                    negative_prompt: None,
                    model: Some("Tongyi-MAI/Z-Image-Turbo".into()),
                    width: Some(512),
                    height: Some(512),
                    explicit_size: None,
                    steps: Some(4),
                    guidance: Some(0.0),
                    seed: None,
                    lora: None,
                    lora_scale: 1.0,
                    loras: Vec::new(),
                    compare_group: None,
                    character: None,
                    characters: Vec::new(),
                    input_image_base64: None,
                    input_images_base64: Vec::new(),
                    ref_artifacts: Vec::new(),
                    strength: None,
                    encoder: None,
                    response_format: None,
                    sync: None,
                },
            )
            .unwrap();
        let deadline2 = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline2 {
            if jobs
                .get(&img_fail_id)
                .is_some_and(|j| crate::jobs::is_terminal_status(&j.status))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert_eq!(jobs.get(&img_fail_id).unwrap().status, "failed");
        assert_eq!(
            ledger
                .get_job(&img_fail_id)
                .unwrap()
                .expect("warm media create_dir_all failure must commit to SQLite")
                .status,
            "failed"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn conditional_remote_cleanup_preserves_dir_only_when_inference_succeeded_and_fetch_failed() {
        // Inference succeeded + fetch failed -> MUST preserve `/tmp/mira-jobs/{job_id}`!
        assert!(!should_clean_remote_job_dir(false, false, true, false));
        // Inference succeeded + fetch succeeded -> clean up!
        assert!(should_clean_remote_job_dir(false, false, true, true));
        // Inference failed / cancelled / timed out -> clean up!
        assert!(should_clean_remote_job_dir(false, false, false, false));
        assert!(should_clean_remote_job_dir(true, false, true, false));
        assert!(should_clean_remote_job_dir(false, true, true, false));
    }

    #[tokio::test]
    async fn fetch_remote_job_artifacts_rejects_unsafe_job_id_before_ssh() {
        let dir = std::env::temp_dir().join(format!("mira-wsl-unsafe-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), false, false);
        let jobs = JobRegistry::new();
        let runner = WslRunner::new(Arc::new(RwLock::new(cfg)), jobs, ledger, telemetry);

        let res = runner
            .fetch_remote_job_artifacts("wsl_cuda", "../etc", &dir)
            .await;
        assert!(matches!(res, Err(WslRemoteFetchError::Transient(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn soft_vram_release_commands_prefer_http_free_with_vram_poll_and_kill_fallback() {
        let comfy = build_soft_release_comfy_cmd();
        assert!(comfy.contains("http://127.0.0.1:18189/free"));
        assert!(comfy.contains("\"unload_models\":true"));
        assert!(comfy.contains("\"free_memory\":true"));
        assert!(comfy.contains("http://127.0.0.1:18189/system_stats"));
        assert!(comfy.contains("torch_vram_total"));
        assert!(comfy.contains("else"));
        assert!(comfy.contains("/tmp/mira-comfy-h3/pgid"));

        let preflight = build_warm_preflight_cmd();
        assert!(preflight.contains("http://127.0.0.1:18189/free"));
        assert!(preflight.contains("http://127.0.0.1:18091/health"));
    }

    #[tokio::test]
    async fn handle_wsl_worker_line_emits_ephemeral_preview_without_polluting_logs() {
        let jobs = JobRegistry::new();
        let _cancel = jobs.create_job(
            "img-wsl-prev".into(),
            "image".into(),
            "wsl_cuda".into(),
            "wsl/minimax-h3-image".into(),
        );
        let mut rx = jobs.subscribe("img-wsl-prev").unwrap();
        let mut last_step = None;
        let mut last_total = None;

        handle_wsl_worker_line(
            &jobs,
            "img-wsl-prev",
            r#"MIRA_PROGRESS {"step":3,"total":6,"pct":50.0,"phase":"sampling step 3/6"}"#,
            &mut last_step,
            &mut last_total,
        );
        assert_eq!(last_step, Some(3));
        assert_eq!(last_total, Some(6));

        let data_url = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
        handle_wsl_worker_line(
            &jobs,
            "img-wsl-prev",
            &format!("MIRA_PREVIEW {data_url}"),
            &mut last_step,
            &mut last_total,
        );

        let ev1 = rx.recv().await.unwrap();
        assert_eq!(ev1.kind, "status");
        let ev2 = rx.recv().await.unwrap();
        assert_eq!(ev2.kind, "log");
        let ev3 = rx.recv().await.unwrap();
        assert_eq!(ev3.kind, "preview");
        let payload = ev3.data.unwrap();
        assert_eq!(payload["data_url"], data_url);
        assert_eq!(payload["step"], 3);
        assert_eq!(payload["total"], 6);

        let job = jobs.get("img-wsl-prev").unwrap();
        assert_eq!(
            job.logs.len(),
            1,
            "MIRA_PREVIEW line must not pollute job logs"
        );
        assert!(!job.logs[0].contains("MIRA_PREVIEW"));
    }

    #[test]
    fn comfy_binary_preview_frame_extraction_and_ref_dedup_python_contract() {
        let worker_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("workers")
            .join("wsl_comfy_h3.py");
        let py = r#"
import base64, hashlib, importlib.util, struct, sys
spec = importlib.util.spec_from_file_location("wsl_comfy_h3", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

jpg = b"\xff\xd8\xff\xe0JFIF-preview"
assert mod.extract_comfy_binary_preview(struct.pack(">II", 1, 1) + jpg) == "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")

png = b"\x89PNG\r\n\x1a\nPNG-preview"
assert mod.extract_comfy_binary_preview(struct.pack(">II", 1, 2) + png) == "data:image/png;base64," + base64.b64encode(png).decode("ascii")

meta = b'{"node":"38"}'
assert mod.extract_comfy_binary_preview(struct.pack(">II", 4, len(meta)) + meta + jpg) == "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
assert mod.extract_comfy_binary_preview(b"short") is None
assert mod.extract_comfy_binary_preview(struct.pack(">II", 9, 1) + jpg) is None

w = mod.ComfyWsProgressWatcher("c1", {})
w.prompt_id = "p1"
assert not w.done_event.is_set()
w._handle_msg({"type": "executing", "data": {"prompt_id": "p1", "node": None}})
assert w.done_event.is_set()

assert mod.dedup_ref_filename(b"ref-bytes") == hashlib.sha256(b"ref-bytes").hexdigest() + ".png"
assert mod.dedup_ref_filename(jpg) == hashlib.sha256(jpg).hexdigest() + ".jpg"
webp = b"RIFF1234WEBPdata"
assert mod.dedup_ref_filename(webp) == hashlib.sha256(webp).hexdigest() + ".webp"

assert mod.compute_ref_cap_dimensions(960, 1280) is None
assert mod.compute_ref_cap_dimensions(1728, 2784) == (960, 1536)
capped_tall = mod.compute_ref_cap_dimensions(909, 2000)
assert capped_tall is not None and capped_tall[0] >= 768 and capped_tall[1] <= 2048

orig_pick = mod.pick_option
try:
    mod.pick_option = lambda cls, key, pref: pref[0] if cls == "UnetLoaderGGUFAdvanced" else None
    cls, inp, name = mod.resolve_unet_node(["MiniMax-H3-Image-Pruned-Q4_K_M.gguf"], [], patch_on_device=True)
    assert cls == "UnetLoaderGGUFAdvanced"
    assert inp["patch_dtype"] == "bfloat16" and inp["patch_on_device"] is True
    cls2, inp2, _ = mod.resolve_unet_node(["MiniMax-H3-Image-Pruned-Q4_K_M.gguf"], [], patch_on_device=False)
    assert cls2 == "UnetLoaderGGUFAdvanced" and inp2["patch_on_device"] is False
    mod.pick_option = lambda cls, key, pref: pref[0] if cls == "UnetLoaderGGUF" else None
    cls3, inp3, _ = mod.resolve_unet_node(["MiniMax-H3-Image-Pruned-Q4_K_M.gguf"], [], patch_on_device=True)
    assert cls3 == "UnetLoaderGGUF" and "patch_on_device" not in inp3
finally:
    mod.pick_option = orig_pick
"#;
        let out = std::process::Command::new("python3")
            .args(["-B", "-c", py])
            .arg(&worker_path)
            .output()
            .expect("python3 must run ComfyUI worker contract test");
        assert!(
            out.status.success(),
            "ComfyUI preview/dedup test failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn remote_ref_cap_and_payload_dedup_behavior() {
        assert_eq!(compute_remote_ref_max_edge(960, 1280), None);
        assert_eq!(compute_remote_ref_max_edge(1536, 1024), None);
        assert_eq!(compute_remote_ref_max_edge(1728, 2784), Some(1536));
        // Tall 909x2000 preserves short edge >= 768 by capping long edge at ~1690 instead of 1536.
        assert_eq!(compute_remote_ref_max_edge(909, 2000), Some(1690));
        // Extreme 909x5000 clamps at hard max 2048.
        assert_eq!(compute_remote_ref_max_edge(909, 5000), Some(2048));

        let mut multi = serde_json::json!({
            "input_image_base64": "YWJj",
            "input_images_base64": ["YWJj", "ZGVm"],
        });
        let _ = optimize_comfy_h3_payload_refs(&mut multi);
        assert_eq!(multi["input_image_base64"], "");
        assert_eq!(
            multi["input_images_base64"],
            serde_json::json!(["YWJj", "ZGVm"])
        );

        let mut single = serde_json::json!({
            "input_image_base64": "YWJj",
            "input_images_base64": ["YWJj"],
        });
        let _ = optimize_comfy_h3_payload_refs(&mut single);
        assert_eq!(single["input_image_base64"], "YWJj");
        assert_eq!(single["input_images_base64"], serde_json::json!([]));
    }
}
