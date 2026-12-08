use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::watch;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::jobs::JobRegistry;
use crate::ledger::{JobRecord, Ledger};
use crate::nodes::{
    DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS, DEFAULT_COLAB_IDLE_TIMEOUT_MIN, active_colab_gate_node,
    deserialize_opt_string_vec_flexible, deserialize_opt_u32_flexible,
    deserialize_opt_u64_flexible, normalize_accelerator_order,
};
use crate::telemetry::{ColabTelemetry, TelemetryHub};
use crate::wsl::{ImageGenRequest, VideoGenRequest};

pub const COLAB_IMAGE_DEFAULT_MODEL: &str = "colab/minimax-h3-image";
pub const COLAB_VIDEO_DEFAULT_MODEL: &str = "colab/minimax-h3-video";
pub const COLAB_SULPHUR3_MODEL: &str = "colab/sulphur-3";

pub const H3_CLIP_NVFP4: &str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
pub const H3_CLIP_INT8: &str = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub const H3_IMAGE_UNET: &str = "minimax_h3_image_pruned_int8_convrot.safetensors";
pub const H3_IMAGE_VAE: &str = "minimax_h3_image_vae_fp16.safetensors";
pub const H3_VIDEO_UNET: &str = "minimax_h3_fl2va_pruned_int8_convrot.safetensors";
pub const SULPHUR3_VIDEO_UNET: &str = "s3.safetensors";
pub const H3_VIDEO_VAE_INT8: &str = "minimax_h3_video_vae_int8_convrot.safetensors";
pub const H3_AUDIO_VAE: &str = "minimax_h3_audio_vae_fp32.safetensors";
pub const H3_VIDEO_TURBO_LORA: &str = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";

const MAX_CONSECUTIVE_POLL_ERRORS: u32 = 3;

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ColabWakeOptions {
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_vec_flexible")]
    pub accelerator_order: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_opt_u64_flexible")]
    pub fallback_timeout_secs: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_opt_u32_flexible")]
    pub idle_timeout_min: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColabExposedModel {
    pub id: String,
    pub max_model_len: Option<u64>,
    pub on_demand: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct CuLedgerFile {
    #[serde(default)]
    balance: Option<f64>,
    #[serde(default)]
    per_day: std::collections::BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ColabStatusDetail {
    pub enabled: bool,
    pub reachable: bool,
    pub base_url: String,
    pub state: String,
    pub profile: Option<String>,
    pub reason: Option<String>,
    pub cu_balance: Option<f64>,
    pub cu_today: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct ColabRuntimeCache {
    pub reachable: bool,
    pub state: String,
    pub vlm_models: Vec<String>,
    pub vlm_context: Option<u64>,
    pub vlm_state: Option<String>,
}

struct CachedUsage {
    balance: Option<f64>,
    fetched_at: Instant,
}

pub struct ColabClient {
    config: Arc<RwLock<MiraConfig>>,
    http: reqwest::Client,
    telemetry: Arc<TelemetryHub>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
    outputs_dir: PathBuf,
    cached_usage: Mutex<Option<CachedUsage>>,
    runtime_cache: RwLock<ColabRuntimeCache>,
    wake_lock: tokio::sync::Mutex<()>,
    /// Single-source GPU VRAM lease: shared read guards for concurrent VLM streams,
    /// exclusive write guard for ComfyUI image/video runs. Strict lock order: gpu_lease -> wake_lock.
    gpu_lease: Arc<tokio::sync::RwLock<()>>,
    poll_interval: Duration,
}

impl ColabClient {
    pub fn new(
        config: Arc<RwLock<MiraConfig>>,
        telemetry: Arc<TelemetryHub>,
        jobs: Arc<JobRegistry>,
        ledger: Arc<Ledger>,
        outputs_dir: PathBuf,
    ) -> Arc<Self> {
        Self::new_with_poll_interval(
            config,
            telemetry,
            jobs,
            ledger,
            outputs_dir,
            Duration::from_secs(2),
        )
    }

    pub fn new_with_poll_interval(
        config: Arc<RwLock<MiraConfig>>,
        telemetry: Arc<TelemetryHub>,
        jobs: Arc<JobRegistry>,
        ledger: Arc<Ledger>,
        outputs_dir: PathBuf,
        poll_interval: Duration,
    ) -> Arc<Self> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .build()
            .expect("failed to build colab reqwest client");
        Arc::new(Self {
            config,
            http,
            telemetry,
            jobs,
            ledger,
            outputs_dir,
            cached_usage: Mutex::new(None),
            runtime_cache: RwLock::new(ColabRuntimeCache::default()),
            wake_lock: tokio::sync::Mutex::new(()),
            gpu_lease: Arc::new(tokio::sync::RwLock::new(())),
            poll_interval,
        })
    }

    /// Acquire a shared Colab VLM GPU lease (mutually exclusive with ComfyUI media runs)
    /// and ensure the Colab VM & VLM are ready before streaming.
    pub async fn acquire_vlm_lease(&self) -> Result<tokio::sync::OwnedRwLockReadGuard<()>> {
        let lease = Arc::clone(&self.gpu_lease).read_owned().await;
        self.ensure_vlm_ready().await?;
        Ok(lease)
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.http
    }

    pub fn runtime_snapshot(&self) -> ColabRuntimeCache {
        self.runtime_cache.read().unwrap().clone()
    }

    fn active_node(&self) -> Option<NodeConfig> {
        let guard = self.config.read().unwrap();
        active_colab_gate_node(&guard).map(|(_, cfg)| cfg)
    }

    pub fn state_dir(&self) -> PathBuf {
        self.active_node()
            .and_then(|c| c.model_cache_dir)
            .map(|p| expand_tilde(&p))
            .unwrap_or_else(|| expand_tilde("~/.local/share/vpipe-colab"))
    }

    pub fn is_enabled(&self) -> bool {
        self.active_node().is_some_and(|c| c.enabled)
    }

    pub fn base_url(&self) -> Result<String> {
        let cfg = self
            .active_node()
            .filter(|c| c.enabled)
            .ok_or_else(|| anyhow!("Colab gate node is disabled in mira.toml"))?;
        Ok(cfg
            .base_url
            .unwrap_or_else(|| "http://127.0.0.1:18788".to_string())
            .trim_end_matches('/')
            .to_string())
    }

    /// Zero-I/O lookup for `GET /v1/models`. Whenever the Colab gate node is enabled,
    /// exposes `colab/<model>` (defaulting to `colab/qwen3.8-27b-heretic`) with
    /// `on_demand = true` until both the Colab VM and VLM are ready.
    pub fn exposed_vlm_models(&self) -> Vec<ColabExposedModel> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let cache = self.runtime_cache.read().unwrap();
        let vlm_ready = cache.state == "ready" && cache.vlm_state.as_deref() == Some("ready");
        let models = if cache.vlm_models.is_empty() {
            vec!["qwen3.8-27b-heretic".to_string()]
        } else {
            cache.vlm_models.clone()
        };
        let max_model_len = cache.vlm_context.or(Some(131072));
        models
            .into_iter()
            .map(|m| ColabExposedModel {
                id: format!("colab/{m}"),
                max_model_len,
                on_demand: !vlm_ready,
            })
            .collect()
    }

    /// Zero-I/O check used when a `/v1/chat/completions` request names a model that is not a
    /// local Splash model (e.g. `qwen3.8-27b-heretic`).
    pub fn matches_unprefixed_vlm_model(&self, model: &str) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let cache = self.runtime_cache.read().unwrap();
        if cache.vlm_models.iter().any(|m| m == model) {
            return true;
        }
        model == "qwen3.8-27b-heretic"
    }

    fn update_runtime_from_status(
        &self,
        reachable: bool,
        state: &str,
        status_json: Option<&serde_json::Value>,
        discovered_models: Option<Vec<String>>,
    ) {
        let mut cache = self.runtime_cache.write().unwrap();
        cache.reachable = reachable;
        cache.state = state.to_string();
        if let Some(vlm) = status_json.and_then(|j| j.get("vlm")) {
            if let Some(vs) = vlm.get("state").and_then(|v| v.as_str()) {
                cache.vlm_state = Some(vs.to_string());
            }
            if let Some(ctx) = vlm.get("context").and_then(|v| v.as_u64()) {
                cache.vlm_context = Some(ctx);
            }
            if let Some(m) = vlm
                .get("model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                && !cache.vlm_models.iter().any(|x| x == m)
            {
                cache.vlm_models.push(m.to_string());
            }
        }
        if let Some(models) = discovered_models
            && !models.is_empty()
        {
            cache.vlm_models = models;
        }
    }

    async fn read_local_cu_ledger(&self) -> (Option<f64>, Option<f64>) {
        let path = self.state_dir().join("cu_ledger.json");
        let Ok(raw) = tokio::fs::read_to_string(&path).await else {
            return (None, None);
        };
        let Ok(parsed) = serde_json::from_str::<CuLedgerFile>(&raw) else {
            return (None, None);
        };
        let today = chrono::Local::now().format("%Y-%m-%d").to_string();
        let cu_today = parsed.per_day.get(&today).copied();
        (parsed.balance, cu_today)
    }

    /// Query `colab usage` (cached for 120s unless forced) so account switches reflect live CU immediately.
    async fn query_cli_balance(&self, force: bool) -> Option<f64> {
        if !force {
            let guard = self.cached_usage.lock().unwrap();
            if let Some(c) = guard.as_ref()
                && c.fetched_at.elapsed() < Duration::from_secs(120)
            {
                return c.balance;
            }
        }
        let colab_bin = {
            let local = expand_tilde("~/.local/bin/colab");
            if local.is_file() {
                local
            } else {
                PathBuf::from("colab")
            }
        };
        let out = tokio::time::timeout(
            Duration::from_secs(8),
            Command::new(&colab_bin).arg("usage").output(),
        )
        .await
        .ok()
        .and_then(|r| r.ok());

        let parsed = out.and_then(|o| {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            parse_colab_usage_balance(&combined)
        });

        let mut guard = self.cached_usage.lock().unwrap();
        if parsed.is_some() || guard.is_none() {
            *guard = Some(CachedUsage {
                balance: parsed,
                fetched_at: Instant::now(),
            });
        }
        guard.as_ref().and_then(|c| c.balance)
    }

    async fn session_log_len(&self) -> u64 {
        tokio::fs::metadata(self.state_dir().join("session.log"))
            .await
            .map(|m| m.len())
            .unwrap_or(0)
    }

    async fn read_session_log_since(&self, offset: &mut u64) -> Vec<String> {
        let path = self.state_dir().join("session.log");
        let start_offset = *offset;
        let res = tokio::task::spawn_blocking(move || -> (u64, Vec<String>) {
            let Ok(mut file) = fs::File::open(&path) else {
                return (start_offset, Vec::new());
            };
            let Ok(meta) = file.metadata() else {
                return (start_offset, Vec::new());
            };
            let len = meta.len();
            let mut cur = if len < start_offset {
                // Gate truncated session.log at the start of a fresh boot.
                0
            } else {
                start_offset
            };
            if len == cur {
                return (cur, Vec::new());
            }
            if file.seek(SeekFrom::Start(cur)).is_err() {
                return (cur, Vec::new());
            }
            let to_read = (len - cur).min(64 * 1024) as usize;
            let mut buf = vec![0u8; to_read];
            let Ok(n) = file.read(&mut buf) else {
                return (cur, Vec::new());
            };
            cur += n as u64;
            let lines = String::from_utf8_lossy(&buf[..n])
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(ToString::to_string)
                .collect();
            (cur, lines)
        })
        .await;
        match res {
            Ok((next_offset, lines)) => {
                *offset = next_offset;
                lines
            }
            Err(_) => Vec::new(),
        }
    }

    async fn read_session_log_tail(&self, max_lines: usize) -> Vec<String> {
        let path = self.state_dir().join("session.log");
        let Ok(raw) = tokio::fs::read_to_string(&path).await else {
            return Vec::new();
        };
        let lines: Vec<String> = raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(ToString::to_string)
            .collect();
        let start = lines.len().saturating_sub(max_lines);
        lines[start..].to_vec()
    }

    async fn read_local_session_meta(&self) -> (Option<String>, Option<String>) {
        let path = self.state_dir().join("session.json");
        let Ok(raw) = tokio::fs::read_to_string(&path).await else {
            return (None, None);
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return (None, None);
        };
        let profile = val
            .get("profile")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let reason = val
            .get("reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        (profile, reason)
    }

    async fn fetch_v1_models(&self, base: &str) -> Option<Vec<String>> {
        let resp = self
            .http
            .get(format!("{base}/v1/models"))
            .timeout(Duration::from_millis(1500))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body = resp.json::<serde_json::Value>().await.ok()?;
        let ids: Vec<String> = body
            .get("data")
            .and_then(|v| v.as_array())?
            .iter()
            .filter_map(|m| m.get("id").and_then(|id| id.as_str()))
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if ids.is_empty() { None } else { Some(ids) }
    }

    pub async fn probe(&self, force_cu: bool) -> ColabStatusDetail {
        let Ok(base) = self.base_url() else {
            self.update_runtime_from_status(false, "disabled", None, None);
            let snap = ColabTelemetry {
                enabled: false,
                state: "disabled".to_string(),
                gpu_model: None,
                cu_balance: None,
                cu_today: None,
                profile: None,
                detail: None,
            };
            self.telemetry.update_colab(snap);
            return ColabStatusDetail {
                enabled: false,
                reachable: false,
                base_url: String::new(),
                state: "disabled".to_string(),
                profile: None,
                reason: None,
                cu_balance: None,
                cu_today: None,
            };
        };

        let ((ledger_balance, cu_today), cli_balance, (profile, reason), resp) = tokio::join!(
            self.read_local_cu_ledger(),
            self.query_cli_balance(force_cu),
            self.read_local_session_meta(),
            self.http
                .get(format!("{base}/_gate/status"))
                .timeout(Duration::from_millis(1500))
                .send()
        );
        let cu_balance = cli_balance.or(ledger_balance);

        let (reachable, state, gpu_model, status_json) = match resp {
            Ok(r) if r.status().is_success() => {
                let data = r.json::<serde_json::Value>().await.unwrap_or_default();
                let st = data
                    .get("state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("sleeping")
                    .to_string();
                let accel = data
                    .get("accelerator")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let cands = data
                    .get("accelerator_candidates")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str())
                            .collect::<Vec<_>>()
                            .join(" → ")
                    })
                    .filter(|s| !s.is_empty());
                let configured_order = self
                    .active_node()
                    .and_then(|n| n.accelerator_order)
                    .filter(|v| !v.is_empty())
                    .map(|v| v.join(" → "));
                let gpu = if matches!(
                    st.as_str(),
                    "ready" | "waking" | "allocating" | "installing" | "downloading" | "booting"
                ) {
                    accel.or(cands).or(configured_order)
                } else {
                    configured_order.or(cands).or(accel)
                };
                (true, st, gpu, Some(data))
            }
            _ => (false, "offline".to_string(), profile.clone(), None),
        };

        let discovered_models = if reachable && state == "ready" {
            self.fetch_v1_models(&base).await
        } else {
            None
        };
        self.update_runtime_from_status(reachable, &state, status_json.as_ref(), discovered_models);

        let snap = ColabTelemetry {
            enabled: true,
            state: state.clone(),
            gpu_model,
            cu_balance,
            cu_today,
            profile: profile.clone(),
            detail: reason.clone(),
        };
        self.telemetry.update_colab(snap);

        ColabStatusDetail {
            enabled: true,
            reachable,
            base_url: base,
            state,
            profile,
            reason,
            cu_balance,
            cu_today,
        }
    }

    pub async fn workflows_overview(&self) -> serde_json::Value {
        let Ok(base) = self.base_url() else {
            return serde_json::json!({
                "enabled": false,
                "reachable": false,
                "base_url": "",
                "state": "disabled",
                "profile": null,
                "accelerator": null,
                "accelerator_candidates": [],
                "workflows": [],
                "vlm": null,
            });
        };

        let status_fut = self
            .http
            .get(format!("{base}/_gate/status"))
            .timeout(Duration::from_secs(4))
            .send();
        let profiles_fut = self
            .http
            .get(format!("{base}/_gate/profiles"))
            .timeout(Duration::from_secs(4))
            .send();
        let (status_res, profiles_res) = tokio::join!(status_fut, profiles_fut);

        let status_json = match status_res {
            Ok(r) if r.status().is_success() => r.json::<serde_json::Value>().await.ok(),
            _ => None,
        };
        let profiles_json = match profiles_res {
            Ok(r) if r.status().is_success() => r.json::<serde_json::Value>().await.ok(),
            _ => None,
        };

        let reachable = status_json.is_some();
        let state = status_json
            .as_ref()
            .and_then(|s| s.get("state"))
            .and_then(|v| v.as_str())
            .unwrap_or(if reachable { "sleeping" } else { "offline" })
            .to_string();
        let active_profile = status_json
            .as_ref()
            .and_then(|s| s.get("profile"))
            .and_then(|v| v.as_str())
            .or_else(|| {
                profiles_json
                    .as_ref()
                    .and_then(|p| p.get("default"))
                    .and_then(|v| v.as_str())
            })
            .map(ToString::to_string);
        let accelerator = status_json
            .as_ref()
            .and_then(|s| s.get("accelerator"))
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let accelerator_candidates = status_json
            .as_ref()
            .and_then(|s| s.get("accelerator_candidates"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!([]));
        let vlm = status_json
            .as_ref()
            .and_then(|s| s.get("vlm"))
            .cloned()
            .unwrap_or(serde_json::Value::Null);

        let discovered_models = if reachable && state == "ready" {
            self.fetch_v1_models(&base).await
        } else {
            None
        };
        self.update_runtime_from_status(reachable, &state, status_json.as_ref(), discovered_models);

        let mut workflows = Vec::new();
        if let Some(profiles) = profiles_json
            .as_ref()
            .and_then(|p| p.get("profiles"))
            .and_then(|v| v.as_array())
        {
            for prof in profiles {
                let prof_id = prof.get("id").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(ref active) = active_profile
                    && !active.is_empty()
                    && profiles.len() > 1
                    && prof_id != active
                {
                    continue;
                }
                if let Some(wfs) = prof.get("workflows").and_then(|v| v.as_array()) {
                    for wf in wfs {
                        let mut item = wf.clone();
                        if let Some(obj) = item.as_object_mut() {
                            obj.insert(
                                "profile".to_string(),
                                serde_json::Value::String(prof_id.to_string()),
                            );
                        }
                        workflows.push(item);
                    }
                }
            }
        }

        serde_json::json!({
            "enabled": true,
            "reachable": reachable,
            "base_url": base,
            "state": state,
            "profile": active_profile,
            "accelerator": accelerator,
            "accelerator_candidates": accelerator_candidates,
            "workflows": workflows,
            "vlm": vlm,
        })
    }

    pub async fn vlm_action(&self, action: &str) -> Result<serde_json::Value> {
        let base = self.base_url()?;
        match action {
            "status" => {
                let resp = self
                    .http
                    .get(format!("{base}/_gate/status"))
                    .timeout(Duration::from_secs(4))
                    .send()
                    .await?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    return Err(anyhow!("Colab gate status failed ({status}): {text}"));
                }
                let data: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
                let st = data
                    .get("state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                self.update_runtime_from_status(true, st, Some(&data), None);
                let vlm = data.get("vlm").cloned().unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "ok": true,
                    "state": st,
                    "vlm": vlm,
                }))
            }
            "load" | "unload" | "sleep" | "wake" => {
                info!(action, "forwarding VLM lifecycle action to Colab gate");
                let timeout = if action == "load" {
                    Duration::from_secs(900)
                } else if action == "wake" {
                    Duration::from_secs(300)
                } else {
                    Duration::from_secs(30)
                };
                let resp = self
                    .http
                    .post(format!("{base}/_gate/vlm/{action}"))
                    .timeout(timeout)
                    .send()
                    .await?;
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                let _ = self.probe(false).await;
                if status.is_success() {
                    Ok(serde_json::from_str(&text)
                        .unwrap_or_else(|_| serde_json::json!({ "ok": true, "raw": text })))
                } else {
                    Err(anyhow!(
                        "Colab gate VLM '{action}' failed ({status}): {text}"
                    ))
                }
            }
            _ => Err(anyhow!(
                "unsupported VLM action '{action}'; expected load, unload, sleep, wake, or status"
            )),
        }
    }

    async fn fetch_gate_status(&self, base: &str) -> Result<serde_json::Value> {
        let resp = self
            .http
            .get(format!("{base}/_gate/status"))
            .timeout(Duration::from_secs(10))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(anyhow!("Colab gate status failed ({status}): {text}"));
        }
        let data: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| anyhow!("invalid JSON from Colab gate /_gate/status: {e}"))?;
        let st = data
            .get("state")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        self.update_runtime_from_status(true, st, Some(&data), None);
        Ok(data)
    }

    async fn wake_inner(
        &self,
        opts: ColabWakeOptions,
        refresh_probe: bool,
    ) -> Result<serde_json::Value> {
        let base = self.base_url()?;
        let node = self.active_node();
        let norm_order = normalize_accelerator_order(opts.accelerator_order)?;
        let accelerator_order = norm_order.or_else(|| {
            node.as_ref()
                .and_then(|n| n.accelerator_order.clone())
                .filter(|v| !v.is_empty())
        });
        let fallback_timeout_secs = opts
            .fallback_timeout_secs
            .or_else(|| node.as_ref().and_then(|n| n.fallback_timeout_secs))
            .unwrap_or(DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS);
        let idle_timeout_min = opts
            .idle_timeout_min
            .or_else(|| node.as_ref().and_then(|n| n.idle_timeout_min))
            .unwrap_or(DEFAULT_COLAB_IDLE_TIMEOUT_MIN);

        info!(
            profile = ?opts.profile,
            accelerator_order = ?accelerator_order,
            fallback_timeout_secs,
            idle_timeout_min,
            "sending wake to Colab gate"
        );
        let mut body = serde_json::json!({
            "fallback_timeout_secs": fallback_timeout_secs,
            "idle_timeout_min": idle_timeout_min,
        });
        if let Some(p) = opts.profile.filter(|s| !s.trim().is_empty()) {
            body["profile"] = serde_json::Value::String(p);
        }
        if let Some(order) = accelerator_order {
            body["accelerator_order"] = serde_json::json!(order);
        }
        let resp = self
            .http
            .post(format!("{base}/_gate/wake"))
            .json(&body)
            .timeout(Duration::from_secs(15))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if refresh_probe {
            let _ = self.probe(false).await;
        }
        if status.is_success() {
            Ok(serde_json::from_str(&text)
                .unwrap_or_else(|_| serde_json::json!({ "ok": true, "raw": text })))
        } else {
            Err(anyhow!("Colab gate wake failed ({status}): {text}"))
        }
    }

    pub async fn wake(&self, opts: ColabWakeOptions) -> Result<serde_json::Value> {
        self.wake_inner(opts, true).await
    }

    /// Ensure the Colab VM is awake AND the VLM is loaded before proxying `/v1/chat/completions`.
    /// Serialized by `wake_lock` so concurrent requests share a single cold boot + VLM load.
    pub async fn ensure_vlm_ready(&self) -> Result<()> {
        let base = self.base_url()?;
        let is_ready = |data: &serde_json::Value| -> bool {
            let gate_st = data.get("state").and_then(|v| v.as_str()).unwrap_or("");
            let vlm_st = data
                .pointer("/vlm/state")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            gate_st == "ready" && vlm_st == "ready"
        };

        if let Ok(st) = self.fetch_gate_status(&base).await
            && is_ready(&st)
        {
            return Ok(());
        }

        let _guard = self.wake_lock.lock().await;
        let mut status = self.fetch_gate_status(&base).await?;
        if is_ready(&status) {
            return Ok(());
        }

        // If a previous stop is still draining, wait briefly before waking.
        let stop_deadline = Instant::now() + Duration::from_secs(60);
        let mut consecutive_errors: u32 = 0;
        while status.get("state").and_then(|v| v.as_str()) == Some("stopping") {
            if Instant::now() >= stop_deadline {
                return Err(anyhow!("Colab gate remained in 'stopping' state"));
            }
            tokio::time::sleep(self.poll_interval).await;
            match self.fetch_gate_status(&base).await {
                Ok(s) => {
                    consecutive_errors = 0;
                    status = s;
                }
                Err(err) => {
                    consecutive_errors += 1;
                    if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                        return Err(err);
                    }
                    warn!(%err, consecutive_errors, "transient Colab gate status poll error during stopping wait; retrying");
                }
            }
        }

        let initial_state = status
            .get("state")
            .and_then(|v| v.as_str())
            .unwrap_or("sleeping");
        if matches!(initial_state, "sleeping" | "failed") {
            info!(
                state = initial_state,
                "auto-waking Colab VM for VLM request"
            );
            self.wake_inner(ColabWakeOptions::default(), false).await?;
            status = self.fetch_gate_status(&base).await?;
        }

        // Poll /_gate/status until VM state == ready
        let vm_deadline = Instant::now() + Duration::from_secs(1200);
        consecutive_errors = 0;
        loop {
            let st = status
                .get("state")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            if st == "ready" {
                break;
            }
            if matches!(st, "failed" | "sleeping") {
                let reason = status
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let tail = self.read_session_log_tail(12).await;
                return Err(anyhow!("{}", format_colab_boot_failure(st, reason, &tail)));
            }
            if Instant::now() >= vm_deadline {
                return Err(anyhow!(
                    "timed out waiting for Colab VM to become ready (last state={st})"
                ));
            }
            tokio::time::sleep(self.poll_interval).await;
            match self.fetch_gate_status(&base).await {
                Ok(s) => {
                    consecutive_errors = 0;
                    status = s;
                }
                Err(err) => {
                    consecutive_errors += 1;
                    if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                        return Err(err);
                    }
                    warn!(%err, consecutive_errors, "transient Colab gate status poll error while waiting for VM; retrying");
                }
            }
        }

        // VM is ready: ensure VLM is loaded/awake
        let vlm_state = status
            .pointer("/vlm/state")
            .and_then(|v| v.as_str())
            .unwrap_or("unloaded");
        if vlm_state == "ready" {
            return Ok(());
        }

        if vlm_state != "loading" {
            let action = if vlm_state == "sleeping" {
                "wake"
            } else {
                "load"
            };
            let timeout = if action == "load" {
                Duration::from_secs(900)
            } else {
                Duration::from_secs(300)
            };
            info!(
                vlm_state,
                action, "auto-loading Colab VLM before proxying chat"
            );
            // Best-effort free ComfyUI GPU cache so 27B VLM never collides with prior image/video VRAM
            let _ = self
                .http
                .post(format!("{base}/free"))
                .json(&serde_json::json!({ "unload_models": true, "free_memory": true }))
                .timeout(Duration::from_secs(5))
                .send()
                .await;
            let resp = self
                .http
                .post(format!("{base}/_gate/vlm/{action}"))
                .timeout(timeout)
                .send()
                .await?;
            let resp_status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if !resp_status.is_success() {
                return Err(anyhow!(
                    "Colab gate VLM '{action}' failed ({resp_status}): {text}"
                ));
            }
            if let Ok(vlm_json) = serde_json::from_str::<serde_json::Value>(&text)
                && vlm_json.get("state").and_then(|v| v.as_str()) == Some("ready")
            {
                let mut merged = status.clone();
                if let Some(obj) = merged.as_object_mut() {
                    obj.insert("vlm".to_string(), vlm_json);
                }
                self.update_runtime_from_status(true, "ready", Some(&merged), None);
                return Ok(());
            }
        }

        // Poll /_gate/status until VLM finishes loading
        let vlm_deadline = Instant::now() + Duration::from_secs(900);
        let mut vlm_poll_errors: u32 = 0;
        loop {
            status = match self.fetch_gate_status(&base).await {
                Ok(s) => {
                    vlm_poll_errors = 0;
                    s
                }
                Err(err) => {
                    vlm_poll_errors += 1;
                    if vlm_poll_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                        return Err(err);
                    }
                    warn!(%err, consecutive_errors = vlm_poll_errors, "transient Colab gate status poll error while loading VLM; retrying");
                    if Instant::now() >= vlm_deadline {
                        return Err(anyhow!("timed out waiting for Colab VLM to become ready"));
                    }
                    tokio::time::sleep(self.poll_interval).await;
                    continue;
                }
            };
            let st = status
                .get("state")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let vs = status
                .pointer("/vlm/state")
                .and_then(|v| v.as_str())
                .unwrap_or("unloaded");
            if st == "ready" && vs == "ready" {
                return Ok(());
            }
            if vs == "failed" {
                let err_msg = status
                    .pointer("/vlm/error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("VLM load failed");
                return Err(anyhow!("Colab VLM load failed: {err_msg}"));
            }
            if matches!(st, "sleeping" | "failed" | "stopping") {
                return Err(anyhow!(
                    "Colab VM left ready state while loading VLM (state={st})"
                ));
            }
            if Instant::now() >= vlm_deadline {
                return Err(anyhow!(
                    "timed out waiting for Colab VLM to become ready (last vlm state={vs})"
                ));
            }
            tokio::time::sleep(self.poll_interval).await;
        }
    }

    pub async fn stop(&self) -> Result<serde_json::Value> {
        let base = self.base_url()?;
        info!("sending stop to Colab gate");
        let resp = self
            .http
            .post(format!("{base}/_gate/stop"))
            .timeout(Duration::from_secs(15))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let _ = self.probe(true).await;
        if status.is_success() {
            Ok(serde_json::from_str(&text)
                .unwrap_or_else(|_| serde_json::json!({ "ok": true, "raw": text })))
        } else {
            if let Ok(st) = self.fetch_gate_status(&base).await
                && st.get("state").and_then(|v| v.as_str()) == Some("sleeping")
            {
                return Ok(serde_json::json!({
                    "ok": true,
                    "state": "sleeping",
                    "already_sleeping": true,
                }));
            }
            Err(anyhow!("Colab gate stop failed ({status}): {text}"))
        }
    }

    /// Best-effort interrupt of any active ComfyUI prompt on Colab.
    async fn interrupt_comfy(&self, base: &str) {
        let _ = self
            .http
            .post(format!("{base}/interrupt"))
            .timeout(Duration::from_secs(5))
            .send()
            .await;
    }

    /// Best-effort sleep of the Colab 27B VLM if it currently holds GPU VRAM.
    async fn sleep_vlm_if_holding_vram(
        &self,
        base: &str,
        status: &serde_json::Value,
        job_id: &str,
    ) {
        let vlm_state = status
            .pointer("/vlm/state")
            .and_then(|v| v.as_str())
            .unwrap_or("unloaded");
        if matches!(vlm_state, "ready" | "loading") {
            self.jobs.push_log(
                job_id,
                format!("[colab] VLM is '{vlm_state}'; sending best-effort /_gate/vlm/sleep to free VRAM"),
            );
            let _ = self
                .http
                .post(format!("{base}/_gate/vlm/sleep"))
                .timeout(Duration::from_secs(20))
                .send()
                .await;
        }
    }

    /// Auto-wake Colab VM if sleeping, free VLM VRAM if occupied, ensure workflow weights are fetched
    /// onto the VM, and verify ComfyUI `/system_stats` responds.
    /// Returns `(accelerator, initial_observed_cu_used)`.
    async fn ensure_comfy_ready(
        &self,
        base: &str,
        job_id: &str,
        workflow_id: &str,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(Option<String>, Option<f64>)> {
        let mut accelerator: Option<String>;
        let mut initial_cu_used: Option<f64>;

        // Hold wake_lock while ensuring VM is awake
        {
            let _wake_guard = self.wake_lock.lock().await;
            let mut status = self.fetch_gate_status(base).await?;

            // Drain any in-progress stop first
            let stop_deadline = Instant::now() + Duration::from_secs(60);
            let mut consecutive_errors: u32 = 0;
            while status.get("state").and_then(|v| v.as_str()) == Some("stopping") {
                if *cancel_rx.borrow() {
                    return Err(anyhow!("cancelled by user"));
                }
                if Instant::now() >= stop_deadline {
                    return Err(anyhow!("Colab gate remained in 'stopping' state"));
                }
                self.jobs
                    .set_progress(job_id, 4.0, "waiting for previous Colab stop".to_string());
                tokio::select! {
                    _ = tokio::time::sleep(self.poll_interval) => {}
                    _ = cancel_rx.changed() => return Err(anyhow!("cancelled by user")),
                }
                match self.fetch_gate_status(base).await {
                    Ok(s) => {
                        consecutive_errors = 0;
                        status = s;
                    }
                    Err(err) => {
                        consecutive_errors += 1;
                        if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                            return Err(err);
                        }
                        warn!(job_id, %err, consecutive_errors, "transient Colab status poll error during stopping drain; retrying");
                    }
                }
            }

            let mut log_offset = self.session_log_len().await;
            let mut recent_boot_lines: Vec<String> = Vec::new();
            let initial_state = status
                .get("state")
                .and_then(|v| v.as_str())
                .unwrap_or("sleeping")
                .to_string();
            if matches!(initial_state.as_str(), "sleeping" | "failed") {
                self.jobs
                    .set_progress(job_id, 5.0, "waking Colab GPU VM".to_string());
                self.jobs.push_log(
                    job_id,
                    format!(
                        "MIRA_PROGRESS {}",
                        serde_json::json!({ "step": 5, "total": 100, "pct": 5.0, "phase": "waking Colab GPU" })
                    ),
                );
                self.wake_inner(ColabWakeOptions::default(), false).await?;
                status = self.fetch_gate_status(base).await?;
            }

            let vm_deadline = Instant::now() + Duration::from_secs(1200);
            let mut last_logged_label = String::new();
            consecutive_errors = 0;
            loop {
                if *cancel_rx.borrow() {
                    return Err(anyhow!("cancelled by user"));
                }
                for line in self.read_session_log_since(&mut log_offset).await {
                    self.jobs.push_log(job_id, format!("[colab] {line}"));
                    recent_boot_lines.push(line);
                    if recent_boot_lines.len() > 16 {
                        recent_boot_lines.remove(0);
                    }
                }
                let st = status
                    .get("state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                accelerator = status
                    .get("accelerator")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                if st == "ready" {
                    initial_cu_used = extract_gate_cu_used(&status);
                    self.jobs.set_progress(
                        job_id,
                        30.0,
                        format!("Colab {} ready", accelerator.as_deref().unwrap_or("GPU")),
                    );
                    self.jobs.push_log(
                        job_id,
                        format!(
                            "[colab] VM ready (accelerator={})",
                            accelerator.as_deref().unwrap_or("unknown")
                        ),
                    );
                    break;
                }
                if matches!(st.as_str(), "failed" | "sleeping") {
                    let reason = status
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown");
                    let tail = if recent_boot_lines.is_empty() {
                        self.read_session_log_tail(12).await
                    } else {
                        recent_boot_lines.clone()
                    };
                    return Err(anyhow!("{}", format_colab_boot_failure(&st, reason, &tail)));
                }
                if Instant::now() >= vm_deadline {
                    return Err(anyhow!(
                        "timed out waiting for Colab VM to become ready (last state={st})"
                    ));
                }
                let pct = match st.as_str() {
                    "allocating" => 10.0,
                    "installing" => 18.0,
                    "downloading" => 24.0,
                    "booting" => 28.0,
                    _ => 12.0,
                };
                let label = match accelerator.as_deref().filter(|a| !a.is_empty()) {
                    Some(acc) => format!("Colab VM: {st} ({acc})"),
                    None => format!("Colab VM: {st}"),
                };
                if label != last_logged_label {
                    self.jobs.set_progress(job_id, pct, label.clone());
                    self.jobs.push_log(
                        job_id,
                        format!(
                            "MIRA_PROGRESS {}",
                            serde_json::json!({ "step": pct as u32, "total": 100, "pct": pct, "phase": label })
                        ),
                    );
                    last_logged_label = label;
                }
                tokio::select! {
                    _ = tokio::time::sleep(self.poll_interval) => {}
                    _ = cancel_rx.changed() => return Err(anyhow!("cancelled by user")),
                }
                match self.fetch_gate_status(base).await {
                    Ok(s) => {
                        consecutive_errors = 0;
                        status = s;
                    }
                    Err(err) => {
                        consecutive_errors += 1;
                        if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                            return Err(err);
                        }
                        warn!(job_id, %err, consecutive_errors, "transient Colab status poll error while booting VM; retrying");
                    }
                }
            }

            // Ensure VLM releases VRAM before ComfyUI runs
            self.sleep_vlm_if_holding_vram(base, &status, job_id).await;
        }

        // Ensure workflow weights are present on VM (/_gate/fetch for on-demand workflows like Sulphur-3)
        let fetch_deadline = Instant::now() + Duration::from_secs(900);
        let mut fetch_requested = false;
        let mut fetch_poll_errors: u32 = 0;
        loop {
            if *cancel_rx.borrow() {
                return Err(anyhow!("cancelled by user"));
            }
            let status = match self.fetch_gate_status(base).await {
                Ok(s) => {
                    fetch_poll_errors = 0;
                    s
                }
                Err(err) => {
                    fetch_poll_errors += 1;
                    if fetch_poll_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                        return Err(err);
                    }
                    warn!(job_id, %err, consecutive_errors = fetch_poll_errors, "transient Colab status poll error during weight fetch; retrying");
                    if Instant::now() >= fetch_deadline {
                        return Err(anyhow!(
                            "timed out waiting for Colab workflow weights '{workflow_id}'"
                        ));
                    }
                    tokio::select! {
                        _ = tokio::time::sleep(self.poll_interval) => {}
                        _ = cancel_rx.changed() => return Err(anyhow!("cancelled by user")),
                    }
                    continue;
                }
            };
            if initial_cu_used.is_none() {
                initial_cu_used = extract_gate_cu_used(&status);
            }
            if let Some(err_str) = status
                .pointer("/models/fetch_error")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                return Err(anyhow!("Colab model fetch error: {err_str}"));
            }
            let in_on_demand = status
                .pointer("/models/on_demand")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some(workflow_id)));
            let in_fetching = status
                .pointer("/models/fetching")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some(workflow_id)));
            let any_fetching = status
                .pointer("/models/fetching")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| !arr.is_empty());

            if !in_on_demand && !in_fetching {
                break;
            }
            if !any_fetching && !fetch_requested {
                self.jobs.set_progress(
                    job_id,
                    34.0,
                    format!("fetching Colab weights ({workflow_id})"),
                );
                self.jobs.push_log(
                    job_id,
                    format!("[colab] requesting on-demand workflow weights: {workflow_id}"),
                );
                let resp = self
                    .http
                    .post(format!("{base}/_gate/fetch"))
                    .json(&serde_json::json!({ "workflows": [workflow_id] }))
                    .timeout(Duration::from_secs(30))
                    .send()
                    .await?;
                let code = resp.status();
                let body_txt = resp.text().await.unwrap_or_default();
                if code.is_success() {
                    fetch_requested = true;
                } else if code.as_u16() == 409 && body_txt.contains("fetch_in_progress") {
                    // Join concurrent fetch cleanly
                } else {
                    return Err(anyhow!(
                        "Colab /_gate/fetch for '{workflow_id}' failed ({code}): {body_txt}"
                    ));
                }
            }
            if Instant::now() >= fetch_deadline {
                return Err(anyhow!(
                    "timed out waiting for Colab workflow weights '{workflow_id}'"
                ));
            }
            tokio::select! {
                _ = tokio::time::sleep(self.poll_interval) => {}
                _ = cancel_rx.changed() => return Err(anyhow!("cancelled by user")),
            }
        }

        // Verify ComfyUI /system_stats responds
        let stats_deadline = Instant::now() + Duration::from_secs(90);
        loop {
            if *cancel_rx.borrow() {
                return Err(anyhow!("cancelled by user"));
            }
            match self
                .http
                .get(format!("{base}/system_stats"))
                .timeout(Duration::from_secs(5))
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => break,
                _ => {
                    if Instant::now() >= stats_deadline {
                        return Err(anyhow!(
                            "Colab ComfyUI /system_stats did not respond in time"
                        ));
                    }
                    tokio::select! {
                        _ = tokio::time::sleep(self.poll_interval) => {}
                        _ = cancel_rx.changed() => return Err(anyhow!("cancelled by user")),
                    }
                }
            }
        }

        Ok((accelerator, initial_cu_used))
    }

    /// Detect available MiniMax H3 CLIP encoder on the live Colab ComfyUI instance
    /// via `GET {base}/object_info/CLIPLoader` (supports both G4 NVFP4 and A100/H100 INT8).
    async fn detect_h3_clip(&self, base: &str) -> String {
        let resp = self
            .http
            .get(format!("{base}/object_info/CLIPLoader"))
            .timeout(Duration::from_secs(10))
            .send()
            .await;
        let Ok(r) = resp else {
            return H3_CLIP_NVFP4.to_string();
        };
        if !r.status().is_success() {
            return H3_CLIP_NVFP4.to_string();
        }
        let Ok(body) = r.json::<serde_json::Value>().await else {
            return H3_CLIP_NVFP4.to_string();
        };
        let choices: Option<Vec<String>> = body
            .pointer("/CLIPLoader/input/required/clip_name/0")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(ToString::to_string))
                    .collect()
            });
        resolve_h3_encoder(choices.as_deref())
    }

    /// Upload a PNG/image payload to ComfyUI `POST {base}/upload/image` using content-addressed filename.
    async fn upload_comfy_image(&self, base: &str, raw: &[u8]) -> Result<String> {
        let mut hasher = Sha256::new();
        hasher.update(raw);
        let digest = hex_encode(&hasher.finalize());
        let filename = format!("mira_{}.png", &digest[..16]);
        let boundary = format!(
            "mira-{}",
            &Uuid::new_v4().to_string().replace('-', "")[..16]
        );

        let mut body = Vec::with_capacity(raw.len() + 512);
        write!(
            &mut body,
            "--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n\
             Content-Type: application/octet-stream\r\n\r\n"
        )?;
        body.extend_from_slice(raw);
        write!(&mut body, "\r\n--{boundary}--\r\n")?;

        let resp = self
            .http
            .post(format!("{base}/upload/image"))
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .context("failed to upload reference image to Colab ComfyUI")?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(anyhow!(
                "Colab ComfyUI /upload/image failed ({status}): {text}"
            ));
        }
        let parsed: serde_json::Value = serde_json::from_str(&text)
            .context("invalid JSON response from ComfyUI /upload/image")?;
        let name = parsed
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("ComfyUI /upload/image missing 'name': {text}"))?;
        let subfolder = parsed
            .get("subfolder")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if subfolder.is_empty() {
            Ok(name.to_string())
        } else {
            Ok(format!("{subfolder}/{name}"))
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn submit_and_wait_comfy(
        &self,
        base: &str,
        job_id: &str,
        graph: serde_json::Value,
        targets: &[String],
        expected_ext: &str,
        timeout: Duration,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(String, Vec<u8>, String)> {
        let prompt_id = Uuid::new_v4().to_string();
        let submit_payload = serde_json::json!({
            "prompt_id": prompt_id,
            "prompt": graph,
            "partial_execution_targets": targets,
        });
        let resp = self
            .http
            .post(format!("{base}/prompt"))
            .json(&submit_payload)
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .context("failed to submit prompt to Colab ComfyUI")?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(anyhow!("ComfyUI /prompt rejected ({status}): {text}"));
        }
        self.jobs.push_log(
            job_id,
            format!("[colab] ComfyUI prompt submitted: {prompt_id}"),
        );
        self.jobs
            .set_progress(job_id, 45.0, "generating on Colab GPU".to_string());

        let deadline = Instant::now() + timeout;
        let mut poll_ticks: u32 = 0;
        let mut consecutive_errors: u32 = 0;
        let record = loop {
            if *cancel_rx.borrow() {
                self.interrupt_comfy(base).await;
                return Err(anyhow!("cancelled by user"));
            }
            if Instant::now() >= deadline {
                self.interrupt_comfy(base).await;
                return Err(anyhow!(
                    "Colab ComfyUI prompt {prompt_id} timed out after {}s",
                    timeout.as_secs()
                ));
            }
            let hist_resp = self
                .http
                .get(format!("{base}/history/{prompt_id}"))
                .timeout(Duration::from_secs(15))
                .send()
                .await;
            match hist_resp {
                Ok(r) if r.status().is_success() => {
                    consecutive_errors = 0;
                    if let Ok(hist) = r.json::<serde_json::Value>().await
                        && let Some(rec) = hist.get(&prompt_id)
                        && !rec.is_null()
                    {
                        if rec.pointer("/status/status_str").and_then(|v| v.as_str())
                            == Some("error")
                        {
                            return Err(anyhow!(
                                "ComfyUI execution error: {}",
                                rec.get("status").cloned().unwrap_or_default()
                            ));
                        }
                        if rec.get("outputs").is_some() {
                            break rec.clone();
                        }
                    }
                }
                Ok(r) => {
                    let code = r.status();
                    consecutive_errors += 1;
                    if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                        return Err(anyhow!(
                            "Colab ComfyUI /history/{prompt_id} failed {consecutive_errors} consecutive times (last HTTP {code})"
                        ));
                    }
                    warn!(job_id, prompt_id, %code, consecutive_errors, "transient ComfyUI history HTTP error; retrying");
                }
                Err(err) => {
                    consecutive_errors += 1;
                    if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                        return Err(anyhow!(
                            "Colab ComfyUI /history/{prompt_id} failed {consecutive_errors} consecutive times: {err}"
                        ));
                    }
                    warn!(job_id, prompt_id, %err, consecutive_errors, "transient ComfyUI history poll error; retrying");
                }
            }
            poll_ticks = poll_ticks.saturating_add(1);
            let pct = (45.0 + (poll_ticks as f64 * 2.0)).min(90.0);
            self.jobs
                .set_progress(job_id, pct, "generating on Colab GPU".to_string());
            tokio::select! {
                _ = tokio::time::sleep(self.poll_interval) => {}
                _ = cancel_rx.changed() => {
                    self.interrupt_comfy(base).await;
                    return Err(anyhow!("cancelled by user"));
                }
            }
        };

        let (filename, subfolder, file_type) =
            extract_comfy_saved_output(&record, targets, expected_ext)?;
        self.jobs
            .set_progress(job_id, 94.0, format!("downloading {filename}"));
        self.jobs.push_log(
            job_id,
            format!("[colab] downloading ComfyUI output {filename}"),
        );

        let view_resp = self
            .http
            .get(format!("{base}/view"))
            .query(&[
                ("filename", filename.as_str()),
                ("subfolder", subfolder.as_str()),
                ("type", file_type.as_str()),
            ])
            .timeout(Duration::from_secs(300))
            .send()
            .await
            .context("failed to download output from Colab ComfyUI /view")?;
        let v_status = view_resp.status();
        if !v_status.is_success() {
            let err_txt = view_resp.text().await.unwrap_or_default();
            return Err(anyhow!(
                "ComfyUI /view download failed ({v_status}): {err_txt}"
            ));
        }
        let raw = view_resp
            .bytes()
            .await
            .context("failed to read output bytes from ComfyUI /view")?
            .to_vec();
        if raw.is_empty() {
            return Err(anyhow!("Colab ComfyUI returned an empty media artifact"));
        }

        Ok((prompt_id, raw, filename))
    }

    /// Spawn a tracked Colab ComfyUI Image generation job (`colab/minimax-h3-image`, T2I or I2I edit).
    pub fn spawn_image_job(self: &Arc<Self>, req: ImageGenRequest) -> Result<String> {
        let base = self.base_url()?;
        if req.prompt.trim().is_empty() {
            return Err(anyhow!("prompt must not be empty"));
        }
        let input_bytes = if let Some(ref b64) = req.input_image_base64
            && !b64.trim().is_empty()
        {
            if b64.len() > 16 * 1024 * 1024 {
                return Err(anyhow!("reference image exceeds 16 MB limit"));
            }
            Some(decode_base64_image(b64)?)
        } else {
            None
        };

        let model = normalize_colab_image_model(req.model.as_deref());
        let job_id = format!("img-{}", &Uuid::new_v4().to_string()[..8]);
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            "image".to_string(),
            "colab".to_string(),
            model.clone(),
        );
        let client = Arc::clone(self);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            client
                .execute_image_job(base, job_id_bg, model, req, input_bytes, cancel_rx)
                .await;
        });

        Ok(job_id)
    }

    async fn execute_image_job(
        &self,
        base: String,
        job_id: String,
        model: String,
        req: ImageGenRequest,
        input_bytes: Option<Vec<u8>>,
        mut cancel_rx: watch::Receiver<bool>,
    ) {
        let _gpu_guard = Arc::clone(&self.gpu_lease).write_owned().await;
        let created_at = Utc::now().to_rfc3339();
        let total_started = Instant::now();
        let local_out_dir = self.outputs_dir.join(&job_id);
        let has_input = input_bytes.is_some();
        let workflow_id = if has_input { "image-edit" } else { "image-t2i" };

        let result: Result<(String, serde_json::Value, Vec<String>)> = async {
            tokio::fs::create_dir_all(&local_out_dir)
                .await
                .context("failed to create local job output directory")?;

            let (accelerator, start_cu_used) = self
                .ensure_comfy_ready(&base, &job_id, workflow_id, &mut cancel_rx)
                .await?;
            let load_sec = round2(total_started.elapsed().as_secs_f64());

            let clip_name = self.detect_h3_clip(&base).await;
            self.jobs.push_log(
                &job_id,
                format!("[colab] resolved H3 CLIP encoder: {clip_name}"),
            );

            let remote_input_image = if let Some(ref bytes) = input_bytes {
                tokio::fs::write(local_out_dir.join("ref.png"), bytes)
                    .await
                    .context("failed to save ref.png")?;
                self.jobs
                    .set_progress(&job_id, 40.0, "uploading reference image".to_string());
                Some(self.upload_comfy_image(&base, bytes).await?)
            } else {
                None
            };

            let width = align_32(req.width, 512, 4096);
            let height = align_32(req.height, 512, 4096);
            // Official MiniMax-H3-Image uses 6 steps
            let steps = req
                .steps
                .filter(|&s| s > 0)
                .map(|s| s.clamp(1, 50))
                .unwrap_or(6);
            let seed = resolve_seed(req.seed);

            let params = ComfyImageGraphParams {
                prompt: req.prompt.clone(),
                width,
                height,
                steps,
                seed,
                clip_name: clip_name.clone(),
                remote_input_image,
            };
            let (graph, targets) = build_comfy_image_graph(&params);

            let gen_started = Instant::now();
            let (prompt_id, png_bytes, _remote_name) = self
                .submit_and_wait_comfy(
                    &base,
                    &job_id,
                    graph,
                    &targets,
                    ".png",
                    Duration::from_secs(900),
                    &mut cancel_rx,
                )
                .await?;
            let gen_sec = round2(gen_started.elapsed().as_secs_f64());
            let observed_cu_delta = self.observe_cu_delta(&base, start_cu_used).await;

            let artifact_name = "output.png";
            atomic_write_bytes_async(local_out_dir.join(artifact_name), png_bytes).await?;

            let meta = serde_json::json!({
                "modality": "image",
                "model": model,
                "node": "colab",
                "accelerator": accelerator,
                "prompt": req.prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "guidance": req.guidance.unwrap_or(0.0),
                "seed": seed,
                "gen_sec": gen_sec,
                "load_sec": load_sec,
                "observed_cu_delta": observed_cu_delta,
                "has_input_image": has_input,
                "clip_encoder": clip_name,
                "prompt_id": prompt_id,
                "artifact": artifact_name,
            });
            atomic_write_bytes_async(
                local_out_dir.join("metadata.json"),
                serde_json::to_string_pretty(&meta)?.into_bytes(),
            )
            .await?;

            let mut artifacts = vec![format!("/api/artifacts/{job_id}/{artifact_name}")];
            if has_input {
                artifacts.push(format!("/api/artifacts/{job_id}/ref.png"));
            }
            artifacts.push(format!("/api/artifacts/{job_id}/metadata.json"));
            Ok((
                accelerator.unwrap_or_else(|| "colab".to_string()),
                meta,
                artifacts,
            ))
        }
        .await;

        let was_cancelled = *cancel_rx.borrow();
        self.finalize_media_job(
            job_id,
            "image".to_string(),
            model,
            created_at,
            total_started,
            result,
            was_cancelled,
        )
        .await;
    }

    /// Spawn a tracked Colab ComfyUI Video generation job (`colab/minimax-h3-video` or `colab/sulphur-3`, T2V or I2V).
    pub fn spawn_video_job(self: &Arc<Self>, req: VideoGenRequest) -> Result<String> {
        let base = self.base_url()?;
        if req.prompt.trim().is_empty() {
            return Err(anyhow!("prompt must not be empty"));
        }
        let input_bytes = if let Some(ref b64) = req.input_image_base64
            && !b64.trim().is_empty()
        {
            if b64.len() > 16 * 1024 * 1024 {
                return Err(anyhow!("reference image exceeds 16 MB limit"));
            }
            Some(decode_base64_image(b64)?)
        } else {
            None
        };

        let model = normalize_colab_video_model(req.model.as_deref());
        let job_id = format!("vid-{}", &Uuid::new_v4().to_string()[..8]);
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            "video".to_string(),
            "colab".to_string(),
            model.clone(),
        );
        let client = Arc::clone(self);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            client
                .execute_video_job(base, job_id_bg, model, req, input_bytes, cancel_rx)
                .await;
        });

        Ok(job_id)
    }

    async fn execute_video_job(
        &self,
        base: String,
        job_id: String,
        model: String,
        req: VideoGenRequest,
        input_bytes: Option<Vec<u8>>,
        mut cancel_rx: watch::Receiver<bool>,
    ) {
        let _gpu_guard = Arc::clone(&self.gpu_lease).write_owned().await;
        let created_at = Utc::now().to_rfc3339();
        let total_started = Instant::now();
        let local_out_dir = self.outputs_dir.join(&job_id);
        let has_input = input_bytes.is_some();
        let is_sulphur = is_sulphur3_model(&model);
        let workflow_id = match (is_sulphur, has_input) {
            (true, true) => "video-sulphur3-i2v",
            (true, false) => "video-sulphur3-t2v",
            (false, true) => "video-i2v",
            (false, false) => "video-t2v",
        };

        let result: Result<(String, serde_json::Value, Vec<String>)> = async {
            tokio::fs::create_dir_all(&local_out_dir)
                .await
                .context("failed to create local job output directory")?;

            let (accelerator, start_cu_used) = self
                .ensure_comfy_ready(&base, &job_id, workflow_id, &mut cancel_rx)
                .await?;
            let load_sec = round2(total_started.elapsed().as_secs_f64());

            let clip_name = self.detect_h3_clip(&base).await;
            self.jobs.push_log(
                &job_id,
                format!("[colab] resolved H3 CLIP encoder: {clip_name}"),
            );

            let remote_first_frame = if let Some(ref bytes) = input_bytes {
                tokio::fs::write(local_out_dir.join("ref.png"), bytes)
                    .await
                    .context("failed to save ref.png")?;
                self.jobs
                    .set_progress(&job_id, 40.0, "uploading first-frame image".to_string());
                Some(self.upload_comfy_image(&base, bytes).await?)
            } else {
                None
            };

            let width = align_32(req.width.unwrap_or(1280), 320, 1280);
            let height = align_32(req.height.unwrap_or(704), 320, 1280);
            let fps = if req.fps == 0 { 24 } else { req.fps };
            let seed = resolve_seed(req.seed);

            let params = ComfyVideoGraphParams {
                prompt: req.prompt.clone(),
                model: model.clone(),
                width,
                height,
                num_frames: req.num_frames.unwrap_or(121),
                fps,
                steps: req.steps.unwrap_or(8),
                seed,
                clip_name: clip_name.clone(),
                remote_first_frame,
                lora: req.lora.clone().filter(|s| !s.trim().is_empty()),
                lora_scale: req.lora_scale,
            };
            let (graph, targets, quantized_frames, effective_steps, turbo_enabled) =
                build_comfy_video_graph(&params);

            self.jobs.push_log(
                &job_id,
                format!(
                    "[colab] queuing {model} ({width}x{height}, {quantized_frames}f @24fps, steps={effective_steps}, turbo={turbo_enabled})"
                ),
            );

            let gen_started = Instant::now();
            let (prompt_id, mp4_bytes, _remote_name) = self
                .submit_and_wait_comfy(
                    &base,
                    &job_id,
                    graph,
                    &targets,
                    ".mp4",
                    Duration::from_secs(1800),
                    &mut cancel_rx,
                )
                .await?;
            let gen_sec = round2(gen_started.elapsed().as_secs_f64());
            let observed_cu_delta = self.observe_cu_delta(&base, start_cu_used).await;

            let artifact_name = "output.mp4";
            atomic_write_bytes_async(local_out_dir.join(artifact_name), mp4_bytes).await?;

            let meta = serde_json::json!({
                "modality": "video",
                "model": model,
                "node": "colab",
                "accelerator": accelerator,
                "prompt": req.prompt,
                "width": width,
                "height": height,
                "num_frames": quantized_frames,
                "fps": 24,
                "steps": effective_steps,
                "turbo": turbo_enabled,
                "guidance": req.guidance,
                "seed": seed,
                "gen_sec": gen_sec,
                "load_sec": load_sec,
                "observed_cu_delta": observed_cu_delta,
                "has_input_image": has_input,
                "clip_encoder": clip_name,
                "prompt_id": prompt_id,
                "artifact": artifact_name,
            });
            atomic_write_bytes_async(
                local_out_dir.join("metadata.json"),
                serde_json::to_string_pretty(&meta)?.into_bytes(),
            )
            .await?;

            let mut artifacts = vec![format!("/api/artifacts/{job_id}/{artifact_name}")];
            if has_input {
                artifacts.push(format!("/api/artifacts/{job_id}/ref.png"));
            }
            artifacts.push(format!("/api/artifacts/{job_id}/metadata.json"));
            Ok((
                accelerator.unwrap_or_else(|| "colab".to_string()),
                meta,
                artifacts,
            ))
        }
        .await;

        let was_cancelled = *cancel_rx.borrow();
        self.finalize_media_job(
            job_id,
            "video".to_string(),
            model,
            created_at,
            total_started,
            result,
            was_cancelled,
        )
        .await;
    }

    async fn observe_cu_delta(&self, base: &str, start_cu_used: Option<f64>) -> Option<f64> {
        let start = start_cu_used?;
        let status = self.fetch_gate_status(base).await.ok()?;
        let end = extract_gate_cu_used(&status)?;
        let delta = end - start;
        if delta.is_finite() && delta > 0.0 {
            Some(delta)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn finalize_media_job(
        &self,
        job_id: String,
        modality: String,
        model: String,
        created_at: String,
        started: Instant,
        result: Result<(String, serde_json::Value, Vec<String>)>,
        was_cancelled: bool,
    ) {
        let elapsed = started.elapsed().as_secs_f64();
        let gpu_seconds = round2(elapsed);
        let (status, artifacts, summary, error, estimated_cu) = match result {
            Ok((accel, meta, arts)) => {
                let observed_delta = meta.get("observed_cu_delta").and_then(|v| v.as_f64());
                let accel_ref = meta
                    .get("accelerator")
                    .and_then(|v| v.as_str())
                    .or(Some(accel.as_str()));
                let est = estimate_colab_cu(accel_ref, gpu_seconds, observed_delta);
                (
                    "succeeded".to_string(),
                    arts,
                    Some(format!("colab/{accel}")),
                    None,
                    Some(est),
                )
            }
            Err(err) => {
                let st = if was_cancelled || err.to_string().contains("cancelled") {
                    "cancelled"
                } else {
                    "failed"
                };
                self.jobs.push_log(&job_id, format!("[colab] {st}: {err}"));
                let fallback_accel = self
                    .active_node()
                    .and_then(|n| n.accelerator_order)
                    .and_then(|v| v.into_iter().next());
                let est = estimate_colab_cu(fallback_accel.as_deref(), gpu_seconds, None);
                (
                    st.to_string(),
                    Vec::new(),
                    None,
                    Some(err.to_string()),
                    Some(est),
                )
            }
        };

        info!(
            job_id = %job_id,
            modality = %modality,
            model = %model,
            status = %status,
            elapsed_s = elapsed,
            estimated_cu = ?estimated_cu,
            "Colab ComfyUI media job finished"
        );
        self.jobs
            .finish_job(&job_id, &status, artifacts.clone(), error.clone());
        let primary_art = artifacts
            .iter()
            .find(|a| a.ends_with(".png") || a.ends_with(".mp4"))
            .cloned()
            .or_else(|| artifacts.first().cloned());

        self.ledger
            .record_job(JobRecord {
                id: job_id,
                modality,
                node: "colab".to_string(),
                model,
                status,
                created_at,
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some((elapsed * 1000.0) as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(gpu_seconds),
                estimated_cu,
                artifact_path: primary_art,
                summary,
                error,
            })
            .await;
    }

    /// Spawn a tracked 0-CU Colab Google Drive cache preparation job (`minimax_colab.py prepare`).
    pub fn spawn_prepare_job(self: &Arc<Self>) -> Result<String> {
        let discovered = if tokio::runtime::Handle::try_current().is_ok_and(|h| {
            matches!(
                h.runtime_flavor(),
                tokio::runtime::RuntimeFlavor::MultiThread
            )
        }) {
            tokio::task::block_in_place(discover_colab_prepare_command)
        } else {
            discover_colab_prepare_command()
        };
        let (program, args) = discovered.ok_or_else(|| {
            anyhow!(
                "Colab cache prepare script is not installed or discoverable on this host; set MIRA_COLAB_PREPARE_SCRIPT or install a compatible Colab HTTP gate bridge"
            )
        })?;

        let job_id = format!("prep-{}", &Uuid::new_v4().to_string()[..8]);
        let mut cancel_rx = self.jobs.create_job(
            job_id.clone(),
            "sync".to_string(),
            "colab".to_string(),
            "colab/gdrive-cache".to_string(),
        );
        let jobs = Arc::clone(&self.jobs);
        let ledger = Arc::clone(&self.ledger);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            let created_at = Utc::now().to_rfc3339();
            let started = Instant::now();
            jobs.set_progress(
                &job_id_bg,
                5.0,
                "starting 0-CU Colab GDrive cache sync".to_string(),
            );
            jobs.push_log(
                &job_id_bg,
                format!("[colab-prepare] running {} {}", program, args.join(" ")),
            );

            let child_res = Command::new(&program)
                .args(&args)
                .env("PYTHONUNBUFFERED", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn();

            let mut child = match child_res {
                Ok(c) => c,
                Err(err) => {
                    let msg = format!("failed to spawn prepare command: {err}");
                    jobs.finish_job(&job_id_bg, "failed", Vec::new(), Some(msg.clone()));
                    ledger
                        .record_job(JobRecord {
                            id: job_id_bg,
                            modality: "sync".to_string(),
                            node: "colab".to_string(),
                            model: "colab/gdrive-cache".to_string(),
                            status: "failed".to_string(),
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
                            gpu_seconds: Some(0.0),
                            estimated_cu: Some(0.0),
                            artifact_path: None,
                            summary: Some("0-CU prepare".to_string()),
                            error: Some(msg),
                        })
                        .await;
                    return;
                }
            };

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let j_out = Arc::clone(&jobs);
            let id_out = job_id_bg.clone();
            let t_out = tokio::spawn(async move {
                if let Some(s) = stdout {
                    let mut lines = BufReader::new(s).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        j_out.push_log(&id_out, line);
                    }
                }
            });
            let j_err = Arc::clone(&jobs);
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

            let (status, error) = if cancelled {
                (
                    "cancelled".to_string(),
                    Some("cancelled by user".to_string()),
                )
            } else if exit_ok {
                ("succeeded".to_string(), None)
            } else {
                (
                    "failed".to_string(),
                    Some("minimax_colab.py prepare exited with non-zero status".to_string()),
                )
            };
            jobs.finish_job(&job_id_bg, &status, Vec::new(), error.clone());
            ledger
                .record_job(JobRecord {
                    id: job_id_bg,
                    modality: "sync".to_string(),
                    node: "colab".to_string(),
                    model: "colab/gdrive-cache".to_string(),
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
                    gpu_seconds: Some(0.0),
                    estimated_cu: Some(0.0),
                    artifact_path: None,
                    summary: Some("0-CU prepare".to_string()),
                    error,
                })
                .await;
        });

        Ok(job_id)
    }
}

/// Async wrapper moving `discover_colab_prepare_command` onto a blocking pool thread.
#[allow(dead_code)]
pub async fn discover_colab_prepare_command_async() -> Option<(String, Vec<String>)> {
    tokio::task::spawn_blocking(discover_colab_prepare_command)
        .await
        .ok()
        .flatten()
}

/// Discover `(program, args)` to run `minimax_colab.py prepare` without hardcoding user-specific paths.
pub fn discover_colab_prepare_command() -> Option<(String, Vec<String>)> {
    if let Ok(raw) = std::env::var("MIRA_COLAB_PREPARE_SCRIPT") {
        let path = expand_tilde(raw.trim());
        if path.is_file() {
            let py = path
                .parent()
                .and_then(|p| p.parent())
                .map(|root| root.join(".venv/bin/python"))
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "python3".to_string());
            return Some((
                py,
                vec![path.to_string_lossy().to_string(), "prepare".to_string()],
            ));
        }
    }

    // Check macOS LaunchAgent plist installed by an optional external Colab gate bridge dynamically
    let plist = expand_tilde("~/Library/LaunchAgents/local.vpipe.minimax-gate.plist");
    if plist.is_file()
        && let Ok(out) = std::process::Command::new("/usr/bin/plutil")
            .args(["-convert", "json", "-o", "-"])
            .arg(&plist)
            .output()
        && out.status.success()
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        && let Some(args) = val.get("ProgramArguments").and_then(|v| v.as_array())
        && args.len() >= 2
        && let (Some(py), Some(script)) = (args[0].as_str(), args[1].as_str())
        && Path::new(script).is_file()
    {
        return Some((
            py.to_string(),
            vec![script.to_string(), "prepare".to_string()],
        ));
    }

    // Fallback to `minimax-colab` in PATH without spawning a `which` subprocess
    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            let candidate = dir.join("minimax-colab");
            if candidate.is_file() {
                return Some((
                    candidate.to_string_lossy().to_string(),
                    vec!["prepare".to_string()],
                ));
            }
        }
    }

    None
}

/// Hourly Compute Unit (CU) rate by Colab GPU tier.
pub fn colab_gpu_cu_per_hour(accelerator: Option<&str>) -> f64 {
    let norm = accelerator.unwrap_or("").trim().to_ascii_uppercase();
    if norm.contains("H100") {
        13.5
    } else if norm.contains("A100") {
        11.8
    } else if norm.contains("G4") {
        8.0
    } else if norm.contains("L4") {
        4.8
    } else if norm.contains("T4") {
        1.96
    } else {
        6.0
    }
}

/// Estimate real Colab Compute Units consumed by a media job.
/// Prefers observed CU delta from Gate `/_gate/status` when present and non-negative;
/// otherwise multiplies GPU tier hourly rate by elapsed `gpu_seconds`.
pub fn estimate_colab_cu(
    accelerator: Option<&str>,
    gpu_seconds: f64,
    observed_delta_cu: Option<f64>,
) -> f64 {
    if let Some(delta) = observed_delta_cu
        && delta.is_finite()
        && delta >= 0.0
    {
        return (delta * 1000.0).round() / 1000.0;
    }
    if !gpu_seconds.is_finite() || gpu_seconds <= 0.0 {
        return 0.0;
    }
    let cu = colab_gpu_cu_per_hour(accelerator) * (gpu_seconds / 3600.0);
    (cu * 1000.0).round() / 1000.0
}

fn extract_gate_cu_used(status: &serde_json::Value) -> Option<f64> {
    ["/cu/session_used", "/cu/used", "/cu/today"]
        .into_iter()
        .find_map(|ptr| status.pointer(ptr).and_then(|v| v.as_f64()))
        .filter(|v| v.is_finite() && *v >= 0.0)
}

async fn atomic_write_bytes_async(dest: PathBuf, bytes: Vec<u8>) -> Result<()> {
    tokio::task::spawn_blocking(move || atomic_write_bytes(&dest, &bytes))
        .await
        .context("atomic write task panicked")?
}

/// Auto-select an available H3 CLIP encoder from ComfyUI `/object_info/CLIPLoader`.
/// Works seamlessly on both Blackwell G4 (`nvfp4_awq`) and A100/H100 (`int8_convrot`).
pub fn resolve_h3_encoder(available_clips: Option<&[String]>) -> String {
    if let Some(choices) = available_clips {
        for preferred in [H3_CLIP_NVFP4, H3_CLIP_INT8] {
            if choices.iter().any(|c| c == preferred) {
                return preferred.to_string();
            }
        }
        if let Some(matched) = choices
            .iter()
            .find(|c| c.contains("qwen3vl_32b_minimax_h3"))
        {
            return matched.clone();
        }
    }
    H3_CLIP_NVFP4.to_string()
}

/// Quantize requested video frames to MiniMax H3's native `17k + 5` temporal latent grid.
pub fn quantize_h3_frames(requested: u32) -> u32 {
    let n = requested.clamp(22, 362);
    n + (5 + 17 - (n % 17)) % 17
}

pub fn align_32(val: u32, min_val: u32, max_val: u32) -> u32 {
    let clamped = val.clamp(min_val, max_val);
    (((clamped + 16) / 32) * 32).clamp(min_val, max_val)
}

pub fn normalize_colab_image_model(raw: Option<&str>) -> String {
    let Some(m) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return COLAB_IMAGE_DEFAULT_MODEL.to_string();
    };
    let lower = m.to_ascii_lowercase();
    if lower.starts_with("colab/") {
        m.to_string()
    } else if lower.contains("minimax") || lower.contains("h3") {
        COLAB_IMAGE_DEFAULT_MODEL.to_string()
    } else {
        format!("colab/{m}")
    }
}

pub fn normalize_colab_video_model(raw: Option<&str>) -> String {
    let Some(m) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return COLAB_VIDEO_DEFAULT_MODEL.to_string();
    };
    let lower = m.to_ascii_lowercase();
    if lower.contains("sulphur") || lower == "s3" || lower == "colab/s3" {
        COLAB_SULPHUR3_MODEL.to_string()
    } else if lower.contains("minimax") || lower.contains("h3") {
        COLAB_VIDEO_DEFAULT_MODEL.to_string()
    } else if lower.starts_with("colab/") {
        m.to_string()
    } else {
        format!("colab/{m}")
    }
}

pub fn is_sulphur3_model(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.contains("sulphur") || m == "s3" || m == "colab/s3" || m.ends_with("/s3.safetensors")
}

#[derive(Debug, Clone)]
pub struct ComfyImageGraphParams {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: u64,
    pub clip_name: String,
    pub remote_input_image: Option<String>,
}

/// Build an exact ComfyUI API graph for `MiniMax-H3-Image` (`image-t2i` or `image-edit` I2I).
pub fn build_comfy_image_graph(params: &ComfyImageGraphParams) -> (serde_json::Value, Vec<String>) {
    let steps = if params.steps == 0 {
        6
    } else {
        params.steps.clamp(1, 50)
    };
    if let Some(ref remote_image) = params.remote_input_image {
        let graph = serde_json::json!({
            "9": {
                "class_type": "SaveImage",
                "inputs": {
                    "filename_prefix": "mira/edit",
                    "images": ["42", 0]
                }
            },
            "29": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": H3_IMAGE_UNET,
                    "weight_dtype": "default"
                }
            },
            "30": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": params.clip_name,
                    "type": "minimax",
                    "device": "default"
                }
            },
            "31": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": H3_IMAGE_VAE
                }
            },
            "45": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": remote_image
                }
            },
            "48": {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "resize_type": "scale to multiple",
                    "resize_type.multiple": 32,
                    "scale_method": "area",
                    "input": ["45", 0]
                }
            },
            "50": {
                "class_type": "GetImageSize",
                "inputs": {
                    "image": ["48", 0]
                }
            },
            "43": {
                "class_type": "PrimitiveStringMultiline",
                "inputs": {
                    "value": params.prompt
                }
            },
            "32": {
                "class_type": "MiniMaxH3ImageConditioning",
                "inputs": {
                    "prompt": ["43", 0],
                    "width": ["50", 0],
                    "height": ["50", 1],
                    "clip": ["30", 0],
                    "vae": ["31", 0],
                    "images.image_1": ["48", 0]
                }
            },
            "33": {
                "class_type": "ConditioningZeroOut",
                "inputs": {
                    "conditioning": ["32", 0]
                }
            },
            "38": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": params.seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "model": ["29", 0],
                    "positive": ["32", 0],
                    "negative": ["33", 0],
                    "latent_image": ["32", 1]
                }
            },
            "42": {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": ["38", 0],
                    "vae": ["31", 0]
                }
            }
        });
        (graph, vec!["9".to_string()])
    } else {
        let width = align_32(params.width, 512, 4096);
        let height = align_32(params.height, 512, 4096);
        let graph = serde_json::json!({
            "9": {
                "class_type": "SaveImage",
                "inputs": {
                    "filename_prefix": "mira/image",
                    "images": ["23:8", 0]
                }
            },
            "23:1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": H3_IMAGE_UNET,
                    "weight_dtype": "default"
                }
            },
            "23:2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": params.clip_name,
                    "type": "minimax",
                    "device": "default"
                }
            },
            "23:3": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": H3_IMAGE_VAE
                }
            },
            "23:24": {
                "class_type": "PrimitiveStringMultiline",
                "inputs": {
                    "value": params.prompt
                }
            },
            "23:5": {
                "class_type": "MiniMaxH3ImageConditioning",
                "inputs": {
                    "prompt": ["23:24", 0],
                    "width": width,
                    "height": height,
                    "clip": ["23:2", 0],
                    "vae": ["23:3", 0]
                }
            },
            "23:6": {
                "class_type": "ConditioningZeroOut",
                "inputs": {
                    "conditioning": ["23:5", 0]
                }
            },
            "23:7": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": params.seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "model": ["23:1", 0],
                    "positive": ["23:5", 0],
                    "negative": ["23:6", 0],
                    "latent_image": ["23:5", 1]
                }
            },
            "23:8": {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": ["23:7", 0],
                    "vae": ["23:3", 0]
                }
            }
        });
        (graph, vec!["9".to_string()])
    }
}

#[derive(Debug, Clone)]
pub struct ComfyVideoGraphParams {
    pub prompt: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub seed: u64,
    pub clip_name: String,
    pub remote_first_frame: Option<String>,
    pub lora: Option<String>,
    pub lora_scale: f32,
}

/// Build an exact ComfyUI API graph for `MiniMax-H3-Video` (`video-t2v`/`video-i2v`) or
/// community `Sulphur-3` (`s3.safetensors` + optional 8-step Turbo LoRA), with synchronized stereo audio.
/// Returns `(graph, targets, quantized_frames, effective_steps, turbo_enabled)`.
pub fn build_comfy_video_graph(
    params: &ComfyVideoGraphParams,
) -> (serde_json::Value, Vec<String>, u32, u32, bool) {
    let width = align_32(params.width, 320, 1280);
    let height = align_32(params.height, 320, 1280);
    let q_frames = quantize_h3_frames(params.num_frames);
    let seconds = (q_frames as f64 / 24.0 * 10000.0).round() / 10000.0;

    let unet_name = if is_sulphur3_model(&params.model) {
        SULPHUR3_VIDEO_UNET
    } else {
        H3_VIDEO_UNET
    };

    // Treat default Wan2.2 steps (40) or 0 or <=12 as fast 8-step Turbo; explicit 13..=39 / >40 disables Turbo.
    let use_turbo = params.steps == 0 || params.steps == 40 || params.steps <= 12;
    let turbo_steps = if params.steps == 0 || params.steps == 40 {
        8
    } else {
        params.steps.clamp(4, 12)
    };
    let full_steps = if use_turbo {
        20
    } else {
        params.steps.clamp(13, 50)
    };
    let effective_steps = if use_turbo { turbo_steps } else { full_steps };

    let mut graph = serde_json::json!({
        "92": {
            "class_type": "SaveVideo",
            "inputs": {
                "filename_prefix": "mira/video",
                "format": "auto",
                "format.codec": "auto",
                "codec": "auto",
                "video": ["140:130", 0]
            }
        },
        "140:119": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": H3_VIDEO_VAE_INT8
            }
        },
        "140:120": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": H3_AUDIO_VAE
            }
        },
        "140:121": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["140:125", 0],
                "vae": ["140:120", 0]
            }
        },
        "140:122": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["140:125", 0],
                "vae": ["140:119", 0]
            }
        },
        "140:123": {
            "class_type": "KSamplerSelect",
            "inputs": {
                "sampler_name": "res_multistep"
            }
        },
        "140:124": {
            "class_type": "BasicScheduler",
            "inputs": {
                "scheduler": "simple",
                "steps": ["140:136", 0],
                "denoise": 1,
                "model": ["140:135", 0]
            }
        },
        "140:125": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["140:129", 0],
                "guider": ["140:126", 0],
                "sampler": ["140:123", 0],
                "sigmas": ["140:124", 0],
                "latent_image": ["140:131", 1]
            }
        },
        "140:126": {
            "class_type": "BasicGuider",
            "inputs": {
                "model": ["140:135", 0],
                "conditioning": ["140:131", 0]
            }
        },
        "140:127": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": unet_name,
                "weight_dtype": "default"
            }
        },
        "140:128": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": params.clip_name,
                "type": "minimax",
                "device": "default"
            }
        },
        "140:129": {
            "class_type": "RandomNoise",
            "inputs": {
                "noise_seed": params.seed
            }
        },
        "140:130": {
            "class_type": "CreateVideo",
            "inputs": {
                "fps": 24,
                "bit_depth": 8,
                "color_space": "sRGB",
                "codec": "none",
                "images": ["140:122", 0],
                "audio": ["140:121", 0]
            }
        },
        "140:131": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "prompt": params.prompt,
                "width": width,
                "height": height,
                "length": ["140:132", 1],
                "clip": ["140:128", 0],
                "vae": ["140:119", 0]
            }
        },
        "140:132": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17",
                "values.a": ["140:133", 0]
            }
        },
        "140:133": {
            "class_type": "PrimitiveFloat",
            "inputs": {
                "value": seconds
            }
        },
        "140:134": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": H3_VIDEO_TURBO_LORA,
                "strength_model": 1,
                "model": ["140:127", 0]
            }
        },
        "140:135": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ["140:139", 0],
                "on_false": ["140:127", 0],
                "on_true": ["140:134", 0]
            }
        },
        "140:136": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ["140:139", 0],
                "on_false": ["140:137", 0],
                "on_true": ["140:138", 0]
            }
        },
        "140:137": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": full_steps
            }
        },
        "140:138": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": turbo_steps
            }
        },
        "140:139": {
            "class_type": "PrimitiveBoolean",
            "inputs": {
                "value": use_turbo
            }
        }
    });

    if let Some(ref remote_first) = params.remote_first_frame
        && let Some(root) = graph.as_object_mut()
    {
        root.insert(
            "first_frame".to_string(),
            serde_json::json!({
                "class_type": "LoadImage",
                "inputs": { "image": remote_first }
            }),
        );
        root.insert(
            "first_frame_scaled".to_string(),
            serde_json::json!({
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["first_frame", 0],
                    "upscale_method": "lanczos",
                    "width": width,
                    "height": height,
                    "crop": "center"
                }
            }),
        );
        if let Some(cond_inputs) = root
            .get_mut("140:131")
            .and_then(|n| n.get_mut("inputs"))
            .and_then(|v| v.as_object_mut())
        {
            cond_inputs.insert(
                "first_frame".to_string(),
                serde_json::json!(["first_frame_scaled", 0]),
            );
        }
    }

    if let Some(ref custom_lora) = params.lora
        && !custom_lora.trim().is_empty()
        && let Some(root) = graph.as_object_mut()
    {
        let lora_name = if custom_lora.contains('.') {
            custom_lora.trim().to_string()
        } else {
            format!("{}.safetensors", custom_lora.trim())
        };
        let strength = if params.lora_scale.is_finite() {
            params.lora_scale.clamp(-2.0, 2.0)
        } else {
            1.0
        };
        root.insert(
            "custom_lora_0".to_string(),
            serde_json::json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["140:135", 0],
                    "lora_name": lora_name,
                    "strength_model": strength
                }
            }),
        );
        for consumer in ["140:124", "140:126"] {
            if let Some(inp) = root
                .get_mut(consumer)
                .and_then(|n| n.get_mut("inputs"))
                .and_then(|v| v.as_object_mut())
            {
                inp.insert("model".to_string(), serde_json::json!(["custom_lora_0", 0]));
            }
        }
    }

    (
        graph,
        vec!["92".to_string()],
        q_frames,
        effective_steps,
        use_turbo,
    )
}

pub fn extract_comfy_saved_output(
    record: &serde_json::Value,
    targets: &[String],
    expected_ext: &str,
) -> Result<(String, String, String)> {
    let ext_lower = expected_ext.to_ascii_lowercase();
    let outputs = record
        .get("outputs")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("ComfyUI history record has no outputs"))?;

    let mut fallback: Option<(String, String, String)> = None;
    for nid in targets {
        let Some(node_out) = outputs.get(nid).and_then(|v| v.as_object()) else {
            continue;
        };
        for items in node_out.values() {
            let Some(arr) = items.as_array() else {
                continue;
            };
            for item in arr {
                if item.get("type").and_then(|v| v.as_str()) != Some("output") {
                    continue;
                }
                let Some(fname) = item
                    .get("filename")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let subfolder = item
                    .get("subfolder")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if fname.to_ascii_lowercase().ends_with(&ext_lower) {
                    return Ok((fname.to_string(), subfolder, "output".to_string()));
                }
                if fallback.is_none() {
                    fallback = Some((fname.to_string(), subfolder, "output".to_string()));
                }
            }
        }
    }

    fallback.ok_or_else(|| {
        anyhow!(
            "ComfyUI history produced no saved '{expected_ext}' output from nodes {:?}",
            targets
        )
    })
}

/// Zero-dependency RFC 4648 base64 decoder supporting optional `data:...;base64,` URI prefixes.
pub fn decode_base64_image(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let b64 = match trimmed.find(";base64,") {
        Some(idx) => &trimmed[idx + ";base64,".len()..],
        None => trimmed,
    };

    let mut out = Vec::with_capacity((b64.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    let mut saw_pad = false;

    for byte in b64.bytes() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        if byte == b'=' {
            saw_pad = true;
            continue;
        }
        if saw_pad {
            return Err(anyhow!("invalid base64 data after padding"));
        }
        let val = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(anyhow!("invalid base64 character")),
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    if out.is_empty() {
        return Err(anyhow!("decoded reference image is empty"));
    }
    Ok(out)
}

fn resolve_seed(seed: Option<i64>) -> u64 {
    match seed {
        Some(s) if s >= 0 => s as u64,
        _ => (Uuid::new_v4().as_u128() % 900_000_000_000_000) as u64 + 1,
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let tmp = path.with_file_name(format!(
        ".{fname}.tmp.{}.{}",
        std::process::id(),
        &Uuid::new_v4().to_string()[..8]
    ));
    let res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

pub fn parse_colab_usage_balance(text: &str) -> Option<f64> {
    for line in text.lines() {
        if let Some(rest) = line.split("Current balance:").nth(1)
            && let Some(num) = rest.split_whitespace().next()
            && let Ok(v) = num.parse::<f64>()
        {
            return Some(v);
        }
    }
    None
}

fn format_colab_boot_failure(state: &str, reason: &str, log_lines: &[String]) -> String {
    let mut detail: Option<String> = None;
    for line in log_lines.iter().rev() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("http 503")
            || lower.contains("backend returned")
            || lower.contains("kit_failed")
            || lower.contains("boot error:")
            || lower.contains("timed out")
            || lower.contains("unavailable")
            || lower.contains("error")
        {
            detail = Some(line.clone());
            break;
        }
    }
    let primary = match detail {
        Some(ref d)
            if reason.is_empty() || reason.contains("see setup log") || reason == "unknown" =>
        {
            d.as_str()
        }
        Some(ref d) if !reason.contains(d.as_str()) => {
            return format!(
                "Colab VM failed to become ready (state={state}, reason={reason}; {d}){}",
                colab_boot_hint(reason, Some(d.as_str()))
            );
        }
        _ => reason,
    };
    format!(
        "Colab VM failed to become ready (state={state}, reason={primary}){}",
        colab_boot_hint(reason, detail.as_deref())
    )
}

fn colab_boot_hint(reason: &str, detail: Option<&str>) -> &'static str {
    let combined_503 = reason.contains("503")
        || detail
            .is_some_and(|d| d.contains("503") || d.to_ascii_lowercase().contains("unavailable"));
    if combined_503 {
        " — Google Colab 当前该规格 GPU 暂无可用实例 (HTTP 503)，建议配置多卡回退（如 A100 → H100 → G4）或稍后重试"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_colab_usage_output() {
        let out = "Current balance: 2500.47 compute units\nUsage rate: 0.00/hr\n";
        assert_eq!(parse_colab_usage_balance(out), Some(2500.47));
    }

    #[test]
    fn exposed_vlm_models_always_visible_when_enabled_with_on_demand_flag() {
        let mut cfg = MiraConfig::default();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: "colab_gate".to_string(),
                base_url: Some("http://127.0.0.1:18788".to_string()),
                ..Default::default()
            },
        );
        let dir = std::env::temp_dir().join(format!("mira-colab-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ledger = crate::ledger::Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = crate::arbiter::Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), false, true);
        let jobs = JobRegistry::new();
        let shared = Arc::new(RwLock::new(cfg));
        let client = ColabClient::new(
            Arc::clone(&shared),
            telemetry,
            jobs,
            ledger,
            dir.join("outputs"),
        );

        // Fresh/sleeping -> still exposed on /v1/models with on_demand = true (zero I/O)
        assert_eq!(
            client.exposed_vlm_models(),
            vec![ColabExposedModel {
                id: "colab/qwen3.8-27b-heretic".to_string(),
                max_model_len: Some(131072),
                on_demand: true,
            }]
        );
        let sleeping_status = serde_json::json!({
            "state": "sleeping",
            "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": "unloaded" }
        });
        client.update_runtime_from_status(true, "sleeping", Some(&sleeping_status), None);
        assert_eq!(
            client.exposed_vlm_models(),
            vec![ColabExposedModel {
                id: "colab/qwen3.8-27b-heretic".to_string(),
                max_model_len: Some(131072),
                on_demand: true,
            }]
        );
        assert!(client.matches_unprefixed_vlm_model("qwen3.8-27b-heretic"));

        // Ready + VLM ready -> on_demand flips to false
        let ready_status = serde_json::json!({
            "state": "ready",
            "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": "ready" }
        });
        client.update_runtime_from_status(
            true,
            "ready",
            Some(&ready_status),
            Some(vec!["qwen3.8-27b-heretic".to_string()]),
        );
        assert_eq!(
            client.exposed_vlm_models(),
            vec![ColabExposedModel {
                id: "colab/qwen3.8-27b-heretic".to_string(),
                max_model_len: Some(131072),
                on_demand: false,
            }]
        );

        // Live config disable takes effect immediately without restart
        shared
            .write()
            .unwrap()
            .nodes
            .get_mut("colab")
            .unwrap()
            .enabled = false;
        assert!(client.exposed_vlm_models().is_empty());
        assert!(!client.matches_unprefixed_vlm_model("qwen3.8-27b-heretic"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_h3_clip_encoder_for_g4_nvfp4_and_a100_int8() {
        // Blackwell G4 exposes NVFP4
        let g4_clips = vec![
            "t5xxl_fp16.safetensors".to_string(),
            H3_CLIP_NVFP4.to_string(),
        ];
        assert_eq!(resolve_h3_encoder(Some(&g4_clips)), H3_CLIP_NVFP4);

        // A100/H100 exposes INT8 ConvRot compat encoder
        let a100_clips = vec![
            "t5xxl_fp16.safetensors".to_string(),
            H3_CLIP_INT8.to_string(),
        ];
        assert_eq!(resolve_h3_encoder(Some(&a100_clips)), H3_CLIP_INT8);

        // Fallback when /object_info is empty or unavailable
        assert_eq!(resolve_h3_encoder(None), H3_CLIP_NVFP4);
        assert_eq!(resolve_h3_encoder(Some(&[])), H3_CLIP_NVFP4);
    }

    #[test]
    fn builds_valid_comfy_image_t2i_and_i2i_edit_graphs() {
        let t2i_params = ComfyImageGraphParams {
            prompt: "warm editorial ceramic vase".to_string(),
            width: 1024,
            height: 768,
            steps: 6,
            seed: 42,
            clip_name: H3_CLIP_INT8.to_string(),
            remote_input_image: None,
        };
        let (t2i, targets) = build_comfy_image_graph(&t2i_params);
        assert_eq!(targets, vec!["9"]);
        assert_eq!(t2i["23:1"]["inputs"]["unet_name"], H3_IMAGE_UNET);
        assert_eq!(t2i["23:2"]["inputs"]["clip_name"], H3_CLIP_INT8);
        assert_eq!(
            t2i["23:24"]["inputs"]["value"],
            "warm editorial ceramic vase"
        );
        assert_eq!(t2i["23:5"]["inputs"]["width"], 1024);
        assert_eq!(t2i["23:5"]["inputs"]["height"], 768);
        assert_eq!(t2i["23:7"]["inputs"]["steps"], 6);
        assert_eq!(t2i["23:7"]["inputs"]["seed"], 42);

        let edit_params = ComfyImageGraphParams {
            prompt: "turn the vase cobalt blue".to_string(),
            width: 1024,
            height: 1024,
            steps: 6,
            seed: 99,
            clip_name: H3_CLIP_NVFP4.to_string(),
            remote_input_image: Some("mira_abcdef0123456789.png".to_string()),
        };
        let (edit, edit_targets) = build_comfy_image_graph(&edit_params);
        assert_eq!(edit_targets, vec!["9"]);
        assert_eq!(edit["30"]["inputs"]["clip_name"], H3_CLIP_NVFP4);
        assert_eq!(edit["45"]["inputs"]["image"], "mira_abcdef0123456789.png");
        assert_eq!(
            edit["32"]["inputs"]["images.image_1"],
            serde_json::json!(["48", 0])
        );
        assert_eq!(edit["43"]["inputs"]["value"], "turn the vase cobalt blue");
    }

    #[test]
    fn builds_valid_comfy_video_graphs_for_h3_sulphur3_and_i2v() {
        // Default MiniMax-H3-Video T2V with Turbo LoRA
        let h3_params = ComfyVideoGraphParams {
            prompt: "rain on neon window with soft thunder".to_string(),
            model: COLAB_VIDEO_DEFAULT_MODEL.to_string(),
            width: 1280,
            height: 704,
            num_frames: 121,
            fps: 24,
            steps: 8,
            seed: 7,
            clip_name: H3_CLIP_INT8.to_string(),
            remote_first_frame: None,
            lora: None,
            lora_scale: 1.0,
        };
        let (graph, targets, q_frames, steps, turbo) = build_comfy_video_graph(&h3_params);
        assert_eq!(targets, vec!["92"]);
        assert_eq!(q_frames, 124); // 17*7 + 5
        assert_eq!(steps, 8);
        assert!(turbo);
        assert_eq!(graph["140:127"]["inputs"]["unet_name"], H3_VIDEO_UNET);
        assert_eq!(graph["140:128"]["inputs"]["clip_name"], H3_CLIP_INT8);
        assert_eq!(graph["140:139"]["inputs"]["value"], true);
        assert!(graph.get("first_frame").is_none());

        // Sulphur-3 I2V with non-turbo 20 steps + uploaded opening frame
        let s3_params = ComfyVideoGraphParams {
            prompt: "camera pans across dusk harbour".to_string(),
            model: COLAB_SULPHUR3_MODEL.to_string(),
            width: 832,
            height: 480,
            num_frames: 90,
            fps: 24,
            steps: 20,
            seed: 123,
            clip_name: H3_CLIP_NVFP4.to_string(),
            remote_first_frame: Some("mira_firstframe.png".to_string()),
            lora: Some("h3-realism-people-t2v-i2v-r2v".to_string()),
            lora_scale: 0.6,
        };
        let (s3_graph, s3_targets, s3_frames, s3_steps, s3_turbo) =
            build_comfy_video_graph(&s3_params);
        assert_eq!(s3_targets, vec!["92"]);
        assert_eq!(s3_frames, 90); // 17*5 + 5
        assert_eq!(s3_steps, 20);
        assert!(!s3_turbo);
        assert_eq!(
            s3_graph["140:127"]["inputs"]["unet_name"],
            SULPHUR3_VIDEO_UNET
        );
        assert_eq!(s3_graph["140:128"]["inputs"]["clip_name"], H3_CLIP_NVFP4);
        assert_eq!(s3_graph["140:139"]["inputs"]["value"], false);
        assert_eq!(
            s3_graph["first_frame"]["inputs"]["image"],
            "mira_firstframe.png"
        );
        assert_eq!(
            s3_graph["140:131"]["inputs"]["first_frame"],
            serde_json::json!(["first_frame_scaled", 0])
        );
        assert_eq!(
            s3_graph["custom_lora_0"]["inputs"]["lora_name"],
            "h3-realism-people-t2v-i2v-r2v.safetensors"
        );
        assert_eq!(
            s3_graph["140:126"]["inputs"]["model"],
            serde_json::json!(["custom_lora_0", 0])
        );
    }

    #[test]
    fn decodes_base64_and_data_urls_cleanly() {
        let plain = decode_base64_image("SGVsbG8gTWlyYQ==").unwrap();
        assert_eq!(plain, b"Hello Mira");
        let data_url = decode_base64_image("data:image/png;base64,iVBORw0KGgo=").unwrap();
        assert_eq!(&data_url[..4], b"\x89PNG");
        assert!(decode_base64_image("!!!invalid!!!").is_err());
    }

    #[test]
    fn formats_colab_boot_failure_with_concrete_log_detail() {
        let lines = vec![
            "allocating Colab A100 VM (1/1, timeout=600s) …".to_string(),
            "boot error: colab new failed (1): [colab] Creating session 'vpipe'...".to_string(),
            "[colab] Backend returned HTTP 503 while allocating A100. capacity temporarily unavailable".to_string(),
        ];
        let msg = format_colab_boot_failure("sleeping", "boot failed; see setup log", &lines);
        assert!(msg.contains("HTTP 503"), "got: {msg}");
        assert!(msg.contains("A100"), "got: {msg}");
        assert!(msg.contains("多卡回退"), "got: {msg}");

        let fallback = format_colab_boot_failure("failed", "kernel timeout", &[]);
        assert!(fallback.contains("kernel timeout"), "got: {fallback}");
    }

    #[test]
    fn estimates_colab_cu_from_gpu_tier_and_prefers_observed_delta() {
        assert_eq!(colab_gpu_cu_per_hour(Some("H100")), 13.5);
        assert_eq!(colab_gpu_cu_per_hour(Some("A100")), 11.8);
        assert_eq!(colab_gpu_cu_per_hour(Some("G4")), 8.0);
        assert_eq!(colab_gpu_cu_per_hour(Some("L4")), 4.8);
        assert_eq!(colab_gpu_cu_per_hour(Some("T4")), 1.96);
        assert_eq!(colab_gpu_cu_per_hour(None), 6.0);

        // 180s = 0.05 hr: G4 (8.0/hr) -> 0.4 CU, A100 (11.8/hr) -> 0.59 CU
        assert_eq!(estimate_colab_cu(Some("G4"), 180.0, None), 0.4);
        assert_eq!(estimate_colab_cu(Some("A100"), 180.0, None), 0.59);
        assert_eq!(estimate_colab_cu(Some("H100"), 3600.0, None), 13.5);
        // Observed CU delta takes precedence over formula estimate
        assert_eq!(estimate_colab_cu(Some("A100"), 180.0, Some(0.3219)), 0.322);
        // Zero / negative elapsed returns 0.0
        assert_eq!(estimate_colab_cu(Some("T4"), 0.0, None), 0.0);
        assert_eq!(estimate_colab_cu(Some("T4"), -5.0, None), 0.0);
    }
}
