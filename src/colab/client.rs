use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tracing::info;

use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::jobs::JobRegistry;
use crate::ledger::Ledger;
use crate::nodes::{
    DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS, DEFAULT_COLAB_IDLE_TIMEOUT_MIN, KIND_COLAB_GATE,
    active_colab_gate_node, canonical_node_kind, colab_gate_node_by_id,
    deserialize_opt_string_vec_flexible, deserialize_opt_u32_flexible,
    deserialize_opt_u64_flexible, normalize_accelerator_order,
};
use crate::telemetry::{ColabTelemetry, TelemetryHub};

pub(crate) const MAX_CONSECUTIVE_POLL_ERRORS: u32 = 3;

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
    pub(crate) http: reqwest::Client,
    telemetry: Arc<TelemetryHub>,
    pub(crate) jobs: Arc<JobRegistry>,
    pub(crate) ledger: Arc<Ledger>,
    pub(crate) outputs_dir: PathBuf,
    cached_usage: Mutex<Option<CachedUsage>>,
    pub(crate) runtime_cache: RwLock<ColabRuntimeCache>,
    wake_locks: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// Per-node GPU VRAM leases: shared read guards for concurrent VLM streams,
    /// exclusive write guard for ComfyUI image/video runs. Strict lock order: gpu_lease -> wake_lock.
    gpu_leases: Mutex<HashMap<String, Arc<tokio::sync::RwLock<()>>>>,
    pub(crate) poll_interval: Duration,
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
            wake_locks: Mutex::new(HashMap::new()),
            gpu_leases: Mutex::new(HashMap::new()),
            poll_interval,
        })
    }

    pub(crate) fn wake_lock_for(&self, node_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let key = node_id.trim().to_ascii_lowercase();
        let mut map = self.wake_locks.lock().unwrap();
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    }

    pub(crate) fn gpu_lease_for(&self, node_id: &str) -> Arc<tokio::sync::RwLock<()>> {
        let key = node_id.trim().to_ascii_lowercase();
        let mut map = self.gpu_leases.lock().unwrap();
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| Arc::new(tokio::sync::RwLock::new(()))),
        )
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.http
    }

    pub fn runtime_snapshot(&self) -> ColabRuntimeCache {
        self.runtime_cache.read().unwrap().clone()
    }

    /// Build a strictly read-only 4-state Colab inventory snapshot (`drive_verified` / `vm_cached` /
    /// `gpu_loaded` / `sleeping` | `unavailable`) from cached runtime state and optional `/_gate/status`
    /// overview payload. NEVER wakes Colab or triggers CU consumption.
    pub fn read_only_state_snapshot(
        &self,
        overview: Option<&serde_json::Value>,
    ) -> crate::catalog::ColabReadOnlyState {
        let rt = self.runtime_snapshot();
        let reachable = overview
            .and_then(|o| o.get("reachable"))
            .and_then(|v| v.as_bool())
            .unwrap_or(rt.reachable);
        let gate_state = overview
            .and_then(|o| o.get("state"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                if !rt.state.is_empty() {
                    rt.state.clone()
                } else if reachable {
                    "sleeping".to_string()
                } else {
                    "offline".to_string()
                }
            });
        let vlm_state = overview
            .and_then(|o| o.pointer("/vlm/state"))
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .or_else(|| rt.vlm_state.clone());
        let vlm_model = overview
            .and_then(|o| o.pointer("/vlm/model"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| rt.vlm_models.first().cloned());

        let is_vm_up = reachable && gate_state == "ready";
        let vlm_loaded = is_vm_up && vlm_state.as_deref() == Some("ready");
        let vlm_vm_cached = is_vm_up
            && (overview
                .and_then(|o| o.pointer("/vlm/vm_cached"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || matches!(
                    vlm_state.as_deref(),
                    Some("cached" | "unloaded" | "sleeping" | "standby" | "ready")
                ));

        let mut vm_cached_files = std::collections::HashSet::new();
        let mut gpu_loaded_files = std::collections::HashSet::new();
        if let Some(ov) = overview {
            for ptr in [
                "/vm_cached_files",
                "/cached_files",
                "/vm/cached_files",
                "/comfy/cached_models",
            ] {
                if let Some(arr) = ov.pointer(ptr).and_then(|v| v.as_array()) {
                    for item in arr.iter().filter_map(|v| v.as_str()) {
                        if !item.trim().is_empty() {
                            vm_cached_files.insert(item.trim().to_string());
                        }
                    }
                }
            }
            if is_vm_up {
                for ptr in [
                    "/gpu_loaded_files",
                    "/loaded_models",
                    "/comfy/loaded_models",
                ] {
                    if let Some(arr) = ov.pointer(ptr).and_then(|v| v.as_array()) {
                        for item in arr.iter().filter_map(|v| v.as_str()) {
                            if !item.trim().is_empty() {
                                gpu_loaded_files.insert(item.trim().to_string());
                            }
                        }
                    }
                }
            }
        }

        crate::catalog::ColabReadOnlyState {
            reachable,
            gate_state,
            vlm_loaded,
            vlm_vm_cached,
            vlm_model,
            vm_cached_files,
            gpu_loaded_files,
        }
    }

    pub(crate) fn active_node(&self) -> Option<NodeConfig> {
        let guard = self.config.read().unwrap();
        active_colab_gate_node(&guard).map(|(_, cfg)| cfg)
    }

    pub(crate) fn resolve_node(&self, node_id: Option<&str>) -> Result<(String, NodeConfig)> {
        let guard = self.config.read().unwrap();
        if let Some(raw) = node_id.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(pair) = colab_gate_node_by_id(&guard, raw) {
                return Ok(pair);
            }
            if let Some((id, n)) = guard
                .nodes
                .iter()
                .find(|(id, _)| id.eq_ignore_ascii_case(raw))
                && canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE)
                && !n.enabled
            {
                return Err(anyhow!("Colab gate node '{id}' is disabled in mira.toml"));
            }
            return Err(anyhow!(
                "Colab gate node '{raw}' is not configured or not enabled in mira.toml"
            ));
        }
        active_colab_gate_node(&guard)
            .ok_or_else(|| anyhow!("Colab gate node is disabled in mira.toml"))
    }

    pub(crate) fn node_config_by_id(&self, node_id: &str) -> Option<NodeConfig> {
        let guard = self.config.read().unwrap();
        guard.nodes.get(node_id).cloned().or_else(|| {
            guard
                .nodes
                .iter()
                .find(|(id, _)| id.eq_ignore_ascii_case(node_id))
                .map(|(_, n)| n.clone())
        })
    }

    pub(crate) fn is_primary_active_node(&self, node_id: &str) -> bool {
        let guard = self.config.read().unwrap();
        active_colab_gate_node(&guard)
            .is_some_and(|(active_id, _)| active_id.eq_ignore_ascii_case(node_id))
    }

    pub(crate) fn base_url_from_node(cfg: &NodeConfig) -> String {
        cfg.base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("http://127.0.0.1:18788")
            .trim_end_matches('/')
            .to_string()
    }

    pub(crate) fn state_dir_for_node(cfg: &NodeConfig) -> PathBuf {
        cfg.model_cache_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(expand_tilde)
            .unwrap_or_else(|| expand_tilde("~/.local/share/vpipe-colab"))
    }

    pub fn state_dir(&self) -> PathBuf {
        self.active_node()
            .map(|c| Self::state_dir_for_node(&c))
            .unwrap_or_else(|| expand_tilde("~/.local/share/vpipe-colab"))
    }

    pub fn is_enabled(&self) -> bool {
        self.active_node().is_some_and(|c| c.enabled)
    }

    pub fn base_url_for(&self, node_id: Option<&str>) -> Result<String> {
        let (_, cfg) = self.resolve_node(node_id)?;
        Ok(Self::base_url_from_node(&cfg))
    }

    pub fn base_url(&self) -> Result<String> {
        self.base_url_for(None)
    }

    pub(crate) fn update_runtime_from_status(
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

    pub(crate) async fn session_log_len_in(&self, state_dir: &Path) -> u64 {
        tokio::fs::metadata(state_dir.join("session.log"))
            .await
            .map(|m| m.len())
            .unwrap_or(0)
    }

    pub(crate) async fn read_session_log_since_in(
        &self,
        state_dir: &Path,
        offset: &mut u64,
    ) -> Vec<String> {
        let path = state_dir.join("session.log");
        let start_offset = *offset;
        let res = tokio::task::spawn_blocking(move || -> (u64, Vec<String>) {
            let Ok(mut file) = fs::File::open(&path) else {
                return (start_offset, Vec::new());
            };
            let Ok(meta) = file.metadata() else {
                return (start_offset, Vec::new());
            };
            let len = meta.len();
            let mut cur = if len < start_offset { 0 } else { start_offset };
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

    pub(crate) async fn read_session_log_tail_in(
        &self,
        state_dir: &Path,
        max_lines: usize,
    ) -> Vec<String> {
        let path = state_dir.join("session.log");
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
        let vm_cached_files = status_json
            .as_ref()
            .and_then(|s| {
                s.get("vm_cached_files")
                    .or_else(|| s.get("cached_files"))
                    .or_else(|| s.pointer("/vm/cached_files"))
                    .or_else(|| s.pointer("/comfy/cached_models"))
            })
            .cloned()
            .unwrap_or_else(|| serde_json::json!([]));
        let gpu_loaded_files = status_json
            .as_ref()
            .and_then(|s| {
                s.get("gpu_loaded_files")
                    .or_else(|| s.get("loaded_models"))
                    .or_else(|| s.pointer("/comfy/loaded_models"))
            })
            .cloned()
            .unwrap_or_else(|| serde_json::json!([]));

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
            "vm_cached_files": vm_cached_files,
            "gpu_loaded_files": gpu_loaded_files,
        })
    }

    pub(crate) async fn fetch_gate_status_for(
        &self,
        node_id: Option<&str>,
        base: &str,
    ) -> Result<serde_json::Value> {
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
        if node_id.is_none_or(|id| self.is_primary_active_node(id)) {
            self.update_runtime_from_status(true, st, Some(&data), None);
        }
        Ok(data)
    }

    pub(crate) async fn fetch_gate_status(&self, base: &str) -> Result<serde_json::Value> {
        self.fetch_gate_status_for(None, base).await
    }

    pub(crate) async fn wake_inner_for(
        &self,
        node_id: Option<&str>,
        opts: ColabWakeOptions,
        refresh_probe: bool,
    ) -> Result<serde_json::Value> {
        let (resolved_id, node) = self.resolve_node(node_id)?;
        // A previously resolved ID such as "colab" can become an alias after node edits.
        if let Some(expected) = node_id
            && !expected.eq_ignore_ascii_case(&resolved_id)
        {
            return Err(anyhow!(
                "Colab gate '{expected}' changed before wake; refusing to wake '{resolved_id}'"
            ));
        }
        let base = Self::base_url_from_node(&node);
        let norm_order = normalize_accelerator_order(opts.accelerator_order)?;
        let accelerator_order =
            norm_order.or_else(|| node.accelerator_order.clone().filter(|v| !v.is_empty()));
        let fallback_timeout_secs = opts
            .fallback_timeout_secs
            .or(node.fallback_timeout_secs)
            .unwrap_or(DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS);
        let idle_timeout_min = opts
            .idle_timeout_min
            .or(node.idle_timeout_min)
            .unwrap_or(DEFAULT_COLAB_IDLE_TIMEOUT_MIN);

        info!(
            node_id = %resolved_id,
            base = %base,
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
        if refresh_probe && self.is_primary_active_node(&resolved_id) {
            let _ = self.probe(false).await;
        }
        if status.is_success() {
            Ok(serde_json::from_str(&text)
                .unwrap_or_else(|_| serde_json::json!({ "ok": true, "raw": text })))
        } else {
            Err(anyhow!(
                "Colab gate '{resolved_id}' wake failed ({status}): {text}"
            ))
        }
    }

    pub async fn wake(&self, opts: ColabWakeOptions) -> Result<serde_json::Value> {
        self.wake_inner_for(None, opts, true).await
    }

    pub async fn stop(&self) -> Result<serde_json::Value> {
        let (active_id, node_cfg) = self.resolve_node(None)?;
        let gpu_lease = self.gpu_lease_for(&active_id);
        let _gpu_guard = gpu_lease.try_write().map_err(|_| {
            anyhow!(
                "409 Conflict: Colab GPU is busy with an active job; wait for completion or cancel it before stopping"
            )
        })?;
        let base = Self::base_url_from_node(&node_cfg);
        info!(node_id = %active_id, base = %base, "sending stop to Colab gate");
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

pub(crate) fn extract_gate_cu_used(status: &serde_json::Value) -> Option<f64> {
    ["/cu/session_used", "/cu/used", "/cu/today"]
        .into_iter()
        .find_map(|ptr| status.pointer(ptr).and_then(|v| v.as_f64()))
        .filter(|v| v.is_finite() && *v >= 0.0)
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

pub(crate) fn format_colab_boot_failure(state: &str, reason: &str, log_lines: &[String]) -> String {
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
    use crate::arbiter::Arbiter;
    use crate::ledger::Ledger;

    #[tokio::test]
    async fn stop_and_vlm_unload_sleep_return_conflict_when_gpu_lease_held() {
        let dir = std::env::temp_dir().join(format!("mira-colab-lease-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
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
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), false, true);
        let jobs = JobRegistry::new();
        let client = ColabClient::new(
            Arc::new(RwLock::new(cfg)),
            telemetry,
            jobs,
            ledger,
            dir.join("outputs"),
        );

        // Simulate an active VLM stream holding a shared read lease.
        let gpu_lease = client.gpu_lease_for("colab");
        let read_guard = gpu_lease.read().await;
        for res in [
            client.stop().await,
            client.vlm_action("unload").await,
            client.vlm_action("sleep").await,
        ] {
            let err = res.expect_err("must fail with 409 Conflict when GPU is busy");
            assert!(
                err.to_string().contains("409 Conflict"),
                "unexpected error: {err}"
            );
        }
        drop(read_guard);

        // Simulate an active ComfyUI media job holding an exclusive write lease.
        let write_guard = gpu_lease.write().await;
        let stop_err = client.stop().await.unwrap_err();
        assert!(stop_err.to_string().contains("409 Conflict"));
        drop(write_guard);

        let _ = fs::remove_dir_all(&dir);
    }
}
