use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tracing::info;

use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::nodes::{
    DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS, DEFAULT_COLAB_IDLE_TIMEOUT_MIN, active_colab_gate_node,
    deserialize_opt_string_vec_flexible, deserialize_opt_u32_flexible,
    deserialize_opt_u64_flexible, normalize_accelerator_order,
};
use crate::telemetry::{ColabTelemetry, TelemetryHub};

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
    cached_usage: Mutex<Option<CachedUsage>>,
    runtime_cache: RwLock<ColabRuntimeCache>,
    wake_lock: tokio::sync::Mutex<()>,
    poll_interval: Duration,
}

impl ColabClient {
    pub fn new(config: Arc<RwLock<MiraConfig>>, telemetry: Arc<TelemetryHub>) -> Arc<Self> {
        Self::new_with_poll_interval(config, telemetry, Duration::from_secs(2))
    }

    pub fn new_with_poll_interval(
        config: Arc<RwLock<MiraConfig>>,
        telemetry: Arc<TelemetryHub>,
        poll_interval: Duration,
    ) -> Arc<Self> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("failed to build colab reqwest client");
        Arc::new(Self {
            config,
            http,
            telemetry,
            cached_usage: Mutex::new(None),
            runtime_cache: RwLock::new(ColabRuntimeCache::default()),
            wake_lock: tokio::sync::Mutex::new(()),
            poll_interval,
        })
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.http
    }

    fn active_node(&self) -> Option<NodeConfig> {
        let guard = self.config.read().unwrap();
        active_colab_gate_node(&guard).map(|(_, cfg)| cfg)
    }

    fn state_dir(&self) -> PathBuf {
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

    fn read_local_cu_ledger(&self) -> (Option<f64>, Option<f64>) {
        let path = self.state_dir().join("cu_ledger.json");
        let Ok(raw) = fs::read_to_string(&path) else {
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

    fn read_local_session_meta(&self) -> (Option<String>, Option<String>) {
        let path = self.state_dir().join("session.json");
        let Ok(raw) = fs::read_to_string(&path) else {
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

        let (ledger_balance, cu_today) = self.read_local_cu_ledger();
        let cli_balance = self.query_cli_balance(force_cu).await;
        let cu_balance = cli_balance.or(ledger_balance);
        let (profile, reason) = self.read_local_session_meta();

        let resp = self
            .http
            .get(format!("{base}/_gate/status"))
            .timeout(Duration::from_millis(1500))
            .send()
            .await;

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
                let gpu = if st == "ready" || st == "waking" || st == "allocating" {
                    accel.or(cands)
                } else {
                    cands.or(accel)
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
        while status.get("state").and_then(|v| v.as_str()) == Some("stopping") {
            if Instant::now() >= stop_deadline {
                return Err(anyhow!("Colab gate remained in 'stopping' state"));
            }
            tokio::time::sleep(self.poll_interval).await;
            status = self.fetch_gate_status(&base).await?;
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
                return Err(anyhow!(
                    "Colab VM failed to become ready (state={st}, reason={reason})"
                ));
            }
            if Instant::now() >= vm_deadline {
                return Err(anyhow!(
                    "timed out waiting for Colab VM to become ready (last state={st})"
                ));
            }
            tokio::time::sleep(self.poll_interval).await;
            status = self.fetch_gate_status(&base).await?;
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
        loop {
            status = self.fetch_gate_status(&base).await?;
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
            Err(anyhow!("Colab gate stop failed ({status}): {text}"))
        }
    }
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
        let telemetry = TelemetryHub::new(arbiter, ledger, false, true);
        let shared = Arc::new(RwLock::new(cfg));
        let client = ColabClient::new(Arc::clone(&shared), telemetry);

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
}
