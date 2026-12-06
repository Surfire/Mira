use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tracing::info;

use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::nodes::active_colab_gate_node;
use crate::telemetry::{ColabTelemetry, TelemetryHub};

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
}

impl ColabClient {
    pub fn new(config: Arc<RwLock<MiraConfig>>, telemetry: Arc<TelemetryHub>) -> Arc<Self> {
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

    /// Zero-I/O lookup for `GET /v1/models`. Only returns `colab/<model>` entries when the
    /// Colab gate is enabled AND cached as `ready` from background telemetry.
    pub fn cached_ready_vlm_models(&self) -> Vec<(String, Option<u64>)> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let cache = self.runtime_cache.read().unwrap();
        let ready = cache.state == "ready" || cache.vlm_state.as_deref() == Some("ready");
        if !ready {
            return Vec::new();
        }
        let models = if cache.vlm_models.is_empty() {
            vec!["qwen3.8-27b-heretic".to_string()]
        } else {
            cache.vlm_models.clone()
        };
        models
            .into_iter()
            .map(|m| (format!("colab/{m}"), cache.vlm_context))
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
        cache.vlm_models.is_empty() && cache.reachable && model == "qwen3.8-27b-heretic"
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
                let timeout = if action == "load" || action == "wake" {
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

    pub async fn wake(&self, profile: Option<String>) -> Result<serde_json::Value> {
        let base = self.base_url()?;
        info!(?profile, "sending wake to Colab gate");
        let mut body = serde_json::json!({});
        if let Some(p) = profile {
            body["profile"] = serde_json::Value::String(p);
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
        let _ = self.probe(false).await;
        if status.is_success() {
            Ok(serde_json::from_str(&text)
                .unwrap_or_else(|_| serde_json::json!({ "ok": true, "raw": text })))
        } else {
            Err(anyhow!("Colab gate wake failed ({status}): {text}"))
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
    fn cached_ready_models_only_exposed_when_enabled_and_ready() {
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

        // Sleeping -> zero models exposed on /v1/models
        let sleeping_status = serde_json::json!({
            "state": "sleeping",
            "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": "unloaded" }
        });
        client.update_runtime_from_status(true, "sleeping", Some(&sleeping_status), None);
        assert!(client.cached_ready_vlm_models().is_empty());
        assert!(client.matches_unprefixed_vlm_model("qwen3.8-27b-heretic"));

        // Ready -> colab/<model> exposed with zero network I/O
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
            client.cached_ready_vlm_models(),
            vec![("colab/qwen3.8-27b-heretic".to_string(), Some(131072))]
        );

        // Live config disable takes effect immediately without restart
        shared
            .write()
            .unwrap()
            .nodes
            .get_mut("colab")
            .unwrap()
            .enabled = false;
        assert!(client.cached_ready_vlm_models().is_empty());
        assert!(!client.matches_unprefixed_vlm_model("qwen3.8-27b-heretic"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
