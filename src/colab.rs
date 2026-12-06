use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tracing::info;

use crate::config::{MiraConfig, NodeConfig, expand_tilde};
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

struct CachedUsage {
    balance: Option<f64>,
    fetched_at: Instant,
}

pub struct ColabClient {
    cfg: Option<NodeConfig>,
    state_dir: PathBuf,
    http: reqwest::Client,
    telemetry: Arc<TelemetryHub>,
    cached_usage: Mutex<Option<CachedUsage>>,
}

impl ColabClient {
    pub fn new(cfg: &MiraConfig, telemetry: Arc<TelemetryHub>) -> Arc<Self> {
        let node_cfg = cfg.nodes.get("colab").cloned();
        let state_dir = node_cfg
            .as_ref()
            .and_then(|c| c.model_cache_dir.as_deref())
            .map(expand_tilde)
            .unwrap_or_else(|| expand_tilde("~/.local/share/vpipe-colab"));
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("failed to build colab reqwest client");
        Arc::new(Self {
            cfg: node_cfg,
            state_dir,
            http,
            telemetry,
            cached_usage: Mutex::new(None),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.as_ref().is_some_and(|c| c.enabled)
    }

    fn base_url(&self) -> Result<String> {
        let cfg = self
            .cfg
            .as_ref()
            .filter(|c| c.enabled)
            .ok_or_else(|| anyhow!("Colab gate node is disabled in mira.toml"))?;
        Ok(cfg
            .base_url
            .clone()
            .unwrap_or_else(|| "http://127.0.0.1:18788".to_string())
            .trim_end_matches('/')
            .to_string())
    }

    fn read_local_cu_ledger(&self) -> (Option<f64>, Option<f64>) {
        let path = self.state_dir.join("cu_ledger.json");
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
        let path = self.state_dir.join("session.json");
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

    pub async fn probe(&self, force_cu: bool) -> ColabStatusDetail {
        let Ok(base) = self.base_url() else {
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

        let (reachable, state, gpu_model) = match resp {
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
                (true, st, gpu)
            }
            _ => (false, "offline".to_string(), profile.clone()),
        };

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
}
