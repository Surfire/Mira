use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use tracing::{info, warn};

use super::client::{
    ColabClient, ColabExposedModel, ColabWakeOptions, MAX_CONSECUTIVE_POLL_ERRORS,
    format_colab_boot_failure,
};

impl ColabClient {
    /// Acquire a shared Colab VLM GPU lease (mutually exclusive with ComfyUI media runs)
    /// and ensure the Colab VM & VLM are ready before streaming. Returns `(resolved_node_id, lease)`.
    pub async fn acquire_vlm_lease(
        &self,
    ) -> Result<(String, tokio::sync::OwnedRwLockReadGuard<()>)> {
        let (active_id, _) = self.resolve_node(None)?;
        let (_, lease) = self.acquire_vlm_lease_for(&active_id).await?;
        Ok((active_id, lease))
    }

    pub(crate) async fn acquire_vlm_lease_for(
        &self,
        expected_id: &str,
    ) -> Result<(String, tokio::sync::OwnedRwLockReadGuard<()>)> {
        let lease = self.gpu_lease_for(expected_id).read_owned().await;
        // The active gate can change while the lease is queued. Verify before any I/O
        // and use the same endpoint for readiness and the evaluation request.
        let (active_id, node_cfg) = self.resolve_node(None)?;
        if !active_id.eq_ignore_ascii_case(expected_id) {
            return Err(anyhow!(
                "Colab VLM requires the primary gate; expected '{expected_id}', found '{active_id}'"
            ));
        }
        let base = Self::base_url_from_node(&node_cfg);
        self.ensure_vlm_ready_on(active_id, node_cfg).await?;
        Ok((base, lease))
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

    pub async fn vlm_action(&self, action: &str) -> Result<serde_json::Value> {
        let (active_id, node_cfg) = self.resolve_node(None)?;
        let base = Self::base_url_from_node(&node_cfg);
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
                let gpu_lease = self.gpu_lease_for(&active_id);
                let _gpu_guard = if matches!(action, "unload" | "sleep") {
                    Some(gpu_lease.try_write().map_err(|_| {
                        anyhow!(
                            "409 Conflict: Colab GPU is busy with an active job; cannot '{action}' VLM while inference is in flight"
                        )
                    })?)
                } else {
                    None
                };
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

    /// Ensure the Colab VM is awake AND the VLM is loaded before proxying `/v1/chat/completions`.
    /// Serialized by `wake_lock` so concurrent requests share a single cold boot + VLM load.
    pub async fn ensure_vlm_ready(&self) -> Result<()> {
        let (active_id, node_cfg) = self.resolve_node(None)?;
        self.ensure_vlm_ready_on(active_id, node_cfg).await
    }

    async fn ensure_vlm_ready_on(
        &self,
        active_id: String,
        node_cfg: crate::config::NodeConfig,
    ) -> Result<()> {
        let base = Self::base_url_from_node(&node_cfg);
        let state_dir = Self::state_dir_for_node(&node_cfg);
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

        let wake_lock = self.wake_lock_for(&active_id);
        let _guard = wake_lock.lock().await;
        let mut status = self.fetch_gate_status(&base).await?;
        if is_ready(&status) {
            return Ok(());
        }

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
                node_id = %active_id,
                state = initial_state,
                "auto-waking Colab VM for VLM request"
            );
            self.wake_inner_for(Some(&active_id), ColabWakeOptions::default(), false)
                .await?;
            status = self.fetch_gate_status(&base).await?;
        }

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
                let tail = self.read_session_log_tail_in(&state_dir, 12).await;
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

    /// Best-effort sleep of the Colab 27B VLM if it currently holds GPU VRAM.
    pub(crate) async fn sleep_vlm_if_holding_vram(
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
}
