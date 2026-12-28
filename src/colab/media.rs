use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::watch;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::expand_tilde;
use crate::jobs::JobTaskGuard;
use crate::ledger::{JobRecord, RemoteFetchHandle};
use crate::wsl::{ImageGenRequest, VideoGenRequest};

use super::client::{
    ColabClient, ColabWakeOptions, MAX_CONSECUTIVE_POLL_ERRORS, estimate_colab_cu,
    extract_gate_cu_used, format_colab_boot_failure,
};
use super::comfy_graph::{
    ComfyImageGraphParams, ComfyVideoGraphParams, H3_CLIP_NVFP4, align_32, build_comfy_image_graph,
    build_comfy_video_graph, extract_comfy_saved_output, is_sulphur3_model,
    normalize_colab_image_model, normalize_colab_video_model, resolve_h3_encoder,
};

#[derive(Debug)]
pub enum ColabViewFetchError {
    Expired(String),
    Transient(anyhow::Error),
}

impl std::fmt::Display for ColabViewFetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Expired(msg) => write!(f, "{msg}"),
            Self::Transient(err) => write!(f, "{err}"),
        }
    }
}

#[derive(Debug, Clone)]
struct ComfySavedOutput {
    prompt_id: String,
    filename: String,
    subfolder: String,
    file_type: String,
}

enum ColabInferenceOutcome {
    InlineBytes { prompt_id: String, bytes: Vec<u8> },
    ComfyView { output: ComfySavedOutput },
}

struct ColabGpuPhaseOutput {
    accelerator: Option<String>,
    meta_fields: serde_json::Value,
    gen_sec: f64,
    observed_cu_delta: Option<f64>,
    outcome: ColabInferenceOutcome,
}

enum ColabMediaOutcome {
    Succeeded {
        accel: String,
        meta: serde_json::Value,
        artifacts: Vec<String>,
    },
    FetchFailed {
        accel: String,
        meta: serde_json::Value,
        error: String,
        remote_handle: Option<String>,
    },
    Failed(anyhow::Error),
}

enum ColabMediaRequest {
    Image(ImageGenRequest),
    Video(VideoGenRequest),
}

impl ColabMediaRequest {
    fn modality(&self) -> &'static str {
        match self {
            Self::Image(_) => "image",
            Self::Video(_) => "video",
        }
    }

    fn workflow_id(&self, model: &str, has_input: bool) -> &'static str {
        match self {
            Self::Image(_) => {
                if has_input {
                    "image-edit"
                } else {
                    "image-t2i"
                }
            }
            Self::Video(_) => match (is_sulphur3_model(model), has_input) {
                (true, true) => "video-sulphur3-i2v",
                (true, false) => "video-sulphur3-t2v",
                (false, true) => "video-i2v",
                (false, false) => "video-t2v",
            },
        }
    }

    fn upload_phase_label(&self) -> &'static str {
        match self {
            Self::Image(_) => "uploading reference image",
            Self::Video(_) => "uploading first-frame image",
        }
    }

    fn expected_ext(&self) -> &'static str {
        match self {
            Self::Image(_) => ".png",
            Self::Video(_) => ".mp4",
        }
    }

    fn artifact_name(&self) -> &'static str {
        match self {
            Self::Image(_) => "output.png",
            Self::Video(_) => "output.mp4",
        }
    }

    fn timeout(&self) -> Duration {
        match self {
            Self::Image(_) => Duration::from_secs(900),
            Self::Video(_) => Duration::from_secs(1800),
        }
    }
}

/// Inspect `/_gate/profiles` payload for a declarative workflow execution endpoint
/// advertised by a newer Colab Gate (returns relative/absolute URL when present).
pub(crate) fn find_declarative_workflow_endpoint(
    profiles_json: &serde_json::Value,
    workflow_id: &str,
) -> Option<String> {
    let profiles = profiles_json.get("profiles")?.as_array()?;
    for prof in profiles {
        let Some(wfs) = prof.get("workflows").and_then(|v| v.as_array()) else {
            continue;
        };
        for wf in wfs {
            if wf.get("id").and_then(|v| v.as_str()) != Some(workflow_id) {
                continue;
            }
            if let Some(url) = wf
                .get("execute_url")
                .or_else(|| wf.get("run_url"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(url.to_string());
            }
            if wf.get("declarative").and_then(|v| v.as_bool()) == Some(true) {
                return Some(format!("/_gate/workflows/{workflow_id}/run"));
            }
        }
    }
    None
}

impl ColabClient {
    /// Best-effort interrupt of any active ComfyUI prompt on Colab.
    /// Returns `true` when the remote ComfyUI endpoint confirmed the interrupt.
    async fn interrupt_comfy(&self, base: &str) -> bool {
        matches!(
            self.http
                .post(format!("{base}/interrupt"))
                .timeout(Duration::from_secs(5))
                .send()
                .await,
            Ok(resp) if resp.status().is_success()
        )
    }

    /// Auto-wake Colab VM if sleeping, free VLM VRAM if occupied, ensure workflow weights are fetched
    /// onto the VM, and verify ComfyUI `/system_stats` responds.
    /// Returns `(accelerator, initial_observed_cu_used)`.
    #[allow(clippy::too_many_arguments)]
    async fn ensure_comfy_ready(
        &self,
        node_id: &str,
        base: &str,
        state_dir: &Path,
        job_id: &str,
        workflow_id: &str,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(Option<String>, Option<f64>)> {
        let mut accelerator: Option<String>;
        let mut initial_cu_used: Option<f64>;

        {
            let wake_lock = self.wake_lock_for(node_id);
            let _wake_guard = wake_lock.lock().await;
            let mut status = self.fetch_gate_status_for(Some(node_id), base).await?;

            let stop_deadline = Instant::now() + Duration::from_secs(60);
            let mut consecutive_errors: u32 = 0;
            while status.get("state").and_then(|v| v.as_str()) == Some("stopping") {
                if *cancel_rx.borrow() {
                    return Err(anyhow!("cancelled by user"));
                }
                if Instant::now() >= stop_deadline {
                    return Err(anyhow!(
                        "Colab gate '{node_id}' remained in 'stopping' state"
                    ));
                }
                self.jobs
                    .set_progress(job_id, 4.0, "waiting for previous Colab stop".to_string());
                tokio::select! {
                    _ = tokio::time::sleep(self.poll_interval) => {}
                    _ = cancel_rx.changed() => return Err(anyhow!("cancelled by user")),
                }
                match self.fetch_gate_status_for(Some(node_id), base).await {
                    Ok(s) => {
                        consecutive_errors = 0;
                        status = s;
                    }
                    Err(err) => {
                        consecutive_errors += 1;
                        if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                            return Err(err);
                        }
                        warn!(job_id, node_id, %err, consecutive_errors, "transient Colab status poll error during stopping drain; retrying");
                    }
                }
            }

            let mut log_offset = self.session_log_len_in(state_dir).await;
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
                self.wake_inner_for(Some(node_id), ColabWakeOptions::default(), false)
                    .await?;
                status = self.fetch_gate_status_for(Some(node_id), base).await?;
            }

            let vm_deadline = Instant::now() + Duration::from_secs(1200);
            let mut last_logged_label = String::new();
            consecutive_errors = 0;
            loop {
                if *cancel_rx.borrow() {
                    return Err(anyhow!("cancelled by user"));
                }
                for line in self
                    .read_session_log_since_in(state_dir, &mut log_offset)
                    .await
                {
                    self.jobs.push_log(job_id, format!("[{node_id}] {line}"));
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
                            "[{node_id}] VM ready (accelerator={})",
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
                        self.read_session_log_tail_in(state_dir, 12).await
                    } else {
                        recent_boot_lines.clone()
                    };
                    return Err(anyhow!("{}", format_colab_boot_failure(&st, reason, &tail)));
                }
                if Instant::now() >= vm_deadline {
                    return Err(anyhow!(
                        "timed out waiting for Colab VM '{node_id}' to become ready (last state={st})"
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
                match self.fetch_gate_status_for(Some(node_id), base).await {
                    Ok(s) => {
                        consecutive_errors = 0;
                        status = s;
                    }
                    Err(err) => {
                        consecutive_errors += 1;
                        if consecutive_errors > MAX_CONSECUTIVE_POLL_ERRORS {
                            return Err(err);
                        }
                        warn!(job_id, node_id, %err, consecutive_errors, "transient Colab status poll error while booting VM; retrying");
                    }
                }
            }

            self.sleep_vlm_if_holding_vram(base, &status, job_id).await;
        }

        let fetch_deadline = Instant::now() + Duration::from_secs(900);
        let mut fetch_requested = false;
        let mut fetch_poll_errors: u32 = 0;
        loop {
            if *cancel_rx.borrow() {
                return Err(anyhow!("cancelled by user"));
            }
            let status = match self.fetch_gate_status_for(Some(node_id), base).await {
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

    /// Prefer declarative `/_gate/profiles` workflow execution when advertised by Gate;
    /// returns `Ok(None)` when Gate does not advertise declarative dispatch (clean fallback to `comfy_graph.rs`).
    #[allow(clippy::too_many_arguments)]
    async fn try_declarative_profile_dispatch(
        &self,
        base: &str,
        job_id: &str,
        workflow_id: &str,
        params: &serde_json::Value,
        timeout: Duration,
        cancel_rx: &mut watch::Receiver<bool>,
        cleanup_ok: &mut bool,
    ) -> Result<Option<(String, Vec<u8>)>> {
        if *cancel_rx.borrow() {
            return Err(anyhow!("cancelled by user"));
        }
        let prof_resp = tokio::select! {
            r = self
                .http
                .get(format!("{base}/_gate/profiles"))
                .timeout(Duration::from_secs(3))
                .send() => r,
            _ = cancel_rx.changed() => {
                return Err(anyhow!("cancelled by user"));
            }
        };
        let Ok(prof_resp) = prof_resp else {
            return Ok(None);
        };
        if !prof_resp.status().is_success() {
            return Ok(None);
        }
        let Ok(prof_json) = prof_resp.json::<serde_json::Value>().await else {
            return Ok(None);
        };
        let Some(endpoint) = find_declarative_workflow_endpoint(&prof_json, workflow_id) else {
            return Ok(None);
        };

        let url = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
            endpoint
        } else {
            format!("{base}/{}", endpoint.trim_start_matches('/'))
        };
        self.jobs.push_log(
            job_id,
            format!("[colab] using declarative Gate profile dispatch: {workflow_id}"),
        );
        self.jobs.set_progress(
            job_id,
            45.0,
            "generating via Colab Gate profile".to_string(),
        );

        let resp = tokio::select! {
            r = self
                .http
                .post(&url)
                .json(params)
                .timeout(timeout)
                .send() => r,
            _ = cancel_rx.changed() => {
                *cleanup_ok = self.interrupt_comfy(base).await;
                return Err(anyhow!("cancelled by user"));
            }
        };
        let Ok(resp) = resp else {
            return Ok(None);
        };
        let status = resp.status();
        if matches!(status.as_u16(), 404 | 405 | 501) {
            return Ok(None);
        }
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            return Err(anyhow!(
                "Colab declarative workflow '{workflow_id}' failed ({status}): {txt}"
            ));
        }

        let is_json = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("application/json"));

        if !is_json {
            let bytes = tokio::select! {
                b = resp.bytes() => b.context("failed to read declarative workflow media bytes")?.to_vec(),
                _ = cancel_rx.changed() => {
                    *cleanup_ok = self.interrupt_comfy(base).await;
                    return Err(anyhow!("cancelled by user"));
                }
            };
            if bytes.is_empty() {
                return Err(anyhow!("declarative workflow returned empty artifact"));
            }
            return Ok(Some((format!("decl-{job_id}"), bytes)));
        }

        let json = tokio::select! {
            j = resp.json::<serde_json::Value>() => j.context("invalid JSON from declarative workflow endpoint")?,
            _ = cancel_rx.changed() => {
                *cleanup_ok = self.interrupt_comfy(base).await;
                return Err(anyhow!("cancelled by user"));
            }
        };
        if let Some(b64) = json
            .get("artifact_base64")
            .or_else(|| json.get("data_base64"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            let bytes = decode_base64_image(b64)?;
            let pid = json
                .get("prompt_id")
                .or_else(|| json.get("job_id"))
                .and_then(|v| v.as_str())
                .unwrap_or(job_id)
                .to_string();
            return Ok(Some((pid, bytes)));
        }
        Ok(None)
    }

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
    async fn submit_and_wait_comfy_output(
        &self,
        base: &str,
        job_id: &str,
        graph: serde_json::Value,
        targets: &[String],
        expected_ext: &str,
        timeout: Duration,
        cancel_rx: &mut watch::Receiver<bool>,
        cleanup_ok: &mut bool,
    ) -> Result<ComfySavedOutput> {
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
                *cleanup_ok = self.interrupt_comfy(base).await;
                return Err(anyhow!("cancelled by user"));
            }
            if Instant::now() >= deadline {
                *cleanup_ok = self.interrupt_comfy(base).await;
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
                    *cleanup_ok = self.interrupt_comfy(base).await;
                    return Err(anyhow!("cancelled by user"));
                }
            }
        };

        let (filename, subfolder, file_type) =
            extract_comfy_saved_output(&record, targets, expected_ext)?;
        Ok(ComfySavedOutput {
            prompt_id,
            filename,
            subfolder,
            file_type,
        })
    }

    pub(crate) async fn download_comfy_view(
        &self,
        base: &str,
        filename: &str,
        subfolder: &str,
        file_type: &str,
    ) -> std::result::Result<Vec<u8>, ColabViewFetchError> {
        let view_resp = self
            .http
            .get(format!("{base}/view"))
            .query(&[
                ("filename", filename),
                ("subfolder", subfolder),
                ("type", file_type),
            ])
            .timeout(Duration::from_secs(300))
            .send()
            .await
            .context("failed to download output from Colab ComfyUI /view")
            .map_err(ColabViewFetchError::Transient)?;
        let v_status = view_resp.status();
        if v_status == reqwest::StatusCode::NOT_FOUND || v_status == reqwest::StatusCode::GONE {
            let err_txt = view_resp.text().await.unwrap_or_default();
            return Err(ColabViewFetchError::Expired(format!(
                "ComfyUI /view returned {v_status}: {err_txt}"
            )));
        }
        if !v_status.is_success() {
            let err_txt = view_resp.text().await.unwrap_or_default();
            return Err(ColabViewFetchError::Transient(anyhow!(
                "ComfyUI /view download failed ({v_status}): {err_txt}"
            )));
        }
        let raw = view_resp
            .bytes()
            .await
            .context("failed to read output bytes from ComfyUI /view")
            .map_err(ColabViewFetchError::Transient)?
            .to_vec();
        if raw.is_empty() {
            return Err(ColabViewFetchError::Transient(anyhow!(
                "Colab ComfyUI returned an empty media artifact"
            )));
        }
        Ok(raw)
    }

    /// Re-download a previously generated ComfyUI output via `/view` without acquiring the GPU lock.
    pub(crate) async fn retry_download_comfy_view(
        &self,
        node_id: &str,
        filename: &str,
        subfolder: &str,
        file_type: &str,
    ) -> std::result::Result<Vec<u8>, ColabViewFetchError> {
        let base = self
            .base_url_for(Some(node_id))
            .map_err(ColabViewFetchError::Transient)?;
        self.download_comfy_view(&base, filename, subfolder, file_type)
            .await
    }

    /// Spawn a tracked Colab ComfyUI Image generation job (`colab/minimax-h3-image`, T2I or I2I edit).
    #[allow(dead_code)]
    pub fn spawn_image_job(self: &Arc<Self>, req: ImageGenRequest) -> Result<String> {
        let target_node = req.node.clone();
        self.spawn_image_job_on_node(target_node.as_deref(), req)
    }

    /// Spawn a tracked Colab ComfyUI Image generation job targeting a specific configured `colab_gate` node ID.
    pub fn spawn_image_job_on_node(
        self: &Arc<Self>,
        node_id: Option<&str>,
        req: ImageGenRequest,
    ) -> Result<String> {
        let model = normalize_colab_image_model(req.model.as_deref());
        let primary_ref =
            select_primary_ref_image(req.input_image_base64.as_deref(), &req.input_images_base64);
        let input_bytes = decode_optional_ref_image(primary_ref)?;
        if req.prompt.trim().is_empty() {
            return Err(anyhow!("prompt must not be empty"));
        }
        self.spawn_media_job(
            node_id,
            "img",
            model,
            ColabMediaRequest::Image(req),
            input_bytes,
        )
    }

    /// Spawn a tracked Colab ComfyUI Video generation job (`colab/minimax-h3-video` or `colab/sulphur-3`, T2V or I2V).
    #[allow(dead_code)]
    pub fn spawn_video_job(self: &Arc<Self>, req: VideoGenRequest) -> Result<String> {
        let target_node = req.node.clone();
        self.spawn_video_job_on_node(target_node.as_deref(), req)
    }

    /// Spawn a tracked Colab ComfyUI Video generation job targeting a specific configured `colab_gate` node ID.
    pub fn spawn_video_job_on_node(
        self: &Arc<Self>,
        node_id: Option<&str>,
        req: VideoGenRequest,
    ) -> Result<String> {
        let model = normalize_colab_video_model(req.model.as_deref());
        let primary_ref =
            select_primary_ref_image(req.input_image_base64.as_deref(), &req.input_images_base64);
        let input_bytes = decode_optional_ref_image(primary_ref)?;
        if req.prompt.trim().is_empty() {
            return Err(anyhow!("prompt must not be empty"));
        }
        self.spawn_media_job(
            node_id,
            "vid",
            model,
            ColabMediaRequest::Video(req),
            input_bytes,
        )
    }

    fn spawn_media_job(
        self: &Arc<Self>,
        node_id: Option<&str>,
        prefix: &str,
        model: String,
        req: ColabMediaRequest,
        input_bytes: Option<Vec<u8>>,
    ) -> Result<String> {
        let (resolved_node_id, node_cfg) = self.resolve_node(node_id)?;
        let base = Self::base_url_from_node(&node_cfg);
        let state_dir = Self::state_dir_for_node(&node_cfg);
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            req.modality().to_string(),
            resolved_node_id.clone(),
            model.clone(),
        );
        let client = Arc::clone(self);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            client
                .execute_media_job(
                    resolved_node_id,
                    base,
                    state_dir,
                    job_id_bg,
                    model,
                    req,
                    input_bytes,
                    cancel_rx,
                )
                .await;
        });

        Ok(job_id)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_media_job(
        &self,
        node_id: String,
        base: String,
        state_dir: PathBuf,
        job_id: String,
        model: String,
        req: ColabMediaRequest,
        input_bytes: Option<Vec<u8>>,
        mut cancel_rx: watch::Receiver<bool>,
    ) {
        let created_at = Utc::now().to_rfc3339();
        let task_started = Instant::now();
        let modality = req.modality();
        let mut guard = JobTaskGuard::new(
            Arc::clone(&self.jobs),
            Arc::clone(&self.ledger),
            job_id.clone(),
            modality.to_string(),
            node_id.clone(),
            model.clone(),
            created_at.clone(),
            task_started,
        );
        if *cancel_rx.borrow() {
            self.finalize_media_job(
                node_id,
                job_id,
                modality.to_string(),
                model,
                created_at,
                task_started,
                ColabMediaOutcome::Failed(anyhow!("cancelled while queued")),
                true,
                true,
            )
            .await;
            guard.disarm();
            return;
        }
        let gpu_lease = self.gpu_lease_for(&node_id);
        if gpu_lease.try_write().is_err() {
            self.jobs
                .set_status(&job_id, "queued", format!("queued for {node_id} GPU slot"));
        }
        let gpu_guard = tokio::select! {
            g = gpu_lease.write_owned() => g,
            _ = cancel_rx.changed() => {
                self.finalize_media_job(
                    node_id,
                    job_id,
                    modality.to_string(),
                    model,
                    created_at,
                    task_started,
                    ColabMediaOutcome::Failed(anyhow!("cancelled while queued")),
                    true,
                    true,
                )
                .await;
                guard.disarm();
                return;
            }
        };
        if *cancel_rx.borrow() {
            drop(gpu_guard);
            self.finalize_media_job(
                node_id,
                job_id,
                modality.to_string(),
                model,
                created_at,
                task_started,
                ColabMediaOutcome::Failed(anyhow!("cancelled by user")),
                true,
                true,
            )
            .await;
            guard.disarm();
            return;
        }
        self.jobs.set_status(
            &job_id,
            "running",
            format!("preparing Colab GPU runtime ({node_id})"),
        );
        let total_started = Instant::now();
        let local_out_dir = self.outputs_dir.join(&job_id);
        let has_input = input_bytes.is_some();
        let workflow_id = req.workflow_id(&model, has_input);
        let artifact_name = req.artifact_name();
        let expected_ext = req.expected_ext();
        let timeout = req.timeout();
        let mut cleanup_ok = true;

        // Phase 1 (GPU-bound): boot/readiness, upload ref, run inference, observe CU delta.
        let gpu_phase: Result<ColabGpuPhaseOutput> = async {
            tokio::fs::create_dir_all(&local_out_dir)
                .await
                .context("failed to create local job output directory")?;

            let (accelerator, start_cu_used) = self
                .ensure_comfy_ready(
                    &node_id,
                    &base,
                    &state_dir,
                    &job_id,
                    workflow_id,
                    &mut cancel_rx,
                )
                .await?;
            let load_sec = round2(total_started.elapsed().as_secs_f64());

            let clip_name = self.detect_h3_clip(&base).await;
            self.jobs.push_log(
                &job_id,
                format!("[colab] resolved H3 CLIP encoder: {clip_name}"),
            );

            let remote_input = if let Some(ref bytes) = input_bytes {
                tokio::fs::write(local_out_dir.join("ref.png"), bytes)
                    .await
                    .context("failed to save ref.png")?;
                self.jobs
                    .set_progress(&job_id, 40.0, req.upload_phase_label().to_string());
                Some(self.upload_comfy_image(&base, bytes).await?)
            } else {
                None
            };

            let (declarative_payload, graph, targets, meta_fields) = match &req {
                ColabMediaRequest::Image(img_req) => {
                    let steps = img_req
                        .steps
                        .filter(|&s| s > 0)
                        .map(|s| s.clamp(1, 50))
                        .unwrap_or(6);
                    for w in img_req.collect_guardrail_warnings(&model, steps) {
                        self.jobs.push_log(&job_id, format!("[mira:warn] {w}"));
                    }
                    let explicit_req = img_req.effective_explicit_size();
                    let (raw_w, raw_h, use_explicit) = if explicit_req {
                        let (w, h) = img_req.resolved_dimensions();
                        (w, h, true)
                    } else if let Some(ref bytes) = input_bytes
                        && let Some((rw, rh)) = crate::characters::inspect_image_dimensions(bytes)
                    {
                        let (aw, ah) = crate::characters::resolve_auto_single_ref_canvas(
                            rw,
                            rh,
                            crate::characters::AUTO_SINGLE_REF_MIN_SHORT_EDGE,
                            2048,
                        );
                        (aw, ah, true)
                    } else {
                        let (w, h) = img_req.resolved_dimensions();
                        (w, h, input_bytes.is_none())
                    };
                    let width = align_32(raw_w, 512, 4096);
                    let height = align_32(raw_h, 512, 4096);
                    let seed = resolve_seed(img_req.seed);
                    let params = ComfyImageGraphParams {
                        prompt: img_req.prompt.clone(),
                        width,
                        height,
                        explicit_size: use_explicit,
                        steps,
                        seed,
                        clip_name: clip_name.clone(),
                        remote_input_image: remote_input.clone(),
                    };
                    let (graph, targets) = build_comfy_image_graph(&params);
                    let decl = serde_json::json!({
                        "workflow_id": workflow_id,
                        "model": model,
                        "prompt": img_req.prompt,
                        "width": width,
                        "height": height,
                        "steps": steps,
                        "guidance": img_req.guidance.unwrap_or(0.0),
                        "seed": seed,
                        "remote_input_image": remote_input,
                    });
                    let meta = serde_json::json!({
                        "modality": "image",
                        "model": model,
                        "node": node_id,
                        "accelerator": accelerator,
                        "prompt": img_req.prompt,
                        "width": width,
                        "height": height,
                        "steps": steps,
                        "guidance": img_req.guidance.unwrap_or(0.0),
                        "seed": seed,
                        "load_sec": load_sec,
                        "has_input_image": has_input,
                        "clip_encoder": clip_name,
                        "artifact": artifact_name,
                    });
                    (decl, graph, targets, meta)
                }
                ColabMediaRequest::Video(vid_req) => {
                    let width = align_32(vid_req.width.unwrap_or(1280), 320, 1280);
                    let height = align_32(vid_req.height.unwrap_or(704), 320, 1280);
                    let fps = vid_req.resolved_fps();
                    let guidance = vid_req.resolved_guidance();
                    let lora_scale = vid_req.resolved_lora_scale();
                    let seed = resolve_seed(vid_req.seed);
                    let params = ComfyVideoGraphParams {
                        prompt: vid_req.prompt.clone(),
                        model: model.clone(),
                        width,
                        height,
                        num_frames: vid_req.num_frames.unwrap_or(121),
                        fps,
                        steps: vid_req.steps.unwrap_or(8),
                        seed,
                        clip_name: clip_name.clone(),
                        remote_first_frame: remote_input.clone(),
                        lora: vid_req.lora.clone().filter(|s| !s.trim().is_empty()),
                        lora_scale,
                    };
                    let (graph, targets, quantized_frames, effective_steps, turbo_enabled) =
                        build_comfy_video_graph(&params);
                    self.jobs.push_log(
                        &job_id,
                        format!(
                            "[colab] queuing {model} ({width}x{height}, {quantized_frames}f @{fps}fps, steps={effective_steps}, turbo={turbo_enabled})"
                        ),
                    );
                    let decl = serde_json::json!({
                        "workflow_id": workflow_id,
                        "model": model,
                        "prompt": vid_req.prompt,
                        "width": width,
                        "height": height,
                        "num_frames": quantized_frames,
                        "fps": fps,
                        "steps": effective_steps,
                        "guidance": guidance,
                        "seed": seed,
                        "remote_first_frame": remote_input,
                        "lora": vid_req.lora,
                        "lora_scale": lora_scale,
                    });
                    let meta = serde_json::json!({
                        "modality": "video",
                        "model": model,
                        "node": node_id,
                        "accelerator": accelerator,
                        "prompt": vid_req.prompt,
                        "width": width,
                        "height": height,
                        "num_frames": quantized_frames,
                        "fps": fps,
                        "steps": effective_steps,
                        "turbo": turbo_enabled,
                        "guidance": guidance,
                        "seed": seed,
                        "load_sec": load_sec,
                        "has_input_image": has_input,
                        "clip_encoder": clip_name,
                        "artifact": artifact_name,
                    });
                    (decl, graph, targets, meta)
                }
            };

            let gen_started = Instant::now();
            let inference_outcome = if let Some((pid, bytes)) = self
                .try_declarative_profile_dispatch(
                    &base,
                    &job_id,
                    workflow_id,
                    &declarative_payload,
                    timeout,
                    &mut cancel_rx,
                    &mut cleanup_ok,
                )
                .await?
            {
                ColabInferenceOutcome::InlineBytes {
                    prompt_id: pid,
                    bytes,
                }
            } else {
                let output = self
                    .submit_and_wait_comfy_output(
                        &base,
                        &job_id,
                        graph,
                        &targets,
                        expected_ext,
                        timeout,
                        &mut cancel_rx,
                        &mut cleanup_ok,
                    )
                    .await?;
                ColabInferenceOutcome::ComfyView { output }
            };
            let gen_sec = round2(gen_started.elapsed().as_secs_f64());
            let observed_cu_delta = self
                .observe_cu_delta(Some(&node_id), &base, start_cu_used)
                .await;

            Ok(ColabGpuPhaseOutput {
                accelerator,
                meta_fields,
                gen_sec,
                observed_cu_delta,
                outcome: inference_outcome,
            })
        }
        .await;

        // Decouple GPU lease immediately after inference + CU delta observation,
        // BEFORE `/view` HTTP download and local disk writes.
        drop(gpu_guard);

        // Phase 2 (network/disk I/O only, no GPU lock held):
        let outcome = match gpu_phase {
            Err(err) => ColabMediaOutcome::Failed(err),
            Ok(ColabGpuPhaseOutput {
                accelerator,
                mut meta_fields,
                gen_sec,
                observed_cu_delta,
                outcome: inf_outcome,
            }) => {
                let accel = accelerator.unwrap_or_else(|| node_id.clone());
                let prompt_id = match &inf_outcome {
                    ColabInferenceOutcome::InlineBytes { prompt_id, .. } => prompt_id.clone(),
                    ColabInferenceOutcome::ComfyView { output } => output.prompt_id.clone(),
                };
                if let Some(obj) = meta_fields.as_object_mut() {
                    obj.insert("gen_sec".to_string(), serde_json::json!(gen_sec));
                    obj.insert(
                        "observed_cu_delta".to_string(),
                        serde_json::json!(observed_cu_delta),
                    );
                    obj.insert("prompt_id".to_string(), serde_json::json!(prompt_id));
                }
                if let Ok(meta_bytes) = serde_json::to_string_pretty(&meta_fields) {
                    let _ = atomic_write_bytes_async(
                        local_out_dir.join("metadata.json"),
                        meta_bytes.into_bytes(),
                    )
                    .await;
                }

                if *cancel_rx.borrow() {
                    ColabMediaOutcome::Failed(anyhow!("cancelled by user"))
                } else {
                    match inf_outcome {
                        ColabInferenceOutcome::InlineBytes { bytes, .. } => {
                            if !crate::gateway::artifacts::is_valid_media_bytes(
                                artifact_name,
                                &bytes,
                            ) {
                                ColabMediaOutcome::Failed(anyhow!(
                                    "Colab returned invalid or corrupted {modality} artifact ({artifact_name})"
                                ))
                            } else if let Err(err) =
                                atomic_write_bytes_async(local_out_dir.join(artifact_name), bytes)
                                    .await
                            {
                                ColabMediaOutcome::Failed(err)
                            } else {
                                let (artifacts, primary_art) =
                                    crate::gateway::artifacts::collect_job_artifacts(
                                        &job_id,
                                        modality,
                                        &local_out_dir,
                                    );
                                if primary_art.is_none() {
                                    ColabMediaOutcome::Failed(anyhow!(
                                        "Colab {modality} job produced no valid primary media artifact"
                                    ))
                                } else {
                                    ColabMediaOutcome::Succeeded {
                                        accel,
                                        meta: meta_fields,
                                        artifacts,
                                    }
                                }
                            }
                        }
                        ColabInferenceOutcome::ComfyView { output } => {
                            let handle_json = RemoteFetchHandle::ColabComfy {
                                node_id: node_id.clone(),
                                prompt_id: output.prompt_id.clone(),
                                filename: output.filename.clone(),
                                subfolder: output.subfolder.clone(),
                                file_type: output.file_type.clone(),
                            }
                            .to_json_string();
                            self.jobs.set_progress(
                                &job_id,
                                94.0,
                                format!("downloading {}", output.filename),
                            );
                            self.jobs.push_log(
                                &job_id,
                                format!("[colab] downloading ComfyUI output {}", output.filename),
                            );
                            match self
                                .download_comfy_view(
                                    &base,
                                    &output.filename,
                                    &output.subfolder,
                                    &output.file_type,
                                )
                                .await
                            {
                                Err(err) => {
                                    warn!(
                                        job_id,
                                        node = %node_id,
                                        %err,
                                        "Colab /view download failed after inference; preserving remote handle"
                                    );
                                    ColabMediaOutcome::FetchFailed {
                                        accel,
                                        meta: meta_fields,
                                        error: format!(
                                            "artwork generated, remote fetch failed: {err}"
                                        ),
                                        remote_handle: handle_json,
                                    }
                                }
                                Ok(media_bytes) => {
                                    if !crate::gateway::artifacts::is_valid_media_bytes(
                                        artifact_name,
                                        &media_bytes,
                                    ) {
                                        ColabMediaOutcome::FetchFailed {
                                            accel,
                                            meta: meta_fields,
                                            error: format!(
                                                "artwork generated, remote fetch failed: Colab returned invalid or corrupted {modality} artifact ({artifact_name})"
                                            ),
                                            remote_handle: handle_json,
                                        }
                                    } else if let Err(err) = atomic_write_bytes_async(
                                        local_out_dir.join(artifact_name),
                                        media_bytes,
                                    )
                                    .await
                                    {
                                        ColabMediaOutcome::FetchFailed {
                                            accel,
                                            meta: meta_fields,
                                            error: format!(
                                                "artwork generated, remote fetch failed: {err}"
                                            ),
                                            remote_handle: handle_json,
                                        }
                                    } else {
                                        let (artifacts, primary_art) =
                                            crate::gateway::artifacts::collect_job_artifacts(
                                                &job_id,
                                                modality,
                                                &local_out_dir,
                                            );
                                        if primary_art.is_none() {
                                            ColabMediaOutcome::FetchFailed {
                                                accel,
                                                meta: meta_fields,
                                                error: format!(
                                                    "artwork generated, remote fetch failed: Colab {modality} job produced no valid primary media artifact"
                                                ),
                                                remote_handle: handle_json,
                                            }
                                        } else {
                                            ColabMediaOutcome::Succeeded {
                                                accel,
                                                meta: meta_fields,
                                                artifacts,
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        let was_cancelled = *cancel_rx.borrow();
        self.finalize_media_job(
            node_id,
            job_id,
            modality.to_string(),
            model,
            created_at,
            total_started,
            outcome,
            was_cancelled,
            cleanup_ok,
        )
        .await;
        guard.disarm();
    }

    async fn observe_cu_delta(
        &self,
        node_id: Option<&str>,
        base: &str,
        start_cu_used: Option<f64>,
    ) -> Option<f64> {
        let start = start_cu_used?;
        let status = self.fetch_gate_status_for(node_id, base).await.ok()?;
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
        node_id: String,
        job_id: String,
        modality: String,
        model: String,
        created_at: String,
        started: Instant,
        outcome: ColabMediaOutcome,
        was_cancelled: bool,
        cleanup_ok: bool,
    ) {
        let elapsed = started.elapsed().as_secs_f64();
        let gpu_seconds = round2(elapsed);
        let cancel_requested = was_cancelled || self.jobs.is_cancel_requested(&job_id);
        let (status, artifacts, summary, error, estimated_cu, delivery_state, remote_handle) =
            match outcome {
                ColabMediaOutcome::Succeeded {
                    accel,
                    meta,
                    artifacts: arts,
                } if !cancel_requested => {
                    let observed_delta = meta.get("observed_cu_delta").and_then(|v| v.as_f64());
                    let accel_ref = meta
                        .get("accelerator")
                        .and_then(|v| v.as_str())
                        .or(Some(accel.as_str()));
                    let est = estimate_colab_cu(accel_ref, gpu_seconds, observed_delta);
                    (
                        "succeeded".to_string(),
                        arts,
                        Some(format!("{node_id}/{accel}")),
                        None,
                        Some(est),
                        Some("local".to_string()),
                        None,
                    )
                }
                ColabMediaOutcome::Succeeded { accel, meta, .. } => {
                    let observed_delta = meta.get("observed_cu_delta").and_then(|v| v.as_f64());
                    let accel_ref = meta
                        .get("accelerator")
                        .and_then(|v| v.as_str())
                        .or(Some(accel.as_str()));
                    let est = estimate_colab_cu(accel_ref, gpu_seconds, observed_delta);
                    (
                        "cancelled".to_string(),
                        Vec::new(),
                        None,
                        Some("cancelled by user".to_string()),
                        Some(est),
                        None,
                        None,
                    )
                }
                ColabMediaOutcome::FetchFailed {
                    accel,
                    meta,
                    error: err_msg,
                    remote_handle,
                } if !cancel_requested => {
                    let observed_delta = meta.get("observed_cu_delta").and_then(|v| v.as_f64());
                    let accel_ref = meta
                        .get("accelerator")
                        .and_then(|v| v.as_str())
                        .or(Some(accel.as_str()));
                    let est = estimate_colab_cu(accel_ref, gpu_seconds, observed_delta);
                    self.jobs
                        .push_log(&job_id, format!("[{node_id}] fetch_failed: {err_msg}"));
                    (
                        "failed".to_string(),
                        Vec::new(),
                        Some(format!("{node_id}/{accel}")),
                        Some(err_msg),
                        Some(est),
                        Some("fetch_failed".to_string()),
                        remote_handle,
                    )
                }
                ColabMediaOutcome::FetchFailed { accel, meta, .. } => {
                    let observed_delta = meta.get("observed_cu_delta").and_then(|v| v.as_f64());
                    let accel_ref = meta
                        .get("accelerator")
                        .and_then(|v| v.as_str())
                        .or(Some(accel.as_str()));
                    let est = estimate_colab_cu(accel_ref, gpu_seconds, observed_delta);
                    (
                        "cancelled".to_string(),
                        Vec::new(),
                        None,
                        Some("cancelled by user".to_string()),
                        Some(est),
                        None,
                        None,
                    )
                }
                ColabMediaOutcome::Failed(err) => {
                    let st = if cancel_requested || err.to_string().contains("cancelled") {
                        "cancelled"
                    } else {
                        "failed"
                    };
                    self.jobs
                        .push_log(&job_id, format!("[{node_id}] {st}: {err}"));
                    let fallback_accel = self
                        .node_config_by_id(&node_id)
                        .or_else(|| self.active_node())
                        .and_then(|n| n.accelerator_order)
                        .and_then(|v| v.into_iter().next());
                    let est = estimate_colab_cu(fallback_accel.as_deref(), gpu_seconds, None);
                    (
                        st.to_string(),
                        Vec::new(),
                        None,
                        Some(err.to_string()),
                        Some(est),
                        None,
                        None,
                    )
                }
            };

        let fetch_retryable =
            if delivery_state.as_deref() == Some("fetch_failed") && remote_handle.is_some() {
                Some(true)
            } else {
                None
            };

        info!(
            node_id = %node_id,
            job_id = %job_id,
            modality = %modality,
            model = %model,
            status = %status,
            delivery_state = ?delivery_state,
            elapsed_s = elapsed,
            estimated_cu = ?estimated_cu,
            cleanup_ok,
            "Colab ComfyUI media job finished"
        );
        let primary_art = crate::gateway::artifacts::pick_primary_media_url(&modality, &artifacts);

        if let Err(commit_err) = self
            .ledger
            .record_job_commit(JobRecord {
                id: job_id.clone(),
                modality,
                node: node_id,
                model,
                status: status.clone(),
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
                error: error.clone(),
                delivery_state: delivery_state.clone(),
                remote_handle,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            warn!(job_id = %job_id, %commit_err, "failed to commit Colab media job record to ledger");
        }
        self.jobs.finish_job_with_delivery(
            &job_id,
            &status,
            artifacts,
            error,
            cleanup_ok,
            delivery_state,
            fetch_retryable,
        );
    }

    /// Spawn a tracked 0-CU Colab Google Drive cache preparation job.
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
            let mut guard = JobTaskGuard::new(
                Arc::clone(&jobs),
                Arc::clone(&ledger),
                job_id_bg.clone(),
                "sync".to_string(),
                "colab".to_string(),
                "colab/gdrive-cache".to_string(),
                created_at.clone(),
                started,
            );
            if *cancel_rx.borrow() {
                let err = Some("cancelled by user".to_string());
                if let Err(commit_err) = ledger
                    .record_job_commit(JobRecord {
                        id: job_id_bg.clone(),
                        modality: "sync".to_string(),
                        node: "colab".to_string(),
                        model: "colab/gdrive-cache".to_string(),
                        status: "cancelled".to_string(),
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
                        error: err.clone(),
                        delivery_state: None,
                        remote_handle: None,
                        request_mode: None,
                        queue_load_ms: None,
                        first_visible_ms: None,
                        output_chars: None,
                    })
                    .await
                {
                    warn!(job_id = %job_id_bg, %commit_err, "failed to commit cancelled Colab prepare job");
                }
                jobs.finish_job_with_cleanup(&job_id_bg, "cancelled", Vec::new(), err, true);
                guard.disarm();
                return;
            }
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
                    if let Err(commit_err) = ledger
                        .record_job_commit(JobRecord {
                            id: job_id_bg.clone(),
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
                            error: Some(msg.clone()),
                            delivery_state: None,
                            remote_handle: None,
                            request_mode: None,
                            queue_load_ms: None,
                            first_visible_ms: None,
                            output_chars: None,
                        })
                        .await
                    {
                        warn!(job_id = %job_id_bg, %commit_err, "failed to commit Colab prepare spawn failure");
                    }
                    jobs.finish_job_with_cleanup(&job_id_bg, "failed", Vec::new(), Some(msg), true);
                    guard.disarm();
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
            let mut cleanup_ok = true;
            let exit_ok = tokio::select! {
                st = child.wait() => st.map(|s| s.success()).unwrap_or(false),
                _ = cancel_rx.changed() => {
                    cancelled = true;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    cleanup_ok = matches!(child.try_wait(), Ok(Some(_)));
                    false
                }
            };
            let _ = t_out.await;
            let _ = t_err.await;
            if !cancelled && *cancel_rx.borrow() {
                cancelled = true;
            }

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
                    Some("Colab prepare command exited with non-zero status".to_string()),
                )
            };
            if let Err(commit_err) = ledger
                .record_job_commit(JobRecord {
                    id: job_id_bg.clone(),
                    modality: "sync".to_string(),
                    node: "colab".to_string(),
                    model: "colab/gdrive-cache".to_string(),
                    status: status.clone(),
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
                    error: error.clone(),
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await
            {
                warn!(job_id = %job_id_bg, %commit_err, "failed to commit Colab prepare job record");
            }
            jobs.finish_job_with_cleanup(&job_id_bg, &status, Vec::new(), error, cleanup_ok);
            guard.disarm();
        });

        Ok(job_id)
    }
}

pub(crate) fn select_primary_ref_image<'a>(
    single: Option<&'a str>,
    multi: &'a [String],
) -> Option<&'a str> {
    single
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| multi.iter().map(|s| s.trim()).find(|s| !s.is_empty()))
}

fn decode_optional_ref_image(raw: Option<&str>) -> Result<Option<Vec<u8>>> {
    let Some(b64) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if b64.len() > 16 * 1024 * 1024 {
        return Err(anyhow!("reference image exceeds 16 MB limit"));
    }
    Ok(Some(decode_base64_image(b64)?))
}

/// Async wrapper moving `discover_colab_prepare_command` onto a blocking pool thread.
#[allow(dead_code)]
pub async fn discover_colab_prepare_command_async() -> Option<(String, Vec<String>)> {
    tokio::task::spawn_blocking(discover_colab_prepare_command)
        .await
        .ok()
        .flatten()
}

/// Discover `(program, args)` to run a Colab cache prepare script without hardcoding
/// user-specific paths or legacy LaunchAgent plists.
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

pub(crate) async fn atomic_write_bytes_async(dest: PathBuf, bytes: Vec<u8>) -> Result<()> {
    tokio::task::spawn_blocking(move || atomic_write_bytes(&dest, &bytes))
        .await
        .context("atomic write task panicked")?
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::Arbiter;
    use crate::config::{MiraConfig, NodeConfig};
    use crate::jobs::JobRegistry;
    use crate::ledger::Ledger;
    use crate::telemetry::TelemetryHub;
    use std::sync::{Arc, RwLock};

    #[test]
    fn select_primary_ref_image_falls_back_to_multi_ref_array() {
        assert_eq!(
            select_primary_ref_image(None, &["img1".to_string(), "img2".to_string()]),
            Some("img1")
        );
        assert_eq!(
            select_primary_ref_image(Some("   "), &["".to_string(), "img2".to_string()]),
            Some("img2")
        );
        assert_eq!(
            select_primary_ref_image(Some("primary"), &["img1".to_string()]),
            Some("primary")
        );
        assert_eq!(select_primary_ref_image(None, &[]), None);
    }

    #[tokio::test]
    async fn execute_media_job_cancels_while_waiting_for_gpu_lease() {
        let dir = std::env::temp_dir().join(format!("mira-colab-cancel-{}", Uuid::new_v4()));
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
            Arc::clone(&jobs),
            ledger,
            dir.join("outputs"),
        );

        // Hold exclusive GPU lease so the queued media job blocks on write_owned().
        let gpu_lease = client.gpu_lease_for("colab");
        let _held = gpu_lease.write().await;
        let req = ImageGenRequest {
            prompt: "test cancel while queued".to_string(),
            node: Some("colab".to_string()),
            negative_prompt: None,
            model: None,
            width: Some(1024),
            height: Some(1024),
            explicit_size: None,
            steps: None,
            guidance: None,
            seed: None,
            lora: None,
            lora_scale: 1.0,
            loras: Vec::new(),
            compare_group: None,
            character: None,
            characters: Vec::new(),
            input_image_base64: None,
            input_images_base64: vec!["SGVsbG8=".to_string()],
            ref_artifacts: Vec::new(),
            strength: None,
            encoder: None,
            response_format: None,
            sync: None,
        };
        let job_id = client.spawn_image_job(req).unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(jobs.cancel_job(&job_id));

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut final_status = String::new();
        while Instant::now() < deadline {
            if let Some(snap) = jobs.get(&job_id) {
                final_status = snap.status;
                if final_status == "cancelled" {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            final_status, "cancelled",
            "queued Colab media job must cancel immediately even while GPU lease is held"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
