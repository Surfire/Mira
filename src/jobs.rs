use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use chrono::Utc;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, oneshot, watch};

const MAX_JOB_LOG_LINES: usize = 400;

pub fn is_terminal_status(status: &str) -> bool {
    matches!(status, "succeeded" | "failed" | "cancelled")
}

pub fn is_active_status(status: &str) -> bool {
    matches!(status, "queued" | "running" | "paused" | "cancelling")
}

pub fn is_cleanup_pending(job: &ActiveJob) -> bool {
    job.cleanup_state.as_deref() == Some("pending_confirm")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelOutcome {
    Requested,
    AlreadyCancelling,
    Finalizing,
    AlreadyTerminal(String),
    NotFound,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PauseOutcome {
    Updated,
    AlreadyInState,
    NotPausable,
    Busy,
    Failed(String),
    AlreadyTerminal(String),
    NotFound,
}

#[derive(Debug, Clone, Default)]
pub struct DownloadProgressUpdate {
    pub progress_pct: Option<f64>,
    pub bytes_done: Option<u64>,
    pub bytes_total: Option<u64>,
    pub speed_bps: Option<u64>,
    pub eta_secs: Option<u64>,
    pub phase: Option<String>,
    pub step_info: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEvent {
    pub job_id: String,
    pub ts: String,
    pub kind: String, // status | log | telemetry | artifact | done | error
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TransferProgress {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downloaded_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<f64>,
}

impl TransferProgress {
    pub fn is_empty(&self) -> bool {
        self.downloaded_bytes.is_none()
            && self.total_size_bytes.is_none()
            && self.bytes_per_second.is_none()
            && self.eta_seconds.is_none()
    }
}

/// Parse a `MIRA_PROGRESS {...}` stdout line emitted by Python workers or download runners.
/// Missing byte/rate/ETA fields degrade cleanly to `None` for backward compatibility.
pub fn parse_mira_progress_line(line: &str) -> Option<(f64, String, TransferProgress)> {
    let rest = line.strip_prefix("MIRA_PROGRESS ")?;
    let val = serde_json::from_str::<serde_json::Value>(rest).ok()?;
    let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let phase = val
        .get("phase")
        .and_then(|v| v.as_str())
        .unwrap_or("downloading")
        .to_string();
    let parse_u64 = |key: &str| -> Option<u64> {
        let v = val.get(key)?;
        v.as_u64().or_else(|| {
            v.as_f64()
                .filter(|f| f.is_finite() && *f >= 0.0)
                .map(|f| f as u64)
        })
    };
    let parse_f64 = |key: &str| -> Option<f64> {
        val.get(key)
            .and_then(|v| v.as_f64())
            .filter(|f| f.is_finite() && *f >= 0.0)
    };
    let transfer = TransferProgress {
        downloaded_bytes: parse_u64("downloaded_bytes"),
        total_size_bytes: parse_u64("total_size_bytes"),
        bytes_per_second: parse_f64("bytes_per_second"),
        eta_seconds: parse_f64("eta_seconds"),
    };
    Some((pct, phase, transfer))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveJob {
    pub id: String,
    pub modality: String,
    pub node: String,
    pub model: String,
    pub status: String,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub progress_pct: Option<f64>,
    pub step_info: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downloaded_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<f64>,
    pub artifacts: Vec<String>,
    pub logs: VecDeque<String>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetch_retryable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_done: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_bps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(default)]
    pub pausable: bool,
    #[serde(default)]
    pub paused: bool,
}

/// Lightweight view of an active job without the up-to-400-line log ring,
/// used by `/api/overview` and `/api/jobs` list endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveJobSummary {
    pub id: String,
    pub modality: String,
    pub node: String,
    pub model: String,
    pub status: String,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub progress_pct: Option<f64>,
    pub step_info: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downloaded_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<f64>,
    pub artifacts: Vec<String>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetch_retryable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_done: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_bps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(default)]
    pub pausable: bool,
    #[serde(default)]
    pub paused: bool,
}

impl From<&ActiveJob> for ActiveJobSummary {
    fn from(job: &ActiveJob) -> Self {
        Self {
            id: job.id.clone(),
            modality: job.modality.clone(),
            node: job.node.clone(),
            model: job.model.clone(),
            status: job.status.clone(),
            created_at: job.created_at.clone(),
            finished_at: job.finished_at.clone(),
            progress_pct: job.progress_pct,
            step_info: job.step_info.clone(),
            downloaded_bytes: job.downloaded_bytes,
            total_size_bytes: job.total_size_bytes,
            bytes_per_second: job.bytes_per_second,
            eta_seconds: job.eta_seconds,
            artifacts: job.artifacts.clone(),
            error: job.error.clone(),
            cleanup_state: job.cleanup_state.clone(),
            delivery_state: job.delivery_state.clone(),
            fetch_retryable: job.fetch_retryable,
            bytes_done: job.bytes_done,
            bytes_total: job.bytes_total,
            speed_bps: job.speed_bps,
            eta_secs: job.eta_secs,
            phase: job.phase.clone(),
            pausable: job.pausable,
            paused: job.paused,
        }
    }
}

struct JobEntry {
    info: ActiveJob,
    tx: broadcast::Sender<JobEvent>,
    cancel_tx: watch::Sender<bool>,
    pause_tx: watch::Sender<bool>,
    pause_ack: Option<oneshot::Sender<PauseOutcome>>,
    retry_spec: Option<serde_json::Value>,
}

pub struct JobRegistry {
    jobs: RwLock<HashMap<String, JobEntry>>,
}

impl JobRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            jobs: RwLock::new(HashMap::new()),
        })
    }

    pub fn create_job(
        &self,
        id: String,
        modality: String,
        node: String,
        model: String,
    ) -> watch::Receiver<bool> {
        let (tx, _) = broadcast::channel(256);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let (pause_tx, _) = watch::channel(false);
        let info = ActiveJob {
            id: id.clone(),
            modality,
            node,
            model,
            status: "running".to_string(),
            created_at: Utc::now().to_rfc3339(),
            finished_at: None,
            progress_pct: Some(0.0),
            step_info: Some("initializing".to_string()),
            downloaded_bytes: None,
            total_size_bytes: None,
            bytes_per_second: None,
            eta_seconds: None,
            artifacts: Vec::new(),
            logs: VecDeque::new(),
            error: None,
            cleanup_state: None,
            delivery_state: None,
            fetch_retryable: None,
            bytes_done: None,
            bytes_total: None,
            speed_bps: None,
            eta_secs: None,
            phase: None,
            pausable: false,
            paused: false,
        };
        let mut map = self.jobs.write();
        // Keep in-memory registry bounded to latest 100 jobs; never evict active or cleanup-pending jobs.
        if map.len() >= 100
            && let Some(oldest_done) = map
                .values()
                .filter(|e| !is_active_status(&e.info.status) && !is_cleanup_pending(&e.info))
                .min_by(|a, b| a.info.created_at.cmp(&b.info.created_at))
                .map(|e| e.info.id.clone())
        {
            map.remove(&oldest_done);
        }
        map.insert(
            id,
            JobEntry {
                info,
                tx,
                cancel_tx,
                pause_tx,
                pause_ack: None,
                retry_spec: None,
            },
        );
        cancel_rx
    }

    pub fn push_log(&self, job_id: &str, line: String) {
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            if entry.info.logs.len() >= MAX_JOB_LOG_LINES {
                entry.info.logs.pop_front();
            }
            if entry.tx.receiver_count() > 0 {
                entry.info.logs.push_back(line.clone());
                let _ = entry.tx.send(JobEvent {
                    job_id: job_id.to_string(),
                    ts: Utc::now().to_rfc3339(),
                    kind: "log".to_string(),
                    message: line,
                    data: None,
                });
            } else {
                entry.info.logs.push_back(line);
            }
        }
    }

    pub fn set_status(&self, job_id: &str, status: &str, step_info: String) {
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            if is_terminal_status(&entry.info.status) {
                return;
            }
            if (entry.info.status == "cancelling" || *entry.cancel_tx.borrow())
                && matches!(status, "queued" | "running" | "paused")
            {
                return;
            }
            entry.info.status = status.to_string();
            let pct = entry.info.progress_pct.unwrap_or(0.0);
            if entry.tx.receiver_count() > 0 {
                entry.info.step_info = Some(step_info.clone());
                let _ = entry.tx.send(JobEvent {
                    job_id: job_id.to_string(),
                    ts: Utc::now().to_rfc3339(),
                    kind: "status".to_string(),
                    message: step_info,
                    data: Some(serde_json::json!({ "status": status, "progress_pct": pct })),
                });
            } else {
                entry.info.step_info = Some(step_info);
            }
        }
    }

    pub fn set_progress(&self, job_id: &str, pct: f64, step_info: String) {
        self.set_progress_with_transfer(job_id, pct, step_info, TransferProgress::default());
    }

    pub fn set_progress_with_transfer(
        &self,
        job_id: &str,
        pct: f64,
        step_info: String,
        transfer: TransferProgress,
    ) {
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            if is_terminal_status(&entry.info.status) {
                return;
            }
            let clamped = pct.clamp(0.0, 100.0);
            entry.info.progress_pct = Some(clamped);
            if !transfer.is_empty() {
                if transfer.downloaded_bytes.is_some() {
                    entry.info.downloaded_bytes = transfer.downloaded_bytes;
                }
                if transfer.total_size_bytes.is_some() {
                    entry.info.total_size_bytes = transfer.total_size_bytes;
                }
                entry.info.bytes_per_second = transfer.bytes_per_second;
                entry.info.eta_seconds = transfer.eta_seconds;
            }
            if entry.tx.receiver_count() > 0 {
                entry.info.step_info = Some(step_info.clone());
                let mut data = serde_json::json!({
                    "status": entry.info.status,
                    "progress_pct": clamped,
                });
                if let Some(v) = entry.info.downloaded_bytes {
                    data["downloaded_bytes"] = serde_json::json!(v);
                }
                if let Some(v) = entry.info.total_size_bytes {
                    data["total_size_bytes"] = serde_json::json!(v);
                }
                if let Some(v) = entry.info.bytes_per_second {
                    data["bytes_per_second"] = serde_json::json!(v);
                }
                if let Some(v) = entry.info.eta_seconds {
                    data["eta_seconds"] = serde_json::json!(v);
                }
                let _ = entry.tx.send(JobEvent {
                    job_id: job_id.to_string(),
                    ts: Utc::now().to_rfc3339(),
                    kind: "status".to_string(),
                    message: step_info,
                    data: Some(data),
                });
            } else {
                entry.info.step_info = Some(step_info);
            }
        }
    }

    pub(crate) fn status_event_payload(info: &ActiveJob) -> serde_json::Value {
        let mut data = serde_json::json!({
            "status": info.status,
            "progress_pct": info.progress_pct.unwrap_or(0.0),
            "pausable": info.pausable,
            "paused": info.paused,
        });
        if let Some(v) = info.bytes_done {
            data["bytes_done"] = serde_json::json!(v);
        }
        if let Some(v) = info.bytes_total {
            data["bytes_total"] = serde_json::json!(v);
        }
        if let Some(v) = info.speed_bps {
            data["speed_bps"] = serde_json::json!(v);
        }
        if let Some(v) = info.eta_secs {
            data["eta_secs"] = serde_json::json!(v);
        }
        if let Some(ref p) = info.phase {
            data["phase"] = serde_json::json!(p);
        }
        if let Some(v) = info.downloaded_bytes {
            data["downloaded_bytes"] = serde_json::json!(v);
        }
        if let Some(v) = info.total_size_bytes {
            data["total_size_bytes"] = serde_json::json!(v);
        }
        if let Some(v) = info.bytes_per_second {
            data["bytes_per_second"] = serde_json::json!(v);
        }
        if let Some(v) = info.eta_seconds {
            data["eta_seconds"] = serde_json::json!(v);
        }
        data
    }

    pub(crate) fn enable_download_control(&self, job_id: &str) -> watch::Receiver<bool> {
        let mut map = self.jobs.write();
        let entry = map
            .get_mut(job_id)
            .expect("a running download is registered");
        entry.info.pausable =
            entry.info.status != "cancelling" && !is_terminal_status(&entry.info.status);
        entry.pause_tx.subscribe()
    }

    pub fn set_retry_spec(&self, job_id: &str, spec: serde_json::Value) {
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            entry.retry_spec = Some(spec);
        }
    }

    pub fn get_retry_spec(&self, job_id: &str) -> Option<serde_json::Value> {
        self.jobs
            .read()
            .get(job_id)
            .and_then(|e| e.retry_spec.clone())
    }

    pub fn set_download_progress(&self, job_id: &str, update: DownloadProgressUpdate) {
        let mut map = self.jobs.write();
        let Some(entry) = map.get_mut(job_id) else {
            return;
        };
        if is_terminal_status(&entry.info.status) || entry.info.status == "cancelling" {
            return;
        }
        // Only the transfer loop publishes observed states. A command by itself is not evidence.
        if let Some(phase @ ("paused" | "downloading" | "verifying")) = update.phase.as_deref() {
            let paused = phase == "paused";
            entry.info.paused = paused;
            entry.info.status = if paused { "paused" } else { "running" }.into();
            if phase == "verifying" {
                entry.info.pausable = false;
                entry.pause_ack.take();
            } else if *entry.pause_tx.borrow() == paused
                && let Some(ack) = entry.pause_ack.take()
            {
                let _ = ack.send(PauseOutcome::Updated);
            }
        }
        if let Some(done) = update.bytes_done {
            entry.info.bytes_done = Some(done);
        }
        if let Some(total) = update.bytes_total {
            entry.info.bytes_total = Some(total);
        }
        if update.speed_bps.is_some() {
            entry.info.speed_bps = update.speed_bps;
        }
        if update.eta_secs.is_some() || update.speed_bps == Some(0) {
            entry.info.eta_secs = update.eta_secs;
        }
        if let Some(phase) = update.phase {
            entry.info.phase = Some(phase);
        }
        let computed_pct =
            update
                .progress_pct
                .or_else(|| match (entry.info.bytes_done, entry.info.bytes_total) {
                    (Some(done), Some(total)) if total > 0 => {
                        Some((done as f64 / total as f64) * 100.0)
                    }
                    _ => None,
                });
        if let Some(pct) = computed_pct {
            entry.info.progress_pct = Some(pct.clamp(0.0, 100.0));
        }
        if let Some(step) = update.step_info {
            entry.info.step_info = Some(step);
        }
        if entry.tx.receiver_count() > 0 {
            let msg = entry
                .info
                .step_info
                .clone()
                .or_else(|| entry.info.phase.clone())
                .unwrap_or_else(|| entry.info.status.clone());
            let data = Self::status_event_payload(&entry.info);
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "status".to_string(),
                message: msg,
                data: Some(data),
            });
        }
    }

    pub async fn set_download_paused(&self, job_id: &str, paused: bool) -> PauseOutcome {
        let reply = {
            let mut map = self.jobs.write();
            let Some(entry) = map.get_mut(job_id) else {
                return PauseOutcome::NotFound;
            };
            if is_terminal_status(&entry.info.status) || entry.info.status == "cancelling" {
                return PauseOutcome::AlreadyTerminal(entry.info.status.clone());
            }
            if !entry.info.pausable {
                return PauseOutcome::NotPausable;
            }
            if entry.pause_ack.as_ref().is_some_and(|ack| !ack.is_closed()) {
                return PauseOutcome::Busy;
            }
            if entry.info.paused == paused {
                return PauseOutcome::AlreadyInState;
            }
            let (ack, reply) = oneshot::channel();
            if entry.pause_tx.send(paused).is_err() {
                return PauseOutcome::NotPausable;
            }
            entry.pause_ack = Some(ack);
            reply
        };
        // Bound the HTTP wait by the same budget as one Rayburst RPC. A late backend
        // observation still updates the single live job, even if the caller disconnected.
        match tokio::time::timeout(std::time::Duration::from_secs(10), reply).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(_)) => PauseOutcome::NotPausable,
            Err(_) => {
                PauseOutcome::Failed("Download state not confirmed. Refresh and retry.".into())
            }
        }
    }

    pub(crate) fn fail_download_control(&self, job_id: &str, error: String) {
        if let Some(entry) = self.jobs.write().get_mut(job_id)
            && let Some(ack) = entry.pause_ack.take()
        {
            let _ = ack.send(PauseOutcome::Failed(error));
        }
    }

    pub fn emit_telemetry(&self, job_id: &str, data: serde_json::Value) {
        let map = self.jobs.read();
        if let Some(entry) = map.get(job_id)
            && entry.tx.receiver_count() > 0
        {
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "telemetry".to_string(),
                message: "gpu".to_string(),
                data: Some(data),
            });
        }
    }

    pub fn finish_job(
        &self,
        job_id: &str,
        status: &str,
        artifacts: Vec<String>,
        error: Option<String>,
    ) {
        let _ = self.finish_job_with_cleanup(job_id, status, artifacts, error, true);
    }

    pub fn finish_job_checked(
        &self,
        job_id: &str,
        status: &str,
        artifacts: Vec<String>,
        error: Option<String>,
    ) -> bool {
        self.finish_job_with_cleanup(job_id, status, artifacts, error, true)
    }

    pub fn finish_job_with_cleanup(
        &self,
        job_id: &str,
        status: &str,
        artifacts: Vec<String>,
        error: Option<String>,
        cleanup_ok: bool,
    ) -> bool {
        self.finish_job_with_delivery(job_id, status, artifacts, error, cleanup_ok, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_job_with_delivery(
        &self,
        job_id: &str,
        status: &str,
        artifacts: Vec<String>,
        error: Option<String>,
        cleanup_ok: bool,
        delivery_state: Option<String>,
        fetch_retryable: Option<bool>,
    ) -> bool {
        let mut map = self.jobs.write();
        let Some(entry) = map.get_mut(job_id) else {
            return false;
        };
        if is_terminal_status(&entry.info.status) {
            return false;
        }

        let cancel_requested = entry.info.status == "cancelling" || *entry.cancel_tx.borrow();
        let (
            effective_status,
            effective_artifacts,
            effective_error,
            effective_delivery,
            effective_retryable,
        ) = if cancel_requested {
            let kept_artifacts = if status == "cancelled" {
                artifacts
            } else {
                Vec::new()
            };
            (
                "cancelled",
                kept_artifacts,
                error.or_else(|| Some("cancelled by user".to_string())),
                None,
                None,
            )
        } else {
            (status, artifacts, error, delivery_state, fetch_retryable)
        };

        entry.info.status = effective_status.to_string();
        entry.info.finished_at = Some(Utc::now().to_rfc3339());
        entry.info.paused = false;
        entry.info.pausable = false;
        entry.pause_ack.take();
        entry.info.speed_bps = None;
        entry.info.eta_secs = None;
        if entry.info.phase.is_some() {
            entry.info.phase = Some(
                match effective_status {
                    "succeeded" => "installed",
                    "cancelled" => "cancelled",
                    _ => "failed",
                }
                .to_string(),
            );
        }
        entry.info.cleanup_state = if cleanup_ok {
            None
        } else {
            Some("pending_confirm".to_string())
        };
        entry.info.delivery_state = effective_delivery;
        entry.info.fetch_retryable = effective_retryable;
        if effective_status == "succeeded" {
            entry.info.progress_pct = Some(100.0);
            if let Some(total) = entry.info.bytes_total {
                entry.info.bytes_done = Some(total);
            }
        }
        if entry.tx.receiver_count() > 0 {
            let mut data = serde_json::json!({
                "status": effective_status,
                "artifacts": effective_artifacts,
            });
            if let Some(ref p) = entry.info.phase {
                data["phase"] = serde_json::json!(p);
            }
            if let Some(v) = entry.info.bytes_done {
                data["bytes_done"] = serde_json::json!(v);
            }
            if let Some(v) = entry.info.bytes_total {
                data["bytes_total"] = serde_json::json!(v);
            }
            if let Some(ref cs) = entry.info.cleanup_state {
                data["cleanup_state"] = serde_json::json!(cs);
            }
            if let Some(ref ds) = entry.info.delivery_state {
                data["delivery_state"] = serde_json::json!(ds);
            }
            if let Some(fr) = entry.info.fetch_retryable {
                data["fetch_retryable"] = serde_json::json!(fr);
            }
            entry.info.artifacts = effective_artifacts;
            entry.info.error = effective_error.clone();
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: if effective_status == "succeeded" {
                    "done"
                } else {
                    "error"
                }
                .to_string(),
                message: effective_error.unwrap_or_else(|| effective_status.to_string()),
                data: Some(data),
            });
        } else {
            entry.info.artifacts = effective_artifacts;
            entry.info.error = effective_error;
        }
        true
    }

    /// Update an in-memory terminal job after a `POST /api/jobs/{id}/fetch` retry succeeds
    /// or marks the remote output expired. Returns `true` if the job was present in memory.
    pub fn update_after_fetch_retry(
        &self,
        job_id: &str,
        status: &str,
        artifacts: Vec<String>,
        error: Option<String>,
        delivery_state: Option<String>,
        fetch_retryable: Option<bool>,
    ) -> bool {
        let mut map = self.jobs.write();
        let Some(entry) = map.get_mut(job_id) else {
            return false;
        };
        entry.info.status = status.to_string();
        if entry.info.finished_at.is_none() {
            entry.info.finished_at = Some(Utc::now().to_rfc3339());
        }
        entry.info.delivery_state = delivery_state;
        entry.info.fetch_retryable = fetch_retryable;
        if status == "succeeded" {
            entry.info.progress_pct = Some(100.0);
            entry.info.step_info = Some("recovered via remote fetch".to_string());
        }
        if entry.tx.receiver_count() > 0 {
            let mut data = serde_json::json!({
                "status": status,
                "artifacts": artifacts,
            });
            if let Some(ref ds) = entry.info.delivery_state {
                data["delivery_state"] = serde_json::json!(ds);
            }
            if let Some(fr) = entry.info.fetch_retryable {
                data["fetch_retryable"] = serde_json::json!(fr);
            }
            entry.info.artifacts = artifacts;
            entry.info.error = error.clone();
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: if status == "succeeded" {
                    "done"
                } else {
                    "error"
                }
                .to_string(),
                message: error.unwrap_or_else(|| status.to_string()),
                data: Some(data),
            });
        } else {
            entry.info.artifacts = artifacts;
            entry.info.error = error;
        }
        true
    }

    /// Decide cancellation under the same lock as cancel_job_detailed, before
    /// catalog registration or ledger I/O. The job stays active until both finish.
    pub(crate) fn begin_download_commit(&self, job_id: &str) -> bool {
        let mut map = self.jobs.write();
        let entry = map.get_mut(job_id).expect("download is still registered");
        if entry.info.status == "cancelling" {
            return false;
        }
        entry.info.phase = Some("finalizing".into());
        entry.info.pausable = false;
        entry.pause_ack.take();
        true
    }

    pub fn cancel_job_detailed(&self, job_id: &str) -> CancelOutcome {
        let mut map = self.jobs.write();
        let Some(entry) = map.get_mut(job_id) else {
            return CancelOutcome::NotFound;
        };
        if is_terminal_status(&entry.info.status) {
            return CancelOutcome::AlreadyTerminal(entry.info.status.clone());
        }
        if entry.info.phase.as_deref() == Some("finalizing") {
            return CancelOutcome::Finalizing;
        }
        if entry.info.status == "cancelling" {
            let _ = entry.cancel_tx.send(true);
            return CancelOutcome::AlreadyCancelling;
        }

        entry.info.status = "cancelling".to_string();
        entry.info.paused = false;
        entry.info.pausable = false;
        entry.pause_ack.take();
        entry.info.speed_bps = None;
        entry.info.eta_secs = None;
        entry.info.finished_at = None;
        entry.info.step_info = Some("cancellation requested".to_string());
        if entry.info.phase.is_some() {
            entry.info.phase = Some("cancelling".into());
        }
        let _ = entry.cancel_tx.send(true);
        if entry.tx.receiver_count() > 0 {
            let pct = entry.info.progress_pct.unwrap_or(0.0);
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "status".to_string(),
                message: "cancellation requested".to_string(),
                data: Some(serde_json::json!({
                    "status": "cancelling",
                    "progress_pct": pct,
                })),
            });
        }
        CancelOutcome::Requested
    }

    pub fn cancel_job(&self, job_id: &str) -> bool {
        matches!(
            self.cancel_job_detailed(job_id),
            CancelOutcome::Requested | CancelOutcome::AlreadyCancelling
        )
    }

    pub fn is_cancel_requested(&self, job_id: &str) -> bool {
        self.jobs
            .read()
            .get(job_id)
            .is_some_and(|e| e.info.status == "cancelling" || *e.cancel_tx.borrow())
    }

    pub fn get(&self, job_id: &str) -> Option<ActiveJob> {
        self.jobs.read().get(job_id).map(|e| e.info.clone())
    }

    pub fn list(&self) -> Vec<ActiveJob> {
        let mut items: Vec<ActiveJob> = self.jobs.read().values().map(|e| e.info.clone()).collect();
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        items
    }

    pub fn list_summaries(&self) -> Vec<ActiveJobSummary> {
        let mut items: Vec<ActiveJobSummary> = self
            .jobs
            .read()
            .values()
            .map(|e| ActiveJobSummary::from(&e.info))
            .collect();
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        items
    }

    pub fn remove(&self, job_id: &str) -> bool {
        self.jobs.write().remove(job_id).is_some()
    }

    pub fn subscribe(&self, job_id: &str) -> Option<broadcast::Receiver<JobEvent>> {
        self.jobs.read().get(job_id).map(|e| e.tx.subscribe())
    }
}

/// Drop guard attached to every spawned async runner task so a panic or
/// unexpected early return never strands a job in `"running"` or `"cancelling"`.
pub struct JobTaskGuard {
    jobs: Arc<JobRegistry>,
    ledger: Arc<crate::ledger::Ledger>,
    job_id: String,
    modality: String,
    node: String,
    model: String,
    created_at: String,
    started: std::time::Instant,
    disarmed: bool,
}

impl JobTaskGuard {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        jobs: Arc<JobRegistry>,
        ledger: Arc<crate::ledger::Ledger>,
        job_id: String,
        modality: String,
        node: String,
        model: String,
        created_at: String,
        started: std::time::Instant,
    ) -> Self {
        Self {
            jobs,
            ledger,
            job_id,
            modality,
            node,
            model,
            created_at,
            started,
            disarmed: false,
        }
    }

    pub fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for JobTaskGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let err_msg = "job task terminated unexpectedly (panic or abort)".to_string();
        if self.jobs.finish_job_with_cleanup(
            &self.job_id,
            "failed",
            Vec::new(),
            Some(err_msg.clone()),
            false,
        ) {
            let final_status = self
                .jobs
                .get(&self.job_id)
                .map(|j| j.status)
                .unwrap_or_else(|| "failed".to_string());
            self.ledger.record_job_async(crate::ledger::JobRecord {
                id: self.job_id.clone(),
                modality: self.modality.clone(),
                node: self.node.clone(),
                model: self.model.clone(),
                status: final_status,
                created_at: self.created_at.clone(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(self.started.elapsed().as_millis() as i64),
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
                summary: Some("unexpected-exit".to_string()),
                error: Some(err_msg),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logs_ring_buffer_caps_at_400_in_fifo_order() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-ring".into(),
            "image".into(),
            "wsl_cuda".into(),
            "flux".into(),
        );
        for i in 0..450 {
            reg.push_log("job-ring", format!("line-{i}"));
        }
        let job = reg.get("job-ring").expect("job must exist");
        assert_eq!(job.logs.len(), MAX_JOB_LOG_LINES);
        assert_eq!(job.logs.front().map(String::as_str), Some("line-50"));
        assert_eq!(job.logs.back().map(String::as_str), Some("line-449"));
    }

    #[test]
    fn list_summaries_omits_logs_while_get_preserves_full_logs() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-sum".into(),
            "video".into(),
            "colab".into(),
            "wan".into(),
        );
        reg.push_log("job-sum", "step 1/20".into());
        reg.push_log("job-sum", "step 2/20".into());

        let summaries = reg.list_summaries();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].id, "job-sum");
        let summary_json = serde_json::to_value(&summaries[0]).unwrap();
        assert!(
            summary_json.get("logs").is_none(),
            "ActiveJobSummary JSON must omit bulky logs"
        );

        let full = reg.get("job-sum").unwrap();
        let full_json = serde_json::to_value(&full).unwrap();
        assert_eq!(
            full_json
                .get("logs")
                .and_then(|v| v.as_array())
                .map(Vec::len),
            Some(2),
            "ActiveJob JSON must preserve logs array"
        );
    }

    #[test]
    fn evicts_oldest_finished_job_at_100_cap_while_preserving_running_jobs() {
        let reg = JobRegistry::new();
        // Create 1 running job that must NEVER be evicted
        let _active_rx = reg.create_job(
            "job-still-running".into(),
            "video".into(),
            "wsl_cuda".into(),
            "h3".into(),
        );
        // Create 105 finished jobs with deterministic monotonic timestamps
        for i in 0..105 {
            let id = format!("job-done-{i:03}");
            let _rx = reg.create_job(id.clone(), "image".into(), "wsl_cuda".into(), "z".into());
            {
                let mut map = reg.jobs.write();
                if let Some(entry) = map.get_mut(&id) {
                    entry.info.created_at = format!("2026-01-01T00:{:02}:{:02}Z", i / 60, i % 60);
                }
            }
            reg.finish_job(&id, "succeeded", vec![], None);
        }

        assert_eq!(
            reg.list().len(),
            100,
            "registry must stay capped at 100 jobs"
        );
        assert!(
            reg.get("job-still-running").is_some(),
            "running job must never be evicted"
        );
        // Oldest 6 finished jobs (000..=005) evicted to keep 1 running + 99 newest finished
        for i in 0..6 {
            assert!(
                reg.get(&format!("job-done-{i:03}")).is_none(),
                "expected old finished job-{i:03} to be evicted"
            );
        }
        assert!(reg.get("job-done-104").is_some());
    }

    #[tokio::test]
    async fn cancel_propagates_watch_signal_and_broadcasts_status_event() {
        let reg = JobRegistry::new();
        let mut cancel_rx = reg.create_job(
            "job-cancel".into(),
            "image".into(),
            "colab".into(),
            "h3".into(),
        );
        let mut ev_rx = reg.subscribe("job-cancel").expect("must subscribe");
        assert!(!*cancel_rx.borrow());

        assert!(reg.cancel_job("job-cancel"));
        assert!(!reg.cancel_job("does-not-exist"));

        cancel_rx.changed().await.unwrap();
        assert!(*cancel_rx.borrow());

        let ev = ev_rx.recv().await.unwrap();
        assert_eq!(ev.kind, "status");
        assert_eq!(ev.message, "cancellation requested");
        assert_eq!(
            ev.data.as_ref().and_then(|d| d["status"].as_str()),
            Some("cancelling")
        );

        let job = reg.get("job-cancel").unwrap();
        assert_eq!(job.status, "cancelling");
        assert!(job.finished_at.is_none());

        assert!(reg.finish_job_checked("job-cancel", "cancelled", vec![], None));
        let done = reg.get("job-cancel").unwrap();
        assert_eq!(done.status, "cancelled");
        assert!(done.finished_at.is_some());
    }

    #[test]
    fn queued_running_repeat_cancel_and_no_status_downgrade() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-q".into(),
            "video".into(),
            "wsl_cuda".into(),
            "h3".into(),
        );
        reg.set_status("job-q", "queued", "waiting for GPU".into());
        assert_eq!(reg.get("job-q").unwrap().status, "queued");

        assert_eq!(reg.cancel_job_detailed("job-q"), CancelOutcome::Requested);
        assert_eq!(reg.get("job-q").unwrap().status, "cancelling");
        assert!(reg.get("job-q").unwrap().finished_at.is_none());

        // Repeat cancel while cancelling stays idempotent
        assert_eq!(
            reg.cancel_job_detailed("job-q"),
            CancelOutcome::AlreadyCancelling
        );
        assert!(reg.cancel_job("job-q"));

        // Must never downgrade back to running or queued
        reg.set_status("job-q", "running", "stale running".into());
        reg.set_status("job-q", "queued", "stale queued".into());
        assert_eq!(reg.get("job-q").unwrap().status, "cancelling");
    }

    #[test]
    fn late_cancel_and_double_finish_after_terminal_are_noops() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-ok".into(),
            "image".into(),
            "mac_local".into(),
            "m".into(),
        );
        assert!(reg.finish_job_checked(
            "job-ok",
            "succeeded",
            vec!["/api/artifacts/job-ok/output.png".into()],
            None,
        ));
        let snap = reg.get("job-ok").unwrap();
        assert_eq!(snap.status, "succeeded");
        assert!(snap.finished_at.is_some());
        assert_eq!(snap.artifacts.len(), 1);

        // Late cancel is an idempotent no-op preserving terminal fields
        assert_eq!(
            reg.cancel_job_detailed("job-ok"),
            CancelOutcome::AlreadyTerminal("succeeded".into())
        );
        assert!(!reg.cancel_job("job-ok"));
        // Further updates/finishes are ignored
        reg.set_status("job-ok", "running", "late".into());
        reg.set_progress("job-ok", 10.0, "late".into());
        assert!(!reg.finish_job_checked("job-ok", "failed", vec![], Some("boom".into())));

        let after = reg.get("job-ok").unwrap();
        assert_eq!(after.status, "succeeded");
        assert_eq!(after.finished_at, snap.finished_at);
        assert_eq!(after.artifacts, snap.artifacts);
        assert_eq!(after.error, None);
    }

    #[test]
    fn cancel_vs_finish_race_single_winner_and_never_overwrites_cancelling_with_succeeded() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-race".into(),
            "image".into(),
            "wsl_cuda".into(),
            "m".into(),
        );
        assert!(reg.cancel_job("job-race"));
        assert_eq!(reg.get("job-race").unwrap().status, "cancelling");

        // Runner attempts to finish with succeeded after cancel was requested -> forced cancelled
        assert!(reg.finish_job_checked(
            "job-race",
            "succeeded",
            vec!["/api/artifacts/job-race/output.png".into()],
            None,
        ));
        let done = reg.get("job-race").unwrap();
        assert_eq!(done.status, "cancelled");
        assert!(done.artifacts.is_empty());
        assert_eq!(done.error.as_deref(), Some("cancelled by user"));

        // Stress-test concurrent cancel_job vs finish_job_checked across threads
        for i in 0..100 {
            let id = format!("race-{i}");
            let _rx = reg.create_job(id.clone(), "image".into(), "local".into(), "m".into());
            let r1 = Arc::clone(&reg);
            let r2 = Arc::clone(&reg);
            let id1 = id.clone();
            let id2 = id.clone();
            let t1 = std::thread::spawn(move || r1.cancel_job(&id1));
            let t2 = std::thread::spawn(move || {
                r2.finish_job_checked(&id2, "succeeded", vec!["out.png".into()], None)
            });
            let cancelled = t1.join().unwrap();
            let finished = t2.join().unwrap();
            assert!(finished, "finish must execute exactly once");
            let final_job = reg.get(&id).unwrap();
            if cancelled {
                assert_eq!(final_job.status, "cancelled");
                assert!(final_job.artifacts.is_empty());
            } else {
                assert_eq!(final_job.status, "succeeded");
                assert_eq!(final_job.artifacts, vec!["out.png".to_string()]);
            }
        }
    }

    #[test]
    fn eviction_preserves_cancelling_and_cleanup_pending_jobs_at_100_cap() {
        let reg = JobRegistry::new();
        let _r1 = reg.create_job(
            "job-cancelling".into(),
            "video".into(),
            "wsl_cuda".into(),
            "h3".into(),
        );
        assert!(reg.cancel_job("job-cancelling"));

        let _r2 = reg.create_job(
            "job-pending-cleanup".into(),
            "video".into(),
            "wsl_cuda".into(),
            "h3".into(),
        );
        assert!(reg.finish_job_with_cleanup(
            "job-pending-cleanup",
            "cancelled",
            vec![],
            Some("ssh unreachable".into()),
            false,
        ));
        assert!(is_cleanup_pending(&reg.get("job-pending-cleanup").unwrap()));

        for i in 0..105 {
            let id = format!("job-clean-{i:03}");
            let _rx = reg.create_job(id.clone(), "image".into(), "wsl_cuda".into(), "z".into());
            {
                let mut map = reg.jobs.write();
                if let Some(entry) = map.get_mut(&id) {
                    entry.info.created_at = format!("2026-01-01T00:{:02}:{:02}Z", i / 60, i % 60);
                }
            }
            reg.finish_job(&id, "succeeded", vec![], None);
        }

        assert!(
            reg.get("job-cancelling").is_some(),
            "cancelling job must never be evicted"
        );
        assert!(
            reg.get("job-pending-cleanup").is_some(),
            "cleanup-pending job must never be evicted"
        );
        assert_eq!(reg.list().len(), 100);
    }

    #[tokio::test]
    async fn job_task_guard_finalizes_and_records_on_panic() {
        let tmp =
            std::env::temp_dir().join(format!("mira-guard-panic-{}.db", uuid::Uuid::new_v4()));
        let ledger = crate::ledger::Ledger::open(&tmp).unwrap();
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-panic".into(),
            "image".into(),
            "mac_local".into(),
            "m".into(),
        );
        let j = Arc::clone(&reg);
        let l = Arc::clone(&ledger);
        let handle = tokio::spawn(async move {
            let _guard = JobTaskGuard::new(
                j,
                l,
                "job-panic".into(),
                "image".into(),
                "mac_local".into(),
                "m".into(),
                Utc::now().to_rfc3339(),
                std::time::Instant::now(),
            );
            panic!("simulated runner panic");
        });
        assert!(handle.await.is_err());

        let snap = reg.get("job-panic").unwrap();
        assert_eq!(snap.status, "failed");
        assert!(is_cleanup_pending(&snap));
        assert!(snap.finished_at.is_some());

        ledger.shutdown().await;
        let db_row = ledger
            .get_job("job-panic")
            .unwrap()
            .expect("panic must write ledger row");
        assert_eq!(db_row.status, "failed");

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn progress_clamping_finish_broadcast_and_remove_work_cleanly() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-life".into(),
            "music".into(),
            "mac_local".into(),
            "ace-step".into(),
        );
        let mut ev_rx = reg.subscribe("job-life").unwrap();

        reg.set_progress("job-life", 150.0, "clamped high".into());
        assert_eq!(reg.get("job-life").unwrap().progress_pct, Some(100.0));
        reg.set_progress("job-life", -12.0, "clamped low".into());
        assert_eq!(reg.get("job-life").unwrap().progress_pct, Some(0.0));

        reg.finish_job(
            "job-life",
            "succeeded",
            vec!["/api/artifacts/job-life/out.wav".into()],
            None,
        );
        let done_job = reg.get("job-life").unwrap();
        assert_eq!(done_job.status, "succeeded");
        assert_eq!(done_job.progress_pct, Some(100.0));
        assert_eq!(done_job.artifacts.len(), 1);

        // Drain the two progress events and verify final "done" event
        let _ = ev_rx.recv().await.unwrap();
        let _ = ev_rx.recv().await.unwrap();
        let done_ev = ev_rx.recv().await.unwrap();
        assert_eq!(done_ev.kind, "done");

        assert!(reg.remove("job-life"));
        assert!(!reg.remove("job-life"));
        assert!(reg.get("job-life").is_none());
    }

    #[tokio::test]
    async fn set_progress_with_transfer_broadcasts_and_persists_fields() {
        let reg = JobRegistry::new();
        let _rx = reg.create_job(
            "job-dl-1".into(),
            "download".into(),
            "mac_local".into(),
            "Qwen/Qwen3-8B-MLX-4bit".into(),
        );
        let mut ev_rx = reg.subscribe("job-dl-1").unwrap();

        reg.set_progress_with_transfer(
            "job-dl-1",
            45.5,
            "downloading Qwen/Qwen3-8B-MLX-4bit".into(),
            TransferProgress {
                downloaded_bytes: Some(2_275_000_000),
                total_size_bytes: Some(5_000_000_000),
                bytes_per_second: Some(52_428_800.0),
                eta_seconds: Some(52.0),
            },
        );

        let ev = ev_rx.recv().await.unwrap();
        assert_eq!(ev.kind, "status");
        let data = ev.data.unwrap();
        assert_eq!(data["progress_pct"].as_f64(), Some(45.5));
        assert_eq!(data["downloaded_bytes"].as_u64(), Some(2_275_000_000));
        assert_eq!(data["total_size_bytes"].as_u64(), Some(5_000_000_000));
        assert_eq!(data["bytes_per_second"].as_f64(), Some(52_428_800.0));
        assert_eq!(data["eta_seconds"].as_f64(), Some(52.0));

        let job = reg.get("job-dl-1").unwrap();
        assert_eq!(job.downloaded_bytes, Some(2_275_000_000));
        assert_eq!(job.total_size_bytes, Some(5_000_000_000));
        assert_eq!(job.bytes_per_second, Some(52_428_800.0));
        assert_eq!(job.eta_seconds, Some(52.0));

        let summary = ActiveJobSummary::from(&job);
        assert_eq!(summary.downloaded_bytes, Some(2_275_000_000));
        assert_eq!(summary.total_size_bytes, Some(5_000_000_000));
    }

    #[test]
    fn parse_mira_progress_line_handles_full_and_percentage_only_payloads() {
        let full = r#"MIRA_PROGRESS {"step":50,"total":100,"pct":50.0,"phase":"downloading","downloaded_bytes":1000,"total_size_bytes":2000,"bytes_per_second":250.5,"eta_seconds":4.0}"#;
        let (pct, phase, tp) = parse_mira_progress_line(full).expect("must parse full payload");
        assert_eq!(pct, 50.0);
        assert_eq!(phase, "downloading");
        assert_eq!(tp.downloaded_bytes, Some(1000));
        assert_eq!(tp.total_size_bytes, Some(2000));
        assert_eq!(tp.bytes_per_second, Some(250.5));
        assert_eq!(tp.eta_seconds, Some(4.0));

        let legacy = r#"MIRA_PROGRESS {"step":25,"total":100,"pct":25,"phase":"sampling"}"#;
        let (pct2, phase2, tp2) =
            parse_mira_progress_line(legacy).expect("must parse legacy percentage-only payload");
        assert_eq!(pct2, 25.0);
        assert_eq!(phase2, "sampling");
        assert!(tp2.is_empty());

        assert!(parse_mira_progress_line("regular log line").is_none());
    }

    #[tokio::test]
    async fn download_progress_pause_resume_cancel_and_retry_spec_work() {
        let reg = JobRegistry::new();
        let mut cancel_rx = reg.create_job(
            "dl-001".into(),
            "download".into(),
            "mac_local".into(),
            "acme/model".into(),
        );
        // Non-pausable by default
        assert_eq!(
            reg.set_download_paused("dl-001", true).await,
            PauseOutcome::NotPausable
        );

        let mut pause_rx = reg.enable_download_control("dl-001");
        let mut ev_rx = reg.subscribe("dl-001").unwrap();
        reg.set_retry_spec(
            "dl-001",
            serde_json::json!({ "node": "mac_local", "repo_or_url": "acme/model", "confirm": true }),
        );
        assert!(reg.get_retry_spec("dl-001").is_some());

        reg.set_download_progress(
            "dl-001",
            DownloadProgressUpdate {
                bytes_done: Some(500),
                bytes_total: Some(1000),
                speed_bps: Some(250),
                eta_secs: Some(2),
                phase: Some("downloading".into()),
                step_info: Some("model.gguf".into()),
                progress_pct: None,
            },
        );
        let j = reg.get("dl-001").unwrap();
        assert_eq!(j.bytes_done, Some(500));
        assert_eq!(j.bytes_total, Some(1000));
        assert_eq!(j.speed_bps, Some(250));
        assert_eq!(j.eta_secs, Some(2));
        assert_eq!(j.phase.as_deref(), Some("downloading"));
        assert_eq!(j.progress_pct, Some(50.0));
        assert!(j.pausable);
        assert!(!j.paused);

        let ev = ev_rx.recv().await.unwrap();
        let data = ev.data.unwrap();
        assert_eq!(data["bytes_done"], 500);
        assert_eq!(data["bytes_total"], 1000);
        assert_eq!(data["speed_bps"], 250);
        assert_eq!(data["eta_secs"], 2);
        assert_eq!(data["phase"], "downloading");

        for paused in [true, false, true] {
            let control = reg.set_download_paused("dl-001", paused);
            let observe = async {
                pause_rx.changed().await.unwrap();
                assert_eq!(*pause_rx.borrow(), paused);
                assert_ne!(reg.get("dl-001").unwrap().paused, paused);
                assert_eq!(
                    reg.set_download_paused("dl-001", !paused).await,
                    PauseOutcome::Busy
                );
                reg.set_download_progress(
                    "dl-001",
                    DownloadProgressUpdate {
                        phase: Some(if paused { "paused" } else { "downloading" }.into()),
                        ..Default::default()
                    },
                );
            };
            let (result, _) = tokio::join!(control, observe);
            assert_eq!(result, PauseOutcome::Updated);
            assert_eq!(
                reg.set_download_paused("dl-001", paused).await,
                PauseOutcome::AlreadyInState
            );
            let job = reg.get("dl-001").unwrap();
            assert_eq!(job.paused, paused);
            assert_eq!(job.status, if paused { "paused" } else { "running" });
            assert!(is_active_status(&job.status));
        }
        assert!(reg.cancel_job("dl-001"));
        cancel_rx.changed().await.unwrap();
        assert!(*cancel_rx.borrow());
        assert!(!reg.get("dl-001").unwrap().paused);
        assert_eq!(reg.get("dl-001").unwrap().status, "cancelling");
    }
}
