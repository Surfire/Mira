use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use chrono::Utc;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, watch};

const MAX_JOB_LOG_LINES: usize = 400;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEvent {
    pub job_id: String,
    pub ts: String,
    pub kind: String, // status | log | telemetry | artifact | done | error
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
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
    pub artifacts: Vec<String>,
    pub logs: VecDeque<String>,
    pub error: Option<String>,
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
    pub artifacts: Vec<String>,
    pub error: Option<String>,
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
            artifacts: job.artifacts.clone(),
            error: job.error.clone(),
        }
    }
}

struct JobEntry {
    info: ActiveJob,
    tx: broadcast::Sender<JobEvent>,
    cancel_tx: watch::Sender<bool>,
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
            artifacts: Vec::new(),
            logs: VecDeque::new(),
            error: None,
        };
        let mut map = self.jobs.write();
        // Keep in-memory registry bounded to latest 100 jobs
        if map.len() >= 100
            && let Some(oldest_done) = map
                .values()
                .filter(|e| e.info.status != "running" && e.info.status != "queued")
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
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            entry.info.progress_pct = Some(pct.clamp(0.0, 100.0));
            if entry.tx.receiver_count() > 0 {
                entry.info.step_info = Some(step_info.clone());
                let _ = entry.tx.send(JobEvent {
                    job_id: job_id.to_string(),
                    ts: Utc::now().to_rfc3339(),
                    kind: "status".to_string(),
                    message: step_info,
                    data: Some(serde_json::json!({ "progress_pct": pct })),
                });
            } else {
                entry.info.step_info = Some(step_info);
            }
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
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            entry.info.status = status.to_string();
            entry.info.finished_at = Some(Utc::now().to_rfc3339());
            if status == "succeeded" {
                entry.info.progress_pct = Some(100.0);
            }
            if entry.tx.receiver_count() > 0 {
                entry.info.artifacts = artifacts.clone();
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
                    data: Some(serde_json::json!({
                        "status": status,
                        "artifacts": artifacts,
                    })),
                });
            } else {
                entry.info.artifacts = artifacts;
                entry.info.error = error;
            }
        }
    }

    pub fn cancel_job(&self, job_id: &str) -> bool {
        let mut map = self.jobs.write();
        if let Some(entry) = map.get_mut(job_id) {
            let _ = entry.cancel_tx.send(true);
            entry.info.status = "cancelled".to_string();
            entry.info.finished_at = Some(Utc::now().to_rfc3339());
            if entry.tx.receiver_count() > 0 {
                let _ = entry.tx.send(JobEvent {
                    job_id: job_id.to_string(),
                    ts: Utc::now().to_rfc3339(),
                    kind: "status".to_string(),
                    message: "cancellation requested".to_string(),
                    data: None,
                });
            }
            true
        } else {
            false
        }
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

        let job = reg.get("job-cancel").unwrap();
        assert_eq!(job.status, "cancelled");
        assert!(job.finished_at.is_some());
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
}
