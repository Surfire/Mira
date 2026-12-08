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
        if map.len() > 100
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
}
