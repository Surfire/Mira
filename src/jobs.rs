use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, watch};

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
    pub logs: Vec<String>,
    pub error: Option<String>,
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
            logs: Vec::new(),
            error: None,
        };
        let mut map = self.jobs.write().unwrap();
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
        let mut map = self.jobs.write().unwrap();
        if let Some(entry) = map.get_mut(job_id) {
            if entry.info.logs.len() >= 400 {
                entry.info.logs.remove(0);
            }
            entry.info.logs.push(line.clone());
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "log".to_string(),
                message: line,
                data: None,
            });
        }
    }

    pub fn set_status(&self, job_id: &str, status: &str, step_info: String) {
        let mut map = self.jobs.write().unwrap();
        if let Some(entry) = map.get_mut(job_id) {
            entry.info.status = status.to_string();
            entry.info.step_info = Some(step_info.clone());
            let pct = entry.info.progress_pct.unwrap_or(0.0);
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "status".to_string(),
                message: step_info,
                data: Some(serde_json::json!({ "status": status, "progress_pct": pct })),
            });
        }
    }

    pub fn set_progress(&self, job_id: &str, pct: f64, step_info: String) {
        let mut map = self.jobs.write().unwrap();
        if let Some(entry) = map.get_mut(job_id) {
            entry.info.progress_pct = Some(pct.clamp(0.0, 100.0));
            entry.info.step_info = Some(step_info.clone());
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "status".to_string(),
                message: step_info,
                data: Some(serde_json::json!({ "progress_pct": pct })),
            });
        }
    }

    pub fn emit_telemetry(&self, job_id: &str, data: serde_json::Value) {
        let map = self.jobs.read().unwrap();
        if let Some(entry) = map.get(job_id) {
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
        let mut map = self.jobs.write().unwrap();
        if let Some(entry) = map.get_mut(job_id) {
            entry.info.status = status.to_string();
            entry.info.finished_at = Some(Utc::now().to_rfc3339());
            if status == "succeeded" {
                entry.info.progress_pct = Some(100.0);
            }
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
        }
    }

    pub fn cancel_job(&self, job_id: &str) -> bool {
        let mut map = self.jobs.write().unwrap();
        if let Some(entry) = map.get_mut(job_id) {
            let _ = entry.cancel_tx.send(true);
            entry.info.status = "cancelled".to_string();
            entry.info.finished_at = Some(Utc::now().to_rfc3339());
            let _ = entry.tx.send(JobEvent {
                job_id: job_id.to_string(),
                ts: Utc::now().to_rfc3339(),
                kind: "status".to_string(),
                message: "cancellation requested".to_string(),
                data: None,
            });
            true
        } else {
            false
        }
    }

    pub fn get(&self, job_id: &str) -> Option<ActiveJob> {
        self.jobs
            .read()
            .unwrap()
            .get(job_id)
            .map(|e| e.info.clone())
    }

    pub fn list(&self) -> Vec<ActiveJob> {
        let mut items: Vec<ActiveJob> = self
            .jobs
            .read()
            .unwrap()
            .values()
            .map(|e| e.info.clone())
            .collect();
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        items
    }

    pub fn remove(&self, job_id: &str) -> bool {
        self.jobs.write().unwrap().remove(job_id).is_some()
    }

    pub fn subscribe(&self, job_id: &str) -> Option<broadcast::Receiver<JobEvent>> {
        self.jobs
            .read()
            .unwrap()
            .get(job_id)
            .map(|e| e.tx.subscribe())
    }
}
