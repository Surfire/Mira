use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use parking_lot::Mutex;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::warn;

pub fn validate_safe_job_id(job_id: &str) -> bool {
    !job_id.is_empty()
        && job_id.len() <= 128
        && !job_id.contains("..")
        && job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemoteFetchHandle {
    WslTmp {
        node_id: String,
        job_id: String,
    },
    ColabComfy {
        node_id: String,
        prompt_id: String,
        filename: String,
        subfolder: String,
        file_type: String,
    },
}

impl RemoteFetchHandle {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::WslTmp { node_id, job_id } => {
                if node_id.trim().is_empty() || node_id.len() > 64 {
                    anyhow::bail!("invalid node_id in WslTmp remote handle");
                }
                if !validate_safe_job_id(job_id) {
                    anyhow::bail!("unsafe job_id '{job_id}' in WslTmp remote handle");
                }
                Ok(())
            }
            Self::ColabComfy {
                node_id,
                prompt_id,
                filename,
                subfolder,
                file_type,
            } => {
                if node_id.trim().is_empty() || node_id.len() > 64 {
                    anyhow::bail!("invalid node_id in ColabComfy remote handle");
                }
                if prompt_id.trim().is_empty()
                    || prompt_id.len() > 128
                    || prompt_id.chars().any(|c| c.is_control())
                {
                    anyhow::bail!("invalid prompt_id in ColabComfy remote handle");
                }
                if filename.trim().is_empty()
                    || filename.len() > 256
                    || filename.contains("..")
                    || filename.contains('/')
                    || filename.contains('\\')
                    || filename.chars().any(|c| c.is_control())
                {
                    anyhow::bail!("unsafe filename '{filename}' in ColabComfy remote handle");
                }
                if subfolder.len() > 256
                    || subfolder.contains("..")
                    || subfolder.starts_with('/')
                    || subfolder.contains('\\')
                    || subfolder.chars().any(|c| c.is_control())
                {
                    anyhow::bail!("unsafe subfolder '{subfolder}' in ColabComfy remote handle");
                }
                if file_type.trim().is_empty()
                    || file_type.len() > 32
                    || !file_type
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    anyhow::bail!("unsafe file_type '{file_type}' in ColabComfy remote handle");
                }
                Ok(())
            }
        }
    }

    pub fn parse_validated(raw: &str) -> Result<Self> {
        let parsed: Self =
            serde_json::from_str(raw).context("invalid remote_handle JSON payload")?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn to_json_string(&self) -> Option<String> {
        self.validate().ok()?;
        serde_json::to_string(self).ok()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub modality: String, // chat | vision | tts | asr | image | video | workflow
    pub node: String,     // mac_local | wsl_cuda | colab
    pub model: String,
    pub status: String, // queued | running | succeeded | failed | cancelled
    pub created_at: String,
    pub finished_at: Option<String>,
    pub duration_ms: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub tok_per_sec: Option<f64>,
    pub rtf: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub avg_power_w: Option<f64>,
    pub gpu_seconds: Option<f64>,
    pub estimated_cu: Option<f64>,
    pub artifact_path: Option<String>,
    pub summary: Option<String>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_handle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_load_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_visible_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_chars: Option<i64>,
}

impl JobRecord {
    pub fn is_fetch_retryable(&self) -> bool {
        self.delivery_state.as_deref() == Some("fetch_failed")
            && self
                .remote_handle
                .as_deref()
                .is_some_and(|raw| RemoteFetchHandle::parse_validated(raw).is_ok())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowRecord {
    pub id: String,
    pub job_id: String,
    pub name: String,
    pub node: String,
    pub script_source: String,
    pub args_json: String,
    pub status: String,
    pub created_at: String,
    pub duration_ms: Option<i64>,
    pub artifact_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub ts: String,
    pub node: String,
    pub mem_used_mb: f64,
    pub mem_total_mb: f64,
    pub gpu_util_pct: Option<f64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModalitySummary {
    pub modality: String,
    pub total_jobs: i64,
    pub succeeded_jobs: i64,
    pub total_duration_ms: i64,
    pub total_completion_tokens: i64,
    pub avg_tok_per_sec: Option<f64>,
    pub total_gpu_seconds: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LedgerSummary {
    pub total_jobs: i64,
    pub last_24h_jobs: i64,
    pub total_gpu_seconds: f64,
    pub total_completion_tokens: i64,
    pub avg_tok_per_sec: Option<f64>,
    pub avg_ttft_ms: Option<f64>,
    pub by_modality: Vec<ModalitySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_24h_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_24h_media_counts: Option<WidgetMediaCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_time_media_counts: Option<WidgetMediaCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_voice_chars: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub today_voice_chars: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemorySeriesPoint {
    pub ts: String,
    pub node: String,
    pub used_gb: f64,
    pub total_gb: f64,
    pub gpu_util_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LlmSeriesPoint {
    pub id: String,
    pub ts: String,
    pub tok_per_sec: f64,
    pub ttft_ms: Option<i64>,
    pub tokens: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModalityCount {
    pub modality: String,
    pub total: i64,
    pub succeeded: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct OverviewCharts {
    pub memory_series: Vec<MemorySeriesPoint>,
    pub llm_series: Vec<LlmSeriesPoint>,
    pub modality_counts: Vec<ModalityCount>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct WidgetMediaCounts {
    pub image: i64,
    pub video: i64,
    pub music: i64,
    pub voice: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WidgetRecentJob {
    pub id: String,
    pub modality: String,
    pub node: String,
    pub model: String,
    pub status: String,
    pub created_at: String,
    pub duration_ms: Option<i64>,
}

#[derive(Debug, Clone, Default)]
pub struct WidgetLedgerStats {
    pub today_jobs: i64,
    pub today_tokens: i64,
    pub media_counts: WidgetMediaCounts,
    pub all_time_media_counts: Option<WidgetMediaCounts>,
    pub recent_jobs: Vec<WidgetRecentJob>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct OverviewTodayStats {
    pub jobs: i64,
    pub tokens: i64,
    pub media_counts: WidgetMediaCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_time_media_counts: Option<WidgetMediaCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OverviewLedgerBundle {
    pub summary: LedgerSummary,
    pub recent_jobs: Vec<JobRecord>,
    pub today: OverviewTodayStats,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatSessionSummary {
    pub id: String,
    pub title: String,
    pub model_id: String,
    pub compare_model_id: String,
    pub pinned: bool,
    pub turn_count: i64,
    pub preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_snippet: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatSessionRecord {
    pub id: String,
    pub title: String,
    pub model_id: String,
    pub compare_model_id: String,
    pub pinned: bool,
    #[serde(skip_serializing)]
    pub turns_json: String,
    pub turn_count: i64,
    pub preview: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Default)]
pub struct ChatSessionMetaPatch {
    pub title: Option<String>,
    pub pinned: Option<bool>,
    pub model_id: Option<String>,
    pub compare_model_id: Option<String>,
    pub expected_updated_at_ms: Option<i64>,
    pub updated_at_ms: i64,
}

type ChatAck<T> = tokio::sync::oneshot::Sender<Result<T>>;

enum LedgerCmd {
    UpsertJob(Box<JobRecord>),
    UpsertJobCommit(
        Box<JobRecord>,
        tokio::sync::oneshot::Sender<Result<(), String>>,
    ),
    UpsertWorkflow(Box<WorkflowRecord>),
    RecordTelemetry(TelemetrySample),
    DeleteJob(String, Option<tokio::sync::oneshot::Sender<()>>),
    SaveChatSession(Box<ChatSessionRecord>, Option<i64>, ChatAck<bool>),
    ImportChatSessionsIfMissing(Vec<ChatSessionRecord>, ChatAck<usize>),
    PatchChatSessionMeta(String, ChatSessionMetaPatch, ChatAck<bool>),
    DeleteChatSession(String, Option<i64>, ChatAck<bool>),
    Flush(tokio::sync::oneshot::Sender<()>),
}

pub struct Ledger {
    db_path: PathBuf,
    read_conn: Mutex<Connection>,
    tx: mpsc::Sender<LedgerCmd>,
    _gateway_lock: std::fs::File,
    shutting_down: AtomicBool,
}

impl Ledger {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Arc<Self>> {
        Self::open_with_recovery(db_path).map(|(ledger, _)| ledger)
    }

    pub(crate) fn open_with_recovery(
        db_path: impl AsRef<Path>,
    ) -> Result<(Arc<Self>, Vec<JobRecord>)> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let write_conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open SQLite ledger at {}", db_path.display()))?;
        // Two gateways on different ports can share a DB. Only its owner may reconcile
        // interrupted jobs. Use a sidecar so SQLite keeps its own DB and WAL locks.
        let lock_path = db_path.canonicalize()?.with_added_extension("lock");
        let gateway_lock = std::fs::File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("failed to open ledger lock {}", lock_path.display()))?;
        match gateway_lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                anyhow::bail!("another Mira gateway is using ledger {}", db_path.display())
            }
            Err(std::fs::TryLockError::Error(err)) => return Err(err.into()),
        }
        configure_sqlite_pragmas(&write_conn, true)?;
        init_schema(&write_conn)?;
        let (reconciled, interrupted_evals) = reconcile_interrupted_jobs(&write_conn)?;
        if reconciled > 0 {
            tracing::info!(
                reconciled,
                "reconciled stale running/queued/cancelling jobs after daemon restart"
            );
        }

        let read_conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open SQLite reader at {}", db_path.display()))?;
        read_conn.busy_timeout(std::time::Duration::from_secs(3))?;
        configure_sqlite_pragmas(&read_conn, false)?;

        let (tx, mut rx) = mpsc::channel::<LedgerCmd>(512);
        std::thread::Builder::new()
            .name("mira-ledger-writer".to_string())
            .spawn(move || {
                let _ = write_conn.busy_timeout(std::time::Duration::from_secs(5));
                let mut telemetry_writes: u64 = 0;
                while let Some(cmd) = rx.blocking_recv() {
                    let res = match cmd {
                        LedgerCmd::UpsertJob(job) => upsert_job(&write_conn, &job),
                        LedgerCmd::UpsertJobCommit(job, ack) => {
                            let r = upsert_job(&write_conn, &job);
                            let ack_res = match &r {
                                Ok(()) => Ok(()),
                                Err(err) => Err(err.to_string()),
                            };
                            let _ = ack.send(ack_res);
                            r
                        }
                        LedgerCmd::UpsertWorkflow(wf) => upsert_workflow(&write_conn, &wf),
                        LedgerCmd::RecordTelemetry(sample) => {
                            let r = record_sample(&write_conn, &sample);
                            telemetry_writes += 1;
                            if telemetry_writes.is_multiple_of(200)
                                && let Err(err) = prune_telemetry_and_checkpoint(&write_conn)
                            {
                                warn!(%err, "telemetry retention / WAL checkpoint error");
                            }
                            r
                        }
                        LedgerCmd::DeleteJob(id, ack) => {
                            let r = delete_job_rows(&write_conn, &id);
                            if let Some(tx) = ack {
                                let _ = tx.send(());
                            }
                            r
                        }
                        LedgerCmd::SaveChatSession(session, expected, ack) => {
                            let _ =
                                ack.send(save_chat_session_row(&write_conn, &session, expected));
                            continue;
                        }
                        LedgerCmd::ImportChatSessionsIfMissing(sessions, ack) => {
                            let _ = ack
                                .send(import_chat_sessions_if_missing_rows(&write_conn, &sessions));
                            continue;
                        }
                        LedgerCmd::PatchChatSessionMeta(id, patch, ack) => {
                            let _ = ack.send(patch_chat_session_meta_row(&write_conn, &id, &patch));
                            continue;
                        }
                        LedgerCmd::DeleteChatSession(id, expected, ack) => {
                            let _ = ack.send(delete_chat_session_row(&write_conn, &id, expected));
                            continue;
                        }
                        LedgerCmd::Flush(ack) => {
                            let r = write_conn
                                .execute_batch("PRAGMA wal_checkpoint(PASSIVE);")
                                .map_err(anyhow::Error::from);
                            let _ = ack.send(());
                            r
                        }
                    };
                    if let Err(err) = res {
                        warn!(%err, "ledger write error");
                    }
                }
            })
            .context("failed to spawn ledger writer thread")?;

        let ledger = Arc::new(Self {
            db_path,
            read_conn: Mutex::new(read_conn),
            _gateway_lock: gateway_lock,
            shutting_down: AtomicBool::new(false),
            tx,
        });
        Ok((ledger, interrupted_evals))
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Fire-and-forget job write: never blocks the LLM streaming hot path.
    pub fn record_job_async(&self, job: JobRecord) {
        if let Err(err) = self.tx.try_send(LedgerCmd::UpsertJob(Box::new(job))) {
            warn!(%err, "ledger queue full; dropping job telemetry write");
        }
    }

    pub async fn record_job(&self, job: JobRecord) {
        let _ = self.tx.send(LedgerCmd::UpsertJob(Box::new(job))).await;
    }

    /// Durable job commit for async media/workflow lifecycle transitions.
    /// Awaits SQLite writer confirmation outside any `JobRegistry` lock; never use on LLM streaming hot path.
    pub async fn record_job_commit(&self, job: JobRecord) -> Result<()> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(LedgerCmd::UpsertJobCommit(Box::new(job), ack_tx))
            .await
            .map_err(|_| anyhow::anyhow!("ledger writer channel closed"))?;
        let res = ack_rx
            .await
            .map_err(|_| anyhow::anyhow!("ledger writer dropped commit acknowledgment"))?;
        res.map_err(|msg| anyhow::anyhow!("ledger job commit failed: {msg}"))
    }

    pub async fn record_workflow(&self, wf: WorkflowRecord) {
        let _ = self.tx.send(LedgerCmd::UpsertWorkflow(Box::new(wf))).await;
    }

    pub async fn delete_job(&self, job_id: &str) {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        if self
            .tx
            .send(LedgerCmd::DeleteJob(job_id.to_string(), Some(ack_tx)))
            .await
            .is_ok()
        {
            let _ = ack_rx.await;
        }
    }

    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Relaxed)
    }

    async fn chat_write<T>(&self, command: impl FnOnce(ChatAck<T>) -> LedgerCmd) -> Result<T> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(command(tx))
            .await
            .map_err(|_| anyhow::anyhow!("ledger writer channel closed"))?;
        rx.await
            .context("ledger writer dropped chat acknowledgment")?
    }

    pub async fn save_chat_session(
        &self,
        session: ChatSessionRecord,
        expected: Option<i64>,
    ) -> Result<bool> {
        self.chat_write(|ack| LedgerCmd::SaveChatSession(Box::new(session), expected, ack))
            .await
    }

    pub async fn import_chat_sessions_if_missing(
        &self,
        sessions: Vec<ChatSessionRecord>,
    ) -> Result<usize> {
        self.chat_write(|ack| LedgerCmd::ImportChatSessionsIfMissing(sessions, ack))
            .await
    }

    pub async fn patch_chat_session_meta(
        &self,
        id: String,
        patch: ChatSessionMetaPatch,
    ) -> Result<bool> {
        self.chat_write(|ack| LedgerCmd::PatchChatSessionMeta(id, patch, ack))
            .await
    }

    pub async fn delete_chat_session(&self, id: String, expected: Option<i64>) -> Result<bool> {
        self.chat_write(|ack| LedgerCmd::DeleteChatSession(id, expected, ack))
            .await
    }

    pub fn list_chat_sessions(
        &self,
        limit: usize,
        query: Option<&str>,
    ) -> Result<Vec<ChatSessionSummary>> {
        let conn = self.read_conn.lock();
        query_list_chat_sessions(&conn, limit, query)
    }

    pub fn get_chat_session(&self, id: &str) -> Result<Option<ChatSessionRecord>> {
        let conn = self.read_conn.lock();
        query_get_chat_session(&conn, id)
    }

    pub async fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        if self.tx.send(LedgerCmd::Flush(ack_tx)).await.is_ok() {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), ack_rx).await;
        }
    }

    pub fn record_telemetry_async(&self, sample: TelemetrySample) {
        let _ = self.tx.try_send(LedgerCmd::RecordTelemetry(sample));
    }

    pub fn list_jobs(&self, limit: usize, modality: Option<&str>) -> Result<Vec<JobRecord>> {
        self.list_jobs_filtered(limit, modality, None)
    }

    pub fn list_jobs_filtered(
        &self,
        limit: usize,
        modality: Option<&str>,
        status: Option<&str>,
    ) -> Result<Vec<JobRecord>> {
        let conn = self.read_conn.lock();
        query_list_jobs_filtered(&conn, limit, modality, status)
    }

    pub fn get_job(&self, id: &str) -> Result<Option<JobRecord>> {
        let conn = self.read_conn.lock();
        query_get_job(&conn, id)
    }

    pub fn list_workflows(&self, limit: usize) -> Result<Vec<WorkflowRecord>> {
        let conn = self.read_conn.lock();
        let limit = limit.clamp(1, 200) as i64;
        // A fetch retry or restart can change the job after the script stopped.
        // Preserve standalone workflow records from older ledgers.
        let mut stmt = conn.prepare_cached(
            "SELECT w.id, w.job_id, w.name, w.node, w.script_source, w.args_json, \
                    COALESCE(j.status, w.status), w.created_at, w.duration_ms, w.artifact_dir \
             FROM workflows w LEFT JOIN jobs j ON j.id = w.job_id \
             ORDER BY w.created_at DESC LIMIT ?1",
        )?;
        let mut rows = stmt.query(params![limit])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(WorkflowRecord {
                id: row.get(0)?,
                job_id: row.get(1)?,
                name: row.get(2)?,
                node: row.get(3)?,
                script_source: row.get(4)?,
                args_json: row.get(5)?,
                status: row.get(6)?,
                created_at: row.get(7)?,
                duration_ms: row.get(8)?,
                artifact_dir: row.get(9)?,
            });
        }
        Ok(out)
    }

    pub fn summary(&self) -> Result<LedgerSummary> {
        let conn = self.read_conn.lock();
        Ok(query_summary(&conn)?.0)
    }

    pub fn overview_charts(&self) -> Result<OverviewCharts> {
        const OVERVIEW_MEMORY_WINDOW_HOURS: i64 = 2;
        const OVERVIEW_MEMORY_MAX_POINTS_PER_NODE: usize = 60;
        const OVERVIEW_MEMORY_SCAN_LIMIT: i64 = 4000;

        let conn = self.read_conn.lock();

        // Anchor all nodes to one shared recent window based on the freshest sample so
        // sparse nodes (e.g. on-demand WSL probes) never stretch the X-axis across days
        // and crush continuously sampled nodes (e.g. Mac every 20s) into a thin sliver.
        let latest_ts: Option<String> = conn
            .prepare_cached("SELECT ts FROM telemetry_samples ORDER BY ts DESC LIMIT 1")?
            .query_row([], |row| row.get(0))
            .optional()?;

        let mut per_node: BTreeMap<String, Vec<(i64, i64, MemorySeriesPoint)>> = BTreeMap::new();
        if let Some(latest_ts_str) = latest_ts {
            let cutoff_dt = DateTime::parse_from_rfc3339(&latest_ts_str).ok().map(|dt| {
                dt.with_timezone(&Utc) - chrono::Duration::hours(OVERVIEW_MEMORY_WINDOW_HOURS)
            });

            let mut collect_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<()> {
                let id: i64 = row.get(0)?;
                let ts: String = row.get(1)?;
                let node: String = row.get(2)?;
                let used_mb: f64 = row.get(3)?;
                let total_mb: f64 = row.get(4)?;
                let gpu_util_pct: Option<f64> = row.get(5)?;
                let parsed_dt = DateTime::parse_from_rfc3339(&ts)
                    .ok()
                    .map(|dt| dt.with_timezone(&Utc));
                if let (Some(cut), Some(dt)) = (cutoff_dt, parsed_dt)
                    && dt < cut
                {
                    return Ok(());
                }
                let sort_ts_ms = parsed_dt.map(|dt| dt.timestamp_millis()).unwrap_or(0);
                per_node.entry(node.clone()).or_default().push((
                    sort_ts_ms,
                    id,
                    MemorySeriesPoint {
                        ts,
                        node,
                        used_gb: ((used_mb / 1024.0) * 100.0).round() / 100.0,
                        total_gb: ((total_mb / 1024.0) * 100.0).round() / 100.0,
                        gpu_util_pct,
                    },
                ));
                Ok(())
            };

            if let Some(cut) = cutoff_dt {
                let cutoff_str = cut.to_rfc3339_opts(SecondsFormat::Secs, false);
                let mut mem_stmt = conn.prepare_cached(
                    "SELECT id, ts, node, mem_used_mb, mem_total_mb, gpu_util_pct
                     FROM telemetry_samples
                     WHERE ts >= ?1
                     ORDER BY ts DESC
                     LIMIT ?2",
                )?;
                let mut mem_rows =
                    mem_stmt.query(params![cutoff_str, OVERVIEW_MEMORY_SCAN_LIMIT])?;
                while let Some(row) = mem_rows.next()? {
                    collect_row(row)?;
                }
            } else {
                let mut mem_stmt = conn.prepare_cached(
                    "SELECT id, ts, node, mem_used_mb, mem_total_mb, gpu_util_pct
                     FROM telemetry_samples
                     ORDER BY id DESC
                     LIMIT 120",
                )?;
                let mut mem_rows = mem_stmt.query([])?;
                while let Some(row) = mem_rows.next()? {
                    collect_row(row)?;
                }
            }
        }

        let mut merged: Vec<(i64, i64, MemorySeriesPoint)> = Vec::new();
        for (_node, mut pts) in per_node {
            pts.sort_by_key(|(ts_ms, id, _)| (*ts_ms, *id));
            merged.extend(downsample_memory_series(
                pts,
                OVERVIEW_MEMORY_MAX_POINTS_PER_NODE,
            ));
        }
        merged.sort_by_key(|(ts_ms, id, _)| (*ts_ms, *id));
        let memory_series: Vec<MemorySeriesPoint> = merged.into_iter().map(|(_, _, p)| p).collect();

        let mut llm_stmt = conn.prepare_cached(
            "SELECT id, created_at, tok_per_sec, ttft_ms, COALESCE(completion_tokens, 0)
             FROM jobs
             WHERE modality IN ('chat', 'vision')
               AND status = 'succeeded'
               AND ttft_ms IS NOT NULL
               AND tok_per_sec IS NOT NULL
               AND tok_per_sec > 0
             ORDER BY created_at DESC
             LIMIT 20",
        )?;
        let mut llm_rows = llm_stmt.query([])?;
        let mut llm_series = Vec::new();
        while let Some(row) = llm_rows.next()? {
            llm_series.push(LlmSeriesPoint {
                id: row.get(0)?,
                ts: row.get(1)?,
                tok_per_sec: row.get(2)?,
                ttft_ms: row.get(3)?,
                tokens: row.get(4)?,
            });
        }
        llm_series.reverse();

        let mut mod_stmt = conn.prepare_cached(
            "SELECT modality, COUNT(*), SUM(CASE WHEN status = 'succeeded' THEN 1 ELSE 0 END)
             FROM jobs
             GROUP BY modality
             ORDER BY COUNT(*) DESC",
        )?;
        let mut mod_rows = mod_stmt.query([])?;
        let mut modality_counts = Vec::new();
        while let Some(row) = mod_rows.next()? {
            modality_counts.push(ModalityCount {
                modality: row.get(0)?,
                total: row.get(1)?,
                succeeded: row.get(2)?,
            });
        }

        Ok(OverviewCharts {
            memory_series,
            llm_series,
            modality_counts,
        })
    }

    pub fn widget_stats(&self) -> Result<WidgetLedgerStats> {
        let conn = self.read_conn.lock();
        let today = query_today_stats_since(&conn, &local_midnight_utc_rfc3339())?;

        let mut recent_stmt = conn.prepare_cached(
            "SELECT id, modality, node, model, status, created_at, duration_ms
             FROM jobs ORDER BY created_at DESC LIMIT 4",
        )?;
        let mut recent_rows = recent_stmt.query([])?;
        let mut recent_jobs = Vec::new();
        while let Some(row) = recent_rows.next()? {
            recent_jobs.push(WidgetRecentJob {
                id: row.get(0)?,
                modality: row.get(1)?,
                node: row.get(2)?,
                model: row.get(3)?,
                status: row.get(4)?,
                created_at: row.get(5)?,
                duration_ms: row.get(6)?,
            });
        }

        Ok(WidgetLedgerStats {
            today_jobs: today.jobs,
            today_tokens: today.tokens,
            media_counts: today.media_counts,
            all_time_media_counts: today.all_time_media_counts,
            recent_jobs,
        })
    }

    /// Single-lock aggregation for `/api/overview` returning summary, recent jobs, and
    /// today's widget-aligned stats in one SQLite reader lock acquisition.
    pub fn overview_bundle(&self, recent_limit: usize) -> Result<OverviewLedgerBundle> {
        let conn = self.read_conn.lock();
        let (summary, today) = query_summary(&conn)?;
        let recent_jobs = query_list_jobs_filtered(&conn, recent_limit, None, None)?;
        Ok(OverviewLedgerBundle {
            summary,
            recent_jobs,
            today,
        })
    }

    /// Non-blocking async read wrappers that offload SQLite execution off Tokio worker threads.
    pub async fn overview_bundle_async(
        self: &Arc<Self>,
        recent_limit: usize,
    ) -> Result<OverviewLedgerBundle> {
        let ledger = Arc::clone(self);
        tokio::task::spawn_blocking(move || ledger.overview_bundle(recent_limit))
            .await
            .context("ledger overview_bundle blocking task failed")?
    }

    pub async fn list_jobs_async(
        self: &Arc<Self>,
        limit: usize,
        modality: Option<String>,
    ) -> Result<Vec<JobRecord>> {
        self.list_jobs_filtered_async(limit, modality, None).await
    }

    pub async fn list_jobs_filtered_async(
        self: &Arc<Self>,
        limit: usize,
        modality: Option<String>,
        status: Option<String>,
    ) -> Result<Vec<JobRecord>> {
        let ledger = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            ledger.list_jobs_filtered(limit, modality.as_deref(), status.as_deref())
        })
        .await
        .context("ledger list_jobs_filtered blocking task failed")?
    }

    pub async fn get_job_async(self: &Arc<Self>, id: String) -> Result<Option<JobRecord>> {
        let ledger = Arc::clone(self);
        tokio::task::spawn_blocking(move || ledger.get_job(&id))
            .await
            .context("ledger get_job blocking task failed")?
    }

    pub async fn list_workflows_async(
        self: &Arc<Self>,
        limit: usize,
    ) -> Result<Vec<WorkflowRecord>> {
        let ledger = Arc::clone(self);
        tokio::task::spawn_blocking(move || ledger.list_workflows(limit))
            .await
            .context("ledger list_workflows blocking task failed")?
    }

    pub async fn summary_async(self: &Arc<Self>) -> Result<LedgerSummary> {
        let ledger = Arc::clone(self);
        tokio::task::spawn_blocking(move || ledger.summary())
            .await
            .context("ledger summary blocking task failed")?
    }

    pub async fn overview_charts_async(self: &Arc<Self>) -> Result<OverviewCharts> {
        let ledger = Arc::clone(self);
        tokio::task::spawn_blocking(move || ledger.overview_charts())
            .await
            .context("ledger overview_charts blocking task failed")?
    }
}

fn downsample_memory_series(
    pts: Vec<(i64, i64, MemorySeriesPoint)>,
    max_points: usize,
) -> Vec<(i64, i64, MemorySeriesPoint)> {
    let n = pts.len();
    if n <= max_points || max_points < 3 {
        return pts;
    }
    let mut out = Vec::with_capacity(max_points);
    out.push(pts[0].clone());
    let middle_len = n - 2;
    let buckets = max_points - 2;
    for b in 0..buckets {
        let start = 1 + (b * middle_len) / buckets;
        let end = 1 + ((b + 1) * middle_len) / buckets;
        let slice = &pts[start..end];
        let best = slice
            .iter()
            .max_by(|a, b| {
                a.2.used_gb
                    .total_cmp(&b.2.used_gb)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            })
            .unwrap_or(&pts[start]);
        out.push(best.clone());
    }
    out.push(pts[n - 1].clone());
    out
}

fn row_to_job_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<JobRecord> {
    Ok(JobRecord {
        id: row.get(0)?,
        modality: row.get(1)?,
        node: row.get(2)?,
        model: row.get(3)?,
        status: row.get(4)?,
        created_at: row.get(5)?,
        finished_at: row.get(6)?,
        duration_ms: row.get(7)?,
        ttft_ms: row.get(8)?,
        prompt_tokens: row.get(9)?,
        completion_tokens: row.get(10)?,
        tok_per_sec: row.get(11)?,
        rtf: row.get(12)?,
        peak_vram_mb: row.get(13)?,
        avg_power_w: row.get(14)?,
        gpu_seconds: row.get(15)?,
        estimated_cu: row.get(16)?,
        artifact_path: row.get(17)?,
        summary: row.get(18)?,
        error: row.get(19)?,
        delivery_state: row.get(20)?,
        remote_handle: row.get(21)?,
        request_mode: row.get(22)?,
        queue_load_ms: row.get(23)?,
        first_visible_ms: row.get(24)?,
        output_chars: row.get(25)?,
    })
}

const JOB_SELECT_COLUMNS: &str = "id, modality, node, model, status, created_at, finished_at, duration_ms, \
     ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, rtf, peak_vram_mb, \
     avg_power_w, gpu_seconds, estimated_cu, artifact_path, summary, error, \
     delivery_state, remote_handle, request_mode, queue_load_ms, first_visible_ms, output_chars";

fn query_get_job(conn: &Connection, id: &str) -> Result<Option<JobRecord>> {
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT {JOB_SELECT_COLUMNS} FROM jobs WHERE id = ?1 LIMIT 1"
    ))?;
    let rec = stmt.query_row(params![id], row_to_job_record).optional()?;
    Ok(rec)
}

fn query_list_jobs_filtered(
    conn: &Connection,
    limit: usize,
    modality: Option<&str>,
    status: Option<&str>,
) -> Result<Vec<JobRecord>> {
    let limit = limit.clamp(1, 500) as i64;
    let modality = modality.map(str::trim).filter(|s| !s.is_empty());
    let status = status.map(str::trim).filter(|s| !s.is_empty());

    let mut out = Vec::new();
    match (modality, status) {
        (Some(m), Some(s)) => {
            let mut stmt = conn.prepare_cached(&format!(
                "SELECT {JOB_SELECT_COLUMNS} FROM jobs WHERE modality = ?1 AND status = ?2 ORDER BY created_at DESC LIMIT ?3"
            ))?;
            let mut rows = stmt.query(params![m, s, limit])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_job_record(row)?);
            }
        }
        (Some(m), None) => {
            let mut stmt = conn.prepare_cached(&format!(
                "SELECT {JOB_SELECT_COLUMNS} FROM jobs WHERE modality = ?1 ORDER BY created_at DESC LIMIT ?2"
            ))?;
            let mut rows = stmt.query(params![m, limit])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_job_record(row)?);
            }
        }
        (None, Some(s)) => {
            let mut stmt = conn.prepare_cached(&format!(
                "SELECT {JOB_SELECT_COLUMNS} FROM jobs WHERE status = ?1 ORDER BY created_at DESC LIMIT ?2"
            ))?;
            let mut rows = stmt.query(params![s, limit])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_job_record(row)?);
            }
        }
        (None, None) => {
            let mut stmt = conn.prepare_cached(&format!(
                "SELECT {JOB_SELECT_COLUMNS} FROM jobs ORDER BY created_at DESC LIMIT ?1"
            ))?;
            let mut rows = stmt.query(params![limit])?;
            while let Some(row) = rows.next()? {
                out.push(row_to_job_record(row)?);
            }
        }
    }
    Ok(out)
}

fn local_midnight_utc_rfc3339() -> String {
    chrono::Local::now()
        .date_naive()
        .and_hms_opt(0, 0, 0)
        .and_then(|dt| dt.and_local_timezone(chrono::Local).earliest())
        .map(|dt| dt.with_timezone(&Utc).to_rfc3339())
        .unwrap_or_else(|| (Utc::now() - chrono::Duration::hours(24)).to_rfc3339())
}

impl WidgetMediaCounts {
    fn add(&mut self, modality: &str, succeeded: i64) {
        match modality {
            "image" => self.image += succeeded,
            "video" => self.video += succeeded,
            "music" => self.music += succeeded,
            "tts" | "asr" | "voice" => self.voice += succeeded,
            _ => {}
        }
    }
}

#[derive(Default)]
struct WindowStats {
    jobs: i64,
    tokens: i64,
    voice_chars: i64,
    media: WidgetMediaCounts,
}

impl WindowStats {
    fn into_today(self, all_time_media: WidgetMediaCounts) -> OverviewTodayStats {
        OverviewTodayStats {
            jobs: self.jobs,
            tokens: self.tokens,
            media_counts: self.media,
            all_time_media_counts: Some(all_time_media),
            window: Some("local_today".to_string()),
        }
    }
}

// The widget and both summary windows count the same units. Legacy voice
// rows use completion_tokens as characters only when output_chars is absent.
const MODALITY_TOTALS: &str = "modality, COUNT(*), COUNT(*) FILTER (WHERE status = 'succeeded'),
    COALESCE(SUM(completion_tokens) FILTER (WHERE modality IN ('chat', 'vision')), 0),
    COALESCE(SUM(COALESCE(output_chars, completion_tokens))
        FILTER (WHERE modality = 'tts' OR modality = 'asr' OR modality = 'voice'), 0)";

fn query_window(conn: &Connection, since: &str) -> Result<WindowStats> {
    // Limit the scan to the time window before grouping, even with a long job history.
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT {MODALITY_TOTALS} FROM jobs INDEXED BY idx_jobs_created
         WHERE created_at >= ?1 GROUP BY modality"
    ))?;
    let mut rows = stmt.query([since])?;
    let mut stats = WindowStats::default();
    while let Some(row) = rows.next()? {
        stats.jobs += row.get::<_, i64>(1)?;
        stats.media.add(&row.get::<_, String>(0)?, row.get(2)?);
        stats.tokens += row.get::<_, i64>(3)?;
        stats.voice_chars += row.get::<_, i64>(4)?;
    }
    Ok(stats)
}

fn query_summary(conn: &Connection) -> Result<(LedgerSummary, OverviewTodayStats)> {
    let cutoff_24h = (Utc::now() - chrono::Duration::hours(24)).to_rfc3339();
    let today_start_utc = local_midnight_utc_rfc3339();
    query_summary_with_cutoffs(conn, &cutoff_24h, &today_start_utc)
}

fn query_summary_with_cutoffs(
    conn: &Connection,
    cutoff_24h: &str,
    today_start_utc: &str,
) -> Result<(LedgerSummary, OverviewTodayStats)> {
    // SQLite's global floating-point aggregates preserve rounding across modalities.
    let mut agg_stmt = conn.prepare_cached(
        "SELECT COALESCE(SUM(gpu_seconds), 0.0),
                AVG(tok_per_sec) FILTER (WHERE tok_per_sec > 0),
                AVG(ttft_ms) FILTER (WHERE ttft_ms > 0)
         FROM jobs",
    )?;
    let (total_gpu_seconds, avg_tok_per_sec, avg_ttft_ms) =
        agg_stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;

    let mut stmt = conn.prepare_cached(&format!(
        "SELECT {MODALITY_TOTALS}, COALESCE(SUM(duration_ms), 0),
                AVG(tok_per_sec), COALESCE(SUM(gpu_seconds), 0.0)
         FROM jobs GROUP BY modality ORDER BY COUNT(*) DESC"
    ))?;
    let mut rows = stmt.query([])?;
    let mut by_modality = Vec::new();
    let mut totals = WindowStats::default();
    while let Some(row) = rows.next()? {
        let item = ModalitySummary {
            modality: row.get(0)?,
            total_jobs: row.get(1)?,
            succeeded_jobs: row.get(2)?,
            total_duration_ms: row.get(5)?,
            total_completion_tokens: row.get(3)?,
            avg_tok_per_sec: row.get(6)?,
            total_gpu_seconds: row.get(7)?,
        };
        totals.jobs += item.total_jobs;
        totals.tokens += item.total_completion_tokens;
        totals.voice_chars += row.get::<_, i64>(4)?;
        totals.media.add(&item.modality, item.succeeded_jobs);
        by_modality.push(item);
    }

    let recent = query_window(conn, cutoff_24h)?;
    let today = query_window(conn, today_start_utc)?;
    let summary = LedgerSummary {
        total_jobs: totals.jobs,
        last_24h_jobs: recent.jobs,
        total_gpu_seconds,
        total_completion_tokens: totals.tokens,
        avg_tok_per_sec,
        avg_ttft_ms,
        by_modality,
        last_24h_tokens: Some(recent.tokens),
        last_24h_media_counts: Some(recent.media),
        all_time_media_counts: Some(totals.media.clone()),
        total_voice_chars: Some(totals.voice_chars),
        today_voice_chars: Some(today.voice_chars),
    };
    Ok((summary, today.into_today(totals.media)))
}

fn query_today_stats_since(conn: &Connection, today_start_utc: &str) -> Result<OverviewTodayStats> {
    // Use the covering index for the widget without computing the full summary.
    let mut stmt = conn.prepare_cached(
        "SELECT modality, COUNT(*) FROM jobs
         WHERE status = 'succeeded'
           AND modality IN ('image', 'video', 'music', 'tts', 'asr', 'voice')
         GROUP BY modality",
    )?;
    let mut rows = stmt.query([])?;
    let mut all_time = WidgetMediaCounts::default();
    while let Some(row) = rows.next()? {
        all_time.add(&row.get::<_, String>(0)?, row.get(1)?);
    }
    Ok(query_window(conn, today_start_utc)?.into_today(all_time))
}

fn configure_sqlite_pragmas(conn: &Connection, is_writer: bool) -> Result<()> {
    if is_writer {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16000;
             PRAGMA mmap_size = 67108864;",
        )?;
    } else {
        conn.execute_batch(
            "PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16000;
             PRAGMA mmap_size = 67108864;",
        )?;
    }
    Ok(())
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         CREATE TABLE IF NOT EXISTS jobs (
             id TEXT PRIMARY KEY,
             modality TEXT NOT NULL,
             node TEXT NOT NULL,
             model TEXT NOT NULL,
             status TEXT NOT NULL,
             created_at TEXT NOT NULL,
             finished_at TEXT,
             duration_ms INTEGER,
             ttft_ms INTEGER,
             prompt_tokens INTEGER,
             completion_tokens INTEGER,
             tok_per_sec REAL,
             rtf REAL,
             peak_vram_mb REAL,
             avg_power_w REAL,
             gpu_seconds REAL,
             estimated_cu REAL,
             artifact_path TEXT,
             summary TEXT,
             error TEXT,
             delivery_state TEXT,
             remote_handle TEXT,
             request_mode TEXT,
             queue_load_ms INTEGER,
             first_visible_ms INTEGER,
             output_chars INTEGER
         );
         CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
         CREATE INDEX IF NOT EXISTS idx_jobs_modality ON jobs(modality, created_at DESC);
         CREATE INDEX IF NOT EXISTS idx_jobs_status_modality ON jobs(status, modality);

         CREATE TABLE IF NOT EXISTS workflows (
             id TEXT PRIMARY KEY,
             job_id TEXT NOT NULL,
             name TEXT NOT NULL,
             node TEXT NOT NULL,
             script_source TEXT NOT NULL,
             args_json TEXT NOT NULL,
             status TEXT NOT NULL,
             created_at TEXT NOT NULL,
             duration_ms INTEGER,
             artifact_dir TEXT
         );
         CREATE INDEX IF NOT EXISTS idx_workflows_created ON workflows(created_at DESC);
         CREATE INDEX IF NOT EXISTS idx_workflows_job_id ON workflows(job_id);

         CREATE TABLE IF NOT EXISTS telemetry_samples (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             ts TEXT NOT NULL,
             node TEXT NOT NULL,
             mem_used_mb REAL NOT NULL,
             mem_total_mb REAL NOT NULL,
             gpu_util_pct REAL,
             temp_c REAL,
             power_w REAL
         );
         CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry_samples(ts DESC);
         CREATE INDEX IF NOT EXISTS idx_telemetry_node_id ON telemetry_samples(node, id DESC);

         CREATE TABLE IF NOT EXISTS chat_sessions (
             id TEXT PRIMARY KEY,
             title TEXT NOT NULL DEFAULT '',
             model_id TEXT NOT NULL DEFAULT '',
             compare_model_id TEXT NOT NULL DEFAULT '',
             pinned INTEGER NOT NULL DEFAULT 0,
             turns_json TEXT NOT NULL DEFAULT '[]',
             turn_count INTEGER NOT NULL DEFAULT 0,
             preview TEXT NOT NULL DEFAULT '',
             created_at_ms INTEGER NOT NULL,
             updated_at_ms INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_chat_sessions_order
             ON chat_sessions(pinned DESC, updated_at_ms DESC);",
    )?;
    ensure_jobs_columns(conn)?;
    Ok(())
}

fn ensure_jobs_columns(conn: &Connection) -> Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(jobs)")?;
    let cols: HashSet<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .filter_map(|r| r.ok())
        .collect();
    if !cols.contains("delivery_state") {
        conn.execute("ALTER TABLE jobs ADD COLUMN delivery_state TEXT", [])?;
    }
    if !cols.contains("remote_handle") {
        conn.execute("ALTER TABLE jobs ADD COLUMN remote_handle TEXT", [])?;
    }
    if !cols.contains("request_mode") {
        conn.execute("ALTER TABLE jobs ADD COLUMN request_mode TEXT", [])?;
    }
    if !cols.contains("queue_load_ms") {
        conn.execute("ALTER TABLE jobs ADD COLUMN queue_load_ms INTEGER", [])?;
    }
    if !cols.contains("first_visible_ms") {
        conn.execute("ALTER TABLE jobs ADD COLUMN first_visible_ms INTEGER", [])?;
    }
    if !cols.contains("output_chars") {
        conn.execute("ALTER TABLE jobs ADD COLUMN output_chars INTEGER", [])?;
    }
    Ok(())
}

fn reconcile_interrupted_jobs(conn: &Connection) -> Result<(usize, Vec<JobRecord>)> {
    let mut stmt = conn.prepare(&format!(
        "UPDATE jobs
         SET status = 'cancelled',
             finished_at = COALESCE(finished_at, ?1),
             error = COALESCE(NULLIF(error, ''), 'interrupted by daemon restart')
         WHERE status IN ('running', 'queued', 'cancelling')
         RETURNING {JOB_SELECT_COLUMNS}"
    ))?;
    let mut rows = stmt.query([Utc::now().to_rfc3339()])?;
    let mut updated = 0;
    let mut evals = Vec::new();
    while let Some(row) = rows.next()? {
        updated += 1;
        if row.get_ref(1)?.as_str()? == "eval" {
            evals.push(row_to_job_record(row)?);
        }
    }
    Ok((updated, evals))
}

fn upsert_job(conn: &Connection, job: &JobRecord) -> Result<()> {
    let mut stmt = conn.prepare_cached(
        "INSERT INTO jobs (
            id, modality, node, model, status, created_at, finished_at, duration_ms,
            ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, rtf, peak_vram_mb,
            avg_power_w, gpu_seconds, estimated_cu, artifact_path, summary, error,
            delivery_state, remote_handle, request_mode, queue_load_ms, first_visible_ms, output_chars
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26)
         ON CONFLICT(id) DO UPDATE SET
            status = excluded.status,
            finished_at = excluded.finished_at,
            duration_ms = excluded.duration_ms,
            ttft_ms = excluded.ttft_ms,
            prompt_tokens = excluded.prompt_tokens,
            completion_tokens = excluded.completion_tokens,
            tok_per_sec = excluded.tok_per_sec,
            rtf = excluded.rtf,
            peak_vram_mb = excluded.peak_vram_mb,
            avg_power_w = excluded.avg_power_w,
            gpu_seconds = excluded.gpu_seconds,
            estimated_cu = excluded.estimated_cu,
            artifact_path = excluded.artifact_path,
            summary = excluded.summary,
            error = excluded.error,
            delivery_state = excluded.delivery_state,
            remote_handle = excluded.remote_handle,
            request_mode = excluded.request_mode,
            queue_load_ms = excluded.queue_load_ms,
            first_visible_ms = excluded.first_visible_ms,
            output_chars = excluded.output_chars",
    )?;
    stmt.execute(params![
        job.id,
        job.modality,
        job.node,
        job.model,
        job.status,
        job.created_at,
        job.finished_at,
        job.duration_ms,
        job.ttft_ms,
        job.prompt_tokens,
        job.completion_tokens,
        job.tok_per_sec,
        job.rtf,
        job.peak_vram_mb,
        job.avg_power_w,
        job.gpu_seconds,
        job.estimated_cu,
        job.artifact_path,
        job.summary,
        job.error,
        job.delivery_state,
        job.remote_handle,
        job.request_mode,
        job.queue_load_ms,
        job.first_visible_ms,
        job.output_chars,
    ])?;
    Ok(())
}

fn upsert_workflow(conn: &Connection, wf: &WorkflowRecord) -> Result<()> {
    let mut stmt = conn.prepare_cached(
        "INSERT INTO workflows (
            id, job_id, name, node, script_source, args_json, status, created_at, duration_ms, artifact_dir
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
         ON CONFLICT(id) DO UPDATE SET
            status = excluded.status,
            duration_ms = excluded.duration_ms,
            artifact_dir = excluded.artifact_dir",
    )?;
    stmt.execute(params![
        wf.id,
        wf.job_id,
        wf.name,
        wf.node,
        wf.script_source,
        wf.args_json,
        wf.status,
        wf.created_at,
        wf.duration_ms,
        wf.artifact_dir,
    ])?;
    Ok(())
}

fn delete_job_rows(conn: &Connection, job_id: &str) -> Result<()> {
    conn.prepare_cached("DELETE FROM jobs WHERE id = ?1")?
        .execute(params![job_id])?;
    conn.prepare_cached("DELETE FROM workflows WHERE job_id = ?1")?
        .execute(params![job_id])?;
    Ok(())
}

// Omit `expected` for last-write-wins upsert; pass `Some(ts)` for an optimistic CAS update.
fn save_chat_session_row(
    conn: &Connection,
    s: &ChatSessionRecord,
    expected: Option<i64>,
) -> Result<bool> {
    let changed = if let Some(expected) = expected {
        conn.prepare_cached(
            "UPDATE chat_sessions SET title=?2, model_id=?3, compare_model_id=?4, pinned=?5,
                turns_json=?6, turn_count=?7, preview=?8, updated_at_ms=?9
             WHERE id=?1 AND updated_at_ms=?10",
        )?
        .execute(params![
            s.id,
            s.title,
            s.model_id,
            s.compare_model_id,
            s.pinned,
            s.turns_json,
            s.turn_count,
            s.preview,
            s.updated_at_ms,
            expected
        ])?
    } else {
        conn.prepare_cached(
            "INSERT INTO chat_sessions (
                id, title, model_id, compare_model_id, pinned, turns_json, turn_count, preview, created_at_ms, updated_at_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                model_id=excluded.model_id,
                compare_model_id=excluded.compare_model_id,
                pinned=excluded.pinned,
                turns_json=excluded.turns_json,
                turn_count=excluded.turn_count,
                preview=excluded.preview,
                updated_at_ms=excluded.updated_at_ms",
        )?
        .execute(params![
            s.id,
            s.title,
            s.model_id,
            s.compare_model_id,
            s.pinned,
            s.turns_json,
            s.turn_count,
            s.preview,
            s.created_at_ms,
            s.updated_at_ms
        ])?
    };
    Ok(changed == 1)
}

fn import_chat_sessions_if_missing_rows(
    conn: &Connection,
    sessions: &[ChatSessionRecord],
) -> Result<usize> {
    let tx = conn.unchecked_transaction()?;
    let mut imported = 0;
    {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO chat_sessions (
                id, title, model_id, compare_model_id, pinned, turns_json, turn_count, preview, created_at_ms, updated_at_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO NOTHING",
        )?;
        for s in sessions {
            imported += stmt.execute(params![
                s.id,
                s.title,
                s.model_id,
                s.compare_model_id,
                s.pinned,
                s.turns_json,
                s.turn_count,
                s.preview,
                s.created_at_ms,
                s.updated_at_ms
            ])?;
        }
    }
    tx.commit()?;
    Ok(imported)
}

fn patch_chat_session_meta_row(
    conn: &Connection,
    id: &str,
    patch: &ChatSessionMetaPatch,
) -> Result<bool> {
    let changed = conn
        .prepare_cached(
            "UPDATE chat_sessions SET title=COALESCE(?2, title), model_id=COALESCE(?3, model_id),
                compare_model_id=COALESCE(?4, compare_model_id), pinned=COALESCE(?5, pinned), updated_at_ms=?6
             WHERE id=?1 AND (?7 IS NULL OR updated_at_ms=?7)",
        )?
        .execute(params![
            id,
            patch.title,
            patch.model_id,
            patch.compare_model_id,
            patch.pinned,
            patch.updated_at_ms,
            patch.expected_updated_at_ms
        ])?;
    Ok(changed == 1)
}

fn delete_chat_session_row(conn: &Connection, id: &str, expected: Option<i64>) -> Result<bool> {
    Ok(conn
        .prepare_cached(
            "DELETE FROM chat_sessions WHERE id=?1 AND (?2 IS NULL OR updated_at_ms=?2)",
        )?
        .execute(params![id, expected])?
        == 1)
}

fn contains_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if haystack.is_ascii() && needle_lower.is_ascii() {
        let nb = needle_lower.as_bytes();
        return haystack
            .as_bytes()
            .windows(nb.len())
            .any(|w| w.eq_ignore_ascii_case(nb));
    }
    haystack.to_lowercase().contains(needle_lower)
}

fn build_match_snippet(text: &str, needle_lower: &str) -> Option<String> {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() || !contains_case_insensitive(&collapsed, needle_lower) {
        return None;
    }
    let chars: Vec<char> = collapsed.chars().collect();
    if chars.len() <= 136 {
        return Some(collapsed);
    }
    let lower_collapsed = collapsed.to_lowercase();
    let byte_hit = lower_collapsed.find(needle_lower).unwrap_or(0);
    let char_hit = lower_collapsed[..byte_hit].chars().count();
    let start = char_hit.saturating_sub(42);
    let end = (start + 128).min(chars.len());
    let mut snippet: String = chars[start..end].iter().collect();
    if start > 0 {
        snippet.insert(0, '…');
    }
    if end < chars.len() {
        snippet.push('…');
    }
    Some(snippet)
}

fn search_turn_value_for_snippet(val: &serde_json::Value, needle_lower: &str) -> Option<String> {
    let obj = val.as_object()?;
    for field in ["text", "reasoning"] {
        if let Some(s) = obj.get(field).and_then(serde_json::Value::as_str)
            && let Some(snip) = build_match_snippet(s, needle_lower)
        {
            return Some(snip);
        }
    }
    if let Some(cmp) = obj.get("compare").and_then(serde_json::Value::as_object) {
        for side in ["valA", "valB"] {
            if let Some(content) = cmp
                .get(side)
                .and_then(|v| v.get("content"))
                .and_then(serde_json::Value::as_str)
                && let Some(snip) = build_match_snippet(content, needle_lower)
            {
                return Some(snip);
            }
        }
    }
    if let Some(prompt) = obj
        .get("mediaCard")
        .and_then(|v| v.get("prompt"))
        .and_then(serde_json::Value::as_str)
        && let Some(snip) = build_match_snippet(prompt, needle_lower)
    {
        return Some(snip);
    }
    if let Some(atts) = obj.get("attachments").and_then(serde_json::Value::as_array) {
        for att in atts {
            for key in ["filename", "content"] {
                if let Some(s) = att.get(key).and_then(serde_json::Value::as_str)
                    && let Some(snip) = build_match_snippet(s, needle_lower)
                {
                    return Some(snip);
                }
            }
        }
    }
    if let Some(branches) = obj.get("branches").and_then(serde_json::Value::as_array) {
        for br in branches {
            if let Some(u_txt) = br
                .get("user")
                .and_then(|u| u.get("text"))
                .and_then(serde_json::Value::as_str)
                && let Some(snip) = build_match_snippet(u_txt, needle_lower)
            {
                return Some(snip);
            }
            if let Some(tail) = br.get("tail").and_then(serde_json::Value::as_array) {
                for t_turn in tail {
                    if let Some(snip) = search_turn_value_for_snippet(t_turn, needle_lower) {
                        return Some(snip);
                    }
                }
            }
        }
    }
    None
}

fn extract_turn_match_snippet(turns_json: &str, needle_lower: &str) -> Option<String> {
    let turns: Vec<serde_json::Value> = serde_json::from_str(turns_json).ok()?;
    for turn in turns.iter().rev() {
        if let Some(snip) = search_turn_value_for_snippet(turn, needle_lower) {
            return Some(snip);
        }
    }
    None
}

fn query_list_chat_sessions(
    conn: &Connection,
    limit: usize,
    query: Option<&str>,
) -> Result<Vec<ChatSessionSummary>> {
    let clamped_limit = limit.clamp(1, 500);
    let trimmed_query = query.map(str::trim).filter(|s| !s.is_empty());

    let Some(raw_q) = trimmed_query else {
        let mut stmt = conn.prepare_cached(
            "SELECT id, title, model_id, compare_model_id, pinned, turn_count, preview, created_at_ms, updated_at_ms
             FROM chat_sessions
             ORDER BY pinned DESC, updated_at_ms DESC, id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![clamped_limit as i64], |row| {
            Ok(ChatSessionSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                model_id: row.get(2)?,
                compare_model_id: row.get(3)?,
                pinned: row.get(4)?,
                turn_count: row.get(5)?,
                preview: row.get(6)?,
                match_snippet: None,
                created_at_ms: row.get(7)?,
                updated_at_ms: row.get(8)?,
            })
        })?;
        return Ok(rows.collect::<rusqlite::Result<_>>()?);
    };

    let escaped = raw_q
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_");
    let pattern = format!("%{escaped}%");
    let needle_lower = raw_q.to_lowercase();
    let candidate_limit = (clamped_limit * 3).min(1500) as i64;

    let mut stmt = conn.prepare_cached(
        "SELECT id, title, model_id, compare_model_id, pinned, turn_count, preview, created_at_ms, updated_at_ms, turns_json
         FROM chat_sessions
         WHERE title LIKE ?1 ESCAPE '\\'
            OR preview LIKE ?1 ESCAPE '\\'
            OR model_id LIKE ?1 ESCAPE '\\'
            OR turns_json LIKE ?1 ESCAPE '\\'
         ORDER BY pinned DESC, updated_at_ms DESC, id LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![pattern, candidate_limit], |row| {
        Ok((
            ChatSessionSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                model_id: row.get(2)?,
                compare_model_id: row.get(3)?,
                pinned: row.get(4)?,
                turn_count: row.get(5)?,
                preview: row.get(6)?,
                match_snippet: None,
                created_at_ms: row.get(7)?,
                updated_at_ms: row.get(8)?,
            },
            row.get::<_, String>(9)?,
        ))
    })?;

    let mut out = Vec::with_capacity(clamped_limit.min(32));
    for item in rows {
        let (mut summary, turns_json) = item?;
        let meta_hit = contains_case_insensitive(&summary.title, &needle_lower)
            || contains_case_insensitive(&summary.preview, &needle_lower)
            || contains_case_insensitive(&summary.model_id, &needle_lower);
        let body_snip = extract_turn_match_snippet(&turns_json, &needle_lower);
        if !meta_hit && body_snip.is_none() {
            continue;
        }
        if let Some(snip) = body_snip {
            if !contains_case_insensitive(&summary.preview, &needle_lower) {
                summary.preview = snip.clone();
            }
            summary.match_snippet = Some(snip);
        }
        out.push(summary);
        if out.len() >= clamped_limit {
            break;
        }
    }
    Ok(out)
}

fn query_get_chat_session(conn: &Connection, id: &str) -> Result<Option<ChatSessionRecord>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, title, model_id, compare_model_id, pinned, turns_json, turn_count, preview, created_at_ms, updated_at_ms
         FROM chat_sessions
         WHERE id = ?1",
    )?;
    stmt.query_row(params![id], |row| {
        Ok(ChatSessionRecord {
            id: row.get(0)?,
            title: row.get(1)?,
            model_id: row.get(2)?,
            compare_model_id: row.get(3)?,
            pinned: row.get::<_, i64>(4)? != 0,
            turns_json: row.get(5)?,
            turn_count: row.get(6)?,
            preview: row.get(7)?,
            created_at_ms: row.get(8)?,
            updated_at_ms: row.get(9)?,
        })
    })
    .optional()
    .map_err(anyhow::Error::from)
}

fn record_sample(conn: &Connection, sample: &TelemetrySample) -> Result<()> {
    let mut stmt = conn.prepare_cached(
        "INSERT INTO telemetry_samples (ts, node, mem_used_mb, mem_total_mb, gpu_util_pct, temp_c, power_w)
         VALUES (?1,?2,?3,?4,?5,?6,?7)",
    )?;
    stmt.execute(params![
        sample.ts,
        sample.node,
        sample.mem_used_mb,
        sample.mem_total_mb,
        sample.gpu_util_pct,
        sample.temp_c,
        sample.power_w,
    ])?;
    Ok(())
}

fn prune_telemetry_and_checkpoint(conn: &Connection) -> Result<()> {
    let cutoff = (Utc::now() - chrono::Duration::hours(72)).to_rfc3339();
    conn.prepare_cached("DELETE FROM telemetry_samples WHERE ts < ?1")?
        .execute(params![cutoff])?;
    conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ledger_records_and_summarizes_jobs() {
        let tmp = std::env::temp_dir().join(format!("mira_ledger_{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).expect("open ledger");
        ledger
            .record_job(JobRecord {
                id: "job-1".into(),
                modality: "chat".into(),
                node: "mac_local".into(),
                model: "incoai/Qwen4-35B-A3B-Splash".into(),
                status: "succeeded".into(),
                created_at: Utc::now().to_rfc3339(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(1200),
                ttft_ms: Some(140),
                prompt_tokens: Some(120),
                completion_tokens: Some(250),
                tok_per_sec: Some(220.5),
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(1.2),
                estimated_cu: None,
                artifact_path: None,
                summary: Some("smoke".into()),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;

        ledger.shutdown().await;
        let jobs = ledger.list_jobs(10, None).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].id, "job-1");
        let summary = ledger.summary().unwrap();
        assert_eq!(summary.total_jobs, 1);
        assert_eq!(summary.total_completion_tokens, 250);

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn overview_charts_and_72h_retention_checkpoint_work() {
        let tmp = std::env::temp_dir().join(format!("mira_charts_{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).expect("open ledger");

        // Insert 65 samples for mac_local (charts should keep latest 60) + 2 for wsl_cuda
        let base_ts = Utc::now() - chrono::Duration::minutes(70);
        for i in 0..65i64 {
            ledger.record_telemetry_async(TelemetrySample {
                ts: (base_ts + chrono::Duration::minutes(i)).to_rfc3339(),
                node: "mac_local".into(),
                mem_used_mb: (20_480 + i * 10) as f64,
                mem_total_mb: 65_536.0,
                gpu_util_pct: None,
                temp_c: None,
                power_w: None,
            });
        }
        ledger.record_telemetry_async(TelemetrySample {
            ts: Utc::now().to_rfc3339(),
            node: "wsl_cuda".into(),
            mem_used_mb: 8_192.0,
            mem_total_mb: 16_384.0,
            gpu_util_pct: Some(72.0),
            temp_c: Some(64.0),
            power_w: Some(185.0),
        });

        // Insert 22 streaming LLM jobs + 1 non-streaming chat job (ttft_ms = None) + 1 image job
        for i in 0..22i64 {
            ledger
                .record_job(JobRecord {
                    id: format!("stream-{i:02}"),
                    modality: "chat".into(),
                    node: "mac_local".into(),
                    model: "m".into(),
                    status: "succeeded".into(),
                    created_at: (base_ts + chrono::Duration::seconds(i * 10)).to_rfc3339(),
                    finished_at: Some(Utc::now().to_rfc3339()),
                    duration_ms: Some(500),
                    ttft_ms: Some(10 + i),
                    prompt_tokens: Some(20),
                    completion_tokens: Some(100 + i),
                    tok_per_sec: Some(40.0 + i as f64),
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: Some(0.5),
                    estimated_cu: None,
                    artifact_path: None,
                    summary: None,
                    error: None,
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await;
        }
        ledger
            .record_job(JobRecord {
                id: "non-stream".into(),
                modality: "chat".into(),
                node: "mac_local".into(),
                model: "m".into(),
                status: "succeeded".into(),
                created_at: Utc::now().to_rfc3339(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(400),
                ttft_ms: None,
                prompt_tokens: Some(10),
                completion_tokens: Some(50),
                tok_per_sec: Some(30.0),
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(0.4),
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;
        ledger
            .record_job(JobRecord {
                id: "img-1".into(),
                modality: "image".into(),
                node: "wsl_cuda".into(),
                model: "z-image".into(),
                status: "failed".into(),
                created_at: Utc::now().to_rfc3339(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(1000),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(1.0),
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: Some("oom".into()),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;

        ledger.shutdown().await;
        let charts = ledger.overview_charts().unwrap();
        let mac_points: Vec<_> = charts
            .memory_series
            .iter()
            .filter(|p| p.node == "mac_local")
            .collect();
        let wsl_points: Vec<_> = charts
            .memory_series
            .iter()
            .filter(|p| p.node == "wsl_cuda")
            .collect();
        assert_eq!(mac_points.len(), 60);
        assert_eq!(wsl_points.len(), 1);
        assert_eq!(wsl_points[0].used_gb, 8.0);
        assert_eq!(wsl_points[0].total_gb, 16.0);
        assert_eq!(wsl_points[0].gpu_util_pct, Some(72.0));
        // Chronological order for mac_points
        assert!(mac_points.first().unwrap().ts < mac_points.last().unwrap().ts);

        // Verify composite index idx_telemetry_node_id is installed and used by per-node query plan
        {
            let conn = Connection::open(&tmp).unwrap();
            let mut stmt = conn
                .prepare(
                    "EXPLAIN QUERY PLAN SELECT id, ts, node, mem_used_mb, mem_total_mb, gpu_util_pct
                     FROM telemetry_samples
                     WHERE node = 'mac_local'
                     ORDER BY id DESC
                     LIMIT 60",
                )
                .unwrap();
            let plan: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(3))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            assert!(
                plan.iter().any(|p| p.contains("idx_telemetry_node_id")),
                "expected idx_telemetry_node_id in query plan, got {plan:?}"
            );
        }

        // Only last 20 streaming LLM jobs (excluding non-stream with ttft_ms = None)
        assert_eq!(charts.llm_series.len(), 20);
        assert_eq!(charts.llm_series.first().unwrap().id, "stream-02");
        assert_eq!(charts.llm_series.last().unwrap().id, "stream-21");

        let chat_mod = charts
            .modality_counts
            .iter()
            .find(|m| m.modality == "chat")
            .unwrap();
        assert_eq!(chat_mod.total, 23);
        assert_eq!(chat_mod.succeeded, 23);
        let img_mod = charts
            .modality_counts
            .iter()
            .find(|m| m.modality == "image")
            .unwrap();
        assert_eq!(img_mod.total, 1);
        assert_eq!(img_mod.succeeded, 0);

        // Verify 72h telemetry pruning + WAL checkpoint directly
        let conn = Connection::open(&tmp).unwrap();
        let stale_ts = (Utc::now() - chrono::Duration::hours(80)).to_rfc3339();
        record_sample(
            &conn,
            &TelemetrySample {
                ts: stale_ts.clone(),
                node: "mac_local".into(),
                mem_used_mb: 1024.0,
                mem_total_mb: 65536.0,
                gpu_util_pct: None,
                temp_c: None,
                power_w: None,
            },
        )
        .unwrap();
        prune_telemetry_and_checkpoint(&conn).unwrap();
        let stale_remaining: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM telemetry_samples WHERE ts = ?1",
                params![stale_ts],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stale_remaining, 0);

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn reconciles_stale_running_jobs_on_reopen() {
        let tmp = std::env::temp_dir().join(format!("mira-reconcile-{}.db", uuid::Uuid::new_v4()));
        {
            let ledger = Ledger::open(&tmp).unwrap();
            ledger
                .record_job(JobRecord {
                    id: "stale-running".into(),
                    modality: "music".into(),
                    node: "mac_local".into(),
                    model: "ace-step".into(),
                    status: "running".into(),
                    created_at: Utc::now().to_rfc3339(),
                    finished_at: None,
                    duration_ms: None,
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
                    summary: None,
                    error: None,
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await;
            ledger
                .record_job(JobRecord {
                    id: "done-ok".into(),
                    modality: "image".into(),
                    node: "colab".into(),
                    model: "colab/minimax-h3-image".into(),
                    status: "succeeded".into(),
                    created_at: Utc::now().to_rfc3339(),
                    finished_at: Some(Utc::now().to_rfc3339()),
                    duration_ms: Some(1200),
                    ttft_ms: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    tok_per_sec: None,
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: Some(1.2),
                    estimated_cu: None,
                    artifact_path: None,
                    summary: None,
                    error: None,
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await;
            ledger.shutdown().await;
        }

        // Reopen ledger (simulates daemon restart)
        let reopened = Ledger::open(&tmp).unwrap();
        let jobs = reopened.list_jobs(10, None).unwrap();
        let stale = jobs.iter().find(|j| j.id == "stale-running").unwrap();
        assert_eq!(stale.status, "cancelled");
        assert!(stale.finished_at.is_some());
        assert_eq!(
            stale.error.as_deref(),
            Some("interrupted by daemon restart")
        );

        let ok = jobs.iter().find(|j| j.id == "done-ok").unwrap();
        assert_eq!(ok.status, "succeeded");
        assert!(ok.error.is_none());

        // Verify idx_workflows_job_id is installed and async read helpers work cleanly
        {
            let conn = Connection::open(&tmp).unwrap();
            let mut stmt = conn
                .prepare("EXPLAIN QUERY PLAN SELECT id FROM workflows WHERE job_id = 'job-1'")
                .unwrap();
            let plan: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(3))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            assert!(
                plan.iter().any(|p| p.contains("idx_workflows_job_id")),
                "expected idx_workflows_job_id in query plan, got {plan:?}"
            );
        }
        let async_jobs = reopened.list_jobs_async(10, None).await.unwrap();
        assert_eq!(async_jobs.len(), 2);
        let async_summary = reopened.summary_async().await.unwrap();
        assert_eq!(async_summary.total_jobs, 2);

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn workflow_history_reflects_fetch_recovery_and_job_deletion() {
        let tmp = std::env::temp_dir().join(format!("mira-del-lin-{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).unwrap();
        let now = Utc::now().to_rfc3339();
        ledger
            .record_job_commit(JobRecord {
                id: "wf-del-1".into(),
                modality: "workflow".into(),
                node: "wsl_cuda".into(),
                model: "test.py".into(),
                status: "failed".into(),
                created_at: now.clone(),
                finished_at: Some(now.clone()),
                duration_ms: Some(250),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(0.25),
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: None,
                delivery_state: Some("fetch_failed".into()),
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .unwrap();
        ledger
            .record_workflow(WorkflowRecord {
                id: "wfr-del-1".into(),
                job_id: "wf-del-1".into(),
                name: "test.py".into(),
                node: "wsl_cuda".into(),
                script_source: "print(1)".into(),
                args_json: "[]".into(),
                status: "failed".into(),
                created_at: now,
                duration_ms: Some(250),
                artifact_dir: None,
            })
            .await;

        // Fetch recovery updates the job without rerunning the original script.
        let mut recovered = ledger.get_job("wf-del-1").unwrap().unwrap();
        recovered.status = "succeeded".into();
        recovered.delivery_state = Some("local".into());
        ledger.record_job_commit(recovered).await.unwrap();
        let history = ledger.list_workflows(10).unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].status, "succeeded");
        assert_eq!(history[0].script_source, "print(1)");

        let mut standalone = history[0].clone();
        standalone.id = "wfr-legacy".into();
        standalone.job_id = "wf-legacy".into();
        standalone.status = "cancelled".into();
        ledger.record_workflow(standalone).await;

        // The acknowledged delete removes only the associated workflow.
        ledger.delete_job("wf-del-1").await;
        assert!(ledger.list_jobs(10, None).unwrap().is_empty());
        let remaining = ledger.list_workflows(10).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].job_id, "wf-legacy");
        assert_eq!(remaining[0].status, "cancelled");

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn shutdown_flushes_async_writes_and_summary_aggregates_accurately() {
        let tmp = std::env::temp_dir().join(format!("mira-flush-agg-{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).unwrap();
        let now = Utc::now();
        let old_ts = (now - chrono::Duration::hours(48)).to_rfc3339();
        let recent_ts = now.to_rfc3339();

        // Fire-and-forget writes that MUST be committed after shutdown().await
        ledger.record_job_async(JobRecord {
            id: "chat-old".into(),
            modality: "chat".into(),
            node: "mac_local".into(),
            model: "qwen".into(),
            status: "succeeded".into(),
            created_at: old_ts,
            finished_at: Some(recent_ts.clone()),
            duration_ms: Some(1000),
            ttft_ms: Some(100),
            prompt_tokens: Some(50),
            completion_tokens: Some(200),
            tok_per_sec: Some(100.0),
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(1.0),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        });
        ledger.record_job_async(JobRecord {
            id: "chat-new".into(),
            modality: "chat".into(),
            node: "mac_local".into(),
            model: "qwen".into(),
            status: "succeeded".into(),
            created_at: recent_ts.clone(),
            finished_at: Some(recent_ts.clone()),
            duration_ms: Some(2000),
            ttft_ms: Some(200),
            prompt_tokens: Some(80),
            completion_tokens: Some(300),
            tok_per_sec: Some(200.0),
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(2.0),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        });
        ledger.record_job_async(JobRecord {
            id: "img-fail".into(),
            modality: "image".into(),
            node: "wsl_cuda".into(),
            model: "z".into(),
            status: "failed".into(),
            created_at: recent_ts.clone(),
            finished_at: Some(recent_ts.clone()),
            duration_ms: Some(500),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(0.5),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: Some("oom".into()),
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        });
        ledger.record_telemetry_async(TelemetrySample {
            ts: recent_ts.clone(),
            node: "mac_local".into(),
            mem_used_mb: 16_384.0,
            mem_total_mb: 65_536.0,
            gpu_util_pct: Some(55.0),
            temp_c: None,
            power_w: None,
        });
        ledger.record_telemetry_async(TelemetrySample {
            ts: (now - chrono::Duration::hours(96)).to_rfc3339(),
            node: "mac_local".into(),
            mem_used_mb: 8_192.0,
            mem_total_mb: 65_536.0,
            gpu_util_pct: None,
            temp_c: None,
            power_w: None,
        });

        ledger.shutdown().await;

        let summary = ledger.summary().unwrap();
        assert_eq!(summary.total_jobs, 3);
        assert_eq!(summary.last_24h_jobs, 2);
        assert_eq!(summary.total_completion_tokens, 500);
        assert!((summary.total_gpu_seconds - 3.5).abs() < 1e-6);
        assert_eq!(summary.avg_tok_per_sec, Some(150.0));
        assert_eq!(summary.avg_ttft_ms, Some(150.0));

        let chat_mod = summary
            .by_modality
            .iter()
            .find(|m| m.modality == "chat")
            .unwrap();
        assert_eq!(chat_mod.total_jobs, 2);
        assert_eq!(chat_mod.succeeded_jobs, 2);
        assert_eq!(chat_mod.total_duration_ms, 3000);
        assert_eq!(chat_mod.total_completion_tokens, 500);

        let img_mod = summary
            .by_modality
            .iter()
            .find(|m| m.modality == "image")
            .unwrap();
        assert_eq!(img_mod.total_jobs, 1);
        assert_eq!(img_mod.succeeded_jobs, 0);

        // Verify retention prune deletes 96h-old telemetry while preserving fresh sample
        let conn = Connection::open(&tmp).unwrap();
        prune_telemetry_and_checkpoint(&conn).unwrap();
        let remaining: i64 = conn
            .query_row("SELECT COUNT(*) FROM telemetry_samples", [], |r| r.get(0))
            .unwrap();
        assert_eq!(remaining, 1);

        // Verify idx_jobs_status_modality covering index and single-lock overview_bundle parity with widget_stats
        {
            let mut stmt = conn
                .prepare(
                    "EXPLAIN QUERY PLAN SELECT modality, COUNT(*) FROM jobs
                     WHERE status = 'succeeded' AND modality IN ('image', 'video', 'music', 'tts', 'asr', 'voice')
                     GROUP BY modality",
                )
                .unwrap();
            let plan: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(3))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            assert!(
                plan.iter().any(|p| p.contains("idx_jobs_status_modality")),
                "expected idx_jobs_status_modality in query plan, got {plan:?}"
            );
        }
        let bundle = ledger.overview_bundle_async(15).await.unwrap();
        let wstats = ledger.widget_stats().unwrap();
        assert_eq!(bundle.summary.total_jobs, 3);
        assert_eq!(bundle.recent_jobs.len(), 3);
        assert_eq!(bundle.today.jobs, wstats.today_jobs);
        assert_eq!(bundle.today.tokens, wstats.today_tokens);
        assert_eq!(bundle.today.media_counts, wstats.media_counts);

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn overview_charts_aligns_nodes_to_unified_2h_window_and_preserves_peaks() {
        let tmp =
            std::env::temp_dir().join(format!("mira_charts_window_{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).expect("open ledger");
        let now = Utc::now();

        // Stale WSL samples from 24h ago must NOT pollute the 2h overview window
        for i in 0..10i64 {
            ledger.record_telemetry_async(TelemetrySample {
                ts: (now - chrono::Duration::hours(24) + chrono::Duration::minutes(i)).to_rfc3339(),
                node: "wsl_cuda".into(),
                mem_used_mb: 12_288.0,
                mem_total_mb: 16_384.0,
                gpu_util_pct: Some(85.0),
                temp_c: None,
                power_w: None,
            });
        }

        // Dense Mac samples over the last 2h (120 points, 1/min) including a sharp 112 GB spike
        for i in 0..120i64 {
            let mem_used_mb = if i == 47 {
                112.0 * 1024.0
            } else {
                (48.0 + (i % 10) as f64) * 1024.0
            };
            ledger.record_telemetry_async(TelemetrySample {
                ts: (now - chrono::Duration::minutes(119 - i)).to_rfc3339(),
                node: "mac_local".into(),
                mem_used_mb,
                mem_total_mb: 128.0 * 1024.0,
                gpu_util_pct: None,
                temp_c: None,
                power_w: None,
            });
        }

        // Recent WSL burst 45 minutes ago (6 samples) inside the 2h window
        for i in 0..6i64 {
            ledger.record_telemetry_async(TelemetrySample {
                ts: (now - chrono::Duration::minutes(45 - i)).to_rfc3339(),
                node: "wsl_cuda".into(),
                mem_used_mb: (4.0 + i as f64 * 2.3) * 1024.0,
                mem_total_mb: 16.0 * 1024.0,
                gpu_util_pct: Some(70.0),
                temp_c: None,
                power_w: None,
            });
        }

        ledger.shutdown().await;
        let charts = ledger.overview_charts().unwrap();

        let mac_points: Vec<_> = charts
            .memory_series
            .iter()
            .filter(|p| p.node == "mac_local")
            .collect();
        let wsl_points: Vec<_> = charts
            .memory_series
            .iter()
            .filter(|p| p.node == "wsl_cuda")
            .collect();

        // Downsampled cleanly to 60 points while preserving the 112 GB spike and chronological order
        assert_eq!(mac_points.len(), 60);
        assert!(
            mac_points.iter().any(|p| (p.used_gb - 112.0).abs() < 0.05),
            "expected peak-preserving downsampler to keep 112 GB spike"
        );
        for w in mac_points.windows(2) {
            assert!(w[0].ts < w[1].ts, "mac points must stay strictly ordered");
        }

        // Only the 6 recent WSL samples survive; the 10 stale 24h-old outliers are excluded
        assert_eq!(wsl_points.len(), 6);
        assert!(wsl_points[0].ts >= mac_points[0].ts);

        // Verify window query uses idx_telemetry_ts without full-table scans
        {
            let conn = Connection::open(&tmp).unwrap();
            let mut stmt = conn
                .prepare(
                    "EXPLAIN QUERY PLAN SELECT id, ts, node, mem_used_mb, mem_total_mb, gpu_util_pct
                     FROM telemetry_samples
                     WHERE ts >= '2026-01-01T00:00:00+00:00'
                     ORDER BY ts DESC
                     LIMIT 4000",
                )
                .unwrap();
            let plan: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(3))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            assert!(
                plan.iter().any(|p| p.contains("idx_telemetry_ts")),
                "expected idx_telemetry_ts in query plan, got {plan:?}"
            );
        }

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn get_job_and_get_job_async_fetch_single_record_or_none() {
        let tmp = std::env::temp_dir().join(format!("mira-ledger-get-{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).unwrap();
        ledger
            .record_job(JobRecord {
                id: "mus-lookup".into(),
                modality: "music".into(),
                node: "mac_local".into(),
                model: "music3".into(),
                status: "succeeded".into(),
                created_at: Utc::now().to_rfc3339(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(900),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(0.9),
                estimated_cu: None,
                artifact_path: Some("/api/artifacts/mus-lookup/music.wav".into()),
                summary: Some("mac-mlx".into()),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;
        ledger.shutdown().await;

        let found = ledger.get_job("mus-lookup").unwrap().unwrap();
        assert_eq!(found.modality, "music");
        assert_eq!(
            found.artifact_path.as_deref(),
            Some("/api/artifacts/mus-lookup/music.wav")
        );
        let found_async = ledger
            .get_job_async("mus-lookup".to_string())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(found_async.id, "mus-lookup");
        assert!(
            ledger
                .get_job_async("does-not-exist".to_string())
                .await
                .unwrap()
                .is_none()
        );

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn record_job_commit_is_durable_before_returning() {
        let tmp = std::env::temp_dir().join(format!("mira-commit-{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).unwrap();
        let now = Utc::now().to_rfc3339();
        ledger
            .record_job_commit(JobRecord {
                id: "img-commit-1".into(),
                modality: "image".into(),
                node: "wsl_cuda".into(),
                model: "flux".into(),
                status: "succeeded".into(),
                created_at: now.clone(),
                finished_at: Some(now),
                duration_ms: Some(1234),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(1.2),
                estimated_cu: None,
                artifact_path: Some("/api/artifacts/img-commit-1/output.png".into()),
                summary: Some("warm-wsl".into()),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .expect("commit must succeed");

        // Must be immediately readable without shutdown() or sleep
        let row = ledger
            .get_job("img-commit-1")
            .unwrap()
            .expect("committed job must be immediately visible");
        assert_eq!(row.status, "succeeded");
        assert_eq!(
            row.artifact_path.as_deref(),
            Some("/api/artifacts/img-commit-1/output.png")
        );

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn reconcile_interrupted_jobs_handles_cancelling_and_preserves_artifacts() {
        let tmp = std::env::temp_dir().join(format!("mira-reconcile-{}.db", uuid::Uuid::new_v4()));
        {
            let ledger = Ledger::open(&tmp).unwrap();
            let now = Utc::now().to_rfc3339();
            for (id, status, art) in [
                ("j-run", "running", None),
                ("j-q", "queued", None),
                (
                    "j-canc",
                    "cancelling",
                    Some("/api/artifacts/j-canc/partial.png"),
                ),
                ("j-ok", "succeeded", Some("/api/artifacts/j-ok/out.png")),
            ] {
                ledger
                    .record_job_commit(JobRecord {
                        id: id.into(),
                        modality: "image".into(),
                        node: "mac_local".into(),
                        model: "m".into(),
                        status: status.into(),
                        created_at: now.clone(),
                        finished_at: if status == "succeeded" {
                            Some(now.clone())
                        } else {
                            None
                        },
                        duration_ms: None,
                        ttft_ms: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        tok_per_sec: None,
                        rtf: None,
                        peak_vram_mb: None,
                        avg_power_w: None,
                        gpu_seconds: None,
                        estimated_cu: None,
                        artifact_path: art.map(ToString::to_string),
                        summary: None,
                        error: None,
                        delivery_state: None,
                        remote_handle: None,
                        request_mode: None,
                        queue_load_ms: None,
                        first_visible_ms: None,
                        output_chars: None,
                    })
                    .await
                    .unwrap();
            }
            let contender = Ledger::open(&tmp);
            let live = ledger.get_job("j-run").unwrap().unwrap();
            assert_eq!(live.status, "running");
            assert!(live.finished_at.is_none() && live.error.is_none());
            let err = contender
                .err()
                .expect("only one gateway may own the ledger");
            assert!(err.to_string().contains("another Mira gateway"));
            ledger.shutdown().await;
        }

        // Reopen simulates daemon restart
        let reopened = Ledger::open(&tmp).unwrap();
        for id in ["j-run", "j-q", "j-canc"] {
            let row = reopened.get_job(id).unwrap().unwrap();
            assert_eq!(row.status, "cancelled", "{id} must reconcile to cancelled");
            assert!(row.finished_at.is_some());
            assert_eq!(row.error.as_deref(), Some("interrupted by daemon restart"));
        }
        assert_eq!(
            reopened
                .get_job("j-canc")
                .unwrap()
                .unwrap()
                .artifact_path
                .as_deref(),
            Some("/api/artifacts/j-canc/partial.png"),
            "reconcile must preserve any existing artifact_path"
        );
        let ok = reopened.get_job("j-ok").unwrap().unwrap();
        assert_eq!(ok.status, "succeeded");
        assert_eq!(
            ok.artifact_path.as_deref(),
            Some("/api/artifacts/j-ok/out.png")
        );

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn migrates_legacy_20_column_jobs_table_idempotently() {
        let tmp = std::env::temp_dir().join(format!("mira-legacy-mig-{}.db", uuid::Uuid::new_v4()));
        // Create an authentic legacy 20-column `jobs` schema with an existing row
        {
            let conn = Connection::open(&tmp).unwrap();
            conn.execute_batch(
                "CREATE TABLE jobs (
                    id TEXT PRIMARY KEY,
                    modality TEXT NOT NULL,
                    node TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_ms INTEGER,
                    ttft_ms INTEGER,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    tok_per_sec REAL,
                    rtf REAL,
                    peak_vram_mb REAL,
                    avg_power_w REAL,
                    gpu_seconds REAL,
                    estimated_cu REAL,
                    artifact_path TEXT,
                    summary TEXT,
                    error TEXT
                );
                INSERT INTO jobs (id, modality, node, model, status, created_at, artifact_path)
                VALUES ('legacy-1', 'image', 'wsl_cuda', 'flux', 'succeeded', '2026-01-01T00:00:00Z', '/api/artifacts/legacy-1/output.png');",
            )
            .unwrap();
        }

        // First open migrates the table and preserves existing rows with NULL delivery_state/remote_handle
        let ledger1 = Ledger::open(&tmp).expect("first open should migrate 20-column schema");
        let legacy = ledger1.get_job("legacy-1").unwrap().unwrap();
        assert_eq!(legacy.status, "succeeded");
        assert_eq!(legacy.delivery_state, None);
        assert_eq!(legacy.remote_handle, None);
        assert!(!legacy.is_fetch_retryable());

        // Write a fetch_failed row with structured RemoteFetchHandle
        let handle = RemoteFetchHandle::WslTmp {
            node_id: "wsl_cuda".into(),
            job_id: "img-fetch1".into(),
        };
        let handle_json = handle.to_json_string().unwrap();
        ledger1
            .record_job_commit(JobRecord {
                id: "img-fetch1".into(),
                modality: "image".into(),
                node: "wsl_cuda".into(),
                model: "flux".into(),
                status: "failed".into(),
                created_at: Utc::now().to_rfc3339(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(4200),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: Some(9000.0),
                avg_power_w: Some(180.0),
                gpu_seconds: Some(4.2),
                estimated_cu: None,
                artifact_path: None,
                summary: Some("warm-wsl".into()),
                error: Some("artwork generated, remote fetch failed: ssh reset".into()),
                delivery_state: Some("fetch_failed".into()),
                remote_handle: Some(handle_json.clone()),
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .unwrap();
        ledger1.shutdown().await;
        drop(ledger1);

        // Second open must be idempotent and keep both legacy and migrated rows intact
        let ledger2 = Ledger::open(&tmp).expect("second open must be idempotent");
        let fetched = ledger2.get_job("img-fetch1").unwrap().unwrap();
        assert_eq!(fetched.delivery_state.as_deref(), Some("fetch_failed"));
        assert_eq!(fetched.remote_handle.as_deref(), Some(handle_json.as_str()));
        assert!(fetched.is_fetch_retryable());
        let listed = ledger2.list_jobs(10, None).unwrap();
        assert_eq!(listed.len(), 2);

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[test]
    fn remote_fetch_handle_validation_rejects_traversal_and_shell_injection() {
        assert!(
            RemoteFetchHandle::WslTmp {
                node_id: "wsl_cuda".into(),
                job_id: "img-1234abcd".into(),
            }
            .validate()
            .is_ok()
        );
        for bad_id in ["../etc", "a/b", "job;rm -rf /", "job$(id)", "", "a..b"] {
            assert!(
                RemoteFetchHandle::WslTmp {
                    node_id: "wsl_cuda".into(),
                    job_id: bad_id.into(),
                }
                .validate()
                .is_err(),
                "expected WslTmp job_id '{bad_id}' to be rejected"
            );
        }
        assert!(
            RemoteFetchHandle::ColabComfy {
                node_id: "colab".into(),
                prompt_id: "p-1".into(),
                filename: "out_00001.png".into(),
                subfolder: "mira".into(),
                file_type: "output".into(),
            }
            .validate()
            .is_ok()
        );
        assert!(
            RemoteFetchHandle::ColabComfy {
                node_id: "colab".into(),
                prompt_id: "p-1".into(),
                filename: "../secret.png".into(),
                subfolder: "".into(),
                file_type: "output".into(),
            }
            .validate()
            .is_err()
        );
        assert!(
            RemoteFetchHandle::ColabComfy {
                node_id: "colab".into(),
                prompt_id: "p-1".into(),
                filename: "out.png".into(),
                subfolder: "/etc".into(),
                file_type: "output".into(),
            }
            .validate()
            .is_err()
        );
    }

    #[tokio::test]
    async fn migrates_22_column_db_to_26_columns_and_persists_new_fields() {
        let tmp =
            std::env::temp_dir().join(format!("mira-mig22-to-26-{}.db", uuid::Uuid::new_v4()));
        {
            let conn = Connection::open(&tmp).unwrap();
            conn.execute_batch(
                "CREATE TABLE jobs (
                    id TEXT PRIMARY KEY,
                    modality TEXT NOT NULL,
                    node TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_ms INTEGER,
                    ttft_ms INTEGER,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    tok_per_sec REAL,
                    rtf REAL,
                    peak_vram_mb REAL,
                    avg_power_w REAL,
                    gpu_seconds REAL,
                    estimated_cu REAL,
                    artifact_path TEXT,
                    summary TEXT,
                    error TEXT,
                    delivery_state TEXT,
                    remote_handle TEXT
                );
                INSERT INTO jobs (id, modality, node, model, status, created_at, completion_tokens)
                VALUES ('legacy-tts', 'tts', 'mac_local', 'qwen3-tts', 'succeeded', '2026-06-01T10:00:00+00:00', 120);",
            )
            .unwrap();
        }

        let ledger = Ledger::open(&tmp).expect("open should migrate 22-column DB to 26 columns");
        {
            let conn = Connection::open(&tmp).unwrap();
            let mut stmt = conn.prepare("PRAGMA table_info(jobs)").unwrap();
            let cols: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            assert_eq!(cols.len(), 26, "migrated jobs table must have 26 columns");
            for expected in [
                "request_mode",
                "queue_load_ms",
                "first_visible_ms",
                "output_chars",
            ] {
                assert!(
                    cols.iter().any(|c| c == expected),
                    "missing column {expected}"
                );
            }
        }

        let legacy_tts = ledger.get_job("legacy-tts").unwrap().unwrap();
        assert_eq!(legacy_tts.request_mode, None);
        assert_eq!(legacy_tts.queue_load_ms, None);
        assert_eq!(legacy_tts.first_visible_ms, None);
        assert_eq!(legacy_tts.output_chars, None);

        // Insert a 26-col chat record and a new-format tts record
        let now = Utc::now().to_rfc3339();
        ledger
            .record_job_commit(JobRecord {
                id: "chat-split".into(),
                modality: "chat".into(),
                node: "mac_local".into(),
                model: "qwen".into(),
                status: "succeeded".into(),
                created_at: now.clone(),
                finished_at: Some(now.clone()),
                duration_ms: Some(1500),
                ttft_ms: Some(120),
                prompt_tokens: Some(40),
                completion_tokens: Some(80),
                tok_per_sec: Some(90.0),
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(1.0),
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: Some("stream".into()),
                queue_load_ms: Some(450),
                first_visible_ms: Some(210),
                output_chars: None,
            })
            .await
            .unwrap();
        ledger
            .record_job_commit(JobRecord {
                id: "tts-new".into(),
                modality: "tts".into(),
                node: "mac_local".into(),
                model: "qwen3-tts".into(),
                status: "succeeded".into(),
                created_at: now.clone(),
                finished_at: Some(now),
                duration_ms: Some(800),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: Some(0.4),
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(0.8),
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: Some(55),
            })
            .await
            .unwrap();
        ledger.shutdown().await;

        let chat = ledger.get_job("chat-split").unwrap().unwrap();
        assert_eq!(chat.request_mode.as_deref(), Some("stream"));
        assert_eq!(chat.queue_load_ms, Some(450));
        assert_eq!(chat.first_visible_ms, Some(210));
        assert_eq!(chat.output_chars, None);

        let tts = ledger.get_job("tts-new").unwrap().unwrap();
        assert_eq!(tts.completion_tokens, None);
        assert_eq!(tts.output_chars, Some(55));

        // Legacy TTS row (120 in completion_tokens) MUST NOT pollute total_completion_tokens
        // and MUST be aggregated into total_voice_chars alongside new TTS row (55)!
        let summary = ledger.summary().unwrap();
        assert_eq!(summary.total_completion_tokens, 80);
        assert_eq!(summary.total_voice_chars, Some(175));
        assert_eq!(summary.today_voice_chars, Some(55));
        let tts_mod = summary
            .by_modality
            .iter()
            .find(|m| m.modality == "tts")
            .unwrap();
        assert_eq!(tts_mod.total_completion_tokens, 0);

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[test]
    fn overview_keeps_local_and_rolling_windows_independent_after_retry() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        // At 23:30 in New York on the autumn clock change, local midnight
        // precedes the start of the rolling 24-hour window by 30 minutes.
        let midnight = "2026-11-01T04:00:00+00:00";
        let rolling = "2026-11-01T04:30:00+00:00";
        let (empty, today) = query_summary_with_cutoffs(&conn, rolling, midnight).unwrap();
        assert_eq!(empty.avg_tok_per_sec, None);
        assert_eq!(empty.avg_ttft_ms, None);
        assert_eq!(today.jobs, 0);
        conn.execute_batch(
            "INSERT INTO jobs (id, node, model, modality, status, created_at,
                               completion_tokens, output_chars, tok_per_sec, ttft_ms)
             VALUES ('a', 'n', 'm', 'chat', 'cancelled', '2026-11-01T04:00:00+00:00', 5, NULL, 0, 0),
                    ('b', 'n', 'm', 'chat', 'succeeded', '2026-11-01T04:30:00+00:00', 7, NULL, 8, 12),
                    ('c', 'n', 'm', 'voice', 'cancelled', '2026-11-01T04:31:00+00:00', 99, 0, NULL, NULL),
                    ('d', 'n', 'm', 'image', 'failed', '2026-11-01T04:10:00+00:00', NULL, NULL, NULL, NULL)",
        ).unwrap();
        let mut retry = query_get_job(&conn, "d").unwrap().unwrap();
        retry.status = "succeeded".into();
        retry.created_at = "2026-11-01T04:40:00+00:00".into();
        upsert_job(&conn, &retry).unwrap();

        let (summary, today) = query_summary_with_cutoffs(&conn, rolling, midnight).unwrap();
        assert_eq!(summary.total_jobs, 4);
        assert_eq!(summary.last_24h_jobs, 2);
        assert_eq!(summary.last_24h_tokens, Some(7));
        assert_eq!(
            summary.last_24h_media_counts,
            Some(WidgetMediaCounts::default())
        );
        assert_eq!(summary.today_voice_chars, Some(0));
        assert_eq!(summary.avg_tok_per_sec, Some(8.0));
        assert_eq!(summary.avg_ttft_ms, Some(12.0));
        assert_eq!(summary.by_modality[0].avg_tok_per_sec, Some(4.0));
        assert_eq!((today.jobs, today.tokens), (4, 12));
        assert_eq!(today.media_counts.image, 1);
        assert_eq!(today.media_counts.voice, 0);
        assert_eq!(today, query_today_stats_since(&conn, midnight).unwrap());
    }

    #[tokio::test]
    async fn cross_midnight_windows_and_voice_token_separation_are_exact() {
        let tmp = std::env::temp_dir().join(format!("mira-windows-{}.db", uuid::Uuid::new_v4()));
        let ledger = Ledger::open(&tmp).unwrap();

        let mk = |id: &str,
                  modality: &str,
                  status: &str,
                  ts: &str,
                  completion_tokens: Option<i64>,
                  output_chars: Option<i64>| JobRecord {
            id: id.into(),
            modality: modality.into(),
            node: "mac_local".into(),
            model: "m".into(),
            status: status.into(),
            created_at: ts.into(),
            finished_at: Some(ts.into()),
            duration_ms: Some(100),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(0.1),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars,
        };

        // Synthetic boundary:
        //   today_start = 2026-06-15T00:00:00+00:00
        //   cutoff_24h  = 2026-06-14T12:00:00+00:00
        // 1) Older than 24h (all_time only): image + chat(1000) + legacy asr(completion_tokens=300)
        // 2) Yesterday but within 24h (last_24h + all_time, NOT today): video + vision(250) + tts(output_chars=90)
        // 3) Today (today + last_24h + all_time): image + music + chat(100) + tts(output_chars=40) + legacy tts(completion_tokens=25) + failed image
        for rec in [
            mk(
                "old-img",
                "image",
                "succeeded",
                "2026-06-10T08:00:00+00:00",
                None,
                None,
            ),
            mk(
                "old-chat",
                "chat",
                "succeeded",
                "2026-06-10T09:00:00+00:00",
                Some(1000),
                None,
            ),
            mk(
                "old-asr-legacy",
                "asr",
                "succeeded",
                "2026-06-10T10:00:00+00:00",
                Some(300),
                None,
            ),
            mk(
                "yest-vid",
                "video",
                "succeeded",
                "2026-06-14T23:59:59+00:00",
                None,
                None,
            ),
            mk(
                "yest-vis",
                "vision",
                "succeeded",
                "2026-06-14T23:59:59+00:00",
                Some(250),
                None,
            ),
            mk(
                "yest-tts",
                "tts",
                "succeeded",
                "2026-06-14T18:00:00+00:00",
                None,
                Some(90),
            ),
            mk(
                "today-img",
                "image",
                "succeeded",
                "2026-06-15T00:00:00+00:00",
                None,
                None,
            ),
            mk(
                "today-mus",
                "music",
                "succeeded",
                "2026-06-15T01:00:00+00:00",
                None,
                None,
            ),
            mk(
                "today-chat",
                "chat",
                "succeeded",
                "2026-06-15T02:00:00+00:00",
                Some(100),
                None,
            ),
            mk(
                "today-tts",
                "tts",
                "succeeded",
                "2026-06-15T03:00:00+00:00",
                None,
                Some(40),
            ),
            mk(
                "today-tts-legacy",
                "tts",
                "succeeded",
                "2026-06-15T04:00:00+00:00",
                Some(25),
                None,
            ),
            mk(
                "today-img-fail",
                "image",
                "failed",
                "2026-06-15T05:00:00+00:00",
                None,
                None,
            ),
        ] {
            ledger.record_job_commit(rec).await.unwrap();
        }
        ledger.shutdown().await;

        let conn = Connection::open(&tmp).unwrap();
        let today = query_today_stats_since(&conn, "2026-06-15T00:00:00+00:00").unwrap();
        assert_eq!(today.window.as_deref(), Some("local_today"));
        assert_eq!(
            today.jobs, 6,
            "today should count all 6 jobs created >= midnight"
        );
        assert_eq!(
            today.tokens, 100,
            "today.tokens must include only chat/vision tokens and exclude legacy tts completion_tokens"
        );
        assert_eq!(
            today.media_counts,
            WidgetMediaCounts {
                image: 1,
                video: 0,
                music: 1,
                voice: 2,
            }
        );
        assert_eq!(
            today.all_time_media_counts,
            Some(WidgetMediaCounts {
                image: 2,
                video: 1,
                music: 1,
                voice: 4,
            })
        );

        let (summary, bundle_today) = query_summary_with_cutoffs(
            &conn,
            "2026-06-14T12:00:00+00:00",
            "2026-06-15T00:00:00+00:00",
        )
        .unwrap();
        assert_eq!(bundle_today, today);
        assert_eq!(summary.total_jobs, 12);
        assert_eq!(summary.last_24h_jobs, 9);
        assert_eq!(summary.total_completion_tokens, 1350); // 1000 + 250 + 100 (voice excluded!)
        assert_eq!(summary.last_24h_tokens, Some(350)); // 250 + 100 (voice excluded!)
        assert_eq!(
            summary.last_24h_media_counts,
            Some(WidgetMediaCounts {
                image: 1,
                video: 1,
                music: 1,
                voice: 3,
            })
        );
        assert_eq!(
            summary.all_time_media_counts,
            Some(WidgetMediaCounts {
                image: 2,
                video: 1,
                music: 1,
                voice: 4,
            })
        );
        assert_eq!(summary.total_voice_chars, Some(455)); // 300 + 90 + 40 + 25
        assert_eq!(summary.today_voice_chars, Some(65)); // 40 + 25

        // Verify list_jobs_filtered applies status inside SQL before LIMIT
        let succeeded_images = ledger
            .list_jobs_filtered(10, Some("image"), Some("succeeded"))
            .unwrap();
        assert_eq!(succeeded_images.len(), 2);
        assert!(succeeded_images.iter().all(|j| j.status == "succeeded"));

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }

    #[tokio::test]
    async fn chat_sessions_crud_ordering_search_and_idempotent_import() {
        let tmp = std::env::temp_dir().join(format!(
            "mira_ledger_chat_sessions_{}.db",
            uuid::Uuid::new_v4()
        ));
        let ledger = Ledger::open(&tmp).unwrap();

        let s1 = ChatSessionRecord {
            id: "s_alpha".to_string(),
            title: "Rust async review".to_string(),
            model_id: "incoai/Qwen4-35B-A3B-Splash".to_string(),
            compare_model_id: String::new(),
            pinned: false,
            turns_json: r#"[{"role":"user","text":"Explain Tokio select"}]"#.to_string(),
            turn_count: 1,
            preview: "Explain Tokio select".to_string(),
            created_at_ms: 1_000,
            updated_at_ms: 1_000,
        };
        let s2 = ChatSessionRecord {
            id: "s_beta".to_string(),
            title: "Glimmer benchmark".to_string(),
            model_id: "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K".to_string(),
            compare_model_id: String::new(),
            pinned: false,
            turns_json: r#"[{"role":"user","text":"Compare TTFT and decode"}]"#.to_string(),
            turn_count: 1,
            preview: "Compare TTFT and decode".to_string(),
            created_at_ms: 2_000,
            updated_at_ms: 2_000,
        };
        assert!(ledger.save_chat_session(s1.clone(), None).await.unwrap());
        assert!(ledger.save_chat_session(s2.clone(), None).await.unwrap());

        let listed = ledger.list_chat_sessions(50, None).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, "s_beta");
        assert_eq!(listed[1].id, "s_alpha");

        // Pin older session (without CAS version) -> moves to top
        assert!(
            ledger
                .patch_chat_session_meta(
                    "s_alpha".into(),
                    ChatSessionMetaPatch {
                        expected_updated_at_ms: None,
                        updated_at_ms: 1100,
                        title: Some("Pinned Rust review".to_string()),
                        pinned: Some(true),
                        ..Default::default()
                    }
                )
                .await
                .unwrap()
        );
        // Optional CAS check rejects stale expected_updated_at_ms
        assert!(
            !ledger
                .patch_chat_session_meta(
                    "s_alpha".into(),
                    ChatSessionMetaPatch {
                        expected_updated_at_ms: Some(1000),
                        updated_at_ms: 1200,
                        title: Some("Stale".to_string()),
                        ..Default::default()
                    }
                )
                .await
                .unwrap()
        );
        // Last-write-wins save preserves created_at_ms on existing session
        let mut s2_updated = s2.clone();
        s2_updated.title = "Glimmer benchmark v2".to_string();
        s2_updated.created_at_ms = 9_999;
        s2_updated.updated_at_ms = 2_100;
        assert!(ledger.save_chat_session(s2_updated, None).await.unwrap());
        let saved_beta = ledger.get_chat_session("s_beta").unwrap().unwrap();
        assert_eq!(saved_beta.title, "Glimmer benchmark v2");
        assert_eq!(saved_beta.created_at_ms, 2_000);
        assert_eq!(saved_beta.updated_at_ms, 2_100);
        let listed = ledger.list_chat_sessions(50, None).unwrap();
        assert_eq!(listed[0].id, "s_alpha");
        assert!(listed[0].pinned);
        assert_eq!(listed[0].title, "Pinned Rust review");

        // Search matches title/preview/model_id AND deep turns_json message body (ignoring base64 thumb noise)
        let hits = ledger.list_chat_sessions(50, Some("Glimmer")).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "s_beta");

        let s_deep = ChatSessionRecord {
            id: "s_deep".to_string(),
            title: "Networking notes".to_string(),
            model_id: "incoai/Qwen4-35B-A3B-Splash".to_string(),
            compare_model_id: String::new(),
            pinned: false,
            turns_json: r#"[{"role":"user","text":"Configure WireGuard MTU 1380 for Tailscale tunnel","thumb":"data:image/jpeg;base64,ZXlKaGJHY2lPaUpJVXpJMU5pSXNJblI1Y0NJNklrcFhWQ0o5"},{"role":"assistant","text":"Done, tunnel is stable!"}]"#.to_string(),
            turn_count: 2,
            preview: "Done, tunnel is stable!".to_string(),
            created_at_ms: 1_500,
            updated_at_ms: 1_500,
        };
        assert!(ledger.save_chat_session(s_deep, None).await.unwrap());

        let deep_hits = ledger.list_chat_sessions(50, Some("wireguard")).unwrap();
        assert_eq!(deep_hits.len(), 1);
        assert_eq!(deep_hits[0].id, "s_deep");
        assert!(deep_hits[0].preview.contains("WireGuard MTU 1380"));
        assert!(
            deep_hits[0]
                .match_snippet
                .as_deref()
                .is_some_and(|s| s.contains("WireGuard MTU 1380"))
        );

        // Base64 thumb substring must NOT trigger false-positive full-text hit
        let thumb_false_hits = ledger
            .list_chat_sessions(50, Some("ZXlKaGJHY2lPaUpJ"))
            .unwrap();
        assert!(thumb_false_hits.is_empty());
        assert!(
            ledger
                .delete_chat_session("s_deep".into(), None)
                .await
                .unwrap()
        );

        // Idempotent import must NOT overwrite existing s_alpha, but must insert s_gamma
        let mut stale_alpha = s1.clone();
        stale_alpha.title = "STALE TITLE".to_string();
        let s3 = ChatSessionRecord {
            id: "s_gamma".to_string(),
            title: "Migrated session".to_string(),
            model_id: "incoai/Qwen4-35B-A3B-Splash".to_string(),
            compare_model_id: String::new(),
            pinned: false,
            turns_json: "[]".to_string(),
            turn_count: 0,
            preview: String::new(),
            created_at_ms: 500,
            updated_at_ms: 500,
        };
        let imported = ledger
            .import_chat_sessions_if_missing(vec![stale_alpha, s3])
            .await
            .unwrap();
        assert_eq!(imported, 1);
        assert_eq!(
            ledger.get_chat_session("s_alpha").unwrap().unwrap().title,
            "Pinned Rust review"
        );
        assert!(ledger.get_chat_session("s_gamma").unwrap().is_some());

        // Delete removes row cleanly (both conditional and unconditional)
        assert!(
            !ledger
                .delete_chat_session("s_beta".into(), Some(2000))
                .await
                .unwrap()
        );
        assert!(
            ledger
                .delete_chat_session("s_beta".into(), None)
                .await
                .unwrap()
        );
        assert!(
            !ledger
                .delete_chat_session("s_beta".into(), None)
                .await
                .unwrap()
        );
        assert!(ledger.get_chat_session("s_beta").unwrap().is_none());
        ledger.shutdown().await;
        drop(ledger);
        let reopened = Ledger::open(&tmp).unwrap();
        let saved = reopened.get_chat_session("s_alpha").unwrap().unwrap();
        assert_eq!(saved.turns_json, s1.turns_json);
        assert_eq!(saved.title, "Pinned Rust review");
        assert!(saved.pinned);
        assert!(reopened.get_chat_session("s_beta").unwrap().is_none());
        drop(reopened);

        let _ = std::fs::remove_file(tmp.with_added_extension("lock"));
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp.with_extension("db-shm"));
    }
}
