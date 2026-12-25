use std::fmt;
use std::fs;
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures_util::StreamExt;
use mira::config::{MiraConfig, expand_tilde};
use serde::Deserialize;
use tokio::io::AsyncWriteExt;

pub const EXIT_GENERAL: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_UNREACHABLE: i32 = 3;
pub const EXIT_AUTH_FAILED: i32 = 4;

#[derive(Debug)]
pub enum CliError {
    General(String),
    Usage(String),
    Unreachable { base: String, detail: String },
    AuthFailed { status: u16, detail: String },
}

impl CliError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::General(_) => EXIT_GENERAL,
            Self::Usage(_) => EXIT_USAGE,
            Self::Unreachable { .. } => EXIT_UNREACHABLE,
            Self::AuthFailed { .. } => EXIT_AUTH_FAILED,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::General(_) => "error",
            Self::Usage(_) => "usage",
            Self::Unreachable { .. } => "daemon_unreachable",
            Self::AuthFailed { .. } => "auth_failed",
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::General(msg) => write!(f, "{msg}"),
            Self::Usage(msg) => write!(f, "{msg}"),
            Self::Unreachable { base, detail } => {
                write!(f, "failed to reach Mira daemon at {base}: {detail}")
            }
            Self::AuthFailed { status, detail } => {
                write!(f, "Mira authentication failed (HTTP {status}): {detail}")
            }
        }
    }
}

impl std::error::Error for CliError {}

pub fn exit_code_and_kind(err: &anyhow::Error) -> (i32, &'static str) {
    if let Some(cli_err) = err.downcast_ref::<CliError>() {
        return (cli_err.exit_code(), cli_err.kind());
    }
    (EXIT_GENERAL, "error")
}

#[derive(Debug, Clone)]
pub struct CliContext {
    pub config_path: PathBuf,
    pub host_override: Option<String>,
    pub port_override: Option<u16>,
    pub json: bool,
    pub no_autostart: bool,
}

impl CliContext {
    pub fn load_config(&self) -> Result<MiraConfig> {
        let mut cfg = MiraConfig::load_or_default(&self.config_path)?;
        if let Some(ref host) = self.host_override {
            cfg.server.host = host.clone();
        }
        if let Some(port) = self.port_override {
            cfg.server.port = port;
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone)]
pub struct DaemonClient {
    pub base_url: String,
    pub api_key: String,
    pub cfg: MiraConfig,
    pub http: reqwest::Client,
    config_path: Option<PathBuf>,
    host_override: Option<String>,
    port_override: Option<u16>,
    autostart_enabled: bool,
    autostart_attempted: Arc<AtomicBool>,
}

pub fn is_loopback_base_url(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = rest.split('/').next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

pub fn should_attempt_autostart(
    base_url: &str,
    no_autostart_flag: bool,
    env_no_autostart: Option<&str>,
) -> bool {
    if no_autostart_flag || !is_loopback_base_url(base_url) {
        return false;
    }
    if let Some(val) = env_no_autostart {
        let norm = val.trim().to_ascii_lowercase();
        if matches!(norm.as_str(), "1" | "true" | "yes" | "on") {
            return false;
        }
    }
    true
}

#[cfg(target_os = "macos")]
fn try_kickstart_macos_launch_agent() -> bool {
    let uid = unsafe { libc::geteuid() };
    let target = format!("gui/{uid}/local.mira.gateway");
    Command::new("/bin/launchctl")
        .args(["kickstart", &target])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn spawn_detached_local_serve(
    config_path: Option<&Path>,
    host_override: Option<&str>,
    port_override: Option<u16>,
    data_dir: &str,
) -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    let mut cmd = Command::new(exe);
    if let Some(cfg_path) = config_path {
        cmd.arg("--config").arg(cfg_path);
    }
    if let Some(host) = host_override {
        cmd.arg("--host").arg(host);
    }
    if let Some(port) = port_override {
        cmd.arg("--port").arg(port.to_string());
    }
    let logs_dir = expand_tilde(data_dir).join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    let log_path = logs_dir.join("autostart.log");
    let (stdout_cfg, stderr_cfg) = match fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        Ok(file) => match file.try_clone() {
            Ok(file_err) => (Stdio::from(file), Stdio::from(file_err)),
            Err(_) => (Stdio::from(file), Stdio::null()),
        },
        Err(_) => (Stdio::null(), Stdio::null()),
    };
    cmd.arg("serve")
        .stdin(Stdio::null())
        .stdout(stdout_cfg)
        .stderr(stderr_cfg);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn().is_ok()
}

#[derive(Debug, Clone)]
pub enum JobStreamUpdate {
    Progress {
        status: String,
        pct: Option<f64>,
        step_info: String,
    },
    Log(String),
}

#[derive(Debug, Deserialize)]
struct SseJobEvent {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    data: Option<serde_json::Value>,
}

impl DaemonClient {
    pub fn from_context(ctx: &CliContext) -> Result<Self> {
        let cfg = ctx.load_config()?;
        let base_url = format!("http://{}:{}", cfg.server.host, cfg.server.port);
        let api_key = cfg.server.api_key.clone();
        let env_no_autostart = std::env::var("MIRA_NO_AUTOSTART").ok();
        let mut client = Self::new(base_url, api_key, cfg)?;
        client.config_path = Some(ctx.config_path.clone());
        client.host_override = ctx.host_override.clone();
        client.port_override = ctx.port_override;
        client.autostart_enabled = should_attempt_autostart(
            &client.base_url,
            ctx.no_autostart,
            env_no_autostart.as_deref(),
        );
        Ok(client)
    }

    pub fn new(base_url: String, api_key: String, cfg: MiraConfig) -> Result<Self> {
        let http = reqwest::Client::builder().no_proxy().build()?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            cfg,
            http,
            config_path: None,
            host_override: None,
            port_override: None,
            autostart_enabled: false,
            autostart_attempted: Arc::new(AtomicBool::new(false)),
        })
    }

    async fn poll_health_up_to(&self, max_wait: Duration) -> bool {
        let deadline = Instant::now() + max_wait;
        let health_url = self.url("/health");
        while Instant::now() < deadline {
            if let Ok(resp) = self
                .http
                .get(&health_url)
                .timeout(Duration::from_millis(350))
                .send()
                .await
                && resp.status().is_success()
            {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        false
    }

    /// If loopback auto-wake is enabled and has not been attempted yet for this client,
    /// try once to wake the local gateway and poll `/health` for up to 3s.
    pub(crate) async fn try_wake_if_unreachable(&self, err: &reqwest::Error) -> bool {
        if cfg!(test) || !err.is_connect() || !self.autostart_enabled {
            return false;
        }
        if self.autostart_attempted.swap(true, Ordering::SeqCst) {
            return false;
        }
        #[cfg(target_os = "macos")]
        {
            if try_kickstart_macos_launch_agent()
                && self.poll_health_up_to(Duration::from_secs(3)).await
            {
                return true;
            }
        }
        if spawn_detached_local_serve(
            self.config_path.as_deref(),
            self.host_override.as_deref(),
            self.port_override,
            &self.cfg.storage.data_dir,
        ) {
            return self.poll_health_up_to(Duration::from_secs(3)).await;
        }
        false
    }

    pub fn url(&self, path: &str) -> String {
        if path.starts_with("http://") || path.starts_with("https://") {
            path.to_string()
        } else if path.starts_with('/') {
            format!("{}{path}", self.base_url)
        } else {
            format!("{}/{path}", self.base_url)
        }
    }

    pub async fn get_json(&self, path: &str, timeout: Duration) -> Result<serde_json::Value> {
        let req = self
            .http
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .timeout(timeout);
        self.send_json(req).await
    }

    /// Like `get_json`, but returns `Ok(None)` strictly on HTTP 404 Not Found,
    /// propagating all other HTTP/auth/network errors.
    pub async fn get_json_optional(
        &self,
        path: &str,
        timeout: Duration,
    ) -> Result<Option<serde_json::Value>> {
        let req = self
            .http
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .timeout(timeout);
        let retry_req = req.try_clone();
        let resp = match req.send().await {
            Ok(resp) => resp,
            Err(err) => {
                if let Some(cloned) = retry_req
                    && self.try_wake_if_unreachable(&err).await
                {
                    cloned.send().await.map_err(|retry_err| {
                        if retry_err.is_connect() || retry_err.is_timeout() {
                            anyhow::Error::new(CliError::Unreachable {
                                base: self.base_url.clone(),
                                detail: retry_err.to_string(),
                            })
                        } else {
                            anyhow::Error::new(CliError::General(format!(
                                "request to {} failed: {retry_err}",
                                self.base_url
                            )))
                        }
                    })?
                } else if err.is_connect() || err.is_timeout() {
                    return Err(anyhow::Error::new(CliError::Unreachable {
                        base: self.base_url.clone(),
                        detail: err.to_string(),
                    }));
                } else {
                    return Err(anyhow::Error::new(CliError::General(format!(
                        "request to {} failed: {err}",
                        self.base_url
                    ))));
                }
            }
        };

        let status = resp.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        let text = resp.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(CliError::AuthFailed {
                status: status.as_u16(),
                detail: text,
            }
            .into());
        }
        if !status.is_success() {
            return Err(CliError::General(format!("Mira API error ({status}): {text}")).into());
        }
        let val = serde_json::from_str(&text).map_err(|err| {
            CliError::General(format!("invalid JSON from Mira daemon ({err}): {text}"))
        })?;
        Ok(Some(val))
    }

    pub async fn post_json(
        &self,
        path: &str,
        body: Option<&serde_json::Value>,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        self.post_json_with_headers(path, body, &[], timeout).await
    }

    pub async fn post_json_with_headers(
        &self,
        path: &str,
        body: Option<&serde_json::Value>,
        extra_headers: &[(&str, &str)],
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let mut req = self
            .http
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .timeout(timeout);
        for (k, v) in extra_headers {
            req = req.header(*k, *v);
        }
        if let Some(payload) = body {
            req = req.json(payload);
        }
        self.send_json(req).await
    }

    pub async fn put_json(
        &self,
        path: &str,
        body: &serde_json::Value,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let req = self
            .http
            .put(self.url(path))
            .bearer_auth(&self.api_key)
            .json(body)
            .timeout(timeout);
        self.send_json(req).await
    }

    pub async fn post_bytes_json(
        &self,
        path: &str,
        content_type: &str,
        body: Vec<u8>,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let req = self
            .http
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, content_type)
            .body(body)
            .timeout(timeout);
        self.send_json(req).await
    }

    pub async fn delete_json(
        &self,
        path: &str,
        query: &[(&str, &str)],
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let req = self
            .http
            .delete(self.url(path))
            .bearer_auth(&self.api_key)
            .query(query)
            .timeout(timeout);
        self.send_json(req).await
    }

    pub async fn post_multipart_json(
        &self,
        path: &str,
        content_type: String,
        body: Vec<u8>,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let req = self
            .http
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, content_type)
            .body(body)
            .timeout(timeout);
        self.send_json(req).await
    }

    pub async fn send_json(&self, req: reqwest::RequestBuilder) -> Result<serde_json::Value> {
        let retry_req = req.try_clone();
        let resp = match req.send().await {
            Ok(resp) => resp,
            Err(err) => {
                if let Some(cloned) = retry_req
                    && self.try_wake_if_unreachable(&err).await
                {
                    cloned.send().await.map_err(|retry_err| {
                        if retry_err.is_connect() || retry_err.is_timeout() {
                            anyhow::Error::new(CliError::Unreachable {
                                base: self.base_url.clone(),
                                detail: retry_err.to_string(),
                            })
                        } else {
                            anyhow::Error::new(CliError::General(format!(
                                "request to {} failed: {retry_err}",
                                self.base_url
                            )))
                        }
                    })?
                } else if err.is_connect() || err.is_timeout() {
                    return Err(anyhow::Error::new(CliError::Unreachable {
                        base: self.base_url.clone(),
                        detail: err.to_string(),
                    }));
                } else {
                    return Err(anyhow::Error::new(CliError::General(format!(
                        "request to {} failed: {err}",
                        self.base_url
                    ))));
                }
            }
        };

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(CliError::AuthFailed {
                status: status.as_u16(),
                detail: text,
            }
            .into());
        }
        if !status.is_success() {
            return Err(CliError::General(format!("Mira API error ({status}): {text}")).into());
        }
        serde_json::from_str(&text).map_err(|err| {
            CliError::General(format!("invalid JSON from Mira daemon ({err}): {text}")).into()
        })
    }

    pub async fn list_jobs(
        &self,
        limit: usize,
        modality: Option<&str>,
    ) -> Result<serde_json::Value> {
        let mut query: Vec<(&str, String)> = vec![("limit", limit.to_string())];
        if let Some(m) = modality.map(str::trim).filter(|s| !s.is_empty()) {
            query.push(("modality", m.to_string()));
        }
        let req = self
            .http
            .get(self.url("/api/jobs"))
            .bearer_auth(&self.api_key)
            .query(&query)
            .timeout(Duration::from_secs(15));
        self.send_json(req).await
    }

    pub async fn get_job(&self, job_id: &str) -> Result<serde_json::Value> {
        self.get_json(&format!("/api/jobs/{job_id}"), Duration::from_secs(15))
            .await
    }

    pub async fn cancel_job(&self, job_id: &str) -> Result<serde_json::Value> {
        self.post_json(
            &format!("/api/jobs/{job_id}/cancel"),
            None,
            Duration::from_secs(20),
        )
        .await
    }

    pub async fn fetch_job(&self, job_id: &str) -> Result<serde_json::Value> {
        self.post_json(
            &format!("/api/jobs/{job_id}/fetch"),
            None,
            Duration::from_secs(600),
        )
        .await
    }

    pub async fn get_gpu_share(&self) -> Result<serde_json::Value> {
        self.get_json("/api/llm/gpu-share", Duration::from_secs(10))
            .await
    }

    pub async fn set_gpu_share(&self, percent: u8) -> Result<serde_json::Value> {
        if !(50..=100).contains(&percent) {
            return Err(CliError::Usage(format!(
                "gpu-share percent must be between 50 and 100 (got {percent})"
            ))
            .into());
        }
        let body = serde_json::json!({ "gpu_share": percent });
        self.post_json("/api/llm/gpu-share", Some(&body), Duration::from_secs(15))
            .await
    }

    pub async fn download_artifact_url(
        &self,
        artifact_url: &str,
        export_format: Option<&str>,
        dest: &Path,
    ) -> Result<()> {
        let mut full = self.url(artifact_url);
        if let Some(fmt) = export_format {
            let sep = if full.contains('?') { '&' } else { '?' };
            full.push_str(&format!("{sep}format={fmt}"));
        }
        let resp = self
            .http
            .get(&full)
            .bearer_auth(&self.api_key)
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .map_err(|err| {
                if err.is_connect() || err.is_timeout() {
                    anyhow::Error::new(CliError::Unreachable {
                        base: self.base_url.clone(),
                        detail: err.to_string(),
                    })
                } else {
                    anyhow::Error::new(CliError::General(format!(
                        "failed to download artifact from {full}: {err}"
                    )))
                }
            })?;
        let status = resp.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            let body = resp.text().await.unwrap_or_default();
            return Err(CliError::AuthFailed {
                status: status.as_u16(),
                detail: body,
            }
            .into());
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(
                CliError::General(format!("artifact download failed ({status}): {body}")).into(),
            );
        }

        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            tokio::fs::create_dir_all(parent).await.with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }

        let dest_name = dest
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("artifact");
        let part_name = format!(".{dest_name}.mira-part-{}", uuid::Uuid::new_v4().simple());
        let part_path = match dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(parent) => parent.join(part_name),
            None => PathBuf::from(part_name),
        };

        let write_result: Result<()> = async {
            let file = tokio::fs::File::create(&part_path)
                .await
                .with_context(|| format!("failed to create temp file {}", part_path.display()))?;
            let mut writer = tokio::io::BufWriter::new(file);
            let mut stream = resp.bytes_stream();
            while let Some(chunk_res) = stream.next().await {
                let chunk = chunk_res.map_err(|err| {
                    anyhow::Error::new(CliError::General(format!(
                        "stream error downloading artifact from {full}: {err}"
                    )))
                })?;
                writer
                    .write_all(&chunk)
                    .await
                    .with_context(|| format!("failed to write {}", part_path.display()))?;
            }
            writer
                .flush()
                .await
                .with_context(|| format!("failed to flush {}", part_path.display()))?;
            let file = writer.into_inner();
            file.sync_all()
                .await
                .with_context(|| format!("failed to sync {}", part_path.display()))?;
            drop(file);
            tokio::fs::rename(&part_path, dest).await.with_context(|| {
                format!(
                    "failed to atomically move {} to {}",
                    part_path.display(),
                    dest.display()
                )
            })?;
            Ok(())
        }
        .await;

        if write_result.is_err() {
            let _ = tokio::fs::remove_file(&part_path).await;
        }
        write_result
    }

    /// Stream live job events from `GET /api/jobs/{id}/events` (SSE), falling back
    /// automatically to `GET /api/jobs/{id}` on disconnect or non-SSE response.
    pub async fn stream_job_until_done(
        &self,
        job_id: &str,
        mut on_event: impl FnMut(JobStreamUpdate),
    ) -> Result<serde_json::Value> {
        let mut printed_logs = 0usize;
        let mut last_progress_label = String::new();
        let mut current_status = "running".to_string();

        // 1) Snapshot current state first so fast jobs or already-buffered logs are never missed.
        let initial = self
            .get_json(&format!("/api/jobs/{job_id}"), Duration::from_secs(15))
            .await?;
        emit_job_snapshot(
            &initial,
            &mut printed_logs,
            &mut last_progress_label,
            &mut current_status,
            &mut on_event,
        );
        if is_terminal_job_status(&current_status) {
            return Ok(initial);
        }

        // 2) Subscribe to real-time SSE stream.
        let sse_resp = self
            .http
            .get(self.url(&format!("/api/jobs/{job_id}/events")))
            .bearer_auth(&self.api_key)
            .header(reqwest::header::ACCEPT, "text/event-stream")
            .send()
            .await;

        if let Ok(resp) = sse_resp {
            let status = resp.status();
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                let body = resp.text().await.unwrap_or_default();
                return Err(CliError::AuthFailed {
                    status: status.as_u16(),
                    detail: body,
                }
                .into());
            }
            if status.is_success() {
                // Re-check once after SSE subscription is live to close the subscribe race window.
                if let Ok(post_sub) = self
                    .get_json(&format!("/api/jobs/{job_id}"), Duration::from_secs(15))
                    .await
                {
                    emit_job_snapshot(
                        &post_sub,
                        &mut printed_logs,
                        &mut last_progress_label,
                        &mut current_status,
                        &mut on_event,
                    );
                    if is_terminal_job_status(&current_status) {
                        return Ok(post_sub);
                    }
                }

                let mut stream = resp.bytes_stream();
                let mut buffer = String::new();
                let mut saw_terminal_event = false;

                loop {
                    match tokio::time::timeout(Duration::from_secs(12), stream.next()).await {
                        Ok(Some(Ok(chunk))) => {
                            buffer.push_str(&String::from_utf8_lossy(&chunk));
                            while let Some(frame) = take_next_sse_frame(&mut buffer) {
                                if let Some(data_payload) = extract_sse_data(&frame)
                                    && let Ok(ev) =
                                        serde_json::from_str::<SseJobEvent>(&data_payload)
                                {
                                    match ev.kind.as_str() {
                                        "log" => {
                                            printed_logs = printed_logs.saturating_add(1);
                                            on_event(JobStreamUpdate::Log(ev.message));
                                        }
                                        "status" => {
                                            if let Some(st) = ev
                                                .data
                                                .as_ref()
                                                .and_then(|d| d.get("status"))
                                                .and_then(|v| v.as_str())
                                            {
                                                current_status = st.to_string();
                                            }
                                            let pct = ev
                                                .data
                                                .as_ref()
                                                .and_then(|d| d.get("progress_pct"))
                                                .and_then(|v| v.as_f64());
                                            let label = format!(
                                                "{}:{}:{}",
                                                current_status,
                                                pct.map(|p| format!("{p:.0}%"))
                                                    .unwrap_or_else(|| "-".into()),
                                                ev.message
                                            );
                                            if label != last_progress_label {
                                                last_progress_label = label;
                                                on_event(JobStreamUpdate::Progress {
                                                    status: current_status.clone(),
                                                    pct,
                                                    step_info: ev.message,
                                                });
                                            }
                                        }
                                        "done" | "error" => {
                                            saw_terminal_event = true;
                                            break;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if saw_terminal_event {
                                break;
                            }
                        }
                        Ok(Some(Err(_))) | Ok(None) => {
                            // SSE disconnected; fall through to fallback polling below.
                            break;
                        }
                        Err(_) => {
                            // Liveness check on quiet stream so a missed broadcast never hangs.
                            if let Ok(snap) = self
                                .get_json(&format!("/api/jobs/{job_id}"), Duration::from_secs(15))
                                .await
                            {
                                emit_job_snapshot(
                                    &snap,
                                    &mut printed_logs,
                                    &mut last_progress_label,
                                    &mut current_status,
                                    &mut on_event,
                                );
                                if is_terminal_job_status(&current_status) {
                                    return Ok(snap);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3) Authoritative final fetch (and automatic fallback polling if SSE dropped mid-job).
        loop {
            let job = self
                .get_json(&format!("/api/jobs/{job_id}"), Duration::from_secs(15))
                .await?;
            emit_job_snapshot(
                &job,
                &mut printed_logs,
                &mut last_progress_label,
                &mut current_status,
                &mut on_event,
            );
            if is_terminal_job_status(&current_status) {
                return Ok(job);
            }
            tokio::time::sleep(Duration::from_millis(800)).await;
        }
    }

    pub fn resolve_local_artifact_path(&self, job_id: &str, artifact: &str) -> PathBuf {
        let outputs_root = expand_tilde(&self.cfg.storage.outputs_dir);
        if let Some(rel) = artifact.strip_prefix("/api/artifacts/") {
            outputs_root.join(rel)
        } else {
            outputs_root.join(job_id).join(artifact)
        }
    }
}

fn is_terminal_job_status(status: &str) -> bool {
    matches!(status, "succeeded" | "failed" | "cancelled")
}

fn emit_job_snapshot(
    job: &serde_json::Value,
    printed_logs: &mut usize,
    last_progress_label: &mut String,
    current_status: &mut String,
    on_event: &mut impl FnMut(JobStreamUpdate),
) {
    if let Some(logs) = job.get("logs").and_then(|v| v.as_array()) {
        for line in logs.iter().skip(*printed_logs) {
            if let Some(s) = line.as_str() {
                on_event(JobStreamUpdate::Log(s.to_string()));
            }
        }
        *printed_logs = (*printed_logs).max(logs.len());
    }
    let status = job
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    *current_status = status.to_string();
    let pct = job.get("progress_pct").and_then(|v| v.as_f64());
    let step = job
        .get("step_info")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let label = format!(
        "{status}:{}:{step}",
        pct.map(|p| format!("{p:.0}%"))
            .unwrap_or_else(|| "-".into())
    );
    if label != *last_progress_label {
        *last_progress_label = label;
        on_event(JobStreamUpdate::Progress {
            status: status.to_string(),
            pct,
            step_info: step,
        });
    }
}

pub(crate) fn take_next_sse_frame(buffer: &mut String) -> Option<String> {
    if let Some(idx) = buffer.find("\r\n\r\n") {
        let frame = buffer[..idx].to_string();
        buffer.drain(..idx + 4);
        return Some(frame);
    }
    if let Some(idx) = buffer.find("\n\n") {
        let frame = buffer[..idx].to_string();
        buffer.drain(..idx + 2);
        return Some(frame);
    }
    None
}

pub(crate) fn extract_sse_data(frame: &str) -> Option<String> {
    let mut data_lines = Vec::new();
    for raw_line in frame.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    if data_lines.is_empty() {
        None
    } else {
        Some(data_lines.join("\n"))
    }
}

pub fn read_prompt_or_stdin(args: &[String], arg_name: &str) -> Result<String> {
    let is_tty = std::io::stdin().is_terminal();
    resolve_text_input(
        args,
        is_tty,
        || {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .context("failed to read prompt from stdin")?;
            Ok(buf)
        },
        arg_name,
    )
}

pub fn resolve_text_input(
    args: &[String],
    stdin_is_tty: bool,
    read_stdin: impl FnOnce() -> Result<String>,
    arg_name: &str,
) -> Result<String> {
    if args.len() == 1 && args[0] == "-" {
        let raw = read_stdin()?;
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            return Err(CliError::Usage(format!("{arg_name} read from stdin was empty")).into());
        }
        return Ok(trimmed);
    }
    if args.is_empty() {
        if !stdin_is_tty {
            let raw = read_stdin()?;
            let trimmed = raw.trim().to_string();
            if trimmed.is_empty() {
                return Err(
                    CliError::Usage(format!("{arg_name} read from stdin was empty")).into(),
                );
            }
            return Ok(trimmed);
        }
        return Err(CliError::Usage(format!(
            "{arg_name} is required (pass text, `-`, or pipe via stdin)"
        ))
        .into());
    }
    Ok(args.join(" "))
}

fn cli_artifact_basename(raw: &str) -> &str {
    let without_frag = raw.split('#').next().unwrap_or(raw);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    without_query
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(without_query)
}

fn cli_is_excluded_artifact(name: &str) -> bool {
    let base = cli_artifact_basename(name);
    if base.is_empty() || base.starts_with('.') {
        return true;
    }
    let low = base.to_ascii_lowercase();
    if matches!(low.as_str(), "metadata.json" | "workflow.py") {
        return true;
    }
    const EXCLUDED_PREFIXES: &[&str] = &[
        "ref.",
        "ref_",
        "first_frame.",
        "first_frame_",
        "last_frame.",
        "last_frame_",
        "pose.",
        "pose_",
        "char_",
        "preview.",
        "preview_",
        "thumb.",
        "thumb_",
        "poster.",
        "poster_",
    ];
    EXCLUDED_PREFIXES.iter().any(|p| low.starts_with(p))
}

fn cli_media_rank(modality: &str, candidate: &str) -> Option<u8> {
    if cli_is_excluded_artifact(candidate) {
        return None;
    }
    let base = cli_artifact_basename(candidate);
    let ext = Path::new(base)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())?;
    let video = match ext.as_str() {
        "mp4" | "webm" => Some(0u8),
        "mov" | "mkv" => Some(1u8),
        _ => None,
    };
    let image = match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" => Some(0u8),
        "gif" => Some(1u8),
        _ => None,
    };
    let audio = match ext.as_str() {
        "wav" => Some(0u8),
        "flac" => Some(1u8),
        "m4a" => Some(2u8),
        "mp3" | "ogg" | "aac" => Some(3u8),
        _ => None,
    };
    match modality.trim().to_ascii_lowercase().as_str() {
        "video" => video,
        "image" => image,
        "music" | "tts" | "voice" => audio,
        "chat" | "vision" | "asr" | "sync" | "download" => None,
        _ => video
            .or_else(|| image.map(|r| r + 2))
            .or_else(|| audio.map(|r| r + 4)),
    }
}

pub fn pick_primary_artifact(job: &serde_json::Value) -> Option<String> {
    let modality = job.get("modality").and_then(|v| v.as_str()).unwrap_or("");
    let mut best: Option<(u8, &str, &str)> = None;
    if let Some(arts) = job.get("artifacts").and_then(|v| v.as_array()) {
        for cand in arts.iter().filter_map(|v| v.as_str()) {
            let Some(rank) = cli_media_rank(modality, cand) else {
                continue;
            };
            let base = cli_artifact_basename(cand);
            match best {
                None => best = Some((rank, base, cand)),
                Some((cur_rank, cur_base, cur_cand))
                    if rank < cur_rank
                        || (rank == cur_rank
                            && (base < cur_base || (base == cur_base && cand < cur_cand))) =>
                {
                    best = Some((rank, base, cand));
                }
                _ => {}
            }
        }
    }
    if let Some((_, _, picked)) = best {
        return Some(picked.to_string());
    }
    if let Some(ap) = job.get("artifact_path").and_then(|v| v.as_str())
        && cli_media_rank(modality, ap).is_some()
    {
        return Some(ap.to_string());
    }
    None
}

pub fn read_file_as_base64(path: &Path) -> Result<String> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read reference file {}", path.display()))?;
    Ok(encode_base64(&bytes))
}

pub fn extract_last_frame_as_base64(video_path: &Path) -> Result<String> {
    if !video_path.is_file() {
        return Err(CliError::Usage(format!(
            "video file for --from-last-frame not found: {}",
            video_path.display()
        ))
        .into());
    }
    let output = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-sseof",
            "-0.15",
            "-i",
            &video_path.to_string_lossy(),
            "-update",
            "1",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ])
        .output()
        .context("failed to execute ffmpeg for --from-last-frame (ensure ffmpeg is installed)")?;
    if !output.status.success() || output.stdout.is_empty() {
        return Err(CliError::General(format!(
            "ffmpeg failed extracting last frame from {}: {}",
            video_path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ))
        .into());
    }
    Ok(encode_base64(&output.stdout))
}

pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn build_transcription_multipart(
    filename: &str,
    audio_bytes: &[u8],
    language: &str,
) -> (String, Vec<u8>) {
    let boundary = format!("----MiraBoundary{}", uuid::Uuid::new_v4().simple());
    let safe_name = filename.replace(['"', '\r', '\n'], "_");
    let mime = mime_guess::from_path(filename)
        .first_or_octet_stream()
        .essence_str()
        .to_string();
    let mut body = Vec::with_capacity(audio_bytes.len() + 512);
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\r\n\r\n");
    body.extend_from_slice(language.as_bytes());
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"file\"; filename=\"{safe_name}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(audio_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn encodes_base64_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"Hello Mira"), "SGVsbG8gTWlyYQ==");
    }

    #[test]
    fn builds_valid_multipart_transcription_body() {
        let (ct, body) = build_transcription_multipart("clip.wav", b"RIFFDATA", "Chinese");
        assert!(ct.starts_with("multipart/form-data; boundary=----MiraBoundary"));
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("name=\"language\"\r\n\r\nChinese"));
        assert!(text.contains("name=\"file\"; filename=\"clip.wav\""));
        assert!(text.contains("RIFFDATA"));
    }

    #[test]
    fn picks_primary_media_artifact_over_metadata_json() {
        let job = serde_json::json!({
            "artifacts": ["metadata.json", "output.png"]
        });
        assert_eq!(pick_primary_artifact(&job).as_deref(), Some("output.png"));

        let music_with_cover = serde_json::json!({
            "modality": "music",
            "artifacts": [
                "/api/artifacts/mus-1/metadata.json",
                "/api/artifacts/mus-1/cover.png",
                "/api/artifacts/mus-1/music.mp3",
                "/api/artifacts/mus-1/music.wav"
            ]
        });
        assert_eq!(
            pick_primary_artifact(&music_with_cover).as_deref(),
            Some("/api/artifacts/mus-1/music.wav")
        );

        let music_cover_only = serde_json::json!({
            "modality": "music",
            "artifacts": ["/api/artifacts/mus-2/cover.png", "/api/artifacts/mus-2/metadata.json"]
        });
        assert_eq!(pick_primary_artifact(&music_cover_only), None);

        let image_with_refs = serde_json::json!({
            "modality": "image",
            "artifacts": [
                "/api/artifacts/img-1/ref.png",
                "/api/artifacts/img-1/ref_2.png",
                "/api/artifacts/img-1/output.webp"
            ]
        });
        assert_eq!(
            pick_primary_artifact(&image_with_refs).as_deref(),
            Some("/api/artifacts/img-1/output.webp")
        );

        let video_with_frames = serde_json::json!({
            "modality": "video",
            "artifacts": [
                "/api/artifacts/vid-1/first_frame.png",
                "/api/artifacts/vid-1/last_frame.png",
                "/api/artifacts/vid-1/output.mp4"
            ]
        });
        assert_eq!(
            pick_primary_artifact(&video_with_frames).as_deref(),
            Some("/api/artifacts/vid-1/output.mp4")
        );

        let meta_only = serde_json::json!({
            "modality": "workflow",
            "artifacts": ["workflow.py", "metadata.json"]
        });
        assert_eq!(pick_primary_artifact(&meta_only), None);
    }

    #[test]
    fn resolves_prompt_from_args_dash_or_piped_stdin() {
        let direct = resolve_text_input(
            &["hello".into(), "world".into()],
            true,
            || unreachable!(),
            "prompt",
        )
        .unwrap();
        assert_eq!(direct, "hello world");

        let from_dash =
            resolve_text_input(&["-".into()], true, || Ok("piped text\n".into()), "prompt")
                .unwrap();
        assert_eq!(from_dash, "piped text");

        let from_pipe =
            resolve_text_input(&[], false, || Ok("  auto piped  \n".into()), "prompt").unwrap();
        assert_eq!(from_pipe, "auto piped");

        let err = resolve_text_input(&[], true, || Ok(String::new()), "prompt").unwrap_err();
        assert_eq!(exit_code_and_kind(&err), (EXIT_USAGE, "usage"));
    }

    #[tokio::test]
    async fn daemon_client_maps_auth_and_unreachable_exit_codes() {
        use axum::{Router, http::StatusCode, routing::get};

        let app = Router::new()
            .route(
                "/auth",
                get(|| async { (StatusCode::UNAUTHORIZED, "bad key") }),
            )
            .route(
                "/fail",
                get(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "boom") }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "bad-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let err_auth = client
            .get_json("/auth", Duration::from_secs(5))
            .await
            .unwrap_err();
        assert_eq!(
            exit_code_and_kind(&err_auth),
            (EXIT_AUTH_FAILED, "auth_failed")
        );

        let err_500 = client
            .get_json("/fail", Duration::from_secs(5))
            .await
            .unwrap_err();
        assert_eq!(exit_code_and_kind(&err_500), (EXIT_GENERAL, "error"));

        server.abort();

        // Unreachable port
        let dead_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_port = dead_listener.local_addr().unwrap().port();
        drop(dead_listener);
        let dead_client = DaemonClient::new(
            format!("http://127.0.0.1:{dead_port}"),
            "k".into(),
            MiraConfig::default(),
        )
        .unwrap();
        let err_conn = dead_client
            .get_json("/api/overview", Duration::from_secs(2))
            .await
            .unwrap_err();
        assert_eq!(
            exit_code_and_kind(&err_conn),
            (EXIT_UNREACHABLE, "daemon_unreachable")
        );
    }

    #[tokio::test]
    async fn streams_live_sse_job_events_and_fetches_final_state() {
        use axum::{
            Json, Router,
            response::sse::{Event, Sse},
            routing::get,
        };

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_job = calls.clone();

        let app = Router::new()
            .route(
                "/api/jobs/job-sse",
                get(move || {
                    let calls_job = calls_job.clone();
                    async move {
                        let n = calls_job.fetch_add(1, Ordering::SeqCst);
                        if n < 2 {
                            Json(serde_json::json!({
                                "id": "job-sse",
                                "status": "running",
                                "progress_pct": 10.0,
                                "step_info": "starting",
                                "logs": ["boot"],
                                "artifacts": []
                            }))
                        } else {
                            Json(serde_json::json!({
                                "id": "job-sse",
                                "status": "succeeded",
                                "progress_pct": 100.0,
                                "step_info": "complete",
                                "logs": ["boot", "step 1/2", "step 2/2"],
                                "artifacts": ["/api/artifacts/job-sse/output.png"]
                            }))
                        }
                    }
                }),
            )
            .route(
                "/api/jobs/job-sse/events",
                get(|| async {
                    let events = vec![
                        Ok::<Event, Infallible>(
                            Event::default().event("log").data(
                                serde_json::json!({
                                    "job_id": "job-sse",
                                    "ts": "2026-01-01T00:00:00Z",
                                    "kind": "log",
                                    "message": "step 1/2"
                                })
                                .to_string(),
                            ),
                        ),
                        Ok::<Event, Infallible>(
                            Event::default().event("status").data(
                                serde_json::json!({
                                    "job_id": "job-sse",
                                    "ts": "2026-01-01T00:00:01Z",
                                    "kind": "status",
                                    "message": "denoising",
                                    "data": { "progress_pct": 65.0 }
                                })
                                .to_string(),
                            ),
                        ),
                        Ok::<Event, Infallible>(
                            Event::default().event("done").data(
                                serde_json::json!({
                                    "job_id": "job-sse",
                                    "ts": "2026-01-01T00:00:02Z",
                                    "kind": "done",
                                    "message": "succeeded"
                                })
                                .to_string(),
                            ),
                        ),
                    ];
                    Sse::new(futures_util::stream::iter(events))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let mut seen_logs = Vec::new();
        let mut seen_steps = Vec::new();
        let final_job = client
            .stream_job_until_done("job-sse", |update| match update {
                JobStreamUpdate::Log(l) => seen_logs.push(l),
                JobStreamUpdate::Progress { step_info, .. } => seen_steps.push(step_info),
            })
            .await
            .unwrap();

        assert_eq!(
            final_job.get("status").and_then(|v| v.as_str()),
            Some("succeeded")
        );
        assert!(seen_logs.contains(&"boot".to_string()));
        assert!(seen_logs.contains(&"step 1/2".to_string()));
        assert!(seen_steps.contains(&"denoising".to_string()));

        server.abort();
    }

    #[tokio::test]
    async fn sse_disconnect_falls_back_to_job_polling_cleanly() {
        use axum::{Json, Router, http::StatusCode, routing::get};

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_job = calls.clone();

        let app = Router::new()
            .route(
                "/api/jobs/job-fb",
                get(move || {
                    let calls_job = calls_job.clone();
                    async move {
                        let n = calls_job.fetch_add(1, Ordering::SeqCst);
                        if n == 0 {
                            Json(serde_json::json!({
                                "id": "job-fb",
                                "status": "running",
                                "progress_pct": 25.0,
                                "step_info": "warming",
                                "logs": ["init"],
                                "artifacts": []
                            }))
                        } else {
                            Json(serde_json::json!({
                                "id": "job-fb",
                                "status": "succeeded",
                                "progress_pct": 100.0,
                                "step_info": "done",
                                "logs": ["init", "finished"],
                                "artifacts": ["/api/artifacts/job-fb/out.mp4"]
                            }))
                        }
                    }
                }),
            )
            .route(
                "/api/jobs/job-fb/events",
                get(|| async { (StatusCode::SERVICE_UNAVAILABLE, "sse unavailable") }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let mut logs = Vec::new();
        let job = client
            .stream_job_until_done("job-fb", |u| {
                if let JobStreamUpdate::Log(l) = u {
                    logs.push(l);
                }
            })
            .await
            .unwrap();
        assert_eq!(job["status"], "succeeded");
        assert_eq!(logs, vec!["init", "finished"]);

        server.abort();
    }

    #[tokio::test]
    async fn download_artifact_url_streams_multi_chunk_atomically_and_cleans_up_on_error() {
        use axum::{Router, body::Body, http::StatusCode, response::IntoResponse, routing::get};

        let chunk1 = vec![b'A'; 64 * 1024];
        let chunk2 = vec![b'B'; 64 * 1024];
        let chunk3 = b"TAIL-END-BYTES".to_vec();
        let mut expected = Vec::with_capacity(chunk1.len() + chunk2.len() + chunk3.len());
        expected.extend_from_slice(&chunk1);
        expected.extend_from_slice(&chunk2);
        expected.extend_from_slice(&chunk3);

        let c1 = chunk1.clone();
        let c2 = chunk2.clone();
        let c3 = chunk3.clone();

        let app = Router::new()
            .route(
                "/api/artifacts/job-ok/output.bin",
                get(move || {
                    let parts = vec![
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(c1.clone())),
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(c2.clone())),
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(c3.clone())),
                    ];
                    async move { Body::from_stream(futures_util::stream::iter(parts)) }
                }),
            )
            .route(
                "/api/artifacts/job-err/output.bin",
                get(|| async {
                    let parts = vec![
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from_static(
                            b"partial-corrupt-data",
                        )),
                        Err(std::io::Error::new(
                            std::io::ErrorKind::ConnectionReset,
                            "simulated mid-stream drop",
                        )),
                    ];
                    Body::from_stream(futures_util::stream::iter(parts))
                }),
            )
            .route(
                "/api/artifacts/job-500/output.bin",
                get(|| async {
                    (StatusCode::INTERNAL_SERVER_ERROR, "upstream error").into_response()
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let dir = std::env::temp_dir().join(format!("mira-dl-stream-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("artifact.bin");

        // 1) Multi-chunk download succeeds atomically and leaves no .mira-part-* files
        client
            .download_artifact_url("/api/artifacts/job-ok/output.bin", None, &dest)
            .await
            .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), expected);
        let entries_ok: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries_ok, vec!["artifact.bin".to_string()]);

        // 2) Pre-existing file at dest is preserved untouched on mid-stream error, and .part is cleaned up
        let sentinel = b"ORIGINAL-INTACT-CONTENT".to_vec();
        fs::write(&dest, &sentinel).unwrap();
        let err_mid = client
            .download_artifact_url("/api/artifacts/job-err/output.bin", None, &dest)
            .await
            .unwrap_err();
        assert_eq!(exit_code_and_kind(&err_mid), (EXIT_GENERAL, "error"));
        assert_eq!(fs::read(&dest).unwrap(), sentinel);
        let entries_after_mid: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries_after_mid, vec!["artifact.bin".to_string()]);

        // 3) Pre-existing file at dest is preserved untouched on HTTP 500
        let err_500 = client
            .download_artifact_url("/api/artifacts/job-500/output.bin", None, &dest)
            .await
            .unwrap_err();
        assert_eq!(exit_code_and_kind(&err_500), (EXIT_GENERAL, "error"));
        assert_eq!(fs::read(&dest).unwrap(), sentinel);

        let _ = fs::remove_dir_all(&dir);
        server.abort();
    }

    #[test]
    fn autostart_guard_allows_loopback_only_and_respects_disable_flags() {
        assert!(is_loopback_base_url("http://127.0.0.1:8003"));
        assert!(is_loopback_base_url("http://localhost:8003"));
        assert!(is_loopback_base_url("http://[::1]:8003"));
        assert!(!is_loopback_base_url("http://203.0.113.10:8003"));
        assert!(!is_loopback_base_url("http://0.0.0.0:8003"));
        assert!(!is_loopback_base_url("https://mira.example.com"));

        assert!(should_attempt_autostart(
            "http://127.0.0.1:8003",
            false,
            None
        ));
        assert!(!should_attempt_autostart(
            "http://127.0.0.1:8003",
            true,
            None
        ));
        assert!(!should_attempt_autostart(
            "http://127.0.0.1:8003",
            false,
            Some("1")
        ));
        assert!(!should_attempt_autostart(
            "http://127.0.0.1:8003",
            false,
            Some("true")
        ));
        assert!(should_attempt_autostart(
            "http://127.0.0.1:8003",
            false,
            Some("0")
        ));
        assert!(!should_attempt_autostart(
            "http://198.51.100.50:8003",
            false,
            None
        ));
    }
}
