use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::Deserialize;
use tokio::process::{Child, Command};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{info, warn};
use uuid::Uuid;

use crate::arbiter::{Arbiter, terminate_process_group};
use crate::config::{MiraConfig, expand_tilde, parse_duration_secs};
use crate::jobs::{JobRegistry, JobTaskGuard};
use crate::ledger::{JobRecord, Ledger};
use crate::nodes::MAC_LOCAL_ID;

#[derive(Debug, Clone, Deserialize)]
pub struct MusicGenRequest {
    pub prompt: String,
    #[serde(default)]
    pub lyrics: Option<String>,
    #[serde(default)]
    pub instrumental: bool,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_music_duration")]
    pub duration_sec: u32,
    #[serde(default = "default_music_steps")]
    pub steps: u32,
    #[serde(default)]
    pub seed: Option<i64>,
}

fn default_music_duration() -> u32 {
    30
}

fn default_music_steps() -> u32 {
    30
}

#[derive(Debug, Clone)]
pub struct MacMlxTask {
    pub modality: String, // music | image | video
    pub model: String,
    pub args: Vec<String>,
    pub release_idle_llm: bool,
    pub timeout_secs: u64,
}

struct ManagedMacMlxWorker {
    port: u16,
    child: Child,
}

pub struct MacMlxRunner {
    config: Arc<RwLock<MiraConfig>>,
    cache_dir: PathBuf,
    arbiter: Arc<Arbiter>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
    http: reqwest::Client,
    /// Serialize heavy Mac MLX generative jobs so unified memory never thrashes.
    pub(crate) mlx_lock: AsyncMutex<()>,
    /// Warm loopback `mac_mlx_runner.py --serve` daemon (auto-exits on idle TTL).
    warm_worker: AsyncMutex<Option<ManagedMacMlxWorker>>,
    /// Active child process group ID for clean SIGTERM teardown.
    active_pgid: Mutex<Option<u32>>,
}

impl MacMlxRunner {
    pub fn new(
        config: Arc<RwLock<MiraConfig>>,
        arbiter: Arc<Arbiter>,
        jobs: Arc<JobRegistry>,
        ledger: Arc<Ledger>,
    ) -> Arc<Self> {
        let cache_dir = expand_tilde("~/.cache/mira/mac-mlx");
        let http = reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .build()
            .expect("failed to build mac_mlx reqwest client");
        Arc::new(Self {
            config,
            cache_dir,
            arbiter,
            jobs,
            ledger,
            http,
            mlx_lock: AsyncMutex::new(()),
            warm_worker: AsyncMutex::new(None),
            active_pgid: Mutex::new(None),
        })
    }

    fn runtime_paths(&self) -> (PathBuf, PathBuf, String, u64) {
        let guard = self.config.read().unwrap();
        let workers_dir = guard.resolve_workers_dir();
        let outputs_dir = expand_tilde(&guard.storage.outputs_dir);
        let hf_endpoint = guard
            .nodes
            .get(MAC_LOCAL_ID)
            .and_then(|n| n.hf_endpoint.clone())
            .or_else(|| {
                guard
                    .nodes
                    .get("wsl_cuda")
                    .and_then(|n| n.hf_endpoint.clone())
            })
            .unwrap_or_else(|| "https://hf-mirror.com".to_string());
        let idle_ttl = guard
            .nodes
            .get(MAC_LOCAL_ID)
            .and_then(|n| n.idle_ttl.as_deref())
            .map(|raw| parse_duration_secs(raw, 300))
            .unwrap_or(300)
            .max(30);
        (workers_dir, outputs_dir, hf_endpoint, idle_ttl)
    }

    fn alloc_loopback_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }

    async fn kill_warm_worker(&self) -> bool {
        let worker = self.warm_worker.lock().await.take();
        let mut ok = true;
        if let Some(mut w) = worker {
            let _ = self
                .http
                .post(format!("http://127.0.0.1:{}/shutdown", w.port))
                .timeout(Duration::from_secs(1))
                .send()
                .await;
            terminate_process_group(&mut w.child).await;
            if !matches!(w.child.try_wait(), Ok(Some(_))) {
                ok = false;
            }
        }
        *self.active_pgid.lock().unwrap() = None;
        ok
    }

    pub async fn shutdown(&self) {
        self.kill_warm_worker().await;
        let pgid = self.active_pgid.lock().unwrap().take();
        #[cfg(unix)]
        if let Some(pid) = pgid {
            let neg = format!("-{pid}");
            let _ = std::process::Command::new("/bin/kill")
                .args(["-TERM", &neg])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            tokio::time::sleep(Duration::from_millis(250)).await;
            let _ = std::process::Command::new("/bin/kill")
                .args(["-KILL", &neg])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        #[cfg(not(unix))]
        let _ = pgid;
    }

    async fn ensure_warm_worker(
        &self,
        job_id: &str,
        workers_dir: &Path,
        hf_endpoint: &str,
        idle_ttl: u64,
        cancel_rx: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Result<u16> {
        if *cancel_rx.borrow() {
            return Err(anyhow!("cancelled by user"));
        }

        let mut slot = self.warm_worker.lock().await;
        if let Some(worker) = slot.as_mut() {
            let alive = worker.child.try_wait()?.is_none();
            if alive
                && let Ok(resp) = self
                    .http
                    .get(format!("http://127.0.0.1:{}/health", worker.port))
                    .timeout(Duration::from_millis(1500))
                    .send()
                    .await
                && resp.status().is_success()
            {
                self.jobs.push_log(
                    job_id,
                    "[mac-mlx] warm loopback worker already hot (0s boot)".to_string(),
                );
                return Ok(worker.port);
            }
            let mut old = slot.take().unwrap();
            terminate_process_group(&mut old.child).await;
            *self.active_pgid.lock().unwrap() = None;
        }

        let script = workers_dir.join("mac_mlx_runner.py");
        let uv_bin = if PathBuf::from("/opt/homebrew/bin/uv").is_file() {
            PathBuf::from("/opt/homebrew/bin/uv")
        } else {
            PathBuf::from("uv")
        };
        let port = Self::alloc_loopback_port()?;

        self.jobs.set_progress(
            job_id,
            4.0,
            "starting warm Apple Silicon MLX daemon".to_string(),
        );
        info!(port, idle_ttl, script = %script.display(), "starting warm Mac MLX loopback worker");

        let mut cmd = Command::new(&uv_bin);
        cmd.arg("run")
            .arg("--script")
            .arg(&script)
            .arg("--serve")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--idle-ttl")
            .arg(idle_ttl.to_string())
            .env("MIRA_MAC_CACHE", &self.cache_dir)
            .env("HF_HOME", self.cache_dir.join("hf"))
            .env("MODELSCOPE_CACHE", self.cache_dir.join("modelscope"))
            .env("UV_CACHE_DIR", self.cache_dir.join("uv"))
            .env("HF_ENDPOINT", hf_endpoint)
            .env("MIRA_PREFER_MODELSCOPE", "1")
            .env(
                "UV_DEFAULT_INDEX",
                "https://pypi.tuna.tsinghua.edu.cn/simple",
            )
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }
        for key in [
            "ALL_PROXY",
            "HTTPS_PROXY",
            "HTTP_PROXY",
            "all_proxy",
            "https_proxy",
            "http_proxy",
        ] {
            cmd.env_remove(key);
        }

        let mut child = cmd
            .spawn()
            .context("failed to spawn warm mac_mlx_runner.py")?;
        *self.active_pgid.lock().unwrap() = child.id();

        let deadline = Instant::now() + Duration::from_secs(120);
        let health_url = format!("http://127.0.0.1:{port}/health");
        while Instant::now() < deadline {
            if *cancel_rx.borrow() {
                terminate_process_group(&mut child).await;
                *self.active_pgid.lock().unwrap() = None;
                return Err(anyhow!("cancelled by user"));
            }
            if let Ok(Some(status)) = child.try_wait() {
                *self.active_pgid.lock().unwrap() = None;
                return Err(anyhow!("warm Mac MLX worker exited early with {status}"));
            }
            tokio::select! {
                res = self.http.get(&health_url).timeout(Duration::from_millis(800)).send() => {
                    if let Ok(resp) = res && resp.status().is_success() {
                        *slot = Some(ManagedMacMlxWorker { port, child });
                        self.jobs.push_log(
                            job_id,
                            format!("[mac-mlx] warm loopback worker ready on :{port} (idle_ttl={idle_ttl}s)"),
                        );
                        return Ok(port);
                    }
                }
                _ = cancel_rx.changed() => {
                    terminate_process_group(&mut child).await;
                    *self.active_pgid.lock().unwrap() = None;
                    return Err(anyhow!("cancelled by user"));
                }
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                _ = cancel_rx.changed() => {
                    terminate_process_group(&mut child).await;
                    *self.active_pgid.lock().unwrap() = None;
                    return Err(anyhow!("cancelled by user"));
                }
            }
        }

        terminate_process_group(&mut child).await;
        *self.active_pgid.lock().unwrap() = None;
        Err(anyhow!(
            "timed out waiting for warm Mac MLX worker on port {port}"
        ))
    }

    pub fn spawn_music_job(self: &Arc<Self>, req: MusicGenRequest) -> Result<String> {
        let model = req
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "mlx-community/MiniMax-Music3-8bit".to_string());
        let lyrics = if req.instrumental {
            "[Instrumental]".to_string()
        } else {
            req.lyrics
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "[Instrumental]".to_string())
        };

        let mut args = vec![
            "--task".to_string(),
            "music".to_string(),
            "--model".to_string(),
            model.clone(),
            "--prompt".to_string(),
            req.prompt,
            "--lyrics".to_string(),
            lyrics,
            "--duration".to_string(),
            req.duration_sec.clamp(5, 300).to_string(),
            "--steps".to_string(),
            req.steps.clamp(8, 100).to_string(),
        ];
        if let Some(seed) = req.seed {
            args.push("--seed".to_string());
            args.push(seed.to_string());
        }

        self.spawn_task(MacMlxTask {
            modality: "music".to_string(),
            model,
            args,
            release_idle_llm: false,
            timeout_secs: 1800,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_image_job(
        self: &Arc<Self>,
        prompt: String,
        model: Option<String>,
        width: u32,
        height: u32,
        steps: u32,
        seed: Option<i64>,
    ) -> Result<String> {
        let model = model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "nativ-community/MiniMax-H3-Image-8bit".to_string());
        let mut args = vec![
            "--task".to_string(),
            "image".to_string(),
            "--model".to_string(),
            model.clone(),
            "--prompt".to_string(),
            prompt,
            "--width".to_string(),
            width.to_string(),
            "--height".to_string(),
            height.to_string(),
            "--steps".to_string(),
            steps.to_string(),
        ];
        if let Some(s) = seed {
            args.push("--seed".to_string());
            args.push(s.to_string());
        }
        self.spawn_task(MacMlxTask {
            modality: "image".to_string(),
            model,
            args,
            release_idle_llm: true,
            timeout_secs: 1800,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_video_job(
        self: &Arc<Self>,
        prompt: String,
        model: Option<String>,
        width: u32,
        height: u32,
        num_frames: u32,
        steps: u32,
        seed: Option<i64>,
    ) -> Result<String> {
        let model = model
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "PipeNetwork/MiniMax-H3-MLX-8bit".to_string());
        let mut args = vec![
            "--task".to_string(),
            "video".to_string(),
            "--model".to_string(),
            model.clone(),
            "--prompt".to_string(),
            prompt,
            "--width".to_string(),
            width.to_string(),
            "--height".to_string(),
            height.to_string(),
            "--num-frames".to_string(),
            num_frames.to_string(),
            "--steps".to_string(),
            steps.to_string(),
        ];
        if let Some(s) = seed {
            args.push("--seed".to_string());
            args.push(s.to_string());
        }
        self.spawn_task(MacMlxTask {
            modality: "video".to_string(),
            model,
            args,
            release_idle_llm: true,
            timeout_secs: 3600,
        })
    }

    pub fn spawn_task(self: &Arc<Self>, task: MacMlxTask) -> Result<String> {
        let prefix = match task.modality.as_str() {
            "music" => "mus",
            "image" => "mimg",
            "video" => "mvid",
            _ => "mlx",
        };
        let job_id = format!("{prefix}-{}", &Uuid::new_v4().to_string()[..8]);
        let cancel_rx = self.jobs.create_job(
            job_id.clone(),
            task.modality.clone(),
            "mac_local".to_string(),
            task.model.clone(),
        );
        let runner = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            runner.execute(jid, task, cancel_rx).await;
        });
        Ok(job_id)
    }

    fn process_worker_line(
        &self,
        job_id: &str,
        line: &str,
        done_ok: &mut bool,
        run_err: &mut Option<String>,
        last_step: &mut Option<u32>,
        last_total: &mut Option<u32>,
    ) {
        if let Some((data_url, step, total)) =
            crate::jobs::parse_mira_preview_line(line, *last_step, *last_total)
        {
            self.jobs.emit_preview(job_id, data_url, step, total);
            return;
        }
        if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
        {
            if let Some(s) = val.get("step").and_then(|v| v.as_u64()) {
                *last_step = Some(s as u32);
            }
            if let Some(t) = val.get("total").and_then(|v| v.as_u64()) {
                *last_total = Some(t as u32);
            }
            let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let phase = val
                .get("phase")
                .and_then(|v| v.as_str())
                .unwrap_or("running")
                .to_string();
            self.jobs.set_progress(job_id, pct, phase);
        } else if line.starts_with("MIRA_DONE ") {
            *done_ok = true;
        } else if let Some(rest) = line.strip_prefix("MIRA_ERROR ") {
            *run_err = Some(rest.to_string());
        }
        self.jobs.push_log(job_id, line.to_string());
    }

    #[allow(clippy::too_many_arguments)]
    async fn finalize_job(
        &self,
        job_id: &str,
        task: &MacMlxTask,
        created_at: &str,
        started: Instant,
        final_status: &str,
        artifacts: Vec<String>,
        primary_art: Option<String>,
        err_msg: Option<String>,
        cleanup_ok: bool,
    ) {
        let elapsed = started.elapsed().as_secs_f64();
        let cancelled_late = final_status != "cancelled" && self.jobs.is_cancel_requested(job_id);
        let (effective_status, effective_artifacts, effective_primary, effective_err) =
            if cancelled_late {
                (
                    "cancelled",
                    Vec::new(),
                    None,
                    err_msg.or_else(|| Some("cancelled by user".to_string())),
                )
            } else {
                (final_status, artifacts, primary_art, err_msg)
            };

        info!(
            job_id,
            modality = %task.modality,
            status = effective_status,
            elapsed_s = elapsed,
            cleanup_ok,
            "Mac MLX job finished"
        );
        if let Err(err) = self
            .ledger
            .record_job_commit(JobRecord {
                id: job_id.to_string(),
                modality: task.modality.clone(),
                node: "mac_local".to_string(),
                model: task.model.clone(),
                status: effective_status.to_string(),
                created_at: created_at.to_string(),
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some((elapsed * 1000.0) as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some((elapsed * 100.0).round() / 100.0),
                estimated_cu: None,
                artifact_path: effective_primary,
                summary: Some("mac-mlx".to_string()),
                error: effective_err.clone(),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            warn!(job_id, %err, "failed to commit Mac MLX job record to ledger");
        }
        self.jobs.finish_job_with_cleanup(
            job_id,
            effective_status,
            effective_artifacts,
            effective_err,
            cleanup_ok,
        );
    }

    async fn execute(
        self: Arc<Self>,
        job_id: String,
        task: MacMlxTask,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let mut guard = JobTaskGuard::new(
            Arc::clone(&self.jobs),
            Arc::clone(&self.ledger),
            job_id.clone(),
            task.modality.clone(),
            "mac_local".to_string(),
            task.model.clone(),
            created_at.clone(),
            started,
        );

        if *cancel_rx.borrow() {
            self.finalize_job(
                &job_id,
                &task,
                &created_at,
                started,
                "cancelled",
                Vec::new(),
                None,
                Some("cancelled while queued".to_string()),
                true,
            )
            .await;
            guard.disarm();
            return;
        }
        if self.mlx_lock.try_lock().is_err() {
            self.jobs.set_status(
                &job_id,
                "queued",
                "waiting for Apple Silicon MLX slot".to_string(),
            );
        } else {
            self.jobs.set_progress(
                &job_id,
                1.0,
                "waiting for Apple Silicon MLX slot".to_string(),
            );
        }
        let mlx_guard = tokio::select! {
            g = self.mlx_lock.lock() => g,
            _ = cancel_rx.changed() => {
                self.finalize_job(
                    &job_id,
                    &task,
                    &created_at,
                    started,
                    "cancelled",
                    Vec::new(),
                    None,
                    Some("cancelled while queued".to_string()),
                    true,
                )
                .await;
                guard.disarm();
                return;
            }
        };
        if *cancel_rx.borrow() {
            drop(mlx_guard);
            self.finalize_job(
                &job_id,
                &task,
                &created_at,
                started,
                "cancelled",
                Vec::new(),
                None,
                Some("cancelled by user".to_string()),
                true,
            )
            .await;
            guard.disarm();
            return;
        }
        self.jobs.set_status(
            &job_id,
            "running",
            "preparing Apple Silicon MLX runtime".to_string(),
        );

        let (workers_dir, outputs_dir, hf_endpoint, idle_ttl) = self.runtime_paths();
        let out_dir = outputs_dir.join(&job_id);
        if let Err(err) = fs::create_dir_all(&out_dir) {
            drop(mlx_guard);
            self.finalize_job(
                &job_id,
                &task,
                &created_at,
                started,
                "failed",
                Vec::new(),
                None,
                Some(err.to_string()),
                true,
            )
            .await;
            guard.disarm();
            return;
        }
        let _ = fs::create_dir_all(&self.cache_dir);

        if task.release_idle_llm {
            self.jobs.set_progress(
                &job_id,
                3.0,
                "releasing idle Splash LLM weights for unified memory".to_string(),
            );
            let released = self.arbiter.release_idle_models().await;
            if !released.is_empty() {
                self.jobs.push_log(
                    &job_id,
                    format!(
                        "[arbiter] released idle Splash weights: {}",
                        released.join(", ")
                    ),
                );
            }
        }

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: task.modality.clone(),
                node: "mac_local".to_string(),
                model: task.model.clone(),
                status: "running".to_string(),
                created_at: created_at.clone(),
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
                summary: Some(format!("mac-mlx {}", task.modality)),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;

        let payload = build_run_payload(&task, &out_dir);
        let timeout_dur = Duration::from_secs(task.timeout_secs.max(60));
        let deadline = tokio::time::Instant::now() + timeout_dur;

        let mut cancelled = false;
        let mut timed_out = false;
        let mut done_ok = false;
        let mut cleanup_ok = true;
        let mut run_err: Option<String> = None;

        // Try warm worker, with one automatic restart fallback if worker exited right before POST /run
        'attempt: for attempt in 0..2 {
            let port = match self
                .ensure_warm_worker(
                    &job_id,
                    &workers_dir,
                    &hf_endpoint,
                    idle_ttl,
                    &mut cancel_rx,
                )
                .await
            {
                Ok(p) => p,
                Err(err) => {
                    if *cancel_rx.borrow() || err.to_string().contains("cancelled") {
                        cancelled = true;
                    } else {
                        warn!(job_id, %err, "failed to start warm Mac MLX worker");
                        run_err = Some(err.to_string());
                    }
                    break 'attempt;
                }
            };

            let url = format!("http://127.0.0.1:{port}/run");
            let send_res = tokio::select! {
                res = self.http.post(&url).json(&payload).send() => Some(res),
                _ = cancel_rx.changed() => {
                    cancelled = true;
                    cleanup_ok = self.kill_warm_worker().await;
                    None
                }
                _ = tokio::time::sleep_until(deadline) => {
                    timed_out = true;
                    cleanup_ok = self.kill_warm_worker().await;
                    None
                }
            };

            let Some(send_res) = send_res else {
                break 'attempt;
            };

            let mut resp = match send_res {
                Ok(r) => r,
                Err(err) => {
                    if attempt == 0 {
                        warn!(job_id, %err, "warm Mac MLX worker disconnected; restarting once");
                        let _ = self.kill_warm_worker().await;
                        continue 'attempt;
                    }
                    run_err = Some(format!("warm Mac MLX worker request failed: {err}"));
                    break 'attempt;
                }
            };

            if !resp.status().is_success() {
                let code = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                run_err = Some(format!("Mac MLX worker HTTP {code}: {txt}"));
                break 'attempt;
            }

            let mut line_buf = Vec::<u8>::new();
            let mut last_step: Option<u32> = None;
            let mut last_total: Option<u32> = None;
            loop {
                let chunk_opt = tokio::select! {
                    c = resp.chunk() => Some(c),
                    _ = cancel_rx.changed() => {
                        cancelled = true;
                        cleanup_ok = self.kill_warm_worker().await;
                        None
                    }
                    _ = tokio::time::sleep_until(deadline) => {
                        timed_out = true;
                        cleanup_ok = self.kill_warm_worker().await;
                        None
                    }
                };
                let Some(chunk_res) = chunk_opt else {
                    break 'attempt;
                };
                match chunk_res {
                    Ok(Some(bytes)) => {
                        line_buf.extend_from_slice(&bytes);
                        while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                            let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                            let line = String::from_utf8_lossy(&raw_line)
                                .trim_end_matches(&['\r', '\n'][..])
                                .to_string();
                            self.process_worker_line(
                                &job_id,
                                &line,
                                &mut done_ok,
                                &mut run_err,
                                &mut last_step,
                                &mut last_total,
                            );
                        }
                    }
                    Ok(None) => {
                        if !line_buf.is_empty() {
                            let line = String::from_utf8_lossy(&line_buf)
                                .trim_end_matches(&['\r', '\n'][..])
                                .to_string();
                            self.process_worker_line(
                                &job_id,
                                &line,
                                &mut done_ok,
                                &mut run_err,
                                &mut last_step,
                                &mut last_total,
                            );
                        }
                        break;
                    }
                    Err(err) => {
                        run_err = Some(format!("Mac MLX stream error: {err}"));
                        cleanup_ok = self.kill_warm_worker().await;
                        break;
                    }
                }
            }
            break 'attempt;
        }

        drop(mlx_guard);

        if !cancelled && *cancel_rx.borrow() {
            cancelled = true;
        }
        let mut succeeded = !cancelled && !timed_out && done_ok && run_err.is_none();
        let (artifacts, primary_art) = if succeeded {
            crate::gateway::artifacts::collect_job_artifacts(&job_id, &task.modality, &out_dir)
        } else {
            (Vec::new(), None)
        };
        if succeeded && primary_art.is_none() {
            succeeded = false;
            run_err = Some(format!(
                "Mac MLX worker finished without a valid {} media artifact",
                task.modality
            ));
        }

        let (final_status, err_msg) = if cancelled {
            ("cancelled", Some("cancelled by user".to_string()))
        } else if timed_out {
            (
                "failed",
                Some(format!("timed out after {}s", task.timeout_secs)),
            )
        } else if succeeded {
            ("succeeded", None)
        } else {
            (
                "failed",
                run_err.or_else(|| Some("Mac MLX warm runner failed".to_string())),
            )
        };

        if final_status == "succeeded" {
            crate::gateway::artifacts::invalidate_gallery_meta_cache(&job_id);
            crate::gateway::artifacts::spawn_pregenerate_thumbnail_from_url(
                outputs_dir.clone(),
                job_id.clone(),
                primary_art.as_deref(),
            );
        }

        self.finalize_job(
            &job_id,
            &task,
            &created_at,
            started,
            final_status,
            artifacts,
            primary_art,
            err_msg,
            cleanup_ok,
        )
        .await;
        guard.disarm();
    }
}

fn build_run_payload(task: &MacMlxTask, out_dir: &Path) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert(
        "task".to_string(),
        serde_json::Value::String(task.modality.clone()),
    );
    map.insert(
        "model".to_string(),
        serde_json::Value::String(task.model.clone()),
    );
    map.insert(
        "out_dir".to_string(),
        serde_json::Value::String(out_dir.to_string_lossy().into_owned()),
    );

    let mut i = 0;
    while i + 1 < task.args.len() {
        let flag = task.args[i].as_str();
        let val = &task.args[i + 1];
        match flag {
            "--task" => {
                map.insert("task".to_string(), serde_json::json!(val));
                i += 2;
            }
            "--model" => {
                map.insert("model".to_string(), serde_json::json!(val));
                i += 2;
            }
            "--prompt" => {
                map.insert("prompt".to_string(), serde_json::json!(val));
                i += 2;
            }
            "--lyrics" => {
                map.insert("lyrics".to_string(), serde_json::json!(val));
                i += 2;
            }
            "--duration" => {
                if let Ok(n) = val.parse::<i64>() {
                    map.insert("duration".to_string(), serde_json::json!(n));
                }
                i += 2;
            }
            "--width" => {
                if let Ok(n) = val.parse::<i64>() {
                    map.insert("width".to_string(), serde_json::json!(n));
                }
                i += 2;
            }
            "--height" => {
                if let Ok(n) = val.parse::<i64>() {
                    map.insert("height".to_string(), serde_json::json!(n));
                }
                i += 2;
            }
            "--num-frames" => {
                if let Ok(n) = val.parse::<i64>() {
                    map.insert("num_frames".to_string(), serde_json::json!(n));
                }
                i += 2;
            }
            "--steps" => {
                if let Ok(n) = val.parse::<i64>() {
                    map.insert("steps".to_string(), serde_json::json!(n));
                }
                i += 2;
            }
            "--seed" => {
                if let Ok(n) = val.parse::<i64>() {
                    map.insert("seed".to_string(), serde_json::json!(n));
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    serde_json::Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_warm_run_payload_from_cli_args() {
        let task = MacMlxTask {
            modality: "music".to_string(),
            model: "mlx-community/MiniMax-Music3-8bit".to_string(),
            args: vec![
                "--task".into(),
                "music".into(),
                "--model".into(),
                "mlx-community/MiniMax-Music3-8bit".into(),
                "--prompt".into(),
                "warm lo-fi jazz".into(),
                "--lyrics".into(),
                "[Instrumental]".into(),
                "--duration".into(),
                "30".into(),
                "--steps".into(),
                "25".into(),
                "--seed".into(),
                "42".into(),
            ],
            release_idle_llm: false,
            timeout_secs: 1800,
        };
        let payload = build_run_payload(&task, Path::new("/tmp/mira-out"));
        assert_eq!(payload["task"], "music");
        assert_eq!(payload["model"], "mlx-community/MiniMax-Music3-8bit");
        assert_eq!(payload["prompt"], "warm lo-fi jazz");
        assert_eq!(payload["lyrics"], "[Instrumental]");
        assert_eq!(payload["duration"], 30);
        assert_eq!(payload["steps"], 25);
        assert_eq!(payload["seed"], 42);
        assert_eq!(payload["out_dir"], "/tmp/mira-out");
    }

    #[tokio::test]
    async fn early_return_queued_cancel_and_mkdir_failure_commit_before_finish() {
        let dir = std::env::temp_dir().join(format!("mira-mac-early-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let jobs = JobRegistry::new();
        let cfg_arc = Arc::new(RwLock::new(cfg));
        let runner = MacMlxRunner::new(
            Arc::clone(&cfg_arc),
            arbiter,
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );

        // 1. Queued cancel while mlx_lock is held must commit "cancelled" to SQLite before finish_job
        let held = runner.mlx_lock.lock().await;
        let jid1 = runner
            .spawn_music_job(MusicGenRequest {
                prompt: "lo-fi".into(),
                lyrics: None,
                instrumental: true,
                model: None,
                duration_sec: 10,
                steps: 10,
                seed: Some(1),
            })
            .unwrap();
        let mut ev_rx = jobs.subscribe(&jid1).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(jobs.cancel_job(&jid1));

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Ok(Ok(ev)) = tokio::time::timeout(Duration::from_millis(100), ev_rx.recv()).await
                && (ev.kind == "done" || ev.kind == "error")
            {
                break;
            }
            if jobs
                .get(&jid1)
                .is_some_and(|j| crate::jobs::is_terminal_status(&j.status))
            {
                break;
            }
        }
        assert_eq!(jobs.get(&jid1).unwrap().status, "cancelled");
        let db1 = ledger
            .get_job(&jid1)
            .unwrap()
            .expect("queued cancel must commit to SQLite before notifying finish");
        assert_eq!(db1.status, "cancelled");
        drop(held);

        // 2. create_dir_all failure (outputs_dir points to a regular file) must commit "failed"
        let blocker_file = dir.join("not-a-dir");
        fs::write(&blocker_file, b"file").unwrap();
        cfg_arc.write().unwrap().storage.outputs_dir = blocker_file.to_string_lossy().into_owned();

        let jid2 = runner
            .spawn_music_job(MusicGenRequest {
                prompt: "mkdir fail".into(),
                lyrics: None,
                instrumental: true,
                model: None,
                duration_sec: 10,
                steps: 10,
                seed: Some(2),
            })
            .unwrap();
        let deadline2 = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline2 {
            if jobs
                .get(&jid2)
                .is_some_and(|j| crate::jobs::is_terminal_status(&j.status))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert_eq!(jobs.get(&jid2).unwrap().status, "failed");
        let db2 = ledger
            .get_job(&jid2)
            .unwrap()
            .expect("create_dir_all failure must commit to SQLite");
        assert_eq!(db2.status, "failed");

        let _ = fs::remove_dir_all(&dir);
    }
}
