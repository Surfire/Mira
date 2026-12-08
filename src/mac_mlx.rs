use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use chrono::Utc;
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex as AsyncMutex;
use tracing::{info, warn};
use uuid::Uuid;

use crate::arbiter::{Arbiter, terminate_process_group};
use crate::config::{MiraConfig, expand_tilde};
use crate::jobs::JobRegistry;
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

pub struct MacMlxRunner {
    config: Arc<RwLock<MiraConfig>>,
    cache_dir: PathBuf,
    arbiter: Arc<Arbiter>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
    /// Serialize heavy Mac MLX generative jobs so unified memory never thrashes.
    mlx_lock: AsyncMutex<()>,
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
        Arc::new(Self {
            config,
            cache_dir,
            arbiter,
            jobs,
            ledger,
            mlx_lock: AsyncMutex::new(()),
            active_pgid: Mutex::new(None),
        })
    }

    fn runtime_paths(&self) -> (PathBuf, PathBuf, String) {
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
        (workers_dir, outputs_dir, hf_endpoint)
    }

    pub async fn shutdown(&self) {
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

    async fn execute(
        self: Arc<Self>,
        job_id: String,
        task: MacMlxTask,
        mut cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) {
        self.jobs.set_progress(
            &job_id,
            1.0,
            "waiting for Apple Silicon MLX slot".to_string(),
        );
        let _guard = self.mlx_lock.lock().await;

        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let (workers_dir, outputs_dir, hf_endpoint) = self.runtime_paths();
        let out_dir = outputs_dir.join(&job_id);
        if let Err(err) = fs::create_dir_all(&out_dir) {
            self.jobs
                .finish_job(&job_id, "failed", Vec::new(), Some(err.to_string()));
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
                artifact_path: Some(out_dir.to_string_lossy().into_owned()),
                summary: Some(format!("mac-mlx {}", task.modality)),
                error: None,
            })
            .await;

        let script = workers_dir.join("mac_mlx_runner.py");
        let uv_bin = if PathBuf::from("/opt/homebrew/bin/uv").is_file() {
            PathBuf::from("/opt/homebrew/bin/uv")
        } else {
            PathBuf::from("uv")
        };

        let mut cmd = Command::new(&uv_bin);
        cmd.arg("run")
            .arg("--script")
            .arg(&script)
            .args(&task.args)
            .env("MIRA_OUT_DIR", &out_dir)
            .env("MIRA_MAC_CACHE", &self.cache_dir)
            .env("HF_HOME", self.cache_dir.join("hf"))
            .env("MODELSCOPE_CACHE", self.cache_dir.join("modelscope"))
            .env("UV_CACHE_DIR", self.cache_dir.join("uv"))
            .env("HF_ENDPOINT", &hf_endpoint)
            .env("MIRA_PREFER_MODELSCOPE", "1")
            .env(
                "UV_DEFAULT_INDEX",
                "https://pypi.tuna.tsinghua.edu.cn/simple",
            )
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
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

        let mut child = match cmd.spawn().context("failed to spawn mac_mlx_runner.py") {
            Ok(c) => c,
            Err(err) => {
                warn!(job_id, %err, "failed to launch Mac MLX runner");
                self.jobs
                    .finish_job(&job_id, "failed", Vec::new(), Some(err.to_string()));
                return;
            }
        };
        *self.active_pgid.lock().unwrap() = child.id();

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let j_out = Arc::clone(&self.jobs);
        let id_out = job_id.clone();
        let t_out = tokio::spawn(async move {
            if let Some(s) = stdout {
                let mut lines = BufReader::new(s).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
                        && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                    {
                        let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let phase = val
                            .get("phase")
                            .and_then(|v| v.as_str())
                            .unwrap_or("running")
                            .to_string();
                        j_out.set_progress(&id_out, pct, phase);
                    }
                    j_out.push_log(&id_out, line);
                }
            }
        });

        let j_err = Arc::clone(&self.jobs);
        let id_err = job_id.clone();
        let t_err = tokio::spawn(async move {
            if let Some(s) = stderr {
                let mut lines = BufReader::new(s).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    j_err.push_log(&id_err, format!("[stderr] {line}"));
                }
            }
        });

        let mut cancelled = false;
        let mut timed_out = false;
        let exit_status = tokio::select! {
            status = child.wait() => status.ok(),
            _ = cancel_rx.changed() => {
                cancelled = true;
                terminate_process_group(&mut child).await;
                None
            }
            _ = tokio::time::sleep(Duration::from_secs(task.timeout_secs.max(60))) => {
                timed_out = true;
                terminate_process_group(&mut child).await;
                None
            }
        };
        *self.active_pgid.lock().unwrap() = None;

        let _ = t_out.await;
        let _ = t_err.await;

        let mut artifacts = Vec::new();
        if !cancelled
            && !timed_out
            && exit_status.is_some_and(|s| s.success())
            && let Ok(entries) = fs::read_dir(&out_dir)
        {
            let mut names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .filter(|e| e.path().is_file())
                .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
                .collect();
            names.sort();
            artifacts = names
                .into_iter()
                .map(|n| format!("/api/artifacts/{job_id}/{n}"))
                .collect();
        }

        let elapsed = started.elapsed().as_secs_f64();
        let (final_status, err_msg) = if cancelled {
            ("cancelled", Some("cancelled by user".to_string()))
        } else if timed_out {
            (
                "failed",
                Some(format!("timed out after {}s", task.timeout_secs)),
            )
        } else if exit_status.is_some_and(|s| s.success()) {
            ("succeeded", None)
        } else {
            (
                "failed",
                Some(format!(
                    "Mac MLX runner exited with {:?}",
                    exit_status.and_then(|s| s.code())
                )),
            )
        };

        info!(
            job_id,
            modality = %task.modality,
            status = final_status,
            elapsed_s = elapsed,
            "Mac MLX job finished"
        );
        self.jobs
            .finish_job(&job_id, final_status, artifacts.clone(), err_msg.clone());
        self.ledger
            .record_job(JobRecord {
                id: job_id,
                modality: task.modality,
                node: "mac_local".to_string(),
                model: task.model,
                status: final_status.to_string(),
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
                gpu_seconds: Some((elapsed * 100.0).round() / 100.0),
                estimated_cu: None,
                artifact_path: artifacts
                    .first()
                    .cloned()
                    .or_else(|| Some(out_dir.to_string_lossy().into_owned())),
                summary: Some("mac-mlx".to_string()),
                error: err_msg,
            })
            .await;
    }
}
