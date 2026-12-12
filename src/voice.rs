use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::arbiter::terminate_process_group;
use crate::config::{MiraConfig, expand_tilde, parse_duration_secs};
use crate::ledger::{JobRecord, Ledger};

pub const CUSTOM_VOICES: &[&str] = &[
    "Vivian", "Serena", "Ryan", "Aiden", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub mode: String, // "clone" | "custom"
    pub language: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_audio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeechRequest {
    pub input: String,
    #[serde(default = "default_voice")]
    pub voice: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default = "default_true")]
    pub loudnorm: bool,
    #[serde(default)]
    pub verify_asr: bool,
    #[serde(default = "default_max_retries")]
    pub max_retries: usize,
    #[serde(default = "default_min_similarity")]
    pub min_similarity: f64,
}

fn default_voice() -> String {
    "Vivian".to_string()
}

fn default_language() -> String {
    "chinese".to_string()
}

fn default_true() -> bool {
    true
}

fn default_max_retries() -> usize {
    1
}

fn default_min_similarity() -> f64 {
    0.88
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiffSpan {
    pub op: String, // "equal" | "missing" | "extra"
    pub text: String,
}

fn default_verified_status() -> String {
    "verified".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AsrVerification {
    #[serde(default = "default_true")]
    pub verified: bool,
    #[serde(default = "default_verified_status")]
    pub status: String, // "verified" | "unverified"
    pub target_text: String,
    pub recognized_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity: Option<f64>,
    pub passed: bool,
    pub attempts: usize,
    pub diff: Vec<DiffSpan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl AsrVerification {
    pub fn verified(
        target_text: String,
        recognized_text: String,
        similarity: f64,
        passed: bool,
        attempts: usize,
        diff: Vec<DiffSpan>,
    ) -> Self {
        Self {
            verified: true,
            status: "verified".to_string(),
            target_text,
            recognized_text,
            similarity: Some((similarity * 1000.0).round() / 1000.0),
            passed,
            attempts,
            diff,
            error: None,
        }
    }

    pub fn unverified(target_text: String, attempts: usize, error: String) -> Self {
        Self {
            verified: false,
            status: "unverified".to_string(),
            target_text,
            recognized_text: String::new(),
            similarity: None,
            passed: false,
            attempts,
            diff: Vec::new(),
            error: Some(error),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SpeechCandidate {
    attempt: usize,
    path: PathBuf,
    duration_sec: f64,
    rtf: f64,
    sample_rate: u32,
    verification: Option<AsrVerification>,
}

/// Select the winning TTS attempt atomically so returned audio, duration/RTF/sample_rate,
/// and ASR verification metadata always come from the exact same candidate.
/// Verified candidates strictly outrank unverified candidates; among verified candidates,
/// highest similarity wins (earlier attempt breaks ties).
fn select_speech_candidate(candidates: &[SpeechCandidate]) -> Option<&SpeechCandidate> {
    let mut best_verified: Option<(&SpeechCandidate, f64)> = None;
    for cand in candidates {
        if let Some(ref v) = cand.verification
            && v.verified
            && let Some(sim) = v.similarity
        {
            let is_better = best_verified
                .map(|(_, prev_sim)| sim > prev_sim)
                .unwrap_or(true);
            if is_better {
                best_verified = Some((cand, sim));
            }
        }
    }
    if let Some((winner, _)) = best_verified {
        return Some(winner);
    }
    candidates.first()
}

#[derive(Debug, Clone, Serialize)]
pub struct SpeechResult {
    pub job_id: String,
    pub voice: String,
    pub mode: String,
    pub artifact_url: String,
    pub artifact_path: PathBuf,
    pub duration_sec: f64,
    pub elapsed_sec: f64,
    pub rtf: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verification: Option<AsrVerification>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionResult {
    pub job_id: String,
    pub text: String,
    pub segments: Vec<TranscriptSegment>,
    pub srt: String,
    pub duration_sec: f64,
    pub elapsed_sec: f64,
    pub rtf: f64,
}

struct ManagedWorker {
    port: u16,
    child: Option<Child>,
}

pub struct VoiceManager {
    config: Arc<RwLock<MiraConfig>>,
    ledger: Arc<Ledger>,
    http: reqwest::Client,
    tts_worker: AsyncMutex<Option<ManagedWorker>>,
    asr_worker: AsyncMutex<Option<ManagedWorker>>,
    asr_timeout: Duration,
}

impl VoiceManager {
    pub fn new(config: Arc<RwLock<MiraConfig>>, ledger: Arc<Ledger>) -> Arc<Self> {
        Self::new_with_asr_timeout(config, ledger, Duration::from_secs(300))
    }

    pub(crate) fn new_with_asr_timeout(
        config: Arc<RwLock<MiraConfig>>,
        ledger: Arc<Ledger>,
        asr_timeout: Duration,
    ) -> Arc<Self> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .build()
            .expect("failed to build voice reqwest client");
        Arc::new(Self {
            config,
            ledger,
            http,
            tts_worker: AsyncMutex::new(None),
            asr_worker: AsyncMutex::new(None),
            asr_timeout,
        })
    }

    #[cfg(test)]
    pub(crate) async fn attach_external_workers_for_test(&self, tts_port: u16, asr_port: u16) {
        *self.tts_worker.lock().await = Some(ManagedWorker {
            port: tts_port,
            child: None,
        });
        *self.asr_worker.lock().await = Some(ManagedWorker {
            port: asr_port,
            child: None,
        });
    }

    fn cfg_snapshot(&self) -> MiraConfig {
        self.config.read().unwrap().clone()
    }

    /// Discover cloned voice profiles under `~/.local/share/mira/voices/<id>/` plus built-in CustomVoice presets.
    pub fn list_voices(&self) -> Vec<VoiceProfile> {
        let cfg = self.cfg_snapshot();
        let voices_dir = expand_tilde(&cfg.storage.voices_dir);
        let mut out = Vec::new();
        if voices_dir.is_dir()
            && let Ok(entries) = fs::read_dir(&voices_dir)
        {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for dir in dirs {
                let Some(id) = dir.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if id.starts_with('.') {
                    continue;
                }
                let profile_path = dir.join("profile.json");
                let default_wav = dir.join("ref.wav");
                let mut name = id.to_string();
                let mut language = "chinese".to_string();
                let mut ref_audio = if default_wav.is_file() {
                    Some(default_wav.to_string_lossy().into_owned())
                } else {
                    None
                };
                let mut ref_text: Option<String> = None;

                if profile_path.is_file()
                    && let Ok(raw) = fs::read_to_string(&profile_path)
                    && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
                {
                    if let Some(n) = val.get("name").and_then(|v| v.as_str()) {
                        name = n.to_string();
                    }
                    if let Some(l) = val.get("language").and_then(|v| v.as_str()) {
                        language = l.to_string();
                    }
                    if let Some(t) = val.get("ref_text").and_then(|v| v.as_str()) {
                        ref_text = Some(t.to_string());
                    }
                    if let Some(a) = val.get("ref_audio").and_then(|v| v.as_str()) {
                        let p = PathBuf::from(a);
                        let resolved = if p.is_absolute() { p } else { dir.join(p) };
                        if resolved.is_file() {
                            ref_audio = Some(resolved.to_string_lossy().into_owned());
                        }
                    }
                }
                if ref_audio.is_some() {
                    out.push(VoiceProfile {
                        id: id.to_string(),
                        name,
                        mode: "clone".to_string(),
                        language,
                        ref_audio,
                        ref_text,
                    });
                }
            }
        }

        for speaker in CUSTOM_VOICES {
            out.push(VoiceProfile {
                id: (*speaker).to_string(),
                name: format!("{speaker} (CustomVoice)"),
                mode: "custom".to_string(),
                language: "chinese".to_string(),
                ref_audio: None,
                ref_text: None,
            });
        }
        out
    }

    fn alloc_loopback_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }

    async fn ensure_tts_worker(&self) -> Result<u16> {
        let cfg = self.cfg_snapshot();
        if !cfg.voice.tts.enabled {
            return Err(anyhow!("TTS worker is disabled in mira.toml"));
        }
        let mut slot = self.tts_worker.lock().await;
        if let Some(worker) = slot.as_mut() {
            let alive = match worker.child.as_mut() {
                Some(child) => child.try_wait()?.is_none(),
                None => true,
            };
            if alive {
                return Ok(worker.port);
            }
            *slot = None;
        }

        let py = expand_tilde(&cfg.voice.tts.python_bin);
        if !py.is_file() {
            return Err(anyhow!("TTS python binary not found: {}", py.display()));
        }
        let script = cfg.resolve_workers_dir().join("tts_worker.py");
        if !script.is_file() {
            return Err(anyhow!("tts_worker.py not found at {}", script.display()));
        }
        let port = Self::alloc_loopback_port()?;
        let idle_secs = parse_duration_secs(&cfg.voice.tts.idle_unload, 600);
        let clone_dir = expand_tilde(&cfg.voice.tts.clone_model_dir);
        let custom_dir = expand_tilde(&cfg.voice.tts.custom_voice_model_dir);

        info!(port, script = %script.display(), "starting isolated TTS worker");
        let mut cmd = Command::new(&py);
        cmd.arg(&script)
            .arg("--port")
            .arg(port.to_string())
            .arg("--clone-model-dir")
            .arg(&clone_dir)
            .arg("--custom-voice-model-dir")
            .arg(&custom_dir)
            .arg("--idle-unload-secs")
            .arg(idle_secs.to_string())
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
        let mut child = cmd.spawn().context("failed to spawn tts_worker.py")?;
        if let Err(err) = self.wait_worker_health(port, &mut child, 45).await {
            terminate_process_group(&mut child).await;
            return Err(err);
        }
        *slot = Some(ManagedWorker {
            port,
            child: Some(child),
        });
        Ok(port)
    }

    async fn ensure_asr_worker(&self) -> Result<u16> {
        let cfg = self.cfg_snapshot();
        if !cfg.voice.asr.enabled {
            return Err(anyhow!("ASR worker is disabled in mira.toml"));
        }
        let mut slot = self.asr_worker.lock().await;
        if let Some(worker) = slot.as_mut() {
            let alive = match worker.child.as_mut() {
                Some(child) => child.try_wait()?.is_none(),
                None => true,
            };
            if alive {
                return Ok(worker.port);
            }
            *slot = None;
        }

        let py = expand_tilde(&cfg.voice.asr.python_bin);
        if !py.is_file() {
            return Err(anyhow!("ASR python binary not found: {}", py.display()));
        }
        let script = cfg.resolve_workers_dir().join("asr_worker.py");
        if !script.is_file() {
            return Err(anyhow!("asr_worker.py not found at {}", script.display()));
        }
        let port = Self::alloc_loopback_port()?;
        let idle_secs = parse_duration_secs(&cfg.voice.asr.idle_unload, 600);
        let model = expand_tilde(&cfg.voice.asr.model_id);
        let args = build_asr_worker_args(&script, port, &model, idle_secs);

        info!(port, script = %script.display(), "starting isolated ASR worker");
        let mut cmd = Command::new(&py);
        cmd.args(&args)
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
        let mut child = cmd.spawn().context("failed to spawn asr_worker.py")?;
        if let Err(err) = self.wait_worker_health(port, &mut child, 45).await {
            terminate_process_group(&mut child).await;
            return Err(err);
        }
        *slot = Some(ManagedWorker {
            port,
            child: Some(child),
        });
        Ok(port)
    }

    async fn wait_worker_health(
        &self,
        port: u16,
        child: &mut Child,
        timeout_secs: u64,
    ) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let url = format!("http://127.0.0.1:{port}/health");
        while Instant::now() < deadline {
            if let Ok(resp) = self
                .http
                .get(&url)
                .timeout(Duration::from_millis(800))
                .send()
                .await
                && resp.status().is_success()
            {
                return Ok(());
            }
            if let Ok(Some(status)) = child.try_wait() {
                return Err(anyhow!("voice worker exited early with {status}"));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        Err(anyhow!("timed out waiting for voice worker on port {port}"))
    }

    pub async fn unload_all(&self) {
        if let Some(w) = self.tts_worker.lock().await.as_ref() {
            let _ = self
                .http
                .post(format!("http://127.0.0.1:{}/unload", w.port))
                .timeout(Duration::from_secs(5))
                .send()
                .await;
        }
        if let Some(w) = self.asr_worker.lock().await.as_ref() {
            let _ = self
                .http
                .post(format!("http://127.0.0.1:{}/unload", w.port))
                .timeout(Duration::from_secs(5))
                .send()
                .await;
        }
    }

    pub async fn shutdown(&self) {
        if let Some(mut w) = self.tts_worker.lock().await.take()
            && let Some(ref mut child) = w.child
        {
            terminate_process_group(child).await;
        }
        if let Some(mut w) = self.asr_worker.lock().await.take()
            && let Some(ref mut child) = w.child
        {
            terminate_process_group(child).await;
        }
    }

    pub async fn synthesize(&self, req: SpeechRequest) -> Result<SpeechResult> {
        let text = req.input.trim().to_string();
        if text.is_empty() {
            return Err(anyhow!("input text cannot be empty"));
        }
        let voices = self.list_voices();
        let profile = voices
            .iter()
            .find(|v| v.id.eq_ignore_ascii_case(&req.voice))
            .cloned()
            .unwrap_or_else(|| VoiceProfile {
                id: req.voice.clone(),
                name: req.voice.clone(),
                mode: "custom".to_string(),
                language: req.language.clone(),
                ref_audio: None,
                ref_text: None,
            });

        let cfg = self.cfg_snapshot();
        let tts_port = self.ensure_tts_worker().await?;
        let job_id = format!("tts-{}", &Uuid::new_v4().to_string()[..8]);
        let job_dir = expand_tilde(&cfg.storage.outputs_dir).join(&job_id);
        fs::create_dir_all(&job_dir)?;

        let started = Instant::now();
        let created_at = Utc::now().to_rfc3339();
        let max_attempts = if req.verify_asr {
            1 + req.max_retries.min(3)
        } else {
            1
        };
        let base_seed = req.seed.unwrap_or(102515);
        let temp = req.temperature.unwrap_or(cfg.voice.tts.default_temperature);

        let mut candidates: Vec<SpeechCandidate> = Vec::with_capacity(max_attempts);
        // Skip per-candidate loudnorm during ASR verification retries; normalize only the winner once.
        let attempt_loudnorm = if req.verify_asr { false } else { req.loudnorm };

        for attempt in 0..max_attempts {
            let out_path = job_dir.join(format!("attempt_{attempt}.wav"));
            let payload = serde_json::json!({
                "text": text,
                "mode": profile.mode,
                "ref_audio": profile.ref_audio,
                "ref_text": profile.ref_text.clone().unwrap_or_default(),
                "speaker": profile.id,
                "instruct": req.instruct,
                "language": req.language,
                "temperature": temp,
                "max_tokens": req.max_tokens.unwrap_or(1400),
                "seed": base_seed + (attempt as i64) * 37,
                "loudnorm": attempt_loudnorm,
                "output_path": out_path.to_string_lossy(),
            });

            let resp = self
                .http
                .post(format!("http://127.0.0.1:{tts_port}/synthesize"))
                .json(&payload)
                .timeout(Duration::from_secs(180))
                .send()
                .await
                .context("TTS worker request failed")?;
            let data: serde_json::Value = resp.json().await?;
            if data.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                let err = data
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("TTS synthesis failed");
                return Err(anyhow!("{err}"));
            }

            let dur = data
                .get("duration_sec")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let rtf = data.get("rtf").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let sample_rate = data
                .get("sample_rate")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(24000);

            if req.verify_asr {
                let asr_lang = if req.language.to_ascii_lowercase().starts_with("en") {
                    "English"
                } else {
                    "Chinese"
                };
                match self.transcribe_file_internal(&out_path, asr_lang).await {
                    Ok((recognized, _, _, _)) => {
                        let target_for_diff = text.clone();
                        let recognized_for_diff = recognized.clone();
                        let (sim, diff) = tokio::task::spawn_blocking(move || {
                            compute_text_diff(&target_for_diff, &recognized_for_diff)
                        })
                        .await
                        .unwrap_or_else(|_| (0.0, Vec::new()));
                        let passed = sim >= req.min_similarity;
                        let verification = AsrVerification::verified(
                            text.clone(),
                            recognized,
                            sim,
                            passed,
                            attempt + 1,
                            diff,
                        );
                        candidates.push(SpeechCandidate {
                            attempt: attempt + 1,
                            path: out_path,
                            duration_sec: dur,
                            rtf,
                            sample_rate,
                            verification: Some(verification),
                        });
                        if passed {
                            break;
                        }
                    }
                    Err(err) => {
                        let err_msg = err.to_string();
                        warn!(
                            attempt = attempt + 1,
                            %err,
                            "ASR verification failed; recording unverified candidate without overwriting verified winners"
                        );
                        candidates.push(SpeechCandidate {
                            attempt: attempt + 1,
                            path: out_path,
                            duration_sec: dur,
                            rtf,
                            sample_rate,
                            verification: Some(AsrVerification::unverified(
                                text.clone(),
                                attempt + 1,
                                err_msg,
                            )),
                        });
                        break;
                    }
                }
            } else {
                candidates.push(SpeechCandidate {
                    attempt: attempt + 1,
                    path: out_path,
                    duration_sec: dur,
                    rtf,
                    sample_rate,
                    verification: None,
                });
                break;
            }
        }

        let chosen = select_speech_candidate(&candidates)
            .cloned()
            .ok_or_else(|| anyhow!("no audio generated"))?;
        debug!(
            job_id = %job_id,
            selected_attempt = chosen.attempt,
            total_attempts = candidates.len(),
            verified = chosen.verification.as_ref().map(|v| v.verified),
            "selected winning TTS candidate"
        );
        let final_path = job_dir.join("speech.wav");
        if req.verify_asr && req.loudnorm {
            if let Err(err) =
                apply_ffmpeg_loudnorm(&chosen.path, &final_path, chosen.sample_rate).await
            {
                warn!(%err, "final ffmpeg loudnorm failed; copying winning candidate audio");
                fs::copy(&chosen.path, &final_path)?;
            }
        } else {
            fs::copy(&chosen.path, &final_path)?;
        }

        let elapsed_sec = started.elapsed().as_secs_f64();
        let artifact_url = format!("/api/artifacts/{job_id}/speech.wav");
        let summary_verify = match chosen.verification.as_ref() {
            Some(v) if v.verified => v
                .similarity
                .map(|s| format!(" asr_sim={s:.3}"))
                .unwrap_or_default(),
            Some(_) => " asr=unverified".to_string(),
            None => String::new(),
        };

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: "tts".to_string(),
                node: "mac_local".to_string(),
                model: format!("qwen3-tts:{}:{}", profile.mode, profile.id),
                status: "succeeded".to_string(),
                created_at,
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some((elapsed_sec * 1000.0) as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: Some(chosen.rtf),
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(elapsed_sec),
                estimated_cu: None,
                artifact_path: Some(final_path.to_string_lossy().into_owned()),
                summary: Some(format!(
                    "voice={} dur={:.2}s{}",
                    profile.id, chosen.duration_sec, summary_verify
                )),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: Some(text.chars().count() as i64),
            })
            .await;

        Ok(SpeechResult {
            job_id,
            voice: profile.id,
            mode: profile.mode,
            artifact_url,
            artifact_path: final_path,
            duration_sec: chosen.duration_sec,
            elapsed_sec: (elapsed_sec * 1000.0).round() / 1000.0,
            rtf: chosen.rtf,
            verification: chosen.verification,
        })
    }

    async fn transcribe_file_internal(
        &self,
        audio_path: &Path,
        language: &str,
    ) -> Result<(String, Vec<TranscriptSegment>, f64, f64)> {
        let asr_port = self.ensure_asr_worker().await?;
        let resp = self
            .http
            .post(format!("http://127.0.0.1:{asr_port}/transcribe"))
            .json(&serde_json::json!({
                "audio_path": audio_path.to_string_lossy(),
                "language": language,
            }))
            .timeout(self.asr_timeout)
            .send()
            .await
            .context("ASR worker request failed")?;
        let data: serde_json::Value = resp.json().await?;
        if data.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            let err = data
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("ASR transcription failed");
            return Err(anyhow!("{err}"));
        }
        let text = data
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let segments: Vec<TranscriptSegment> = data
            .get("segments")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let duration_sec = data
            .get("duration_sec")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let rtf = data.get("rtf").and_then(|v| v.as_f64()).unwrap_or(0.0);
        Ok((text, segments, duration_sec, rtf))
    }

    pub async fn transcribe_bytes(
        &self,
        bytes: &[u8],
        filename: &str,
        language: &str,
    ) -> Result<TranscriptionResult> {
        let job_id = format!("asr-{}", &Uuid::new_v4().to_string()[..8]);
        let job_dir = expand_tilde(&self.cfg_snapshot().storage.outputs_dir).join(&job_id);
        fs::create_dir_all(&job_dir)?;

        let ext = Path::new(filename)
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .unwrap_or("wav");
        let audio_path = job_dir.join(format!("input.{ext}"));
        fs::write(&audio_path, bytes)?;

        let started = Instant::now();
        let created_at = Utc::now().to_rfc3339();
        let (text, segments, duration_sec, rtf) =
            self.transcribe_file_internal(&audio_path, language).await?;
        let elapsed_sec = started.elapsed().as_secs_f64();
        let srt = format_srt(&segments, &text, duration_sec);
        let txt_path = job_dir.join("transcript.txt");
        let srt_path = job_dir.join("transcript.srt");
        let _ = fs::write(&txt_path, &text);
        let _ = fs::write(&srt_path, &srt);

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: "asr".to_string(),
                node: "mac_local".to_string(),
                model: "qwen3-asr-1.7b".to_string(),
                status: "succeeded".to_string(),
                created_at,
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some((elapsed_sec * 1000.0) as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: Some(rtf),
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(elapsed_sec),
                estimated_cu: None,
                artifact_path: Some(txt_path.to_string_lossy().into_owned()),
                summary: Some(format!("dur={duration_sec:.2}s rtf={rtf:.3}")),
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: Some(text.chars().count() as i64),
            })
            .await;

        Ok(TranscriptionResult {
            job_id,
            text,
            segments,
            srt,
            duration_sec,
            elapsed_sec: (elapsed_sec * 1000.0).round() / 1000.0,
            rtf,
        })
    }
}

async fn apply_ffmpeg_loudnorm(input: &Path, output: &Path, sample_rate: u32) -> Result<()> {
    let ffmpeg_bin = if Path::new("/opt/homebrew/bin/ffmpeg").is_file() {
        PathBuf::from("/opt/homebrew/bin/ffmpeg")
    } else {
        PathBuf::from("ffmpeg")
    };
    let status = Command::new(&ffmpeg_bin)
        .args(["-loglevel", "error", "-y", "-i"])
        .arg(input)
        .args([
            "-af",
            "loudnorm=I=-18:TP=-2:LRA=9",
            "-ar",
            &sample_rate.max(8000).to_string(),
        ])
        .arg(output)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .context("failed to run ffmpeg loudnorm")?;
    if !status.status.success() {
        return Err(anyhow!(
            "ffmpeg loudnorm failed ({}): {}",
            status.status,
            String::from_utf8_lossy(&status.stderr).trim()
        ));
    }
    Ok(())
}

fn build_asr_worker_args(
    script: &Path,
    port: u16,
    model: &Path,
    idle_unload_secs: u64,
) -> Vec<String> {
    vec![
        script.to_string_lossy().into_owned(),
        "--port".to_string(),
        port.to_string(),
        "--model".to_string(),
        model.to_string_lossy().into_owned(),
        "--idle-unload-secs".to_string(),
        idle_unload_secs.to_string(),
    ]
}

fn normalize_chars(s: &str) -> Vec<char> {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

const MAX_EXACT_LCS_CELLS: usize = 4_000_000;
const WINDOWED_LCS_CHUNK: usize = 1000;

fn push_diff_char(spans: &mut Vec<DiffSpan>, op: &str, ch: char) {
    if let Some(last) = spans.last_mut()
        && last.op == op
    {
        last.text.push(ch);
        return;
    }
    spans.push(DiffSpan {
        op: op.to_string(),
        text: ch.to_string(),
    });
}

fn push_diff_slice(spans: &mut Vec<DiffSpan>, op: &str, chars: &[char]) {
    if chars.is_empty() {
        return;
    }
    if let Some(last) = spans.last_mut()
        && last.op == op
    {
        last.text.extend(chars.iter().copied());
        return;
    }
    spans.push(DiffSpan {
        op: op.to_string(),
        text: chars.iter().collect(),
    });
}

/// Linear-space forward LCS last row (`O(b.len())` memory).
fn lcs_last_row_forward(a: &[char], b: &[char]) -> Vec<u32> {
    let m = b.len();
    let mut prev = vec![0u32; m + 1];
    let mut curr = vec![0u32; m + 1];
    for &ac in a {
        curr[0] = 0;
        for j in 0..m {
            curr[j + 1] = if ac == b[j] {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev
}

/// Linear-space backward LCS first row (`O(b.len())` memory).
fn lcs_first_row_backward(a: &[char], b: &[char]) -> Vec<u32> {
    let m = b.len();
    let mut next = vec![0u32; m + 1];
    let mut curr = vec![0u32; m + 1];
    for &ac in a.iter().rev() {
        curr[m] = 0;
        for j in (0..m).rev() {
            curr[j] = if ac == b[j] {
                next[j + 1] + 1
            } else {
                next[j].max(curr[j + 1])
            };
        }
        std::mem::swap(&mut next, &mut curr);
    }
    next
}

/// Exact linear-space Hirschberg LCS diff emitter (`O(min(n, m))` memory, zero 2D matrix).
fn hirschberg_diff(a: &[char], b: &[char], spans: &mut Vec<DiffSpan>, lcs_count: &mut usize) {
    if a.is_empty() {
        push_diff_slice(spans, "extra", b);
        return;
    }
    if b.is_empty() {
        push_diff_slice(spans, "missing", a);
        return;
    }
    if a.len() == 1 {
        let target = a[0];
        if let Some(pos) = b.iter().position(|&c| c == target) {
            push_diff_slice(spans, "extra", &b[..pos]);
            push_diff_char(spans, "equal", target);
            *lcs_count += 1;
            push_diff_slice(spans, "extra", &b[pos + 1..]);
        } else {
            push_diff_char(spans, "missing", target);
            push_diff_slice(spans, "extra", b);
        }
        return;
    }
    if b.len() == 1 {
        let extra = b[0];
        if let Some(pos) = a.iter().position(|&c| c == extra) {
            push_diff_slice(spans, "missing", &a[..pos]);
            push_diff_char(spans, "equal", extra);
            *lcs_count += 1;
            push_diff_slice(spans, "missing", &a[pos + 1..]);
        } else {
            push_diff_slice(spans, "missing", a);
            push_diff_char(spans, "extra", extra);
        }
        return;
    }

    let mid = a.len() / 2;
    let split_k = {
        let left = lcs_last_row_forward(&a[..mid], b);
        let right = lcs_first_row_backward(&a[mid..], b);
        let mut best_k = 0usize;
        let mut best_score = 0u32;
        for k in 0..=b.len() {
            let score = left[k] + right[k];
            if score >= best_score {
                best_score = score;
                best_k = k;
            }
        }
        best_k
    };
    hirschberg_diff(&a[..mid], &b[..split_k], spans, lcs_count);
    hirschberg_diff(&a[mid..], &b[split_k..], spans, lcs_count);
}

/// Compute bounded linear-space LCS character similarity (0.0..=1.0) and highlight spans for Voice Studio.
pub fn compute_text_diff(target: &str, recognized: &str) -> (f64, Vec<DiffSpan>) {
    let a = normalize_chars(target);
    let b = normalize_chars(recognized);
    let n = a.len();
    let m = b.len();
    if n == 0 && m == 0 {
        return (1.0, Vec::new());
    }
    if n == 0 || m == 0 {
        let span = if n > 0 {
            DiffSpan {
                op: "missing".to_string(),
                text: a.into_iter().collect(),
            }
        } else {
            DiffSpan {
                op: "extra".to_string(),
                text: b.into_iter().collect(),
            }
        };
        return (0.0, vec![span]);
    }

    // Trim identical prefix & suffix in O(min(n, m)) time and O(1) space.
    let prefix = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..]
        .iter()
        .rev()
        .zip(b[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();

    let mut spans: Vec<DiffSpan> = Vec::new();
    let mut lcs_count = prefix + suffix;
    push_diff_slice(&mut spans, "equal", &a[..prefix]);

    let a_mid = &a[prefix..n - suffix];
    let b_mid = &b[prefix..m - suffix];

    if a_mid.len().saturating_mul(b_mid.len()) <= MAX_EXACT_LCS_CELLS {
        hirschberg_diff(a_mid, b_mid, &mut spans, &mut lcs_count);
    } else {
        // Partition extreme-length inputs into proportional bounded windows so CPU & RAM stay strictly capped.
        let windows = a_mid
            .len()
            .max(b_mid.len())
            .div_ceil(WINDOWED_LCS_CHUNK)
            .max(1);
        for w in 0..windows {
            let a_start = w * a_mid.len() / windows;
            let a_end = (w + 1) * a_mid.len() / windows;
            let b_start = w * b_mid.len() / windows;
            let b_end = (w + 1) * b_mid.len() / windows;
            hirschberg_diff(
                &a_mid[a_start..a_end],
                &b_mid[b_start..b_end],
                &mut spans,
                &mut lcs_count,
            );
        }
    }

    push_diff_slice(&mut spans, "equal", &a[n - suffix..]);

    let sim = (2.0 * lcs_count as f64) / ((n + m) as f64);
    (sim, spans)
}

fn format_srt_ts(sec: f64) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn format_srt(segments: &[TranscriptSegment], fallback_text: &str, duration_sec: f64) -> String {
    if segments.is_empty() {
        if fallback_text.trim().is_empty() {
            return String::new();
        }
        return format!(
            "1\n{} --> {}\n{}\n",
            format_srt_ts(0.0),
            format_srt_ts(duration_sec.max(1.0)),
            fallback_text.trim()
        );
    }
    let mut out = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            format_srt_ts(seg.start),
            format_srt_ts(seg.end.max(seg.start + 0.2)),
            seg.text.trim()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_diff_detects_missing_and_extra_chars() {
        let (sim, spans) = compute_text_diff("你好世界，今天天气真好！", "你好世界今天天气好");
        assert!(sim > 0.90 && sim < 1.0);
        assert!(spans.iter().any(|s| s.op == "missing" && s.text == "真"));

        let (sim2, spans2) = compute_text_diff("hello world", "hello brave world!");
        assert!(sim2 > 0.70 && sim2 < 1.0);
        assert!(spans2.iter().any(|s| s.op == "extra" && s.text == "brave"));
        let recon_target: String = spans2
            .iter()
            .filter(|s| s.op != "extra")
            .map(|s| s.text.as_str())
            .collect();
        let recon_recog: String = spans2
            .iter()
            .filter(|s| s.op != "missing")
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(recon_target, "helloworld");
        assert_eq!(recon_recog, "hellobraveworld");
    }

    #[test]
    fn text_diff_handles_large_inputs_with_bounded_memory_and_valid_reconstruction() {
        let long_a = "甲乙丙丁戊己庚辛壬癸".repeat(500);
        let mut long_b = "甲乙丙丁戊己庚辛壬癸".repeat(500);
        long_b.replace_range(30..36, "子丑");
        let (sim, spans) = compute_text_diff(&long_a, &long_b);
        assert!(sim > 0.99 && sim < 1.0, "unexpected similarity {sim}");
        let recon_a: String = spans
            .iter()
            .filter(|s| s.op != "extra")
            .map(|s| s.text.as_str())
            .collect();
        let recon_b: String = spans
            .iter()
            .filter(|s| s.op != "missing")
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(recon_a, long_a);
        assert_eq!(recon_b, long_b);
    }

    #[test]
    fn asr_worker_args_include_idle_unload_secs() {
        let args = build_asr_worker_args(
            Path::new("/tmp/asr_worker.py"),
            18099,
            Path::new("/models/qwen3-asr"),
            420,
        );
        assert!(args.windows(2).any(|w| w == ["--idle-unload-secs", "420"]));
        assert!(args.windows(2).any(|w| w == ["--port", "18099"]));
    }

    #[test]
    fn srt_timestamp_formats_correctly() {
        assert_eq!(format_srt_ts(0.0), "00:00:00,000");
        assert_eq!(format_srt_ts(65.432), "00:01:05,432");
    }

    #[test]
    fn select_speech_candidate_keeps_audio_metadata_and_verification_atomic() {
        let verified_low = SpeechCandidate {
            attempt: 1,
            path: PathBuf::from("/tmp/attempt_0.wav"),
            duration_sec: 1.75,
            rtf: 0.28,
            sample_rate: 24000,
            verification: Some(AsrVerification::verified(
                "你好世界".into(),
                "你好".into(),
                0.667,
                false,
                1,
                Vec::new(),
            )),
        };
        let unverified_timeout = SpeechCandidate {
            attempt: 2,
            path: PathBuf::from("/tmp/attempt_1.wav"),
            duration_sec: 3.40,
            rtf: 0.55,
            sample_rate: 16000,
            verification: Some(AsrVerification::unverified(
                "你好世界".into(),
                2,
                "ASR timed out".into(),
            )),
        };

        // Round 1 verified below threshold + Round 2 unverified -> must select Round 1 atomically
        let pair_1 = [verified_low.clone(), unverified_timeout.clone()];
        let chosen = select_speech_candidate(&pair_1).expect("candidate");
        assert_eq!(chosen.attempt, 1);
        assert_eq!(chosen.path, PathBuf::from("/tmp/attempt_0.wav"));
        assert_eq!(chosen.duration_sec, 1.75);
        assert_eq!(chosen.rtf, 0.28);
        assert_eq!(chosen.sample_rate, 24000);
        let v = chosen.verification.as_ref().unwrap();
        assert!(v.verified);
        assert_eq!(v.status, "verified");
        assert_eq!(v.similarity, Some(0.667));
        assert!(!v.passed);

        // Verified candidate beats earlier unverified candidate
        let pair_rev = [unverified_timeout.clone(), verified_low.clone()];
        let chosen_rev = select_speech_candidate(&pair_rev).expect("candidate");
        assert_eq!(chosen_rev.attempt, 1);
        assert_eq!(chosen_rev.path, PathBuf::from("/tmp/attempt_0.wav"));

        // All candidates unverified -> returns raw audio explicitly marked unverified with NO score
        let unverified_first = SpeechCandidate {
            attempt: 1,
            path: PathBuf::from("/tmp/raw_0.wav"),
            duration_sec: 2.1,
            rtf: 0.31,
            sample_rate: 24000,
            verification: Some(AsrVerification::unverified(
                "你好世界".into(),
                1,
                "ASR offline".into(),
            )),
        };
        let pair_unv = [unverified_first, unverified_timeout];
        let chosen_unv = select_speech_candidate(&pair_unv).expect("candidate");
        assert_eq!(chosen_unv.path, PathBuf::from("/tmp/raw_0.wav"));
        assert_eq!(chosen_unv.duration_sec, 2.1);
        let vu = chosen_unv.verification.as_ref().unwrap();
        assert!(!vu.verified);
        assert_eq!(vu.status, "unverified");
        assert_eq!(vu.similarity, None);
        assert!(!vu.passed);
        assert_eq!(vu.error.as_deref(), Some("ASR offline"));

        // Higher verified score wins over lower verified score
        let verified_higher = SpeechCandidate {
            attempt: 2,
            path: PathBuf::from("/tmp/attempt_2.wav"),
            duration_sec: 2.0,
            rtf: 0.30,
            sample_rate: 24000,
            verification: Some(AsrVerification::verified(
                "你好世界".into(),
                "你好世".into(),
                0.857,
                false,
                2,
                Vec::new(),
            )),
        };
        let pair_best = [verified_low, verified_higher];
        let chosen_best = select_speech_candidate(&pair_best).unwrap();
        assert_eq!(chosen_best.path, PathBuf::from("/tmp/attempt_2.wav"));
        assert_eq!(
            chosen_best.verification.as_ref().unwrap().similarity,
            Some(0.857)
        );
    }

    async fn spawn_mock_voice_workers(
        asr_mode: &'static str,
    ) -> (
        u16,
        u16,
        tokio::task::JoinHandle<()>,
        tokio::task::JoinHandle<()>,
    ) {
        use axum::{Json, Router, routing::post};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let tts_calls = Arc::new(AtomicUsize::new(0));
        let tts_calls_cl = Arc::clone(&tts_calls);
        let tts_app = Router::new().route(
            "/synthesize",
            post(move |Json(body): Json<serde_json::Value>| {
                let calls = Arc::clone(&tts_calls_cl);
                async move {
                    let idx = calls.fetch_add(1, Ordering::SeqCst);
                    let out_path = body["output_path"].as_str().unwrap();
                    let (bytes, dur, rtf, sr) = if idx == 0 {
                        (
                            b"RIFF-ATTEMPT-1-AUDIO".as_slice(),
                            1.75_f64,
                            0.25_f64,
                            24000_u32,
                        )
                    } else {
                        (
                            b"RIFF-ATTEMPT-2-AUDIO".as_slice(),
                            3.90_f64,
                            0.88_f64,
                            16000_u32,
                        )
                    };
                    std::fs::write(out_path, bytes).unwrap();
                    Json(serde_json::json!({
                        "ok": true,
                        "duration_sec": dur,
                        "rtf": rtf,
                        "sample_rate": sr,
                    }))
                }
            }),
        );
        let tts_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tts_port = tts_listener.local_addr().unwrap().port();
        let tts_srv = tokio::spawn(async move {
            let _ = axum::serve(tts_listener, tts_app).await;
        });

        let asr_calls = Arc::new(AtomicUsize::new(0));
        let asr_calls_cl = Arc::clone(&asr_calls);
        let asr_app = Router::new().route(
            "/transcribe",
            post(move |Json(_body): Json<serde_json::Value>| {
                let calls = Arc::clone(&asr_calls_cl);
                async move {
                    let idx = calls.fetch_add(1, Ordering::SeqCst);
                    match asr_mode {
                        "round1_low_round2_timeout" => {
                            if idx == 0 {
                                Json(serde_json::json!({
                                    "ok": true,
                                    "text": "今天天气",
                                    "segments": [],
                                    "duration_sec": 1.75,
                                    "rtf": 0.1
                                }))
                            } else {
                                tokio::time::sleep(Duration::from_millis(450)).await;
                                Json(serde_json::json!({
                                    "ok": true,
                                    "text": "late response",
                                    "segments": [],
                                    "duration_sec": 3.9,
                                    "rtf": 0.1
                                }))
                            }
                        }
                        "all_error" => Json(serde_json::json!({
                            "ok": false,
                            "error": "simulated ASR backend failure"
                        })),
                        "all_timeout" => {
                            tokio::time::sleep(Duration::from_millis(450)).await;
                            Json(serde_json::json!({
                                "ok": true,
                                "text": "too late",
                                "segments": [],
                                "duration_sec": 1.75,
                                "rtf": 0.1
                            }))
                        }
                        _ => Json(serde_json::json!({
                            "ok": true,
                            "text": "今天天气真好适合散步",
                            "segments": [],
                            "duration_sec": 1.75,
                            "rtf": 0.1
                        })),
                    }
                }
            }),
        );
        let asr_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let asr_port = asr_listener.local_addr().unwrap().port();
        let asr_srv = tokio::spawn(async move {
            let _ = axum::serve(asr_listener, asr_app).await;
        });

        (tts_port, asr_port, tts_srv, asr_srv)
    }

    #[tokio::test]
    async fn synthesize_round1_below_threshold_and_round2_timeout_keeps_round1_audio_and_verification()
     {
        let dir = std::env::temp_dir().join(format!("mira-voice-r1r2-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.voice.tts.enabled = true;
        cfg.voice.asr.enabled = true;

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let vm = VoiceManager::new_with_asr_timeout(
            Arc::new(RwLock::new(cfg)),
            Arc::clone(&ledger),
            Duration::from_millis(120),
        );
        let (tts_port, asr_port, tts_srv, asr_srv) =
            spawn_mock_voice_workers("round1_low_round2_timeout").await;
        vm.attach_external_workers_for_test(tts_port, asr_port)
            .await;

        let res = vm
            .synthesize(SpeechRequest {
                input: "今天天气真好适合散步".to_string(),
                voice: "Vivian".to_string(),
                model: None,
                language: "chinese".to_string(),
                temperature: None,
                max_tokens: None,
                seed: Some(42),
                instruct: None,
                loudnorm: false,
                verify_asr: true,
                max_retries: 1,
                min_similarity: 0.88,
            })
            .await
            .expect("synthesize must succeed with round 1 candidate");

        // Final speech.wav MUST be Attempt 1's exact audio, paired with Attempt 1's metadata & verification
        let final_bytes = fs::read(&res.artifact_path).unwrap();
        assert_eq!(final_bytes, b"RIFF-ATTEMPT-1-AUDIO");
        assert_eq!(res.duration_sec, 1.75);
        assert_eq!(res.rtf, 0.25);

        let verify = res.verification.expect("expected round 1 verification");
        assert!(verify.verified);
        assert_eq!(verify.status, "verified");
        assert!(!verify.passed);
        assert_eq!(verify.attempts, 1);
        assert_eq!(verify.recognized_text, "今天天气");
        let sim = verify
            .similarity
            .expect("verified candidate must carry similarity");
        assert!(sim > 0.5 && sim < 0.88, "unexpected similarity {sim}");
        assert!(verify.error.is_none());

        tts_srv.abort();
        asr_srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn synthesize_all_unverified_returns_raw_audio_marked_unverified_without_score() {
        for mode in ["all_error", "all_timeout"] {
            let dir =
                std::env::temp_dir().join(format!("mira-voice-unv-{mode}-{}", Uuid::new_v4()));
            fs::create_dir_all(&dir).unwrap();
            let mut cfg = MiraConfig::default();
            cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
            cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
            cfg.voice.tts.enabled = true;
            cfg.voice.asr.enabled = true;

            let ledger = Ledger::open(dir.join("mira.db")).unwrap();
            let vm = VoiceManager::new_with_asr_timeout(
                Arc::new(RwLock::new(cfg)),
                Arc::clone(&ledger),
                Duration::from_millis(120),
            );
            let (tts_port, asr_port, tts_srv, asr_srv) = spawn_mock_voice_workers(mode).await;
            vm.attach_external_workers_for_test(tts_port, asr_port)
                .await;

            let res = vm
                .synthesize(SpeechRequest {
                    input: "今天天气真好适合散步".to_string(),
                    voice: "Vivian".to_string(),
                    model: None,
                    language: "chinese".to_string(),
                    temperature: None,
                    max_tokens: None,
                    seed: Some(7),
                    instruct: None,
                    loudnorm: false,
                    verify_asr: true,
                    max_retries: 2,
                    min_similarity: 0.88,
                })
                .await
                .expect("raw audio fallback must succeed");

            let final_bytes = fs::read(&res.artifact_path).unwrap();
            assert_eq!(final_bytes, b"RIFF-ATTEMPT-1-AUDIO");
            assert_eq!(res.duration_sec, 1.75);
            assert_eq!(res.rtf, 0.25);

            let verify = res.verification.expect("must explicitly mark unverified");
            assert!(!verify.verified);
            assert_eq!(verify.status, "unverified");
            assert!(!verify.passed);
            assert_eq!(verify.similarity, None);
            assert!(verify.recognized_text.is_empty());
            assert!(verify.diff.is_empty());
            assert!(verify.error.is_some());

            // Verify serialized JSON omits similarity and explicitly states unverified
            let serialized = serde_json::to_value(&verify).unwrap();
            assert_eq!(serialized["verified"], false);
            assert_eq!(serialized["status"], "unverified");
            assert!(serialized.get("similarity").is_none());

            // Verify Ledger summary marks asr=unverified instead of attaching a score,
            // and records character count in output_chars (NOT completion_tokens)
            ledger.shutdown().await;
            let jobs = ledger.list_jobs(10, Some("tts")).unwrap();
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].completion_tokens, None);
            assert_eq!(jobs[0].output_chars, Some(10));
            let ledger_sum = ledger.summary().unwrap();
            assert_eq!(ledger_sum.total_completion_tokens, 0);
            assert_eq!(ledger_sum.total_voice_chars, Some(10));
            let summary = jobs[0].summary.as_deref().unwrap_or("");
            assert!(
                summary.contains("asr=unverified") && !summary.contains("asr_sim="),
                "unexpected ledger summary: {summary}"
            );

            tts_srv.abort();
            asr_srv.abort();
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
