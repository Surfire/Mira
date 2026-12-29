use std::fs::{self, OpenOptions};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};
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

pub const STREAM_SPEECH_SAMPLE_RATE: u32 = 24_000;

const MAX_VOICE_LOG_BYTES: u64 = 5 * 1024 * 1024;
const DEFAULT_VOICE_IDLE_UNLOAD_SECS: u64 = 600;
const HIGH_MEM_VOICE_RESIDENCY_BYTES: u64 = 64 * 1024 * 1024 * 1024;

const VAD_PROBE_UNKNOWN: u8 = 0;
const VAD_PROBE_ENERGY: u8 = 1;
const VAD_PROBE_SILERO: u8 = 2;

#[cfg(target_os = "macos")]
fn detect_host_ram_bytes_and_apple_silicon() -> (u64, bool) {
    use std::sync::OnceLock;
    static TOTAL_MEM_BYTES: OnceLock<u64> = OnceLock::new();
    let total = *TOTAL_MEM_BYTES.get_or_init(|| {
        let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
        let mut memsize: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctl(
                mib.as_mut_ptr(),
                2,
                (&mut memsize as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 { memsize } else { 0 }
    });
    (total, cfg!(target_arch = "aarch64"))
}

#[cfg(not(target_os = "macos"))]
fn detect_host_ram_bytes_and_apple_silicon() -> (u64, bool) {
    (0, false)
}

/// On >=64 GiB Apple Silicon hosts, keep voice checkpoints warm (`idle_unload_secs = 0`)
/// ONLY when `idle_unload` is unset or equals the default `10m` (600s) — never overriding
/// an explicit user setting (whether shorter like `3m` or longer like `20m`).
pub(crate) fn effective_voice_idle_unload_secs(
    raw_idle_unload: &str,
    host_ram_bytes: u64,
    is_apple_silicon: bool,
) -> u64 {
    let trimmed = raw_idle_unload.trim();
    let parsed = parse_duration_secs(trimmed, DEFAULT_VOICE_IDLE_UNLOAD_SECS);
    let is_unset_or_default = trimmed.is_empty() || parsed == DEFAULT_VOICE_IDLE_UNLOAD_SECS;
    if is_apple_silicon && host_ram_bytes >= HIGH_MEM_VOICE_RESIDENCY_BYTES && is_unset_or_default {
        0
    } else {
        parsed
    }
}

fn voice_log_path(data_dir: &Path, worker_name: &str) -> PathBuf {
    let safe: String = worker_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = if safe.is_empty() { "worker" } else { &safe };
    data_dir.join("logs").join(format!("voice-{stem}.log"))
}

fn open_voice_log_stdio(data_dir: &Path, worker_name: &str) -> (Stdio, Stdio, PathBuf) {
    let path = voice_log_path(data_dir, worker_name);
    if let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_err()
    {
        return (Stdio::null(), Stdio::null(), path);
    }
    if let Ok(meta) = fs::metadata(&path)
        && meta.len() >= MAX_VOICE_LOG_BYTES
    {
        let prev = path.with_extension("log.prev");
        let _ = fs::rename(&path, prev);
    }
    match OpenOptions::new().create(true).append(true).open(&path) {
        Ok(out_file) => match out_file.try_clone() {
            Ok(err_file) => (Stdio::from(out_file), Stdio::from(err_file), path),
            Err(_) => (Stdio::from(out_file), Stdio::null(), path),
        },
        Err(_) => (Stdio::null(), Stdio::null(), path),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoiceStyleProfile {
    pub id: String,
    pub label: String,
    pub mood: String,
    #[serde(default)]
    pub ref_text: String,
    pub audio_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_range_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voiced_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_grade: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
}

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub styles: Vec<VoiceStyleProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioQualityReport {
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub voiced_ratio: f64,
    pub dynamic_range_db: f64,
    pub peak_db: f64,
    pub clipping_ratio: f64,
    pub quality_grade: String, // "great" | "fair" | "warn"
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoicePromptCard {
    pub mood: String,
    pub label_zh: String,
    pub label_en: String,
    pub cue_zh: String,
    pub cue_en: String,
    pub text_zh: String,
    pub text_en: String,
    pub recommended_temp: f32,
    pub recommended_top_p: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateVoiceRequest {
    pub name: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub default_temperature: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpdateVoiceRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub default_style: Option<String>,
    #[serde(default)]
    pub default_temperature: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct StyleUploadOptions {
    pub style_id: Option<String>,
    pub label: Option<String>,
    pub mood: Option<String>,
    pub ref_text: Option<String>,
    pub auto_transcribe: bool,
    pub check_asr: bool,
    pub trim_start: Option<f64>,
    pub trim_end: Option<f64>,
    pub trim_silence: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repetition_penalty: Option<f32>,
    pub set_default: bool,
}

impl Default for StyleUploadOptions {
    fn default() -> Self {
        Self {
            style_id: None,
            label: None,
            mood: None,
            ref_text: None,
            auto_transcribe: false,
            check_asr: false,
            trim_start: None,
            trim_end: None,
            trim_silence: true,
            temperature: None,
            top_p: None,
            top_k: None,
            repetition_penalty: None,
            set_default: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StyleUploadResult {
    pub voice: VoiceProfile,
    pub style: VoiceStyleProfile,
    pub quality: AudioQualityReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_check: Option<AsrVerification>,
    pub asr_used: bool,
}

#[derive(Debug, Clone)]
pub enum VoiceOpError {
    BadRequest(String),
    NotFound(String),
    Conflict(String),
    Forbidden(String),
    Internal(String),
}

impl std::fmt::Display for VoiceOpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(m)
            | Self::NotFound(m)
            | Self::Conflict(m)
            | Self::Forbidden(m)
            | Self::Internal(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for VoiceOpError {}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredVoiceStyle {
    id: String,
    label: String,
    mood: String,
    ref_audio: String, // relative path inside voices/<id>/ (e.g. "styles/natural.wav" or "ref.wav")
    #[serde(default)]
    ref_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    repetition_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic_range_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    voiced_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    peak_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quality_grade: Option<String>,
    #[serde(default)]
    warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredVoiceProfile {
    name: String,
    #[serde(default = "default_language")]
    language: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_temperature: Option<f32>,
    #[serde(default)]
    styles: Vec<StoredVoiceStyle>,
}

fn builtin_profile(speaker: &str) -> VoiceProfile {
    VoiceProfile {
        id: speaker.to_string(),
        name: format!("{speaker} (CustomVoice)"),
        mode: "custom".to_string(),
        language: "chinese".to_string(),
        ref_audio: None,
        ref_text: None,
        description: None,
        default_style: None,
        default_temperature: None,
        ready: Some(true),
        styles: Vec::new(),
    }
}

pub fn is_builtin_custom_voice(id: &str) -> bool {
    let trimmed = id.trim();
    CUSTOM_VOICES
        .iter()
        .any(|c| c.eq_ignore_ascii_case(trimmed))
}

/// Validate a voice or style slug: `[a-zA-Z0-9_-]{1,48}`, rejecting `.`, `..`, `/`, `\`.
pub fn validate_voice_slug(s: &str) -> Result<String> {
    if s.is_empty() || s.len() > 48 {
        return Err(anyhow!(
            "identifier must be 1..=48 characters using only [a-zA-Z0-9_-]"
        ));
    }
    if s == "." || s == ".." || s.contains("..") || s.contains('/') || s.contains('\\') {
        return Err(anyhow!("identifier contains forbidden path characters"));
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(anyhow!(
            "identifier '{s}' must contain only ASCII letters, digits, '-' or '_'"
        ));
    }
    Ok(s.to_string())
}

/// Derive a safe ASCII slug from a display name, falling back to `voice-<8 hex>` for non-ASCII
/// names (e.g. Chinese character names) or collisions with built-in CustomVoice presets.
pub fn slugify_voice_id(name: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches(['-', '_']);
    let candidate = if trimmed.len() > 40 {
        trimmed[..40].trim_matches(['-', '_'])
    } else {
        trimmed
    };
    if candidate.is_empty()
        || is_builtin_custom_voice(candidate)
        || validate_voice_slug(candidate).is_err()
    {
        let short = &Uuid::new_v4().simple().to_string()[..8];
        format!("voice-{short}")
    } else {
        candidate.to_string()
    }
}

pub fn voice_prompt_cards() -> Vec<VoicePromptCard> {
    vec![
        VoicePromptCard {
            mood: "natural".to_string(),
            label_zh: "自然对话".to_string(),
            label_en: "Natural".to_string(),
            cue_zh: "像和老朋友聊天一样放松开口，语速平稳，句尾自然停顿。".to_string(),
            cue_en: "Speak casually as if chatting with a close friend, with relaxed pacing."
                .to_string(),
            text_zh: "今天窗外的光线真舒服，我泡了杯热茶坐下来，顺手把这周的小计划理了一遍，心情轻松多了。"
                .to_string(),
            text_en: "The light by the window feels great today. I brewed a warm cup of tea, sorted out my little plans for the week, and already feel much lighter."
                .to_string(),
            recommended_temp: 0.78,
            recommended_top_p: 0.95,
        },
        VoicePromptCard {
            mood: "enthusiastic".to_string(),
            label_zh: "热情活力".to_string(),
            label_en: "Enthusiastic".to_string(),
            cue_zh: "嘴角微扬、语调明亮，读到感叹号时把开心和能量放出来。".to_string(),
            cue_en: "Smile while speaking, lift your pitch, and bring real energy to the highlights."
                .to_string(),
            text_zh: "太棒了！刚才那个方案居然一次就成功了，速度快了一倍多，你快来看看这个效果，简直超出预期！"
                .to_string(),
            text_en: "No way, it worked on the very first try! It runs more than twice as fast now—come take a look at this result, it completely beat expectations!"
                .to_string(),
            recommended_temp: 0.88,
            recommended_top_p: 0.98,
        },
        VoicePromptCard {
            mood: "calm".to_string(),
            label_zh: "沉稳播报".to_string(),
            label_en: "Calm".to_string(),
            cue_zh: "呼吸放缓，音色稳重清晰，在逗号和句号处留出干净停顿。".to_string(),
            cue_en: "Slow your breath, keep your tone grounded and clear, and pause cleanly between clauses."
                .to_string(),
            text_zh: "夜色慢慢沉下来，城市的喧嚣也跟着安静了。深吸一口气，放慢脚步，把此刻的思绪轻轻整理好。"
                .to_string(),
            text_en: "As evening settles in, the city noise fades into quiet. Take one steady breath, slow your pace, and let every thought fall cleanly into place."
                .to_string(),
            recommended_temp: 0.65,
            recommended_top_p: 0.90,
        },
        VoicePromptCard {
            mood: "warm".to_string(),
            label_zh: "温柔治愈".to_string(),
            label_en: "Warm".to_string(),
            cue_zh: "声音放轻一些，带着安抚和陪伴的笑意，句尾柔和收住。".to_string(),
            cue_en: "Soften your delivery with gentle reassurance and a warm, comforting cadence."
                .to_string(),
            text_zh: "辛苦了一整天，先别急着忙别的，喝口温水歇一会儿吧。其实你已经做得很好了，剩下的我们慢慢来。"
                .to_string(),
            text_en: "You have worked hard all day, so pause for a moment and take a sip of warm water. You are already doing wonderfully—we can take the rest one step at a time."
                .to_string(),
            recommended_temp: 0.75,
            recommended_top_p: 0.94,
        },
        VoicePromptCard {
            mood: "playful".to_string(),
            label_zh: "俏皮轻快".to_string(),
            label_en: "Playful".to_string(),
            cue_zh: "节奏轻快有起伏，带一点神秘感和调皮的停顿。".to_string(),
            cue_en: "Keep a bouncy rhythm with lively inflection and a playful pause before the reveal."
                .to_string(),
            text_zh: "嘘，别告诉别人哦！我偷偷藏了个小惊喜在抽屉里，猜猜看是什么？提示一下，跟你最爱的味道有关！"
                .to_string(),
            text_en: "Shh, keep this between us! I hid a tiny surprise in the drawer—want to guess what it is? Here is a hint: it has your favorite flavor!"
                .to_string(),
            recommended_temp: 0.90,
            recommended_top_p: 0.98,
        },
        VoicePromptCard {
            mood: "bilingual".to_string(),
            label_zh: "中英混读".to_string(),
            label_en: "Bilingual".to_string(),
            cue_zh: "中英文切换时保持同一声线与气息，不要刻意放慢或生硬停顿。".to_string(),
            cue_en: "Switch smoothly between Chinese and English while keeping the same voice placement and rhythm."
                .to_string(),
            text_zh: "嗨，欢迎来到 Mira Studio！今天我们聊聊 voice cloning，让中文和 English 切换一样自然流畅。"
                .to_string(),
            text_en: "Hi, welcome to Mira Studio! Today we are exploring local voice cloning so switching between English and 中文 sounds completely effortless."
                .to_string(),
            recommended_temp: 0.78,
            recommended_top_p: 0.95,
        },
    ]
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
    pub style: Option<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub ddpm_steps: Option<u32>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    pub artifact_url: String,
    pub artifact_path: PathBuf,
    pub duration_sec: f64,
    pub elapsed_sec: f64,
    pub rtf: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verification: Option<AsrVerification>,
}

/// Live chunked WAV stream from `POST /synthesize_stream` (24 kHz or 48 kHz 16-bit mono PCM WAV
/// with `0xFFFFFFFF` streaming chunk sizes), proxied directly without disk or full-file RAM buffering.
#[derive(Debug)]
pub struct SpeechStreamResponse {
    pub content_type: &'static str,
    pub sample_rate: u32,
    pub voice: String,
    pub mode: String,
    pub style: Option<String>,
    pub response: reqwest::Response,
}

impl SpeechStreamResponse {
    pub fn into_response(self) -> reqwest::Response {
        self.response
    }

    pub fn bytes_stream(self) -> impl futures_util::Stream<Item = reqwest::Result<bytes::Bytes>> {
        self.response.bytes_stream()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TtsEngineKind {
    Qwen3,
    Moss,
    VoxCpm2,
}

struct ResolvedSpeechPlan {
    text: String,
    profile: VoiceProfile,
    effective_model: String,
    engine: TtsEngineKind,
    worker_mode: String,
    resolved_style_id: Option<String>,
    resolved_ref_audio: Option<String>,
    resolved_ref_text: String,
    temp: f32,
    top_p: Option<f32>,
    top_k: Option<u32>,
    repetition_penalty: Option<f32>,
    default_max_tokens: u32,
    sample_rate: u32,
    ddpm_steps: Option<u32>,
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

#[derive(Debug, Clone)]
pub(crate) struct PcmTranscribeResult {
    pub text: String,
    pub asr_ms: u64,
    pub audio_ms: u64,
    pub backend: String,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PcmCancelMeta<'a> {
    pub session_id: Option<&'a str>,
    pub generation: Option<u64>,
    pub req_seq: Option<u64>,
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
    asr_vad_probe: AtomicU8,
    profile_lock: parking_lot::Mutex<()>,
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
            asr_vad_probe: AtomicU8::new(VAD_PROBE_UNKNOWN),
            profile_lock: parking_lot::Mutex::new(()),
            asr_timeout,
        })
    }

    #[cfg(test)]
    pub(crate) async fn attach_external_workers_for_test(&self, tts_port: u16, asr_port: u16) {
        self.asr_vad_probe
            .store(VAD_PROBE_UNKNOWN, AtomicOrdering::Relaxed);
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

    fn voices_dir(&self) -> PathBuf {
        expand_tilde(&self.cfg_snapshot().storage.voices_dir)
    }

    /// Profile discovery reads directories, JSON and style files. Keep it off the API executor.
    pub async fn list_voices(&self) -> Result<Vec<VoiceProfile>> {
        let root = self.voices_dir();
        tokio::task::spawn_blocking(move || {
            let mut out = Vec::new();
            for (id, dir) in voice_directories(&root)? {
                if let Some(profile) = load_voice_profile_readonly(&id, &dir) {
                    out.push(profile);
                }
            }
            out.sort_by(|a, b| a.id.cmp(&b.id));
            out.extend(CUSTOM_VOICES.iter().map(|speaker| builtin_profile(speaker)));
            Ok(out)
        })
        .await?
    }

    pub(crate) async fn voice_count(&self) -> Result<usize> {
        let root = self.voices_dir();
        tokio::task::spawn_blocking(move || {
            let mut count = CUSTOM_VOICES.len();
            for (_, dir) in voice_directories(&root)? {
                // A legacy ref.wav is always visible. Otherwise parse exactly as for
                // listing, without resolving each style's readiness.
                if dir.join("ref.wav").is_file() || read_voice_profile(&dir).is_some() {
                    count += 1;
                }
            }
            Ok(count)
        })
        .await?
    }

    pub fn create_voice(
        &self,
        req: CreateVoiceRequest,
    ) -> std::result::Result<VoiceProfile, VoiceOpError> {
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err(VoiceOpError::BadRequest(
                "voice name must not be empty".to_string(),
            ));
        }
        if name.chars().count() > 80 {
            return Err(VoiceOpError::BadRequest(
                "voice name must be at most 80 characters".to_string(),
            ));
        }
        if let Some(t) = req.default_temperature
            && (!t.is_finite() || !(0.05..=2.0).contains(&t))
        {
            return Err(VoiceOpError::BadRequest(
                "default_temperature must be between 0.05 and 2.0".to_string(),
            ));
        }

        let voices_dir = self.voices_dir();
        fs::create_dir_all(&voices_dir)
            .map_err(|e| VoiceOpError::Internal(format!("failed to create voices dir: {e}")))?;

        let _guard = self.profile_lock.lock();
        let id = if let Some(raw_id) = req.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let validated =
                validate_voice_slug(raw_id).map_err(|e| VoiceOpError::BadRequest(e.to_string()))?;
            if is_builtin_custom_voice(&validated) {
                return Err(VoiceOpError::BadRequest(format!(
                    "voice id '{validated}' is reserved for a built-in CustomVoice preset"
                )));
            }
            if voices_dir.join(&validated).exists() {
                return Err(VoiceOpError::Conflict(format!(
                    "voice '{validated}' already exists"
                )));
            }
            validated
        } else {
            let base = slugify_voice_id(&name);
            let mut candidate = base.clone();
            while voices_dir.join(&candidate).exists() || is_builtin_custom_voice(&candidate) {
                let suffix = &Uuid::new_v4().simple().to_string()[..4];
                let prefix_len = base.len().min(43);
                let prefix = base[..prefix_len].trim_matches(['-', '_']);
                let prefix = if prefix.is_empty() { "voice" } else { prefix };
                candidate = format!("{prefix}-{suffix}");
            }
            candidate
        };

        let dir = voices_dir.join(&id);
        fs::create_dir_all(&dir)
            .map_err(|e| VoiceOpError::Internal(format!("failed to create voice dir: {e}")))?;

        let language = req
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("chinese")
            .to_string();
        let description = req
            .description
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let stored = StoredVoiceProfile {
            name,
            language,
            description,
            default_style: None,
            default_temperature: req.default_temperature,
            styles: Vec::new(),
        };
        write_stored_profile_atomic(&dir, &stored)?;
        load_voice_profile_readonly(&id, &dir).ok_or_else(|| {
            VoiceOpError::Internal("failed to reload newly created voice profile".to_string())
        })
    }

    pub fn update_voice(
        &self,
        id: &str,
        req: UpdateVoiceRequest,
    ) -> std::result::Result<VoiceProfile, VoiceOpError> {
        let voice_id = validate_mutable_voice_id(id)?;
        if let Some(t) = req.default_temperature
            && (!t.is_finite() || !(0.05..=2.0).contains(&t))
        {
            return Err(VoiceOpError::BadRequest(
                "default_temperature must be between 0.05 and 2.0".to_string(),
            ));
        }

        let voices_dir = self.voices_dir();
        let dir = voices_dir.join(&voice_id);
        let _guard = self.profile_lock.lock();
        if !dir.is_dir() {
            return Err(VoiceOpError::NotFound(format!(
                "voice '{voice_id}' not found"
            )));
        }

        let mut stored = load_or_upgrade_stored_profile(&voice_id, &dir)?;
        if let Some(name) = req.name {
            let trimmed = name.trim().to_string();
            if trimmed.is_empty() {
                return Err(VoiceOpError::BadRequest(
                    "voice name must not be empty".to_string(),
                ));
            }
            if trimmed.chars().count() > 80 {
                return Err(VoiceOpError::BadRequest(
                    "voice name must be at most 80 characters".to_string(),
                ));
            }
            stored.name = trimmed;
        }
        if let Some(lang) = req.language {
            let trimmed = lang.trim();
            if !trimmed.is_empty() {
                stored.language = trimmed.to_string();
            }
        }
        if let Some(desc) = req.description {
            let trimmed = desc.trim();
            stored.description = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(def_temp) = req.default_temperature {
            stored.default_temperature = Some(def_temp);
        }
        if let Some(def_style) = req.default_style {
            let trimmed = def_style.trim();
            if trimmed.is_empty() {
                stored.default_style = stored.styles.first().map(|s| s.id.clone());
            } else {
                let matched = stored
                    .styles
                    .iter()
                    .find(|s| s.id.eq_ignore_ascii_case(trimmed))
                    .map(|s| s.id.clone())
                    .ok_or_else(|| {
                        VoiceOpError::BadRequest(format!(
                            "style '{trimmed}' not found on voice '{voice_id}'"
                        ))
                    })?;
                stored.default_style = Some(matched);
            }
        }

        write_stored_profile_atomic(&dir, &stored)?;
        load_voice_profile_readonly(&voice_id, &dir).ok_or_else(|| {
            VoiceOpError::Internal("failed to reload updated voice profile".to_string())
        })
    }

    pub fn delete_voice(&self, id: &str) -> std::result::Result<(), VoiceOpError> {
        let voice_id = validate_mutable_voice_id(id)?;
        let voices_dir = self.voices_dir();
        let dir = voices_dir.join(&voice_id);
        let _guard = self.profile_lock.lock();
        if !dir.is_dir() {
            return Err(VoiceOpError::NotFound(format!(
                "voice '{voice_id}' not found"
            )));
        }
        let canon_root = fs::canonicalize(&voices_dir)
            .map_err(|e| VoiceOpError::Internal(format!("failed to resolve voices dir: {e}")))?;
        let canon_dir = fs::canonicalize(&dir)
            .map_err(|e| VoiceOpError::Internal(format!("failed to resolve voice dir: {e}")))?;
        if !canon_dir.starts_with(&canon_root) || canon_dir == canon_root {
            return Err(VoiceOpError::Forbidden(
                "voice directory escapes voices root".to_string(),
            ));
        }
        fs::remove_dir_all(&canon_dir)
            .map_err(|e| VoiceOpError::Internal(format!("failed to delete voice dir: {e}")))?;
        Ok(())
    }

    pub async fn upsert_voice_style(
        &self,
        id: &str,
        audio_bytes: &[u8],
        orig_filename: &str,
        opts: StyleUploadOptions,
    ) -> std::result::Result<StyleUploadResult, VoiceOpError> {
        let voice_id = validate_mutable_voice_id(id)?;
        if audio_bytes.is_empty() {
            return Err(VoiceOpError::BadRequest(
                "uploaded audio file must not be empty".to_string(),
            ));
        }
        validate_prosody_params(
            opts.temperature,
            opts.top_p,
            opts.top_k,
            opts.repetition_penalty,
        )?;

        let voices_dir = self.voices_dir();
        let voice_dir = voices_dir.join(&voice_id);
        let (voice_lang, existing_style_ids) = {
            let _guard = self.profile_lock.lock();
            if !voice_dir.is_dir() {
                return Err(VoiceOpError::NotFound(format!(
                    "voice '{voice_id}' not found"
                )));
            }
            let stored = load_or_upgrade_stored_profile(&voice_id, &voice_dir)?;
            let ids: Vec<String> = stored.styles.iter().map(|s| s.id.clone()).collect();
            (stored.language, ids)
        };

        let mood = opts
            .mood
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("natural")
            .to_ascii_lowercase();
        let style_id = if let Some(raw_sid) = opts
            .style_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            validate_voice_slug(raw_sid).map_err(|e| VoiceOpError::BadRequest(e.to_string()))?
        } else {
            let base = if validate_voice_slug(&mood).is_ok() {
                mood.clone()
            } else {
                let derived = opts
                    .label
                    .as_deref()
                    .map(slugify_style_id)
                    .unwrap_or_else(|| "style".to_string());
                if derived.is_empty() {
                    "style".to_string()
                } else {
                    derived
                }
            };
            if !existing_style_ids
                .iter()
                .any(|s| s.eq_ignore_ascii_case(&base))
            {
                base
            } else {
                let mut n = 2usize;
                loop {
                    let cand = format!("{base}-{n}");
                    if !existing_style_ids
                        .iter()
                        .any(|s| s.eq_ignore_ascii_case(&cand))
                    {
                        break cand;
                    }
                    n += 1;
                }
            }
        };

        let label = opts
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| style_id.clone());

        let styles_dir = voice_dir.join("styles");
        fs::create_dir_all(&styles_dir)
            .map_err(|e| VoiceOpError::Internal(format!("failed to create styles dir: {e}")))?;
        let dest_wav = styles_dir.join(format!("{style_id}.wav"));

        let mut quality = standardize_voice_audio(
            audio_bytes,
            orig_filename,
            &dest_wav,
            opts.trim_start,
            opts.trim_end,
            opts.trim_silence,
        )
        .await?;

        let cfg = self.cfg_snapshot();
        let asr_lang = if voice_lang.to_ascii_lowercase().starts_with("en") {
            "English"
        } else {
            "Chinese"
        };
        let mut ref_text = opts
            .ref_text
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let mut asr_used = false;
        let mut asr_check: Option<AsrVerification> = None;

        if ref_text.is_empty() && opts.auto_transcribe && cfg.voice.asr.enabled {
            match self.transcribe_file_internal(&dest_wav, asr_lang).await {
                Ok((recognized, _, _, _)) => {
                    let trimmed = recognized.trim().to_string();
                    if !trimmed.is_empty() {
                        ref_text = trimmed;
                        asr_used = true;
                    } else if !quality.warnings.iter().any(|w| w == "asr_empty") {
                        quality.warnings.push("asr_empty".to_string());
                    }
                }
                Err(err) => {
                    warn!(voice = %voice_id, style = %style_id, %err, "auto_transcribe failed; saving style with warning");
                    if !quality
                        .warnings
                        .iter()
                        .any(|w| w == "asr_transcribe_failed")
                    {
                        quality.warnings.push("asr_transcribe_failed".to_string());
                    }
                }
            }
        } else if !ref_text.is_empty() && opts.check_asr && cfg.voice.asr.enabled {
            match self.transcribe_file_internal(&dest_wav, asr_lang).await {
                Ok((recognized, _, _, _)) => {
                    let target_for_diff = ref_text.clone();
                    let recog_for_diff = recognized.clone();
                    let (sim, diff) = tokio::task::spawn_blocking(move || {
                        compute_text_diff(&target_for_diff, &recog_for_diff)
                    })
                    .await
                    .unwrap_or_else(|_| (0.0, Vec::new()));
                    let passed = sim >= 0.85;
                    asr_used = true;
                    asr_check = Some(AsrVerification::verified(
                        ref_text.clone(),
                        recognized,
                        sim,
                        passed,
                        1,
                        diff,
                    ));
                }
                Err(err) => {
                    warn!(voice = %voice_id, style = %style_id, %err, "ASR read-check failed; saving style as unverified");
                    asr_check = Some(AsrVerification::unverified(
                        ref_text.clone(),
                        1,
                        err.to_string(),
                    ));
                }
            }
        }

        let created_at = Utc::now().to_rfc3339();
        let stored_style = StoredVoiceStyle {
            id: style_id.clone(),
            label,
            mood,
            ref_audio: format!("styles/{style_id}.wav"),
            ref_text,
            temperature: opts.temperature,
            top_p: opts.top_p,
            top_k: opts.top_k,
            repetition_penalty: opts.repetition_penalty,
            duration_sec: Some(quality.duration_sec),
            dynamic_range_db: Some(quality.dynamic_range_db),
            voiced_ratio: Some(quality.voiced_ratio),
            peak_db: Some(quality.peak_db),
            quality_grade: Some(quality.quality_grade.clone()),
            warnings: quality.warnings.clone(),
            created_at: Some(created_at),
        };
        let api_style = stored_style.to_api(&voice_id);

        let voice = {
            let _guard = self.profile_lock.lock();
            let mut stored = load_or_upgrade_stored_profile(&voice_id, &voice_dir)?;
            if let Some(existing) = stored
                .styles
                .iter_mut()
                .find(|s| s.id.eq_ignore_ascii_case(&style_id))
            {
                *existing = stored_style;
            } else {
                stored.styles.push(stored_style);
            }
            if opts.set_default || stored.default_style.is_none() || stored.styles.len() == 1 {
                stored.default_style = Some(style_id.clone());
            }
            write_stored_profile_atomic(&voice_dir, &stored)?;
            load_voice_profile_readonly(&voice_id, &voice_dir).ok_or_else(|| {
                VoiceOpError::Internal(
                    "failed to reload voice profile after style save".to_string(),
                )
            })?
        };

        Ok(StyleUploadResult {
            voice,
            style: api_style,
            quality,
            asr_check,
            asr_used,
        })
    }

    pub fn delete_voice_style(
        &self,
        id: &str,
        style_id: &str,
    ) -> std::result::Result<VoiceProfile, VoiceOpError> {
        let voice_id = validate_mutable_voice_id(id)?;
        let sid =
            validate_voice_slug(style_id).map_err(|e| VoiceOpError::BadRequest(e.to_string()))?;

        let voices_dir = self.voices_dir();
        let dir = voices_dir.join(&voice_id);
        let _guard = self.profile_lock.lock();
        if !dir.is_dir() {
            return Err(VoiceOpError::NotFound(format!(
                "voice '{voice_id}' not found"
            )));
        }

        let mut stored = load_or_upgrade_stored_profile(&voice_id, &dir)?;
        let Some(pos) = stored
            .styles
            .iter()
            .position(|s| s.id.eq_ignore_ascii_case(&sid))
        else {
            return Err(VoiceOpError::NotFound(format!(
                "style '{sid}' not found on voice '{voice_id}'"
            )));
        };
        let removed = stored.styles.remove(pos);

        if let Some(audio_path) =
            resolve_contained_style_file(&voices_dir, &dir, &removed.ref_audio)
        {
            let _ = fs::remove_file(&audio_path);
        }

        if stored
            .default_style
            .as_deref()
            .is_some_and(|d| d.eq_ignore_ascii_case(&removed.id))
        {
            stored.default_style = stored.styles.first().map(|s| s.id.clone());
        }
        write_stored_profile_atomic(&dir, &stored)?;
        load_voice_profile_readonly(&voice_id, &dir).ok_or_else(|| {
            VoiceOpError::Internal("failed to reload voice profile after style delete".to_string())
        })
    }

    /// Strictly resolve and canonicalize a style's audio path inside `voices_dir`.
    pub fn resolve_style_audio_path(
        &self,
        id: &str,
        style_id: &str,
    ) -> std::result::Result<PathBuf, VoiceOpError> {
        let voice_id =
            validate_voice_slug(id).map_err(|e| VoiceOpError::BadRequest(e.to_string()))?;
        let sid =
            validate_voice_slug(style_id).map_err(|e| VoiceOpError::BadRequest(e.to_string()))?;
        if is_builtin_custom_voice(&voice_id) {
            return Err(VoiceOpError::NotFound(format!(
                "built-in voice '{voice_id}' does not have local reference audio"
            )));
        }

        let voices_dir = self.voices_dir();
        let dir = voices_dir.join(&voice_id);
        if !dir.is_dir() {
            return Err(VoiceOpError::NotFound(format!(
                "voice '{voice_id}' not found"
            )));
        }
        let canon_root = fs::canonicalize(&voices_dir)
            .map_err(|_| VoiceOpError::NotFound("voices directory not found".to_string()))?;

        // Check profile.json styles first
        let profile_path = dir.join("profile.json");
        if profile_path.is_file()
            && let Ok(raw) = fs::read_to_string(&profile_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(styles_arr) = val.get("styles").and_then(|v| v.as_array()) {
                for item in styles_arr {
                    if let Ok(st) = serde_json::from_value::<StoredVoiceStyle>(item.clone())
                        && st.id.eq_ignore_ascii_case(&sid)
                    {
                        return canonicalize_contained_audio(&canon_root, &dir, &st.ref_audio);
                    }
                }
                return Err(VoiceOpError::NotFound(format!(
                    "style '{sid}' not found on voice '{voice_id}'"
                )));
            }
            // Legacy profile.json without styles[]
            if sid.eq_ignore_ascii_case("default")
                && let Some(raw_ref) = val.get("ref_audio").and_then(|v| v.as_str())
            {
                return canonicalize_contained_audio(&canon_root, &dir, raw_ref);
            }
        }

        // Legacy ref.wav fallback for "default"
        if sid.eq_ignore_ascii_case("default") {
            let legacy_wav = dir.join("ref.wav");
            if legacy_wav.is_file() {
                return canonicalize_contained_audio(&canon_root, &dir, "ref.wav");
            }
        }

        Err(VoiceOpError::NotFound(format!(
            "style '{sid}' audio not found on voice '{voice_id}'"
        )))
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
        let (host_ram, is_apple_si) = detect_host_ram_bytes_and_apple_silicon();
        let idle_secs =
            effective_voice_idle_unload_secs(&cfg.voice.tts.idle_unload, host_ram, is_apple_si);
        let clone_dir = expand_tilde(&cfg.voice.tts.clone_model_dir);
        let custom_dir = expand_tilde(&cfg.voice.tts.custom_voice_model_dir);
        let moss_dir = if cfg.voice.tts.moss_model_dir.trim().is_empty() {
            PathBuf::new()
        } else {
            expand_tilde(&cfg.voice.tts.moss_model_dir)
        };
        let moss_ref = if cfg.voice.tts.moss_default_ref_audio.trim().is_empty() {
            PathBuf::new()
        } else {
            expand_tilde(&cfg.voice.tts.moss_default_ref_audio)
        };
        let voxcpm2_dir = if cfg.voice.tts.voxcpm2_model_dir.trim().is_empty() {
            PathBuf::new()
        } else {
            expand_tilde(&cfg.voice.tts.voxcpm2_model_dir)
        };
        let args = build_tts_worker_args(TtsWorkerArgs {
            script: &script,
            port,
            clone_dir: &clone_dir,
            custom_dir: &custom_dir,
            moss_dir: &moss_dir,
            moss_default_ref_audio: &moss_ref,
            voxcpm2_dir: &voxcpm2_dir,
            idle_unload_secs: idle_secs,
        });

        let data_dir = expand_tilde(&cfg.storage.data_dir);
        let (stdout_io, stderr_io, log_path) = open_voice_log_stdio(&data_dir, "tts");

        info!(
            port,
            script = %script.display(),
            log = %log_path.display(),
            "starting isolated TTS worker"
        );
        let mut cmd = Command::new(&py);
        cmd.args(&args)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(stdout_io)
            .stderr(stderr_io)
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
            warn!(
                port,
                log = %log_path.display(),
                error = %err,
                "isolated TTS worker failed to become healthy"
            );
            terminate_process_group(&mut child).await;
            return Err(err);
        }
        *slot = Some(ManagedWorker {
            port,
            child: Some(child),
        });
        Ok(port)
    }

    pub(crate) async fn ensure_asr_worker_port(&self) -> Result<u16> {
        self.ensure_asr_worker().await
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
        let (host_ram, is_apple_si) = detect_host_ram_bytes_and_apple_silicon();
        let idle_secs =
            effective_voice_idle_unload_secs(&cfg.voice.asr.idle_unload, host_ram, is_apple_si);
        let model = expand_tilde(&cfg.voice.asr.model_id);
        let streaming_backend = cfg.voice.asr.normalized_streaming_backend();
        let streaming_model_dir = expand_tilde(cfg.voice.asr.streaming_model_dir.trim());
        let streaming_threads = cfg.voice.asr.clamped_streaming_threads();
        let args = build_asr_worker_args(
            &script,
            port,
            &model,
            idle_secs,
            streaming_backend,
            &streaming_model_dir,
            streaming_threads,
        );

        let data_dir = expand_tilde(&cfg.storage.data_dir);
        let (stdout_io, stderr_io, log_path) = open_voice_log_stdio(&data_dir, "asr");

        info!(
            port,
            script = %script.display(),
            log = %log_path.display(),
            "starting isolated ASR worker"
        );
        let mut cmd = Command::new(&py);
        cmd.args(&args)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(stdout_io)
            .stderr(stderr_io)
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
            warn!(
                port,
                log = %log_path.display(),
                error = %err,
                "isolated ASR worker failed to become healthy"
            );
            terminate_process_group(&mut child).await;
            return Err(err);
        }
        *slot = Some(ManagedWorker {
            port,
            child: Some(child),
        });
        self.asr_vad_probe
            .store(VAD_PROBE_UNKNOWN, AtomicOrdering::Relaxed);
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
        self.asr_vad_probe
            .store(VAD_PROBE_UNKNOWN, AtomicOrdering::Relaxed);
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

    async fn resolve_speech_plan(
        &self,
        req: &SpeechRequest,
    ) -> std::result::Result<ResolvedSpeechPlan, VoiceOpError> {
        let text = req.input.trim().to_string();
        if text.is_empty() {
            return Err(VoiceOpError::BadRequest(
                "input text cannot be empty".to_string(),
            ));
        }

        let sample_rate = match req.sample_rate {
            None => STREAM_SPEECH_SAMPLE_RATE,
            Some(24_000) => 24_000,
            Some(48_000) => 48_000,
            Some(sr) => {
                return Err(VoiceOpError::BadRequest(format!(
                    "unsupported sample_rate {sr}; allowed: 24000, 48000"
                )));
            }
        };

        let ddpm_steps = match req.ddpm_steps {
            None => None,
            Some(steps) if (2..=30).contains(&steps) => Some(steps),
            Some(steps) => {
                return Err(VoiceOpError::BadRequest(format!(
                    "ddpm_steps must be between 2 and 30 (got {steps})"
                )));
            }
        };

        let cfg = self.cfg_snapshot();
        let (effective_model, engine) =
            resolve_tts_model_and_engine(req.model.as_deref(), &cfg.voice.tts.default_model);
        if engine == TtsEngineKind::Moss && cfg.voice.tts.moss_model_dir.trim().is_empty() {
            return Err(VoiceOpError::BadRequest(format!(
                "MOSS-TTS requested via model '{}' but [voice.tts].moss_model_dir is not configured in mira.toml",
                effective_model
            )));
        }
        if engine == TtsEngineKind::VoxCpm2 && cfg.voice.tts.voxcpm2_model_dir.trim().is_empty() {
            return Err(VoiceOpError::BadRequest(format!(
                "VoxCPM2 requested via model '{}' but [voice.tts].voxcpm2_model_dir is not configured in mira.toml",
                effective_model
            )));
        }

        let trimmed_voice = req.voice.trim();
        let has_instruct = req
            .instruct
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let is_voxcpm2_design_alias = engine == TtsEngineKind::VoxCpm2
            && (trimmed_voice.is_empty()
                || trimmed_voice.eq_ignore_ascii_case("design")
                || trimmed_voice.eq_ignore_ascii_case("auto"));

        let profile = if is_voxcpm2_design_alias {
            let design_id = if trimmed_voice.is_empty() {
                "design".to_string()
            } else {
                trimmed_voice.to_string()
            };
            VoiceProfile {
                id: design_id.clone(),
                name: design_id,
                mode: "custom".to_string(),
                language: req.language.clone(),
                ref_audio: None,
                ref_text: None,
                description: None,
                default_style: None,
                default_temperature: None,
                ready: Some(true),
                styles: Vec::new(),
            }
        } else if let Some(speaker) = CUSTOM_VOICES
            .iter()
            .find(|v| v.eq_ignore_ascii_case(trimmed_voice))
        {
            builtin_profile(speaker)
        } else {
            self.list_voices()
                .await
                .map_err(|e| VoiceOpError::Internal(e.to_string()))?
                .into_iter()
                .find(|v| v.id.eq_ignore_ascii_case(trimmed_voice))
                .unwrap_or_else(|| VoiceProfile {
                    id: req.voice.clone(),
                    name: req.voice.clone(),
                    mode: "custom".to_string(),
                    language: req.language.clone(),
                    ref_audio: None,
                    ref_text: None,
                    description: None,
                    default_style: None,
                    default_temperature: None,
                    ready: Some(true),
                    styles: Vec::new(),
                })
        };

        let mut resolved_style_id: Option<String> = None;
        let mut resolved_ref_audio: Option<String> = None;
        let mut resolved_ref_text: String = profile.ref_text.clone().unwrap_or_default();
        let mut style_temp: Option<f32> = None;
        let mut style_top_p: Option<f32> = None;
        let mut style_top_k: Option<u32> = None;
        let mut style_rep_pen: Option<f32> = None;

        if profile.mode == "clone" {
            let unrecorded = profile.ready == Some(false)
                || (profile.styles.is_empty() && profile.ref_audio.is_none());
            if unrecorded {
                if engine == TtsEngineKind::VoxCpm2 && has_instruct {
                    // VoxCPM2 Voice Design mode: synthesize purely from `instruct` without ref audio.
                    resolved_ref_audio = None;
                    resolved_ref_text.clear();
                } else {
                    return Err(VoiceOpError::BadRequest(format!(
                        "voice '{}' has no recorded reference styles yet; record or upload a style before synthesizing",
                        profile.id
                    )));
                }
            } else {
                let chosen_style: Option<&VoiceStyleProfile> = if let Some(req_style) = req
                    .style
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let matched = profile
                        .styles
                        .iter()
                        .find(|s| s.id.eq_ignore_ascii_case(req_style));
                    if matched.is_none() {
                        let avail: Vec<&str> =
                            profile.styles.iter().map(|s| s.id.as_str()).collect();
                        return Err(VoiceOpError::NotFound(format!(
                            "style '{}' not found on voice '{}' (available: {})",
                            req_style,
                            profile.id,
                            avail.join(", ")
                        )));
                    }
                    matched
                } else if let Some(ref def_id) = profile.default_style {
                    profile
                        .styles
                        .iter()
                        .find(|s| s.id.eq_ignore_ascii_case(def_id))
                        .or_else(|| profile.styles.first())
                } else {
                    profile.styles.first()
                };

                if let Some(st) = chosen_style {
                    let disk_path = self.resolve_style_audio_path(&profile.id, &st.id)?;
                    resolved_ref_audio = Some(disk_path.to_string_lossy().into_owned());
                    if !st.ref_text.is_empty() {
                        resolved_ref_text = st.ref_text.clone();
                    }
                    resolved_style_id = Some(st.id.clone());
                    style_temp = st.temperature;
                    style_top_p = st.top_p;
                    style_top_k = st.top_k;
                    style_rep_pen = st.repetition_penalty;
                } else if let Some(ref legacy_path) = profile.ref_audio {
                    resolved_ref_audio = Some(legacy_path.clone());
                } else {
                    return Err(VoiceOpError::BadRequest(format!(
                        "voice '{}' has no playable reference audio",
                        profile.id
                    )));
                }
            }
        }

        if engine == TtsEngineKind::Moss
            && resolved_ref_audio.is_none()
            && !cfg.voice.tts.moss_default_ref_audio.trim().is_empty()
        {
            resolved_ref_audio = Some(
                expand_tilde(&cfg.voice.tts.moss_default_ref_audio)
                    .to_string_lossy()
                    .into_owned(),
            );
        }

        let worker_mode = match engine {
            TtsEngineKind::Moss => "moss".to_string(),
            TtsEngineKind::VoxCpm2 => "voxcpm2".to_string(),
            TtsEngineKind::Qwen3 => profile.mode.clone(),
        };

        let temp = req
            .temperature
            .or(style_temp)
            .or(profile.default_temperature)
            .unwrap_or(if engine == TtsEngineKind::Moss {
                0.8
            } else {
                cfg.voice.tts.default_temperature
            });
        let top_p = req.top_p.or(style_top_p);
        let top_k = req.top_k.or(style_top_k);
        let repetition_penalty = req.repetition_penalty.or(style_rep_pen);
        let default_max_tokens = match engine {
            TtsEngineKind::Moss => 375,
            TtsEngineKind::VoxCpm2 => 500,
            TtsEngineKind::Qwen3 => 1400,
        };

        Ok(ResolvedSpeechPlan {
            text,
            profile,
            effective_model,
            engine,
            worker_mode,
            resolved_style_id,
            resolved_ref_audio,
            resolved_ref_text,
            temp,
            top_p,
            top_k,
            repetition_penalty,
            default_max_tokens,
            sample_rate,
            ddpm_steps,
        })
    }

    /// Stream live 24 kHz or 48 kHz 16-bit mono PCM WAV audio (`0xFFFFFFFF` streaming WAV header +
    /// chunked PCM16LE frames) directly from `POST /synthesize_stream` without buffering on disk or in RAM.
    pub async fn synthesize_speech_stream(
        &self,
        req: SpeechRequest,
    ) -> std::result::Result<SpeechStreamResponse, VoiceOpError> {
        let plan = self.resolve_speech_plan(&req).await?;
        let tts_port = self
            .ensure_tts_worker()
            .await
            .map_err(|e| VoiceOpError::Internal(e.to_string()))?;

        let mut payload = serde_json::json!({
            "text": plan.text,
            "mode": plan.worker_mode,
            "ref_audio": plan.resolved_ref_audio,
            "ref_text": plan.resolved_ref_text,
            "speaker": plan.profile.id,
            "instruct": req.instruct,
            "language": req.language,
            "temperature": plan.temp,
            "max_tokens": req.max_tokens.unwrap_or(plan.default_max_tokens),
            "seed": req.seed,
            "loudnorm": req.loudnorm,
            "sample_rate": plan.sample_rate,
        });
        if let Some(obj) = payload.as_object_mut() {
            if let Some(v) = plan.top_p {
                obj.insert("top_p".to_string(), serde_json::json!(v));
            }
            if let Some(v) = plan.top_k {
                obj.insert("top_k".to_string(), serde_json::json!(v));
            }
            if let Some(v) = plan.repetition_penalty {
                obj.insert("repetition_penalty".to_string(), serde_json::json!(v));
            }
            if let Some(v) = plan.ddpm_steps {
                obj.insert("ddpm_steps".to_string(), serde_json::json!(v));
            }
        }

        // Bound ONLY time-to-headers (120s for cold model load + first chunk); never set a total
        // reqwest body timeout on `RequestBuilder` so long (>180s) Read-Aloud streams never cut off!
        let send_fut = self
            .http
            .post(format!("http://127.0.0.1:{tts_port}/synthesize_stream"))
            .json(&payload)
            .send();
        let resp = tokio::time::timeout(Duration::from_secs(120), send_fut)
            .await
            .map_err(|_| {
                VoiceOpError::Internal(
                    "timed out waiting for TTS streaming worker response headers".to_string(),
                )
            })?
            .map_err(|e| {
                VoiceOpError::Internal(format!("TTS streaming worker request failed: {e}"))
            })?;

        let status = resp.status();
        if !status.is_success() {
            let body_txt = tokio::time::timeout(Duration::from_secs(10), resp.text())
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or_default();
            let err_msg = serde_json::from_str::<serde_json::Value>(&body_txt)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| e.as_str())
                        .map(ToString::to_string)
                })
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    let trimmed = body_txt.trim();
                    if trimmed.is_empty() {
                        format!("TTS streaming synthesis failed (HTTP {status})")
                    } else {
                        trimmed.to_string()
                    }
                });
            return Err(match status.as_u16() {
                400 => VoiceOpError::BadRequest(err_msg),
                403 => VoiceOpError::Forbidden(err_msg),
                404 => VoiceOpError::NotFound(err_msg),
                409 => VoiceOpError::Conflict(err_msg),
                _ => VoiceOpError::Internal(err_msg),
            });
        }

        Ok(SpeechStreamResponse {
            content_type: "audio/wav",
            sample_rate: plan.sample_rate,
            voice: plan.profile.id,
            mode: plan.worker_mode,
            style: plan.resolved_style_id,
            response: resp,
        })
    }

    pub async fn synthesize(&self, req: SpeechRequest) -> Result<SpeechResult> {
        let ResolvedSpeechPlan {
            text,
            profile,
            effective_model,
            engine,
            worker_mode,
            resolved_style_id,
            resolved_ref_audio,
            resolved_ref_text,
            temp,
            top_p,
            top_k,
            repetition_penalty,
            default_max_tokens,
            sample_rate: _stream_sample_rate,
            ddpm_steps,
        } = self
            .resolve_speech_plan(&req)
            .await
            .map_err(|e| anyhow!("{e}"))?;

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

        let mut candidates: Vec<SpeechCandidate> = Vec::with_capacity(max_attempts);
        // Skip per-candidate loudnorm during ASR verification retries; normalize only the winner once.
        let attempt_loudnorm = if req.verify_asr { false } else { req.loudnorm };

        for attempt in 0..max_attempts {
            let out_path = job_dir.join(format!("attempt_{attempt}.wav"));
            let mut payload = serde_json::json!({
                "text": text,
                "mode": worker_mode,
                "ref_audio": resolved_ref_audio,
                "ref_text": resolved_ref_text,
                "speaker": profile.id,
                "instruct": req.instruct,
                "language": req.language,
                "temperature": temp,
                "max_tokens": req.max_tokens.unwrap_or(default_max_tokens),
                "seed": base_seed + (attempt as i64) * 37,
                "loudnorm": attempt_loudnorm,
                "output_path": out_path.to_string_lossy(),
            });
            if let Some(obj) = payload.as_object_mut() {
                if let Some(v) = top_p {
                    obj.insert("top_p".to_string(), serde_json::json!(v));
                }
                if let Some(v) = top_k {
                    obj.insert("top_k".to_string(), serde_json::json!(v));
                }
                if let Some(v) = repetition_penalty {
                    obj.insert("repetition_penalty".to_string(), serde_json::json!(v));
                }
                if let Some(v) = req.sample_rate {
                    obj.insert("sample_rate".to_string(), serde_json::json!(v));
                }
                if let Some(v) = ddpm_steps {
                    obj.insert("ddpm_steps".to_string(), serde_json::json!(v));
                }
            }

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

        let ledger_model = match engine {
            TtsEngineKind::Moss | TtsEngineKind::VoxCpm2 => {
                format!("{effective_model}:{}", profile.id)
            }
            TtsEngineKind::Qwen3 => format!("qwen3-tts:{}:{}", profile.mode, profile.id),
        };

        self.ledger
            .record_job(JobRecord {
                id: job_id.clone(),
                modality: "tts".to_string(),
                node: "mac_local".to_string(),
                model: ledger_model,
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
            mode: worker_mode,
            style: resolved_style_id,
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

    /// Fire-and-forget cooperative cancellation fence for an active WS streaming session.
    /// Never spawns an ASR worker process if one is not already running.
    pub(crate) fn cancel_asr_session(self: &Arc<Self>, session_id: &str, min_valid_gen: u64) {
        let sid = session_id.trim();
        if sid.is_empty() {
            return;
        }
        let known_port = match self.asr_worker.try_lock() {
            Ok(guard) => match guard.as_ref() {
                Some(w) if w.port > 0 => Some(w.port),
                _ => return,
            },
            Err(_) => None,
        };
        let Ok(rt_handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let sid_owned = sid.to_string();
        if let Some(port) = known_port {
            let http = self.http.clone();
            rt_handle.spawn(async move {
                let _ = http
                    .post(format!("http://127.0.0.1:{port}/cancel"))
                    .json(&serde_json::json!({
                        "session_id": sid_owned,
                        "gen": min_valid_gen,
                    }))
                    .timeout(Duration::from_millis(500))
                    .send()
                    .await;
            });
        } else {
            let voice = Arc::clone(self);
            rt_handle.spawn(async move {
                let port = voice
                    .asr_worker
                    .lock()
                    .await
                    .as_ref()
                    .map(|w| w.port)
                    .filter(|&p| p > 0);
                if let Some(port) = port {
                    let _ = voice
                        .http
                        .post(format!("http://127.0.0.1:{port}/cancel"))
                        .json(&serde_json::json!({
                            "session_id": sid_owned,
                            "gen": min_valid_gen,
                        }))
                        .timeout(Duration::from_millis(500))
                        .send()
                        .await;
                }
            });
        }
    }

    pub(crate) async fn transcribe_pcm(
        &self,
        pcm_s16le: &[u8],
        sample_rate: u32,
        language: &str,
        partial: bool,
        model: &str,
        cancel_meta: PcmCancelMeta<'_>,
    ) -> Result<PcmTranscribeResult> {
        let usable_len = pcm_s16le.len() & !1;
        if usable_len == 0 {
            return Ok(PcmTranscribeResult {
                text: String::new(),
                asr_ms: 0,
                audio_ms: 0,
                backend: "qwen3-asr".to_string(),
                cancelled: false,
            });
        }
        let asr_port = self.ensure_asr_worker_port().await?;
        let sr_str = sample_rate.to_string();
        let partial_str = if partial { "true" } else { "false" };
        let gen_str = cancel_meta.generation.map(|g| g.to_string());
        let seq_str = cancel_meta.req_seq.map(|s| s.to_string());
        let mut params: Vec<(&str, &str)> = vec![
            ("language", language),
            ("sample_rate", sr_str.as_str()),
            ("partial", partial_str),
            ("model", model),
        ];
        if let Some(sid) = cancel_meta
            .session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.push(("session_id", sid));
        }
        if let Some(ref g) = gen_str {
            params.push(("gen", g.as_str()));
        }
        if let Some(ref s) = seq_str {
            params.push(("req_seq", s.as_str()));
        }
        let url = reqwest::Url::parse_with_params(
            &format!("http://127.0.0.1:{asr_port}/transcribe_pcm"),
            &params,
        )
        .context("failed to build ASR transcribe_pcm URL")?;
        let req_timeout = if partial {
            self.asr_timeout.min(Duration::from_secs(15))
        } else {
            self.asr_timeout
        };
        let resp = self
            .http
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(pcm_s16le[..usable_len].to_vec())
            .timeout(req_timeout)
            .send()
            .await
            .context("ASR PCM worker request failed")?;
        let status = resp.status();
        let data: serde_json::Value = resp
            .json()
            .await
            .with_context(|| format!("ASR worker returned invalid JSON (HTTP {status})"))?;
        let backend = data
            .get("backend")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("qwen3-asr")
            .to_string();
        if data.get("cancelled").and_then(|v| v.as_bool()) == Some(true) {
            return Ok(PcmTranscribeResult {
                text: String::new(),
                asr_ms: 0,
                audio_ms: 0,
                backend,
                cancelled: true,
            });
        }
        if !status.is_success() || data.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            let err = data
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("ASR PCM transcription failed");
            return Err(anyhow!("{err}"));
        }
        let text = data
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let asr_ms = data.get("asr_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        let audio_ms = data
            .get("audio_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| {
                let samples = (usable_len / 2) as u64;
                if sample_rate > 0 {
                    samples.saturating_mul(1000) / u64::from(sample_rate)
                } else {
                    0
                }
            });
        Ok(PcmTranscribeResult {
            text,
            asr_ms,
            audio_ms,
            backend,
            cancelled: false,
        })
    }

    /// Classify 20ms PCM16LE subframes via Sherpa-ONNX Silero VAD when the running ASR worker
    /// advertises `"vad_backend": "silero-vad"` on `/health`, returning `None` (zero hot-path
    /// overhead after initial probe) so callers seamlessly fall back to `EnergyVad`.
    pub(crate) async fn classify_asr_vad_subframes(
        &self,
        session_id: &str,
        pcm_s16le: &[u8],
        sample_rate: u32,
        silence_end_ms: u64,
        reset: bool,
    ) -> Option<Vec<bool>> {
        let probe = self.asr_vad_probe.load(AtomicOrdering::Relaxed);
        if probe == VAD_PROBE_ENERGY {
            return None;
        }
        let port = self
            .asr_worker
            .lock()
            .await
            .as_ref()
            .map(|w| w.port)
            .filter(|&p| p > 0)?;

        if probe == VAD_PROBE_UNKNOWN {
            let is_silero = match self
                .http
                .get(format!("http://127.0.0.1:{port}/health"))
                .timeout(Duration::from_millis(250))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => resp
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .and_then(|v| {
                        v.get("vad_backend")
                            .and_then(|b| b.as_str())
                            .map(|s| s == "silero-vad")
                    })
                    .unwrap_or(false),
                _ => return None,
            };
            if !is_silero {
                self.asr_vad_probe
                    .store(VAD_PROBE_ENERGY, AtomicOrdering::Relaxed);
                return None;
            }
            self.asr_vad_probe
                .store(VAD_PROBE_SILERO, AtomicOrdering::Relaxed);
        }

        let sr_str = sample_rate.to_string();
        let sil_str = silence_end_ms.to_string();
        let reset_str = if reset { "true" } else { "false" };
        let url = reqwest::Url::parse_with_params(
            &format!("http://127.0.0.1:{port}/vad"),
            &[
                ("session_id", session_id),
                ("sample_rate", sr_str.as_str()),
                ("silence_end_ms", sil_str.as_str()),
                ("reset", reset_str),
            ],
        )
        .ok()?;
        let usable_len = pcm_s16le.len() & !1;
        let resp = self
            .http
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(pcm_s16le[..usable_len].to_vec())
            .timeout(Duration::from_millis(80))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            self.asr_vad_probe
                .store(VAD_PROBE_ENERGY, AtomicOrdering::Relaxed);
            return None;
        }
        let data: serde_json::Value = resp.json().await.ok()?;
        if data.get("backend").and_then(|v| v.as_str()) != Some("silero-vad") {
            self.asr_vad_probe
                .store(VAD_PROBE_ENERGY, AtomicOrdering::Relaxed);
            return None;
        }
        let arr = data.get("frames")?.as_array()?;
        Some(arr.iter().map(|v| v.as_bool().unwrap_or(false)).collect())
    }
}

fn resolve_ffmpeg_bin_path() -> PathBuf {
    for candidate in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
        let p = Path::new(candidate);
        if p.is_file() {
            return p.to_path_buf();
        }
    }
    PathBuf::from("ffmpeg")
}

impl StoredVoiceStyle {
    fn to_api(&self, voice_id: &str) -> VoiceStyleProfile {
        VoiceStyleProfile {
            id: self.id.clone(),
            label: self.label.clone(),
            mood: self.mood.clone(),
            ref_text: self.ref_text.clone(),
            audio_url: format!("/api/voices/{voice_id}/styles/{}/audio", self.id),
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            repetition_penalty: self.repetition_penalty,
            duration_sec: self.duration_sec,
            dynamic_range_db: self.dynamic_range_db,
            voiced_ratio: self.voiced_ratio,
            peak_db: self.peak_db,
            quality_grade: self.quality_grade.clone(),
            warnings: self.warnings.clone(),
            created_at: self.created_at.clone(),
        }
    }
}

fn validate_mutable_voice_id(id: &str) -> std::result::Result<String, VoiceOpError> {
    let validated = validate_voice_slug(id).map_err(|e| VoiceOpError::BadRequest(e.to_string()))?;
    if is_builtin_custom_voice(&validated) {
        return Err(VoiceOpError::BadRequest(format!(
            "built-in CustomVoice '{validated}' cannot be modified or deleted"
        )));
    }
    Ok(validated)
}

fn validate_prosody_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    repetition_penalty: Option<f32>,
) -> std::result::Result<(), VoiceOpError> {
    if let Some(t) = temperature
        && (!t.is_finite() || !(0.05..=2.0).contains(&t))
    {
        return Err(VoiceOpError::BadRequest(
            "temperature must be between 0.05 and 2.0".to_string(),
        ));
    }
    if let Some(p) = top_p
        && (!p.is_finite() || !(0.05..=1.0).contains(&p))
    {
        return Err(VoiceOpError::BadRequest(
            "top_p must be between 0.05 and 1.0".to_string(),
        ));
    }
    if let Some(k) = top_k
        && !(1..=500).contains(&k)
    {
        return Err(VoiceOpError::BadRequest(
            "top_k must be between 1 and 500".to_string(),
        ));
    }
    if let Some(r) = repetition_penalty
        && (!r.is_finite() || !(0.5..=2.5).contains(&r))
    {
        return Err(VoiceOpError::BadRequest(
            "repetition_penalty must be between 0.5 and 2.5".to_string(),
        ));
    }
    Ok(())
}

fn slugify_style_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches(['-', '_']);
    if trimmed.len() > 36 {
        trimmed[..36].trim_matches(['-', '_']).to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_safe_relative_audio_path(raw: &str) -> bool {
    let p = Path::new(raw);
    if p.is_absolute() || raw.is_empty() || raw.contains('\\') {
        return false;
    }
    p.components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
}

fn resolve_contained_style_file(voices_dir: &Path, voice_dir: &Path, raw: &str) -> Option<PathBuf> {
    let canon_root = fs::canonicalize(voices_dir).ok()?;
    canonicalize_contained_audio(&canon_root, voice_dir, raw).ok()
}

fn canonicalize_contained_audio(
    canon_voices_root: &Path,
    voice_dir: &Path,
    raw_ref: &str,
) -> std::result::Result<PathBuf, VoiceOpError> {
    let candidate = {
        let p = PathBuf::from(raw_ref);
        if p.is_absolute() {
            p
        } else {
            if !is_safe_relative_audio_path(raw_ref) {
                return Err(VoiceOpError::Forbidden(
                    "invalid style audio relative path".to_string(),
                ));
            }
            voice_dir.join(p)
        }
    };
    let canon = fs::canonicalize(&candidate)
        .map_err(|_| VoiceOpError::NotFound("style audio file not found".to_string()))?;
    if !canon.starts_with(canon_voices_root) || !canon.is_file() {
        return Err(VoiceOpError::Forbidden(
            "style audio path escapes voices directory".to_string(),
        ));
    }
    Ok(canon)
}

fn voice_directories(root: &Path) -> Result<Vec<(String, PathBuf)>> {
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let mut dirs = Vec::new();
    for entry in entries {
        let entry = entry?;
        let Ok(id) = entry.file_name().into_string() else {
            continue;
        };
        if !id.starts_with('.')
            && validate_voice_slug(&id).is_ok()
            && !is_builtin_custom_voice(&id)
            && entry.path().is_dir()
        {
            dirs.push((id, entry.path()));
        }
    }
    Ok(dirs)
}

enum VoiceProfileSource {
    MultiStyle(StoredVoiceProfile),
    Legacy(serde_json::Value, PathBuf),
}

fn read_voice_profile(dir: &Path) -> Option<VoiceProfileSource> {
    let profile = dir.join("profile.json");
    let val = if profile.is_file() {
        fs::read_to_string(profile)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .unwrap_or_default()
    } else {
        serde_json::Value::Null
    };

    // An empty style list is a valid profile. Invalid metadata may still
    // describe legacy audio, including a bare ref.wav directory.
    if val.get("styles").is_some_and(|v| v.is_array())
        && let Ok(stored) = StoredVoiceProfile::deserialize(&val)
    {
        return Some(VoiceProfileSource::MultiStyle(stored));
    }
    let audio = val
        .get("ref_audio")
        .and_then(|v| v.as_str())
        .map(|name| dir.join(name))
        .filter(|path| path.is_file())
        .or_else(|| {
            let wav = dir.join("ref.wav");
            wav.is_file().then_some(wav)
        })?;
    Some(VoiceProfileSource::Legacy(val, audio))
}

fn load_voice_profile_readonly(id: &str, dir: &Path) -> Option<VoiceProfile> {
    match read_voice_profile(dir)? {
        VoiceProfileSource::MultiStyle(stored) => {
            let mut styles: Vec<VoiceStyleProfile> = Vec::new();
            for st in &stored.styles {
                if is_safe_relative_audio_path(&st.ref_audio) && dir.join(&st.ref_audio).is_file() {
                    styles.push(st.to_api(id));
                }
            }
            let ready = !styles.is_empty();
            let default_style = stored
                .default_style
                .as_deref()
                .and_then(|d| {
                    styles
                        .iter()
                        .find(|s| s.id.eq_ignore_ascii_case(d))
                        .map(|s| s.id.clone())
                })
                .or_else(|| styles.first().map(|s| s.id.clone()));
            let ref_text = default_style
                .as_deref()
                .and_then(|def_id| styles.iter().find(|s| s.id == def_id))
                .map(|s| s.ref_text.clone())
                .filter(|t| !t.is_empty());

            Some(VoiceProfile {
                id: id.to_string(),
                name: stored.name,
                mode: "clone".to_string(),
                language: stored.language,
                ref_audio: None,
                ref_text,
                description: stored.description,
                default_style,
                default_temperature: stored.default_temperature,
                ready: Some(ready),
                styles,
            })
        }
        VoiceProfileSource::Legacy(val, audio) => {
            let name = val
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(id)
                .to_string();
            let language = val
                .get("language")
                .and_then(|v| v.as_str())
                .unwrap_or("chinese")
                .to_string();
            let ref_text = val
                .get("ref_text")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);
            let description = val
                .get("description")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);
            let default_temperature = val
                .get("default_temperature")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            let legacy_style = VoiceStyleProfile {
                id: "default".to_string(),
                label: "Default".to_string(),
                mood: "natural".to_string(),
                ref_text: ref_text.clone().unwrap_or_default(),
                audio_url: format!("/api/voices/{id}/styles/default/audio"),
                temperature: default_temperature,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                duration_sec: None,
                dynamic_range_db: None,
                voiced_ratio: None,
                peak_db: None,
                quality_grade: None,
                warnings: Vec::new(),
                created_at: None,
            };
            Some(VoiceProfile {
                id: id.to_string(),
                name,
                mode: "clone".to_string(),
                language,
                ref_audio: Some(audio.to_string_lossy().into_owned()),
                ref_text,
                description,
                default_style: Some("default".to_string()),
                default_temperature,
                ready: Some(true),
                styles: vec![legacy_style],
            })
        }
    }
}

fn load_or_upgrade_stored_profile(
    id: &str,
    dir: &Path,
) -> std::result::Result<StoredVoiceProfile, VoiceOpError> {
    let profile_path = dir.join("profile.json");
    if profile_path.is_file() {
        let raw = fs::read_to_string(&profile_path)
            .map_err(|e| VoiceOpError::Internal(format!("failed to read profile.json: {e}")))?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| VoiceOpError::Internal(format!("invalid profile.json: {e}")))?;
        if val.get("styles").and_then(|v| v.as_array()).is_some() {
            return serde_json::from_value::<StoredVoiceProfile>(val)
                .map_err(|e| VoiceOpError::Internal(format!("failed to parse profile.json: {e}")));
        }
        // Upgrade legacy profile.json in memory, preserving ref.wav
        let name = val
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .to_string();
        let language = val
            .get("language")
            .and_then(|v| v.as_str())
            .unwrap_or("chinese")
            .to_string();
        let description = val
            .get("description")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let default_temperature = val
            .get("default_temperature")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let ref_text = val
            .get("ref_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut styles = Vec::new();
        let legacy_rel = val
            .get("ref_audio")
            .and_then(|v| v.as_str())
            .filter(|s| is_safe_relative_audio_path(s) && dir.join(s).is_file())
            .map(ToString::to_string)
            .or_else(|| dir.join("ref.wav").is_file().then(|| "ref.wav".to_string()));
        if let Some(rel) = legacy_rel {
            styles.push(StoredVoiceStyle {
                id: "default".to_string(),
                label: "Default".to_string(),
                mood: "natural".to_string(),
                ref_audio: rel,
                ref_text,
                temperature: default_temperature,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                duration_sec: None,
                dynamic_range_db: None,
                voiced_ratio: None,
                peak_db: None,
                quality_grade: None,
                warnings: Vec::new(),
                created_at: None,
            });
        }
        let default_style = styles.first().map(|s| s.id.clone());
        return Ok(StoredVoiceProfile {
            name,
            language,
            description,
            default_style,
            default_temperature,
            styles,
        });
    }

    // Legacy ref.wav-only dir
    let mut styles = Vec::new();
    if dir.join("ref.wav").is_file() {
        styles.push(StoredVoiceStyle {
            id: "default".to_string(),
            label: "Default".to_string(),
            mood: "natural".to_string(),
            ref_audio: "ref.wav".to_string(),
            ref_text: String::new(),
            temperature: None,
            top_p: None,
            top_k: None,
            repetition_penalty: None,
            duration_sec: None,
            dynamic_range_db: None,
            voiced_ratio: None,
            peak_db: None,
            quality_grade: None,
            warnings: Vec::new(),
            created_at: None,
        });
    }
    let default_style = styles.first().map(|s| s.id.clone());
    Ok(StoredVoiceProfile {
        name: id.to_string(),
        language: "chinese".to_string(),
        description: None,
        default_style,
        default_temperature: None,
        styles,
    })
}

fn write_stored_profile_atomic(
    dir: &Path,
    stored: &StoredVoiceProfile,
) -> std::result::Result<(), VoiceOpError> {
    let serialized = serde_json::to_string_pretty(stored)
        .map_err(|e| VoiceOpError::Internal(format!("failed to serialize profile.json: {e}")))?;
    let tmp_path = dir.join(format!(
        ".profile.json.tmp-{}",
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    let dest = dir.join("profile.json");
    if let Err(e) = fs::write(&tmp_path, serialized) {
        let _ = fs::remove_file(&tmp_path);
        return Err(VoiceOpError::Internal(format!(
            "failed to write temp profile.json: {e}"
        )));
    }
    if let Err(e) = fs::rename(&tmp_path, &dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(VoiceOpError::Internal(format!(
            "failed to commit profile.json: {e}"
        )));
    }
    Ok(())
}

const SILENCE_TRIM_FILTER: &str = "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-42dB,areverse,silenceremove=start_periods=1:start_silence=0.15:start_threshold=-42dB,areverse";

async fn run_ffmpeg_standardize(
    ffmpeg_bin: &Path,
    src_path: &Path,
    out_wav: &Path,
    trim_start: Option<f64>,
    trim_end: Option<f64>,
    with_silence_trim: bool,
) -> std::result::Result<(), String> {
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-loglevel", "error", "-y", "-i"]).arg(src_path);
    match (trim_start, trim_end) {
        (Some(s), Some(e)) => {
            cmd.args(["-ss", &format!("{s:.3}"), "-t", &format!("{:.3}", e - s)]);
        }
        (Some(s), None) => {
            cmd.args(["-ss", &format!("{s:.3}")]);
        }
        (None, Some(e)) => {
            cmd.args(["-t", &format!("{e:.3}")]);
        }
        (None, None) => {}
    }
    cmd.args(["-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le"]);
    if with_silence_trim {
        cmd.args(["-af", SILENCE_TRIM_FILTER]);
    }
    cmd.arg(out_wav)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let output = cmd
        .output()
        .await
        .map_err(|e| format!("failed to spawn ffmpeg: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!("ffmpeg failed ({}): {stderr}", output.status));
    }
    Ok(())
}

/// Standardize any uploaded/recorded audio clip into 24kHz mono 16-bit PCM WAV via `ffmpeg`,
/// writing atomically to `dest_wav` and returning its pure-Rust acoustic quality report.
pub async fn standardize_voice_audio(
    input_bytes: &[u8],
    orig_filename: &str,
    dest_wav: &Path,
    trim_start: Option<f64>,
    trim_end: Option<f64>,
    trim_silence: bool,
) -> std::result::Result<AudioQualityReport, VoiceOpError> {
    if input_bytes.is_empty() {
        return Err(VoiceOpError::BadRequest(
            "audio upload cannot be empty".to_string(),
        ));
    }
    if let Some(s) = trim_start
        && (!s.is_finite() || s < 0.0)
    {
        return Err(VoiceOpError::BadRequest(
            "trim_start must be a finite non-negative number".to_string(),
        ));
    }
    if let Some(e) = trim_end
        && (!e.is_finite() || e <= 0.0)
    {
        return Err(VoiceOpError::BadRequest(
            "trim_end must be a finite positive number".to_string(),
        ));
    }
    if let (Some(s), Some(e)) = (trim_start, trim_end)
        && e <= s
    {
        return Err(VoiceOpError::BadRequest(
            "trim_end must be strictly greater than trim_start".to_string(),
        ));
    }

    let parent = dest_wav
        .parent()
        .ok_or_else(|| VoiceOpError::Internal("invalid destination wav path".to_string()))?;
    fs::create_dir_all(parent)
        .map_err(|e| VoiceOpError::Internal(format!("failed to create style directory: {e}")))?;

    let ext = Path::new(orig_filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .filter(|e| e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or_else(|| "bin".to_string());
    let nonce = &Uuid::new_v4().simple().to_string()[..8];
    let raw_tmp = parent.join(format!(".tmp-upload-{nonce}.{ext}"));
    let wav_tmp = parent.join(format!(".tmp-{nonce}.wav"));

    tokio::fs::write(&raw_tmp, input_bytes)
        .await
        .map_err(|e| VoiceOpError::Internal(format!("failed to stage upload: {e}")))?;

    let ffmpeg_bin = resolve_ffmpeg_bin_path();
    let result: std::result::Result<AudioQualityReport, VoiceOpError> = async {
        let mut report_opt: Option<AudioQualityReport> = None;
        if trim_silence
            && run_ffmpeg_standardize(&ffmpeg_bin, &raw_tmp, &wav_tmp, trim_start, trim_end, true)
                .await
                .is_ok()
        {
            let wav_check = wav_tmp.clone();
            if let Ok(Ok(rep)) =
                tokio::task::spawn_blocking(move || analyze_pcm16_wav(&wav_check)).await
                && rep.duration_sec >= 1.0
            {
                report_opt = Some(rep);
            }
        }
        let report = match report_opt {
            Some(rep) => rep,
            None => {
                run_ffmpeg_standardize(
                    &ffmpeg_bin,
                    &raw_tmp,
                    &wav_tmp,
                    trim_start,
                    trim_end,
                    false,
                )
                .await
                .map_err(|msg| {
                    VoiceOpError::BadRequest(format!(
                        "failed to decode or standardize audio: {msg}"
                    ))
                })?;
                let wav_check = wav_tmp.clone();
                tokio::task::spawn_blocking(move || analyze_pcm16_wav(&wav_check))
                    .await
                    .map_err(|e| VoiceOpError::Internal(format!("wav analysis panicked: {e}")))?
                    .map_err(|e| {
                        VoiceOpError::BadRequest(format!("standardized audio is invalid WAV: {e}"))
                    })?
            }
        };

        tokio::fs::rename(&wav_tmp, dest_wav)
            .await
            .map_err(|e| VoiceOpError::Internal(format!("failed to commit style wav: {e}")))?;
        Ok(report)
    }
    .await;

    let _ = tokio::fs::remove_file(&raw_tmp).await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&wav_tmp).await;
    }
    result
}

/// Pure-Rust RIFF/WAV 16-bit PCM acoustic quality inspector (zero external crates).
pub fn analyze_pcm16_wav(path: &Path) -> Result<AudioQualityReport> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read WAV file {}", path.display()))?;
    analyze_pcm16_wav_bytes(&bytes)
}

pub fn analyze_pcm16_wav_bytes(bytes: &[u8]) -> Result<AudioQualityReport> {
    if bytes.len() < 44 {
        return Err(anyhow!("WAV file too small ({} bytes)", bytes.len()));
    }
    if (&bytes[0..4] != b"RIFF" && &bytes[0..4] != b"RF64") || &bytes[8..12] != b"WAVE" {
        return Err(anyhow!("invalid RIFF/WAVE header"));
    }

    let mut offset = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        let avail = bytes.len().saturating_sub(offset);
        let actual_len = chunk_size.min(avail);
        let chunk = &bytes[offset..offset + actual_len];

        if chunk_id == b"fmt " && chunk.len() >= 16 {
            let fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            let ch = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sr = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bps = u16::from_le_bytes([chunk[14], chunk[15]]);
            // Support PCM (1) and WAVE_FORMAT_EXTENSIBLE (0xFFFE) with PCM subformat GUID
            let is_pcm = fmt == 1
                || (fmt == 0xFFFE
                    && chunk.len() >= 40
                    && u16::from_le_bytes([chunk[24], chunk[25]]) == 1);
            if !is_pcm {
                return Err(anyhow!(
                    "unsupported WAV audio format: {fmt} (expected PCM16)"
                ));
            }
            audio_format = Some(fmt);
            channels = Some(ch);
            sample_rate = Some(sr);
            bits_per_sample = Some(bps);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
            if audio_format.is_some() {
                break;
            }
        }

        // RIFF chunks are word-aligned (padded to even byte boundary)
        let advance = chunk_size.saturating_add(chunk_size & 1);
        offset = offset.saturating_add(advance);
    }

    let ch = channels
        .filter(|&c| c >= 1)
        .ok_or_else(|| anyhow!("missing or invalid WAV fmt chunk"))?;
    let sr = sample_rate
        .filter(|&r| r > 0)
        .ok_or_else(|| anyhow!("missing or invalid WAV sample_rate"))?;
    let bps = bits_per_sample.unwrap_or(0);
    if bps != 16 {
        return Err(anyhow!(
            "unsupported WAV bit depth: {bps} (expected 16-bit PCM)"
        ));
    }
    let data = data_slice.ok_or_else(|| anyhow!("missing WAV data chunk"))?;

    let frame_bytes = (ch as usize) * 2;
    let total_frames = data.len() / frame_bytes;
    let mut mono_samples = Vec::with_capacity(total_frames);
    let mut peak_abs: f64 = 0.0;
    let mut clipped_samples: usize = 0;
    let mut total_raw_samples: usize = 0;

    for frame in data.chunks_exact(frame_bytes) {
        let mut acc = 0.0f64;
        for &ch_bytes in frame.as_chunks::<2>().0 {
            let s = i16::from_le_bytes(ch_bytes);
            if s.unsigned_abs() >= 32700 {
                clipped_samples += 1;
            }
            total_raw_samples += 1;
            let norm = (s as f64) / 32768.0;
            let abs_v = norm.abs();
            if abs_v > peak_abs {
                peak_abs = abs_v;
            }
            acc += norm;
        }
        mono_samples.push(acc / (ch as f64));
    }

    let duration_sec = (total_frames as f64) / (sr as f64);
    let peak_db = if peak_abs > 1e-9 {
        20.0 * peak_abs.log10()
    } else {
        -96.0
    };
    let clipping_ratio = (clipped_samples as f64) / (total_raw_samples.max(1) as f64);

    // 50ms analysis frames
    let win_len = ((sr as usize) * 50 / 1000).max(1);
    let mut frame_count: usize = 0;
    let mut voiced_rms_dbs: Vec<f64> = Vec::new();
    for chunk in mono_samples.chunks(win_len) {
        if chunk.is_empty() {
            continue;
        }
        // Skip tiny residual tail (<25% of frame) when at least one full frame exists
        if frame_count > 0 && chunk.len() * 4 < win_len {
            continue;
        }
        frame_count += 1;
        let sum_sq: f64 = chunk.iter().map(|&x| x * x).sum();
        let rms = (sum_sq / (chunk.len() as f64)).sqrt();
        if rms > 0.015 {
            voiced_rms_dbs.push(20.0 * rms.log10());
        }
    }

    let voiced_ratio = if frame_count > 0 {
        (voiced_rms_dbs.len() as f64) / (frame_count as f64)
    } else {
        0.0
    };

    let dynamic_range_db = if voiced_rms_dbs.len() >= 2 {
        voiced_rms_dbs.sort_by(|a, b| a.total_cmp(b));
        let p10 = percentile_sorted(&voiced_rms_dbs, 0.10);
        let p90 = percentile_sorted(&voiced_rms_dbs, 0.90);
        (p90 - p10).max(0.0)
    } else {
        0.0
    };

    let mut warnings: Vec<String> = Vec::new();
    if duration_sec < 3.0 {
        warnings.push("too_short".to_string());
    }
    if duration_sec > 16.0 {
        warnings.push("too_long".to_string());
    }
    if dynamic_range_db < 8.0 {
        warnings.push("flat_dynamics".to_string());
    }
    if peak_db < -18.0 {
        warnings.push("low_volume".to_string());
    }
    if clipping_ratio > 0.005 {
        warnings.push("clipping".to_string());
    }
    if voiced_ratio < 0.45 {
        warnings.push("excessive_silence".to_string());
    }
    if voiced_ratio > 0.96 {
        warnings.push("high_noise_floor".to_string());
    }

    let has_severe = warnings
        .iter()
        .any(|w| matches!(w.as_str(), "too_short" | "clipping" | "flat_dynamics"));
    let quality_grade = if warnings.is_empty() && (5.5..=14.0).contains(&duration_sec) {
        "great".to_string()
    } else if has_severe || warnings.len() >= 2 {
        "warn".to_string()
    } else {
        "fair".to_string()
    };

    Ok(AudioQualityReport {
        duration_sec: (duration_sec * 100.0).round() / 100.0,
        sample_rate: sr,
        voiced_ratio: (voiced_ratio * 1000.0).round() / 1000.0,
        dynamic_range_db: (dynamic_range_db * 10.0).round() / 10.0,
        peak_db: (peak_db * 10.0).round() / 10.0,
        clipping_ratio: (clipping_ratio * 10000.0).round() / 10000.0,
        quality_grade,
        warnings,
    })
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

async fn apply_ffmpeg_loudnorm(input: &Path, output: &Path, sample_rate: u32) -> Result<()> {
    let ffmpeg_bin = resolve_ffmpeg_bin_path();
    let status = Command::new(&ffmpeg_bin)
        .args(["-loglevel", "error", "-y", "-i"])
        .arg(input)
        .args([
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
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

fn resolve_tts_model_and_engine(
    req_model: Option<&str>,
    cfg_default_model: &str,
) -> (String, TtsEngineKind) {
    let explicit = req_model.map(str::trim).filter(|m| {
        !m.is_empty() && !m.eq_ignore_ascii_case("default") && !m.eq_ignore_ascii_case("auto")
    });
    let effective = explicit
        .or_else(|| {
            let trimmed = cfg_default_model.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        })
        .unwrap_or("qwen3-tts");
    let lower = effective.to_ascii_lowercase();
    let engine = if lower.starts_with("voxcpm") {
        TtsEngineKind::VoxCpm2
    } else if lower.starts_with("moss") {
        TtsEngineKind::Moss
    } else {
        TtsEngineKind::Qwen3
    };
    (effective.to_string(), engine)
}

struct TtsWorkerArgs<'a> {
    script: &'a Path,
    port: u16,
    clone_dir: &'a Path,
    custom_dir: &'a Path,
    moss_dir: &'a Path,
    moss_default_ref_audio: &'a Path,
    voxcpm2_dir: &'a Path,
    idle_unload_secs: u64,
}

fn build_tts_worker_args(spec: TtsWorkerArgs<'_>) -> Vec<String> {
    let mut args = vec![
        spec.script.to_string_lossy().into_owned(),
        "--port".to_string(),
        spec.port.to_string(),
        "--clone-model-dir".to_string(),
        spec.clone_dir.to_string_lossy().into_owned(),
        "--custom-voice-model-dir".to_string(),
        spec.custom_dir.to_string_lossy().into_owned(),
        "--idle-unload-secs".to_string(),
        spec.idle_unload_secs.to_string(),
    ];
    if !spec.moss_dir.as_os_str().is_empty() {
        args.push("--moss-model-dir".to_string());
        args.push(spec.moss_dir.to_string_lossy().into_owned());
    }
    if !spec.moss_default_ref_audio.as_os_str().is_empty() {
        args.push("--moss-default-ref-audio".to_string());
        args.push(spec.moss_default_ref_audio.to_string_lossy().into_owned());
    }
    if !spec.voxcpm2_dir.as_os_str().is_empty() {
        args.push("--voxcpm2-model-dir".to_string());
        args.push(spec.voxcpm2_dir.to_string_lossy().into_owned());
    }
    args
}

fn build_asr_worker_args(
    script: &Path,
    port: u16,
    model: &Path,
    idle_unload_secs: u64,
    streaming_backend: &str,
    streaming_model_dir: &Path,
    streaming_threads: usize,
) -> Vec<String> {
    let norm_backend =
        crate::config::normalize_asr_streaming_backend(streaming_backend).unwrap_or("auto");
    let clamped_threads = streaming_threads.clamp(1, 16);
    let mut args = vec![
        script.to_string_lossy().into_owned(),
        "--port".to_string(),
        port.to_string(),
        "--model".to_string(),
        model.to_string_lossy().into_owned(),
        "--idle-unload-secs".to_string(),
        idle_unload_secs.to_string(),
        "--streaming-backend".to_string(),
        norm_backend.to_string(),
        "--streaming-threads".to_string(),
        clamped_threads.to_string(),
    ];
    if !streaming_model_dir.as_os_str().is_empty() {
        args.push("--streaming-model-dir".to_string());
        args.push(streaming_model_dir.to_string_lossy().into_owned());
    }
    args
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
    fn asr_worker_args_include_idle_unload_secs_and_phase_b_streaming_options() {
        let args_default = build_asr_worker_args(
            Path::new("/tmp/asr_worker.py"),
            18099,
            Path::new("/models/qwen3-asr"),
            420,
            "auto",
            Path::new(""),
            4,
        );
        assert!(
            args_default
                .windows(2)
                .any(|w| w == ["--idle-unload-secs", "420"])
        );
        assert!(args_default.windows(2).any(|w| w == ["--port", "18099"]));
        assert!(
            args_default
                .windows(2)
                .any(|w| w == ["--streaming-backend", "auto"])
        );
        assert!(
            args_default
                .windows(2)
                .any(|w| w == ["--streaming-threads", "4"])
        );
        assert!(!args_default.iter().any(|a| a == "--streaming-model-dir"));

        let args_sherpa = build_asr_worker_args(
            Path::new("/tmp/asr_worker.py"),
            18100,
            Path::new("/models/qwen3-asr"),
            600,
            "sherpa-onnx",
            Path::new("/models/sherpa-sense-voice"),
            32,
        );
        assert!(
            args_sherpa
                .windows(2)
                .any(|w| w == ["--streaming-backend", "sherpa-onnx"])
        );
        assert!(
            args_sherpa
                .windows(2)
                .any(|w| w == ["--streaming-threads", "16"])
        );
        assert!(
            args_sherpa
                .windows(2)
                .any(|w| w == ["--streaming-model-dir", "/models/sherpa-sense-voice"])
        );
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
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: Some(42),
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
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
                    style: None,
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    repetition_penalty: None,
                    max_tokens: None,
                    seed: Some(7),
                    instruct: None,
                    sample_rate: None,
                    ddpm_steps: None,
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

    fn build_pcm16_wav_bytes(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * (channels as u32) * 2;
        let block_align = channels * 2;
        let riff_size = 36 + data_bytes;
        let mut out = Vec::with_capacity((44 + data_bytes) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Generate expressive speech-like synthetic PCM16 samples (~75% voiced bursts with rich
    /// dynamic range across 0.05..0.55 amplitude and no clipping).
    fn synth_expressive_samples(sample_rate: u32, duration_sec: f64) -> Vec<i16> {
        let total = (sample_rate as f64 * duration_sec) as usize;
        let mut out = Vec::with_capacity(total);
        for i in 0..total {
            let t = (i as f64) / (sample_rate as f64);
            // 1.0s cadence: 0.75s voiced, 0.25s pause -> ~75% voiced_ratio
            let phase_in_sec = t % 1.0;
            let amp = if phase_in_sec >= 0.75 {
                0.001
            } else {
                // Smoothly vary syllable loudness between 0.04 and 0.55 for >14 dB dynamic range
                0.04 + 0.51 * (0.5 * (1.0 - (2.0 * std::f64::consts::PI * t / 1.5).cos()))
            };
            let carrier = (2.0 * std::f64::consts::PI * 220.0 * t).sin();
            out.push((amp * carrier * 32767.0).clamp(-32767.0, 32767.0) as i16);
        }
        out
    }

    #[test]
    fn voice_slug_validation_and_prompt_cards() {
        assert_eq!(
            validate_voice_slug("alice_01-warm").unwrap(),
            "alice_01-warm"
        );
        assert!(validate_voice_slug("").is_err());
        assert!(validate_voice_slug(".").is_err());
        assert!(validate_voice_slug("..").is_err());
        assert!(validate_voice_slug("../etc").is_err());
        assert!(validate_voice_slug("a/b").is_err());
        assert!(validate_voice_slug("a\\b").is_err());
        assert!(validate_voice_slug("林小晚").is_err());
        assert!(validate_voice_slug(&"a".repeat(49)).is_err());
        assert!(is_builtin_custom_voice("Vivian"));
        assert!(is_builtin_custom_voice("vivian"));
        assert!(!is_builtin_custom_voice("my_voice"));

        // Non-ASCII Chinese name falls back to voice-<hex>
        let zh_slug = slugify_voice_id("林小晚");
        assert!(zh_slug.starts_with("voice-"), "got {zh_slug}");
        assert!(validate_voice_slug(&zh_slug).is_ok());
        // Built-in name collision also falls back
        let builtin_slug = slugify_voice_id("Vivian");
        assert!(builtin_slug.starts_with("voice-"));
        // Normal ASCII name slugifies cleanly
        assert_eq!(slugify_voice_id("Studio Host 01"), "studio-host-01");

        let cards = voice_prompt_cards();
        assert_eq!(cards.len(), 6);
        let moods: Vec<&str> = cards.iter().map(|c| c.mood.as_str()).collect();
        assert_eq!(
            moods,
            vec![
                "natural",
                "enthusiastic",
                "calm",
                "warm",
                "playful",
                "bilingual"
            ]
        );
        for c in &cards {
            assert!(!c.text_zh.is_empty() && !c.text_en.is_empty());
            assert!(c.recommended_temp >= 0.6 && c.recommended_temp <= 0.95);
            assert!(c.recommended_top_p >= 0.85 && c.recommended_top_p <= 1.0);
        }
    }

    #[test]
    fn analyze_pcm16_wav_grades_great_too_short_flat_and_clipping() {
        let dir = std::env::temp_dir().join(format!("mira-wav-qc-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        // 1) Great: 8s expressive clip
        let great_path = dir.join("great.wav");
        fs::write(
            &great_path,
            build_pcm16_wav_bytes(24000, 1, &synth_expressive_samples(24000, 8.0)),
        )
        .unwrap();
        let great = analyze_pcm16_wav(&great_path).unwrap();
        assert_eq!(great.quality_grade, "great", "got report: {great:?}");
        assert!(great.warnings.is_empty(), "warnings: {:?}", great.warnings);
        assert!(great.dynamic_range_db >= 8.0);
        assert!(great.voiced_ratio >= 0.45 && great.voiced_ratio <= 0.96);

        // 2) Too short: 1.5s clip
        let short_path = dir.join("short.wav");
        fs::write(
            &short_path,
            build_pcm16_wav_bytes(24000, 1, &synth_expressive_samples(24000, 1.5)),
        )
        .unwrap();
        let short = analyze_pcm16_wav(&short_path).unwrap();
        assert_eq!(short.quality_grade, "warn");
        assert!(short.warnings.iter().any(|w| w == "too_short"));

        // 3) Flat dynamics: constant amplitude 0.25 with pauses
        let mut flat_samples = Vec::with_capacity(24000 * 8);
        for i in 0..(24000 * 8) {
            let t = (i as f64) / 24000.0;
            let amp = if (t % 1.0) >= 0.75 { 0.0 } else { 0.25 };
            let s = (amp * (2.0 * std::f64::consts::PI * 220.0 * t).sin() * 32767.0) as i16;
            flat_samples.push(s);
        }
        let flat_path = dir.join("flat.wav");
        fs::write(&flat_path, build_pcm16_wav_bytes(24000, 1, &flat_samples)).unwrap();
        let flat = analyze_pcm16_wav(&flat_path).unwrap();
        assert_eq!(flat.quality_grade, "warn");
        assert!(
            flat.warnings.iter().any(|w| w == "flat_dynamics"),
            "flat report: {flat:?}"
        );

        // 4) Clipping: saturated square wave peaks
        let mut clip_samples = synth_expressive_samples(24000, 8.0);
        for s in clip_samples.iter_mut().step_by(4) {
            *s = 32767;
        }
        let clip_path = dir.join("clip.wav");
        fs::write(&clip_path, build_pcm16_wav_bytes(24000, 1, &clip_samples)).unwrap();
        let clip = analyze_pcm16_wav(&clip_path).unwrap();
        assert_eq!(clip.quality_grade, "warn");
        assert!(clip.clipping_ratio > 0.005);
        assert!(clip.warnings.iter().any(|w| w == "clipping"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn standardize_voice_audio_with_ffmpeg_trims_and_resamples_to_24k_mono() {
        let ffmpeg = resolve_ffmpeg_bin_path();
        let has_ffmpeg = std::process::Command::new(&ffmpeg)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !has_ffmpeg {
            return;
        }

        let dir = std::env::temp_dir().join(format!("mira-wav-std-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        // Build a 12s 44.1kHz stereo WAV, then trim 2.0..10.0 -> expect 8.0s 24kHz mono WAV
        let mono_44k = synth_expressive_samples(44100, 12.0);
        let mut stereo = Vec::with_capacity(mono_44k.len() * 2);
        for s in mono_44k {
            stereo.push(s);
            stereo.push(s);
        }
        let raw_wav = build_pcm16_wav_bytes(44100, 2, &stereo);
        let dest = dir.join("styles").join("trimmed.wav");

        let report =
            standardize_voice_audio(&raw_wav, "source.wav", &dest, Some(2.0), Some(10.0), false)
                .await
                .expect("ffmpeg standardization must succeed");
        assert!(dest.is_file());
        assert_eq!(report.sample_rate, 24000);
        assert!(
            (report.duration_sec - 8.0).abs() <= 0.25,
            "expected ~8.0s trimmed clip, got {}",
            report.duration_sec
        );
        assert_eq!(report.quality_grade, "great", "report: {report:?}");

        // Invalid trim range rejected upfront
        let bad =
            standardize_voice_audio(&raw_wav, "source.wav", &dest, Some(5.0), Some(3.0), false)
                .await
                .unwrap_err();
        assert!(matches!(bad, VoiceOpError::BadRequest(_)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn multi_style_synthesize_sends_style_prosody_and_custom_instruct_and_asr_hooks() {
        use axum::{Json, Router, routing::post};
        use std::sync::Mutex;

        let captured_tts: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_cl = Arc::clone(&captured_tts);
        let tts_app = Router::new().route(
            "/synthesize",
            post(move |Json(body): Json<serde_json::Value>| {
                let cap = Arc::clone(&cap_cl);
                async move {
                    let out_path = body["output_path"].as_str().unwrap().to_string();
                    cap.lock().unwrap().push(body);
                    fs::write(&out_path, b"RIFF-SYNTH-OK").unwrap();
                    Json(serde_json::json!({
                        "ok": true,
                        "duration_sec": 2.4,
                        "rtf": 0.2,
                        "sample_rate": 24000,
                    }))
                }
            }),
        );
        let tts_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tts_port = tts_listener.local_addr().unwrap().port();
        let tts_srv = tokio::spawn(async move {
            let _ = axum::serve(tts_listener, tts_app).await;
        });

        let asr_app = Router::new().route(
            "/transcribe",
            post(|| async {
                Json(serde_json::json!({
                    "ok": true,
                    "text": "太棒了刚才那个方案一次成功",
                    "segments": [],
                    "duration_sec": 8.0,
                    "rtf": 0.1
                }))
            }),
        );
        let asr_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let asr_port = asr_listener.local_addr().unwrap().port();
        let asr_srv = tokio::spawn(async move {
            let _ = axum::serve(asr_listener, asr_app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-voice-multi-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.voice.tts.enabled = true;
        cfg.voice.tts.default_temperature = 0.78;
        cfg.voice.asr.enabled = true;

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let vm = VoiceManager::new(Arc::new(RwLock::new(cfg)), Arc::clone(&ledger));
        vm.attach_external_workers_for_test(tts_port, asr_port)
            .await;

        // 1) Create character with 0 styles -> synthesize rejects cleanly
        let created = vm
            .create_voice(CreateVoiceRequest {
                name: "林小晚".into(),
                id: Some("lin_xiaowan".into()),
                language: Some("chinese".into()),
                description: Some("播客主理人".into()),
                default_temperature: Some(0.76),
            })
            .unwrap();
        assert_eq!(created.id, "lin_xiaowan");
        assert_eq!(created.ready, Some(false));
        assert!(created.styles.is_empty());

        let empty_err = vm
            .synthesize(SpeechRequest {
                input: "测试空音色".into(),
                voice: "lin_xiaowan".into(),
                model: None,
                language: "chinese".into(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: Some(1),
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: false,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap_err();
        assert!(
            empty_err
                .to_string()
                .contains("no recorded reference styles")
        );

        // 2) Upload two styles (requires ffmpeg; fallback to manual profile write if ffmpeg absent)
        let ffmpeg = resolve_ffmpeg_bin_path();
        let has_ffmpeg = std::process::Command::new(&ffmpeg)
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        let wav_bytes = build_pcm16_wav_bytes(24000, 1, &synth_expressive_samples(24000, 8.0));
        if has_ffmpeg {
            let up1 = vm
                .upsert_voice_style(
                    "lin_xiaowan",
                    &wav_bytes,
                    "excited.wav",
                    StyleUploadOptions {
                        style_id: Some("enthusiastic".into()),
                        label: Some("热情活力".into()),
                        mood: Some("enthusiastic".into()),
                        ref_text: None,
                        auto_transcribe: true,
                        check_asr: false,
                        trim_start: None,
                        trim_end: None,
                        trim_silence: false,
                        temperature: Some(0.88),
                        top_p: Some(0.98),
                        top_k: Some(60),
                        repetition_penalty: Some(1.18),
                        set_default: false,
                    },
                )
                .await
                .unwrap();
            assert!(up1.asr_used);
            assert_eq!(up1.style.ref_text, "太棒了刚才那个方案一次成功");
            assert_eq!(up1.voice.ready, Some(true));
            assert_eq!(
                up1.style.audio_url,
                "/api/voices/lin_xiaowan/styles/enthusiastic/audio"
            );

            // Second style with ASR read-check
            let up2 = vm
                .upsert_voice_style(
                    "lin_xiaowan",
                    &wav_bytes,
                    "calm.wav",
                    StyleUploadOptions {
                        style_id: Some("calm".into()),
                        label: Some("沉稳".into()),
                        mood: Some("calm".into()),
                        ref_text: Some("太棒了刚才那个方案一次成功".into()),
                        auto_transcribe: false,
                        check_asr: true,
                        trim_start: None,
                        trim_end: None,
                        trim_silence: false,
                        temperature: Some(0.65),
                        top_p: Some(0.90),
                        top_k: Some(40),
                        repetition_penalty: Some(1.10),
                        set_default: true,
                    },
                )
                .await
                .unwrap();
            assert!(up2.asr_used);
            assert!(
                up2.asr_check
                    .as_ref()
                    .is_some_and(|v| v.verified && v.passed)
            );
            assert_eq!(up2.voice.default_style.as_deref(), Some("calm"));
        } else {
            let st_dir = dir.join("voices/lin_xiaowan/styles");
            fs::create_dir_all(&st_dir).unwrap();
            fs::write(st_dir.join("enthusiastic.wav"), &wav_bytes).unwrap();
            let stored = StoredVoiceProfile {
                name: "林小晚".into(),
                language: "chinese".into(),
                description: None,
                default_style: Some("enthusiastic".into()),
                default_temperature: Some(0.76),
                styles: vec![StoredVoiceStyle {
                    id: "enthusiastic".into(),
                    label: "热情活力".into(),
                    mood: "enthusiastic".into(),
                    ref_audio: "styles/enthusiastic.wav".into(),
                    ref_text: "太棒了刚才那个方案一次成功".into(),
                    temperature: Some(0.88),
                    top_p: Some(0.98),
                    top_k: Some(60),
                    repetition_penalty: Some(1.18),
                    duration_sec: Some(8.0),
                    dynamic_range_db: Some(14.0),
                    voiced_ratio: Some(0.75),
                    peak_db: Some(-5.2),
                    quality_grade: Some("great".into()),
                    warnings: vec![],
                    created_at: None,
                }],
            };
            write_stored_profile_atomic(&dir.join("voices/lin_xiaowan"), &stored).unwrap();
        }

        // 3) Synthesize selecting `enthusiastic` style -> inherits style prosody
        let res1 = vm
            .synthesize(SpeechRequest {
                input: "欢迎来到新节目".into(),
                voice: "lin_xiaowan".into(),
                model: None,
                language: "chinese".into(),
                style: Some("enthusiastic".into()),
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: Some(9),
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: false,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap();
        assert_eq!(res1.style.as_deref(), Some("enthusiastic"));

        // 4) Built-ins remain available if the clone library is unavailable.
        fs::rename(dir.join("voices"), dir.join("moved-voices")).unwrap();
        fs::write(dir.join("voices"), "not a directory").unwrap();
        assert!(vm.list_voices().await.is_err());
        let res2 = vm
            .synthesize(SpeechRequest {
                input: "晚上好各位听众".into(),
                voice: "Vivian".into(),
                model: None,
                language: "chinese".into(),
                style: None,
                temperature: Some(0.82),
                top_p: Some(0.96),
                top_k: Some(45),
                repetition_penalty: Some(1.12),
                max_tokens: None,
                seed: Some(10),
                instruct: Some("温柔舒缓地朗读".into()),
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: false,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap();
        assert_eq!(res2.mode, "custom");
        assert_eq!(res2.style, None);

        let sent = captured_tts.lock().unwrap().clone();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0]["mode"], "clone");
        assert!(
            sent[0]["ref_audio"]
                .as_str()
                .unwrap()
                .ends_with("styles/enthusiastic.wav")
        );
        assert_eq!(sent[0]["ref_text"], "太棒了刚才那个方案一次成功");
        assert!((sent[0]["temperature"].as_f64().unwrap() - 0.88).abs() < 1e-4);
        assert!((sent[0]["top_p"].as_f64().unwrap() - 0.98).abs() < 1e-4);
        assert_eq!(sent[0]["top_k"], 60);
        assert!((sent[0]["repetition_penalty"].as_f64().unwrap() - 1.18).abs() < 1e-4);

        assert_eq!(sent[1]["mode"], "custom");
        assert_eq!(sent[1]["speaker"], "Vivian");
        assert_eq!(sent[1]["instruct"], "温柔舒缓地朗读");
        assert!((sent[1]["temperature"].as_f64().unwrap() - 0.82).abs() < 1e-4);
        assert!((sent[1]["top_p"].as_f64().unwrap() - 0.96).abs() < 1e-4);
        assert_eq!(sent[1]["top_k"], 45);
        assert!((sent[1]["repetition_penalty"].as_f64().unwrap() - 1.12).abs() < 1e-4);

        tts_srv.abort();
        asr_srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn voice_count_matches_visible_profiles_after_disk_changes() {
        let root = std::env::temp_dir().join(format!("mira-voices-{}", Uuid::new_v4()));
        let mut cfg = MiraConfig::default();
        cfg.storage.voices_dir = root.join("voices").to_string_lossy().into_owned();
        let ledger = Ledger::open(root.join("mira.db")).unwrap();
        let vm = VoiceManager::new(Arc::new(RwLock::new(cfg)), ledger);
        let voices = vm.voices_dir();
        for (id, metadata) in [
            ("empty", r#"{"name":"empty","styles":[]}"#),
            (
                "missing",
                r#"{"name":"missing","styles":[{"id":"m","label":"M","mood":"neutral","ref_audio":"missing.wav"}]}"#,
            ),
            (
                "invalid",
                r#"{"name":"bad","styles":[{"id":"b","label":"B","mood":"neutral","ref_audio":"b.wav","temperature":"bad"}]}"#,
            ),
            ("legacy", r#"{"name":"old","ref_audio":"old.wav"}"#),
            ("broken", "{"),
        ] {
            let dir = voices.join(id);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("profile.json"), metadata).unwrap();
        }
        fs::write(voices.join("legacy/old.wav"), []).unwrap();
        fs::write(voices.join("broken/ref.wav"), []).unwrap();
        let listed = vm.list_voices().await.unwrap();
        let clones: Vec<_> = listed
            .iter()
            .filter(|v| v.mode == "clone")
            .map(|v| (v.id.as_str(), v.ready))
            .collect();
        assert_eq!(
            clones,
            [
                ("broken", Some(true)),
                ("empty", Some(false)),
                ("legacy", Some(true)),
                ("missing", Some(false))
            ]
        );
        assert_eq!(vm.voice_count().await.unwrap(), listed.len());
        fs::remove_file(voices.join("legacy/old.wav")).unwrap();
        assert_eq!(vm.voice_count().await.unwrap(), listed.len() - 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn voice_log_file_creates_under_data_dir_and_rotates_oversized_log() {
        let dir = std::env::temp_dir().join(format!("mira-voice-log-{}", Uuid::new_v4()));

        let (tts_out, tts_err, tts_path) = open_voice_log_stdio(&dir, "tts");
        drop((tts_out, tts_err));
        assert_eq!(tts_path, dir.join("logs").join("voice-tts.log"));
        assert!(tts_path.is_file());

        let (asr_out, asr_err, asr_path) = open_voice_log_stdio(&dir, "asr");
        drop((asr_out, asr_err));
        assert_eq!(asr_path, dir.join("logs").join("voice-asr.log"));
        assert!(asr_path.is_file());

        // Sanitize unexpected worker names safely
        let (_, _, safe_path) = open_voice_log_stdio(&dir, "tts/v2");
        assert_eq!(safe_path.file_name().unwrap(), "voice-tts_v2.log");

        // Oversized log rotates to .log.prev on next open
        let f = fs::File::create(&tts_path).unwrap();
        f.set_len(MAX_VOICE_LOG_BYTES + 1).unwrap();
        drop(f);
        let (_, _, rotated_path) = open_voice_log_stdio(&dir, "tts");
        assert_eq!(rotated_path, tts_path);
        assert!(tts_path.with_extension("log.prev").is_file());
        assert_eq!(
            fs::metadata(tts_path.with_extension("log.prev"))
                .unwrap()
                .len(),
            MAX_VOICE_LOG_BYTES + 1
        );
        assert_eq!(fs::metadata(&tts_path).unwrap().len(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn voice_worker_spawn_captures_stdout_and_stderr_into_data_dir_logs() {
        let dir = std::env::temp_dir().join(format!("mira-voice-spawn-log-{}", Uuid::new_v4()));
        let workers_dir = dir.join("workers");
        fs::create_dir_all(&workers_dir).unwrap();
        let fake_py = dir.join("fake-py.sh");
        fs::write(
            &fake_py,
            "#!/bin/sh\necho '[fake-worker] stdout line'\necho '[fake-worker] stderr line' >&2\nexit 1\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&fake_py, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::write(workers_dir.join("tts_worker.py"), "# dummy\n").unwrap();
        fs::write(workers_dir.join("asr_worker.py"), "# dummy\n").unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.workers_dir = Some(workers_dir.to_string_lossy().into_owned());
        cfg.voice.tts.enabled = true;
        cfg.voice.tts.python_bin = fake_py.to_string_lossy().into_owned();
        cfg.voice.asr.enabled = true;
        cfg.voice.asr.python_bin = fake_py.to_string_lossy().into_owned();

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let vm = VoiceManager::new(Arc::new(RwLock::new(cfg)), ledger);

        assert!(vm.ensure_tts_worker().await.is_err());
        let tts_log = fs::read_to_string(dir.join("logs").join("voice-tts.log")).unwrap();
        assert!(tts_log.contains("[fake-worker] stdout line"));
        assert!(tts_log.contains("[fake-worker] stderr line"));

        assert!(vm.ensure_asr_worker().await.is_err());
        let asr_log = fs::read_to_string(dir.join("logs").join("voice-asr.log")).unwrap();
        assert!(asr_log.contains("[fake-worker] stdout line"));
        assert!(asr_log.contains("[fake-worker] stderr line"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tts_worker_args_and_engine_model_routing() {
        let args = build_tts_worker_args(TtsWorkerArgs {
            script: Path::new("/tmp/tts_worker.py"),
            port: 55889,
            clone_dir: Path::new("/models/clone"),
            custom_dir: Path::new("/models/custom"),
            moss_dir: Path::new("/models/MOSS-TTS-Nano-100M"),
            moss_default_ref_audio: Path::new("/voices/vivian_ref.wav"),
            voxcpm2_dir: Path::new("/models/VoxCPM2"),
            idle_unload_secs: 600,
        });
        assert!(
            args.windows(2)
                .any(|w| w == ["--moss-model-dir", "/models/MOSS-TTS-Nano-100M"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--moss-default-ref-audio", "/voices/vivian_ref.wav"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--voxcpm2-model-dir", "/models/VoxCPM2"])
        );

        let args_no_vox = build_tts_worker_args(TtsWorkerArgs {
            script: Path::new("/tmp/tts_worker.py"),
            port: 55889,
            clone_dir: Path::new("/models/clone"),
            custom_dir: Path::new("/models/custom"),
            moss_dir: Path::new(""),
            moss_default_ref_audio: Path::new(""),
            voxcpm2_dir: Path::new(""),
            idle_unload_secs: 600,
        });
        assert!(!args_no_vox.iter().any(|a| a == "--voxcpm2-model-dir"));
        assert!(!args_no_vox.iter().any(|a| a == "--moss-model-dir"));

        assert_eq!(
            resolve_tts_model_and_engine(None, "qwen3-tts"),
            ("qwen3-tts".to_string(), TtsEngineKind::Qwen3)
        );
        assert_eq!(
            resolve_tts_model_and_engine(Some("moss-tts-nano"), "qwen3-tts"),
            ("moss-tts-nano".to_string(), TtsEngineKind::Moss)
        );
        assert_eq!(
            resolve_tts_model_and_engine(Some("auto"), "moss-tts-nano"),
            ("moss-tts-nano".to_string(), TtsEngineKind::Moss)
        );
        assert_eq!(
            resolve_tts_model_and_engine(Some("qwen3-tts"), "moss-tts-nano"),
            ("qwen3-tts".to_string(), TtsEngineKind::Qwen3)
        );
        assert_eq!(
            resolve_tts_model_and_engine(Some("voxcpm2"), "qwen3-tts"),
            ("voxcpm2".to_string(), TtsEngineKind::VoxCpm2)
        );
        assert_eq!(
            resolve_tts_model_and_engine(Some("VoxCPM2-48k"), "qwen3-tts"),
            ("VoxCPM2-48k".to_string(), TtsEngineKind::VoxCpm2)
        );
        assert_eq!(
            resolve_tts_model_and_engine(Some("default"), "voxcpm2"),
            ("voxcpm2".to_string(), TtsEngineKind::VoxCpm2)
        );
    }

    #[tokio::test]
    async fn synthesize_routes_moss_model_and_requires_moss_dir() {
        use axum::routing::post;
        use axum::{Json, Router};

        let captured: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);
        let tts_app = Router::new().route(
            "/synthesize",
            post(move |Json(payload): Json<serde_json::Value>| {
                let captured = Arc::clone(&captured_clone);
                async move {
                    if let Some(out) = payload.get("output_path").and_then(|v| v.as_str()) {
                        let wav = build_pcm16_wav_bytes(48000, 1, &vec![0_i16; 4800]);
                        fs::write(out, wav).unwrap();
                    }
                    captured.lock().unwrap().push(payload);
                    Json(serde_json::json!({
                        "ok": true,
                        "duration_sec": 0.1,
                        "rtf": 0.08,
                        "sample_rate": 48000
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, tts_app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-voice-moss-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let ref_wav = dir.join("vivian_ref.wav");
        fs::write(
            &ref_wav,
            build_pcm16_wav_bytes(24000, 1, &vec![0_i16; 2400]),
        )
        .unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.voice.tts.enabled = true;

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let cfg_arc = Arc::new(RwLock::new(cfg));
        let vm = VoiceManager::new(Arc::clone(&cfg_arc), Arc::clone(&ledger));
        vm.attach_external_workers_for_test(port, port).await;

        // Missing moss_model_dir -> rejected clearly before hitting worker
        let missing_err = vm
            .synthesize(SpeechRequest {
                input: "测试 MOSS 路由".into(),
                voice: "Vivian".into(),
                model: Some("moss-tts-nano".into()),
                language: "chinese".into(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: Some(7),
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: false,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap_err();
        assert!(missing_err.to_string().contains("moss_model_dir"));

        // Configure moss_model_dir + moss_default_ref_audio -> routes mode="moss"
        {
            let mut guard = cfg_arc.write().unwrap();
            guard.voice.tts.moss_model_dir = dir.join("moss-model").to_string_lossy().into_owned();
            guard.voice.tts.moss_default_ref_audio = ref_wav.to_string_lossy().into_owned();
        }
        let res = vm
            .synthesize(SpeechRequest {
                input: "测试 MOSS 路由成功".into(),
                voice: "Vivian".into(),
                model: Some("moss-tts-nano".into()),
                language: "chinese".into(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: Some(7),
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: false,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap();
        assert_eq!(res.mode, "moss");

        let sent = captured.lock().unwrap().clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0]["mode"], "moss");
        assert_eq!(sent[0]["ref_audio"], ref_wav.to_string_lossy().as_ref());
        assert_eq!(sent[0]["max_tokens"], 375);

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn transcribe_pcm_parses_backend_cancelled_and_cancel_asr_session_never_spawns_idle_worker()
     {
        use axum::{Json, Router, extract::Query as AxumQuery, routing::post};
        use std::collections::HashMap;

        let cancel_hits: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cancel_hits_c = Arc::clone(&cancel_hits);

        let asr_app = Router::new()
            .route(
                "/cancel",
                post(move |Json(payload): Json<serde_json::Value>| {
                    let cancel_hits_c = Arc::clone(&cancel_hits_c);
                    async move {
                        cancel_hits_c.lock().unwrap().push(payload);
                        Json(serde_json::json!({"ok": true}))
                    }
                }),
            )
            .route(
                "/transcribe_pcm",
                post(
                    move |AxumQuery(q): AxumQuery<HashMap<String, String>>| async move {
                        let model = q.get("model").map(String::as_str).unwrap_or("auto");
                        if q.get("req_seq").map(String::as_str) == Some("99") {
                            return Json(serde_json::json!({
                                "ok": false,
                                "cancelled": true,
                                "reason": "stale_or_cancelled",
                                "backend": "sherpa-onnx",
                            }));
                        }
                        if model == "sherpa-onnx" {
                            Json(serde_json::json!({
                                "ok": true,
                                "text": "phase-b-text",
                                "asr_ms": 12,
                                "audio_ms": 100,
                                "backend": "sherpa-onnx",
                            }))
                        } else {
                            // Omit `backend` to verify backward-compatible default "qwen3-asr"
                            Json(serde_json::json!({
                                "ok": true,
                                "text": "phase-a-text",
                                "asr_ms": 95,
                                "audio_ms": 100,
                            }))
                        }
                    },
                ),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, asr_app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-voice-pcm-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.voice.asr.enabled = true;
        cfg.voice.asr.python_bin = "/nonexistent/python".into();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let vm = VoiceManager::new(Arc::new(RwLock::new(cfg)), ledger);

        // 1. Before worker is spawned, cancel_asr_session must be a fast no-op and leave slot None.
        vm.cancel_asr_session("sess-unspawned", 5);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(vm.asr_worker.lock().await.is_none());
        assert!(cancel_hits.lock().unwrap().is_empty());

        // 2. Attach mock worker and verify backend default, explicit backend, cancelled response, and POST /cancel.
        vm.attach_external_workers_for_test(0, port).await;
        let pcm = vec![0u8; 3200];

        let r_default = vm
            .transcribe_pcm(
                &pcm,
                16_000,
                "zh",
                true,
                "qwen3-asr",
                PcmCancelMeta::default(),
            )
            .await
            .unwrap();
        assert_eq!(r_default.text, "phase-a-text");
        assert_eq!(r_default.backend, "qwen3-asr");
        assert!(!r_default.cancelled);

        let r_sherpa = vm
            .transcribe_pcm(
                &pcm,
                16_000,
                "zh",
                true,
                "sherpa-onnx",
                PcmCancelMeta {
                    session_id: Some("sess-live"),
                    generation: Some(2),
                    req_seq: Some(3),
                },
            )
            .await
            .unwrap();
        assert_eq!(r_sherpa.text, "phase-b-text");
        assert_eq!(r_sherpa.backend, "sherpa-onnx");
        assert!(!r_sherpa.cancelled);

        let r_cancelled = vm
            .transcribe_pcm(
                &pcm,
                16_000,
                "zh",
                true,
                "sherpa-onnx",
                PcmCancelMeta {
                    session_id: Some("sess-live"),
                    generation: Some(2),
                    req_seq: Some(99),
                },
            )
            .await
            .unwrap();
        assert!(r_cancelled.cancelled);
        assert_eq!(r_cancelled.backend, "sherpa-onnx");

        vm.cancel_asr_session("sess-live", 7);
        for _ in 0..40 {
            if !cancel_hits.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let hits = cancel_hits.lock().unwrap().clone();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0]["session_id"], "sess-live");
        assert_eq!(hits[0]["gen"], 7);

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn effective_voice_idle_unload_secs_keeps_64gib_apple_silicon_warm_and_honors_explicit_ttls() {
        let gib = 1024_u64 * 1024 * 1024;
        // >= 64 GiB Apple Silicon: unset or default 10m (600s) -> 0 (warm residency)
        assert_eq!(effective_voice_idle_unload_secs("10m", 64 * gib, true), 0);
        assert_eq!(effective_voice_idle_unload_secs("600s", 128 * gib, true), 0);
        assert_eq!(effective_voice_idle_unload_secs("", 64 * gib, true), 0);
        // Any explicit non-default TTL (both longer like 20m and shorter like 3m) is honored!
        assert_eq!(
            effective_voice_idle_unload_secs("20m", 128 * gib, true),
            1200
        );
        assert_eq!(effective_voice_idle_unload_secs("3m", 128 * gib, true), 180);
        assert_eq!(effective_voice_idle_unload_secs("45s", 64 * gib, true), 45);
        assert_eq!(effective_voice_idle_unload_secs("0s", 64 * gib, true), 0);
        // < 64 GiB or non-Apple-Silicon preserves 10-minute idle unloading
        assert_eq!(effective_voice_idle_unload_secs("10m", 32 * gib, true), 600);
        assert_eq!(
            effective_voice_idle_unload_secs("10m", 128 * gib, false),
            600
        );
    }

    #[tokio::test]
    async fn synthesize_speech_stream_streams_live_wav_chunks_without_disk_buffering_and_maps_errors()
     {
        use axum::body::Body;
        use axum::http::{StatusCode, header};
        use axum::response::IntoResponse;
        use axum::routing::post;
        use axum::{Json, Router};
        use futures_util::StreamExt;
        use tokio::sync::Notify;

        fn build_streaming_24k_wav_header() -> Vec<u8> {
            let mut h = Vec::with_capacity(44);
            h.extend_from_slice(b"RIFF");
            h.extend_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
            h.extend_from_slice(b"WAVEfmt ");
            h.extend_from_slice(&16_u32.to_le_bytes());
            h.extend_from_slice(&1_u16.to_le_bytes()); // PCM
            h.extend_from_slice(&1_u16.to_le_bytes()); // mono
            h.extend_from_slice(&24_000_u32.to_le_bytes());
            h.extend_from_slice(&48_000_u32.to_le_bytes());
            h.extend_from_slice(&2_u16.to_le_bytes());
            h.extend_from_slice(&16_u16.to_le_bytes());
            h.extend_from_slice(b"data");
            h.extend_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
            h
        }

        let release_second_chunk = Arc::new(Notify::new());
        let release_cl = Arc::clone(&release_second_chunk);
        let captured: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured_cl = Arc::clone(&captured);

        let tts_app = Router::new().route(
            "/synthesize_stream",
            post(move |Json(payload): Json<serde_json::Value>| {
                let release = Arc::clone(&release_cl);
                let captured = Arc::clone(&captured_cl);
                async move {
                    let text = payload
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if text == "TRIGGER_400" {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({"ok": false, "error": "invalid voice param"})),
                        )
                            .into_response();
                    }
                    if text == "TRIGGER_500" {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(serde_json::json!({"ok": false, "error": "engine failure"})),
                        )
                            .into_response();
                    }
                    captured.lock().unwrap().push(payload);

                    let (tx, rx) = tokio::sync::mpsc::channel::<
                        std::result::Result<bytes::Bytes, std::io::Error>,
                    >(4);
                    tokio::spawn(async move {
                        let mut first = build_streaming_24k_wav_header();
                        first.extend_from_slice(&[0x10, 0x05, 0x20, 0x06]);
                        let _ = tx.send(Ok(bytes::Bytes::from(first))).await;
                        release.notified().await;
                        let _ = tx
                            .send(Ok(bytes::Bytes::from_static(&[0x30, 0x07, 0x40, 0x08])))
                            .await;
                    });
                    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "audio/wav")],
                        Body::from_stream(stream),
                    )
                        .into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, tts_app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-voice-stream-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        fs::create_dir_all(&outputs_dir).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.voice.tts.enabled = true;

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let vm = VoiceManager::new(Arc::new(RwLock::new(cfg)), ledger);
        vm.attach_external_workers_for_test(port, port).await;

        // 1. Validation & error mapping
        let empty_err = vm
            .synthesize_speech_stream(SpeechRequest {
                input: "   ".into(),
                voice: "Vivian".into(),
                model: None,
                language: "chinese".into(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: None,
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: true,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap_err();
        assert!(matches!(empty_err, VoiceOpError::BadRequest(_)));

        let bad_400 = vm
            .synthesize_speech_stream(SpeechRequest {
                input: "TRIGGER_400".into(),
                voice: "Vivian".into(),
                model: None,
                language: "chinese".into(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: None,
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: true,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap_err();
        assert!(matches!(bad_400, VoiceOpError::BadRequest(ref m) if m.contains("invalid voice")));

        let err_500 = vm
            .synthesize_speech_stream(SpeechRequest {
                input: "TRIGGER_500".into(),
                voice: "Vivian".into(),
                model: None,
                language: "chinese".into(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: None,
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: true,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .unwrap_err();
        assert!(matches!(err_500, VoiceOpError::Internal(ref m) if m.contains("engine failure")));

        // 2. Live streaming: receive WAV header + chunk 1 BEFORE chunk 2 is released!
        let stream_resp = vm
            .synthesize_speech_stream(SpeechRequest {
                input: "第一句立即播放。第二句继续生成！".into(),
                voice: "Vivian".into(),
                model: None,
                language: "chinese".into(),
                style: None,
                temperature: Some(0.75),
                top_p: Some(0.92),
                top_k: Some(40),
                repetition_penalty: Some(1.1),
                max_tokens: Some(800),
                seed: Some(42),
                instruct: Some("自然亲切".into()),
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: true,
                verify_asr: false,
                max_retries: 0,
                min_similarity: 0.88,
            })
            .await
            .expect("streaming response headers");
        assert_eq!(stream_resp.content_type, "audio/wav");
        assert_eq!(stream_resp.sample_rate, 24_000);
        assert_eq!(stream_resp.voice, "Vivian");
        assert_eq!(stream_resp.mode, "custom");

        let mut byte_stream = stream_resp.bytes_stream();
        let mut acc = Vec::new();
        while acc.len() < 48 {
            let chunk = tokio::time::timeout(Duration::from_secs(2), byte_stream.next())
                .await
                .expect("chunk 1 must stream before chunk 2 is released")
                .expect("stream item")
                .expect("valid bytes");
            acc.extend_from_slice(&chunk);
        }
        assert_eq!(&acc[..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(acc[4..8].try_into().unwrap()),
            0xFFFF_FFFF
        );
        assert_eq!(&acc[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(acc[24..28].try_into().unwrap()), 24_000);
        assert_eq!(
            u32::from_le_bytes(acc[40..44].try_into().unwrap()),
            0xFFFF_FFFF
        );
        assert_eq!(&acc[44..48], &[0x10, 0x05, 0x20, 0x06]);

        release_second_chunk.notify_one();
        while let Some(item) = tokio::time::timeout(Duration::from_secs(2), byte_stream.next())
            .await
            .expect("remaining stream")
        {
            acc.extend_from_slice(&item.expect("chunk 2 bytes"));
        }
        assert_eq!(acc.len(), 52);
        assert_eq!(&acc[48..52], &[0x30, 0x07, 0x40, 0x08]);

        // Zero disk buffering under outputs_dir!
        assert_eq!(fs::read_dir(&outputs_dir).unwrap().count(), 0);

        let sent = captured.lock().unwrap().clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0]["speaker"], "Vivian");
        assert_eq!(sent[0]["instruct"], "自然亲切");
        assert_eq!(sent[0]["top_k"], 40);
        assert_eq!(sent[0]["sample_rate"], 24_000);

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn voxcpm2_routing_voice_design_cloning_and_sample_rate_validation() {
        use axum::body::Body;
        use axum::http::{StatusCode, header};
        use axum::response::IntoResponse;
        use axum::routing::post;
        use axum::{Json, Router};

        let captured_sync: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured_stream: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let sync_c = Arc::clone(&captured_sync);
        let stream_c = Arc::clone(&captured_stream);

        let tts_app = Router::new()
            .route(
                "/synthesize",
                post(move |Json(payload): Json<serde_json::Value>| {
                    let sync_c = Arc::clone(&sync_c);
                    async move {
                        let sr = payload
                            .get("sample_rate")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(48_000) as u32;
                        if let Some(out) = payload.get("output_path").and_then(|v| v.as_str()) {
                            let wav =
                                build_pcm16_wav_bytes(sr, 1, &vec![0_i16; (sr / 10) as usize]);
                            fs::write(out, wav).unwrap();
                        }
                        sync_c.lock().unwrap().push(payload);
                        Json(serde_json::json!({
                            "ok": true,
                            "duration_sec": 0.1,
                            "rtf": 0.05,
                            "sample_rate": sr
                        }))
                    }
                }),
            )
            .route(
                "/synthesize_stream",
                post(move |Json(payload): Json<serde_json::Value>| {
                    let stream_c = Arc::clone(&stream_c);
                    async move {
                        let sr = payload
                            .get("sample_rate")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(24_000) as u32;
                        stream_c.lock().unwrap().push(payload);
                        let mut hdr = Vec::with_capacity(48);
                        hdr.extend_from_slice(b"RIFF");
                        hdr.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                        hdr.extend_from_slice(b"WAVE");
                        hdr.extend_from_slice(b"fmt ");
                        hdr.extend_from_slice(&16u32.to_le_bytes());
                        hdr.extend_from_slice(&1u16.to_le_bytes());
                        hdr.extend_from_slice(&1u16.to_le_bytes());
                        hdr.extend_from_slice(&sr.to_le_bytes());
                        hdr.extend_from_slice(&(sr * 2).to_le_bytes());
                        hdr.extend_from_slice(&2u16.to_le_bytes());
                        hdr.extend_from_slice(&16u16.to_le_bytes());
                        hdr.extend_from_slice(b"data");
                        hdr.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                        hdr.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "audio/wav")],
                            Body::from(hdr),
                        )
                            .into_response()
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, tts_app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-voice-voxcpm2-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.voice.tts.enabled = true;

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let cfg_arc = Arc::new(RwLock::new(cfg));
        let vm = VoiceManager::new(Arc::clone(&cfg_arc), Arc::clone(&ledger));
        vm.attach_external_workers_for_test(port, port).await;

        let make_req = || SpeechRequest {
            input: "测试 VoxCPM2 合成".into(),
            voice: "design".into(),
            model: Some("voxcpm2".into()),
            language: "chinese".into(),
            style: None,
            temperature: None,
            top_p: None,
            top_k: None,
            repetition_penalty: None,
            max_tokens: None,
            seed: Some(11),
            instruct: Some("温柔清亮的年轻女声，语速自然".into()),
            sample_rate: None,
            ddpm_steps: None,
            loudnorm: false,
            verify_asr: false,
            max_retries: 0,
            min_similarity: 0.88,
        };

        // 1. Missing voxcpm2_model_dir -> BadRequest naming voxcpm2_model_dir
        let missing_err = vm.synthesize_speech_stream(make_req()).await.unwrap_err();
        assert!(
            matches!(missing_err, VoiceOpError::BadRequest(ref m) if m.contains("voxcpm2_model_dir")),
            "expected BadRequest mentioning voxcpm2_model_dir, got {missing_err:?}"
        );

        // Configure voxcpm2_model_dir
        {
            let mut guard = cfg_arc.write().unwrap();
            guard.voice.tts.voxcpm2_model_dir =
                dir.join("voxcpm2-model").to_string_lossy().into_owned();
        }

        // 2. Invalid sample_rate and ddpm_steps rejected cleanly
        let mut bad_sr_req = make_req();
        bad_sr_req.sample_rate = Some(16_000);
        assert!(matches!(
            vm.synthesize_speech_stream(bad_sr_req).await,
            Err(VoiceOpError::BadRequest(ref m)) if m.contains("sample_rate")
        ));

        let mut bad_steps_req = make_req();
        bad_steps_req.ddpm_steps = Some(1);
        assert!(matches!(
            vm.synthesize_speech_stream(bad_steps_req).await,
            Err(VoiceOpError::BadRequest(ref m)) if m.contains("ddpm_steps")
        ));

        // 3. Voice Design mode: voice="design" / "" / "auto" / unrecorded clone voice + instruct
        let unrecorded = vm
            .create_voice(CreateVoiceRequest {
                name: "DraftVoice".into(),
                id: Some("draft_voice".into()),
                language: Some("chinese".into()),
                description: None,
                default_temperature: None,
            })
            .unwrap();
        assert_eq!(unrecorded.ready, Some(false));

        for voice_alias in ["", "design", "auto", "Vivian", "draft_voice"] {
            let mut req = make_req();
            req.voice = voice_alias.to_string();
            req.sample_rate = Some(48_000);
            req.ddpm_steps = Some(8);
            let stream_resp = vm
                .synthesize_speech_stream(req)
                .await
                .unwrap_or_else(|e| panic!("voice design failed for '{voice_alias}': {e}"));
            assert_eq!(stream_resp.mode, "voxcpm2");
            assert_eq!(stream_resp.sample_rate, 48_000);
        }

        // Unrecorded clone voice WITHOUT instruct still rejected cleanly
        let mut no_instruct_unrec = make_req();
        no_instruct_unrec.voice = "draft_voice".into();
        no_instruct_unrec.instruct = None;
        assert!(matches!(
            vm.synthesize_speech_stream(no_instruct_unrec).await,
            Err(VoiceOpError::BadRequest(ref m)) if m.contains("no recorded reference styles")
        ));

        // 4. Registered clone voice with recorded style -> passes ref_audio + ref_text + instruct
        let recorded_dir = dir.join("voices/recorded_voice/styles");
        fs::create_dir_all(&recorded_dir).unwrap();
        let style_wav = recorded_dir.join("natural.wav");
        fs::write(
            &style_wav,
            build_pcm16_wav_bytes(24_000, 1, &vec![0_i16; 2400]),
        )
        .unwrap();
        write_stored_profile_atomic(
            &dir.join("voices/recorded_voice"),
            &StoredVoiceProfile {
                name: "RecordedVoice".into(),
                language: "chinese".into(),
                description: None,
                default_style: Some("natural".into()),
                default_temperature: None,
                styles: vec![StoredVoiceStyle {
                    id: "natural".into(),
                    label: "自然".into(),
                    mood: "natural".into(),
                    ref_audio: "styles/natural.wav".into(),
                    ref_text: "这是参考语音文本".into(),
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    repetition_penalty: None,
                    duration_sec: Some(5.0),
                    dynamic_range_db: Some(12.0),
                    voiced_ratio: Some(0.8),
                    peak_db: Some(-4.0),
                    quality_grade: Some("great".into()),
                    warnings: vec![],
                    created_at: None,
                }],
            },
        )
        .unwrap();

        let mut clone_instruct_req = make_req();
        clone_instruct_req.voice = "recorded_voice".into();
        clone_instruct_req.instruct = Some("轻快愉悦的语气".into());
        clone_instruct_req.ddpm_steps = Some(12);
        clone_instruct_req.sample_rate = None; // verify backward-compat default 24000 on stream
        let clone_stream = vm
            .synthesize_speech_stream(clone_instruct_req.clone())
            .await
            .unwrap();
        assert_eq!(clone_stream.mode, "voxcpm2");
        assert_eq!(clone_stream.sample_rate, 24_000);

        // Also test non-streaming synthesize + ledger model naming
        let sync_res = vm.synthesize(clone_instruct_req).await.unwrap();
        assert_eq!(sync_res.mode, "voxcpm2");
        assert_eq!(sync_res.voice, "recorded_voice");

        let sent_stream = captured_stream.lock().unwrap().clone();
        assert_eq!(sent_stream.len(), 6);
        // First 5 are voice design -> ref_audio is null, sample_rate=48000, ddpm_steps=8
        for item in &sent_stream[..5] {
            assert_eq!(item["mode"], "voxcpm2");
            assert!(item["ref_audio"].is_null());
            assert_eq!(item["instruct"], "温柔清亮的年轻女声，语速自然");
            assert_eq!(item["sample_rate"], 48_000);
            assert_eq!(item["ddpm_steps"], 8);
        }
        // 6th is clone + instruct -> ref_audio set, ref_text set, instruct passed through, default sample_rate=24000
        assert_eq!(sent_stream[5]["mode"], "voxcpm2");
        let expected_ref = fs::canonicalize(&style_wav).unwrap_or(style_wav);
        assert_eq!(
            sent_stream[5]["ref_audio"],
            expected_ref.to_string_lossy().as_ref()
        );
        assert_eq!(sent_stream[5]["ref_text"], "这是参考语音文本");
        assert_eq!(sent_stream[5]["instruct"], "轻快愉悦的语气");
        assert_eq!(sent_stream[5]["sample_rate"], 24_000);
        assert_eq!(sent_stream[5]["ddpm_steps"], 12);

        let sent_sync = captured_sync.lock().unwrap().clone();
        assert_eq!(sent_sync.len(), 1);
        assert_eq!(sent_sync[0]["mode"], "voxcpm2");
        assert_eq!(sent_sync[0]["ddpm_steps"], 12);
        assert!(sent_sync[0].get("sample_rate").is_none());

        ledger.shutdown().await;
        let jobs = ledger.list_jobs(5, Some("tts")).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].model, "voxcpm2:recorded_voice");

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }
}
