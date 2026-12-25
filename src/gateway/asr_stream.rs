use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::Query;
use axum::extract::State;
use axum::extract::rejection::QueryRejection;
use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use serde::Deserialize;
use tokio::task::JoinHandle;
use uuid::Uuid;

use super::AppState;
use super::error::MiraError;
use crate::voice::{PcmCancelMeta, PcmTranscribeResult, VoiceManager};

const MIN_SAMPLE_RATE: u32 = 8_000;
const MAX_SAMPLE_RATE: u32 = 48_000;
const DEFAULT_SAMPLE_RATE: u32 = 16_000;

const MIN_PARTIAL_INTERVAL_MS: u64 = 150;
const MAX_PARTIAL_INTERVAL_MS: u64 = 1_000;
const DEFAULT_PARTIAL_INTERVAL_MS: u64 = 250;

const MIN_SILENCE_END_MS: u64 = 200;
const MAX_SILENCE_END_MS: u64 = 3_000;
const DEFAULT_SILENCE_END_MS: u64 = 650;

const MAX_UTTERANCE_SECS: usize = 60;
const PARTIAL_SLIDING_WINDOW_SECS: usize = 10; // <= 160,000 samples @ 16kHz partial tail window
const VAD_FRAME_MS: u64 = 20;
const VAD_PREROLL_SILENCE_FRAMES: usize = 10; // 200ms pre-roll before onset
const VAD_ONSET_REQUIRED_FRAMES: usize = 3; // >= 60ms active speech triggers speech_start (rejects <= 40ms keyboard clicks)
const VAD_MIN_ENERGY_THRESHOLD: f64 = 0.013;
const VAD_NOISE_MULTIPLIER: f64 = 3.2;
const VAD_CODA_MIN_ENERGY_THRESHOLD: f64 = 0.0055; // lower hysteresis continuation floor preserves soft consonant codas
const VAD_CODA_NOISE_MULTIPLIER: f64 = 1.8;
const VAD_MAX_ONSET_CREST_FACTOR: f64 = 6.5; // rejects sharp impulsive mechanical keystrokes
const MAX_QUEUED_MSGS_DURING_FINAL: usize = 512;

fn default_model() -> String {
    "auto".to_string()
}

fn default_language() -> String {
    "zh".to_string()
}

fn default_sample_rate() -> u32 {
    DEFAULT_SAMPLE_RATE
}

fn default_true() -> bool {
    true
}

fn deserialize_bool_flexible<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RawBool {
        Bool(bool),
        Str(String),
    }

    match RawBool::deserialize(deserializer)? {
        RawBool::Bool(b) => Ok(b),
        RawBool::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            other => Err(serde::de::Error::custom(format!(
                "invalid boolean value '{other}'"
            ))),
        },
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AsrStreamQuery {
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_bool_flexible"
    )]
    pub auto_eos: bool,
    #[serde(default)]
    pub partial_interval_ms: Option<u64>,
    #[serde(default)]
    pub silence_end_ms: Option<u64>,
}

#[derive(Debug, Clone)]
struct StreamSessionConfig {
    model: String,
    language: String,
    sample_rate: u32,
    auto_eos: bool,
    partial_interval_ms: u64,
    silence_end_ms: u64,
}

impl StreamSessionConfig {
    fn from_query(q: AsrStreamQuery) -> Result<Self, MiraError> {
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&q.sample_rate) {
            return Err(MiraError::bad_request(format!(
                "sample_rate {} out of supported range {}..={}",
                q.sample_rate, MIN_SAMPLE_RATE, MAX_SAMPLE_RATE
            ))
            .with_code("invalid_sample_rate"));
        }
        let model = {
            let trimmed = q.model.trim();
            if trimmed.is_empty() {
                "auto".to_string()
            } else {
                trimmed.to_string()
            }
        };
        let language = {
            let trimmed = q.language.trim();
            if trimmed.is_empty() {
                "zh".to_string()
            } else {
                trimmed.to_string()
            }
        };
        let partial_interval_ms = q
            .partial_interval_ms
            .unwrap_or(DEFAULT_PARTIAL_INTERVAL_MS)
            .clamp(MIN_PARTIAL_INTERVAL_MS, MAX_PARTIAL_INTERVAL_MS);
        let silence_end_ms = q
            .silence_end_ms
            .unwrap_or(DEFAULT_SILENCE_END_MS)
            .clamp(MIN_SILENCE_END_MS, MAX_SILENCE_END_MS);

        Ok(Self {
            model,
            language,
            sample_rate: q.sample_rate,
            auto_eos: q.auto_eos,
            partial_interval_ms,
            silence_end_ms,
        })
    }
}

/// PCM16LE mono input for one worker request. Never discard the head of a sentence.
#[derive(Debug)]
pub(crate) struct UtteranceBuffer {
    sample_rate: u32,
    max_bytes: usize,
    buf: Vec<u8>,
    total_samples: u64,
    active_speech_samples: u64,
}

impl UtteranceBuffer {
    pub(crate) fn new(sample_rate: u32) -> Self {
        let max_bytes = (sample_rate as usize)
            .saturating_mul(2)
            .saturating_mul(MAX_UTTERANCE_SECS);
        Self {
            sample_rate,
            max_bytes,
            buf: Vec::new(),
            total_samples: 0,
            active_speech_samples: 0,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn len_bytes(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn total_samples(&self) -> u64 {
        self.total_samples
    }

    pub(crate) fn speech_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            0
        } else {
            self.total_samples.saturating_mul(1000) / u64::from(self.sample_rate)
        }
    }

    pub(crate) fn active_speech_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            0
        } else {
            self.active_speech_samples.saturating_mul(1000) / u64::from(self.sample_rate)
        }
    }

    pub(crate) fn push_pcm(&mut self, pcm: &[u8], active_samples: u64) {
        let even_len = pcm.len() & !1;
        if even_len == 0 || self.max_bytes == 0 {
            return;
        }
        self.total_samples = self.total_samples.saturating_add((even_len / 2) as u64);
        self.active_speech_samples = self.active_speech_samples.saturating_add(active_samples);
        let available = self.max_bytes - self.buf.len();
        self.buf.extend_from_slice(&pcm[..even_len.min(available)]);
    }

    fn overflowed(&self) -> bool {
        self.total_samples > (self.max_bytes / 2) as u64
    }

    fn take_pcm(&mut self) -> Vec<u8> {
        let pcm = std::mem::take(&mut self.buf);
        self.clear();
        pcm
    }

    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.total_samples = 0;
        self.active_speech_samples = 0;
    }

    /// Return a bounded 10-second trailing PCM16LE slice (`<= 160,000` samples @ 16kHz) for live
    /// partials alongside whether the left edge of the utterance has slid past the window.
    /// The full `self.buf` remains intact for `speech_end` / `eos` finalization.
    pub(crate) fn partial_tail_snapshot(&self) -> (Vec<u8>, bool) {
        let max_partial_bytes = (self.sample_rate as usize)
            .saturating_mul(2)
            .saturating_mul(PARTIAL_SLIDING_WINDOW_SECS);
        if max_partial_bytes == 0 || self.buf.len() <= max_partial_bytes {
            (self.buf.clone(), false)
        } else {
            let start = (self.buf.len() - max_partial_bytes) & !1;
            (self.buf[start..].to_vec(), true)
        }
    }
}

/// Strictly monotonic character-level LCP tracker with ASCII word-boundary protection.
#[derive(Debug, Default, Clone)]
pub(crate) struct StablePrefixTracker {
    committed: String,
    prev_text: Option<String>,
}

impl StablePrefixTracker {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub(crate) fn committed(&self) -> &str {
        &self.committed
    }

    pub(crate) fn reset(&mut self) {
        self.committed.clear();
        self.prev_text = None;
    }

    /// Reconcile a bounded 10-second sliding-window partial transcript with the already-committed
    /// prefix so live dictation text never loses earlier words when utterances exceed 10 seconds.
    pub(crate) fn reconcile_sliding_window_text(&self, tail_text: &str) -> String {
        if self.committed.is_empty() || tail_text.is_empty() {
            return tail_text.to_string();
        }
        if tail_text.starts_with(&self.committed) {
            return tail_text.to_string();
        }

        let committed_chars: Vec<(usize, char)> = self.committed.char_indices().collect();
        let search_start = committed_chars.len().saturating_sub(160);
        for &(c_off, _) in &committed_chars[search_start..] {
            let anchor = &self.committed[c_off..];
            let anchor_chars = anchor.chars().count();
            let has_non_ascii = !anchor.is_ascii();
            let min_len = if has_non_ascii { 2 } else { 4 };
            if anchor_chars < min_len {
                break;
            }
            if let Some(t_off) = tail_text.find(anchor) {
                let mut stitched =
                    String::with_capacity(c_off + tail_text.len().saturating_sub(t_off));
                stitched.push_str(&self.committed[..c_off]);
                stitched.push_str(&tail_text[t_off..]);
                return stitched;
            }
        }

        let needs_space = self
            .committed
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_alphanumeric())
            && tail_text
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        let mut fallback = String::with_capacity(
            self.committed.len() + tail_text.len() + usize::from(needs_space),
        );
        fallback.push_str(&self.committed);
        if needs_space {
            fallback.push(' ');
        }
        fallback.push_str(tail_text);
        fallback
    }

    pub(crate) fn update(&mut self, curr_text: &str) -> &str {
        if let Some(prev) = self.prev_text.as_deref() {
            let mut lcp_bytes = 0usize;
            for (ca, cb) in prev.chars().zip(curr_text.chars()) {
                if ca == cb {
                    lcp_bytes += ca.len_utf8();
                } else {
                    break;
                }
            }

            let curr_continues_alnum = curr_text[lcp_bytes..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());
            let prev_continues_alnum = prev[lcp_bytes..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());

            let mut candidate = &curr_text[..lcp_bytes];
            if curr_continues_alnum || prev_continues_alnum {
                let trimmed_len = candidate
                    .trim_end_matches(|c: char| c.is_ascii_alphanumeric())
                    .len();
                candidate = &candidate[..trimmed_len];
            }

            if candidate.starts_with(&self.committed) && candidate.len() > self.committed.len() {
                self.committed.clear();
                self.committed.push_str(candidate);
            }
        }
        self.prev_text = Some(curr_text.to_string());
        &self.committed
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VadTransition {
    SpeechStart { ms: u64 },
    SpeechEnd { ms: u64 },
    SegmentFull,
}

/// Pure-Rust adaptive energy Voice Activity Detector operating on 20ms PCM16LE subframes
/// with a 200ms leading pre-roll ring buffer.
#[derive(Debug)]
pub(crate) struct EnergyVad {
    sample_rate: u32,
    frame_samples: usize,
    frame_bytes: usize,
    preroll_max_frames: usize,
    silence_end_ms: u64,
    noise_floor: f64,
    in_speech: bool,
    onset_frames: usize,
    silence_ms: u64,
    processed_samples: u64,
    pending_pcm: Vec<u8>,
    preroll: VecDeque<Vec<u8>>,
}

impl EnergyVad {
    pub(crate) fn new(sample_rate: u32, silence_end_ms: u64) -> Self {
        let frame_samples = ((sample_rate as usize) * (VAD_FRAME_MS as usize) / 1000).max(1);
        let frame_bytes = frame_samples * 2;
        let preroll_max_frames = VAD_PREROLL_SILENCE_FRAMES + VAD_ONSET_REQUIRED_FRAMES;
        Self {
            sample_rate,
            frame_samples,
            frame_bytes,
            preroll_max_frames,
            silence_end_ms: silence_end_ms.clamp(MIN_SILENCE_END_MS, MAX_SILENCE_END_MS),
            noise_floor: 0.002,
            in_speech: false,
            onset_frames: 0,
            silence_ms: 0,
            processed_samples: 0,
            pending_pcm: Vec::with_capacity(frame_bytes * 2),
            preroll: VecDeque::with_capacity(preroll_max_frames + 1),
        }
    }

    #[cfg(test)]
    pub(crate) fn in_speech(&self) -> bool {
        self.in_speech
    }

    #[cfg(test)]
    pub(crate) fn noise_floor(&self) -> f64 {
        self.noise_floor
    }

    pub(crate) fn stream_ms(&self) -> u64 {
        if self.sample_rate == 0 {
            0
        } else {
            self.processed_samples.saturating_mul(1000) / u64::from(self.sample_rate)
        }
    }

    pub(crate) fn reset(&mut self) {
        self.in_speech = false;
        self.onset_frames = 0;
        self.silence_ms = 0;
        self.pending_pcm.clear();
        self.preroll.clear();
    }

    /// Flush any sub-20ms trailing samples (or micro-utterance onset frames) on explicit `eos`.
    pub(crate) fn flush_for_eos(&mut self, utterance: &mut UtteranceBuffer) {
        if self.in_speech {
            if !self.pending_pcm.is_empty() {
                let even = self.pending_pcm.len() & !1;
                utterance.push_pcm(&self.pending_pcm[..even], (even / 2) as u64);
            }
        } else if utterance.is_empty() && self.onset_frames > 0 {
            while let Some(frame) = self.preroll.pop_front() {
                utterance.push_pcm(&frame, 0);
            }
            if !self.pending_pcm.is_empty() {
                let even = self.pending_pcm.len() & !1;
                utterance.push_pcm(&self.pending_pcm[..even], 0);
            }
        }
        self.reset();
    }

    fn frame_rms_and_peak(frame_pcm: &[u8], frame_samples: usize) -> (f64, f64) {
        if frame_samples == 0 {
            return (0.0, 0.0);
        }
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f64;
        for &chunk in frame_pcm.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes(chunk);
            let norm = (f64::from(sample) / 32768.0).abs();
            if norm > peak {
                peak = norm;
            }
            sum_sq += norm * norm;
        }
        ((sum_sq / (frame_samples as f64)).sqrt(), peak)
    }

    pub(crate) fn peek_complete_subframes_pcm(&self, raw_pcm: &[u8]) -> Vec<u8> {
        let even_len = raw_pcm.len() & !1;
        let total_len = self.pending_pcm.len() + even_len;
        let complete_bytes = (total_len / self.frame_bytes) * self.frame_bytes;
        if complete_bytes == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(complete_bytes);
        let from_pending = self.pending_pcm.len().min(complete_bytes);
        out.extend_from_slice(&self.pending_pcm[..from_pending]);
        let needed_from_raw = complete_bytes - from_pending;
        if needed_from_raw > 0 {
            out.extend_from_slice(&raw_pcm[..needed_from_raw]);
        }
        out
    }

    /// Feed an arbitrary PCM16LE byte chunk (safely truncating any trailing odd byte) and invoke
    /// `on_transition` synchronously at the exact 20ms subframe boundary where `speech_start`
    /// or `speech_end` occurs.
    #[cfg(test)]
    pub(crate) fn process_chunk<F>(
        &mut self,
        raw_pcm: &[u8],
        utterance: &mut UtteranceBuffer,
        on_transition: F,
    ) where
        F: FnMut(VadTransition, &mut UtteranceBuffer),
    {
        self.process_chunk_with_decisions(raw_pcm, None, utterance, on_transition);
    }

    pub(crate) fn process_chunk_with_decisions<F>(
        &mut self,
        raw_pcm: &[u8],
        external_decisions: Option<&[bool]>,
        utterance: &mut UtteranceBuffer,
        mut on_transition: F,
    ) where
        F: FnMut(VadTransition, &mut UtteranceBuffer),
    {
        let even_len = raw_pcm.len() & !1;
        if even_len == 0 {
            return;
        }
        self.pending_pcm.extend_from_slice(&raw_pcm[..even_len]);

        let num_frames = self.pending_pcm.len() / self.frame_bytes;
        let valid_decisions = external_decisions.filter(|d| d.len() == num_frames);

        let mut offset = 0usize;
        let mut frame_idx = 0usize;
        while offset + self.frame_bytes <= self.pending_pcm.len() {
            let frame = self.pending_pcm[offset..offset + self.frame_bytes].to_vec();
            let ext_active = valid_decisions.map(|d| d[frame_idx]);
            offset += self.frame_bytes;
            frame_idx += 1;
            self.process_subframe(frame, ext_active, utterance, &mut on_transition);
        }
        if offset > 0 {
            self.pending_pcm.drain(..offset);
        }
    }

    fn process_subframe<F>(
        &mut self,
        frame: Vec<u8>,
        external_active: Option<bool>,
        utterance: &mut UtteranceBuffer,
        on_transition: &mut F,
    ) where
        F: FnMut(VadTransition, &mut UtteranceBuffer),
    {
        self.processed_samples = self
            .processed_samples
            .saturating_add(self.frame_samples as u64);
        let (rms, peak) = Self::frame_rms_and_peak(&frame, self.frame_samples);
        let onset_threshold =
            (self.noise_floor * VAD_NOISE_MULTIPLIER).max(VAD_MIN_ENERGY_THRESHOLD);
        let coda_threshold =
            (self.noise_floor * VAD_CODA_NOISE_MULTIPLIER).max(VAD_CODA_MIN_ENERGY_THRESHOLD);
        let is_impulsive_click = rms > 0.0 && (peak / rms) > VAD_MAX_ONSET_CREST_FACTOR;

        if !self.in_speech {
            if self.preroll.len() >= self.preroll_max_frames {
                self.preroll.pop_front();
            }
            self.preroll.push_back(frame);

            let (is_active, required_onset_frames) = match external_active {
                // Silero VAD already enforces min_speech_duration (60ms) internally.
                Some(silero_speech) => (silero_speech, 1),
                None => (
                    rms > onset_threshold && !is_impulsive_click,
                    VAD_ONSET_REQUIRED_FRAMES,
                ),
            };

            if is_active {
                self.onset_frames += 1;
                if self.onset_frames >= required_onset_frames {
                    self.in_speech = true;
                    let triggered_frames = self.onset_frames;
                    self.onset_frames = 0;
                    self.silence_ms = 0;

                    let total_preroll = self.preroll.len();
                    let active_start_idx = total_preroll.saturating_sub(triggered_frames);
                    let mut idx = 0usize;
                    while let Some(pre_frame) = self.preroll.pop_front() {
                        let active = if idx >= active_start_idx {
                            self.frame_samples as u64
                        } else {
                            0
                        };
                        utterance.push_pcm(&pre_frame, active);
                        idx += 1;
                    }
                    on_transition(
                        VadTransition::SpeechStart {
                            ms: self.stream_ms(),
                        },
                        utterance,
                    );
                }
            } else {
                self.onset_frames = 0;
                if !is_impulsive_click && rms <= onset_threshold {
                    self.noise_floor = (0.95 * self.noise_floor + 0.05 * rms).clamp(0.0005, 0.08);
                }
            }
        } else {
            let is_active = external_active.unwrap_or(rms > coda_threshold);
            if is_active {
                self.silence_ms = 0;
                utterance.push_pcm(&frame, self.frame_samples as u64);
            } else {
                self.silence_ms = self.silence_ms.saturating_add(VAD_FRAME_MS);
                utterance.push_pcm(&frame, 0);
                if self.silence_ms >= self.silence_end_ms {
                    self.in_speech = false;
                    self.silence_ms = 0;
                    self.onset_frames = 0;
                    self.preroll.clear();
                    on_transition(
                        VadTransition::SpeechEnd {
                            ms: self.stream_ms(),
                        },
                        utterance,
                    );
                }
            }
        }
        // Split at a whole VAD frame. Keep the detector active across the boundary.
        if self.in_speech && utterance.max_bytes - utterance.buf.len() < self.frame_bytes {
            on_transition(VadTransition::SegmentFull, utterance);
        }
    }
}

struct InflightPartial {
    epoch: u64,
    speech_ms: u64,
    window_slid: bool,
    handle: JoinHandle<anyhow::Result<PcmTranscribeResult>>,
}

impl Drop for InflightPartial {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

enum ControlCommand {
    Eos,
    Reset,
}

fn parse_control_frame(raw: &str) -> Result<ControlCommand, String> {
    let val: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid JSON control frame: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("control frame must be a JSON object".to_string());
    };
    match obj.get("type").and_then(|v| v.as_str()) {
        Some("eos") => Ok(ControlCommand::Eos),
        Some("reset") => Ok(ControlCommand::Reset),
        Some(other) => Err(format!(
            "unknown control frame type '{other}'; expected 'eos' or 'reset'"
        )),
        None => Err("control frame missing string field 'type'".to_string()),
    }
}

async fn send_json_frame(socket: &mut WebSocket, payload: serde_json::Value) -> Result<(), ()> {
    socket
        .send(Message::Text(payload.to_string().into()))
        .await
        .map_err(|_| ())
}

pub(crate) async fn v1_audio_transcriptions_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    query_res: Result<Query<AsrStreamQuery>, QueryRejection>,
    ws_res: Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    let Query(query) = match query_res {
        Ok(q) => q,
        Err(rej) => {
            return MiraError::bad_request(format!("invalid query parameters: {rej}"))
                .into_response_with_cors(&headers);
        }
    };
    let session_cfg = match StreamSessionConfig::from_query(query) {
        Ok(cfg) => cfg,
        Err(err) => return err.into_response_with_cors(&headers),
    };
    let ws = match ws_res {
        Ok(ws) => ws,
        Err(rej) => {
            return MiraError::bad_request(format!("websocket upgrade required: {rej}"))
                .into_response_with_cors(&headers);
        }
    };

    ws.on_upgrade(move |socket| handle_asr_ws(socket, state, session_cfg))
}

struct SessionCancelGuard {
    voice: Arc<VoiceManager>,
    session_id: String,
}

impl Drop for SessionCancelGuard {
    fn drop(&mut self) {
        self.voice
            .cancel_asr_session(&self.session_id, i64::MAX as u64);
    }
}

struct SessionRuntime {
    session_id: String,
    vad: EnergyVad,
    vad_needs_remote_reset: bool,
    utterance: UtteranceBuffer,
    prefix_tracker: StablePrefixTracker,
    inflight_partial: Option<InflightPartial>,
    utterance_epoch: u64,
    partial_req_seq: u64,
    partial_seq: u64,
    last_partial_samples: u64,
    last_partial_at: Option<Instant>,
}

impl SessionRuntime {
    fn new(cfg: &StreamSessionConfig) -> Self {
        Self {
            session_id: Uuid::new_v4().simple().to_string(),
            vad: EnergyVad::new(cfg.sample_rate, cfg.silence_end_ms),
            vad_needs_remote_reset: false,
            utterance: UtteranceBuffer::new(cfg.sample_rate),
            prefix_tracker: StablePrefixTracker::new(),
            inflight_partial: None,
            utterance_epoch: 0,
            partial_req_seq: 0,
            partial_seq: 0,
            last_partial_samples: 0,
            last_partial_at: None,
        }
    }

    fn reset_partials(&mut self) {
        self.inflight_partial = None;
        self.utterance_epoch = self.utterance_epoch.wrapping_add(1);
        self.partial_req_seq = 0;
        self.prefix_tracker.reset();
        self.partial_seq = 0;
        self.last_partial_samples = 0;
        self.last_partial_at = None;
    }

    fn reset_all(&mut self) {
        self.reset_partials();
        self.utterance.clear();
        self.vad.reset();
        self.vad_needs_remote_reset = true;
    }

    fn maybe_spawn_partial(
        &mut self,
        state: &Arc<AppState>,
        cfg: &StreamSessionConfig,
        from_timer_tick: bool,
    ) {
        if self.inflight_partial.is_some() || self.utterance.is_empty() {
            return;
        }
        if self.utterance.total_samples() <= self.last_partial_samples {
            return;
        }
        let min_gap = Duration::from_millis(cfg.partial_interval_ms);
        if self.last_partial_at.is_some_and(|t| t.elapsed() < min_gap) {
            return;
        }
        let min_first_active_ms = cfg.partial_interval_ms.min(200);
        if self.last_partial_at.is_none() {
            if self.utterance.active_speech_ms() < min_first_active_ms {
                return;
            }
        } else if !from_timer_tick {
            return;
        }

        let (pcm_snapshot, window_slid) = self.utterance.partial_tail_snapshot();
        let speech_ms = self.utterance.speech_ms();
        let epoch = self.utterance_epoch;
        self.partial_req_seq = self.partial_req_seq.saturating_add(1);
        let req_seq = self.partial_req_seq;
        self.last_partial_samples = self.utterance.total_samples();
        self.last_partial_at = Some(Instant::now());

        let voice = Arc::clone(&state.voice);
        let sample_rate = cfg.sample_rate;
        let language = cfg.language.clone();
        let model = cfg.model.clone();
        let session_id = self.session_id.clone();

        let handle = tokio::spawn(async move {
            voice
                .transcribe_pcm(
                    &pcm_snapshot,
                    sample_rate,
                    &language,
                    true,
                    &model,
                    PcmCancelMeta {
                        session_id: Some(&session_id),
                        generation: Some(epoch),
                        req_seq: Some(req_seq),
                    },
                )
                .await
        });
        self.inflight_partial = Some(InflightPartial {
            epoch,
            speech_ms,
            window_slid,
            handle,
        });
    }
}

enum FinalizeOutcome {
    Finished,
    Reset,
}

async fn finalize_utterance(
    pcm: Vec<u8>,
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    cfg: &StreamSessionConfig,
    rt: &mut SessionRuntime,
    queued_msgs: &mut VecDeque<Message>,
) -> ControlFlow<(), FinalizeOutcome> {
    rt.reset_partials();
    let final_epoch = rt.utterance_epoch;
    state.voice.cancel_asr_session(&rt.session_id, final_epoch);

    if pcm.is_empty() {
        if send_json_frame(
            socket,
            serde_json::json!({
                "type": "final",
                "text": "",
                "asr_ms": 0,
                "audio_ms": 0,
            }),
        )
        .await
        .is_err()
        {
            return ControlFlow::Break(());
        }
        return ControlFlow::Continue(FinalizeOutcome::Finished);
    }

    let voice = Arc::clone(&state.voice);
    let sample_rate = cfg.sample_rate;
    let language = cfg.language.clone();
    let model = cfg.model.clone();
    let session_id = rt.session_id.clone();
    let mut final_handle = tokio::spawn(async move {
        voice
            .transcribe_pcm(
                &pcm,
                sample_rate,
                &language,
                false,
                &model,
                PcmCancelMeta {
                    session_id: Some(&session_id),
                    generation: Some(final_epoch),
                    req_seq: None,
                },
            )
            .await
    });

    let join_res = loop {
        tokio::select! {
            biased;
            res = &mut final_handle => {
                break res;
            }
            incoming = socket.recv(), if queued_msgs.len() < MAX_QUEUED_MSGS_DURING_FINAL => {
                match incoming {
                    None | Some(Ok(Message::Close(_))) | Some(Err(_)) => {
                        final_handle.abort();
                        return ControlFlow::Break(());
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    Some(Ok(Message::Text(txt))) => {
                        if matches!(parse_control_frame(txt.as_str()), Ok(ControlCommand::Reset)) {
                            final_handle.abort();
                            rt.reset_all();
                            state
                                .voice
                                .cancel_asr_session(&rt.session_id, rt.utterance_epoch);
                            queued_msgs.clear();
                            return ControlFlow::Continue(FinalizeOutcome::Reset);
                        } else {
                            queued_msgs.push_back(Message::Text(txt));
                        }
                    }
                    Some(Ok(other)) => queued_msgs.push_back(other),
                }
            }
        }
    };

    rt.utterance_epoch = rt.utterance_epoch.wrapping_add(1);

    match join_res {
        Ok(Ok(res)) => {
            if res.cancelled {
                return ControlFlow::Continue(FinalizeOutcome::Finished);
            }
            if send_json_frame(
                socket,
                serde_json::json!({
                    "type": "final",
                    "text": res.text,
                    "asr_ms": res.asr_ms,
                    "audio_ms": res.audio_ms,
                    "backend": res.backend,
                }),
            )
            .await
            .is_err()
            {
                return ControlFlow::Break(());
            }
        }
        Ok(Err(err)) => {
            if send_json_frame(
                socket,
                serde_json::json!({
                    "type": "error",
                    "code": "asr_failed",
                    "message": err.to_string(),
                }),
            )
            .await
            .is_err()
            {
                return ControlFlow::Break(());
            }
        }
        Err(_) => {}
    }

    ControlFlow::Continue(FinalizeOutcome::Finished)
}

async fn reject_long_utterance(socket: &mut WebSocket) -> ControlFlow<()> {
    let error = serde_json::json!({
        "type": "error",
        "code": "utterance_too_long",
        "message": format!("Send eos within {MAX_UTTERANCE_SECS}s or enable auto_eos for long speech."),
    });
    let _ = send_json_frame(socket, error).await;
    ControlFlow::Break(())
}

enum StepAction {
    EmitVad { state: &'static str, ms: u64 },
    FinalizeAutoEos { pcm: Vec<u8> },
}

async fn process_inbound_message(
    msg: Message,
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    cfg: &StreamSessionConfig,
    rt: &mut SessionRuntime,
    queued_msgs: &mut VecDeque<Message>,
) -> ControlFlow<()> {
    match msg {
        Message::Binary(data) => {
            let subframes_pcm = rt.vad.peek_complete_subframes_pcm(&data);
            let silero_decisions = if !subframes_pcm.is_empty() {
                let res = state
                    .voice
                    .classify_asr_vad_subframes(
                        &rt.session_id,
                        &subframes_pcm,
                        cfg.sample_rate,
                        cfg.silence_end_ms,
                        rt.vad_needs_remote_reset,
                    )
                    .await;
                if res.is_some() {
                    rt.vad_needs_remote_reset = false;
                }
                res
            } else {
                None
            };

            let mut actions: Vec<StepAction> = Vec::new();
            let auto_eos = cfg.auto_eos;
            let SessionRuntime { vad, utterance, .. } = rt;
            vad.process_chunk_with_decisions(
                &data,
                silero_decisions.as_deref(),
                utterance,
                |transition, utt| {
                    match transition {
                        VadTransition::SpeechStart { ms } => {
                            actions.push(StepAction::EmitVad {
                                state: "speech_start",
                                ms,
                            });
                            return;
                        }
                        VadTransition::SpeechEnd { ms } => {
                            actions.push(StepAction::EmitVad {
                                state: "speech_end",
                                ms,
                            });
                        }
                        VadTransition::SegmentFull => {}
                    }
                    if auto_eos {
                        // A pause spanning the limit can leave a tail containing only silence.
                        if utt.active_speech_samples == 0 {
                            utt.clear();
                        } else {
                            actions.push(StepAction::FinalizeAutoEos {
                                pcm: utt.take_pcm(),
                            });
                        }
                    }
                },
            );
            if utterance.overflowed() {
                return reject_long_utterance(socket).await;
            }

            for action in actions {
                match action {
                    StepAction::EmitVad {
                        state: vad_state,
                        ms,
                    } => {
                        if send_json_frame(
                            socket,
                            serde_json::json!({
                                "type": "vad",
                                "state": vad_state,
                                "ms": ms,
                            }),
                        )
                        .await
                        .is_err()
                        {
                            return ControlFlow::Break(());
                        }
                    }
                    StepAction::FinalizeAutoEos { pcm } => {
                        if let FinalizeOutcome::Reset =
                            finalize_utterance(pcm, socket, state, cfg, rt, queued_msgs).await?
                        {
                            // Other actions parsed from this message predate the reset.
                            return ControlFlow::Continue(());
                        }
                    }
                }
            }

            rt.maybe_spawn_partial(state, cfg, false);
            ControlFlow::Continue(())
        }
        Message::Text(txt) => match parse_control_frame(txt.as_str()) {
            Ok(ControlCommand::Eos) => {
                rt.vad.flush_for_eos(&mut rt.utterance);
                if rt.utterance.overflowed() {
                    return reject_long_utterance(socket).await;
                }
                finalize_utterance(rt.utterance.take_pcm(), socket, state, cfg, rt, queued_msgs)
                    .await?;
                ControlFlow::Continue(())
            }
            Ok(ControlCommand::Reset) => {
                rt.reset_all();
                state
                    .voice
                    .cancel_asr_session(&rt.session_id, rt.utterance_epoch);
                queued_msgs.clear();
                ControlFlow::Continue(())
            }
            Err(err_msg) => {
                if send_json_frame(
                    socket,
                    serde_json::json!({
                        "type": "error",
                        "code": "invalid_control_frame",
                        "message": err_msg,
                    }),
                )
                .await
                .is_err()
                {
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            }
        },
        Message::Close(_) => ControlFlow::Break(()),
        Message::Ping(_) | Message::Pong(_) => ControlFlow::Continue(()),
    }
}

async fn handle_asr_ws(socket: WebSocket, state: Arc<AppState>, cfg: StreamSessionConfig) {
    if state.cfg_snapshot().voice.asr.enabled {
        let voice_warm = Arc::clone(&state.voice);
        tokio::spawn(async move {
            let _ = voice_warm.ensure_asr_worker_port().await;
        });
    }

    let mut socket = socket;
    let mut rt = SessionRuntime::new(&cfg);
    let _session_cancel_guard = SessionCancelGuard {
        voice: Arc::clone(&state.voice),
        session_id: rt.session_id.clone(),
    };
    let mut queued_msgs: VecDeque<Message> = VecDeque::new();
    let mut partial_ticker = tokio::time::interval(Duration::from_millis(cfg.partial_interval_ms));
    partial_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        while let Some(queued) = queued_msgs.pop_front() {
            if process_inbound_message(queued, &mut socket, &state, &cfg, &mut rt, &mut queued_msgs)
                .await
                .is_break()
            {
                return;
            }
        }

        let has_inflight = rt.inflight_partial.is_some();
        tokio::select! {
            biased;
            incoming = socket.recv() => {
                let Some(Ok(msg)) = incoming else {
                    break;
                };
                if process_inbound_message(msg, &mut socket, &state, &cfg, &mut rt, &mut queued_msgs)
                    .await
                    .is_break()
                {
                    break;
                }
            }
            partial_done = async {
                let p = rt.inflight_partial.as_mut().expect("checked has_inflight");
                (&mut p.handle).await
            }, if has_inflight => {
                let finished = rt.inflight_partial.take().expect("inflight existed");
                if finished.epoch != rt.utterance_epoch {
                    continue;
                }
                match partial_done {
                    Ok(Ok(res)) => {
                        if res.cancelled {
                            continue;
                        }
                        let full_text = if finished.window_slid {
                            rt.prefix_tracker.reconcile_sliding_window_text(&res.text)
                        } else {
                            res.text
                        };
                        let stable = rt.prefix_tracker.update(&full_text).to_string();
                        rt.partial_seq = rt.partial_seq.saturating_add(1);
                        if send_json_frame(
                            &mut socket,
                            serde_json::json!({
                                "type": "partial",
                                "seq": rt.partial_seq,
                                "text": full_text,
                                "stable_prefix": stable,
                                "speech_ms": finished.speech_ms,
                                "asr_ms": res.asr_ms,
                                "backend": res.backend,
                            }),
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                    }
                    Ok(Err(err)) => {
                        if send_json_frame(
                            &mut socket,
                            serde_json::json!({
                                "type": "error",
                                "code": "asr_failed",
                                "message": err.to_string(),
                            }),
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                    }
                    Err(_) => {}
                }
            }
            _ = partial_ticker.tick() => {
                rt.maybe_spawn_partial(&state, &cfg, true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use axum::Router;
    use axum::body::Bytes;
    use axum::extract::Query as AxumQuery;
    use axum::routing::{get, post};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::Notify;
    use uuid::Uuid;

    use super::*;
    use crate::config::MiraConfig;
    use crate::gateway::build_router;

    fn assert_strictly_monotonic_prefixes(prefixes: &[String]) {
        for pair in prefixes.windows(2) {
            assert!(
                pair[1].starts_with(&pair[0]),
                "stable_prefix violated strict monotonicity: {:?} -> {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    fn make_sine_pcm16le(
        sample_rate: u32,
        duration_ms: u64,
        amplitude: i16,
        freq_hz: f64,
    ) -> Vec<u8> {
        let num_samples = ((u64::from(sample_rate) * duration_ms) / 1000) as usize;
        let mut out = Vec::with_capacity(num_samples * 2);
        for i in 0..num_samples {
            let t = (i as f64) / f64::from(sample_rate);
            let sample = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * f64::from(amplitude))
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    fn make_silence_pcm16le(sample_rate: u32, duration_ms: u64) -> Vec<u8> {
        let num_samples = ((u64::from(sample_rate) * duration_ms) / 1000) as usize;
        vec![0u8; num_samples * 2]
    }

    #[test]
    fn stable_prefix_tracker_enforces_strict_monotonicity_across_noisy_revisions() {
        let mut tracker = StablePrefixTracker::new();
        let mut history = Vec::new();

        // First partial never commits immediately (needs 2-step agreement).
        history.push(tracker.update("今天天气").to_string());
        assert_eq!(tracker.committed(), "");

        // Second partial agrees on "今天天气"
        history.push(tracker.update("今天天气真不错").to_string());
        assert_eq!(tracker.committed(), "今天天气");

        // Third partial revises tail ("不错" -> "好"), agrees on "今天天气真"
        history.push(tracker.update("今天天气真好").to_string());
        assert_eq!(tracker.committed(), "今天天气真");

        // Fourth partial has noisy homophone revision inside already-committed prefix ("气" -> "汽")!
        // Must NEVER shrink or mutate "今天天气真".
        history.push(tracker.update("今天天汽真好啊").to_string());
        assert_eq!(tracker.committed(), "今天天气真");

        // Fifth partial flickers to short string — must NEVER shrink!
        history.push(tracker.update("今天").to_string());
        assert_eq!(tracker.committed(), "今天天气真");

        // Sixth & seventh partials stabilize back on the valid prefix and extend it.
        history.push(tracker.update("今天天气真好啊朋友").to_string());
        assert_eq!(tracker.committed(), "今天天气真");
        history.push(tracker.update("今天天气真好啊朋友们").to_string());
        assert_eq!(tracker.committed(), "今天天气真好啊朋友");

        assert_strictly_monotonic_prefixes(&history);
    }

    #[test]
    fn stable_prefix_tracker_protects_english_word_boundaries_and_cjk_mixed_text() {
        let mut tracker = StablePrefixTracker::new();
        let mut history = Vec::new();

        // English half-word ("cal" -> "calc" -> "calculate" -> "calculate the")
        history.push(tracker.update("I want to cal").to_string());
        assert_eq!(tracker.committed(), "");

        // "cal" is followed by 'c' in curr_text, so "cal" must NOT freeze! Only "I want to " commits.
        history.push(tracker.update("I want to calc").to_string());
        assert_eq!(tracker.committed(), "I want to ");

        // Even if next partial revises "calc" -> "call", "I want to " stayed completely safe!
        history.push(tracker.update("I want to call").to_string());
        assert_eq!(tracker.committed(), "I want to ");

        // Once word completes followed by space in curr_text, "I want to call" commits cleanly.
        history.push(tracker.update("I want to call Mom").to_string());
        assert_eq!(tracker.committed(), "I want to call");

        history.push(tracker.update("I want to call Mom.").to_string());
        assert_eq!(tracker.committed(), "I want to call Mom");

        assert_strictly_monotonic_prefixes(&history);

        // Reset and test CJK + English mixed boundary ("使用Qwen3模型" -> "使用Qwen4模型")
        tracker.reset();
        assert_eq!(tracker.committed(), "");
        let mut mixed_history = Vec::new();
        mixed_history.push(tracker.update("正在使用Qwen3模型").to_string());
        assert_eq!(tracker.committed(), "");
        // LCP is "正在使用Qwen", followed by '4' (ASCII alnum): must trim "Qwen" but commit "正在使用"!
        mixed_history.push(tracker.update("正在使用Qwen4模型").to_string());
        assert_eq!(tracker.committed(), "正在使用");
        // Next partial agrees on "正在使用Qwen4模型" followed by CJK "推理" (not ASCII alnum) -> commits full prefix!
        mixed_history.push(tracker.update("正在使用Qwen4模型推理").to_string());
        assert_eq!(tracker.committed(), "正在使用Qwen4模型");
        assert_strictly_monotonic_prefixes(&mixed_history);
    }

    #[test]
    fn energy_vad_detects_speech_transitions_preserves_200ms_preroll_and_rejects_silence() {
        let sr = 16_000u32;
        let mut vad = EnergyVad::new(sr, 400);
        let mut utt = UtteranceBuffer::new(sr);
        let mut transitions = Vec::new();

        // 1. 500ms pure silence + low ambient noise (~0.003 RMS) -> zero transitions, empty utterance
        let low_hum = make_sine_pcm16le(sr, 500, 100, 120.0);
        vad.process_chunk(&low_hum, &mut utt, |ev, _| transitions.push(ev));
        assert!(transitions.is_empty());
        assert!(utt.is_empty());
        assert!(!vad.in_speech());
        assert!(vad.noise_floor() < 0.01);

        // 2. Short 20ms & 40ms transient clicks (< 60ms sustained onset requirement) followed by 200ms silence -> rejected!
        let click_40ms = make_sine_pcm16le(sr, 40, 8_000, 440.0);
        vad.process_chunk(&click_40ms, &mut utt, |ev, _| transitions.push(ev));
        let gap_200ms = make_sine_pcm16le(sr, 200, 50, 200.0); // distinct quiet pre-roll marker
        vad.process_chunk(&gap_200ms, &mut utt, |ev, _| transitions.push(ev));
        assert!(
            transitions.is_empty(),
            "short <= 40ms click must not trigger speech_start"
        );
        assert!(utt.is_empty());

        // 3. 300ms active speech (>= 60ms) -> triggers SpeechStart at +60ms AND preserves 200ms pre-roll!
        let speech_300ms = make_sine_pcm16le(sr, 300, 9_000, 440.0);
        // Feed with an extra trailing odd byte to verify odd-byte truncation safety too
        let mut speech_with_odd = speech_300ms.clone();
        speech_with_odd.push(0x7F);
        vad.process_chunk(&speech_with_odd, &mut utt, |ev, _| transitions.push(ev));

        assert_eq!(transitions.len(), 1);
        assert!(matches!(
            transitions[0],
            VadTransition::SpeechStart { ms: 800 }
        ));
        assert!(vad.in_speech());

        // Utterance buffer must contain 200ms pre-roll (`gap_200ms`) + 300ms speech = 500ms = 16,000 bytes!
        assert_eq!(utt.len_bytes(), (sr as usize) * 2 * 500 / 1000);
        let snap = &utt.buf;
        assert_eq!(
            &snap[..gap_200ms.len()],
            &gap_200ms[..],
            "200ms pre-roll leading samples must be preserved byte-for-byte"
        );

        // 4. 400ms continuous silence -> triggers SpeechEnd
        let trailing_silence = make_silence_pcm16le(sr, 420);
        vad.process_chunk(&trailing_silence, &mut utt, |ev, _| transitions.push(ev));
        assert_eq!(transitions.len(), 2);
        assert!(matches!(
            transitions[1],
            VadTransition::SpeechEnd { ms: 1440 }
        ));
        assert!(!vad.in_speech());
    }

    #[test]
    fn manual_utterance_rejects_even_one_sample_past_the_limit() {
        let mut utt = UtteranceBuffer::new(16_000);
        utt.push_pcm(&vec![0x11; 16_000 * 2 * 60], 16_000 * 60);
        assert!(!utt.overflowed());
        utt.push_pcm(&[0x22, 0x22], 1);
        assert!(utt.overflowed());
        assert_eq!(utt.len_bytes(), 16_000 * 2 * 60);
        assert!(utt.buf.iter().all(|&b| b == 0x11));
    }

    /// Minimal RFC 6455 client over loopback `TcpStream` so integration tests verify real HTTP
    /// upgrade headers (`401` / `400` / `101`), masked client frames, unmasked server frames, and
    /// abrupt TCP socket drops without adding extra dev-dependencies to `Cargo.toml`.
    struct TestWsClient {
        stream: TcpStream,
        read_buf: Vec<u8>,
    }

    impl TestWsClient {
        async fn connect_raw(
            port: u16,
            path_and_query: &str,
            bearer: Option<&str>,
        ) -> (u16, String, Option<Self>) {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            stream.set_nodelay(true).unwrap();

            let mut req = format!(
                "GET {path_and_query} HTTP/1.1\r\n\
                 Host: 127.0.0.1:{port}\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n"
            );
            if let Some(tok) = bearer {
                req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
            }
            req.push_str("\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();

            let mut buf = Vec::with_capacity(1024);
            let mut tmp = [0u8; 1024];
            let header_end = loop {
                let n = stream.read(&mut tmp).await.unwrap();
                assert!(
                    n > 0,
                    "server closed connection before HTTP response headers"
                );
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };

            let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
            let status_code = header_str
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|code| code.parse::<u16>().ok())
                .expect("valid HTTP status line");

            if status_code == 101 {
                let leftover = buf[header_end..].to_vec();
                (
                    status_code,
                    header_str,
                    Some(Self {
                        stream,
                        read_buf: leftover,
                    }),
                )
            } else {
                (status_code, header_str, None)
            }
        }

        async fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
            let mask = [0x37u8, 0xfa, 0x21, 0x3d];
            let mut frame = Vec::with_capacity(14 + payload.len());
            frame.push(0x80 | (opcode & 0x0f));
            if payload.len() <= 125 {
                frame.push(0x80 | (payload.len() as u8));
            } else if payload.len() <= 65_535 {
                frame.push(0x80 | 126);
                frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
            } else {
                frame.push(0x80 | 127);
                frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
            }
            frame.extend_from_slice(&mask);
            for (i, &b) in payload.iter().enumerate() {
                frame.push(b ^ mask[i & 3]);
            }
            self.stream.write_all(&frame).await
        }

        async fn send_binary(&mut self, pcm: &[u8]) -> std::io::Result<()> {
            self.send_frame(0x02, pcm).await
        }

        async fn send_text(&mut self, text: &str) -> std::io::Result<()> {
            self.send_frame(0x01, text.as_bytes()).await
        }

        async fn ensure_bytes(&mut self, needed: usize) -> std::io::Result<bool> {
            let mut tmp = [0u8; 4096];
            while self.read_buf.len() < needed {
                let n = self.stream.read(&mut tmp).await?;
                if n == 0 {
                    return Ok(false);
                }
                self.read_buf.extend_from_slice(&tmp[..n]);
            }
            Ok(true)
        }

        async fn recv_json(&mut self) -> Option<serde_json::Value> {
            loop {
                if !self.ensure_bytes(2).await.ok()? {
                    return None;
                }
                let b0 = self.read_buf[0];
                let b1 = self.read_buf[1];
                let opcode = b0 & 0x0f;
                let masked = (b1 & 0x80) != 0;
                let len7 = (b1 & 0x7f) as usize;
                let mut idx = 2usize;

                let payload_len = if len7 == 126 {
                    if !self.ensure_bytes(idx + 2).await.ok()? {
                        return None;
                    }
                    let l =
                        u16::from_be_bytes([self.read_buf[idx], self.read_buf[idx + 1]]) as usize;
                    idx += 2;
                    l
                } else if len7 == 127 {
                    if !self.ensure_bytes(idx + 8).await.ok()? {
                        return None;
                    }
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(&self.read_buf[idx..idx + 8]);
                    idx += 8;
                    u64::from_be_bytes(arr) as usize
                } else {
                    len7
                };

                let mask_key = if masked {
                    if !self.ensure_bytes(idx + 4).await.ok()? {
                        return None;
                    }
                    let mut m = [0u8; 4];
                    m.copy_from_slice(&self.read_buf[idx..idx + 4]);
                    idx += 4;
                    Some(m)
                } else {
                    None
                };

                if !self.ensure_bytes(idx + payload_len).await.ok()? {
                    return None;
                }
                let mut payload = self.read_buf[idx..idx + payload_len].to_vec();
                self.read_buf.drain(..idx + payload_len);

                if let Some(m) = mask_key {
                    for (i, b) in payload.iter_mut().enumerate() {
                        *b ^= m[i & 3];
                    }
                }

                match opcode {
                    0x01 => {
                        let s = String::from_utf8(payload).ok()?;
                        return serde_json::from_str(&s).ok();
                    }
                    0x08 => return None,
                    0x09 => {
                        let _ = self.send_frame(0x0A, &payload).await;
                    }
                    _ => {}
                }
            }
        }
    }

    async fn spawn_gateway_with_mock_asr(
        dir: &std::path::Path,
        mock_asr_router: Router,
    ) -> (u16, Arc<AppState>, JoinHandle<()>, JoinHandle<()>) {
        let asr_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let asr_port = asr_listener.local_addr().unwrap().port();
        let asr_srv = tokio::spawn(async move {
            let _ = axum::serve(asr_listener, mock_asr_router).await;
        });

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-m3-secret".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.voice.asr.enabled = true;

        let state = super::super::tests::make_test_state(dir, cfg, dir.join("mira.toml"), None);
        state
            .voice
            .attach_external_workers_for_test(0, asr_port)
            .await;

        let app = build_router(Arc::clone(&state));
        let gw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_port = gw_listener.local_addr().unwrap().port();
        let gw_srv = tokio::spawn(async move {
            let _ = axum::serve(gw_listener, app).await;
        });

        (gw_port, state, gw_srv, asr_srv)
    }

    #[derive(Debug, Clone, Deserialize)]
    struct MockPcmQuery {
        #[serde(default)]
        partial: String,
        #[serde(default)]
        language: String,
        #[serde(default)]
        sample_rate: u32,
        #[serde(default)]
        session_id: String,
        #[serde(rename = "gen", default)]
        generation: Option<u64>,
        #[serde(default)]
        req_seq: Option<u64>,
    }

    #[tokio::test]
    async fn ws_stream_enforces_bearer_auth_query_validation_and_streams_10s_speech_auto_eos() {
        let dir = std::env::temp_dir().join(format!("mira-asr-ws-10s-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        #[derive(Default)]
        struct MockState {
            pcm_calls: parking_lot::Mutex<Vec<MockPcmQuery>>,
            partial_inflight: AtomicUsize,
            max_partial_inflight: AtomicUsize,
            held_partial_aborted: Notify,
        }

        struct PartialGuard<'a> {
            state: &'a MockState,
            held: bool,
        }

        impl Drop for PartialGuard<'_> {
            fn drop(&mut self) {
                self.state.partial_inflight.fetch_sub(1, Ordering::SeqCst);
                if self.held {
                    self.state.held_partial_aborted.notify_one();
                }
            }
        }

        let mock_state = Arc::new(MockState::default());
        let mock_asr = Router::new()
            .route(
                "/health",
                get(|| async { axum::Json(serde_json::json!({"status": "ok", "loaded": true})) }),
            )
            .route(
                "/transcribe_pcm",
                post(
                    |axum::extract::State(state): axum::extract::State<Arc<MockState>>,
                     AxumQuery(q): AxumQuery<MockPcmQuery>,
                     body: Bytes| async move {
                        assert_eq!(q.language, "zh");
                        assert_eq!(q.sample_rate, 16_000);
                        let is_partial = q.partial == "true";
                        let req_seq = q.req_seq;
                        state.pcm_calls.lock().push(q);

                        let text = if is_partial {
                            let cur = state.partial_inflight.fetch_add(1, Ordering::SeqCst) + 1;
                            state.max_partial_inflight.fetch_max(cur, Ordering::SeqCst);
                            // Keep the fourth partial in flight until EOS drops the HTTP request.
                            let held = req_seq == Some(4);
                            let _guard = PartialGuard {
                                state: &state,
                                held,
                            };
                            if held {
                                std::future::pending::<()>().await;
                            }
                            // Delay 45ms so single-flight coalescing is exercised realistically.
                            tokio::time::sleep(Duration::from_millis(45)).await;
                            match req_seq {
                                Some(1) => "今天天气",
                                Some(2) => "今天天气真不错",
                                // Inject a noisy mid-prefix homophone revision.
                                Some(3) => "今天天汽真好啊",
                                _ => "unexpected partial",
                            }
                        } else {
                            "今天天气真好啊朋友们一起来测试流式语音识别。"
                        };

                        let audio_ms = ((body.len() / 2) as u64) * 1000 / 16_000;
                        axum::Json(serde_json::json!({
                            "ok": true,
                            "text": text,
                            "asr_ms": 18,
                            "audio_ms": audio_ms,
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&mock_state));

        let (gw_port, _state, gw_srv, asr_srv) = spawn_gateway_with_mock_asr(&dir, mock_asr).await;

        // 1. Missing Bearer token -> 401 Unauthorized
        let (code_no_auth, _, ws_none) =
            TestWsClient::connect_raw(gw_port, "/v1/audio/transcriptions/stream", None).await;
        assert_eq!(code_no_auth, 401);
        assert!(ws_none.is_none());

        // 2. Wrong Bearer token -> 401 Unauthorized
        let (code_bad_auth, _, _) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream",
            Some("wrong-token"),
        )
        .await;
        assert_eq!(code_bad_auth, 401);

        // 3. Invalid sample_rate -> 400 Bad Request BEFORE WS upgrade
        let (code_bad_sr, _, _) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?sample_rate=4000",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code_bad_sr, 400);

        // 4. Valid Bearer token -> 101 Switching Protocols
        let (code_ok, _, ws_opt) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?language=zh&sample_rate=16000&auto_eos=true&partial_interval_ms=150&silence_end_ms=400",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code_ok, 101);
        let ws = ws_opt.expect("upgraded websocket client");

        // Stream 10.0s of simulated 16kHz PCM16 speech:
        // 0.2s pre-silence + 8.8s active speech + 1.0s trailing silence = 10.0s (320,000 bytes).
        let pre_silence = make_silence_pcm16le(16_000, 200);
        let speech_8_8s = make_sine_pcm16le(16_000, 8_800, 10_000, 440.0);
        let post_silence = make_silence_pcm16le(16_000, 1_000);
        let mut full_10s =
            Vec::with_capacity(pre_silence.len() + speech_8_8s.len() + post_silence.len());
        full_10s.extend_from_slice(&pre_silence);
        full_10s.extend_from_slice(&speech_8_8s);
        full_10s.extend_from_slice(&post_silence);
        assert_eq!(full_10s.len(), 16_000 * 2 * 10);

        let stream_started = Instant::now();
        let mut first_partial_latency: Option<Duration> = None;
        let mut events: Vec<serde_json::Value> = Vec::new();

        // Pace 100ms audio chunks (3,200 bytes) every 10ms (~10x speed -> ~1.0s wall-clock)
        // while draining inbound WS frames concurrently so we measure exact first-partial latency.
        let (mut rd_half, mut wr_half) = ws.stream.into_split();
        let sender = tokio::spawn(async move {
            let mask = [0x37u8, 0xfa, 0x21, 0x3d];
            for chunk in full_10s.chunks(3_200) {
                let mut frame = Vec::with_capacity(10 + chunk.len());
                frame.push(0x82); // FIN + Binary
                frame.push(0x80 | 126);
                frame.extend_from_slice(&(chunk.len() as u16).to_be_bytes());
                frame.extend_from_slice(&mask);
                for (i, &b) in chunk.iter().enumerate() {
                    frame.push(b ^ mask[i & 3]);
                }
                wr_half.write_all(&frame).await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            wr_half
        });

        // Reassemble reader helper until `final` event arrives
        let mut read_buf = ws.read_buf;
        let mut tmp = [0u8; 4096];
        while !events.iter().any(|e| e["type"] == "final") {
            let n = tokio::time::timeout(Duration::from_secs(5), rd_half.read(&mut tmp))
                .await
                .expect("timed out waiting for WS events")
                .unwrap();
            assert!(n > 0, "unexpected EOF before final event");
            read_buf.extend_from_slice(&tmp[..n]);

            while read_buf.len() >= 2 {
                let opcode = read_buf[0] & 0x0f;
                let len7 = (read_buf[1] & 0x7f) as usize;
                let (hdr_len, payload_len) = if len7 == 126 {
                    if read_buf.len() < 4 {
                        break;
                    }
                    (4, u16::from_be_bytes([read_buf[2], read_buf[3]]) as usize)
                } else {
                    (2, len7)
                };
                if read_buf.len() < hdr_len + payload_len {
                    break;
                }
                let payload = read_buf[hdr_len..hdr_len + payload_len].to_vec();
                read_buf.drain(..hdr_len + payload_len);
                if opcode == 0x01 {
                    let ev: serde_json::Value =
                        serde_json::from_slice(&payload).expect("valid JSON event");
                    if ev["type"] == "partial" && first_partial_latency.is_none() {
                        first_partial_latency = Some(stream_started.elapsed());
                    }
                    events.push(ev);
                }
            }
        }
        let _wr_half = sender.await.unwrap();

        let first_lat = first_partial_latency.expect("must emit partial events during 10s speech");
        assert!(
            first_lat < Duration::from_millis(500),
            "first partial must arrive in < 500ms, got {first_lat:?}"
        );

        tokio::time::timeout(
            Duration::from_secs(1),
            mock_state.held_partial_aborted.notified(),
        )
        .await
        .expect("EOS must abort the held partial");
        assert_eq!(mock_state.max_partial_inflight.load(Ordering::SeqCst), 1);
        assert_eq!(mock_state.partial_inflight.load(Ordering::SeqCst), 0);

        {
            let calls = mock_state.pcm_calls.lock();
            let (final_call, partial_calls) = calls.split_last().expect("PCM calls");
            let first = partial_calls.first().expect("partial PCM call");
            let partial_gen = first.generation.expect("partial lacks gen");
            assert!(!first.session_id.is_empty());
            assert_eq!(partial_calls.len(), 4);
            for (idx, call) in partial_calls.iter().enumerate() {
                assert_eq!(call.partial, "true");
                assert_eq!(call.session_id, first.session_id);
                assert_eq!(call.generation, Some(partial_gen));
                assert_eq!(call.req_seq, Some((idx + 1) as u64));
            }
            assert_eq!(final_call.partial, "false");
            assert_eq!(final_call.session_id, first.session_id);
            assert_eq!(final_call.generation, Some(partial_gen + 1));
            assert_eq!(final_call.req_seq, None);
        }

        // Check exact event ordering & monotonic stable_prefix invariant
        assert_eq!(events[0]["type"], "vad");
        assert_eq!(events[0]["state"], "speech_start");

        let partials: Vec<&serde_json::Value> =
            events.iter().filter(|e| e["type"] == "partial").collect();
        assert_eq!(partials.len(), 3, "the held partial must not emit a result");
        for (idx, p) in partials.iter().enumerate() {
            assert_eq!(p["seq"].as_u64(), Some((idx + 1) as u64));
        }
        let prefixes: Vec<String> = partials
            .iter()
            .map(|p| p["stable_prefix"].as_str().unwrap().to_string())
            .collect();
        assert_strictly_monotonic_prefixes(&prefixes);
        assert!(
            prefixes.last().unwrap().starts_with("今天天气"),
            "expected non-empty committed Chinese prefix, got {prefixes:?}"
        );

        let vad_ends: Vec<&serde_json::Value> = events
            .iter()
            .filter(|e| e["type"] == "vad" && e["state"] == "speech_end")
            .collect();
        assert_eq!(vad_ends.len(), 1);

        let final_ev = events.last().unwrap();
        assert_eq!(final_ev["type"], "final");
        assert_eq!(
            final_ev["text"],
            "今天天气真好啊朋友们一起来测试流式语音识别。"
        );
        assert!(final_ev["audio_ms"].as_u64().unwrap() >= 8_800);

        gw_srv.abort();
        asr_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ws_stream_supports_manual_eos_reset_invalid_control_and_backward_compat_multipart() {
        let dir = std::env::temp_dir().join(format!("mira-asr-ws-ctrl-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mock_asr = Router::new()
            .route(
                "/health",
                get(|| async { axum::Json(serde_json::json!({"status": "ok", "loaded": true})) }),
            )
            .route(
                "/transcribe",
                post(|axum::Json(req): axum::Json<serde_json::Value>| async move {
                    let lang = req["language"].as_str().unwrap_or("Chinese");
                    axum::Json(serde_json::json!({
                        "ok": true,
                        "text": format!("batch-ok:{lang}"),
                        "segments": [{"start": 0.0, "end": 0.5, "text": format!("batch-ok:{lang}")}],
                        "duration_sec": 0.5,
                        "elapsed_sec": 0.02,
                        "rtf": 0.04,
                    }))
                }),
            )
            .route(
                "/transcribe_pcm",
                post(|AxumQuery(q): AxumQuery<MockPcmQuery>, body: Bytes| async move {
                    if q.partial != "true" && body.first() == Some(&0x51) {
                        // Hold the first segment until the client resets this message.
                        std::future::pending::<()>().await;
                    }
                    let audio_ms = ((body.len() / 2) as u64) * 1000 / 16_000;
                    let label = if q.partial == "true" {
                        "Hello world"
                    } else {
                        "Hello world final"
                    };
                    axum::Json(serde_json::json!({
                        "ok": true,
                        "text": label,
                        "asr_ms": 9,
                        "audio_ms": audio_ms,
                    }))
                }),
            );

        let (gw_port, _state, gw_srv, asr_srv) = spawn_gateway_with_mock_asr(&dir, mock_asr).await;

        // Connect with auto_eos=false
        let (code, _, ws_opt) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?language=en&auto_eos=false&partial_interval_ms=150&silence_end_ms=240",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code, 101);
        let mut ws = ws_opt.unwrap();

        // 1. Invalid JSON and unknown control type emit structured error without dropping WS
        ws.send_text("{not-json").await.unwrap();
        let err1 = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(err1["type"], "error");
        assert_eq!(err1["code"], "invalid_control_frame");

        ws.send_text(r#"{"type":"unknown_cmd"}"#).await.unwrap();
        let err2 = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(err2["type"], "error");
        assert_eq!(err2["code"], "invalid_control_frame");

        // 2. Send speech + >240ms silence with auto_eos=false:
        //    Expect vad(speech_start), partial, vad(speech_end), and NO final until explicit eos!
        ws.send_binary(&make_sine_pcm16le(16_000, 320, 9_500, 440.0))
            .await
            .unwrap();
        ws.send_binary(&make_silence_pcm16le(16_000, 300))
            .await
            .unwrap();

        let mut saw_start = false;
        let mut saw_end = false;
        while !(saw_start && saw_end) {
            let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                .await
                .unwrap()
                .unwrap();
            assert_ne!(
                ev["type"], "final",
                "auto_eos=false must NOT auto-emit final on speech_end"
            );
            if ev["type"] == "vad" && ev["state"] == "speech_start" {
                saw_start = true;
            }
            if ev["type"] == "vad" && ev["state"] == "speech_end" {
                saw_end = true;
            }
        }

        // Send explicit {"type":"eos"} -> emits final!
        ws.send_text(r#"{"type":"eos"}"#).await.unwrap();
        let final_ev = loop {
            let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                .await
                .unwrap()
                .unwrap();
            if ev["type"] == "final" {
                break ev;
            }
        };
        assert_eq!(final_ev["text"], "Hello world final");

        // 3. Test {"type":"reset"} clears utterance & LCP state cleanly on the SAME open connection
        ws.send_binary(&make_sine_pcm16le(16_000, 300, 9_500, 440.0))
            .await
            .unwrap();
        let ev_after = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ev_after["type"], "vad");
        assert_eq!(ev_after["state"], "speech_start");

        ws.send_text(r#"{"type":"reset"}"#).await.unwrap();
        // Immediately sending {"type":"eos"} after reset must yield empty final (0 audio_ms)
        ws.send_text(r#"{"type":"eos"}"#).await.unwrap();
        let empty_final = loop {
            let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                .await
                .unwrap()
                .unwrap();
            if ev["type"] == "final" {
                break ev;
            }
        };
        assert_eq!(empty_final["text"], "");
        assert_eq!(empty_final["audio_ms"], 0);
        assert_eq!(empty_final["asr_ms"], 0);

        // One binary message straddles the worker limit. Do not silently return only its tail.
        let speech = vec![0x21; 16_000 * 2 * 61];
        let (_, _, auto) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?language=en&auto_eos=true",
            Some("test-m3-secret"),
        )
        .await;
        let mut auto = auto.unwrap();
        auto.send_binary(&speech).await.unwrap();
        auto.send_text(r#"{"type":"eos"}"#).await.unwrap();
        async fn final_ms(ws: &mut TestWsClient) -> u64 {
            loop {
                let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                    .await
                    .unwrap()
                    .unwrap();
                assert_ne!(ev["type"], "error", "{ev}");
                if ev["type"] == "final" {
                    return ev["audio_ms"].as_u64().unwrap();
                }
            }
        }
        assert_eq!(final_ms(&mut auto).await, 60_000);
        assert_eq!(final_ms(&mut auto).await, 1_000);

        // Reset must discard other completed utterances from the same binary message.
        let mut two = vec![0x51; 32000];
        two.extend(vec![0; 32000]);
        two.extend(vec![0x21; 32000]);
        two.extend(vec![0; 32000]);
        auto.send_binary(&two).await.unwrap();
        auto.send_text(r#"{"type":"reset"}"#).await.unwrap();
        auto.send_text(r#"{"type":"eos"}"#).await.unwrap();
        assert_eq!(final_ms(&mut auto).await, 0);

        // A pause spanning the segment boundary must not become a transcript of silence.
        let mut at_limit = speech[..59_900 * 32].to_vec();
        at_limit.extend(vec![0; 32000]);
        auto.send_binary(&at_limit).await.unwrap();
        auto.send_text(r#"{"type":"eos"}"#).await.unwrap();
        assert_eq!(final_ms(&mut auto).await, 60_000);
        assert_eq!(final_ms(&mut auto).await, 0);

        ws.send_binary(&speech).await.unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                .await
                .unwrap()
                .unwrap();
            assert_ne!(
                ev["type"], "final",
                "manual EOS must not report a truncated success"
            );
            if ev["type"] == "error" {
                assert_eq!(ev["code"], "utterance_too_long");
                break;
            }
        }

        // 4. Verify existing POST /v1/audio/transcriptions remains 100% untouched & passing!
        let boundary = "----MiraTestBoundaryM3";
        let mut mp_body = Vec::new();
        mp_body.extend_from_slice(
            format!(
                "--{boundary}\r\n\
                 Content-Disposition: form-data; name=\"language\"\r\n\r\n\
                 English\r\n\
                 --{boundary}\r\n\
                 Content-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n\
                 Content-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        mp_body.extend_from_slice(&[0u8; 64]);
        mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let client = reqwest::Client::new();
        let resp = client
            .post(format!(
                "http://127.0.0.1:{gw_port}/v1/audio/transcriptions"
            ))
            .header("Authorization", "Bearer test-m3-secret")
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(mp_body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let json_resp: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(json_resp["text"], "batch-ok:English");

        gw_srv.abort();
        asr_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn abrupt_ws_disconnect_cancels_inflight_partial_and_releases_session_under_1s() {
        let dir = std::env::temp_dir().join(format!("mira-asr-ws-drop-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let partial_entered = Arc::new(Notify::new());
        let upstream_cancelled = Arc::new(AtomicBool::new(false));
        let upstream_cancel_notify = Arc::new(Notify::new());

        let entered_c = Arc::clone(&partial_entered);
        let cancelled_c = Arc::clone(&upstream_cancelled);
        let cancel_notify_c = Arc::clone(&upstream_cancel_notify);

        struct UpstreamDropDetector {
            flag: Arc<AtomicBool>,
            notify: Arc<Notify>,
        }
        impl Drop for UpstreamDropDetector {
            fn drop(&mut self) {
                self.flag.store(true, Ordering::SeqCst);
                self.notify.notify_waiters();
            }
        }

        let mock_asr = Router::new()
            .route(
                "/health",
                get(|| async { axum::Json(serde_json::json!({"status": "ok", "loaded": true})) }),
            )
            .route(
                "/transcribe_pcm",
                post(move |_body: Bytes| {
                    let entered_c = Arc::clone(&entered_c);
                    let cancelled_c = Arc::clone(&cancelled_c);
                    let cancel_notify_c = Arc::clone(&cancel_notify_c);
                    async move {
                        let _drop_guard = UpstreamDropDetector {
                            flag: cancelled_c,
                            notify: cancel_notify_c,
                        };
                        entered_c.notify_waiters();
                        // Simulate long 10s inference that must be cancelled on WS disconnect
                        tokio::time::sleep(Duration::from_secs(10)).await;
                        axum::Json(serde_json::json!({
                            "ok": true,
                            "text": "late",
                            "asr_ms": 10_000,
                            "audio_ms": 300,
                        }))
                    }
                }),
            );

        let (gw_port, state, gw_srv, asr_srv) = spawn_gateway_with_mock_asr(&dir, mock_asr).await;
        let baseline_state_refs = Arc::strong_count(&state);
        let baseline_voice_refs = Arc::strong_count(&state.voice);

        let (code, _, ws_opt) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?partial_interval_ms=150",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code, 101);
        let mut ws = ws_opt.unwrap();

        let entered_fut = partial_entered.notified();
        ws.send_binary(&make_sine_pcm16le(16_000, 320, 10_000, 440.0))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), entered_fut)
            .await
            .expect("partial request should reach mock ASR worker");

        assert!(Arc::strong_count(&state) > baseline_state_refs);

        // Abruptly drop the client TCP socket while `/transcribe_pcm` is mid-inference!
        let drop_t0 = Instant::now();
        let cancel_fut = upstream_cancel_notify.notified();
        drop(ws);

        tokio::time::timeout(Duration::from_millis(800), cancel_fut)
            .await
            .expect("upstream /transcribe_pcm request must be cancelled within < 1s");

        while Arc::strong_count(&state) > baseline_state_refs
            || Arc::strong_count(&state.voice) > baseline_voice_refs
        {
            assert!(
                drop_t0.elapsed() < Duration::from_millis(800),
                "WS session buffers and partial task failed to release within < 1s"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let release_elapsed = drop_t0.elapsed();
        assert!(
            release_elapsed < Duration::from_secs(1),
            "expected < 1s session release, got {release_elapsed:?}"
        );
        assert!(upstream_cancelled.load(Ordering::SeqCst));

        gw_srv.abort();
        asr_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn multi_utterance_auto_eos_keeps_ws_open_and_url_encodes_worker_params() {
        let dir = std::env::temp_dir().join(format!("mira-asr-ws-multi-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        #[derive(Deserialize)]
        struct FullQuery {
            language: String,
            sample_rate: u32,
            partial: String,
            model: String,
        }

        let final_count = Arc::new(AtomicUsize::new(0));
        let fc = Arc::clone(&final_count);

        let mock_asr = Router::new()
            .route(
                "/health",
                get(|| async { axum::Json(serde_json::json!({"status": "ok", "loaded": true})) }),
            )
            .route(
                "/transcribe_pcm",
                post(move |AxumQuery(q): AxumQuery<FullQuery>, body: Bytes| {
                    let fc = Arc::clone(&fc);
                    async move {
                        assert_eq!(q.language, "zh-CN");
                        assert_eq!(q.sample_rate, 24_000);
                        assert_eq!(q.model, "qwen3-asr/1.7b+stream");
                        let audio_ms = ((body.len() / 2) as u64) * 1000 / 24_000;
                        let text = if q.partial == "true" {
                            "partial-utt".to_string()
                        } else {
                            let idx = fc.fetch_add(1, Ordering::SeqCst) + 1;
                            format!("final-utt-{idx}")
                        };
                        axum::Json(serde_json::json!({
                            "ok": true,
                            "text": text,
                            "asr_ms": 7,
                            "audio_ms": audio_ms,
                        }))
                    }
                }),
            );

        let (gw_port, _state, gw_srv, asr_srv) = spawn_gateway_with_mock_asr(&dir, mock_asr).await;

        let (code, _, ws_opt) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?language=zh-CN&sample_rate=24000&model=qwen3-asr%2F1.7b%2Bstream&partial_interval_ms=150&silence_end_ms=220",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code, 101);
        let mut ws = ws_opt.unwrap();

        for expected_idx in 1..=2 {
            ws.send_binary(&make_sine_pcm16le(24_000, 260, 10_000, 440.0))
                .await
                .unwrap();

            // Wait for partial seq=1 to emit before sending trailing silence
            loop {
                let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                    .await
                    .unwrap()
                    .unwrap();
                if ev["type"] == "partial" {
                    assert_eq!(ev["seq"], 1, "partial seq must reset to 1 per utterance");
                    break;
                }
            }

            ws.send_binary(&make_silence_pcm16le(24_000, 280))
                .await
                .unwrap();

            let final_ev = loop {
                let ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
                    .await
                    .unwrap()
                    .unwrap();
                if ev["type"] == "final" {
                    break ev;
                }
            };
            assert_eq!(final_ev["text"], format!("final-utt-{expected_idx}"));
        }

        gw_srv.abort();
        asr_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ws_stream_skips_premature_onset_tick_propagates_session_epoch_and_fires_cancel_fences()
    {
        let dir = std::env::temp_dir().join(format!("mira-asr-ws-cancel-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let seen_pcm: Arc<parking_lot::Mutex<Vec<(MockPcmQuery, usize)>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let seen_cancels: Arc<parking_lot::Mutex<Vec<(String, u64)>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let disconnect_cancel_notify = Arc::new(Notify::new());

        let seen_pcm_c = Arc::clone(&seen_pcm);
        let seen_cancels_c = Arc::clone(&seen_cancels);
        let disc_notify_c = Arc::clone(&disconnect_cancel_notify);

        let mock_asr = Router::new()
            .route(
                "/health",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "status": "ok",
                        "loaded": false,
                        "streaming_backend": "sherpa-onnx",
                        "streaming_loaded": true,
                    }))
                }),
            )
            .route(
                "/cancel",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| {
                    let seen_cancels_c = Arc::clone(&seen_cancels_c);
                    let disc_notify_c = Arc::clone(&disc_notify_c);
                    async move {
                        let sid = body["session_id"].as_str().unwrap_or("").to_string();
                        let g = body["gen"].as_u64().unwrap_or(0);
                        seen_cancels_c.lock().push((sid, g));
                        if g >= (i64::MAX as u64) {
                            disc_notify_c.notify_waiters();
                        }
                        axum::Json(serde_json::json!({"ok": true}))
                    }
                }),
            )
            .route(
                "/transcribe_pcm",
                post(move |AxumQuery(q): AxumQuery<MockPcmQuery>, body: Bytes| {
                    let seen_pcm_c = Arc::clone(&seen_pcm_c);
                    async move {
                        seen_pcm_c.lock().push((q.clone(), body.len()));
                        let audio_ms = ((body.len() / 2) as u64) * 1000 / 16_000;
                        let text = if q.partial == "true" {
                            "实时片段"
                        } else {
                            "实时片段完整结果"
                        };
                        axum::Json(serde_json::json!({
                            "ok": true,
                            "text": text,
                            "asr_ms": 14,
                            "audio_ms": audio_ms,
                            "backend": "sherpa-onnx",
                        }))
                    }
                }),
            );

        let (gw_port, _state, gw_srv, asr_srv) = spawn_gateway_with_mock_asr(&dir, mock_asr).await;

        let (code, _, ws_opt) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?language=zh&sample_rate=16000&auto_eos=false&partial_interval_ms=250",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code, 101);
        let mut ws = ws_opt.unwrap();

        // 1. Send only 80ms of active speech (< min(250, 200) = 200ms) and wait across a 300ms timer tick:
        //    MUST emit speech_start, MUST NOT spawn a premature onset partial!
        ws.send_binary(&make_sine_pcm16le(16_000, 80, 10_000, 440.0))
            .await
            .unwrap();
        let start_ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(start_ev["type"], "vad");
        assert_eq!(start_ev["state"], "speech_start");

        tokio::time::sleep(Duration::from_millis(310)).await;
        assert!(
            seen_pcm.lock().is_empty(),
            "80ms active speech must NOT trigger premature timer-tick partial"
        );

        // 2. Extend active speech by another 160ms (total 240ms >= 200ms) -> immediately spawns partial (gen=0, req_seq=1)
        ws.send_binary(&make_sine_pcm16le(16_000, 160, 10_000, 440.0))
            .await
            .unwrap();
        let partial_ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(partial_ev["type"], "partial");
        assert_eq!(partial_ev["text"], "实时片段");
        assert_eq!(partial_ev["backend"], "sherpa-onnx");
        assert_eq!(partial_ev["asr_ms"], 14);

        // 3. Explicit eos -> bumps epoch to 1, fires POST /cancel(gen=1), runs final at gen=1
        ws.send_text(r#"{"type":"eos"}"#).await.unwrap();
        let final_ev = tokio::time::timeout(Duration::from_secs(2), ws.recv_json())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(final_ev["type"], "final");
        assert_eq!(final_ev["text"], "实时片段完整结果");
        assert_eq!(final_ev["backend"], "sherpa-onnx");

        // 4. Explicit reset -> bumps epoch to 3 (was bumped 1->2 after final, then 2->3 on reset) and fires POST /cancel
        ws.send_text(r#"{"type":"reset"}"#).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;

        // 5. Disconnect WS -> fires terminal POST /cancel(gen = i64::MAX)
        let disc_fut = disconnect_cancel_notify.notified();
        drop(ws);
        tokio::time::timeout(Duration::from_secs(1), disc_fut)
            .await
            .expect("WS disconnect must fire POST /cancel");

        let pcm_calls = seen_pcm.lock().clone();
        assert_eq!(pcm_calls.len(), 2);
        let sid = pcm_calls[0].0.session_id.clone();
        assert_eq!(sid.len(), 32, "expected 32-char simple UUID session_id");
        assert_eq!(pcm_calls[0].0.partial, "true");
        assert_eq!(pcm_calls[0].0.generation, Some(0));
        assert_eq!(pcm_calls[0].0.req_seq, Some(1));

        assert_eq!(pcm_calls[1].0.session_id, sid);
        assert_eq!(pcm_calls[1].0.partial, "false");
        assert_eq!(pcm_calls[1].0.generation, Some(1));
        assert_eq!(pcm_calls[1].0.req_seq, None);

        let cancels = seen_cancels.lock().clone();
        assert!(
            cancels.iter().any(|(s, g)| s == &sid && *g == 1),
            "expected pre-final POST /cancel with gen=1, got {cancels:?}"
        );
        assert!(
            cancels.iter().any(|(s, g)| s == &sid && *g == 3),
            "expected reset POST /cancel with gen=3, got {cancels:?}"
        );
        assert!(
            cancels
                .iter()
                .any(|(s, g)| s == &sid && *g == (i64::MAX as u64)),
            "expected disconnect POST /cancel with terminal gen, got {cancels:?}"
        );

        gw_srv.abort();
        asr_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refined_energy_vad_rejects_40ms_and_impulsive_clicks_and_preserves_soft_consonant_codas() {
        let sr = 16_000u32;
        let mut vad = EnergyVad::new(sr, 240);
        let mut utt = UtteranceBuffer::new(sr);
        let mut transitions = Vec::new();

        // 1. 80ms of sharp mechanical keystrokes (high crest factor > 6.5: 2 loud samples per 320-sample 20ms frame)
        let mut click_train = Vec::with_capacity(320 * 2 * 4);
        for _ in 0..4 {
            click_train.extend_from_slice(&28_000_i16.to_le_bytes());
            click_train.extend_from_slice(&(-26_000_i16).to_le_bytes());
            for _ in 0..318 {
                click_train.extend_from_slice(&0_i16.to_le_bytes());
            }
        }
        vad.process_chunk(&click_train, &mut utt, |ev, _| transitions.push(ev));
        vad.process_chunk(&make_silence_pcm16le(sr, 100), &mut utt, |ev, _| {
            transitions.push(ev)
        });
        assert!(
            transitions.is_empty(),
            "impulsive mechanical keyboard clicks must not trigger speech_start"
        );

        // 2. Active vowel speech (160ms) followed by 260ms soft consonant coda (amplitude 360 -> RMS ~0.0078,
        //    longer than silence_end_ms=240ms!): soft coda must keep speech active without premature SpeechEnd!
        vad.process_chunk(
            &make_sine_pcm16le(sr, 160, 8_000, 320.0),
            &mut utt,
            |ev, _| transitions.push(ev),
        );
        assert_eq!(transitions.len(), 1);
        assert!(matches!(transitions[0], VadTransition::SpeechStart { .. }));

        let soft_coda_260ms = make_sine_pcm16le(sr, 260, 360, 1_800.0);
        vad.process_chunk(&soft_coda_260ms, &mut utt, |ev, _| transitions.push(ev));
        assert_eq!(
            transitions.len(),
            1,
            "soft consonant coda must not trigger premature SpeechEnd"
        );
        assert!(vad.in_speech());

        // 3. True trailing silence (260ms >= 240ms) now closes the utterance cleanly
        vad.process_chunk(&make_silence_pcm16le(sr, 260), &mut utt, |ev, _| {
            transitions.push(ev)
        });
        assert_eq!(transitions.len(), 2);
        assert!(matches!(transitions[1], VadTransition::SpeechEnd { .. }));
    }

    #[test]
    fn sliding_10s_partial_window_snapshot_and_prefix_stitching_preserve_early_words() {
        let mut utt = UtteranceBuffer::new(16_000);
        let first_5s = vec![0x11u8; 16_000 * 2 * 5];
        let last_10s = vec![0x22u8; 16_000 * 2 * 10];
        utt.push_pcm(&first_5s, 16_000 * 5);
        utt.push_pcm(&last_10s, 16_000 * 10);

        let (snap, slid) = utt.partial_tail_snapshot();
        assert!(slid);
        assert_eq!(snap.len(), 16_000 * 2 * 10); // strictly 160,000 samples = 320,000 bytes
        assert!(snap.iter().all(|&b| b == 0x22));
        // Full utterance buffer remains 15s for finalization!
        assert_eq!(utt.len_bytes(), 16_000 * 2 * 15);

        let mut tracker = StablePrefixTracker::new();
        tracker.update("今天我们深入讨论实时语音架构");
        tracker.update("今天我们深入讨论实时语音架构与双层推理");
        assert_eq!(tracker.committed(), "今天我们深入讨论实时语音架构");

        // At 13s, left edge slid past "今天我们深入", tail window returns "论实时语音架构与双层推理以及 gold 模型"
        let stitched =
            tracker.reconcile_sliding_window_text("论实时语音架构与双层推理以及 gold 模型");
        assert_eq!(
            stitched,
            "今天我们深入讨论实时语音架构与双层推理以及 gold 模型"
        );
        let next_prefix = tracker.update(&stitched).to_string();
        assert!(next_prefix.starts_with("今天我们深入讨论实时语音架构与双层推理"));

        // Regression (P1-4): committed text ending at tail char 45 (> 36 chars into tail_text)
        // must match cleanly across the entire tail_text without duplicating the 10s overlap!
        let slid_prefix = "第一阶段开场白已经滑出窗口，";
        let overlap_45 = "这是紧随其后的一段恰好四十五个汉字长度的连续口述内容用于严格验证长听写滑动窗口不会重复拼接";
        assert_eq!(overlap_45.chars().count(), 45);
        let new_suffix = "，并且继续追加新的句子。";

        let mut long_tracker = StablePrefixTracker::new();
        let committed_target = format!("{slid_prefix}{overlap_45}");
        long_tracker.update(&committed_target);
        long_tracker.update(&format!("{committed_target}，"));
        assert_eq!(long_tracker.committed(), committed_target);

        let tail_ending_at_45 = format!("{overlap_45}{new_suffix}");
        assert_eq!(
            long_tracker.reconcile_sliding_window_text(&tail_ending_at_45),
            format!("{slid_prefix}{overlap_45}{new_suffix}")
        );

        // Even when the first 39 chars of tail_text were acoustically revised so only chars 39..45
        // ("不会重复拼接", ending at tail char 45) match committed, stitching still avoids duplication.
        let revised_39 =
            "这是紧随其后的一段恰好45个汉字长度的连续口述内容用于严格验证长听写滑动窗口里";
        assert_eq!(revised_39.chars().count(), 39);
        let noisy_tail_ending_at_45 = format!("{revised_39}不会重复拼接{new_suffix}");
        assert_eq!(
            noisy_tail_ending_at_45
                .chars()
                .take(45)
                .collect::<String>()
                .chars()
                .count(),
            45
        );
        let expected_prefix_before_6 =
            &committed_target[..committed_target.len() - "不会重复拼接".len()];
        assert_eq!(
            long_tracker.reconcile_sliding_window_text(&noisy_tail_ending_at_45),
            format!("{expected_prefix_before_6}不会重复拼接{new_suffix}")
        );
    }

    #[tokio::test]
    async fn ws_two_tier_streaming_uses_silero_vad_bounds_10s_partials_and_upgrades_final() {
        let dir = std::env::temp_dir().join(format!("mira-asr-ws-twotier-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let vad_hits = Arc::new(AtomicUsize::new(0));
        let partial_byte_lens: Arc<parking_lot::Mutex<Vec<usize>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let final_byte_lens: Arc<parking_lot::Mutex<Vec<usize>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));

        let vad_hits_c = Arc::clone(&vad_hits);
        let p_lens_c = Arc::clone(&partial_byte_lens);
        let f_lens_c = Arc::clone(&final_byte_lens);

        let mock_asr = Router::new()
            .route(
                "/health",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "status": "ok",
                        "loaded": true,
                        "streaming_backend": "sherpa-onnx",
                        "streaming_loaded": true,
                        "vad_backend": "silero-vad",
                    }))
                }),
            )
            .route(
                "/vad",
                post(move |body: Bytes| {
                    let vad_hits_c = Arc::clone(&vad_hits_c);
                    async move {
                        vad_hits_c.fetch_add(1, Ordering::SeqCst);
                        let frame_bytes = 320 * 2; // 20ms @ 16kHz
                        let n = body.len() / frame_bytes;
                        let mut frames = Vec::with_capacity(n);
                        for i in 0..n {
                            let slice = &body[i * frame_bytes..(i + 1) * frame_bytes];
                            let active = slice.iter().any(|&b| b != 0);
                            frames.push(active);
                        }
                        axum::Json(serde_json::json!({
                            "ok": true,
                            "backend": "silero-vad",
                            "frames": frames,
                        }))
                    }
                }),
            )
            .route(
                "/transcribe_pcm",
                post(move |AxumQuery(q): AxumQuery<MockPcmQuery>, body: Bytes| {
                    let p_lens_c = Arc::clone(&p_lens_c);
                    let f_lens_c = Arc::clone(&f_lens_c);
                    async move {
                        let audio_ms = ((body.len() / 2) as u64) * 1000 / 16_000;
                        if q.partial == "true" {
                            p_lens_c.lock().push(body.len());
                            assert!(
                                body.len() <= 16_000 * 2 * 10,
                                "partial PCM must be bounded to <= 10s (320,000 bytes), got {}",
                                body.len()
                            );
                            let txt = match q.req_seq.unwrap_or(1) {
                                1 => "今天我们测试双层流式语音",
                                2 => "今天我们测试双层流式语音识别架构",
                                _ => "流式语音识别架构和 gold 模型",
                            };
                            axum::Json(serde_json::json!({
                                "ok": true,
                                "text": txt,
                                "asr_ms": 12,
                                "audio_ms": audio_ms,
                                "backend": "sherpa-onnx",
                            }))
                        } else {
                            f_lens_c.lock().push(body.len());
                            axum::Json(serde_json::json!({
                                "ok": true,
                                "text": "今天我们测试双层流式语音识别架构和 code 模型。",
                                "asr_ms": 68,
                                "audio_ms": audio_ms,
                                "backend": "qwen3-asr",
                            }))
                        }
                    }
                }),
            );

        let (gw_port, _state, gw_srv, asr_srv) = spawn_gateway_with_mock_asr(&dir, mock_asr).await;

        let (code, _, ws_opt) = TestWsClient::connect_raw(
            gw_port,
            "/v1/audio/transcriptions/stream?language=zh&sample_rate=16000&auto_eos=true&partial_interval_ms=150&silence_end_ms=240",
            Some("test-m3-secret"),
        )
        .await;
        assert_eq!(code, 101);
        let mut ws = ws_opt.unwrap();

        // Deterministically synchronize on each partial event (zero sleep races!) before advancing
        // past the 10-second sliding window threshold and finally triggering speech_end auto-EOS.
        let mut partials = Vec::new();
        for (expected_seq, dur_ms) in [(1_u64, 4_000_u64), (2, 4_000), (3, 4_500)] {
            ws.send_binary(&make_sine_pcm16le(16_000, dur_ms, 8_000, 440.0))
                .await
                .unwrap();
            loop {
                let ev = tokio::time::timeout(Duration::from_secs(3), ws.recv_json())
                    .await
                    .expect("timed out waiting for partial event")
                    .expect("ws open");
                if ev["type"] == "partial" {
                    assert_eq!(ev["seq"].as_u64(), Some(expected_seq));
                    partials.push(ev);
                    break;
                }
            }
        }

        ws.send_binary(&make_silence_pcm16le(16_000, 300))
            .await
            .unwrap();

        let final_ev = loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), ws.recv_json())
                .await
                .unwrap()
                .unwrap();
            if ev["type"] == "partial" {
                partials.push(ev);
            } else if ev["type"] == "final" {
                break ev;
            }
        };

        assert!(
            vad_hits.load(Ordering::SeqCst) >= 4,
            "Silero /vad must be used"
        );
        assert!(partials.len() >= 3);
        assert!(partials.iter().all(|p| p["backend"] == "sherpa-onnx"));
        let prefixes: Vec<String> = partials
            .iter()
            .map(|p| p["stable_prefix"].as_str().unwrap().to_string())
            .collect();
        assert_strictly_monotonic_prefixes(&prefixes);
        assert!(
            partials.last().unwrap()["text"]
                .as_str()
                .unwrap()
                .starts_with("今天我们测试双层流式语音识别架构"),
            "sliding window partial must preserve early words, got {:?}",
            partials.last()
        );

        // Partial #3 was strictly capped at 320,000 bytes (10s), while Final received all >= 12.5s (>= 400,000 bytes)!
        let p_lens = partial_byte_lens.lock().clone();
        assert_eq!(*p_lens.last().unwrap(), 16_000 * 2 * 10);
        let f_lens = final_byte_lens.lock().clone();
        assert_eq!(f_lens.len(), 1);
        assert!(f_lens[0] >= 16_000 * 2 * 12);
        assert_eq!(final_ev["backend"], "qwen3-asr");
        assert_eq!(
            final_ev["text"],
            "今天我们测试双层流式语音识别架构和 code 模型。"
        );

        gw_srv.abort();
        asr_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
