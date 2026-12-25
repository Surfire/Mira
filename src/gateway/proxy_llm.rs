use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{OriginalUri, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use chrono::Utc;
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::value::RawValue;
use tracing::warn;
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState, SplashInflightLease};
use crate::ledger::{JobRecord, Ledger};
use crate::nodes::{
    KIND_OPENAI_PROVIDER, MAC_LOCAL_ID, canonical_node_kind, infer_cloud_preset,
    lookup_cloud_preset, resolve_openai_endpoint_url, shared_openai_provider_client,
};

use super::AppState;
use super::auth::{cors_headers, json_error};
use super::error::MiraError;
use super::priority_gate::{
    ForegroundGuard, PrefillAcquireOutcome, PrefillCancelReason, PrefillSkipReason,
    build_prefill_upstream_body, extract_prefill_usage_metrics, extract_session_id,
    prefill_cancelled_response, prefill_ok_response, prefill_skipped_response,
};
use super::vision_cache::{rewrite_messages_vision_cache, vision_cache_miss_response};

pub(crate) async fn v1_chat_alias(
    State(state): State<Arc<AppState>>,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_to_splash(
        state,
        method,
        "/v1/chat/completions".to_string(),
        headers,
        body,
    )
    .await
}

pub(crate) async fn v1_proxy_handler(
    State(state): State<Arc<AppState>>,
    method: Method,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| uri.path().to_string());
    proxy_to_splash(state, method, path_and_query, headers, body).await
}

pub(crate) struct InflightGuard {
    pub(crate) arbiter: Option<Arc<Arbiter>>,
    pub(crate) colab_vlm_lease: Option<tokio::sync::OwnedRwLockReadGuard<()>>,
    pub(crate) foreground_guard: Option<ForegroundGuard>,
    pub(crate) ledger: Arc<Ledger>,
    pub(crate) node: String,
    pub(crate) model: String,
    pub(crate) modality: String,
    pub(crate) started: Instant,
    pub(crate) upstream_started: Instant,
    pub(crate) created_at: String,
    pub(crate) request_mode: Option<String>,
    pub(crate) queue_load_ms: Option<i64>,
    pub(crate) ttft_ms: Option<i64>,
    pub(crate) first_visible_ms: Option<i64>,
    pub(crate) prompt_tokens: Option<i64>,
    pub(crate) completion_tokens: Option<i64>,
    pub(crate) cached_tokens: Option<i64>,
    pub(crate) prompt_ms: Option<f64>,
    pub(crate) tok_per_sec: Option<f64>,
    pub(crate) vision_cache_hits: usize,
    pub(crate) status_ok: bool,
    pub(crate) released: bool,
}

impl InflightGuard {
    fn finish(&mut self) {
        self.finish_with_cancelled(false);
    }

    fn finish_with_cancelled(&mut self, cancelled: bool) {
        if self.released {
            return;
        }
        self.released = true;
        self.foreground_guard.take();
        self.colab_vlm_lease.take();
        if let Some(ref arbiter) = self.arbiter {
            arbiter.release_inflight(&self.model);
        }
        let dur_ms = self.started.elapsed().as_millis() as i64;
        let upstream_dur_sec = self.upstream_started.elapsed().as_secs_f64();
        let computed_tps = self.tok_per_sec.or_else(|| {
            self.completion_tokens.and_then(|toks| {
                let decode_sec = if let Some(ttft) = self.ttft_ms {
                    (upstream_dur_sec - (ttft as f64 / 1000.0)).max(0.01)
                } else {
                    upstream_dur_sec.max(0.01)
                };
                if toks > 0 {
                    Some(((toks as f64 / decode_sec) * 10.0).round() / 10.0)
                } else {
                    None
                }
            })
        });

        let status = if !self.status_ok {
            "failed"
        } else if cancelled {
            "cancelled"
        } else {
            "succeeded"
        };

        self.ledger.record_job_async(JobRecord {
            id: format!("llm-{}", &Uuid::new_v4().to_string()[..8]),
            modality: self.modality.clone(),
            node: self.node.clone(),
            model: self.model.clone(),
            status: status.to_string(),
            created_at: self.created_at.clone(),
            finished_at: Some(Utc::now().to_rfc3339()),
            duration_ms: Some(dur_ms),
            ttft_ms: self.ttft_ms,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            tok_per_sec: computed_tps,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some((upstream_dur_sec * 100.0).round() / 100.0),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: self.request_mode.clone(),
            queue_load_ms: self.queue_load_ms,
            first_visible_ms: self.first_visible_ms,
            output_chars: None,
        });
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

const TAIL_RING_CAPACITY: usize = 8192;
const MAX_SSE_LINE_PROBE_BYTES: usize = 64 * 1024;

fn push_tail_bytes(buf: &mut VecDeque<u8>, chunk: &[u8]) {
    if chunk.len() >= TAIL_RING_CAPACITY {
        buf.clear();
        buf.extend(&chunk[chunk.len() - TAIL_RING_CAPACITY..]);
        return;
    }
    let overflow = (buf.len() + chunk.len()).saturating_sub(TAIL_RING_CAPACITY);
    if overflow > 0 {
        buf.drain(..overflow);
    }
    buf.extend(chunk);
}

#[derive(Deserialize)]
struct SseDeltaProbe<'a> {
    #[serde(default, borrow)]
    choices: Vec<SseChoiceProbe<'a>>,
}

#[derive(Deserialize)]
struct SseChoiceProbe<'a> {
    #[serde(default, borrow)]
    delta: Option<SseDeltaFields<'a>>,
    #[serde(default, borrow)]
    text: Option<std::borrow::Cow<'a, str>>,
}

#[derive(Default)]
struct NonEmptyArrayFlag(bool);

impl<'de> Deserialize<'de> for NonEmptyArrayFlag {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SeqVisitor;
        impl<'de> serde::de::Visitor<'de> for SeqVisitor {
            type Value = NonEmptyArrayFlag;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("optional array of tool calls")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut has_any = false;
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    has_any = true;
                }
                Ok(NonEmptyArrayFlag(has_any))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(NonEmptyArrayFlag(false))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(NonEmptyArrayFlag(false))
            }
        }
        deserializer.deserialize_any(SeqVisitor)
    }
}

#[derive(Deserialize)]
struct SseDeltaFields<'a> {
    #[serde(default, borrow)]
    content: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning_content: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    tool_calls: NonEmptyArrayFlag,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SseDeltaSignal {
    pub(crate) has_effective: bool,
    pub(crate) has_visible: bool,
}

pub(crate) fn probe_sse_line_delta(line: &str) -> SseDeltaSignal {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return SseDeltaSignal::default();
    }
    let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else {
        return SseDeltaSignal::default();
    };
    if payload.is_empty() || payload == "[DONE]" || !payload.starts_with('{') {
        return SseDeltaSignal::default();
    }
    let Ok(parsed) = serde_json::from_str::<SseDeltaProbe<'_>>(payload) else {
        return SseDeltaSignal::default();
    };
    let mut signal = SseDeltaSignal::default();
    for choice in &parsed.choices {
        if choice.text.as_deref().is_some_and(|t| !t.is_empty()) {
            signal.has_effective = true;
            signal.has_visible = true;
            return signal;
        }
        if let Some(d) = choice.delta.as_ref() {
            if d.content.as_deref().is_some_and(|s| !s.is_empty()) {
                signal.has_effective = true;
                signal.has_visible = true;
                return signal;
            }
            if d.reasoning_content
                .as_deref()
                .is_some_and(|s| !s.is_empty())
                || d.reasoning.as_deref().is_some_and(|s| !s.is_empty())
                || d.tool_calls.0
            {
                signal.has_effective = true;
            }
        }
    }
    signal
}

#[cfg(test)]
pub(crate) fn sse_line_has_content_delta(line: &str) -> bool {
    probe_sse_line_delta(line).has_effective
}

const MAX_PENDING_DONE_BYTES: usize = 16;

#[derive(Deserialize)]
struct SseChunkMeta<'a> {
    #[serde(default, borrow)]
    id: Option<&'a RawValue>,
    #[serde(default, borrow)]
    created: Option<&'a RawValue>,
    #[serde(default, borrow)]
    model: Option<&'a RawValue>,
}

#[inline]
fn is_complete_done_line(line_without_nl: &[u8]) -> bool {
    let trimmed = line_without_nl.trim_ascii();
    if let Some(rest) = trimmed.strip_prefix(b"data:") {
        rest.trim_ascii() == b"[DONE]"
    } else {
        false
    }
}

/// Returns true iff `buf` (containing no `\n`, starting at a line boundary) is non-empty,
/// `<= MAX_PENDING_DONE_BYTES` (16 bytes), and still a valid prefix of `data: [DONE]`.
#[inline]
fn is_valid_done_line_prefix(buf: &[u8]) -> bool {
    if buf.is_empty() || buf.len() > MAX_PENDING_DONE_BYTES {
        return false;
    }
    let mut i = 0usize;
    while i < buf.len() && matches!(buf[i], b' ' | b'\t') {
        i += 1;
    }
    if i == buf.len() {
        return true;
    }

    const DATA: &[u8] = b"data:";
    let rem = &buf[i..];
    if rem.len() < DATA.len() {
        return DATA.starts_with(rem);
    }
    if !rem.starts_with(DATA) {
        return false;
    }
    i += DATA.len();
    if i == buf.len() {
        return true;
    }

    while i < buf.len() && matches!(buf[i], b' ' | b'\t') {
        i += 1;
    }
    if i == buf.len() {
        return true;
    }

    const DONE: &[u8] = b"[DONE]";
    let rem = &buf[i..];
    if rem.len() < DONE.len() {
        return DONE.starts_with(rem);
    }
    if !rem.starts_with(DONE) {
        return false;
    }
    i += DONE.len();
    if i == buf.len() {
        return true;
    }

    while i < buf.len() && matches!(buf[i], b' ' | b'\t') {
        i += 1;
    }
    if i == buf.len() {
        return true;
    }
    i + 1 == buf.len() && buf[i] == b'\r'
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DoneScanResult {
    FoundDone { done_offset: usize },
    HoldPrefix { hold_offset: usize },
    PassAll,
}

fn scan_sse_done_or_prefix(work: &[u8], starts_at_line: bool) -> DoneScanResult {
    if work.is_empty() {
        return DoneScanResult::PassAll;
    }
    if work.last() == Some(&b'\n') {
        if work.len() < 11 || !work.windows(6).any(|w| w == b"[DONE]") {
            return DoneScanResult::PassAll;
        }
    } else if !work.contains(&b'\n') {
        if starts_at_line && is_valid_done_line_prefix(work) {
            return DoneScanResult::HoldPrefix { hold_offset: 0 };
        }
        return DoneScanResult::PassAll;
    }

    let mut pos = 0usize;
    let mut line_is_boundary = starts_at_line;
    while pos < work.len() {
        match work[pos..].iter().position(|&b| b == b'\n') {
            Some(rel_nl) => {
                let line_end = pos + rel_nl;
                if line_is_boundary && is_complete_done_line(&work[pos..line_end]) {
                    return DoneScanResult::FoundDone { done_offset: pos };
                }
                pos = line_end + 1;
                line_is_boundary = true;
            }
            None => {
                if line_is_boundary && is_valid_done_line_prefix(&work[pos..]) {
                    return DoneScanResult::HoldPrefix { hold_offset: pos };
                }
                break;
            }
        }
    }
    DoneScanResult::PassAll
}

#[inline]
fn update_nl_streak(prev: u8, bytes: &[u8]) -> u8 {
    let mut trailing_nls = 0u8;
    for &b in bytes.iter().rev() {
        if b == b'\n' {
            trailing_nls = trailing_nls.saturating_add(1);
            if trailing_nls >= 2 {
                return 2;
            }
        } else if b == b'\r' {
            continue;
        } else {
            return trailing_nls;
        }
    }
    prev.saturating_add(trailing_nls).min(2)
}

#[inline]
fn push_sse_event_boundary_sep(buf: &mut Vec<u8>, nl_streak: u8) {
    match nl_streak {
        0 => buf.extend_from_slice(b"\n\n"),
        1 => buf.push(b'\n'),
        _ => {}
    }
}

/// Zero-copy streaming body wrapper that measures TTFT on the first non-empty SSE delta,
/// emits a trailing `mira_telemetry` SSE event right before `data: [DONE]` (or EOF) with zero token buffering,
/// and keeps a fixed 8KB rolling byte ring decoded on completion or Drop.
pub(crate) struct InstrumentedStream<S> {
    inner: Pin<Box<S>>,
    pub(crate) guard: InflightGuard,
    tail_bytes: VecDeque<u8>,
    sse_line_buf: Vec<u8>,
    pending_done_prefix: Vec<u8>,
    sse_chunk_id: Option<String>,
    sse_chunk_created: Option<i64>,
    sse_chunk_model: Option<String>,
    is_sse: bool,
    at_line_start: bool,
    emitted_nl_streak: u8,
    saw_sse_json: bool,
    emitted_telemetry: bool,
    eof_after_pending: bool,
    completed_eof: bool,
    finalized: bool,
}

impl<S> InstrumentedStream<S> {
    pub(crate) fn new(inner: S, guard: InflightGuard, is_sse: bool) -> Self {
        Self {
            inner: Box::pin(inner),
            guard,
            tail_bytes: VecDeque::with_capacity(TAIL_RING_CAPACITY.min(4096)),
            sse_line_buf: Vec::new(),
            pending_done_prefix: Vec::new(),
            sse_chunk_id: None,
            sse_chunk_created: None,
            sse_chunk_model: None,
            is_sse,
            at_line_start: true,
            emitted_nl_streak: 2,
            saw_sse_json: false,
            emitted_telemetry: false,
            eof_after_pending: false,
            completed_eof: false,
            finalized: false,
        }
    }

    fn process_completed_sse_line(&mut self) {
        let line = std::str::from_utf8(&self.sse_line_buf)
            .unwrap_or("")
            .trim_end_matches('\r');
        if !self.saw_sse_json
            && let Some(json_str) = line
                .trim_start()
                .strip_prefix("data:")
                .map(str::trim)
                .filter(|p| p.starts_with('{'))
        {
            self.saw_sse_json = true;
            if let Ok(meta) = serde_json::from_str::<SseChunkMeta<'_>>(json_str) {
                self.sse_chunk_id = meta
                    .id
                    .and_then(|r| serde_json::from_str::<String>(r.get()).ok())
                    .filter(|s| !s.is_empty());
                self.sse_chunk_created = meta
                    .created
                    .and_then(|r| serde_json::from_str::<i64>(r.get()).ok());
                self.sse_chunk_model = meta
                    .model
                    .and_then(|r| serde_json::from_str::<String>(r.get()).ok())
                    .filter(|s| !s.is_empty());
            }
        }
        let signal = if self.guard.ttft_ms.is_none() || self.guard.first_visible_ms.is_none() {
            probe_sse_line_delta(line)
        } else {
            SseDeltaSignal::default()
        };
        self.sse_line_buf.clear();
        if signal.has_effective || signal.has_visible {
            let elapsed_ms = self.guard.upstream_started.elapsed().as_millis() as i64;
            if signal.has_effective && self.guard.ttft_ms.is_none() {
                self.guard.ttft_ms = Some(elapsed_ms);
            }
            if signal.has_visible && self.guard.first_visible_ms.is_none() {
                self.guard.first_visible_ms = Some(elapsed_ms);
            }
        }
    }

    fn inspect_sse_ttft(&mut self, chunk: &[u8]) {
        if !self.is_sse
            || (self.guard.ttft_ms.is_some()
                && self.guard.first_visible_ms.is_some()
                && self.saw_sse_json)
        {
            return;
        }
        for &b in chunk {
            if b == b'\n' {
                self.process_completed_sse_line();
                if self.guard.ttft_ms.is_some()
                    && self.guard.first_visible_ms.is_some()
                    && self.saw_sse_json
                {
                    self.sse_line_buf.shrink_to_fit();
                    return;
                }
            } else if self.sse_line_buf.len() < MAX_SSE_LINE_PROBE_BYTES {
                self.sse_line_buf.push(b);
            }
        }
    }

    fn extract_tail_metrics(&mut self) {
        if !self.tail_bytes.is_empty() {
            let slice = self.tail_bytes.make_contiguous();
            let tail = String::from_utf8_lossy(slice);
            extract_usage_from_tail(&tail, &mut self.guard);
        }
    }

    fn build_sse_telemetry_event(&mut self) -> String {
        self.extract_tail_metrics();
        let upstream_ms = self.guard.upstream_started.elapsed().as_millis() as i64;
        let ttft_ms = self
            .guard
            .ttft_ms
            .or_else(|| self.guard.prompt_ms.map(|p| p.round() as i64));
        let id = self
            .sse_chunk_id
            .as_deref()
            .unwrap_or("chatcmpl-mira-telemetry");
        let created = self
            .sse_chunk_created
            .unwrap_or_else(|| Utc::now().timestamp());
        let model = self
            .sse_chunk_model
            .clone()
            .unwrap_or_else(|| self.guard.model.clone());
        let payload = serde_json::json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "mira_telemetry": {
                "upstream_ms": upstream_ms,
                "ttft_ms": ttft_ms,
                "first_visible_ms": self.guard.first_visible_ms,
                "queue_load_ms": self.guard.queue_load_ms.unwrap_or(0),
                "vision_cache_hits": self.guard.vision_cache_hits,
                "cached_tokens": self.guard.cached_tokens,
            }
        });
        format!("data: {payload}\n\n")
    }

    fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        self.extract_tail_metrics();
        let cancelled = self.guard.status_ok && !self.completed_eof;
        self.guard.finish_with_cancelled(cancelled);
    }
}

impl<S> Drop for InstrumentedStream<S> {
    fn drop(&mut self) {
        self.finalize();
    }
}

impl<S> Stream for InstrumentedStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.eof_after_pending {
            this.completed_eof = true;
            this.finalize();
            return Poll::Ready(None);
        }
        loop {
            match this.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    if chunk.is_empty() {
                        if !this.pending_done_prefix.is_empty() {
                            continue;
                        }
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                    this.inspect_sse_ttft(&chunk);
                    push_tail_bytes(&mut this.tail_bytes, &chunk);

                    let intercept_done = this.is_sse
                        && this.guard.status_ok
                        && !this.emitted_telemetry
                        && this.saw_sse_json;
                    if !intercept_done {
                        this.at_line_start = chunk.last() == Some(&b'\n');
                        if this.is_sse {
                            this.emitted_nl_streak =
                                update_nl_streak(this.emitted_nl_streak, &chunk);
                        }
                        return Poll::Ready(Some(Ok(chunk)));
                    }

                    let starts_at_line = this.at_line_start;
                    let had_pending = !this.pending_done_prefix.is_empty();
                    let work: Cow<'_, [u8]> = if had_pending {
                        let mut combined = std::mem::take(&mut this.pending_done_prefix);
                        combined.extend_from_slice(&chunk);
                        Cow::Owned(combined)
                    } else {
                        Cow::Borrowed(chunk.as_ref())
                    };

                    match scan_sse_done_or_prefix(&work, starts_at_line) {
                        DoneScanResult::FoundDone { done_offset } => {
                            this.emitted_telemetry = true;
                            let telem_line = this.build_sse_telemetry_event();
                            let prefix = &work[..done_offset];
                            let suffix = &work[done_offset..];
                            this.emitted_nl_streak =
                                update_nl_streak(this.emitted_nl_streak, prefix);
                            let mut merged = Vec::with_capacity(work.len() + telem_line.len() + 2);
                            merged.extend_from_slice(prefix);
                            push_sse_event_boundary_sep(&mut merged, this.emitted_nl_streak);
                            merged.extend_from_slice(telem_line.as_bytes());
                            merged.extend_from_slice(suffix);
                            this.at_line_start = merged.last() == Some(&b'\n');
                            this.emitted_nl_streak = update_nl_streak(2, suffix);
                            return Poll::Ready(Some(Ok(Bytes::from(merged))));
                        }
                        DoneScanResult::HoldPrefix { hold_offset } => {
                            this.pending_done_prefix
                                .extend_from_slice(&work[hold_offset..]);
                            if hold_offset == 0 {
                                this.at_line_start = true;
                                continue;
                            }
                            this.at_line_start = true;
                            this.emitted_nl_streak =
                                update_nl_streak(this.emitted_nl_streak, &work[..hold_offset]);
                            if had_pending {
                                let mut vec = work.into_owned();
                                vec.truncate(hold_offset);
                                return Poll::Ready(Some(Ok(Bytes::from(vec))));
                            }
                            return Poll::Ready(Some(Ok(chunk.slice(..hold_offset))));
                        }
                        DoneScanResult::PassAll => {
                            this.at_line_start = work.last() == Some(&b'\n');
                            this.emitted_nl_streak =
                                update_nl_streak(this.emitted_nl_streak, &work);
                            if had_pending {
                                return Poll::Ready(Some(Ok(Bytes::from(work.into_owned()))));
                            }
                            return Poll::Ready(Some(Ok(chunk)));
                        }
                    }
                }
                Poll::Ready(Some(Err(err))) => {
                    this.pending_done_prefix.clear();
                    this.guard.status_ok = false;
                    this.finalize();
                    return Poll::Ready(Some(Err(std::io::Error::other(err))));
                }
                Poll::Ready(None) => {
                    if this.is_sse && !this.sse_line_buf.is_empty() {
                        this.process_completed_sse_line();
                    }
                    let pending = std::mem::take(&mut this.pending_done_prefix);
                    let should_emit_telem = this.is_sse
                        && this.guard.status_ok
                        && this.saw_sse_json
                        && !this.emitted_telemetry;
                    if should_emit_telem {
                        this.emitted_telemetry = true;
                        this.eof_after_pending = true;
                        let telem_line = this.build_sse_telemetry_event();
                        if pending.is_empty() {
                            if this.emitted_nl_streak >= 2 {
                                return Poll::Ready(Some(Ok(Bytes::from(telem_line))));
                            }
                            let mut out = Vec::with_capacity(telem_line.len() + 2);
                            push_sse_event_boundary_sep(&mut out, this.emitted_nl_streak);
                            out.extend_from_slice(telem_line.as_bytes());
                            return Poll::Ready(Some(Ok(Bytes::from(out))));
                        }
                        if is_complete_done_line(&pending) {
                            let mut out = Vec::with_capacity(telem_line.len() + pending.len() + 2);
                            push_sse_event_boundary_sep(&mut out, this.emitted_nl_streak);
                            out.extend_from_slice(telem_line.as_bytes());
                            out.extend_from_slice(&pending);
                            return Poll::Ready(Some(Ok(Bytes::from(out))));
                        }
                        let streak_after_pending =
                            update_nl_streak(this.emitted_nl_streak, &pending);
                        let mut out = Vec::with_capacity(pending.len() + telem_line.len() + 2);
                        out.extend_from_slice(&pending);
                        push_sse_event_boundary_sep(&mut out, streak_after_pending);
                        out.extend_from_slice(telem_line.as_bytes());
                        return Poll::Ready(Some(Ok(Bytes::from(out))));
                    }
                    if !pending.is_empty() {
                        this.eof_after_pending = true;
                        return Poll::Ready(Some(Ok(Bytes::from(pending))));
                    }
                    this.completed_eof = true;
                    this.finalize();
                    return Poll::Ready(None);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

fn apply_usage_and_timings_json(val: &serde_json::Value, guard: &mut InflightGuard) {
    if let Some(usage) = val.get("usage")
        && usage.is_object()
    {
        if guard.prompt_tokens.is_none() {
            guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
            guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
        }
        if guard.cached_tokens.is_none() {
            guard.cached_tokens = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_i64());
        }
    }
    if let Some(timings) = val.get("timings")
        && timings.is_object()
    {
        if guard.tok_per_sec.is_none()
            && let Some(tps) = timings
                .get("predicted_per_second")
                .or_else(|| timings.get("tokens_per_second"))
                .and_then(|v| v.as_f64())
            && tps.is_finite()
            && tps > 0.0
        {
            guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
        }
        if guard.prompt_ms.is_none()
            && let Some(pms) = timings.get("prompt_ms").and_then(|v| v.as_f64())
            && pms.is_finite()
            && pms >= 0.0
        {
            guard.prompt_ms = Some(pms);
        }
        if guard.cached_tokens.is_none() {
            guard.cached_tokens = timings.get("cache_n").and_then(|v| v.as_i64());
        }
    }
}

fn extract_usage_from_tail(tail: &str, guard: &mut InflightGuard) {
    let trimmed_whole = tail.trim();
    if trimmed_whole.starts_with('{')
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed_whole)
    {
        apply_usage_and_timings_json(&val, guard);
        return;
    }

    for line in tail.lines().rev() {
        let trimmed = line.trim();
        let candidate = trimmed
            .strip_prefix("data:")
            .map(str::trim)
            .unwrap_or(trimmed);
        if candidate.is_empty() || candidate == "[DONE]" || !candidate.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
            apply_usage_and_timings_json(&val, guard);
            if guard.prompt_tokens.is_some()
                && guard.tok_per_sec.is_some()
                && guard.cached_tokens.is_some()
                && guard.prompt_ms.is_some()
            {
                return;
            }
        }
    }

    if (guard.prompt_tokens.is_none() || guard.cached_tokens.is_none())
        && let Some(usage) = extract_trailing_json_object(tail, "\"usage\"")
    {
        if guard.prompt_tokens.is_none() {
            guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
            guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
        }
        if guard.cached_tokens.is_none() {
            guard.cached_tokens = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_i64());
        }
    }
    if (guard.tok_per_sec.is_none() || guard.prompt_ms.is_none() || guard.cached_tokens.is_none())
        && let Some(timings) = extract_trailing_json_object(tail, "\"timings\"")
    {
        if guard.tok_per_sec.is_none()
            && let Some(tps) = timings
                .get("predicted_per_second")
                .or_else(|| timings.get("tokens_per_second"))
                .and_then(|v| v.as_f64())
            && tps.is_finite()
            && tps > 0.0
        {
            guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
        }
        if guard.prompt_ms.is_none()
            && let Some(pms) = timings.get("prompt_ms").and_then(|v| v.as_f64())
            && pms.is_finite()
            && pms >= 0.0
        {
            guard.prompt_ms = Some(pms);
        }
        if guard.cached_tokens.is_none() {
            guard.cached_tokens = timings.get("cache_n").and_then(|v| v.as_i64());
        }
    }
}

fn extract_trailing_json_object(haystack: &str, key_literal: &str) -> Option<serde_json::Value> {
    let idx = haystack.rfind(key_literal)?;
    let after = &haystack[idx + key_literal.len()..];
    let colon = after.find(':')?;
    let rest = after[colon + 1..].trim_start();
    if !rest.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (offset, ch) in rest.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return serde_json::from_str(&rest[..=offset]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ModelField {
    MissingOrNull,
    Valid(String),
    InvalidType,
}

impl<'de> Deserialize<'de> for ModelField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ModelVisitor;
        impl<'de> serde::de::Visitor<'de> for ModelVisitor {
            type Value = ModelField;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("optional model string")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ModelField::Valid(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(ModelField::Valid(v))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ModelField::MissingOrNull)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ModelField::MissingOrNull)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(ModelField::InvalidType)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(ModelField::InvalidType)
            }
        }
        deserializer.deserialize_any(ModelVisitor)
    }
}

struct OptBoolField(Option<bool>);

impl<'de> Deserialize<'de> for OptBoolField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoolVisitor;
        impl<'de> serde::de::Visitor<'de> for BoolVisitor {
            type Value = OptBoolField;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("optional boolean")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OptBoolField(Some(v)))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(OptBoolField(None))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(OptBoolField(None))
            }
        }
        deserializer.deserialize_any(BoolVisitor)
    }
}

const VISION_FOUND_SENTINEL: &str = "__mira_vision_found__";

struct VisionTypeProbe;

impl<'de> Deserialize<'de> for VisionTypeProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TypeVisitor;
        impl<'de> serde::de::Visitor<'de> for TypeVisitor {
            type Value = VisionTypeProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("content part type")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if matches!(v, "image_url" | "input_image" | "image" | "video_url") {
                    Err(E::custom(VISION_FOUND_SENTINEL))
                } else {
                    Ok(VisionTypeProbe)
                }
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionTypeProbe)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionTypeProbe)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionTypeProbe)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionTypeProbe)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionTypeProbe)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionTypeProbe)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionTypeProbe)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionTypeProbe)
            }
        }
        deserializer.deserialize_any(TypeVisitor)
    }
}

struct VisionPartProbe;

impl<'de> Deserialize<'de> for VisionPartProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PartVisitor;
        impl<'de> serde::de::Visitor<'de> for PartVisitor {
            type Value = VisionPartProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("message content part")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    if key == "type" {
                        let _ = map.next_value::<VisionTypeProbe>()?;
                    } else {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(VisionPartProbe)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionPartProbe)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionPartProbe)
            }
        }
        deserializer.deserialize_any(PartVisitor)
    }
}

struct VisionContentProbe;

impl<'de> Deserialize<'de> for VisionContentProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;
        impl<'de> serde::de::Visitor<'de> for ContentVisitor {
            type Value = VisionContentProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("message content")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<VisionPartProbe>()?.is_some() {}
                Ok(VisionContentProbe)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionContentProbe)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionContentProbe)
            }
        }
        deserializer.deserialize_any(ContentVisitor)
    }
}

struct VisionMessageProbe;

impl<'de> Deserialize<'de> for VisionMessageProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MsgVisitor;
        impl<'de> serde::de::Visitor<'de> for MsgVisitor {
            type Value = VisionMessageProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("chat message")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    if key == "content" {
                        let _ = map.next_value::<VisionContentProbe>()?;
                    } else {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(VisionMessageProbe)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionMessageProbe)
            }
        }
        deserializer.deserialize_any(MsgVisitor)
    }
}

struct VisionMessagesProbe;

impl<'de> Deserialize<'de> for VisionMessagesProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MessagesVisitor;
        impl<'de> serde::de::Visitor<'de> for MessagesVisitor {
            type Value = VisionMessagesProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("messages array")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<VisionMessageProbe>()?.is_some() {}
                Ok(VisionMessagesProbe)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionMessagesProbe)
            }
        }
        deserializer.deserialize_any(MessagesVisitor)
    }
}

/// Zero-allocation, immediate short-circuit scan for
/// `"type": "image_url" | "input_image" | "image" | "video_url"`
/// inside a JSON `messages` slice. Stops scanning on the very first match.
pub(crate) fn probe_messages_str_has_vision(raw: &str) -> bool {
    match serde_json::from_str::<VisionMessagesProbe>(raw) {
        Ok(VisionMessagesProbe) => false,
        Err(err) => err.to_string().contains(VISION_FOUND_SENTINEL),
    }
}

pub(crate) fn probe_messages_has_vision(raw: &RawValue) -> bool {
    probe_messages_str_has_vision(raw.get())
}

enum RawTopLevel<'a> {
    Object(BTreeMap<Cow<'a, str>, &'a RawValue>),
    NonObject,
}

impl<'de> Deserialize<'de> for RawTopLevel<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TopLevelVisitor;
        impl<'de> serde::de::Visitor<'de> for TopLevelVisitor {
            type Value = RawTopLevel<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON request body")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut fields = BTreeMap::new();
                while let Some((k, v)) = map.next_entry::<Cow<'de, str>, &'de RawValue>()? {
                    fields.insert(k, v);
                }
                Ok(RawTopLevel::Object(fields))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawTopLevel::NonObject)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(RawTopLevel::NonObject)
            }
        }
        deserializer.deserialize_any(TopLevelVisitor)
    }
}

fn serialize_rewritten_fields<'a>(
    fields: &mut BTreeMap<Cow<'a, str>, &'a RawValue>,
    capacity_hint: usize,
    new_model_raw: Option<&'a RawValue>,
    default_reasoning_effort: Option<&str>,
    inject_stream_usage: bool,
) -> Result<Vec<u8>, serde_json::Error> {
    static REASONING_NONE: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_LOW: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_MEDIUM: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_HIGH: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_XHIGH: OnceLock<Box<RawValue>> = OnceLock::new();
    static STREAM_USAGE: OnceLock<Box<RawValue>> = OnceLock::new();

    if let Some(model_raw) = new_model_raw {
        fields.insert(Cow::Borrowed("model"), model_raw);
    }
    if let Some(effort) = default_reasoning_effort {
        let raw: &'static RawValue = match effort {
            "low" => REASONING_LOW
                .get_or_init(|| {
                    RawValue::from_string("\"low\"".to_string()).expect("valid raw JSON")
                })
                .as_ref(),
            "medium" => REASONING_MEDIUM
                .get_or_init(|| {
                    RawValue::from_string("\"medium\"".to_string()).expect("valid raw JSON")
                })
                .as_ref(),
            "high" => REASONING_HIGH
                .get_or_init(|| {
                    RawValue::from_string("\"high\"".to_string()).expect("valid raw JSON")
                })
                .as_ref(),
            "xhigh" => REASONING_XHIGH
                .get_or_init(|| {
                    RawValue::from_string("\"xhigh\"".to_string()).expect("valid raw JSON")
                })
                .as_ref(),
            _ => REASONING_NONE
                .get_or_init(|| {
                    RawValue::from_string("\"none\"".to_string()).expect("valid raw JSON")
                })
                .as_ref(),
        };
        fields.insert(Cow::Borrowed("reasoning_effort"), raw);
    }
    if inject_stream_usage {
        let raw = STREAM_USAGE.get_or_init(|| {
            RawValue::from_string(r#"{"include_usage":true}"#.to_string()).expect("valid raw JSON")
        });
        fields.insert(Cow::Borrowed("stream_options"), raw.as_ref());
    }
    let mut out = Vec::with_capacity(capacity_hint);
    serde_json::to_writer(&mut out, fields)?;
    Ok(out)
}

#[cfg(test)]
pub(crate) fn rewrite_top_level_json(
    body: &[u8],
    new_model: Option<&str>,
    inject_reasoning_none: bool,
    inject_stream_usage: bool,
) -> Result<Vec<u8>, serde_json::Error> {
    let RawTopLevel::Object(mut fields) = serde_json::from_slice::<RawTopLevel<'_>>(body)? else {
        return Ok(body.to_vec());
    };
    let owned_model = match new_model {
        Some(m) => Some(RawValue::from_string(serde_json::to_string(m)?)?),
        None => None,
    };
    serialize_rewritten_fields(
        &mut fields,
        body.len() + 96,
        owned_model.as_deref(),
        inject_reasoning_none.then_some("none"),
        inject_stream_usage,
    )
}

#[cfg(test)]
pub(crate) struct ProxyBodyHead {
    pub(crate) model: ModelField,
    pub(crate) stream: Option<bool>,
    pub(crate) has_stream_options: bool,
    pub(crate) has_reasoning_effort: bool,
    pub(crate) has_vision: bool,
}

#[cfg(test)]
pub(crate) enum ProxyBodyParsed {
    Object(ProxyBodyHead),
    NonObject,
}

#[cfg(test)]
impl<'de> Deserialize<'de> for ProxyBodyParsed {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let top = RawTopLevel::deserialize(deserializer)?;
        match top {
            RawTopLevel::NonObject => Ok(ProxyBodyParsed::NonObject),
            RawTopLevel::Object(fields) => {
                let model = fields
                    .get("model")
                    .map(|raw| {
                        serde_json::from_str::<ModelField>(raw.get())
                            .unwrap_or(ModelField::InvalidType)
                    })
                    .unwrap_or(ModelField::MissingOrNull);
                let stream = fields
                    .get("stream")
                    .and_then(|raw| serde_json::from_str::<OptBoolField>(raw.get()).ok())
                    .and_then(|b| b.0);
                let has_stream_options = fields.contains_key("stream_options");
                let has_reasoning_effort = fields.contains_key("reasoning_effort");
                let has_vision = fields
                    .get("messages")
                    .is_some_and(|raw| probe_messages_has_vision(raw));
                Ok(ProxyBodyParsed::Object(ProxyBodyHead {
                    model,
                    stream,
                    has_stream_options,
                    has_reasoning_effort,
                    has_vision,
                }))
            }
        }
    }
}

#[inline]
pub(crate) fn is_hop_by_hop_req_header(name: &HeaderName, strip_content_type: bool) -> bool {
    let s = name.as_str();
    s.eq_ignore_ascii_case("host")
        || s.eq_ignore_ascii_case("origin")
        || s.eq_ignore_ascii_case("referer")
        || s.eq_ignore_ascii_case("cookie")
        || s.eq_ignore_ascii_case("authorization")
        || s.eq_ignore_ascii_case("x-api-key")
        || s.eq_ignore_ascii_case("proxy-authorization")
        || s.eq_ignore_ascii_case("content-length")
        || s.eq_ignore_ascii_case("connection")
        || s.eq_ignore_ascii_case("keep-alive")
        || s.eq_ignore_ascii_case("transfer-encoding")
        || s.eq_ignore_ascii_case("upgrade")
        || s.eq_ignore_ascii_case("x-mira-session-id")
        || s.eq_ignore_ascii_case("x-mira-priority")
        || (strip_content_type && s.eq_ignore_ascii_case("content-type"))
}

#[inline]
fn is_hop_by_hop_resp_header(name: &HeaderName) -> bool {
    let s = name.as_str();
    s.eq_ignore_ascii_case("connection")
        || s.eq_ignore_ascii_case("keep-alive")
        || s.eq_ignore_ascii_case("transfer-encoding")
        || s.eq_ignore_ascii_case("upgrade")
        || s.eq_ignore_ascii_case("access-control-allow-origin")
        || s.eq_ignore_ascii_case("content-length")
}

#[inline]
fn is_event_stream_content_type(headers: &HeaderMap) -> bool {
    const NEEDLE: &[u8] = b"text/event-stream";
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| {
            s.as_bytes()
                .windows(NEEDLE.len())
                .any(|w| w.eq_ignore_ascii_case(NEEDLE))
        })
}

fn query_model_param(upstream_path: &str) -> Option<String> {
    let query = upstream_path.split_once('?')?.1;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "model"
        {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

async fn requested_model_or_default(arbiter: &Arbiter, raw: Option<&str>) -> Option<String> {
    match raw.map(str::trim) {
        Some(model)
            if !model.is_empty()
                && !model.eq_ignore_ascii_case("default")
                && !model.eq_ignore_ascii_case("auto") =>
        {
            Some(model.to_string())
        }
        _ => arbiter.default_model_async().await,
    }
}

enum CloudDispatchTarget {
    Enabled {
        provider_id: String,
        base_url: String,
        upstream_model: String,
    },
    Disabled {
        provider_id: String,
    },
}

/// Zero-I/O check for an explicit `<provider_id>/<upstream_model>` request targeting a configured
/// `openai_provider` node. Never matches omitted/null/`default`/`auto` models, guaranteeing that
/// local/default requests NEVER silently fall back to a paid cloud provider.
fn resolve_explicit_cloud_provider(
    state: &AppState,
    raw_model: Option<&str>,
) -> Option<CloudDispatchTarget> {
    let trimmed = raw_model?.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        return None;
    }
    let (prefix, rest) = trimmed.split_once('/')?;
    let prefix_trimmed = prefix.trim();
    if prefix_trimmed.is_empty() {
        return None;
    }
    // Exact local Splash model match ALWAYS wins over an identically prefixed cloud provider
    // (e.g., local `openai/gpt-oss-20b` must never be hijacked by an enabled `openai` cloud node).
    if state.arbiter.lookup_spec_cached(trimmed).is_some() {
        return None;
    }
    let guard = state.config.read().unwrap();
    let (provider_id, node_cfg) = guard
        .nodes
        .get_key_value(prefix_trimmed)
        .filter(|(_, n)| canonical_node_kind(&n.kind) == Some(KIND_OPENAI_PROVIDER))
        .or_else(|| {
            guard.nodes.iter().find(|(id, n)| {
                id.eq_ignore_ascii_case(prefix_trimmed)
                    && canonical_node_kind(&n.kind) == Some(KIND_OPENAI_PROVIDER)
            })
        })?;
    if !node_cfg.enabled {
        return Some(CloudDispatchTarget::Disabled {
            provider_id: provider_id.clone(),
        });
    }
    let base_url = node_cfg
        .base_url
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    Some(CloudDispatchTarget::Enabled {
        provider_id: provider_id.clone(),
        base_url,
        upstream_model: rest.trim().to_string(),
    })
}

pub(crate) async fn proxy_to_splash(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    mut body: Bytes,
) -> Response {
    let model: Option<String>;
    let mut modality = "chat".to_string();
    let mut req_is_stream = false;
    let mut vision_cache_hits: usize = 0;
    let path_only = upstream_path.split('?').next().unwrap_or(&upstream_path);

    if method != Method::POST {
        // Known POST-only OpenAI endpoints return 405 instead of cold-starting Splash.
        if matches!(
            path_only,
            "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings" | "/v1/responses"
        ) {
            return MiraError::method_not_allowed(format!(
                "method {method} not allowed for '{path_only}'; use POST"
            ))
            .into_response_with_cors(&req_headers);
        }
        // For non-POST unknown `/v1/*` routes, NEVER cold-start the default LLM:
        // only proxy if caller explicitly named an already-loaded model.
        let explicit_loaded = if let Some(q_model) = query_model_param(&upstream_path) {
            let snaps = state.arbiter.model_snapshots(false).await;
            snaps
                .into_iter()
                .find(|s| s.model_id == q_model && s.state == ResidencyState::Loaded)
                .map(|s| s.model_id)
        } else {
            None
        };
        let Some(loaded_id) = explicit_loaded else {
            return MiraError::not_found(format!(
                "unknown OpenAI endpoint '{path_only}' (method {method})"
            ))
            .with_code("endpoint_not_found")
            .with_hint("Use GET /v1/models, GET /v1/models/<id>, or POST /v1/chat/completions")
            .into_response_with_cors(&req_headers);
        };
        model = Some(loaded_id);
    } else if !body.is_empty() {
        let mut rewritten_body: Option<Bytes> = None;
        let mut colab_dispatch: Option<(String, String)> = None;
        let mut cloud_dispatch: Option<(String, String, String, String)> = None;
        let mut owned_rewritten_messages: Option<Box<RawValue>> = None;
        match serde_json::from_slice::<RawTopLevel<'_>>(&body) {
            Ok(RawTopLevel::Object(mut fields)) => {
                let model_field = fields
                    .get("model")
                    .map(|raw| {
                        serde_json::from_str::<ModelField>(raw.get())
                            .unwrap_or(ModelField::InvalidType)
                    })
                    .unwrap_or(ModelField::MissingOrNull);
                let stream = fields
                    .get("stream")
                    .and_then(|raw| serde_json::from_str::<OptBoolField>(raw.get()).ok())
                    .and_then(|b| b.0);
                req_is_stream = stream == Some(true);
                let has_stream_options = fields.contains_key("stream_options");
                let has_reasoning_effort = fields.contains_key("reasoning_effort");

                let raw_model: Option<String> = match model_field {
                    ModelField::InvalidType => {
                        return json_error(
                            &req_headers,
                            StatusCode::BAD_REQUEST,
                            "model must be a string",
                        );
                    }
                    ModelField::MissingOrNull => None,
                    ModelField::Valid(s) => Some(s),
                };

                let mut orig_messages_span: Option<(usize, usize)> = None;
                if let Some(&messages_raw) = fields.get("messages") {
                    let raw_str = messages_raw.get();
                    let base_addr = body.as_ptr() as usize;
                    let msg_addr = raw_str.as_ptr() as usize;
                    if msg_addr >= base_addr
                        && msg_addr.saturating_add(raw_str.len())
                            <= base_addr.saturating_add(body.len())
                    {
                        let off = msg_addr - base_addr;
                        orig_messages_span = Some((off, off + raw_str.len()));
                    }
                    match rewrite_messages_vision_cache(&state.vision_cache, raw_str) {
                        Err(missing_keys) => {
                            return vision_cache_miss_response(&req_headers, missing_keys);
                        }
                        Ok(outcome) => {
                            vision_cache_hits = outcome.hits;
                            if let Some(rewritten_str) = outcome.rewritten {
                                if outcome.hits > 0 {
                                    modality = "vision".to_string();
                                }
                                let raw_box = match RawValue::from_string(rewritten_str) {
                                    Ok(r) => r,
                                    Err(err) => {
                                        return json_error(
                                            &req_headers,
                                            StatusCode::INTERNAL_SERVER_ERROR,
                                            format!(
                                                "failed to encode rewritten vision messages: {err}"
                                            ),
                                        );
                                    }
                                };
                                owned_rewritten_messages = Some(raw_box);
                                let raw_ref: &RawValue =
                                    owned_rewritten_messages.as_deref().expect("just set");
                                fields.insert(Cow::Borrowed("messages"), raw_ref);
                            }
                        }
                    }
                }

                let rewritten_cap_hint =
                    match (owned_rewritten_messages.as_deref(), orig_messages_span) {
                        (Some(new_raw), Some((s, e))) => {
                            body.len().saturating_sub(e - s) + new_raw.get().len() + 96
                        }
                        (Some(new_raw), None) => body.len() + new_raw.get().len() + 96,
                        (None, _) => body.len() + 96,
                    };

                // Zero-hot-path-tax Cloud Provider branch BEFORE touching local Splash arbiter.
                // Strictly requires an explicit `<provider_id>/<upstream_model_id>` model string,
                // and yields to any matching local Splash model (including on cold unscanned boot).
                let cloud_candidate = if let Some(ref raw_m) = raw_model {
                    let first = resolve_explicit_cloud_provider(&state, Some(raw_m));
                    if first.is_some() && state.arbiter.current_specs().1.is_empty() {
                        let _ = state.arbiter.refresh_models_async(false).await;
                        resolve_explicit_cloud_provider(&state, Some(raw_m))
                    } else {
                        first
                    }
                } else {
                    None
                };
                match cloud_candidate {
                    Some(CloudDispatchTarget::Disabled { provider_id }) => {
                        return json_error(
                            &req_headers,
                            StatusCode::SERVICE_UNAVAILABLE,
                            format!("cloud provider '{provider_id}' is disabled"),
                        );
                    }
                    Some(CloudDispatchTarget::Enabled {
                        provider_id,
                        base_url,
                        upstream_model,
                    }) => {
                        if upstream_model.is_empty() {
                            return json_error(
                                &req_headers,
                                StatusCode::BAD_REQUEST,
                                format!("missing model name after '{provider_id}/' prefix"),
                            );
                        }
                        if base_url.is_empty() {
                            return json_error(
                                &req_headers,
                                StatusCode::SERVICE_UNAVAILABLE,
                                format!(
                                    "cloud provider '{provider_id}' has no base_url configured"
                                ),
                            );
                        }
                        if modality != "vision"
                            && fields
                                .get("messages")
                                .is_some_and(|raw| probe_messages_has_vision(raw))
                        {
                            modality = "vision".to_string();
                        }
                        let needs_stream_usage = path_only == "/v1/chat/completions"
                            && stream == Some(true)
                            && !has_stream_options;
                        let model_raw = match serde_json::to_string(&upstream_model)
                            .and_then(RawValue::from_string)
                        {
                            Ok(r) => r,
                            Err(err) => {
                                return json_error(
                                    &req_headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("failed to encode cloud provider model: {err}"),
                                );
                            }
                        };
                        match serialize_rewritten_fields(
                            &mut fields,
                            rewritten_cap_hint,
                            Some(model_raw.as_ref()),
                            None,
                            needs_stream_usage,
                        ) {
                            Ok(encoded) => rewritten_body = Some(Bytes::from(encoded)),
                            Err(err) => {
                                return json_error(
                                    &req_headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("failed to encode cloud provider request: {err}"),
                                );
                            }
                        }
                        cloud_dispatch =
                            Some((provider_id, base_url, upstream_model, modality.clone()));
                        model = None;
                    }
                    None => {
                        let requested_model =
                            requested_model_or_default(&state.arbiter, raw_model.as_deref()).await;

                        // Transparent Colab VLM branch BEFORE touching local Splash arbiter (zero hot-path tax)
                        if let Some(ref requested) = requested_model
                            && let Some(upstream_model) = requested.strip_prefix("colab/")
                        {
                            let upstream_model = upstream_model.trim().to_string();
                            if upstream_model.is_empty() {
                                return json_error(
                                    &req_headers,
                                    StatusCode::BAD_REQUEST,
                                    "missing model name after 'colab/' prefix",
                                );
                            }
                            if modality != "vision"
                                && fields
                                    .get("messages")
                                    .is_some_and(|raw| probe_messages_has_vision(raw))
                            {
                                modality = "vision".to_string();
                            }
                            let needs_stream_usage = stream == Some(true) && !has_stream_options;
                            let model_raw = match serde_json::to_string(&upstream_model)
                                .and_then(RawValue::from_string)
                            {
                                Ok(r) => r,
                                Err(err) => {
                                    return json_error(
                                        &req_headers,
                                        StatusCode::BAD_REQUEST,
                                        format!("failed to encode Colab VLM model: {err}"),
                                    );
                                }
                            };
                            match serialize_rewritten_fields(
                                &mut fields,
                                rewritten_cap_hint,
                                Some(model_raw.as_ref()),
                                None,
                                needs_stream_usage,
                            ) {
                                Ok(encoded) => rewritten_body = Some(Bytes::from(encoded)),
                                Err(err) => {
                                    return json_error(
                                        &req_headers,
                                        StatusCode::BAD_REQUEST,
                                        format!("failed to encode Colab VLM request: {err}"),
                                    );
                                }
                            }
                            colab_dispatch = Some((upstream_model, modality.clone()));
                            model = None;
                        } else {
                            let Some(resolved_model) = requested_model else {
                                return json_error(
                                    &req_headers,
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    "no valid Splash models found on disk",
                                );
                            };
                            if let Some(resolved_spec) =
                                state.arbiter.resolve_spec_async(&resolved_model).await
                            {
                                let canonical_model = resolved_spec.model_id.clone();
                                // Only scan `messages` for vision parts on the cold/non-Loaded slow path;
                                // warm `Loaded` hot-path requests skip scanning entirely.
                                if modality != "vision"
                                    && !state.arbiter.is_loaded_cached(&canonical_model)
                                    && fields
                                        .get("messages")
                                        .is_some_and(|raw| probe_messages_has_vision(raw))
                                {
                                    modality = "vision".to_string();
                                }
                                model = Some(canonical_model.clone());

                                let needs_model_rewrite =
                                    raw_model.as_deref() != Some(canonical_model.as_str());
                                let default_reasoning = (path_only == "/v1/chat/completions"
                                    && !has_reasoning_effort)
                                    .then(|| resolved_spec.default_reasoning_effort());
                                let needs_stream_usage = path_only == "/v1/chat/completions"
                                    && stream == Some(true)
                                    && !has_stream_options;

                                if needs_model_rewrite
                                    || default_reasoning.is_some()
                                    || needs_stream_usage
                                {
                                    let owned_model = if needs_model_rewrite {
                                        serde_json::to_string(&canonical_model)
                                            .and_then(RawValue::from_string)
                                            .ok()
                                    } else {
                                        None
                                    };
                                    if let Ok(encoded) = serialize_rewritten_fields(
                                        &mut fields,
                                        rewritten_cap_hint,
                                        owned_model.as_deref(),
                                        default_reasoning,
                                        needs_stream_usage,
                                    ) {
                                        rewritten_body = Some(Bytes::from(encoded));
                                    }
                                } else if let Some(new_msgs) = owned_rewritten_messages.as_deref() {
                                    if let Some((s, e)) = orig_messages_span {
                                        let new_msg_bytes = new_msgs.get().as_bytes();
                                        let mut spliced = Vec::with_capacity(
                                            body.len().saturating_sub(e - s) + new_msg_bytes.len(),
                                        );
                                        spliced.extend_from_slice(&body[..s]);
                                        spliced.extend_from_slice(new_msg_bytes);
                                        spliced.extend_from_slice(&body[e..]);
                                        rewritten_body = Some(Bytes::from(spliced));
                                    } else if let Ok(encoded) = serialize_rewritten_fields(
                                        &mut fields,
                                        rewritten_cap_hint,
                                        None,
                                        None,
                                        false,
                                    ) {
                                        rewritten_body = Some(Bytes::from(encoded));
                                    }
                                }
                            } else if state.colab.matches_unprefixed_vlm_model(&resolved_model) {
                                if modality != "vision"
                                    && fields
                                        .get("messages")
                                        .is_some_and(|raw| probe_messages_has_vision(raw))
                                {
                                    modality = "vision".to_string();
                                }
                                let needs_model_rewrite =
                                    raw_model.as_deref() != Some(resolved_model.as_str());
                                let needs_stream_usage =
                                    stream == Some(true) && !has_stream_options;
                                if needs_model_rewrite || needs_stream_usage {
                                    let owned_model = if needs_model_rewrite {
                                        match serde_json::to_string(&resolved_model)
                                            .and_then(RawValue::from_string)
                                        {
                                            Ok(r) => Some(r),
                                            Err(err) => {
                                                return json_error(
                                                    &req_headers,
                                                    StatusCode::BAD_REQUEST,
                                                    format!(
                                                        "failed to encode Colab VLM model: {err}"
                                                    ),
                                                );
                                            }
                                        }
                                    } else {
                                        None
                                    };
                                    match serialize_rewritten_fields(
                                        &mut fields,
                                        rewritten_cap_hint,
                                        owned_model.as_deref(),
                                        None,
                                        needs_stream_usage,
                                    ) {
                                        Ok(encoded) => rewritten_body = Some(Bytes::from(encoded)),
                                        Err(err) => {
                                            return json_error(
                                                &req_headers,
                                                StatusCode::BAD_REQUEST,
                                                format!(
                                                    "failed to encode Colab VLM request: {err}"
                                                ),
                                            );
                                        }
                                    }
                                } else if let Some(new_msgs) = owned_rewritten_messages.as_deref() {
                                    if let Some((s, e)) = orig_messages_span {
                                        let new_msg_bytes = new_msgs.get().as_bytes();
                                        let mut spliced = Vec::with_capacity(
                                            body.len().saturating_sub(e - s) + new_msg_bytes.len(),
                                        );
                                        spliced.extend_from_slice(&body[..s]);
                                        spliced.extend_from_slice(new_msg_bytes);
                                        spliced.extend_from_slice(&body[e..]);
                                        rewritten_body = Some(Bytes::from(spliced));
                                    } else if let Ok(encoded) = serialize_rewritten_fields(
                                        &mut fields,
                                        rewritten_cap_hint,
                                        None,
                                        None,
                                        false,
                                    ) {
                                        rewritten_body = Some(Bytes::from(encoded));
                                    }
                                }
                                colab_dispatch = Some((resolved_model, modality.clone()));
                                model = None;
                            } else {
                                let (_, available) = state.arbiter.current_specs();
                                return json_error(
                                    &req_headers,
                                    StatusCode::NOT_FOUND,
                                    format!(
                                        "unknown or unavailable model '{resolved_model}'; available models: {}",
                                        available.join(", ")
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            Ok(RawTopLevel::NonObject) => {
                model = state.arbiter.default_model_async().await;
            }
            Err(_) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    "invalid JSON request body",
                );
            }
        }
        if let Some(encoded) = rewritten_body {
            body = encoded;
        }
        if let Some((provider_id, base_url, upstream_model, cloud_modality)) = cloud_dispatch {
            return proxy_to_openai_provider(
                state,
                method,
                upstream_path,
                req_headers,
                body,
                provider_id,
                base_url,
                upstream_model,
                cloud_modality,
                req_is_stream,
                vision_cache_hits,
            )
            .await;
        }
        if let Some((upstream_model, colab_modality)) = colab_dispatch {
            return proxy_to_colab_vlm(
                state,
                method,
                upstream_path,
                req_headers,
                body,
                upstream_model,
                colab_modality,
                req_is_stream,
                vision_cache_hits,
            )
            .await;
        }
    } else {
        model = state.arbiter.default_model_async().await;
    }

    let Some(model_id) = model else {
        return json_error(
            &req_headers,
            StatusCode::SERVICE_UNAVAILABLE,
            "no valid Splash models found on disk",
        );
    };

    // Claim interactive foreground priority immediately before touching Splash so any
    // in-flight background `POST /v1/chat/prefill` is preempted within < 1ms and stays
    // locked out for the entire duration of prompt prefill and SSE token decoding.
    let foreground_guard = state.priority_gate.enter_foreground();

    let req_started = Instant::now();
    let created_at = Utc::now().to_rfc3339();
    let mut spec = match state.arbiter.acquire(&model_id, false).await {
        Ok(s) => s,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Splash lifecycle error for '{model_id}': {err}"),
            );
        }
    };
    let mut inflight_lease = SplashInflightLease::new(Arc::clone(&state.arbiter), model_id.clone());

    let mut upstream_started = Instant::now();
    let mut upstream_resp = None;
    for attempt in 0..2 {
        let url = format!("http://127.0.0.1:{}{}", spec.port, upstream_path);
        let mut req_builder = state
            .arbiter
            .http_client()
            .request(method.clone(), &url)
            .timeout(Duration::from_secs(600));

        for (name, val) in &req_headers {
            if is_hop_by_hop_req_header(name, false) {
                continue;
            }
            req_builder = req_builder.header(name, val);
        }
        if !body.is_empty() {
            req_builder = req_builder.body(body.clone());
        }

        upstream_started = Instant::now();
        match req_builder.send().await {
            Ok(resp) => {
                upstream_resp = Some(resp);
                break;
            }
            Err(err) if attempt == 0 => {
                warn!(model = %model_id, %err, "upstream connection failed; re-checking Splash backend");
                inflight_lease.release_now();
                state.arbiter.invalidate(&model_id);
                match state.arbiter.acquire(&model_id, true).await {
                    Ok(s) => {
                        spec = s;
                        inflight_lease.rearm(model_id.clone());
                    }
                    Err(e) => {
                        return json_error(
                            &req_headers,
                            StatusCode::BAD_GATEWAY,
                            format!("Splash recovery failed for '{model_id}': {e}"),
                        );
                    }
                }
            }
            Err(err) => {
                inflight_lease.release_now();
                return json_error(
                    &req_headers,
                    StatusCode::BAD_GATEWAY,
                    format!("Splash upstream error: {err}"),
                );
            }
        }
    }

    let resp = upstream_resp.expect("loop either broke with Some or returned");
    let is_sse = is_event_stream_content_type(resp.headers());
    let is_stream = req_is_stream || is_sse;
    let queue_load_ms = Some(
        upstream_started
            .saturating_duration_since(req_started)
            .as_millis() as i64,
    );

    let guard = InflightGuard {
        arbiter: Some(Arc::clone(&state.arbiter)),
        colab_vlm_lease: None,
        foreground_guard: Some(foreground_guard),
        ledger: Arc::clone(&state.ledger),
        node: MAC_LOCAL_ID.to_string(),
        model: model_id,
        modality,
        started: req_started,
        upstream_started,
        created_at,
        request_mode: Some(if is_stream { "stream" } else { "non_stream" }.to_string()),
        queue_load_ms,
        ttft_ms: None,
        first_visible_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_tokens: None,
        prompt_ms: None,
        tok_per_sec: None,
        vision_cache_hits,
        status_ok: resp.status().is_success(),
        released: false,
    };
    inflight_lease.disarm();

    build_instrumented_llm_response(resp, guard, &req_headers, is_sse).await
}

const MAX_BUFFERED_NON_SSE_BYTES: usize = 16 * 1024 * 1024;

#[inline]
fn insert_i64_header(
    builder: axum::http::response::Builder,
    name: &'static str,
    val: i64,
) -> axum::http::response::Builder {
    match HeaderValue::from_str(&val.to_string()) {
        Ok(hv) => builder.header(name, hv),
        Err(_) => builder,
    }
}

async fn build_instrumented_llm_response(
    resp: reqwest::Response,
    mut guard: InflightGuard,
    req_headers: &HeaderMap,
    is_sse: bool,
) -> Response {
    let status = resp.status();
    let resp_headers = resp.headers().clone();

    if is_sse {
        let upstream_hdr_ms = guard.upstream_started.elapsed().as_millis() as i64;
        let queue_ms = guard.queue_load_ms.unwrap_or(0);
        let vision_hits = guard.vision_cache_hits;
        let stream = InstrumentedStream::new(resp.bytes_stream(), guard, true);

        let mut builder = Response::builder().status(status);
        for (name, val) in &resp_headers {
            if is_hop_by_hop_resp_header(name) {
                continue;
            }
            builder = builder.header(name, val);
        }
        builder = insert_i64_header(builder, "X-Mira-Upstream-Ms", upstream_hdr_ms);
        builder = insert_i64_header(builder, "X-Mira-Queue-Load-Ms", queue_ms);
        builder = insert_i64_header(builder, "X-Mira-Vision-Cache-Hits", vision_hits as i64);

        let mut final_resp = builder
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        cors_headers(req_headers, final_resp.headers_mut());
        return final_resp;
    }

    if resp
        .content_length()
        .is_some_and(|len| len > MAX_BUFFERED_NON_SSE_BYTES as u64)
    {
        let queue_ms = guard.queue_load_ms.unwrap_or(0);
        let vision_hits = guard.vision_cache_hits;
        let stream = InstrumentedStream::new(resp.bytes_stream(), guard, false);
        let mut builder = Response::builder().status(status);
        for (name, val) in &resp_headers {
            if is_hop_by_hop_resp_header(name) {
                continue;
            }
            builder = builder.header(name, val);
        }
        builder = insert_i64_header(builder, "X-Mira-Queue-Load-Ms", queue_ms);
        builder = insert_i64_header(builder, "X-Mira-Vision-Cache-Hits", vision_hits as i64);
        let mut final_resp = builder
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        cors_headers(req_headers, final_resp.headers_mut());
        return final_resp;
    }

    let init_cap = resp
        .content_length()
        .map(|n| (n as usize).min(MAX_BUFFERED_NON_SSE_BYTES))
        .unwrap_or(4096);
    let mut buf = Vec::with_capacity(init_cap);
    let mut byte_stream = resp.bytes_stream();
    let mut overflow_chunk: Option<Bytes> = None;

    while let Some(item) = byte_stream.next().await {
        match item {
            Ok(chunk) => {
                if buf.len().saturating_add(chunk.len()) > MAX_BUFFERED_NON_SSE_BYTES {
                    overflow_chunk = Some(chunk);
                    break;
                }
                buf.extend_from_slice(&chunk);
            }
            Err(err) => {
                guard.status_ok = false;
                guard.finish();
                return json_error(
                    req_headers,
                    StatusCode::BAD_GATEWAY,
                    format!("upstream body read error: {err}"),
                );
            }
        }
    }

    if let Some(extra) = overflow_chunk {
        let prefix = Bytes::from(buf);
        let chained = futures_util::stream::iter([Ok(prefix), Ok(extra)]).chain(byte_stream);
        let queue_ms = guard.queue_load_ms.unwrap_or(0);
        let vision_hits = guard.vision_cache_hits;
        let stream = InstrumentedStream::new(chained, guard, false);
        let mut builder = Response::builder().status(status);
        for (name, val) in &resp_headers {
            if is_hop_by_hop_resp_header(name) {
                continue;
            }
            builder = builder.header(name, val);
        }
        builder = insert_i64_header(builder, "X-Mira-Queue-Load-Ms", queue_ms);
        builder = insert_i64_header(builder, "X-Mira-Vision-Cache-Hits", vision_hits as i64);
        let mut final_resp = builder
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        cors_headers(req_headers, final_resp.headers_mut());
        return final_resp;
    }

    let total_upstream_ms = guard.upstream_started.elapsed().as_millis() as i64;
    if let Ok(text) = std::str::from_utf8(&buf) {
        extract_usage_from_tail(text, &mut guard);
    }
    let header_ttft_ms = guard
        .prompt_ms
        .map(|p| p.round() as i64)
        .unwrap_or(total_upstream_ms);
    let queue_ms = guard.queue_load_ms.unwrap_or(0);
    let vision_hits = guard.vision_cache_hits;
    let cached_tokens = guard.cached_tokens;
    guard.finish();

    let mut builder = Response::builder().status(status);
    for (name, val) in &resp_headers {
        if is_hop_by_hop_resp_header(name) {
            continue;
        }
        builder = builder.header(name, val);
    }
    builder = insert_i64_header(builder, "X-Mira-Upstream-Ms", total_upstream_ms);
    builder = insert_i64_header(builder, "X-Mira-TTFT-Ms", header_ttft_ms);
    builder = insert_i64_header(builder, "X-Mira-Vision-Cache-Hits", vision_hits as i64);
    builder = insert_i64_header(builder, "X-Mira-Queue-Load-Ms", queue_ms);
    if let Some(ct) = cached_tokens {
        builder = insert_i64_header(builder, "X-Mira-Cached-Tokens", ct);
    }

    let mut final_resp = builder
        .body(Body::from(buf))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    cors_headers(req_headers, final_resp.headers_mut());
    final_resp
}

#[allow(clippy::too_many_arguments)]
async fn proxy_to_colab_vlm(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    body: Bytes,
    upstream_model: String,
    modality: String,
    req_is_stream: bool,
    vision_cache_hits: usize,
) -> Response {
    let base = match state.colab.base_url() {
        Ok(b) => b,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                err.to_string(),
            );
        }
    };

    let req_started = Instant::now();
    let created_at = Utc::now().to_rfc3339();
    let (colab_node_id, vlm_lease) = match state.colab.acquire_vlm_lease().await {
        Ok(pair) => pair,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Colab VLM auto-wake/load failed: {err}"),
            );
        }
    };

    let url = format!("{base}{upstream_path}");
    let mut req_builder = state
        .colab
        .http_client()
        .request(method, &url)
        .timeout(Duration::from_secs(900));

    for (name, val) in &req_headers {
        if is_hop_by_hop_req_header(name, true)
            || name.as_str().eq_ignore_ascii_case("accept-encoding")
        {
            continue;
        }
        req_builder = req_builder.header(name, val);
    }
    req_builder = req_builder
        .header(header::CONTENT_TYPE, "application/json")
        .body(body);

    let upstream_started = Instant::now();
    let resp = match req_builder.send().await {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::BAD_GATEWAY,
                format!("Colab VLM upstream error: {err}"),
            );
        }
    };

    let is_sse = is_event_stream_content_type(resp.headers());
    let is_stream = req_is_stream || is_sse;
    let queue_load_ms = Some(
        upstream_started
            .saturating_duration_since(req_started)
            .as_millis() as i64,
    );

    let guard = InflightGuard {
        arbiter: None,
        colab_vlm_lease: Some(vlm_lease),
        foreground_guard: None,
        ledger: Arc::clone(&state.ledger),
        node: colab_node_id,
        model: format!("colab/{upstream_model}"),
        modality,
        started: req_started,
        upstream_started,
        created_at,
        request_mode: Some(if is_stream { "stream" } else { "non_stream" }.to_string()),
        queue_load_ms,
        ttft_ms: None,
        first_visible_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_tokens: None,
        prompt_ms: None,
        tok_per_sec: None,
        vision_cache_hits,
        status_ok: resp.status().is_success(),
        released: false,
    };

    build_instrumented_llm_response(resp, guard, &req_headers, is_sse).await
}

#[allow(clippy::too_many_arguments)]
async fn proxy_to_openai_provider(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    body: Bytes,
    provider_id: String,
    base_url: String,
    upstream_model: String,
    modality: String,
    req_is_stream: bool,
    vision_cache_hits: usize,
) -> Response {
    // 0-disk-I/O secret lookup from in-memory SecretsStore
    let secret = state.secrets().get(&provider_id);
    if secret.is_none() {
        let preset_key = state
            .cloud_providers()
            .get(&provider_id)
            .and_then(|m| m.preset)
            .unwrap_or_else(|| infer_cloud_preset(&provider_id, Some(&base_url)).to_string());
        let requires_key = lookup_cloud_preset(&preset_key).is_some_and(|p| p.requires_api_key);
        if requires_key {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("API key not configured for cloud provider '{provider_id}'"),
            );
        }
    }

    let req_started = Instant::now();
    let created_at = Utc::now().to_rfc3339();
    let url = resolve_openai_endpoint_url(&base_url, &upstream_path);
    let mut req_builder = shared_openai_provider_client(&base_url)
        .request(method, &url)
        .timeout(Duration::from_secs(600));

    for (name, val) in &req_headers {
        if is_hop_by_hop_req_header(name, true)
            || name.as_str().eq_ignore_ascii_case("accept-encoding")
        {
            continue;
        }
        req_builder = req_builder.header(name, val);
    }
    if let Some(ref api_key) = secret {
        req_builder = req_builder.bearer_auth(api_key);
    }
    req_builder = req_builder
        .header(header::CONTENT_TYPE, "application/json")
        .body(body);

    let upstream_started = Instant::now();
    let resp = match req_builder.send().await {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::BAD_GATEWAY,
                format!("cloud provider '{provider_id}' upstream error: {err}"),
            );
        }
    };

    let is_sse = is_event_stream_content_type(resp.headers());
    let is_stream = req_is_stream || is_sse;
    let queue_load_ms = Some(
        upstream_started
            .saturating_duration_since(req_started)
            .as_millis() as i64,
    );

    let guard = InflightGuard {
        arbiter: None,
        colab_vlm_lease: None,
        foreground_guard: None,
        ledger: Arc::clone(&state.ledger),
        node: provider_id.clone(),
        model: format!("{provider_id}/{upstream_model}"),
        modality,
        started: req_started,
        upstream_started,
        created_at,
        request_mode: Some(if is_stream { "stream" } else { "non_stream" }.to_string()),
        queue_load_ms,
        ttft_ms: None,
        first_visible_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_tokens: None,
        prompt_ms: None,
        tok_per_sec: None,
        vision_cache_hits,
        status_ok: resp.status().is_success(),
        released: false,
    };

    build_instrumented_llm_response(resp, guard, &req_headers, is_sse).await
}

/// Opportunistic, foreground-preemptible background Prefix KV-Cache warmup (`POST /v1/chat/prefill`).
///
/// Reuses `/v1/chat/completions` payloads (including `cache://<sha256>` vision expansion), forces
/// `max_tokens=1, stream=false, temperature=0.0` while keeping prompt-template prefixes (`messages`,
/// `tools`, `reasoning_effort`) byte-aligned with foreground calls, strictly caps background
/// concurrency to 1, skips unloaded/remote models without cold-starting or evicting, and drops the
/// upstream Splash connection immediately (`< 5ms`) whenever interactive traffic arrives or a
/// newer prefill supersedes the same `X-Mira-Session-Id`.
pub(crate) async fn v1_chat_prefill(
    State(state): State<Arc<AppState>>,
    method: Method,
    req_headers: HeaderMap,
    body: Bytes,
) -> Response {
    if method != Method::POST {
        return MiraError::method_not_allowed(format!(
            "method {method} not allowed for '/v1/chat/prefill'; use POST"
        ))
        .into_response_with_cors(&req_headers);
    }

    if body.is_empty() {
        return json_error(
            &req_headers,
            StatusCode::BAD_REQUEST,
            "prefill request body must be a JSON object",
        );
    }

    // (a) Validate top-level JSON object & `model` field and resolve `canonical_model`
    //     without borrowing `body` across `.await` or expanding `cache://` prematurely.
    let raw_model: Option<String> = match serde_json::from_slice::<RawTopLevel<'_>>(&body) {
        Ok(RawTopLevel::Object(fields)) => {
            let model_field = fields
                .get("model")
                .map(|raw| {
                    serde_json::from_str::<ModelField>(raw.get()).unwrap_or(ModelField::InvalidType)
                })
                .unwrap_or(ModelField::MissingOrNull);
            match model_field {
                ModelField::InvalidType => {
                    return json_error(
                        &req_headers,
                        StatusCode::BAD_REQUEST,
                        "model must be a string",
                    );
                }
                ModelField::MissingOrNull => None,
                ModelField::Valid(s) => Some(s),
            }
        }
        Ok(RawTopLevel::NonObject) => {
            return json_error(
                &req_headers,
                StatusCode::BAD_REQUEST,
                "prefill request body must be a JSON object",
            );
        }
        Err(_) => {
            return json_error(
                &req_headers,
                StatusCode::BAD_REQUEST,
                "invalid JSON request body",
            );
        }
    };

    if resolve_explicit_cloud_provider(&state, raw_model.as_deref()).is_some() {
        return prefill_skipped_response(&req_headers, PrefillSkipReason::RemoteModelUnsupported);
    }
    let requested_model = requested_model_or_default(&state.arbiter, raw_model.as_deref()).await;
    if requested_model
        .as_deref()
        .is_some_and(|m| m.starts_with("colab/"))
    {
        return prefill_skipped_response(&req_headers, PrefillSkipReason::RemoteModelUnsupported);
    }
    let Some(resolved_model) = requested_model else {
        return json_error(
            &req_headers,
            StatusCode::SERVICE_UNAVAILABLE,
            "no valid Splash models found on disk",
        );
    };

    let Some(resolved_spec) = state.arbiter.resolve_spec_async(&resolved_model).await else {
        if state.colab.matches_unprefixed_vlm_model(&resolved_model) {
            return prefill_skipped_response(
                &req_headers,
                PrefillSkipReason::RemoteModelUnsupported,
            );
        }
        let (_, available) = state.arbiter.current_specs();
        return json_error(
            &req_headers,
            StatusCode::NOT_FOUND,
            format!(
                "unknown or unavailable model '{resolved_model}'; available models: {}",
                available.join(", ")
            ),
        );
    };
    let default_reasoning_effort = resolved_spec.default_reasoning_effort();
    let canonical_model = resolved_spec.model_id;

    // (b) Check residency BEFORE expanding `cache://`.
    if !state.arbiter.is_loaded_cached(&canonical_model) {
        return prefill_skipped_response(&req_headers, PrefillSkipReason::ModelNotLoaded);
    }

    // (c) Fast foreground check + acquire prefill slot BEFORE expanding `cache://`.
    if state.priority_gate.interactive_inflight() > 0 {
        return prefill_skipped_response(&req_headers, PrefillSkipReason::ForegroundBusy);
    }
    let session_id = extract_session_id(&req_headers);
    let permit = match state.priority_gate.try_acquire_prefill(session_id).await {
        PrefillAcquireOutcome::Acquired(p) => p,
        PrefillAcquireOutcome::Skipped(reason) => {
            return prefill_skipped_response(&req_headers, reason);
        }
        PrefillAcquireOutcome::Cancelled(reason) => {
            return prefill_cancelled_response(&req_headers, reason, 0);
        }
    };

    // (d) Re-check hot residency after acquiring slot so background prefill never cold-loads.
    if !state.arbiter.is_loaded_cached(&canonical_model) {
        return prefill_skipped_response(&req_headers, PrefillSkipReason::ModelNotLoaded);
    }

    // (e) Expand `cache://` via `rewrite_messages_vision_cache` and build upstream body.
    let (vision_cache_hits, upstream_body) = {
        let RawTopLevel::Object(mut fields) = serde_json::from_slice::<RawTopLevel<'_>>(&body)
            .expect("already validated JSON object")
        else {
            unreachable!("prefill body already validated as JSON object");
        };
        let has_reasoning_effort = fields.contains_key("reasoning_effort");
        let mut vision_cache_hits: usize = 0;
        let mut owned_rewritten_messages: Option<Box<RawValue>> = None;
        let mut orig_messages_span: Option<(usize, usize)> = None;
        if let Some(&messages_raw) = fields.get("messages") {
            let raw_str = messages_raw.get();
            let base_addr = body.as_ptr() as usize;
            let msg_addr = raw_str.as_ptr() as usize;
            if msg_addr >= base_addr
                && msg_addr.saturating_add(raw_str.len()) <= base_addr.saturating_add(body.len())
            {
                let off = msg_addr - base_addr;
                orig_messages_span = Some((off, off + raw_str.len()));
            }
            match rewrite_messages_vision_cache(&state.vision_cache, raw_str) {
                Err(missing_keys) => {
                    return vision_cache_miss_response(&req_headers, missing_keys);
                }
                Ok(outcome) => {
                    vision_cache_hits = outcome.hits;
                    if let Some(rewritten_str) = outcome.rewritten {
                        let raw_box = match RawValue::from_string(rewritten_str) {
                            Ok(r) => r,
                            Err(err) => {
                                return json_error(
                                    &req_headers,
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("failed to encode rewritten vision messages: {err}"),
                                );
                            }
                        };
                        owned_rewritten_messages = Some(raw_box);
                        let raw_ref: &RawValue =
                            owned_rewritten_messages.as_deref().expect("just set");
                        fields.insert(Cow::Borrowed("messages"), raw_ref);
                    }
                }
            }
        }

        let rewritten_cap_hint = match (owned_rewritten_messages.as_deref(), orig_messages_span) {
            (Some(new_raw), Some((s, e))) => {
                body.len().saturating_sub(e - s) + new_raw.get().len() + 128
            }
            (Some(new_raw), None) => body.len() + new_raw.get().len() + 128,
            (None, _) => body.len() + 128,
        };

        let needs_model_rewrite = raw_model.as_deref() != Some(canonical_model.as_str());
        let encoded = match build_prefill_upstream_body(
            &mut fields,
            &canonical_model,
            needs_model_rewrite,
            has_reasoning_effort,
            default_reasoning_effort,
            rewritten_cap_hint,
        ) {
            Ok(b) => Bytes::from(b),
            Err(err) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    format!("failed to encode prefill request: {err}"),
                );
            }
        };
        (vision_cache_hits, encoded)
    };

    let started = Instant::now();
    let spec = tokio::select! {
        biased;
        () = permit.cancel_signal().cancelled() => {
            let reason = permit
                .cancel_reason()
                .unwrap_or(PrefillCancelReason::PreemptedByForeground);
            return prefill_cancelled_response(
                &req_headers,
                reason,
                started.elapsed().as_millis() as u64,
            );
        }
        res = state.arbiter.acquire(&canonical_model, false) => match res {
            Ok(s) => s,
            Err(err) => {
                return json_error(
                    &req_headers,
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Splash lifecycle error for '{canonical_model}': {err}"),
                );
            }
        }
    };
    let _inflight_lease =
        SplashInflightLease::new(Arc::clone(&state.arbiter), canonical_model.clone());

    let url = format!("http://127.0.0.1:{}/v1/chat/completions", spec.port);
    let mut req_builder = state
        .arbiter
        .http_client()
        .post(&url)
        .timeout(Duration::from_secs(60));
    for (name, val) in &req_headers {
        if is_hop_by_hop_req_header(name, true)
            || name.as_str().eq_ignore_ascii_case("accept-encoding")
        {
            continue;
        }
        req_builder = req_builder.header(name, val);
    }
    req_builder = req_builder
        .header(header::CONTENT_TYPE, "application/json")
        .body(upstream_body);

    let upstream_fut = async {
        let resp = req_builder.send().await?;
        let status = resp.status();
        let bytes = resp.bytes().await?;
        Ok::<(StatusCode, Bytes), reqwest::Error>((status, bytes))
    };

    let upstream_res = tokio::select! {
        biased;
        () = permit.cancel_signal().cancelled() => {
            let reason = permit
                .cancel_reason()
                .unwrap_or(PrefillCancelReason::PreemptedByForeground);
            return prefill_cancelled_response(
                &req_headers,
                reason,
                started.elapsed().as_millis() as u64,
            );
        }
        res = upstream_fut => res,
    };

    let prefill_ms = started.elapsed().as_millis() as u64;
    match upstream_res {
        Ok((status, bytes)) if status.is_success() => {
            let (prompt_tokens, cached_tokens) = extract_prefill_usage_metrics(&bytes);
            prefill_ok_response(
                &req_headers,
                prefill_ms,
                prompt_tokens,
                cached_tokens,
                vision_cache_hits,
            )
        }
        Ok((status, bytes)) => {
            let snippet = String::from_utf8_lossy(&bytes);
            let msg = snippet.trim();
            json_error(
                &req_headers,
                status,
                if msg.is_empty() {
                    format!("Splash prefill failed with HTTP {}", status.as_u16())
                } else {
                    format!("Splash prefill failed: {msg}")
                },
            )
        }
        Err(err) => json_error(
            &req_headers,
            StatusCode::BAD_GATEWAY,
            format!("Splash prefill upstream error: {err}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::RwLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::routing::{get, post};
    use futures_util::StreamExt;
    use tokio::sync::{Notify, mpsc};

    use super::*;
    use crate::catalog::CatalogStore;
    use crate::colab::ColabClient;
    use crate::config::{MiraConfig, expand_tilde};
    use crate::discovery::ModelSpec;
    use crate::jobs::JobRegistry;
    use crate::mac_mlx::MacMlxRunner;
    use crate::telemetry::TelemetryHub;
    use crate::voice::VoiceManager;
    use crate::wsl::WslRunner;

    fn make_proxy_test_state(dir: &std::path::Path) -> Arc<AppState> {
        std::fs::create_dir_all(dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();
        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.llm.max_hot = 2;

        let outputs_dir = expand_tilde(&cfg.storage.outputs_dir);
        let _ = std::fs::create_dir_all(&outputs_dir);
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let live_config = Arc::new(RwLock::new(cfg));
        let telemetry = TelemetryHub::new(Arc::clone(&arbiter), Arc::clone(&ledger), false, false);
        let jobs = JobRegistry::new();
        let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let mac_mlx = MacMlxRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&arbiter),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );
        let colab = ColabClient::new(
            Arc::clone(&live_config),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            outputs_dir.clone(),
        );
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
        let secrets = crate::secrets::SecretsStore::load_or_empty_for_config(&cfg_path);
        let cloud_models = crate::nodes::CloudProviderStore::load_or_empty_for_config(&cfg_path);
        Arc::new(AppState {
            config_path: cfg_path,
            config: live_config,
            config_write_lock: Arc::new(tokio::sync::Mutex::new(())),
            session_token: AppState::new_session_token(),
            outputs_dir,
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
            catalog,
            secrets,
            cloud_models,
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            fetch_inflight: Arc::new(parking_lot::Mutex::new(std::collections::HashSet::new())),
            vision_cache: Arc::new(crate::gateway::VisionByteCache::default()),
            priority_gate: Arc::new(crate::gateway::InteractivePriorityGate::new()),
        })
    }

    fn seed_model(arbiter: &Arbiter, model_id: &str, port: u16, state: ResidencyState) {
        let spec = ModelSpec {
            model_id: model_id.to_string(),
            port,
            service: model_id.replace('/', "_"),
            family: "Qwen4-35B-A3B".to_string(),
            model_dir: PathBuf::from("/models/test").to_string_lossy().into_owned(),
            draft_dir: None,
            max_memory: "32G".to_string(),
            extra_args: Vec::new(),
            weight_key: "/models/test/w.safetensors".to_string(),
            ..Default::default()
        };
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec);
        arbiter.set_test_catalog(specs, vec![model_id.to_string()]);
        arbiter.set_test_model_state(model_id, state);
    }

    #[tokio::test]
    async fn concurrent_chat_and_prefill_misses_yield_and_share_one_scan() {
        let dir = std::env::temp_dir().join(format!("mira-proxy-miss-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);
        state.arbiter.set_test_scan_delay_ms(20);
        for (request, expected) in [
            (r#"{"model":"unknown"}"#, StatusCode::NOT_FOUND),
            (r#"{"model":"auto"}"#, StatusCode::SERVICE_UNAVAILABLE),
        ] {
            state.arbiter.set_test_last_scan(None);
            state.arbiter.reset_test_scan_count();
            let body = Bytes::from_static(request.as_bytes());
            let chat = v1_chat_alias(
                State(Arc::clone(&state)),
                Method::POST,
                HeaderMap::new(),
                body.clone(),
            );
            let prefill = v1_chat_prefill(
                State(Arc::clone(&state)),
                Method::POST,
                HeaderMap::new(),
                body,
            );
            tokio::pin!(chat, prefill);
            // Both requests must yield to other work on this single-threaded runtime.
            assert!(futures_util::poll!(&mut chat).is_pending());
            assert!(futures_util::poll!(&mut prefill).is_pending());
            let (chat, prefill) = tokio::join!(chat, prefill);
            assert_eq!(chat.status(), expected);
            assert_eq!(prefill.status(), expected);
            assert_eq!(state.arbiter.test_scan_count(), 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn proxy_future_drop_while_awaiting_headers_releases_inflight() {
        let dir = std::env::temp_dir().join(format!("mira-proxy-hdr-drop-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        let req_arrived = Arc::new(Notify::new());
        let hold_gate = Arc::new(Notify::new());
        let req_arrived_srv = Arc::clone(&req_arrived);
        let hold_gate_srv = Arc::clone(&hold_gate);

        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let arrived = Arc::clone(&req_arrived_srv);
                let gate = Arc::clone(&hold_gate_srv);
                async move {
                    arrived.notify_one();
                    gate.notified().await;
                    axum::Json(serde_json::json!({ "choices": [] }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let model_id = "test/header-drop";
        seed_model(&state.arbiter, model_id, port, ResidencyState::Loaded);

        let state_task = Arc::clone(&state);
        let body = Bytes::from(
            serde_json::json!({
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        );
        let handle = tokio::spawn(async move {
            proxy_to_splash(
                state_task,
                Method::POST,
                "/v1/chat/completions".to_string(),
                HeaderMap::new(),
                body,
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), req_arrived.notified())
            .await
            .expect("upstream should receive request");
        assert_eq!(state.arbiter.test_inflight_count(model_id), 1);

        // Drop the proxy_to_splash future before upstream sends response headers.
        handle.abort();
        let _ = handle.await;

        assert_eq!(
            state.arbiter.test_inflight_count(model_id),
            0,
            "SplashInflightLease must release inflight when proxy future is dropped mid-header-wait"
        );

        hold_gate.notify_waiters();
        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn proxy_mid_stream_drop_releases_inflight_and_records_cancelled() {
        let dir = std::env::temp_dir().join(format!("mira-proxy-sse-drop-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        let hold_gate = Arc::new(Notify::new());
        let hold_gate_srv = Arc::clone(&hold_gate);
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let gate = Arc::clone(&hold_gate_srv);
                async move {
                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
                            )))
                            .await;
                        gate.notified().await;
                        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                    });
                    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let model_id = "test/sse-cancel";
        seed_model(&state.arbiter, model_id, port, ResidencyState::Loaded);

        let body = Bytes::from(
            serde_json::json!({
                "model": model_id,
                "messages": [{"role": "user", "content": "stream"}],
                "stream": true
            })
            .to_string(),
        );
        let resp = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            body,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(state.arbiter.test_inflight_count(model_id), 1);

        // Read the first SSE chunk, then simulate client disconnect before EOF.
        let mut data_stream = resp.into_body().into_data_stream();
        let first = data_stream
            .next()
            .await
            .expect("expected first chunk")
            .unwrap();
        assert!(!first.is_empty());
        assert_eq!(state.arbiter.test_inflight_count(model_id), 1);
        drop(data_stream);

        assert_eq!(
            state.arbiter.test_inflight_count(model_id),
            0,
            "inflight must return to 0 on mid-stream client disconnect"
        );

        tokio::time::sleep(Duration::from_millis(80)).await;
        let jobs = state.ledger.list_jobs_async(10, None).await.unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(
            jobs[0].status, "cancelled",
            "aborted 200 SSE stream before EOF must be recorded as cancelled, not succeeded"
        );

        hold_gate.notify_waiters();
        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn proxy_complete_sse_and_non_sse_record_succeeded() {
        let dir = std::env::temp_dir().join(format!("mira-proxy-ok-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(|body: Bytes| async move {
                let is_stream = serde_json::from_slice::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v.get("stream").and_then(|s| s.as_bool()))
                    .unwrap_or(false);
                if is_stream {
                    let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                        Ok(Bytes::from_static(
                            b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                        )),
                        Ok(Bytes::from_static(b"data: [DONE]\n\n")),
                    ];
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(futures_util::stream::iter(chunks)))
                        .unwrap()
                } else {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::json!({
                                "choices": [{"message": {"content": "hello"}}],
                                "usage": {"prompt_tokens": 5, "completion_tokens": 2}
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let model_id = "test/complete-ok";
        seed_model(&state.arbiter, model_id, port, ResidencyState::Loaded);

        // Even an expired catalog must not trigger disk discovery on warm requests.
        state.arbiter.set_test_last_scan(None);
        state.arbiter.reset_test_scan_count();
        for is_stream in [true, false] {
            let body = Bytes::from(
                serde_json::json!({
                    "model": if is_stream { model_id } else { "default" },
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": is_stream
                })
                .to_string(),
            );
            let resp = proxy_to_splash(
                Arc::clone(&state),
                Method::POST,
                "/v1/chat/completions".to_string(),
                HeaderMap::new(),
                body,
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let collected = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .unwrap();
            assert!(!collected.is_empty());
            assert_eq!(state.arbiter.test_inflight_count(model_id), 0);
        }

        assert_eq!(state.arbiter.test_scan_count(), 0);
        tokio::time::sleep(Duration::from_millis(80)).await;
        let jobs = state.ledger.list_jobs_async(10, None).await.unwrap();
        assert_eq!(jobs.len(), 2);
        assert!(jobs.iter().all(|j| j.status == "succeeded"));

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn concurrent_retry_and_stream_preserve_inflight_balance_and_prevent_eviction() {
        let dir = std::env::temp_dir().join(format!("mira-proxy-retry-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        // Bind a mock server that serves `/status` ready=true and handles both streaming
        // and non-streaming chat requests, plus a separate listener we close immediately to
        // force an attempt-0 connection error on request A while request B is already streaming.
        let stream_started = Arc::new(Notify::new());
        let stream_gate = Arc::new(Notify::new());
        let stream_started_srv = Arc::clone(&stream_started);
        let stream_gate_srv = Arc::clone(&stream_gate);
        let req_count = Arc::new(AtomicUsize::new(0));
        let req_count_srv = Arc::clone(&req_count);

        let app = axum::Router::new()
            .route(
                "/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "ready": true,
                        "weights": { "released": false, "restoring": false },
                        "http": { "requests": { "active": 0 } }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |body: Bytes| {
                    let started = Arc::clone(&stream_started_srv);
                    let gate = Arc::clone(&stream_gate_srv);
                    let count = Arc::clone(&req_count_srv);
                    async move {
                        count.fetch_add(1, Ordering::SeqCst);
                        let is_stream = serde_json::from_slice::<serde_json::Value>(&body)
                            .ok()
                            .and_then(|v| v.get("stream").and_then(|s| s.as_bool()))
                            .unwrap_or(false);
                        if is_stream {
                            let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                            tokio::spawn(async move {
                                let _ = tx
                                    .send(Ok(Bytes::from_static(
                                        b"data: {\"choices\":[{\"delta\":{\"content\":\"B\"}}]}\n\n",
                                    )))
                                    .await;
                                started.notify_one();
                                gate.notified().await;
                                let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                            });
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_TYPE, "text/event-stream")
                                .body(Body::from_stream(
                                    tokio_stream::wrappers::ReceiverStream::new(rx),
                                ))
                                .unwrap()
                        } else {
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(
                                    serde_json::json!({"choices":[{"message":{"content":"A"}}]})
                                        .to_string(),
                                ))
                                .unwrap()
                        }
                    }
                }),
            );

        let good_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let good_port = good_listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(good_listener, app).await;
        });

        // Allocate an ephemeral dead port so attempt 0 fails immediately with ECONNREFUSED.
        let dead_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_port = dead_listener.local_addr().unwrap().port();
        drop(dead_listener);

        let model_id = "test/concurrent-retry";
        seed_model(&state.arbiter, model_id, good_port, ResidencyState::Loaded);

        // Start request B streaming on the live Splash port.
        let req_b = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "B"}],
                    "stream": true
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(req_b.status(), StatusCode::OK);
        let mut b_stream = req_b.into_body().into_data_stream();
        let first_b = b_stream.next().await.unwrap().unwrap();
        assert!(!first_b.is_empty());
        tokio::time::timeout(Duration::from_secs(5), stream_started.notified())
            .await
            .expect("stream B should be active");
        assert_eq!(state.arbiter.test_inflight_count(model_id), 1);

        // While B is in-flight, manual_release MUST be rejected (zero eviction while in-flight).
        assert!(state.arbiter.manual_release(model_id).await.is_err());

        // Simulate stale port on attempt 0 while the next forced refresh recovers `good_port`,
        // exercising release_now -> invalidate -> acquire(true) -> rearm -> attempt 1 success
        // concurrently while stream B is in flight!
        seed_model(&state.arbiter, model_id, dead_port, ResidencyState::Loaded);
        let recovered_spec = ModelSpec {
            model_id: model_id.to_string(),
            port: good_port,
            service: model_id.replace('/', "_"),
            family: "Qwen4-35B-A3B".to_string(),
            model_dir: PathBuf::from("/models/test").to_string_lossy().into_owned(),
            draft_dir: None,
            max_memory: "32G".to_string(),
            extra_args: Vec::new(),
            weight_key: "/models/test/w.safetensors".to_string(),
            ..Default::default()
        };
        let mut recovered_specs = BTreeMap::new();
        recovered_specs.insert(recovered_spec.model_id.clone(), recovered_spec);
        state
            .arbiter
            .set_test_catalog_deferred(recovered_specs, vec![model_id.to_string()]);

        let req_a = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "A"}],
                    "stream": false
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(
            req_a.status(),
            StatusCode::OK,
            "attempt-0 connection error should recover via retry acquire and succeed on attempt 1"
        );
        let _ = axum::body::to_bytes(req_a.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(state.arbiter.test_inflight_count(model_id), 1);

        // Now test attempt-0 failure -> retry failure on a dead port while B is still streaming:
        // attempt 0 fails, lease releases & invalidates, retry fails, and inflight count MUST
        // stay strictly at 1 (B's slot) without leaking or underflowing!
        seed_model(&state.arbiter, model_id, dead_port, ResidencyState::Loaded);
        let req_c = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "C"}],
                    "stream": false
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(req_c.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            state.arbiter.test_inflight_count(model_id),
            1,
            "failed attempt-0 retry must neither leak nor double-release B's in-flight slot"
        );

        // Finish stream B and assert inflight returns strictly to 0.
        stream_gate.notify_waiters();
        while let Some(chunk) = b_stream.next().await {
            assert!(chunk.is_ok());
        }
        drop(b_stream);
        assert_eq!(state.arbiter.test_inflight_count(model_id), 0);
        assert!(req_count.load(Ordering::SeqCst) >= 2);

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_tool_calls_does_not_trigger_ttft_and_reasoning_splits_from_visible() {
        assert!(!sse_line_has_content_delta(
            r#"data: {"choices":[{"delta":{"role":"assistant","content":"","tool_calls":[]}}]}"#
        ));
        assert!(!sse_line_has_content_delta(
            r#"data: {"choices":[{"delta":{"tool_calls":null}}]}"#
        ));

        let non_empty_tc = probe_sse_line_delta(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1","function":{"name":"get_weather"}}]}}]}"#,
        );
        assert!(non_empty_tc.has_effective);
        assert!(!non_empty_tc.has_visible);

        let reasoning =
            probe_sse_line_delta(r#"data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}"#);
        assert!(reasoning.has_effective);
        assert!(!reasoning.has_visible);

        let visible_content =
            probe_sse_line_delta(r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#);
        assert!(visible_content.has_effective);
        assert!(visible_content.has_visible);

        let visible_text = probe_sse_line_delta(r#"data: {"choices":[{"text":"World"}]}"#);
        assert!(visible_text.has_effective);
        assert!(visible_text.has_visible);
    }

    #[tokio::test]
    async fn mac_and_colab_proxy_record_symmetric_split_latency_and_request_mode() {
        let dir = std::env::temp_dir().join(format!("mira-split-lat-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        // Mock Mac Splash server: SSE stream with empty tool_calls -> reasoning -> delay -> visible content,
        // plus non-stream JSON response.
        let mac_app = axum::Router::new().route(
            "/v1/chat/completions",
            post(|body: Bytes| async move {
                let is_stream = serde_json::from_slice::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v.get("stream").and_then(|s| s.as_bool()))
                    .unwrap_or(false);
                if is_stream {
                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(8);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[]}}]}\n\n",
                            )))
                            .await;
                        tokio::time::sleep(Duration::from_millis(35)).await;
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n\n",
                            )))
                            .await;
                        tokio::time::sleep(Duration::from_millis(45)).await;
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"content\":\"visible\"}}]}\n\n",
                            )))
                            .await;
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20}}\n\n",
                            )))
                            .await;
                        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(
                            tokio_stream::wrappers::ReceiverStream::new(rx),
                        ))
                        .unwrap()
                } else {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::json!({
                                "choices": [{"message": {"content": "sync"}}],
                                "usage": {"prompt_tokens": 5, "completion_tokens": 3}
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let mac_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mac_port = mac_listener.local_addr().unwrap().port();
        let mac_srv = tokio::spawn(async move {
            let _ = axum::serve(mac_listener, mac_app).await;
        });
        let model_id = "test/split-mac";
        seed_model(&state.arbiter, model_id, mac_port, ResidencyState::Loaded);

        // Mock Colab VLM gate with 50ms /_gate/status delay (simulating queue/load wait before upstream HTTP)
        let colab_app = axum::Router::new()
            .route(
                "/_gate/status",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    axum::Json(serde_json::json!({
                        "state": "ready",
                        "accelerator": "G4",
                        "vlm": { "model": "vlm-split", "context": 8192, "state": "ready" }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(8);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"content\":\"colab-hi\"}}]}\n\n",
                            )))
                            .await;
                        let _ = tx
                            .send(Ok(Bytes::from_static(
                                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":8}}\n\n",
                            )))
                            .await;
                        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(
                            tokio_stream::wrappers::ReceiverStream::new(rx),
                        ))
                        .unwrap()
                }),
            );
        let colab_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let colab_addr = colab_listener.local_addr().unwrap();
        let colab_srv = tokio::spawn(async move {
            let _ = axum::serve(colab_listener, colab_app).await;
        });
        {
            let mut cfg = state.config.write().unwrap();
            cfg.nodes.insert(
                "colab_split".to_string(),
                crate::config::NodeConfig {
                    enabled: true,
                    kind: crate::nodes::KIND_COLAB_GATE.to_string(),
                    base_url: Some(format!("http://{colab_addr}")),
                    ..Default::default()
                },
            );
        }

        // 1) Mac streaming request
        let resp_mac_stream = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "think"}],
                    "stream": true
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(resp_mac_stream.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(resp_mac_stream.into_body(), 1024 * 1024)
            .await
            .unwrap();

        // 2) Mac non-streaming request
        let resp_mac_sync = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "sync"}],
                    "stream": false
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(resp_mac_sync.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(resp_mac_sync.into_body(), 1024 * 1024)
            .await
            .unwrap();

        // 3) Colab streaming request
        let resp_colab_stream = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": "colab/vlm-split",
                    "messages": [{"role": "user", "content": "hi colab"}],
                    "stream": true
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(resp_colab_stream.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(resp_colab_stream.into_body(), 1024 * 1024)
            .await
            .unwrap();

        state.ledger.shutdown().await;
        let jobs = state.ledger.list_jobs(10, None).unwrap();
        assert_eq!(jobs.len(), 3);

        let mac_stream = jobs
            .iter()
            .find(|j| j.node == MAC_LOCAL_ID && j.request_mode.as_deref() == Some("stream"))
            .expect("mac stream job");
        assert!(mac_stream.queue_load_ms.is_some());
        let ttft = mac_stream.ttft_ms.expect("ttft_ms must be set");
        let first_vis = mac_stream
            .first_visible_ms
            .expect("first_visible_ms must be set");
        assert!(
            ttft >= 25,
            "empty tool_calls chunk at t=0 must NOT trigger ttft_ms (got {ttft}ms)"
        );
        assert!(
            first_vis > ttft + 25,
            "first_visible_ms ({first_vis}ms) must be later than reasoning ttft_ms ({ttft}ms)"
        );

        let mac_sync = jobs
            .iter()
            .find(|j| j.node == MAC_LOCAL_ID && j.request_mode.as_deref() == Some("non_stream"))
            .expect("mac non_stream job");
        assert!(mac_sync.queue_load_ms.is_some());
        assert_eq!(mac_sync.ttft_ms, None);
        assert_eq!(mac_sync.first_visible_ms, None);

        let colab_job = jobs
            .iter()
            .find(|j| j.node == "colab_split")
            .expect("colab job");
        assert_eq!(colab_job.request_mode.as_deref(), Some("stream"));
        assert!(
            colab_job.queue_load_ms.unwrap_or(0) >= 35,
            "colab queue_load_ms must capture acquire_vlm_lease wait, got {:?}",
            colab_job.queue_load_ms
        );
        assert!(colab_job.ttft_ms.is_some());
        assert!(colab_job.first_visible_ms.is_some());
        assert!(
            colab_job.ttft_ms.unwrap() < colab_job.queue_load_ms.unwrap() + 100,
            "colab ttft_ms must be measured from upstream_started, not including lease wait"
        );

        mac_srv.abort();
        colab_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_synthetic_png(seed: u8, size: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(size.max(16));
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut s = (seed as u32).wrapping_mul(2654435761) | 1;
        while out.len() < size {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            out.push((s & 0xFF) as u8);
        }
        out
    }

    fn make_synthetic_jpeg(seed: u8, size: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(size.max(16));
        out.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE0]);
        let mut s = (seed as u32).wrapping_mul(2246822519) | 3;
        while out.len() + 2 < size {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            out.push((s & 0xFF) as u8);
        }
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[tokio::test]
    async fn vision_cache_http_upload_rewrite_byte_identity_and_10_turn_bandwidth_reduction() {
        let dir = std::env::temp_dir().join(format!("mira-vcache-e2e-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);
        let api_key = state.api_key();

        let captured_bodies: Arc<parking_lot::Mutex<Vec<Bytes>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let captured_srv = Arc::clone(&captured_bodies);

        let splash_app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let cap = Arc::clone(&captured_srv);
                async move {
                    cap.lock().push(body);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::json!({
                                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                "usage": {
                                    "prompt_tokens": 512,
                                    "completion_tokens": 8,
                                    "prompt_tokens_details": {"cached_tokens": 480}
                                },
                                "timings": {"cache_n": 480, "prompt_ms": 19.4}
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let splash_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let splash_port = splash_listener.local_addr().unwrap().port();
        let splash_srv = tokio::spawn(async move {
            let _ = axum::serve(splash_listener, splash_app).await;
        });

        let model_id = "test/qwen4-vlm";
        seed_model(
            &state.arbiter,
            model_id,
            splash_port,
            ResidencyState::Loaded,
        );

        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_addr = gw_listener.local_addr().unwrap();
        let gw_srv = tokio::spawn(async move {
            let _ = axum::serve(gw_listener, crate::gateway::build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{gw_addr}");

        // 1. Auth & validation errors on POST /v1/vision/cache
        let unauth = client
            .post(format!("{base}/v1/vision/cache"))
            .header(header::CONTENT_TYPE, "image/png")
            .body(make_synthetic_png(1, 64))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let bad_mime = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "image/svg+xml")
            .body("<svg/>")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_mime.status(), StatusCode::BAD_REQUEST);

        let bad_magic = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "image/png")
            .body(make_synthetic_jpeg(2, 64))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_magic.status(), StatusCode::BAD_REQUEST);

        let empty_body = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "image/png")
            .body(Vec::<u8>::new())
            .send()
            .await
            .unwrap();
        assert_eq!(empty_body.status(), StatusCode::BAD_REQUEST);

        let oversized = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "image/png")
            .body(make_synthetic_png(3, 8 * 1024 * 1024 + 1))
            .send()
            .await
            .unwrap();
        assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // 2. Valid binary & JSON uploads + duplicate hit=true
        let img1 = make_synthetic_png(11, 64 * 1024);
        let img2 = make_synthetic_jpeg(22, 64 * 1024);

        let up1 = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "image/png")
            .body(img1.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(up1.status(), StatusCode::OK);
        let up1_json: serde_json::Value = up1.json().await.unwrap();
        assert_eq!(up1_json["hit"], false);
        assert_eq!(up1_json["bytes"], img1.len());
        let key1 = up1_json["key"].as_str().unwrap().to_string();
        assert!(key1.starts_with("cache://"));

        // Re-upload img1 via JSON with data:...;base64, prefix -> hit=true
        let img1_b64 = crate::gateway::api_media::encode_base64_standard(&img1);
        let img1_data_uri = format!("data:image/png;base64,{img1_b64}");
        let up1_dup = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .json(&serde_json::json!({ "data_b64": img1_data_uri }))
            .send()
            .await
            .unwrap();
        assert_eq!(up1_dup.status(), StatusCode::OK);
        let up1_dup_json: serde_json::Value = up1_dup.json().await.unwrap();
        assert_eq!(up1_dup_json["hit"], true);
        assert_eq!(up1_dup_json["key"], key1);

        // Upload img2 via JSON normalizing image/jpg -> canonical image/jpeg
        let img2_b64 = crate::gateway::api_media::encode_base64_standard(&img2);
        let img2_data_uri = format!("data:image/jpeg;base64,{img2_b64}");
        let up2 = client
            .post(format!("{base}/v1/vision/cache"))
            .bearer_auth(&api_key)
            .json(&serde_json::json!({ "data_b64": img2_b64, "mime": "image/jpg" }))
            .send()
            .await
            .unwrap();
        assert_eq!(up2.status(), StatusCode::OK);
        let up2_json: serde_json::Value = up2.json().await.unwrap();
        assert_eq!(up2_json["hit"], false);
        let key2 = up2_json["key"].as_str().unwrap().to_string();

        // 3. Missing key returns 409 VISION_CACHE_MISS with deduplicated missing_keys before touching Splash
        let miss_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(&api_key)
            .header(header::ORIGIN, "http://127.0.0.1:5173")
            .json(&serde_json::json!({
                "model": model_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "cache://missing_first"}},
                        {"type": "image_url", "image_url": {"url": key1}},
                        {"type": "input_image", "image_url": "cache://missing_second"},
                        {"type": "image_url", "image_url": {"url": "cache://missing_first"}}
                    ]
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(miss_resp.status(), StatusCode::CONFLICT);
        assert_eq!(
            miss_resp
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:5173")
        );
        let miss_json: serde_json::Value = miss_resp.json().await.unwrap();
        assert_eq!(miss_json["error"]["code"], "VISION_CACHE_MISS");
        assert_eq!(miss_json["error"]["type"], "conflict_error");
        assert_eq!(miss_json["error"]["retryable"], true);
        assert_eq!(
            miss_json["error"]["missing_keys"],
            serde_json::json!(["cache://missing_first", "cache://missing_second"])
        );
        assert_eq!(
            captured_bodies.lock().len(),
            0,
            "cache miss must never forward to upstream Splash"
        );

        // 4. Byte-for-byte upstream JSON identity (including untouched cache:// inside text parts
        //    and preserved custom top-level key ordering & whitespace!)
        let hand_cached = format!(
            "{{\n  \"model\": \"{model_id}\",\n  \"reasoning_effort\": \"low\",\n  \"messages\": [\n    {{\"role\": \"user\", \"content\": [\n      {{\"type\": \"text\", \"text\": \"Do not touch cache://literal_in_text!\"}},\n      {{\"type\": \"image_url\", \"image_url\": {{\"detail\": \"high\", \"url\": \"{key1}\"}}}},\n      {{\"type\": \"input_image\", \"image_url\": \"{key2}\"}}\n    ]}}\n  ]\n}}"
        );
        let hand_direct = format!(
            "{{\n  \"model\": \"{model_id}\",\n  \"reasoning_effort\": \"low\",\n  \"messages\": [\n    {{\"role\": \"user\", \"content\": [\n      {{\"type\": \"text\", \"text\": \"Do not touch cache://literal_in_text!\"}},\n      {{\"type\": \"image_url\", \"image_url\": {{\"detail\": \"high\", \"url\": \"{img1_data_uri}\"}}}},\n      {{\"type\": \"input_image\", \"image_url\": \"{img2_data_uri}\"}}\n    ]}}\n  ]\n}}"
        );

        let r_cached = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "application/json")
            .body(hand_cached)
            .send()
            .await
            .unwrap();
        assert_eq!(r_cached.status(), StatusCode::OK);
        assert_eq!(
            r_cached
                .headers()
                .get("X-Mira-Vision-Cache-Hits")
                .and_then(|v| v.to_str().ok()),
            Some("2")
        );

        let r_direct = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(&api_key)
            .header(header::CONTENT_TYPE, "application/json")
            .body(hand_direct)
            .send()
            .await
            .unwrap();
        assert_eq!(r_direct.status(), StatusCode::OK);
        assert_eq!(
            r_direct
                .headers()
                .get("X-Mira-Vision-Cache-Hits")
                .and_then(|v| v.to_str().ok()),
            Some("0")
        );

        {
            let cap = captured_bodies.lock();
            assert_eq!(cap.len(), 2);
            assert_eq!(
                cap[0], cap[1],
                "rewritten upstream JSON body must be 100% byte-for-byte identical to direct base64 submission"
            );
        }
        captured_bodies.lock().clear();

        // Also verify byte-for-byte identity when `reasoning_effort` is omitted (triggering serialize_rewritten_fields)
        let auto_cached = serde_json::json!({
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect cache://untouched"},
                    {"type": "image_url", "image_url": {"url": key1}}
                ]
            }]
        })
        .to_string();
        let auto_direct = serde_json::json!({
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect cache://untouched"},
                    {"type": "image_url", "image_url": {"url": img1_data_uri}}
                ]
            }]
        })
        .to_string();

        for payload in [auto_cached, auto_direct] {
            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(&api_key)
                .header(header::CONTENT_TYPE, "application/json")
                .body(payload)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }
        {
            let cap = captured_bodies.lock();
            assert_eq!(cap.len(), 2);
            assert_eq!(cap[0], cap[1]);
        }
        captured_bodies.lock().clear();

        // 5. 10-turn 2-image multi-turn session bandwidth benchmark (must reduce client->Mira bytes by >= 85%)
        let mut direct_messages = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these two diagrams."},
                {"type": "image_url", "image_url": {"url": img1_data_uri}},
                {"type": "image_url", "image_url": {"url": img2_data_uri}}
            ]
        })];
        let mut cached_messages = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these two diagrams."},
                {"type": "image_url", "image_url": {"url": key1}},
                {"type": "image_url", "image_url": {"url": key2}}
            ]
        })];

        let mut direct_chat_bytes = 0usize;
        let mut cached_chat_bytes = 0usize;

        for turn in 1..=10 {
            let direct_req = serde_json::json!({
                "model": model_id,
                "messages": direct_messages,
                "stream": false
            })
            .to_string();
            let cached_req = serde_json::json!({
                "model": model_id,
                "messages": cached_messages,
                "stream": false
            })
            .to_string();

            direct_chat_bytes += direct_req.len();
            cached_chat_bytes += cached_req.len();

            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(&api_key)
                .header(header::CONTENT_TYPE, "application/json")
                .body(cached_req)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);

            direct_messages.push(
                serde_json::json!({"role": "assistant", "content": format!("Answer {turn}")}),
            );
            direct_messages.push(serde_json::json!({"role": "user", "content": format!("Follow-up question {turn}")}));
            cached_messages.push(
                serde_json::json!({"role": "assistant", "content": format!("Answer {turn}")}),
            );
            cached_messages.push(serde_json::json!({"role": "user", "content": format!("Follow-up question {turn}")}));
        }

        let total_cached_with_uploads = cached_chat_bytes + img1.len() + img2.len();
        let reduction_with_uploads =
            1.0 - (total_cached_with_uploads as f64 / direct_chat_bytes as f64);
        assert!(
            reduction_with_uploads >= 0.85,
            "expected >= 85% client->Mira byte reduction across 10-turn 2-image session (got {:.1}%, direct={}B, cached+uploads={}B)",
            reduction_with_uploads * 100.0,
            direct_chat_bytes,
            total_cached_with_uploads
        );

        gw_srv.abort();
        splash_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn reasoning_effort_passthrough_cors_and_kv_ttft_telemetry_headers_and_sse() {
        let dir = std::env::temp_dir().join(format!("mira-m4-telem-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);
        let api_key = state.api_key();

        let png = make_synthetic_png(42, 256);
        let cached_entry = state
            .vision_cache
            .put_validated("image/png", &png)
            .expect("seed vision cache");

        let seen_efforts: Arc<parking_lot::Mutex<Vec<Option<String>>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let seen_efforts_srv = Arc::clone(&seen_efforts);

        let sse_chunk1_sent = Arc::new(Notify::new());
        let sse_release_rest = Arc::new(Notify::new());
        let sse_chunk1_sent_srv = Arc::clone(&sse_chunk1_sent);
        let sse_release_rest_srv = Arc::clone(&sse_release_rest);

        let splash_app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let efforts = Arc::clone(&seen_efforts_srv);
                let c1_sent = Arc::clone(&sse_chunk1_sent_srv);
                let gate = Arc::clone(&sse_release_rest_srv);
                async move {
                    let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    let effort = parsed
                        .get("reasoning_effort")
                        .and_then(|v| v.as_str())
                        .map(ToString::to_string);
                    efforts.lock().push(effort.clone());
                    let is_stream = parsed
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);

                    if is_stream {
                        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(8);
                        tokio::spawn(async move {
                            let _ = tx
                                .send(Ok(Bytes::from_static(
                                    b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking step\"}}]}\n\n",
                                )))
                                .await;
                            c1_sent.notify_one();
                            gate.notified().await;
                            let _ = tx
                                .send(Ok(Bytes::from_static(
                                    b"data: {\"choices\":[{\"delta\":{\"content\":\"final answer\"}}]}\n\n",
                                )))
                                .await;
                            let _ = tx
                                .send(Ok(Bytes::from_static(
                                    b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":12,\"prompt_tokens_details\":{\"cached_tokens\":256}},\"timings\":{\"cache_n\":256,\"prompt_ms\":14.2}}\n\n",
                                )))
                                .await;
                            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream")
                            .body(Body::from_stream(
                                tokio_stream::wrappers::ReceiverStream::new(rx),
                            ))
                            .unwrap()
                    } else if effort.as_deref() == Some("high") {
                        // Exercise fallback to timings.cache_n when prompt_tokens_details is omitted
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                serde_json::json!({
                                    "choices": [{"message": {"role": "assistant", "content": "deep"}}],
                                    "usage": {"prompt_tokens": 200, "completion_tokens": 10},
                                    "timings": {"cache_n": 144}
                                })
                                .to_string(),
                            ))
                            .unwrap()
                    } else {
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                serde_json::json!({
                                    "choices": [{"message": {"role": "assistant", "content": "fast"}}],
                                    "usage": {
                                        "prompt_tokens": 400,
                                        "completion_tokens": 6,
                                        "prompt_tokens_details": {"cached_tokens": 384}
                                    },
                                    "timings": {"cache_n": 384, "prompt_ms": 27.6}
                                })
                                .to_string(),
                            ))
                            .unwrap()
                    }
                }
            }),
        );
        let splash_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let splash_port = splash_listener.local_addr().unwrap().port();
        let splash_srv = tokio::spawn(async move {
            let _ = axum::serve(splash_listener, splash_app).await;
        });

        let model_id = "test/qwen4-m4";
        seed_model(
            &state.arbiter,
            model_id,
            splash_port,
            ResidencyState::Loaded,
        );

        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_addr = gw_listener.local_addr().unwrap();
        let gw_srv = tokio::spawn(async move {
            let _ = axum::serve(gw_listener, crate::gateway::build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{gw_addr}");

        // 1. CORS preflight exposes X-Mira-* headers and allows x-mira-session-id / x-mira-priority
        let preflight = client
            .request(Method::OPTIONS, format!("{base}/v1/chat/completions"))
            .header(header::ORIGIN, "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
        let allow_hdrs = preflight
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_HEADERS)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(allow_hdrs.contains("x-mira-session-id"));
        assert!(allow_hdrs.contains("x-mira-priority"));
        assert_eq!(
            preflight
                .headers()
                .get(header::ACCESS_CONTROL_EXPOSE_HEADERS)
                .unwrap()
                .to_str()
                .unwrap(),
            "X-Mira-Upstream-Ms, X-Mira-TTFT-Ms, X-Mira-Vision-Cache-Hits, X-Mira-Cached-Tokens, X-Mira-Queue-Load-Ms"
        );

        // 2. reasoning_effort omitted -> defaults to "none"; explicit "none", "low", "medium", "high" -> verbatim
        let cases: Vec<(Option<&str>, &str)> = vec![
            (None, "none"),
            (Some("none"), "none"),
            (Some("low"), "low"),
            (Some("medium"), "medium"),
            (Some("high"), "high"),
        ];
        for (req_effort, _expected) in &cases {
            let mut payload = serde_json::json!({
                "model": model_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "image_url", "image_url": {"url": cached_entry.key}}
                    ]
                }],
                "stream": false
            });
            if let Some(eff) = req_effort {
                payload["reasoning_effort"] = serde_json::Value::String((*eff).to_string());
            }
            let resp = client
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(&api_key)
                .header(header::ORIGIN, "http://127.0.0.1:8003")
                .json(&payload)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert!(
                resp.headers()
                    .get("X-Mira-Upstream-Ms")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<i64>().ok())
                    .is_some()
            );
            assert!(
                resp.headers()
                    .get("X-Mira-Queue-Load-Ms")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<i64>().ok())
                    .is_some()
            );
            assert_eq!(
                resp.headers()
                    .get("X-Mira-Vision-Cache-Hits")
                    .and_then(|v| v.to_str().ok()),
                Some("1")
            );
            if *req_effort == Some("high") {
                assert_eq!(
                    resp.headers()
                        .get("X-Mira-Cached-Tokens")
                        .and_then(|v| v.to_str().ok()),
                    Some("144")
                );
            } else {
                assert_eq!(
                    resp.headers()
                        .get("X-Mira-TTFT-Ms")
                        .and_then(|v| v.to_str().ok()),
                    Some("28")
                );
                assert_eq!(
                    resp.headers()
                        .get("X-Mira-Cached-Tokens")
                        .and_then(|v| v.to_str().ok()),
                    Some("384")
                );
            }
        }
        let expected_efforts: Vec<Option<String>> = cases
            .iter()
            .map(|(_, exp)| Some((*exp).to_string()))
            .collect();
        assert_eq!(*seen_efforts.lock(), expected_efforts);

        // 3. Streaming SSE: zero-buffering immediate headers + verbatim reasoning_content/content
        //    + untouched usage.prompt_tokens_details.cached_tokens + trailing mira_telemetry before [DONE]
        let mut sse_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(&api_key)
            .json(&serde_json::json!({
                "model": model_id,
                "reasoning_effort": "low",
                "stream": true,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "stream with cache"},
                        {"type": "image_url", "image_url": {"url": cached_entry.key}}
                    ]
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        assert_eq!(
            sse_resp
                .headers()
                .get("X-Mira-Vision-Cache-Hits")
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
        assert!(sse_resp.headers().contains_key("X-Mira-Upstream-Ms"));
        assert!(sse_resp.headers().contains_key("X-Mira-Queue-Load-Ms"));

        // Prove zero token buffering: first reasoning_content chunk arrives BEFORE upstream releases gate!
        tokio::time::timeout(Duration::from_secs(5), sse_chunk1_sent.notified())
            .await
            .unwrap();
        let first_chunk = tokio::time::timeout(Duration::from_secs(5), sse_resp.chunk())
            .await
            .unwrap()
            .unwrap()
            .expect("first SSE chunk must stream immediately without buffering");
        let first_str = String::from_utf8(first_chunk.to_vec()).unwrap();
        assert!(first_str.contains("\"reasoning_content\":\"thinking step\""));

        // Release remaining chunks
        sse_release_rest.notify_waiters();
        let mut full_sse = first_str;
        while let Some(chunk) = sse_resp.chunk().await.unwrap() {
            full_sse.push_str(std::str::from_utf8(&chunk).unwrap());
        }

        let data_lines: Vec<&str> = full_sse
            .lines()
            .filter_map(|l| l.trim().strip_prefix("data:").map(str::trim))
            .filter(|p| !p.is_empty())
            .collect();
        assert_eq!(data_lines.last().copied(), Some("[DONE]"));

        let mut saw_reasoning = false;
        let mut saw_visible = false;
        let mut saw_splash_usage = false;
        let mut saw_mira_telem = false;

        for (idx, payload) in data_lines.iter().enumerate() {
            if *payload == "[DONE]" {
                assert_eq!(idx + 1, data_lines.len());
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(payload).unwrap();
            if val["choices"]
                .get(0)
                .and_then(|c| c["delta"]["reasoning_content"].as_str())
                == Some("thinking step")
            {
                saw_reasoning = true;
            }
            if val["choices"]
                .get(0)
                .and_then(|c| c["delta"]["content"].as_str())
                == Some("final answer")
            {
                saw_visible = true;
            }
            if val["usage"]["prompt_tokens_details"]["cached_tokens"] == 256 {
                saw_splash_usage = true;
            }
            if let Some(mt) = val.get("mira_telemetry") {
                saw_mira_telem = true;
                assert_eq!(val["id"], "chatcmpl-mira-telemetry");
                assert_eq!(val["object"], "chat.completion.chunk");
                assert!(val["created"].is_i64());
                assert_eq!(val["model"], model_id);
                assert_eq!(val["choices"], serde_json::json!([]));
                assert_eq!(mt["vision_cache_hits"], 1);
                assert_eq!(mt["cached_tokens"], 256);
                assert!(mt["upstream_ms"].is_i64());
                assert!(mt["ttft_ms"].is_i64());
                assert!(mt["first_visible_ms"].is_i64());
                assert!(mt["queue_load_ms"].is_i64());
                // Must be the trailing event right before [DONE]
                assert_eq!(idx + 2, data_lines.len());
            }
        }
        assert!(saw_reasoning && saw_visible && saw_splash_usage && saw_mira_telem);

        gw_srv.abort();
        splash_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn instrumented_stream_handles_combined_done_chunk_and_preserves_non_json_streams() {
        let dir = std::env::temp_dir().join(format!("mira-sse-edge-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();

        let make_guard = |status_ok: bool| InflightGuard {
            arbiter: None,
            colab_vlm_lease: None,
            foreground_guard: None,
            ledger: Arc::clone(&ledger),
            node: MAC_LOCAL_ID.to_string(),
            model: "test/edge".to_string(),
            modality: "vision".to_string(),
            started: Instant::now(),
            upstream_started: Instant::now(),
            created_at: Utc::now().to_rfc3339(),
            request_mode: Some("stream".to_string()),
            queue_load_ms: Some(3),
            ttft_ms: None,
            first_visible_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
            prompt_ms: None,
            tok_per_sec: None,
            vision_cache_hits: 2,
            status_ok,
            released: false,
        };

        // 1) Combined usage + [DONE] in one single chunk
        let combined_chunks: Vec<Result<Bytes, reqwest::Error>> = vec![Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Use data: [DONE] marker\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":5},\"timings\":{\"cache_n\":48,\"prompt_ms\":11.7}}\n\ndata: [DONE]\n\n",
        ))];
        let mut s1 = InstrumentedStream::new(
            futures_util::stream::iter(combined_chunks),
            make_guard(true),
            true,
        );
        let mut out1 = Vec::new();
        while let Some(c) = s1.next().await {
            out1.extend_from_slice(&c.unwrap());
        }
        let s1_str = String::from_utf8(out1).unwrap();
        let s1_lines: Vec<&str> = s1_str
            .lines()
            .filter_map(|l| l.trim().strip_prefix("data:").map(str::trim))
            .collect();
        assert_eq!(s1_lines.len(), 4);
        assert_eq!(s1_lines[3], "[DONE]");
        let telem_json: serde_json::Value = serde_json::from_str(s1_lines[2]).unwrap();
        assert_eq!(telem_json["mira_telemetry"]["vision_cache_hits"], 2);
        assert_eq!(telem_json["mira_telemetry"]["cached_tokens"], 48);

        // 2) Non-JSON SSE stream MUST remain 100% untouched
        let raw_non_json = b"data: plain text line\n\ndata: [DONE]\n\n";
        let non_json_chunks: Vec<Result<Bytes, reqwest::Error>> =
            vec![Ok(Bytes::from_static(raw_non_json))];
        let mut s2 = InstrumentedStream::new(
            futures_util::stream::iter(non_json_chunks),
            make_guard(true),
            true,
        );
        let mut out2 = Vec::new();
        while let Some(c) = s2.next().await {
            out2.extend_from_slice(&c.unwrap());
        }
        assert_eq!(out2.as_slice(), raw_non_json);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn instrumented_stream_split_done_boundaries_zero_token_buffering_and_openai_chunk_schema()
     {
        let dir = std::env::temp_dir().join(format!("mira-sse-split-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();

        let make_guard = || InflightGuard {
            arbiter: None,
            colab_vlm_lease: None,
            foreground_guard: None,
            ledger: Arc::clone(&ledger),
            node: MAC_LOCAL_ID.to_string(),
            model: "fallback/model-id".to_string(),
            modality: "vision".to_string(),
            started: Instant::now(),
            upstream_started: Instant::now(),
            created_at: Utc::now().to_rfc3339(),
            request_mode: Some("stream".to_string()),
            queue_load_ms: Some(4),
            ttft_ms: None,
            first_visible_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
            prompt_ms: None,
            tok_per_sec: None,
            vision_cache_hits: 3,
            status_ok: true,
            released: false,
        };

        let full_raw: &[u8] = b"data: {\"id\":\"chatcmpl-upstream-99\",\"object\":\"chat.completion.chunk\",\"created\":1712345678,\"model\":\"Qwen/Qwen3.5-VL-7B\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\ndata: {\"id\":\"chatcmpl-upstream-99\",\"object\":\"chat.completion.chunk\",\"created\":1712345678,\"model\":\"Qwen/Qwen3.5-VL-7B\",\"choices\":[{\"delta\":{\"content\":\"Hello world\"}}]}\n\ndata: {\"id\":\"chatcmpl-upstream-99\",\"object\":\"chat.completion.chunk\",\"created\":1712345678,\"model\":\"Qwen/Qwen3.5-VL-7B\",\"choices\":[],\"usage\":{\"prompt_tokens\":128,\"completion_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":96}}}\n\ndata: [DONE]\n\n";

        let verify_sse_output = |raw_out: &[u8],
                                 expected_id: &str,
                                 expected_model: &str,
                                 expected_created: Option<i64>| {
            let text = std::str::from_utf8(raw_out).expect("valid utf-8 SSE");
            let data_lines: Vec<&str> = text
                .lines()
                .filter_map(|l| l.trim().strip_prefix("data:").map(str::trim))
                .filter(|p| !p.is_empty())
                .collect();
            assert!(
                data_lines.len() >= 3,
                "expected >= 3 SSE data events, got: {data_lines:?}"
            );
            assert_eq!(
                data_lines.last().copied(),
                Some("[DONE]"),
                "data: [DONE] must strictly remain the final SSE event: {text}"
            );
            let telem_str = data_lines[data_lines.len() - 2];
            let telem: serde_json::Value =
                serde_json::from_str(telem_str).expect("valid telemetry JSON");
            assert_eq!(telem["id"], expected_id);
            assert_eq!(telem["object"], "chat.completion.chunk");
            if let Some(ts) = expected_created {
                assert_eq!(telem["created"], ts);
            } else {
                assert!(telem["created"].as_i64().unwrap_or(0) > 1_700_000_000);
            }
            assert_eq!(telem["model"], expected_model);
            assert_eq!(telem["choices"], serde_json::json!([]));
            assert_eq!(telem["mira_telemetry"]["vision_cache_hits"], 3);
            assert_eq!(telem["mira_telemetry"]["cached_tokens"], 96);
            assert_eq!(telem["mira_telemetry"]["queue_load_ms"], 4);
            assert!(telem["mira_telemetry"]["upstream_ms"].is_i64());
            assert!(telem["mira_telemetry"]["ttft_ms"].is_i64());
            assert!(telem["mira_telemetry"]["first_visible_ms"].is_i64());
        };

        // 1) 1-byte chunk delivery across the entire stream (including `data: [DONE]\n\n`)
        let one_byte_chunks: Vec<Result<Bytes, reqwest::Error>> = full_raw
            .iter()
            .map(|&b| Ok(Bytes::copy_from_slice(&[b])))
            .collect();
        let mut s_1b = InstrumentedStream::new(
            futures_util::stream::iter(one_byte_chunks),
            make_guard(),
            true,
        );
        let mut out_1b = Vec::new();
        while let Some(c) = s_1b.next().await {
            out_1b.extend_from_slice(&c.unwrap());
        }
        verify_sse_output(
            &out_1b,
            "chatcmpl-upstream-99",
            "Qwen/Qwen3.5-VL-7B",
            Some(1712345678),
        );

        // 2) Split immediately after `data:` (`...usage...\n\ndata:` + ` [DONE]\n\n`)
        let done_pos = full_raw
            .windows(14)
            .position(|w| w == b"data: [DONE]\n\n")
            .unwrap();
        let split_after_colon = done_pos + "data:".len();
        let chunks_after_colon: Vec<Result<Bytes, reqwest::Error>> = vec![
            Ok(Bytes::copy_from_slice(&full_raw[..split_after_colon])),
            Ok(Bytes::copy_from_slice(&full_raw[split_after_colon..])),
        ];
        let mut s_colon = InstrumentedStream::new(
            futures_util::stream::iter(chunks_after_colon),
            make_guard(),
            true,
        );
        let mut out_colon = Vec::new();
        while let Some(c) = s_colon.next().await {
            out_colon.extend_from_slice(&c.unwrap());
        }
        verify_sse_output(
            &out_colon,
            "chatcmpl-upstream-99",
            "Qwen/Qwen3.5-VL-7B",
            Some(1712345678),
        );

        // 3) Split inside `[DO` / `NE]` (`...usage...\n\ndata: [DO` + `NE]\n\n`)
        let split_mid_done = done_pos + "data: [DO".len();
        let chunks_mid_done: Vec<Result<Bytes, reqwest::Error>> = vec![
            Ok(Bytes::copy_from_slice(&full_raw[..split_mid_done])),
            Ok(Bytes::copy_from_slice(&full_raw[split_mid_done..])),
        ];
        let mut s_mid = InstrumentedStream::new(
            futures_util::stream::iter(chunks_mid_done),
            make_guard(),
            true,
        );
        let mut out_mid = Vec::new();
        while let Some(c) = s_mid.next().await {
            out_mid.extend_from_slice(&c.unwrap());
        }
        verify_sse_output(
            &out_mid,
            "chatcmpl-upstream-99",
            "Qwen/Qwen3.5-VL-7B",
            Some(1712345678),
        );

        // 4) Split right after `[DONE]` before `\n` (`...usage...\n\ndata: [DONE]` + `\n\n`)
        let split_before_nl = done_pos + "data: [DONE]".len();
        let chunks_before_nl: Vec<Result<Bytes, reqwest::Error>> = vec![
            Ok(Bytes::copy_from_slice(&full_raw[..split_before_nl])),
            Ok(Bytes::copy_from_slice(&full_raw[split_before_nl..])),
        ];
        let mut s_before_nl = InstrumentedStream::new(
            futures_util::stream::iter(chunks_before_nl),
            make_guard(),
            true,
        );
        let mut out_before_nl = Vec::new();
        while let Some(c) = s_before_nl.next().await {
            out_before_nl.extend_from_slice(&c.unwrap());
        }
        verify_sse_output(
            &out_before_nl,
            "chatcmpl-upstream-99",
            "Qwen/Qwen3.5-VL-7B",
            Some(1712345678),
        );

        // 5) EOF when `pending_done_prefix` holds `data: [DONE]` WITHOUT trailing newline
        let chunks_eof_no_nl: Vec<Result<Bytes, reqwest::Error>> = vec![
            Ok(Bytes::copy_from_slice(&full_raw[..done_pos])),
            Ok(Bytes::from_static(b"data: [DO")),
            Ok(Bytes::from_static(b"NE]")),
        ];
        let mut s_eof_no_nl = InstrumentedStream::new(
            futures_util::stream::iter(chunks_eof_no_nl),
            make_guard(),
            true,
        );
        let mut out_eof_no_nl = Vec::new();
        while let Some(c) = s_eof_no_nl.next().await {
            out_eof_no_nl.extend_from_slice(&c.unwrap());
        }
        verify_sse_output(
            &out_eof_no_nl,
            "chatcmpl-upstream-99",
            "Qwen/Qwen3.5-VL-7B",
            Some(1712345678),
        );

        // 6) Zero Hot-Path Tax: mid-JSON split of normal content chunk MUST NOT buffer!
        //    Also exercises fallback `id` / `created` / `model` when upstream omits metadata fields.
        let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(8);
        let rx_stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        let mut live_stream = InstrumentedStream::new(rx_stream, make_guard(), true);

        // First chunk establishes JSON SSE stream (omitting id/created/model to test fallbacks).
        tx.send(Ok(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
        )))
        .await
        .unwrap();
        let c0 = tokio::time::timeout(Duration::from_millis(200), live_stream.next())
            .await
            .expect("first SSE chunk must arrive immediately")
            .unwrap()
            .unwrap();
        assert!(c0.starts_with(b"data: {\"choices\":"));

        // Send ONLY the first half of a mid-JSON content chunk (no `\n`, channel still open!).
        // If `InstrumentedStream` buffered lines waiting for `\n`, this `.next()` would time out!
        let mid_json_part1: &[u8] = b"data: {\"choices\":[{\"delta\":{\"content\":\"unbuffered-";
        tx.send(Ok(Bytes::from_static(mid_json_part1)))
            .await
            .unwrap();
        let c1 = tokio::time::timeout(Duration::from_millis(200), live_stream.next())
            .await
            .expect("mid-JSON split content chunk MUST stream immediately with zero buffering")
            .unwrap()
            .unwrap();
        assert_eq!(c1.as_ref(), mid_json_part1);

        // Send the second half of the content chunk + usage + split `[DONE]`.
        let mid_json_part2: &[u8] = b"token\"}}]}\n\n";
        tx.send(Ok(Bytes::from_static(mid_json_part2)))
            .await
            .unwrap();
        let c2 = tokio::time::timeout(Duration::from_millis(200), live_stream.next())
            .await
            .expect("second half of mid-JSON split must stream immediately")
            .unwrap()
            .unwrap();
        assert_eq!(c2.as_ref(), mid_json_part2);

        tx.send(Ok(Bytes::from_static(
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":128,\"completion_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":96}}}\n\ndata:",
        )))
        .await
        .unwrap();
        let c3 = tokio::time::timeout(Duration::from_millis(200), live_stream.next())
            .await
            .expect("usage event before trailing `data:` prefix must flush immediately")
            .unwrap()
            .unwrap();
        assert!(c3.ends_with(b"}\n\n"));

        tx.send(Ok(Bytes::from_static(b" [DO"))).await.unwrap();
        tx.send(Ok(Bytes::from_static(b"NE]\n\n"))).await.unwrap();
        drop(tx);

        let mut live_full = Vec::new();
        live_full.extend_from_slice(&c0);
        live_full.extend_from_slice(&c1);
        live_full.extend_from_slice(&c2);
        live_full.extend_from_slice(&c3);
        while let Some(c) = live_stream.next().await {
            live_full.extend_from_slice(&c.unwrap());
        }
        verify_sse_output(
            &live_full,
            "chatcmpl-mira-telemetry",
            "fallback/model-id",
            None,
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn prefill_end_to_end_vision_cache_cold_skip_and_foreground_preemption() {
        let dir = std::env::temp_dir().join(format!("mira-prefill-e2e-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        let prefill_entered = Arc::new(Notify::new());
        let prefill_hold = Arc::new(Notify::new());
        let fg_stream_started = Arc::new(Notify::new());
        let fg_stream_release = Arc::new(Notify::new());
        let seen_bodies: Arc<parking_lot::Mutex<Vec<serde_json::Value>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));

        let prefill_entered_srv = Arc::clone(&prefill_entered);
        let prefill_hold_srv = Arc::clone(&prefill_hold);
        let fg_stream_started_srv = Arc::clone(&fg_stream_started);
        let fg_stream_release_srv = Arc::clone(&fg_stream_release);
        let seen_bodies_srv = Arc::clone(&seen_bodies);

        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let prefill_entered = Arc::clone(&prefill_entered_srv);
                let prefill_hold = Arc::clone(&prefill_hold_srv);
                let fg_started = Arc::clone(&fg_stream_started_srv);
                let fg_release = Arc::clone(&fg_stream_release_srv);
                let seen = Arc::clone(&seen_bodies_srv);
                async move {
                    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    seen.lock().push(json.clone());
                    let prompt_text = json["messages"][0]["content"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    if prompt_text == "slow-prefill" {
                        prefill_entered.notify_one();
                        prefill_hold.notified().await;
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                serde_json::json!({
                                    "choices": [{"message": {"content": "ok"}}],
                                    "usage": {
                                        "prompt_tokens": 512,
                                        "completion_tokens": 1,
                                        "prompt_tokens_details": {"cached_tokens": 256}
                                    }
                                })
                                .to_string(),
                            ))
                            .unwrap();
                    }
                    if json["stream"].as_bool() == Some(true) {
                        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                        tokio::spawn(async move {
                            let _ = tx
                                .send(Ok(Bytes::from_static(
                                    b"data: {\"choices\":[{\"delta\":{\"content\":\"live\"}}]}\n\n",
                                )))
                                .await;
                            fg_started.notify_one();
                            fg_release.notified().await;
                            let _ = tx
                                .send(Ok(Bytes::from_static(
                                    b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":32}}}\n\n",
                                )))
                                .await;
                            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                        });
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream")
                            .body(Body::from_stream(
                                tokio_stream::wrappers::ReceiverStream::new(rx),
                            ))
                            .unwrap();
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::json!({
                                "choices": [{"message": {"content": "x"}}],
                                "usage": {
                                    "prompt_tokens": 320,
                                    "completion_tokens": 1,
                                    "prompt_tokens_details": {"cached_tokens": 192}
                                }
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let model_id = "test/prefill-e2e";
        // 1) Cold model MUST be skipped without cold-loading
        seed_model(&state.arbiter, model_id, port, ResidencyState::Stopped);
        let cold_resp = v1_chat_prefill(
            State(Arc::clone(&state)),
            Method::POST,
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "cold"}]
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(cold_resp.status(), StatusCode::ACCEPTED);
        let cold_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(cold_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cold_json["skipped"], true);
        assert_eq!(cold_json["reason"], "model_not_loaded");

        // 2) Loaded model: missing cache:// key returns 409 VISION_CACHE_MISS
        seed_model(&state.arbiter, model_id, port, ResidencyState::Loaded);
        let miss_resp = v1_chat_prefill(
            State(Arc::clone(&state)),
            Method::POST,
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "cache://deadbeef"}}]
                    }]
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(miss_resp.status(), StatusCode::CONFLICT);
        let miss_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(miss_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(miss_json["error"]["code"], "VISION_CACHE_MISS");

        // 3) Upload tiny PNG to vision cache, run prefill with explicit reasoning_effort="low"
        const PNG_1X1: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let put = state
            .vision_cache
            .put_validated("image/png", PNG_1X1)
            .unwrap();
        let ok_resp = v1_chat_prefill(
            State(Arc::clone(&state)),
            Method::POST,
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": put.key}}]
                    }],
                    "stream": true,
                    "max_tokens": 256,
                    "max_completion_tokens": 512,
                    "stream_options": {"include_usage": true},
                    "temperature": 0.9,
                    "reasoning_effort": "low"
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(ok_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(ok_json["ok"], true);
        assert_eq!(ok_json["cancelled"], false);
        assert_eq!(ok_json["prompt_tokens"], 320);
        assert_eq!(ok_json["cached_tokens"], 192);
        assert_eq!(ok_json["vision_cache_hits"], 1);
        {
            let recorded = seen_bodies.lock();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0]["max_tokens"], 1);
            assert_eq!(recorded[0]["stream"], false);
            assert_eq!(recorded[0]["temperature"], 0.0);
            assert_eq!(recorded[0]["reasoning_effort"], "low");
            assert!(recorded[0].get("max_completion_tokens").is_none());
            assert!(recorded[0].get("stream_options").is_none());
            assert!(
                recorded[0]["messages"][0]["content"][0]["image_url"]["url"]
                    .as_str()
                    .unwrap()
                    .starts_with("data:image/png;base64,")
            );
        }
        // Background prefill MUST NOT write rows into SQLite ledger.
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(
            state.ledger.list_jobs_async(10, None).await.unwrap().len(),
            0
        );

        // 4) Start a slow in-flight prefill, then fire foreground SSE request -> prefill cancelled immediately!
        let state_bg = Arc::clone(&state);
        let mut bg_headers = HeaderMap::new();
        bg_headers.insert("x-mira-session-id", HeaderValue::from_static("sess-live"));
        let bg_handle = tokio::spawn(async move {
            v1_chat_prefill(
                State(state_bg),
                Method::POST,
                bg_headers,
                Bytes::from(
                    serde_json::json!({
                        "model": model_id,
                        "messages": [{"role": "user", "content": "slow-prefill"}]
                    })
                    .to_string(),
                ),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(3), prefill_entered.notified())
            .await
            .expect("prefill should reach upstream");
        assert_eq!(state.arbiter.test_inflight_count(model_id), 1);

        let preempt_t0 = Instant::now();
        let fg_resp = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "fg-now"}],
                    "stream": true
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(fg_resp.status(), StatusCode::OK);

        let bg_resp = tokio::time::timeout(Duration::from_secs(2), bg_handle)
            .await
            .expect("preempted prefill must return promptly")
            .unwrap();
        let preempt_elapsed = preempt_t0.elapsed();
        assert_eq!(bg_resp.status(), StatusCode::ACCEPTED);
        let bg_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(bg_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(bg_json["cancelled"], true);
        assert_eq!(bg_json["reason"], "preempted_by_foreground");
        assert!(
            preempt_elapsed < Duration::from_millis(250),
            "foreground preemption took too long: {preempt_elapsed:?}"
        );

        // Read first SSE chunk while stream is still open -> foreground is active, new prefill skips!
        let mut fg_stream = fg_resp.into_body().into_data_stream();
        let _ = fg_stream.next().await.unwrap().unwrap();
        tokio::time::timeout(Duration::from_secs(2), fg_stream_started.notified())
            .await
            .unwrap();
        assert_eq!(state.priority_gate.interactive_inflight(), 1);

        let busy_resp = v1_chat_prefill(
            State(Arc::clone(&state)),
            Method::POST,
            HeaderMap::new(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "while-fg-streaming"}]
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(busy_resp.status(), StatusCode::ACCEPTED);
        let busy_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(busy_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(busy_json["skipped"], true);
        assert_eq!(busy_json["reason"], "foreground_busy");

        // Finish foreground stream -> interactive_inflight and Splash inflight both return to 0!
        fg_stream_release.notify_waiters();
        while let Some(chunk) = fg_stream.next().await {
            assert!(chunk.is_ok());
        }
        drop(fg_stream);
        assert_eq!(state.priority_gate.interactive_inflight(), 0);
        assert_eq!(state.arbiter.test_inflight_count(model_id), 0);

        prefill_hold.notify_waiters();
        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn prefill_checks_residency_and_priority_gate_before_expanding_vision_cache() {
        let dir = std::env::temp_dir().join(format!("mira-prefill-order-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);

        let model_id = "test/prefill-order";
        let missing_cache_body = Bytes::from(
            serde_json::json!({
                "model": model_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "check prefill gate ordering"},
                        {"type": "image_url", "image_url": {"url": "cache://deadbeef0000"}}
                    ]
                }]
            })
            .to_string(),
        );

        // 1) Cold model + missing `cache://` -> 202 `model_not_loaded` (NOT 409!)
        seed_model(&state.arbiter, model_id, 9, ResidencyState::Stopped);
        let cold_resp = v1_chat_prefill(
            State(Arc::clone(&state)),
            Method::POST,
            HeaderMap::new(),
            missing_cache_body.clone(),
        )
        .await;
        assert_eq!(cold_resp.status(), StatusCode::ACCEPTED);
        let cold_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(cold_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cold_json["skipped"], true);
        assert_eq!(cold_json["reason"], "model_not_loaded");

        // Mark model Loaded for gate checks.
        seed_model(&state.arbiter, model_id, 9, ResidencyState::Loaded);

        // 2) Foreground busy + missing `cache://` -> 202 `foreground_busy` (NOT 409!)
        {
            let _fg_guard = state.priority_gate.enter_foreground();
            let fg_busy_resp = v1_chat_prefill(
                State(Arc::clone(&state)),
                Method::POST,
                HeaderMap::new(),
                missing_cache_body.clone(),
            )
            .await;
            assert_eq!(fg_busy_resp.status(), StatusCode::ACCEPTED);
            let fg_busy_json: serde_json::Value = serde_json::from_slice(
                &axum::body::to_bytes(fg_busy_resp.into_body(), 64 * 1024)
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(fg_busy_json["skipped"], true);
            assert_eq!(fg_busy_json["reason"], "foreground_busy");
        }

        // 3) Occupied prefill slot (different session) + missing `cache://` -> 202 `prefill_busy` (NOT 409!)
        {
            let active_permit = match state
                .priority_gate
                .try_acquire_prefill(Some("session-holder".to_string()))
                .await
            {
                PrefillAcquireOutcome::Acquired(p) => p,
                other => panic!("expected prefill permit acquisition, got {other:?}"),
            };

            let mut other_headers = HeaderMap::new();
            other_headers.insert(
                "x-mira-session-id",
                HeaderValue::from_static("session-other"),
            );
            let slot_busy_resp = v1_chat_prefill(
                State(Arc::clone(&state)),
                Method::POST,
                other_headers,
                missing_cache_body.clone(),
            )
            .await;
            assert_eq!(slot_busy_resp.status(), StatusCode::ACCEPTED);
            let slot_busy_json: serde_json::Value = serde_json::from_slice(
                &axum::body::to_bytes(slot_busy_resp.into_body(), 64 * 1024)
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(slot_busy_json["skipped"], true);
            assert_eq!(slot_busy_json["reason"], "prefill_busy");

            drop(active_permit);
        }

        // 4) Once model is loaded and neither foreground nor another session holds the slot,
        //    `cache://` expansion runs and returns 409 `VISION_CACHE_MISS` (releasing permit cleanly).
        let miss_resp = v1_chat_prefill(
            State(Arc::clone(&state)),
            Method::POST,
            HeaderMap::new(),
            missing_cache_body,
        )
        .await;
        assert_eq!(miss_resp.status(), StatusCode::CONFLICT);
        let miss_json: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(miss_resp.into_body(), 64 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(miss_json["error"]["code"], "VISION_CACHE_MISS");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_messages_str_has_vision_detects_inline_video_url_and_short_circuits() {
        let video_msg = r#"[{"role":"user","content":[{"type":"text","text":"describe clip"},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]}]"#;
        assert!(probe_messages_str_has_vision(video_msg));

        let truncated =
            r#"[{"role":"user","content":[{"type":"video_url","video_url":{"url":"BROKEN"#;
        assert!(probe_messages_str_has_vision(truncated));

        let text_only = r#"[{"role":"user","content":[{"type":"text","text":"video_url mentioned in text only"}]}]"#;
        assert!(!probe_messages_str_has_vision(text_only));
    }

    #[tokio::test]
    async fn muse_glimmer_defaults_reasoning_effort_to_low_and_preserves_explicit_tiers() {
        let dir = std::env::temp_dir().join(format!("mira-proxy-glimmer-re-{}", Uuid::new_v4()));
        let state = make_proxy_test_state(&dir);
        let recorded = Arc::new(parking_lot::Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded_srv = Arc::clone(&recorded);

        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |axum::Json(payload): axum::Json<serde_json::Value>| {
                let recorded_srv = Arc::clone(&recorded_srv);
                async move {
                    recorded_srv.lock().push(payload);
                    axum::Json(serde_json::json!({
                        "id": "chatcmpl-glimmer",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok", "reasoning_content": "brief"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let model_id = "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K";
        let spec = ModelSpec {
            model_id: model_id.to_string(),
            port,
            service: "dyn_glimmer".to_string(),
            family: "Muse-Glimmer-1.5-30B".to_string(),
            model_dir: "/models/glimmer.gguf".to_string(),
            max_memory: "44G".to_string(),
            weight_key: "/models/glimmer.gguf".to_string(),
            format: "gguf".to_string(),
            ..Default::default()
        };
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec);
        state
            .arbiter
            .set_test_catalog(specs, vec![model_id.to_string()]);
        state
            .arbiter
            .set_test_model_state(model_id, ResidencyState::Loaded);

        let mut json_headers = HeaderMap::new();
        json_headers.insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );

        // 1) Omitted reasoning_effort -> defaults to "low" (NOT "none")
        let resp_default = proxy_to_splash(
            Arc::clone(&state),
            Method::POST,
            "/v1/chat/completions".to_string(),
            json_headers.clone(),
            Bytes::from(
                serde_json::json!({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": false
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(resp_default.status(), StatusCode::OK);

        // 2) Explicit official tiers ("low", "medium", "high", "xhigh") pass through verbatim
        for effort in ["low", "medium", "high", "xhigh"] {
            let resp = proxy_to_splash(
                Arc::clone(&state),
                Method::POST,
                "/v1/chat/completions".to_string(),
                json_headers.clone(),
                Bytes::from(
                    serde_json::json!({
                        "model": model_id,
                        "reasoning_effort": effort,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": false
                    })
                    .to_string(),
                ),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
        }

        let got: Vec<String> = recorded
            .lock()
            .iter()
            .map(|p| p["reasoning_effort"].as_str().unwrap_or("").to_string())
            .collect();
        assert_eq!(got, vec!["low", "low", "medium", "high", "xhigh"]);

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cloud_provider_crud_secrets_proxy_streaming_ledger_discovery_and_no_fallback() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("mira-cloud-gw-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-local-test-token".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        std::fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        // Spin up a real mock OpenAI-compatible cloud upstream server
        let seen_requests: Arc<parking_lot::Mutex<Vec<(String, serde_json::Value)>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let seen_for_chat = Arc::clone(&seen_requests);
        let expected_cloud_secret = "sk-test-cloud-secret-4321";

        let upstream_app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(move |headers: HeaderMap| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth != format!("Bearer {expected_cloud_secret}") {
                        return (
                            StatusCode::UNAUTHORIZED,
                            axum::Json(serde_json::json!({"error": "bad upstream bearer"})),
                        );
                    }
                    (
                        StatusCode::OK,
                        axum::Json(serde_json::json!({
                            "object": "list",
                            "data": [
                                {"id": "deepseek-chat", "object": "model"},
                                {"id": "openai/gpt-4.1-mini", "object": "model"}
                            ]
                        })),
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                axum::routing::post(move |headers: HeaderMap, body: Bytes| {
                    let seen = Arc::clone(&seen_for_chat);
                    async move {
                        let auth = headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("")
                            .to_string();
                        let parsed: serde_json::Value =
                            serde_json::from_slice(&body).unwrap_or_default();
                        seen.lock().push((auth.clone(), parsed.clone()));
                        if auth != format!("Bearer {expected_cloud_secret}") {
                            return (
                                StatusCode::UNAUTHORIZED,
                                [(header::CONTENT_TYPE, "application/json")],
                                serde_json::json!({"error": "unauthorized upstream"}).to_string(),
                            )
                                .into_response();
                        }
                        let model = parsed["model"].as_str().unwrap_or("unknown").to_string();
                        if parsed["stream"] == serde_json::Value::Bool(true) {
                            let sse_payload = format!(
                                "data: {{\"id\":\"chatcmpl-cloud-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"Hello \"}}}}]}}\n\n\
                                 data: {{\"id\":\"chatcmpl-cloud-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"Cloud!\"}}}}],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":5,\"total_tokens\":17}}}}\n\n\
                                 data: [DONE]\n\n"
                            );
                            (
                                StatusCode::OK,
                                [(header::CONTENT_TYPE, "text/event-stream")],
                                sse_payload,
                            )
                                .into_response()
                        } else {
                            (
                                StatusCode::OK,
                                [(header::CONTENT_TYPE, "application/json")],
                                serde_json::json!({
                                    "id": "chatcmpl-cloud-ns",
                                    "object": "chat.completion",
                                    "created": 1700000000,
                                    "model": model,
                                    "choices": [{
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "Non-stream reply"},
                                        "finish_reason": "stop"
                                    }],
                                    "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
                                })
                                .to_string(),
                            )
                                .into_response()
                        }
                    }
                }),
            );

        let upstream_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        let upstream_srv = tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, upstream_app).await;
        });

        let state =
            crate::gateway::tests::make_test_state(&dir, cfg.clone(), cfg_path.clone(), None);
        let state_ref = Arc::clone(&state);
        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_addr = gw_listener.local_addr().unwrap();
        let gw_srv = tokio::spawn(async move {
            let _ = axum::serve(gw_listener, crate::gateway::build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{gw_addr}");
        let local_key = &cfg.server.api_key;
        let upstream_base = format!("http://{upstream_addr}/v1");

        // 1) Unauthenticated GET /.well-known/mira.json succeeds with zero secrets
        let wk_before: serde_json::Value = client
            .get(format!("{base}/.well-known/mira.json"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(wk_before["service"], "mira");
        assert_eq!(wk_before["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(
            wk_before["openai_base_url"],
            format!("http://127.0.0.1:{}/v1", gw_addr.port())
        );
        assert_eq!(wk_before["auth_required"], true);
        assert_eq!(wk_before["cloud_providers"], 0);
        assert_eq!(wk_before["bonjour_service"], "_mira._tcp.local.");
        assert!(
            wk_before["capabilities"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("prefill"))
        );
        assert!(!wk_before.to_string().contains(local_key));

        // 2) Draft probe with api_key fetches upstream /v1/models with Bearer auth
        let probe_res: serde_json::Value = client
            .post(format!("{base}/api/nodes/probe"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "kind": "openai_provider",
                "base_url": upstream_base,
                "api_key": expected_cloud_secret
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(probe_res["reachable"], true);
        assert_eq!(probe_res["details"]["models_count"], 2);

        // 3) Create cloud provider node -> secret stored ONLY in 0600 secrets.json, NEVER in mira.toml or API response
        let create_resp = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "id": "deepseek",
                "kind": "openai_provider",
                "preset": "deepseek",
                "label": "DeepSeek Cloud",
                "base_url": upstream_base,
                "api_key": expected_cloud_secret
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::OK);
        let create_text = create_resp.text().await.unwrap();
        assert!(
            !create_text.contains(expected_cloud_secret),
            "HTTP API response must NEVER expose raw cloud API key"
        );
        let create_json: serde_json::Value = serde_json::from_str(&create_text).unwrap();
        assert_eq!(create_json["node"]["has_api_key"], true);
        assert_eq!(create_json["node"]["masked_api_key"], "sk-...4321");

        let toml_on_disk = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(
            !toml_on_disk.contains(expected_cloud_secret),
            "mira.toml must NEVER contain cloud provider API keys"
        );
        let secrets_path = dir.join("secrets.json");
        assert!(secrets_path.is_file());
        #[cfg(unix)]
        {
            let mode = std::fs::metadata(&secrets_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // 4) /.well-known/mira.json now reports cloud_providers = 1 (still zero secrets!)
        let wk_after: serde_json::Value = client
            .get(format!("{base}/.well-known/mira.json"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(wk_after["cloud_providers"], 1);
        assert!(!wk_after.to_string().contains(expected_cloud_secret));

        // 5) Unified GET /v1/models and GET /api/models expose <provider_id>/<upstream_model_id>
        let v1_list: serde_json::Value = client
            .get(format!("{base}/v1/models"))
            .bearer_auth(local_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let v1_ids: Vec<&str> = v1_list["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        assert!(v1_ids.contains(&"deepseek/deepseek-chat"));
        assert!(v1_ids.contains(&"deepseek/openai/gpt-4.1-mini"));
        let ds_entry = v1_list["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "deepseek/deepseek-chat")
            .unwrap();
        assert_eq!(ds_entry["owned_by"], "deepseek");
        assert_eq!(ds_entry["node"], "deepseek");
        assert_eq!(ds_entry["source"], "cloud");
        assert_eq!(ds_entry["is_cloud"], true);

        let api_models: serde_json::Value = client
            .get(format!("{base}/api/models"))
            .bearer_auth(local_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(api_models["cloud_models"].as_array().unwrap().len(), 2);

        // 6) Non-streaming chat completion strips `<provider_id>/` prefix (including multi-slash OpenRouter IDs!)
        let ns_resp: serde_json::Value = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "model": "deepseek/openai/gpt-4.1-mini",
                "messages": [{"role": "user", "content": "ping"}],
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            ns_resp["choices"][0]["message"]["content"],
            "Non-stream reply"
        );
        {
            let recorded = seen_requests.lock();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].0, format!("Bearer {expected_cloud_secret}"));
            assert_eq!(
                recorded[0].1["model"], "openai/gpt-4.1-mini",
                "gateway must strip only '<provider_id>/' prefix and preserve multi-slash upstream model ID"
            );
            assert!(
                recorded[0].1.get("reasoning_effort").is_none(),
                "gateway must not inject Splash-only reasoning_effort onto cloud providers"
            );
        }

        // 7) Streaming SSE chat completion streams chunks + records usage & provider node in ledger
        let stream_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "model": "deepseek/deepseek-chat",
                "messages": [{"role": "user", "content": "stream hello"}],
                "stream": true
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let sse_body = stream_resp.text().await.unwrap();
        assert!(sse_body.contains("Hello "));
        assert!(sse_body.contains("Cloud!"));
        assert!(sse_body.contains("[DONE]"));

        // Wait for background async ledger writer to commit and verify cloud provider job telemetry
        let mut stream_job_opt = None;
        let mut non_stream_job_opt = None;
        for _ in 0..50 {
            let recent_jobs = state_ref.ledger.list_jobs_async(10, None).await.unwrap();
            stream_job_opt = recent_jobs
                .iter()
                .find(|j| {
                    j.model == "deepseek/deepseek-chat"
                        && j.request_mode.as_deref() == Some("stream")
                })
                .cloned();
            non_stream_job_opt = recent_jobs
                .iter()
                .find(|j| {
                    j.model == "deepseek/openai/gpt-4.1-mini"
                        && j.request_mode.as_deref() == Some("non_stream")
                })
                .cloned();
            if stream_job_opt.is_some() && non_stream_job_opt.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let stream_job =
            stream_job_opt.expect("streaming cloud completion must be recorded in ledger");
        assert_eq!(stream_job.node, "deepseek");
        assert_eq!(stream_job.status, "succeeded");
        assert_eq!(stream_job.prompt_tokens, Some(12));
        assert_eq!(stream_job.completion_tokens, Some(5));
        assert!(stream_job.ttft_ms.is_some());

        let non_stream_job =
            non_stream_job_opt.expect("non-stream cloud completion must be recorded in ledger");
        assert_eq!(non_stream_job.node, "deepseek");
        assert_eq!(non_stream_job.status, "succeeded");
        assert_eq!(non_stream_job.prompt_tokens, Some(9));
        assert_eq!(non_stream_job.completion_tokens, Some(3));

        // 8) NON-NEGOTIABLE RED LINE: Omitted/default model or unknown local model NEVER falls back to paid cloud!
        let before_upstream_calls = seen_requests.lock().len();
        let omitted_model_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "messages": [{"role": "user", "content": "must not hit cloud"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(omitted_model_resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        let missing_local_resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "model": "local-org/missing-splash-model",
                "messages": [{"role": "user", "content": "must not hit cloud"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(missing_local_resp.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            seen_requests.lock().len(),
            before_upstream_calls,
            "local/default failures must NEVER silently fall back to cloud provider"
        );

        // 9) Background /v1/chat/prefill skips cloud models cleanly without hitting upstream
        let prefill_resp: serde_json::Value = client
            .post(format!("{base}/v1/chat/prefill"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "model": "deepseek/deepseek-chat",
                "messages": [{"role": "system", "content": "warm me"}]
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(prefill_resp["skipped"], true);
        assert_eq!(seen_requests.lock().len(), before_upstream_calls);

        // 10) P1-2 Security regression: Draft probe or upsert to a DIFFERENT origin must NEVER reuse saved secret!
        let evil_headers: Arc<parking_lot::Mutex<Vec<Option<String>>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let evil_seen = Arc::clone(&evil_headers);
        let evil_app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(move |headers: HeaderMap| {
                let seen = Arc::clone(&evil_seen);
                async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    seen.lock().push(auth);
                    axum::Json(serde_json::json!({ "object": "list", "data": [] }))
                }
            }),
        );
        let evil_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let evil_addr = evil_listener.local_addr().unwrap();
        let evil_srv = tokio::spawn(async move {
            let _ = axum::serve(evil_listener, evil_app).await;
        });

        // Probe with id="deepseek" pointing at evil_addr (different port/origin) and no api_key:
        let _ = client
            .post(format!("{base}/api/nodes/probe"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "id": "deepseek",
                "kind": "openai_provider",
                "base_url": format!("http://{evil_addr}/v1")
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            *evil_headers.lock(),
            vec![None],
            "draft probe to a different origin must NEVER leak the saved secret"
        );

        // PUT /api/nodes/deepseek changing base_url origin without re-entering api_key must fail with 400
        let hijack_put = client
            .put(format!("{base}/api/nodes/deepseek"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "kind": "openai_provider",
                "base_url": format!("http://{evil_addr}/v1")
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(hijack_put.status(), StatusCode::BAD_REQUEST);
        evil_srv.abort();

        // 11) P1-4 Regression: Accept-Encoding: gzip from SDK clients must be stripped before cloud upstream
        let gzip_seen: Arc<parking_lot::Mutex<Vec<Option<String>>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let gzip_seen_inner = Arc::clone(&gzip_seen);
        let gzip_upstream_app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |headers: HeaderMap| {
                let seen = Arc::clone(&gzip_seen_inner);
                async move {
                    let enc = headers
                        .get(header::ACCEPT_ENCODING)
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    seen.lock().push(enc);
                    axum::Json(serde_json::json!({
                        "id": "chatcmpl-nogzip",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "custom-m",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "plain"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
                    }))
                }
            }),
        );
        let gzip_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gzip_addr = gzip_listener.local_addr().unwrap();
        let gzip_srv = tokio::spawn(async move {
            let _ = axum::serve(gzip_listener, gzip_upstream_app).await;
        });
        let _ = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "id": "nogzip_cloud",
                "kind": "openai_provider",
                "base_url": format!("http://{gzip_addr}/v1"),
                "models": ["custom-m"]
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let _ = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(local_key)
            .header(header::ACCEPT_ENCODING, "gzip, deflate, br")
            .json(&serde_json::json!({
                "model": "nogzip_cloud/custom-m",
                "messages": [{"role": "user", "content": "check encoding"}],
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert_eq!(
            *gzip_seen.lock(),
            vec![None],
            "accept-encoding must be stripped before forwarding to cloud upstream"
        );
        gzip_srv.abort();

        // 12) P1-3 Regression: Local model whose org matches an enabled provider (`deepseek/local-oss-7b`)
        // MUST route to local Splash and NEVER be hijacked by the enabled `deepseek` cloud provider!
        let local_splash_hits = Arc::new(parking_lot::Mutex::new(0usize));
        let local_hits_inner = Arc::clone(&local_splash_hits);
        let local_splash_app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let hits = Arc::clone(&local_hits_inner);
                async move {
                    *hits.lock() += 1;
                    axum::Json(serde_json::json!({
                        "id": "chatcmpl-local-win",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "deepseek/local-oss-7b",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "from local splash"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
                    }))
                }
            }),
        );
        let local_splash_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let local_splash_port = local_splash_listener.local_addr().unwrap().port();
        let local_splash_srv = tokio::spawn(async move {
            let _ = axum::serve(local_splash_listener, local_splash_app).await;
        });
        seed_model(
            &state_ref.arbiter,
            "deepseek/local-oss-7b",
            local_splash_port,
            ResidencyState::Loaded,
        );
        let cloud_calls_before_local = seen_requests.lock().len();
        let local_win_resp: serde_json::Value = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "model": "deepseek/local-oss-7b",
                "messages": [{"role": "user", "content": "prefer local"}],
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            local_win_resp["choices"][0]["message"]["content"],
            "from local splash"
        );
        assert_eq!(*local_splash_hits.lock(), 1);
        assert_eq!(
            seen_requests.lock().len(),
            cloud_calls_before_local,
            "enabled cloud provider must never hijack an exact local model spec"
        );
        local_splash_srv.abort();

        // 13) Deleting cloud provider node removes both secret and exposed models
        let del_resp = client
            .delete(format!("{base}/api/nodes/deepseek"))
            .bearer_auth(local_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
        assert_eq!(state_ref.secrets().get("deepseek"), None);

        gw_srv.abort();
        upstream_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
