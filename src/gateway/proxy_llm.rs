use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{OriginalUri, State};
use axum::http::{HeaderMap, HeaderName, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use chrono::Utc;
use futures_util::Stream;
use serde::Deserialize;
use serde_json::value::RawValue;
use tracing::warn;
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState, SplashInflightLease};
use crate::ledger::{JobRecord, Ledger};
use crate::nodes::MAC_LOCAL_ID;

use super::AppState;
use super::auth::{cors_headers, json_error};
use super::error::MiraError;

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
    pub(crate) tok_per_sec: Option<f64>,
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

/// Zero-copy streaming body wrapper that measures TTFT on the first non-empty SSE delta
/// and keeps a fixed 8KB rolling byte ring decoded only once on completion or Drop.
pub(crate) struct InstrumentedStream<S> {
    inner: Pin<Box<S>>,
    pub(crate) guard: InflightGuard,
    tail_bytes: VecDeque<u8>,
    sse_line_buf: Vec<u8>,
    is_sse: bool,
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
            is_sse,
            completed_eof: false,
            finalized: false,
        }
    }

    fn inspect_sse_ttft(&mut self, chunk: &[u8]) {
        if !self.is_sse || (self.guard.ttft_ms.is_some() && self.guard.first_visible_ms.is_some()) {
            return;
        }
        for &b in chunk {
            if b == b'\n' {
                let line = std::str::from_utf8(&self.sse_line_buf)
                    .unwrap_or("")
                    .trim_end_matches('\r');
                let signal = probe_sse_line_delta(line);
                self.sse_line_buf.clear();
                if signal.has_effective || signal.has_visible {
                    let elapsed_ms = self.guard.upstream_started.elapsed().as_millis() as i64;
                    if signal.has_effective && self.guard.ttft_ms.is_none() {
                        self.guard.ttft_ms = Some(elapsed_ms);
                    }
                    if signal.has_visible && self.guard.first_visible_ms.is_none() {
                        self.guard.first_visible_ms = Some(elapsed_ms);
                    }
                    if self.guard.ttft_ms.is_some() && self.guard.first_visible_ms.is_some() {
                        self.sse_line_buf.shrink_to_fit();
                        return;
                    }
                }
            } else if self.sse_line_buf.len() < MAX_SSE_LINE_PROBE_BYTES {
                self.sse_line_buf.push(b);
            }
        }
    }

    fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        if !self.tail_bytes.is_empty() {
            let slice = self.tail_bytes.make_contiguous();
            let tail = String::from_utf8_lossy(slice);
            extract_usage_from_tail(&tail, &mut self.guard);
        }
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
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !chunk.is_empty() {
                    this.inspect_sse_ttft(&chunk);
                    push_tail_bytes(&mut this.tail_bytes, &chunk);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                this.guard.status_ok = false;
                this.finalize();
                Poll::Ready(Some(Err(std::io::Error::other(err))))
            }
            Poll::Ready(None) => {
                this.completed_eof = true;
                this.finalize();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

fn extract_usage_from_tail(tail: &str, guard: &mut InflightGuard) {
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
            if guard.prompt_tokens.is_none()
                && let Some(usage) = val.get("usage")
                && usage.is_object()
            {
                guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
                guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
            }
            if guard.tok_per_sec.is_none()
                && let Some(timings) = val.get("timings")
                && let Some(tps) = timings
                    .get("predicted_per_second")
                    .or_else(|| timings.get("tokens_per_second"))
                    .and_then(|v| v.as_f64())
                && tps.is_finite()
                && tps > 0.0
            {
                guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
            }
            if guard.prompt_tokens.is_some() && guard.tok_per_sec.is_some() {
                return;
            }
        }
    }

    if guard.prompt_tokens.is_none()
        && let Some(usage) = extract_trailing_json_object(tail, "\"usage\"")
    {
        guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
        guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
    }
    if guard.tok_per_sec.is_none()
        && let Some(timings) = extract_trailing_json_object(tail, "\"timings\"")
        && let Some(tps) = timings
            .get("predicted_per_second")
            .or_else(|| timings.get("tokens_per_second"))
            .and_then(|v| v.as_f64())
        && tps.is_finite()
        && tps > 0.0
    {
        guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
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
                if matches!(v, "image_url" | "input_image" | "image") {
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

/// Zero-allocation, immediate short-circuit scan for `"type": "image_url" | "input_image" | "image"`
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
    inject_reasoning_none: bool,
    inject_stream_usage: bool,
) -> Result<Vec<u8>, serde_json::Error> {
    static REASONING_NONE: OnceLock<Box<RawValue>> = OnceLock::new();
    static STREAM_USAGE: OnceLock<Box<RawValue>> = OnceLock::new();

    if let Some(model_raw) = new_model_raw {
        fields.insert(Cow::Borrowed("model"), model_raw);
    }
    if inject_reasoning_none {
        let raw = REASONING_NONE
            .get_or_init(|| RawValue::from_string("\"none\"".to_string()).expect("valid raw JSON"));
        fields.insert(Cow::Borrowed("reasoning_effort"), raw.as_ref());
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
        inject_reasoning_none,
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

                let explicit_model = raw_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|trimmed| {
                        !trimmed.is_empty()
                            && !trimmed.eq_ignore_ascii_case("default")
                            && !trimmed.eq_ignore_ascii_case("auto")
                    })
                    .map(ToString::to_string);

                let requested_model =
                    explicit_model.or_else(|| state.arbiter.default_model_cached());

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
                    if fields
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
                        body.len() + 96,
                        Some(model_raw.as_ref()),
                        false,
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
                    if let Some(resolved_spec) = state.arbiter.resolve_spec(&resolved_model) {
                        let canonical_model = resolved_spec.model_id.clone();
                        // Only scan `messages` for vision parts on the cold/non-Loaded slow path;
                        // warm `Loaded` hot-path requests skip scanning entirely.
                        if !state.arbiter.is_loaded_cached(&canonical_model)
                            && fields
                                .get("messages")
                                .is_some_and(|raw| probe_messages_has_vision(raw))
                        {
                            modality = "vision".to_string();
                        }
                        model = Some(canonical_model.clone());

                        let needs_model_rewrite =
                            raw_model.as_deref() != Some(canonical_model.as_str());
                        let needs_reasoning_default =
                            path_only == "/v1/chat/completions" && !has_reasoning_effort;
                        let needs_stream_usage = path_only == "/v1/chat/completions"
                            && stream == Some(true)
                            && !has_stream_options;

                        if needs_model_rewrite || needs_reasoning_default || needs_stream_usage {
                            let owned_model = if needs_model_rewrite {
                                serde_json::to_string(&canonical_model)
                                    .and_then(RawValue::from_string)
                                    .ok()
                            } else {
                                None
                            };
                            if let Ok(encoded) = serialize_rewritten_fields(
                                &mut fields,
                                body.len() + 96,
                                owned_model.as_deref(),
                                needs_reasoning_default,
                                needs_stream_usage,
                            ) {
                                rewritten_body = Some(Bytes::from(encoded));
                            }
                        }
                    } else if state.colab.matches_unprefixed_vlm_model(&resolved_model) {
                        if fields
                            .get("messages")
                            .is_some_and(|raw| probe_messages_has_vision(raw))
                        {
                            modality = "vision".to_string();
                        }
                        let needs_model_rewrite =
                            raw_model.as_deref() != Some(resolved_model.as_str());
                        let needs_stream_usage = stream == Some(true) && !has_stream_options;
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
                                            format!("failed to encode Colab VLM model: {err}"),
                                        );
                                    }
                                }
                            } else {
                                None
                            };
                            match serialize_rewritten_fields(
                                &mut fields,
                                body.len() + 96,
                                owned_model.as_deref(),
                                false,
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
            Ok(RawTopLevel::NonObject) => {
                model = state.arbiter.default_model_cached();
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
            )
            .await;
        }
    } else {
        model = state.arbiter.default_model_cached();
    }

    let Some(model_id) = model else {
        return json_error(
            &req_headers,
            StatusCode::SERVICE_UNAVAILABLE,
            "no valid Splash models found on disk",
        );
    };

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
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let is_sse = is_event_stream_content_type(&resp_headers);
    let is_stream = req_is_stream || is_sse;
    let queue_load_ms = Some(
        upstream_started
            .saturating_duration_since(req_started)
            .as_millis() as i64,
    );

    let guard = InflightGuard {
        arbiter: Some(Arc::clone(&state.arbiter)),
        colab_vlm_lease: None,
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
        tok_per_sec: None,
        status_ok: status.is_success(),
        released: false,
    };
    inflight_lease.disarm();

    let stream = InstrumentedStream::new(resp.bytes_stream(), guard, is_sse);

    let mut builder = Response::builder().status(status);
    for (name, val) in &resp_headers {
        if is_hop_by_hop_resp_header(name) {
            continue;
        }
        builder = builder.header(name, val);
    }

    let mut final_resp = builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    cors_headers(&req_headers, final_resp.headers_mut());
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
        if is_hop_by_hop_req_header(name, true) {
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

    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let is_sse = is_event_stream_content_type(&resp_headers);
    let is_stream = req_is_stream || is_sse;
    let queue_load_ms = Some(
        upstream_started
            .saturating_duration_since(req_started)
            .as_millis() as i64,
    );

    let guard = InflightGuard {
        arbiter: None,
        colab_vlm_lease: Some(vlm_lease),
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
        tok_per_sec: None,
        status_ok: status.is_success(),
        released: false,
    };

    let stream = InstrumentedStream::new(resp.bytes_stream(), guard, is_sse);

    let mut builder = Response::builder().status(status);
    for (name, val) in &resp_headers {
        if is_hop_by_hop_resp_header(name) {
            continue;
        }
        builder = builder.header(name, val);
    }

    let mut final_resp = builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    cors_headers(&req_headers, final_resp.headers_mut());
    final_resp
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
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            fetch_inflight: Arc::new(parking_lot::Mutex::new(std::collections::HashSet::new())),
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
        };
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec);
        arbiter.set_test_catalog(specs, vec![model_id.to_string()]);
        arbiter.set_test_model_state(model_id, state);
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

        for is_stream in [true, false] {
            let body = Bytes::from(
                serde_json::json!({
                    "model": model_id,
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
}
