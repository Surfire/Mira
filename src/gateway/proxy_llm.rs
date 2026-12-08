use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use chrono::Utc;
use futures_util::Stream;
use serde::Deserialize;
use tracing::warn;
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState};
use crate::ledger::{JobRecord, Ledger};
use crate::nodes::MAC_LOCAL_ID;

use super::AppState;
use super::auth::{check_access, cors_headers, json_error};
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
    uri: Uri,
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
    pub(crate) created_at: String,
    pub(crate) ttft_ms: Option<i64>,
    pub(crate) prompt_tokens: Option<i64>,
    pub(crate) completion_tokens: Option<i64>,
    pub(crate) tok_per_sec: Option<f64>,
    pub(crate) status_ok: bool,
    pub(crate) released: bool,
}

impl InflightGuard {
    fn finish(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.colab_vlm_lease.take();
        if let Some(ref arbiter) = self.arbiter {
            arbiter.release_inflight(&self.model);
        }
        let dur_ms = self.started.elapsed().as_millis() as i64;
        let dur_sec = self.started.elapsed().as_secs_f64();
        let computed_tps = self.tok_per_sec.or_else(|| {
            self.completion_tokens.and_then(|toks| {
                let decode_sec = if let Some(ttft) = self.ttft_ms {
                    (dur_sec - (ttft as f64 / 1000.0)).max(0.01)
                } else {
                    dur_sec.max(0.01)
                };
                if toks > 0 {
                    Some(((toks as f64 / decode_sec) * 10.0).round() / 10.0)
                } else {
                    None
                }
            })
        });

        self.ledger.record_job_async(JobRecord {
            id: format!("llm-{}", &Uuid::new_v4().to_string()[..8]),
            modality: self.modality.clone(),
            node: self.node.clone(),
            model: self.model.clone(),
            status: if self.status_ok {
                "succeeded".to_string()
            } else {
                "failed".to_string()
            },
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
            gpu_seconds: Some((dur_sec * 100.0).round() / 100.0),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: None,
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

#[derive(Deserialize)]
struct SseDeltaFields<'a> {
    #[serde(default, borrow)]
    content: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning_content: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    tool_calls: Option<serde::de::IgnoredAny>,
}

pub(crate) fn sse_line_has_content_delta(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return false;
    }
    let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else {
        return false;
    };
    if payload.is_empty() || payload == "[DONE]" || !payload.starts_with('{') {
        return false;
    }
    let Ok(parsed) = serde_json::from_str::<SseDeltaProbe<'_>>(payload) else {
        return false;
    };
    parsed.choices.iter().any(|choice| {
        if choice.text.as_deref().is_some_and(|t| !t.is_empty()) {
            return true;
        }
        choice.delta.as_ref().is_some_and(|d| {
            d.content.as_deref().is_some_and(|s| !s.is_empty())
                || d.reasoning_content
                    .as_deref()
                    .is_some_and(|s| !s.is_empty())
                || d.reasoning.as_deref().is_some_and(|s| !s.is_empty())
                || d.tool_calls.is_some()
        })
    })
}

/// Zero-copy streaming body wrapper that measures TTFT on the first non-empty SSE delta
/// and keeps a fixed 8KB rolling byte ring decoded only once on completion or Drop.
pub(crate) struct InstrumentedStream<S> {
    inner: Pin<Box<S>>,
    pub(crate) guard: InflightGuard,
    tail_bytes: VecDeque<u8>,
    sse_line_buf: Vec<u8>,
    is_sse: bool,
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
            finalized: false,
        }
    }

    fn inspect_sse_ttft(&mut self, chunk: &[u8]) {
        if !self.is_sse || self.guard.ttft_ms.is_some() {
            return;
        }
        for &b in chunk {
            if b == b'\n' {
                let line = std::str::from_utf8(&self.sse_line_buf)
                    .unwrap_or("")
                    .trim_end_matches('\r');
                let hit = sse_line_has_content_delta(line);
                self.sse_line_buf.clear();
                if hit {
                    self.guard.ttft_ms = Some(self.guard.started.elapsed().as_millis() as i64);
                    self.sse_line_buf.shrink_to_fit();
                    return;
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
        self.guard.finish();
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

struct VisionPartProbe(bool);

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
                let mut is_vision = false;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    if key == "type" {
                        let val = map.next_value::<ModelField>()?;
                        if let ModelField::Valid(t) = val
                            && (t == "image_url" || t == "image")
                        {
                            is_vision = true;
                        }
                    } else {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(VisionPartProbe(is_vision))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionPartProbe(false))
            }
        }
        deserializer.deserialize_any(PartVisitor)
    }
}

struct VisionContentProbe(bool);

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
                let mut found = false;
                while let Some(part) = seq.next_element::<VisionPartProbe>()? {
                    if part.0 {
                        found = true;
                    }
                }
                Ok(VisionContentProbe(found))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionContentProbe(false))
            }
        }
        deserializer.deserialize_any(ContentVisitor)
    }
}

struct VisionMessageProbe(bool);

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
                let mut found = false;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    if key == "content" {
                        if map.next_value::<VisionContentProbe>()?.0 {
                            found = true;
                        }
                    } else {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(VisionMessageProbe(found))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionMessageProbe(false))
            }
        }
        deserializer.deserialize_any(MsgVisitor)
    }
}

struct VisionMessagesProbe(bool);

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
                let mut found = false;
                while let Some(msg) = seq.next_element::<VisionMessageProbe>()? {
                    if msg.0 {
                        found = true;
                    }
                }
                Ok(VisionMessagesProbe(found))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionMessagesProbe(false))
            }
        }
        deserializer.deserialize_any(MessagesVisitor)
    }
}

pub(crate) struct ProxyBodyHead {
    pub(crate) model: ModelField,
    pub(crate) stream: Option<bool>,
    pub(crate) has_stream_options: bool,
    pub(crate) has_reasoning_effort: bool,
    pub(crate) has_vision: bool,
}

pub(crate) enum ProxyBodyParsed {
    Object(ProxyBodyHead),
    NonObject,
}

impl<'de> Deserialize<'de> for ProxyBodyParsed {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BodyVisitor;
        impl<'de> serde::de::Visitor<'de> for BodyVisitor {
            type Value = ProxyBodyParsed;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON request body")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut model = ModelField::MissingOrNull;
                let mut stream = None;
                let mut has_stream_options = false;
                let mut has_reasoning_effort = false;
                let mut has_vision = false;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "model" => model = map.next_value::<ModelField>()?,
                        "stream" => stream = map.next_value::<OptBoolField>()?.0,
                        "stream_options" => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                            has_stream_options = true;
                        }
                        "reasoning_effort" => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                            has_reasoning_effort = true;
                        }
                        "messages" => {
                            if map.next_value::<VisionMessagesProbe>()?.0 {
                                has_vision = true;
                            }
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(ProxyBodyParsed::Object(ProxyBodyHead {
                    model,
                    stream,
                    has_stream_options,
                    has_reasoning_effort,
                    has_vision,
                }))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(ProxyBodyParsed::NonObject)
            }
        }
        deserializer.deserialize_any(BodyVisitor)
    }
}

#[inline]
fn is_hop_by_hop_req_header(name: &HeaderName, strip_auth_and_ct: bool) -> bool {
    let s = name.as_str();
    s.eq_ignore_ascii_case("host")
        || s.eq_ignore_ascii_case("origin")
        || s.eq_ignore_ascii_case("referer")
        || s.eq_ignore_ascii_case("content-length")
        || s.eq_ignore_ascii_case("connection")
        || s.eq_ignore_ascii_case("keep-alive")
        || s.eq_ignore_ascii_case("transfer-encoding")
        || s.eq_ignore_ascii_case("upgrade")
        || (strip_auth_and_ct
            && (s.eq_ignore_ascii_case("authorization") || s.eq_ignore_ascii_case("content-type")))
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
    if !check_access(&state, &req_headers) {
        return json_error(&req_headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }

    let model: Option<String>;
    let mut modality = "chat".to_string();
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
        match serde_json::from_slice::<ProxyBodyParsed>(&body) {
            Ok(ProxyBodyParsed::Object(head)) => {
                if head.has_vision {
                    modality = "vision".to_string();
                }
                let raw_model: Option<String> = match head.model {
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
                    let needs_stream_usage = head.stream == Some(true) && !head.has_stream_options;
                    return proxy_to_colab_vlm(
                        state,
                        method,
                        upstream_path,
                        req_headers,
                        body,
                        true,
                        needs_stream_usage,
                        upstream_model,
                        modality,
                    )
                    .await;
                }

                let Some(resolved_model) = requested_model else {
                    return json_error(
                        &req_headers,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no valid Splash models found on disk",
                    );
                };
                let resolved_spec = if let Some(spec) = state.arbiter.resolve_spec(&resolved_model)
                {
                    spec
                } else if state.colab.matches_unprefixed_vlm_model(&resolved_model) {
                    let needs_model_rewrite = raw_model.as_deref() != Some(resolved_model.as_str());
                    let needs_stream_usage = head.stream == Some(true) && !head.has_stream_options;
                    return proxy_to_colab_vlm(
                        state,
                        method,
                        upstream_path,
                        req_headers,
                        body,
                        needs_model_rewrite,
                        needs_stream_usage,
                        resolved_model,
                        modality,
                    )
                    .await;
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
                };

                let canonical_model = resolved_spec.model_id.clone();
                model = Some(canonical_model.clone());

                let needs_model_rewrite = raw_model.as_deref() != Some(canonical_model.as_str());
                let needs_reasoning_default =
                    path_only == "/v1/chat/completions" && !head.has_reasoning_effort;
                let needs_stream_usage = path_only == "/v1/chat/completions"
                    && head.stream == Some(true)
                    && !head.has_stream_options;

                if (needs_model_rewrite || needs_reasoning_default || needs_stream_usage)
                    && let Ok(mut payload) = serde_json::from_slice::<serde_json::Value>(&body)
                    && let Some(obj) = payload.as_object_mut()
                {
                    if needs_model_rewrite {
                        obj.insert(
                            "model".to_string(),
                            serde_json::Value::String(canonical_model),
                        );
                    }
                    if needs_reasoning_default {
                        obj.insert(
                            "reasoning_effort".to_string(),
                            serde_json::Value::String("none".to_string()),
                        );
                    }
                    if needs_stream_usage {
                        obj.insert(
                            "stream_options".to_string(),
                            serde_json::json!({ "include_usage": true }),
                        );
                    }
                    if let Ok(encoded) = serde_json::to_vec(&payload) {
                        body = Bytes::from(encoded);
                    }
                }
            }
            Ok(ProxyBodyParsed::NonObject) => {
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

    let started = Instant::now();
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

        match req_builder.send().await {
            Ok(resp) => {
                upstream_resp = Some(resp);
                break;
            }
            Err(err) if attempt == 0 => {
                warn!(model = %model_id, %err, "upstream connection failed; re-checking Splash backend");
                state.arbiter.release_inflight(&model_id);
                state.arbiter.invalidate(&model_id);
                match state.arbiter.acquire(&model_id, true).await {
                    Ok(s) => spec = s,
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
                state.arbiter.release_inflight(&model_id);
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

    let guard = InflightGuard {
        arbiter: Some(Arc::clone(&state.arbiter)),
        colab_vlm_lease: None,
        ledger: Arc::clone(&state.ledger),
        node: MAC_LOCAL_ID.to_string(),
        model: model_id,
        modality,
        started,
        created_at,
        ttft_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        tok_per_sec: None,
        status_ok: status.is_success(),
        released: false,
    };

    let is_sse = is_event_stream_content_type(&resp_headers);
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
    mut body: Bytes,
    needs_model_rewrite: bool,
    needs_stream_usage: bool,
    upstream_model: String,
    modality: String,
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
    if needs_model_rewrite || needs_stream_usage {
        let mut payload = match serde_json::from_slice::<serde_json::Value>(&body) {
            Ok(v) => v,
            Err(err) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    format!("failed to parse Colab VLM request: {err}"),
                );
            }
        };
        if let Some(obj) = payload.as_object_mut() {
            if needs_model_rewrite {
                obj.insert(
                    "model".to_string(),
                    serde_json::Value::String(upstream_model.clone()),
                );
            }
            if needs_stream_usage {
                obj.insert(
                    "stream_options".to_string(),
                    serde_json::json!({ "include_usage": true }),
                );
            }
        }
        body = match serde_json::to_vec(&payload) {
            Ok(b) => Bytes::from(b),
            Err(err) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    format!("failed to encode Colab VLM request: {err}"),
                );
            }
        };
    }

    let vlm_lease = match state.colab.acquire_vlm_lease().await {
        Ok(lease) => lease,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Colab VLM auto-wake/load failed: {err}"),
            );
        }
    };

    let started = Instant::now();
    let created_at = Utc::now().to_rfc3339();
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

    let guard = InflightGuard {
        arbiter: None,
        colab_vlm_lease: Some(vlm_lease),
        ledger: Arc::clone(&state.ledger),
        node: "colab".to_string(),
        model: format!("colab/{upstream_model}"),
        modality,
        started,
        created_at,
        ttft_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        tok_per_sec: None,
        status_ok: status.is_success(),
        released: false,
    };

    let is_sse = is_event_stream_content_type(&resp_headers);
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
