use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::value::RawValue;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

use super::auth::json_with_cors;

const SESSION_ID_HEADER: &str = "x-mira-session-id";
const MAX_SESSION_ID_CHARS: usize = 128;
const MAX_SESSION_ID_BYTES_FAST_REJECT: usize = MAX_SESSION_ID_CHARS * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillSkipReason {
    ForegroundBusy,
    PrefillBusy,
    ModelNotLoaded,
    RemoteModelUnsupported,
}

impl PrefillSkipReason {
    #[inline]
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::ForegroundBusy => "foreground_busy",
            Self::PrefillBusy => "prefill_busy",
            Self::ModelNotLoaded => "model_not_loaded",
            Self::RemoteModelUnsupported => "remote_model_unsupported",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillCancelReason {
    PreemptedByForeground,
    Superseded,
}

impl PrefillCancelReason {
    #[inline]
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::PreemptedByForeground => "preempted_by_foreground",
            Self::Superseded => "superseded",
        }
    }
}

/// Lightweight zero-dependency cancellation token backed by `AtomicBool + Notify`.
#[derive(Debug)]
pub(crate) struct CancelSignal {
    cancelled: AtomicBool,
    reason: Arc<parking_lot::Mutex<Option<PrefillCancelReason>>>,
    notify: Notify,
}

impl CancelSignal {
    pub(crate) fn new(reason: Arc<parking_lot::Mutex<Option<PrefillCancelReason>>>) -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            reason,
            notify: Notify::new(),
        }
    }

    #[inline]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn reason(&self) -> Option<PrefillCancelReason> {
        *self.reason.lock()
    }

    pub(crate) fn cancel(&self, reason: PrefillCancelReason) {
        {
            let mut guard = self.reason.lock();
            if guard.is_none() {
                *guard = Some(reason);
            }
        }
        self.cancelled.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    pub(crate) async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.notify.notified();
        tokio::pin!(notified);
        // Enable waiter registration BEFORE re-checking `cancelled` to eliminate lost wakeups.
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

#[derive(Debug)]
struct BgEntry {
    id: u64,
    session_id: Option<String>,
    cancel: Arc<CancelSignal>,
    reason: Arc<parking_lot::Mutex<Option<PrefillCancelReason>>>,
}

impl BgEntry {
    #[inline]
    fn cancel_with(&self, reason: PrefillCancelReason) {
        {
            let mut guard = self.reason.lock();
            if guard.is_none() {
                *guard = Some(reason);
            }
        }
        self.cancel.cancel(reason);
    }
}

#[derive(Debug, Default)]
struct BgState {
    next_id: u64,
    /// Currently executing background prefill holding the 1-slot semaphore permit.
    active: Option<BgEntry>,
    /// Latest superseding background prefill (same session) waiting for the active permit to drop.
    pending: Option<BgEntry>,
}

impl BgState {
    #[inline]
    fn has_any(&self) -> bool {
        self.active.is_some() || self.pending.is_some()
    }
}

/// Foreground-absolute-priority scheduler for interactive `/v1/chat/completions` vs
/// opportunistic background `POST /v1/chat/prefill`.
///
/// Uses `Ordering::SeqCst` across `interactive_inflight` and `bg_active` so the foreground
/// hot path stays completely lock-free (`0` mutex acquisitions) whenever no background
/// prefill is active, without store-load reordering races on ARM64 / Apple Silicon.
#[derive(Debug)]
pub struct InteractivePriorityGate {
    interactive_inflight: AtomicUsize,
    bg_active: AtomicBool,
    bg_semaphore: Arc<Semaphore>,
    bg_state: parking_lot::Mutex<BgState>,
}

impl Default for InteractivePriorityGate {
    fn default() -> Self {
        Self::new()
    }
}

impl InteractivePriorityGate {
    pub fn new() -> Self {
        Self {
            interactive_inflight: AtomicUsize::new(0),
            bg_active: AtomicBool::new(false),
            bg_semaphore: Arc::new(Semaphore::new(1)),
            bg_state: parking_lot::Mutex::new(BgState::default()),
        }
    }

    #[inline]
    pub(crate) fn interactive_inflight(&self) -> usize {
        self.interactive_inflight.load(Ordering::Acquire)
    }

    /// Enter an interactive foreground request.
    ///
    /// Atomically increments `interactive_inflight` and immediately preempts any active or
    /// pending background prefill (`< 1ms`). When no background prefill is active, returns
    /// without touching any mutex.
    pub(crate) fn enter_foreground(self: &Arc<Self>) -> ForegroundGuard {
        self.interactive_inflight.fetch_add(1, Ordering::SeqCst);
        if self.bg_active.load(Ordering::SeqCst) {
            let state = self.bg_state.lock();
            if let Some(ref active) = state.active {
                active.cancel_with(PrefillCancelReason::PreemptedByForeground);
            }
            if let Some(ref pending) = state.pending {
                pending.cancel_with(PrefillCancelReason::PreemptedByForeground);
            }
        }
        ForegroundGuard {
            gate: Arc::clone(self),
        }
    }

    /// Attempt to acquire the single opportunistic background prefill slot.
    ///
    /// - Never queues behind foreground traffic (`Skipped(ForegroundBusy)`).
    /// - Never queues behind a different session or anonymous session (`Skipped(PrefillBusy)`).
    /// - Coalesces rapid prefills sharing the same `Some(session_id)` by cancelling earlier
    ///   in-flight/pending tokens with `PrefillCancelReason::Superseded` so only the latest runs.
    pub(crate) async fn try_acquire_prefill(
        self: &Arc<Self>,
        session_id: Option<String>,
    ) -> PrefillAcquireOutcome {
        if self.interactive_inflight.load(Ordering::SeqCst) > 0 {
            return PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy);
        }

        let (my_id, my_cancel, my_reason) = {
            let mut state = self.bg_state.lock();
            if self.interactive_inflight.load(Ordering::SeqCst) > 0 {
                return PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy);
            }

            if let Some(ref existing_pending) = state.pending {
                let same_session =
                    session_id.is_some() && existing_pending.session_id == session_id;
                if !same_session {
                    return PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy);
                }
            } else if let Some(ref existing_active) = state.active {
                let same_session = session_id.is_some() && existing_active.session_id == session_id;
                if !same_session {
                    return PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy);
                }
            }

            if let Some(old_pending) = state.pending.take() {
                old_pending.cancel_with(PrefillCancelReason::Superseded);
            }
            if let Some(ref active) = state.active {
                active.cancel_with(PrefillCancelReason::Superseded);
            }

            state.next_id = state.next_id.wrapping_add(1).max(1);
            let id = state.next_id;
            let reason = Arc::new(parking_lot::Mutex::new(None));
            let cancel = Arc::new(CancelSignal::new(Arc::clone(&reason)));
            state.pending = Some(BgEntry {
                id,
                session_id,
                cancel: Arc::clone(&cancel),
                reason: Arc::clone(&reason),
            });
            self.bg_active.store(true, Ordering::SeqCst);

            // Re-check `interactive_inflight` after `bg_active = true` (SeqCst store-load barrier).
            if self.interactive_inflight.load(Ordering::SeqCst) > 0 {
                if state.pending.as_ref().is_some_and(|e| e.id == id) {
                    state.pending = None;
                }
                self.bg_active.store(state.has_any(), Ordering::SeqCst);
                return PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy);
            }

            (id, cancel, reason)
        };

        let mut pending_guard = PendingGuard {
            gate: self,
            id: my_id,
            promoted: false,
        };

        let acquire_res = tokio::select! {
            biased;
            () = my_cancel.cancelled() => Err(()),
            permit_res = Arc::clone(&self.bg_semaphore).acquire_owned() => Ok(permit_res),
        };

        let permit = match acquire_res {
            Err(()) => {
                let reason =
                    (*my_reason.lock()).unwrap_or(PrefillCancelReason::PreemptedByForeground);
                return PrefillAcquireOutcome::Cancelled(reason);
            }
            Ok(Ok(permit)) => permit,
            Ok(Err(_closed)) => {
                return PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy);
            }
        };

        {
            let mut state = self.bg_state.lock();
            if my_cancel.is_cancelled() {
                let reason =
                    (*my_reason.lock()).unwrap_or(PrefillCancelReason::PreemptedByForeground);
                drop(state);
                drop(permit);
                return PrefillAcquireOutcome::Cancelled(reason);
            }
            if self.interactive_inflight.load(Ordering::SeqCst) > 0 {
                drop(state);
                drop(permit);
                return PrefillAcquireOutcome::Cancelled(
                    PrefillCancelReason::PreemptedByForeground,
                );
            }

            let Some(entry) = state.pending.take_if(|e| e.id == my_id) else {
                let reason = (*my_reason.lock()).unwrap_or(PrefillCancelReason::Superseded);
                drop(state);
                drop(permit);
                return PrefillAcquireOutcome::Cancelled(reason);
            };

            state.active = Some(entry);
            self.bg_active.store(true, Ordering::SeqCst);
            pending_guard.promoted = true;
        }

        PrefillAcquireOutcome::Acquired(PrefillPermit {
            _permit: permit,
            gate: Arc::clone(self),
            id: my_id,
            cancel: my_cancel,
        })
    }
}

/// RAII cleanup guard ensuring an unpromoted `pending` slot is never leaked if `try_acquire_prefill`
/// is cancelled, preempted, or aborted mid-await by a disconnected HTTP client.
struct PendingGuard<'a> {
    gate: &'a InteractivePriorityGate,
    id: u64,
    promoted: bool,
}

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        if self.promoted {
            return;
        }
        let mut state = self.gate.bg_state.lock();
        if state.pending.as_ref().is_some_and(|e| e.id == self.id) {
            state.pending = None;
        }
        self.gate.bg_active.store(state.has_any(), Ordering::SeqCst);
    }
}

/// RAII guard tracking a live foreground request.
#[derive(Debug)]
pub(crate) struct ForegroundGuard {
    gate: Arc<InteractivePriorityGate>,
}

impl Drop for ForegroundGuard {
    fn drop(&mut self) {
        self.gate
            .interactive_inflight
            .fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
pub(crate) enum PrefillAcquireOutcome {
    Acquired(PrefillPermit),
    Skipped(PrefillSkipReason),
    Cancelled(PrefillCancelReason),
}

/// RAII permit holding the single background prefill execution slot.
#[derive(Debug)]
pub(crate) struct PrefillPermit {
    _permit: OwnedSemaphorePermit,
    gate: Arc<InteractivePriorityGate>,
    id: u64,
    cancel: Arc<CancelSignal>,
}

impl PrefillPermit {
    #[inline]
    pub(crate) fn cancel_signal(&self) -> &Arc<CancelSignal> {
        &self.cancel
    }

    #[inline]
    pub(crate) fn cancel_reason(&self) -> Option<PrefillCancelReason> {
        self.cancel.reason()
    }
}

impl Drop for PrefillPermit {
    fn drop(&mut self) {
        // Runs BEFORE `_permit` field is dropped, ensuring `state.active` is cleared
        // before the underlying semaphore permit is handed to any waiting task.
        let mut state = self.gate.bg_state.lock();
        if state.active.as_ref().is_some_and(|e| e.id == self.id) {
            state.active = None;
        }
        self.gate.bg_active.store(state.has_any(), Ordering::SeqCst);
    }
}

struct WithRewrittenModel<'a, 'k, 'v> {
    fields: &'a BTreeMap<Cow<'k, str>, &'v RawValue>,
    model: &'a RawValue,
}

impl Serialize for WithRewrittenModel<'_, '_, '_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let len = self.fields.len() + usize::from(!self.fields.contains_key("model"));
        let mut map = serializer.serialize_map(Some(len))?;
        let mut emitted_model = false;
        for (k, v) in self.fields {
            if !emitted_model && k.as_ref() >= "model" {
                map.serialize_entry("model", self.model)?;
                emitted_model = true;
                if k.as_ref() == "model" {
                    continue;
                }
            }
            map.serialize_entry(k, v)?;
        }
        if !emitted_model {
            map.serialize_entry("model", self.model)?;
        }
        map.end()
    }
}

/// Rewrite a parsed top-level JSON request map into a minimal 1-token non-streaming
/// prompt-cache prefill payload while keeping prompt-template prefix inputs (`messages`,
/// `tools`, `reasoning_effort`) 100% aligned with `/v1/chat/completions`.
pub(crate) fn build_prefill_upstream_body(
    fields: &mut BTreeMap<Cow<'_, str>, &RawValue>,
    canonical_model: &str,
    needs_model_rewrite: bool,
    has_reasoning_effort: bool,
    default_reasoning_effort: &str,
    capacity_hint: usize,
) -> Result<Vec<u8>, serde_json::Error> {
    static MAX_TOKENS_ONE: OnceLock<Box<RawValue>> = OnceLock::new();
    static STREAM_FALSE: OnceLock<Box<RawValue>> = OnceLock::new();
    static TEMP_ZERO: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_NONE: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_LOW: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_MEDIUM: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_HIGH: OnceLock<Box<RawValue>> = OnceLock::new();
    static REASONING_XHIGH: OnceLock<Box<RawValue>> = OnceLock::new();

    fields.remove("max_completion_tokens");
    fields.remove("stream_options");

    let max_tokens_raw = MAX_TOKENS_ONE
        .get_or_init(|| RawValue::from_string("1".to_string()).expect("valid raw JSON"));
    let stream_false_raw = STREAM_FALSE
        .get_or_init(|| RawValue::from_string("false".to_string()).expect("valid raw JSON"));
    let temp_zero_raw =
        TEMP_ZERO.get_or_init(|| RawValue::from_string("0.0".to_string()).expect("valid raw JSON"));

    fields.insert(Cow::Borrowed("max_tokens"), max_tokens_raw.as_ref());
    fields.insert(Cow::Borrowed("stream"), stream_false_raw.as_ref());
    fields.insert(Cow::Borrowed("temperature"), temp_zero_raw.as_ref());

    if !has_reasoning_effort {
        let raw: &'static RawValue = match default_reasoning_effort {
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

    let mut out = Vec::with_capacity(capacity_hint);
    if needs_model_rewrite {
        let model_raw = RawValue::from_string(serde_json::to_string(canonical_model)?)?;
        serde_json::to_writer(
            &mut out,
            &WithRewrittenModel {
                fields,
                model: model_raw.as_ref(),
            },
        )?;
    } else {
        serde_json::to_writer(&mut out, fields)?;
    }
    Ok(out)
}

#[inline]
fn json_val_as_i64(v: &serde_json::Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_u64().and_then(|n| i64::try_from(n).ok()))
        .or_else(|| {
            v.as_f64()
                .filter(|f| {
                    f.is_finite()
                        && *f >= 0.0
                        && *f <= (i64::MAX as f64)
                        && ((*f as i64 as f64) - *f).abs() < f64::EPSILON
                })
                .map(|f| f as i64)
        })
}

/// Extract `(prompt_tokens, cached_tokens)` from an upstream prefill JSON response.
/// Reads `usage.prompt_tokens`, and `usage.prompt_tokens_details.cached_tokens`
/// falling back to `timings.cache_n`.
pub(crate) fn extract_prefill_usage_metrics(body: &[u8]) -> (Option<i64>, Option<i64>) {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return (None, None);
    };
    let usage = val.get("usage");
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(json_val_as_i64);
    let cached_tokens = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(json_val_as_i64)
        .or_else(|| {
            val.get("timings")
                .and_then(|t| t.get("cache_n"))
                .and_then(json_val_as_i64)
        });
    (prompt_tokens, cached_tokens)
}

pub(crate) fn prefill_skipped_response(
    req_headers: &HeaderMap,
    reason: PrefillSkipReason,
) -> Response {
    json_with_cors(
        req_headers,
        StatusCode::ACCEPTED,
        serde_json::json!({
            "ok": false,
            "skipped": true,
            "cancelled": false,
            "reason": reason.as_str(),
        }),
    )
}

pub(crate) fn prefill_cancelled_response(
    req_headers: &HeaderMap,
    reason: PrefillCancelReason,
    prefill_ms: u64,
) -> Response {
    json_with_cors(
        req_headers,
        StatusCode::ACCEPTED,
        serde_json::json!({
            "ok": false,
            "skipped": false,
            "cancelled": true,
            "reason": reason.as_str(),
            "prefill_ms": prefill_ms,
        }),
    )
}

pub(crate) fn prefill_ok_response(
    req_headers: &HeaderMap,
    prefill_ms: u64,
    prompt_tokens: Option<i64>,
    cached_tokens: Option<i64>,
    vision_cache_hits: usize,
) -> Response {
    json_with_cors(
        req_headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "prefill_ms": prefill_ms,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "vision_cache_hits": vision_cache_hits,
            "cancelled": false,
        }),
    )
}

/// Read `X-Mira-Session-Id` header (trimmed, non-empty, <= 128 characters, no control chars).
pub(crate) fn extract_session_id(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(SESSION_ID_HEADER)?.to_str().ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_SESSION_ID_BYTES_FAST_REJECT {
        return None;
    }
    let mut char_count = 0usize;
    for ch in trimmed.chars() {
        if ch.is_control() {
            return None;
        }
        char_count += 1;
        if char_count > MAX_SESSION_ID_CHARS {
            return None;
        }
    }
    Some(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    use axum::body::to_bytes;
    use axum::http::{HeaderValue, header};
    use tokio::sync::{Barrier, oneshot};

    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn types_are_send_sync_static() {
        assert_send_sync_static::<InteractivePriorityGate>();
        assert_send_sync_static::<ForegroundGuard>();
        assert_send_sync_static::<PrefillPermit>();
        assert_send_sync_static::<CancelSignal>();
    }

    #[tokio::test]
    async fn foreground_preempts_inflight_prefill_under_5ms_and_releases_cleanly() {
        let gate = Arc::new(InteractivePriorityGate::new());
        let (started_tx, started_rx) = oneshot::channel::<()>();

        let bg_gate = Arc::clone(&gate);
        let bg_task = tokio::spawn(async move {
            let outcome = bg_gate
                .try_acquire_prefill(Some("sess-alpha".to_string()))
                .await;
            let PrefillAcquireOutcome::Acquired(permit) = outcome else {
                panic!("expected prefill permit acquisition, got {outcome:?}");
            };
            let _ = started_tx.send(());
            tokio::select! {
                biased;
                () = permit.cancel_signal().cancelled() => {
                    permit.cancel_reason()
                }
                () = tokio::time::sleep(Duration::from_secs(5)) => {
                    None
                }
            }
        });

        started_rx.await.expect("background task started");
        let t0 = Instant::now();
        let fg_guard = gate.enter_foreground();
        assert_eq!(gate.interactive_inflight(), 1);

        let cancel_reason = bg_task.await.expect("background task joined");
        let preempt_elapsed = t0.elapsed();
        assert_eq!(
            cancel_reason,
            Some(PrefillCancelReason::PreemptedByForeground)
        );
        assert!(
            preempt_elapsed < Duration::from_millis(5),
            "expected foreground preemption < 5ms, took {preempt_elapsed:?}"
        );

        // While ForegroundGuard is alive, subsequent prefill is immediately skipped.
        let while_busy = gate
            .try_acquire_prefill(Some("sess-alpha".to_string()))
            .await;
        assert!(matches!(
            while_busy,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy)
        ));

        // Dropping ForegroundGuard restores inflight=0 and allows subsequent prefill.
        drop(fg_guard);
        assert_eq!(gate.interactive_inflight(), 0);

        let after_fg = gate
            .try_acquire_prefill(Some("sess-beta".to_string()))
            .await;
        assert!(matches!(after_fg, PrefillAcquireOutcome::Acquired(_)));
    }

    #[tokio::test]
    async fn foreground_active_skips_prefill_immediately_and_survives_panic() {
        let gate = Arc::new(InteractivePriorityGate::new());

        let fg1 = gate.enter_foreground();
        let fg2 = gate.enter_foreground();
        assert_eq!(gate.interactive_inflight(), 2);

        let t0 = Instant::now();
        let out_named = gate.try_acquire_prefill(Some("sess-1".to_string())).await;
        let out_anon = gate.try_acquire_prefill(None).await;
        assert!(t0.elapsed() < Duration::from_millis(5));
        assert!(matches!(
            out_named,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy)
        ));
        assert!(matches!(
            out_anon,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy)
        ));

        drop(fg1);
        assert_eq!(gate.interactive_inflight(), 1);
        assert!(matches!(
            gate.try_acquire_prefill(None).await,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::ForegroundBusy)
        ));

        drop(fg2);
        assert_eq!(gate.interactive_inflight(), 0);

        // Verify RAII unwind safety if a foreground task panics.
        let panic_gate = Arc::clone(&gate);
        let panic_join = tokio::spawn(async move {
            let _guard = panic_gate.enter_foreground();
            panic!("simulated foreground panic");
        })
        .await;
        assert!(panic_join.expect_err("expected panic").is_panic());
        assert_eq!(gate.interactive_inflight(), 0);

        let post_panic = gate.try_acquire_prefill(None).await;
        assert!(matches!(post_panic, PrefillAcquireOutcome::Acquired(_)));
    }

    #[tokio::test]
    async fn same_session_five_rapid_prefills_execute_only_latest_one() {
        let gate = Arc::new(InteractivePriorityGate::new());
        let completed = Arc::new(AtomicUsize::new(0));
        let superseded = Arc::new(AtomicUsize::new(0));
        let completed_idx = Arc::new(AtomicUsize::new(0));

        let (first_started_tx, first_started_rx) = oneshot::channel::<()>();
        let mut handles = Vec::with_capacity(5);

        // Launch request #1 first so it holds the active permit, then fire #2..=#5 rapidly.
        {
            let gate = Arc::clone(&gate);
            let completed = Arc::clone(&completed);
            let superseded = Arc::clone(&superseded);
            let completed_idx = Arc::clone(&completed_idx);
            handles.push(tokio::spawn(async move {
                match gate
                    .try_acquire_prefill(Some("session-rapid".to_string()))
                    .await
                {
                    PrefillAcquireOutcome::Acquired(permit) => {
                        let _ = first_started_tx.send(());
                        tokio::select! {
                            biased;
                            () = permit.cancel_signal().cancelled() => {
                                assert_eq!(
                                    permit.cancel_reason(),
                                    Some(PrefillCancelReason::Superseded)
                                );
                                superseded.fetch_add(1, Ordering::SeqCst);
                            }
                            () = tokio::time::sleep(Duration::from_millis(60)) => {
                                completed.fetch_add(1, Ordering::SeqCst);
                                completed_idx.store(1, Ordering::SeqCst);
                            }
                        }
                    }
                    PrefillAcquireOutcome::Cancelled(reason) => {
                        assert_eq!(reason, PrefillCancelReason::Superseded);
                        superseded.fetch_add(1, Ordering::SeqCst);
                    }
                    other => panic!("unexpected outcome for req #1: {other:?}"),
                }
            }));
        }

        first_started_rx.await.expect("req #1 acquired permit");

        for idx in 2..=5 {
            let gate = Arc::clone(&gate);
            let completed = Arc::clone(&completed);
            let superseded = Arc::clone(&superseded);
            let completed_idx = Arc::clone(&completed_idx);
            // Yield between spawns so arrival order #2 -> #3 -> #4 -> #5 is deterministic,
            // while #1 is still occupying the active slot (60ms simulated upstream).
            handles.push(tokio::spawn(async move {
                match gate
                    .try_acquire_prefill(Some("session-rapid".to_string()))
                    .await
                {
                    PrefillAcquireOutcome::Acquired(permit) => {
                        tokio::select! {
                            biased;
                            () = permit.cancel_signal().cancelled() => {
                                assert_eq!(
                                    permit.cancel_reason(),
                                    Some(PrefillCancelReason::Superseded)
                                );
                                superseded.fetch_add(1, Ordering::SeqCst);
                            }
                            () = tokio::time::sleep(Duration::from_millis(20)) => {
                                completed.fetch_add(1, Ordering::SeqCst);
                                completed_idx.store(idx, Ordering::SeqCst);
                            }
                        }
                    }
                    PrefillAcquireOutcome::Cancelled(reason) => {
                        assert_eq!(reason, PrefillCancelReason::Superseded);
                        superseded.fetch_add(1, Ordering::SeqCst);
                    }
                    other => panic!("unexpected outcome for req #{idx}: {other:?}"),
                }
            }));
            tokio::task::yield_now().await;
        }

        for h in handles {
            h.await.expect("prefill task joined");
        }

        assert_eq!(completed.load(Ordering::SeqCst), 1);
        assert_eq!(superseded.load(Ordering::SeqCst), 4);
        assert_eq!(completed_idx.load(Ordering::SeqCst), 5);

        // Also stress simultaneous 5-way barrier burst on the same session:
        // strictly 1 completes and 4 are cancelled with `Superseded`, zero deadlock.
        let burst_completed = Arc::new(AtomicUsize::new(0));
        let burst_superseded = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(5));
        let mut burst_handles = Vec::with_capacity(5);
        for _ in 0..5 {
            let gate = Arc::clone(&gate);
            let barrier = Arc::clone(&barrier);
            let burst_completed = Arc::clone(&burst_completed);
            let burst_superseded = Arc::clone(&burst_superseded);
            burst_handles.push(tokio::spawn(async move {
                barrier.wait().await;
                match gate
                    .try_acquire_prefill(Some("session-burst".to_string()))
                    .await
                {
                    PrefillAcquireOutcome::Acquired(permit) => {
                        tokio::select! {
                            biased;
                            () = permit.cancel_signal().cancelled() => {
                                assert_eq!(
                                    permit.cancel_reason(),
                                    Some(PrefillCancelReason::Superseded)
                                );
                                burst_superseded.fetch_add(1, Ordering::SeqCst);
                            }
                            () = tokio::time::sleep(Duration::from_millis(25)) => {
                                burst_completed.fetch_add(1, Ordering::SeqCst);
                            }
                        }
                    }
                    PrefillAcquireOutcome::Cancelled(reason) => {
                        assert_eq!(reason, PrefillCancelReason::Superseded);
                        burst_superseded.fetch_add(1, Ordering::SeqCst);
                    }
                    other => panic!("unexpected burst outcome: {other:?}"),
                }
            }));
        }
        for h in burst_handles {
            h.await.expect("burst task joined");
        }
        assert_eq!(burst_completed.load(Ordering::SeqCst), 1);
        assert_eq!(burst_superseded.load(Ordering::SeqCst), 4);

        // Permit cleanly released afterwards.
        assert!(matches!(
            gate.try_acquire_prefill(None).await,
            PrefillAcquireOutcome::Acquired(_)
        ));
    }

    #[tokio::test]
    async fn different_sessions_or_missing_session_id_return_prefill_busy_immediately() {
        let gate = Arc::new(InteractivePriorityGate::new());

        let PrefillAcquireOutcome::Acquired(permit_s1) =
            gate.try_acquire_prefill(Some("sess-1".to_string())).await
        else {
            panic!("expected sess-1 to acquire permit");
        };

        let t0 = Instant::now();
        let diff_sess = gate.try_acquire_prefill(Some("sess-2".to_string())).await;
        let missing_sess = gate.try_acquire_prefill(None).await;
        assert!(t0.elapsed() < Duration::from_millis(5));
        assert!(matches!(
            diff_sess,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy)
        ));
        assert!(matches!(
            missing_sess,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy)
        ));
        assert!(!permit_s1.cancel_signal().is_cancelled());

        drop(permit_s1);

        // Anonymous prefill (`session_id = None`) must ALSO reject concurrent `None` without superseding.
        let PrefillAcquireOutcome::Acquired(permit_anon) = gate.try_acquire_prefill(None).await
        else {
            panic!("expected anonymous prefill to acquire free slot");
        };
        assert!(matches!(
            gate.try_acquire_prefill(None).await,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy)
        ));
        assert!(matches!(
            gate.try_acquire_prefill(Some("sess-1".to_string())).await,
            PrefillAcquireOutcome::Skipped(PrefillSkipReason::PrefillBusy)
        ));
        assert!(!permit_anon.cancel_signal().is_cancelled());

        drop(permit_anon);
    }

    #[tokio::test]
    async fn aborted_pending_waiter_cleans_up_pending_slot_without_leaking() {
        let gate = Arc::new(InteractivePriorityGate::new());

        let PrefillAcquireOutcome::Acquired(permit1) = gate
            .try_acquire_prefill(Some("sess-abort".to_string()))
            .await
        else {
            panic!("expected permit1");
        };

        // Spawn same-session waiter #2 (supersedes #1, waits for permit1 to drop), then abort #2!
        let waiter_gate = Arc::clone(&gate);
        let waiter = tokio::spawn(async move {
            waiter_gate
                .try_acquire_prefill(Some("sess-abort".to_string()))
                .await
        });
        tokio::task::yield_now().await;
        assert!(permit1.cancel_signal().is_cancelled());
        waiter.abort();
        let _ = waiter.await;

        // Now drop permit1; neither active nor pending should remain stuck.
        drop(permit1);

        let next = gate
            .try_acquire_prefill(Some("other-session".to_string()))
            .await;
        assert!(matches!(next, PrefillAcquireOutcome::Acquired(_)));
    }

    #[test]
    fn build_prefill_upstream_body_enforces_prefill_fields_and_reasoning_effort_rules() {
        // Case 1: absent reasoning_effort -> injects "none", rewrites model, strips stream_options & max_completion_tokens
        let raw_in = br#"{
            "model": "auto",
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 2048,
            "max_completion_tokens": 4096,
            "temperature": 0.7,
            "top_p": 0.95,
            "messages": [{"role": "user", "content": "Warm my KV cache"}]
        }"#;
        let mut fields: BTreeMap<Cow<'_, str>, &RawValue> =
            serde_json::from_slice(raw_in).expect("parse raw map");

        let out_bytes = build_prefill_upstream_body(
            &mut fields,
            "Qwen/Qwen3.5-35B-A3B",
            true,
            false,
            "none",
            raw_in.len() + 96,
        )
        .expect("build prefill body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&out_bytes).expect("valid output json");

        assert_eq!(parsed["model"], "Qwen/Qwen3.5-35B-A3B");
        assert_eq!(parsed["max_tokens"], 1);
        assert_eq!(parsed["stream"], false);
        assert_eq!(parsed["temperature"], 0.0);
        assert_eq!(parsed["reasoning_effort"], "none");
        assert_eq!(parsed["top_p"], 0.95);
        assert_eq!(parsed["messages"][0]["content"], "Warm my KV cache");
        assert!(parsed.get("max_completion_tokens").is_none());
        assert!(parsed.get("stream_options").is_none());
        assert!(
            std::str::from_utf8(&out_bytes)
                .unwrap()
                .contains("\"temperature\":0.0")
        );

        // Case 2: explicit reasoning_effort="low" is preserved verbatim; model untouched when needs_model_rewrite=false
        let raw_low = br#"{
            "model": "Qwen/Qwen3.5-35B-A3B",
            "reasoning_effort": "low",
            "max_completion_tokens": 512,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "Think lightly"}]
        }"#;
        let mut fields_low: BTreeMap<Cow<'_, str>, &RawValue> =
            serde_json::from_slice(raw_low).expect("parse raw_low");

        let out_low = build_prefill_upstream_body(
            &mut fields_low,
            "Qwen/Qwen3.5-35B-A3B",
            false,
            true,
            "none",
            raw_low.len() + 96,
        )
        .expect("build prefill body with explicit reasoning_effort");
        let parsed_low: serde_json::Value =
            serde_json::from_slice(&out_low).expect("valid low json");

        assert_eq!(parsed_low["model"], "Qwen/Qwen3.5-35B-A3B");
        assert_eq!(parsed_low["reasoning_effort"], "low");
        assert_eq!(parsed_low["max_tokens"], 1);
        assert_eq!(parsed_low["stream"], false);
        assert_eq!(parsed_low["temperature"], 0.0);
        assert!(parsed_low.get("max_completion_tokens").is_none());
        assert!(parsed_low.get("stream_options").is_none());

        // Case 3: omitted "model" key with needs_model_rewrite=true inserts canonical_model cleanly
        let raw_no_model = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let mut fields_no_model: BTreeMap<Cow<'_, str>, &RawValue> =
            serde_json::from_slice(raw_no_model).expect("parse raw_no_model");
        let out_no_model = build_prefill_upstream_body(
            &mut fields_no_model,
            "Qwen/Qwen3-8B",
            true,
            false,
            "none",
            raw_no_model.len() + 96,
        )
        .expect("build prefill body without input model");
        let parsed_no_model: serde_json::Value =
            serde_json::from_slice(&out_no_model).expect("valid json");
        assert_eq!(parsed_no_model["model"], "Qwen/Qwen3-8B");
        assert_eq!(parsed_no_model["reasoning_effort"], "none");
        assert_eq!(parsed_no_model["max_tokens"], 1);

        // Case 4: Muse Glimmer default_reasoning_effort="low" injects "low" when omitted
        let mut fields_glimmer: BTreeMap<Cow<'_, str>, &RawValue> =
            serde_json::from_slice(raw_no_model).expect("parse raw_no_model");
        let out_glimmer = build_prefill_upstream_body(
            &mut fields_glimmer,
            "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
            true,
            false,
            "low",
            raw_no_model.len() + 96,
        )
        .expect("build prefill body for Muse Glimmer");
        let parsed_glimmer: serde_json::Value =
            serde_json::from_slice(&out_glimmer).expect("valid json");
        assert_eq!(parsed_glimmer["reasoning_effort"], "low");
    }

    #[test]
    fn extract_prefill_usage_metrics_supports_prompt_tokens_details_and_timings_cache_n() {
        let openai_style = br#"{
            "id": "chatcmpl-1",
            "usage": {
                "prompt_tokens": 1024,
                "completion_tokens": 1,
                "total_tokens": 1025,
                "prompt_tokens_details": {
                    "cached_tokens": 896
                }
            }
        }"#;
        assert_eq!(
            extract_prefill_usage_metrics(openai_style),
            (Some(1024), Some(896))
        );

        let llamacpp_timings_style = br#"{
            "id": "chatcmpl-2",
            "usage": {
                "prompt_tokens": 640,
                "completion_tokens": 1
            },
            "timings": {
                "cache_n": 512,
                "prompt_n": 128,
                "prompt_ms": 18.4
            }
        }"#;
        assert_eq!(
            extract_prefill_usage_metrics(llamacpp_timings_style),
            (Some(640), Some(512))
        );

        // Prefers prompt_tokens_details.cached_tokens when both are present.
        let both_style = br#"{
            "usage": {
                "prompt_tokens": 500,
                "prompt_tokens_details": { "cached_tokens": 400 }
            },
            "timings": { "cache_n": 300 }
        }"#;
        assert_eq!(
            extract_prefill_usage_metrics(both_style),
            (Some(500), Some(400))
        );

        let no_cache_info = br#"{"usage":{"prompt_tokens":120}}"#;
        assert_eq!(
            extract_prefill_usage_metrics(no_cache_info),
            (Some(120), None)
        );
        assert_eq!(extract_prefill_usage_metrics(b"not-json"), (None, None));
    }

    #[tokio::test]
    async fn response_builders_and_session_id_extractor_match_contracts() {
        let mut headers = HeaderMap::new();
        assert_eq!(extract_session_id(&headers), None);

        headers.insert("X-Mira-Session-Id", HeaderValue::from_static("   "));
        assert_eq!(extract_session_id(&headers), None);

        headers.insert(
            "X-Mira-Session-Id",
            HeaderValue::from_static("  ego-tab-42  "),
        );
        assert_eq!(extract_session_id(&headers).as_deref(), Some("ego-tab-42"));

        let exact_128 = "a".repeat(128);
        headers.insert(
            "X-Mira-Session-Id",
            HeaderValue::from_str(&exact_128).unwrap(),
        );
        assert_eq!(extract_session_id(&headers), Some(exact_128));

        let too_long_129 = "a".repeat(129);
        headers.insert(
            "X-Mira-Session-Id",
            HeaderValue::from_str(&too_long_129).unwrap(),
        );
        assert_eq!(extract_session_id(&headers), None);

        headers.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:5173"),
        );

        for (reason, expected_str) in [
            (PrefillSkipReason::ForegroundBusy, "foreground_busy"),
            (PrefillSkipReason::PrefillBusy, "prefill_busy"),
            (PrefillSkipReason::ModelNotLoaded, "model_not_loaded"),
            (
                PrefillSkipReason::RemoteModelUnsupported,
                "remote_model_unsupported",
            ),
        ] {
            let resp = prefill_skipped_response(&headers, reason);
            assert_eq!(resp.status(), StatusCode::ACCEPTED);
            assert_eq!(
                resp.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .and_then(|v| v.to_str().ok()),
                Some("http://127.0.0.1:5173")
            );
            let body = to_bytes(resp.into_body(), 4096).await.unwrap();
            let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                val,
                serde_json::json!({
                    "ok": false,
                    "skipped": true,
                    "cancelled": false,
                    "reason": expected_str,
                })
            );
        }

        for (reason, expected_str) in [
            (
                PrefillCancelReason::PreemptedByForeground,
                "preempted_by_foreground",
            ),
            (PrefillCancelReason::Superseded, "superseded"),
        ] {
            let resp = prefill_cancelled_response(&headers, reason, 17);
            assert_eq!(resp.status(), StatusCode::ACCEPTED);
            let body = to_bytes(resp.into_body(), 4096).await.unwrap();
            let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                val,
                serde_json::json!({
                    "ok": false,
                    "skipped": false,
                    "cancelled": true,
                    "reason": expected_str,
                    "prefill_ms": 17,
                })
            );
        }

        let ok_resp = prefill_ok_response(&headers, 42, Some(1536), Some(1280), 2);
        assert_eq!(ok_resp.status(), StatusCode::OK);
        assert_eq!(
            ok_resp
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:5173")
        );
        let ok_body = to_bytes(ok_resp.into_body(), 4096).await.unwrap();
        let ok_val: serde_json::Value = serde_json::from_slice(&ok_body).unwrap();
        assert_eq!(
            ok_val,
            serde_json::json!({
                "ok": true,
                "prefill_ms": 42,
                "prompt_tokens": 1536,
                "cached_tokens": 1280,
                "vision_cache_hits": 2,
                "cancelled": false,
            })
        );
    }
}
