use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(test)]
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

const MAX_SPLASH_LOG_BYTES: u64 = 10 * 1024 * 1024;
const SPLASH_POLL_INITIAL_MS: u64 = 50;
const SPLASH_POLL_MAX_MS: u64 = 400;
const ADAPTIVE_ACTIVATIONS_MIN_APPLE_SILICON_GEN: u8 = 5;
const ADAPTIVE_HIGH_CONCURRENCY_MIN_MEM_GIB: u64 = 96;
const ADAPTIVE_HIGH_CONCURRENCY_LANES: u8 = 4;
const MAX_CONCURRENT_REQUESTS_LEGACY_18X: u8 = 8;
const MAX_CONCURRENT_REQUESTS_19PLUS: u8 = 64;
const PERSISTENT_CACHE_MIN_FREE_DISK_GIB: u64 = 150;
const PERSISTENT_CACHE_MAX_DISK_SIZE: &str = "64G";
const PERSISTENT_CACHE_HISTORY_SPACING: &str = "4K";

use anyhow::{Context, Result, anyhow};
use futures_util::future::join_all;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{info, warn};

use crate::config::{LlmConfig, MiraConfig, expand_tilde, parse_duration_secs};
use crate::discovery::{DiscoveryOptions, ModelSpec, SkippedModel, discover_models_with_options};
use crate::model_assets::{ModelAssetEntry, ModelAssetSummary, compute_mac_asset_graph};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    Loaded,
    Releasing,
    Released,
    Stopped,
}

impl ResidencyState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Releasing => "releasing",
            Self::Released => "released",
            Self::Stopped => "stopped",
        }
    }
}

/// Pure, deterministic state machine for `max_hot` LRU eviction, `pinned` protection,
/// `pinned_intent` / `retiring` preservation across transient catalog misses,
/// and `inflight` request safety. Tested exhaustively via unit and property tests.
#[derive(Debug, Clone)]
pub struct ArbiterCore {
    pub max_hot: usize,
    pub pinned: HashSet<String>,
    pub pinned_intent: HashSet<String>,
    pub retiring: HashSet<String>,
    pub states: BTreeMap<String, ResidencyState>,
    pub inflight: HashMap<String, usize>,
    pub last_used_tick: HashMap<String, u64>,
    pub last_used_at: HashMap<String, Instant>,
    tick: u64,
}

impl ArbiterCore {
    pub fn new(max_hot: usize, pinned: impl IntoIterator<Item = String>) -> Self {
        let pinned_set: HashSet<String> = pinned.into_iter().collect();
        Self {
            max_hot,
            pinned: pinned_set.clone(),
            pinned_intent: pinned_set,
            retiring: HashSet::new(),
            states: BTreeMap::new(),
            inflight: HashMap::new(),
            last_used_tick: HashMap::new(),
            last_used_at: HashMap::new(),
            tick: 0,
        }
    }

    fn purge_model(&mut self, id: &str) {
        self.states.remove(id);
        self.inflight.remove(id);
        self.last_used_tick.remove(id);
        self.last_used_at.remove(id);
        self.pinned.remove(id);
        self.retiring.remove(id);
    }

    fn cleanup_retiring_if_drained(&mut self, model: &str) -> bool {
        if self.retiring.contains(model)
            && self.inflight_count(model) == 0
            && matches!(
                self.states.get(model),
                Some(ResidencyState::Stopped | ResidencyState::Released)
            )
        {
            self.purge_model(model);
            true
        } else {
            false
        }
    }

    pub fn sync_catalog(&mut self, ids: &[String]) -> Vec<String> {
        let valid: HashSet<&String> = ids.iter().collect();
        let missing: Vec<String> = self
            .states
            .keys()
            .filter(|id| !valid.contains(id))
            .cloned()
            .collect();
        let mut removed = Vec::new();
        for id in missing {
            let active_or_loaded = self.inflight_count(&id) > 0
                || matches!(
                    self.states.get(&id),
                    Some(ResidencyState::Loaded | ResidencyState::Releasing)
                );
            if active_or_loaded {
                // Keep active/loaded models in state, inflight, and pin maps until drained/released,
                // while marking them retiring so no new allocations are handed out.
                self.retiring.insert(id);
            } else {
                // Idle stopped/released models are removed from active state & active pins,
                // while `pinned_intent` stays intact to restore pinning if the model reappears.
                self.purge_model(&id);
                removed.push(id);
            }
        }
        for id in ids {
            self.retiring.remove(id);
            self.states
                .entry(id.clone())
                .or_insert(ResidencyState::Stopped);
            if self.pinned_intent.contains(id) {
                self.pinned.insert(id.clone());
            }
        }
        removed
    }

    pub fn set_state(&mut self, model: &str, state: ResidencyState) {
        if self.states.contains_key(model) {
            self.states.insert(model.to_string(), state);
            if state == ResidencyState::Loaded {
                self.last_used_at
                    .entry(model.to_string())
                    .or_insert_with(Instant::now);
            } else {
                self.last_used_at.remove(model);
                self.cleanup_retiring_if_drained(model);
            }
        }
    }

    /// Reconcile an out-of-band `/status` probe against local in-flight and releasing state
    /// so lockless probes can never resurrect a `Releasing` model or demote an active in-flight model.
    pub fn sync_probed_state(&mut self, model_id: &str, probed: ResidencyState) -> ResidencyState {
        let Some(&current) = self.states.get(model_id) else {
            return probed;
        };
        if current == ResidencyState::Releasing && probed == ResidencyState::Loaded {
            return ResidencyState::Releasing;
        }
        if self.inflight_count(model_id) > 0
            && matches!(probed, ResidencyState::Released | ResidencyState::Stopped)
        {
            self.set_state(model_id, ResidencyState::Loaded);
            return ResidencyState::Loaded;
        }
        self.set_state(model_id, probed);
        probed
    }

    pub fn set_pinned(&mut self, model: &str, pinned: bool) -> bool {
        if !self.states.contains_key(model) {
            return false;
        }
        if pinned {
            self.pinned.insert(model.to_string());
            self.pinned_intent.insert(model.to_string());
        } else {
            self.pinned.remove(model);
            self.pinned_intent.remove(model);
        }
        true
    }

    pub fn is_pinned(&self, model: &str) -> bool {
        self.pinned.contains(model)
    }

    pub fn is_retiring(&self, model: &str) -> bool {
        self.retiring.contains(model)
    }

    pub fn pinned_list(&self) -> Vec<String> {
        let mut out: Vec<String> = self.pinned.iter().cloned().collect();
        out.sort();
        out
    }

    pub fn inflight_count(&self, model: &str) -> usize {
        self.inflight.get(model).copied().unwrap_or(0)
    }

    pub fn hot_count(&self) -> usize {
        self.states
            .values()
            .filter(|&&st| st == ResidencyState::Loaded)
            .count()
    }

    /// Fast path: if `model` is already known `Loaded` and not `retiring`, increment inflight
    /// and touch LRU without touching the slow switch lock.
    pub fn try_fast_acquire(&mut self, model: &str) -> bool {
        if !self.retiring.contains(model) && self.states.get(model) == Some(&ResidencyState::Loaded)
        {
            self.tick += 1;
            *self.inflight.entry(model.to_string()).or_insert(0) += 1;
            self.last_used_tick.insert(model.to_string(), self.tick);
            self.last_used_at.insert(model.to_string(), Instant::now());
            true
        } else {
            false
        }
    }

    /// Compute deterministic LRU victims that MUST be released before activating `target`.
    /// Guarantees:
    /// 1. Never evicts `target`.
    /// 2. Never evicts any model with `inflight > 0`.
    /// 3. Never evicts a `pinned` model.
    /// 4. Evicts least-recently-used models first (ties broken deterministically by model ID).
    /// 5. Controlled `max_hot` overflow invariant: when all other `Loaded` models are pinned
    ///    or have `inflight > 0`, every eligible unpinned idle victim is evicted first and
    ///    temporary controlled overflow above `max_hot` is permitted rather than evicting
    ///    pinned/in-flight models or rejecting the request.
    pub fn plan_evictions(&self, target: &str) -> Vec<String> {
        if self.max_hot == 0 {
            return Vec::new();
        }
        if self.states.get(target) == Some(&ResidencyState::Loaded) {
            return Vec::new();
        }
        let other_loaded: Vec<&String> = self
            .states
            .iter()
            .filter(|(m, st)| m.as_str() != target && **st == ResidencyState::Loaded)
            .map(|(m, _)| m)
            .collect();

        if other_loaded.len() < self.max_hot {
            return Vec::new();
        }

        let need = other_loaded.len() + 1 - self.max_hot;
        let mut eligible: Vec<(&String, u64)> = other_loaded
            .into_iter()
            .filter(|m| !self.pinned.contains(*m) && self.inflight_count(m) == 0)
            .map(|m| (m, self.last_used_tick.get(m).copied().unwrap_or(0)))
            .collect();

        eligible.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
        eligible
            .into_iter()
            .take(need)
            .map(|(m, _)| m.clone())
            .collect()
    }

    /// Atomically transition a `Loaded`, zero-inflight model to `Releasing` before async HTTP eviction
    /// so `try_fast_acquire` cannot hand out a handle while weights are being released.
    pub fn begin_release(&mut self, model: &str) -> bool {
        if self.states.get(model) == Some(&ResidencyState::Loaded)
            && self.inflight_count(model) == 0
        {
            self.states
                .insert(model.to_string(), ResidencyState::Releasing);
            true
        } else {
            false
        }
    }

    pub fn abort_release(&mut self, model: &str) {
        if self.states.get(model) == Some(&ResidencyState::Releasing) {
            self.states
                .insert(model.to_string(), ResidencyState::Loaded);
        }
    }

    pub fn mark_evicted(&mut self, model: &str) {
        if self.states.contains_key(model) && self.inflight_count(model) == 0 {
            self.states
                .insert(model.to_string(), ResidencyState::Released);
            self.last_used_at.remove(model);
            self.cleanup_retiring_if_drained(model);
        }
    }

    pub fn commit_acquire(&mut self, model: &str) {
        self.tick += 1;
        self.states
            .insert(model.to_string(), ResidencyState::Loaded);
        *self.inflight.entry(model.to_string()).or_insert(0) += 1;
        self.last_used_tick.insert(model.to_string(), self.tick);
        self.last_used_at.insert(model.to_string(), Instant::now());
    }

    pub fn release_inflight(&mut self, model: &str) {
        self.tick += 1;
        if let Some(cnt) = self.inflight.get_mut(model) {
            *cnt = cnt.saturating_sub(1);
        }
        if self.cleanup_retiring_if_drained(model) {
            return;
        }
        if self.states.contains_key(model) {
            self.last_used_tick.insert(model.to_string(), self.tick);
            self.last_used_at.insert(model.to_string(), Instant::now());
        }
    }

    /// Return unpinned, non-inflight `Loaded` models that have been idle for at least `idle_ttl`.
    /// Pinned models and models with active requests are never eligible.
    pub fn plan_idle_releases(&self, now: Instant, idle_ttl: Duration) -> Vec<String> {
        self.states
            .iter()
            .filter(|(m, st)| {
                **st == ResidencyState::Loaded
                    && !self.pinned.contains(*m)
                    && self.inflight_count(m) == 0
                    && self
                        .last_used_at
                        .get(*m)
                        .is_some_and(|ts| now.saturating_duration_since(*ts) >= idle_ttl)
            })
            .map(|(m, _)| m.clone())
            .collect()
    }

    pub fn can_manual_release(&self, model: &str) -> bool {
        self.inflight_count(model) == 0
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatusSnapshot {
    pub model_id: String,
    pub port: u16,
    pub service: String,
    pub family: String,
    pub model_dir: String,
    pub max_memory: String,
    pub state: ResidencyState,
    pub is_default: bool,
    pub pinned: bool,
    pub inflight: usize,
    pub thermal_state: Option<String>,
    pub memory_pressure: Option<String>,
    pub active_requests: Option<u64>,
    /// Measured by the corresponding ready Splash process, independent of Mira's target.
    pub effective_gpu_share: Option<u8>,
    pub format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    pub logical_size_bytes: u64,
    pub exclusive_reclaimable_bytes: u64,
    #[serde(default)]
    pub assets: Vec<ModelAssetEntry>,
    pub mmproj_shared: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symlink_target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_version: Option<String>,
    pub supports_vision: bool,
    pub supports_video: bool,
    pub vision_status: String,
    pub draft_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_kind: Option<String>,
    pub reasoning_efforts: Vec<String>,
    pub default_reasoning_effort: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthSnapshot {
    pub status: &'static str,
    pub engine: String,
    pub adaptive: bool,
    pub default_model: Option<String>,
    pub max_hot: usize,
    pub models: BTreeMap<String, u16>,
    pub model_states: BTreeMap<String, serde_json::Value>,
    pub skipped: Vec<SkippedModel>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuShareApplyResult {
    pub gpu_share: u8,
    pub applied: Vec<String>,
    pub skipped: Vec<String>,
    pub failed: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SplashProbe {
    pub state: ResidencyState,
    pub thermal_state: Option<String>,
    pub memory_pressure: Option<String>,
    pub active_requests: Option<u64>,
    pub raw_status: Option<serde_json::Value>,
}

impl SplashProbe {
    fn effective_gpu_share(&self) -> Option<u8> {
        // Failed and not-ready probes are Stopped, even when the local state
        // machine preserves Loaded for an in-flight request.
        if self.state == ResidencyState::Stopped {
            return None;
        }
        let value = self
            .raw_status
            .as_ref()?
            .get("gpu_share")?
            .get("percent")?
            .as_u64()?;
        u8::try_from(value).ok().filter(|v| (50..=100).contains(v))
    }
}

struct ArbiterInner {
    core: ArbiterCore,
    default_model: Option<String>,
    managed_roots: Vec<String>,
    specs: BTreeMap<String, ModelSpec>,
    /// Retained specs for `retiring` models absent from the latest catalog scan so idle/manual
    /// release and eviction can still reach their Splash port without exposing them for new allocations.
    retiring_specs: BTreeMap<String, ModelSpec>,
    ordered_ids: Vec<String>,
    skipped: Vec<SkippedModel>,
    last_scan: Option<Instant>,
    #[cfg(test)]
    test_catalog_override: Option<(BTreeMap<String, ModelSpec>, Vec<String>)>,
}

impl ArbiterInner {
    fn spec_for_release(&self, model: &str) -> Option<ModelSpec> {
        self.specs
            .get(model)
            .or_else(|| self.retiring_specs.get(model))
            .cloned()
    }

    fn prune_retiring_specs(&mut self) {
        if !self.retiring_specs.is_empty() {
            let retiring = &self.core.retiring;
            self.retiring_specs.retain(|id, _| retiring.contains(id));
        }
    }
}

/// RAII guard guaranteeing that every successful `Arbiter::acquire` is balanced by
/// strictly one `Arbiter::release_inflight`, even across early returns, retries,
/// or cancelled async futures (e.g. client disconnect while waiting for upstream headers).
pub(crate) struct SplashInflightLease {
    arbiter: Arc<Arbiter>,
    model: String,
    armed: bool,
}

impl SplashInflightLease {
    pub(crate) fn new(arbiter: Arc<Arbiter>, model: impl Into<String>) -> Self {
        Self {
            arbiter,
            model: model.into(),
            armed: true,
        }
    }

    /// Explicitly release the in-flight slot now (idempotent; disarms Drop).
    pub(crate) fn release_now(&mut self) {
        if self.armed {
            self.armed = false;
            self.arbiter.release_inflight(&self.model);
        }
    }

    /// Transfer ownership of the in-flight slot to another guard (e.g. `InflightGuard`)
    /// without releasing it here. Must be called synchronously alongside constructing
    /// the successor guard with no `.await` in between.
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    /// Re-arm this lease for a freshly acquired model slot (releasing any prior armed slot first).
    pub(crate) fn rearm(&mut self, model: impl Into<String>) {
        self.release_now();
        self.model = model.into();
        self.armed = true;
    }
}

impl Drop for SplashInflightLease {
    fn drop(&mut self) {
        self.release_now();
    }
}

pub struct Arbiter {
    cfg: LlmConfig,
    gpu_share: AtomicU8,
    models_root: PathBuf,
    hf_cache: PathBuf,
    logs_dir: Mutex<PathBuf>,
    http: reqwest::Client,
    inner: Mutex<ArbiterInner>,
    splash_caps: Mutex<HashMap<PathBuf, SplashCapabilities>>,
    splash_versions: Mutex<HashMap<PathBuf, Option<String>>>,
    scan_lock: AsyncMutex<()>,
    switch_lock: AsyncMutex<()>,
    children: AsyncMutex<HashMap<String, Child>>,
    #[cfg(test)]
    test_scan_count: AtomicUsize,
    #[cfg(test)]
    test_scan_delay_ms: AtomicU64,
}

impl Arbiter {
    pub fn new(cfg: LlmConfig) -> Arc<Self> {
        let models_root = expand_tilde(&cfg.models_root);
        let hf_cache = expand_tilde(&cfg.hf_cache);
        #[cfg(test)]
        let logs_dir = std::env::temp_dir().join(format!("mira-test-logs-{}", std::process::id()));
        #[cfg(not(test))]
        let logs_dir = expand_tilde("~/.local/share/mira/logs");
        let initial_gpu_share = cfg.gpu_share.map(|v| v.clamp(50, 100)).unwrap_or(100);
        let core = ArbiterCore::new(cfg.max_hot, cfg.pinned_models.clone());
        let http = reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_millis(500))
            .pool_max_idle_per_host(8)
            .build()
            .expect("failed to build reqwest client");

        let initial_default_model = cfg.default_model.clone();
        let initial_managed_roots = cfg.managed_roots.clone();
        let arbiter = Arc::new(Self {
            cfg,
            gpu_share: AtomicU8::new(initial_gpu_share),
            models_root,
            hf_cache,
            logs_dir: Mutex::new(logs_dir),
            http,
            inner: Mutex::new(ArbiterInner {
                core,
                default_model: initial_default_model,
                managed_roots: initial_managed_roots,
                specs: BTreeMap::new(),
                retiring_specs: BTreeMap::new(),
                ordered_ids: Vec::new(),
                skipped: Vec::new(),
                last_scan: None,
                #[cfg(test)]
                test_catalog_override: None,
            }),
            splash_caps: Mutex::new(HashMap::new()),
            splash_versions: Mutex::new(HashMap::new()),
            scan_lock: AsyncMutex::new(()),
            switch_lock: AsyncMutex::new(()),
            children: AsyncMutex::new(HashMap::new()),
            #[cfg(test)]
            test_scan_count: AtomicUsize::new(0),
            #[cfg(test)]
            test_scan_delay_ms: AtomicU64::new(0),
        });
        arbiter.refresh_models_sync(true);
        arbiter
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.http
    }

    pub fn set_logs_dir(&self, dir: PathBuf) {
        *self.logs_dir.lock() = dir;
    }

    pub fn gpu_share(&self) -> u8 {
        self.gpu_share.load(Ordering::Acquire)
    }

    /// Update the live Energy Mode GPU share target (`50..=100`) and concurrently push it to
    /// running Splash 1.8.1+ backends via `POST /v1/gpu-share` (`{"percent": N}`).
    pub async fn set_gpu_share(&self, percent: u8) -> Result<GpuShareApplyResult> {
        if !(50..=100).contains(&percent) {
            return Err(anyhow!(
                "gpu_share must be between 50 and 100 (got {percent})"
            ));
        }
        self.gpu_share.store(percent, Ordering::Release);

        // Reuse fresh cached catalog without disk I/O on warm path.
        let _ = self.refresh_models_async(false).await;

        let targets: Vec<(String, u16)> = {
            let guard = self.inner.lock();
            let mut merged: BTreeMap<String, u16> = BTreeMap::new();
            for (id, spec) in &guard.specs {
                merged.insert(id.clone(), spec.port);
            }
            for (id, spec) in &guard.retiring_specs {
                merged.entry(id.clone()).or_insert(spec.port);
            }
            merged.into_iter().collect()
        };

        enum ApplyOutcome {
            Applied(String),
            Skipped(String),
            Failed(String),
        }

        let payload = serde_json::json!({ "percent": percent });
        let outcomes = join_all(targets.into_iter().map(|(model_id, port)| {
            let body = payload.clone();
            async move {
                let url = format!("http://127.0.0.1:{port}/v1/gpu-share");
                match self
                    .http
                    .post(&url)
                    .json(&body)
                    .timeout(Duration::from_secs(8))
                    .send()
                    .await
                {
                    Ok(resp) => {
                        let status = resp.status();
                        if status == reqwest::StatusCode::OK
                            || status == reqwest::StatusCode::ACCEPTED
                        {
                            info!(
                                model = %model_id,
                                port,
                                gpu_share = percent,
                                status = %status,
                                "updated Splash GPU share"
                            );
                            ApplyOutcome::Applied(model_id)
                        } else if matches!(
                            status,
                            reqwest::StatusCode::NOT_FOUND
                                | reqwest::StatusCode::METHOD_NOT_ALLOWED
                                | reqwest::StatusCode::NOT_IMPLEMENTED
                        ) {
                            info!(
                                model = %model_id,
                                port,
                                status = %status,
                                "Splash backend does not support /v1/gpu-share; skipping"
                            );
                            ApplyOutcome::Skipped(model_id)
                        } else {
                            warn!(
                                model = %model_id,
                                port,
                                gpu_share = percent,
                                status = %status,
                                "Splash /v1/gpu-share rejected request"
                            );
                            ApplyOutcome::Failed(model_id)
                        }
                    }
                    Err(err) if err.is_connect() => {
                        // Not currently listening; next Splash spawn will inherit live gpu_share.
                        ApplyOutcome::Skipped(model_id)
                    }
                    Err(err) => {
                        warn!(
                            model = %model_id,
                            port,
                            gpu_share = percent,
                            %err,
                            "Splash /v1/gpu-share request failed"
                        );
                        ApplyOutcome::Failed(model_id)
                    }
                }
            }
        }))
        .await;

        let mut applied = Vec::new();
        let mut skipped = Vec::new();
        let mut failed = Vec::new();
        for outcome in outcomes {
            match outcome {
                ApplyOutcome::Applied(id) => applied.push(id),
                ApplyOutcome::Skipped(id) => skipped.push(id),
                ApplyOutcome::Failed(id) => failed.push(id),
            }
        }

        Ok(GpuShareApplyResult {
            gpu_share: percent,
            applied,
            skipped,
            failed,
        })
    }

    fn cache_ttl_for(&self, is_empty: bool) -> Duration {
        let base = self.cfg.scan_ttl_secs.max(1);
        let secs = if is_empty { base.min(5) } else { base };
        Duration::from_secs(secs)
    }

    fn cached_catalog_if_fresh(&self) -> Option<(BTreeMap<String, ModelSpec>, Vec<String>)> {
        let guard = self.inner.lock();
        let ttl = self.cache_ttl_for(guard.specs.is_empty());
        if guard.last_scan.is_some_and(|t| t.elapsed() < ttl) {
            Some((guard.specs.clone(), guard.ordered_ids.clone()))
        } else {
            None
        }
    }

    fn apply_catalog_scan(
        &self,
        specs: BTreeMap<String, ModelSpec>,
        ordered_ids: Vec<String>,
        skipped: Vec<SkippedModel>,
    ) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        let mut guard = self.inner.lock();
        let prev_specs = std::mem::replace(&mut guard.specs, specs.clone());
        let _removed = guard.core.sync_catalog(&ordered_ids);
        // Canonicalize any short-name aliases in `pinned_intent` against discovered specs
        // so configured short names in `[llm].pinned_models` are protected by `reap_idle_models`
        // and `plan_evictions`, and can be cleanly unpinned by canonical ID later.
        let aliases_to_resolve: Vec<String> = guard
            .core
            .pinned_intent
            .iter()
            .filter(|id| !guard.specs.contains_key(*id))
            .cloned()
            .collect();
        for alias in aliases_to_resolve {
            if let Some(spec) = Self::lookup_spec_in(&guard.specs, &alias) {
                guard.core.pinned_intent.remove(&alias);
                guard.core.pinned.remove(&alias);
                guard.core.pinned_intent.insert(spec.model_id.clone());
                guard.core.pinned.insert(spec.model_id);
            }
        }
        for (id, spec) in prev_specs {
            if guard.core.retiring.contains(&id) {
                guard.retiring_specs.insert(id, spec);
            }
        }
        guard.prune_retiring_specs();
        guard.ordered_ids = ordered_ids.clone();
        guard.skipped = skipped;
        guard.last_scan = Some(Instant::now());
        (specs, ordered_ids)
    }

    pub fn refresh_models_sync(&self, force: bool) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        if !force && let Some(cached) = self.cached_catalog_if_fresh() {
            return cached;
        }

        #[cfg(test)]
        {
            self.test_scan_count.fetch_add(1, Ordering::SeqCst);
            let delay_ms = self.test_scan_delay_ms.load(Ordering::SeqCst);
            if delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
        }

        #[cfg(test)]
        let test_override = {
            let guard = self.inner.lock();
            guard.test_catalog_override.clone()
        };
        #[cfg(test)]
        if let Some((specs, ordered_ids)) = test_override {
            return self.apply_catalog_scan(specs, ordered_ids, Vec::new());
        }

        let opts = self.discovery_options();
        let res = discover_models_with_options(&self.models_root, &self.hf_cache, &opts);
        self.apply_catalog_scan(res.specs, res.ordered_ids, res.skipped)
    }

    /// Coalesced, non-blocking async model discovery.
    /// Concurrent callers share a single off-Tokio-worker `spawn_blocking` disk scan via `scan_lock`.
    pub async fn refresh_models_async(
        &self,
        force: bool,
    ) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        if !force && let Some(cached) = self.cached_catalog_if_fresh() {
            return cached;
        }

        let _scan_guard = self.scan_lock.lock().await;
        if !force && let Some(cached) = self.cached_catalog_if_fresh() {
            return cached;
        }

        self.scan_models_locked().await
    }

    /// Call with scan_lock held so other discovery requests can reuse the result.
    async fn scan_models_locked(&self) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        let models_root = self.models_root.clone();
        let hf_cache = self.hf_cache.clone();
        let opts = self.discovery_options();
        #[cfg(test)]
        let (test_override, delay_ms) = {
            self.test_scan_count.fetch_add(1, Ordering::SeqCst);
            let guard = self.inner.lock();
            (
                guard.test_catalog_override.clone(),
                self.test_scan_delay_ms.load(Ordering::SeqCst),
            )
        };

        let scanned = tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            {
                if delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
                if let Some((specs, ordered_ids)) = test_override {
                    return (specs, ordered_ids, Vec::new());
                }
            }
            let res = discover_models_with_options(&models_root, &hf_cache, &opts);
            (res.specs, res.ordered_ids, res.skipped)
        })
        .await;

        match scanned {
            Ok((specs, ordered_ids, skipped)) => {
                self.apply_catalog_scan(specs, ordered_ids, skipped)
            }
            Err(err) => {
                warn!(%err, "background model discovery task failed; returning cached catalog");
                self.current_specs()
            }
        }
    }

    pub fn current_specs(&self) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        let guard = self.inner.lock();
        (guard.specs.clone(), guard.ordered_ids.clone())
    }

    pub fn llm_config(&self) -> &LlmConfig {
        &self.cfg
    }

    fn discovery_options(&self) -> DiscoveryOptions {
        let mut opts = DiscoveryOptions::from_llm_config(&self.cfg);
        let live_roots = self.inner.lock().managed_roots.clone();
        opts.managed_roots = live_roots
            .iter()
            .map(|r| r.trim())
            .filter(|r| !r.is_empty())
            .map(expand_tilde)
            .collect();
        opts
    }

    /// Register a new local managed model root into live Arbiter discovery (deduplicated).
    pub fn add_managed_root(&self, root: String) -> Vec<String> {
        let trimmed = root.trim().to_string();
        let mut guard = self.inner.lock();
        if !trimmed.is_empty() && !guard.managed_roots.iter().any(|r| r == &trimmed) {
            guard.managed_roots.push(trimmed);
        }
        guard.last_scan = None;
        guard.managed_roots.clone()
    }

    pub fn managed_roots(&self) -> Vec<String> {
        self.inner.lock().managed_roots.clone()
    }

    /// Return all authorized local model roots for safe deletion/import checks:
    /// `models_root`, `hf_cache`, live `[llm].managed_roots`, plus any caller-supplied roots
    /// (such as `mac_mlx_cache_dir`).
    pub fn authorized_roots(&self, extra_roots: &[PathBuf]) -> Vec<PathBuf> {
        let mut roots = vec![self.models_root.clone(), self.hf_cache.clone()];
        let live_managed = self.inner.lock().managed_roots.clone();
        for r in &live_managed {
            let trimmed = r.trim();
            if !trimmed.is_empty() {
                roots.push(expand_tilde(trimmed));
            }
        }
        roots.extend(extra_roots.iter().cloned());
        roots
    }

    /// Snapshot current in-flight inference request counts by model ID.
    pub fn inflight_counts(&self) -> HashMap<String, usize> {
        let guard = self.inner.lock();
        guard.core.inflight.clone()
    }

    /// Compute the 3-layer asset manifest & inode reference graph for currently discovered Mac models.
    pub fn model_asset_graph(&self) -> HashMap<String, ModelAssetSummary> {
        let (specs, _) = self.current_specs();
        compute_mac_asset_graph(&specs)
    }

    pub fn default_model(&self) -> Option<String> {
        self.refresh_models_sync(false);
        self.lookup_default_cached()
    }

    pub(crate) fn lookup_default_cached(&self) -> Option<String> {
        let guard = self.inner.lock();
        if let Some(pref) = &guard.default_model
            && guard.specs.contains_key(pref)
        {
            return Some(pref.clone());
        }
        guard.ordered_ids.first().cloned()
    }

    pub fn default_model_cached(&self) -> Option<String> {
        self.lookup_default_cached()
            .or_else(|| self.default_model())
    }

    pub(crate) async fn default_model_async(&self) -> Option<String> {
        if let Some(model) = self.lookup_default_cached() {
            return Some(model);
        }
        self.refresh_models_async(false).await;
        self.lookup_default_cached()
    }

    /// Validate and switch the live in-memory default LLM model.
    /// Never silently falls back to another model if `model_id` is not discovered and runnable.
    pub fn set_default_model(&self, model_id: &str) -> Result<String> {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("default model_id must not be empty"));
        }
        let spec = self
            .resolve_spec(trimmed)
            .ok_or_else(|| anyhow!("unknown or unavailable model '{trimmed}'"))?;
        let canonical = spec.model_id;
        let mut guard = self.inner.lock();
        guard.default_model = Some(canonical.clone());
        Ok(canonical)
    }

    /// Validate `model_id`, atomically persist `[llm].default_model` to `config_path`, and update
    /// the live Arbiter default ONLY after persistence succeeds (preserving previous state on failure).
    pub fn set_default_model_persisted(
        &self,
        model_id: &str,
        cfg: &MiraConfig,
        config_path: &Path,
    ) -> Result<String> {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("default model_id must not be empty"));
        }
        let spec = self
            .resolve_spec(trimmed)
            .ok_or_else(|| anyhow!("unknown or unavailable model '{trimmed}'"))?;
        let canonical = spec.model_id;
        cfg.persist_default_model(config_path, &canonical)?;
        let mut guard = self.inner.lock();
        guard.default_model = Some(canonical.clone());
        Ok(canonical)
    }

    /// Validate a candidate `[llm]` configuration against discovered models before applying it.
    pub fn validate_llm_config(cfg: &LlmConfig, specs: &BTreeMap<String, ModelSpec>) -> Result<()> {
        if cfg.max_hot == 0 {
            return Err(anyhow!("llm.max_hot must be at least 1"));
        }
        if let Some(share) = cfg.gpu_share
            && !(50..=100).contains(&share)
        {
            return Err(anyhow!(
                "llm.gpu_share must be between 50 and 100 (got {share})"
            ));
        }
        if let Some(ref kv) = cfg.kv_format {
            let norm = kv.trim().to_ascii_lowercase();
            if !norm.is_empty()
                && !matches!(
                    norm.as_str(),
                    "auto" | "int8" | "bf16" | "nvfp4" | "q4_gs32_zpf16"
                )
            {
                return Err(anyhow!("unsupported llm.kv_format '{kv}'"));
            }
        }
        if let Some(ref act) = cfg.activations {
            let norm = act.trim().to_ascii_lowercase();
            if !norm.is_empty() && !matches!(norm.as_str(), "auto" | "bf16" | "fp16") {
                return Err(anyhow!("unsupported llm.activations '{act}'"));
            }
        }
        if let Some(ref def) = cfg.default_model {
            let trimmed = def.trim();
            if !trimmed.is_empty() && Self::lookup_spec_in(specs, trimmed).is_none() {
                return Err(anyhow!(
                    "llm.default_model '{trimmed}' is not present in discovered runnable models"
                ));
            }
        }
        for (model_id, raw_override) in &cfg.mmproj_overrides {
            let trimmed = raw_override.trim();
            if trimmed.is_empty() {
                return Err(anyhow!(
                    "llm.mmproj_overrides['{model_id}'] must not be empty (use a file path or \"none\")"
                ));
            }
            if trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("disabled")
            {
                continue;
            }
            let path = expand_tilde(trimmed);
            if !path.is_file() {
                return Err(anyhow!(
                    "llm.mmproj_overrides['{model_id}'] path '{}' does not exist or is not a file",
                    path.display()
                ));
            }
        }
        Ok(())
    }

    fn lookup_spec_in(specs: &BTreeMap<String, ModelSpec>, model: &str) -> Option<ModelSpec> {
        if let Some(spec) = specs.get(model) {
            return Some(spec.clone());
        }
        // Allow unambiguous short model name (e.g. "Qwen4-35B-A3B-Splash" -> "incoai/Qwen4-35B-A3B-Splash")
        let mut matches = specs
            .values()
            .filter(|s| s.model_id.rsplit('/').next() == Some(model));
        let first = matches.next()?;
        if matches.next().is_none() {
            return Some(first.clone());
        }
        None
    }

    pub(crate) fn lookup_spec_cached(&self, model: &str) -> Option<ModelSpec> {
        let guard = self.inner.lock();
        Self::lookup_spec_in(&guard.specs, model)
    }

    pub fn resolve_spec(&self, model: &str) -> Option<ModelSpec> {
        if let Some(spec) = self.lookup_spec_cached(model) {
            return Some(spec);
        }
        let (specs, _) = self.refresh_models_sync(true);
        Self::lookup_spec_in(&specs, model)
    }

    pub async fn resolve_spec_async(&self, model: &str) -> Option<ModelSpec> {
        let previous_scan = {
            let guard = self.inner.lock();
            if let Some(spec) = Self::lookup_spec_in(&guard.specs, model) {
                return Some(spec);
            }
            guard.last_scan
        };

        // A miss needs a fresh scan even within TTL, but concurrent misses share it.
        let _scan_guard = self.scan_lock.lock().await;
        {
            let guard = self.inner.lock();
            if guard.last_scan != previous_scan {
                return Self::lookup_spec_in(&guard.specs, model);
            }
        }
        let (specs, _) = self.scan_models_locked().await;
        Self::lookup_spec_in(&specs, model)
    }

    fn resolve_spec_including_retiring(&self, model: &str) -> Option<ModelSpec> {
        if let Some(spec) = self.resolve_spec(model) {
            return Some(spec);
        }
        let guard = self.inner.lock();
        Self::lookup_spec_in(&guard.retiring_specs, model)
    }

    pub fn set_pinned(&self, model: &str, pinned: bool) -> bool {
        let mut guard = self.inner.lock();
        let canonical = Self::lookup_spec_in(&guard.specs, model)
            .map(|s| s.model_id)
            .unwrap_or_else(|| model.to_string());
        let ok = guard.core.set_pinned(&canonical, pinned);
        if ok && !pinned && guard.core.states.get(&canonical) == Some(&ResidencyState::Loaded) {
            // Reset idle countdown when unpinning so the model gets a full idle window.
            guard.core.last_used_at.insert(canonical, Instant::now());
        }
        ok
    }

    pub fn pinned_models(&self) -> Vec<String> {
        let guard = self.inner.lock();
        guard.core.pinned_list()
    }

    /// Lock-free (inner-mutex-only) check whether `model` is currently known `Loaded`.
    pub fn is_loaded_cached(&self, model: &str) -> bool {
        let guard = self.inner.lock();
        guard.core.states.get(model) == Some(&ResidencyState::Loaded)
    }

    pub async fn probe_splash(&self, port: u16, timeout_ms: u64) -> SplashProbe {
        let url = format!("http://127.0.0.1:{port}/status");
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_millis(timeout_ms))
            .send()
            .await;

        let Ok(resp) = resp else {
            return SplashProbe {
                state: ResidencyState::Stopped,
                thermal_state: None,
                memory_pressure: None,
                active_requests: None,
                raw_status: None,
            };
        };
        if !resp.status().is_success() {
            return SplashProbe {
                state: ResidencyState::Stopped,
                thermal_state: None,
                memory_pressure: None,
                active_requests: None,
                raw_status: None,
            };
        }
        let Ok(data) = resp.json::<serde_json::Value>().await else {
            return SplashProbe {
                state: ResidencyState::Stopped,
                thermal_state: None,
                memory_pressure: None,
                active_requests: None,
                raw_status: None,
            };
        };
        let ready = data.get("ready").and_then(|v| v.as_bool()).unwrap_or(false);
        if !ready {
            return SplashProbe {
                state: ResidencyState::Stopped,
                thermal_state: None,
                memory_pressure: None,
                active_requests: None,
                raw_status: Some(data),
            };
        }
        let weights = data.get("weights");
        let released = weights
            .and_then(|w| w.get("released"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let restoring = weights
            .and_then(|w| w.get("restoring"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let state = if released && !restoring {
            ResidencyState::Released
        } else {
            ResidencyState::Loaded
        };
        let thermal_state = data
            .get("thermal_state")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let memory_pressure = data
            .get("memory_pressure")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let active_requests = data
            .get("http")
            .and_then(|h| h.get("requests"))
            .and_then(|r| r.get("active"))
            .and_then(|v| v.as_u64())
            .or_else(|| data.get("active_requests").and_then(|v| v.as_u64()));

        SplashProbe {
            state,
            thermal_state,
            memory_pressure,
            active_requests,
            raw_status: Some(data),
        }
    }

    /// Probe live Splash `/status` and skip weight release whenever Splash still reports
    /// active requests (`Some(n) if n > 0`), e.g. when a client dropped mid-stream and the
    /// Splash kernel is still finishing generation.
    async fn release_weights_if_idle(&self, model: &str, port: u16) -> bool {
        let probe = self.probe_splash(port, 1200).await;
        if let Some(active) = probe.active_requests
            && active > 0
        {
            warn!(
                model,
                port,
                active_requests = active,
                "skip Splash weight release while backend still reports active requests"
            );
            return false;
        }
        self.release_weights_http(model, port).await
    }

    async fn release_weights_http(&self, model: &str, port: u16) -> bool {
        let url = format!("http://127.0.0.1:{port}/v1/memory/release");
        match self
            .http
            .post(&url)
            .timeout(Duration::from_secs(15))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                info!(model, port, "released Splash weights");
                true
            }
            Ok(resp) => {
                warn!(model, port, status = %resp.status(), "skip Splash weight release");
                false
            }
            Err(err) => {
                warn!(model, port, %err, "Splash weight release request failed");
                false
            }
        }
    }

    fn resolve_splash_bin(&self) -> PathBuf {
        let configured = PathBuf::from(&self.cfg.splash_bin);
        if configured.is_absolute() && configured.is_file() {
            return configured;
        }
        let homebrew = PathBuf::from("/opt/homebrew/bin/splash");
        if self.cfg.splash_bin == "splash" && homebrew.is_file() {
            return homebrew;
        }
        configured
    }

    pub async fn splash_version(&self) -> Option<String> {
        let splash_bin = self.resolve_splash_bin();
        if let Some(cached) = self.splash_versions.lock().get(&splash_bin) {
            return cached.clone();
        }
        let probed = tokio::time::timeout(
            Duration::from_secs(3),
            Command::new(&splash_bin)
                .arg("--version")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output(),
        )
        .await;
        let version = match probed {
            Ok(Ok(output)) if output.status.success() => {
                let raw = String::from_utf8_lossy(&output.stdout);
                let first = raw
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .map(ToString::to_string);
                first.or_else(|| {
                    String::from_utf8_lossy(&output.stderr)
                        .lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty())
                        .map(ToString::to_string)
                })
            }
            _ => None,
        };
        self.splash_versions
            .lock()
            .insert(splash_bin, version.clone());
        version
    }

    async fn probe_splash_capabilities(&self, splash_bin: &Path) -> SplashCapabilities {
        if let Some(&cached) = self.splash_caps.lock().get(splash_bin) {
            return cached;
        }
        let probed = tokio::time::timeout(
            Duration::from_secs(3),
            Command::new(splash_bin)
                .args(["serve", "--help"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output(),
        )
        .await;
        match probed {
            Ok(Ok(output)) if output.status.success() => {
                let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
                if !output.stderr.is_empty() {
                    text.push('\n');
                    text.push_str(&String::from_utf8_lossy(&output.stderr));
                }
                let caps = SplashCapabilities::parse_help(&text);
                self.splash_caps
                    .lock()
                    .insert(splash_bin.to_path_buf(), caps);
                caps
            }
            Ok(Ok(output)) => {
                warn!(
                    bin = %splash_bin.display(),
                    status = ?output.status.code(),
                    "splash serve --help probe exited non-zero; skipping adaptive flags"
                );
                SplashCapabilities::unprobed()
            }
            Ok(Err(err)) => {
                warn!(
                    bin = %splash_bin.display(),
                    %err,
                    "splash serve --help probe failed; skipping adaptive flags"
                );
                SplashCapabilities::unprobed()
            }
            Err(_) => {
                warn!(
                    bin = %splash_bin.display(),
                    "splash serve --help probe timed out; skipping adaptive flags"
                );
                SplashCapabilities::unprobed()
            }
        }
    }

    async fn spawn_splash(&self, spec: &ModelSpec) -> Result<()> {
        let splash_bin = self.resolve_splash_bin();
        let hw = detect_host_hardware();
        let caps = self.probe_splash_capabilities(&splash_bin).await;
        let cache_free_gib = detect_cache_free_gib(spec);
        let local_complete = is_local_model_complete_on_disk(spec);
        let serve_args = build_splash_serve_args_for_host_with_context(
            spec,
            &self.cfg,
            self.gpu_share(),
            hw,
            caps,
            cache_free_gib,
            local_complete,
        );
        let logs_dir = self.logs_dir.lock().clone();
        let (stdout_io, stderr_io, log_path) = open_splash_log_stdio(&logs_dir, &spec.service);
        info!(
            model = %spec.model_id,
            port = spec.port,
            bin = %splash_bin.display(),
            apple_silicon_gen = ?hw.apple_silicon_gen,
            total_memory_gib = hw.total_memory_gib,
            cache_free_gib = ?cache_free_gib,
            local_complete,
            splash_probed = caps.probed,
            log = %log_path.display(),
            "cold-starting Splash backend"
        );

        let mut cmd = Command::new(&splash_bin);
        cmd.args(serve_args);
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
        if self.hf_cache.is_dir() {
            cmd.env("HF_HUB_CACHE", &self.hf_cache);
        }
        if local_complete || spec.draft_dir.is_some() {
            cmd.env("HF_HUB_OFFLINE", "1");
        }
        cmd.stdin(Stdio::null())
            .stdout(stdout_io)
            .stderr(stderr_io)
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn {}", splash_bin.display()))?;
        {
            let mut children = self.children.lock().await;
            children.insert(spec.model_id.clone(), child);
        }

        let deadline = Instant::now() + Duration::from_secs(300);
        let mut poll_delay_ms = SPLASH_POLL_INITIAL_MS;
        while Instant::now() < deadline {
            let probe = self.probe_splash(spec.port, 1500).await;
            if probe.state != ResidencyState::Stopped {
                info!(model = %spec.model_id, port = spec.port, "Splash backend ready");
                return Ok(());
            }
            {
                let mut children = self.children.lock().await;
                if let Some(ch) = children.get_mut(&spec.model_id)
                    && let Ok(Some(status)) = ch.try_wait()
                {
                    children.remove(&spec.model_id);
                    return Err(anyhow!(
                        "Splash process for {} exited early with status {}",
                        spec.model_id,
                        status
                    ));
                }
            }
            tokio::time::sleep(Duration::from_millis(poll_delay_ms)).await;
            poll_delay_ms = next_readiness_backoff_ms(poll_delay_ms);
        }
        {
            let mut children = self.children.lock().await;
            if let Some(mut timed_out_child) = children.remove(&spec.model_id) {
                terminate_process_group(&mut timed_out_child).await;
            }
        }
        Err(anyhow!(
            "timed out waiting for Splash backend {} on port {}",
            spec.model_id,
            spec.port
        ))
    }

    /// Hot-path acquire: zero disk walk & zero HTTP probe if model is already known hot.
    pub async fn acquire(&self, model: &str, force_check: bool) -> Result<ModelSpec> {
        if !force_check {
            let mut guard = self.inner.lock();
            // Look up active `spec` BEFORE incrementing inflight so an inflight slot
            // can never leak on a missing or retiring spec.
            if let Some(spec) = guard.specs.get(model).cloned()
                && guard.core.try_fast_acquire(model)
            {
                return Ok(spec);
            }
        }

        let _switch = self.switch_lock.lock().await;
        let refresh = force_check || !self.inner.lock().specs.contains_key(model);
        let (specs, _) = self.refresh_models_async(refresh).await;
        let spec = specs
            .get(model)
            .cloned()
            .ok_or_else(|| anyhow!("unknown model '{model}'"))?;

        if !force_check {
            let mut guard = self.inner.lock();
            if guard.specs.contains_key(model) && guard.core.try_fast_acquire(model) {
                return Ok(spec);
            }
        }

        // Probe live states of all discovered models concurrently
        let live_states: Vec<(String, ResidencyState)> = join_all(specs.iter().map(|(m, s)| {
            let model_name = m.clone();
            let port = s.port;
            async move {
                let probe = self.probe_splash(port, 1800).await;
                (model_name, probe.state)
            }
        }))
        .await;

        let victims: Vec<(String, u16)> = {
            let mut guard = self.inner.lock();
            for (m, st) in &live_states {
                guard.core.sync_probed_state(m, *st);
            }
            guard.prune_retiring_specs();
            let planned = guard.core.plan_evictions(model);
            planned
                .into_iter()
                .filter_map(|v| {
                    let port = guard.spec_for_release(&v)?.port;
                    if guard.core.begin_release(&v) {
                        Some((v, port))
                    } else {
                        None
                    }
                })
                .collect()
        };

        for (victim, port) in victims {
            if self.release_weights_if_idle(&victim, port).await {
                let mut guard = self.inner.lock();
                guard.core.mark_evicted(&victim);
                guard.prune_retiring_specs();
            } else {
                let mut guard = self.inner.lock();
                guard.core.abort_release(&victim);
            }
        }

        let target_state = live_states
            .iter()
            .find(|(m, _)| m == model)
            .map(|(_, st)| *st)
            .unwrap_or(ResidencyState::Stopped);

        if target_state == ResidencyState::Stopped {
            self.spawn_splash(&spec).await?;
        } else if target_state == ResidencyState::Released {
            info!(model, port = spec.port, "waking released Splash model");
        }

        {
            let mut guard = self.inner.lock();
            guard.core.commit_acquire(model);
        }
        Ok(spec)
    }

    pub fn release_inflight(&self, model: &str) {
        let mut guard = self.inner.lock();
        guard.core.release_inflight(model);
        guard.prune_retiring_specs();
    }

    pub fn invalidate(&self, model: &str) {
        let mut guard = self.inner.lock();
        guard.core.set_state(model, ResidencyState::Stopped);
        guard.prune_retiring_specs();
    }

    pub async fn release_idle_models(&self) -> Vec<String> {
        let _switch = self.switch_lock.lock().await;
        let candidates: Vec<(String, u16)> = {
            let mut guard = self.inner.lock();
            let list: Vec<(String, u16)> = guard
                .core
                .states
                .iter()
                .filter(|(m, st)| {
                    **st == ResidencyState::Loaded
                        && guard.core.inflight_count(m) == 0
                        && !guard.core.is_pinned(m)
                })
                .filter_map(|(m, _)| Some((m.clone(), guard.spec_for_release(m)?.port)))
                .collect();
            list.into_iter()
                .filter(|(m, _)| guard.core.begin_release(m))
                .collect()
        };
        let mut released = Vec::new();
        for (model, port) in candidates {
            if self.release_weights_if_idle(&model, port).await {
                let mut guard = self.inner.lock();
                guard.core.mark_evicted(&model);
                guard.prune_retiring_specs();
                released.push(model);
            } else {
                let mut guard = self.inner.lock();
                guard.core.abort_release(&model);
            }
        }
        released
    }

    /// Reap unpinned `Loaded` models whose idle time exceeds `[llm].idle_release`.
    /// Pinned models and models with inflight requests are never touched.
    pub async fn reap_idle_models(&self) -> Vec<String> {
        let raw = self.cfg.idle_release.trim().to_ascii_lowercase();
        if raw.is_empty() || matches!(raw.as_str(), "off" | "0" | "none" | "never") {
            return Vec::new();
        }
        let ttl_secs = parse_duration_secs(&raw, 600);
        if ttl_secs == 0 {
            return Vec::new();
        }
        let idle_ttl = Duration::from_secs(ttl_secs);

        let _switch = self.switch_lock.lock().await;
        let candidates: Vec<(String, u16)> = {
            let mut guard = self.inner.lock();
            let planned = guard.core.plan_idle_releases(Instant::now(), idle_ttl);
            planned
                .into_iter()
                .filter_map(|m| {
                    let port = guard.spec_for_release(&m)?.port;
                    if guard.core.begin_release(&m) {
                        Some((m, port))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let mut released = Vec::new();
        for (model, port) in candidates {
            info!(model = %model, idle_secs = ttl_secs, "reaping idle unpinned Splash model");
            if self.release_weights_if_idle(&model, port).await {
                let mut guard = self.inner.lock();
                guard.core.mark_evicted(&model);
                guard.prune_retiring_specs();
                released.push(model);
            } else {
                let mut guard = self.inner.lock();
                guard.core.abort_release(&model);
            }
        }
        released
    }

    pub async fn manual_release(&self, model: &str) -> Result<bool> {
        let _switch = self.switch_lock.lock().await;
        let spec = self
            .resolve_spec_including_retiring(model)
            .ok_or_else(|| anyhow!("unknown model '{model}'"))?;
        let canonical = spec.model_id.clone();
        {
            let mut guard = self.inner.lock();
            if !guard.core.can_manual_release(&canonical) {
                return Err(anyhow!(
                    "cannot release model '{canonical}' while requests are in flight"
                ));
            }
            let _ = guard.core.begin_release(&canonical);
        }
        let ok = self.release_weights_if_idle(&canonical, spec.port).await;
        let mut guard = self.inner.lock();
        if ok {
            guard.core.mark_evicted(&canonical);
            guard.prune_retiring_specs();
        } else {
            guard.core.abort_release(&canonical);
        }
        Ok(ok)
    }

    /// Resolve configured `[llm].pinned_models` (in user-configured order) against discovered local
    /// specs, deduplicated and capped at `llm.max_hot`. Missing models are logged cleanly and skipped
    /// without consuming a `max_hot` slot.
    pub(crate) fn select_pinned_prewarm_targets(
        &self,
        specs: &BTreeMap<String, ModelSpec>,
    ) -> Vec<String> {
        if self.cfg.max_hot == 0 || self.cfg.pinned_models.is_empty() {
            return Vec::new();
        }
        let mut selected = Vec::new();
        let mut seen = HashSet::new();
        for raw in &self.cfg.pinned_models {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(spec) = Self::lookup_spec_in(specs, trimmed) else {
                warn!(
                    model = trimmed,
                    "configured pinned model not found in discovered local catalog; skipping startup pre-warm"
                );
                continue;
            };
            if !seen.insert(spec.model_id.clone()) {
                continue;
            }
            if selected.len() >= self.cfg.max_hot {
                info!(
                    model = %spec.model_id,
                    max_hot = self.cfg.max_hot,
                    "deferring startup pre-warm for extra pinned model beyond llm.max_hot"
                );
                continue;
            }
            selected.push(spec.model_id);
        }
        selected
    }

    async fn run_pinned_prewarm(
        self: Arc<Self>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Vec<String> {
        if cancel.is_cancelled() {
            return Vec::new();
        }
        let (specs, _) = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Vec::new(),
            res = self.refresh_models_async(false) => res,
        };
        let targets = self.select_pinned_prewarm_targets(&specs);
        if targets.is_empty() {
            return Vec::new();
        }
        let mut warmed = Vec::new();
        for model_id in targets {
            if cancel.is_cancelled() {
                info!(
                    model = %model_id,
                    "cancelling remaining startup pinned pre-warm due to shutdown"
                );
                break;
            }
            info!(model = %model_id, "pre-warming pinned local Splash model on startup");
            let load_result = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    info!(
                        model = %model_id,
                        "cancelled in-flight startup pinned pre-warm due to shutdown"
                    );
                    break;
                }
                res = self.manual_load(&model_id) => res,
            };
            match load_result {
                Ok(spec) => {
                    info!(
                        model = %spec.model_id,
                        port = spec.port,
                        "startup pre-warm completed; pinned model is resident"
                    );
                    warmed.push(spec.model_id);
                }
                Err(err) => {
                    warn!(
                        model = %model_id,
                        %err,
                        "startup pre-warm failed for pinned model; continuing"
                    );
                }
            }
        }
        warmed
    }

    /// Spawn a background task that pre-warms configured `[llm].pinned_models` up to `llm.max_hot`
    /// without blocking server bind or crashing if a configured model is missing or fails to start.
    /// Cancelling `cancel` stops any in-flight or remaining pre-warm cleanly during shutdown.
    pub fn spawn_pinned_prewarm(self: &Arc<Self>, cancel: tokio_util::sync::CancellationToken) {
        if self.cfg.pinned_models.is_empty() || self.cfg.max_hot == 0 || cancel.is_cancelled() {
            return;
        }
        let arbiter = Arc::clone(self);
        tokio::spawn(async move {
            let _ = arbiter.run_pinned_prewarm(cancel).await;
        });
    }

    pub async fn manual_load(self: &Arc<Self>, model: &str) -> Result<ModelSpec> {
        let canonical = self
            .resolve_spec(model)
            .map(|s| s.model_id)
            .unwrap_or_else(|| model.to_string());
        let spec = self.acquire(&canonical, true).await?;
        let mut lease = SplashInflightLease::new(Arc::clone(self), spec.model_id.clone());
        let probe = self.probe_splash(spec.port, 1500).await;
        if probe.state == ResidencyState::Released {
            // Splash restores released weights on the first completion request; a 1-token warm ping
            // loads the weights back into unified memory cleanly.
            let url = format!("http://127.0.0.1:{}/v1/chat/completions", spec.port);
            let _ = self
                .http
                .post(&url)
                .json(&serde_json::json!({
                    "model": spec.model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                    "reasoning_effort": spec.default_reasoning_effort(),
                }))
                .timeout(Duration::from_secs(120))
                .send()
                .await;
        }
        lease.release_now();
        Ok(spec)
    }

    pub async fn model_snapshots_async(&self, force: bool) -> Vec<ModelStatusSnapshot> {
        let (specs, ordered_ids) = self.refresh_models_async(force).await;
        let specs_for_graph = specs.clone();
        let asset_graph_fut =
            tokio::task::spawn_blocking(move || compute_mac_asset_graph(&specs_for_graph));
        let backend_version = self.splash_version().await;
        let targets: Vec<ModelSpec> = ordered_ids
            .into_iter()
            .filter_map(|id| specs.get(&id).cloned())
            .collect();
        let probe_fut = join_all(targets.into_iter().map(|spec| {
            let port = spec.port;
            async move {
                let probe = self.probe_splash(port, 1200).await;
                (spec, probe)
            }
        }));
        let (probed, asset_graph_res) = tokio::join!(probe_fut, asset_graph_fut);
        let mut asset_graph = asset_graph_res.unwrap_or_default();

        let mut out = Vec::with_capacity(probed.len());
        let mut guard = self.inner.lock();
        let active_default = guard
            .default_model
            .as_deref()
            .filter(|d| guard.specs.contains_key(*d))
            .or_else(|| guard.ordered_ids.first().map(String::as_str))
            .map(ToString::to_string);
        let hw = detect_host_hardware();
        for (spec, probe) in probed {
            let effective_state = guard.core.sync_probed_state(&spec.model_id, probe.state);
            let is_default = active_default.as_deref() == Some(spec.model_id.as_str());
            let pinned = guard.core.is_pinned(&spec.model_id);
            let inflight = guard.core.inflight_count(&spec.model_id);
            let effective_max_mem = resolve_max_memory(&spec, &self.cfg, hw);
            let draft_status = spec.draft_status().to_string();
            let reasoning_efforts = spec
                .supported_reasoning_efforts()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let default_reasoning_effort = spec.default_reasoning_effort().to_string();
            let summary = asset_graph.remove(&spec.model_id).unwrap_or_default();
            let logical_size_bytes = if summary.logical_size_bytes > 0 {
                summary.logical_size_bytes
            } else {
                spec.file_size_bytes.unwrap_or(0)
            };
            let effective_size_bytes = (logical_size_bytes > 0)
                .then_some(logical_size_bytes)
                .or(spec.file_size_bytes);
            out.push(ModelStatusSnapshot {
                model_id: spec.model_id,
                port: spec.port,
                service: spec.service,
                family: spec.family,
                model_dir: spec.model_dir,
                max_memory: effective_max_mem,
                state: effective_state,
                is_default,
                pinned,
                inflight,
                effective_gpu_share: probe.effective_gpu_share(),
                thermal_state: probe.thermal_state,
                memory_pressure: probe.memory_pressure,
                active_requests: probe.active_requests,
                format: spec.format,
                quantization: spec.quantization,
                size_bytes: effective_size_bytes,
                logical_size_bytes,
                exclusive_reclaimable_bytes: summary.exclusive_reclaimable_bytes,
                assets: summary.assets,
                mmproj_shared: spec.mmproj_shared,
                symlink_target: summary.symlink_target,
                backend_version: backend_version.clone(),
                supports_vision: spec.supports_vision,
                supports_video: spec.supports_video,
                vision_status: spec.vision_status,
                draft_status,
                draft_kind: spec.draft_kind,
                reasoning_efforts,
                default_reasoning_effort,
            });
        }
        out
    }

    pub async fn model_snapshots(&self, force_refresh: bool) -> Vec<ModelStatusSnapshot> {
        self.model_snapshots_async(force_refresh).await
    }

    pub async fn health_snapshot(&self, force_refresh: bool) -> HealthSnapshot {
        let snaps = self.model_snapshots_async(force_refresh).await;
        let (skipped, default_model) = {
            let guard = self.inner.lock();
            let default_model = if let Some(pref) = &guard.default_model
                && guard.specs.contains_key(pref)
            {
                Some(pref.clone())
            } else {
                guard.ordered_ids.first().cloned()
            };
            (guard.skipped.clone(), default_model)
        };
        let mut models = BTreeMap::new();
        let mut model_states = BTreeMap::new();
        for s in snaps {
            models.insert(s.model_id.clone(), s.port);
            model_states.insert(
                s.model_id.clone(),
                serde_json::json!({
                    "port": s.port,
                    "service": s.service,
                    "family": s.family,
                    "model_dir": s.model_dir,
                    "state": s.state.as_str(),
                    "pinned": s.pinned,
                    "inflight": s.inflight,
                }),
            );
        }
        HealthSnapshot {
            status: "ok",
            engine: self.cfg.engine.clone(),
            adaptive: true,
            default_model,
            max_hot: self.cfg.max_hot,
            models,
            model_states,
            skipped,
        }
    }

    pub async fn shutdown_managed_children(&self) {
        let mut children = self.children.lock().await;
        for (model, mut child) in children.drain() {
            info!(model, "stopping Mira-spawned Splash child process group");
            terminate_process_group(&mut child).await;
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_catalog(
        &self,
        specs: BTreeMap<String, ModelSpec>,
        ordered_ids: Vec<String>,
    ) {
        {
            let mut guard = self.inner.lock();
            guard.test_catalog_override = Some((specs, ordered_ids));
        }
        self.refresh_models_sync(true);
    }

    #[cfg(test)]
    pub(crate) fn set_test_catalog_deferred(
        &self,
        specs: BTreeMap<String, ModelSpec>,
        ordered_ids: Vec<String>,
    ) {
        let mut guard = self.inner.lock();
        guard.test_catalog_override = Some((specs, ordered_ids));
    }

    #[cfg(test)]
    pub(crate) fn set_test_model_state(&self, model: &str, state: ResidencyState) {
        let mut guard = self.inner.lock();
        guard.core.set_state(model, state);
    }

    #[cfg(test)]
    pub(crate) fn test_inflight_count(&self, model: &str) -> usize {
        let guard = self.inner.lock();
        guard.core.inflight_count(model)
    }

    #[cfg(test)]
    pub(crate) fn test_residency_state(&self, model: &str) -> Option<ResidencyState> {
        let guard = self.inner.lock();
        guard.core.states.get(model).copied()
    }

    #[cfg(test)]
    pub(crate) fn test_is_retiring(&self, model: &str) -> bool {
        let guard = self.inner.lock();
        guard.core.is_retiring(model)
    }

    #[cfg(test)]
    pub(crate) fn test_retiring_spec_present(&self, model: &str) -> bool {
        let guard = self.inner.lock();
        guard.retiring_specs.contains_key(model)
    }

    #[cfg(test)]
    pub(crate) fn test_scan_count(&self) -> usize {
        self.test_scan_count.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn reset_test_scan_count(&self) {
        self.test_scan_count.store(0, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn set_test_scan_delay_ms(&self, ms: u64) {
        self.test_scan_delay_ms.store(ms, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn set_test_last_scan(&self, ts: Option<Instant>) {
        let mut guard = self.inner.lock();
        guard.last_scan = ts;
    }
}

fn next_readiness_backoff_ms(current_ms: u64) -> u64 {
    current_ms.saturating_mul(2).min(SPLASH_POLL_MAX_MS)
}

pub(crate) async fn terminate_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        if let Some(pid) = child.id() {
            let pgid = format!("-{pid}");
            let _ = std::process::Command::new("/bin/kill")
                .args(["-TERM", &pgid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            if tokio::time::timeout(Duration::from_millis(400), child.wait())
                .await
                .is_ok()
            {
                return;
            }
            let _ = std::process::Command::new("/bin/kill")
                .args(["-KILL", &pgid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            return;
        }
    }
    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct HostHardwareProfile {
    /// Apple Silicon generation parsed from `machdep.cpu.brand_string` (e.g., `Apple M5 Max` -> `Some(5)`).
    pub apple_silicon_gen: Option<u8>,
    /// Total unified memory in GiB (`0` when unknown/non-macOS).
    pub total_memory_gib: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct SplashCapabilities {
    pub probed: bool,
    pub supports_activations: bool,
    pub supports_kv_format: bool,
    pub supports_kv_nvfp4: bool,
    pub supports_kv_q4_gs32_zpf16: bool,
    pub supports_mmproj: bool,
    pub supports_language_only: bool,
    pub supports_max_concurrent_requests: bool,
    pub supports_decode_gap: bool,
    pub supports_gpu_share: bool,
    pub supports_offline: bool,
    pub supports_max_cache_disk: bool,
    pub supports_cache_history_spacing: bool,
}

fn help_supports_flag(help: &str, flag: &str) -> bool {
    let bytes = help.as_bytes();
    let mut start = 0;
    while let Some(offset) = help[start..].find(flag) {
        let idx = start + offset;
        let end = idx + flag.len();
        let boundary_before = idx == 0
            || !matches!(bytes[idx - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_');
        let boundary_after = end == bytes.len()
            || !matches!(bytes[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_');
        if boundary_before && boundary_after {
            return true;
        }
        start = end;
    }
    false
}

impl SplashCapabilities {
    pub(crate) const fn unprobed() -> Self {
        Self {
            probed: false,
            supports_activations: false,
            supports_kv_format: false,
            supports_kv_nvfp4: false,
            supports_kv_q4_gs32_zpf16: false,
            supports_mmproj: false,
            supports_language_only: false,
            supports_max_concurrent_requests: false,
            supports_decode_gap: false,
            supports_gpu_share: false,
            supports_offline: false,
            supports_max_cache_disk: false,
            supports_cache_history_spacing: false,
        }
    }

    pub(crate) fn parse_help(help: &str) -> Self {
        let supports_kv_format = help_supports_flag(help, "--kv-format");
        Self {
            probed: true,
            supports_activations: help_supports_flag(help, "--activations"),
            supports_kv_format,
            supports_kv_nvfp4: supports_kv_format && help.contains("nvfp4"),
            supports_kv_q4_gs32_zpf16: supports_kv_format && help.contains("q4_gs32_zpf16"),
            supports_mmproj: help_supports_flag(help, "--mmproj"),
            supports_language_only: help_supports_flag(help, "--language-only"),
            supports_max_concurrent_requests: help_supports_flag(help, "--max-concurrent-requests"),
            supports_decode_gap: help_supports_flag(help, "--decode-gap"),
            supports_gpu_share: help_supports_flag(help, "--gpu-share"),
            supports_offline: help_supports_flag(help, "--offline"),
            supports_max_cache_disk: help_supports_flag(help, "--max-cache-disk"),
            supports_cache_history_spacing: help_supports_flag(help, "--cache-history-spacing"),
        }
    }

    pub(crate) const fn max_concurrent_requests_upper_bound(self) -> u8 {
        if self.probed && !self.supports_decode_gap {
            MAX_CONCURRENT_REQUESTS_LEGACY_18X
        } else {
            MAX_CONCURRENT_REQUESTS_19PLUS
        }
    }
}

pub(crate) fn parse_apple_silicon_gen(brand: &str) -> Option<u8> {
    let mut tokens = brand.split_whitespace();
    while let Some(tok) = tokens.next() {
        if tok.eq_ignore_ascii_case("Apple")
            && let Some(chip) = tokens.next()
            && let Some(rest) = chip.strip_prefix('M').or_else(|| chip.strip_prefix('m'))
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return rest.parse::<u8>().ok().filter(|&g| g > 0);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn detect_macos_cpu_brand() -> Option<String> {
    let name = std::ffi::CString::new("machdep.cpu.brand_string").ok()?;
    let mut size: usize = 0;
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 || size > 512 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let rc2 = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc2 != 0 {
        return None;
    }
    if let Some(nul) = buf.iter().position(|&b| b == 0) {
        buf.truncate(nul);
    }
    let brand = String::from_utf8_lossy(&buf).trim().to_string();
    (!brand.is_empty()).then_some(brand)
}

#[cfg(not(target_os = "macos"))]
fn detect_macos_cpu_brand() -> Option<String> {
    None
}

fn detect_host_hardware() -> &'static HostHardwareProfile {
    static HW: OnceLock<HostHardwareProfile> = OnceLock::new();
    HW.get_or_init(|| {
        let apple_silicon_gen = detect_macos_cpu_brand()
            .as_deref()
            .and_then(parse_apple_silicon_gen);
        let total_memory_gib = crate::telemetry::detect_total_memory_bytes() / (1024 * 1024 * 1024);
        HostHardwareProfile {
            apple_silicon_gen,
            total_memory_gib,
        }
    })
}

fn resolve_kv_format(
    cfg: &LlmConfig,
    family: &str,
    caps: SplashCapabilities,
) -> Option<&'static str> {
    let explicit = cfg
        .kv_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match explicit.map(str::to_ascii_lowercase).as_deref() {
        Some("int8") => {
            if caps.probed && !caps.supports_kv_format {
                warn!(
                    "installed Splash does not support --kv-format; ignoring [llm].kv_format=int8"
                );
                None
            } else {
                Some("int8")
            }
        }
        Some("bf16") => {
            if caps.probed && !caps.supports_kv_format {
                warn!(
                    "installed Splash does not support --kv-format; ignoring [llm].kv_format=bf16"
                );
                None
            } else {
                Some("bf16")
            }
        }
        Some("nvfp4") => {
            if family != "Qwen4-35B-A3B" {
                None
            } else if caps.probed && !caps.supports_kv_nvfp4 {
                warn!(
                    family,
                    "installed Splash does not support --kv-format nvfp4; ignoring [llm].kv_format"
                );
                None
            } else {
                Some("nvfp4")
            }
        }
        Some("q4_gs32_zpf16") => {
            if family != "Muse-Glimmer-1.5-30B" {
                None
            } else if caps.probed && !caps.supports_kv_q4_gs32_zpf16 {
                warn!(
                    family,
                    "installed Splash does not support --kv-format q4_gs32_zpf16 (requires Splash 1.9.1+); ignoring [llm].kv_format"
                );
                None
            } else {
                Some("q4_gs32_zpf16")
            }
        }
        None | Some("auto") | Some("adaptive") => {
            if family == "Qwen4-35B-A3B" && caps.supports_kv_nvfp4 {
                Some("nvfp4")
            } else if family == "Muse-Glimmer-1.5-30B" && caps.supports_kv_q4_gs32_zpf16 {
                Some("q4_gs32_zpf16")
            } else {
                None
            }
        }
        Some(other) => {
            warn!(
                kv_format = other,
                family, "ignoring unsupported [llm].kv_format"
            );
            None
        }
    }
}

fn resolve_activations(
    cfg: &LlmConfig,
    family: &str,
    hw: &HostHardwareProfile,
    caps: SplashCapabilities,
) -> Option<&'static str> {
    let explicit = cfg
        .activations
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match explicit.map(str::to_ascii_lowercase).as_deref() {
        Some("auto") => {
            if caps.probed && !caps.supports_activations {
                warn!(
                    "installed Splash does not support --activations; ignoring [llm].activations=auto"
                );
                None
            } else {
                Some("auto")
            }
        }
        Some("bf16") => {
            if caps.probed && !caps.supports_activations {
                warn!(
                    "installed Splash does not support --activations; ignoring [llm].activations=bf16"
                );
                None
            } else {
                Some("bf16")
            }
        }
        None | Some("adaptive") => {
            // Splash 1.9.2+ defaults Inkling-2 to bf16 because INT8 prefill degrades its KL;
            // keep Splash's native default on Inkling families unless explicitly overridden.
            if family.to_ascii_lowercase().starts_with("inkling") {
                return None;
            }
            let is_m5_or_newer = hw
                .apple_silicon_gen
                .is_some_and(|g| g >= ADAPTIVE_ACTIVATIONS_MIN_APPLE_SILICON_GEN);
            (is_m5_or_newer && caps.supports_activations).then_some("auto")
        }
        Some(other) => {
            warn!(
                activations = other,
                "ignoring unsupported [llm].activations"
            );
            None
        }
    }
}

fn resolve_max_concurrent_requests(
    cfg: &LlmConfig,
    hw: &HostHardwareProfile,
    caps: SplashCapabilities,
) -> Option<u8> {
    if let Some(value) = cfg.max_concurrent_requests {
        if caps.probed && !caps.supports_max_concurrent_requests {
            warn!(
                max_concurrent_requests = value,
                "installed Splash does not support --max-concurrent-requests; ignoring"
            );
            return None;
        }
        let max_allowed = caps.max_concurrent_requests_upper_bound();
        if !(1..=max_allowed).contains(&value) {
            warn!(
                max_concurrent_requests = value,
                max_allowed,
                "ignoring out-of-range [llm].max_concurrent_requests (expected 1..={max_allowed})"
            );
            return None;
        }
        return Some(value);
    }
    (hw.total_memory_gib >= ADAPTIVE_HIGH_CONCURRENCY_MIN_MEM_GIB
        && caps.supports_max_concurrent_requests)
        .then_some(ADAPTIVE_HIGH_CONCURRENCY_LANES)
}

fn resolve_gpu_share(gpu_share: u8, caps: SplashCapabilities) -> Option<u8> {
    if !(50..100).contains(&gpu_share) {
        return None;
    }
    if caps.probed && !caps.supports_gpu_share {
        warn!(
            gpu_share,
            "installed Splash does not support --gpu-share; omitting flag"
        );
        return None;
    }
    Some(gpu_share)
}

#[cfg(test)]
fn build_splash_serve_args(spec: &ModelSpec, cfg: &LlmConfig, gpu_share: u8) -> Vec<String> {
    build_splash_serve_args_for_host(
        spec,
        cfg,
        gpu_share,
        &HostHardwareProfile::default(),
        SplashCapabilities::unprobed(),
    )
}

fn resolve_max_memory(spec: &ModelSpec, cfg: &LlmConfig, hw: &HostHardwareProfile) -> String {
    if let Some(explicit) = cfg
        .max_memory
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return explicit.to_string();
    }
    if spec.family == "Muse-Glimmer-1.5-30B" && hw.total_memory_gib > 0 {
        return if hw.total_memory_gib >= 64 {
            "44G".to_string()
        } else if hw.total_memory_gib >= 44 {
            "34G".to_string()
        } else if hw.total_memory_gib >= 32 {
            "24G".to_string()
        } else {
            format!("{}G", (hw.total_memory_gib * 3 / 4).max(16))
        };
    }
    spec.max_memory.clone()
}

fn resolve_max_context(cfg: &LlmConfig) -> String {
    cfg.max_context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_string()
}

fn has_extra_flag(extra_args: &[String], flag: &str) -> bool {
    let prefix = format!("{flag}=");
    extra_args
        .iter()
        .any(|arg| arg == flag || arg.starts_with(&prefix))
}

fn has_extra_flag_zero(extra_args: &[String], flag: &str) -> bool {
    let prefix = format!("{flag}=");
    let mut i = 0;
    while i < extra_args.len() {
        let arg = &extra_args[i];
        if arg == flag {
            if extra_args.get(i + 1).is_some_and(|v| v.trim() == "0") {
                return true;
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix(&prefix)
            && val.trim() == "0"
        {
            return true;
        }
        i += 1;
    }
    false
}

fn splash_cache_dir_for_spec(spec: &ModelSpec) -> PathBuf {
    let mut i = 0;
    while i < spec.extra_args.len() {
        let arg = &spec.extra_args[i];
        if arg == "--cache-dir"
            && let Some(dir) = spec.extra_args.get(i + 1)
            && !dir.trim().is_empty()
        {
            return expand_tilde(dir.trim());
        }
        if let Some(dir) = arg.strip_prefix("--cache-dir=")
            && !dir.trim().is_empty()
        {
            return expand_tilde(dir.trim());
        }
        i += 1;
    }
    expand_tilde("~/Library/Caches/Splash/prefix-cache")
}

fn detect_cache_free_gib(spec: &ModelSpec) -> Option<u64> {
    let cache_dir = splash_cache_dir_for_spec(spec);
    crate::downloader::disk_free_bytes_for_path(&cache_dir).map(|b| b / (1024 * 1024 * 1024))
}

fn is_local_model_spec_path(spec: &ModelSpec) -> bool {
    let dir = spec.model_dir.trim();
    !dir.is_empty()
        && !spec.weight_key.trim().is_empty()
        && !dir.starts_with("http://")
        && !dir.starts_with("https://")
        && Path::new(dir).is_absolute()
}

fn is_local_model_complete_on_disk(spec: &ModelSpec) -> bool {
    if !is_local_model_spec_path(spec) {
        return false;
    }
    let dir = spec.model_dir.trim();
    let path = Path::new(dir);
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.is_file() {
        let partial_part = PathBuf::from(format!("{dir}.part"));
        let partial_inc = PathBuf::from(format!("{dir}.incomplete"));
        meta.len() > 0 && !partial_part.exists() && !partial_inc.exists()
    } else if meta.is_dir() {
        let weight_ok = Path::new(&spec.weight_key).is_file() || path.join("config.json").is_file();
        let has_incomplete = fs::read_dir(path)
            .ok()
            .map(|rd| {
                rd.flatten().any(|entry| {
                    let name = entry.file_name();
                    let s = name.to_string_lossy();
                    s.ends_with(".incomplete") || s.ends_with(".part")
                })
            })
            .unwrap_or(false);
        weight_ok && !has_incomplete
    } else {
        false
    }
}

#[cfg(test)]
fn build_splash_serve_args_for_host(
    spec: &ModelSpec,
    cfg: &LlmConfig,
    gpu_share: u8,
    hw: &HostHardwareProfile,
    caps: SplashCapabilities,
) -> Vec<String> {
    build_splash_serve_args_for_host_with_context(
        spec,
        cfg,
        gpu_share,
        hw,
        caps,
        None,
        is_local_model_spec_path(spec),
    )
}

fn build_splash_serve_args_for_host_with_context(
    spec: &ModelSpec,
    cfg: &LlmConfig,
    gpu_share: u8,
    hw: &HostHardwareProfile,
    caps: SplashCapabilities,
    cache_free_gib: Option<u64>,
    local_model_complete: bool,
) -> Vec<String> {
    let mut args = vec![
        "serve".to_string(),
        "--port".to_string(),
        spec.port.to_string(),
        "--model".to_string(),
        spec.model_id.clone(),
        "--model-dir".to_string(),
        spec.model_dir.clone(),
    ];
    if let Some(ref mmproj) = spec.mmproj_path
        && (!caps.probed || caps.supports_mmproj)
    {
        args.push("--mmproj".to_string());
        args.push(mmproj.clone());
    }
    if let Some(ref draft_dir) = spec.draft_dir {
        args.push("--draft-model".to_string());
        args.push(draft_dir.clone());
    }
    if local_model_complete
        && caps.supports_offline
        && !has_extra_flag(&spec.extra_args, "--offline")
    {
        args.push("--offline".to_string());
    }
    let max_memory = resolve_max_memory(spec, cfg, hw);
    let max_context = resolve_max_context(cfg);
    args.extend([
        "--served-model-name".to_string(),
        spec.model_id.clone(),
        "--announce-served-name".to_string(),
        "--max-memory".to_string(),
        max_memory,
        // Keep Splash's own idle-release disabled so Arbiter is the single source of truth:
        // pinned models never auto-release, and unpinned models are reaped by Arbiter.
        "--idle-release".to_string(),
        "off".to_string(),
        // Serve each model's native context window (or user-configured cap) without forcing YaRN.
        "--max-context".to_string(),
        max_context,
        "--no-webui".to_string(),
    ]);
    // Preserve per-model-hashed SSD prefix caches across restarts by default (14-day Splash GC),
    // unless disabled via `[llm].persistent_cache = false` (privacy opt-out from on-disk
    // `splash-replies` / token persistence) or incompatible `--max-cache-disk 0` in `extra_args`.
    if cfg.persistent_cache.unwrap_or(true)
        && !has_extra_flag_zero(&spec.extra_args, "--max-cache-disk")
        && !has_extra_flag(&spec.extra_args, "--persistent-cache")
    {
        args.push("--persistent-cache".to_string());
    }
    if caps.supports_max_cache_disk
        && cache_free_gib.is_some_and(|free| free >= PERSISTENT_CACHE_MIN_FREE_DISK_GIB)
        && !has_extra_flag(&spec.extra_args, "--max-cache-disk")
    {
        args.push("--max-cache-disk".to_string());
        args.push(PERSISTENT_CACHE_MAX_DISK_SIZE.to_string());
    }
    if caps.supports_cache_history_spacing
        && !has_extra_flag(&spec.extra_args, "--cache-history-spacing")
    {
        args.push("--cache-history-spacing".to_string());
        args.push(PERSISTENT_CACHE_HISTORY_SPACING.to_string());
    }

    let act_override = resolve_activations(cfg, &spec.family, hw, caps);
    let kv_override = resolve_kv_format(cfg, &spec.family, caps);
    let gpu_share_arg = resolve_gpu_share(gpu_share, caps);
    let max_conc_arg = resolve_max_concurrent_requests(cfg, hw, caps);

    let mut i = 0;
    while i < spec.extra_args.len() {
        let arg = &spec.extra_args[i];
        let skip_pair = (act_override.is_some() && arg == "--activations")
            || (kv_override.is_some() && arg == "--kv-format")
            || (gpu_share_arg.is_some() && arg == "--gpu-share")
            || (max_conc_arg.is_some() && arg == "--max-concurrent-requests");
        if skip_pair {
            i += 2;
            continue;
        }
        let skip_eq = (act_override.is_some() && arg.starts_with("--activations="))
            || (kv_override.is_some() && arg.starts_with("--kv-format="))
            || (gpu_share_arg.is_some() && arg.starts_with("--gpu-share="))
            || (max_conc_arg.is_some() && arg.starts_with("--max-concurrent-requests="));
        if skip_eq {
            i += 1;
            continue;
        }
        args.push(arg.clone());
        i += 1;
    }

    if let Some(act) = act_override {
        args.push("--activations".to_string());
        args.push(act.to_string());
    }
    if let Some(kv) = kv_override {
        args.push("--kv-format".to_string());
        args.push(kv.to_string());
    }
    if let Some(share) = gpu_share_arg {
        args.push("--gpu-share".to_string());
        args.push(share.to_string());
    }
    if let Some(max_conc) = max_conc_arg {
        args.push("--max-concurrent-requests".to_string());
        args.push(max_conc.to_string());
    }
    args
}

fn splash_log_path(logs_dir: &Path, service: &str) -> PathBuf {
    let safe: String = service
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = if safe.is_empty() { "model" } else { &safe };
    logs_dir.join(format!("splash-{stem}.log"))
}

fn open_splash_log_stdio(logs_dir: &Path, service: &str) -> (Stdio, Stdio, PathBuf) {
    let path = splash_log_path(logs_dir, service);
    if fs::create_dir_all(logs_dir).is_err() {
        return (Stdio::null(), Stdio::null(), path);
    }
    if let Ok(meta) = fs::metadata(&path)
        && meta.len() >= MAX_SPLASH_LOG_BYTES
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_evicts_inflight_or_pinned_models() {
        let mut core = ArbiterCore::new(2, ["m1".to_string()]);
        core.sync_catalog(&["m1".into(), "m2".into(), "m3".into()]);
        core.commit_acquire("m1");
        core.release_inflight("m1");
        core.commit_acquire("m2"); // still inflight!

        let victims = core.plan_evictions("m3");
        assert!(
            victims.is_empty(),
            "pinned m1 and inflight m2 must never be evicted"
        );

        // Once m2 finishes, m2 becomes the sole evictable victim
        core.release_inflight("m2");
        let victims2 = core.plan_evictions("m3");
        assert_eq!(victims2, vec!["m2".to_string()]);
    }

    #[test]
    fn evicts_strict_lru_order() {
        let mut core = ArbiterCore::new(2, []);
        core.sync_catalog(&["a".into(), "b".into(), "c".into()]);
        core.commit_acquire("a");
        core.release_inflight("a");
        core.commit_acquire("b");
        core.release_inflight("b");
        // Touch `a` again so `b` becomes LRU
        assert!(core.try_fast_acquire("a"));
        core.release_inflight("a");

        let victims = core.plan_evictions("c");
        assert_eq!(victims, vec!["b".to_string()]);
    }

    #[test]
    fn idle_reaper_never_evicts_pinned_or_inflight_or_fresh_models() {
        let mut core = ArbiterCore::new(3, ["pinned_m".to_string()]);
        core.sync_catalog(&[
            "pinned_m".into(),
            "stale_unpinned".into(),
            "fresh_unpinned".into(),
            "busy_unpinned".into(),
        ]);
        for m in [
            "pinned_m",
            "stale_unpinned",
            "fresh_unpinned",
            "busy_unpinned",
        ] {
            core.commit_acquire(m);
            if m != "busy_unpinned" {
                core.release_inflight(m);
            }
        }
        let now = Instant::now();
        let stale_ts = now - Duration::from_secs(2000);
        core.last_used_at.insert("pinned_m".into(), stale_ts);
        core.last_used_at.insert("stale_unpinned".into(), stale_ts);
        core.last_used_at.insert("busy_unpinned".into(), stale_ts);
        core.last_used_at
            .insert("fresh_unpinned".into(), now - Duration::from_secs(10));

        let to_release = core.plan_idle_releases(now, Duration::from_secs(1800));
        assert_eq!(
            to_release,
            vec!["stale_unpinned".to_string()],
            "only expired unpinned non-inflight models may be idle-released"
        );
    }

    #[test]
    fn splash_serve_args_enable_persistent_cache_and_auto_context() {
        let spec = ModelSpec {
            model_id: "incoai/Qwen4-35B-A3B-Splash".into(),
            port: 8007,
            service: "qwen4".into(),
            family: "Qwen4-35B-A3B".into(),
            model_dir: "/models/qwen4".into(),
            draft_dir: Some("/hf/dflash2".into()),
            max_memory: "52G".into(),
            extra_args: vec![
                "--ple-memory".into(),
                "off".into(),
                "--weights".into(),
                "auto".into(),
            ],
            weight_key: "/models/qwen4/w.safetensors".into(),
            ..Default::default()
        };
        let cfg = LlmConfig::default();
        let args = build_splash_serve_args(&spec, &cfg, 100);
        assert!(
            args.windows(2)
                .any(|w| w == ["--draft-model", "/hf/dflash2"])
        );
        assert!(args.windows(2).any(|w| w == ["--idle-release", "off"]));
        assert!(args.windows(2).any(|w| w == ["--max-context", "auto"]));
        assert!(args.iter().any(|a| a == "--persistent-cache"));
        // Default config stays 100% Splash 1.7.x compatible (omits --kv-format, --gpu-share, --activations, --max-concurrent-requests for Qwen4).
        assert!(!args.iter().any(|a| a == "--activations"));
        assert!(!args.iter().any(|a| a == "--kv-format"));
        assert!(!args.iter().any(|a| a == "--gpu-share"));
        assert!(!args.iter().any(|a| a == "--max-concurrent-requests"));
    }

    #[test]
    fn splash_serve_args_omit_draft_model_when_none() {
        let spec = ModelSpec {
            model_id: "local/Custom-Qwen3.8-27B-4bit".into(),
            port: 8012,
            service: "dyn_12345678".into(),
            family: "Qwen3.8-27B".into(),
            model_dir: "/models/qwen38".into(),
            draft_dir: None,
            max_memory: "44G".into(),
            extra_args: vec!["--activations".into(), "auto".into()],
            weight_key: "/models/qwen38/w.safetensors".into(),
            ..Default::default()
        };
        let cfg = LlmConfig::default();
        let args = build_splash_serve_args(&spec, &cfg, 100);
        assert!(!args.iter().any(|a| a == "--draft-model"));
        assert!(
            args.windows(2)
                .any(|w| w == ["--model-dir", "/models/qwen38"])
        );
        assert!(args.windows(2).any(|w| w == ["--idle-release", "off"]));
        assert!(args.windows(2).any(|w| w == ["--activations", "auto"]));
    }

    #[test]
    fn splash_serve_args_apply_kv_format_activations_and_gpu_share_safely() {
        let qwen4 = ModelSpec {
            model_id: "incoai/Qwen4-35B-A3B-Splash".into(),
            port: 8007,
            service: "qwen4".into(),
            family: "Qwen4-35B-A3B".into(),
            model_dir: "/models/qwen4".into(),
            draft_dir: None,
            max_memory: "52G".into(),
            extra_args: vec![
                "--ple-memory".into(),
                "off".into(),
                "--weights".into(),
                "auto".into(),
            ],
            weight_key: "/models/qwen4/w.safetensors".into(),
            ..Default::default()
        };
        let qwen38 = ModelSpec {
            model_id: "incoai/Qwen3.8-27B-Splash".into(),
            port: 8001,
            service: "qwen38".into(),
            family: "Qwen3.8-27B".into(),
            model_dir: "/models/qwen38".into(),
            draft_dir: None,
            max_memory: "44G".into(),
            extra_args: vec![
                "--activations".into(),
                "auto".into(),
                "--weights".into(),
                "auto".into(),
            ],
            weight_key: "/models/qwen38/w.safetensors".into(),
            ..Default::default()
        };

        // 1) nvfp4 applies ONLY to Qwen4-35B-A3B; bf16 activations overrides Qwen3.8 without duplication; gpu_share < 100 emits flag.
        let cfg_nvfp4 = LlmConfig {
            kv_format: Some("nvfp4".into()),
            activations: Some("bf16".into()),
            gpu_share: Some(75),
            ..Default::default()
        };
        let q4_args = build_splash_serve_args(&qwen4, &cfg_nvfp4, 75);
        assert!(q4_args.windows(2).any(|w| w == ["--kv-format", "nvfp4"]));
        assert!(q4_args.windows(2).any(|w| w == ["--activations", "bf16"]));
        assert_eq!(q4_args.iter().filter(|a| *a == "--activations").count(), 1);
        assert!(q4_args.windows(2).any(|w| w == ["--gpu-share", "75"]));

        let q38_args = build_splash_serve_args(&qwen38, &cfg_nvfp4, 75);
        assert!(
            !q38_args.iter().any(|a| a == "--kv-format"),
            "nvfp4 must be omitted for non-Qwen4-35B-A3B families"
        );
        assert!(q38_args.windows(2).any(|w| w == ["--activations", "bf16"]));
        assert_eq!(
            q38_args.iter().filter(|a| *a == "--activations").count(),
            1,
            "configured activations must replace existing extra_args --activations without duplicates"
        );
        assert!(q38_args.windows(2).any(|w| w == ["--gpu-share", "75"]));

        // 2) int8 / bf16 kv_format apply to any family; gpu_share == 100 omits --gpu-share.
        let cfg_bf16_kv = LlmConfig {
            kv_format: Some("bf16".into()),
            activations: None,
            gpu_share: Some(100),
            ..Default::default()
        };
        let q38_bf16 = build_splash_serve_args(&qwen38, &cfg_bf16_kv, 100);
        assert!(q38_bf16.windows(2).any(|w| w == ["--kv-format", "bf16"]));
        assert!(!q38_bf16.iter().any(|a| a == "--gpu-share"));

        // 3) kv_format = "auto" omits --kv-format; unprobed fallback accepts max_concurrent_requests 1..=64 and deduplicates extra_args.
        let cfg_auto_kv = LlmConfig {
            kv_format: Some("auto".into()),
            max_concurrent_requests: Some(64),
            ..Default::default()
        };
        let mut qwen4_with_conc = qwen4.clone();
        qwen4_with_conc
            .extra_args
            .extend(["--max-concurrent-requests".into(), "4".into()]);
        let q4_auto = build_splash_serve_args(&qwen4_with_conc, &cfg_auto_kv, 50);
        assert!(!q4_auto.iter().any(|a| a == "--kv-format"));
        assert!(q4_auto.windows(2).any(|w| w == ["--gpu-share", "50"]));
        assert!(
            q4_auto
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "64"])
        );
        assert_eq!(
            q4_auto
                .iter()
                .filter(|a| *a == "--max-concurrent-requests")
                .count(),
            1
        );

        // 4) Out-of-range unprobed max_concurrent_requests (0 or 65) is safely ignored (probed 1.8.x vs 1.9.0+ bounds are verified below).
        for bad in [0u8, 65u8] {
            let cfg_bad = LlmConfig {
                max_concurrent_requests: Some(bad),
                ..Default::default()
            };
            let args_bad = build_splash_serve_args(&qwen4, &cfg_bad, 100);
            assert!(
                !args_bad.iter().any(|a| a == "--max-concurrent-requests"),
                "out-of-range max_concurrent_requests={bad} must be omitted"
            );
        }
    }

    #[test]
    fn splash_190_decode_gap_capability_unlocks_64_concurrency_while_182_stays_at_8() {
        let qwen4 = ModelSpec {
            model_id: "incoai/Qwen4-35B-A3B-Splash".into(),
            port: 8007,
            service: "qwen4".into(),
            family: "Qwen4-35B-A3B".into(),
            model_dir: "/models/qwen4".into(),
            draft_dir: None,
            max_memory: "52G".into(),
            extra_args: vec![],
            weight_key: "/models/qwen4/w.safetensors".into(),
            ..Default::default()
        };
        let hw_m5_128 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 128,
        };

        let caps_190 = SplashCapabilities::parse_help(
            "--kv-format {int8,bf16,nvfp4}\n  --max-concurrent-requests REQUESTS\n                        requests the engine runs at once, 1 to 64\n  --decode-share SHARE\n  --decode-gap MS       the longest a prompt's prefill runs at once while other requests decode\n  --gpu-share PERCENT\n  --activations {auto,bf16}",
        );
        assert!(caps_190.probed);
        assert!(caps_190.supports_decode_gap);
        assert!(caps_190.supports_max_concurrent_requests);
        assert_eq!(caps_190.max_concurrent_requests_upper_bound(), 64);

        for valid in [1u8, 8, 16, 64] {
            let cfg = LlmConfig {
                max_concurrent_requests: Some(valid),
                ..Default::default()
            };
            let args = build_splash_serve_args_for_host(&qwen4, &cfg, 100, &hw_m5_128, caps_190);
            let expected = valid.to_string();
            assert!(
                args.windows(2)
                    .any(|w| w[0] == "--max-concurrent-requests" && w[1] == expected),
                "Splash 1.9.0 must accept max_concurrent_requests={valid}"
            );
        }
        for invalid in [0u8, 65, 255] {
            let cfg = LlmConfig {
                max_concurrent_requests: Some(invalid),
                ..Default::default()
            };
            let args = build_splash_serve_args_for_host(&qwen4, &cfg, 100, &hw_m5_128, caps_190);
            assert!(
                !args.iter().any(|a| a == "--max-concurrent-requests"),
                "Splash 1.9.0 must reject out-of-range max_concurrent_requests={invalid}"
            );
        }

        // Adaptive default on 128 GiB M5 Max is 4 when [llm].max_concurrent_requests is unset
        // (eliminating 8-lane cold-start calibration overhead while users needing 8+ still override explicitly).
        let adaptive_190 = build_splash_serve_args_for_host(
            &qwen4,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_190,
        );
        assert!(
            adaptive_190
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "4"])
        );

        // Splash 1.8.2 help text (no --decode-gap) accepts 1..=8 and rejects 9..=64
        let caps_182 = SplashCapabilities::parse_help(
            "--kv-format {int8,bf16,nvfp4}\n  --max-concurrent-requests REQUESTS\n                        requests the engine runs at once, 1 to 8\n  --decode-share SHARE\n  --gpu-share PERCENT\n  --activations {auto,bf16}",
        );
        assert!(caps_182.probed);
        assert!(!caps_182.supports_decode_gap);
        assert!(caps_182.supports_max_concurrent_requests);
        assert_eq!(caps_182.max_concurrent_requests_upper_bound(), 8);

        for valid in [1u8, 8] {
            let cfg = LlmConfig {
                max_concurrent_requests: Some(valid),
                ..Default::default()
            };
            let args = build_splash_serve_args_for_host(&qwen4, &cfg, 100, &hw_m5_128, caps_182);
            let expected = valid.to_string();
            assert!(
                args.windows(2)
                    .any(|w| w[0] == "--max-concurrent-requests" && w[1] == expected),
                "Splash 1.8.2 must accept max_concurrent_requests={valid}"
            );
        }
        for invalid in [0u8, 9, 16, 64, 65] {
            let cfg = LlmConfig {
                max_concurrent_requests: Some(invalid),
                ..Default::default()
            };
            let args = build_splash_serve_args_for_host(&qwen4, &cfg, 100, &hw_m5_128, caps_182);
            assert!(
                !args.iter().any(|a| a == "--max-concurrent-requests"),
                "Splash 1.8.2 must reject max_concurrent_requests={invalid}"
            );
        }
    }

    #[test]
    fn apple_silicon_brand_parser_covers_m1_through_future_and_non_apple_cpus() {
        assert_eq!(parse_apple_silicon_gen("Apple M1"), Some(1));
        assert_eq!(parse_apple_silicon_gen("Apple M2 Pro"), Some(2));
        assert_eq!(parse_apple_silicon_gen("Apple M3 Max"), Some(3));
        assert_eq!(parse_apple_silicon_gen("Apple M4 Ultra"), Some(4));
        assert_eq!(parse_apple_silicon_gen("Apple M5 Max"), Some(5));
        assert_eq!(parse_apple_silicon_gen("Apple M10 Ultra"), Some(10));
        assert_eq!(parse_apple_silicon_gen("Apple A18 Pro"), None);
        assert_eq!(
            parse_apple_silicon_gen("Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz"),
            None
        );
        assert_eq!(parse_apple_silicon_gen("VirtualApple @ 2.50GHz"), None);
        assert_eq!(parse_apple_silicon_gen(""), None);
    }

    #[test]
    fn splash_adaptive_tuning_respects_cpu_generation_memory_and_engine_capabilities() {
        let qwen4 = ModelSpec {
            model_id: "incoai/Qwen4-35B-A3B-Splash".into(),
            port: 8007,
            service: "qwen4".into(),
            family: "Qwen4-35B-A3B".into(),
            model_dir: "/models/qwen4".into(),
            draft_dir: Some("/hf/dflash2".into()),
            max_memory: "52G".into(),
            extra_args: vec![
                "--ple-memory".into(),
                "off".into(),
                "--weights".into(),
                "auto".into(),
            ],
            weight_key: "/models/qwen4/w.safetensors".into(),
            ..Default::default()
        };
        let qwen38 = ModelSpec {
            model_id: "incoai/Qwen3.8-27B-Splash".into(),
            port: 8001,
            service: "qwen38".into(),
            family: "Qwen3.8-27B".into(),
            model_dir: "/models/qwen38".into(),
            draft_dir: None,
            max_memory: "44G".into(),
            extra_args: vec![
                "--activations".into(),
                "auto".into(),
                "--weights".into(),
                "auto".into(),
            ],
            weight_key: "/models/qwen38/w.safetensors".into(),
            ..Default::default()
        };

        let caps_182 = SplashCapabilities::parse_help(
            "--kv-format {int8,bf16,nvfp4} --activations {auto,bf16} --max-concurrent-requests REQUESTS --gpu-share PERCENT",
        );
        let caps_178 =
            SplashCapabilities::parse_help("--kv-format {int8,bf16} --activations {auto,bf16}");
        let default_cfg = LlmConfig::default();

        // 1) M5 Max 128 GB + Splash 1.8.2 -> automatically enables activations=auto, kv_format=nvfp4, max_concurrent_requests=4
        let hw_m5_128 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 128,
        };
        let args_m5_128 =
            build_splash_serve_args_for_host(&qwen4, &default_cfg, 100, &hw_m5_128, caps_182);
        assert!(
            args_m5_128
                .windows(2)
                .any(|w| w == ["--activations", "auto"])
        );
        assert!(
            args_m5_128
                .windows(2)
                .any(|w| w == ["--kv-format", "nvfp4"])
        );
        assert!(
            args_m5_128
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "4"])
        );
        // Non-Qwen4 on M5 Max 128 GB must NOT receive nvfp4 and must NOT duplicate --activations
        let q38_m5_128 =
            build_splash_serve_args_for_host(&qwen38, &default_cfg, 100, &hw_m5_128, caps_182);
        assert!(!q38_m5_128.iter().any(|a| a == "--kv-format"));
        assert_eq!(
            q38_m5_128.iter().filter(|a| *a == "--activations").count(),
            1
        );
        assert!(
            q38_m5_128
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "4"])
        );

        // 2) M5 Pro 48 GB + Splash 1.8.2 -> enables activations=auto & nvfp4, omits high-concurrency flag (<96 GiB)
        let hw_m5_48 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 48,
        };
        let args_m5_48 =
            build_splash_serve_args_for_host(&qwen4, &default_cfg, 100, &hw_m5_48, caps_182);
        assert!(
            args_m5_48
                .windows(2)
                .any(|w| w == ["--activations", "auto"])
        );
        assert!(args_m5_48.windows(2).any(|w| w == ["--kv-format", "nvfp4"]));
        assert!(!args_m5_48.iter().any(|a| a == "--max-concurrent-requests"));

        // 3) M4 Max 128 GB + Splash 1.8.2 -> omits M5-only --activations auto, keeps nvfp4 + 4 lanes
        let hw_m4_128 = HostHardwareProfile {
            apple_silicon_gen: Some(4),
            total_memory_gib: 128,
        };
        let args_m4_128 =
            build_splash_serve_args_for_host(&qwen4, &default_cfg, 100, &hw_m4_128, caps_182);
        assert!(!args_m4_128.iter().any(|a| a == "--activations"));
        assert!(
            args_m4_128
                .windows(2)
                .any(|w| w == ["--kv-format", "nvfp4"])
        );
        assert!(
            args_m4_128
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "4"])
        );

        // 4) M2 Max 32 GB + Splash 1.8.2 -> omits M5 activations and concurrency flag, keeps Qwen4 nvfp4
        let hw_m2_32 = HostHardwareProfile {
            apple_silicon_gen: Some(2),
            total_memory_gib: 32,
        };
        let args_m2_32 =
            build_splash_serve_args_for_host(&qwen4, &default_cfg, 100, &hw_m2_32, caps_182);
        assert!(!args_m2_32.iter().any(|a| a == "--activations"));
        assert!(args_m2_32.windows(2).any(|w| w == ["--kv-format", "nvfp4"]));
        assert!(!args_m2_32.iter().any(|a| a == "--max-concurrent-requests"));

        // 5) M5 Max 128 GB + older Splash 1.7.8 -> safely drops unsupported nvfp4 / max-concurrent / gpu-share even if configured!
        let explicit_182_cfg = LlmConfig {
            kv_format: Some("nvfp4".into()),
            activations: None,
            max_concurrent_requests: Some(8),
            gpu_share: Some(75),
            ..Default::default()
        };
        let args_178 =
            build_splash_serve_args_for_host(&qwen4, &explicit_182_cfg, 75, &hw_m5_128, caps_178);
        assert!(args_178.windows(2).any(|w| w == ["--activations", "auto"]));
        assert!(!args_178.iter().any(|a| a == "--kv-format"));
        assert!(!args_178.iter().any(|a| a == "--max-concurrent-requests"));
        assert!(!args_178.iter().any(|a| a == "--gpu-share"));

        // 6) Explicit user overrides on M5 Max 128 GB always win over adaptive defaults (including 8+ lanes)
        let override_cfg = LlmConfig {
            kv_format: Some("int8".into()),
            activations: Some("bf16".into()),
            max_concurrent_requests: Some(8),
            ..Default::default()
        };
        let args_override =
            build_splash_serve_args_for_host(&qwen4, &override_cfg, 100, &hw_m5_128, caps_182);
        assert!(
            args_override
                .windows(2)
                .any(|w| w == ["--activations", "bf16"])
        );
        assert!(
            args_override
                .windows(2)
                .any(|w| w == ["--kv-format", "int8"])
        );
        assert!(
            args_override
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "8"])
        );
    }

    #[test]
    fn splash_log_file_creates_and_rotates_oversized_log() {
        let dir = std::env::temp_dir().join(format!("mira-splash-log-{}", uuid::Uuid::new_v4()));
        let (_, _, path) = open_splash_log_stdio(&dir, "qwen4/v1");
        assert_eq!(path.file_name().unwrap(), "splash-qwen4_v1.log");
        assert!(path.is_file());

        // Oversized log rotates to .log.prev on next open
        let f = fs::File::create(&path).unwrap();
        f.set_len(MAX_SPLASH_LOG_BYTES + 1).unwrap();
        drop(f);
        let (_, _, path2) = open_splash_log_stdio(&dir, "qwen4/v1");
        assert_eq!(path2, path);
        assert!(path.with_extension("log.prev").is_file());
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    /// Deterministic property test over 500 pseudo-random interleaved acquire/release/pin steps.
    #[test]
    fn property_arbiter_invariants_hold_under_random_sequences() {
        let models: Vec<String> = vec!["m0".into(), "m1".into(), "m2".into(), "m3".into()];
        let mut core = ArbiterCore::new(2, []);
        core.sync_catalog(&models);

        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };

        for _ in 0..500 {
            let idx = (next() as usize) % models.len();
            let target_or_m = &models[idx];
            match next() % 5 {
                0 | 1 => {
                    // Acquire
                    if !core.try_fast_acquire(target_or_m) {
                        let victims = core.plan_evictions(target_or_m);
                        for v in &victims {
                            assert_ne!(v, target_or_m, "must never evict target");
                            assert_eq!(
                                core.inflight_count(v),
                                0,
                                "must never evict inflight model {v}"
                            );
                            assert!(!core.is_pinned(v), "must never evict pinned model {v}");
                            core.mark_evicted(v);
                        }
                        core.commit_acquire(target_or_m);
                        // Exact post-acquire invariant: if hot_count exceeds max_hot,
                        // zero other loaded models may be evictable (all must be pinned or inflight).
                        if core.hot_count() > core.max_hot {
                            let leaked_evictable: Vec<&String> = models
                                .iter()
                                .filter(|name| {
                                    *name != target_or_m
                                        && core.states[*name] == ResidencyState::Loaded
                                        && core.inflight_count(name) == 0
                                        && !core.is_pinned(name)
                                })
                                .collect();
                            assert!(
                                leaked_evictable.is_empty(),
                                "hot_count={} > max_hot={} despite evictable models {:?}",
                                core.hot_count(),
                                core.max_hot,
                                leaked_evictable
                            );
                        }
                    }
                }
                2 => {
                    // Release inflight
                    if core.inflight_count(target_or_m) > 0 {
                        core.release_inflight(target_or_m);
                    }
                }
                3 => {
                    // Toggle pin (keep at most 1 pinned so eviction remains testable)
                    if core.is_pinned(target_or_m) {
                        core.set_pinned(target_or_m, false);
                    } else if core.pinned.is_empty() {
                        core.set_pinned(target_or_m, true);
                    }
                }
                _ => {
                    // External idle release simulation (only when idle)
                    if core.inflight_count(target_or_m) == 0
                        && core.states[target_or_m] == ResidencyState::Loaded
                    {
                        core.mark_evicted(target_or_m);
                    }
                }
            }

            // Invariant: any model with inflight > 0 MUST remain Loaded
            for name in &models {
                if core.inflight_count(name) > 0 {
                    assert_eq!(core.states[name], ResidencyState::Loaded);
                }
            }
        }
    }

    #[test]
    fn releasing_transition_blocks_fast_acquire_until_evicted_or_aborted() {
        let mut core = ArbiterCore::new(2, Vec::new());
        core.sync_catalog(&["org/model-a".to_string()]);
        core.commit_acquire("org/model-a");
        // Cannot begin release while inflight > 0
        assert!(!core.begin_release("org/model-a"));
        core.release_inflight("org/model-a");

        // Transition Loaded -> Releasing must block try_fast_acquire
        assert!(core.begin_release("org/model-a"));
        assert_eq!(core.states["org/model-a"], ResidencyState::Releasing);
        assert!(!core.try_fast_acquire("org/model-a"));

        // Abort restores Loaded; mark_evicted transitions to Released
        core.abort_release("org/model-a");
        assert_eq!(core.states["org/model-a"], ResidencyState::Loaded);
        assert!(core.begin_release("org/model-a"));
        core.mark_evicted("org/model-a");
        assert_eq!(core.states["org/model-a"], ResidencyState::Released);
    }

    #[test]
    fn sync_probed_state_preserves_releasing_and_active_inflight_invariants() {
        let mut core = ArbiterCore::new(2, Vec::new());
        core.sync_catalog(&["org/model-a".to_string(), "org/model-b".to_string()]);

        // 1) Releasing + stale Loaded probe -> stays Releasing (fast acquire stays blocked)
        core.commit_acquire("org/model-a");
        core.release_inflight("org/model-a");
        assert!(core.begin_release("org/model-a"));
        assert_eq!(
            core.sync_probed_state("org/model-a", ResidencyState::Loaded),
            ResidencyState::Releasing
        );
        assert_eq!(core.states["org/model-a"], ResidencyState::Releasing);
        assert!(!core.try_fast_acquire("org/model-a"));

        // Releasing + Released probe -> accepts transition to Released
        assert_eq!(
            core.sync_probed_state("org/model-a", ResidencyState::Released),
            ResidencyState::Released
        );
        assert_eq!(core.states["org/model-a"], ResidencyState::Released);

        // 2) Active inflight > 0 + stale Released/Stopped probe -> stays Loaded
        core.commit_acquire("org/model-b");
        assert_eq!(core.inflight_count("org/model-b"), 1);
        assert_eq!(
            core.sync_probed_state("org/model-b", ResidencyState::Released),
            ResidencyState::Loaded
        );
        assert_eq!(core.states["org/model-b"], ResidencyState::Loaded);
        assert_eq!(
            core.sync_probed_state("org/model-b", ResidencyState::Stopped),
            ResidencyState::Loaded
        );
        assert_eq!(core.states["org/model-b"], ResidencyState::Loaded);

        // Once inflight drops to 0, Released probe takes effect
        core.release_inflight("org/model-b");
        assert_eq!(
            core.sync_probed_state("org/model-b", ResidencyState::Released),
            ResidencyState::Released
        );
        assert_eq!(core.states["org/model-b"], ResidencyState::Released);
    }

    #[test]
    fn readiness_backoff_ramps_from_50ms_to_400ms_cap() {
        let mut delay = SPLASH_POLL_INITIAL_MS;
        let mut seq = vec![delay];
        for _ in 0..5 {
            delay = next_readiness_backoff_ms(delay);
            seq.push(delay);
        }
        assert_eq!(seq, vec![50, 100, 200, 400, 400, 400]);
    }

    fn make_mock_spec(model_id: &str, port: u16) -> ModelSpec {
        ModelSpec {
            model_id: model_id.to_string(),
            port,
            service: model_id.replace('/', "_"),
            family: "Qwen4-35B-A3B".to_string(),
            model_dir: format!("/models/{}", model_id.replace('/', "_")),
            draft_dir: None,
            max_memory: "32G".to_string(),
            extra_args: Vec::new(),
            weight_key: format!("/models/{}/w.safetensors", model_id.replace('/', "_")),
            ..Default::default()
        }
    }

    fn make_test_arbiter(max_hot: usize, pinned: Vec<String>, idle_release: &str) -> Arc<Arbiter> {
        let dir = std::env::temp_dir().join(format!("mira-arbiter-test-{}", uuid::Uuid::new_v4()));
        let cfg = LlmConfig {
            engine: "splash".to_string(),
            models_root: dir.join("models").to_string_lossy().into_owned(),
            hf_cache: dir.join("hf").to_string_lossy().into_owned(),
            splash_bin: "/nonexistent/splash".to_string(),
            default_model: None,
            max_hot,
            idle_release: idle_release.to_string(),
            scan_ttl_secs: 60,
            pinned_models: pinned,
            kv_format: None,
            activations: None,
            gpu_share: None,
            max_concurrent_requests: None,
            max_memory: None,
            max_context: None,
            persistent_cache: None,
            shared_mmproj: None,
            mmproj_overrides: BTreeMap::new(),
            managed_roots: Vec::new(),
        };
        let arbiter = Arbiter::new(cfg);
        arbiter.set_logs_dir(dir.join("logs"));
        arbiter
    }

    #[test]
    fn transient_catalog_omission_preserves_inflight_and_pin_intent() {
        let mut core = ArbiterCore::new(1, ["a".to_string()]);
        core.sync_catalog(&["a".into(), "b".into()]);
        core.commit_acquire("a");
        assert_eq!(core.inflight_count("a"), 1);
        assert!(core.is_pinned("a"));

        // Transient miss while in-flight: must NOT wipe inflight/state/pin, and must block fast acquire.
        let removed = core.sync_catalog(&["b".into()]);
        assert!(removed.is_empty());
        assert!(core.is_retiring("a"));
        assert_eq!(core.inflight_count("a"), 1);
        assert!(core.is_pinned("a"));
        assert!(!core.can_manual_release("a"));
        assert!(!core.try_fast_acquire("a"));

        // Reappearing clears retiring while keeping inflight and pin intact.
        core.sync_catalog(&["a".into(), "b".into()]);
        assert!(!core.is_retiring("a"));
        assert_eq!(core.inflight_count("a"), 1);
        assert!(core.is_pinned("a"));
        assert!(!core.can_manual_release("a"));

        // Draining inflight enables release, and stopped/released omission preserves pinned_intent.
        core.release_inflight("a");
        assert_eq!(core.inflight_count("a"), 0);
        assert!(core.can_manual_release("a"));
        core.mark_evicted("a");
        let removed2 = core.sync_catalog(&["b".into()]);
        assert_eq!(removed2, vec!["a".to_string()]);
        assert!(!core.is_pinned("a"));
        assert!(!core.states.contains_key("a"));

        // Reappearing later restores pin automatically from pinned_intent.
        core.sync_catalog(&["a".into(), "b".into()]);
        assert!(core.is_pinned("a"));
        assert_eq!(core.states["a"], ResidencyState::Stopped);
    }

    #[test]
    fn retiring_loaded_model_cleans_up_only_after_drain_and_eviction() {
        let mut core = ArbiterCore::new(2, []);
        core.sync_catalog(&["a".into(), "b".into()]);
        core.commit_acquire("a");

        // Omitted while Loaded + inflight=1 -> retiring.
        let removed = core.sync_catalog(&["b".into()]);
        assert!(removed.is_empty());
        assert!(core.is_retiring("a"));
        assert!(!core.try_fast_acquire("a"));

        // Drain inflight -> still Loaded and retiring until weights are released.
        core.release_inflight("a");
        assert_eq!(core.inflight_count("a"), 0);
        assert_eq!(core.states.get("a"), Some(&ResidencyState::Loaded));
        assert!(core.is_retiring("a"));

        // Once evicted/released, retiring entry is purged completely.
        assert!(core.begin_release("a"));
        core.mark_evicted("a");
        assert!(!core.states.contains_key("a"));
        assert!(!core.is_retiring("a"));
        assert_eq!(core.inflight_count("a"), 0);
    }

    #[test]
    fn max_hot_pinned_overflow_evicts_all_unpinned_idle_first_and_never_evicts_pinned() {
        let mut core = ArbiterCore::new(2, ["p1".to_string(), "p2".to_string()]);
        core.sync_catalog(&["p1".into(), "p2".into(), "u1".into(), "u2".into()]);

        // Load two pinned models (fills max_hot=2) + one unpinned idle model (controlled overflow = 3).
        core.commit_acquire("p1");
        core.release_inflight("p1");
        core.commit_acquire("p2");
        core.release_inflight("p2");
        assert!(core.plan_evictions("u1").is_empty());
        core.commit_acquire("u1");
        core.release_inflight("u1");
        assert_eq!(core.hot_count(), 3);

        // Acquiring u2 must evict unpinned idle u1 first, never p1 or p2, keeping controlled overflow at 3.
        let victims = core.plan_evictions("u2");
        assert_eq!(victims, vec!["u1".to_string()]);
        core.mark_evicted("u1");
        core.commit_acquire("u2");
        assert_eq!(core.hot_count(), 3);
        assert_eq!(core.states["p1"], ResidencyState::Loaded);
        assert_eq!(core.states["p2"], ResidencyState::Loaded);
        assert_eq!(core.states["u1"], ResidencyState::Released);
        assert_eq!(core.states["u2"], ResidencyState::Loaded);
    }

    #[tokio::test]
    async fn active_requests_blocks_premature_splash_release_until_idle() {
        use axum::routing::{get, post};
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        let active_reqs = Arc::new(AtomicU64::new(1));
        let release_hits = Arc::new(AtomicUsize::new(0));
        let active_for_status = Arc::clone(&active_reqs);
        let hits_for_release = Arc::clone(&release_hits);

        let app = axum::Router::new()
            .route(
                "/status",
                get(move || {
                    let active = active_for_status.load(Ordering::SeqCst);
                    async move {
                        axum::Json(serde_json::json!({
                            "ready": true,
                            "weights": { "released": false, "restoring": false },
                            "http": { "requests": { "active": active } }
                        }))
                    }
                }),
            )
            .route(
                "/v1/memory/release",
                post(move || {
                    hits_for_release.fetch_add(1, Ordering::SeqCst);
                    async { axum::http::StatusCode::OK }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let arbiter = make_test_arbiter(1, Vec::new(), "1s");
        let spec = make_mock_spec("test/active-guard", port);
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec.clone());
        arbiter.set_test_catalog(specs, vec![spec.model_id.clone()]);
        arbiter.set_test_model_state(&spec.model_id, ResidencyState::Loaded);

        // While Splash reports active_requests = 1, manual_release and release_idle_models must skip!
        assert!(!arbiter.manual_release(&spec.model_id).await.unwrap());
        assert_eq!(release_hits.load(Ordering::SeqCst), 0);
        assert_eq!(
            arbiter.test_residency_state(&spec.model_id),
            Some(ResidencyState::Loaded)
        );
        assert!(arbiter.release_idle_models().await.is_empty());
        assert_eq!(release_hits.load(Ordering::SeqCst), 0);
        assert_eq!(
            arbiter.test_residency_state(&spec.model_id),
            Some(ResidencyState::Loaded)
        );

        // Once Splash reports active_requests = 0, release succeeds cleanly.
        active_reqs.store(0, Ordering::SeqCst);
        assert!(arbiter.manual_release(&spec.model_id).await.unwrap());
        assert_eq!(release_hits.load(Ordering::SeqCst), 1);
        assert_eq!(
            arbiter.test_residency_state(&spec.model_id),
            Some(ResidencyState::Released)
        );

        server.abort();
    }

    #[tokio::test]
    async fn manual_load_cancellation_releases_inflight_via_raii_lease() {
        use axum::routing::{get, post};
        use tokio::sync::Notify;

        let ping_started = Arc::new(Notify::new());
        let ping_gate = Arc::new(Notify::new());
        let ping_started_srv = Arc::clone(&ping_started);
        let ping_gate_srv = Arc::clone(&ping_gate);

        let app = axum::Router::new()
            .route(
                "/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "ready": true,
                        "weights": { "released": true, "restoring": false },
                        "http": { "requests": { "active": 0 } }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    let started = Arc::clone(&ping_started_srv);
                    let gate = Arc::clone(&ping_gate_srv);
                    async move {
                        started.notify_one();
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

        let arbiter = make_test_arbiter(2, Vec::new(), "off");
        let spec = make_mock_spec("test/manual-load-cancel", port);
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec.clone());
        arbiter.set_test_catalog(specs, vec![spec.model_id.clone()]);

        let arbiter_task = Arc::clone(&arbiter);
        let model_id = spec.model_id.clone();
        let handle = tokio::spawn(async move { arbiter_task.manual_load(&model_id).await });

        // Wait until warm-ping POST is in flight inside Splash, verify inflight == 1, then cancel!
        tokio::time::timeout(Duration::from_secs(5), ping_started.notified())
            .await
            .expect("warm ping should start");
        assert_eq!(arbiter.test_inflight_count(&spec.model_id), 1);

        handle.abort();
        let _ = handle.await;

        // RAII SplashInflightLease must guarantee inflight strictly returns to 0 on cancellation.
        assert_eq!(arbiter.test_inflight_count(&spec.model_id), 0);

        ping_gate.notify_waiters();
        server.abort();
    }

    #[tokio::test]
    async fn retiring_loaded_model_retains_port_for_release_after_drain() {
        use axum::routing::{get, post};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let release_hits = Arc::new(AtomicUsize::new(0));
        let hits_for_srv = Arc::clone(&release_hits);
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
                "/v1/memory/release",
                post(move || {
                    hits_for_srv.fetch_add(1, Ordering::SeqCst);
                    async { axum::http::StatusCode::OK }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let arbiter = make_test_arbiter(2, Vec::new(), "off");
        let spec = make_mock_spec("test/retiring-port", port);
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec.clone());
        arbiter.set_test_catalog(specs, vec![spec.model_id.clone()]);
        arbiter.set_test_model_state(&spec.model_id, ResidencyState::Loaded);

        let acquired = arbiter.acquire(&spec.model_id, false).await.unwrap();
        assert_eq!(acquired.port, port);
        assert_eq!(arbiter.test_inflight_count(&spec.model_id), 1);

        // Catalog drops the model while it is active -> retiring_specs retains its port,
        // ordered_ids omits it, and new acquire cannot leak an inflight slot.
        arbiter.set_test_catalog(BTreeMap::new(), Vec::new());
        assert!(arbiter.test_is_retiring(&spec.model_id));
        assert!(arbiter.test_retiring_spec_present(&spec.model_id));
        assert!(arbiter.current_specs().1.is_empty());
        assert!(arbiter.acquire(&spec.model_id, false).await.is_err());
        assert_eq!(arbiter.test_inflight_count(&spec.model_id), 1);

        // Cannot manual-release while still inflight.
        assert!(arbiter.manual_release(&spec.model_id).await.is_err());
        assert_eq!(release_hits.load(Ordering::SeqCst), 0);

        // Drain inflight, then manual_release uses retained retiring_specs port and cleans up.
        arbiter.release_inflight(&spec.model_id);
        assert!(arbiter.manual_release(&spec.model_id).await.unwrap());
        assert_eq!(release_hits.load(Ordering::SeqCst), 1);
        assert!(!arbiter.test_is_retiring(&spec.model_id));
        assert!(!arbiter.test_retiring_spec_present(&spec.model_id));
        assert_eq!(arbiter.test_residency_state(&spec.model_id), None);

        server.abort();
    }

    #[tokio::test]
    async fn acquire_missing_model_checks_disk_once_even_if_cache_expired_or_forced() {
        let arbiter = make_test_arbiter(2, Vec::new(), "off");
        for force in [false, true] {
            arbiter.set_test_last_scan(None);
            arbiter.reset_test_scan_count();
            assert!(arbiter.acquire("unknown", force).await.is_err());
            assert_eq!(arbiter.test_scan_count(), 1);
        }
    }

    #[tokio::test]
    async fn discovery_coalesces_concurrent_async_scans_and_honors_empty_dir_short_ttl() {
        let arbiter = make_test_arbiter(2, Vec::new(), "off");
        // Arbiter::new ran the initial scan once.
        assert_eq!(arbiter.test_scan_count(), 1);
        arbiter.reset_test_scan_count();

        // Empty models dir must honor the short TTL (<=5s) instead of rescanning every call.
        let (specs_sync, _) = arbiter.refresh_models_sync(false);
        assert!(specs_sync.is_empty());
        let (specs_async, _) = arbiter.refresh_models_async(false).await;
        assert!(specs_async.is_empty());
        assert_eq!(
            arbiter.test_scan_count(),
            0,
            "empty models dir within short TTL must not rescan disk"
        );

        // Once short TTL (5s) expires, concurrent refresh_models_async(false) calls coalesce into ONE scan.
        arbiter.set_test_last_scan(Some(Instant::now() - Duration::from_secs(6)));
        arbiter.set_test_scan_delay_ms(60);
        let concurrent = join_all((0..8).map(|_| arbiter.refresh_models_async(false))).await;
        assert_eq!(concurrent.len(), 8);
        assert_eq!(
            arbiter.test_scan_count(),
            1,
            "8 concurrent async discovery callers must coalesce onto a single scan"
        );

        // Explicit force=true triggers an immediate rescan.
        arbiter.set_test_scan_delay_ms(0);
        let _ = arbiter.refresh_models_async(true).await;
        assert_eq!(arbiter.test_scan_count(), 2);

        // Non-empty catalog honors full scan_ttl_secs (60s), not just the 5s empty-dir TTL.
        let spec = make_mock_spec("test/cached-model", 18999);
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec.clone());
        arbiter.set_test_catalog_deferred(specs, vec![spec.model_id.clone()]);
        let (loaded_specs, _) = arbiter.refresh_models_async(true).await;
        assert_eq!(loaded_specs.len(), 1);
        assert_eq!(arbiter.test_scan_count(), 3);

        arbiter.set_test_last_scan(Some(Instant::now() - Duration::from_secs(10)));
        let (cached_specs, _) = arbiter.refresh_models_async(false).await;
        assert_eq!(cached_specs.len(), 1);
        assert_eq!(
            arbiter.test_scan_count(),
            3,
            "non-empty catalog within full scan_ttl_secs must remain cached"
        );
    }

    #[tokio::test]
    async fn set_gpu_share_validates_clamps_and_fans_out_exact_splash_182_schema() {
        use axum::routing::post;

        // Initialization clamps configured gpu_share into 50..=100 and defaults to 100.
        let dir = std::env::temp_dir().join(format!("mira-gpu-share-{}", uuid::Uuid::new_v4()));
        let base_cfg = |share: Option<u8>| LlmConfig {
            models_root: dir.join("models").to_string_lossy().into_owned(),
            hf_cache: dir.join("hf").to_string_lossy().into_owned(),
            gpu_share: share,
            ..Default::default()
        };
        assert_eq!(Arbiter::new(base_cfg(None)).gpu_share(), 100);
        assert_eq!(Arbiter::new(base_cfg(Some(10))).gpu_share(), 50);
        assert_eq!(Arbiter::new(base_cfg(Some(200))).gpu_share(), 100);
        assert_eq!(Arbiter::new(base_cfg(Some(75))).gpu_share(), 75);

        // Mock Splash 1.8.2 server returning 200 OK only when body is strictly {"percent": <50..=100>}.
        let seen_200 = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let seen_200_srv = Arc::clone(&seen_200);
        let app_200 = axum::Router::new().route(
            "/v1/gpu-share",
            post(move |axum::Json(body): axum::Json<serde_json::Value>| {
                let log = Arc::clone(&seen_200_srv);
                async move {
                    log.lock().push(body.clone());
                    let obj = body.as_object().unwrap();
                    if obj.len() != 1 || !obj.contains_key("percent") {
                        return (
                            axum::http::StatusCode::BAD_REQUEST,
                            axum::Json(serde_json::json!({ "error": "unexpected field" })),
                        );
                    }
                    let pct = obj["percent"].as_u64().unwrap();
                    (
                        axum::http::StatusCode::OK,
                        axum::Json(serde_json::json!({ "gpu_share": { "percent": pct } })),
                    )
                }
            }),
        );
        let l200 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_200 = l200.local_addr().unwrap().port();
        let s200 = tokio::spawn(async move {
            let _ = axum::serve(l200, app_200).await;
        });

        // Mock Splash 1.8.2 busy server returning 202 Accepted (queued while running a command).
        let app_202 = axum::Router::new().route(
            "/v1/gpu-share",
            post(|| async {
                (
                    axum::http::StatusCode::ACCEPTED,
                    axum::Json(serde_json::json!({ "gpu_share": { "percent": 75 } })),
                )
            }),
        );
        let l202 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_202 = l202.local_addr().unwrap().port();
        let s202 = tokio::spawn(async move {
            let _ = axum::serve(l202, app_202).await;
        });

        // Mock legacy Splash 1.7.8 server without /v1/gpu-share (404 -> skipped).
        let app_404 = axum::Router::new();
        let l404 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_404 = l404.local_addr().unwrap().port();
        let s404 = tokio::spawn(async move {
            let _ = axum::serve(l404, app_404).await;
        });

        // Mock failing Splash server (503 -> failed).
        let app_503 = axum::Router::new().route(
            "/v1/gpu-share",
            post(|| async { axum::http::StatusCode::SERVICE_UNAVAILABLE }),
        );
        let l503 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_503 = l503.local_addr().unwrap().port();
        let s503 = tokio::spawn(async move {
            let _ = axum::serve(l503, app_503).await;
        });

        // Ephemeral closed port (stopped backend -> skipped).
        let ldead = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_dead = ldead.local_addr().unwrap().port();
        drop(ldead);

        let arbiter = make_test_arbiter(2, Vec::new(), "off");
        let mut specs = BTreeMap::new();
        let ordered = vec![
            "m/1-ok200".to_string(),
            "m/2-busy202".to_string(),
            "m/3-legacy404".to_string(),
            "m/4-stopped".to_string(),
            "m/5-err503".to_string(),
        ];
        specs.insert("m/1-ok200".into(), make_mock_spec("m/1-ok200", port_200));
        specs.insert(
            "m/2-busy202".into(),
            make_mock_spec("m/2-busy202", port_202),
        );
        specs.insert(
            "m/3-legacy404".into(),
            make_mock_spec("m/3-legacy404", port_404),
        );
        specs.insert(
            "m/4-stopped".into(),
            make_mock_spec("m/4-stopped", port_dead),
        );
        specs.insert("m/5-err503".into(), make_mock_spec("m/5-err503", port_503));
        arbiter.set_test_catalog(specs, ordered);

        // Out-of-range values fail without mutating stored gpu_share.
        assert!(arbiter.set_gpu_share(49).await.is_err());
        assert!(arbiter.set_gpu_share(101).await.is_err());
        assert_eq!(arbiter.gpu_share(), 100);

        let res = arbiter.set_gpu_share(75).await.unwrap();
        assert_eq!(res.gpu_share, 75);
        assert_eq!(arbiter.gpu_share(), 75);
        assert_eq!(
            res.applied,
            vec!["m/1-ok200".to_string(), "m/2-busy202".to_string()]
        );
        assert_eq!(
            res.skipped,
            vec!["m/3-legacy404".to_string(), "m/4-stopped".to_string()]
        );
        assert_eq!(res.failed, vec!["m/5-err503".to_string()]);
        assert_eq!(*seen_200.lock(), vec![serde_json::json!({ "percent": 75 })]);

        s200.abort();
        s202.abort();
        s404.abort();
        s503.abort();
    }

    #[test]
    fn muse_glimmer_splash_190_vs_191_flags_mmproj_kv_and_adaptive_memory() {
        let glimmer = ModelSpec {
            model_id: "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K".into(),
            port: 8031,
            service: "dyn_glimmer01".into(),
            family: "Muse-Glimmer-1.5-30B".into(),
            model_dir: "/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into(),
            draft_dir: Some("/models/meta-models/Muse-Glimmer-1.5-30B-assistant".into()),
            max_memory: "44G".into(),
            extra_args: vec![],
            weight_key: "/models/glimmer.gguf".into(),
            format: "gguf".into(),
            quantization: Some("INT4-Q4_K".into()),
            mmproj_path: Some("/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf".into()),
            mmproj_shared: false,
            supports_vision: true,
            supports_video: true,
            vision_status: "ready".into(),
            draft_kind: Some("BF16".into()),
            file_size_bytes: Some(17_350_567_200),
            shard_count: None,
        };
        let hw_m5_128 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 128,
        };
        let hw_m5_48 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 48,
        };
        let hw_m4_32 = HostHardwareProfile {
            apple_silicon_gen: Some(4),
            total_memory_gib: 32,
        };

        let caps_190 = SplashCapabilities::parse_help(
            "--mmproj FILE --language-only --kv-format {int8,bf16,nvfp4} --activations {auto,bf16} --max-concurrent-requests REQUESTS --decode-gap MS --gpu-share PERCENT",
        );
        let caps_191 = SplashCapabilities::parse_help(
            "--mmproj FILE --language-only --kv-format {int8,bf16,nvfp4,q4_gs32_zpf16} --activations {auto,bf16} --max-concurrent-requests REQUESTS --decode-gap MS --gpu-share PERCENT",
        );
        assert!(caps_190.supports_mmproj);
        assert!(!caps_190.supports_kv_q4_gs32_zpf16);
        assert!(caps_191.supports_kv_q4_gs32_zpf16);

        // Default config on Splash 1.9.1: passes --mmproj, --draft-model, and auto-selects
        // native 4-bit KV (`q4_gs32_zpf16`) for Muse Glimmer while omitting Qwen4 PLE/NVFP4.
        let args_default = build_splash_serve_args_for_host(
            &glimmer,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_191,
        );
        assert!(
            args_default
                .windows(2)
                .any(|w| w[0] == "--mmproj"
                    && w[1].ends_with("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"))
        );
        assert!(
            args_default.windows(2).any(
                |w| w[0] == "--draft-model" && w[1].ends_with("Muse-Glimmer-1.5-30B-assistant")
            )
        );
        assert!(!args_default.iter().any(|a| a == "--ple-memory"));
        assert!(
            args_default
                .windows(2)
                .any(|w| w == ["--kv-format", "q4_gs32_zpf16"])
        );
        assert!(
            args_default
                .windows(2)
                .any(|w| w == ["--max-memory", "44G"])
        );
        assert!(
            args_default
                .windows(2)
                .any(|w| w == ["--max-context", "auto"])
        );

        // Splash 1.9.0 omits --kv-format under default config, and explicit int8/bf16 overrides auto q4_gs32_zpf16 on 1.9.1.
        let args_190_default = build_splash_serve_args_for_host(
            &glimmer,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_190,
        );
        assert!(!args_190_default.iter().any(|a| a == "--kv-format"));
        let cfg_int8_override = LlmConfig {
            kv_format: Some("int8".into()),
            ..Default::default()
        };
        let args_191_int8 = build_splash_serve_args_for_host(
            &glimmer,
            &cfg_int8_override,
            100,
            &hw_m5_128,
            caps_191,
        );
        assert!(
            args_191_int8
                .windows(2)
                .any(|w| w == ["--kv-format", "int8"])
        );

        // Explicit q4_gs32_zpf16 works on Splash 1.9.1 for Glimmer, but is safely ignored on Splash 1.9.0.
        let cfg_q4_kv = LlmConfig {
            kv_format: Some("q4_gs32_zpf16".into()),
            ..Default::default()
        };
        let args_191_kv =
            build_splash_serve_args_for_host(&glimmer, &cfg_q4_kv, 100, &hw_m5_128, caps_191);
        assert!(
            args_191_kv
                .windows(2)
                .any(|w| w == ["--kv-format", "q4_gs32_zpf16"])
        );
        let args_190_kv =
            build_splash_serve_args_for_host(&glimmer, &cfg_q4_kv, 100, &hw_m5_128, caps_190);
        assert!(!args_190_kv.iter().any(|a| a == "--kv-format"));

        // Adaptive max-memory scales down cleanly on 48 GB and 32 GB Macs, and honors user overrides.
        let args_48 = build_splash_serve_args_for_host(
            &glimmer,
            &LlmConfig::default(),
            100,
            &hw_m5_48,
            caps_191,
        );
        assert!(args_48.windows(2).any(|w| w == ["--max-memory", "34G"]));
        let args_32 = build_splash_serve_args_for_host(
            &glimmer,
            &LlmConfig::default(),
            100,
            &hw_m4_32,
            caps_191,
        );
        assert!(args_32.windows(2).any(|w| w == ["--max-memory", "24G"]));
        let cfg_override = LlmConfig {
            max_memory: Some("40G".into()),
            max_context: Some("32K".into()),
            ..Default::default()
        };
        let args_ov =
            build_splash_serve_args_for_host(&glimmer, &cfg_override, 100, &hw_m5_48, caps_191);
        assert!(args_ov.windows(2).any(|w| w == ["--max-memory", "40G"]));
        assert!(args_ov.windows(2).any(|w| w == ["--max-context", "32K"]));

        // Text-only community GGUF without mmproj or draft omits both flags cleanly.
        let glimmer_text_only = ModelSpec {
            mmproj_path: None,
            draft_dir: None,
            supports_vision: false,
            supports_video: false,
            vision_status: "missing_mmproj".into(),
            ..glimmer
        };
        let args_text = build_splash_serve_args_for_host(
            &glimmer_text_only,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_191,
        );
        assert!(!args_text.iter().any(|a| a == "--mmproj"));
        assert!(!args_text.iter().any(|a| a == "--draft-model"));
    }

    #[tokio::test]
    async fn set_default_model_config_validation_and_snapshot_asset_propagation() {
        let tmp = std::env::temp_dir().join(format!("mira_arb_assets_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");
        fs::create_dir_all(&hf).unwrap();

        let official_dir = models.join("meta-models").join("Muse-Glimmer-1.5-30B-GGUF");
        fs::create_dir_all(&official_dir).unwrap();
        let official_gguf = official_dir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        crate::gguf::test_util::write_test_gguf(
            &official_gguf,
            &[
                (
                    "general.architecture",
                    crate::gguf::test_util::TestGgufVal::Str("muse-glimmer"),
                ),
                (
                    "muse-glimmer.embedding_length",
                    crate::gguf::test_util::TestGgufVal::U64(6656),
                ),
                (
                    "muse-glimmer.block_count",
                    crate::gguf::test_util::TestGgufVal::U64(52),
                ),
            ],
        );
        let mmproj_gguf = official_dir.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        crate::gguf::test_util::write_test_gguf(
            &mmproj_gguf,
            &[
                (
                    "general.architecture",
                    crate::gguf::test_util::TestGgufVal::Str("clip"),
                ),
                (
                    "general.type",
                    crate::gguf::test_util::TestGgufVal::Str("mmproj"),
                ),
                (
                    "clip.vision.projector_type",
                    crate::gguf::test_util::TestGgufVal::Str("muse-glimmer-1.5"),
                ),
            ],
        );

        let comm_dir = models
            .join("mrfakename")
            .join("Muse-Glimmer-1.5-30B-abliterated-GGUF");
        fs::create_dir_all(&comm_dir).unwrap();
        let comm_gguf = comm_dir.join("Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf");
        crate::gguf::test_util::write_test_gguf(
            &comm_gguf,
            &[
                (
                    "general.architecture",
                    crate::gguf::test_util::TestGgufVal::Str("muse-glimmer"),
                ),
                (
                    "muse-glimmer.embedding_length",
                    crate::gguf::test_util::TestGgufVal::U64(6656),
                ),
                (
                    "muse-glimmer.block_count",
                    crate::gguf::test_util::TestGgufVal::U64(52),
                ),
            ],
        );

        let mut cfg = MiraConfig::default();
        cfg.llm.models_root = models.to_string_lossy().into_owned();
        cfg.llm.hf_cache = hf.to_string_lossy().into_owned();
        let cfg_path = tmp.join("mira.toml");
        let arbiter = Arbiter::new(cfg.llm.clone());

        let comm_id = "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K";
        // Unknown model rejected cleanly without changing default.
        assert!(arbiter.set_default_model("nonexistent/model").is_err());

        // Persisted default_model switch updates both mira.toml and live Arbiter state.
        let chosen = arbiter
            .set_default_model_persisted(comm_id, &cfg, &cfg_path)
            .expect("valid default model switch must succeed");
        assert_eq!(chosen, comm_id);
        assert_eq!(arbiter.default_model_cached().as_deref(), Some(comm_id));
        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(reloaded.llm.default_model.as_deref(), Some(comm_id));

        // validate_llm_config accepts valid config and rejects bad gpu_share / missing default_model.
        let (specs, _) = arbiter.current_specs();
        assert!(Arbiter::validate_llm_config(&reloaded.llm, &specs).is_ok());
        let mut bad_cfg = reloaded.llm.clone();
        bad_cfg.gpu_share = Some(20);
        assert!(Arbiter::validate_llm_config(&bad_cfg, &specs).is_err());
        let mut bad_def = reloaded.llm.clone();
        bad_def.default_model = Some("ghost/model".to_string());
        assert!(Arbiter::validate_llm_config(&bad_def, &specs).is_err());

        // ModelStatusSnapshot carries logical/exclusive sizes, assets, and shared mmproj metadata.
        let snaps = arbiter.model_snapshots_async(false).await;
        let comm_snap = snaps
            .iter()
            .find(|s| s.model_id == comm_id)
            .expect("community snapshot");
        assert!(comm_snap.mmproj_shared);
        assert!(comm_snap.supports_vision);
        assert!(comm_snap.supports_video);
        assert_eq!(comm_snap.vision_status, "shared_mmproj");
        assert!(comm_snap.logical_size_bytes > comm_snap.exclusive_reclaimable_bytes);
        assert!(
            comm_snap
                .assets
                .iter()
                .any(|a| a.role == "mmproj" && a.shared_by.len() == 2)
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pinned_prewarm_selection_resolves_aliases_skips_missing_and_respects_max_hot() {
        let arbiter = make_test_arbiter(
            2,
            vec![
                "ghost/missing-model".into(),
                "model-b".into(),
                "org/model-b".into(), // duplicate after alias resolution
                "org/model-a".into(),
                "org/model-c".into(), // exceeds max_hot=2
            ],
            "10m",
        );
        let mut specs = BTreeMap::new();
        for (id, port) in [
            ("org/model-a", 18101),
            ("org/model-b", 18102),
            ("org/model-c", 18103),
        ] {
            specs.insert(id.to_string(), make_mock_spec(id, port));
        }

        // Preserves user-configured order, resolves short alias, deduplicates, skips missing
        // without consuming a max_hot slot, and caps cleanly at max_hot=2.
        let targets = arbiter.select_pinned_prewarm_targets(&specs);
        assert_eq!(
            targets,
            vec!["org/model-b".to_string(), "org/model-a".to_string()]
        );

        let arbiter_zero = make_test_arbiter(0, vec!["org/model-a".into()], "10m");
        assert!(
            arbiter_zero
                .select_pinned_prewarm_targets(&specs)
                .is_empty()
        );

        let arbiter_empty = make_test_arbiter(2, Vec::new(), "10m");
        assert!(
            arbiter_empty
                .select_pinned_prewarm_targets(&specs)
                .is_empty()
        );
    }

    #[tokio::test]
    async fn run_pinned_prewarm_warms_resident_models_and_survives_missing_or_failing_models() {
        use axum::routing::{get, post};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let released = Arc::new(AtomicBool::new(true));
        let warm_pings = Arc::new(AtomicUsize::new(0));
        let released_status = Arc::clone(&released);
        let released_chat = Arc::clone(&released);
        let pings_chat = Arc::clone(&warm_pings);

        let app = axum::Router::new()
            .route(
                "/status",
                get(move || {
                    let is_released = released_status.load(Ordering::SeqCst);
                    async move {
                        axum::Json(serde_json::json!({
                            "ready": true,
                            "weights": { "released": is_released, "restoring": false },
                            "http": { "requests": { "active": 0 } }
                        }))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    pings_chat.fetch_add(1, Ordering::SeqCst);
                    released_chat.store(false, Ordering::SeqCst);
                    async { axum::Json(serde_json::json!({ "choices": [] })) }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ok_port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dead_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_port = dead_listener.local_addr().unwrap().port();
        drop(dead_listener);

        let arbiter = make_test_arbiter(
            2,
            vec![
                "missing/never-installed".into(),
                "test/broken-pinned".into(),
                "healthy-pinned".into(),
            ],
            "10m",
        );
        let mut specs = BTreeMap::new();
        specs.insert(
            "test/broken-pinned".into(),
            make_mock_spec("test/broken-pinned", dead_port),
        );
        specs.insert(
            "test/healthy-pinned".into(),
            make_mock_spec("test/healthy-pinned", ok_port),
        );
        arbiter.set_test_catalog(
            specs,
            vec!["test/broken-pinned".into(), "test/healthy-pinned".into()],
        );

        // Missing model is skipped, broken model logs & fails cleanly, healthy pinned model is warmed!
        let cancel = tokio_util::sync::CancellationToken::new();
        let warmed = Arc::clone(&arbiter)
            .run_pinned_prewarm(cancel.clone())
            .await;
        assert_eq!(warmed, vec!["test/healthy-pinned".to_string()]);
        assert_eq!(warm_pings.load(Ordering::SeqCst), 1);
        assert_eq!(
            arbiter.test_residency_state("test/healthy-pinned"),
            Some(ResidencyState::Loaded)
        );
        assert_eq!(arbiter.test_inflight_count("test/healthy-pinned"), 0);

        // Public non-blocking entrypoint spawns cleanly without blocking caller.
        arbiter.spawn_pinned_prewarm(cancel);

        server.abort();
    }

    #[tokio::test]
    async fn pinned_prewarm_honors_cancellation_before_and_during_load() {
        use axum::routing::{get, post};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        let first_started = Arc::new(Notify::new());
        let first_gate = Arc::new(Notify::new());
        let second_hits = Arc::new(AtomicUsize::new(0));

        let started_srv = Arc::clone(&first_started);
        let gate_srv = Arc::clone(&first_gate);
        let app_first = axum::Router::new()
            .route(
                "/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "ready": true,
                        "weights": { "released": true, "restoring": false },
                        "http": { "requests": { "active": 0 } }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    let started = Arc::clone(&started_srv);
                    let gate = Arc::clone(&gate_srv);
                    async move {
                        started.notify_one();
                        gate.notified().await;
                        axum::Json(serde_json::json!({ "choices": [] }))
                    }
                }),
            );

        let second_hits_srv = Arc::clone(&second_hits);
        let app_second = axum::Router::new()
            .route(
                "/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "ready": true,
                        "weights": { "released": true, "restoring": false },
                        "http": { "requests": { "active": 0 } }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    second_hits_srv.fetch_add(1, Ordering::SeqCst);
                    async { axum::Json(serde_json::json!({ "choices": [] })) }
                }),
            );

        let l1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port1 = l1.local_addr().unwrap().port();
        let s1 = tokio::spawn(async move {
            let _ = axum::serve(l1, app_first).await;
        });

        let l2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port2 = l2.local_addr().unwrap().port();
        let s2 = tokio::spawn(async move {
            let _ = axum::serve(l2, app_second).await;
        });

        let arbiter = make_test_arbiter(
            2,
            vec!["test/pinned-first".into(), "test/pinned-second".into()],
            "10m",
        );
        let mut specs = BTreeMap::new();
        specs.insert(
            "test/pinned-first".into(),
            make_mock_spec("test/pinned-first", port1),
        );
        specs.insert(
            "test/pinned-second".into(),
            make_mock_spec("test/pinned-second", port2),
        );
        arbiter.set_test_catalog(
            specs,
            vec!["test/pinned-first".into(), "test/pinned-second".into()],
        );

        // 1) Pre-cancelled token exits immediately without touching any model.
        let precancel = tokio_util::sync::CancellationToken::new();
        precancel.cancel();
        let none_warmed = Arc::clone(&arbiter).run_pinned_prewarm(precancel).await;
        assert!(none_warmed.is_empty());
        assert_eq!(second_hits.load(Ordering::SeqCst), 0);

        // 2) Mid-flight cancellation drops model 1 cleanly (inflight -> 0) and skips model 2.
        let cancel = tokio_util::sync::CancellationToken::new();
        let handle = tokio::spawn(Arc::clone(&arbiter).run_pinned_prewarm(cancel.clone()));
        tokio::time::timeout(Duration::from_secs(5), first_started.notified())
            .await
            .expect("first pinned model warm ping should start");
        assert_eq!(arbiter.test_inflight_count("test/pinned-first"), 1);

        cancel.cancel();
        let warmed = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("prewarm task should exit promptly on cancellation")
            .unwrap();
        assert!(warmed.is_empty());
        assert_eq!(arbiter.test_inflight_count("test/pinned-first"), 0);
        assert_eq!(second_hits.load(Ordering::SeqCst), 0);

        first_gate.notify_waiters();
        s1.abort();
        s2.abort();
    }

    #[tokio::test]
    async fn reap_idle_models_never_evicts_pinned_models_including_short_name_aliases() {
        use axum::routing::{get, post};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pinned_releases = Arc::new(AtomicUsize::new(0));
        let unpinned_releases = Arc::new(AtomicUsize::new(0));

        let make_mock_server = |counter: Arc<AtomicUsize>| {
            axum::Router::new()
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
                    "/v1/memory/release",
                    post(move || {
                        counter.fetch_add(1, Ordering::SeqCst);
                        async { axum::http::StatusCode::OK }
                    }),
                )
        };

        let l_pin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_pin = l_pin.local_addr().unwrap().port();
        let s_pin = tokio::spawn({
            let app = make_mock_server(Arc::clone(&pinned_releases));
            async move {
                let _ = axum::serve(l_pin, app).await;
            }
        });

        let l_unpin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port_unpin = l_unpin.local_addr().unwrap().port();
        let s_unpin = tokio::spawn({
            let app = make_mock_server(Arc::clone(&unpinned_releases));
            async move {
                let _ = axum::serve(l_unpin, app).await;
            }
        });

        // Pin configured by short alias `"pinned-a"` instead of full canonical `"org/pinned-a"`.
        let arbiter = make_test_arbiter(2, vec!["pinned-a".into()], "1s");
        let mut specs = BTreeMap::new();
        specs.insert(
            "org/pinned-a".into(),
            make_mock_spec("org/pinned-a", port_pin),
        );
        specs.insert(
            "org/unpinned-b".into(),
            make_mock_spec("org/unpinned-b", port_unpin),
        );
        arbiter.set_test_catalog(specs, vec!["org/pinned-a".into(), "org/unpinned-b".into()]);
        assert_eq!(arbiter.pinned_models(), vec!["org/pinned-a".to_string()]);

        {
            let mut guard = arbiter.inner.lock();
            guard.core.commit_acquire("org/pinned-a");
            guard.core.release_inflight("org/pinned-a");
            guard.core.commit_acquire("org/unpinned-b");
            guard.core.release_inflight("org/unpinned-b");
            let stale = Instant::now() - Duration::from_secs(600);
            guard.core.last_used_at.insert("org/pinned-a".into(), stale);
            guard
                .core
                .last_used_at
                .insert("org/unpinned-b".into(), stale);
        }

        // Idle reaper must evict ONLY the expired unpinned model and keep pinned resident.
        let reaped = arbiter.reap_idle_models().await;
        assert_eq!(reaped, vec!["org/unpinned-b".to_string()]);
        assert_eq!(pinned_releases.load(Ordering::SeqCst), 0);
        assert_eq!(unpinned_releases.load(Ordering::SeqCst), 1);
        assert_eq!(
            arbiter.test_residency_state("org/pinned-a"),
            Some(ResidencyState::Loaded)
        );
        assert_eq!(
            arbiter.test_residency_state("org/unpinned-b"),
            Some(ResidencyState::Released)
        );

        // Explicit manual unload of a pinned model still succeeds.
        assert!(arbiter.manual_release("org/pinned-a").await.unwrap());
        assert_eq!(pinned_releases.load(Ordering::SeqCst), 1);
        assert_eq!(
            arbiter.test_residency_state("org/pinned-a"),
            Some(ResidencyState::Released)
        );

        s_pin.abort();
        s_unpin.abort();
    }

    #[test]
    fn splash_191_persistent_cache_sizing_spacing_offline_and_completeness_checks() {
        let draftless_local = ModelSpec {
            model_id: "local/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K".into(),
            port: 8032,
            service: "dyn_glimmer02".into(),
            family: "Muse-Glimmer-1.5-30B".into(),
            model_dir: "/models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into(),
            draft_dir: None,
            max_memory: "44G".into(),
            extra_args: vec![],
            weight_key: "/models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into(),
            format: "gguf".into(),
            ..Default::default()
        };
        let hw_m5_128 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 128,
        };

        let caps_191 = SplashCapabilities::parse_help(
            "--offline --mmproj FILE --kv-format {int8,bf16,nvfp4,q4_gs32_zpf16} --max-cache-disk SIZE --max-cache-disk-writes SIZE --cache-history-spacing TOKENS --max-concurrent-requests REQUESTS --decode-gap MS --gpu-share PERCENT --activations {auto,bf16}",
        );
        assert!(caps_191.supports_offline);
        assert!(caps_191.supports_max_cache_disk);
        assert!(caps_191.supports_cache_history_spacing);
        assert!(caps_191.supports_kv_q4_gs32_zpf16);

        // `--max-cache-disk-writes` alone must not falsely advertise `--max-cache-disk`.
        let caps_190_legacy = SplashCapabilities::parse_help(
            "--mmproj FILE --kv-format {int8,bf16,nvfp4} --max-cache-disk-writes SIZE --max-concurrent-requests REQUESTS --decode-gap MS --gpu-share PERCENT --activations {auto,bf16}",
        );
        assert!(!caps_190_legacy.supports_offline);
        assert!(!caps_190_legacy.supports_max_cache_disk);
        assert!(!caps_190_legacy.supports_cache_history_spacing);
        assert!(!caps_190_legacy.supports_kv_q4_gs32_zpf16);

        // 1) >=150 GiB free + complete draftless local model + Splash 1.9.1 ->
        //    --offline, --max-cache-disk 64G, --cache-history-spacing 4K, --kv-format q4_gs32_zpf16, --max-concurrent-requests 4
        let args_rich = build_splash_serve_args_for_host_with_context(
            &draftless_local,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_191,
            Some(150),
            true,
        );
        assert!(args_rich.iter().any(|a| a == "--offline"));
        assert!(
            args_rich
                .windows(2)
                .any(|w| w == ["--max-cache-disk", "64G"])
        );
        assert!(
            args_rich
                .windows(2)
                .any(|w| w == ["--cache-history-spacing", "4K"])
        );
        assert!(
            args_rich
                .windows(2)
                .any(|w| w == ["--kv-format", "q4_gs32_zpf16"])
        );
        assert!(
            args_rich
                .windows(2)
                .any(|w| w == ["--max-concurrent-requests", "4"])
        );

        // 2) <150 GiB free -> omits --max-cache-disk (keeps Splash safe default), keeps --cache-history-spacing 4K.
        let args_low_disk = build_splash_serve_args_for_host_with_context(
            &draftless_local,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_191,
            Some(149),
            true,
        );
        assert!(!args_low_disk.iter().any(|a| a == "--max-cache-disk"));
        assert!(
            args_low_disk
                .windows(2)
                .any(|w| w == ["--cache-history-spacing", "4K"])
        );

        // 3) Incomplete / non-local model omits --offline.
        let args_incomplete = build_splash_serve_args_for_host_with_context(
            &draftless_local,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_191,
            Some(200),
            false,
        );
        assert!(!args_incomplete.iter().any(|a| a == "--offline"));

        // 4) Splash 1.9.0 stays 100% compatible: omits --offline, --max-cache-disk, --cache-history-spacing, and q4_gs32_zpf16.
        let args_190 = build_splash_serve_args_for_host_with_context(
            &draftless_local,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_190_legacy,
            Some(500),
            true,
        );
        assert!(!args_190.iter().any(|a| a == "--offline"));
        assert!(!args_190.iter().any(|a| a == "--max-cache-disk"));
        assert!(!args_190.iter().any(|a| a == "--cache-history-spacing"));
        assert!(!args_190.iter().any(|a| a == "--kv-format"));

        // 5) Explicit extra_args overrides for cache disk / spacing / offline are preserved without duplication.
        let mut custom_spec = draftless_local.clone();
        custom_spec.extra_args = vec![
            "--max-cache-disk".into(),
            "16G".into(),
            "--cache-history-spacing=16K".into(),
            "--offline".into(),
        ];
        let args_custom = build_splash_serve_args_for_host_with_context(
            &custom_spec,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_191,
            Some(500),
            true,
        );
        assert_eq!(args_custom.iter().filter(|a| *a == "--offline").count(), 1);
        assert_eq!(
            args_custom
                .iter()
                .filter(|a| *a == "--max-cache-disk")
                .count(),
            1
        );
        assert!(
            args_custom
                .windows(2)
                .any(|w| w == ["--max-cache-disk", "16G"])
        );
        assert!(
            args_custom
                .iter()
                .any(|a| a == "--cache-history-spacing=16K")
        );
        assert!(
            !args_custom
                .windows(2)
                .any(|w| w == ["--cache-history-spacing", "4K"])
        );

        // 6) Disk completeness check on real temp files/dirs.
        let tmp = std::env::temp_dir().join(format!("mira-complete-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        let gguf_file = tmp.join("model.gguf");
        fs::write(&gguf_file, b"GGUF-bytes").unwrap();
        let mut gguf_spec = make_mock_spec("local/gguf", 18200);
        gguf_spec.model_dir = gguf_file.to_string_lossy().into_owned();
        gguf_spec.weight_key = gguf_file.to_string_lossy().into_owned();
        assert!(is_local_model_complete_on_disk(&gguf_spec));

        // Partial download sibling blocks offline completeness.
        let part_file = PathBuf::from(format!("{}.part", gguf_file.display()));
        fs::write(&part_file, b"partial").unwrap();
        assert!(!is_local_model_complete_on_disk(&gguf_spec));
        fs::remove_file(&part_file).unwrap();
        assert!(is_local_model_complete_on_disk(&gguf_spec));

        // Complete MLX dir with config.json vs incomplete marker.
        let mlx_dir = tmp.join("mlx_model");
        fs::create_dir_all(&mlx_dir).unwrap();
        fs::write(mlx_dir.join("config.json"), b"{}").unwrap();
        let mut mlx_spec = make_mock_spec("local/mlx", 18201);
        mlx_spec.model_dir = mlx_dir.to_string_lossy().into_owned();
        mlx_spec.weight_key = mlx_dir
            .join("model.safetensors")
            .to_string_lossy()
            .into_owned();
        assert!(is_local_model_complete_on_disk(&mlx_spec));

        fs::write(mlx_dir.join("model.safetensors.incomplete"), b"x").unwrap();
        assert!(!is_local_model_complete_on_disk(&mlx_spec));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn splash_192_persistent_cache_opt_out_max_cache_disk_zero_and_inkling_activations() {
        let hw_m5_128 = HostHardwareProfile {
            apple_silicon_gen: Some(5),
            total_memory_gib: 128,
        };
        let caps_192 = SplashCapabilities::parse_help(
            "--offline --mmproj FILE --kv-format {int8,bf16,nvfp4,q4_gs32_zpf16} --max-cache-disk SIZE --cache-history-spacing TOKENS --max-concurrent-requests REQUESTS --decode-gap MS --gpu-share PERCENT --activations {auto,bf16}",
        );

        let glimmer = ModelSpec {
            model_id: "local/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K".into(),
            port: 8094,
            service: "dyn_glimmer".into(),
            family: "Muse-Glimmer-1.5-30B".into(),
            model_dir: "/models/glimmer.gguf".into(),
            weight_key: "/models/glimmer.gguf".into(),
            max_memory: "44G".into(),
            ..Default::default()
        };

        // 1) [llm].persistent_cache = false omits --persistent-cache (privacy opt-out from splash-replies).
        let cfg_no_persist = LlmConfig {
            persistent_cache: Some(false),
            ..LlmConfig::default()
        };
        let args_no_persist = build_splash_serve_args_for_host_with_context(
            &glimmer,
            &cfg_no_persist,
            100,
            &hw_m5_128,
            caps_192,
            Some(300),
            true,
        );
        assert!(!args_no_persist.iter().any(|a| a == "--persistent-cache"));
        assert!(
            args_no_persist
                .windows(2)
                .any(|w| w == ["--activations", "auto"])
        );

        // 2) Explicit --max-cache-disk 0 (or =0) in extra_args must not combine with --persistent-cache (Splash 1.9.2 refuses).
        for zero_args in [
            vec!["--max-cache-disk".into(), "0".into()],
            vec!["--max-cache-disk=0".into()],
        ] {
            let mut spec_zero = glimmer.clone();
            spec_zero.extra_args = zero_args;
            let args_zero = build_splash_serve_args_for_host_with_context(
                &spec_zero,
                &LlmConfig::default(),
                100,
                &hw_m5_128,
                caps_192,
                Some(300),
                true,
            );
            assert!(
                !args_zero.iter().any(|a| a == "--persistent-cache"),
                "--max-cache-disk 0 must suppress --persistent-cache: {args_zero:?}"
            );
        }

        // 3) Inkling-2 keeps Splash 1.9.2's bf16 activation default on M5 unless user explicitly sets activations="auto".
        let inkling = ModelSpec {
            model_id: "local/Inkling-2-Mini".into(),
            port: 8095,
            service: "dyn_inkling".into(),
            family: "Inkling-2-Mini".into(),
            model_dir: "/models/inkling".into(),
            weight_key: "/models/inkling/model.safetensors".into(),
            max_memory: "24G".into(),
            ..Default::default()
        };
        let args_inkling_default = build_splash_serve_args_for_host_with_context(
            &inkling,
            &LlmConfig::default(),
            100,
            &hw_m5_128,
            caps_192,
            Some(300),
            true,
        );
        assert!(
            !args_inkling_default.iter().any(|a| a == "--activations"),
            "Inkling-2 must not force --activations auto on M5"
        );
        let cfg_explicit_auto = LlmConfig {
            activations: Some("auto".into()),
            ..LlmConfig::default()
        };
        let args_inkling_explicit = build_splash_serve_args_for_host_with_context(
            &inkling,
            &cfg_explicit_auto,
            100,
            &hw_m5_128,
            caps_192,
            Some(300),
            true,
        );
        assert!(
            args_inkling_explicit
                .windows(2)
                .any(|w| w == ["--activations", "auto"])
        );
    }
}
