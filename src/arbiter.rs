use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

const MAX_SPLASH_LOG_BYTES: u64 = 10 * 1024 * 1024;
const SPLASH_POLL_INITIAL_MS: u64 = 50;
const SPLASH_POLL_MAX_MS: u64 = 400;

use anyhow::{Context, Result, anyhow};
use futures_util::future::join_all;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{info, warn};

use crate::config::{LlmConfig, expand_tilde, parse_duration_secs};
use crate::discovery::{ModelSpec, SkippedModel, discover_models};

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
/// and `inflight` request safety. Tested exhaustively via unit and property tests.
#[derive(Debug, Clone)]
pub struct ArbiterCore {
    pub max_hot: usize,
    pub pinned: HashSet<String>,
    pub states: BTreeMap<String, ResidencyState>,
    pub inflight: HashMap<String, usize>,
    pub last_used_tick: HashMap<String, u64>,
    pub last_used_at: HashMap<String, Instant>,
    tick: u64,
}

impl ArbiterCore {
    pub fn new(max_hot: usize, pinned: impl IntoIterator<Item = String>) -> Self {
        Self {
            max_hot,
            pinned: pinned.into_iter().collect(),
            states: BTreeMap::new(),
            inflight: HashMap::new(),
            last_used_tick: HashMap::new(),
            last_used_at: HashMap::new(),
            tick: 0,
        }
    }

    pub fn sync_catalog(&mut self, ids: &[String]) -> Vec<String> {
        let valid: HashSet<&String> = ids.iter().collect();
        let removed: Vec<String> = self
            .states
            .keys()
            .filter(|id| !valid.contains(id))
            .cloned()
            .collect();
        for id in &removed {
            self.states.remove(id);
            self.inflight.remove(id);
            self.last_used_tick.remove(id);
            self.last_used_at.remove(id);
            self.pinned.remove(id);
        }
        for id in ids {
            self.states
                .entry(id.clone())
                .or_insert(ResidencyState::Stopped);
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
        } else {
            self.pinned.remove(model);
        }
        true
    }

    pub fn is_pinned(&self, model: &str) -> bool {
        self.pinned.contains(model)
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

    /// Fast path: if `model` is already known `Loaded`, increment inflight and touch LRU
    /// without touching the slow switch lock.
    pub fn try_fast_acquire(&mut self, model: &str) -> bool {
        if self.states.get(model) == Some(&ResidencyState::Loaded) {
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
        self.last_used_tick.insert(model.to_string(), self.tick);
        self.last_used_at.insert(model.to_string(), Instant::now());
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
    pub pinned: bool,
    pub inflight: usize,
    pub thermal_state: Option<String>,
    pub memory_pressure: Option<String>,
    pub active_requests: Option<u64>,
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

#[derive(Debug, Clone)]
pub struct SplashProbe {
    pub state: ResidencyState,
    pub thermal_state: Option<String>,
    pub memory_pressure: Option<String>,
    pub active_requests: Option<u64>,
    pub raw_status: Option<serde_json::Value>,
}

struct ArbiterInner {
    core: ArbiterCore,
    specs: BTreeMap<String, ModelSpec>,
    ordered_ids: Vec<String>,
    skipped: Vec<SkippedModel>,
    last_scan: Option<Instant>,
}

pub struct Arbiter {
    cfg: LlmConfig,
    models_root: PathBuf,
    hf_cache: PathBuf,
    logs_dir: Mutex<PathBuf>,
    http: reqwest::Client,
    inner: Mutex<ArbiterInner>,
    switch_lock: AsyncMutex<()>,
    children: AsyncMutex<HashMap<String, Child>>,
}

impl Arbiter {
    pub fn new(cfg: LlmConfig) -> Arc<Self> {
        let models_root = expand_tilde(&cfg.models_root);
        let hf_cache = expand_tilde(&cfg.hf_cache);
        let logs_dir = expand_tilde("~/.local/share/mira/logs");
        let core = ArbiterCore::new(cfg.max_hot, cfg.pinned_models.clone());
        let http = reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_millis(500))
            .pool_max_idle_per_host(8)
            .build()
            .expect("failed to build reqwest client");

        let arbiter = Arc::new(Self {
            cfg,
            models_root,
            hf_cache,
            logs_dir: Mutex::new(logs_dir),
            http,
            inner: Mutex::new(ArbiterInner {
                core,
                specs: BTreeMap::new(),
                ordered_ids: Vec::new(),
                skipped: Vec::new(),
                last_scan: None,
            }),
            switch_lock: AsyncMutex::new(()),
            children: AsyncMutex::new(HashMap::new()),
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

    pub fn refresh_models_sync(&self, force: bool) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        let ttl = Duration::from_secs(self.cfg.scan_ttl_secs.max(1));
        {
            let guard = self.inner.lock();
            if !force
                && !guard.specs.is_empty()
                && guard.last_scan.map(|t| t.elapsed() < ttl).unwrap_or(false)
            {
                return (guard.specs.clone(), guard.ordered_ids.clone());
            }
        }

        let res = discover_models(&self.models_root, &self.hf_cache);
        let mut guard = self.inner.lock();
        let _removed = guard.core.sync_catalog(&res.ordered_ids);
        guard.specs = res.specs.clone();
        guard.ordered_ids = res.ordered_ids.clone();
        guard.skipped = res.skipped;
        guard.last_scan = Some(Instant::now());
        (res.specs, res.ordered_ids)
    }

    pub fn current_specs(&self) -> (BTreeMap<String, ModelSpec>, Vec<String>) {
        let guard = self.inner.lock();
        (guard.specs.clone(), guard.ordered_ids.clone())
    }

    pub fn default_model(&self) -> Option<String> {
        let (specs, ordered) = self.refresh_models_sync(false);
        if let Some(pref) = &self.cfg.default_model
            && specs.contains_key(pref)
        {
            return Some(pref.clone());
        }
        ordered.into_iter().next()
    }

    /// Fast in-memory default model lookup for the hot proxy path.
    /// Avoids disk rescans whenever the model catalog is already populated.
    pub fn default_model_cached(&self) -> Option<String> {
        {
            let guard = self.inner.lock();
            if !guard.specs.is_empty() {
                if let Some(pref) = &self.cfg.default_model
                    && guard.specs.contains_key(pref)
                {
                    return Some(pref.clone());
                }
                return guard.ordered_ids.first().cloned();
            }
        }
        self.default_model()
    }

    pub fn resolve_spec(&self, model: &str) -> Option<ModelSpec> {
        let lookup = |specs: &BTreeMap<String, ModelSpec>| -> Option<ModelSpec> {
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
        };
        {
            let guard = self.inner.lock();
            if let Some(spec) = lookup(&guard.specs) {
                return Some(spec);
            }
        }
        let (specs, _) = self.refresh_models_sync(true);
        lookup(&specs)
    }

    pub fn set_pinned(&self, model: &str, pinned: bool) -> bool {
        let mut guard = self.inner.lock();
        let ok = guard.core.set_pinned(model, pinned);
        if ok && !pinned && guard.core.states.get(model) == Some(&ResidencyState::Loaded) {
            // Reset idle countdown when unpinning so the model gets a full idle window.
            guard
                .core
                .last_used_at
                .insert(model.to_string(), Instant::now());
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

    async fn spawn_splash(&self, spec: &ModelSpec) -> Result<()> {
        let splash_bin = self.resolve_splash_bin();
        let logs_dir = self.logs_dir.lock().clone();
        let (stdout_io, stderr_io, log_path) = open_splash_log_stdio(&logs_dir, &spec.service);
        info!(
            model = %spec.model_id,
            port = spec.port,
            bin = %splash_bin.display(),
            log = %log_path.display(),
            "cold-starting Splash backend"
        );

        let mut cmd = Command::new(&splash_bin);
        cmd.args(build_splash_serve_args(spec));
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
        if spec.draft_dir.is_some() {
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
            if guard.core.try_fast_acquire(model)
                && let Some(spec) = guard.specs.get(model).cloned()
            {
                return Ok(spec);
            }
        }

        let _switch = self.switch_lock.lock().await;
        let (specs, _) = self.refresh_models_sync(force_check);
        let spec = match specs.get(model).cloned() {
            Some(s) => s,
            None => {
                let (specs2, _) = self.refresh_models_sync(true);
                specs2
                    .get(model)
                    .cloned()
                    .ok_or_else(|| anyhow!("unknown model '{model}'"))?
            }
        };

        if !force_check {
            let mut guard = self.inner.lock();
            if guard.core.try_fast_acquire(model) {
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

        let victims = {
            let mut guard = self.inner.lock();
            for (m, st) in &live_states {
                guard.core.sync_probed_state(m, *st);
            }
            let planned = guard.core.plan_evictions(model);
            planned
                .into_iter()
                .filter(|v| guard.core.begin_release(v))
                .collect::<Vec<_>>()
        };

        for victim in victims {
            if let Some(vspec) = specs.get(&victim) {
                if self.release_weights_http(&victim, vspec.port).await {
                    let mut guard = self.inner.lock();
                    guard.core.mark_evicted(&victim);
                } else {
                    let mut guard = self.inner.lock();
                    guard.core.abort_release(&victim);
                }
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
    }

    pub fn invalidate(&self, model: &str) {
        let mut guard = self.inner.lock();
        guard.core.set_state(model, ResidencyState::Stopped);
    }

    pub async fn release_idle_models(&self) -> Vec<String> {
        let _switch = self.switch_lock.lock().await;
        let (specs, _) = self.current_specs();
        let candidates: Vec<(String, u16)> = {
            let mut guard = self.inner.lock();
            let list: Vec<(String, u16)> = specs
                .iter()
                .filter(|(m, _)| {
                    guard.core.states.get(*m) == Some(&ResidencyState::Loaded)
                        && guard.core.inflight_count(m) == 0
                        && !guard.core.is_pinned(m)
                })
                .map(|(m, s)| (m.clone(), s.port))
                .collect();
            list.into_iter()
                .filter(|(m, _)| guard.core.begin_release(m))
                .collect()
        };
        let mut released = Vec::new();
        for (model, port) in candidates {
            if self.release_weights_http(&model, port).await {
                let mut guard = self.inner.lock();
                guard.core.mark_evicted(&model);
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
        let (specs, _) = self.current_specs();
        let candidates: Vec<(String, u16)> = {
            let mut guard = self.inner.lock();
            let planned = guard.core.plan_idle_releases(Instant::now(), idle_ttl);
            planned
                .into_iter()
                .filter_map(|m| {
                    let port = specs.get(&m)?.port;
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
            if self.release_weights_http(&model, port).await {
                let mut guard = self.inner.lock();
                guard.core.mark_evicted(&model);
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
            .resolve_spec(model)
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
        let ok = self.release_weights_http(&canonical, spec.port).await;
        let mut guard = self.inner.lock();
        if ok {
            guard.core.mark_evicted(&canonical);
        } else {
            guard.core.abort_release(&canonical);
        }
        Ok(ok)
    }

    pub async fn manual_load(&self, model: &str) -> Result<ModelSpec> {
        let canonical = self
            .resolve_spec(model)
            .map(|s| s.model_id)
            .unwrap_or_else(|| model.to_string());
        let spec = self.acquire(&canonical, true).await?;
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
                    "reasoning_effort": "none",
                }))
                .timeout(Duration::from_secs(120))
                .send()
                .await;
        }
        self.release_inflight(&spec.model_id);
        Ok(spec)
    }

    pub async fn model_snapshots(&self, force_refresh: bool) -> Vec<ModelStatusSnapshot> {
        let (specs, ordered_ids) = self.refresh_models_sync(force_refresh);
        let targets: Vec<ModelSpec> = ordered_ids
            .into_iter()
            .filter_map(|id| specs.get(&id).cloned())
            .collect();
        let probed: Vec<(ModelSpec, SplashProbe)> = join_all(targets.into_iter().map(|spec| {
            let port = spec.port;
            async move {
                let probe = self.probe_splash(port, 1200).await;
                (spec, probe)
            }
        }))
        .await;

        let mut out = Vec::with_capacity(probed.len());
        let mut guard = self.inner.lock();
        for (spec, probe) in probed {
            let effective_state = guard.core.sync_probed_state(&spec.model_id, probe.state);
            let pinned = guard.core.is_pinned(&spec.model_id);
            let inflight = guard.core.inflight_count(&spec.model_id);
            out.push(ModelStatusSnapshot {
                model_id: spec.model_id,
                port: spec.port,
                service: spec.service,
                family: spec.family,
                model_dir: spec.model_dir,
                max_memory: spec.max_memory,
                state: effective_state,
                pinned,
                inflight,
                thermal_state: probe.thermal_state,
                memory_pressure: probe.memory_pressure,
                active_requests: probe.active_requests,
            });
        }
        out
    }

    pub async fn health_snapshot(&self, force_refresh: bool) -> HealthSnapshot {
        let snaps = self.model_snapshots(force_refresh).await;
        let skipped = {
            let guard = self.inner.lock();
            guard.skipped.clone()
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
            default_model: self.default_model(),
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

fn build_splash_serve_args(spec: &ModelSpec) -> Vec<String> {
    let mut args = vec![
        "serve".to_string(),
        "--port".to_string(),
        spec.port.to_string(),
        "--model".to_string(),
        spec.model_id.clone(),
        "--model-dir".to_string(),
        spec.model_dir.clone(),
    ];
    if let Some(ref draft_dir) = spec.draft_dir {
        args.push("--draft-model".to_string());
        args.push(draft_dir.clone());
    }
    args.extend([
        "--served-model-name".to_string(),
        spec.model_id.clone(),
        "--announce-served-name".to_string(),
        "--max-memory".to_string(),
        spec.max_memory.clone(),
        // Keep Splash's own idle-release disabled so Arbiter is the single source of truth:
        // pinned models never auto-release, and unpinned models are reaped by Arbiter.
        "--idle-release".to_string(),
        "off".to_string(),
        // Serve each model's native context window (e.g., 1M on Qwen4) without enabling YaRN.
        "--max-context".to_string(),
        "auto".to_string(),
        // Preserve per-model-hashed SSD prefix caches across restarts (14-day Splash GC).
        "--persistent-cache".to_string(),
        "--no-webui".to_string(),
    ]);
    args.extend(spec.extra_args.iter().cloned());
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
            extra_args: vec!["--activations".into(), "auto".into()],
            weight_key: "/models/qwen4/w.safetensors".into(),
        };
        let args = build_splash_serve_args(&spec);
        assert!(
            args.windows(2)
                .any(|w| w == ["--draft-model", "/hf/dflash2"])
        );
        assert!(args.windows(2).any(|w| w == ["--idle-release", "off"]));
        assert!(args.windows(2).any(|w| w == ["--max-context", "auto"]));
        assert!(args.iter().any(|a| a == "--persistent-cache"));
        assert!(args.windows(2).any(|w| w == ["--activations", "auto"]));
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
        };
        let args = build_splash_serve_args(&spec);
        assert!(!args.iter().any(|a| a == "--draft-model"));
        assert!(
            args.windows(2)
                .any(|w| w == ["--model-dir", "/models/qwen38"])
        );
        assert!(args.windows(2).any(|w| w == ["--idle-release", "off"]));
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
}
