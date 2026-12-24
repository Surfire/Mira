use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(target_os = "macos")]
use std::process::Command;
#[cfg(target_os = "macos")]
use std::sync::OnceLock;

const MAC_TELEMETRY_PERSIST_INTERVAL: Duration = Duration::from_secs(20);
const WSL_TELEMETRY_PERSIST_INTERVAL: Duration = Duration::from_secs(20);
const WIDGET_REUSE_FRESHNESS: Duration = Duration::from_secs(3);
const ACTIVE_WIDGET_WRITE_INTERVAL: Duration = Duration::from_secs(5);
const IDLE_WIDGET_FALLBACK_INTERVAL: Duration = Duration::from_secs(60);

use anyhow::Result;
use chrono::Utc;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use tokio::time::MissedTickBehavior;
use uuid::Uuid;

use crate::arbiter::{Arbiter, ModelStatusSnapshot, ResidencyState};
use crate::config::expand_tilde;
use crate::ledger::{Ledger, TelemetrySample, WidgetMediaCounts, WidgetRecentJob};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MacMemoryTelemetry {
    pub total_gb: f64,
    pub used_gb: f64,
    pub wired_gb: f64,
    pub compressed_gb: f64,
    pub free_gb: f64,
    pub thermal_state: String,
    pub memory_pressure: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslGpuTelemetry {
    pub enabled: bool,
    pub reachable: bool,
    pub active_job_id: Option<String>,
    pub gpu_name: Option<String>,
    pub vram_used_mb: f64,
    pub vram_total_mb: f64,
    pub gpu_util_pct: f64,
    pub temp_c: f64,
    pub power_w: f64,
    pub updated_at: Option<String>,
}

impl Default for WslGpuTelemetry {
    fn default() -> Self {
        Self {
            enabled: false,
            reachable: false,
            active_job_id: None,
            gpu_name: None,
            vram_used_mb: 0.0,
            vram_total_mb: 0.0,
            gpu_util_pct: 0.0,
            temp_c: 0.0,
            power_w: 0.0,
            updated_at: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColabTelemetry {
    pub enabled: bool,
    pub state: String,
    pub gpu_model: Option<String>,
    pub cu_balance: Option<f64>,
    pub cu_today: Option<f64>,
    pub profile: Option<String>,
    pub detail: Option<String>,
}

impl Default for ColabTelemetry {
    fn default() -> Self {
        Self {
            enabled: false,
            state: "disabled".to_string(),
            gpu_model: None,
            cu_balance: None,
            cu_today: None,
            profile: None,
            detail: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TelemetrySnapshot {
    pub ts: String,
    pub mac: MacMemoryTelemetry,
    pub models: Vec<ModelStatusSnapshot>,
    pub wsl: WslGpuTelemetry,
    pub colab: ColabTelemetry,
}

impl TelemetrySnapshot {
    /// Unknown readings do not vote. Disagreement has no single effective value.
    pub(crate) fn gpu_share_observation(&self) -> (Option<u8>, bool) {
        let mut values = self.models.iter().filter_map(|m| m.effective_gpu_share);
        let Some(first) = values.next() else {
            return (None, false);
        };
        let mixed = values.any(|value| value != first);
        ((!mixed).then_some(first), mixed)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WidgetModelItem {
    pub model_id: String,
    pub state: String,
    pub pinned: bool,
    pub inflight: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WidgetSnapshot {
    pub updated_at: String,
    pub mac: MacMemoryTelemetry,
    pub wsl: WslGpuTelemetry,
    pub colab: ColabTelemetry,
    pub loaded_models: Vec<WidgetModelItem>,
    pub today_jobs: i64,
    pub today_tokens: i64,
    pub media_counts: WidgetMediaCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_time_media_counts: Option<WidgetMediaCounts>,
    pub recent_jobs: Vec<WidgetRecentJob>,
}

pub fn default_widget_snapshot_path() -> PathBuf {
    expand_tilde("~/.local/share/mira/widget-snapshot.json")
}

pub struct TelemetryHub {
    arbiter: Arc<Arbiter>,
    ledger: Arc<Ledger>,
    widget_snapshot_path: RwLock<PathBuf>,
    wsl_state: RwLock<WslGpuTelemetry>,
    wsl_nodes: RwLock<HashMap<String, (Instant, u64, WslGpuTelemetry)>>,
    config_version: AtomicU64,
    colab_state: RwLock<ColabTelemetry>,
    latest: RwLock<Option<(Instant, TelemetrySnapshot)>>,
    collecting: tokio::sync::Mutex<()>,
    refresh_requested: tokio::sync::Notify,
    last_mac_persisted: RwLock<Option<Instant>>,
    last_wsl_persisted: RwLock<Option<Instant>>,
    collection_count: AtomicU64,
    tx: broadcast::Sender<TelemetrySnapshot>,
}

impl TelemetryHub {
    pub fn new(
        arbiter: Arc<Arbiter>,
        ledger: Arc<Ledger>,
        wsl_enabled: bool,
        colab_enabled: bool,
    ) -> Arc<Self> {
        let (tx, _) = broadcast::channel(64);
        let wsl = WslGpuTelemetry {
            enabled: wsl_enabled,
            ..Default::default()
        };
        let colab = ColabTelemetry {
            enabled: colab_enabled,
            state: if colab_enabled {
                "sleeping".to_string()
            } else {
                "disabled".to_string()
            },
            ..Default::default()
        };
        Arc::new(Self {
            arbiter,
            ledger,
            widget_snapshot_path: RwLock::new(default_widget_snapshot_path()),
            wsl_state: RwLock::new(wsl),
            wsl_nodes: RwLock::new(HashMap::new()),
            config_version: AtomicU64::new(0),
            colab_state: RwLock::new(colab),
            latest: RwLock::new(None),
            collecting: tokio::sync::Mutex::new(()),
            refresh_requested: tokio::sync::Notify::new(),
            last_mac_persisted: RwLock::new(None),
            last_wsl_persisted: RwLock::new(None),
            collection_count: AtomicU64::new(0),
            tx,
        })
    }

    fn should_persist_mac(&self, now: Instant) -> bool {
        let mut guard = self.last_mac_persisted.write();
        let due = guard.is_none_or(|prev| {
            now.saturating_duration_since(prev) >= MAC_TELEMETRY_PERSIST_INTERVAL
        });
        if due {
            *guard = Some(now);
        }
        due
    }

    fn should_persist_wsl(&self, now: Instant) -> bool {
        let mut guard = self.last_wsl_persisted.write();
        let due = guard.is_none_or(|prev| {
            now.saturating_duration_since(prev) >= WSL_TELEMETRY_PERSIST_INTERVAL
        });
        if due {
            *guard = Some(now);
        }
        due
    }

    pub fn fresh_snapshot(&self, max_age: Duration) -> Option<TelemetrySnapshot> {
        let latest = self.latest.read();
        let (at, snapshot) = latest.as_ref()?;
        (at.elapsed() <= max_age).then(|| snapshot.clone())
    }

    /// Read-only views may use the last sample while the existing collector refreshes it.
    /// Scheduling, activation and deletion continue to probe the live engine.
    pub async fn display_snapshot(&self, force: bool) -> TelemetrySnapshot {
        if force {
            let _guard = self.collecting.lock().await;
            return self.collect_models(true).await;
        }
        if let Some((at, snapshot)) = self.latest.read().as_ref()
            && at.elapsed() <= IDLE_WIDGET_FALLBACK_INTERVAL
        {
            if at.elapsed() >= WIDGET_REUSE_FRESHNESS {
                self.refresh_requested.notify_one();
            }
            return snapshot.clone();
        }
        // Other readers can fill a cold cache while this one waits for the collector.
        let _guard = self.collecting.lock().await;
        if let Some(fresh) = self.fresh_snapshot(WIDGET_REUSE_FRESHNESS) {
            return fresh;
        }
        self.collect_models(false).await
    }

    pub fn collection_count(&self) -> u64 {
        self.collection_count.load(Ordering::Relaxed)
    }

    pub fn set_widget_snapshot_path(&self, path: PathBuf) {
        *self.widget_snapshot_path.write() = path;
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TelemetrySnapshot> {
        self.tx.subscribe()
    }

    fn update_primary_wsl_state(&self, snapshot: WslGpuTelemetry) {
        if snapshot.vram_total_mb > 0.0 && self.should_persist_wsl(Instant::now()) {
            let sample = TelemetrySample {
                ts: Utc::now().to_rfc3339(),
                node: "wsl_cuda".to_string(),
                mem_used_mb: snapshot.vram_used_mb,
                mem_total_mb: snapshot.vram_total_mb,
                gpu_util_pct: Some(snapshot.gpu_util_pct),
                temp_c: Some(snapshot.temp_c),
                power_w: Some(snapshot.power_w),
            };
            self.ledger.record_telemetry_async(sample);
        }
        *self.wsl_state.write() = snapshot;
    }

    pub fn update_wsl(&self, snapshot: WslGpuTelemetry) {
        self.update_wsl_for_node("wsl_cuda", snapshot, true);
    }

    pub fn update_wsl_for_node(&self, node_id: &str, snapshot: WslGpuTelemetry, is_primary: bool) {
        let key = node_id.trim().to_ascii_lowercase();
        let ver = self.config_version.load(Ordering::Acquire);
        self.wsl_nodes
            .write()
            .insert(key, (Instant::now(), ver, snapshot.clone()));
        if is_primary {
            self.update_primary_wsl_state(snapshot);
        }
    }

    pub fn record_wsl_reachability(&self, node_id: &str, reachable: bool) {
        let key = node_id.trim().to_ascii_lowercase();
        let ver = self.config_version.load(Ordering::Acquire);
        let now_str = Utc::now().to_rfc3339();
        let mut map = self.wsl_nodes.write();
        let mut snap = map
            .get(&key)
            .map(|(_, _, prev)| prev.clone())
            .unwrap_or_default();
        snap.enabled = true;
        snap.reachable = reachable;
        snap.updated_at = Some(now_str);
        map.insert(key, (Instant::now(), ver, snap));
    }

    pub fn fresh_wsl_reachable(&self, node_id: &str, max_age: Duration) -> Option<bool> {
        let key = node_id.trim().to_ascii_lowercase();
        let cur_ver = self.config_version.load(Ordering::Acquire);
        let map = self.wsl_nodes.read();
        let (ts, ver, snap) = map.get(&key)?;
        if *ver == cur_ver && ts.elapsed() <= max_age {
            Some(snap.reachable)
        } else {
            None
        }
    }

    pub fn current_wsl_for_node(&self, node_id: &str) -> Option<WslGpuTelemetry> {
        let key = node_id.trim().to_ascii_lowercase();
        let cur_ver = self.config_version.load(Ordering::Acquire);
        self.wsl_nodes
            .read()
            .get(&key)
            .filter(|(_, ver, _)| *ver == cur_ver)
            .map(|(_, _, snap)| snap.clone())
    }

    pub fn invalidate_node_health(&self) {
        self.config_version.fetch_add(1, Ordering::AcqRel);
        self.wsl_nodes.write().clear();
        self.wsl_state.write().updated_at = None;
    }

    #[cfg(test)]
    pub(crate) fn set_wsl_node_age_for_test(&self, node_id: &str, age: Duration) {
        let key = node_id.trim().to_ascii_lowercase();
        if let Some((ts, _, _)) = self.wsl_nodes.write().get_mut(&key)
            && let Some(older) = Instant::now().checked_sub(age)
        {
            *ts = older;
        }
    }

    pub fn current_wsl(&self) -> WslGpuTelemetry {
        self.wsl_state.read().clone()
    }

    pub fn set_wsl_enabled(&self, enabled: bool) {
        let mut guard = self.wsl_state.write();
        guard.enabled = enabled;
        if !enabled {
            guard.reachable = false;
            guard.active_job_id = None;
        }
    }

    pub fn update_colab(&self, snapshot: ColabTelemetry) {
        *self.colab_state.write() = snapshot;
    }

    pub fn current_colab(&self) -> ColabTelemetry {
        self.colab_state.read().clone()
    }

    pub fn set_colab_enabled(&self, enabled: bool) {
        let mut guard = self.colab_state.write();
        guard.enabled = enabled;
        if !enabled {
            guard.state = "disabled".to_string();
        } else if guard.state == "disabled" {
            guard.state = "sleeping".to_string();
        }
    }

    pub fn latest_snapshot(&self) -> Option<TelemetrySnapshot> {
        self.latest.read().as_ref().map(|(_, snap)| snap.clone())
    }

    pub async fn collect_once(&self) -> TelemetrySnapshot {
        // Keep sampling and publishing ordered, including forced and widget refreshes.
        let _guard = self.collecting.lock().await;
        self.collect_models(false).await
    }

    async fn collect_models(&self, force: bool) -> TelemetrySnapshot {
        let models = self.arbiter.model_snapshots_async(force).await;
        let thermal_state = models
            .iter()
            .find_map(|m| m.thermal_state.clone())
            .unwrap_or_else(|| "nominal".to_string());
        let memory_pressure = models
            .iter()
            .find_map(|m| m.memory_pressure.clone())
            .unwrap_or_else(|| "normal".to_string());

        // On macOS, native Mach `host_statistics64` + `sysctl` takes ~2us with zero subprocess
        // spawning; only fall back to `spawn_blocking` if Mach unexpectedly fails.
        let mut mac = sample_mac_memory_fast().await;
        mac.thermal_state = thermal_state;
        mac.memory_pressure = memory_pressure;

        let now = Instant::now();
        let snap = TelemetrySnapshot {
            ts: Utc::now().to_rfc3339(),
            mac: mac.clone(),
            models,
            wsl: self.wsl_state.read().clone(),
            colab: self.colab_state.read().clone(),
        };
        *self.latest.write() = Some((now, snap.clone()));
        self.collection_count.fetch_add(1, Ordering::Relaxed);
        let _ = self.tx.send(snap.clone());

        if mac.total_gb > 0.0 && self.should_persist_mac(now) {
            self.ledger.record_telemetry_async(TelemetrySample {
                ts: snap.ts.clone(),
                node: "mac_local".to_string(),
                mem_used_mb: mac.used_gb * 1024.0,
                mem_total_mb: mac.total_gb * 1024.0,
                gpu_util_pct: None,
                temp_c: None,
                power_w: None,
            });
        }
        snap
    }

    pub fn build_widget_snapshot(&self, snap: &TelemetrySnapshot) -> WidgetSnapshot {
        build_widget_snapshot_with_ledger(&self.ledger, snap)
    }

    pub fn write_widget_snapshot(&self, snap: &TelemetrySnapshot) -> Result<WidgetSnapshot> {
        let path = self.widget_snapshot_path.read().clone();
        self.write_widget_snapshot_to(snap, &path)
    }

    /// Non-blocking widget snapshot writer for async contexts (offloads SQLite stats + disk write).
    pub async fn write_widget_snapshot_async(
        &self,
        snap: TelemetrySnapshot,
    ) -> Result<WidgetSnapshot> {
        let ledger = Arc::clone(&self.ledger);
        let path = self.widget_snapshot_path.read().clone();
        tokio::task::spawn_blocking(move || {
            let widget = build_widget_snapshot_with_ledger(&ledger, &snap);
            write_widget_snapshot_file(&widget, &path)?;
            Ok(widget)
        })
        .await?
    }

    /// Immediately collect fresh telemetry and rewrite `widget-snapshot.json` so interactive
    /// WidgetKit AppIntents never observe stale cached state after a state-changing mutation.
    pub async fn refresh_widget_snapshot_now(&self) {
        let snap = self.collect_once().await;
        let _ = self.write_widget_snapshot_async(snap).await;
    }

    pub fn write_widget_snapshot_to(
        &self,
        snap: &TelemetrySnapshot,
        path: &Path,
    ) -> Result<WidgetSnapshot> {
        let widget = self.build_widget_snapshot(snap);
        write_widget_snapshot_file(&widget, path)?;
        Ok(widget)
    }

    pub fn spawn_background(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let hub = Arc::clone(self);
        tokio::spawn(async move {
            let mut sse_ticker = tokio::time::interval(Duration::from_secs(3));
            sse_ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);

            let mut fallback_ticker = tokio::time::interval(IDLE_WIDGET_FALLBACK_INTERVAL);
            fallback_ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
            // Consume immediate tick at t=0; initial seed happens on the first sse_ticker tick.
            fallback_ticker.tick().await;

            let mut last_widget_write: Option<Instant> = None;
            loop {
                tokio::select! {
                    _ = hub.refresh_requested.notified() => {
                        // Notify stores one permit, including while another collection is running.
                        if hub.fresh_snapshot(WIDGET_REUSE_FRESHNESS).is_none() {
                            hub.collect_once().await;
                        }
                    }
                    _ = sse_ticker.tick() => {
                        let has_subscribers = hub.tx.receiver_count() > 0;
                        let needs_initial_seed = hub.latest.read().is_none();
                        if has_subscribers || needs_initial_seed {
                            // A refresh requested by a view may have just published to the stream.
                            let snap = match hub.fresh_snapshot(Duration::from_secs(1)) {
                                Some(fresh) => fresh,
                                None => hub.collect_once().await,
                            };
                            if last_widget_write
                                .is_none_or(|t| t.elapsed() >= ACTIVE_WIDGET_WRITE_INTERVAL)
                            {
                                let _ = hub.write_widget_snapshot_async(snap).await;
                                last_widget_write = Some(Instant::now());
                            }
                        }
                    }
                    _ = fallback_ticker.tick() => {
                        // Low-frequency 60s fallback so widgets stay reasonably fresh even with
                        // zero active SSE subscribers, without burning CPU/disk every 5s.
                        if last_widget_write
                            .is_none_or(|t| t.elapsed() >= Duration::from_secs(55))
                        {
                            let snap = match hub.fresh_snapshot(WIDGET_REUSE_FRESHNESS) {
                                Some(fresh) => fresh,
                                None => hub.collect_once().await,
                            };
                            let _ = hub.write_widget_snapshot_async(snap).await;
                            last_widget_write = Some(Instant::now());
                        }
                    }
                }
            }
        })
    }
}

fn build_widget_snapshot_with_ledger(ledger: &Ledger, snap: &TelemetrySnapshot) -> WidgetSnapshot {
    let stats = ledger.widget_stats().unwrap_or_default();
    let loaded_models = snap
        .models
        .iter()
        .filter(|m| m.state == ResidencyState::Loaded)
        .map(|m| WidgetModelItem {
            model_id: m.model_id.clone(),
            state: m.state.as_str().to_string(),
            pinned: m.pinned,
            inflight: m.inflight,
        })
        .collect();
    WidgetSnapshot {
        updated_at: snap.ts.clone(),
        mac: snap.mac.clone(),
        wsl: snap.wsl.clone(),
        colab: snap.colab.clone(),
        loaded_models,
        today_jobs: stats.today_jobs,
        today_tokens: stats.today_tokens,
        media_counts: stats.media_counts,
        all_time_media_counts: stats.all_time_media_counts,
        recent_jobs: stats.recent_jobs,
    }
}

pub fn write_widget_snapshot_file(widget: &WidgetSnapshot, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let payload = serde_json::to_vec(widget)?;
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("widget-snapshot.json");
    let tmp = path.with_file_name(format!(
        ".{fname}.tmp.{}.{}",
        std::process::id(),
        &Uuid::new_v4().to_string()[..8]
    ));
    let res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&payload)?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

async fn sample_mac_memory_fast() -> MacMemoryTelemetry {
    #[cfg(target_os = "macos")]
    {
        if let Some(mem) = sample_mac_memory_mach() {
            return mem;
        }
        tokio::task::spawn_blocking(sample_mac_memory_vm_stat_fallback)
            .await
            .unwrap_or_default()
    }
    #[cfg(not(target_os = "macos"))]
    {
        sample_mac_memory()
    }
}

pub(crate) fn detect_total_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        detect_macos_total_bytes_sysctl()
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

#[cfg(target_os = "macos")]
fn detect_macos_total_bytes_sysctl() -> u64 {
    static TOTAL_MEM_BYTES: OnceLock<u64> = OnceLock::new();
    if let Some(&cached) = TOTAL_MEM_BYTES.get() {
        return cached;
    }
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
    if rc == 0 && memsize > 0 {
        let _ = TOTAL_MEM_BYTES.set(memsize);
        return memsize;
    }
    let detected = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    if detected > 0 {
        let _ = TOTAL_MEM_BYTES.set(detected);
    }
    detected
}

#[cfg(target_os = "macos")]
fn detect_macos_page_size() -> u64 {
    static PAGE_SIZE: OnceLock<u64> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps > 0 { ps as u64 } else { 16384 }
    })
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn mach_host_port() -> libc::mach_port_t {
    static HOST_PORT: OnceLock<libc::mach_port_t> = OnceLock::new();
    *HOST_PORT.get_or_init(|| unsafe { libc::mach_host_self() })
}

#[cfg(target_os = "macos")]
fn sample_mac_memory_mach() -> Option<MacMemoryTelemetry> {
    let total_bytes = detect_macos_total_bytes_sysctl();
    if total_bytes == 0 {
        return None;
    }
    let page_size = detect_macos_page_size();
    let mut stat: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let kr = unsafe {
        libc::host_statistics64(
            mach_host_port(),
            libc::HOST_VM_INFO64,
            (&mut stat as *mut libc::vm_statistics64).cast(),
            &mut count,
        )
    };
    if kr != libc::KERN_SUCCESS {
        return None;
    }
    let active = u64::from(stat.active_count);
    let wired = u64::from(stat.wire_count);
    let compressed = u64::from(stat.compressor_page_count);
    // In XNU vm_statistics64, `free_count` already includes `speculative_count` (whereas
    // `vm_stat` prints `free_count - speculative_count` as "Pages free"). Splitting them
    // keeps `free + speculative == stat.free_count` and matches `parse_macos_vm_stat` identically.
    let speculative = u64::from(stat.speculative_count);
    let free = u64::from(stat.free_count).saturating_sub(speculative);

    Some(compute_mac_memory(
        total_bytes,
        page_size,
        active,
        wired,
        compressed,
        free,
        speculative,
    ))
}

#[cfg(target_os = "macos")]
fn sample_mac_memory_vm_stat_fallback() -> MacMemoryTelemetry {
    let total_bytes = detect_macos_total_bytes_sysctl();
    let vm_out = Command::new("/usr/bin/vm_stat")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    parse_macos_vm_stat(total_bytes, &vm_out)
}

pub fn sample_mac_memory() -> MacMemoryTelemetry {
    #[cfg(target_os = "macos")]
    {
        sample_mac_memory_mach().unwrap_or_else(sample_mac_memory_vm_stat_fallback)
    }
    #[cfg(not(target_os = "macos"))]
    {
        MacMemoryTelemetry {
            thermal_state: "nominal".to_string(),
            memory_pressure: "normal".to_string(),
            ..Default::default()
        }
    }
}

fn compute_mac_memory(
    total_bytes: u64,
    page_size: u64,
    active: u64,
    wired: u64,
    compressed: u64,
    free: u64,
    speculative: u64,
) -> MacMemoryTelemetry {
    let to_gb = |bytes: u64| -> f64 { (bytes as f64) / (1024.0 * 1024.0 * 1024.0) };
    let total_gb = to_gb(total_bytes);
    let wired_gb = to_gb(wired.saturating_mul(page_size));
    let compressed_gb = to_gb(compressed.saturating_mul(page_size));
    let active_gb = to_gb(active.saturating_mul(page_size));
    let used_gb = (active_gb + wired_gb + compressed_gb).min(total_gb);
    let free_gb = if total_gb > 0.0 {
        (total_gb - used_gb).max(to_gb(
            (free.saturating_add(speculative)).saturating_mul(page_size),
        ))
    } else {
        0.0
    };

    MacMemoryTelemetry {
        total_gb: round2(total_gb),
        used_gb: round2(used_gb),
        wired_gb: round2(wired_gb),
        compressed_gb: round2(compressed_gb),
        free_gb: round2(free_gb.min(total_gb)),
        thermal_state: "nominal".to_string(),
        memory_pressure: "normal".to_string(),
    }
}

pub fn parse_macos_vm_stat(total_bytes: u64, vm_out: &str) -> MacMemoryTelemetry {
    let mut page_size: u64 = 16384;
    let mut active: u64 = 0;
    let mut wired: u64 = 0;
    let mut compressed: u64 = 0;
    let mut free: u64 = 0;
    let mut speculative: u64 = 0;

    for line in vm_out.lines() {
        if let Some(rest) = line.split("page size of ").nth(1)
            && let Some(num) = rest.split_whitespace().next()
            && let Ok(sz) = num.parse::<u64>()
        {
            page_size = sz;
        }
        let parse_val = |l: &str| -> Option<u64> {
            l.split(':')
                .nth(1)
                .map(|v| v.trim().trim_end_matches('.'))
                .and_then(|v| v.parse::<u64>().ok())
        };
        if line.starts_with("Pages active:") {
            active = parse_val(line).unwrap_or(0);
        } else if line.starts_with("Pages wired down:") {
            wired = parse_val(line).unwrap_or(0);
        } else if line.starts_with("Pages occupied by compressor:") {
            compressed = parse_val(line).unwrap_or(0);
        } else if line.starts_with("Pages free:") {
            free = parse_val(line).unwrap_or(0);
        } else if line.starts_with("Pages speculative:") {
            speculative = parse_val(line).unwrap_or(0);
        }
    }

    compute_mac_memory(
        total_bytes,
        page_size,
        active,
        wired,
        compressed,
        free,
        speculative,
    )
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vm_stat_sample_cleanly() {
        let sample = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                      Pages free:                               100000.\n\
                      Pages active:                            1000000.\n\
                      Pages speculative:                         10000.\n\
                      Pages wired down:                         500000.\n\
                      Pages occupied by compressor:             250000.\n";
        let mem = parse_macos_vm_stat(128 * 1024 * 1024 * 1024, sample);
        assert_eq!(mem.total_gb, 128.0);
        assert!(mem.wired_gb > 7.0 && mem.wired_gb < 8.0);
        assert!(mem.used_gb > 26.0 && mem.used_gb < 28.0);
        assert!(mem.free_gb > 90.0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mach_memory_sampling_is_fast_and_sane() {
        let started = Instant::now();
        let mem = sample_mac_memory_mach().expect("Mach host_statistics64 must succeed on macOS");
        let elapsed = started.elapsed();
        assert!(
            mem.total_gb >= 4.0,
            "expected >=4GB total RAM, got {:?}",
            mem
        );
        assert!(mem.used_gb > 0.0 && mem.used_gb <= mem.total_gb);
        assert!(mem.wired_gb > 0.0 && mem.wired_gb <= mem.total_gb);
        assert!(mem.free_gb >= 0.0 && mem.free_gb <= mem.total_gb);
        assert!(
            elapsed < Duration::from_millis(50),
            "Mach memory sampling should be sub-millisecond, took {:?}",
            elapsed
        );
    }

    #[tokio::test]
    async fn background_loop_does_not_spin_when_zero_subscribers() {
        use crate::config::LlmConfig;

        let dir = std::env::temp_dir().join(format!("mira-idle-spin-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let cfg = LlmConfig {
            models_root: dir.join("empty-models").to_string_lossy().into_owned(),
            hf_cache: dir.join("empty-hf").to_string_lossy().into_owned(),
            ..Default::default()
        };
        let arbiter = Arbiter::new(cfg);
        let hub = TelemetryHub::new(arbiter, ledger, false, false);
        hub.set_widget_snapshot_path(dir.join("widget-snapshot.json"));

        // A cold overview and SSE subscription should share their initial sample.
        let (first, other) = tokio::join!(hub.display_snapshot(false), hub.display_snapshot(false));
        assert_eq!(first.ts, other.ts);
        assert_eq!(hub.collection_count(), 1);

        let handle = hub.spawn_background();
        tokio::time::sleep(Duration::from_millis(3300)).await;
        assert_eq!(
            hub.collection_count(),
            1,
            "zero-subscriber background loop must not spin on 3s ticks"
        );
        // A burst of reads returns the last timestamp without blocking on the next scan.
        let previous = hub.latest_snapshot().unwrap().ts;
        let mut stream = hub.subscribe();
        for _ in 0..8 {
            assert_eq!(hub.display_snapshot(false).await.ts, previous);
        }
        assert_eq!(hub.collection_count(), 1);
        let updated = tokio::time::timeout(Duration::from_secs(2), stream.recv())
            .await
            .unwrap()
            .unwrap();
        assert_ne!(updated.ts, previous);
        assert_eq!(hub.collection_count(), 2);
        handle.abort();
        let forced = hub.display_snapshot(true).await;
        assert_ne!(forced.ts, updated.ts);
        assert_eq!(hub.display_snapshot(false).await.ts, forced.ts);
        assert_eq!(hub.collection_count(), 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn writes_widget_snapshot_atomically_with_expected_schema() {
        use crate::config::LlmConfig;
        use crate::ledger::JobRecord;

        let dir = std::env::temp_dir().join(format!("mira-widget-snap-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let now = Utc::now().to_rfc3339();
        for (id, modality, tokens) in [
            ("chat-1", "chat", Some(420)),
            ("img-1", "image", None),
            ("vid-1", "video", None),
            ("mus-1", "music", None),
            ("tts-1", "tts", None),
        ] {
            ledger
                .record_job(JobRecord {
                    id: id.to_string(),
                    modality: modality.to_string(),
                    node: "mac_local".to_string(),
                    model: "test-model".to_string(),
                    status: "succeeded".to_string(),
                    created_at: now.clone(),
                    finished_at: Some(now.clone()),
                    duration_ms: Some(1200),
                    ttft_ms: None,
                    prompt_tokens: None,
                    completion_tokens: tokens,
                    tok_per_sec: None,
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: None,
                    estimated_cu: None,
                    artifact_path: None,
                    summary: None,
                    error: None,
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await;
        }
        // Give writer thread a tiny moment to flush the async writes
        tokio::time::sleep(Duration::from_millis(40)).await;

        let arbiter = Arbiter::new(LlmConfig::default());
        let hub = TelemetryHub::new(arbiter, ledger, true, true);
        let snap = TelemetrySnapshot {
            ts: now,
            mac: MacMemoryTelemetry {
                total_gb: 128.0,
                used_gb: 36.5,
                wired_gb: 10.0,
                compressed_gb: 2.5,
                free_gb: 91.5,
                thermal_state: "nominal".to_string(),
                memory_pressure: "normal".to_string(),
            },
            models: vec![
                ModelStatusSnapshot {
                    model_id: "gemma-4-26b".to_string(),
                    port: 8100,
                    service: "splash".to_string(),
                    family: "gemma".to_string(),
                    model_dir: "/tmp/gemma".to_string(),
                    max_memory: "40G".to_string(),
                    state: ResidencyState::Loaded,
                    is_default: true,
                    pinned: true,
                    inflight: 1,
                    thermal_state: None,
                    memory_pressure: None,
                    active_requests: Some(1),
                    effective_gpu_share: Some(75),
                    format: "mlx".to_string(),
                    quantization: Some("4bit".to_string()),
                    size_bytes: None,
                    logical_size_bytes: 0,
                    exclusive_reclaimable_bytes: 0,
                    assets: Vec::new(),
                    mmproj_shared: false,
                    symlink_target: None,
                    backend_version: None,
                    supports_vision: true,
                    supports_video: false,
                    vision_status: "ready".to_string(),
                    draft_status: "missing".to_string(),
                    draft_kind: None,
                    reasoning_efforts: vec!["none".to_string(), "low".to_string()],
                    default_reasoning_effort: "none".to_string(),
                },
                ModelStatusSnapshot {
                    model_id: "qwen-stopped".to_string(),
                    port: 8101,
                    service: "splash".to_string(),
                    family: "qwen".to_string(),
                    model_dir: "/tmp/qwen".to_string(),
                    max_memory: "20G".to_string(),
                    state: ResidencyState::Stopped,
                    is_default: false,
                    pinned: false,
                    inflight: 0,
                    thermal_state: None,
                    memory_pressure: None,
                    active_requests: None,
                    effective_gpu_share: None,
                    format: "mlx".to_string(),
                    quantization: Some("4bit".to_string()),
                    size_bytes: None,
                    logical_size_bytes: 0,
                    exclusive_reclaimable_bytes: 0,
                    assets: Vec::new(),
                    mmproj_shared: false,
                    symlink_target: None,
                    backend_version: None,
                    supports_vision: true,
                    supports_video: false,
                    vision_status: "ready".to_string(),
                    draft_status: "missing".to_string(),
                    draft_kind: None,
                    reasoning_efforts: vec!["none".to_string(), "low".to_string()],
                    default_reasoning_effort: "none".to_string(),
                },
            ],
            wsl: WslGpuTelemetry::default(),
            colab: ColabTelemetry::default(),
        };

        let target = dir.join("widget-snapshot.json");
        hub.write_widget_snapshot_to(&snap, &target).unwrap();
        let raw = fs::read_to_string(&target).unwrap();
        let decoded: WidgetSnapshot = serde_json::from_str(&raw).unwrap();
        assert_eq!(decoded.mac.total_gb, 128.0);
        assert_eq!(decoded.loaded_models.len(), 1);
        assert_eq!(decoded.loaded_models[0].model_id, "gemma-4-26b");
        assert_eq!(decoded.today_jobs, 5);
        assert_eq!(decoded.today_tokens, 420);
        assert_eq!(decoded.media_counts.image, 1);
        assert_eq!(decoded.media_counts.video, 1);
        assert_eq!(decoded.media_counts.music, 1);
        assert_eq!(decoded.media_counts.voice, 1);
        assert_eq!(decoded.recent_jobs.len(), 4);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn throttles_mac_telemetry_ledger_writes_while_broadcasting_live_snapshots() {
        use crate::config::LlmConfig;

        let dir = std::env::temp_dir().join(format!("mira-telem-throttle-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(LlmConfig::default());
        let hub = TelemetryHub::new(arbiter, Arc::clone(&ledger), false, false);
        let mut rx = hub.subscribe();

        for _ in 0..3 {
            let _ = hub.collect_once().await;
            assert!(
                rx.try_recv().is_ok(),
                "every collect_once must broadcast SSE"
            );
        }
        assert!(hub.fresh_snapshot(WIDGET_REUSE_FRESHNESS).is_some());

        tokio::time::sleep(Duration::from_millis(80)).await;
        let charts = ledger.overview_charts().unwrap();
        let mac_points = charts
            .memory_series
            .iter()
            .filter(|p| p.node == "mac_local")
            .count();
        #[cfg(target_os = "macos")]
        assert_eq!(
            mac_points, 1,
            "rapid collect_once ticks within persist interval must write only 1 SQLite row"
        );
        #[cfg(not(target_os = "macos"))]
        assert_eq!(mac_points, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn throttles_wsl_telemetry_ledger_writes_while_updating_live_state() {
        use crate::config::LlmConfig;

        let dir = std::env::temp_dir().join(format!("mira-wsl-throttle-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(LlmConfig::default());
        let hub = TelemetryHub::new(arbiter, Arc::clone(&ledger), true, false);

        for vram in [1200.0, 4800.0, 9600.0] {
            hub.update_wsl(WslGpuTelemetry {
                enabled: true,
                reachable: true,
                active_job_id: Some("img-1".to_string()),
                gpu_name: Some("RTX 4070 Ti SUPER".to_string()),
                vram_used_mb: vram,
                vram_total_mb: 16376.0,
                gpu_util_pct: 80.0,
                temp_c: 62.0,
                power_w: 210.0,
                updated_at: Some(Utc::now().to_rfc3339()),
            });
        }

        // In-memory state must reflect the latest sample immediately.
        assert_eq!(hub.current_wsl().vram_used_mb, 9600.0);

        tokio::time::sleep(Duration::from_millis(80)).await;
        let charts = ledger.overview_charts().unwrap();
        let wsl_points = charts
            .memory_series
            .iter()
            .filter(|p| p.node == "wsl_cuda")
            .count();
        assert_eq!(
            wsl_points, 1,
            "rapid update_wsl calls within 20s persist interval must write only 1 SQLite row"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_node_wsl_health_tracks_ttl_and_config_invalidation() {
        use crate::config::LlmConfig;

        let dir = std::env::temp_dir().join(format!("mira-wsl-ttl-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(LlmConfig::default());
        let hub = TelemetryHub::new(arbiter, ledger, true, false);

        hub.update_wsl_for_node(
            "wsl_cuda",
            WslGpuTelemetry {
                enabled: true,
                reachable: true,
                gpu_name: Some("RTX 4070 Ti SUPER".into()),
                ..Default::default()
            },
            true,
        );
        hub.update_wsl_for_node(
            "rtx_lab",
            WslGpuTelemetry {
                enabled: true,
                reachable: false,
                ..Default::default()
            },
            false,
        );

        assert_eq!(
            hub.fresh_wsl_reachable("wsl_cuda", Duration::from_secs(45)),
            Some(true)
        );
        assert_eq!(
            hub.fresh_wsl_reachable("rtx_lab", Duration::from_secs(45)),
            Some(false)
        );
        assert_eq!(
            hub.fresh_wsl_reachable("unknown_node", Duration::from_secs(45)),
            None
        );

        // Age wsl_cuda past 45s TTL -> must expire while rtx_lab stays fresh
        hub.set_wsl_node_age_for_test("wsl_cuda", Duration::from_secs(60));
        assert_eq!(
            hub.fresh_wsl_reachable("wsl_cuda", Duration::from_secs(45)),
            None
        );
        assert_eq!(
            hub.fresh_wsl_reachable("rtx_lab", Duration::from_secs(45)),
            Some(false)
        );

        // Config mutation invalidates all cached health immediately
        hub.invalidate_node_health();
        assert_eq!(
            hub.fresh_wsl_reachable("rtx_lab", Duration::from_secs(45)),
            None
        );
        assert!(hub.current_wsl().updated_at.is_none());

        // New probe after invalidation is fresh again under the bumped config_version
        hub.record_wsl_reachability("rtx_lab", true);
        assert_eq!(
            hub.fresh_wsl_reachable("rtx_lab", Duration::from_secs(45)),
            Some(true)
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
