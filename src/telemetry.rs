use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

const MAC_TELEMETRY_PERSIST_INTERVAL: Duration = Duration::from_secs(20);
const WIDGET_REUSE_FRESHNESS: Duration = Duration::from_secs(3);

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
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
    colab_state: RwLock<ColabTelemetry>,
    latest: RwLock<Option<TelemetrySnapshot>>,
    last_collected: RwLock<Option<Instant>>,
    last_mac_persisted: RwLock<Option<Instant>>,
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
            colab_state: RwLock::new(colab),
            latest: RwLock::new(None),
            last_collected: RwLock::new(None),
            last_mac_persisted: RwLock::new(None),
            tx,
        })
    }

    fn should_persist_mac(&self, now: Instant) -> bool {
        let mut guard = self.last_mac_persisted.write().unwrap();
        let due = guard.is_none_or(|prev| {
            now.saturating_duration_since(prev) >= MAC_TELEMETRY_PERSIST_INTERVAL
        });
        if due {
            *guard = Some(now);
        }
        due
    }

    fn fresh_snapshot(&self, max_age: Duration) -> Option<TelemetrySnapshot> {
        let collected = (*self.last_collected.read().unwrap())?;
        if collected.elapsed() <= max_age {
            self.latest.read().unwrap().clone()
        } else {
            None
        }
    }

    pub fn set_widget_snapshot_path(&self, path: PathBuf) {
        *self.widget_snapshot_path.write().unwrap() = path;
    }

    pub fn subscribe(&self) -> broadcast::Receiver<TelemetrySnapshot> {
        self.tx.subscribe()
    }

    pub fn update_wsl(&self, snapshot: WslGpuTelemetry) {
        let sample = TelemetrySample {
            ts: Utc::now().to_rfc3339(),
            node: "wsl_cuda".to_string(),
            mem_used_mb: snapshot.vram_used_mb,
            mem_total_mb: snapshot.vram_total_mb,
            gpu_util_pct: Some(snapshot.gpu_util_pct),
            temp_c: Some(snapshot.temp_c),
            power_w: Some(snapshot.power_w),
        };
        if snapshot.vram_total_mb > 0.0 {
            self.ledger.record_telemetry_async(sample);
        }
        *self.wsl_state.write().unwrap() = snapshot;
    }

    pub fn current_wsl(&self) -> WslGpuTelemetry {
        self.wsl_state.read().unwrap().clone()
    }

    pub fn set_wsl_enabled(&self, enabled: bool) {
        let mut guard = self.wsl_state.write().unwrap();
        guard.enabled = enabled;
        if !enabled {
            guard.reachable = false;
            guard.active_job_id = None;
        }
    }

    pub fn update_colab(&self, snapshot: ColabTelemetry) {
        *self.colab_state.write().unwrap() = snapshot;
    }

    pub fn current_colab(&self) -> ColabTelemetry {
        self.colab_state.read().unwrap().clone()
    }

    pub fn set_colab_enabled(&self, enabled: bool) {
        let mut guard = self.colab_state.write().unwrap();
        guard.enabled = enabled;
        if !enabled {
            guard.state = "disabled".to_string();
        } else if guard.state == "disabled" {
            guard.state = "sleeping".to_string();
        }
    }

    pub fn latest_snapshot(&self) -> Option<TelemetrySnapshot> {
        self.latest.read().unwrap().clone()
    }

    pub async fn collect_once(&self) -> TelemetrySnapshot {
        let models = self.arbiter.model_snapshots(false).await;
        let thermal_state = models
            .iter()
            .find_map(|m| m.thermal_state.clone())
            .unwrap_or_else(|| "nominal".to_string());
        let memory_pressure = models
            .iter()
            .find_map(|m| m.memory_pressure.clone())
            .unwrap_or_else(|| "normal".to_string());

        let mut mac = tokio::task::spawn_blocking(sample_mac_memory)
            .await
            .unwrap_or_default();
        mac.thermal_state = thermal_state;
        mac.memory_pressure = memory_pressure;

        let now = Instant::now();
        let snap = TelemetrySnapshot {
            ts: Utc::now().to_rfc3339(),
            mac: mac.clone(),
            models,
            wsl: self.wsl_state.read().unwrap().clone(),
            colab: self.colab_state.read().unwrap().clone(),
        };
        *self.latest.write().unwrap() = Some(snap.clone());
        *self.last_collected.write().unwrap() = Some(now);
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
        let stats = self.ledger.widget_stats().unwrap_or_default();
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
            recent_jobs: stats.recent_jobs,
        }
    }

    pub fn write_widget_snapshot(&self, snap: &TelemetrySnapshot) -> Result<WidgetSnapshot> {
        let path = self.widget_snapshot_path.read().unwrap().clone();
        self.write_widget_snapshot_to(snap, &path)
    }

    /// Immediately collect fresh telemetry and rewrite `widget-snapshot.json` so interactive
    /// WidgetKit AppIntents never observe stale cached state after a state-changing mutation.
    pub async fn refresh_widget_snapshot_now(&self) {
        let snap = self.collect_once().await;
        let _ = self.write_widget_snapshot(&snap);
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

    pub fn spawn_background(self: &Arc<Self>) {
        let hub = Arc::clone(self);
        tokio::spawn(async move {
            let mut sse_ticker = tokio::time::interval(Duration::from_secs(3));
            let mut widget_ticker = tokio::time::interval(Duration::from_secs(5));
            let mut last_widget_write: Option<Instant> = None;
            loop {
                tokio::select! {
                    _ = sse_ticker.tick() => {
                        let has_subscribers = hub.tx.receiver_count() > 0;
                        let has_latest = hub.latest.read().unwrap().is_some();
                        if has_subscribers || !has_latest {
                            let snap = hub.collect_once().await;
                            if last_widget_write.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
                                let _ = hub.write_widget_snapshot(&snap);
                                last_widget_write = Some(Instant::now());
                            }
                        }
                    }
                    _ = widget_ticker.tick() => {
                        if last_widget_write.is_none_or(|t| t.elapsed() >= Duration::from_secs(4)) {
                            let snap = match hub.fresh_snapshot(WIDGET_REUSE_FRESHNESS) {
                                Some(fresh) => fresh,
                                None => hub.collect_once().await,
                            };
                            let _ = hub.write_widget_snapshot(&snap);
                            last_widget_write = Some(Instant::now());
                        }
                    }
                }
            }
        });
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
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

pub fn sample_mac_memory() -> MacMemoryTelemetry {
    #[cfg(target_os = "macos")]
    {
        static TOTAL_MEM_BYTES: OnceLock<u64> = OnceLock::new();
        let total_bytes: u64 = if let Some(&cached) = TOTAL_MEM_BYTES.get() {
            cached
        } else {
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
        };

        let vm_out = Command::new("/usr/bin/vm_stat")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .unwrap_or_default();

        parse_macos_vm_stat(total_bytes, &vm_out)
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

    let to_gb = |bytes: u64| -> f64 { (bytes as f64) / (1024.0 * 1024.0 * 1024.0) };
    let total_gb = to_gb(total_bytes);
    let wired_gb = to_gb(wired.saturating_mul(page_size));
    let compressed_gb = to_gb(compressed.saturating_mul(page_size));
    let active_gb = to_gb(active.saturating_mul(page_size));
    let used_gb = (active_gb + wired_gb + compressed_gb).min(total_gb);
    let free_gb = if total_gb > 0.0 {
        (total_gb - used_gb).max(to_gb((free + speculative).saturating_mul(page_size)))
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
                    pinned: true,
                    inflight: 1,
                    thermal_state: None,
                    memory_pressure: None,
                    active_requests: Some(1),
                },
                ModelStatusSnapshot {
                    model_id: "qwen-stopped".to_string(),
                    port: 8101,
                    service: "splash".to_string(),
                    family: "qwen".to_string(),
                    model_dir: "/tmp/qwen".to_string(),
                    max_memory: "20G".to_string(),
                    state: ResidencyState::Stopped,
                    pinned: false,
                    inflight: 0,
                    thermal_state: None,
                    memory_pressure: None,
                    active_requests: None,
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
}
