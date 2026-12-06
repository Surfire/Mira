use std::process::Command;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::arbiter::{Arbiter, ModelStatusSnapshot};
use crate::ledger::{Ledger, TelemetrySample};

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

pub struct TelemetryHub {
    arbiter: Arc<Arbiter>,
    ledger: Arc<Ledger>,
    wsl_state: RwLock<WslGpuTelemetry>,
    colab_state: RwLock<ColabTelemetry>,
    latest: RwLock<Option<TelemetrySnapshot>>,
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
            wsl_state: RwLock::new(wsl),
            colab_state: RwLock::new(colab),
            latest: RwLock::new(None),
            tx,
        })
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

        let mut mac = sample_mac_memory();
        mac.thermal_state = thermal_state;
        mac.memory_pressure = memory_pressure;

        let snap = TelemetrySnapshot {
            ts: Utc::now().to_rfc3339(),
            mac: mac.clone(),
            models,
            wsl: self.wsl_state.read().unwrap().clone(),
            colab: self.colab_state.read().unwrap().clone(),
        };
        *self.latest.write().unwrap() = Some(snap.clone());
        let _ = self.tx.send(snap.clone());

        if mac.total_gb > 0.0 {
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

    pub fn spawn_background(self: &Arc<Self>) {
        let hub = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(3));
            loop {
                ticker.tick().await;
                let has_subscribers = hub.tx.receiver_count() > 0;
                let has_latest = hub.latest.read().unwrap().is_some();
                if has_subscribers || !has_latest {
                    let _ = hub.collect_once().await;
                }
            }
        });
    }
}

pub fn sample_mac_memory() -> MacMemoryTelemetry {
    #[cfg(target_os = "macos")]
    {
        let total_bytes: u64 = Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);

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
}
