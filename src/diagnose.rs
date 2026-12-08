use std::path::Path;
use std::process::Command;

use serde::Serialize;

use crate::config::{MiraConfig, expand_tilde};
use crate::discovery::discover_models;

#[derive(Debug, Clone, Serialize)]
pub struct CheckItem {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiagnoseReport {
    pub config_path: String,
    pub config_status: String,
    pub bind_host: String,
    pub bind_port: u16,
    pub sqlite_version: String,
    pub discovered_models: Vec<String>,
    pub checks: Vec<CheckItem>,
}

fn binary_version(bin: &str, args: &[&str], missing_hint: Option<&str>) -> CheckItem {
    let resolved = if bin == "splash" && Path::new("/opt/homebrew/bin/splash").is_file() {
        "/opt/homebrew/bin/splash"
    } else {
        bin
    };
    match Command::new(resolved).args(args).output() {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let line = stdout
                .lines()
                .next()
                .or_else(|| stderr.lines().next())
                .unwrap_or("available")
                .trim()
                .to_string();
            CheckItem {
                name: bin.to_string(),
                ok: true,
                detail: if line.is_empty() {
                    "available".to_string()
                } else {
                    line
                },
            }
        }
        Ok(out) => CheckItem {
            name: bin.to_string(),
            ok: false,
            detail: format!("exit status {}", out.status),
        },
        Err(_) => CheckItem {
            name: bin.to_string(),
            ok: false,
            detail: missing_hint.unwrap_or("not found in PATH").to_string(),
        },
    }
}

pub fn run_diagnose(config_path: &Path, cfg: &MiraConfig) -> DiagnoseReport {
    let config_status = if config_path.exists() {
        "loaded".to_string()
    } else {
        "using defaults (run `mira init-config` to generate)".to_string()
    };

    let models_root = expand_tilde(&cfg.llm.models_root);
    let hf_cache = expand_tilde(&cfg.llm.hf_cache);
    let discovery = discover_models(&models_root, &hf_cache);
    let workers_dir = cfg.resolve_workers_dir();

    let mut checks = vec![
        binary_version(
            &cfg.llm.splash_bin,
            &["--version"],
            Some("not found — install via: brew install incoai/tap/splash"),
        ),
        binary_version(
            "uv",
            &["--version"],
            Some("not found — install via: brew install uv"),
        ),
        binary_version("ssh", &["-V"], None),
        binary_version("ffmpeg", &["-version"], None),
        CheckItem {
            name: "models_root".to_string(),
            ok: models_root.is_dir(),
            detail: models_root.display().to_string(),
        },
        CheckItem {
            name: "workers_dir".to_string(),
            ok: workers_dir.is_dir() && workers_dir.join("tts_worker.py").is_file(),
            detail: workers_dir.display().to_string(),
        },
    ];

    if cfg.voice.tts.enabled {
        let py = expand_tilde(&cfg.voice.tts.python_bin);
        checks.push(CheckItem {
            name: "tts_python".to_string(),
            ok: py.is_file(),
            detail: py.display().to_string(),
        });
    }
    if cfg.voice.asr.enabled {
        let py = expand_tilde(&cfg.voice.asr.python_bin);
        checks.push(CheckItem {
            name: "asr_python".to_string(),
            ok: py.is_file(),
            detail: py.display().to_string(),
        });
    }

    DiagnoseReport {
        config_path: config_path.display().to_string(),
        config_status,
        bind_host: cfg.server.host.clone(),
        bind_port: cfg.server.port,
        sqlite_version: rusqlite::version().to_string(),
        discovered_models: discovery.ordered_ids,
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnose_reports_bundled_sqlite() {
        let cfg = MiraConfig::default();
        let report = run_diagnose(Path::new("/nonexistent/mira.toml"), &cfg);
        assert!(!report.sqlite_version.is_empty());
        assert_eq!(report.bind_port, 8003);
        assert!(report.checks.len() >= 4);
    }

    #[test]
    fn diagnose_reports_helpful_install_hints_for_missing_binaries() {
        let mut cfg = MiraConfig::default();
        cfg.llm.splash_bin = "mira-nonexistent-splash-binary".to_string();
        cfg.llm.models_root = "/nonexistent/mira-models-root".to_string();
        cfg.llm.hf_cache = "/nonexistent/mira-hf-cache".to_string();

        let report = run_diagnose(Path::new("/nonexistent/mira.toml"), &cfg);
        let splash_check = report
            .checks
            .iter()
            .find(|c| c.name == "mira-nonexistent-splash-binary")
            .expect("splash check must be present");
        assert!(!splash_check.ok);
        assert_eq!(
            splash_check.detail,
            "not found — install via: brew install incoai/tap/splash"
        );
        assert!(report.discovered_models.is_empty());

        let uv_missing = binary_version(
            "mira-nonexistent-uv-binary",
            &["--version"],
            Some("not found — install via: brew install uv"),
        );
        assert!(!uv_missing.ok);
        assert_eq!(
            uv_missing.detail,
            "not found — install via: brew install uv"
        );
    }
}
