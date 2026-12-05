use std::path::Path;
use std::process::Command;

use serde::Serialize;

use crate::config::{MiraConfig, expand_tilde};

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
    pub checks: Vec<CheckItem>,
}

fn binary_version(bin: &str, args: &[&str]) -> CheckItem {
    match Command::new(bin).args(args).output() {
        Ok(out) if out.status.success() => {
            let line = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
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
            detail: "not found in PATH".to_string(),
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
    let checks = vec![
        binary_version("splash", &["--version"]),
        binary_version("uv", &["--version"]),
        binary_version("ssh", &["-V"]),
        CheckItem {
            name: "models_root".to_string(),
            ok: models_root.is_dir(),
            detail: models_root.display().to_string(),
        },
    ];

    DiagnoseReport {
        config_path: config_path.display().to_string(),
        config_status,
        bind_host: cfg.server.host.clone(),
        bind_port: cfg.server.port,
        sqlite_version: rusqlite::version().to_string(),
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
        assert_eq!(report.checks.len(), 4);
    }
}
