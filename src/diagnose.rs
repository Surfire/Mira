use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result};
use serde::Serialize;
use uuid::Uuid;

use crate::config::{
    MiraConfig, NodeConfig, expand_tilde, generate_local_api_key, render_init_config,
};
use crate::discovery::discover_models;
use crate::workers_embed::{EMBEDDED_WORKERS, ensure_embedded_workers};

pub const SEVERITY_OK: &str = "ok";
pub const SEVERITY_WARN: &str = "warn";
pub const SEVERITY_CRITICAL: &str = "critical";

#[derive(Debug, Clone, Serialize)]
pub struct CheckItem {
    pub name: String,
    pub ok: bool,
    pub severity: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FixAction {
    pub name: String,
    pub applied: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Copy)]
pub struct DiagnoseOptions {
    pub probe_daemon: bool,
    pub probe_network: bool,
    pub network_timeout: Duration,
}

impl Default for DiagnoseOptions {
    fn default() -> Self {
        Self {
            probe_daemon: true,
            probe_network: true,
            network_timeout: Duration::from_millis(2000),
        }
    }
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
    pub fixes_applied: Vec<FixAction>,
    pub has_critical_failures: bool,
}

impl CheckItem {
    fn ok(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ok: true,
            severity: SEVERITY_OK.to_string(),
            detail: detail.into(),
        }
    }

    fn warn(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ok: false,
            severity: SEVERITY_WARN.to_string(),
            detail: detail.into(),
        }
    }

    fn critical(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ok: false,
            severity: SEVERITY_CRITICAL.to_string(),
            detail: detail.into(),
        }
    }
}

pub fn is_weak_api_key(key: &str) -> bool {
    let trimmed = key.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("mira")
        || trimmed.eq_ignore_ascii_case("splash")
        || trimmed.eq_ignore_ascii_case("change-me-local-token")
        || trimmed.len() < 12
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
            CheckItem::ok(
                bin,
                if line.is_empty() {
                    "available".to_string()
                } else {
                    line
                },
            )
        }
        Ok(out) => CheckItem::warn(bin, format!("exit status {}", out.status)),
        Err(_) => CheckItem::warn(bin, missing_hint.unwrap_or("not found in PATH")),
    }
}

fn check_config_file(config_path: &Path) -> (String, CheckItem) {
    if !config_path.exists() {
        return (
            "using defaults (run `mira diagnose --fix` or `mira init-config` to generate)"
                .to_string(),
            CheckItem::warn(
                "config_file",
                format!(
                    "missing at {} (run `mira diagnose --fix` to initialize)",
                    config_path.display()
                ),
            ),
        );
    }

    match fs::read_to_string(config_path) {
        Err(err) => (
            "unreadable".to_string(),
            CheckItem::critical(
                "config_file",
                format!("failed to read {}: {err}", config_path.display()),
            ),
        ),
        Ok(raw) => {
            if let Err(err) = MiraConfig::from_toml_str(&raw) {
                return (
                    "invalid TOML".to_string(),
                    CheckItem::critical(
                        "config_file",
                        format!("invalid TOML in {}: {err}", config_path.display()),
                    ),
                );
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = fs::metadata(config_path) {
                    let mode = meta.permissions().mode() & 0o777;
                    if mode & 0o077 != 0 {
                        return (
                            "loaded (broad permissions)".to_string(),
                            CheckItem::warn(
                                "config_file",
                                format!(
                                    "{} has mode {:04o}; recommend 0600 (`mira diagnose --fix`)",
                                    config_path.display(),
                                    mode
                                ),
                            ),
                        );
                    }
                    return (
                        "loaded".to_string(),
                        CheckItem::ok(
                            "config_file",
                            format!("{} (mode {:04o})", config_path.display(), mode),
                        ),
                    );
                }
            }
            (
                "loaded".to_string(),
                CheckItem::ok("config_file", config_path.display().to_string()),
            )
        }
    }
}

fn check_api_key(cfg: &MiraConfig) -> CheckItem {
    if is_weak_api_key(&cfg.server.api_key) {
        CheckItem::warn(
            "api_key",
            "weak or default API key detected — rotate in mira.toml or run `mira init-config`",
        )
    } else {
        CheckItem::ok(
            "api_key",
            format!("configured (length {})", cfg.server.api_key.trim().len()),
        )
    }
}

fn check_storage_dirs(cfg: &MiraConfig) -> CheckItem {
    let required = [
        ("data_dir", expand_tilde(&cfg.storage.data_dir)),
        ("outputs_dir", expand_tilde(&cfg.storage.outputs_dir)),
        ("voices_dir", expand_tilde(&cfg.storage.voices_dir)),
    ];
    let missing: Vec<String> = required
        .iter()
        .filter(|(_, p)| !p.is_dir())
        .map(|(label, p)| format!("{label}={}", p.display()))
        .collect();
    if missing.is_empty() {
        CheckItem::ok(
            "storage_dirs",
            expand_tilde(&cfg.storage.data_dir).display().to_string(),
        )
    } else {
        CheckItem::critical(
            "storage_dirs",
            format!(
                "missing directories: {} (run `mira diagnose --fix`)",
                missing.join(", ")
            ),
        )
    }
}

fn check_workers_dir(cfg: &MiraConfig) -> CheckItem {
    let workers_dir = cfg.resolve_workers_dir();
    if !workers_dir.is_dir() {
        return CheckItem::critical(
            "workers_dir",
            format!(
                "missing workers directory {} (run `mira diagnose --fix`)",
                workers_dir.display()
            ),
        );
    }
    let missing: Vec<&str> = EMBEDDED_WORKERS
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| !workers_dir.join(name).is_file())
        .collect();
    if missing.is_empty() {
        CheckItem::ok(
            "workers_dir",
            format!(
                "{} ({} workers verified)",
                workers_dir.display(),
                EMBEDDED_WORKERS.len()
            ),
        )
    } else {
        CheckItem::critical(
            "workers_dir",
            format!(
                "{} missing scripts: {} (run `mira diagnose --fix`)",
                workers_dir.display(),
                missing.join(", ")
            ),
        )
    }
}

/// Safely self-heal missing config (0600 + generated `mira-<24hex>` key),
/// overly broad config permissions, missing storage dirs, and embedded Python workers.
pub fn apply_diagnose_fixes(
    config_path: &Path,
    initial_cfg: &MiraConfig,
) -> Result<(MiraConfig, Vec<FixAction>)> {
    let mut actions = Vec::new();

    if !config_path.exists() {
        if let Some(parent) = config_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create config dir {}", parent.display()))?;
        }
        let api_key = generate_local_api_key();
        let content = render_init_config(&api_key);
        let file_name = config_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mira.toml");
        let tmp_path = config_path.with_file_name(format!(
            ".{file_name}.tmp.{}.{}",
            std::process::id(),
            &Uuid::new_v4().simple().to_string()[..8]
        ));

        let write_res = (|| -> Result<()> {
            let mut file = fs::File::create(&tmp_path)
                .with_context(|| format!("failed to create {}", tmp_path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(fs::Permissions::from_mode(0o600))
                    .with_context(|| format!("failed to chmod 0600 {}", tmp_path.display()))?;
            }
            file.write_all(content.as_bytes())
                .context("failed to write starter mira.toml")?;
            file.sync_all()
                .context("failed to sync starter mira.toml")?;
            drop(file);
            fs::rename(&tmp_path, config_path).with_context(|| {
                format!(
                    "failed to move {} -> {}",
                    tmp_path.display(),
                    config_path.display()
                )
            })?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_res?;

        actions.push(FixAction {
            name: "config_file".to_string(),
            applied: true,
            detail: format!(
                "initialized {} with generated local API key (mode 0600)",
                config_path.display()
            ),
        });
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(config_path) {
                let mode = meta.permissions().mode() & 0o777;
                if mode & 0o077 != 0 {
                    fs::set_permissions(config_path, fs::Permissions::from_mode(0o600))
                        .with_context(|| {
                            format!("failed to chmod 0600 {}", config_path.display())
                        })?;
                    actions.push(FixAction {
                        name: "config_permissions".to_string(),
                        applied: true,
                        detail: format!(
                            "tightened {} permissions from {:04o} to 0600",
                            config_path.display(),
                            mode
                        ),
                    });
                }
            }
        }
    }

    let cfg = if config_path.exists() {
        MiraConfig::load_or_default(config_path).unwrap_or_else(|_| initial_cfg.clone())
    } else {
        initial_cfg.clone()
    };

    let mut created_dirs = Vec::new();
    for raw in [
        &cfg.storage.data_dir,
        &cfg.storage.outputs_dir,
        &cfg.storage.voices_dir,
    ] {
        let p = expand_tilde(raw);
        if !p.is_dir() {
            fs::create_dir_all(&p)
                .with_context(|| format!("failed to create storage dir {}", p.display()))?;
            created_dirs.push(p.display().to_string());
        }
    }
    if let Some(parent) = expand_tilde(&cfg.storage.ledger_db).parent()
        && !parent.as_os_str().is_empty()
        && !parent.is_dir()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create ledger dir {}", parent.display()))?;
        created_dirs.push(parent.display().to_string());
    }
    if !created_dirs.is_empty() {
        actions.push(FixAction {
            name: "storage_dirs".to_string(),
            applied: true,
            detail: format!("created {}", created_dirs.join(", ")),
        });
    }

    let workers_target = expand_tilde(&cfg.storage.data_dir).join("workers");
    ensure_embedded_workers(&workers_target)?;
    actions.push(FixAction {
        name: "workers_dir".to_string(),
        applied: true,
        detail: format!(
            "materialized {} embedded workers in {}",
            EMBEDDED_WORKERS.len(),
            workers_target.display()
        ),
    });

    Ok((cfg, actions))
}

async fn probe_daemon_health(cfg: &MiraConfig, timeout: Duration) -> CheckItem {
    let url = format!("http://{}:{}/health", cfg.server.host, cfg.server.port);
    let client = match reqwest::Client::builder().no_proxy().build() {
        Ok(c) => c,
        Err(err) => return CheckItem::warn("daemon", format!("http client error: {err}")),
    };
    match client.get(&url).timeout(timeout).send().await {
        Ok(resp) if resp.status().is_success() => {
            let status = resp.status();
            let detail = match resp.json::<serde_json::Value>().await {
                Ok(v) => {
                    let loaded = v.get("loaded_models").and_then(|x| x.as_u64()).or_else(|| {
                        v.get("models").and_then(|x| {
                            x.as_object()
                                .map(|m| m.len() as u64)
                                .or_else(|| x.as_array().map(|a| a.len() as u64))
                        })
                    });
                    match loaded {
                        Some(n) => format!("reachable at {url} ({status}, models={n})"),
                        None => format!("reachable at {url} ({status})"),
                    }
                }
                Err(_) => format!("reachable at {url} ({status})"),
            };
            CheckItem::ok("daemon", detail)
        }
        Ok(resp) => CheckItem::warn(
            "daemon",
            format!("unhealthy response from {url} (HTTP {})", resp.status()),
        ),
        Err(_) => CheckItem::warn(
            "daemon",
            format!("unreachable at {url} (start with `mira serve` or `mira daemon install`)"),
        ),
    }
}

async fn probe_remote_node(id: &str, node: &NodeConfig, timeout: Duration) -> CheckItem {
    let name = format!("node:{id}");
    let kind = crate::nodes::canonical_node_kind(&node.kind).unwrap_or(node.kind.as_str());
    match kind {
        crate::nodes::KIND_COLAB_GATE => {
            let Some(base) = node
                .base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return CheckItem::warn(name, "enabled colab_gate missing base_url");
            };
            let url = format!("{}/_gate/status", base.trim_end_matches('/'));
            let client = match reqwest::Client::builder().no_proxy().build() {
                Ok(c) => c,
                Err(err) => return CheckItem::warn(name, format!("client error: {err}")),
            };
            match client.get(&url).timeout(timeout).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let state = resp
                        .json::<serde_json::Value>()
                        .await
                        .ok()
                        .and_then(|v| {
                            v.get("state")
                                .and_then(|s| s.as_str())
                                .map(ToString::to_string)
                        })
                        .unwrap_or_else(|| "reachable".to_string());
                    CheckItem::ok(name, format!("colab_gate {base} (state={state})"))
                }
                Ok(resp) => {
                    CheckItem::warn(name, format!("colab_gate {base} HTTP {}", resp.status()))
                }
                Err(_) => CheckItem::warn(name, format!("colab_gate unreachable at {base}")),
            }
        }
        crate::nodes::KIND_REMOTE_SSH => {
            let Some(raw_host) = node
                .ssh_host
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return CheckItem::warn(name, "enabled remote_ssh missing ssh_host");
            };
            let host = match crate::nodes::validate_ssh_host(raw_host) {
                Ok(h) => h,
                Err(err) => {
                    return CheckItem::warn(name, format!("invalid ssh_host '{raw_host}': {err}"));
                }
            };
            let secs = timeout.as_secs().max(1).to_string();
            let fut = tokio::process::Command::new("ssh")
                .args([
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    &format!("ConnectTimeout={secs}"),
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    "--",
                    &host,
                    "true",
                ])
                .output();
            match tokio::time::timeout(timeout + Duration::from_millis(500), fut).await {
                Ok(Ok(out)) if out.status.success() => {
                    CheckItem::ok(name, format!("ssh reachable ({host})"))
                }
                Ok(Ok(out)) => CheckItem::warn(
                    name,
                    format!("ssh probe failed for {host} (exit {})", out.status),
                ),
                Ok(Err(err)) => CheckItem::warn(name, format!("ssh error for {host}: {err}")),
                Err(_) => CheckItem::warn(name, format!("ssh probe timed out for {host}")),
            }
        }
        other => CheckItem::ok(name, format!("configured ({other})")),
    }
}

fn collect_static_checks(
    config_path: &Path,
    cfg: &MiraConfig,
) -> (String, Vec<String>, Vec<CheckItem>) {
    let (config_status, config_check) = check_config_file(config_path);
    let models_root = expand_tilde(&cfg.llm.models_root);
    let hf_cache = expand_tilde(&cfg.llm.hf_cache);
    let discovery = discover_models(&models_root, &hf_cache);

    let mut checks = vec![
        config_check,
        check_api_key(cfg),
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
        if models_root.is_dir() {
            CheckItem::ok("models_root", models_root.display().to_string())
        } else {
            CheckItem::warn("models_root", models_root.display().to_string())
        },
        check_storage_dirs(cfg),
        check_workers_dir(cfg),
    ];

    if cfg.voice.tts.enabled {
        let py = expand_tilde(&cfg.voice.tts.python_bin);
        checks.push(if py.is_file() {
            CheckItem::ok("tts_python", py.display().to_string())
        } else {
            CheckItem::critical("tts_python", format!("missing {}", py.display()))
        });
    }
    if cfg.voice.asr.enabled {
        let py = expand_tilde(&cfg.voice.asr.python_bin);
        checks.push(if py.is_file() {
            CheckItem::ok("asr_python", py.display().to_string())
        } else {
            CheckItem::critical("asr_python", format!("missing {}", py.display()))
        });
    }

    (config_status, discovery.ordered_ids, checks)
}

/// Synchronous baseline diagnostics (offline static checks without remote network probes).
pub fn run_diagnose(config_path: &Path, cfg: &MiraConfig) -> DiagnoseReport {
    let (config_status, discovered_models, checks) = collect_static_checks(config_path, cfg);
    let has_critical_failures = checks
        .iter()
        .any(|c| !c.ok && c.severity == SEVERITY_CRITICAL);

    DiagnoseReport {
        config_path: config_path.display().to_string(),
        config_status,
        bind_host: cfg.server.host.clone(),
        bind_port: cfg.server.port,
        sqlite_version: rusqlite::version().to_string(),
        discovered_models,
        checks,
        fixes_applied: Vec::new(),
        has_critical_failures,
    }
}

/// Full asynchronous diagnostics probing daemon `/health` and enabled remote nodes concurrently.
pub async fn run_diagnose_async(
    config_path: &Path,
    cfg: &MiraConfig,
    opts: DiagnoseOptions,
    fixes_applied: Vec<FixAction>,
) -> DiagnoseReport {
    let (config_status, discovered_models, mut checks) = collect_static_checks(config_path, cfg);

    if opts.probe_daemon {
        checks.push(probe_daemon_health(cfg, opts.network_timeout).await);
    }

    if opts.probe_network {
        let mut handles = Vec::new();
        for (id, node) in &cfg.nodes {
            if !node.enabled {
                continue;
            }
            let id_owned = id.clone();
            let node_owned = node.clone();
            let timeout = opts.network_timeout;
            handles.push(tokio::spawn(async move {
                probe_remote_node(&id_owned, &node_owned, timeout).await
            }));
        }
        for handle in handles {
            if let Ok(item) = handle.await {
                checks.push(item);
            }
        }
    }

    let has_critical_failures = checks
        .iter()
        .any(|c| !c.ok && c.severity == SEVERITY_CRITICAL);

    DiagnoseReport {
        config_path: config_path.display().to_string(),
        config_status,
        bind_host: cfg.server.host.clone(),
        bind_port: cfg.server.port,
        sqlite_version: rusqlite::version().to_string(),
        discovered_models,
        checks,
        fixes_applied,
        has_critical_failures,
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
        assert!(report.checks.len() >= 6);
    }

    #[test]
    fn diagnose_flags_weak_default_api_keys() {
        assert!(is_weak_api_key("mira"));
        assert!(is_weak_api_key("splash"));
        assert!(is_weak_api_key("change-me-local-token"));
        assert!(is_weak_api_key("short"));
        assert!(!is_weak_api_key(&generate_local_api_key()));

        let cfg = MiraConfig::default();
        let report = run_diagnose(Path::new("/nonexistent/mira.toml"), &cfg);
        let key_check = report
            .checks
            .iter()
            .find(|c| c.name == "api_key")
            .expect("api_key check must be present");
        assert!(!key_check.ok);
        assert_eq!(key_check.severity, SEVERITY_WARN);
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

    #[test]
    fn diagnose_fix_initializes_config_0600_storage_and_workers() {
        let root = std::env::temp_dir().join(format!("mira-diag-fix-{}", Uuid::new_v4()));
        let cfg_path = root.join("config").join("mira.toml");
        let data_dir = root.join("data");

        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = data_dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = data_dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = data_dir.join("voices").to_string_lossy().into_owned();
        cfg.storage.ledger_db = data_dir.join("mira.db").to_string_lossy().into_owned();

        // Before fix, missing storage dirs are flagged as critical.
        let before = run_diagnose(&cfg_path, &cfg);
        assert!(before.has_critical_failures);
        let storage_before = before
            .checks
            .iter()
            .find(|c| c.name == "storage_dirs")
            .unwrap();
        assert!(!storage_before.ok);
        assert_eq!(storage_before.severity, SEVERITY_CRITICAL);

        // Apply --fix
        let (healed_cfg, actions) =
            apply_diagnose_fixes(&cfg_path, &cfg).expect("fix should succeed");
        assert!(cfg_path.is_file(), "mira.toml must be created");
        assert!(
            actions.iter().any(|a| a.name == "config_file" && a.applied),
            "config_file fix action expected"
        );
        assert!(
            actions.iter().any(|a| a.name == "workers_dir" && a.applied),
            "workers_dir fix action expected"
        );
        assert!(healed_cfg.server.api_key.starts_with("mira-"));
        assert!(!is_weak_api_key(&healed_cfg.server.api_key));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "mira.toml must have mode 0600");
        }

        // Update healed_cfg storage paths to temp root and materialize storage there too
        let mut isolated = healed_cfg;
        isolated.storage.data_dir = data_dir.to_string_lossy().into_owned();
        isolated.storage.outputs_dir = data_dir.join("outputs").to_string_lossy().into_owned();
        isolated.storage.voices_dir = data_dir.join("voices").to_string_lossy().into_owned();
        isolated.storage.ledger_db = data_dir.join("mira.db").to_string_lossy().into_owned();
        isolated.ensure_storage_dirs().unwrap();

        let after = run_diagnose(&cfg_path, &isolated);
        assert!(
            !after.has_critical_failures,
            "no critical failures expected after fix: {:?}",
            after.checks
        );
        let api_check = after.checks.iter().find(|c| c.name == "api_key").unwrap();
        assert!(api_check.ok);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn diagnose_fix_tightens_broad_config_permissions_without_overwriting() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("mira-diag-perm-{}", Uuid::new_v4()));
        let cfg_path = root.join("mira.toml");
        let data_dir = root.join("data");
        fs::create_dir_all(&root).unwrap();

        let key = generate_local_api_key();
        let custom_toml = format!(
            "[server]\nhost = \"127.0.0.1\"\nport = 8099\napi_key = \"{key}\"\n\n[storage]\ndata_dir = \"{}\"\noutputs_dir = \"{}\"\nvoices_dir = \"{}\"\nledger_db = \"{}\"\n",
            data_dir.display(),
            data_dir.join("outputs").display(),
            data_dir.join("voices").display(),
            data_dir.join("mira.db").display(),
        );
        fs::write(&cfg_path, &custom_toml).unwrap();
        fs::set_permissions(&cfg_path, fs::Permissions::from_mode(0o644)).unwrap();

        let initial = MiraConfig::load_or_default(&cfg_path).unwrap();
        let before = run_diagnose(&cfg_path, &initial);
        let cfg_check_before = before
            .checks
            .iter()
            .find(|c| c.name == "config_file")
            .unwrap();
        assert!(!cfg_check_before.ok);
        assert!(cfg_check_before.detail.contains("0644"));

        let (healed, actions) = apply_diagnose_fixes(&cfg_path, &initial).unwrap();
        assert_eq!(
            healed.server.port, 8099,
            "existing config must not be overwritten"
        );
        assert!(
            actions
                .iter()
                .any(|a| a.name == "config_permissions" && a.applied)
        );
        let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert!(data_dir.join("workers").join("tts_worker.py").is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn diagnose_async_probes_live_daemon_health() {
        use axum::{Json, Router, routing::get};

        let app = Router::new().route(
            "/health",
            get(|| async { Json(serde_json::json!({ "status": "ok", "loaded_models": 1 })) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = MiraConfig::default();
        cfg.server.host = "127.0.0.1".to_string();
        cfg.server.port = addr.port();

        let report = run_diagnose_async(
            Path::new("/nonexistent/mira.toml"),
            &cfg,
            DiagnoseOptions {
                probe_daemon: true,
                probe_network: false,
                network_timeout: Duration::from_secs(2),
            },
            Vec::new(),
        )
        .await;

        let daemon_check = report
            .checks
            .iter()
            .find(|c| c.name == "daemon")
            .expect("daemon check must be present");
        assert!(daemon_check.ok, "daemon check failed: {:?}", daemon_check);
        assert!(daemon_check.detail.contains("models=1"));

        server.abort();
    }

    #[tokio::test]
    async fn diagnose_counts_health_models_map_and_probes_canonicalized_remote_nodes() {
        use axum::{Json, Router, routing::get};

        let app = Router::new()
            .route(
                "/health",
                get(|| async {
                    Json(serde_json::json!({
                        "status": "ok",
                        "models": {
                            "qwen-3": "loaded",
                            "gemma-4": "stopped"
                        }
                    }))
                }),
            )
            .route(
                "/_gate/status",
                get(|| async { Json(serde_json::json!({ "state": "sleeping" })) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = MiraConfig::default();
        cfg.server.host = "127.0.0.1".to_string();
        cfg.server.port = addr.port();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: "colab-gate".to_string(),
                base_url: Some(format!("http://{addr}")),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "bad_ssh".to_string(),
            NodeConfig {
                enabled: true,
                kind: "ssh-ephemeral-cuda".to_string(),
                ssh_host: Some("-oProxyCommand=id".to_string()),
                ..Default::default()
            },
        );

        let report = run_diagnose_async(
            Path::new("/nonexistent/mira.toml"),
            &cfg,
            DiagnoseOptions {
                probe_daemon: true,
                probe_network: true,
                network_timeout: Duration::from_secs(2),
            },
            Vec::new(),
        )
        .await;

        let daemon_check = report.checks.iter().find(|c| c.name == "daemon").unwrap();
        assert!(daemon_check.ok);
        assert!(
            daemon_check.detail.contains("models=2"),
            "expected JSON map models=2, got: {}",
            daemon_check.detail
        );

        let colab_check = report
            .checks
            .iter()
            .find(|c| c.name == "node:colab")
            .unwrap();
        assert!(colab_check.ok, "colab-gate alias must be probed");
        assert!(
            colab_check.detail.contains("state=sleeping"),
            "got: {}",
            colab_check.detail
        );

        let ssh_check = report
            .checks
            .iter()
            .find(|c| c.name == "node:bad_ssh")
            .unwrap();
        assert!(
            !ssh_check.ok,
            "ssh-ephemeral-cuda with option-injection host must warn"
        );
        assert!(
            ssh_check.detail.contains("invalid ssh_host"),
            "got: {}",
            ssh_check.detail
        );

        server.abort();
    }
}
