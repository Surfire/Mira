use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(any(target_os = "macos", test))]
use std::path::Path;
use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Subcommand;
#[cfg(target_os = "macos")]
use mira::config::default_config_path;
use mira::config::expand_tilde;
#[cfg(target_os = "macos")]
use uuid::Uuid;

use super::client::{CliContext, CliError};

pub const LAUNCH_AGENT_LABEL: &str = "local.mira.gateway";

#[derive(Subcommand, Debug)]
pub enum DaemonAction {
    /// Install and start the macOS LaunchAgent (`~/Library/LaunchAgents/local.mira.gateway.plist`)
    Install {
        /// Optional explicit path to the `mira` binary (auto-detected by default)
        #[arg(long)]
        bin: Option<PathBuf>,
    },
    /// Stop and remove the macOS LaunchAgent
    Uninstall,
    /// Show LaunchAgent registration state, PID, and live `/health` status
    Status,
    /// Show or follow daemon logs (`~/.local/share/mira/mira.log`)
    Logs {
        /// Number of trailing lines to print
        #[arg(long, short = 'n', default_value_t = 80)]
        lines: usize,
        /// Follow appended log output until interrupted
        #[arg(long, short = 'f')]
        follow: bool,
    },
}

pub fn default_plist_path() -> PathBuf {
    expand_tilde(&format!(
        "~/Library/LaunchAgents/{LAUNCH_AGENT_LABEL}.plist"
    ))
}

pub fn default_log_path(ctx: &CliContext) -> PathBuf {
    if let Ok(cfg) = ctx.load_config() {
        expand_tilde(&cfg.storage.data_dir).join("mira.log")
    } else {
        expand_tilde("~/.local/share/mira/mira.log")
    }
}

#[cfg(target_os = "macos")]
pub fn resolve_mira_binary(override_bin: Option<&Path>) -> Result<PathBuf> {
    if let Some(explicit) = override_bin {
        if !explicit.is_file() {
            return Err(CliError::Usage(format!(
                "specified --bin does not exist: {}",
                explicit.display()
            ))
            .into());
        }
        return Ok(fs::canonicalize(explicit).unwrap_or_else(|_| explicit.to_path_buf()));
    }

    if let Ok(exe) = std::env::current_exe() {
        let canonical = fs::canonicalize(&exe).unwrap_or(exe);
        let looks_like_test_bin = canonical
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some("deps");
        if !looks_like_test_bin && canonical.is_file() {
            return Ok(canonical);
        }
    }

    let candidates = [
        expand_tilde("~/.local/bin/mira"),
        expand_tilde("~/.cargo/bin/mira"),
        PathBuf::from("/opt/homebrew/bin/mira"),
        PathBuf::from("/usr/local/bin/mira"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }

    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let full = dir.join("mira");
            if full.is_file() {
                return Ok(full);
            }
        }
    }

    Err(CliError::General(
        "could not locate `mira` executable; pass `--bin /path/to/mira`".to_string(),
    )
    .into())
}

#[cfg(any(target_os = "macos", test))]
fn xml_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[cfg(target_os = "macos")]
pub fn build_launchd_path_env() -> String {
    let entries = [
        expand_tilde("~/.local/bin").display().to_string(),
        expand_tilde("~/.cargo/bin").display().to_string(),
        "/opt/homebrew/bin".to_string(),
        "/usr/local/bin".to_string(),
        "/usr/bin".to_string(),
        "/bin".to_string(),
        "/usr/sbin".to_string(),
        "/sbin".to_string(),
    ];
    entries.join(":")
}

#[cfg(any(target_os = "macos", test))]
pub fn render_launch_agent_plist(
    label: &str,
    bin_path: &Path,
    config_path: Option<&Path>,
    log_path: &Path,
    path_env: &str,
) -> String {
    let mut args = vec![bin_path.display().to_string(), "serve".to_string()];
    if let Some(cfg) = config_path {
        args.push("--config".to_string());
        args.push(cfg.display().to_string());
    }
    let args_xml: String = args
        .iter()
        .map(|a| format!("        <string>{}</string>\n", xml_escape(a)))
        .collect();
    let log_escaped = xml_escape(&log_path.display().to_string());

    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
{args_xml}    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_escaped}</string>
    <key>StandardErrorPath</key>
    <string>{log_escaped}</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>{path_env}</string>
    </dict>
</dict>
</plist>
"#,
        label = xml_escape(label),
        args_xml = args_xml,
        log_escaped = log_escaped,
        path_env = xml_escape(path_env),
    )
}

#[cfg(target_os = "macos")]
fn current_gui_domain() -> String {
    let uid = unsafe { libc::geteuid() };
    format!("gui/{uid}")
}

#[cfg(any(target_os = "macos", test))]
fn parse_launchctl_service_status(stdout: &str) -> (Option<u32>, String) {
    let mut depth = 0;
    let mut pid = None;
    let mut state = "loaded".to_string();
    for line in stdout.lines().map(str::trim) {
        if line == "}" {
            depth -= 1;
        } else if let Some((key, value)) = line.split_once('=') {
            let value = value.trim();
            if value == "{" {
                depth += 1;
            } else if depth == 1 {
                match key.trim() {
                    "pid" => pid = value.parse().ok(),
                    "state" => state = value.to_string(),
                    _ => {}
                }
            }
        }
    }
    (pid, state)
}

#[cfg(target_os = "macos")]
fn launchctl_status(label: &str) -> (bool, Option<u32>, String) {
    let target = format!("{}/{label}", current_gui_domain());
    match Command::new("/bin/launchctl")
        .args(["print", &target])
        .output()
    {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let (pid, state) = parse_launchctl_service_status(&stdout);
            (true, pid, state)
        }
        _ => (false, None, "not loaded".to_string()),
    }
}

#[cfg(not(target_os = "macos"))]
fn launchctl_status(_label: &str) -> (bool, Option<u32>, String) {
    (false, None, "unsupported platform (macOS only)".to_string())
}

#[cfg(target_os = "macos")]
fn write_atomic(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("daemon.plist");
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    let res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

pub fn tail_lines_from_str(content: &str, max_lines: usize) -> Vec<String> {
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(max_lines);
    all[start..].iter().map(|s| (*s).to_string()).collect()
}

pub async fn run_daemon(ctx: &CliContext, action: DaemonAction) -> Result<()> {
    match action {
        DaemonAction::Install { bin } => {
            #[cfg(not(target_os = "macos"))]
            {
                let _ = bin;
                return Err(CliError::Usage(
                    "`mira daemon install` manages macOS LaunchAgents and is only supported on macOS"
                        .to_string(),
                )
                .into());
            }

            #[cfg(target_os = "macos")]
            {
                let bin_path = resolve_mira_binary(bin.as_deref())?;
                let plist_path = default_plist_path();
                let log_path = default_log_path(ctx);
                if let Some(log_parent) = log_path.parent() {
                    fs::create_dir_all(log_parent)?;
                }
                let custom_cfg = if ctx.config_path != default_config_path() {
                    Some(ctx.config_path.as_path())
                } else {
                    None
                };
                let plist_xml = render_launch_agent_plist(
                    LAUNCH_AGENT_LABEL,
                    &bin_path,
                    custom_cfg,
                    &log_path,
                    &build_launchd_path_env(),
                );
                write_atomic(&plist_path, &plist_xml).with_context(|| {
                    format!("failed to write LaunchAgent plist {}", plist_path.display())
                })?;

                let domain = current_gui_domain();
                let service_target = format!("{domain}/{LAUNCH_AGENT_LABEL}");
                // Best-effort bootout if already loaded so bootstrap succeeds cleanly.
                let _ = Command::new("/bin/launchctl")
                    .args(["bootout", &service_target])
                    .output();

                // RunAtLoad starts the service during bootstrap. A forced kickstart would kill it.
                let boot = Command::new("/bin/launchctl")
                    .args(["bootstrap", &domain, &plist_path.to_string_lossy()])
                    .output()
                    .context("failed to execute launchctl bootstrap")?;
                if !boot.status.success() {
                    let stderr = String::from_utf8_lossy(&boot.stderr).trim().to_string();
                    return Err(CliError::General(format!(
                        "launchctl bootstrap failed ({}): {}",
                        boot.status, stderr
                    ))
                    .into());
                }

                let payload = serde_json::json!({
                    "installed": true,
                    "label": LAUNCH_AGENT_LABEL,
                    "plist_path": plist_path.display().to_string(),
                    "binary": bin_path.display().to_string(),
                    "log_path": log_path.display().to_string(),
                });
                if ctx.json {
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    println!("Installed and started Mira LaunchAgent ({LAUNCH_AGENT_LABEL})");
                    println!("  Plist:  {}", plist_path.display());
                    println!("  Binary: {}", bin_path.display());
                    println!("  Logs:   {}", log_path.display());
                }
            }
        }
        DaemonAction::Uninstall => {
            #[cfg(not(target_os = "macos"))]
            {
                return Err(CliError::Usage(
                    "`mira daemon uninstall` is only supported on macOS".to_string(),
                )
                .into());
            }

            #[cfg(target_os = "macos")]
            {
                let plist_path = default_plist_path();
                let service_target = format!("{}/{LAUNCH_AGENT_LABEL}", current_gui_domain());
                let bootout = Command::new("/bin/launchctl")
                    .args(["bootout", &service_target])
                    .output();
                let unloaded = bootout.as_ref().is_ok_and(|o| o.status.success());
                let removed_plist = if plist_path.exists() {
                    fs::remove_file(&plist_path)
                        .with_context(|| format!("failed to remove {}", plist_path.display()))?;
                    true
                } else {
                    false
                };

                let payload = serde_json::json!({
                    "uninstalled": true,
                    "label": LAUNCH_AGENT_LABEL,
                    "unloaded": unloaded,
                    "removed_plist": removed_plist,
                    "plist_path": plist_path.display().to_string(),
                });
                if ctx.json {
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    println!(
                        "Uninstalled Mira LaunchAgent ({LAUNCH_AGENT_LABEL}): unloaded={unloaded}, removed_plist={removed_plist}"
                    );
                }
            }
        }
        DaemonAction::Status => {
            let plist_path = default_plist_path();
            let log_path = default_log_path(ctx);
            let plist_installed = plist_path.is_file();
            let (loaded, pid, launchd_state) = launchctl_status(LAUNCH_AGENT_LABEL);

            let cfg = ctx.load_config()?;
            let health_url = format!("http://{}:{}/health", cfg.server.host, cfg.server.port);
            let client = reqwest::Client::builder().no_proxy().build()?;
            let health_ok = client
                .get(&health_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success());

            let payload = serde_json::json!({
                "label": LAUNCH_AGENT_LABEL,
                "plist_path": plist_path.display().to_string(),
                "plist_installed": plist_installed,
                "launchd_loaded": loaded,
                "launchd_state": launchd_state,
                "pid": pid,
                "health_url": health_url,
                "healthy": health_ok,
                "log_path": log_path.display().to_string(),
            });
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("Mira Daemon ({LAUNCH_AGENT_LABEL})");
                println!(
                    "  LaunchAgent: installed={} loaded={} state={} pid={}",
                    plist_installed,
                    loaded,
                    launchd_state,
                    pid.map(|p| p.to_string()).unwrap_or_else(|| "-".into())
                );
                println!(
                    "  Gateway:     {} ({})",
                    health_url,
                    if health_ok { "healthy" } else { "unreachable" }
                );
                println!("  Plist:       {}", plist_path.display());
                println!("  Logs:        {}", log_path.display());
            }
        }
        DaemonAction::Logs { lines, follow } => {
            let log_path = default_log_path(ctx);
            if !log_path.is_file() {
                if ctx.json && !follow {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "log_path": log_path.display().to_string(),
                            "exists": false,
                            "lines": [],
                        }))?
                    );
                    return Ok(());
                }
                return Err(CliError::General(format!(
                    "log file does not exist yet: {}",
                    log_path.display()
                ))
                .into());
            }

            let content = fs::read_to_string(&log_path)
                .with_context(|| format!("failed to read {}", log_path.display()))?;
            let tail = tail_lines_from_str(&content, lines);

            if ctx.json && !follow {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "log_path": log_path.display().to_string(),
                        "exists": true,
                        "lines": tail,
                    }))?
                );
                return Ok(());
            }

            for line in &tail {
                println!("{line}");
            }

            if follow {
                let mut offset = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
                loop {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => break,
                        _ = tokio::time::sleep(Duration::from_millis(250)) => {
                            if let Ok(mut file) = fs::File::open(&log_path) {
                                let len = file.metadata().map(|m| m.len()).unwrap_or(0);
                                if len < offset {
                                    offset = 0; // log rotated/truncated
                                }
                                if len > offset && file.seek(SeekFrom::Start(offset)).is_ok() {
                                    let mut buf = Vec::new();
                                    if file.read_to_end(&mut buf).is_ok() && !buf.is_empty() {
                                        offset += buf.len() as u64;
                                        print!("{}", String::from_utf8_lossy(&buf));
                                        let _ = std::io::stdout().flush();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_valid_launch_agent_plist_with_keepalive_and_escaped_paths() {
        let plist = render_launch_agent_plist(
            LAUNCH_AGENT_LABEL,
            Path::new("/opt/homebrew/bin/mira"),
            Some(Path::new("/tmp/a&b/mira.toml")),
            Path::new("/tmp/mira/mira.log"),
            "/opt/homebrew/bin:/usr/bin:/bin",
        );
        assert!(plist.contains("<string>local.mira.gateway</string>"));
        assert!(plist.contains("<string>/opt/homebrew/bin/mira</string>"));
        assert!(plist.contains("<string>serve</string>"));
        assert!(plist.contains("<string>--config</string>"));
        assert!(plist.contains("<string>/tmp/a&amp;b/mira.toml</string>"));
        assert!(plist.contains("<key>RunAtLoad</key>\n    <true/>"));
        assert!(plist.contains("<key>KeepAlive</key>\n    <true/>"));
        assert!(
            plist.contains("<key>StandardOutPath</key>\n    <string>/tmp/mira/mira.log</string>")
        );
        assert!(
            plist.contains("<key>StandardErrorPath</key>\n    <string>/tmp/mira/mira.log</string>")
        );
    }

    #[test]
    fn launchctl_status_uses_service_fields_before_nested_sections() {
        let output = "gui/501/local.mira.gateway = {
	state = running
	pid = 1234
	coalition = {
		state = active
		resource = {
			pid = 5678
		}
	}
}";
        assert_eq!(
            parse_launchctl_service_status(output),
            (Some(1234), "running".to_string())
        );
    }

    #[test]
    fn launchctl_status_leaves_pid_absent_for_a_waiting_service() {
        let output = "gui/501/local.mira.gateway = {
    state	=  spawn scheduled
    coalition  =  {
        state = active
        pid = 5678
    }
}";
        assert_eq!(
            parse_launchctl_service_status(output),
            (None, "spawn scheduled".to_string())
        );
    }

    #[test]
    fn tails_last_n_lines_cleanly() {
        let sample = "line1\nline2\nline3\nline4\n";
        assert_eq!(tail_lines_from_str(sample, 2), vec!["line3", "line4"]);
        assert_eq!(tail_lines_from_str(sample, 10).len(), 4);
    }
}
