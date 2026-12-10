use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::config::{NodeConfig, expand_tilde};
use crate::telemetry::WslGpuTelemetry;

fn ssh_control_path() -> &'static str {
    static CTRL_PATH: OnceLock<String> = OnceLock::new();
    CTRL_PATH.get_or_init(|| {
        let ctrl_dir = expand_tilde("~/.cache/mira");
        let _ = fs::create_dir_all(&ctrl_dir);
        ctrl_dir.join("ssh-ctrl-%C").to_string_lossy().into_owned()
    })
}

/// Build standard OpenSSH CLI arguments with ControlMaster connection pooling
/// and explicit `-- <host>` option-injection protection.
pub fn ssh_base_args(host: &str, connect_timeout_secs: u64) -> Vec<String> {
    vec![
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        format!("ConnectTimeout={}", connect_timeout_secs.max(1)),
        "-o".to_string(),
        "ControlMaster=auto".to_string(),
        "-o".to_string(),
        "ControlPersist=120".to_string(),
        "-o".to_string(),
        format!("ControlPath={}", ssh_control_path()),
        "--".to_string(),
        host.to_string(),
    ]
}

pub(crate) fn ssh_command(host: &str, connect_timeout_secs: u64, remote_cmd: &str) -> Command {
    let mut cmd = Command::new("ssh");
    cmd.args(ssh_base_args(host, connect_timeout_secs));
    cmd.arg(remote_cmd);
    cmd
}

/// Stream remote artifacts directly from `ssh ... "tar -C <remote_out> -cf - ."`
/// into local `tar -C <local_out_dir> -xf -` using `tokio::io::copy` (zero full-file RAM buffering).
pub(crate) async fn stream_remote_artifacts(
    host: &str,
    remote_out: &str,
    local_out_dir: &std::path::Path,
) -> Result<()> {
    let remote_tar = format!("tar -C {} -cf - .", shell_quote(remote_out));
    let mut ssh_child = ssh_command(host, 10, &remote_tar)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn ssh artifact stream")?;

    let mut tar_child = Command::new("tar")
        .args(["-C", &local_out_dir.to_string_lossy(), "-xf", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn local tar extractor")?;

    let mut ssh_stdout = ssh_child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("missing ssh stdout pipe"))?;
    let mut tar_stdin = tar_child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("missing tar stdin pipe"))?;

    let copy_res = tokio::io::copy(&mut ssh_stdout, &mut tar_stdin).await;
    let _ = tar_stdin.shutdown().await;
    drop(tar_stdin);
    drop(ssh_stdout);

    let (ssh_out, tar_out) =
        tokio::join!(ssh_child.wait_with_output(), tar_child.wait_with_output());
    let ssh_out = ssh_out.context("ssh artifact stream wait failed")?;
    let tar_out = tar_out.context("local tar wait failed")?;

    if !ssh_out.status.success() {
        return Err(anyhow!(
            "remote tar stream failed: {}",
            String::from_utf8_lossy(&ssh_out.stderr).trim()
        ));
    }
    copy_res.context("failed streaming remote tar into local tar")?;
    if !tar_out.status.success() {
        return Err(anyhow!(
            "local tar extract failed: {}",
            String::from_utf8_lossy(&tar_out.stderr).trim()
        ));
    }
    Ok(())
}

pub(crate) fn parse_df_avail_gb(stdout: &str) -> Option<u64> {
    stdout.lines().rev().find_map(|line| {
        let digits: String = line.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            None
        } else {
            digits.parse::<u64>().ok()
        }
    })
}

pub(crate) fn nvidia_smi_expr_for(cfg: &NodeConfig) -> String {
    if let Some(custom) = &cfg.nvidia_smi_bin
        && let Ok(valid) = crate::nodes::validate_remote_path_or_bin("nvidia_smi_bin", custom)
    {
        return format!("printf '%s' {}", shell_quote(&valid));
    }
    "if [ -x /usr/lib/wsl/lib/nvidia-smi ]; then echo /usr/lib/wsl/lib/nvidia-smi; else command -v nvidia-smi; fi".to_string()
}

pub(crate) fn uv_bin_expr_for(cfg: &NodeConfig) -> String {
    if let Some(custom) = &cfg.uv_bin
        && let Ok(valid) = crate::nodes::validate_remote_path_or_bin("uv_bin", custom)
    {
        return format!("printf '%s' {}", shell_quote(&valid));
    }
    "if [ -x \"$HOME/.local/bin/uv\" ]; then echo \"$HOME/.local/bin/uv\"; else command -v uv; fi"
        .to_string()
}

pub fn shell_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "'\"'\"'"))
}

pub(crate) fn sanitize_remote_filename(raw: &str) -> Result<String> {
    let base = PathBuf::from(raw.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    if base.is_empty() || base.len() > 128 {
        return Err(anyhow!("invalid workflow input filename '{raw}'"));
    }
    if base.starts_with('.') || base.starts_with('-') {
        return Err(anyhow!(
            "workflow input filename '{raw}' must not start with '.' or '-'"
        ));
    }
    if !base
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(anyhow!(
            "workflow input filename '{raw}' contains forbidden characters"
        ));
    }
    Ok(base)
}

pub(crate) fn resolve_sandboxed_input_path(
    raw: &str,
    outputs_dir: &std::path::Path,
    voices_dir: &std::path::Path,
) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("workflow input path must not be empty"));
    }
    let candidate = expand_tilde(trimmed);
    let canon = fs::canonicalize(&candidate)
        .with_context(|| format!("workflow input path not found: {trimmed}"))?;
    let allowed = [outputs_dir, voices_dir]
        .into_iter()
        .filter_map(|dir| fs::canonicalize(dir).ok())
        .any(|root| canon.starts_with(&root));
    if !allowed {
        return Err(anyhow!(
            "workflow input path '{trimmed}' is outside Mira's allowed outputs/voices directories"
        ));
    }
    if !canon.is_file() {
        return Err(anyhow!("workflow input path '{trimmed}' is not a file"));
    }
    Ok(canon)
}

pub(crate) fn decode_workflow_base64(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = trimmed
        .split_once(";base64,")
        .map(|(_, b)| b)
        .unwrap_or(trimmed);
    let mut out = Vec::with_capacity(payload.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    for b in payload.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val: u32 = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(anyhow!("invalid base64 byte in workflow input")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

pub fn parse_nvidia_smi_csv(line: &str, active_job_id: Option<String>) -> WslGpuTelemetry {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 6 {
        return WslGpuTelemetry {
            enabled: true,
            reachable: false,
            active_job_id,
            updated_at: Some(Utc::now().to_rfc3339()),
            ..Default::default()
        };
    }
    let parse_f = |s: &str| -> f64 { s.parse::<f64>().unwrap_or(0.0) };
    WslGpuTelemetry {
        enabled: true,
        reachable: true,
        active_job_id,
        gpu_name: Some(parts[0].to_string()),
        vram_total_mb: parse_f(parts[1]),
        vram_used_mb: parse_f(parts[2]),
        gpu_util_pct: parse_f(parts[3]),
        temp_c: parse_f(parts[4]),
        power_w: parse_f(parts[5]),
        updated_at: Some(Utc::now().to_rfc3339()),
    }
}
