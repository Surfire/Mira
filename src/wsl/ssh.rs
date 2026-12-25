use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use uuid::Uuid;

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

struct StagingDirGuard(PathBuf);

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

fn create_sibling_staging_dir(local_out_dir: &Path) -> Result<StagingDirGuard> {
    fs::create_dir_all(local_out_dir)
        .with_context(|| format!("failed to ensure output dir {}", local_out_dir.display()))?;
    let parent = local_out_dir.parent().unwrap_or(local_out_dir);
    let job_slug = local_out_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("job");
    let staging_dir = parent.join(format!(
        ".staging-{job_slug}-{}",
        &Uuid::new_v4().to_string()[..8]
    ));
    fs::create_dir_all(&staging_dir)
        .with_context(|| format!("failed to create staging dir {}", staging_dir.display()))?;
    Ok(StagingDirGuard(staging_dir))
}

fn verify_staged_tree(dir: &Path) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            return Err(anyhow!(
                "refusing to publish symlink from remote archive: {}",
                entry.file_name().to_string_lossy()
            ));
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if meta.is_dir() {
            verify_staged_tree(&path)?;
        } else if meta.is_file()
            && crate::gateway::artifacts::is_recognized_media_filename(&name)
            && !crate::gateway::artifacts::is_valid_media_file(&path)
        {
            return Err(anyhow!(
                "staged media artifact '{name}' is empty or failed header sanity validation"
            ));
        }
    }
    Ok(())
}

pub(crate) fn verify_and_publish_staged_dir(
    staging_dir: &Path,
    local_out_dir: &Path,
) -> Result<()> {
    verify_staged_tree(staging_dir)?;

    let mut entries: Vec<(String, PathBuf)> = fs::read_dir(staging_dir)?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            if name.starts_with('.') {
                return None;
            }
            Some((name, e.path()))
        })
        .collect();

    // Publish primary/secondary media files first and metadata.json last.
    entries.sort_by(|a, b| {
        let a_meta = a.0.eq_ignore_ascii_case("metadata.json");
        let b_meta = b.0.eq_ignore_ascii_case("metadata.json");
        a_meta.cmp(&b_meta).then_with(|| a.0.cmp(&b.0))
    });

    for (name, src) in entries {
        let dst = local_out_dir.join(&name);
        if let Ok(dst_meta) = fs::symlink_metadata(&dst) {
            if dst_meta.is_dir() {
                fs::remove_dir_all(&dst)?;
            } else {
                fs::remove_file(&dst)?;
            }
        }
        fs::rename(&src, &dst).with_context(|| {
            format!(
                "failed to atomically publish staged artifact '{}' into {}",
                name,
                local_out_dir.display()
            )
        })?;
    }
    Ok(())
}

/// Stream remote artifacts directly from `ssh ... "tar -C <remote_out> -cf - ."`
/// into a sibling `.staging-*` directory using `tar --no-same-owner --no-same-permissions`,
/// verify extracted media integrity, and atomically publish into `local_out_dir`.
pub(crate) async fn stream_remote_artifacts(
    host: &str,
    remote_out: &str,
    local_out_dir: &Path,
) -> Result<()> {
    let staging_guard = create_sibling_staging_dir(local_out_dir)?;
    let staging_dir = staging_guard.0.clone();

    let remote_tar = format!("tar -C {} -cf - .", shell_quote(remote_out));
    let mut ssh_child = ssh_command(host, 10, &remote_tar)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn ssh artifact stream")?;

    let mut tar_child = Command::new("tar")
        .args([
            "--no-same-owner",
            "--no-same-permissions",
            "-C",
            &staging_dir.to_string_lossy(),
            "-xf",
            "-",
        ])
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

    let out_dir_owned = local_out_dir.to_path_buf();
    let staging_owned = staging_dir.clone();
    tokio::task::spawn_blocking(move || {
        verify_and_publish_staged_dir(&staging_owned, &out_dir_owned)
    })
    .await
    .context("artifact staging publish task panicked")??;

    drop(staging_guard);
    Ok(())
}

/// Build an in-memory POSIX ustar tar archive for batching multiple small workflow files
/// (`workflow.py`, `job_payload.json`, input files) into a single SSH upload round trip.
pub(crate) fn build_in_memory_tar(files: &[(&str, &[u8])]) -> Result<Vec<u8>> {
    let mut archive = Vec::new();
    for &(name, data) in files {
        let name_bytes = name.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() > 100 {
            return Err(anyhow!(
                "tar entry name '{name}' exceeds 100-byte ustar limit"
            ));
        }
        let mut header = [0u8; 512];
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        header[100..108].copy_from_slice(b"0000644\0");
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        let size_oct = format!("{:011o}\0", data.len());
        header[124..136].copy_from_slice(size_oct.as_bytes());
        header[136..148].copy_from_slice(b"00000000000\0");
        header[148..156].fill(b' ');
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");

        let checksum: u32 = header.iter().map(|&b| b as u32).sum();
        let cksum_str = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(cksum_str.as_bytes());

        archive.extend_from_slice(&header);
        archive.extend_from_slice(data);
        let rem = data.len() % 512;
        if rem != 0 {
            archive.resize(archive.len() + (512 - rem), 0);
        }
    }
    // Two 512-byte zero blocks terminate the tar stream.
    archive.resize(archive.len() + 1024, 0);
    Ok(archive)
}

/// Upload a batch of files into `remote_dir` (ensuring `remote_out` exists) over a single SSH command.
pub(crate) async fn upload_files_batch(
    host: &str,
    remote_dir: &str,
    remote_out: &str,
    files: &[(&str, &[u8])],
) -> Result<()> {
    let tar_bytes = build_in_memory_tar(files)?;
    let cmd = format!(
        "mkdir -p {} && tar -C {} -xf -",
        shell_quote(remote_out),
        shell_quote(remote_dir)
    );
    let mut ssh = ssh_command(host, 8, &cmd)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ssh batch upload")?;
    if let Some(mut stdin) = ssh.stdin.take() {
        stdin.write_all(&tar_bytes).await?;
        stdin.shutdown().await?;
    }
    let out = ssh.wait_with_output().await?;
    if !out.status.success() {
        return Err(anyhow!(
            "batch upload failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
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

const MAX_REMOTE_FILENAME_TAR_SAFE: usize = 96;

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in bytes {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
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
    if base.len() <= MAX_REMOTE_FILENAME_TAR_SAFE {
        return Ok(base);
    }

    // Cap at 96 bytes (within ustar's 100-byte entry name limit) while preserving
    // the file extension and adding a short deterministic hash to avoid collisions.
    let hash_suffix = format!("_{:08x}", fnv1a_32(base.as_bytes()));
    let (stem, ext_with_dot) = match base.rfind('.') {
        Some(dot) if dot > 0 && base.len() - dot <= 16 => (&base[..dot], &base[dot..]),
        _ => (base.as_str(), ""),
    };
    let max_stem = MAX_REMOTE_FILENAME_TAR_SAFE
        .saturating_sub(hash_suffix.len())
        .saturating_sub(ext_with_dot.len());
    let truncated_stem = &stem[..stem.len().min(max_stem)];
    Ok(format!("{truncated_stem}{hash_suffix}{ext_with_dot}"))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_staging_publishes_valid_media_preserves_workflow_and_cleans_staging_dir() {
        let root = std::env::temp_dir().join(format!("mira-ssh-stage-{}", Uuid::new_v4()));
        let out_dir = root.join("job-ok");
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("workflow.py"), b"print('keep')").unwrap();

        let guard = create_sibling_staging_dir(&out_dir).unwrap();
        let staging_path = guard.0.clone();
        assert!(staging_path.is_dir());
        assert!(
            staging_path
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with(".staging-job-ok-")
        );

        fs::write(
            staging_path.join("output.png"),
            b"\x89PNG\r\n\x1a\nvalid-png-bytes",
        )
        .unwrap();
        fs::write(staging_path.join("metadata.json"), b"{\"ok\":true}").unwrap();
        fs::write(staging_path.join(".tmp-leftover.png"), b"partial").unwrap();

        verify_and_publish_staged_dir(&staging_path, &out_dir).unwrap();
        drop(guard);

        assert!(!staging_path.exists(), "staging dir must be cleaned up");
        assert!(out_dir.join("workflow.py").is_file());
        assert!(out_dir.join("output.png").is_file());
        assert!(out_dir.join("metadata.json").is_file());
        assert!(
            !out_dir.join(".tmp-leftover.png").exists(),
            "hidden temp files must not be published"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_staging_rejects_corrupt_or_empty_media_and_cleans_up_without_publishing() {
        let root = std::env::temp_dir().join(format!("mira-ssh-bad-{}", Uuid::new_v4()));
        let out_dir = root.join("job-corrupt");
        fs::create_dir_all(&out_dir).unwrap();

        let staging_path = {
            let guard = create_sibling_staging_dir(&out_dir).unwrap();
            let p = guard.0.clone();
            fs::write(p.join("output.png"), b"").unwrap();
            fs::write(p.join("metadata.json"), b"{}").unwrap();
            let err = verify_and_publish_staged_dir(&p, &out_dir).unwrap_err();
            assert!(err.to_string().contains("output.png"));
            p
        };

        assert!(
            !staging_path.exists(),
            "staging dir must be cleaned up on error"
        );
        assert!(
            !out_dir.join("output.png").exists(),
            "corrupt media must never be published into local_out_dir"
        );
        assert!(
            !out_dir.join("metadata.json").exists(),
            "metadata.json must not be published when media validation fails"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_in_memory_tar_produces_extractable_ustar_archive() {
        let root = std::env::temp_dir().join(format!("mira-tar-batch-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let script = b"print('hello world')\n";
        let payload = b"{\"task\":\"image\",\"steps\":6}";
        let archive =
            build_in_memory_tar(&[("workflow.py", script), ("job_payload.json", payload)]).unwrap();
        assert_eq!(archive.len() % 512, 0);
        assert_eq!(&archive[257..263], b"ustar\0");

        let mut child = std::process::Command::new("tar")
            .args(["-C", &root.to_string_lossy(), "-xf", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        {
            use std::io::Write;
            child.stdin.as_mut().unwrap().write_all(&archive).unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "tar extract failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(fs::read(root.join("workflow.py")).unwrap(), script);
        assert_eq!(fs::read(root.join("job_payload.json")).unwrap(), payload);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sanitize_remote_filename_caps_120_byte_name_preserving_extension_for_ustar() {
        let long_a = format!("{}.png", "a".repeat(116));
        let long_b = format!("{}b.png", "a".repeat(115));
        assert_eq!(long_a.len(), 120);
        assert_eq!(long_b.len(), 120);

        let safe_a = sanitize_remote_filename(&long_a).unwrap();
        let safe_b = sanitize_remote_filename(&long_b).unwrap();
        assert!(safe_a.len() <= MAX_REMOTE_FILENAME_TAR_SAFE);
        assert!(safe_b.len() <= MAX_REMOTE_FILENAME_TAR_SAFE);
        assert!(safe_a.ends_with(".png"));
        assert!(safe_b.ends_with(".png"));
        assert_ne!(safe_a, safe_b);

        let archive = build_in_memory_tar(&[(&safe_a, b"png-bytes")]).unwrap();
        assert_eq!(archive.len() % 512, 0);
        assert_eq!(&archive[257..263], b"ustar\0");
    }
}
