use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn main() {
    println!("cargo:rerun-if-env-changed=MIRA_BUILD_GIT_SHA");
    println!("cargo:rerun-if-env-changed=MIRA_BUILD_TIME");

    let git_head = Path::new(".git/HEAD");
    if git_head.exists() {
        println!("cargo:rerun-if-changed=.git/HEAD");
        if let Ok(head_contents) = std::fs::read_to_string(git_head)
            && let Some(ref_path) = head_contents.trim().strip_prefix("ref:")
        {
            let full_ref = Path::new(".git").join(ref_path.trim());
            if full_ref.exists() {
                println!("cargo:rerun-if-changed={}", full_ref.display());
            }
        }
    }

    let git_sha = std::env::var("MIRA_BUILD_GIT_SHA")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(detect_git_short_sha)
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=MIRA_GIT_SHA={git_sha}");

    let build_time = std::env::var("MIRA_BUILD_TIME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(current_utc_rfc3339)
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=MIRA_BUILD_TIME={build_time}");
}

fn detect_git_short_sha() -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8(out.stdout).ok()?;
    let trimmed = sha.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Pure-Rust UTC RFC3339 timestamp (Howard Hinnant's civil-from-days algorithm) so
/// `build.rs` has zero external dependencies and works identically on all platforms.
fn current_utc_rfc3339() -> Option<String> {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hour = sod / 3_600;
    let min = (sod % 3_600) / 60;
    let sec = sod % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    Some(format!(
        "{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z"
    ))
}
