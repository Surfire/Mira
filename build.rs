use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn main() {
    println!("cargo:rerun-if-env-changed=MIRA_RELEASE_META");
    println!("cargo:rerun-if-env-changed=MIRA_BUILD_GIT_SHA");
    println!("cargo:rerun-if-env-changed=MIRA_BUILD_TIME");

    let release_meta = std::env::var("MIRA_RELEASE_META")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);

    // Only watch .git/HEAD and the active branch ref in default dev/test builds so
    // editing non-Rust files (README.md, web/*, workers/*, macos/*) or staging via
    // `git add` never invalidates the Rust crate. Opt in via MIRA_RELEASE_META=1
    // (set by scripts/package-release.sh) to embed exact dirty status and build time.
    watch_git_head(Path::new(".git"), release_meta);

    let git_sha = std::env::var("MIRA_BUILD_GIT_SHA")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(detect_git_short_sha)
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=MIRA_GIT_SHA={git_sha}");

    let git_dirty = if release_meta {
        match detect_git_dirty() {
            Some(true) => "true",
            Some(false) => "false",
            None => "unknown",
        }
    } else {
        "unknown"
    };
    println!("cargo:rustc-env=MIRA_GIT_DIRTY={git_dirty}");

    let build_time = std::env::var("MIRA_BUILD_TIME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            if release_meta {
                current_utc_rfc3339()
            } else {
                Some("dev".to_string())
            }
        })
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=MIRA_BUILD_TIME={build_time}");
}

fn watch_git_head(dot_git: &Path, watch_index: bool) {
    let git_dir = if dot_git.is_dir() {
        dot_git.to_path_buf()
    } else if dot_git.is_file() {
        println!("cargo:rerun-if-changed={}", dot_git.display());
        let Ok(contents) = std::fs::read_to_string(dot_git) else {
            return;
        };
        let Some(raw_gitdir) = contents
            .lines()
            .find_map(|line| line.trim().strip_prefix("gitdir:"))
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let parsed = PathBuf::from(raw_gitdir);
        if parsed.is_absolute() {
            parsed
        } else {
            dot_git
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| p.join(&parsed))
                .unwrap_or(parsed)
        }
    } else {
        return;
    };

    if watch_index {
        let index = git_dir.join("index");
        if index.is_file() {
            println!("cargo:rerun-if-changed={}", index.display());
        }
    }

    let head_path = git_dir.join("HEAD");
    if !head_path.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", head_path.display());

    let Ok(head_contents) = std::fs::read_to_string(&head_path) else {
        return;
    };
    let Some(ref_rel) = head_contents
        .trim()
        .strip_prefix("ref:")
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return;
    };

    let mut watched_ref = false;
    let direct_ref = git_dir.join(ref_rel);
    if direct_ref.exists() {
        println!("cargo:rerun-if-changed={}", direct_ref.display());
        watched_ref = true;
    }

    let common_dir = git_dir
        .join("commondir")
        .exists()
        .then(|| std::fs::read_to_string(git_dir.join("commondir")).ok())
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|raw| {
            let p = PathBuf::from(raw);
            if p.is_absolute() { p } else { git_dir.join(p) }
        });

    if let Some(ref common) = common_dir {
        let common_ref = common.join(ref_rel);
        if common_ref.exists() {
            println!("cargo:rerun-if-changed={}", common_ref.display());
            watched_ref = true;
        }
        if !watched_ref {
            let packed = common.join("packed-refs");
            if packed.exists() {
                println!("cargo:rerun-if-changed={}", packed.display());
            }
        }
    } else if !watched_ref {
        let packed = git_dir.join("packed-refs");
        if packed.exists() {
            println!("cargo:rerun-if-changed={}", packed.display());
        }
    }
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

// Track the paths belonging to HEAD and the index. This catches edits, removals
// and staging changes without watching generated outputs or local untracked files.
fn detect_git_dirty() -> Option<bool> {
    if !Path::new(".git").exists() {
        return None;
    }

    let files = Command::new("git")
        .args(["ls-tree", "-r", "--name-only", "-z", "HEAD"])
        .output()
        .ok()?;
    if !files.status.success() {
        return None;
    }
    for entry in files
        .stdout
        .split(|byte| *byte == 0)
        .filter(|entry| !entry.is_empty())
    {
        let path = std::str::from_utf8(entry).ok()?;
        if path.contains(['\n', '\r']) {
            return None;
        }
        println!("cargo:rerun-if-changed={path}");
    }

    let out = Command::new("git")
        .args([
            "--no-optional-locks",
            "status",
            "--porcelain=v1",
            "--untracked-files=no",
            "--ignore-submodules=all",
        ])
        .output()
        .ok()?;
    out.status.success().then_some(!out.stdout.is_empty())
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
