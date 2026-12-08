use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rust_embed::Embed;
use uuid::Uuid;

#[derive(Embed)]
#[folder = "workers/"]
struct WorkerAssets;

/// Materialize all embedded Python worker scripts into `target_dir` idempotently.
///
/// Files whose contents already match the embedded bytes are left untouched (only
/// ensuring `0o755` executable permissions on Unix). Missing or stale files are
/// atomically written via a sibling temp file and rename.
pub fn ensure_embedded_workers(target_dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(target_dir)
        .with_context(|| format!("failed to create workers dir {}", target_dir.display()))?;

    for rel in WorkerAssets::iter() {
        let rel_str = rel.as_ref();
        if !rel_str.ends_with(".py") {
            continue;
        }
        let Some(asset) = WorkerAssets::get(rel_str) else {
            continue;
        };
        let bytes = asset.data.as_ref();
        let dest = target_dir.join(rel_str);
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create dir {}", parent.display()))?;
        }

        let needs_write = match fs::read(&dest) {
            Ok(existing) => existing.as_slice() != bytes,
            Err(_) => true,
        };

        if needs_write {
            let file_name = dest
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("worker.py");
            let tmp_path = dest.with_file_name(format!(
                ".{file_name}.tmp.{}.{}",
                std::process::id(),
                &Uuid::new_v4().simple().to_string()[..8]
            ));
            let write_res = (|| -> Result<()> {
                fs::write(&tmp_path, bytes).with_context(|| {
                    format!("failed to write temp worker {}", tmp_path.display())
                })?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755))
                        .with_context(|| {
                            format!("failed to chmod temp worker {}", tmp_path.display())
                        })?;
                }
                fs::rename(&tmp_path, &dest).with_context(|| {
                    format!(
                        "failed to install embedded worker {} -> {}",
                        tmp_path.display(),
                        dest.display()
                    )
                })?;
                Ok(())
            })();
            if write_res.is_err() {
                let _ = fs::remove_file(&tmp_path);
            }
            write_res?;
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let meta = fs::metadata(&dest).with_context(|| {
                    format!("failed to stat embedded worker {}", dest.display())
                })?;
                if meta.permissions().mode() & 0o777 != 0o755 {
                    fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)).with_context(
                        || format!("failed to chmod embedded worker {}", dest.display()),
                    )?;
                }
            }
        }
    }

    Ok(target_dir.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPECTED_WORKERS: &[&str] = &[
        "asr_worker.py",
        "mac_mlx_runner.py",
        "tts_worker.py",
        "wsl_comfy_h3.py",
        "wsl_cuda_runner.py",
    ];

    fn make_temp_dir(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!("mira-{label}-{}", Uuid::new_v4()))
    }

    #[test]
    fn extracts_all_workers_idempotently_and_refreshes_stale_files() {
        let dir = make_temp_dir("workers-embed");
        let extracted = ensure_embedded_workers(&dir).expect("first extraction must succeed");
        assert_eq!(extracted, dir);

        for name in EXPECTED_WORKERS {
            let path = dir.join(name);
            assert!(path.is_file(), "missing extracted worker: {name}");
            let bytes = fs::read(&path).expect("worker must be readable");
            assert!(!bytes.is_empty(), "worker must be non-empty: {name}");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o755, "worker must be executable 0o755: {name}");
            }
        }

        // Second call must be idempotent and leave unchanged files untouched (same inode + mtime).
        let tts_path = dir.join("tts_worker.py");
        let before_meta = fs::metadata(&tts_path).unwrap();
        #[cfg(unix)]
        let before_ino = {
            use std::os::unix::fs::MetadataExt;
            before_meta.ino()
        };
        let before_mtime = before_meta.modified().unwrap();

        ensure_embedded_workers(&dir).expect("second extraction must succeed");

        let after_meta = fs::metadata(&tts_path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(
                after_meta.ino(),
                before_ino,
                "idempotent call should not rewrite unchanged worker"
            );
        }
        assert_eq!(
            after_meta.modified().unwrap(),
            before_mtime,
            "idempotent call should preserve mtime"
        );

        // Stale/modified file must be refreshed back to the embedded bytes.
        let original_bytes = fs::read(&tts_path).unwrap();
        fs::write(&tts_path, b"# stale worker content\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tts_path, fs::Permissions::from_mode(0o644)).unwrap();
        }

        ensure_embedded_workers(&dir).expect("refresh extraction must succeed");
        assert_eq!(
            fs::read(&tts_path).unwrap(),
            original_bytes,
            "stale worker must be restored to embedded bytes"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&tts_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o755, "refreshed worker must have 0o755 mode");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
