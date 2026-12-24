use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, OnceLock, RwLock};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::sync::OwnedMutexGuard;
use tracing::warn;
#[cfg(test)]
use uuid::Uuid;

use crate::catalog::{RemoteDeleteOutcome, RemoteDeletePreview, RemoteNodeCacheSnapshot};
use crate::config::NodeConfig;

use super::runner::WslRunner;
use super::ssh::{parse_df_avail_gb, shell_quote, ssh_command};

pub(crate) const WSL_MIN_FREE_DISK_GB: u64 = 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslCacheEntry {
    pub name: String,
    pub size_mb: f64,
    pub mtime: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslCacheReport {
    pub cache_dir: String,
    pub max_gb: u64,
    pub total_gb: f64,
    pub entries: Vec<WslCacheEntry>,
    pub pruned: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_free_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_total_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offline: Option<bool>,
}

#[derive(Debug, Clone)]
struct PerNodeCacheState {
    report: Option<WslCacheReport>,
    last_updated: Option<String>,
    offline: bool,
    last_error: Option<String>,
}

fn per_node_cache_store() -> &'static RwLock<HashMap<(usize, String), PerNodeCacheState>> {
    static STORE: OnceLock<RwLock<HashMap<(usize, String), PerNodeCacheState>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

const REMOTE_CACHE: &str = include_str!("delete_cache.py");

// The SSH client exits before the remote process group necessarily stops.
// Keep the PID file for investigation if TERM/KILL cannot be confirmed.
const STOP_DOWNLOAD: &str = r#"import os, signal, sys, time
from pathlib import Path
pid_file = Path(sys.argv[1])
pgid = int(pid_file.read_text())
if pgid <= 1:
    raise SystemExit("invalid download process group")
try:
    os.killpg(pgid, signal.SIGTERM)
    time.sleep(1)
    os.killpg(pgid, signal.SIGKILL)
    # Allow the launcher to reap the group before deciding cleanup is pending.
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        os.killpg(pgid, 0)
        time.sleep(0.05)
except ProcessLookupError:
    pid_file.unlink(missing_ok=True)
else:
    raise SystemExit("download process group still exists")
"#;

impl WslRunner {
    pub(crate) async fn stop_remote_download(host: &str, pid_file: &str) -> bool {
        let cmd = format!(
            "python3 -c {} {}",
            shell_quote(STOP_DOWNLOAD),
            shell_quote(pid_file)
        );
        matches!(ssh_command(host, 5, &cmd).output().await, Ok(out) if out.status.success())
    }

    fn cache_store_key(&self, node_id: &str) -> (usize, String) {
        (Arc::as_ptr(&self.config) as usize, node_id.to_string())
    }

    pub fn enabled_ssh_nodes(&self) -> Vec<(String, NodeConfig)> {
        let guard = self.config.read().unwrap();
        crate::nodes::enabled_remote_ssh_nodes(&guard)
    }

    pub fn seed_node_cache_report(
        &self,
        node_id: &str,
        mut report: WslCacheReport,
        last_updated: Option<String>,
        offline: bool,
        last_error: Option<String>,
    ) {
        if last_updated.is_some() {
            report.last_updated = last_updated.clone();
        }
        report.offline = Some(offline);
        self.store_cached_report(node_id, report.clone());
        let key = self.cache_store_key(node_id);
        let mut map = per_node_cache_store().write().unwrap();
        map.insert(
            key,
            PerNodeCacheState {
                report: Some(report),
                last_updated,
                offline,
                last_error,
            },
        );
    }

    pub fn mark_node_cache_offline(&self, node_id: &str, err: String) {
        let key = self.cache_store_key(node_id);
        let mut map = per_node_cache_store().write().unwrap();
        if let Some(state) = map.get_mut(&key) {
            state.offline = true;
            state.last_error = Some(err);
            if let Some(ref mut rep) = state.report {
                rep.offline = Some(true);
            }
        } else {
            map.insert(
                key,
                PerNodeCacheState {
                    report: None,
                    last_updated: None,
                    offline: true,
                    last_error: Some(err),
                },
            );
        }
    }

    pub fn cached_report_for_node(&self, node_id: &str) -> Option<RemoteNodeCacheSnapshot> {
        let key = self.cache_store_key(node_id);
        let map = per_node_cache_store().read().unwrap();
        map.get(&key).map(|s| RemoteNodeCacheSnapshot {
            report: s.report.clone(),
            last_updated: s.last_updated.clone(),
            offline: s.offline,
            last_error: s.last_error.clone(),
        })
    }

    pub async fn inspect_cache(&self, prune: bool) -> Result<WslCacheReport> {
        self.inspect_cache_for_node(None, prune).await
    }

    pub async fn inspect_cache_for_node(
        &self,
        node_id: Option<&str>,
        prune: bool,
    ) -> Result<WslCacheReport> {
        self.inspect_cache_inner(node_id, prune, None).await
    }

    fn node_busy_for_cleanup(&self, node_id: &str, initiating_job: Option<&str>) -> bool {
        self.jobs.list_summaries().iter().any(|job| {
            job.node == node_id
                && (job.cleanup_state.as_deref() == Some("pending_confirm")
                    || (crate::jobs::is_active_status(&job.status)
                        && (Some(job.id.as_str()) != initiating_job || job.status == "cancelling")))
        })
    }

    pub(super) fn begin_cache_prune(
        &self,
        node_id: &str,
        initiating_job: Option<&str>,
    ) -> Result<OwnedMutexGuard<()>> {
        let guard = self
            .node_cache_lock(node_id)
            .try_lock_owned()
            .context("cache maintenance already in progress")?;
        if self.node_busy_for_cleanup(node_id, initiating_job) {
            return Err(anyhow!(
                "node '{node_id}' has active jobs or unconfirmed cleanup"
            ));
        }
        Ok(guard)
    }

    pub(super) async fn auto_prune_cache(&self, node_id: &str, job_id: &str) {
        match self
            .inspect_cache_inner(Some(node_id), true, Some(job_id))
            .await
        {
            Ok(report) if !report.pruned.is_empty() => self.jobs.push_log(
                job_id,
                format!(
                    "[mira-wsl] pruned {} cached model(s): {}",
                    report.pruned.len(),
                    report.pruned.join(", ")
                ),
            ),
            Err(err) => {
                warn!(node_id, %err, "automatic cache pruning did not complete");
                self.jobs.push_log(
                    job_id,
                    format!("[mira-wsl] cache pruning did not complete: {err}"),
                );
            }
            _ => {}
        }
    }

    async fn inspect_cache_inner(
        &self,
        node_id: Option<&str>,
        prune: bool,
        initiating_job: Option<&str>,
    ) -> Result<WslCacheReport> {
        let (resolved_id, cfg, host) = self.require_cfg_for(node_id)?;
        if prune && node_id.is_some_and(|requested| requested != resolved_id) {
            return Err(anyhow!("refusing to prune fallback node '{resolved_id}'"));
        }
        let maintenance = prune
            .then(|| self.begin_cache_prune(&resolved_id, initiating_job))
            .transpose()?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let cache_dir = crate::nodes::validate_remote_path_or_bin("model_cache_dir", &cache_dir)?;
        let max_gb = cfg.model_cache_max_gb.unwrap_or(80);
        let stdin_payload = serde_json::to_vec(&serde_json::json!({
            "cache_dir": cache_dir,
            "max_gb": max_gb,
            "prune": prune,
        }))?;
        let mut report: WslCacheReport = self
            .run_cache_command(&resolved_id, &host, stdin_payload, maintenance)
            .await?;
        let now = Utc::now().to_rfc3339();
        report.last_updated = Some(now.clone());
        report.offline = Some(false);
        self.seed_node_cache_report(&resolved_id, report.clone(), Some(now), false, None);
        Ok(report)
    }

    pub(crate) async fn plan_remote_delete_for_node(
        &self,
        node_id: &str,
        model_id: &str,
        permanent: bool,
    ) -> Result<RemoteDeletePreview> {
        self.remote_cache_delete(node_id, model_id, permanent, None)
            .await
    }

    pub(crate) async fn execute_remote_delete(
        &self,
        node_id: &str,
        model_id: &str,
        permanent: bool,
        expected_snapshot: &str,
    ) -> Result<RemoteDeleteOutcome> {
        let result: RemoteDeleteOutcome = self
            .remote_cache_delete(node_id, model_id, permanent, Some(expected_snapshot))
            .await?;
        if !result.deleted_files.is_empty() {
            let _ = self.inspect_cache_for_node(Some(node_id), false).await;
        }
        Ok(result)
    }

    async fn remote_cache_delete<T: serde::de::DeserializeOwned>(
        &self,
        node_id: &str,
        model_id: &str,
        permanent: bool,
        expected_snapshot: Option<&str>,
    ) -> Result<T> {
        let (resolved_id, cfg, host) = self.require_cfg_for(Some(node_id))?;
        if resolved_id != node_id {
            return Err(anyhow!(
                "select the configured node '{resolved_id}' before deleting files"
            ));
        }
        let cache_dir = cfg
            .model_cache_dir
            .as_deref()
            .unwrap_or("~/.cache/mira/models");
        let cache_dir = crate::nodes::validate_remote_path_or_bin("model_cache_dir", cache_dir)?;
        let payload = serde_json::to_vec(&serde_json::json!({
            "node": node_id,
            "host": host,
            "cache_dir": cache_dir,
            "target": model_id,
            "permanent": permanent,
            "expected_snapshot": expected_snapshot,
        }))?;
        let maintenance = expected_snapshot
            .map(|_| self.node_cache_lock(node_id).try_lock_owned())
            .transpose()
            .context("cache maintenance already in progress")?;
        self.run_cache_command(node_id, &host, payload, maintenance)
            .await
    }

    async fn run_cache_command<T: serde::de::DeserializeOwned>(
        &self,
        node_id: &str,
        host: &str,
        payload: Vec<u8>,
        maintenance: Option<OwnedMutexGuard<()>>,
    ) -> Result<T> {
        let command = format!("python3 -c {}", shell_quote(REMOTE_CACHE));
        let mut cmd = ssh_command(host, 8, &command);
        let run = async move {
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(&payload).await?;
            }
            child.wait_with_output().await
        };
        let out = if let Some(guard) = maintenance {
            // A disconnected HTTP client must not admit another worker while
            // the destructive SSH command is still running.
            tokio::spawn(async move {
                let _guard = guard;
                run.await
            })
            .await?
        } else {
            run.await
        }
        .inspect_err(|err| self.mark_node_cache_offline(node_id, err.to_string()))
        .with_context(|| format!("remote cache SSH command failed on '{node_id}'"))?;
        if !out.status.success() {
            let msg = format!(
                "remote cache operation failed on '{node_id}': {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
            if out.status.code() == Some(255) {
                self.mark_node_cache_offline(node_id, msg.clone());
            }
            return Err(anyhow!(msg));
        }
        serde_json::from_slice(&out.stdout).context("invalid JSON response from remote model cache")
    }

    /// Check available remote disk space (`df -BG`) before model downloads or warm runs;
    /// if below `min_free_gb`, auto-prune the remote LRU model cache before proceeding.
    pub(crate) async fn ensure_remote_disk_space(
        &self,
        node_id: &str,
        job_id: &str,
        cfg: &NodeConfig,
        host: &str,
        min_free_gb: u64,
    ) {
        // The space probe also removes old temporary job directories.
        if self.node_busy_for_cleanup(node_id, Some(job_id)) {
            return;
        }
        let raw_cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let Ok(cache_dir) =
            crate::nodes::validate_remote_path_or_bin("model_cache_dir", &raw_cache_dir)
        else {
            return;
        };
        let df_cmd = format!(
            "find /tmp/mira-jobs -mindepth 1 -maxdepth 1 -mmin +1440 -exec rm -rf {{}} + 2>/dev/null || true; \
             DIR={dir}; case \"$DIR\" in \"~\") DIR=\"$HOME\";; \"~/\"*) DIR=\"$HOME/${{DIR#~/}}\";; esac; \
             mkdir -p \"$DIR\" 2>/dev/null || true; \
             df -BG \"$DIR\" 2>/dev/null | awk 'NR==2 {{gsub(/[^0-9]/,\"\",$4); print $4}}'",
            dir = shell_quote(&cache_dir),
        );
        let Ok(out) = ssh_command(host, 5, &df_cmd).output().await else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let Some(avail_gb) = parse_df_avail_gb(&stdout) else {
            return;
        };
        if avail_gb < min_free_gb {
            let msg = format!(
                "[mira-wsl] low remote disk space ({avail_gb} GB free < {min_free_gb} GB); auto-pruning LRU model cache before download"
            );
            warn!(avail_gb, min_free_gb, "{}", msg);
            self.jobs.push_log(job_id, msg);
            self.auto_prune_cache(node_id, job_id).await;
        }
    }
}

// Execute exactly the SSH payload locally on a disposable filesystem.
#[cfg(all(test, unix))]
fn run_cache_script(input: serde_json::Value) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let mut child = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("python3 -c {}", shell_quote(REMOTE_CACHE)))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    Ok(out.stdout)
}

#[cfg(all(test, unix))]
#[test]
fn remote_lru_preserves_shared_models_and_prunes_oldest_first() {
    use std::fs::{self, File};
    use std::os::unix::fs::symlink;
    use std::time::{Duration, SystemTime};

    let dir = std::env::temp_dir().join(format!("mira-lru-{}", Uuid::new_v4()));
    let cache = dir.join("cache");
    let hub = cache.join("hf/hub");
    let ms = cache.join("modelscope/models");
    let outside = dir.join("outside/models--a--old");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("weight"), b"keep").unwrap();
    fs::create_dir_all(hub.parent().unwrap()).unwrap();
    let run = |prune: bool, max_gb: u64| {
        run_cache_script(serde_json::json!({"cache_dir": cache, "prune": prune, "max_gb": max_gb}))
            .map(|bytes| serde_json::from_slice::<WslCacheReport>(&bytes).unwrap())
    };

    symlink(outside.parent().unwrap(), &hub).unwrap();
    assert!(run(true, 0).unwrap_err().contains("symlink"));
    fs::remove_file(&hub).unwrap();
    fs::create_dir_all(&hub).unwrap();
    let old = hub.join("models--a--old");
    symlink(&outside, &old).unwrap();
    assert!(run(true, 0).unwrap_err().contains("symlink"));
    assert_eq!(fs::read(outside.join("weight")).unwrap(), b"keep");
    fs::remove_file(&old).unwrap();

    let new = ms.join("b/new");
    let mirror = ms.join("b--new");
    for path in [&old, &new, &mirror] {
        fs::create_dir_all(path).unwrap();
    }
    let weight = old.join("weight");
    File::create(&weight).unwrap().set_len(1 << 30).unwrap();
    symlink("weight", old.join("snapshot")).unwrap();
    let other = new.join("weight");
    fs::write(&other, b"new").unwrap();
    fs::hard_link(&other, mirror.join("weight")).unwrap();
    File::open(&other)
        .unwrap()
        .set_modified(SystemTime::now() + Duration::from_secs(60))
        .unwrap();
    let read = run(false, 1).unwrap();
    assert!(read.pruned.is_empty());
    assert_eq!(read.entries.len(), 2);
    assert_eq!(read.entries[1].size_bytes, Some(3));

    let shared = new.join("shared");
    symlink(&weight, &shared).unwrap();
    assert!(run(true, 1).unwrap_err().contains("still referenced"));
    fs::remove_file(&shared).unwrap();
    fs::hard_link(&weight, &shared).unwrap();
    assert!(run(true, 1).unwrap_err().contains("shared hard links"));
    assert!(weight.is_file());
    fs::remove_file(&shared).unwrap();

    let first = run(true, 1).unwrap();
    assert_eq!(first.pruned, ["models--a--old"]);
    assert!(!old.exists());
    assert!(new.exists() && mirror.exists());
    assert_eq!(run(true, 0).unwrap().pruned, ["modelscope/b/new"]);
    assert!(!new.exists() && !mirror.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(test, unix))]
#[test]
fn remote_delete_rechecks_snapshot_and_preserves_shared_weights() {
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::Path;

    let dir = std::env::temp_dir().join(format!("mira-delete-{}", Uuid::new_v4()));
    let cache = dir.join("cache");
    let model = cache.join("modelscope/models/test/model");
    let sibling = cache.join("hf/hub/models--test--other");
    fs::create_dir_all(&model).unwrap();
    fs::create_dir_all(&sibling).unwrap();
    let weights = model.join("weights");
    fs::write(&weights, b"model").unwrap();

    let run = |permanent: bool, snapshot: Option<&str>| {
        run_cache_script(serde_json::json!({
            "cache_dir": cache, "target": "test/model", "node": "test", "host": "test.invalid",
            "permanent": permanent, "expected_snapshot": snapshot,
        }))
    };
    let preview = |permanent| {
        serde_json::from_slice::<RemoteDeletePreview>(&run(permanent, None).unwrap()).unwrap()
    };
    let first = preview(false);
    assert_eq!(first.total_bytes, 5);
    let token = Some(first.snapshot.as_str());
    assert!(
        run(true, token)
            .unwrap_err()
            .contains("changed since preview")
    );
    symlink(&weights, sibling.join("shared")).unwrap();
    assert!(run(false, token).unwrap_err().contains("still referenced"));
    fs::remove_file(sibling.join("shared")).unwrap();
    fs::write(model.join("new"), b"").unwrap();
    assert!(
        run(false, token)
            .unwrap_err()
            .contains("changed since preview")
    );
    assert_eq!(fs::read(&weights).unwrap(), b"model");

    let other = sibling.join("preserved");
    fs::write(&other, b"other").unwrap();
    symlink(&other, model.join("link")).unwrap();
    fs::hard_link(&other, model.join("hard-link")).unwrap();
    let fresh = preview(false);
    assert_eq!(fresh.total_bytes, 5);
    symlink(&sibling, cache.join(".mira-trash")).unwrap();
    let token = Some(fresh.snapshot.as_str());
    assert!(
        run(false, token)
            .unwrap_err()
            .contains("symlinked quarantine")
    );
    assert!(model.is_dir());
    fs::remove_file(cache.join(".mira-trash")).unwrap();
    let output: RemoteDeleteOutcome = serde_json::from_slice(&run(false, token).unwrap()).unwrap();
    let trash = output.trash_dir.unwrap();
    assert!(!model.exists());
    fs::rename(
        Path::new(&trash).join("modelscope/models/test/model"),
        &model,
    )
    .unwrap();
    assert_eq!(fs::read(&weights).unwrap(), b"model");
    let permanent = preview(true);
    let output: RemoteDeleteOutcome =
        serde_json::from_slice(&run(true, Some(&permanent.snapshot)).unwrap()).unwrap();
    assert!(output.trash_dir.is_none());
    assert!(!model.exists());
    assert_eq!(fs::read(&other).unwrap(), b"other");
    fs::remove_dir_all(&dir).unwrap();
}
