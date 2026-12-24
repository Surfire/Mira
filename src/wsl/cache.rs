use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::warn;
use uuid::Uuid;

use crate::catalog::{RemoteDeleteOutcome, RemoteDeletePreview, RemoteNodeCacheSnapshot};
use crate::config::NodeConfig;
use crate::jobs::JobTaskGuard;
use crate::ledger::JobRecord;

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

const REMOTE_DELETE: &str = include_str!("delete_cache.py");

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
        let (resolved_id, cfg, host) = self.require_cfg_for(node_id)?;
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
        let py = r#"python3 -c '
import json, os, shutil, sys
from pathlib import Path
cfg = json.load(sys.stdin)
root = Path(os.path.expanduser(cfg["cache_dir"]))
max_gb = int(cfg["max_gb"])
do_prune = bool(cfg["prune"])
max_bytes = max_gb * (1024**3)
entries = []
seen_inodes = set()

def scan_dir(d, label, extra_paths=None):
    size = 0
    latest = int(d.stat().st_mtime)
    for p in d.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                st = p.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    size += st.st_size
                latest = max(latest, int(st.st_mtime))
        except OSError:
            pass
    entries.append(dict(name=label, path=str(d), extra_paths=extra_paths or [], size_bytes=size, mtime=latest))

hub = root / "hf" / "hub"
if hub.is_dir():
    for d in hub.iterdir():
        if d.is_dir() and d.name.startswith("models--"):
            scan_dir(d, d.name)

ms_models = root / "modelscope" / "models"
if ms_models.is_dir():
    for owner in ms_models.iterdir():
        if not owner.is_dir() or "--" in owner.name or owner.name.startswith("."):
            continue
        for repo in owner.iterdir():
            if repo.is_dir() and not repo.name.startswith("."):
                mirror_snap = ms_models / f"{owner.name}--{repo.name}"
                extra = [str(mirror_snap)] if mirror_snap.is_dir() else []
                scan_dir(repo, f"modelscope/{owner.name}/{repo.name}", extra)

entries.sort(key=lambda e: e["mtime"])
total = sum(e["size_bytes"] for e in entries)
pruned = []
if do_prune:
    for e in list(entries):
        if total <= max_bytes:
            break
        shutil.rmtree(e["path"], ignore_errors=True)
        for ep in e.get("extra_paths", []):
            shutil.rmtree(ep, ignore_errors=True)
        total -= e["size_bytes"]
        pruned.append(e["name"])
        entries.remove(e)
entries.sort(key=lambda e: e["size_bytes"], reverse=True)
disk_free_gb = None
disk_total_gb = None
try:
    probe_dir = root if root.exists() else Path.home()
    du = shutil.disk_usage(probe_dir)
    disk_free_gb = round(du.free / (1024**3), 2)
    disk_total_gb = round(du.total / (1024**3), 2)
except OSError:
    pass
print(json.dumps(dict(
    cache_dir=str(root),
    max_gb=max_gb,
    total_gb=round(total / (1024**3), 2),
    disk_free_gb=disk_free_gb,
    disk_total_gb=disk_total_gb,
    entries=[dict(name=e["name"], path=e["path"], size_bytes=e["size_bytes"], size_mb=round(e["size_bytes"] / (1024**2), 1), mtime=e["mtime"]) for e in entries],
    pruned=pruned,
)))
'"#;
        let child_res = ssh_command(&host, 8, py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        let mut child = match child_res {
            Ok(c) => c,
            Err(err) => {
                let msg = format!("ssh cache inspection failed: {err}");
                self.mark_node_cache_offline(&resolved_id, msg.clone());
                return Err(anyhow!(msg));
            }
        };
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(err) = stdin.write_all(&stdin_payload).await {
                let msg = format!("ssh cache inspection stdin write failed: {err}");
                self.mark_node_cache_offline(&resolved_id, msg.clone());
                return Err(anyhow!(msg));
            }
            let _ = stdin.shutdown().await;
        }
        let out = match child.wait_with_output().await {
            Ok(o) => o,
            Err(err) => {
                let msg = format!("ssh cache inspection wait failed: {err}");
                self.mark_node_cache_offline(&resolved_id, msg.clone());
                return Err(anyhow!(msg));
            }
        };
        if !out.status.success() {
            let msg = format!(
                "remote cache inspection failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
            self.mark_node_cache_offline(&resolved_id, msg.clone());
            return Err(anyhow!(msg));
        }
        let mut report: WslCacheReport = serde_json::from_slice(&out.stdout)
            .context("failed to parse remote cache report JSON")?;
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
        let command = format!("python3 -c {}", shell_quote(REMOTE_DELETE));
        let mut child = ssh_command(&host, 8, &command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("remote SSH node '{resolved_id}' unreachable"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload).await?;
        }
        let out = child.wait_with_output().await?;
        if !out.status.success() {
            let msg = format!(
                "remote cache operation failed on '{resolved_id}': {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
            if out.status.code() == Some(255) {
                self.mark_node_cache_offline(&resolved_id, msg.clone());
            }
            return Err(anyhow!(msg));
        }
        serde_json::from_slice(&out.stdout).context("invalid JSON response from remote model cache")
    }

    /// Spawn a tracked background model download job on a remote SSH node (ModelScope-first, HF fallback).
    pub fn spawn_download_job(self: &Arc<Self>, repo_or_url: String) -> Result<String> {
        self.spawn_download_job_on_node(None, repo_or_url)
    }

    pub fn spawn_download_job_on_node(
        self: &Arc<Self>,
        node_id: Option<&str>,
        repo_or_url: String,
    ) -> Result<String> {
        let (resolved_node_id, cfg, host) = self.require_cfg_for(node_id)?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let cfg_clone = cfg.clone();
        let hf_endpoint = cfg
            .hf_endpoint
            .clone()
            .unwrap_or_else(|| "https://hf-mirror.com".to_string());
        let uv_expr = Self::uv_bin_expr(&cfg);

        let job_id = format!("dl-{}", &Uuid::new_v4().to_string()[..8]);
        let mut cancel_rx = self.jobs.create_job(
            job_id.clone(),
            "download".to_string(),
            resolved_node_id.clone(),
            repo_or_url.clone(),
        );
        let runner = Arc::clone(self);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            let created_at = Utc::now().to_rfc3339();
            let started = Instant::now();
            let mut guard = JobTaskGuard::new(
                Arc::clone(&runner.jobs),
                Arc::clone(&runner.ledger),
                job_id_bg.clone(),
                "download".to_string(),
                resolved_node_id.clone(),
                repo_or_url.clone(),
                created_at.clone(),
                started,
            );

            if *cancel_rx.borrow() {
                let err = Some("cancelled by user".to_string());
                if let Err(commit_err) = runner
                    .ledger
                    .record_job_commit(JobRecord {
                        id: job_id_bg.clone(),
                        modality: "download".to_string(),
                        node: resolved_node_id.clone(),
                        model: repo_or_url.clone(),
                        status: "cancelled".to_string(),
                        created_at,
                        finished_at: Some(Utc::now().to_rfc3339()),
                        duration_ms: Some(started.elapsed().as_millis() as i64),
                        ttft_ms: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        tok_per_sec: None,
                        rtf: None,
                        peak_vram_mb: None,
                        avg_power_w: None,
                        gpu_seconds: None,
                        estimated_cu: None,
                        artifact_path: None,
                        summary: Some("remote-download".to_string()),
                        error: err.clone(),
                        delivery_state: None,
                        remote_handle: None,
                        request_mode: None,
                        queue_load_ms: None,
                        first_visible_ms: None,
                        output_chars: None,
                    })
                    .await
                {
                    warn!(job_id = %job_id_bg, %commit_err, "failed to commit cancelled remote download job");
                }
                runner
                    .jobs
                    .finish_job_with_cleanup(&job_id_bg, "cancelled", Vec::new(), err, true);
                guard.disarm();
                return;
            }

            runner
                .ensure_remote_disk_space(
                    Some(&resolved_node_id),
                    Some(&job_id_bg),
                    &cfg_clone,
                    &host,
                    WSL_MIN_FREE_DISK_GB,
                )
                .await;
            if *cancel_rx.borrow() {
                let err = Some("cancelled by user".to_string());
                if let Err(commit_err) = runner
                    .ledger
                    .record_job_commit(JobRecord {
                        id: job_id_bg.clone(),
                        modality: "download".to_string(),
                        node: resolved_node_id.clone(),
                        model: repo_or_url.clone(),
                        status: "cancelled".to_string(),
                        created_at,
                        finished_at: Some(Utc::now().to_rfc3339()),
                        duration_ms: Some(started.elapsed().as_millis() as i64),
                        ttft_ms: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        tok_per_sec: None,
                        rtf: None,
                        peak_vram_mb: None,
                        avg_power_w: None,
                        gpu_seconds: None,
                        estimated_cu: None,
                        artifact_path: None,
                        summary: Some("remote-download".to_string()),
                        error: err.clone(),
                        delivery_state: None,
                        remote_handle: None,
                        request_mode: None,
                        queue_load_ms: None,
                        first_visible_ms: None,
                        output_chars: None,
                    })
                    .await
                {
                    warn!(job_id = %job_id_bg, %commit_err, "failed to commit cancelled remote download job");
                }
                runner
                    .jobs
                    .finish_job_with_cleanup(&job_id_bg, "cancelled", Vec::new(), err, true);
                guard.disarm();
                return;
            }
            runner.jobs.set_progress(
                &job_id_bg,
                5.0,
                format!("downloading {repo_or_url} on {resolved_node_id} (ModelScope-first)"),
            );
            let payload = serde_json::json!({
                "repo": repo_or_url,
                "cache_dir": cache_dir,
                "hf_endpoint": hf_endpoint,
            })
            .to_string();

            let script = r#"import json, os, sys, time, urllib.request
from pathlib import Path

req = json.loads(sys.stdin.read())
raw = req["repo"].strip()
root = Path(os.path.expanduser(req["cache_dir"]))
ms_cache = root / "modelscope"
hf_cache = root / "hf"
ms_cache.mkdir(parents=True, exist_ok=True)
hf_cache.mkdir(parents=True, exist_ok=True)
os.environ["MODELSCOPE_CACHE"] = str(ms_cache)
os.environ["HF_HOME"] = str(hf_cache)
os.environ["HF_ENDPOINT"] = req.get("hf_endpoint") or "https://hf-mirror.com"

def progress(pct, phase):
    print(f"MIRA_PROGRESS {json.dumps({'step': int(pct), 'total': 100, 'pct': pct, 'phase': phase}, ensure_ascii=False)}", flush=True)

if raw.startswith("https://") or raw.startswith("http://"):
    from urllib.parse import urlparse
    parsed = urlparse(raw)
    fname = Path(parsed.path).name or "model.safetensors"
    dest_dir = ms_cache / "models" / "custom" / Path(fname).stem
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / fname
    progress(15, f"downloading {fname}")
    urllib.request.urlretrieve(raw, dest)
    progress(100, "completed")
    print(f"[mira-dl] saved {dest}", flush=True)
    sys.exit(0)

repo_id = raw.removeprefix("modelscope:").removeprefix("hf:")
explicit_hf = raw.startswith("hf:")
used_ms = False
if not explicit_hf and "/" in repo_id:
    try:
        probe = urllib.request.Request(f"https://www.modelscope.cn/api/v1/models/{repo_id}", headers={"User-Agent": "Mira/0.1"})
        with urllib.request.urlopen(probe, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8", errors="ignore"))
            if data.get("Code") == 200:
                from modelscope import snapshot_download
                progress(20, f"downloading {repo_id} via ModelScope")
                print(f"[mira-dl] downloading {repo_id} via ModelScope...", flush=True)
                p = snapshot_download(repo_id, cache_dir=str(ms_cache))
                progress(100, "completed")
                print(f"[mira-dl] ModelScope ready -> {p}", flush=True)
                used_ms = True
    except Exception as exc:
        print(f"[mira-dl] ModelScope fallback to HF mirror: {exc}", flush=True)

if not used_ms:
    from huggingface_hub import snapshot_download
    progress(25, f"downloading {repo_id} via {os.environ['HF_ENDPOINT']}")
    print(f"[mira-dl] downloading {repo_id} via {os.environ['HF_ENDPOINT']}...", flush=True)
    token = None if os.environ["HF_ENDPOINT"].rstrip("/") == "https://huggingface.co" else False
    p = snapshot_download(repo_id, cache_dir=str(hf_cache / "hub"), token=token)
    progress(100, "completed")
    print(f"[mira-dl] HF ready -> {p}", flush=True)
"#;

            let remote_pid = format!("/tmp/mira-dl-{job_id_bg}.pgid");
            let remote_cmd = format!(
                "UV_BIN=$({uv_expr}); \
                 if [ -x \"$UV_BIN\" ]; then \
                   setsid -w bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ \"$UV_BIN\" run --with modelscope --with huggingface_hub python3 -c {py}; \
                 else \
                   setsid -w bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ python3 -c {py}; \
                 fi; \
                 rc=$?; rm -f {remote_pid}; exit $rc",
                py = shell_quote(script),
            );
            let child_res = ssh_command(&host, 10, &remote_cmd)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn();

            let mut child = match child_res {
                Ok(c) => c,
                Err(err) => {
                    let msg = format!("failed to start remote download: {err}");
                    if let Err(commit_err) = runner
                        .ledger
                        .record_job_commit(JobRecord {
                            id: job_id_bg.clone(),
                            modality: "download".to_string(),
                            node: resolved_node_id.clone(),
                            model: repo_or_url.clone(),
                            status: "failed".to_string(),
                            created_at,
                            finished_at: Some(Utc::now().to_rfc3339()),
                            duration_ms: Some(started.elapsed().as_millis() as i64),
                            ttft_ms: None,
                            prompt_tokens: None,
                            completion_tokens: None,
                            tok_per_sec: None,
                            rtf: None,
                            peak_vram_mb: None,
                            avg_power_w: None,
                            gpu_seconds: None,
                            estimated_cu: None,
                            artifact_path: None,
                            summary: Some("remote-download".to_string()),
                            error: Some(msg.clone()),
                            delivery_state: None,
                            remote_handle: None,
                            request_mode: None,
                            queue_load_ms: None,
                            first_visible_ms: None,
                            output_chars: None,
                        })
                        .await
                    {
                        warn!(job_id = %job_id_bg, %commit_err, "failed to commit remote download spawn failure");
                    }
                    runner.jobs.finish_job_with_cleanup(
                        &job_id_bg,
                        "failed",
                        Vec::new(),
                        Some(msg),
                        true,
                    );
                    guard.disarm();
                    return;
                }
            };
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(payload.as_bytes()).await;
                let _ = stdin.shutdown().await;
            }

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let j_out = Arc::clone(&runner.jobs);
            let id_out = job_id_bg.clone();
            let t_out = tokio::spawn(async move {
                if let Some(s) = stdout {
                    let mut lines = BufReader::new(s).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
                            && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                        {
                            let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            let phase = val
                                .get("phase")
                                .and_then(|v| v.as_str())
                                .unwrap_or("downloading")
                                .to_string();
                            j_out.set_progress(&id_out, pct, phase);
                        }
                        j_out.push_log(&id_out, line);
                    }
                }
            });
            let j_err = Arc::clone(&runner.jobs);
            let id_err = job_id_bg.clone();
            let t_err = tokio::spawn(async move {
                if let Some(s) = stderr {
                    let mut lines = BufReader::new(s).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        j_err.push_log(&id_err, line);
                    }
                }
            });

            let mut cancelled = false;
            let mut cleanup_ok = true;
            let exit_ok = tokio::select! {
                st = child.wait() => st.map(|s| s.success()).unwrap_or(false),
                _ = cancel_rx.changed() => {
                    cancelled = true;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    cleanup_ok = WslRunner::stop_remote_download(&host, &remote_pid).await;
                    false
                }
            };
            let _ = t_out.await;
            let _ = t_err.await;
            if !cancelled && *cancel_rx.borrow() {
                cancelled = true;
            }

            let (status, err) = if cancelled {
                (
                    "cancelled".to_string(),
                    Some(if cleanup_ok { "cancelled by user" } else { "Remote download shutdown unconfirmed. Check the SSH node before retrying." }.to_string()),
                )
            } else if exit_ok {
                let _ = runner
                    .inspect_cache_for_node(Some(&resolved_node_id), false)
                    .await;
                ("succeeded".to_string(), None)
            } else {
                (
                    "failed".to_string(),
                    Some("remote SSH model download failed".to_string()),
                )
            };
            if let Err(commit_err) = runner
                .ledger
                .record_job_commit(JobRecord {
                    id: job_id_bg.clone(),
                    modality: "download".to_string(),
                    node: resolved_node_id,
                    model: repo_or_url,
                    status: status.clone(),
                    created_at,
                    finished_at: Some(Utc::now().to_rfc3339()),
                    duration_ms: Some(started.elapsed().as_millis() as i64),
                    ttft_ms: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    tok_per_sec: None,
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: None,
                    estimated_cu: None,
                    artifact_path: None,
                    summary: Some("remote-download".to_string()),
                    error: err.clone(),
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await
            {
                warn!(job_id = %job_id_bg, %commit_err, "failed to commit remote download job record");
            }
            runner
                .jobs
                .finish_job_with_cleanup(&job_id_bg, &status, Vec::new(), err, cleanup_ok);
            guard.disarm();
        });

        Ok(job_id)
    }

    /// Check available remote disk space (`df -BG`) before model downloads or warm runs;
    /// if below `min_free_gb`, auto-prune the remote LRU model cache before proceeding.
    pub(crate) async fn ensure_remote_disk_space(
        &self,
        node_id: Option<&str>,
        job_id: Option<&str>,
        cfg: &NodeConfig,
        host: &str,
        min_free_gb: u64,
    ) {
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
            if let Some(jid) = job_id {
                self.jobs.push_log(jid, msg);
            }
            if let Ok(report) = self.inspect_cache_for_node(node_id, true).await
                && !report.pruned.is_empty()
                && let Some(jid) = job_id
            {
                self.jobs.push_log(
                    jid,
                    format!(
                        "[mira-wsl] pruned {} cached model(s): {}",
                        report.pruned.len(),
                        report.pruned.join(", ")
                    ),
                );
            }
        }
    }
}

#[cfg(all(test, unix))]
#[test]
fn remote_delete_rechecks_snapshot_and_preserves_shared_weights() {
    use std::fs;
    use std::io::Write;
    use std::os::unix::fs::symlink;
    use std::path::Path;
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("mira-delete-{}", Uuid::new_v4()));
    let cache = dir.join("cache");
    let model = cache.join("modelscope/models/test/model");
    let sibling = cache.join("hf/hub/models--test--other");
    fs::create_dir_all(&model).unwrap();
    fs::create_dir_all(&sibling).unwrap();
    let weights = model.join("weights");
    fs::write(&weights, b"model").unwrap();

    // Run the exact SSH command locally, with a disposable cache and no SSH server.
    let run = |permanent: bool, snapshot: Option<&str>| {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(format!("python3 -c {}", shell_quote(REMOTE_DELETE)))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let input = serde_json::json!({
            "cache_dir": cache, "target": "test/model", "node": "test", "host": "test.invalid",
            "permanent": permanent, "expected_snapshot": snapshot,
        });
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
