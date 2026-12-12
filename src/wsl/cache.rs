use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::warn;
use uuid::Uuid;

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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslCacheReport {
    pub cache_dir: String,
    pub max_gb: u64,
    pub total_gb: f64,
    pub entries: Vec<WslCacheEntry>,
    pub pruned: Vec<String>,
}

impl WslRunner {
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
print(json.dumps(dict(
    cache_dir=str(root),
    max_gb=max_gb,
    total_gb=round(total / (1024**3), 2),
    entries=[dict(name=e["name"], size_mb=round(e["size_bytes"] / (1024**2), 1), mtime=e["mtime"]) for e in entries],
    pruned=pruned,
)))
'"#;
        let mut child = ssh_command(&host, 8, py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("ssh cache inspection failed")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&stdin_payload).await?;
            stdin.shutdown().await?;
        }
        let out = child
            .wait_with_output()
            .await
            .context("ssh cache inspection wait failed")?;
        if !out.status.success() {
            return Err(anyhow!(
                "remote cache inspection failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let report: WslCacheReport = serde_json::from_slice(&out.stdout)
            .context("failed to parse remote cache report JSON")?;
        self.store_cached_report(&resolved_id, report.clone());
        Ok(report)
    }

    /// Safely delete a single validated model directory strictly anchored inside remote `model_cache_dir`.
    pub async fn delete_cached_model(&self, model_id: &str) -> Result<bool> {
        self.delete_cached_model_for_node(None, model_id).await
    }

    pub async fn delete_cached_model_for_node(
        &self,
        node_id: Option<&str>,
        model_id: &str,
    ) -> Result<bool> {
        let trimmed = model_id.trim();
        if trimmed.is_empty()
            || trimmed.contains("..")
            || trimmed.contains('\0')
            || trimmed.starts_with('/')
            || trimmed.starts_with('\\')
        {
            return Err(anyhow!("invalid WSL model id '{model_id}'"));
        }
        let (resolved_id, cfg, host) = self.require_cfg_for(node_id)?;
        let cache_dir = cfg
            .model_cache_dir
            .clone()
            .unwrap_or_else(|| "~/.cache/mira/models".to_string());
        let payload = serde_json::json!({
            "cache_dir": cache_dir,
            "target": trimmed,
        })
        .to_string();

        let py = r#"python3 -c '
import json, os, shutil, sys
from pathlib import Path

req = json.loads(sys.stdin.read())
root = Path(os.path.expanduser(req["cache_dir"])).resolve()
raw = req["target"].strip()
if not raw or ".." in raw or "\x00" in raw or raw.startswith("/"):
    raise SystemExit("invalid target")

candidates = []
hub = root / "hf" / "hub"
ms_models = root / "modelscope" / "models"

if raw.startswith("models--"):
    candidates.append(hub / raw)
elif raw.startswith("modelscope/"):
    rel = raw[len("modelscope/"):]
    parts = [p for p in rel.split("/") if p]
    if len(parts) == 2:
        candidates.append(ms_models / parts[0] / parts[1])
        candidates.append(ms_models / f"{parts[0]}--{parts[1]}")
elif "/" in raw:
    parts = [p for p in raw.split("/") if p]
    if len(parts) == 2:
        candidates.append(ms_models / parts[0] / parts[1])
        candidates.append(ms_models / f"{parts[0]}--{parts[1]}")
        candidates.append(hub / f"models--{parts[0]}--{parts[1]}")

deleted = False
for c in candidates:
    if not c.exists():
        continue
    resolved = c.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        continue
    if resolved == root or resolved == hub or resolved == ms_models:
        continue
    shutil.rmtree(resolved, ignore_errors=False)
    deleted = True

print(json.dumps({"deleted": deleted}))
'"#;

        let mut child = ssh_command(&host, 8, py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("failed to spawn ssh for WSL cache deletion")?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let out = child
            .wait_with_output()
            .await
            .context("ssh cache deletion failed")?;
        if !out.status.success() {
            return Err(anyhow!(
                "remote cache deletion failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let parsed: serde_json::Value = serde_json::from_slice(&out.stdout)
            .context("invalid JSON response from remote cache deletion")?;
        let deleted = parsed
            .get("deleted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if deleted {
            let _ = self.inspect_cache_for_node(Some(&resolved_id), false).await;
        }
        Ok(deleted)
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
    p = snapshot_download(repo_id, cache_dir=str(hf_cache / "hub"))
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
                    let kill_cmd = format!(
                        "if [ -f {remote_pid} ]; then PGID=$(cat {remote_pid}); kill -TERM -$PGID 2>/dev/null || true; sleep 1; kill -KILL -$PGID 2>/dev/null || true; rm -f {remote_pid}; fi"
                    );
                    cleanup_ok = matches!(
                        ssh_command(&host, 5, &kill_cmd).output().await,
                        Ok(out) if out.status.success()
                    );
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
                    Some("cancelled by user".to_string()),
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
