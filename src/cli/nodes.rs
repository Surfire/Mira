use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::Subcommand;
use mira::config::expand_tilde;
use mira::gateway;

use super::client::{CliContext, CliError, DaemonClient};

pub const EMBEDDED_SKILL_MD: &str = include_str!("../../skills/mira/SKILL.md");

#[derive(Subcommand, Debug)]
pub enum SkillAction {
    /// Print the embedded Mira SKILL.md to stdout
    Show,
    /// Install Mira SKILL.md into agent skill directories (Pi, Agents, Claude, Codex)
    Install {
        /// Target agent directory: auto, pi, agents, claude, codex, or all
        #[arg(long, default_value = "auto")]
        target: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum NodesAction {
    /// List configured compute nodes and live status
    List,
    /// Probe connectivity and hardware readiness for a saved node
    Probe {
        /// Node ID (e.g. mac_local, wsl_cuda, colab)
        id: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum ModelsAction {
    /// List unified model catalog across Mac, WSL CUDA, and Colab
    List {
        /// Optional node filter (mac_local, wsl_cuda, colab)
        #[arg(long)]
        node: Option<String>,
        /// Refresh remote WSL cache over SSH before listing
        #[arg(long)]
        refresh_wsl: bool,
    },
    /// Register a custom model (and optionally download weights in background)
    Add {
        /// Target node (mac_local, wsl_cuda, colab)
        #[arg(long)]
        node: String,
        /// Modality (chat, image, video, music, voice)
        #[arg(long)]
        modality: String,
        /// HuggingFace/ModelScope owner/repo or https:// URL
        repo_or_url: String,
        /// Optional display name
        #[arg(long)]
        name: Option<String>,
        /// Optional default inference steps
        #[arg(long)]
        steps: Option<u32>,
        /// Optional default guidance scale
        #[arg(long)]
        guidance: Option<f32>,
        /// Immediately start a background download (ModelScope-first)
        #[arg(long)]
        download: bool,
    },
    /// Delete a custom model entry and optionally remove cached weights
    Delete {
        /// Target node (mac_local, wsl_cuda, colab)
        #[arg(long)]
        node: String,
        /// Model ID or repo identifier
        id: String,
        /// Also delete cached weight files inside the node's cache root
        #[arg(long)]
        delete_files: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum ColabAction {
    /// Show live Colab gate state, GPU priority chain, and CU balance
    Status,
    /// Wake the Colab GPU VM using configured or overridden accelerator priority
    Wake {
        /// Comma-separated accelerator priority (e.g. G4,H100,A100)
        #[arg(long)]
        accelerator_order: Option<String>,
        /// Seconds to wait before falling back to next accelerator
        #[arg(long)]
        fallback_timeout_secs: Option<u64>,
        /// Idle auto-shutdown timeout in minutes
        #[arg(long)]
        idle_timeout_min: Option<u32>,
        /// Optional profile override
        #[arg(long)]
        profile: Option<String>,
    },
    /// Stop the active Colab GPU session immediately (0 CU/hr)
    Stop,
    /// Control the remote Colab 27B VLM (load, sleep, unload, wake, status)
    Vlm {
        /// Action: load, sleep, unload, wake, or status
        action: String,
    },
    /// Trigger 0-CU Colab Google Drive cache synchronization
    Prepare,
}

pub async fn run_status(ctx: &CliContext) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let data = client
        .get_json("/api/overview", Duration::from_secs(5))
        .await?;

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        println!(
            "Mira v{} @ {}",
            data.get("version").and_then(|v| v.as_str()).unwrap_or("?"),
            client.base_url
        );
        if let Some(mac) = data.pointer("/telemetry/mac") {
            println!(
                "Mac Memory: {:.1}/{:.1} GB (wired {:.1} GB, compressed {:.1} GB, thermal={})",
                mac.get("used_gb").and_then(|v| v.as_f64()).unwrap_or(0.0),
                mac.get("total_gb").and_then(|v| v.as_f64()).unwrap_or(0.0),
                mac.get("wired_gb").and_then(|v| v.as_f64()).unwrap_or(0.0),
                mac.get("compressed_gb")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                mac.get("thermal_state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?"),
            );
        }
        if let Some(models) = data.pointer("/telemetry/models").and_then(|v| v.as_array()) {
            println!("Local Models ({}):", models.len());
            for m in models {
                println!(
                    "  - {:40} [{}] port={} pin={}",
                    m.get("model_id").and_then(|v| v.as_str()).unwrap_or("?"),
                    m.get("state").and_then(|v| v.as_str()).unwrap_or("?"),
                    m.get("port").and_then(|v| v.as_u64()).unwrap_or(0),
                    m.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false),
                );
            }
        }
        if let Some(wsl) = data.pointer("/telemetry/wsl")
            && wsl.get("enabled").and_then(|v| v.as_bool()) == Some(true)
        {
            println!(
                "WSL CUDA: reachable={} gpu={} vram={:.0}/{:.0} MiB power={:.1}W",
                wsl.get("reachable")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                wsl.get("gpu_name").and_then(|v| v.as_str()).unwrap_or("-"),
                wsl.get("vram_used_mb")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                wsl.get("vram_total_mb")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                wsl.get("power_w").and_then(|v| v.as_f64()).unwrap_or(0.0),
            );
        }
    }
    Ok(())
}

pub(crate) fn cache_entry_size_gb(entry: &serde_json::Value) -> f64 {
    entry
        .get("size_mb")
        .and_then(|v| v.as_f64())
        .map(|mb| mb / 1024.0)
        .or_else(|| entry.get("size_gb").and_then(|v| v.as_f64()))
        .unwrap_or(0.0)
}

pub(crate) fn parse_node_probe_response(data: &serde_json::Value) -> (bool, &str) {
    let reachable = data
        .get("reachable")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let summary = data
        .get("summary")
        .or_else(|| data.get("detail"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    (reachable, summary)
}

pub(crate) async fn fetch_wsl_cache_report(
    client: &DaemonClient,
    prune: bool,
) -> Result<serde_json::Value> {
    if prune {
        client
            .post_json("/api/wsl/cache", None, Duration::from_secs(30))
            .await
    } else {
        client
            .get_json("/api/wsl/cache", Duration::from_secs(30))
            .await
    }
}

pub async fn run_cache(ctx: &CliContext, prune: bool) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let report = fetch_wsl_cache_report(&client, prune).await?;

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let total_gb = report
            .get("total_gb")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let max_gb = report.get("max_gb").and_then(|v| v.as_f64()).unwrap_or(0.0);
        println!("WSL Model Cache: {total_gb:.2} / {max_gb:.2} GB (prune={prune})");
        if let Some(entries) = report.get("entries").and_then(|v| v.as_array()) {
            for e in entries {
                println!(
                    "  - {:48} {:6.2} GB",
                    e.get("name").and_then(|v| v.as_str()).unwrap_or("?"),
                    cache_entry_size_gb(e),
                );
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        if let Some(pruned) = report.get("pruned").and_then(|v| v.as_array())
            && !pruned.is_empty()
        {
            let names: Vec<&str> = pruned.iter().filter_map(|v| v.as_str()).collect();
            println!("Pruned ({}): {}", names.len(), names.join(", "));
        }
    }
    Ok(())
}

pub async fn run_update(ctx: &CliContext) -> Result<()> {
    let result = gateway::check_github_release(None).await;
    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        println!("Mira v{} ({})", result.current, gateway::MIRA_SLOGAN_EN);
        match result.status.as_str() {
            "update_available" => {
                println!(
                    "Update available: v{} -> v{}",
                    result.current,
                    result.latest.as_deref().unwrap_or("?")
                );
                println!("Release: {}", result.release_url);
                if let Some(notes) = &result.release_notes {
                    println!("\nRelease notes:\n{notes}");
                }
                println!(
                    "\nUpgrade instructions:\n  git pull && cargo install --path . --locked\n  # or download binaries from {}",
                    result.release_url
                );
            }
            "no_releases" => {
                println!(
                    "No published GitHub Releases yet — you are running v{}.",
                    result.current
                );
                println!("Releases page: {}", result.release_url);
            }
            "up_to_date" => {
                println!(
                    "You are up to date (current: v{}, latest: v{}).",
                    result.current,
                    result.latest.as_deref().unwrap_or(&result.current)
                );
                println!("Releases page: {}", result.release_url);
            }
            _ => {
                println!(
                    "Could not check GitHub Releases ({}).",
                    result.release_notes.as_deref().unwrap_or("unknown error")
                );
                println!("Check manually at: {}", result.release_url);
            }
        }
    }
    Ok(())
}

pub async fn run_nodes(ctx: &CliContext, action: Option<NodesAction>) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    match action.unwrap_or(NodesAction::List) {
        NodesAction::List => {
            let data = client
                .get_json("/api/nodes", Duration::from_secs(10))
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else if let Some(nodes) = data.get("nodes").and_then(|v| v.as_array()) {
                println!("Compute Nodes ({}):", nodes.len());
                for n in nodes {
                    println!(
                        "  - {:12} {:10} enabled={:<5} status={:<10} {}",
                        n.get("id").and_then(|v| v.as_str()).unwrap_or("?"),
                        n.get("kind").and_then(|v| v.as_str()).unwrap_or("?"),
                        n.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
                        n.get("status").and_then(|v| v.as_str()).unwrap_or("?"),
                        n.get("summary")
                            .or_else(|| n.get("label"))
                            .and_then(|v| v.as_str())
                            .unwrap_or(""),
                    );
                }
            }
        }
        NodesAction::Probe { id } => {
            let data = client
                .post_json(
                    &format!("/api/nodes/{id}/probe"),
                    None,
                    Duration::from_secs(20),
                )
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let (reachable, summary) = parse_node_probe_response(&data);
                println!(
                    "Node '{id}' probe: {} {}",
                    if reachable { "OK" } else { "FAILED" },
                    summary
                );
            }
        }
    }
    Ok(())
}

pub async fn run_models(ctx: &CliContext, action: Option<ModelsAction>) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    match action.unwrap_or(ModelsAction::List {
        node: None,
        refresh_wsl: false,
    }) {
        ModelsAction::List { node, refresh_wsl } => {
            let path = if refresh_wsl {
                "/api/catalog?refresh_wsl=true"
            } else {
                "/api/catalog"
            };
            let data = client.get_json(path, Duration::from_secs(30)).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let models = data
                    .get("models")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let filter = node.as_deref().map(|s| s.to_ascii_lowercase());
                let filtered: Vec<&serde_json::Value> = models
                    .iter()
                    .filter(|m| {
                        filter.as_deref().is_none_or(|f| {
                            m.get("node")
                                .and_then(|v| v.as_str())
                                .is_some_and(|n| n.eq_ignore_ascii_case(f))
                        })
                    })
                    .collect();
                println!("Unified Model Catalog ({}):", filtered.len());
                for m in filtered {
                    let size = m
                        .get("size_gb")
                        .and_then(|v| v.as_f64())
                        .map(|g| format!("{g:.2}GB"))
                        .unwrap_or_else(|| "-".to_string());
                    println!(
                        "  - {:10} {:6} {:14} {:8} {}",
                        m.get("node").and_then(|v| v.as_str()).unwrap_or("?"),
                        m.get("modality").and_then(|v| v.as_str()).unwrap_or("?"),
                        m.get("status").and_then(|v| v.as_str()).unwrap_or("?"),
                        size,
                        m.get("id").and_then(|v| v.as_str()).unwrap_or("?"),
                    );
                }
            }
        }
        ModelsAction::Add {
            node,
            modality,
            repo_or_url,
            name,
            steps,
            guidance,
            download,
        } => {
            let body = serde_json::json!({
                "node": node,
                "modality": modality,
                "repo_or_url": repo_or_url,
                "name": name,
                "default_steps": steps,
                "default_guidance": guidance,
                "download_now": download,
            });
            let data = client
                .post_json("/api/catalog/add", Some(&body), Duration::from_secs(30))
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Added model '{}' on {} (job_id={})",
                    data.pointer("/model/id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?"),
                    data.pointer("/model/node")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?"),
                    data.get("job_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("none"),
                );
            }
        }
        ModelsAction::Delete {
            node,
            id,
            delete_files,
        } => {
            let data = client
                .delete_json(
                    "/api/catalog/item",
                    &[
                        ("node", node.as_str()),
                        ("id", id.as_str()),
                        ("delete_files", if delete_files { "true" } else { "false" }),
                    ],
                    Duration::from_secs(30),
                )
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Deleted '{}' on {} (removed_custom={}, deleted_files={})",
                    id,
                    node,
                    data.get("removed_custom")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    data.get("deleted_files")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                );
            }
        }
    }
    Ok(())
}

pub async fn run_gpu_share(ctx: &CliContext, percent: Option<u8>) -> Result<()> {
    if let Some(p) = percent
        && !(50..=100).contains(&p)
    {
        return Err(CliError::Usage(format!(
            "gpu-share percent must be between 50 and 100 (got {p})"
        ))
        .into());
    }
    let client = DaemonClient::from_context(ctx)?;
    match percent {
        None => {
            let data = client.get_gpu_share().await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let share = data
                    .get("gpu_share")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(100);
                println!("Splash GPU share: {share}%");
            }
        }
        Some(p) => {
            let data = client.set_gpu_share(p).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let share = data
                    .get("gpu_share")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(u64::from(p));
                let applied = data
                    .get("applied")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                let skipped = data
                    .get("skipped")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                let failed = data
                    .get("failed")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                let persisted = data
                    .get("persisted")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                println!(
                    "Splash GPU share: {share}% (applied={applied}, skipped={skipped}, failed={failed}, persisted={persisted})"
                );
            }
        }
    }
    Ok(())
}

pub async fn run_colab(ctx: &CliContext, action: Option<ColabAction>) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    match action.unwrap_or(ColabAction::Status) {
        ColabAction::Status => {
            let data = client
                .get_json("/api/colab/status", Duration::from_secs(15))
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Colab Gate: state={} reachable={} profile={} cu_balance={} cu_today={}",
                    data.get("state").and_then(|v| v.as_str()).unwrap_or("?"),
                    data.get("reachable")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    data.get("profile").and_then(|v| v.as_str()).unwrap_or("-"),
                    data.get("cu_balance")
                        .and_then(|v| v.as_f64())
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "-".to_string()),
                    data.get("cu_today")
                        .and_then(|v| v.as_f64())
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "-".to_string()),
                );
            }
        }
        ColabAction::Wake {
            accelerator_order,
            fallback_timeout_secs,
            idle_timeout_min,
            profile,
        } => {
            let mut body = serde_json::Map::new();
            if let Some(order) = accelerator_order {
                let list: Vec<String> = order
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                body.insert("accelerator_order".to_string(), serde_json::json!(list));
            }
            if let Some(t) = fallback_timeout_secs {
                body.insert("fallback_timeout_secs".to_string(), serde_json::json!(t));
            }
            if let Some(m) = idle_timeout_min {
                body.insert("idle_timeout_min".to_string(), serde_json::json!(m));
            }
            if let Some(p) = profile {
                body.insert("profile".to_string(), serde_json::json!(p));
            }
            let payload = serde_json::Value::Object(body);
            let data = client
                .post_json("/api/colab/wake", Some(&payload), Duration::from_secs(20))
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Colab wake requested: state={} profile={}",
                    data.get("state")
                        .and_then(|v| v.as_str())
                        .unwrap_or("waking"),
                    data.get("profile").and_then(|v| v.as_str()).unwrap_or("-"),
                );
            }
        }
        ColabAction::Stop => {
            let data = client
                .post_json("/api/colab/stop", None, Duration::from_secs(20))
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Colab stop requested: state={}",
                    data.get("state")
                        .and_then(|v| v.as_str())
                        .unwrap_or("stopped"),
                );
            }
        }
        ColabAction::Vlm { action } => {
            let act = action.trim().to_ascii_lowercase();
            if !matches!(
                act.as_str(),
                "load" | "sleep" | "unload" | "wake" | "status"
            ) {
                return Err(CliError::Usage(format!(
                    "unsupported Colab VLM action '{act}' (expected load, sleep, unload, wake, or status)"
                ))
                .into());
            }
            let data = if act == "status" {
                client
                    .get_json("/api/colab/vlm/status", Duration::from_secs(15))
                    .await?
            } else {
                client
                    .post_json(
                        &format!("/api/colab/vlm/{act}"),
                        None,
                        Duration::from_secs(900),
                    )
                    .await?
            };
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Colab VLM ({act}): state={}",
                    data.get("state")
                        .or_else(|| data.get("status"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("ok"),
                );
            }
        }
        ColabAction::Prepare => {
            let data = client
                .post_json("/api/colab/prepare", None, Duration::from_secs(20))
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Started 0-CU Colab GDrive cache sync job: {}",
                    data.get("job_id").and_then(|v| v.as_str()).unwrap_or("?"),
                );
            }
        }
    }
    Ok(())
}

pub fn run_skill(ctx: &CliContext, action: Option<SkillAction>) -> Result<()> {
    match action.unwrap_or(SkillAction::Show) {
        SkillAction::Show => {
            if ctx.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "name": "mira",
                        "content": EMBEDDED_SKILL_MD,
                    }))?
                );
            } else {
                print!("{EMBEDDED_SKILL_MD}");
            }
        }
        SkillAction::Install { target } => {
            let targets = resolve_skill_targets(&target)?;
            if targets.is_empty() {
                return Err(CliError::Usage(
                    "no agent skill directories detected; pass --target pi|agents|claude|codex|all"
                        .to_string(),
                )
                .into());
            }
            let mut installed = Vec::new();
            for dir in targets {
                fs::create_dir_all(&dir)?;
                let skill_file = dir.join("SKILL.md");
                fs::write(&skill_file, EMBEDDED_SKILL_MD)?;
                installed.push(skill_file.display().to_string());
                if !ctx.json {
                    println!("Installed Mira skill -> {}", skill_file.display());
                }
            }
            if ctx.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "installed": installed,
                    }))?
                );
            }
        }
    }
    Ok(())
}

fn resolve_skill_targets(target: &str) -> Result<Vec<PathBuf>> {
    let all_pairs = [
        ("pi", "~/.pi/agent", "~/.pi/agent/skills/mira"),
        ("agents", "~/.agents", "~/.agents/skills/mira"),
        ("claude", "~/.claude", "~/.claude/skills/mira"),
        ("codex", "~/.codex", "~/.codex/skills/mira"),
    ];
    match target.trim().to_ascii_lowercase().as_str() {
        "auto" => {
            let mut dirs = Vec::new();
            for (_, root, dest) in all_pairs {
                if expand_tilde(root).exists() {
                    dirs.push(expand_tilde(dest));
                }
            }
            if dirs.is_empty() {
                dirs.push(expand_tilde("~/.agents/skills/mira"));
            }
            Ok(dirs)
        }
        "all" => Ok(all_pairs
            .iter()
            .map(|(_, _, dest)| expand_tilde(dest))
            .collect()),
        other => all_pairs
            .iter()
            .find(|(name, _, _)| *name == other)
            .map(|(_, _, dest)| vec![expand_tilde(dest)])
            .ok_or_else(|| {
                CliError::Usage(format!(
                    "unsupported skill target '{other}'; expected auto, pi, agents, claude, codex, or all"
                ))
                .into()
            }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mira::config::MiraConfig;

    #[test]
    fn cache_entry_size_gb_prefers_size_mb_and_falls_back_to_size_gb() {
        let from_mb = serde_json::json!({ "name": "a", "size_mb": 2048.0 });
        assert!((cache_entry_size_gb(&from_mb) - 2.0).abs() < 1e-6);

        let from_gb = serde_json::json!({ "name": "b", "size_gb": 3.5 });
        assert!((cache_entry_size_gb(&from_gb) - 3.5).abs() < 1e-6);

        let missing = serde_json::json!({ "name": "c" });
        assert_eq!(cache_entry_size_gb(&missing), 0.0);
    }

    #[test]
    fn node_probe_parser_uses_reachable_and_summary() {
        let offline = serde_json::json!({
            "ok": true,
            "reachable": false,
            "summary": "SSH failed: connection refused"
        });
        assert_eq!(
            parse_node_probe_response(&offline),
            (false, "SSH failed: connection refused")
        );

        let online = serde_json::json!({
            "ok": true,
            "reachable": true,
            "summary": "RTX 4070 Ti SUPER"
        });
        assert_eq!(
            parse_node_probe_response(&online),
            (true, "RTX 4070 Ti SUPER")
        );

        let legacy = serde_json::json!({
            "reachable": true,
            "detail": "legacy detail"
        });
        assert_eq!(parse_node_probe_response(&legacy), (true, "legacy detail"));
    }

    #[tokio::test]
    async fn cache_prune_uses_post_endpoint_instead_of_get_query() {
        use axum::{Json, Router, http::StatusCode, routing::get};

        let app = Router::new().route(
            "/api/wsl/cache",
            get(
                |axum::extract::Query(q): axum::extract::Query<
                    std::collections::HashMap<String, String>,
                >| async move {
                    if q.get("prune").map(String::as_str) == Some("true") {
                        return (
                            StatusCode::METHOD_NOT_ALLOWED,
                            Json(serde_json::json!({ "error": "use POST" })),
                        );
                    }
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "total_gb": 2.0,
                            "max_gb": 80,
                            "entries": [{ "name": "models--a", "size_mb": 2048.0 }],
                            "pruned": []
                        })),
                    )
                },
            )
            .post(|| async {
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "total_gb": 0.5,
                        "max_gb": 80,
                        "entries": [{ "name": "models--b", "size_mb": 512.0 }],
                        "pruned": ["models--a"]
                    })),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let inspected = fetch_wsl_cache_report(&client, false).await.unwrap();
        assert_eq!(inspected["entries"][0]["name"], "models--a");
        assert!((cache_entry_size_gb(&inspected["entries"][0]) - 2.0).abs() < 1e-6);

        let pruned = fetch_wsl_cache_report(&client, true).await.unwrap();
        assert_eq!(pruned["pruned"][0], "models--a");
        assert!((cache_entry_size_gb(&pruned["entries"][0]) - 0.5).abs() < 1e-6);

        server.abort();
    }

    #[tokio::test]
    async fn gpu_share_client_gets_sets_and_validates_bounds() {
        use axum::{Json, Router, http::StatusCode, routing::get};
        use std::sync::{
            Arc,
            atomic::{AtomicU8, Ordering},
        };

        let share = Arc::new(AtomicU8::new(100));
        let share_get = Arc::clone(&share);
        let share_post = Arc::clone(&share);

        let app = Router::new().route(
            "/api/llm/gpu-share",
            get(move || {
                let s = Arc::clone(&share_get);
                async move {
                    Json(serde_json::json!({
                        "ok": true,
                        "gpu_share": s.load(Ordering::SeqCst),
                    }))
                }
            })
            .post(move |Json(body): Json<serde_json::Value>| {
                let s = Arc::clone(&share_post);
                async move {
                    let pct = body.get("gpu_share").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                    if !(50..=100).contains(&pct) {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({ "error": { "message": "out of range" } })),
                        );
                    }
                    s.store(pct, Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "gpu_share": pct,
                            "applied": ["incoai/Qwen4-35B-A3B-Splash"],
                            "skipped": [],
                            "failed": [],
                            "persisted": true,
                        })),
                    )
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let initial = client.get_gpu_share().await.unwrap();
        assert_eq!(initial["gpu_share"], 100);

        let err_low = client.set_gpu_share(40).await.unwrap_err();
        assert_eq!(
            super::super::client::exit_code_and_kind(&err_low),
            (super::super::client::EXIT_USAGE, "usage")
        );

        let updated = client.set_gpu_share(75).await.unwrap();
        assert_eq!(updated["gpu_share"], 75);
        assert_eq!(updated["persisted"], true);
        assert_eq!(client.get_gpu_share().await.unwrap()["gpu_share"], 75);

        server.abort();
    }
}
