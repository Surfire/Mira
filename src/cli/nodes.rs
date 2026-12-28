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
    /// Install Mira SKILL.md into agent skill directories (Pi, Agents, Claude, Codex, Antigravity)
    Install {
        /// Target agent directory: auto, pi, agents, claude, codex, antigravity, or all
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
pub enum LorasAction {
    /// List installed LoRA files discovered on disk (with optional model scope hint and trigger words)
    List {
        /// Target compute node (default: wsl_cuda)
        #[arg(long)]
        node: Option<String>,
        /// Optional target model ID to prioritize matching subfolder scopes (e.g. wsl/minimax-h3-image)
        #[arg(long)]
        model: Option<String>,
        /// Force a fresh SSH scan instead of using the 60s gateway cache
        #[arg(long)]
        refresh: bool,
        /// When --model is set, return only LoRAs matching that model scope (reduces output/context size)
        #[arg(long)]
        matched_only: bool,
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
    /// Register a custom model without downloading weights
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
        /// Legacy option. Use models download instead.
        #[arg(long, hide = true)]
        download: bool,
    },
    /// Import existing local model weights in-place without copying
    Import {
        /// Existing local path to a GGUF file or MLX/Splash model directory
        path: String,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Optional display name
        #[arg(long)]
        name: Option<String>,
        /// Optional modality override (chat, image, video, music, voice)
        #[arg(long)]
        modality: Option<String>,
    },
    /// Preview a safe two-phase model deletion plan without modifying files
    DeletePlan {
        /// Model ID or repo identifier
        id: String,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Include physical weight files in the deletion plan
        #[arg(long)]
        delete_files: bool,
        /// Plan permanent deletion instead of recoverable quarantine/trash
        #[arg(long)]
        permanent: bool,
    },
    /// Delete a model registration and optionally remove exclusive weight files
    Delete {
        /// Model ID or repo identifier
        id: String,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Preview exclusive file deletion, or execute with --plan-token and --yes
        #[arg(long)]
        delete_files: bool,
        /// Permanently delete files instead of moving to recoverable quarantine/trash
        #[arg(long)]
        permanent: bool,
        /// Token from the reviewed delete-plan with the same node, model and flags
        #[arg(long, value_name = "TOKEN", requires_all = ["delete_files", "yes"])]
        plan_token: Option<String>,
        /// Confirm execution of the planned deletion (required with --delete-files)
        #[arg(long)]
        yes: bool,
    },
    /// Set the default local LLM model
    Default {
        /// Model ID to set as default
        model_id: String,
    },
    /// Preview repository files, target directory, disk space, license, and custom-code flags before downloading
    DownloadPreview {
        /// HuggingFace/ModelScope owner/repo or direct URL
        repo_or_url: String,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Optional branch/commit revision
        #[arg(long)]
        revision: Option<String>,
        /// Optional download source override (huggingface or modelscope)
        #[arg(long)]
        source: Option<String>,
        /// Optional modality hint (chat, image, video, music, voice)
        #[arg(long)]
        modality: Option<String>,
    },
    /// Download selected model weights (prints preview first unless --yes is passed)
    Download {
        /// HuggingFace/ModelScope owner/repo or direct URL
        repo_or_url: String,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Optional branch/commit revision
        #[arg(long)]
        revision: Option<String>,
        /// Optional download source override (huggingface or modelscope)
        #[arg(long)]
        source: Option<String>,
        /// Optional modality hint (chat, image, video, music, voice)
        #[arg(long)]
        modality: Option<String>,
        /// Optional display name
        #[arg(long)]
        name: Option<String>,
        /// Specific relative filenames to download (repeatable; defaults to recommended files)
        #[arg(long = "file")]
        files: Vec<String>,
        /// Confirm execution of the download (required to start downloading)
        #[arg(long)]
        yes: bool,
    },
    /// Run a real end-to-end evaluation suite against a specific model on its target node
    Test {
        /// Model ID to evaluate
        model_id: String,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Evaluation suite: quick, scenario, or standard
        #[arg(long, default_value = "quick")]
        suite: String,
        /// Scenario for --suite scenario (repeatable): reading, chinese, translation, json,
        /// arithmetic, logic, long_context, throughput, tool_calls, image_url, video_url,
        /// asr, tts, image_gen, video_gen, music_gen
        #[arg(long = "scenario")]
        scenarios: Vec<String>,
        /// Optional reasoning effort override (none, low, medium, high, xhigh)
        #[arg(long)]
        reasoning_effort: Option<String>,
        /// Explicitly allow waking a sleeping cloud node (default: false)
        #[arg(long)]
        allow_cloud_wake: bool,
    },
    /// Compare 2 or more models side-by-side on the same node
    Compare {
        /// Two or more model IDs to compare
        #[arg(required = true, num_args = 2..)]
        model_ids: Vec<String>,
        /// Target node (default: mac_local)
        #[arg(long, default_value = "mac_local")]
        node: String,
        /// Evaluation suite: quick or standard
        #[arg(long, default_value = "quick")]
        suite: String,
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

pub(crate) fn format_bytes_human(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub(crate) async fn import_catalog_model(
    client: &DaemonClient,
    node: &str,
    path: &str,
    name: Option<&str>,
    modality: Option<&str>,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "node": node,
        "path": path,
        "name": name,
        "modality": modality,
    });
    client
        .post_json("/api/catalog/import", Some(&body), Duration::from_secs(30))
        .await
}

pub(crate) async fn plan_catalog_delete(
    client: &DaemonClient,
    node: &str,
    id: &str,
    delete_files: bool,
    permanent: bool,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "node": node,
        "id": id,
        "delete_files": delete_files,
        "permanent": permanent,
    });
    client
        .post_json(
            "/api/catalog/delete-plan",
            Some(&body),
            Duration::from_secs(30),
        )
        .await
}

pub(crate) async fn execute_catalog_delete(
    client: &DaemonClient,
    plan_token: &str,
    node: &str,
    id: &str,
    delete_files: bool,
    permanent: bool,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "plan_token": plan_token,
        "node": node,
        "id": id,
        "delete_files": delete_files,
        "permanent": permanent,
        "confirm": true,
    });
    client
        .post_json(
            "/api/catalog/delete-execute",
            Some(&body),
            Duration::from_secs(60),
        )
        .await
}

pub(crate) async fn set_default_model(
    client: &DaemonClient,
    model_id: &str,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "model_id": model_id,
    });
    client
        .post_json("/api/models/default", Some(&body), Duration::from_secs(15))
        .await
}

pub(crate) async fn preview_catalog_download(
    client: &DaemonClient,
    repo_or_url: &str,
    node: &str,
    revision: Option<&str>,
    source: Option<&str>,
    modality: Option<&str>,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "repo_or_url": repo_or_url,
        "node": node,
        "revision": revision,
        "source": source,
        "modality": modality,
    });
    client
        .post_json(
            "/api/catalog/download-preview",
            Some(&body),
            Duration::from_secs(45),
        )
        .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn start_catalog_download(
    client: &DaemonClient,
    repo_or_url: &str,
    node: &str,
    revision: Option<&str>,
    source: Option<&str>,
    modality: Option<&str>,
    name: Option<&str>,
    files: &[String],
) -> Result<serde_json::Value> {
    let files_val = if files.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(files)
    };
    let body = serde_json::json!({
        "node": node,
        "repo_or_url": repo_or_url,
        "source": source,
        "revision": revision,
        "files": files_val,
        "modality": modality,
        "name": name,
        "confirm": true,
    });
    client
        .post_json(
            "/api/catalog/download",
            Some(&body),
            Duration::from_secs(45),
        )
        .await
}

pub(crate) async fn run_model_eval(
    client: &DaemonClient,
    node: &str,
    model_id: &str,
    suite: &str,
    scenarios: &[String],
    reasoning_effort: Option<&str>,
    allow_cloud_wake: bool,
) -> Result<serde_json::Value> {
    let body = serde_json::to_value(gateway::EvalRunRequest {
        node: Some(node.to_string()),
        model_id: model_id.to_string(),
        suite: Some(suite.to_string()),
        scenarios: scenarios.to_vec(),
        reasoning_effort: reasoning_effort.map(str::to_string),
        allow_cloud_wake: Some(allow_cloud_wake),
        ..Default::default()
    })?;
    client
        .post_json("/api/eval/run", Some(&body), Duration::from_secs(60))
        .await
}

pub(crate) async fn compare_model_evals(
    client: &DaemonClient,
    node: &str,
    model_ids: &[String],
    suite: &str,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "node": node,
        "model_ids": model_ids,
        "suite": suite,
    });
    client
        .post_json("/api/eval/compare", Some(&body), Duration::from_secs(60))
        .await
}

fn print_download_preview(preview: &serde_json::Value) {
    let repo = preview
        .get("repo_or_url")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let node = preview.get("node").and_then(|v| v.as_str()).unwrap_or("?");
    let source = preview
        .get("source")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let revision = preview
        .get("revision")
        .and_then(|v| v.as_str())
        .unwrap_or("main");
    let target_dir = preview
        .get("target_dir")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let disk_free = preview
        .get("disk_free_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let est_total = preview
        .get("estimated_total_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let license = preview
        .get("license")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let gated = preview
        .get("gated")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let custom_code = preview
        .get("requires_custom_code")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    println!("Download Preview for '{repo}' -> {node}:");
    println!("  Source / Rev:  {source} @ {revision}");
    println!("  Target Dir:    {target_dir}");
    println!(
        "  Est. / Free:   {} / {}",
        format_bytes_human(est_total),
        format_bytes_human(disk_free)
    );
    println!(
        "  License:       {} ({})",
        license,
        if gated { "GATED" } else { "public" }
    );
    if custom_code {
        let cc_files: Vec<&str> = preview
            .get("custom_code_files")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
        println!(
            "  WARNING:       requires custom code (disabled by default): {}",
            cc_files.join(", ")
        );
    }
    if let Some(files) = preview.get("files").and_then(|v| v.as_array()) {
        println!("  Files ({}):", files.len());
        for f in files {
            let sel = f
                .get("selected_default")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let present = f
                .get("already_present")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let name = f.get("rfilename").and_then(|v| v.as_str()).unwrap_or("?");
            let bytes = f.get("size_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
            let role = f.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let quant = f.get("quant_tag").and_then(|v| v.as_str()).unwrap_or("");
            let mark = if sel { "[x]" } else { "[ ]" };
            let extra: Vec<&str> = [
                (!role.is_empty()).then_some(role),
                (!quant.is_empty()).then_some(quant),
                present.then_some("present"),
            ]
            .into_iter()
            .flatten()
            .collect();
            let extra_str = if extra.is_empty() {
                String::new()
            } else {
                format!(" [{}]", extra.join(", "))
            };
            println!(
                "    {mark} {:48} {:>9}{extra_str}",
                name,
                format_bytes_human(bytes)
            );
        }
    }
}

pub(crate) fn format_delete_file_entry(entry: &serde_json::Value) -> Option<String> {
    if let Some(s) = entry.as_str() {
        return (!s.trim().is_empty()).then(|| s.to_string());
    }
    let obj = entry.as_object()?;
    let path = obj
        .get("path")
        .or_else(|| obj.get("canonical_path"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let mut meta = Vec::new();
    if let Some(role) = obj
        .get("role")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        meta.push(format!("[{role}]"));
    }
    if let Some(bytes) = obj.get("size_bytes").and_then(|v| v.as_u64())
        && bytes > 0
    {
        meta.push(format!("({})", format_bytes_human(bytes)));
    }
    if let Some(reason) = obj
        .get("reason")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        meta.push(reason.to_string());
    }
    if let Some(shared) = obj.get("shared_by").and_then(|v| v.as_array()) {
        let names: Vec<&str> = shared.iter().filter_map(|v| v.as_str()).collect();
        if !names.is_empty() {
            meta.push(format!("shared: {}", names.join(", ")));
        }
    }
    if meta.is_empty() {
        Some(path.to_string())
    } else {
        Some(format!("{path}  {}", meta.join(" · ")))
    }
}

fn print_delete_plan(plan: &serde_json::Value) {
    let node = plan.get("node").and_then(|v| v.as_str()).unwrap_or("?");
    let id = plan.get("id").and_then(|v| v.as_str()).unwrap_or("?");
    let blocked = plan
        .get("blocked")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let recoverable = plan
        .get("recoverable")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let logical_bytes = plan
        .get("logical_size_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let reclaimable_bytes = plan
        .get("reclaimable_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let token = plan
        .get("plan_token")
        .and_then(|v| v.as_str())
        .unwrap_or("-");

    println!("Delete Plan for '{id}' on {node}:");
    println!(
        "  Status:       {}",
        if blocked { "BLOCKED" } else { "READY" }
    );
    println!(
        "  Mode:         {}",
        if recoverable {
            "recoverable (quarantine/trash)"
        } else {
            "PERMANENT (irreversible)"
        }
    );
    println!("  Logical Size: {}", format_bytes_human(logical_bytes));
    println!("  Reclaimable:  {}", format_bytes_human(reclaimable_bytes));
    println!("  Plan Token:   {token}");

    if let Some(warning) = plan.get("warning").and_then(|v| v.as_str())
        && !warning.is_empty()
    {
        println!("  Warning:      {warning}");
    }
    if let Some(reasons) = plan.get("block_reasons").and_then(|v| v.as_array())
        && !reasons.is_empty()
    {
        println!("  Block Reasons ({}):", reasons.len());
        for r in reasons {
            if let Some(s) = r.as_str() {
                println!("    - {s}");
            }
        }
    }
    if let Some(files) = plan.get("files_to_delete").and_then(|v| v.as_array()) {
        println!("  Files to Delete ({}):", files.len());
        for f in files {
            if let Some(line) = format_delete_file_entry(f) {
                println!("    - {line}");
            }
        }
    }
    if let Some(kept) = plan.get("shared_kept_files").and_then(|v| v.as_array())
        && !kept.is_empty()
    {
        println!("  Shared Files Kept Intact ({}):", kept.len());
        for f in kept {
            if let Some(line) = format_delete_file_entry(f) {
                println!("    - {line}");
            }
        }
    }
}

fn encode_query_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "%{b:02X}");
            }
        }
    }
    out
}

pub async fn run_loras(ctx: &CliContext, action: Option<LorasAction>) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let LorasAction::List {
        node,
        model,
        refresh,
        matched_only,
    } = action.unwrap_or(LorasAction::List {
        node: None,
        model: None,
        refresh: false,
        matched_only: false,
    });
    let mut qs: Vec<String> = Vec::new();
    if let Some(ref n) = node
        && !n.trim().is_empty()
    {
        qs.push(format!("node={}", encode_query_component(n.trim())));
    }
    if let Some(ref m) = model
        && !m.trim().is_empty()
    {
        qs.push(format!("model={}", encode_query_component(m.trim())));
    }
    if refresh {
        qs.push("refresh=true".to_string());
    }
    if matched_only {
        qs.push("matched_only=true".to_string());
    }
    let path = if qs.is_empty() {
        "/api/loras".to_string()
    } else {
        format!("/api/loras?{}", qs.join("&"))
    };
    let data = client.get_json(&path, Duration::from_secs(20)).await?;
    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
        return Ok(());
    }
    let node_name = data
        .get("node")
        .and_then(|v| v.as_str())
        .unwrap_or("wsl_cuda");
    let loras = data
        .get("loras")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if data.get("offline").and_then(|v| v.as_bool()) == Some(true) {
        let err = data
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("unreachable");
        eprintln!("[mira:warn] node '{node_name}' LoRA scan offline: {err}");
    }
    println!(
        "Installed LoRAs on {node_name} ({}{}):",
        loras.len(),
        if data.get("cached").and_then(|v| v.as_bool()) == Some(true) {
            ", cached"
        } else {
            ""
        }
    );
    for item in loras {
        let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        let scope = item.get("scope").and_then(|v| v.as_str()).unwrap_or("-");
        let size_mb = item.get("size_mb").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("");
        let matched_mark = match item.get("matched").and_then(|v| v.as_bool()) {
            Some(true) => "*",
            _ => " ",
        };
        let triggers: Vec<&str> = item
            .get("trigger_words")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|t| t.as_str()).collect())
            .unwrap_or_default();
        let trig_str = if triggers.is_empty() {
            String::new()
        } else {
            format!(" | triggers: {}", triggers.join(", "))
        };
        let title_str = if !title.is_empty() && !id.contains(title) {
            format!(" ({title})")
        } else {
            String::new()
        };
        println!(" {matched_mark} [{scope:10}] {size_mb:6.1} MiB  {id}{title_str}{trig_str}");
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
                        .get("logical_size_gb")
                        .or_else(|| m.get("size_gb"))
                        .and_then(|v| v.as_f64())
                        .map(|g| format!("{g:.2}GB"))
                        .unwrap_or_else(|| "-".to_string());
                    let shared_tag = if m.get("mmproj_shared").and_then(|v| v.as_bool())
                        == Some(true)
                        || m.get("vision_status").and_then(|v| v.as_str()) == Some("shared_mmproj")
                    {
                        " [shared-mmproj]"
                    } else {
                        ""
                    };
                    println!(
                        "  - {:10} {:6} {:14} {:8} {}{}",
                        m.get("node").and_then(|v| v.as_str()).unwrap_or("?"),
                        m.get("modality").and_then(|v| v.as_str()).unwrap_or("?"),
                        m.get("status").and_then(|v| v.as_str()).unwrap_or("?"),
                        size,
                        m.get("id").and_then(|v| v.as_str()).unwrap_or("?"),
                        shared_tag,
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
            if download {
                return Err(CliError::Usage(
                    "Use 'mira models download <repo> --node <node>' to preview, then repeat with --yes to confirm.".into(),
                ).into());
            }
            let body = serde_json::json!({
                "node": node,
                "modality": modality,
                "repo_or_url": repo_or_url,
                "name": name,
                "default_steps": steps,
                "default_guidance": guidance,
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
        ModelsAction::Import {
            path,
            node,
            name,
            modality,
        } => {
            let data =
                import_catalog_model(&client, &node, &path, name.as_deref(), modality.as_deref())
                    .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let id = data
                    .pointer("/model/id")
                    .or_else(|| data.get("id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(&path);
                let target_node = data
                    .pointer("/model/node")
                    .or_else(|| data.get("node"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(&node);
                println!("Imported model '{id}' in-place on {target_node} (no weights copied)");
            }
        }
        ModelsAction::DeletePlan {
            id,
            node,
            delete_files,
            permanent,
        } => {
            let plan = plan_catalog_delete(&client, &node, &id, delete_files, permanent).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print_delete_plan(&plan);
            }
        }
        ModelsAction::Delete {
            id,
            node,
            delete_files,
            permanent,
            plan_token,
            yes,
        } => {
            let token = if delete_files && yes {
                plan_token.filter(|t| !t.trim().is_empty()).ok_or_else(|| {
                    CliError::Usage("Run 'mira models delete-plan' with the same model, node and file flags, then pass --plan-token <TOKEN> --yes.".into())
                })?
            } else {
                let plan = match plan_catalog_delete(&client, &node, &id, delete_files, permanent)
                    .await
                {
                    Ok(p) => p,
                    Err(err) if !delete_files && !permanent && err.to_string().contains("404") => {
                        let data = client
                            .delete_json(
                                "/api/catalog/item",
                                &[
                                    ("node", node.as_str()),
                                    ("id", id.as_str()),
                                    ("delete_files", "false"),
                                ],
                                Duration::from_secs(30),
                            )
                            .await?;
                        if ctx.json {
                            println!("{}", serde_json::to_string_pretty(&data)?);
                        } else {
                            println!(
                                "Deleted '{}' on {} (removed_custom={}, deleted_files=false)",
                                id,
                                node,
                                data.get("removed_custom")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false),
                            );
                        }
                        return Ok(());
                    }
                    Err(err) => return Err(err),
                };
                if delete_files {
                    if ctx.json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "executed": false,
                                "requires_yes": true,
                                "requires_plan_token": true,
                                "plan": plan,
                            }))?
                        );
                    } else {
                        print_delete_plan(&plan);
                        println!(
                            "\nPreview only — pass --plan-token <TOKEN> --yes to execute this deletion."
                        );
                    }
                    return Ok(());
                }
                if plan.get("blocked").and_then(|v| v.as_bool()) == Some(true) {
                    if ctx.json {
                        println!("{}", serde_json::to_string_pretty(&plan)?);
                    } else {
                        print_delete_plan(&plan);
                    }
                    let reasons: Vec<&str> = plan
                        .get("block_reasons")
                        .and_then(|v| v.as_array())
                        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                        .unwrap_or_default();
                    let detail = if reasons.is_empty() {
                        "model deletion is blocked".to_string()
                    } else {
                        format!("model deletion is blocked: {}", reasons.join("; "))
                    };
                    return Err(CliError::General(detail).into());
                }
                plan.get("plan_token")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CliError::General("delete plan did not return a plan_token".to_string())
                    })?
                    .to_owned()
            };
            let data = execute_catalog_delete(&client, &token, &node, &id, delete_files, permanent)
                .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let deleted_count = data
                    .get("deleted_files")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                let reclaimed = data
                    .get("reclaimed_bytes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let removed_custom = data
                    .get("removed_custom")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                println!(
                    "Deleted '{}' on {} (deleted_files={}, reclaimed={}, removed_custom={})",
                    id,
                    node,
                    deleted_count,
                    format_bytes_human(reclaimed),
                    removed_custom,
                );
            }
        }
        ModelsAction::Default { model_id } => {
            let data = set_default_model(&client, &model_id).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let active = data
                    .get("default_model")
                    .or_else(|| data.get("model_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(&model_id);
                println!("Default LLM model set to '{active}'");
            }
        }
        ModelsAction::DownloadPreview {
            repo_or_url,
            node,
            revision,
            source,
            modality,
        } => {
            let preview = preview_catalog_download(
                &client,
                &repo_or_url,
                &node,
                revision.as_deref(),
                source.as_deref(),
                modality.as_deref(),
            )
            .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&preview)?);
            } else {
                print_download_preview(&preview);
            }
        }
        ModelsAction::Download {
            repo_or_url,
            node,
            revision,
            source,
            modality,
            name,
            files,
            yes,
        } => {
            if !yes {
                let preview = preview_catalog_download(
                    &client,
                    &repo_or_url,
                    &node,
                    revision.as_deref(),
                    source.as_deref(),
                    modality.as_deref(),
                )
                .await?;
                if ctx.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "executed": false,
                            "requires_yes": true,
                            "preview": preview,
                        }))?
                    );
                } else {
                    print_download_preview(&preview);
                    println!("\nPreview only — pass --yes to confirm and start downloading.");
                }
                return Ok(());
            }
            let data = start_catalog_download(
                &client,
                &repo_or_url,
                &node,
                revision.as_deref(),
                source.as_deref(),
                modality.as_deref(),
                name.as_deref(),
                &files,
            )
            .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else if data.get("already_installed").and_then(|v| v.as_bool()) == Some(true) {
                println!(
                    "Already installed at {}",
                    data.get("target_dir")
                        .and_then(|v| v.as_str())
                        .unwrap_or("-")
                );
            } else {
                println!(
                    "Started download job {} for '{}' on {} (target={})",
                    data.get("job_id").and_then(|v| v.as_str()).unwrap_or("-"),
                    repo_or_url,
                    node,
                    data.get("target_dir")
                        .and_then(|v| v.as_str())
                        .unwrap_or("-"),
                );
            }
        }
        ModelsAction::Test {
            model_id,
            node,
            suite,
            scenarios,
            reasoning_effort,
            allow_cloud_wake,
        } => {
            let data = run_model_eval(
                &client,
                &node,
                &model_id,
                &suite,
                &scenarios,
                reasoning_effort.as_deref(),
                allow_cloud_wake,
            )
            .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Started eval run '{}' (job_id={}) for '{}' on {} [suite={}]",
                    data.get("run_id").and_then(|v| v.as_str()).unwrap_or("-"),
                    data.get("job_id").and_then(|v| v.as_str()).unwrap_or("-"),
                    model_id,
                    node,
                    suite,
                );
            }
        }
        ModelsAction::Compare {
            model_ids,
            node,
            suite,
        } => {
            let data = compare_model_evals(&client, &node, &model_ids, &suite).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else if let Some(runs) = data
                .get("runs")
                .or_else(|| data.get("entries"))
                .and_then(|v| v.as_array())
            {
                println!(
                    "Model Comparison on {node} [suite={suite}] ({}):",
                    runs.len()
                );
                for r in runs {
                    let mid = r
                        .get("model_id")
                        .or_else(|| r.get("id"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("?");
                    let passed = r.get("passed_cases").and_then(|v| v.as_u64()).unwrap_or(0);
                    let total = r.get("total_cases").and_then(|v| v.as_u64()).unwrap_or(0);
                    let ttft = r
                        .get("median_ttft_ms")
                        .and_then(|v| v.as_f64())
                        .map(|ms| format!("{ms:.0}ms"))
                        .unwrap_or_else(|| "-".to_string());
                    let tps = r
                        .get("median_decode_tok_per_sec")
                        .and_then(|v| v.as_f64())
                        .map(|s| format!("{s:.1} tok/s"))
                        .unwrap_or_else(|| "-".to_string());
                    println!("  - {:40} {passed}/{total}  TTFT={ttft}  decode={tps}", mid);
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&data)?);
            }
        }
    }
    Ok(())
}

fn gpu_share_summary(data: &serde_json::Value) -> Result<String> {
    let target = data["gpu_share"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("missing GPU share target"))?;
    if data["gpu_share_mixed"] == true {
        return Ok(format!(
            "Splash GPU share varies by engine (target {target}%)"
        ));
    }
    Ok(match data["effective_gpu_share"].as_u64() {
        Some(actual) if actual != target => {
            format!("Splash GPU share: {actual}% (target {target}%)")
        }
        Some(actual) => format!("Splash GPU share: {actual}%"),
        None => format!("Splash GPU share target: {target}%"),
    })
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
                println!("{}", gpu_share_summary(&data)?);
            }
        }
        Some(p) => {
            let data = client.set_gpu_share(p).await?;
            let count = |field: &str| data[field].as_array().map_or(0, Vec::len);
            let failed = count("failed");
            let persisted = data["persisted"].as_bool();
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let share = data["gpu_share"].as_u64().unwrap_or(u64::from(p));
                println!(
                    "Splash GPU share target: {share}% (applied={}, skipped={}, failed={failed}, persisted={})",
                    count("applied"),
                    count("skipped"),
                    data["persisted"]
                );
            }
            if failed > 0 || persisted == Some(false) {
                anyhow::bail!(
                    "GPU share update incomplete. Check running engines and configuration, then retry."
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
                    "no agent skill directories detected; pass --target pi|agents|claude|codex|antigravity|all"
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
        (
            "antigravity",
            "~/.gemini/config",
            "~/.gemini/config/skills/mira",
        ),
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
                    "unsupported skill target '{other}'; expected auto, pi, agents, claude, codex, antigravity, or all"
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
    fn skill_targets_include_antigravity() {
        let agy = resolve_skill_targets("antigravity").unwrap();
        assert_eq!(agy.len(), 1);
        assert!(agy[0].ends_with(".gemini/config/skills/mira"));

        let all = resolve_skill_targets("all").unwrap();
        assert!(
            all.iter()
                .any(|p| p.ends_with(".gemini/config/skills/mira"))
        );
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

    #[test]
    fn gpu_share_distinguishes_live_mixed_and_target_only() {
        use serde_json::json;
        let mut data = json!({"gpu_share": 100});
        assert_eq!(
            gpu_share_summary(&data).unwrap(),
            "Splash GPU share target: 100%"
        );
        data["effective_gpu_share"] = json!(75);
        assert_eq!(
            gpu_share_summary(&data).unwrap(),
            "Splash GPU share: 75% (target 100%)"
        );
        data["effective_gpu_share"] = json!(null);
        data["gpu_share_mixed"] = json!(true);
        assert_eq!(
            gpu_share_summary(&data).unwrap(),
            "Splash GPU share varies by engine (target 100%)"
        );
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

    #[test]
    fn parses_models_import_delete_plan_delete_and_default_subcommands() {
        use clap::Parser;

        #[derive(Parser, Debug)]
        struct ModelsCli {
            #[command(subcommand)]
            action: ModelsAction,
        }

        let imp = ModelsCli::try_parse_from([
            "models",
            "import",
            "/tmp/my-model",
            "--node",
            "mac_local",
            "--name",
            "My Model",
            "--modality",
            "chat",
        ])
        .unwrap();
        match imp.action {
            ModelsAction::Import {
                path,
                node,
                name,
                modality,
            } => {
                assert_eq!(path, "/tmp/my-model");
                assert_eq!(node, "mac_local");
                assert_eq!(name.as_deref(), Some("My Model"));
                assert_eq!(modality.as_deref(), Some("chat"));
            }
            other => panic!("expected Import, got {other:?}"),
        }

        let plan = ModelsCli::try_parse_from([
            "models",
            "delete-plan",
            "demo/model",
            "--delete-files",
            "--permanent",
        ])
        .unwrap();
        match plan.action {
            ModelsAction::DeletePlan {
                id,
                node,
                delete_files,
                permanent,
            } => {
                assert_eq!(id, "demo/model");
                assert_eq!(node, "mac_local");
                assert!(delete_files);
                assert!(permanent);
            }
            other => panic!("expected DeletePlan, got {other:?}"),
        }

        let del = ModelsCli::try_parse_from([
            "models",
            "delete",
            "demo/model",
            "--node",
            "wsl_cuda",
            "--delete-files",
            "--plan-token",
            "reviewed-token",
            "--yes",
        ])
        .unwrap();
        match del.action {
            ModelsAction::Delete {
                id,
                node,
                delete_files,
                permanent,
                plan_token,
                yes,
            } => {
                assert_eq!(plan_token.as_deref(), Some("reviewed-token"));
                assert_eq!(id, "demo/model");
                assert_eq!(node, "wsl_cuda");
                assert!(delete_files);
                assert!(!permanent);
                assert!(yes);
            }
            other => panic!("expected Delete, got {other:?}"),
        }

        let def = ModelsCli::try_parse_from(["models", "default", "Qwen4-35B"]).unwrap();
        match def.action {
            ModelsAction::Default { model_id } => assert_eq!(model_id, "Qwen4-35B"),
            other => panic!("expected Default, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn models_import_delete_plan_execute_and_default_endpoints() {
        use axum::{Json, Router, routing::post};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let plan_calls = Arc::new(AtomicUsize::new(0));
        let plan_calls_srv = Arc::clone(&plan_calls);
        let execute_calls = Arc::new(AtomicUsize::new(0));
        let execute_calls_srv = Arc::clone(&execute_calls);

        let app = Router::new()
            .route(
                "/api/catalog/import",
                post(|Json(body): Json<serde_json::Value>| async move {
                    Json(serde_json::json!({
                        "ok": true,
                        "model": {
                            "id": body["name"].as_str().unwrap_or("imported/demo"),
                            "node": body["node"],
                            "path": body["path"],
                            "modality": body["modality"],
                        }
                    }))
                }),
            )
            .route(
                "/api/catalog/delete-plan",
                post(move |Json(body): Json<serde_json::Value>| {
                    plan_calls_srv.fetch_add(1, Ordering::SeqCst);
                    async move {
                        Json(serde_json::json!({
                            "ok": true,
                            "plan_token": "tok-abc123",
                            "node": body["node"],
                            "id": body["id"],
                            "blocked": false,
                            "block_reasons": [],
                            "files_to_delete": ["/models/a.gguf"],
                            "shared_kept_files": ["/models/mmproj.gguf"],
                            "logical_size_bytes": 1073741824u64,
                            "reclaimable_bytes": 536870912u64,
                            "recoverable": !body["permanent"].as_bool().unwrap_or(false),
                            "warning": ""
                        }))
                    }
                }),
            )
            .route(
                "/api/catalog/delete-execute",
                post(move |Json(body): Json<serde_json::Value>| {
                    let calls = Arc::clone(&execute_calls_srv);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        assert_eq!(body["plan_token"], "tok-abc123");
                        assert_eq!(body["id"], "demo-gguf");
                        assert_eq!(body["node"], "mac_local");
                        assert_eq!(body["confirm"], true);
                        Json(serde_json::json!({
                            "ok": true,
                            "deleted_files": ["/models/a.gguf"],
                            "reclaimed_bytes": 536870912u64,
                            "removed_custom": true,
                            "remaining_refs": []
                        }))
                    }
                }),
            )
            .route(
                "/api/models/default",
                post(|Json(body): Json<serde_json::Value>| async move {
                    Json(serde_json::json!({
                        "ok": true,
                        "default_model": body["model_id"],
                    }))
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

        let imported = import_catalog_model(
            &client,
            "mac_local",
            "/tmp/weights.gguf",
            Some("demo-gguf"),
            Some("chat"),
        )
        .await
        .unwrap();
        assert_eq!(imported["model"]["id"], "demo-gguf");

        let plan = plan_catalog_delete(&client, "mac_local", "demo-gguf", true, false)
            .await
            .unwrap();
        assert_eq!(plan["plan_token"], "tok-abc123");
        assert_eq!(plan["recoverable"], true);

        let ctx = CliContext {
            config_path: std::env::temp_dir().join(uuid::Uuid::new_v4().to_string()),
            host_override: Some("127.0.0.1".into()),
            port_override: Some(addr.port()),
            json: false,
            no_autostart: true,
        };
        let delete = |delete_files, plan_token, yes| {
            Some(ModelsAction::Delete {
                node: "mac_local".into(),
                id: "demo-gguf".into(),
                delete_files,
                permanent: false,
                plan_token,
                yes,
            })
        };
        for token in [None, Some("  ".to_owned())] {
            let err = run_models(&ctx, delete(true, token, true))
                .await
                .unwrap_err();
            assert!(err.to_string().contains("--plan-token"));
        }
        assert_eq!(execute_calls.load(Ordering::SeqCst), 0);
        run_models(&ctx, delete(true, Some("tok-abc123".into()), true))
            .await
            .unwrap();
        assert_eq!(
            plan_calls.load(Ordering::SeqCst),
            1,
            "execution must not re-plan"
        );
        assert_eq!(execute_calls.load(Ordering::SeqCst), 1);
        run_models(&ctx, delete(true, None, false)).await.unwrap();
        assert_eq!(execute_calls.load(Ordering::SeqCst), 1, "preview only");
        run_models(&ctx, delete(false, None, false)).await.unwrap();
        assert_eq!(execute_calls.load(Ordering::SeqCst), 2, "unregister only");

        let def = set_default_model(&client, "Qwen4-35B").await.unwrap();
        assert_eq!(def["default_model"], "Qwen4-35B");

        server.abort();
    }

    #[test]
    fn format_delete_file_entry_handles_both_structured_objects_and_plain_strings() {
        let plain = serde_json::json!("/tmp/models/a.gguf");
        assert_eq!(
            format_delete_file_entry(&plain).as_deref(),
            Some("/tmp/models/a.gguf")
        );

        let structured = serde_json::json!({
            "path": "/tmp/models/official/model.gguf",
            "canonical_path": "/tmp/models/official/model.gguf",
            "role": "target",
            "size_bytes": 1_073_741_824u64,
            "is_symlink": false,
            "shared_by": []
        });
        let rendered = format_delete_file_entry(&structured).unwrap();
        assert!(rendered.contains("/tmp/models/official/model.gguf"));
        assert!(rendered.contains("[target]"));
        assert!(rendered.contains("1.00 GB"));

        let shared = serde_json::json!({
            "path": "/tmp/models/official/mmproj.gguf",
            "role": "mmproj",
            "size_bytes": 536_870_912u64,
            "reason": "shared across models",
            "shared_by": ["community/glimmer"]
        });
        let rendered_shared = format_delete_file_entry(&shared).unwrap();
        assert!(rendered_shared.contains("/tmp/models/official/mmproj.gguf"));
        assert!(rendered_shared.contains("[mmproj]"));
        assert!(rendered_shared.contains("shared across models"));
        assert!(rendered_shared.contains("community/glimmer"));
    }

    #[test]
    fn parses_models_download_preview_download_test_and_compare_subcommands() {
        use clap::Parser;

        #[derive(Parser, Debug)]
        struct ModelsCli {
            #[command(subcommand)]
            action: ModelsAction,
        }

        let prev = ModelsCli::try_parse_from([
            "models",
            "download-preview",
            "Qwen/Qwen3-8B-MLX-4bit",
            "--node",
            "mac_local",
            "--revision",
            "main",
        ])
        .unwrap();
        match prev.action {
            ModelsAction::DownloadPreview {
                repo_or_url,
                node,
                revision,
                ..
            } => {
                assert_eq!(repo_or_url, "Qwen/Qwen3-8B-MLX-4bit");
                assert_eq!(node, "mac_local");
                assert_eq!(revision.as_deref(), Some("main"));
            }
            other => panic!("expected DownloadPreview, got {other:?}"),
        }

        let dl = ModelsCli::try_parse_from([
            "models",
            "download",
            "owner/repo",
            "--node",
            "wsl_cuda",
            "--file",
            "model-Q4_K.gguf",
            "--file",
            "mmproj.gguf",
            "--yes",
        ])
        .unwrap();
        match dl.action {
            ModelsAction::Download {
                repo_or_url,
                node,
                files,
                yes,
                ..
            } => {
                assert_eq!(repo_or_url, "owner/repo");
                assert_eq!(node, "wsl_cuda");
                assert_eq!(files, vec!["model-Q4_K.gguf", "mmproj.gguf"]);
                assert!(yes);
            }
            other => panic!("expected Download, got {other:?}"),
        }

        let tst = ModelsCli::try_parse_from([
            "models",
            "test",
            "incoai/Qwen4-35B-A3B-Splash",
            "--suite",
            "scenario",
            "--scenario",
            "reading",
            "--scenario",
            "tool_calls",
            "--reasoning-effort",
            "low",
        ])
        .unwrap();
        match tst.action {
            ModelsAction::Test {
                model_id,
                node,
                suite,
                scenarios,
                reasoning_effort,
                allow_cloud_wake,
            } => {
                assert_eq!(model_id, "incoai/Qwen4-35B-A3B-Splash");
                assert_eq!(node, "mac_local");
                assert_eq!(suite, "scenario");
                assert_eq!(scenarios, vec!["reading", "tool_calls"]);
                assert_eq!(reasoning_effort.as_deref(), Some("low"));
                assert!(!allow_cloud_wake);
            }
            other => panic!("expected Test, got {other:?}"),
        }

        let cmp = ModelsCli::try_parse_from([
            "models",
            "compare",
            "model-a",
            "model-b",
            "--node",
            "mac_local",
            "--suite",
            "standard",
        ])
        .unwrap();
        match cmp.action {
            ModelsAction::Compare {
                model_ids,
                node,
                suite,
            } => {
                assert_eq!(model_ids, vec!["model-a", "model-b"]);
                assert_eq!(node, "mac_local");
                assert_eq!(suite, "standard");
            }
            other => panic!("expected Compare, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn models_download_preview_start_eval_and_compare_endpoints() {
        use axum::{Json, Router, routing::post};

        let app = Router::new()
            .route(
                "/api/catalog/download-preview",
                post(|Json(body): Json<serde_json::Value>| async move {
                    Json(serde_json::json!({
                        "ok": true,
                        "source": "huggingface",
                        "repo_or_url": body["repo_or_url"],
                        "revision": "main",
                        "node": body["node"],
                        "target_dir": "/tmp/models/owner/repo",
                        "disk_free_bytes": 100_000_000_000u64,
                        "estimated_total_bytes": 4_000_000_000u64,
                        "license": "apache-2.0",
                        "gated": false,
                        "requires_custom_code": false,
                        "custom_code_files": [],
                        "recommended_files": ["model-Q4_K.gguf"],
                        "files": [{
                            "rfilename": "model-Q4_K.gguf",
                            "size_bytes": 4_000_000_000u64,
                            "role": "weights",
                            "quant_tag": "Q4_K",
                            "selected_default": true,
                            "already_present": false
                        }]
                    }))
                }),
            )
            .route(
                "/api/catalog/download",
                post(|Json(body): Json<serde_json::Value>| async move {
                    assert_eq!(body["confirm"], true);
                    Json(serde_json::json!({
                        "ok": true,
                        "already_installed": false,
                        "target_dir": "/tmp/models/owner/repo",
                        "job_id": "dl-job-1"
                    }))
                }),
            )
            .route(
                "/api/eval/run",
                post(|Json(json): Json<serde_json::Value>| async move {
                    assert!(json.get("scenarios").is_none());
                    let body: gateway::EvalRunRequest = serde_json::from_value(json).unwrap();
                    assert_eq!(body.allow_cloud_wake, Some(false));
                    assert!(body.scenarios.is_empty());
                    Json(serde_json::json!({
                        "ok": true,
                        "run_id": "eval-run-1",
                        "job_id": "eval-job-1",
                        "model_id": body.model_id,
                        "suite": body.suite
                    }))
                }),
            )
            .route(
                "/api/eval/compare",
                post(|Json(body): Json<serde_json::Value>| async move {
                    Json(serde_json::json!({
                        "ok": true,
                        "runs": [
                            { "model_id": body["model_ids"][0], "passed_cases": 9, "total_cases": 9, "median_ttft_ms": 42.0, "median_decode_tok_per_sec": 350.0 },
                            { "model_id": body["model_ids"][1], "passed_cases": 9, "total_cases": 9, "median_ttft_ms": 130.0, "median_decode_tok_per_sec": 152.0 }
                        ]
                    }))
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

        let prev = preview_catalog_download(&client, "owner/repo", "mac_local", None, None, None)
            .await
            .unwrap();
        assert_eq!(prev["ok"], true);
        assert_eq!(prev["files"][0]["rfilename"], "model-Q4_K.gguf");

        let dl = start_catalog_download(
            &client,
            "owner/repo",
            "mac_local",
            Some("main"),
            None,
            Some("chat"),
            None,
            &["model-Q4_K.gguf".to_string()],
        )
        .await
        .unwrap();
        assert_eq!(dl["job_id"], "dl-job-1");

        let ev = run_model_eval(
            &client,
            "mac_local",
            "incoai/Qwen4-35B-A3B-Splash",
            "quick",
            &[],
            Some("none"),
            false,
        )
        .await
        .unwrap();
        assert_eq!(ev["run_id"], "eval-run-1");

        let cmp = compare_model_evals(
            &client,
            "mac_local",
            &["m1".to_string(), "m2".to_string()],
            "quick",
        )
        .await
        .unwrap();
        assert_eq!(cmp["runs"].as_array().unwrap().len(), 2);

        server.abort();
    }
}
