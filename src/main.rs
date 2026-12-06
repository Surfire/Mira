use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use mira::config::{MiraConfig, default_config_path};
use mira::diagnose::run_diagnose;
use mira::gateway;

#[derive(Parser)]
#[command(
    name = "mira",
    version,
    about = "Personal multi-node, multimodal local AI hub"
)]
struct Cli {
    /// Path to mira.toml (defaults to ~/.config/mira/mira.toml)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the Mira control-plane daemon and embedded Web Workbench
    Serve {
        /// Override bind host
        #[arg(long)]
        host: Option<String>,
        /// Override bind port
        #[arg(long)]
        port: Option<u16>,
    },
    /// Show live daemon status, models, and compute telemetry
    Status {
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Check local toolchain, engines, config, and node readiness
    Diagnose {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Print the built-in example configuration (mira.example.toml)
    InitConfig,
    /// Execute a PEP 723 Python workflow script on the ephemeral WSL CUDA runner
    Run {
        /// Target compute node (currently: wsl)
        #[arg(long, default_value = "wsl")]
        node: String,
        /// Optional input file(s) to upload into the remote job directory
        #[arg(long = "input")]
        inputs: Vec<PathBuf>,
        /// Job timeout in seconds
        #[arg(long, default_value_t = 1800)]
        timeout: u64,
        /// Path to the local Python workflow script
        script: PathBuf,
        /// Arguments forwarded to the Python script
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Inspect or prune the remote WSL LRU model cache
    Cache {
        /// Prune oldest models exceeding configured max_gb
        #[arg(long)]
        prune: bool,
    },
    /// Check GitHub Releases for a newer version of Mira
    Update {
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Manage and probe Mira compute nodes (Mac, SSH/WSL CUDA, Colab Gate)
    Nodes {
        /// Output raw JSON
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        action: Option<NodesAction>,
    },
    /// Inspect, add, or delete models across Mac, WSL CUDA, and Colab
    Models {
        /// Output raw JSON
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        action: Option<ModelsAction>,
    },
    /// Control the elastic Colab GPU gateway and 27B VLM lifecycle
    Colab {
        /// Output raw JSON
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        action: Option<ColabAction>,
    },
    /// Enhance an image or video prompt using a warm local Splash LLM
    Enhance {
        /// Prompt text to enrich
        #[arg(required = true)]
        prompt: Vec<String>,
        /// Target modality (image or video)
        #[arg(long, default_value = "image")]
        modality: String,
        /// Target generation model (e.g. colab/minimax-h3-video, Tongyi-MAI/Z-Image-Turbo)
        #[arg(long)]
        target_model: Option<String>,
        /// Optional local Splash chat model override
        #[arg(long)]
        chat_model: Option<String>,
        /// Preferred output language (e.g. en, zh)
        #[arg(long)]
        language: Option<String>,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum NodesAction {
    /// List configured compute nodes and live status
    List,
    /// Probe connectivity and hardware readiness for a saved node
    Probe {
        /// Node ID (e.g. mac_local, wsl_cuda, colab)
        id: String,
    },
}

#[derive(Subcommand)]
enum ModelsAction {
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

#[derive(Subcommand)]
enum ColabAction {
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

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let cfg_path = cli.config.unwrap_or_else(default_config_path);

    match cli.command {
        Commands::Serve { host, port } => {
            let mut cfg = MiraConfig::load_or_default(&cfg_path)?;
            if let Some(h) = host {
                cfg.server.host = h;
            }
            if let Some(p) = port {
                cfg.server.port = p;
            }
            gateway::run_server(cfg, cfg_path).await?;
        }
        Commands::Status { json } => {
            let cfg = MiraConfig::load_or_default(&cfg_path)?;
            let base = format!("http://{}:{}", cfg.server.host, cfg.server.port);
            let client = reqwest::Client::builder().no_proxy().build()?;
            let resp = client
                .get(format!("{base}/api/overview"))
                .bearer_auth(&cfg.server.api_key)
                .timeout(Duration::from_secs(5))
                .send()
                .await
                .with_context(|| format!("failed to reach Mira daemon at {base}"))?;
            let data: serde_json::Value = resp.json().await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "Mira v{} @ {base}",
                    data.get("version").and_then(|v| v.as_str()).unwrap_or("?")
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
        }
        Commands::Diagnose { json } => {
            let cfg = MiraConfig::load_or_default(&cfg_path)?;
            let report = run_diagnose(&cfg_path, &cfg);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Mira v{} diagnostics", env!("CARGO_PKG_VERSION"));
                println!("Config: {} ({})", report.config_path, report.config_status);
                println!("Bind:   http://{}:{}", report.bind_host, report.bind_port);
                println!("SQLite: {}", report.sqlite_version);
                println!("Models: {}", report.discovered_models.join(", "));
                for check in &report.checks {
                    let badge = if check.ok { "OK  " } else { "WARN" };
                    println!("  [{badge}] {:16} {}", check.name, check.detail);
                }
            }
        }
        Commands::InitConfig => {
            print!("{}", include_str!("../mira.example.toml"));
        }
        Commands::Run {
            node,
            inputs,
            timeout,
            script,
            args,
        } => {
            if node != "wsl" && node != "wsl_cuda" {
                return Err(anyhow!("unsupported node '{node}' (expected 'wsl')"));
            }
            let cfg = MiraConfig::load_or_default(&cfg_path)?;
            let source = fs::read_to_string(&script)
                .with_context(|| format!("failed to read script {}", script.display()))?;
            let name = script
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("workflow.py")
                .to_string();
            let input_files: Vec<serde_json::Value> = inputs
                .iter()
                .map(|p| {
                    let abs = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                    serde_json::json!({
                        "name": p.file_name().and_then(|n| n.to_str()).unwrap_or("input.bin"),
                        "path": abs.to_string_lossy(),
                    })
                })
                .collect();

            let base = format!("http://{}:{}", cfg.server.host, cfg.server.port);
            let client = reqwest::Client::builder().no_proxy().build()?;
            let submit = client
                .post(format!("{base}/v1/workflows/run"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({
                    "name": name,
                    "script": source,
                    "args": args,
                    "modality": "workflow",
                    "timeout_secs": timeout,
                    "input_files": input_files,
                }))
                .send()
                .await
                .with_context(|| format!("failed to submit workflow to {base}"))?;

            if !submit.status().is_success() {
                let text = submit.text().await.unwrap_or_default();
                return Err(anyhow!("workflow submission failed: {text}"));
            }
            let body: serde_json::Value = submit.json().await?;
            let job_id = body
                .get("job_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("missing job_id"))?
                .to_string();
            println!("Submitted workflow job {job_id} on node={node}");

            // Poll job status and stream incremental logs until terminal state
            let mut printed_logs = 0usize;
            loop {
                tokio::time::sleep(Duration::from_millis(800)).await;
                let resp = client
                    .get(format!("{base}/api/jobs/{job_id}"))
                    .bearer_auth(&cfg.server.api_key)
                    .send()
                    .await?;
                let job: serde_json::Value = resp.json().await?;
                if let Some(logs) = job.get("logs").and_then(|v| v.as_array()) {
                    for line in logs.iter().skip(printed_logs) {
                        if let Some(s) = line.as_str() {
                            println!("{s}");
                        }
                    }
                    printed_logs = logs.len();
                }
                let status = job
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("running");
                if status != "running" && status != "queued" {
                    println!("Job {job_id} finished: status={status}");
                    if let Some(arts) = job.get("artifacts").and_then(|v| v.as_array())
                        && !arts.is_empty()
                    {
                        println!("Artifacts:");
                        for a in arts {
                            if let Some(u) = a.as_str() {
                                println!("  {base}{u}");
                            }
                        }
                    }
                    if status != "succeeded" {
                        let err = job
                            .get("error")
                            .and_then(|v| v.as_str())
                            .unwrap_or("failed");
                        return Err(anyhow!("workflow {job_id} {status}: {err}"));
                    }
                    break;
                }
            }
        }
        Commands::Cache { prune } => {
            let cfg = MiraConfig::load_or_default(&cfg_path)?;
            let base = format!("http://{}:{}", cfg.server.host, cfg.server.port);
            let client = reqwest::Client::builder().no_proxy().build()?;
            let url = format!("{base}/api/wsl/cache?prune={prune}");
            let resp = client
                .get(&url)
                .bearer_auth(&cfg.server.api_key)
                .timeout(Duration::from_secs(30))
                .send()
                .await?;
            let report: serde_json::Value = resp.json().await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Update { json } => {
            let result = gateway::check_github_release(None).await;
            if json {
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
        }
        Commands::Nodes { json, action } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            match action.unwrap_or(NodesAction::List) {
                NodesAction::List => {
                    let data = send_json(
                        client
                            .get(format!("{base}/api/nodes"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(10)),
                        &base,
                    )
                    .await?;
                    if json {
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
                    let data = send_json(
                        client
                            .post(format!("{base}/api/nodes/{id}/probe"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(20)),
                        &base,
                    )
                    .await?;
                    if json {
                        println!("{}", serde_json::to_string_pretty(&data)?);
                    } else {
                        let ok = data.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                        let detail = data.get("detail").and_then(|v| v.as_str()).unwrap_or("");
                        println!(
                            "Node '{id}' probe: {} {}",
                            if ok { "OK" } else { "FAILED" },
                            detail
                        );
                    }
                }
            }
        }
        Commands::Models { json, action } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            match action.unwrap_or(ModelsAction::List {
                node: None,
                refresh_wsl: false,
            }) {
                ModelsAction::List { node, refresh_wsl } => {
                    let url = if refresh_wsl {
                        format!("{base}/api/catalog?refresh_wsl=true")
                    } else {
                        format!("{base}/api/catalog")
                    };
                    let data = send_json(
                        client
                            .get(url)
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(30)),
                        &base,
                    )
                    .await?;
                    if json {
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
                    let data = send_json(
                        client
                            .post(format!("{base}/api/catalog/add"))
                            .bearer_auth(&api_key)
                            .json(&body)
                            .timeout(Duration::from_secs(30)),
                        &base,
                    )
                    .await?;
                    if json {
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
                    let data = send_json(
                        client
                            .delete(format!("{base}/api/catalog/item"))
                            .bearer_auth(&api_key)
                            .query(&[
                                ("node", node.as_str()),
                                ("id", id.as_str()),
                                ("delete_files", if delete_files { "true" } else { "false" }),
                            ])
                            .timeout(Duration::from_secs(30)),
                        &base,
                    )
                    .await?;
                    if json {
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
        }
        Commands::Colab { json, action } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            match action.unwrap_or(ColabAction::Status) {
                ColabAction::Status => {
                    let data = send_json(
                        client
                            .get(format!("{base}/api/colab/status"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(15)),
                        &base,
                    )
                    .await?;
                    if json {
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
                    let data = send_json(
                        client
                            .post(format!("{base}/api/colab/wake"))
                            .bearer_auth(&api_key)
                            .json(&serde_json::Value::Object(body))
                            .timeout(Duration::from_secs(20)),
                        &base,
                    )
                    .await?;
                    println!("{}", serde_json::to_string_pretty(&data)?);
                }
                ColabAction::Stop => {
                    let data = send_json(
                        client
                            .post(format!("{base}/api/colab/stop"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(20)),
                        &base,
                    )
                    .await?;
                    println!("{}", serde_json::to_string_pretty(&data)?);
                }
                ColabAction::Vlm { action } => {
                    let act = action.trim().to_ascii_lowercase();
                    let req = if act == "status" {
                        client
                            .get(format!("{base}/api/colab/vlm/status"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(15))
                    } else {
                        client
                            .post(format!("{base}/api/colab/vlm/{act}"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(900))
                    };
                    let data = send_json(req, &base).await?;
                    println!("{}", serde_json::to_string_pretty(&data)?);
                }
                ColabAction::Prepare => {
                    let data = send_json(
                        client
                            .post(format!("{base}/api/colab/prepare"))
                            .bearer_auth(&api_key)
                            .timeout(Duration::from_secs(20)),
                        &base,
                    )
                    .await?;
                    if json {
                        println!("{}", serde_json::to_string_pretty(&data)?);
                    } else {
                        println!(
                            "Started 0-CU Colab GDrive cache sync job: {}",
                            data.get("job_id").and_then(|v| v.as_str()).unwrap_or("?"),
                        );
                    }
                }
            }
        }
        Commands::Enhance {
            prompt,
            modality,
            target_model,
            chat_model,
            language,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            let joined = prompt.join(" ");
            let body = serde_json::json!({
                "prompt": joined,
                "modality": modality,
                "target_model": target_model,
                "chat_model": chat_model,
                "language": language,
            });
            let data = send_json(
                client
                    .post(format!("{base}/api/prompts/enhance"))
                    .bearer_auth(&api_key)
                    .json(&body)
                    .timeout(Duration::from_secs(120)),
                &base,
            )
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!(
                    "{}",
                    data.get("enhanced_prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                );
                if let Some(neg) = data
                    .get("negative_prompt")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    println!("\nNegative prompt:\n{neg}");
                }
            }
        }
    }

    Ok(())
}

fn daemon_client(cfg_path: &Path) -> Result<(String, String, reqwest::Client)> {
    let cfg = MiraConfig::load_or_default(cfg_path)?;
    let base = format!("http://{}:{}", cfg.server.host, cfg.server.port);
    let client = reqwest::Client::builder().no_proxy().build()?;
    Ok((base, cfg.server.api_key, client))
}

async fn send_json(req: reqwest::RequestBuilder, base: &str) -> Result<serde_json::Value> {
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to reach Mira daemon at {base}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!("Mira API error ({status}): {text}"));
    }
    serde_json::from_str(&text).with_context(|| format!("invalid JSON from Mira daemon: {text}"))
}
