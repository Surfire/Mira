use std::fs;
use std::path::PathBuf;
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
    }

    Ok(())
}
