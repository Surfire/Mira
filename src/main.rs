use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use mira::config::{
    MiraConfig, default_config_path, expand_tilde, generate_local_api_key, render_init_config,
};
use mira::diagnose::run_diagnose;
use mira::gateway;

const EMBEDDED_SKILL_MD: &str = include_str!("../skills/mira/SKILL.md");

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
    /// Print a starter mira.toml configuration with a fresh local API key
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
        /// Target generation model (e.g. wsl/minimax-h3-image, wsl/minimax-h3-video, Tongyi-MAI/Z-Image-Turbo)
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
    /// Generate or edit an image (defaults to local WSL CUDA MiniMax-H3; pass --node colab only to wake Colab)
    Image {
        /// Prompt describing the image to generate or edit
        #[arg(required = true)]
        prompt: Vec<String>,
        /// Target compute node (default: wsl_cuda; pass colab only when explicitly requesting Colab)
        #[arg(long)]
        node: Option<String>,
        /// Model ID (default: wsl/minimax-h3-image; also Tongyi-MAI/Z-Image-Turbo or colab/minimax-h3-image)
        #[arg(long)]
        model: Option<String>,
        /// Image width in pixels
        #[arg(long)]
        width: Option<u32>,
        /// Image height in pixels
        #[arg(long)]
        height: Option<u32>,
        /// Diffusion steps
        #[arg(long)]
        steps: Option<u32>,
        /// Guidance scale
        #[arg(long)]
        guidance: Option<f32>,
        /// Deterministic random seed
        #[arg(long)]
        seed: Option<i64>,
        /// Optional negative prompt
        #[arg(long)]
        negative: Option<String>,
        /// Optional reference image file(s) for editing/multi-ref (repeatable: --ref a.png --ref b.png)
        #[arg(long = "ref")]
        reference: Vec<PathBuf>,
        /// Text encoder mode for WSL MiniMax-H3 (auto, fast, 32b)
        #[arg(long)]
        encoder: Option<String>,
        /// Image-to-image denoise strength (0.0-1.0)
        #[arg(long)]
        strength: Option<f32>,
        /// Optional LoRA name or path
        #[arg(long)]
        lora: Option<String>,
        /// LoRA weight scale
        #[arg(long)]
        lora_scale: Option<f32>,
        /// Save generated image to this local path
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Return immediately after submitting job without waiting
        #[arg(long)]
        no_wait: bool,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Generate a video with native stereo audio (defaults to local WSL CUDA MiniMax-H3; pass --node colab only to wake Colab)
    Video {
        /// Prompt describing the video and ambient audio to generate
        #[arg(required = true)]
        prompt: Vec<String>,
        /// Target compute node (default: wsl_cuda; pass colab only when explicitly requesting Colab)
        #[arg(long)]
        node: Option<String>,
        /// Model ID (default: wsl/minimax-h3-video; also Wan-AI/Wan2.2-TI2V-5B-Diffusers or colab/minimax-h3-video)
        #[arg(long)]
        model: Option<String>,
        /// Video width in pixels
        #[arg(long)]
        width: Option<u32>,
        /// Video height in pixels
        #[arg(long)]
        height: Option<u32>,
        /// Number of frames
        #[arg(long)]
        frames: Option<u32>,
        /// Frames per second
        #[arg(long)]
        fps: Option<u32>,
        /// Diffusion steps
        #[arg(long)]
        steps: Option<u32>,
        /// Guidance scale
        #[arg(long)]
        guidance: Option<f32>,
        /// Deterministic random seed
        #[arg(long)]
        seed: Option<i64>,
        /// Optional negative prompt
        #[arg(long)]
        negative: Option<String>,
        /// Optional opening frame or reference image(s) (repeatable for Ref2V: --ref a.png --ref b.png)
        #[arg(long = "ref")]
        reference: Vec<PathBuf>,
        /// Extract the last frame from an existing video file and use it as the I2V opening frame
        #[arg(long = "from-last-frame")]
        from_last_frame: Option<PathBuf>,
        /// Optional reference voice/audio WAV for Ref2V (<Audio 1>)
        #[arg(long = "ref-audio")]
        ref_audio: Option<PathBuf>,
        /// Text encoder mode for WSL MiniMax-H3 (auto, fast, 32b)
        #[arg(long)]
        encoder: Option<String>,
        /// Optional LoRA name or path
        #[arg(long)]
        lora: Option<String>,
        /// LoRA weight scale
        #[arg(long)]
        lora_scale: Option<f32>,
        /// Save generated video to this local path
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Return immediately after submitting job without waiting
        #[arg(long)]
        no_wait: bool,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Generate music locally on Apple Silicon MLX (ACE-Step)
    Music {
        /// Style, mood, and instrumentation description
        #[arg(required = true)]
        prompt: Vec<String>,
        /// Optional structured lyrics ([Intro]/[Verse]/[Chorus]...)
        #[arg(long)]
        lyrics: Option<String>,
        /// Read structured lyrics from a UTF-8 file
        #[arg(long)]
        lyrics_file: Option<PathBuf>,
        /// Generate instrumental track without vocals
        #[arg(long)]
        instrumental: bool,
        /// Track duration in seconds (default: 30)
        #[arg(long, default_value_t = 30)]
        duration: u32,
        /// Inference steps (default: 30)
        #[arg(long, default_value_t = 30)]
        steps: u32,
        /// Deterministic random seed
        #[arg(long)]
        seed: Option<i64>,
        /// Export format when saving with --out (flac, mp3, m4a, wav)
        #[arg(long)]
        format: Option<String>,
        /// Save generated audio to this local path
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Return immediately after submitting job without waiting
        #[arg(long)]
        no_wait: bool,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Synthesize speech locally via Qwen3-TTS (supports cloned voices and ASR verification)
    Tts {
        /// Text to synthesize (omit when using --list-voices)
        text: Vec<String>,
        /// Voice name (cloned voice or CustomVoice preset, default: Vivian)
        #[arg(long, default_value = "Vivian")]
        voice: String,
        /// Spoken language (default: chinese)
        #[arg(long, default_value = "chinese")]
        language: String,
        /// Optional style/emotion instruction for CustomVoice presets
        #[arg(long)]
        instruct: Option<String>,
        /// Automatically verify synthesized speech with Qwen3-ASR
        #[arg(long)]
        verify_asr: bool,
        /// Disable EBU R128 loudness normalization
        #[arg(long)]
        no_loudnorm: bool,
        /// List available cloned and preset voices instead of synthesizing
        #[arg(long)]
        list_voices: bool,
        /// Copy generated WAV to this local path
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Transcribe an audio or video file locally via Qwen3-ASR
    Asr {
        /// Path to audio or video file
        file: PathBuf,
        /// Spoken language hint (default: Chinese)
        #[arg(long, default_value = "Chinese")]
        language: String,
        /// Output SRT subtitles instead of plain text
        #[arg(long)]
        srt: bool,
        /// Save transcription or SRT to this local file
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Send a prompt (and optional image) to Mira's local Splash or Colab 27B LLM/VLM
    Chat {
        /// User prompt text
        #[arg(required = true)]
        prompt: Vec<String>,
        /// Model ID (defaults to configured local Splash model; supports colab/qwen3.8-27b-heretic)
        #[arg(long, short = 'm')]
        model: Option<String>,
        /// Optional system instruction
        #[arg(long)]
        system: Option<String>,
        /// Optional local image path for multimodal vision input
        #[arg(long)]
        image: Option<PathBuf>,
        /// Sampling temperature
        #[arg(long)]
        temperature: Option<f32>,
        /// Maximum output tokens
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Output raw JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect or install the Mira Agent Skill for Pi, Claude, Codex, and Agents
    Skill {
        #[command(subcommand)]
        action: Option<SkillAction>,
    },
}

#[derive(Subcommand)]
enum SkillAction {
    /// Print the embedded Mira SKILL.md to stdout
    Show,
    /// Install Mira SKILL.md into agent skill directories (Pi, Agents, Claude, Codex)
    Install {
        /// Target agent directory: auto, pi, agents, claude, codex, or all
        #[arg(long, default_value = "auto")]
        target: String,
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
                if report.discovered_models.is_empty() {
                    println!("Models: (none found)");
                } else {
                    println!("Models: {}", report.discovered_models.join(", "));
                }
                for check in &report.checks {
                    let badge = if check.ok { "OK  " } else { "WARN" };
                    println!("  [{badge}] {:16} {}", check.name, check.detail);
                }
                if report.discovered_models.is_empty() {
                    println!(
                        "Tip:    No local LLM models found yet. Place MLX/Splash models in {} (or {}), or pull one from the Web Workbench after `mira serve`.",
                        cfg.llm.models_root, cfg.llm.hf_cache
                    );
                }
            }
        }
        Commands::InitConfig => {
            let api_key = generate_local_api_key();
            print!("{}", render_init_config(&api_key));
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
        Commands::Image {
            prompt,
            node,
            model,
            width,
            height,
            steps,
            guidance,
            seed,
            negative,
            reference,
            encoder,
            strength,
            lora,
            lora_scale,
            out,
            no_wait,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            let mut body = serde_json::json!({
                "prompt": prompt.join(" "),
            });
            let obj = body.as_object_mut().unwrap();
            if let Some(v) = node {
                obj.insert("node".into(), serde_json::json!(v));
            }
            if let Some(v) = model {
                obj.insert("model".into(), serde_json::json!(v));
            }
            if let Some(v) = width {
                obj.insert("width".into(), serde_json::json!(v));
            }
            if let Some(v) = height {
                obj.insert("height".into(), serde_json::json!(v));
            }
            if let Some(v) = steps {
                obj.insert("steps".into(), serde_json::json!(v));
            }
            if let Some(v) = guidance {
                obj.insert("guidance".into(), serde_json::json!(v));
            }
            if let Some(v) = seed {
                obj.insert("seed".into(), serde_json::json!(v));
            }
            if let Some(v) = negative {
                obj.insert("negative_prompt".into(), serde_json::json!(v));
            }
            if !reference.is_empty() {
                let mut encoded = Vec::with_capacity(reference.len());
                for ref_path in &reference {
                    encoded.push(read_file_as_base64(ref_path)?);
                }
                obj.insert("input_image_base64".into(), serde_json::json!(encoded[0]));
                if encoded.len() > 1 {
                    obj.insert("input_images_base64".into(), serde_json::json!(encoded));
                }
            }
            if let Some(v) = encoder {
                obj.insert("encoder".into(), serde_json::json!(v));
            }
            if let Some(v) = strength {
                obj.insert("strength".into(), serde_json::json!(v));
            }
            if let Some(v) = lora {
                obj.insert("lora".into(), serde_json::json!(v));
            }
            if let Some(v) = lora_scale {
                obj.insert("lora_scale".into(), serde_json::json!(v));
            }

            let submitted = send_json(
                client
                    .post(format!("{base}/api/images/generate"))
                    .bearer_auth(&api_key)
                    .json(&body)
                    .timeout(Duration::from_secs(30)),
                &base,
            )
            .await?;

            handle_async_media_job(
                &cfg_path,
                &base,
                &api_key,
                &client,
                submitted,
                out.as_deref(),
                None,
                no_wait,
                json,
            )
            .await?;
        }
        Commands::Video {
            prompt,
            node,
            model,
            width,
            height,
            frames,
            fps,
            steps,
            guidance,
            seed,
            negative,
            reference,
            from_last_frame,
            ref_audio,
            encoder,
            lora,
            lora_scale,
            out,
            no_wait,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            let mut body = serde_json::json!({
                "prompt": prompt.join(" "),
            });
            let obj = body.as_object_mut().unwrap();
            if let Some(v) = node {
                obj.insert("node".into(), serde_json::json!(v));
            }
            if let Some(v) = model {
                obj.insert("model".into(), serde_json::json!(v));
            }
            if let Some(v) = width {
                obj.insert("width".into(), serde_json::json!(v));
            }
            if let Some(v) = height {
                obj.insert("height".into(), serde_json::json!(v));
            }
            if let Some(v) = frames {
                obj.insert("num_frames".into(), serde_json::json!(v));
            }
            if let Some(v) = fps {
                obj.insert("fps".into(), serde_json::json!(v));
            }
            if let Some(v) = steps {
                obj.insert("steps".into(), serde_json::json!(v));
            }
            if let Some(v) = guidance {
                obj.insert("guidance".into(), serde_json::json!(v));
            }
            if let Some(v) = seed {
                obj.insert("seed".into(), serde_json::json!(v));
            }
            if let Some(v) = negative {
                obj.insert("negative_prompt".into(), serde_json::json!(v));
            }
            let mut encoded_refs = Vec::new();
            if let Some(ref vid_path) = from_last_frame {
                encoded_refs.push(extract_last_frame_as_base64(vid_path)?);
            }
            for ref_path in &reference {
                encoded_refs.push(read_file_as_base64(ref_path)?);
            }
            if !encoded_refs.is_empty() {
                obj.insert(
                    "input_image_base64".into(),
                    serde_json::json!(encoded_refs[0]),
                );
                if encoded_refs.len() > 1 {
                    obj.insert(
                        "input_images_base64".into(),
                        serde_json::json!(encoded_refs),
                    );
                }
            }
            if let Some(ref audio_path) = ref_audio {
                let b64 = read_file_as_base64(audio_path)?;
                obj.insert("input_audio_base64".into(), serde_json::json!(b64));
            }
            if let Some(v) = encoder {
                obj.insert("encoder".into(), serde_json::json!(v));
            }
            if let Some(v) = lora {
                obj.insert("lora".into(), serde_json::json!(v));
            }
            if let Some(v) = lora_scale {
                obj.insert("lora_scale".into(), serde_json::json!(v));
            }

            let submitted = send_json(
                client
                    .post(format!("{base}/api/videos/generate"))
                    .bearer_auth(&api_key)
                    .json(&body)
                    .timeout(Duration::from_secs(30)),
                &base,
            )
            .await?;

            handle_async_media_job(
                &cfg_path,
                &base,
                &api_key,
                &client,
                submitted,
                out.as_deref(),
                None,
                no_wait,
                json,
            )
            .await?;
        }
        Commands::Music {
            prompt,
            lyrics,
            lyrics_file,
            instrumental,
            duration,
            steps,
            seed,
            format,
            out,
            no_wait,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            let resolved_lyrics =
                match (lyrics, lyrics_file) {
                    (Some(l), _) => Some(l),
                    (None, Some(path)) => Some(fs::read_to_string(&path).with_context(|| {
                        format!("failed to read lyrics file {}", path.display())
                    })?),
                    (None, None) => None,
                };
            let mut body = serde_json::json!({
                "prompt": prompt.join(" "),
                "instrumental": instrumental,
                "duration_sec": duration,
                "steps": steps,
            });
            let obj = body.as_object_mut().unwrap();
            if let Some(l) = resolved_lyrics {
                obj.insert("lyrics".into(), serde_json::json!(l));
            }
            if let Some(s) = seed {
                obj.insert("seed".into(), serde_json::json!(s));
            }

            let export_fmt = format.or_else(|| {
                out.as_ref()
                    .and_then(|p| p.extension())
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .filter(|e| matches!(e.as_str(), "flac" | "mp3" | "m4a" | "wav"))
            });

            let submitted = send_json(
                client
                    .post(format!("{base}/api/music/generate"))
                    .bearer_auth(&api_key)
                    .json(&body)
                    .timeout(Duration::from_secs(30)),
                &base,
            )
            .await?;

            handle_async_media_job(
                &cfg_path,
                &base,
                &api_key,
                &client,
                submitted,
                out.as_deref(),
                export_fmt.as_deref(),
                no_wait,
                json,
            )
            .await?;
        }
        Commands::Tts {
            text,
            voice,
            language,
            instruct,
            verify_asr,
            no_loudnorm,
            list_voices,
            out,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            if list_voices {
                let data = send_json(
                    client
                        .get(format!("{base}/api/voices"))
                        .bearer_auth(&api_key)
                        .timeout(Duration::from_secs(15)),
                    &base,
                )
                .await?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&data)?);
                } else if let Some(voices) = data.get("voices").and_then(|v| v.as_array()) {
                    for v in voices {
                        println!(
                            "{:<20} {:<10} {:<10} {}",
                            v.get("id").and_then(|x| x.as_str()).unwrap_or("-"),
                            v.get("mode").and_then(|x| x.as_str()).unwrap_or("-"),
                            v.get("language").and_then(|x| x.as_str()).unwrap_or(""),
                            v.get("name").and_then(|x| x.as_str()).unwrap_or("")
                        );
                    }
                }
                return Ok(());
            }
            if text.is_empty() {
                return Err(anyhow!(
                    "text is required unless --list-voices is specified"
                ));
            }
            let mut body = serde_json::json!({
                "input": text.join(" "),
                "voice": voice,
                "language": language,
                "verify_asr": verify_asr,
                "loudnorm": !no_loudnorm,
            });
            if let Some(inst) = instruct {
                body["instruct"] = serde_json::json!(inst);
            }
            let mut data = send_json(
                client
                    .post(format!("{base}/api/voice/synthesize"))
                    .bearer_auth(&api_key)
                    .json(&body)
                    .timeout(Duration::from_secs(600)),
                &base,
            )
            .await?;

            let mut final_path = data
                .get("artifact_path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if let Some(dest) = out {
                if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                if !final_path.is_empty() && Path::new(&final_path).is_file() {
                    fs::copy(&final_path, &dest)?;
                } else if let Some(url) = data.get("artifact_url").and_then(|v| v.as_str()) {
                    download_artifact_url(&client, &base, &api_key, url, None, &dest).await?;
                }
                final_path = dest.display().to_string();
                data["saved_to"] = serde_json::json!(&final_path);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                if let Some(v) = data.get("verification") {
                    eprintln!(
                        "ASR verify: passed={} similarity={:.1}%",
                        v.get("passed").and_then(|x| x.as_bool()).unwrap_or(false),
                        v.get("similarity").and_then(|x| x.as_f64()).unwrap_or(0.0) * 100.0
                    );
                }
                println!("{final_path}");
            }
        }
        Commands::Asr {
            file,
            language,
            srt,
            out,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            let bytes = fs::read(&file)
                .with_context(|| format!("failed to read audio file {}", file.display()))?;
            let filename = file
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("audio.wav");
            let (content_type, body) = build_transcription_multipart(filename, &bytes, &language);
            let data = send_json(
                client
                    .post(format!("{base}/api/voice/transcribe"))
                    .bearer_auth(&api_key)
                    .header(reqwest::header::CONTENT_TYPE, content_type)
                    .body(body)
                    .timeout(Duration::from_secs(600)),
                &base,
            )
            .await?;

            let rendered = if srt {
                data.get("srt").and_then(|v| v.as_str()).unwrap_or("")
            } else {
                data.get("text").and_then(|v| v.as_str()).unwrap_or("")
            };
            if let Some(dest) = out {
                if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&dest, rendered)?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                println!("{rendered}");
            }
        }
        Commands::Chat {
            prompt,
            model,
            system,
            image,
            temperature,
            max_tokens,
            json,
        } => {
            let (base, api_key, client) = daemon_client(&cfg_path)?;
            let cfg = MiraConfig::load_or_default(&cfg_path)?;
            let chosen_model = model.or(cfg.llm.default_model).unwrap_or_default();
            let mut messages = Vec::new();
            if let Some(sys) = system {
                messages.push(serde_json::json!({ "role": "system", "content": sys }));
            }
            let text_prompt = prompt.join(" ");
            if let Some(img_path) = image {
                let b64 = read_file_as_base64(&img_path)?;
                let mime = mime_guess::from_path(&img_path)
                    .first_or_octet_stream()
                    .essence_str()
                    .to_string();
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": [
                        { "type": "text", "text": text_prompt },
                        { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
                    ]
                }));
            } else {
                messages.push(serde_json::json!({ "role": "user", "content": text_prompt }));
            }
            let mut body = serde_json::json!({
                "model": chosen_model,
                "messages": messages,
                "stream": false,
            });
            if let Some(t) = temperature {
                body["temperature"] = serde_json::json!(t);
            }
            if let Some(mt) = max_tokens {
                body["max_tokens"] = serde_json::json!(mt);
            }
            let timeout_secs = if chosen_model.starts_with("colab/") {
                1200
            } else {
                300
            };
            let data = send_json(
                client
                    .post(format!("{base}/v1/chat/completions"))
                    .bearer_auth(&api_key)
                    .json(&body)
                    .timeout(Duration::from_secs(timeout_secs)),
                &base,
            )
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let content = data
                    .pointer("/choices/0/message/content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                println!("{content}");
            }
        }
        Commands::Skill { action } => match action.unwrap_or(SkillAction::Show) {
            SkillAction::Show => {
                print!("{EMBEDDED_SKILL_MD}");
            }
            SkillAction::Install { target } => {
                let targets = resolve_skill_targets(&target)?;
                if targets.is_empty() {
                    return Err(anyhow!(
                        "no agent skill directories detected; pass --target pi|agents|claude|codex|all"
                    ));
                }
                for dir in targets {
                    fs::create_dir_all(&dir)?;
                    let skill_file = dir.join("SKILL.md");
                    fs::write(&skill_file, EMBEDDED_SKILL_MD)?;
                    println!("Installed Mira skill -> {}", skill_file.display());
                }
            }
        },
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

#[allow(clippy::too_many_arguments)]
async fn handle_async_media_job(
    cfg_path: &Path,
    base: &str,
    api_key: &str,
    client: &reqwest::Client,
    submitted: serde_json::Value,
    out: Option<&Path>,
    export_format: Option<&str>,
    no_wait: bool,
    json: bool,
) -> Result<()> {
    let job_id = submitted
        .get("job_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("missing job_id in response: {submitted}"))?
        .to_string();

    if no_wait {
        if json {
            println!("{}", serde_json::to_string_pretty(&submitted)?);
        } else {
            println!("{job_id}");
        }
        return Ok(());
    }

    let mut final_job = wait_for_job(base, api_key, client, &job_id).await?;
    let status = final_job
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    if status != "succeeded" {
        let err_msg = final_job
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("job failed");
        if json {
            println!("{}", serde_json::to_string_pretty(&final_job)?);
        }
        return Err(anyhow!("job {job_id} {status}: {err_msg}"));
    }

    let cfg = MiraConfig::load_or_default(cfg_path)?;
    let outputs_root = expand_tilde(&cfg.storage.outputs_dir);
    let primary_artifact = pick_primary_artifact(&final_job);
    let mut local_path: Option<PathBuf> = primary_artifact.as_deref().map(|art| {
        if let Some(rel) = art.strip_prefix("/api/artifacts/") {
            outputs_root.join(rel)
        } else {
            outputs_root.join(&job_id).join(art)
        }
    });

    if let Some(dest) = out {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        if let Some(art_url) = primary_artifact.as_deref() {
            let api_url = if art_url.starts_with("/api/artifacts/") {
                art_url.to_string()
            } else {
                format!("/api/artifacts/{job_id}/{art_url}")
            };
            download_artifact_url(client, base, api_key, &api_url, export_format, dest).await?;
            local_path = Some(dest.to_path_buf());
        }
    }

    if let Some(ref p) = local_path {
        final_job["local_path"] = serde_json::json!(p.display().to_string());
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&final_job)?);
    } else if let Some(p) = local_path {
        println!("{}", p.display());
    } else {
        println!("{job_id}");
    }
    Ok(())
}

async fn wait_for_job(
    base: &str,
    api_key: &str,
    client: &reqwest::Client,
    job_id: &str,
) -> Result<serde_json::Value> {
    let mut last_step = String::new();
    loop {
        let data = send_json(
            client
                .get(format!("{base}/api/jobs/{job_id}"))
                .bearer_auth(api_key)
                .timeout(Duration::from_secs(15)),
            base,
        )
        .await?;
        let status = data
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let step = data
            .get("step_info")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let pct = data
            .get("progress_pct")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let label = format!("{status}:{pct:.0}%:{step}");
        if label != last_step {
            eprintln!("[mira:{job_id}] {status} ({pct:.0}%) {step}");
            last_step = label;
        }
        if matches!(status, "succeeded" | "failed" | "cancelled") {
            return Ok(data);
        }
        tokio::time::sleep(Duration::from_millis(1200)).await;
    }
}

fn pick_primary_artifact(job: &serde_json::Value) -> Option<String> {
    let arts = job.get("artifacts").and_then(|v| v.as_array())?;
    for preferred in [".mp4", ".png", ".jpg", ".webp", ".wav", ".flac", ".mp3"] {
        if let Some(found) = arts
            .iter()
            .filter_map(|v| v.as_str())
            .find(|a| a.to_ascii_lowercase().ends_with(preferred))
        {
            return Some(found.to_string());
        }
    }
    arts.first()
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
}

async fn download_artifact_url(
    client: &reqwest::Client,
    base: &str,
    api_key: &str,
    artifact_url: &str,
    export_format: Option<&str>,
    dest: &Path,
) -> Result<()> {
    let mut full = if artifact_url.starts_with("http://") || artifact_url.starts_with("https://") {
        artifact_url.to_string()
    } else {
        format!("{base}{artifact_url}")
    };
    if let Some(fmt) = export_format {
        let sep = if full.contains('?') { '&' } else { '?' };
        full.push_str(&format!("{sep}format={fmt}"));
    }
    let resp = client
        .get(&full)
        .bearer_auth(api_key)
        .timeout(Duration::from_secs(180))
        .send()
        .await
        .with_context(|| format!("failed to download artifact from {full}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("artifact download failed ({status}): {body}"));
    }
    let bytes = resp.bytes().await?;
    fs::write(dest, &bytes).with_context(|| format!("failed to write {}", dest.display()))?;
    Ok(())
}

fn read_file_as_base64(path: &Path) -> Result<String> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read reference file {}", path.display()))?;
    Ok(encode_base64(&bytes))
}

fn extract_last_frame_as_base64(video_path: &Path) -> Result<String> {
    if !video_path.is_file() {
        return Err(anyhow!(
            "video file for --from-last-frame not found: {}",
            video_path.display()
        ));
    }
    let output = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-sseof",
            "-0.15",
            "-i",
            &video_path.to_string_lossy(),
            "-update",
            "1",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ])
        .output()
        .context("failed to execute ffmpeg for --from-last-frame (ensure ffmpeg is installed)")?;
    if !output.status.success() || output.stdout.is_empty() {
        return Err(anyhow!(
            "ffmpeg failed extracting last frame from {}: {}",
            video_path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(encode_base64(&output.stdout))
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn build_transcription_multipart(
    filename: &str,
    audio_bytes: &[u8],
    language: &str,
) -> (String, Vec<u8>) {
    let boundary = format!("----MiraBoundary{}", uuid::Uuid::new_v4().simple());
    let safe_name = filename.replace(['"', '\r', '\n'], "_");
    let mime = mime_guess::from_path(filename)
        .first_or_octet_stream()
        .essence_str()
        .to_string();
    let mut body = Vec::with_capacity(audio_bytes.len() + 512);
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\r\n\r\n");
    body.extend_from_slice(language.as_bytes());
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"file\"; filename=\"{safe_name}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(audio_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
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
                anyhow!(
                    "unsupported skill target '{other}'; expected auto, pi, agents, claude, codex, or all"
                )
            }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_base64_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"Hello Mira"), "SGVsbG8gTWlyYQ==");
    }

    #[test]
    fn builds_valid_multipart_transcription_body() {
        let (ct, body) = build_transcription_multipart("clip.wav", b"RIFFDATA", "Chinese");
        assert!(ct.starts_with("multipart/form-data; boundary=----MiraBoundary"));
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("name=\"language\"\r\n\r\nChinese"));
        assert!(text.contains("name=\"file\"; filename=\"clip.wav\""));
        assert!(text.contains("RIFFDATA"));
    }

    #[test]
    fn picks_primary_media_artifact_over_metadata_json() {
        let job = serde_json::json!({
            "artifacts": ["metadata.json", "output.png"]
        });
        assert_eq!(pick_primary_artifact(&job).as_deref(), Some("output.png"));
    }
}
