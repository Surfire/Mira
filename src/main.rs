use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use mira::config::{MiraConfig, default_config_path};
use mira::diagnose::run_diagnose;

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
    /// Check local toolchain, engines, config, and node readiness
    Diagnose {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },
    /// Print the built-in example configuration (mira.example.toml)
    InitConfig,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg_path = cli.config.unwrap_or_else(default_config_path);

    match cli.command {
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
                for check in &report.checks {
                    let badge = if check.ok { "OK  " } else { "WARN" };
                    println!("  [{badge}] {:16} {}", check.name, check.detail);
                }
            }
        }
        Commands::InitConfig => {
            print!("{}", include_str!("../mira.example.toml"));
        }
    }

    Ok(())
}
