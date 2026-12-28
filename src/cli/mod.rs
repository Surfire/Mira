pub mod char;
pub mod chat;
pub mod client;
pub mod daemon;
pub mod mcp;
pub mod media;
pub mod nodes;

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use mira::config::{MiraConfig, default_config_path, generate_local_api_key, render_init_config};
use mira::diagnose::{
    DiagnoseOptions, SEVERITY_CRITICAL, apply_diagnose_fixes, run_diagnose_async,
};
use mira::gateway;

use self::char::CharAction;
use self::chat::{BatchArgs, ChatArgs, EnhanceArgs};
use self::client::{CliContext, CliError};
use self::daemon::DaemonAction;
use self::media::{AsrArgs, ImageArgs, JobsAction, MusicArgs, RunArgs, TtsArgs, VideoArgs};
use self::nodes::{ColabAction, LorasAction, ModelsAction, NodesAction, SkillAction};

#[derive(Parser, Debug)]
#[command(
    name = "mira",
    version,
    about = "Personal multi-node, multimodal local AI hub"
)]
pub struct Cli {
    /// Path to mira.toml (defaults to ~/.config/mira/mira.toml)
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// Output machine-readable JSON on stdout (and structured JSON errors on stderr)
    #[arg(long, global = true)]
    pub json: bool,

    /// Override Mira gateway host (for serve and client commands)
    #[arg(long, global = true)]
    pub host: Option<String>,

    /// Override Mira gateway port (for serve and client commands)
    #[arg(long, global = true)]
    pub port: Option<u16>,

    /// Disable automatic loopback gateway wake-up when daemon is unreachable
    #[arg(long = "no-autostart", global = true)]
    pub no_autostart: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionShell {
    Zsh,
    Bash,
    Fish,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Start the Mira control-plane daemon and embedded Web Workbench
    Serve,
    /// Show live daemon status, models, and compute telemetry
    Status,
    /// Check local toolchain, engines, config, daemon, and node readiness
    Diagnose {
        /// Safely initialize missing mira.toml (0600), storage dirs, and embedded Python workers
        #[arg(long)]
        fix: bool,
        /// Probe enabled remote SSH/Colab nodes with an extended network timeout
        #[arg(long)]
        network: bool,
    },
    /// Print a starter mira.toml configuration with a fresh local API key
    InitConfig,
    /// Manage the macOS LaunchAgent background daemon (`local.mira.gateway`)
    Daemon {
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// Run Mira's native stdio Model Context Protocol (MCP 2024-11-05) JSON-RPC server
    Mcp {
        /// Expose advanced catalog, evaluation, character, workflow, and Colab admin tools
        #[arg(long)]
        admin: bool,
    },
    /// Emit lightweight shell completion script for zsh, bash, or fish
    Completions {
        /// Target shell
        #[arg(value_enum)]
        shell: CompletionShell,
    },
    /// Execute a PEP 723 Python workflow script on the ephemeral WSL CUDA runner
    Run(RunArgs),
    /// Inspect, wait on, cancel, or recover asynchronous generation jobs
    Jobs {
        #[command(subcommand)]
        action: Option<JobsAction>,
    },
    /// Inspect or prune the remote WSL LRU model cache
    Cache {
        /// Prune oldest models exceeding configured max_gb
        #[arg(long)]
        prune: bool,
    },
    /// Check GitHub Releases for a newer version of Mira
    Update,
    /// Manage and probe Mira compute nodes (Mac, SSH/WSL CUDA, Colab Gate)
    Nodes {
        #[command(subcommand)]
        action: Option<NodesAction>,
    },
    /// Inspect, add, or delete models across Mac, WSL CUDA, and Colab
    Models {
        #[command(subcommand)]
        action: Option<ModelsAction>,
    },
    /// Discover installed LoRA adapters (with optional trigger words) on remote CUDA nodes
    Loras {
        #[command(subcommand)]
        action: Option<LorasAction>,
    },
    /// Get or set Splash Energy Mode GPU share percent (50-100)
    GpuShare {
        /// Target GPU share percent (50-100; omit to show current value)
        percent: Option<u8>,
    },
    /// Control the elastic Colab GPU gateway and 27B VLM lifecycle
    Colab {
        #[command(subcommand)]
        action: Option<ColabAction>,
    },
    /// Enhance an image or video prompt using a warm local Splash LLM
    Enhance(EnhanceArgs),
    /// Generate or edit an image using the configured compute routing
    Image(ImageArgs),
    /// Manage local character profiles (unique face anchor, hard constraints, and one-step 1024x1024 head anchor)
    Char {
        #[command(subcommand)]
        action: Option<CharAction>,
    },
    /// Generate a video using the configured compute routing (native audio on supported models)
    Video(VideoArgs),
    /// Generate music locally on Apple Silicon MLX (MiniMax-Music3)
    Music(MusicArgs),
    /// Synthesize speech locally via Qwen3-TTS (supports cloned voices and ASR verification)
    Tts(TtsArgs),
    /// Transcribe an audio or video file locally via Qwen3-ASR
    Asr(AsrArgs),
    /// Send a prompt (and optional images/video/files) to Mira's local Splash or Colab remote LLM/VLM
    Chat(ChatArgs),
    /// Dispatch a JSONL batch of prompts concurrently with shared prefix KV prefill
    Batch(BatchArgs),
    /// Inspect or install the Mira Agent Skill for Pi, Claude, Codex, Antigravity, and Agents
    Skill {
        #[command(subcommand)]
        action: Option<SkillAction>,
    },
}

fn command_allows_autostart(cmd: &Commands) -> bool {
    matches!(
        cmd,
        Commands::Chat(_)
            | Commands::Batch(_)
            | Commands::Enhance(_)
            | Commands::Image(_)
            | Commands::Video(_)
            | Commands::Music(_)
            | Commands::Tts(_)
            | Commands::Asr(_)
            | Commands::Run(_)
            | Commands::Char { .. }
    )
}

pub async fn run(cli: Cli) -> Result<()> {
    let ctx = CliContext {
        config_path: cli.config.unwrap_or_else(default_config_path),
        host_override: cli.host,
        port_override: cli.port,
        json: cli.json,
        no_autostart: cli.no_autostart || !command_allows_autostart(&cli.command),
    };

    match cli.command {
        Commands::Serve => {
            let cfg = ctx.load_config()?;
            gateway::run_server(cfg, ctx.config_path).await?;
        }
        Commands::Status => nodes::run_status(&ctx).await?,
        Commands::Diagnose { fix, network } => run_diagnose_cmd(&ctx, fix, network).await?,
        Commands::InitConfig => {
            let api_key = generate_local_api_key();
            print!("{}", render_init_config(&api_key));
        }
        Commands::Daemon { action } => daemon::run_daemon(&ctx, action).await?,
        Commands::Mcp { admin } => mcp::run_mcp_stdio(&ctx, admin).await?,
        Commands::Completions { shell } => {
            print!("{}", render_completions(shell));
        }
        Commands::Run(args) => media::run_workflow_cmd(&ctx, args).await?,
        Commands::Jobs { action } => media::run_jobs(&ctx, action).await?,
        Commands::Cache { prune } => nodes::run_cache(&ctx, prune).await?,
        Commands::Update => nodes::run_update(&ctx).await?,
        Commands::Nodes { action } => nodes::run_nodes(&ctx, action).await?,
        Commands::Models { action } => nodes::run_models(&ctx, action).await?,
        Commands::Loras { action } => nodes::run_loras(&ctx, action).await?,
        Commands::GpuShare { percent } => nodes::run_gpu_share(&ctx, percent).await?,
        Commands::Colab { action } => nodes::run_colab(&ctx, action).await?,
        Commands::Enhance(args) => chat::run_enhance(&ctx, args).await?,
        Commands::Image(args) => media::run_image(&ctx, args).await?,
        Commands::Char { action } => char::run_char(&ctx, action).await?,
        Commands::Video(args) => media::run_video(&ctx, args).await?,
        Commands::Music(args) => media::run_music(&ctx, args).await?,
        Commands::Tts(args) => media::run_tts(&ctx, args).await?,
        Commands::Asr(args) => media::run_asr(&ctx, args).await?,
        Commands::Chat(args) => chat::run_chat(&ctx, args).await?,
        Commands::Batch(args) => chat::run_batch(&ctx, args).await?,
        Commands::Skill { action } => nodes::run_skill(&ctx, action)?,
    }

    Ok(())
}

fn load_diagnose_config(ctx: &CliContext) -> MiraConfig {
    ctx.load_config().unwrap_or_else(|_| {
        let mut cfg = MiraConfig::default();
        if let Some(ref host) = ctx.host_override {
            cfg.server.host = host.clone();
        }
        if let Some(port) = ctx.port_override {
            cfg.server.port = port;
        }
        cfg
    })
}

async fn run_diagnose_cmd(ctx: &CliContext, fix: bool, network: bool) -> Result<()> {
    // Allow diagnose to inspect an invalid mira.toml instead of crashing early.
    let mut cfg = load_diagnose_config(ctx);

    let fixes = if fix {
        let (_healed_cfg, applied) = apply_diagnose_fixes(&ctx.config_path, &cfg)?;
        cfg = load_diagnose_config(ctx);
        applied
    } else {
        Vec::new()
    };

    let opts = DiagnoseOptions {
        probe_daemon: true,
        probe_network: true,
        network_timeout: if network {
            Duration::from_secs(5)
        } else {
            Duration::from_millis(1800)
        },
    };
    let report = run_diagnose_async(&ctx.config_path, &cfg, opts, fixes).await;

    if ctx.json {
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
        if !report.fixes_applied.is_empty() {
            println!("Fixes applied:");
            for f in &report.fixes_applied {
                println!("  [FIX ] {:18} {}", f.name, f.detail);
            }
        }
        for check in &report.checks {
            let badge = if check.ok {
                "OK  "
            } else if check.severity == SEVERITY_CRITICAL {
                "FAIL"
            } else {
                "WARN"
            };
            println!("  [{badge}] {:18} {}", check.name, check.detail);
        }
        if report.discovered_models.is_empty() {
            println!(
                "Tip:    No local LLM models found yet. Place MLX/Splash models in {} (or {}), or pull one from the Web Workbench after `mira serve`.",
                cfg.llm.models_root, cfg.llm.hf_cache
            );
        }
    }

    if report.has_critical_failures {
        return Err(CliError::General(
            "diagnostics reported critical failures (run `mira diagnose --fix` to repair local config/storage/workers)"
                .to_string(),
        )
        .into());
    }
    Ok(())
}

pub fn render_completions(shell: CompletionShell) -> &'static str {
    match shell {
        CompletionShell::Zsh => ZSH_COMPLETIONS,
        CompletionShell::Bash => BASH_COMPLETIONS,
        CompletionShell::Fish => FISH_COMPLETIONS,
    }
}

const ZSH_COMPLETIONS: &str = r#"#compdef mira
# Mira CLI zsh completions — add via: eval "$(mira completions zsh)"

_mira() {
  local -a commands daemon_cmds nodes_cmds models_cmds colab_cmds char_cmds jobs_cmds skill_cmds shells
  commands=(
    'serve:Start the Mira control-plane daemon and Web Workbench'
    'status:Show live daemon status, models, and compute telemetry'
    'diagnose:Check local toolchain, config, daemon, and node readiness'
    'init-config:Print a starter mira.toml with a fresh local API key'
    'daemon:Manage the macOS LaunchAgent background daemon'
    'mcp:Run native stdio MCP JSON-RPC server'
    'completions:Generate shell completion scripts'
    'run:Execute a PEP 723 Python workflow on WSL CUDA'
    'jobs:Inspect, wait on, cancel, or recover async jobs'
    'cache:Inspect or prune remote WSL LRU model cache'
    'update:Check GitHub Releases for a newer version of Mira'
    'nodes:Manage and probe compute nodes'
    'models:Inspect, add, or delete models across nodes'
    'gpu-share:Get or set Splash Energy Mode GPU share percent (50-100)'
    'colab:Control elastic Colab GPU gateway and VLM'
    'enhance:Enhance an image or video prompt via local Splash LLM'
    'image:Generate or edit an image'
    'char:Manage local character profiles and 1024x1024 face anchors'
    'video:Generate a video with native stereo audio'
    'music:Generate music locally on Apple Silicon MLX'
    'tts:Synthesize speech locally via Qwen3-TTS'
    'asr:Transcribe audio or video locally via Qwen3-ASR'
    'chat:Send a prompt, images, video, or files to local/remote LLM/VLM'
    'batch:Dispatch a JSONL batch of prompts concurrently with shared prefix KV prefill'
    'skill:Inspect or install the Mira Agent Skill'
  )
  daemon_cmds=('install:Install and start LaunchAgent' 'uninstall:Stop and remove LaunchAgent' 'status:Show LaunchAgent and health status' 'logs:Show or follow daemon logs')
  nodes_cmds=('list:List compute nodes' 'probe:Probe a compute node')
  models_cmds=('list:List unified model catalog' 'add:Register a custom model' 'import:Import local weights' 'delete-plan:Preview a deletion plan' 'delete:Unregister a model or delete weights' 'default:Set the default local LLM' 'download-preview:Preview available files' 'download:Download model weights' 'test:Evaluate a model' 'compare:Compare models on one node')
  colab_cmds=('status:Show Colab gate status' 'wake:Wake Colab GPU VM' 'stop:Stop Colab GPU VM' 'vlm:Control Colab VLM' 'prepare:Sync 0-CU Colab Drive cache')
  char_cmds=('list:List saved characters' 'show:Inspect a character profile' 'save:Create or update a character profile' 'anchor:Generate a 1024x1024 head face anchor' 'delete:Delete a saved character')
  jobs_cmds=('list:List active and recent jobs' 'get:Inspect a single job' 'wait:Wait for job completion and optionally save artifact' 'cancel:Request job cancellation' 'fetch:Retry remote artifact fetch for a fetch_failed job')
  skill_cmds=('show:Print embedded SKILL.md' 'install:Install SKILL.md for agents')
  shells=('zsh' 'bash' 'fish')

  _arguments -C \
    '--config[Path to mira.toml]:file:_files' \
    '--json[Output machine-readable JSON]' \
    '--host[Override Mira gateway host]:host:' \
    '--port[Override Mira gateway port]:port:' \
    '1:command:->cmd' \
    '*::arg:->args'

  case "$state" in
    cmd)
      _describe -t commands 'mira commands' commands
      ;;
    args)
      case "$words[1]" in
        daemon) _describe -t daemon_cmds 'daemon subcommands' daemon_cmds ;;
        nodes) _describe -t nodes_cmds 'nodes subcommands' nodes_cmds ;;
        models)
          if (( CURRENT <= 2 )); then
            _describe -t models_cmds 'models subcommands' models_cmds
          else
            words=("${(@)words[2,-1]}")
            (( CURRENT-- ))
            case "$words[1]" in
              delete) _arguments '--node[Target compute node]:node:' '--delete-files[Remove exclusive weight files]' '--plan-token[Token from the reviewed deletion plan]:token:' '--yes[Confirm deletion]' '1:model ID:' ;;
              delete-plan) _arguments '--node[Target compute node]:node:' '--delete-files[Include exclusive weight files in the plan]' '1:model ID:' ;;
            esac
          fi
          ;;
        colab) _describe -t colab_cmds 'colab subcommands' colab_cmds ;;
        char) _describe -t char_cmds 'char subcommands' char_cmds ;;
        jobs) _describe -t jobs_cmds 'jobs subcommands' jobs_cmds ;;
        skill) _describe -t skill_cmds 'skill subcommands' skill_cmds ;;
        completions) _values 'shell' $shells ;;
        diagnose) _arguments '--fix[Auto-repair config, storage, and workers]' '--network[Extended remote node probe timeout]' '--json[Output JSON]' ;;
        tts) _arguments '--voice[Voice ID or preset]:voice:' '--style[Style ID for cloned voice]:style:' '--language[Spoken language]:lang:' '--instruct[Emotion/style instruction for CustomVoice]:text:' '--temperature[Sampling temperature]:num:' '--verify-asr[Verify via Qwen3-ASR]' '--no-loudnorm[Disable EBU R128 loudnorm]' '--list-voices[List available voices and styles]' '--play[Play synthesized audio on macOS]' '-o[Output WAV path]:file:_files' '--out[Output WAV path]:file:_files' ;;
        *) _files ;;
      esac
      ;;
  esac
}

compdef _mira mira
"#;

const BASH_COMPLETIONS: &str = r#"# Mira CLI bash completions — add via: eval "$(mira completions bash)"

_mira_completions() {
  local cur prev cmd
  COMPREPLY=()
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev="${COMP_WORDS[COMP_CWORD-1]}"
  cmd="${COMP_WORDS[1]}"

  local global_flags="--config --json --host --port --no-autostart --help --version"
  local commands="serve status diagnose init-config daemon mcp completions run jobs cache update nodes models gpu-share colab enhance image char video music tts asr chat batch skill"

  if [[ ${COMP_CWORD} -eq 1 ]]; then
    COMPREPLY=( $(compgen -W "${commands} ${global_flags}" -- "${cur}") )
    return 0
  fi

  case "${cmd}" in
    daemon)
      COMPREPLY=( $(compgen -W "install uninstall status logs --bin --lines --follow ${global_flags}" -- "${cur}") )
      ;;
    nodes)
      COMPREPLY=( $(compgen -W "list probe ${global_flags}" -- "${cur}") )
      ;;
    models)
      local model_options="list add import delete-plan delete default download-preview download test compare --node --refresh-wsl --modality"
      case "${COMP_WORDS[2]}" in
        delete) model_options="--node --delete-files --plan-token --yes" ;;
        delete-plan) model_options="--node --delete-files" ;;
      esac
      COMPREPLY=( $(compgen -W "${model_options} ${global_flags}" -- "${cur}") )
      ;;
    colab)
      COMPREPLY=( $(compgen -W "status wake stop vlm prepare --accelerator-order --fallback-timeout-secs --idle-timeout-min --profile ${global_flags}" -- "${cur}") )
      ;;
    char)
      COMPREPLY=( $(compgen -W "list show save anchor delete --name --face --constraint --clear-constraints --negative --voice --force --from --crop --apply --out ${global_flags}" -- "${cur}") )
      ;;
    jobs)
      COMPREPLY=( $(compgen -W "list get wait cancel fetch --modality --limit --out --format ${global_flags}" -- "${cur}") )
      ;;
    skill)
      COMPREPLY=( $(compgen -W "show install --target ${global_flags}" -- "${cur}") )
      ;;
    diagnose)
      COMPREPLY=( $(compgen -W "--fix --network ${global_flags}" -- "${cur}") )
      ;;
    tts)
      COMPREPLY=( $(compgen -W "--voice --style --language --instruct --temperature --verify-asr --no-loudnorm --list-voices --play --out -o ${global_flags}" -- "${cur}") )
      ;;
    completions)
      COMPREPLY=( $(compgen -W "zsh bash fish" -- "${cur}") )
      ;;
    *)
      COMPREPLY=( $(compgen -W "${global_flags}" -- "${cur}") )
      ;;
  esac
}

complete -o default -F _mira_completions mira
"#;

const FISH_COMPLETIONS: &str = r#"# Mira CLI fish completions — add via: mira completions fish | source

set -l mira_cmds serve status diagnose init-config daemon mcp completions run jobs cache update nodes models gpu-share colab enhance image char video music tts asr chat batch skill

complete -c mira -l config -r -d 'Path to mira.toml'
complete -c mira -l json -d 'Output machine-readable JSON'
complete -c mira -l host -r -d 'Override Mira gateway host'
complete -c mira -l port -r -d 'Override Mira gateway port'

complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a serve -d 'Start Mira control-plane daemon'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a status -d 'Show live daemon status and telemetry'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a diagnose -d 'Check toolchain, config, daemon, and nodes'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a init-config -d 'Print starter mira.toml'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a daemon -d 'Manage macOS LaunchAgent daemon'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a mcp -d 'Run native stdio MCP JSON-RPC server'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a completions -d 'Emit shell completions'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a run -d 'Run PEP 723 Python workflow on WSL CUDA'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a jobs -d 'Inspect, wait on, cancel, or recover async jobs'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a cache -d 'Inspect or prune WSL LRU cache'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a update -d 'Check GitHub Releases for updates'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a nodes -d 'Manage and probe compute nodes'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a models -d 'Unified model catalog CRUD'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a gpu-share -d 'Get or set Splash Energy Mode GPU share (50-100)'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a colab -d 'Control Colab GPU gateway and VLM'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a enhance -d 'Enhance prompt via local Splash LLM'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a image -d 'Generate or edit an image'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a char -d 'Manage local character profiles and face anchors'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a video -d 'Generate a video with stereo audio'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a music -d 'Generate music on Apple Silicon MLX'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a tts -d 'Synthesize speech via Qwen3-TTS'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a asr -d 'Transcribe audio/video via Qwen3-ASR'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a chat -d 'Chat or multimodal prompt to LLM/VLM'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a batch -d 'Concurrent JSONL batch inference'
complete -c mira -n "not __fish_seen_subcommand_from $mira_cmds" -a skill -d 'Inspect or install Mira SKILL.md'

complete -c mira -n "__fish_seen_subcommand_from daemon" -a "install uninstall status logs"
complete -c mira -n "__fish_seen_subcommand_from nodes" -a "list probe"
set -l model_cmds list add import delete-plan delete default download-preview download test compare
complete -c mira -n "__fish_seen_subcommand_from models; and not __fish_seen_subcommand_from $model_cmds" -a "$model_cmds"
complete -c mira -n "__fish_seen_subcommand_from models; and __fish_seen_subcommand_from delete delete-plan" -l node -r -d 'Target compute node'
complete -c mira -n "__fish_seen_subcommand_from models; and __fish_seen_subcommand_from delete delete-plan" -l delete-files -d 'Include exclusive model weight files'
complete -c mira -n "__fish_seen_subcommand_from models; and __fish_seen_subcommand_from delete" -l plan-token -x -d 'Token from the reviewed deletion plan'
complete -c mira -n "__fish_seen_subcommand_from models; and __fish_seen_subcommand_from delete" -l yes -d 'Confirm deletion'
complete -c mira -n "__fish_seen_subcommand_from colab" -a "status wake stop vlm prepare"
complete -c mira -n "__fish_seen_subcommand_from char" -a "list show save anchor delete"
complete -c mira -n "__fish_seen_subcommand_from jobs" -a "list get wait cancel fetch"
complete -c mira -n "__fish_seen_subcommand_from skill" -a "show install"
complete -c mira -n "__fish_seen_subcommand_from completions" -a "zsh bash fish"
complete -c mira -n "__fish_seen_subcommand_from diagnose" -l fix -d 'Self-heal config, storage, and workers'
complete -c mira -n "__fish_seen_subcommand_from diagnose" -l network -d 'Extended remote node probe timeout'
complete -c mira -n "__fish_seen_subcommand_from tts" -l voice -r -d 'Voice ID or preset'
complete -c mira -n "__fish_seen_subcommand_from tts" -l style -r -d 'Style ID for multi-style cloned voice'
complete -c mira -n "__fish_seen_subcommand_from tts" -l instruct -r -d 'Emotion/style instruction for CustomVoice'
complete -c mira -n "__fish_seen_subcommand_from tts" -l list-voices -d 'List available voices and styles'
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_global_flags_before_and_after_subcommands() {
        let c1 = Cli::try_parse_from(["mira", "--json", "status"]).unwrap();
        assert!(c1.json);
        assert!(matches!(c1.command, Commands::Status));

        let c2 = Cli::try_parse_from(["mira", "status", "--json"]).unwrap();
        assert!(c2.json);
        assert!(matches!(c2.command, Commands::Status));

        let c3 =
            Cli::try_parse_from(["mira", "serve", "--host", "0.0.0.0", "--port", "9000"]).unwrap();
        assert_eq!(c3.host.as_deref(), Some("0.0.0.0"));
        assert_eq!(c3.port, Some(9000));
        assert!(matches!(c3.command, Commands::Serve));

        let c4 = Cli::try_parse_from([
            "mira",
            "--host",
            "127.0.0.1",
            "--port",
            "8009",
            "nodes",
            "list",
            "--json",
        ])
        .unwrap();
        assert!(c4.json);
        assert_eq!(c4.port, Some(8009));

        let c5 = Cli::try_parse_from(["mira", "diagnose", "--fix", "--network", "--json"]).unwrap();
        assert!(c5.json);
        assert!(matches!(
            c5.command,
            Commands::Diagnose {
                fix: true,
                network: true
            }
        ));

        let c6 = Cli::try_parse_from(["mira", "chat", "-"]).unwrap();
        assert!(matches!(c6.command, Commands::Chat(_)));

        let c7 = Cli::try_parse_from(["mira", "daemon", "status", "--json"]).unwrap();
        assert!(c7.json);
        assert!(matches!(
            c7.command,
            Commands::Daemon {
                action: DaemonAction::Status
            }
        ));

        let c8 = Cli::try_parse_from(["mira", "mcp"]).unwrap();
        assert!(matches!(c8.command, Commands::Mcp { admin: false }));

        let c8_admin = Cli::try_parse_from(["mira", "mcp", "--admin"]).unwrap();
        assert!(matches!(c8_admin.command, Commands::Mcp { admin: true }));

        let c9 = Cli::try_parse_from([
            "mira", "char", "anchor", "alice", "--from", "raw.jpg", "--crop", "upper", "--apply",
        ])
        .unwrap();
        assert!(matches!(
            c9.command,
            Commands::Char {
                action: Some(CharAction::Anchor { apply: true, .. })
            }
        ));

        let c10 = Cli::try_parse_from([
            "mira",
            "image",
            "walking in sunlight",
            "--char",
            "alice",
            "--pose-ref",
            "pose.png",
        ])
        .unwrap();
        assert!(matches!(c10.command, Commands::Image(_)));

        let c11 = Cli::try_parse_from(["mira", "chat", "--no-stream", "hello"]).unwrap();
        match c11.command {
            Commands::Chat(args) => {
                assert!(args.no_stream);
                assert_eq!(args.prompt, vec!["hello".to_string()]);
            }
            other => panic!("expected Chat, got {other:?}"),
        }
    }

    #[test]
    fn parses_jobs_subcommands() {
        let c_default = Cli::try_parse_from(["mira", "jobs"]).unwrap();
        assert!(matches!(c_default.command, Commands::Jobs { action: None }));

        let c_list = Cli::try_parse_from([
            "mira",
            "jobs",
            "list",
            "--modality",
            "video",
            "--limit",
            "5",
            "--json",
        ])
        .unwrap();
        assert!(c_list.json);
        match c_list.command {
            Commands::Jobs {
                action: Some(JobsAction::List { modality, limit }),
            } => {
                assert_eq!(modality.as_deref(), Some("video"));
                assert_eq!(limit, 5);
            }
            other => panic!("expected Jobs::List, got {other:?}"),
        }

        let c_get = Cli::try_parse_from(["mira", "jobs", "get", "img-123"]).unwrap();
        assert!(matches!(
            c_get.command,
            Commands::Jobs {
                action: Some(JobsAction::Get { ref job_id })
            } if job_id == "img-123"
        ));

        let c_wait =
            Cli::try_parse_from(["mira", "jobs", "wait", "vid-456", "--out", "out.mp4"]).unwrap();
        match c_wait.command {
            Commands::Jobs {
                action: Some(JobsAction::Wait { job_id, out, .. }),
            } => {
                assert_eq!(job_id, "vid-456");
                assert_eq!(out, Some(PathBuf::from("out.mp4")));
            }
            other => panic!("expected Jobs::Wait, got {other:?}"),
        }

        let c_cancel = Cli::try_parse_from(["mira", "jobs", "cancel", "vid-456"]).unwrap();
        assert!(matches!(
            c_cancel.command,
            Commands::Jobs {
                action: Some(JobsAction::Cancel { ref job_id })
            } if job_id == "vid-456"
        ));

        let c_fetch =
            Cli::try_parse_from(["mira", "jobs", "fetch", "img-789", "-o", "recovered.png"])
                .unwrap();
        match c_fetch.command {
            Commands::Jobs {
                action: Some(JobsAction::Fetch { job_id, out, .. }),
            } => {
                assert_eq!(job_id, "img-789");
                assert_eq!(out, Some(PathBuf::from("recovered.png")));
            }
            other => panic!("expected Jobs::Fetch, got {other:?}"),
        }
    }

    #[test]
    fn generates_non_empty_shell_completions() {
        let zsh = render_completions(CompletionShell::Zsh);
        assert!(zsh.contains("#compdef mira"));
        assert!(zsh.contains("daemon"));
        assert!(zsh.contains("mcp"));

        let bash = render_completions(CompletionShell::Bash);
        assert!(bash.contains("complete -o default -F _mira_completions mira"));
        assert!(bash.contains("completions"));

        let fish = render_completions(CompletionShell::Fish);
        assert!(fish.contains("complete -c mira"));
        assert!(fish.contains("diagnose"));
    }

    #[test]
    fn parses_tts_style_and_instruct_flags() {
        let c = Cli::try_parse_from([
            "mira",
            "tts",
            "--voice",
            "lin_xiaowan",
            "--style",
            "warm",
            "--instruct",
            "温柔舒缓",
            "--temperature",
            "0.78",
            "你好世界",
        ])
        .unwrap();
        match c.command {
            Commands::Tts(args) => {
                assert_eq!(args.voice, "lin_xiaowan");
                assert_eq!(args.style.as_deref(), Some("warm"));
                assert_eq!(args.instruct.as_deref(), Some("温柔舒缓"));
                assert_eq!(args.temperature, Some(0.78));
                assert_eq!(args.text, vec!["你好世界".to_string()]);
            }
            other => panic!("expected Tts, got {other:?}"),
        }
    }

    #[test]
    fn parses_gpu_share_command_and_emits_completions() {
        let q = Cli::try_parse_from(["mira", "gpu-share"]).unwrap();
        assert!(matches!(q.command, Commands::GpuShare { percent: None }));

        let s = Cli::try_parse_from(["mira", "gpu-share", "75", "--json"]).unwrap();
        assert!(s.json);
        assert!(matches!(
            s.command,
            Commands::GpuShare { percent: Some(75) }
        ));

        for shell in [
            CompletionShell::Zsh,
            CompletionShell::Bash,
            CompletionShell::Fish,
        ] {
            assert!(render_completions(shell).contains("gpu-share"));
            assert!(render_completions(shell).contains("batch"));
        }
    }

    #[test]
    fn parses_v040_chat_batch_tts_play_and_no_autostart_flags() {
        let chat = Cli::try_parse_from([
            "mira",
            "--no-autostart",
            "chat",
            "--image",
            "a.png",
            "--image",
            "b.png",
            "--video",
            "clip.mp4",
            "-f",
            "src/lib.rs",
            "--json-object",
            "-c",
            "--session",
            "s1",
            "audit",
        ])
        .unwrap();
        assert!(chat.no_autostart);
        match &chat.command {
            Commands::Chat(args) => {
                assert_eq!(
                    args.images,
                    vec![PathBuf::from("a.png"), PathBuf::from("b.png")]
                );
                assert_eq!(args.video, Some(PathBuf::from("clip.mp4")));
                assert_eq!(args.files, vec![PathBuf::from("src/lib.rs")]);
                assert!(args.json_object);
                assert!(args.continue_session);
                assert_eq!(args.session.as_deref(), Some("s1"));
                assert_eq!(args.prompt, vec!["audit".to_string()]);
            }
            other => panic!("expected Chat, got {other:?}"),
        }

        let batch = Cli::try_parse_from([
            "mira",
            "batch",
            "--input",
            "prompts.jsonl",
            "--system",
            "be terse",
            "-j",
            "4",
            "--json-schema",
            "{}",
        ])
        .unwrap();
        match &batch.command {
            Commands::Batch(args) => {
                assert_eq!(args.input, Some(PathBuf::from("prompts.jsonl")));
                assert_eq!(args.system.as_deref(), Some("be terse"));
                assert_eq!(args.concurrency, 4);
                assert_eq!(args.json_schema.as_deref(), Some("{}"));
            }
            other => panic!("expected Batch, got {other:?}"),
        }

        let tts = Cli::try_parse_from(["mira", "tts", "--play", "hello"]).unwrap();
        match &tts.command {
            Commands::Tts(args) => {
                assert!(args.play);
                assert_eq!(args.text, vec!["hello".to_string()]);
            }
            other => panic!("expected Tts, got {other:?}"),
        }

        // Read-only/diagnostic/MCP commands are exempt from loopback auto-wake
        assert!(!command_allows_autostart(&Commands::Status));
        assert!(!command_allows_autostart(&Commands::Diagnose {
            fix: false,
            network: false
        }));
        assert!(!command_allows_autostart(&Commands::Jobs { action: None }));
        assert!(!command_allows_autostart(&Commands::Nodes { action: None }));
        assert!(!command_allows_autostart(&Commands::Models {
            action: None
        }));
        assert!(!command_allows_autostart(&Commands::Mcp { admin: false }));

        // Interactive/action commands allow loopback auto-wake
        assert!(command_allows_autostart(&chat.command));
        assert!(command_allows_autostart(&batch.command));
        assert!(command_allows_autostart(&tts.command));
    }
}
