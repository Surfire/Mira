mod cli;

use clap::Parser;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    let parsed = cli::Cli::parse();
    let json_errors = parsed.json;

    // Route tracing strictly to stderr so stdout remains pure for --json, piping, and `mira mcp`.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    if let Err(err) = cli::run(parsed).await {
        let (code, kind) = cli::client::exit_code_and_kind(&err);
        if json_errors {
            let payload = serde_json::json!({
                "error": format!("{err:#}"),
                "code": code,
                "kind": kind,
            });
            eprintln!("{payload}");
        } else {
            eprintln!("Error: {err:#}");
        }
        std::process::exit(code);
    }
}
