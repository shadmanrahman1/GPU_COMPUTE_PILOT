//! ComputePilot V2 unified CLI binary (`computepilot`).

mod commands;

use clap::Parser;
use commands::{Cli, run_cli};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    // CRITICAL: Always log to stderr so stdout remains clean for `--json` and `computepilot mcp`.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    if let Err(err) = run_cli(cli).await {
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}
