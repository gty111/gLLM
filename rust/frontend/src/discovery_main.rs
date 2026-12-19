//! `gllm-discovery`: the discovery registry of encoder disaggregation as a
//! process of its own (no Python). Every LM node and `gllm-encoder` points at
//! it with `--discovery-endpoint HOST:PORT`; see `encoder::registry`.

use anyhow::{Context, Result};
use clap::Parser;
use tokio::sync::watch;

use _offline_tokenizer::encoder::{discovery, registry};

#[derive(Debug, Parser)]
#[command(name = "gllm-discovery", about = "gLLM discovery registry (encoder disaggregation)")]
struct Args {
    /// `host:port` (or `tcp://host:port`) to bind the ROUTER socket on.
    #[arg(long, default_value = "0.0.0.0:9500")]
    listen: String,
    #[arg(long, default_value = "info")]
    log_level: String,
}

async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_new(&args.log_level).context("parsing --log-level")?)
        .with_ansi(false)
        .init();
    let (sock, endpoint) = registry::bind(&discovery::tcp_url(&args.listen)).await?;
    let (stop, stopped) = watch::channel(false);
    let server = tokio::spawn(async move { registry::serve(sock, &endpoint, stopped).await });
    shutdown_signal().await;
    tracing::info!("[discovery-server] shutting down");
    let _ = stop.send(true);
    server.await?
}
