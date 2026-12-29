//! gLLM's HTTP front end.
//!
//! Starts the engine's worker processes (`gllm.entrypoints.worker`, one per
//! local rank) and supervises them, then serves the OpenAI API and talks to the
//! workers directly over ZMQ.

use gllm_frontend::server::{self, EngineOptions};
use gllm_frontend::{http, render};
use anyhow::{Context as _, Result};
use clap::Parser;
use gllm_protocol::EngineConfig;
use tracing::{error, info};

#[derive(Debug, Parser)]
#[command(
    name = "gllm-frontend",
    about = "OpenAI-compatible server for gLLM",
    after_help = "Engine arguments go after `--`, e.g. `gllm-frontend --model-path M -- --tp 2`; \
                  `gllm-frontend --model-path M -- --help` lists them."
)]
struct Args {
    /// Model directory (or Hub id) served by the engine.
    #[arg(long)]
    model_path: String,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Names a request's `model` may use; the first one is reported.
    #[arg(long, num_args = 1..)]
    served_model_name: Vec<String>,
    /// Tool-call parser (e.g. qwen3_coder, deepseek_v4); default: by architecture.
    #[arg(long)]
    tool_call_parser: Option<String>,
    /// Reasoning parser (e.g. qwen3, deepseek_v41); default: by architecture, else auto-detect.
    #[arg(long)]
    reasoning_parser: Option<String>,
    /// Shared-memory arena for media tensors, in GiB (0 sends them inline).
    #[arg(long, default_value_t = 4.0)]
    media_arena_gb: f64,
    /// Largest accepted request body, in MiB (data-URL media count in full).
    #[arg(long, default_value_t = 1024)]
    max_request_mb: usize,
    /// Python interpreter that runs the engine; default: the `python` installed
    /// next to this executable, else `python` on PATH.
    #[arg(long)]
    python: Option<String>,
    /// Longest wait, in seconds, for the engine to restart when waking from
    /// sleep level 2; on timeout the wake-up fails and the server stays asleep.
    #[arg(long, default_value_t = 1800)]
    wake_timeout_s: u64,
    /// Log filter, e.g. `info` or `gllm_frontend=debug,info`.
    #[arg(long, default_value = "info")]
    log_level: String,
    /// Debug: print the prompt token ids the chat stack builds for this
    /// chat-completions request (a JSON file) and exit; no engine is started.
    #[arg(long, hide = true)]
    render_request: Option<std::path::PathBuf>,
    /// Engine arguments (`gllm_protocol::EngineConfig`).
    #[arg(last = true)]
    engine_args: Vec<String>,
}

/// A node other than node 0: start this node's workers and supervise them
/// until a signal or a worker exit; requests reach them from node 0.
async fn run_headless(args: &Args, config: EngineConfig) -> Result<()> {
    let ipc_prefix = uuid::Uuid::new_v4().simple().to_string();
    let (launcher, mut engine_exit) = gllm_frontend::launcher::Launcher::new(
        args.python.clone().unwrap_or_else(server::default_python),
        config,
        ipc_prefix,
        None,
        std::time::Duration::from_secs(args.wake_timeout_s),
    );
    launcher.start(None).await?;
    info!("workers ready");
    let result = tokio::select! {
        _ = shutdown_signal() => Ok(()),
        status = engine_exit.recv() => {
            error!("engine exited: {status:?}");
            Err(anyhow::anyhow!("engine exited"))
        }
    };
    launcher.stop().await;
    result
}

async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_new(&args.log_level).context("parsing --log-level")?)
        .init();
    if let Some(path) = &args.render_request {
        return render::run(&args.model_path, path, server::chat_parsers(&args.model_path, args.tool_call_parser.clone(), args.reasoning_parser.clone())).await;
    }

    let config = EngineConfig::from_args(&args.model_path, &args.engine_args).unwrap_or_else(|e| e.exit());
    if config.node_rank > 0 {
        return run_headless(&args, config).await;
    }
    // A taken port must fail now, not after the model has loaded.
    let reserved = http::reserve::Reserved::bind(&args.host, args.port).await?;
    let server::Engine { state, launcher, exited: mut engine_exit } = server::start(EngineOptions {
        config,
        served_model_names: args.served_model_name.clone(),
        tool_call_parser: args.tool_call_parser.clone(),
        reasoning_parser: args.reasoning_parser.clone(),
        media_arena_gb: args.media_arena_gb,
        python: args.python.clone(),
        wake_timeout: std::time::Duration::from_secs(args.wake_timeout_s),
    })
    .await?;
    let app = http::router(state, args.max_request_mb << 20);
    let listener = reserved.listen().with_context(|| format!("listening on {}:{}", args.host, args.port))?;
    info!("serving on http://{}:{}", args.host, args.port);

    let result = tokio::select! {
        r = axum::serve(listener, app).with_graceful_shutdown(shutdown_signal()) => r.map_err(Into::into),
        status = engine_exit.recv() => {
            error!("engine exited: {status:?}");
            Err(anyhow::anyhow!("engine exited"))
        }
    };
    launcher.stop().await;
    result
}
