//! gLLM's encoder service for encoder disaggregation.
//!
//! The control plane runs here (discovery, the LM job channel, media
//! preprocessing, item bookkeeping); it starts one Python GPU worker
//! (`gllm.entrypoints.encoder_worker`) for the vision tower and the NIXL
//! writes into the LM's pages.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;

use gllm_frontend::arena::MediaArena;
use gllm_disagg::discovery::resolve_advertise_host;
use gllm_frontend::encoder::service::{self, Config, Worker};
use gllm_frontend::server;
use anyhow::{Context as _, Result};
use clap::Parser;
use tokio::process::Command;
use tokio::sync::oneshot;
use tracing::{error, info};
use zeromq::Socket as _;

#[derive(Debug, Parser)]
#[command(name = "gllm-encoder", about = "Vision encoder service of a disaggregated gLLM deployment")]
struct Args {
    #[arg(long)]
    model_path: String,
    /// Python interpreter that runs the GPU worker; default: the `python`
    /// installed next to this executable, else `python` on PATH.
    #[arg(long)]
    python: Option<String>,
    #[arg(long, default_value = "auto", value_parser = ["auto", "dummy"])]
    load_format: String,
    /// The one GPU this encoder owns.
    #[arg(long, default_value_t = 0)]
    encoder_gpu: u32,
    /// Job channel `host:port` (port 0: ephemeral); pin a port for a firewall rule.
    #[arg(long, default_value = "0.0.0.0:0")]
    zmq_listen: String,
    /// Discovery registry `HOST:PORT` (run `gllm-discovery` there).
    #[arg(long)]
    discovery_endpoint: String,
    #[arg(long)]
    encoder_id: Option<String>,
    /// Host the LM connects back to: `auto` detects the egress IP toward the registry.
    #[arg(long, default_value = "auto")]
    advertise_host: String,
    /// Finished embeddings the worker keeps in its staging buffer to send
    /// repeated items again without encoding them, in MB.
    #[arg(long, default_value_t = 256.0)]
    mm_embed_cache_size: f64,
    /// Encode (and stream to the LM) a video in up to this many runs of
    /// temporal groups. Above 1 the embedding is byte-identical to encoding
    /// the whole video with fa4 on Qwen3-VL / Qwen3.5; FlashInfer (for some
    /// frame sizes) and Qwen2.5-VL round differently per segment.
    #[arg(long, default_value_t = 1)]
    video_segments: u32,
    /// Vision attention kernel, as the server's `--vision-attention-backend`.
    /// `auto` takes the first of fa4, flashinfer, fa3 (fa3 first on SM8x)
    /// that runs on the GPU for the tower's heads.
    #[arg(long, default_value = "auto", value_parser = ["auto", "fa4", "flashinfer", "fa3"])]
    vision_attention_backend: String,
    #[arg(long, default_value = "UCX", value_parser = ["UCX"])]
    nixl_backend: String,
    /// Rows of the worker's registered send buffer; one image or video segment must fit.
    #[arg(long, default_value_t = 16384)]
    max_vis_tokens: u32,
    /// Shared-memory arena for preprocessed tensors handed to the worker, in GiB.
    #[arg(long, default_value_t = 2.0)]
    media_arena_gb: f64,
    /// Media items preprocessed at once.
    #[arg(long, default_value_t = 8)]
    prep_threads: usize,
    /// Log filter, e.g. `info`.
    #[arg(long, default_value = "info")]
    log_level: String,
}

fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname").map_or_else(|_| "localhost".into(), |h| h.trim().to_owned())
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
    let encoder_id =
        args.encoder_id.clone().unwrap_or_else(|| format!("{}-{}-gpu{}", hostname(), std::process::id(), args.encoder_gpu));
    let advertise_host = resolve_advertise_host(&args.advertise_host, &args.discovery_endpoint);
    info!("starting encoder {encoder_id} gpu={} discovery={} advertise={advertise_host}", args.encoder_gpu, args.discovery_endpoint);

    let prefix = uuid::Uuid::new_v4().simple().to_string();
    let arena = Arc::new(MediaArena::create(&format!("gllm_{prefix}_encoder"), (args.media_arena_gb * (1u64 << 30) as f64) as usize)?);
    let (cmd_addr, evt_addr) = (format!("ipc:///tmp/{prefix}_enc_cmd"), format!("ipc:///tmp/{prefix}_enc_evt"));
    let mut events = zeromq::PullSocket::new();
    events.bind(&evt_addr).await?;

    let python = args.python.clone().unwrap_or_else(server::default_python);
    server::preload_turbojpeg(&python);
    let mut command = Command::new(&python);
    command
        .args(["-m", "gllm.entrypoints.encoder_worker", "--model-path", &args.model_path])
        .args(["--command-addr", &cmd_addr, "--event-addr", &evt_addr])
        .arg("--media-arena")
        .arg(&arena.path)
        .args(["--encoder-id", &encoder_id, "--load-format", &args.load_format])
        .args(["--encoder-gpu", &args.encoder_gpu.to_string()])
        .args(["--mm-embed-cache-size", &args.mm_embed_cache_size.to_string()])
        .args(["--video-segments", &args.video_segments.to_string()])
        .args(["--vision-attention-backend", &args.vision_attention_backend])
        .args(["--nixl-backend", &args.nixl_backend])
        .args(["--max-vis-tokens", &args.max_vis_tokens.to_string()]);
    let mut child = command
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("starting the encoder worker with `{python}`"))?;
    let group = child.id().context("worker pid")? as i32;
    let (exited_tx, exited) = oneshot::channel();
    tokio::spawn(async move {
        let status = child.wait().await;
        let _ = exited_tx.send(format!("{status:?}"));
    });

    let cfg = Config {
        model_path: PathBuf::from(&args.model_path),
        encoder_id,
        discovery: args.discovery_endpoint.clone(),
        job_listen: args.zmq_listen.clone(),
        advertise_host,
        prep_threads: args.prep_threads,
        fail_first_n: std::env::var("GLLM_ENC_FAIL_FIRST_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
    };
    let result = tokio::select! {
        r = service::serve(cfg, Worker { commands: zeromq::PushSocket::new(), command_addr: cmd_addr.clone(), events, exited }, arena) => r,
        _ = shutdown_signal() => Ok(()),
    };
    if let Err(e) = &result {
        error!("encoder stopped: {e:#}");
    }
    // SAFETY: plain kill(2) on the worker's process group.
    unsafe { libc::kill(-group, libc::SIGTERM) };
    // The worker's end of the command link, which a killed process leaves.
    let _ = std::fs::remove_file(cmd_addr.trim_start_matches("ipc://"));
    result
}

