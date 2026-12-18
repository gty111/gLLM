//! Engine start-up shared by the HTTP server and the in-process Python
//! engine: workers, tokenizer and chat stack, the media arena.

use std::sync::Arc;

use anyhow::{Context as _, Result};
use tokio::sync::mpsc;
use tracing::{info, warn};
use vllm_chat::{ChatLlm, LoadModelBackendsOptions, ParserSelection};
use vllm_text::TextLlm;

use crate::arena::MediaArena;
use crate::backend::GllmLlm;
use crate::http::AppState;
use crate::launcher::Launcher;

/// What [`start`] needs; the HTTP server fills it from its command line.
pub struct EngineOptions {
    pub model_path: String,
    /// Names a request's `model` may use; empty means the model path.
    pub served_model_names: Vec<String>,
    pub tool_call_parser: Option<String>,
    pub reasoning_parser: Option<String>,
    /// Shared-memory arena for media tensors, in GiB (0 sends them inline).
    pub media_arena_gb: f64,
    pub python: Option<String>,
    pub wake_timeout: std::time::Duration,
    /// Arguments forwarded to every worker.
    pub engine_args: Vec<String>,
}

pub struct Engine {
    pub state: Arc<AppState>,
    pub launcher: Arc<Launcher>,
    /// Reports an exit of the workers nobody asked for.
    pub exited: mpsc::UnboundedReceiver<String>,
}

/// Start the workers and load the tokenizer and chat stack meanwhile.
pub async fn start(options: EngineOptions) -> Result<Engine> {
    let ipc_prefix = uuid::Uuid::new_v4().simple().to_string();
    let output = GllmLlm::bind_output(&ipc_prefix).await?;
    let model_path = options.model_path.clone();
    let (tool_call_parser, reasoning_parser) =
        chat_parsers(&options.model_path, options.tool_call_parser.clone(), options.reasoning_parser.clone());
    info!(?tool_call_parser, ?reasoning_parser, "parsers");
    let load = LoadModelBackendsOptions { tool_call_parser, reasoning_parser, ..Default::default() };
    let backends = tokio::spawn(async move { vllm_chat::load_model_backends(&model_path, load).await });
    let arena = (options.media_arena_gb > 0.0)
        .then(|| MediaArena::create(&format!("gllm_{ipc_prefix}_media"), (options.media_arena_gb * (1u64 << 30) as f64) as usize))
        .transpose()?
        .map(Arc::new);
    let (launcher, exited) = Launcher::new(
        options.python.clone().unwrap_or_else(default_python),
        options.model_path.clone(),
        options.engine_args.clone(),
        ipc_prefix.clone(),
        arena.as_ref().map(|a| a.path.clone()),
        options.wake_timeout,
    );
    let ready = launcher.start(None).await?;
    info!(dp_size = ready.dp_size, max_model_len = ready.max_model_len, "engine ready");
    if ready.use_mm && !ready.disagg_lm {
        preload_turbojpeg(&options.python.clone().unwrap_or_else(default_python));
        check_media_runtime();
    }
    let loaded = backends.await?.context("loading tokenizer and chat template")?;
    let tokenizer = loaded.text_backend.tokenizer();
    let max_model_len = ready.max_model_len;
    let disagg_lm = ready.disagg_lm;
    let llm = GllmLlm::connect(ready, output, Some(tokenizer), arena, Some(launcher.clone())).await?;
    let text = TextLlm::new(llm, loaded.text_backend);
    let chat = ChatLlm::new(text, loaded.chat_backend);
    let media_placeholders = if disagg_lm {
        let found = crate::http::chat::media_placeholders(&chat).context("finding the chat template's media placeholders")?;
        info!(?found, "media placeholders of the chat template");
        found
    } else {
        Default::default()
    };
    let model_names = if options.served_model_names.is_empty() {
        vec![options.model_path.clone()]
    } else {
        options.served_model_names.clone()
    };
    let state = Arc::new(AppState {
        chat,
        responses: Default::default(),
        model_path: options.model_path.clone(),
        model_names,
        max_model_len,
        disagg_lm,
        media_placeholders,
        legacy_v4_effort: legacy_v4_effort(&options.model_path),
    });
    Ok(Engine { state, launcher, exited })
}

pub fn chat_parsers(
    model_path: &str,
    tool_call_parser: Option<String>,
    reasoning_parser: Option<String>,
) -> (ParserSelection, ParserSelection) {
    let tool = match tool_call_parser {
        Some(name) if name == "none" => ParserSelection::None,
        Some(name) => ParserSelection::Explicit(name),
        None => tool_parser_for(model_path).map_or(ParserSelection::Auto, |n| ParserSelection::Explicit(n.into())),
    };
    let reasoning = match reasoning_parser {
        Some(name) if name == "none" => ParserSelection::None,
        Some(name) => ParserSelection::Explicit(name),
        None => reasoning_parser_for(model_path).map_or(ParserSelection::Auto, |n| ParserSelection::Explicit(n.into())),
    };
    (tool, reasoning)
}

fn architecture(model_path: &str) -> Option<String> {
    let config = std::fs::read_to_string(std::path::Path::new(model_path).join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&config).ok()?;
    Some(config["architectures"][0].as_str()?.to_lowercase())
}

/// A DeepSeek V4 checkpoint that ships its encoder without the 0731 effort
/// prompts: there only `max` adds a prefix, and it is the text the renderer
/// uses for `high`.
pub fn legacy_v4_effort(model_path: &str) -> bool {
    if !architecture(model_path).is_some_and(|a| a.contains("deepseekv4") && !a.contains("deepseekv41")) {
        return false;
    }
    let dir = std::path::Path::new(model_path).join("encoding");
    let cached = std::fs::read_dir(dir.join("__pycache__")).into_iter().flatten().flatten().map(|e| e.path());
    let encoder = std::iter::once(dir.join("encoding_dsv4.py"))
        .chain(cached.filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("encoding_dsv4."))))
        .find_map(|p| std::fs::read(p).ok());
    encoder.is_some_and(|src| !src.windows(15).any(|w| w == b"Beyond maximum "))
}

/// DeepSeek V4/V4.1 and Qwen4 thinking markup differs per release; pick it
/// from the architecture so a checkpoint directory name does not matter.
fn reasoning_parser_for(model_path: &str) -> Option<&'static str> {
    let arch = architecture(model_path)?;
    if arch.contains("qwen4moe") {
        Some("qwen4")
    } else if arch.contains("deepseekv41") {
        Some("deepseek_v41")
    } else if arch.contains("deepseekv4") {
        Some("deepseek_v4")
    } else {
        None
    }
}

pub fn default_python() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("python")))
        .filter(|p| p.exists())
        .map_or_else(|| "python".to_owned(), |p| p.display().to_string())
}

/// Pick the tool-call markup from the model architecture, as the Python front
/// end did: Qwen3.5+ emits `<function=..><parameter=..>`, older Qwen Hermes JSON.
fn tool_parser_for(model_path: &str) -> Option<&'static str> {
    let arch = architecture(model_path)?;
    if arch.contains("qwen4moe") {
        Some("qwen4")
    } else if arch.contains("qwen3_5") || arch.contains("qwen3.5") {
        Some("qwen3_coder")
    } else if arch.contains("qwen") {
        Some("qwen3_json")
    } else if arch.contains("kimi") {
        Some("kimi_k2")
    } else if arch.contains("deepseekv32") || arch.contains("deepseek_v32") {
        Some("deepseek_v32")
    } else if arch.contains("deepseekv41") {
        Some("deepseek_v41")
    } else if arch.contains("deepseekv4") || arch.contains("deepseek_v4") {
        Some("deepseek_v4")
    } else {
        None
    }
}

/// Load libturbojpeg by full path from the engine's Python environment (or
/// the one this binary is installed in), so the server and the encoder
/// service decode JPEGs alike. The image decoder later dlopens it by bare
/// soname, which only searches the system paths; a conda environment's `lib/`
/// is reachable from its own python (RPATH) but not from this binary. Once
/// loaded here, that soname lookup reuses the loaded copy.
pub fn preload_turbojpeg(python: &str) {
    let python = if python.contains('/') {
        Some(std::path::PathBuf::from(python))
    } else {
        std::env::var_os("PATH")
            .and_then(|paths| std::env::split_paths(&paths).map(|dir| dir.join(python)).find(|p| p.is_file()))
    };
    let prefixes = [python.and_then(|p| p.canonicalize().ok()), std::env::current_exe().ok()];
    for lib in prefixes.into_iter().flatten().filter_map(|bin| Some(bin.parent()?.parent()?.join("lib/libturbojpeg.so.0"))) {
        if !lib.is_file() {
            continue;
        }
        // SAFETY: libturbojpeg's initializers have no preconditions.
        match unsafe { libloading::Library::new(&lib) } {
            Ok(handle) => {
                info!("loaded {}", lib.display());
                std::mem::forget(handle);
                return;
            }
            Err(e) => warn!("loading {}: {e}", lib.display()),
        }
    }
}

/// Media decoding loads two things at run time; say up front when one is
/// missing instead of failing (video) or drifting from the reference decoder
/// (JPEG) on the first request that needs it.
fn check_media_runtime() {
    let turbojpeg = ["libturbojpeg.so.0", "libturbojpeg.so"].iter().any(|name| {
        let name = std::ffi::CString::new(*name).unwrap();
        // SAFETY: probing a shared library by name; the handle is closed at once.
        unsafe {
            let handle = libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
            !handle.is_null() && libc::dlclose(handle) == 0
        }
    });
    if !turbojpeg {
        warn!(
            "libturbojpeg.so.0 not found on the loader path: JPEG images fall back to another \
             decoder whose pixels differ slightly from PIL's. Install libturbojpeg (e.g. \
             `apt install libturbojpeg0` or `conda install libjpeg-turbo`) or add its directory \
             to LD_LIBRARY_PATH."
        );
    }
    let ffmpeg = std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join("ffmpeg").is_file()));
    if !ffmpeg {
        warn!(
            "`ffmpeg` not found on PATH: video requests will fail. Install ffmpeg \
             (e.g. `apt install ffmpeg` or `conda install ffmpeg`)."
        );
    }
}

