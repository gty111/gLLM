//! `--render-request`: run one chat request through the HTTP conversion and
//! the chat stack, print what would reach the engine, and exit.

use std::path::Path;

use anyhow::{Context as _, Result};
use vllm_chat::{LoadModelBackendsOptions, ParserSelection};

pub async fn run(model: &str, request: &Path, (tool, reasoning): (ParserSelection, ParserSelection)) -> Result<()> {
    let body = std::fs::read(request).with_context(|| format!("reading {}", request.display()))?;
    let options = LoadModelBackendsOptions { tool_call_parser: tool, reasoning_parser: reasoning, ..Default::default() };
    let (chat, seen) = crate::offline::chat_llm(model, "bfloat16", options).await?;
    let state = crate::http::AppState {
        chat,
        responses: Default::default(),
        model_path: model.to_owned(),
        model_names: vec![model.to_owned()],
        max_model_len: 1 << 20,
        disagg_lm: false,
        media_placeholders: Default::default(),
        legacy_v4_effort: crate::server::legacy_v4_effort(model),
    };
    let mut body: serde_json::Value = serde_json::from_slice(&body)?;
    body["model"] = serde_json::json!(model);
    let prepared = crate::http::render_prepare(&state, body).map_err(|e| anyhow::anyhow!("{}", e.message))?;
    if let Err(err) = state.chat.chat(prepared).await
        && seen.lock().unwrap().is_none() {
            anyhow::bail!("request was refused before reaching the engine: {err}");
        }
    let r = seen.lock().unwrap().take().unwrap();
    println!("{}", serde_json::json!({
        "prompt_token_ids": r.prompt_token_ids,
        "reasoning_ended": r.reasoning_ended,
        "sampling": r.sampling_params,
    }));
    Ok(())
}
