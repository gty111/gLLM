//! `POST /inference/v1/generate`: token ids in, token ids out, without the
//! chat template (the request and response follow vLLM's route of the same
//! name). The offline Python engine runs its `generate` through here.

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use futures::StreamExt as _;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use vllm_text::{DecodedTextEvent, Prompt, TextRequest};

use super::chat::{finish_error, finish_reason_str, submit_error};
use super::types::{Sampling, Usage};
use super::replica::Replica;
use super::{ApiError, AppState, convert, unix_now};

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub token_ids: Vec<u32>,
    pub sampling_params: GenerateSampling,
    #[serde(default)]
    pub stream: bool,
    /// Also return the prompt's token ids.
    pub return_token_ids: Option<bool>,
    pub output_mode: Option<OutputMode>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GenerateSampling {
    pub max_tokens: Option<u32>,
    #[serde(flatten)]
    pub sampling: Sampling,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `tokens` (the default) returns token ids only; `text` adds the decoded output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputMode {
    #[default]
    Tokens,
    Text,
}

impl OutputMode {
    fn as_str(self) -> &'static str {
        match self {
            OutputMode::Tokens => "tokens",
            OutputMode::Text => "text",
        }
    }
}

/// Run one request to completion, on DP replica `rank` if given, and return
/// the response body.
pub async fn run(state: &AppState, rank: Option<u32>, body: GenerateRequest) -> Result<Value, ApiError> {
    if body.model.is_some() {
        state.check_model(body.model.as_deref())?;
    }
    convert::reject_extra(&body.extra)?;
    convert::reject_extra(&body.sampling_params.extra)?;
    if body.stream {
        return Err(ApiError::unsupported("stream"));
    }
    if body.token_ids.is_empty() {
        return Err(ApiError::invalid("The prompt is empty.", Some("token_ids"), "invalid_request"));
    }
    let params = &body.sampling_params;
    super::check_max_tokens(state, "max_tokens", params.max_tokens)?;
    let sampling = convert::sampling(&params.sampling, params.max_tokens)?;
    let mode = body.output_mode.unwrap_or_default();
    let mut decode = convert::decode_options(&params.sampling);
    // Token ids only: decode just to match stop strings.
    decode.detokenize = mode == OutputMode::Text || decode.stop_strings.is_some();
    let id = body.request_id.unwrap_or_else(|| format!("generate-tokens-{}", uuid::Uuid::new_v4().simple()));
    let mut request = TextRequest::for_test();
    request.request_id = id.clone();
    request.prompt = Prompt::TokenIds(body.token_ids);
    request.sampling_params = sampling;
    request.decode_options = decode;
    request.intermediate = false;
    request.add_special_tokens = false;
    request.data_parallel_rank = rank;
    let mut events = Box::pin(state.chat.text().generate(request).await.map_err(submit_error)?);

    let mut prompt = None;
    let mut token_ids = Vec::new();
    let mut text = String::new();
    while let Some(event) = events.next().await {
        match event.map_err(submit_error)? {
            DecodedTextEvent::Start { prompt_token_ids, .. } => prompt = Some(prompt_token_ids),
            DecodedTextEvent::TextDelta { decoded, sampled, finished } => {
                token_ids.extend_from_slice(&sampled.token_ids);
                text.push_str(&decoded.text);
                let Some(f) = finished else { continue };
                if let Some(err) = finish_error(&f.finish_reason) {
                    return Err(err);
                }
                let mut choice = json!({
                    "index": 0,
                    "logprobs": null,
                    "finish_reason": finish_reason_str(&f.finish_reason, false),
                    "stop_reason": null,
                    "token_ids": token_ids,
                });
                if mode == OutputMode::Text {
                    choice["text"] = json!(text);
                }
                let return_prompt = body.return_token_ids.unwrap_or(false);
                return Ok(json!({
                    "request_id": id,
                    "model": state.public_model(),
                    "created": unix_now(),
                    "usage": Usage::finished(&f.usage),
                    "output_mode": mode.as_str(),
                    "choices": [choice],
                    "prompt_logprobs": null,
                    "prompt_token_ids": return_prompt.then(|| prompt.as_deref().map(<[u32]>::to_vec)).flatten(),
                }));
            }
        }
    }
    Err(ApiError::server("generate stream ended without a result"))
}

pub async fn generate(State(state): State<Arc<AppState>>, Replica(rank): Replica, body: Bytes) -> Response {
    let body: GenerateRequest = match serde_json::from_slice(&body) {
        Ok(b) => b,
        Err(e) => return ApiError::invalid(e.to_string(), None, "invalid_request").into_response(),
    };
    match run(&state, rank, body).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}
