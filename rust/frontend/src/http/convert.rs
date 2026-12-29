//! OpenAI request JSON -> `vllm-chat` / `vllm-text` request types.

use serde_json::{Map, Value};
use vllm_chat::{ChatMessage, ChatTool, ChatToolChoice, SamplingParams};
use vllm_engine_core_client::protocol::structured_outputs::{
    StructuredOutputConstraint, StructuredOutputsParams,
};

use super::{ApiError, constraint};
use super::types::Sampling;

/// Accepted for compatibility and ignored.
const IGNORED: &[&str] = &["user", "service_tier", "metadata", "store", "return_tokens_as_token_ids", "modalities"];

pub fn reject_extra(extra: &Map<String, Value>) -> Result<(), ApiError> {
    for (name, value) in extra {
        if value.is_null() || IGNORED.contains(&name.as_str()) {
            continue;
        }
        if name == "modalities" {
            continue;
        }
        return Err(ApiError::unsupported(name));
    }
    Ok(())
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::invalid(message, Some(param), "invalid_request")
}

pub fn tool(value: &Value) -> Result<ChatTool, ApiError> {
    crate::chat_input::tool(value).map_err(|message| invalid(message, "tools"))
}

pub fn message(value: &Value) -> Result<ChatMessage, ApiError> {
    crate::chat_input::message(value).map_err(|message| invalid(message, "messages"))
}

pub fn tool_choice(value: &Value) -> Result<ChatToolChoice, ApiError> {
    match value {
        Value::String(s) => match s.as_str() {
            "auto" => Ok(ChatToolChoice::Auto),
            "none" => Ok(ChatToolChoice::None),
            "required" => Ok(ChatToolChoice::Required),
            _ => Err(invalid(format!("Unknown tool_choice `{s}`."), "tool_choice")),
        },
        Value::Object(_) => {
            let name = value["function"]["name"]
                .as_str()
                .or_else(|| value["name"].as_str())
                .ok_or_else(|| invalid("Named tool_choice needs a function name.", "tool_choice"))?;
            Ok(ChatToolChoice::Function { name: name.to_owned() })
        }
        _ => Err(invalid("Invalid tool_choice.", "tool_choice")),
    }
}

/// `response_format` -> structured-output constraint.
pub fn response_format(value: Option<&Value>) -> Result<Option<StructuredOutputsParams>, ApiError> {
    let Some(fmt) = value else { return Ok(None) };
    let param = "response_format";
    let constraint = match fmt["type"].as_str() {
        None | Some("text") => return Ok(None),
        Some("json_object") => StructuredOutputConstraint::JsonObject,
        Some("json_schema") => {
            let spec = &fmt["json_schema"];
            let schema = spec.get("schema").or_else(|| spec.get("json_schema")).unwrap_or(&Value::Null);
            let strict = match &spec["strict"] {
                Value::Null => false,
                Value::Bool(strict) => *strict,
                _ => return Err(invalid("strict must be a boolean.", param)),
            };
            constraint::check_schema(schema, strict).map_err(|e| invalid(e, param))?;
            StructuredOutputConstraint::Json(schema.clone())
        }
        Some("structural_tag") => {
            let tag = constraint::structural_tag(fmt).map_err(|e| invalid(e, param))?;
            StructuredOutputConstraint::StructuralTag(tag.to_string())
        }
        Some(other) => return Err(invalid(format!("Unsupported response_format type `{other}`."), param)),
    };
    Ok(Some(StructuredOutputsParams { constraint, options: Default::default() }))
}

pub fn sampling(s: &Sampling, max_tokens: Option<u32>) -> Result<SamplingParams, ApiError> {
    if s.n.is_some_and(|n| n != 1) {
        return Err(ApiError::unsupported("n"));
    }
    let top_k = match s.top_k {
        None => None,
        Some(k) if k <= 0 => Some(0),
        Some(k) => Some(k as u32),
    };
    if s.logit_bias.as_ref().is_some_and(|b| !b.is_empty()) {
        return Err(ApiError::unsupported("logit_bias"));
    }
    for (name, set) in [
        ("min_p", s.min_p.is_some_and(|v| v != 0.0)),
        ("presence_penalty", s.presence_penalty.is_some_and(|v| v != 0.0)),
        ("frequency_penalty", s.frequency_penalty.is_some_and(|v| v != 0.0)),
        ("seed", s.seed.is_some()),
        ("min_tokens", s.min_tokens.is_some_and(|v| v != 0)),
    ] {
        if set {
            return Err(ApiError::unsupported(name));
        }
    }
    Ok(SamplingParams {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k,
        repetition_penalty: s.repetition_penalty,
        max_tokens,
        ignore_eos: s.ignore_eos,
        stop_token_ids: s.stop_token_ids.clone(),
        prompt_logprobs: s.prompt_logprobs,
        ..SamplingParams::default()
    })
}

pub fn decode_options(s: &Sampling) -> vllm_text::output::TextDecodeOptions {
    vllm_text::output::TextDecodeOptions {
        skip_special_tokens: s.skip_special_tokens,
        include_stop_str_in_output: s.include_stop_str_in_output,
        stop_strings: s.stop.clone().map(|s| s.into_vec()).filter(|v| !v.is_empty()),
        min_tokens: 0,
        detokenize: true,
    }
}
