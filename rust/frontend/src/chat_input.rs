//! Translate chat messages and tools for both HTTP and offline rendering.

use serde_json::Value;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart, ChatMessage, ChatTool,
};

fn content(value: &Value) -> Result<ChatContent, String> {
    match value {
        Value::Null => Ok(ChatContent::Text(String::new())),
        Value::String(s) => Ok(ChatContent::Text(s.clone())),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                let url = |key: &str| -> Result<String, String> {
                    match &part[key] {
                        Value::String(s) => Ok(s.clone()),
                        Value::Object(o) => o
                            .get("url")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .ok_or_else(|| format!("`{key}.url` is required")),
                        _ => Err(format!("`{key}` is required")),
                    }
                };
                match part["type"].as_str() {
                    Some("text") => Ok(ChatContentPart::text(
                        part["text"].as_str().unwrap_or_default(),
                    )),
                    Some("image_url") => Ok(ChatContentPart::ImageUrl {
                        image_url: url("image_url")?,
                        detail: None,
                        uuid: None,
                    }),
                    Some("video_url") => Ok(ChatContentPart::VideoUrl {
                        video_url: url("video_url")?,
                        uuid: None,
                    }),
                    Some(other) => Err(format!("Unsupported content part type `{other}`.")),
                    None => Err("Content parts need a `type`.".to_owned()),
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .map(ChatContent::Parts),
        _ => Err("`content` must be a string or a list of parts.".to_owned()),
    }
}

fn text_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect(),
        _ => String::new(),
    }
}

pub fn tool(value: &Value) -> Result<ChatTool, String> {
    if value["type"].as_str().unwrap_or("function") != "function" {
        return Err("Only function tools are supported.".to_owned());
    }
    let f = if value.get("function").is_some() {
        &value["function"]
    } else {
        value
    };
    let name = f["name"]
        .as_str()
        .ok_or_else(|| "Tools need a `name`.".to_owned())?;
    Ok(ChatTool {
        name: name.to_owned(),
        description: f["description"].as_str().map(str::to_owned),
        parameters: f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
        strict: f["strict"].as_bool(),
        defer_loading: None,
    })
}

pub fn message(value: &Value) -> Result<ChatMessage, String> {
    let role = value["role"]
        .as_str()
        .ok_or_else(|| "Messages need a `role`.".to_owned())?;
    let body = &value["content"];
    Ok(match role {
        "system" => ChatMessage::system(content(body)?),
        "developer" => ChatMessage::developer(content(body)?, None),
        "user" => ChatMessage::user(content(body)?),
        "assistant" => {
            let mut blocks = Vec::new();
            let reasoning = value
                .get("reasoning_content")
                .or_else(|| value.get("reasoning"));
            if let Some(text) = reasoning.and_then(Value::as_str).filter(|t| !t.is_empty()) {
                blocks.push(AssistantContentBlock::Reasoning {
                    text: text.to_owned(),
                });
            }
            let text = text_of(body);
            if !text.is_empty() {
                blocks.push(AssistantContentBlock::Text { text });
            }
            for call in value["tool_calls"].as_array().into_iter().flatten() {
                let f = &call["function"];
                let arguments = match &f["arguments"] {
                    Value::String(s) if !s.is_empty() => s.clone(),
                    Value::Object(_) => f["arguments"].to_string(),
                    _ => "{}".to_owned(),
                };
                blocks.push(AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: call["id"].as_str().unwrap_or_default().to_owned(),
                    name: f["name"].as_str().unwrap_or_default().to_owned(),
                    arguments,
                }));
            }
            ChatMessage::assistant_blocks(blocks)
        }
        "tool" => ChatMessage::tool_response(
            content(body)?,
            value["tool_call_id"].as_str().unwrap_or_default(),
        ),
        "function" => return Err("Function messages are not supported.".to_owned()),
        other => ChatMessage::Custom {
            role: other.to_owned(),
            content: content(body)?,
        },
    })
}
