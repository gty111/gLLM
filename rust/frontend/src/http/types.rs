//! OpenAI wire types for the routes gLLM serves.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use vllm_llm::TokenUsage;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            OneOrMany::One(s) => vec![s],
            OneOrMany::Many(v) => v,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
    #[serde(default)]
    pub continuous_usage_stats: Option<bool>,
}

/// Sampling fields shared by chat and completions.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub repetition_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub min_tokens: Option<u32>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub stop: Option<OneOrMany>,
    pub stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub include_stop_str_in_output: bool,
    pub skip_special_tokens: Option<bool>,
    pub prompt_logprobs: Option<i32>,
    pub n: Option<u32>,
    pub logit_bias: Option<HashMap<String, f32>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub logprobs: bool,
    pub top_logprobs: Option<i32>,
    pub response_format: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub reasoning_effort: Option<Value>,
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub functions: Option<Vec<Value>>,
    pub function_call: Option<Value>,
    pub request_id: Option<String>,
    #[serde(flatten)]
    pub sampling: Sampling,
    /// Everything else: refused unless null or listed as ignorable.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone)]
pub enum CompletionPrompt {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenLists(Vec<Vec<u32>>),
}

// Decode arrays directly into their final representation. Invalid values must
// still consume the complete JSON value before reporting the untagged error.
enum PromptValue {
    Id(u32),
    Prompt(CompletionPrompt),
    Invalid,
}

impl<'de> Deserialize<'de> for PromptValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = PromptValue;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a completion prompt")
            }

            fn visit_u64<E>(self, n: u64) -> Result<Self::Value, E> {
                Ok(u32::try_from(n).map_or(PromptValue::Invalid, PromptValue::Id))
            }

            fn visit_i64<E>(self, n: i64) -> Result<Self::Value, E> {
                Ok(u32::try_from(n).map_or(PromptValue::Invalid, PromptValue::Id))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(PromptValue::Invalid)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(PromptValue::Invalid)
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(PromptValue::Invalid)
            }

            fn visit_str<E>(self, s: &str) -> Result<Self::Value, E> {
                Ok(PromptValue::Prompt(CompletionPrompt::Text(s.to_owned())))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<String, PromptValue>()?.is_some() {}
                Ok(PromptValue::Invalid)
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                use CompletionPrompt::{Text, Texts, TokenLists, Tokens};
                use PromptValue::{Id, Invalid, Prompt};

                // An empty nested array is a token list. Only the outer [] resolves to Texts.
                let mut result = match seq.next_element::<PromptValue>()? {
                    None => return Ok(Prompt(Tokens(Vec::new()))),
                    Some(Id(x)) => Prompt(Tokens(vec![x])),
                    Some(Prompt(Text(s))) => Prompt(Texts(vec![s])),
                    Some(Prompt(Tokens(ids))) => Prompt(TokenLists(vec![ids])),
                    _ => Invalid,
                };
                while let Some(item) = seq.next_element::<PromptValue>()? {
                    match (&mut result, item) {
                        (Prompt(Tokens(v)), Id(x)) => v.push(x),
                        (Prompt(Texts(v)), Prompt(Text(s))) => v.push(s),
                        (Prompt(TokenLists(v)), Prompt(Tokens(ids))) => v.push(ids),
                        _ => result = Invalid,
                    }
                }
                Ok(result)
            }
        }
        d.deserialize_any(Visitor)
    }
}

impl<'de> Deserialize<'de> for CompletionPrompt {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match PromptValue::deserialize(d)? {
            PromptValue::Prompt(Self::Tokens(v)) if v.is_empty() => Ok(Self::Texts(Vec::new())),
            PromptValue::Prompt(p) => Ok(p),
            _ => Err(serde::de::Error::custom("data did not match any variant of untagged enum CompletionPrompt")),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: CompletionPrompt,
    pub max_tokens: Option<u32>,
    pub logprobs: Option<i32>,
    #[serde(default)]
    pub echo: bool,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub best_of: Option<u32>,
    pub request_id: Option<String>,
    #[serde(flatten)]
    pub sampling: Sampling,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Only where generated tokens are attributed to reasoning (chat).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptTokensDetails {
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// Prompt tokens newly written to the prefix cache.
    pub cache_write_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
}

impl Usage {
    /// Running counts, without details.
    pub fn new(prompt: usize, completion: usize) -> Self {
        Self {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }
    }

    /// A finished request's usage, with its prefix-cache counts.
    pub fn finished(u: &TokenUsage) -> Self {
        let cache = &u.prompt_cache_usage;
        Self {
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: cache.cached_token_count,
                cache_write_tokens: cache.cache_creation_token_count,
            }),
            ..Self::new(u.prompt_token_count, u.output_token_count)
        }
    }

    pub fn with_reasoning(mut self, reasoning_tokens: usize) -> Self {
        self.completion_tokens_details = Some(CompletionTokensDetails { reasoning_tokens });
        self
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TopLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenLogprobOut {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprob>,
}

/// Same shape the Python front end used for prompt logprobs.
#[derive(Debug, Clone, Serialize)]
pub struct PromptLogprobEntry {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<PromptTopLogprob>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptTopLogprob {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[cfg(test)]
mod completion_prompt_tests {
    use super::{CompletionPrompt, CompletionRequest};

    fn parse(json: &str) -> CompletionPrompt {
        serde_json::from_str::<CompletionRequest>(&format!(r#"{{"prompt":{json}}}"#)).unwrap().prompt
    }

    #[test]
    fn accepts_all_prompt_shapes() {
        use CompletionPrompt::*;
        assert!(matches!(parse(r#""hello\nworld""#), Text(s) if s == "hello\nworld"));
        assert!(matches!(parse(r#"["a","b"]"#), Texts(v) if v == ["a", "b"]));
        assert!(matches!(parse("[0,4294967295]"), Tokens(v) if v == [0, u32::MAX]));
        assert!(matches!(parse("[[1,2],[],[3]]"), TokenLists(v) if v == [vec![1, 2], vec![], vec![3]]));
    }

    #[test]
    fn preserves_empty_array_precedence() {
        assert!(matches!(parse("[]"), CompletionPrompt::Texts(v) if v.is_empty()));
        assert!(matches!(parse("[[]]"), CompletionPrompt::TokenLists(v) if v == [Vec::<u32>::new()]));
    }

    #[test]
    fn reports_invalid_shapes_at_the_end_of_the_prompt() {
        let prefix = "  \"prompt\": ";
        for value in [
            "1",
            "null",
            "true",
            "{}",
            "[-1]",
            "[4294967296]",
            "[1.0]",
            "[1,2,-1]",
            r#"[1,"two",3]"#,
            r#"["one",2]"#,
            "[[1],2]",
            "[[[0]]]",
            "[[],[false]]",
        ] {
            let json = format!("{{\n{prefix}{value},\n  \"stream\": true\n}}");
            let error = serde_json::from_str::<CompletionRequest>(&json).unwrap_err();
            assert!(error.is_data(), "{value}: {error}");
            assert_eq!(error.line(), 2);
            assert_eq!(error.column(), prefix.len() + value.len());
            assert!(error.to_string().starts_with("data did not match any variant of untagged enum CompletionPrompt"));
        }
    }

    #[test]
    fn deeply_nested_invalid_prompts_respect_recursion_limit() {
        // The enclosing request consumes one level of serde_json's 128-level limit.
        for (open, close) in [("[", "]"), (r#"{"k":"#, "}")] {
            for depth in [126, 127] {
                let json = format!(r#"{{"prompt":{}0{}}}"#, open.repeat(depth), close.repeat(depth));
                let err = serde_json::from_str::<CompletionRequest>(&json).unwrap_err();
                if depth == 126 {
                    assert!(err.is_data(), "{err}");
                    assert_eq!(err.column(), json.len());
                } else {
                    assert!(err.is_syntax(), "{err}");
                    assert!(err.to_string().starts_with("recursion limit exceeded"), "{err}");
                }
            }
        }
    }

    // cargo test --release -p gllm-frontend --lib bench_completion_request -- --ignored --nocapture
    #[test]
    #[ignore = "manual CPU benchmark"]
    fn bench_completion_request() {
        use std::hint::black_box;
        use std::time::Instant;

        for count in [1024, 4096, 7436] {
            let ids: Vec<u32> = (0..count).map(|i| i * 7919 % 100_000).collect();
            let input = serde_json::to_vec(&serde_json::json!({"prompt": ids})).unwrap();
            let parse_once = || {
                let request = serde_json::from_slice::<CompletionRequest>(black_box(&input)).unwrap();
                drop(black_box(request));
            };
            for _ in 0..100 {
                parse_once();
            }
            let mut samples = [0.0; 11];
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..500 {
                    parse_once();
                }
                *sample = start.elapsed().as_secs_f64() * 1e6 / 500.0;
            }
            samples.sort_unstable_by(f64::total_cmp);
            println!("{count} IDs: {:.2} us/request (median)", samples[samples.len() / 2]);
        }
    }

    #[test]
    fn syntax_errors_take_precedence_over_invalid_elements() {
        for json in [r#"{"prompt":[-1,]}"#, r#"{"prompt":[false,{"key": }]}"#, r#"{"prompt":["x",1,"#] {
            let expected = serde_json::from_str::<serde_json::Value>(json).unwrap_err();
            let actual = serde_json::from_str::<CompletionRequest>(json).unwrap_err();
            assert_eq!(actual.to_string(), expected.to_string());
        }
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    #[test]
    fn finished_usage_has_details_and_running_usage_none() {
        let mut u = TokenUsage { prompt_token_count: 100, output_token_count: 20, ..Default::default() };
        u.prompt_cache_usage.cached_token_count = 64;
        u.prompt_cache_usage.cache_creation_token_count = 32;
        let v = serde_json::to_value(Usage::finished(&u).with_reasoning(5)).unwrap();
        assert_eq!(v["prompt_tokens_details"], serde_json::json!({"cached_tokens": 64, "cache_write_tokens": 32}));
        assert_eq!(v["completion_tokens_details"], serde_json::json!({"reasoning_tokens": 5}));
        assert_eq!(v["total_tokens"], 120);
        let v = serde_json::to_value(Usage::finished(&u)).unwrap();
        assert!(v.get("completion_tokens_details").is_none());
        let v = serde_json::to_value(Usage::new(3, 4)).unwrap();
        assert_eq!(v, serde_json::json!({"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}));
    }
}
