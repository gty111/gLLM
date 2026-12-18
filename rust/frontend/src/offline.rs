//! A chat stack with no engine behind it: the HTTP conversion, the chat
//! template and the media processors run exactly as the server runs them,
//! and whatever would reach the engine is captured instead.

use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use tokio::sync::watch;
use vllm_chat::{ChatLlm, LoadModelBackendsOptions};
use vllm_llm::{BoxGenerateOutputStream, GenerateRequest, Llm, LlmInfo};
use vllm_text::TextLlm;

/// The last request the chat stack submitted.
pub type Seen = Arc<Mutex<Option<GenerateRequest>>>;

struct Capture {
    info: LlmInfo,
    seen: Seen,
    health: watch::Sender<bool>,
}

#[async_trait::async_trait]
impl Llm for Capture {
    fn info(&self) -> &LlmInfo {
        &self.info
    }
    fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.health.subscribe()
    }
    fn subscribe_readiness(&self) -> watch::Receiver<bool> {
        self.health.subscribe()
    }
    async fn check_health_generate(&self, _: std::time::Duration) -> Result<(), vllm_llm::NotReady> {
        Ok(())
    }
    async fn generate_n(&self, request: GenerateRequest, _: NonZeroU32) -> vllm_llm::Result<Vec<BoxGenerateOutputStream>> {
        *self.seen.lock().unwrap() = Some(request);
        Err(vllm_llm::Error::Unavailable { message: "rendered".into() })
    }
    async fn abort(&self, _: &[String]) -> vllm_llm::Result<()> {
        Ok(())
    }
    async fn shutdown(self: Box<Self>) -> vllm_llm::Result<()> {
        Ok(())
    }
}

/// The model's chat stack; media are preprocessed in `dtype`, as the
/// engine that serves the model reports it.
pub async fn chat_llm(model: &str, dtype: &str, options: LoadModelBackendsOptions) -> Result<(ChatLlm, Seen)> {
    let loaded = vllm_chat::load_model_backends(model, options).await?;
    let seen = Seen::default();
    let llm = Capture {
        info: LlmInfo {
            max_model_len: 1 << 20,
            model_dtype: Some(serde_json::from_value(serde_json::json!(dtype))?),
            supports_lora: false,
            allow_missing_mm_embeddings: false,
            is_kv_consumer: false,
            vllm_version: String::new(),
            fingerprint: None,
        },
        seen: seen.clone(),
        health: watch::channel(true).0,
    };
    Ok((ChatLlm::new(TextLlm::new(llm, loaded.text_backend), loaded.chat_backend), seen))
}
