//! The encoder's media preprocessing: the server's own chat stack, so an
//! item reaches the vision tower and the LM's prompt exactly as it would
//! on a server that encodes it itself (fetch, decode, frame sampling,
//! resize, dtype, prompt expansion and content digest).

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail, ensure};
use bytes::Bytes;
use llm_multimodal::MediaContentPart;
use serde_json::Value;
use vllm_chat::{ChatLlm, LoadModelBackendsOptions};

use crate::backend::{grid_rows, merge_media};
use gllm_protocol::Tensor;

/// One preprocessed item.
#[derive(Debug)]
pub struct Prepared {
    /// What the item's placeholder token expands to in the prompt.
    pub token_ids: Vec<u32>,
    /// Embedding rows: the placeholder tokens in `token_ids`.
    pub num_tokens: u64,
    /// The processor's `[t, h, w]` patch grid.
    pub grid: Vec<i64>,
    /// The vision tower's inputs and their bytes.
    pub tensors: Vec<(Tensor, Bytes)>,
    /// The item's content digest, as the server keys it.
    pub hash: Vec<u8>,
}

pub struct MediaPrep {
    chat: ChatLlm,
    image_pad: u32,
    video_pad: u32,
}

impl MediaPrep {
    /// The chat stack of `model`, preprocessing in the LM's `dtype`.
    pub async fn load(model: &Path, dtype: &str) -> Result<Self> {
        let config: Value = serde_json::from_slice(&std::fs::read(model.join("config.json"))?)?;
        let id = |key: &str| {
            config[key]
                .as_u64()
                .or_else(|| config["text_config"][key].as_u64())
                .map(|v| v as u32)
                .with_context(|| format!("config.json has no {key}"))
        };
        // Models with one placeholder for every medium (Kimi-K2.5) name it
        // `media_placeholder_token_id`.
        let pad = |key: &str| id(key).or_else(|_| id("media_placeholder_token_id"));
        let (image_pad, video_pad) = (pad("image_token_id")?, pad("video_token_id")?);
        let model = model.to_str().context("model path is not UTF-8")?;
        let (chat, _) = crate::offline::chat_llm(model, dtype, LoadModelBackendsOptions::default()).await?;
        ensure!(chat.supports_multimodal(), "{model} has no multimodal processor");
        Ok(Self { chat, image_pad, video_pad })
    }

    /// Preprocess one item the LM's prompt shows by its placeholder token.
    pub async fn run(self: Arc<Self>, modality: &str, url: &str) -> Result<Prepared> {
        let url = Arc::new(url.to_owned());
        let (part, pad, grid_name) = match modality {
            "image" => (
                MediaContentPart::ImageUrl { url, detail: None, uuid: None, max_long_side_pixel: None },
                self.image_pad,
                "image_grid_thw",
            ),
            "video" => (
                MediaContentPart::VideoUrl { url, uuid: None, fps: None, max_long_side_pixel: None },
                self.video_pad,
                "video_grid_thw",
            ),
            other => bail!("unsupported modality {other:?}"),
        };
        let mut token_ids = vec![pad];
        let features = self
            .chat
            .prepare_media(vec![part], &mut token_ids)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .context("the processor produced no features")?;
        ensure!(features.len() == 1, "one item produced {} features", features.len());
        let num_tokens = token_ids.iter().filter(|&&t| t == pad).count() as u64;
        let embeds = features[0].mm_position.num_embeds().map_err(anyhow::Error::msg)? as u64;
        ensure!(num_tokens == embeds, "{num_tokens} placeholders for {embeds} embedding rows");
        let (items, merged) = merge_media(&features).map_err(|e| anyhow::anyhow!("{e}"))?;
        let grid = match grid_rows(&merged, grid_name).map_err(|e| anyhow::anyhow!("{e}"))?[..] {
            [grid] => grid.to_vec(),
            ref rows => bail!("{} `{grid_name}` rows for one item", rows.len()),
        };
        let hash = items.into_iter().next().and_then(|item| item.hash).context("item without a digest")?;
        let tensors = merged
            .into_iter()
            .map(|(tensor, chunks)| {
                let bytes = if chunks.len() == 1 { chunks.into_iter().next().unwrap() } else { chunks.concat().into() };
                (tensor, bytes)
            })
            .collect();
        Ok(Prepared { token_ids, num_tokens, grid, tensors, hash })
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use serde_json::json;
    use vllm_llm::GenerateRequest;

    use super::*;
    use crate::backend::DISAGG_ITEMS_KEY;

    /// What the chat stack hands the engine for `body`, on a plain server or
    /// on the LM node of encoder disaggregation.
    async fn render(model: &str, disagg_lm: bool, body: Value) -> GenerateRequest {
        let (chat, seen) = crate::offline::chat_llm(model, "bfloat16", LoadModelBackendsOptions::default()).await.unwrap();
        let media_placeholders =
            if disagg_lm { crate::http::chat::media_placeholders(&chat).unwrap() } else { Default::default() };
        let state = crate::http::AppState {
            chat,
            responses: Default::default(),
            model_path: model.to_owned(),
            model_names: vec![model.to_owned()],
            max_model_len: 1 << 20,
            disagg_lm,
            media_placeholders,
            legacy_v4_effort: false,
        };
        let prepared = crate::http::render_prepare(&state, body).map_err(|e| e.message).unwrap();
        let _ = state.chat.chat(prepared).await;
        seen.lock().unwrap().take().expect("the request reached the engine")
    }

    /// The placeholder text the LM's skeleton prompt uses for each modality,
    /// from the model's own template:
    /// `GLLM_RENDER_MODEL=<VL dir> cargo test --release encoder::prep -- --ignored --nocapture`
    #[tokio::test(flavor = "multi_thread")]
    #[ignore]
    async fn placeholders_come_from_the_template() {
        let model = std::env::var("GLLM_RENDER_MODEL").unwrap();
        let (chat, _) = crate::offline::chat_llm(&model, "bfloat16", LoadModelBackendsOptions::default()).await.unwrap();
        let found = crate::http::chat::media_placeholders(&chat).unwrap();
        println!("{model}: {found:?}");
        assert!(found.contains_key("image"), "{found:?}");
    }

    /// The encoder's expansion and tensors equal the server's own, item by
    /// item: `GLLM_RENDER_MODEL=<Qwen-VL dir> cargo test --release encoder::prep -- --ignored`
    #[tokio::test(flavor = "multi_thread")]
    #[ignore]
    async fn items_match_the_server() {
        let model = std::env::var("GLLM_RENDER_MODEL").unwrap();
        let media = Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/media");
        let prep = Arc::new(MediaPrep::load(Path::new(&model), "bfloat16").await.unwrap());
        let data_url = |file: &str, mime: &str| {
            let bytes = std::fs::read(media.join(file)).unwrap();
            format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
        };
        let cases = [
            vec![("image_url", data_url("shapes.png", "image/png"))],
            vec![("image_url", data_url("shapes.jpg", "image/jpeg"))],
            vec![("video_url", data_url("clip.mp4", "video/mp4"))],
            vec![("video_url", data_url("clip.mp4", "video/mp4")), ("image_url", data_url("tri.png", "image/png"))],
        ];
        for parts in cases {
            let mut content: Vec<Value> = parts.iter().map(|(kind, url)| json!({"type": kind, *kind: {"url": url}})).collect();
            content.push(json!({"type": "text", "text": "Describe it."}));
            let body = json!({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 8});
            let server = render(&model, false, body.clone()).await;
            let lm = render(&model, true, body).await;
            let items = lm.sampling_params.extra_args.as_ref().unwrap()[DISAGG_ITEMS_KEY].as_array().unwrap().clone();
            let mut prepared = Vec::new();
            for item in &items {
                prepared.push(prep.clone().run(item[0].as_str().unwrap(), item[1].as_str().unwrap()).await.unwrap());
            }
            // The LM splices each item's expansion over its placeholder.
            let mut next = prepared.iter();
            let mut prompt = Vec::new();
            for &t in &lm.prompt_token_ids {
                if t == prep.image_pad || t == prep.video_pad {
                    prompt.extend_from_slice(&next.next().unwrap().token_ids);
                } else {
                    prompt.push(t);
                }
            }
            assert!(next.next().is_none());
            assert_eq!(prompt, server.prompt_token_ids, "prompt of {:?}", parts.iter().map(|p| p.0).collect::<Vec<_>>());
            let features = server.mm_features.as_ref().unwrap();
            assert_eq!(features.len(), prepared.len());
            for (feature, item) in features.iter().zip(&prepared) {
                let (want, merged) = merge_media(&vec![feature.clone()]).unwrap();
                assert_eq!(want[0].hash.as_ref(), Some(&item.hash));
                assert_eq!(merged.len(), item.tensors.len());
                for ((t, chunks), (got, bytes)) in merged.iter().zip(&item.tensors) {
                    assert_eq!((&t.name, &t.dtype, &t.shape), (&got.name, &got.dtype, &got.shape));
                    assert_eq!(chunks.concat(), bytes.to_vec(), "{} bytes", t.name);
                }
            }
        }
    }
}
