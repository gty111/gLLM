//! The front-end-to-worker input message, decoded by the core.
//!
//! The layout is the msgpack the front end encodes (`rust/frontend/src/
//! wire.rs`, and `python/distributed/wire.py` for Python senders): every
//! struct is an array in field order, and trailing fields may be missing
//! (older senders) and take their defaults.

use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Structured {
    pub schema: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub think_start: Option<i64>,
    #[serde(default)]
    pub think_end: Option<i64>,
    #[serde(default)]
    pub thinking: bool,
    #[serde(default)]
    pub allow_think_start: bool,
    #[serde(default)]
    pub prefix_tail: Vec<i64>,
}

/// One processor output of one media item, or of all of a prompt's items.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<i64>,
    /// One row per item (stacked) rather than concatenated on dim 0.
    pub batched: bool,
    pub data: ByteBuf,
    /// Offset in the media arena when the bytes live there.
    #[serde(default)]
    pub offset: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct MediaItem {
    pub modality: String,
    #[serde(default)]
    pub reference: Option<String>,
    #[serde(default)]
    pub tensors: Option<Vec<Tensor>>,
    #[serde(default)]
    pub hash: Option<ByteBuf>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Mrope {
    pub table: Vec<i64>,
    pub delta: i64,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Request {
    pub seq_id: u64,
    pub token_ids: Vec<i32>,
    pub finish_tokens: Vec<i32>,
    pub output_len: u64,
    pub requested_output_len: Option<u64>,
    pub model_max_length: u64,
    pub ignore_eos: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub repetition_penalty: f64,
    #[serde(default)]
    pub logprobs: Option<u32>,
    #[serde(default)]
    pub prompt_logprobs: Option<u32>,
    #[serde(default)]
    pub structured: Option<Structured>,
    #[serde(default)]
    pub media: Option<Vec<MediaItem>>,
    #[serde(default)]
    pub disagg_items: Option<Vec<MediaItem>>,
    #[serde(default)]
    pub media_tensors: Option<Vec<Tensor>>,
    #[serde(default)]
    pub hash_token_ids: Option<Vec<i64>>,
    #[serde(default)]
    pub mrope: Option<Mrope>,
}

impl Request {
    /// Whether the request carries media, for the worker to prepare.
    pub fn has_media(&self) -> bool {
        let some = |items: &Option<Vec<MediaItem>>| items.as_ref().is_some_and(|v| !v.is_empty());
        some(&self.media) || some(&self.disagg_items)
    }
}

/// What a later pipeline stage keeps of a request the first stage admits
/// (`python/distributed/wire.py` `Register`), sent once at admission.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Register {
    pub seq_id: u64,
    pub prompt_token_ids: Vec<i64>,
    pub prompt_len: usize,
    pub finish_tokens: Vec<i64>,
    pub ignore_eos: bool,
    pub output_len: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub repetition_penalty: f64,
    pub raw_prompt_len: usize,
    /// Whether the stage seeds a repetition-penalty mask from the prompt.
    pub keep_prompt: bool,
    /// The output constraint as the first stage validated it.
    #[serde(default)]
    pub structured: Option<Structured>,
}

pub fn decode_registers(data: &[u8]) -> Result<Vec<Register>, String> {
    rmp_serde::from_slice(data).map_err(|e| format!("malformed request registrations: {e}"))
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Control {
    pub cmd: String,
    #[serde(default)]
    pub tags: Option<Vec<String>>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Input {
    #[serde(default)]
    pub requests: Vec<Request>,
    #[serde(default)]
    pub aborts: Vec<u64>,
    #[serde(default)]
    pub control: Option<Control>,
    #[serde(default)]
    pub log: Option<bool>,
}

pub fn decode_input(data: &[u8]) -> Result<Input, String> {
    rmp_serde::from_slice(data).map_err(|e| format!("malformed input message: {e}"))
}

impl Request {
    /// The request alone, in the message's layout.
    pub fn encode(&self) -> Vec<u8> {
        rmp_serde::to_vec(self).expect("a decoded request always encodes")
    }

    pub fn decode(data: &[u8]) -> Result<Request, String> {
        rmp_serde::from_slice(data).map_err(|e| format!("malformed request: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Hand-built msgpack, as both senders write it.
    fn arr(n: u8) -> u8 {
        0x90 | n
    }

    /// The eleven required fields, then `extra` more encoded in `trailing`.
    fn text_request(extra: u8, trailing: &[u8]) -> Vec<u8> {
        let mut b = vec![arr(11 + extra)];
        b.push(7); // seq_id
        b.extend([arr(3), 1, 2, 0xcd, 0x01, 0x00]); // token_ids [1, 2, 256]
        b.extend([arr(1), 9]); // finish_tokens
        b.push(16); // output_len
        b.push(0xc0); // requested_output_len nil
        b.extend([0xcd, 0x10, 0x00]); // model_max_length 4096
        b.push(0xc2); // ignore_eos
        b.extend([0xca]); // temperature f32 0.5
        b.extend(0.5f32.to_be_bytes());
        b.push(0xcb); // top_p f64 0.9
        b.extend(0.9f64.to_be_bytes());
        b.push(0xff); // top_k -1
        b.push(0xcb);
        b.extend(1.1f64.to_be_bytes());
        b.extend(trailing);
        b
    }

    #[test]
    fn decodes_a_text_request_without_trailing_fields() {
        let mut msg = vec![arr(2), arr(1)];
        msg.extend(text_request(0, &[]));
        msg.extend([arr(2), 3, 0xcc, 200]); // aborts
        let input = decode_input(&msg).unwrap();
        assert_eq!(input.aborts, vec![3, 200]);
        assert_eq!(input.control, None);
        assert_eq!(input.log, None);
        let r = &input.requests[0];
        assert_eq!((r.seq_id, r.output_len, r.model_max_length), (7, 16, 4096));
        assert_eq!(r.token_ids, vec![1, 2, 256]);
        assert_eq!(r.finish_tokens, vec![9]);
        assert_eq!((r.temperature, r.top_p, r.top_k), (0.5, 0.9, -1));
        assert_eq!(r.repetition_penalty, 1.1);
        assert_eq!((r.logprobs, r.structured.as_ref(), r.hash_token_ids.as_ref()), (None, None, None));
        assert!(!r.has_media());
    }

    #[test]
    fn decodes_logprobs_structured_and_media() {
        // logprobs 2, prompt_logprobs nil, structured [schema], media [[image, ref]]
        let mut trailing = vec![2u8, 0xc0, arr(1), 0xa1, b'{'];
        trailing.extend([arr(1), arr(2), 0xa5]);
        trailing.extend(b"image");
        trailing.extend([0xa1, b'u']);
        let mut msg = vec![arr(4), arr(1)];
        msg.extend(text_request(4, &trailing));
        msg.extend([arr(0), arr(2), 0xa5]);
        msg.extend(b"sleep");
        msg.extend([arr(1), 0xa1, b'w', 0xc3]);
        let input = decode_input(&msg).unwrap();
        let r = &input.requests[0];
        assert_eq!((r.logprobs, r.prompt_logprobs), (Some(2), None));
        let s = r.structured.as_ref().unwrap();
        assert_eq!((s.schema.as_deref(), s.tag.as_deref(), s.thinking), (Some("{"), None, false));
        let m = &r.media.as_ref().unwrap()[0];
        assert_eq!((m.modality.as_str(), m.reference.as_deref(), m.tensors.as_ref()), ("image", Some("u"), None));
        assert!(r.has_media());
        let c = input.control.as_ref().unwrap();
        assert_eq!((c.cmd.as_str(), c.tags.clone()), ("sleep", Some(vec!["w".to_string()])));
        assert_eq!(input.log, Some(true));
    }

    #[test]
    fn a_request_round_trips() {
        let mut trailing = vec![2u8, 0xc0, arr(1), 0xa1, b'{'];
        trailing.extend([arr(1), arr(2), 0xa5]);
        trailing.extend(b"image");
        trailing.extend([0xa1, b'u']);
        let r = Request::decode(&text_request(4, &trailing)).unwrap();
        assert_eq!(Request::decode(&r.encode()).unwrap(), r);
    }

    #[test]
    fn rejects_a_truncated_message() {
        let mut msg = vec![arr(1), arr(1)];
        let r = text_request(0, &[]);
        msg.extend(&r[..r.len() - 3]);
        assert!(decode_input(&msg).unwrap_err().starts_with("malformed input message"));
    }
}
