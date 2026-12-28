//! Front end -> worker: requests, aborts and control commands.

use serde::{Deserialize, Serialize};

use crate::Mrope;

/// An output constraint, as a JSON schema or a structural tag.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Structured {
    pub schema: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub think_start: Option<u32>,
    #[serde(default)]
    pub think_end: Option<u32>,
    #[serde(default)]
    pub thinking: bool,
    #[serde(default)]
    pub allow_think_start: bool,
    #[serde(default)]
    pub prefix_tail: Vec<u32>,
}

/// One processor output of one media item. Items encoded together
/// concatenate theirs on dim 0, so a per-item value has a leading 1.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Tensor {
    /// The processor's name for it, such as `pixel_values`.
    pub name: String,
    /// The torch dtype's name.
    pub dtype: String,
    pub shape: Vec<usize>,
    #[serde(with = "serde_bytes")]
    pub data: Vec<u8>,
    /// Offset in the media arena when the bytes live there.
    #[serde(default)]
    pub offset: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct MediaItem {
    /// `image` or `video`.
    pub modality: String,
    /// The raw item, for an encoder service to fetch.
    #[serde(default)]
    pub reference: Option<String>,
    #[serde(default)]
    pub tensors: Option<Vec<Tensor>>,
    /// Digest that identifies the item's content.
    #[serde(default, with = "serde_bytes")]
    pub hash: Option<Vec<u8>>,
    /// The prompt positions its encoded rows take, in order, as `(first,
    /// count)` runs.
    #[serde(default)]
    pub embeds: Vec<(usize, usize)>,
}

impl MediaItem {
    /// Its encoded rows.
    pub fn rows(&self) -> usize {
        self.embeds.iter().map(|&(_, n)| n).sum()
    }

    /// The item without its tensors' bytes.
    pub fn outline(&self) -> Self {
        let tensor = |t: &Tensor| Tensor {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            data: Vec::new(),
            offset: t.offset,
        };
        Self {
            modality: self.modality.clone(),
            reference: None,
            tensors: self.tensors.as_ref().map(|ts| ts.iter().map(tensor).collect()),
            hash: self.hash.clone(),
            embeds: self.embeds.clone(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Request {
    pub seq_id: u64,
    pub token_ids: Vec<u32>,
    pub finish_tokens: Vec<u32>,
    pub output_len: u64,
    pub requested_output_len: Option<u64>,
    pub model_max_length: u64,
    pub ignore_eos: bool,
    pub temperature: f64,
    pub top_p: f64,
    /// 0 or less for no limit.
    pub top_k: i64,
    pub repetition_penalty: f64,
    /// Number of top logprobs to report; `None` for no logprobs.
    #[serde(default)]
    pub logprobs: Option<u32>,
    #[serde(default)]
    pub prompt_logprobs: Option<u32>,
    #[serde(default)]
    pub structured: Option<Structured>,
    /// Preprocessed items, in prompt order.
    #[serde(default)]
    pub media: Option<Vec<MediaItem>>,
    /// Raw items for an encoder service, in prompt order; `token_ids` then
    /// has one placeholder per item.
    #[serde(default)]
    pub disagg_items: Option<Vec<MediaItem>>,
    /// The prompt as the prefix cache keys it: each media item's embedded
    /// positions carry an id derived from its digest ([`crate::media::media_id`]).
    #[serde(default)]
    pub hash_token_ids: Option<Vec<u32>>,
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

/// `start_profile`, `stop_profile`, `sleep` or `wake_up` (the last two with
/// the memory tags they apply to).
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
    /// Turns the worker's periodic statistics on or off.
    #[serde(default)]
    pub log: Option<bool>,
}

impl Input {
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty() && self.aborts.is_empty() && self.control.is_none()
    }

    pub fn encode(&self) -> Vec<u8> {
        rmp_serde::to_vec(self).expect("plain data always encodes")
    }

    pub fn decode(data: &[u8]) -> Result<Self, String> {
        rmp_serde::from_slice(data).map_err(|e| format!("malformed input message: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Hand-built msgpack, as a sender writes it.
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
        let input = Input::decode(&msg).unwrap();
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
        let input = Input::decode(&msg).unwrap();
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
    fn a_message_round_trips() {
        let mut trailing = vec![2u8, 0xc0, arr(1), 0xa1, b'{'];
        trailing.extend([arr(1), arr(4), 0xa5]);
        trailing.extend(b"image");
        trailing.extend([0xa1, b'u', 0xc0, 0xc4, 2, 7, 8]); // reference, no tensors, hash
        let mut msg = vec![arr(1), arr(1)];
        msg.extend(text_request(4, &trailing));
        let input = Input::decode(&msg).unwrap();
        assert_eq!(input.requests[0].media.as_ref().unwrap()[0].hash, Some(vec![7, 8]));
        assert_eq!(Input::decode(&input.encode()).unwrap(), input);
    }

    #[test]
    fn rejects_a_truncated_message() {
        let mut msg = vec![arr(1), arr(1)];
        let r = text_request(0, &[]);
        msg.extend(&r[..r.len() - 3]);
        assert!(Input::decode(&msg).unwrap_err().starts_with("malformed input message"));
    }
}
