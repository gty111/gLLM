//! Encoder control-plane messages; mirrors `python/disagg/protocol.py` (LM
//! <-> encoder) and `python/engine/encoder_worker.py` (encoder <-> its GPU
//! worker).
//!
//! Every message is a msgpack array in field order; a channel that carries
//! several kinds leads with a tag string.

use std::fmt;

use serde::de::{self, IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_bytes::ByteBuf;

/// `(seq_id, item_idx)`: one media item of one LM request.
pub type Key = (u64, u32);

/// The fields of an `EncoderJob` the control plane reads; the worker gets
/// the job's raw bytes and reads the rest (destination regions, layout).
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub seq_id: u64,
    pub item_idx: u32,
    pub modality: String,
    pub content: String,
}

impl Job {
    pub fn key(&self) -> Key {
        (self.seq_id, self.item_idx)
    }
}

/// LM -> encoder (job channel).
#[derive(Debug, Clone, PartialEq)]
pub enum JobMessage {
    Job(Job),
    Target { key: Key, pages: Vec<u64> },
    Cancel(Key),
}

/// Reads a tagged array: the tag, then the fields a kind needs; trailing
/// fields are skipped.
struct Tagged<'a, A> {
    seq: A,
    read: usize,
    what: &'a str,
}

impl<'de, A: SeqAccess<'de>> Tagged<'_, A> {
    fn next<T: Deserialize<'de>>(&mut self) -> Result<T, A::Error> {
        self.read += 1;
        self.seq
            .next_element()?
            .ok_or_else(|| de::Error::invalid_length(self.read - 1, &self.what))
    }

    fn finish(mut self) -> Result<(), A::Error> {
        while self.seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(())
    }
}

impl<'de> Deserialize<'de> for JobMessage {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = JobMessage;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a tagged job-channel array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<JobMessage, A::Error> {
                let mut t = Tagged { seq, read: 0, what: "a job-channel message" };
                let tag: String = t.next()?;
                let msg = match tag.as_str() {
                    "job" => JobMessage::Job(Job {
                        seq_id: t.next()?,
                        item_idx: t.next()?,
                        modality: t.next()?,
                        content: t.next()?,
                    }),
                    "target" => JobMessage::Target { key: (t.next()?, t.next()?), pages: t.next()? },
                    "cancel" => JobMessage::Cancel((t.next()?, t.next()?)),
                    other => return Err(de::Error::unknown_variant(other, &["job", "target", "cancel"])),
                };
                t.finish()?;
                Ok(msg)
            }
        }
        d.deserialize_seq(V)
    }
}

/// Encoder -> LM (meta channel): an item's token count, grid and hash,
/// sent before its embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmItemMeta {
    pub seq_id: u64,
    pub item_idx: u32,
    pub modality: String,
    pub num_tokens: u64,
    pub feat_dim: u64,
    pub grid_thw: Vec<i64>,
    pub content_hash: ByteBuf,
    pub second_per_grid_ts: Option<f64>,
    /// What the item's placeholder token expands to in the prompt; its
    /// placeholder tokens are the `num_tokens` embedding rows.
    #[serde(default)]
    pub token_ids: Vec<u32>,
    /// The encoder failed the item for good (e.g. it is larger than the
    /// encoder can take): the LM refuses its request with this message.
    #[serde(default)]
    pub error: Option<String>,
}

impl MmItemMeta {
    pub fn encode(&self) -> Vec<u8> {
        rmp_serde::to_vec(self).expect("msgpack encoding of plain data")
    }
}

/// Encoder -> worker.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// NIXL-connect to the LM's per-rank agents (rank order).
    Connect { identity: String, metas: Vec<ByteBuf> },
    Disconnect { identity: String },
    /// Encode a preprocessed item; a tensor without inline data sits at its
    /// offset of the media arena. Report `Consumed(token)` once they are read.
    Encode {
        job: ByteBuf,
        num_tokens: u64,
        grid: Vec<i64>,
        /// The key of its content (see [`gllm_protocol::media::media_key`]).
        key: u64,
        tensors: Vec<gllm_protocol::Tensor>,
        token: u64,
    },
    /// Tell the LM the job failed (it re-dispatches).
    Fail { job: ByteBuf },
    Target { key: Key, pages: Vec<u64> },
    Cancel(Key),
}

impl Command {
    pub fn encode(&self) -> Vec<u8> {
        let out = match self {
            Self::Connect { identity, metas } => rmp_serde::to_vec(&("connect", identity, metas)),
            Self::Disconnect { identity } => rmp_serde::to_vec(&("disconnect", identity)),
            Self::Encode { job, num_tokens, grid, key, tensors, token } => {
                rmp_serde::to_vec(&("encode", job, num_tokens, grid, key, tensors, token))
            }
            Self::Fail { job } => rmp_serde::to_vec(&("fail", job)),
            Self::Target { key, pages } => rmp_serde::to_vec(&("target", key.0, key.1, pages)),
            Self::Cancel(key) => rmp_serde::to_vec(&("cancel", key.0, key.1)),
        };
        out.expect("msgpack encoding of plain data")
    }
}

/// Worker -> encoder.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Ready {
        agent_name: String,
        nixl_meta: ByteBuf,
        feat_dim: u64,
        processor_config_hash: String,
        /// Embedding rows one item (or video segment) may stage at once.
        staging_rows: u64,
        /// The model's dtype, which media are preprocessed in.
        dtype: String,
    },
    Consumed(u64),
    Done(Key),
    Failed(Key),
}

impl<'de> Deserialize<'de> for Event {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Event;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a tagged worker event array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Event, A::Error> {
                let mut t = Tagged { seq, read: 0, what: "a worker event" };
                let tag: String = t.next()?;
                let ev = match tag.as_str() {
                    "ready" => Event::Ready {
                        agent_name: t.next()?,
                        nixl_meta: t.next()?,
                        feat_dim: t.next()?,
                        processor_config_hash: t.next()?,
                        staging_rows: t.next()?,
                        dtype: t.next()?,
                    },
                    "consumed" => Event::Consumed(t.next()?),
                    "done" => Event::Done((t.next()?, t.next()?)),
                    "failed" => Event::Failed((t.next()?, t.next()?)),
                    other => {
                        return Err(de::Error::unknown_variant(
                            other,
                            &["ready", "consumed", "done", "failed"],
                        ));
                    }
                };
                t.finish()?;
                Ok(ev)
            }
        }
        d.deserialize_seq(V)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_channel_reads_the_python_layout() {
        // `protocol.encode(EncoderJob(...))` from tests/test_disagg_protocol.py.
        let job = rmp_serde::to_vec(&(
            "job", 3, 1, "image", "data:image/png;base64,AA==",
            vec![("lm-0", 1u64 << 40, 4096, 0)], 1024, 8, "tcp://127.0.0.1:5000", vec!["lm-0"],
        ))
        .unwrap();
        let msg: JobMessage = rmp_serde::from_slice(&job).unwrap();
        assert_eq!(
            msg,
            JobMessage::Job(Job { seq_id: 3, item_idx: 1, modality: "image".into(), content: "data:image/png;base64,AA==".into() })
        );
        let target: JobMessage = rmp_serde::from_slice(&rmp_serde::to_vec(&("target", 3, 1, vec![4, 9])).unwrap()).unwrap();
        assert_eq!(target, JobMessage::Target { key: (3, 1), pages: vec![4, 9] });
        let cancel: JobMessage = rmp_serde::from_slice(&rmp_serde::to_vec(&("cancel", 3, 1)).unwrap()).unwrap();
        assert_eq!(cancel, JobMessage::Cancel((3, 1)));
        assert!(rmp_serde::from_slice::<JobMessage>(&rmp_serde::to_vec(&("nope", 1)).unwrap()).is_err());
    }

    #[test]
    fn meta_is_an_array_in_field_order() {
        let meta = MmItemMeta {
            seq_id: 3, item_idx: 1, modality: "image".into(), num_tokens: 4, feat_dim: 8,
            grid_thw: vec![1, 4, 4], content_hash: ByteBuf::from(vec![1, 2]), second_per_grid_ts: None,
            token_ids: vec![9, 9, 9, 9], error: None,
        };
        let expect = rmp_serde::to_vec(&(
            3, 1, "image", 4, 8, vec![1, 4, 4], ByteBuf::from(vec![1u8, 2]), None::<f64>, vec![9, 9, 9, 9],
            None::<String>,
        ))
        .unwrap();
        assert_eq!(meta.encode(), expect);
        assert_eq!(rmp_serde::from_slice::<MmItemMeta>(&expect).unwrap(), meta);
        // A meta without the trailing fields still decodes.
        let short = rmp_serde::to_vec(&(
            3, 1, "image", 4, 8, vec![1, 4, 4], ByteBuf::from(vec![1u8, 2]), None::<f64>,
        ))
        .unwrap();
        let old = rmp_serde::from_slice::<MmItemMeta>(&short).unwrap();
        assert!(old.token_ids.is_empty() && old.error.is_none());
    }

    #[test]
    fn events_decode() {
        let ready = rmp_serde::to_vec(&("ready", "enc", ByteBuf::from(vec![7u8]), 2560, "h", 16384, "bfloat16")).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<Event>(&ready).unwrap(),
            Event::Ready {
                agent_name: "enc".into(), nixl_meta: ByteBuf::from(vec![7]), feat_dim: 2560,
                processor_config_hash: "h".into(), staging_rows: 16384, dtype: "bfloat16".into(),
            }
        );
        let done = rmp_serde::to_vec(&("done", 5, 0)).unwrap();
        assert_eq!(rmp_serde::from_slice::<Event>(&done).unwrap(), Event::Done((5, 0)));
    }
}
