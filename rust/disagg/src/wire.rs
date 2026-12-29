//! Encoder control-plane messages: LM <-> encoder, and encoder <-> its GPU
//! worker.
//!
//! Every message is a msgpack array in field order; a channel that carries
//! several kinds leads with a tag string.

use std::fmt;

use serde::de::{self, IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_bytes::ByteBuf;

/// `(seq_id, item_idx)`: one media item of one LM request.
pub type Key = (u64, u32);

/// One LM rank's registered arena: `(agent name, base address, bytes, device)`.
pub type RegionFields = (String, u64, u64, i64);

/// "Encode this one media item": what the item is, as the request referred to
/// it, and how the LM's arenas take its rows. Which pages they go to follows
/// in a `target` message, once the LM knows the item's size.
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub seq_id: u64,
    /// The item's place among its prompt's media.
    pub item_idx: u32,
    pub modality: String,
    pub content: String,
    /// Every LM rank's arena, in rank order: each gets the same rows in the
    /// same pages. Row `r` of page `p` is at `p * page_stride + r * row_bytes`.
    pub regions: Vec<RegionFields>,
    pub page_stride: u64,
    pub rows_per_page: u64,
    /// Every LM rank's NIXL agent, rank order. The first is told of progress.
    pub agents: Vec<String>,
}

impl Job {
    pub fn key(&self) -> Key {
        (self.seq_id, self.item_idx)
    }

    /// Read a job from its message's bytes.
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        match rmp_serde::from_slice(raw) {
            Ok(JobMessage::Job(job)) => Ok(job),
            Ok(other) => Err(format!("expected a job, got {other:?}")),
            Err(e) => Err(e.to_string()),
        }
    }
}

/// What an encoder tells the LM's first rank over NIXL.
pub mod notif {
    use super::Key;

    /// Every row of the item landed.
    pub fn done((seq, item): Key) -> Vec<u8> {
        format!("emb:{seq}:{item}").into_bytes()
    }

    /// The item's first `rows` rows landed in every rank's pages.
    pub fn partial((seq, item): Key, rows: u64) -> Vec<u8> {
        format!("embp:{seq}:{item}:{rows}").into_bytes()
    }

    /// The encoder gave the item up; the LM sends it out again.
    pub fn failed((seq, item): Key) -> Vec<u8> {
        format!("embf:{seq}:{item}").into_bytes()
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
                        regions: t.next()?,
                        page_stride: t.next()?,
                        rows_per_page: t.next()?,
                        agents: {
                            t.next::<IgnoredAny>()?; // where metas go, which the LM's lease names too
                            t.next()?
                        },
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

impl<'de> Deserialize<'de> for Command {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Command;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a tagged worker command array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Command, A::Error> {
                let mut t = Tagged { seq, read: 0, what: "a worker command" };
                let tag: String = t.next()?;
                let command = match tag.as_str() {
                    "connect" => Command::Connect { identity: t.next()?, metas: t.next()? },
                    "disconnect" => Command::Disconnect { identity: t.next()? },
                    "encode" => Command::Encode {
                        job: t.next()?,
                        num_tokens: t.next()?,
                        grid: t.next()?,
                        key: t.next()?,
                        tensors: t.next()?,
                        token: t.next()?,
                    },
                    "fail" => Command::Fail { job: t.next()? },
                    "target" => Command::Target { key: (t.next()?, t.next()?), pages: t.next()? },
                    "cancel" => Command::Cancel((t.next()?, t.next()?)),
                    other => {
                        return Err(de::Error::unknown_variant(
                            other,
                            &["connect", "disconnect", "encode", "fail", "target", "cancel"],
                        ));
                    }
                };
                t.finish()?;
                Ok(command)
            }
        }
        d.deserialize_seq(V)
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

impl Event {
    pub fn encode(&self) -> Vec<u8> {
        let out = match self {
            Self::Ready { agent_name, nixl_meta, feat_dim, processor_config_hash, staging_rows, dtype } => {
                rmp_serde::to_vec(&("ready", agent_name, nixl_meta, feat_dim, processor_config_hash, staging_rows, dtype))
            }
            Self::Consumed(token) => rmp_serde::to_vec(&("consumed", token)),
            Self::Done(key) => rmp_serde::to_vec(&("done", key.0, key.1)),
            Self::Failed(key) => rmp_serde::to_vec(&("failed", key.0, key.1)),
        };
        out.expect("msgpack encoding of plain data")
    }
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
    fn job_channel_messages_are_tagged_arrays() {
        // The LM's side of the layout: `job_carries_the_layout` in the coordinator's tests.
        let fields = (
            "job", 3, 1, "image", "data:image/png;base64,AA==",
            vec![("lm-0", 1u64 << 40, 4096, 0)], 1024, 8, "tcp://127.0.0.1:5000", vec!["lm-0"],
        );
        let job = Job {
            seq_id: 3, item_idx: 1, modality: "image".into(), content: "data:image/png;base64,AA==".into(),
            regions: vec![("lm-0".into(), 1 << 40, 4096, 0)], page_stride: 1024, rows_per_page: 8, agents: vec!["lm-0".into()],
        };
        assert_eq!(Job::decode(&rmp_serde::to_vec(&fields).unwrap()).unwrap(), job);
        let target: JobMessage = rmp_serde::from_slice(&rmp_serde::to_vec(&("target", 3, 1, vec![4, 9])).unwrap()).unwrap();
        assert_eq!(target, JobMessage::Target { key: (3, 1), pages: vec![4, 9] });
        let cancel: JobMessage = rmp_serde::from_slice(&rmp_serde::to_vec(&("cancel", 3, 1)).unwrap()).unwrap();
        assert_eq!(cancel, JobMessage::Cancel((3, 1)));
        assert!(rmp_serde::from_slice::<JobMessage>(&rmp_serde::to_vec(&("nope", 1)).unwrap()).is_err());
        assert!(Job::decode(&rmp_serde::to_vec(&("cancel", 3, 1)).unwrap()).is_err());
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
    fn worker_commands_and_events_round_trip() {
        let bytes = |b: &[u8]| ByteBuf::from(b.to_vec());
        let tensor = gllm_protocol::Tensor {
            name: "pixel_values".into(), dtype: "float32".into(), shape: vec![4, 6], data: Vec::new(), offset: Some(256),
        };
        for command in [
            Command::Connect { identity: "lm".into(), metas: vec![bytes(b"a"), bytes(b"b")] },
            Command::Disconnect { identity: "lm".into() },
            Command::Encode { job: bytes(b"j"), num_tokens: 1, grid: vec![1, 2, 2], key: 9, tensors: vec![tensor], token: 4 },
            Command::Fail { job: bytes(b"j") },
            Command::Target { key: (3, 1), pages: vec![4, 9] },
            Command::Cancel((3, 1)),
        ] {
            assert_eq!(rmp_serde::from_slice::<Command>(&command.encode()).unwrap(), command);
        }
        for event in [
            Event::Ready {
                agent_name: "enc".into(), nixl_meta: bytes(&[7]), feat_dim: 2560,
                processor_config_hash: "h".into(), staging_rows: 16384, dtype: "bfloat16".into(),
            },
            Event::Consumed(4),
            Event::Done((5, 0)),
            Event::Failed((5, 1)),
        ] {
            assert_eq!(rmp_serde::from_slice::<Event>(&event.encode()).unwrap(), event);
        }
    }
}
