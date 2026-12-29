//! Between the workers of one replica: what a first-stage rank sends to the
//! same rank of every later pipeline stage, and what the last stage sends
//! back.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::{LogprobRow, PromptLogprob, Register};

/// What one replica of a DP group runs in a step: its tokens; its plain
/// decode, verify and prefill rows; the rows it drafts for; and how it drafts
/// ([`DRAFT_SAMPLED`], [`DRAFT_PENALIZED`]).
pub type ReplicaStep = [i64; 6];

/// Every replica's step. Each rank decides from it which graphs they all
/// replay.
pub type DpStep = Vec<ReplicaStep>;

/// A drafting row samples.
pub const DRAFT_SAMPLED: i64 = 1;
/// A drafting row has a repetition penalty.
pub const DRAFT_PENALIZED: i64 = 2;

/// A command every rank of a replica runs.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub enum Command {
    /// Trace into this directory, the same one on every rank.
    StartProfile(String),
    StopProfile,
    /// Release or restore the memory these tags name.
    Sleep(Vec<String>),
    WakeUp(Vec<String>),
}

/// One launched step, as a later stage follows it.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Step {
    /// The engine core's encoded plan.
    #[serde(with = "serde_bytes")]
    pub plan: Vec<u8>,
    /// Request slots the plan releases, then the requests it admits with
    /// the slot each takes, then the slot of each row.
    pub released: Vec<u32>,
    pub admitted: Vec<(u32, Register)>,
    pub rows: Vec<u32>,
    pub dp: Option<DpStep>,
}

/// First stage -> later stages.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub enum StageMessage {
    Step(Step),
    /// An idle DP replica's filler step, whose output nobody reads.
    Filler(DpStep),
    /// Requests released between plans.
    Released(Vec<u64>),
    Command(Command),
    /// Start compiling the grammar of a request that will follow.
    CompileGrammar { schema: Option<String>, tag: Option<String>, stop_tokens: Vec<u32> },
}

/// Last stage -> first stage: the logprobs of one step that asked for any.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct StageLogprobs {
    /// Per row of the step; empty when no row wants the sampled token's.
    pub rows: Vec<LogprobRow>,
    /// The prompts the step completed, by request slot.
    pub prompts: BTreeMap<u32, Vec<PromptLogprob>>,
}

/// The bytes of a message between workers.
pub fn encode(msg: &impl Serialize) -> Vec<u8> {
    rmp_serde::to_vec(msg).expect("plain data always encodes")
}

pub fn decode<T: DeserializeOwned>(data: &[u8]) -> Result<T, String> {
    rmp_serde::from_slice(data).map_err(|e| format!("malformed worker message: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_round_trip() {
        let register = Register {
            seq_id: 1 << 40,
            prompt_len: 3,
            prompt: Some(vec![1, 2, 3]),
            finish_tokens: vec![0],
            temperature: 0.5,
            top_p: 0.9,
            top_k: -1,
            repetition_penalty: 1.1,
            structured: None,
        };
        let dp: DpStep = vec![[48, 0, 2, 1, 2, DRAFT_SAMPLED], [4, 0, 1, 0, 0, 0]];
        for msg in [
            StageMessage::Step(Step {
                plan: vec![1, 0, 255],
                released: vec![2],
                admitted: vec![(2, register)],
                rows: vec![2, 0],
                dp: Some(dp.clone()),
            }),
            StageMessage::Filler(dp),
            StageMessage::Released(vec![7]),
            StageMessage::Command(Command::Sleep(vec!["kv_cache".into()])),
            StageMessage::Command(Command::StopProfile),
            StageMessage::CompileGrammar { schema: Some("{}".into()), tag: None, stop_tokens: vec![9] },
        ] {
            assert_eq!(decode::<StageMessage>(&encode(&msg)).unwrap(), msg);
        }
        let logprobs = StageLogprobs {
            rows: vec![(-0.5, vec![3, 4], vec![-0.5, -1.0]), (-0.1, vec![], vec![])],
            prompts: BTreeMap::from([(7, vec![None, Some((5, -2.0, vec![5], vec![-2.0]))])]),
        };
        assert_eq!(decode::<StageLogprobs>(&encode(&logprobs)).unwrap(), logprobs);
        assert!(decode::<StageLogprobs>(&[0xc1]).unwrap_err().starts_with("malformed worker message"));
    }
}
