//! First pipeline stage -> later stages: an admitted request.

use serde::{Deserialize, Serialize};

use crate::Structured;

/// What a later pipeline stage keeps of a request the first stage admits,
/// sent once at admission. Media are prepared on the first stage only.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Register {
    pub seq_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub prompt_len: usize,
    pub finish_tokens: Vec<u32>,
    pub ignore_eos: bool,
    pub output_len: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub repetition_penalty: f64,
    pub raw_prompt_len: usize,
    /// Whether the stage seeds a repetition-penalty mask from the prompt.
    pub keep_prompt: bool,
    #[serde(default)]
    pub structured: Option<Structured>,
}

impl Register {
    pub fn encode_all(regs: &[Register]) -> Vec<u8> {
        rmp_serde::to_vec(regs).expect("plain data always encodes")
    }

    pub fn decode_all(data: &[u8]) -> Result<Vec<Register>, String> {
        rmp_serde::from_slice(data).map_err(|e| format!("malformed request registrations: {e}"))
    }
}
