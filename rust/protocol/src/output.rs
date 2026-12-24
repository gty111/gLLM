//! Worker -> front end: committed tokens, finished requests and errors.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A sampled token's logprob, then the ids and logprobs of the top tokens.
pub type LogprobRow = (f64, Vec<u32>, Vec<f64>);
/// A prompt position: its token, the token's logprob, then the ids and
/// logprobs of the top tokens. The first position has none.
pub type PromptLogprob = Option<(u32, f64, Vec<u32>, Vec<f64>)>;

/// Client-visible results, in the order they were produced.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Output {
    /// Requests that produced tokens, with the tokens of each.
    pub seq_ids: Vec<u64>,
    #[serde(with = "token_rows")]
    pub tokens: Vec<Vec<u32>>,
    /// Per row of `seq_ids`, the sampled token's logprobs; shorter when the
    /// last rows have none.
    pub logprobs: Vec<Option<LogprobRow>>,
    /// Whole-prompt logprobs, each sent with the request's first token.
    pub prompt_logprobs: BTreeMap<u64, Vec<PromptLogprob>>,
    /// Requests that are finished, aborted or rejected.
    pub finished: Vec<u64>,
    /// Terminal errors by request.
    pub errors: BTreeMap<u64, String>,
    /// A replica's answer to a `sleep` or `wake_up` command.
    pub control_ack: Option<serde_json::Value>,
    /// Error code per `errors` entry; absent means a cache-capacity error.
    #[serde(default)]
    pub error_codes: BTreeMap<u64, String>,
    /// Per request, prompt tokens read from and newly written to the prefix
    /// cache, each sent with the request's first token.
    #[serde(default)]
    pub prompt_cache: BTreeMap<u64, (u32, u32)>,
    /// Prompts the front end does not know (expanded after it submitted
    /// them), each sent with the request's first token.
    #[serde(default)]
    pub prompts: BTreeMap<u64, Vec<u32>>,
}

impl Output {
    /// One request's committed tokens with their logprobs.
    pub fn push_row(
        &mut self,
        seq_id: u64,
        tokens: Vec<u32>,
        (logprobs, prompt): (Option<LogprobRow>, Option<Vec<PromptLogprob>>),
    ) {
        if logprobs.is_some() {
            self.logprobs.resize(self.seq_ids.len(), None);
            self.logprobs.push(logprobs);
        }
        if let Some(prompt) = prompt {
            self.prompt_logprobs.insert(seq_id, prompt);
        }
        self.seq_ids.push(seq_id);
        self.tokens.push(tokens);
    }

    pub fn is_empty(&self) -> bool {
        self.seq_ids.is_empty() && self.finished.is_empty() && self.errors.is_empty()
    }

    pub fn encode(&self) -> Vec<u8> {
        rmp_serde::to_vec(self).expect("plain data always encodes")
    }

    pub fn decode(data: &[u8]) -> Result<Self, String> {
        rmp_serde::from_slice(data).map_err(|e| format!("malformed output message: {e}"))
    }
}

/// A row of one token is a scalar, any other a list.
mod token_rows {
    use std::fmt;

    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    struct Row<T>(T);

    impl Serialize for Row<&[u32]> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            match self.0 {
                [token] => token.serialize(s),
                tokens => tokens.serialize(s),
            }
        }
    }

    impl<'de> Deserialize<'de> for Row<Vec<u32>> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Row<Vec<u32>>;
                fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                    f.write_str("a token or a list of tokens")
                }
                fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                    let token = u32::try_from(v).map_err(|_| E::custom(format!("token {v} out of range")))?;
                    Ok(Row(vec![token]))
                }
                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                    let mut row = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                    while let Some(token) = seq.next_element()? {
                        row.push(token);
                    }
                    Ok(Row(row))
                }
            }
            d.deserialize_any(V)
        }
    }

    pub fn serialize<S: Serializer>(rows: &[Vec<u32>], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(rows.iter().map(|row| Row(&row[..])))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<u32>>, D::Error> {
        let rows: Vec<Row<Vec<u32>>> = Deserialize::deserialize(d)?;
        Ok(rows.into_iter().map(|row| row.0).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_list_rows() {
        let mut out = Output { finished: vec![300], ..Default::default() };
        out.push_row(1, vec![5], (None, None));
        out.push_row(300, vec![70000, 1], (None, None));
        out.errors.insert(9, "x".into());
        let want: Vec<u8> = vec![
            0x9a, 0x92, 0x01, 0xcd, 0x01, 0x2c, 0x92, 0x05, 0x92, 0xce, 0x00, 0x01, 0x11, 0x70, 0x01, 0x90, 0x80, 0x91,
            0xcd, 0x01, 0x2c, 0x81, 0x09, 0xa1, b'x', 0xc0, 0x80, 0x80, 0x80,
        ];
        assert_eq!(out.encode(), want);
        assert_eq!(Output::decode(&want).unwrap(), out);
    }

    #[test]
    fn logprobs_stay_aligned_with_their_rows() {
        let mut out = Output::default();
        let row = (-0.5, vec![12, 3], vec![-0.5, -1.25]);
        out.push_row(1, vec![5], (None, None));
        out.push_row(2, vec![6, 7], (Some(row.clone()), Some(vec![None, Some((5, -0.1, vec![5], vec![-0.1]))])));
        out.push_row(3, vec![8], (None, None));
        assert_eq!(out.logprobs, vec![None, Some(row)]);
        out.control_ack = Some(serde_json::json!({"cmd": "sleep", "ok": true, "seconds": 0.5}));
        out.prompt_cache.insert(1, (32, 300));
        out.prompts.insert(1, vec![1, 70000]);
        assert_eq!(Output::decode(&out.encode()).unwrap(), out);
    }

    #[test]
    fn trailing_fields_are_optional() {
        // The first seven fields, empty.
        let old = [0x97, 0x90, 0x90, 0x90, 0x80, 0x90, 0x80, 0xc0];
        assert_eq!(Output::decode(&old).unwrap(), Output::default());
    }
}
