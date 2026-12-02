//! Sampling-time reasoning boundaries and incremental tokenizer state.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::literals::{LiteralScanner, whitespace};

pub(crate) const START: &str = "<think>";
pub(crate) const END: &str = "</think>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Start,
    Reasoning,
    Content,
}

#[derive(Clone)]
struct ThinkParser {
    prefilled: bool,
    started: bool,
    phase: Phase,
    pending: Arc<String>,
    pos: usize,
    literals: LiteralScanner,
    native: BTreeSet<usize>,
}

impl ThinkParser {
    fn new(prefilled: bool) -> Self {
        Self {
            prefilled,
            started: prefilled,
            phase: Phase::Start,
            pending: Arc::default(),
            pos: 0,
            literals: LiteralScanner::default(),
            native: BTreeSet::new(),
        }
    }

    fn push(&mut self, text: &str, control_offset: Option<usize>) -> String {
        if let Some(offset) = control_offset {
            self.native.insert(self.pending.len() + offset);
        }
        if !text.is_empty() {
            Arc::make_mut(&mut self.pending).push_str(text);
        }
        self.consume(false).unwrap_or_default()
    }

    fn consume(&mut self, final_chunk: bool) -> Option<String> {
        let text = self.pending.as_str();
        if self.phase == Phase::Start {
            let head = text.trim_start_matches(whitespace);
            if !final_chunk && head.len() < START.len() && START.starts_with(head) {
                return None;
            }
            let start = text.len() - head.len();
            if head.starts_with(START) && self.native.contains(&start) {
                self.started = true;
                self.pos = start + START.len();
                self.literals = LiteralScanner::new(self.pos);
                self.phase = Phase::Reasoning;
            } else if self.prefilled {
                self.phase = Phase::Reasoning;
            } else {
                self.phase = Phase::Content;
                return Some(self.take_content(0));
            }
        }

        while self.pos < text.len() {
            let pos = self.pos;
            let literal_end = self.literals.end(text, pos, final_chunk)?;
            if literal_end > pos {
                self.pos = literal_end;
                continue;
            }
            let tail = &text[pos..];
            if tail.starts_with('<') {
                if !final_chunk && tail.len() < END.len() && END.starts_with(tail) {
                    break;
                }
                if tail.starts_with(END) && self.native.contains(&pos) {
                    self.phase = Phase::Content;
                    return Some(self.take_content(pos + END.len()));
                }
            }
            self.pos += tail.chars().next().expect("cursor inside text").len_utf8();
        }
        None
    }

    fn take_content(&mut self, start: usize) -> String {
        let pending = std::mem::take(&mut self.pending);
        self.native.clear();
        pending[start..].to_owned()
    }

    fn allows_eos(&self) -> bool {
        if !self.started || self.phase == Phase::Content {
            return true;
        }
        // A native end marker may be blocked by an unmatched inline delimiter.
        // Try EOF recovery on a copy, leaving the live state ready for more text.
        if self
            .native
            .range(self.pos..)
            .any(|&pos| self.pending[pos..].starts_with(END))
        {
            let mut probe = self.clone();
            probe.consume(true);
            return probe.phase == Phase::Content;
        }
        false
    }
}

#[derive(Clone)]
struct Decoder {
    tokens: Vec<u32>,
    cursor: usize,
}

pub(crate) fn decode_delta<E>(
    context: &[u32],
    pending: &[u32],
    decode: &mut impl FnMut(&[u32]) -> Result<String, E>,
) -> Result<Option<String>, E> {
    let add_space = decode(context)?.trim_matches(whitespace).contains(' ');
    let mut text = decode(pending)?;
    if text.ends_with('\u{fffd}') {
        return Ok(None);
    }
    if add_space && !text.is_empty() && !text.starts_with(' ') {
        text.insert(0, ' ');
    }
    Ok(Some(text))
}

impl Decoder {
    fn new(prefix: Vec<u32>) -> Self {
        Self {
            cursor: prefix.len(),
            tokens: prefix,
        }
    }

    fn delta<E>(
        &mut self,
        decode: &mut impl FnMut(&[u32]) -> Result<String, E>,
    ) -> Result<String, E> {
        // Match the Python slice [-1:1] at cursor zero.
        let start = self
            .cursor
            .checked_sub(1)
            .unwrap_or_else(|| self.tokens.len().saturating_sub(1));
        let end = (self.cursor + 1).min(self.tokens.len());
        let context = self.tokens.get(start..end).unwrap_or_default();
        let Some(text) = decode_delta(context, &self.tokens[self.cursor..], decode)? else {
            return Ok(String::new());
        };
        self.cursor = self.tokens.len();
        Ok(text)
    }

    fn compact(&mut self) {
        let drop = self.cursor.saturating_sub(1);
        self.tokens.drain(..drop);
        self.cursor -= drop;
    }
}

#[derive(Clone)]
pub(crate) struct Guard {
    parser: ThinkParser,
    decoder: Decoder,
    controls: Option<(u32, u32)>,
    allows_eos: bool,
}

impl Guard {
    pub(crate) fn new(prefilled: bool, prefix: Vec<u32>, controls: Option<(u32, u32)>) -> Self {
        Self {
            parser: ThinkParser::new(prefilled),
            decoder: Decoder::new(prefix),
            controls,
            allows_eos: !prefilled,
        }
    }

    pub(crate) fn accept<E>(
        &mut self,
        token: u32,
        mut decode: impl FnMut(&[u32]) -> Result<String, E>,
    ) -> Result<String, E> {
        if self.in_content() {
            return Ok(String::new());
        }

        let control = match self.controls {
            Some((start, _)) if token == start => Some(START),
            Some((_, end)) if token == end => Some(END),
            _ => None,
        };
        let (text, control_offset) = if let Some(marker) = control {
            let mut text = self.decoder.delta(&mut decode)?;
            self.decoder.tokens.push(token);
            let piece = self.decoder.delta(&mut decode)?;
            text.push_str(&piece);
            if !piece.ends_with(marker) {
                text.push_str(marker);
            }
            let offset = text.len() - marker.len();
            text.push_str(&self.decoder.delta(&mut decode)?);
            (text, Some(offset))
        } else {
            self.decoder.tokens.push(token);
            (self.decoder.delta(&mut decode)?, None)
        };

        let content = self.parser.push(&text, control_offset);
        self.decoder.compact();
        self.allows_eos = self.parser.allows_eos();
        Ok(content)
    }

    pub(crate) fn started(&self) -> bool {
        self.parser.started
    }

    pub(crate) fn in_content(&self) -> bool {
        self.parser.phase == Phase::Content
    }

    pub(crate) fn allows_eos(&self) -> bool {
        self.allows_eos
    }
}
