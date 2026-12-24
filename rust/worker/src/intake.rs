//! The front end's input, as every first-stage rank applies it.
//!
//! The driver (the rank that polls the front end) decides what only one rank
//! may decide, such as which requests still wait for their grammar, and
//! sends its TP peers the front end's own frames with those [`Decisions`].
//! Every rank then applies the same input in the same iteration, which keeps
//! their engine cores alike.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use bytes::Bytes;
use gllm_disagg::coordinator::Events;
use gllm_protocol::stage::{self, Command};
use serde::{Deserialize, Serialize};

use crate::link::Message;

/// How long a request may wait for its grammar before the log says so.
const SLOW_GRAMMAR: Duration = Duration::from_secs(30);

/// The driver's decisions about one iteration's input.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct Decisions {
    /// Requests answered with an error, new ones or ones held earlier.
    pub refused: Vec<u64>,
    /// New requests that wait for their grammar.
    pub held: Vec<u64>,
    /// Requests held earlier whose grammar is compiled.
    pub ready: Vec<u64>,
    pub command: Option<Command>,
    pub log: Option<bool>,
    /// What the encoder-disaggregation control plane decided.
    pub events: Option<Events>,
}

/// One iteration's input as a rank receives it.
#[derive(Debug, Default, PartialEq)]
pub struct Input {
    pub decisions: Decisions,
    /// The front end's messages, undecoded.
    pub frames: Vec<Bytes>,
    /// Media-arena bytes by offset, for a peer on another node.
    pub media: Vec<(usize, Bytes)>,
}

impl Input {
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty() && self.decisions == Decisions::default()
    }

    /// The driver's message to its peers. They wait for exactly one per
    /// iteration, so an iteration without input sends one empty part.
    pub fn pack(&self) -> Message {
        if self.is_empty() {
            return vec![Bytes::new()];
        }
        let offsets: Vec<usize> = self.media.iter().map(|&(offset, _)| offset).collect();
        let mut parts = vec![Bytes::from(stage::encode(&(&self.decisions, offsets)))];
        parts.extend(self.frames.iter().cloned());
        parts.extend(self.media.iter().map(|(_, data)| data.clone()));
        parts
    }

    pub fn unpack(msg: Message) -> Result<Self, String> {
        let mut parts = msg.into_iter();
        let header = parts.next().ok_or("a fan-out message without parts")?;
        if header.is_empty() {
            return Ok(Self::default());
        }
        let (decisions, offsets): (Decisions, Vec<usize>) = stage::decode(&header)?;
        let mut frames: Vec<Bytes> = parts.collect();
        let at = frames.len().checked_sub(offsets.len()).ok_or("a fan-out message lacks media parts")?;
        let media = offsets.into_iter().zip(frames.split_off(at)).collect();
        Ok(Self { decisions, frames, media })
    }
}

/// Whether a request's grammar can be used.
#[derive(Debug, Clone, PartialEq)]
pub enum Grammar {
    Compiling,
    Ready,
    /// The constraint is invalid.
    Refused(String),
}

struct Held<R> {
    seq_id: u64,
    request: R,
    since: Instant,
}

/// Requests held back until their grammar is compiled.
///
/// A constraint can take seconds to compile. Its request waits here
/// meanwhile, so the others keep running, and a bad one is answered with an
/// error instead of failing inside the sampler.
pub struct Waiting<R> {
    held: Vec<Held<R>>,
}

/// What [`Waiting::apply`] leaves for the engine core.
#[derive(Debug, PartialEq)]
pub struct Applied<R> {
    /// In admission order: requests held earlier, then new ones.
    pub admitted: Vec<R>,
    /// Held requests their client aborted; the core never saw them.
    pub aborted: Vec<u64>,
}

impl<R> Default for Waiting<R> {
    fn default() -> Self {
        Self { held: Vec::new() }
    }
}

impl<R> Waiting<R> {
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// Driver only: decide which requests, held or `new`, still wait.
    /// `grammar` tells how far a request's is (`None`: it has no
    /// constraint). Returns the error of each refused request, and the
    /// requests that have been waiting for long.
    #[allow(clippy::type_complexity)]
    pub fn decide<E>(
        &mut self,
        now: Instant,
        new: &[(u64, R)],
        mut grammar: impl FnMut(&R) -> Result<Option<Grammar>, E>,
        out: &mut Decisions,
    ) -> Result<(Vec<(u64, String)>, Vec<u64>), E> {
        let (mut errors, mut slow) = (Vec::new(), Vec::new());
        for h in &mut self.held {
            match grammar(&h.request)? {
                None | Some(Grammar::Ready) => out.ready.push(h.seq_id),
                Some(Grammar::Refused(why)) => errors.push((h.seq_id, why)),
                Some(Grammar::Compiling) if now.duration_since(h.since) > SLOW_GRAMMAR => {
                    slow.push(h.seq_id);
                    h.since = now;
                }
                Some(Grammar::Compiling) => {}
            }
        }
        for (seq_id, request) in new {
            match grammar(request)? {
                None | Some(Grammar::Ready) => {}
                Some(Grammar::Refused(why)) => errors.push((*seq_id, why)),
                Some(Grammar::Compiling) => out.held.push(*seq_id),
            }
        }
        out.refused.extend(errors.iter().map(|(seq_id, _)| *seq_id));
        Ok((errors, slow))
    }

    /// Every rank: apply the driver's decisions to the `new` requests, and
    /// take the aborts of held ones out of `aborts`.
    pub fn apply(
        &mut self,
        now: Instant,
        decisions: &Decisions,
        new: Vec<(u64, R)>,
        aborts: &mut Vec<u64>,
    ) -> Applied<R> {
        let mut admitted: Vec<R> = decisions.ready.iter().filter_map(|&seq_id| self.take(seq_id)).collect();
        for &seq_id in &decisions.refused {
            self.take(seq_id);
        }
        for (seq_id, request) in new {
            if decisions.refused.contains(&seq_id) {
                continue;
            }
            if decisions.held.contains(&seq_id) {
                self.held.push(Held { seq_id, request, since: now });
            } else {
                admitted.push(request);
            }
        }
        let aborted = aborts.extract_if(.., |seq_id| self.take(*seq_id).is_some()).collect();
        Applied { admitted, aborted }
    }

    fn take(&mut self, seq_id: u64) -> Option<R> {
        let at = self.held.iter().position(|h| h.seq_id == seq_id)?;
        Some(self.held.remove(at).request)
    }
}

/// Requests of a rank that wait for the encoder-disaggregation control plane.
pub type Pending<R> = HashMap<u64, R>;

#[cfg(test)]
mod tests {
    use super::*;

    /// A first-stage rank over plain ids. A request's grammar is looked up
    /// in `grammars` (absent: no constraint).
    #[derive(Default)]
    struct Rank {
        waiting: Waiting<u64>,
        admitted: Vec<u64>,
        aborted: Vec<u64>,
        answered: Vec<u64>,
    }

    impl Rank {
        fn apply(&mut self, input: &Input, new: &[u64], aborts: &[u64]) {
            let mut aborts = aborts.to_vec();
            let new = new.iter().map(|&s| (s, s)).collect();
            let applied = self.waiting.apply(Instant::now(), &input.decisions, new, &mut aborts);
            self.admitted.extend(applied.admitted);
            self.answered.extend(applied.aborted);
            self.aborted.extend(aborts);
        }

        fn held(&self) -> Vec<u64> {
            self.waiting.held.iter().map(|h| h.seq_id).collect()
        }
    }

    /// One iteration of a driver and its peer; the refusals' errors.
    fn step(
        ranks: &mut [Rank; 2],
        grammars: &HashMap<u64, Grammar>,
        new: &[u64],
        aborts: &[u64],
    ) -> Vec<(u64, String)> {
        let mut input = Input::default();
        let pairs: Vec<(u64, u64)> = new.iter().map(|&s| (s, s)).collect();
        let (errors, _) = ranks[0]
            .waiting
            .decide(Instant::now(), &pairs, |s| Ok::<_, ()>(grammars.get(s).cloned()), &mut input.decisions)
            .unwrap();
        let received = Input::unpack(input.pack()).unwrap();
        assert_eq!(received, input);
        ranks[0].apply(&input, new, aborts);
        ranks[1].apply(&received, new, aborts);
        assert_eq!(ranks[0].admitted, ranks[1].admitted);
        assert_eq!(ranks[0].aborted, ranks[1].aborted);
        assert_eq!(ranks[0].held(), ranks[1].held());
        errors
    }

    #[test]
    fn other_requests_run_while_a_grammar_compiles() {
        let mut ranks = [Rank::default(), Rank::default()];
        let mut grammars = HashMap::from([(1, Grammar::Compiling)]);
        step(&mut ranks, &grammars, &[1, 2], &[]);
        step(&mut ranks, &grammars, &[3], &[]);
        assert_eq!((&ranks[1].admitted, ranks[1].held()), (&vec![2, 3], vec![1]));
        // Compiled: admitted ahead of what arrives with it. A constraint
        // seen before does not wait.
        grammars.insert(1, Grammar::Ready);
        grammars.insert(4, Grammar::Ready);
        step(&mut ranks, &grammars, &[4, 5], &[]);
        assert_eq!(ranks[1].admitted, [2, 3, 1, 4, 5]);
        assert!(ranks[1].waiting.is_empty());
    }

    #[test]
    fn bad_constraints_are_refused_at_once_or_later() {
        let mut ranks = [Rank::default(), Rank::default()];
        let bad = Grammar::Refused("bad schema".into());
        let mut grammars = HashMap::from([(1, bad.clone()), (2, Grammar::Compiling)]);
        assert_eq!(step(&mut ranks, &grammars, &[1, 2, 3], &[]), [(1, "bad schema".to_owned())]);
        grammars.insert(2, bad);
        assert_eq!(step(&mut ranks, &grammars, &[], &[]), [(2, "bad schema".to_owned())]);
        assert_eq!(ranks[1].admitted, [3]);
        assert!(ranks[1].waiting.is_empty());
    }

    #[test]
    fn an_abort_of_a_held_request_is_answered_here() {
        let mut ranks = [Rank::default(), Rank::default()];
        let mut grammars = HashMap::from([(1, Grammar::Compiling), (2, Grammar::Compiling)]);
        step(&mut ranks, &grammars, &[1], &[]);
        // 2 is aborted in the iteration it arrives in; the core knows 9.
        step(&mut ranks, &grammars, &[2], &[1, 9, 2]);
        assert_eq!((&ranks[0].answered, &ranks[0].aborted), (&vec![1, 2], &vec![9]));
        grammars.insert(1, Grammar::Ready);
        step(&mut ranks, &grammars, &[], &[]);
        assert!(ranks[0].admitted.is_empty());
    }

    #[test]
    fn a_long_wait_is_reported_again_only_after_another() {
        let start = Instant::now();
        let mut waiting = Waiting { held: vec![Held { seq_id: 1, request: (), since: start }] };
        let mut slow = |at: Duration| {
            let compiling = |_: &()| Ok::<_, ()>(Some(Grammar::Compiling));
            waiting.decide(start + at, &[], compiling, &mut Decisions::default()).unwrap().1
        };
        assert!(slow(SLOW_GRAMMAR).is_empty());
        assert_eq!(slow(SLOW_GRAMMAR + Duration::from_secs(1)), [1]);
        assert!(slow(SLOW_GRAMMAR + Duration::from_secs(2)).is_empty());
    }

    #[test]
    fn the_fan_out_carries_frames_and_media() {
        assert_eq!(Input::default().pack(), [Bytes::new()]);
        let input = Input {
            decisions: Decisions {
                refused: vec![8],
                command: Some(Command::StartProfile("/tmp/trace_session_1".into())),
                log: Some(true),
                events: Some(Events { dropped: vec![9], ..Default::default() }),
                ..Default::default()
            },
            frames: vec![Bytes::from_static(b"one"), Bytes::from_static(b"two")],
            media: vec![(256, Bytes::from_static(b"pixels"))],
        };
        assert_eq!(Input::unpack(input.pack()).unwrap(), input);
        // Decisions alone are sent too.
        let alone = Input { frames: vec![], media: vec![], ..input };
        assert_eq!(Input::unpack(alone.pack()).unwrap(), alone);
        assert!(Input::unpack(vec![Bytes::from(stage::encode(&(Decisions::default(), vec![0usize])))]).is_err());
    }
}
