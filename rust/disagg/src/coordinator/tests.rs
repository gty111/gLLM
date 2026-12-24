use serde_bytes::ByteBuf;
use serde_json::json;

use gllm_protocol::mrope;

use super::*;
use crate::wire::JobMessage;

const IMG: i64 = 9;
/// The cache id of an item whose digest is all ones.
const PAD: i64 = (1 << 30) | 0x0101_0101;

fn coord(overlap: bool, timeout: Duration) -> Coordinator {
    let cfg = Settings {
        lm_id: "lm".into(),
        processor_config_hash: "h".into(),
        image_token_id: IMG,
        video_token_id: 10,
        max_mm_pages: 8,
        rows_per_page: 4,
        page_stride: 4096,
        overlap,
        redispatch_timeout: timeout,
        max_attempts: 2,
        mrope: None,
    };
    let ranks = Ranks {
        agent_names: vec!["lm-tp0".into()],
        metas: vec![vec![1]],
        regions: vec![Region { agent_name: "lm-tp0".into(), base_addr: 1 << 40, length: 1 << 20, dev_id: 0 }],
    };
    let mut c = Coordinator::new(cfg, ranks, "tcp://lm:1".into());
    c.add_encoder("enc0".into(), "agent0".into());
    c
}

fn meta(seq_id: u64, item_idx: u32, num_tokens: u64) -> MmItemMeta {
    MmItemMeta {
        seq_id,
        item_idx,
        modality: "image".into(),
        num_tokens,
        feat_dim: 8,
        grid_thw: vec![1, 2, 2],
        content_hash: ByteBuf::from(vec![item_idx as u8 + 1; 32]),
        second_per_grid_ts: None,
        token_ids: vec![IMG as u32; num_tokens as usize],
        error: None,
    }
}

/// The job-channel messages sent, decoded, per encoder.
fn sent(c: &mut Coordinator) -> Vec<(String, JobMessage)> {
    std::mem::take(&mut c.outbox)
        .into_iter()
        .map(|(e, m)| (e, rmp_serde::from_slice::<JobMessage>(&m).unwrap()))
        .collect()
}

fn poll(c: &mut Coordinator, metas: Vec<MmItemMeta>, notifs: &[&str], opened: &[(u64, u32, u64)]) -> Events {
    let notifs: Vec<Vec<u8>> = notifs.iter().map(|n| n.as_bytes().to_vec()).collect();
    c.poll(metas, &notifs, opened, 0)
}

/// Submit seq 1 (`[1, IMG, 2]`, one image) and bring it to a claimed,
/// gated item; returns the gate.
fn claimed(c: &mut Coordinator, num_tokens: u64) -> (u64, u32, u64) {
    c.submit(1, vec![1, IMG, 2], vec![("image".into(), "data:x".into())], Budget::UNLIMITED);
    poll(c, vec![], &[], &[]);
    let jobs = sent(c);
    assert!(matches!(&jobs[..], [(e, JobMessage::Job(j))] if e == "enc0" && j.key() == (1, 0) && j.content == "data:x"));
    let ev = poll(c, vec![meta(1, 0, num_tokens)], &[], &[]);
    let n = num_tokens.div_ceil(4) as usize;
    assert_eq!(ev.allocs, vec![(1, 0, media_key(&[1; 32]), n)]);
    let gates = c.on_pages(&ev.allocs, vec![Some((false, (0..n as u64).collect()))]);
    assert_eq!(gates.len(), 1);
    gates[0]
}

fn with_mrope(mut c: Coordinator) -> Coordinator {
    c.cfg.mrope = Some(MropeSpec {
        image_token_id: IMG as u32,
        video_token_id: 10,
        spatial_merge_size: 1,
        tokens_per_second: 1.0,
        per_frame_video: false,
    });
    c
}

#[test]
fn admission_carries_the_rotary_table() {
    let mut c = with_mrope(coord(true, Duration::from_secs(20)));
    let gate = claimed(&mut c, 4);
    let ev = poll(&mut c, vec![], &[], &[gate]);
    // `[1, IMG x 4, 2]` with one 2x2 image at token 1: the text after it
    // resumes at position 3, two below its index.
    let want = mrope::segments(&[1, 9, 9, 9, 9, 2], &[[1, 2, 2]], &[], c.cfg.mrope.as_ref().unwrap()).unwrap();
    assert_eq!(want, Mrope { table: vec![1, 1, 2, 2, 0], delta: -2 });
    assert_eq!(ev.admits.len(), 1);
    assert_eq!(ev.admits[0].mrope, Some(want));
}

#[test]
fn a_bad_grid_refuses_the_request() {
    let mut c = with_mrope(coord(true, Duration::from_secs(20)));
    c.submit(1, vec![1, IMG, 2], vec![("image".into(), "data:x".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    sent(&mut c);
    let mut m = meta(1, 0, 4);
    m.grid_thw = vec![2, 2];
    let ev = poll(&mut c, vec![m], &[], &[]);
    let gates = c.on_pages(&ev.allocs, vec![Some((false, vec![0]))]);
    let ev = poll(&mut c, vec![], &[], &gates);
    assert!(ev.admits.is_empty());
    assert!(matches!(&ev.dropped[..], [(1, why)] if why.code == "internal_error" && why.message.contains("not [t, h, w]")));
    assert!(c.pending.is_empty());
}

#[test]
fn item_flows_from_job_to_admission() {
    let mut c = coord(false, Duration::from_secs(20));
    let gate = claimed(&mut c, 6);
    // The pages go to the encoder only once the gate passed.
    poll(&mut c, vec![], &[], &[]);
    assert!(sent(&mut c).is_empty());
    let ev = poll(&mut c, vec![], &[], &[gate]);
    assert!(ev.admits.is_empty());
    assert_eq!(sent(&mut c), vec![("enc0".into(), JobMessage::Target { key: (1, 0), pages: vec![0, 1] })]);
    // Admitted once every row landed (overlap off).
    let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
    assert_eq!(
        ev.admits,
        vec![Admit {
            seq_id: 1,
            token_ids: vec![1, IMG, IMG, IMG, IMG, IMG, IMG, 2],
            hash_token_ids: vec![1, PAD, PAD, PAD, PAD, PAD, PAD, 2],
            output_len: u64::MAX - 8,
            items: vec![(media_key(&[1; 32]), 6, 1, 7)],
            placeholders: ((1..7).collect(), vec![0; 6], (0..6).collect()),
            spans: vec![(1, 7)],
            mrope: None,
        }]
    );
    assert_eq!(ev.emb_ready, vec![(1, 0, 0, 6, true)]);
    let ev = poll(&mut c, vec![], &[], &[]);
    assert_eq!(ev.unpins, vec![(1, 0, true)]);
    assert!(c.writing.is_empty() && c.pending.is_empty() && c.done.contains_key(&1));
    c.forget(1);
    assert!(c.seqs.is_empty());
}

#[test]
fn partial_rows_stream_after_an_early_admission() {
    let mut c = coord(true, Duration::from_secs(20));
    let gate = claimed(&mut c, 8);
    let ev = poll(&mut c, vec![], &["embp:1:0:3"], &[gate]);
    assert_eq!(ev.admits.len(), 1);
    assert_eq!(ev.emb_ready, vec![(1, 0, 0, 3, false)]);
    assert!(poll(&mut c, vec![], &["embp:1:0:3"], &[]).emb_ready.is_empty());
    let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
    assert_eq!(ev.emb_ready, vec![(1, 0, 3, 8, true)]);
    assert!(poll(&mut c, vec![], &["emb:1:0", "bogus", "emb:1"], &[]).emb_ready.is_empty());
}

#[test]
fn stale_gate_is_ignored() {
    let mut c = coord(false, Duration::from_secs(20));
    let (seq, idx, claim) = claimed(&mut c, 4);
    poll(&mut c, vec![], &[], &[(seq, idx, claim + 1)]);
    assert!(sent(&mut c).is_empty());
}

#[test]
fn cached_item_needs_no_write() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    sent(&mut c);
    let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    assert!(c.on_pages(&ev.allocs, vec![Some((true, vec![5]))]).is_empty());
    assert_eq!(sent(&mut c), vec![("enc0".into(), JobMessage::Cancel((1, 0)))]);
    let ev = poll(&mut c, vec![], &[], &[]);
    assert_eq!(ev.admits.len(), 1);
    assert_eq!(ev.emb_ready, vec![(1, 0, 0, 4, true)]);
}

#[test]
fn failed_claim_is_retried() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    assert!(c.on_pages(&ev.allocs, vec![None]).is_empty());
    assert_eq!(poll(&mut c, vec![], &[], &[]).allocs, ev.allocs);
}

#[test]
fn aborted_request_unpins_once_no_encoder_writes() {
    let mut c = coord(false, Duration::from_millis(50));
    let gate = claimed(&mut c, 4);
    poll(&mut c, vec![], &[], &[gate]);
    c.abort(&[1]);
    // The encoder may still be writing: pinned until it is done...
    assert!(poll(&mut c, vec![], &[], &[]).unpins.is_empty());
    let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
    assert_eq!(ev.unpins, vec![(1, 0, true)]);
    assert!(ev.admits.is_empty() && c.seqs.is_empty());
    // ...or until it timed out.
    sent(&mut c);
    let gate = claimed(&mut c, 4);
    poll(&mut c, vec![], &[], &[gate]);
    c.abort(&[1]);
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(poll(&mut c, vec![], &[], &[]).unpins, vec![(1, 0, false)]);
    assert!(c.seqs.is_empty());
}

#[test]
fn unadmitted_request_keeps_its_claims() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![IMG, IMG], vec![("image".into(), "a".into()), ("image".into(), "b".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    c.on_pages(&ev.allocs, vec![Some((true, vec![3]))]);
    // Item 0 is in, item 1 has no meta: nothing is unpinned.
    assert!(poll(&mut c, vec![], &[], &[]).unpins.is_empty());
}

#[test]
fn refetch_encodes_an_item_again() {
    let mut c = coord(false, Duration::from_secs(20));
    let gate = claimed(&mut c, 4);
    poll(&mut c, vec![], &[], &[gate]);
    poll(&mut c, vec![], &["emb:1:0"], &[]);
    poll(&mut c, vec![], &[], &[]);
    sent(&mut c);
    c.refetch(&[(1, 0)]);
    let msgs = sent(&mut c);
    assert_eq!(msgs[0], ("enc0".into(), JobMessage::Cancel((1, 0))));
    assert!(matches!(&msgs[1], (_, JobMessage::Job(j)) if j.key() == (1, 0)));
    let ev = poll(&mut c, vec![], &[], &[]);
    assert_eq!(ev.allocs.len(), 1);
    let gate = c.on_pages(&ev.allocs, vec![Some((false, vec![7]))])[0];
    poll(&mut c, vec![], &[], &[gate]);
    let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
    assert!(ev.admits.is_empty());
    assert_eq!(ev.emb_ready, vec![(1, 0, 0, 4, true)]);
    c.refetch(&[(2, 0)]);
}

#[test]
fn watchdog_moves_items_and_gives_up() {
    let mut c = coord(false, Duration::from_secs(20));
    c.add_encoder("enc1".into(), "agent1".into());
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    assert_eq!(sent(&mut c)[0].0, "enc0");
    // An encoder that gives up: the item moves to the other one.
    poll(&mut c, vec![], &["embf:1:0"], &[]);
    let msgs = sent(&mut c);
    assert!(matches!(&msgs[0], (e, JobMessage::Job(_)) if e == "enc1"));
    assert_eq!(msgs[1], ("enc0".into(), JobMessage::Cancel((1, 0))));
    // Out of attempts: dropped before admission.
    let ev = poll(&mut c, vec![], &["embf:1:0"], &[]);
    assert_eq!(ev.dropped.iter().map(|(id, why)| (*id, why.code)).collect::<Vec<_>>(), vec![(1, "internal_error")]);
    assert!(c.pending.is_empty() && c.seqs.is_empty());
}

#[test]
fn departed_encoder_orphans_its_items() {
    let mut c = coord(false, Duration::from_secs(20));
    c.add_encoder("enc1".into(), "agent1".into());
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    sent(&mut c);
    assert_eq!(c.remove_encoder("enc0", false).as_deref(), Some("agent0"));
    poll(&mut c, vec![], &[], &[]);
    assert!(matches!(&sent(&mut c)[..], [(e, JobMessage::Job(_))] if e == "enc1"));
}

#[test]
fn requests_wait_for_an_encoder_and_queue_room() {
    let mut c = coord(false, Duration::from_secs(20));
    c.remove_encoder("enc0", true);
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    assert!(c.outbox.is_empty());
    // Aborted while queued: never dispatched.
    c.abort(&[1]);
    c.add_encoder("enc0".into(), "agent0".into());
    poll(&mut c, vec![], &[], &[]);
    assert!(c.outbox.is_empty() && c.seqs.is_empty());
    let many: Vec<(String, String)> = (0..MAX_INFLIGHT_ITEMS).map(|i| ("image".into(), i.to_string())).collect();
    c.submit(2, vec![IMG; MAX_INFLIGHT_ITEMS], many, Budget::UNLIMITED);
    c.submit(3, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    assert_eq!(sent(&mut c).len(), MAX_INFLIGHT_ITEMS);
    assert_eq!(c.admission.len(), 1);
}

#[test]
fn early_meta_waits_for_its_request() {
    let mut c = coord(false, Duration::from_secs(20));
    c.remove_encoder("enc0", true);
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    c.add_encoder("enc0".into(), "agent0".into());
    assert_eq!(poll(&mut c, vec![], &[], &[]).allocs.len(), 1);
}

#[test]
fn oversized_item_drops_its_request() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    let ev = poll(&mut c, vec![meta(1, 0, 33)], &[], &[]);
    assert_eq!(ev.dropped.iter().map(|(id, why)| (*id, why.code)).collect::<Vec<_>>(), vec![(1, "invalid_request")]);
    assert!(ev.allocs.is_empty() && c.seqs.is_empty());
}

#[test]
fn prompt_over_the_context_window_is_refused_before_encoding() {
    let mut c = coord(false, Duration::from_secs(20));
    let skeleton = vec![1, IMG, IMG, 2];
    let items = vec![("image".into(), "a".into()), ("image".into(), "b".into())];
    // Expanded: 2 text + 4 + 3 rows = 9 tokens; 9 + 2 output > 10.
    c.submit(1, skeleton, items, Budget { max_len: 10, requested: Some(2) });
    poll(&mut c, vec![], &[], &[]);
    sent(&mut c);
    // One meta in: the length is not known yet.
    let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    assert!(ev.dropped.is_empty() && ev.allocs.len() == 1);
    let ev = poll(&mut c, vec![meta(1, 1, 3)], &[], &[]);
    let [(1, why)] = &ev.dropped[..] else { panic!("refused: {ev:?}") };
    assert_eq!(why.code, "invalid_request");
    assert_eq!(why.message, "Requested 9 input + 2 output tokens exceeds the model's context window (10).");
    // The encoders working on it stop.
    let msgs = sent(&mut c);
    assert!(msgs.contains(&("enc0".into(), JobMessage::Cancel((1, 0)))), "{msgs:?}");
    assert!(msgs.iter().any(|(_, m)| *m == JobMessage::Cancel((1, 1))), "{msgs:?}");
}

#[test]
fn budget_wording_matches_the_worker() {
    let fits = Budget { max_len: 10, requested: None };
    assert_eq!(fits.overflow(9), None);
    assert_eq!(
        fits.overflow(10).as_deref(),
        Some("Input length (10) leaves no output space in the model's context window (10).")
    );
    assert_eq!(Budget { max_len: 10, requested: Some(1) }.overflow(9), None);
    assert_eq!(Budget::UNLIMITED.overflow(1 << 40), None);
}

#[test]
fn item_its_encoder_cannot_take_refuses_the_request() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    let mut m = meta(1, 0, 0);
    m.error = Some("too large".into());
    let ev = poll(&mut c, vec![m], &[], &[]);
    let [(1, why)] = &ev.dropped[..] else { panic!("refused: {ev:?}") };
    assert_eq!((why.code, why.message.as_str()), ("invalid_request", "too large"));
    assert!(c.seqs.is_empty());
}

#[test]
fn video_expands_as_its_encoder_did() {
    // Two temporal groups, each behind a timestamp (7, 8) and inside its
    // own vision start/end (5, 6); the skeleton keeps the outer pair.
    const VID: i64 = 10;
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![1, 5, VID, 6, 2], vec![("video".into(), "v".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    sent(&mut c);
    let v = VID as u32;
    let mut m = meta(1, 0, 4);
    m.modality = "video".into();
    m.grid_thw = vec![2, 2, 4];
    m.token_ids = vec![7, 5, v, v, 6, 8, 5, v, v];
    let ev = poll(&mut c, vec![m], &[], &[]);
    assert_eq!(ev.allocs.len(), 1);
    let gate = c.on_pages(&ev.allocs, vec![Some((false, vec![0]))])[0];
    poll(&mut c, vec![], &[], &[gate]);
    let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
    let [admit] = &ev.admits[..] else { panic!("one admission: {ev:?}") };
    assert_eq!(admit.token_ids, vec![1, 5, 7, 5, VID, VID, 6, 8, 5, VID, VID, 6, 2]);
    assert_eq!(admit.spans, vec![(2, 11)]);
    // Timestamps and markers stay text in the cache key; the frame
    // groups' placeholders are the item's rows in order.
    assert_eq!(admit.hash_token_ids, vec![1, 5, 7, 5, PAD, PAD, 6, 8, 5, PAD, PAD, 6, 2]);
    assert_eq!(admit.placeholders, (vec![4, 5, 9, 10], vec![0; 4], vec![0, 1, 2, 3]));
    assert_eq!(admit.items, vec![(media_key(&[1; 32]), 4, 4, 11)]);
}

#[test]
fn output_budget_is_the_request_or_the_rest_of_the_window() {
    assert_eq!(Budget { max_len: 10, requested: Some(3) }.output_len(6), 3);
    assert_eq!(Budget { max_len: 10, requested: None }.output_len(6), 4);
}

#[test]
fn expansion_must_hold_one_placeholder_per_row() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    let mut m = meta(1, 0, 4);
    m.token_ids.pop();
    let ev = poll(&mut c, vec![m], &[], &[]);
    assert_eq!(ev.dropped.iter().map(|(id, why)| (*id, why.code)).collect::<Vec<_>>(), vec![(1, "internal_error")]);
    assert!(ev.allocs.is_empty() && c.seqs.is_empty());
}

#[test]
fn skeleton_item_skew_is_never_admitted() {
    let mut c = coord(false, Duration::from_secs(20));
    c.submit(1, vec![1, 2], vec![("image".into(), "a".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    let gate = c.on_pages(&ev.allocs, vec![Some((false, vec![0]))])[0];
    poll(&mut c, vec![], &["emb:1:0"], &[gate]);
    assert!(poll(&mut c, vec![], &[], &[]).admits.is_empty());
}

#[test]
fn failed_admission_releases_the_request() {
    let mut c = coord(false, Duration::from_secs(20));
    let gate = claimed(&mut c, 4);
    poll(&mut c, vec![], &[], &[gate]);
    assert_eq!(poll(&mut c, vec![], &["emb:1:0"], &[]).admits.len(), 1);
    c.admit_failed(1);
    assert_eq!(poll(&mut c, vec![], &[], &[]).unpins, vec![(1, 0, true)]);
    assert!(c.seqs.is_empty() && c.done.is_empty());
}

#[test]
fn reused_seq_id_does_not_touch_an_aborted_writer() {
    let mut c = coord(false, Duration::from_secs(20));
    let gate = claimed(&mut c, 4);
    poll(&mut c, vec![], &[], &[gate]);
    c.abort(&[1]);
    // The id comes back for a new request while the old write is on.
    c.submit(1, vec![IMG], vec![("image".into(), "b".into())], Budget::UNLIMITED);
    poll(&mut c, vec![], &[], &[]);
    assert_eq!(c.seqs.len(), 2);
    let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
    assert_eq!(ev.allocs.len(), 1);
}

#[test]
fn accept_checks_the_processor_config() {
    let c = coord(false, Duration::from_secs(20));
    let payload = |hash: &str| {
        json!({"nixl_meta_b64": "AQI=", "zmq_addr": "tcp://e:1", "processor_config_hash": hash})
    };
    assert_eq!(c.accept(Change::Add { identity: "x".into(), payload: payload("other") }), None);
    assert_eq!(
        c.accept(Change::Update { identity: "enc0".into(), payload: payload("h") }),
        Some(EncoderChange::Add {
            identity: "enc0".into(),
            nixl_meta: vec![1, 2],
            zmq_addr: "tcp://e:1".into(),
            reconnect: true
        })
    );
}

#[test]
fn media_key_matches_python() {
    // int.from_bytes(bytes(range(0x80, 0x8a))[:8], "big") & ((1 << 63) - 1)
    let digest: Vec<u8> = (0x80..0x8a).collect();
    assert_eq!(media_key(&digest), 0x0081_8283_8485_8687);
    assert_eq!(media_key(&[1, 2]), 0x0102);
}

#[test]
fn job_carries_the_layout() {
    let c = coord(false, Duration::from_secs(20));
    let it = Item::new(1, "image".into(), "u".into());
    let raw = c.job_bytes(3, &it);
    type Wire = (String, u64, u32, String, String, Vec<(String, u64, u64, i64)>, u64, u64, String, Vec<String>);
    let job: Wire = rmp_serde::from_slice(&raw).unwrap();
    assert_eq!(
        job,
        (
            "job".into(),
            3,
            1,
            "image".into(),
            "u".into(),
            vec![("lm-tp0".into(), 1 << 40, 1 << 20, 0)],
            4096,
            4,
            "tcp://lm:1".into(),
            vec!["lm-tp0".into()]
        )
    );
}
