//! The rules of drafts in `Limits::check`, and the drafts and the rewind of the fake (engine-abi "Drafts").
#![cfg(feature = "fake")]

use std::sync::Arc;

use nagaya_abi::fake::{FakeAlways, FakeDrafter};
use nagaya_abi::{
    Capability, CyclesLimit, DraftError, DraftLimits, Engine, Limits, OutputsWanted, Segment, SegmentInputs, State,
    WriteResult,
};

const VOCAB: usize = 64;

fn draft_limits() -> DraftLimits {
    DraftLimits {
        max_k: 7,
        cycles: Vec::new(),
        block_cost: vec![1.0, 1.17, 1.29, 1.40, 1.51, 1.6, 1.68, 1.77],
        draft_cost: 0.3,
        rows_exact: true,
    }
}

fn drafted_limits() -> Limits {
    let mut limits = FakeAlways::new().limits();
    limits.capabilities.push(Capability::Drafts);
    limits.drafts = Some(draft_limits());
    limits
}

fn refused(limits: &Limits, words: &str) {
    match limits.check() {
        Ok(()) => panic!("the limits must break a rule about {words}"),
        Err(message) => assert!(message.contains(words), "the message `{message}` must name {words}"),
    }
}

#[test]
fn the_capability_and_the_limit_come_together_and_the_table_fits_the_blocks() {
    drafted_limits().check().unwrap();
    let mut limits = drafted_limits();
    limits.capabilities.retain(|c| *c != Capability::Drafts);
    refused(&limits, "declares the capability `drafts`");
    let mut limits = drafted_limits();
    limits.drafts = None;
    refused(&limits, "gives limits().drafts");
    let mut limits = drafted_limits();
    limits.capabilities.push(Capability::Stages);
    refused(&limits, "stages declares no drafts");
    for max_k in [0, 8] {
        let mut limits = drafted_limits();
        let mut d = draft_limits();
        d.max_k = max_k;
        d.block_cost = vec![1.0; max_k as usize + 1];
        limits.drafts = Some(d);
        refused(&limits, "at most max_logit_rows");
    }
    for table in [
        vec![1.0; 7],
        vec![1.0; 9],
        vec![1.0, 1.1, 1.2, 0.0, 1.4, 1.5, 1.6, 1.7],
        {
            let mut t = vec![1.0; 8];
            t[5] = f32::NAN;
            t
        },
    ] {
        let mut limits = drafted_limits();
        limits.drafts = Some(DraftLimits {
            block_cost: table,
            ..draft_limits()
        });
        refused(&limits, "the cost table of the drafts");
    }
    for cost in [-0.1, f32::INFINITY] {
        let mut limits = drafted_limits();
        limits.drafts = Some(DraftLimits {
            draft_cost: cost,
            ..draft_limits()
        });
        refused(&limits, "the cost of a draft");
    }
}

#[test]
fn the_counts_of_cycles_of_the_drafts_need_cycles_and_fit_them() {
    let mut limits = drafted_limits();
    limits.drafts = Some(DraftLimits {
        cycles: vec![3],
        ..draft_limits()
    });
    refused(&limits, "does not declare `cycles`");
    limits.capabilities.push(Capability::Cycles);
    limits.cycles = Some(CyclesLimit {
        min: 1,
        max: 5,
        default: 3,
        start: 1,
        end: 2,
    });
    limits.check().unwrap();
    limits.drafts = Some(DraftLimits {
        cycles: vec![3, 6],
        ..draft_limits()
    });
    refused(&limits, "the drafts name 6 cycles");
}

fn segment(slot: u32, tokens: &[u32], from: u64, logits: bool) -> Segment {
    let positions: Vec<u64> = (from..from + tokens.len() as u64).collect();
    Segment {
        decode_rows: false,
        state: State::Slot(slot),
        inputs: SegmentInputs::Tokens(tokens.to_vec()),
        outputs: OutputsWanted {
            logit_rows: if logits { positions.clone() } else { Vec::new() },
        },
        positions,
        meta: Vec::new(),
        control: Vec::new(),
        layer_loop: None,
        cycles: None,
    }
}

fn drafter(seed: u64, right: u32) -> FakeDrafter {
    FakeDrafter {
        seed,
        right,
        ..FakeDrafter::new(draft_limits())
    }
}

fn engine(d: FakeDrafter) -> FakeAlways {
    FakeAlways::new().with_vocab(VOCAB).with_drafts(d)
}

fn feed(engine: &mut FakeAlways, slot: u32, tokens: &[u32]) {
    let from = engine.slots().unwrap().slot_high(slot);
    engine.pass(&[segment(slot, tokens, from, false)], &[]).unwrap();
}

/// Every part of a slot: the fixed state, the cells and the ring, as their bytes.
fn parts(engine: &mut FakeAlways, slot: u32) -> Vec<Vec<u8>> {
    let state = State::Slot(slot);
    let high = engine.slots().unwrap().slot_high(slot);
    let parts = engine.parts().unwrap();
    let mut fixed = vec![0; 16];
    parts.part_read(state, 0, &mut fixed).unwrap();
    let mut cells = vec![0; high as usize * 8];
    parts.part_read(state, 1, &mut cells).unwrap();
    let ring_rows = high.min(4) as usize;
    let mut ring = vec![0; ring_rows * 8];
    parts.part_read(state, 2, &mut ring).unwrap();
    vec![fixed, cells, ring, high.to_le_bytes().to_vec()]
}

#[test]
fn the_fake_declares_its_drafts_and_gives_max_k_drafts_and_confidences() {
    let mut e = engine(drafter(5, 128));
    let limits = e.limits();
    limits.check().unwrap();
    assert!(limits.capabilities.contains(&Capability::Drafts));
    assert_eq!(limits.drafts, Some(draft_limits()));
    feed(&mut e, 1, &[3, 4, 5]);
    let out = e.drafts().unwrap().draft(State::Slot(1), 9).unwrap();
    assert_eq!((out.tokens.len(), out.confidence.len()), (7, 7));
    assert!(out.tokens.iter().all(|t| (*t as usize) < VOCAB));
    assert!(out.confidence.iter().all(|c| (0.0..=1.0).contains(c)));
    // The drafts are a function of the slot's tokens, the anchor and the seed, and change no part.
    let before = parts(&mut e, 1);
    let again = e.drafts().unwrap().draft(State::Slot(1), 9).unwrap();
    assert_eq!(out, again);
    assert_eq!(parts(&mut e, 1), before);
    let mut other = engine(drafter(5, 128));
    feed(&mut other, 1, &[3, 4, 5]);
    assert_eq!(other.drafts().unwrap().draft(State::Slot(1), 9).unwrap(), out);
    // An engine with no drafter has none.
    assert!(FakeAlways::new().with_vocab(VOCAB).drafts().is_none());
}

#[test]
fn right_drafts_follow_the_greedy_chain_or_the_truth_and_wrong_drafts_differ() {
    let mut e = engine(drafter(1, 256));
    feed(&mut e, 1, &[3, 4, 5]);
    let out = e.drafts().unwrap().draft(State::Slot(1), 9).unwrap();
    // The greedy chain: each draft is the top token of the row after the anchor and the drafts before it.
    let mut chain = engine(drafter(1, 256));
    feed(&mut chain, 1, &[3, 4, 5]);
    let mut fed = vec![9];
    for (i, draft) in out.tokens.iter().enumerate() {
        let from = 3 + i as u64;
        let pass = chain.pass(&[segment(1, &fed[i..], from, true)], &[]).unwrap();
        let row = pass.outputs.iter().find(|o| o.name == "logits").unwrap();
        let values: Vec<f32> = row
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let top = (0..VOCAB).fold(0, |best, t| if values[t] > values[best] { t } else { best });
        assert_eq!(*draft as usize, top, "draft {i} is the greedy token");
        fed.push(*draft);
    }
    // With a truth, a right draft is the truth's token at its position.
    let truth: Arc<dyn Fn(u32, u64) -> Option<u32> + Send + Sync> = Arc::new(|_, position| Some(position as u32 % 7));
    let mut told = engine(FakeDrafter {
        truth: Some(truth),
        ..drafter(1, 256)
    });
    feed(&mut told, 1, &[3, 4, 5]);
    let out = told.drafts().unwrap().draft(State::Slot(1), 9).unwrap();
    assert_eq!(out.tokens, (4..11).map(|p| p % 7).collect::<Vec<u32>>());
    // A draft that the pattern makes wrong is never the truth's token.
    let mut wrong = engine(FakeDrafter {
        truth: Some(Arc::new(|_, position| Some(position as u32 % 7))),
        wrong_at: Some(2),
        ..drafter(1, 256)
    });
    feed(&mut wrong, 1, &[3, 4, 5]);
    let out = wrong.drafts().unwrap().draft(State::Slot(1), 9).unwrap();
    assert_ne!(out.tokens[2], 6);
    assert_eq!(out.tokens[..2], [4, 5]);
    // A rate of 0 gives no right draft.
    let mut none = engine(FakeDrafter {
        truth: Some(Arc::new(|_, position| Some(position as u32 % 7))),
        ..drafter(1, 0)
    });
    feed(&mut none, 1, &[3, 4, 5]);
    let out = none.drafts().unwrap().draft(State::Slot(1), 9).unwrap();
    assert!(out.tokens.iter().zip(4..11).all(|(t, p)| *t != p % 7));
}

#[test]
fn a_draft_with_a_bad_anchor_or_slot_is_refused() {
    let mut e = engine(drafter(1, 128));
    feed(&mut e, 1, &[3]);
    let d = e.drafts().unwrap();
    assert!(matches!(d.draft(State::Slot(1), VOCAB as u32), Err(DraftError::Refused(m)) if m.contains("vocabulary")));
    assert!(matches!(d.draft(State::Slot(99), 1), Err(DraftError::Refused(m)) if m.contains("slot")));
}

#[test]
fn a_rewind_after_a_verify_pass_leaves_the_parts_of_a_plain_feed_of_the_kept_tokens() {
    let prefix = [3, 4, 5, 6, 7];
    let block = [9, 10, 11, 12, 13, 14, 15, 16];
    for kept in 1..=block.len() {
        let mut e = engine(drafter(1, 128));
        feed(&mut e, 1, &prefix);
        let n = prefix.len() as u64;
        e.pass(&[segment(1, &block, n, true)], &[]).unwrap();
        assert_eq!(
            e.drafts().unwrap().rewind(State::Slot(1), n + kept as u64),
            WriteResult::Ok
        );
        let mut plain = engine(drafter(1, 128));
        feed(&mut plain, 1, &prefix);
        for token in &block[..kept] {
            feed(&mut plain, 1, &[*token]);
        }
        assert_eq!(parts(&mut e, 1), parts(&mut plain, 1), "kept {kept}");
        // The slot goes on as the plain one does.
        feed(&mut e, 1, &[20, 21]);
        feed(&mut plain, 1, &[20, 21]);
        assert_eq!(parts(&mut e, 1), parts(&mut plain, 1), "kept {kept}, then fed");
    }
}

#[test]
fn a_rewind_out_of_its_bound_is_refused_and_changes_nothing() {
    let mut e = engine(drafter(1, 128));
    let slot = State::Slot(1);
    // No pass since the clear.
    assert_eq!(e.drafts().unwrap().rewind(slot, 0), WriteResult::Refused);
    feed(&mut e, 1, &[3, 4, 5]);
    e.pass(&[segment(1, &[6, 7, 8], 3, true)], &[]).unwrap();
    let before = parts(&mut e, 1);
    for n in [2, 7] {
        assert_eq!(e.drafts().unwrap().rewind(slot, n), WriteResult::Refused, "to {n}");
        assert_eq!(parts(&mut e, 1), before, "to {n}");
    }
    assert_eq!(e.drafts().unwrap().rewind(State::Slot(99), 4), WriteResult::Refused);
    // A write to the slot ends the reach of the rewind, as a restore does.
    let mut fixed = vec![0; 16];
    e.parts().unwrap().part_read(slot, 0, &mut fixed).unwrap();
    assert_eq!(e.parts().unwrap().part_write(slot, 0, &fixed), WriteResult::Ok);
    assert_eq!(e.drafts().unwrap().rewind(slot, 4), WriteResult::Refused);
    // A seal too: it changes the state in place.
    feed(&mut e, 1, &[1, 2]);
    e.seal().unwrap().seal(slot).unwrap();
    // The pass took the count from 6 to 8, so 7 is inside it.
    assert_eq!(e.slots().unwrap().slot_high(1), 8);
    assert_eq!(e.drafts().unwrap().rewind(slot, 7), WriteResult::Refused);
    // A clear too.
    feed(&mut e, 1, &[1, 2]);
    assert_eq!(e.slots().unwrap().slot_clear(1), WriteResult::Ok);
    assert_eq!(e.drafts().unwrap().rewind(slot, 0), WriteResult::Refused);
    // A rewind to the count is in bound and changes nothing.
    feed(&mut e, 1, &[1, 2]);
    let before = parts(&mut e, 1);
    assert_eq!(e.drafts().unwrap().rewind(slot, 2), WriteResult::Ok);
    assert_eq!(parts(&mut e, 1), before);
}

fn decode_order(slot: u32, tokens: &[u32], from: u64) -> Segment {
    Segment {
        decode_rows: true,
        ..segment(slot, tokens, from, true)
    }
}

/// `Segment::decode_rows` (engine-abi "Drafts"): only an engine whose drafts declare `rows_exact` honors it, for a
/// verify pass of 1 to `max_k + 1` rows; another engine refuses it and changes nothing.
#[test]
fn decode_rows_need_rows_exact_and_a_verify_pass_of_at_most_max_k_plus_1_rows() {
    let rows: Vec<u32> = (1..=8).collect();
    let exact = drafted_limits();
    exact.check_segment_decode_rows(&[decode_order(0, &rows, 0)]).unwrap();
    exact
        .check_segment_decode_rows(&[decode_order(0, &rows[..1], 0)])
        .unwrap();
    // A plain segment needs nothing.
    let plain = FakeAlways::new().limits();
    plain.check_segment_decode_rows(&[segment(0, &rows, 0, true)]).unwrap();
    let too_many: Vec<u32> = (1..=9).collect();
    let message = exact
        .check_segment_decode_rows(&[decode_order(0, &too_many, 0)])
        .unwrap_err();
    assert!(message.contains("9 rows") && message.contains("1 to 8"), "{message}");
    let message = plain
        .check_segment_decode_rows(&[segment(0, &[1], 0, true), decode_order(1, &rows, 0)])
        .unwrap_err();
    assert!(
        message.contains("segment 1") && message.contains("rows_exact"),
        "{message}"
    );
    let mut inexact = drafted_limits();
    inexact.drafts.as_mut().unwrap().rows_exact = false;
    let message = inexact
        .check_segment_decode_rows(&[decode_order(0, &rows, 0)])
        .unwrap_err();
    assert!(message.contains("rows_exact"), "{message}");
}

/// The fake honors decode rows when its drafts declare `rows_exact` (its rows are those of a decode step already), and
/// refuses them otherwise, with no change of the slot.
#[test]
fn the_fake_honors_decode_rows_only_with_rows_exact() {
    let mut e = engine(drafter(1, 128));
    feed(&mut e, 1, &[3, 4]);
    let flagged = e.pass(&[decode_order(1, &[5, 6, 7], 2)], &[]).unwrap();
    let mut twin = engine(drafter(1, 128));
    feed(&mut twin, 1, &[3, 4]);
    let plain = twin.pass(&[segment(1, &[5, 6, 7], 2, true)], &[]).unwrap();
    assert_eq!(flagged.outputs, plain.outputs);
    assert_eq!(parts(&mut e, 1), parts(&mut twin, 1));

    let mut limits = draft_limits();
    limits.rows_exact = false;
    let mut inexact = FakeAlways::new().with_vocab(VOCAB).with_drafts(FakeDrafter {
        seed: 1,
        right: 128,
        ..FakeDrafter::new(limits)
    });
    feed(&mut inexact, 1, &[3, 4]);
    let before = parts(&mut inexact, 1);
    let error = inexact.pass(&[decode_order(1, &[5, 6, 7], 2)], &[]).unwrap_err();
    assert!(error.message.contains("rows_exact"), "{}", error.message);
    assert_eq!(parts(&mut inexact, 1), before);
    let mut none = FakeAlways::new().with_vocab(VOCAB);
    let error = none.pass(&[decode_order(1, &[5], 0)], &[]).unwrap_err();
    assert!(error.message.contains("rows_exact"), "{}", error.message);
}
