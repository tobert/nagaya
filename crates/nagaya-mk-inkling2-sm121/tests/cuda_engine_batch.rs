//! GPU gate of a batch of decode rows through the engine (`Engine::pass` with 2 to 8 segments, milestone 37 step 12).
//!
//! Slots 0 to 3 take the batches, and slot `s + 4` is the twin of slot `s`: it gets the same prefix and then each token
//! as a pass of one segment (the plain path).
//!
//! - Each segment of a batch gives the logits of its twin, bit for bit, in the order of the segments. A row at
//!   position 0 starts from conv states of zeros.
//! - A refused batch changes nothing: two rows on one slot, a segment of 2 tokens, a position that does not run on,
//!   mixed cycles, a slot past the engine, and taps. A poisoned slot refuses the whole batch and poisons no other slot.
//! - A batch of shallow rows declares no bound.
//!
//! `INKLING2_MODEL_DIR=<folder> INKLING2_GOLDEN_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_engine_batch -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod engine_support;

use std::time::Duration;

use nagaya_abi::{Engine, PassErrorKind, Segment, Slots, Tap};
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine;

use engine_support::{chat_ids, config, ids_of, logit_bits, model_dir, open, segment, watchdog};

const SEQ: usize = 1024;
const TWINS: u32 = 4;

/// The prefix of slot `s % 4`: rows at 0 (a zero of the conv state), past a block, and inside one.
const PREFIX: [usize; 4] = [0, 5, 17, 40];

/// The decode segment of slot `slot` at `at`: one token, and the logits of it.
fn decode(chat: &[u32], slot: u32, at: u64) -> Segment {
    let id = ids_of(chat, (slot % TWINS) as usize, at as usize, 1);
    segment(slot, at, &id, vec![at], None)
}

#[test]
fn a_batch_through_the_engine_gives_the_bits_of_each_row_alone_and_a_refusal_changes_nothing() {
    let Some(dir) = model_dir("cuda_engine_batch") else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(1800), "the batch gate of the engine");
    let chat = chat_ids();
    let mut engine = open(config(&dir, &[SEQ; 8], CacheFormat::E4m3));
    assert_eq!(
        engine.limits().max_segments,
        8,
        "the engine declares a batch of 8 decode rows"
    );
    let mut at = [0u64; 8];
    for s in 0..2 * TWINS {
        let n = PREFIX[(s % TWINS) as usize];
        if n > 0 {
            let ids = ids_of(&chat, (s % TWINS) as usize, 0, n);
            engine.pass(&[segment(s, 0, &ids, vec![], None)], &[]).unwrap();
        }
        at[s as usize] = n as u64;
    }

    step(&mut engine, &chat, &mut at, &[2, 0, 3], "3 rows, one at position 0");
    step(&mut engine, &chat, &mut at, &[3, 2, 1, 0], "4 rows");

    // The refusals.
    let ok = |s: u32| decode(&chat, s, at[s as usize]);
    let nine: Vec<Segment> = (0..9).map(|s| decode(&chat, s % 8, 0)).collect();
    let mut two = ok(1);
    two.inputs = nagaya_abi::SegmentInputs::Tokens(vec![5, 6]);
    two.positions = vec![at[1], at[1] + 1];
    let mut one_cycle = ok(2);
    one_cycle.cycles = Some(1);
    let cases: Vec<(Vec<Segment>, &str)> = vec![
        (vec![ok(0), ok(0)], "both on slot 0"),
        (vec![ok(0), two], "segment 1 has 2 tokens"),
        (vec![ok(0), decode(&chat, 1, at[1] + 1)], "segment 1: slot 1 holds"),
        (vec![ok(0), one_cycle], "segment 1: slot 2 holds"),
        (vec![ok(0), decode(&chat, 9, 0)], "segment 1: the engine has 8 slots"),
        (nine, "a batch has 2 to 8"),
    ];
    for (segments, words) in cases {
        let error = engine.pass(&segments, &[]).unwrap_err();
        assert_eq!(error.kind, PassErrorKind::Refused, "{words}");
        assert!(error.message.contains(words), "`{}` must name {words}", error.message);
    }
    let taps = [Tap {
        name: "residual".to_owned(),
    }];
    let error = engine.pass(&[ok(0), ok(1)], &taps).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused);
    for s in 0..2 * TWINS {
        assert_eq!(engine.slot_high(s), at[s as usize], "a refusal moved slot {s}");
    }

    // A poisoned slot refuses the batch, and the other slots stay good.
    engine.poison_for_test(2);
    let error = engine.pass(&[ok(0), ok(2)], &[]).unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Refused);
    assert!(error.message.contains("slot 2 is poisoned"), "{}", error.message);
    step(&mut engine, &chat, &mut at, &[1, 0], "2 rows beside a poisoned slot");
    let error = engine.pass(&[decode(&chat, 2, at[2])], &[]).unwrap_err();
    assert!(error.message.contains("slot 2 is poisoned"), "{}", error.message);
    eprintln!("a batch of 2, 3 and 4 rows through the engine gives the bits of each row alone");
}

/// One step of a batch on `rows`, in the order given, then the same token on each twin alone. Each segment must give
/// the logits of its twin.
fn step(engine: &mut Inkling2Sm121Engine, chat: &[u32], at: &mut [u64; 8], rows: &[u32], what: &str) {
    let segments: Vec<Segment> = rows.iter().map(|s| decode(chat, *s, at[*s as usize])).collect();
    assert_eq!(
        engine.pass_bound_ms(&segments, &[]),
        Ok(None),
        "{what}: a shallow batch is not long"
    );
    let got = engine
        .pass(&segments, &[])
        .unwrap_or_else(|e| panic!("{what}: {}", e.message));
    let got = logit_bits(&got);
    assert_eq!(got.len(), rows.len(), "{what}");
    for (i, s) in rows.iter().enumerate() {
        let twin = s + TWINS;
        let want = engine.pass(&[decode(chat, twin, at[twin as usize])], &[]).unwrap();
        assert_eq!(
            got[i],
            logit_bits(&want)[0],
            "{what}: segment {i} (slot {s} at {}) differs from its step alone",
            at[*s as usize]
        );
        at[*s as usize] += 1;
        at[twin as usize] += 1;
    }
}

