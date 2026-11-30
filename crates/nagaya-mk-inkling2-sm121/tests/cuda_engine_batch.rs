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

use nagaya_abi::{Engine, PassErrorKind, PassStatus, Segment, Slots, State, Tap, WriteResult};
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
    // Slot 0 is empty: a conv state that a restore wrote with no count must not reach its row at position 0. The batch
    // zeroes it, so the row gives the bits of its twin, a fresh slot (as `cuda_engine_state` checks for a block).
    let junk: Vec<u8> = (0..3 * 6656)
        .flat_map(|i| (((i % 13) as f32) * 0.5 - 3.0).to_le_bytes())
        .collect();
    let conv = 2; // The part `conv.00`.
    assert_eq!(
        engine.parts().unwrap().part_write(State::Slot(0), conv, &junk),
        WriteResult::Ok
    );

    step(
        &mut engine,
        &chat,
        &mut at,
        &[2, 0, 3],
        "3 rows, one at position 0 over a written conv state",
    );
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

    // A failure after the zero of the conv states and before the launch poisons every slot of the batch, and no other.
    engine.fail_next_batch_for_test();
    let error = engine
        .pass(&[decode(&chat, 3, at[3]), decode(&chat, 1, at[1])], &[])
        .unwrap_err();
    assert_eq!(error.kind, PassErrorKind::Ran(PassStatus::Poison), "{}", error.message);
    for s in 0..2 * TWINS {
        let result = engine.pass(&[decode(&chat, s, at[s as usize])], &[]);
        let poisoned = matches!(&result, Err(e) if e.message.contains("is poisoned"));
        assert_eq!(poisoned, [1, 2, 3].contains(&s), "slot {s}: {result:?}");
    }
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

/// The greedy token of a row of logits: the first id of the highest value.
fn argmax(bits: &[u32]) -> u32 {
    let mut best = 0usize;
    for (i, b) in bits.iter().enumerate() {
        if f32::from_bits(*b) > f32::from_bits(bits[best]) {
            best = i;
        }
    }
    best as u32
}

/// Concurrent decode through the engine: 2 to 4 slots decode greedily at once, one batch for each step, and the slots
/// join the batch one after another, so the set of rows changes. Each slot's tokens and its last logits equal the same
/// request run alone. The reduced form runs 4 slots; `NAGAYA_FULL_MATRIX=1` runs 2, 3 and 4.
#[test]
fn slots_that_decode_at_once_give_the_tokens_of_each_request_alone() {
    let Some(dir) = model_dir("cuda_engine_batch") else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(1800), "the concurrent decode gate of the engine");
    let chat = chat_ids();
    let full = std::env::var("NAGAYA_FULL_MATRIX").is_ok_and(|v| v == "1");
    let counts: &[usize] = if full { &[2, 3, 4] } else { &[4] };
    const STEPS: usize = 12;
    let prompts = [5usize, 17, 40, 100];
    for &n in counts {
        let mut engine = open(config(&dir, &[SEQ; 8], CacheFormat::E4m3));
        // The prompts: slot `s` takes a prompt of its own length, and gives the logits of its last row.
        let mut next = [0u32; 8];
        let mut at = [0u64; 8];
        for s in 0..2 * n {
            let len = prompts[s % n];
            let ids = ids_of(&chat, s % n, 0, len);
            let out = engine
                .pass(&[segment(s as u32, 0, &ids, vec![len as u64 - 1], None)], &[])
                .unwrap();
            next[s] = argmax(&logit_bits(&out)[0]);
            at[s] = len as u64;
        }
        // Slots 0 to n-1 decode at once. Slot `s` joins at step `s`, and each runs STEPS steps.
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut last: Vec<Vec<u32>> = vec![Vec::new(); n];
        for t in 0..STEPS + n {
            let live: Vec<usize> = (0..n).filter(|s| *s <= t && tokens[*s].len() < STEPS).collect();
            if live.is_empty() {
                continue;
            }
            let segments: Vec<Segment> = live
                .iter()
                .map(|s| segment(*s as u32, at[*s], &[next[*s]], vec![at[*s]], None))
                .collect();
            let out = engine
                .pass(&segments, &[])
                .unwrap_or_else(|e| panic!("{n} slots, step {t}: {}", e.message));
            for (row, s) in logit_bits(&out).into_iter().zip(&live) {
                tokens[*s].push(next[*s]);
                next[*s] = argmax(&row);
                at[*s] += 1;
                last[*s] = row;
            }
        }
        // The same requests alone, one slot at a time, on the twins n to 2n-1.
        for s in 0..n {
            let twin = s + n;
            let mut alone = Vec::new();
            let mut row = Vec::new();
            for _ in 0..STEPS {
                alone.push(next[twin]);
                let out = engine
                    .pass(
                        &[segment(twin as u32, at[twin], &[next[twin]], vec![at[twin]], None)],
                        &[],
                    )
                    .unwrap();
                row = logit_bits(&out).remove(0);
                next[twin] = argmax(&row);
                at[twin] += 1;
            }
            assert_eq!(
                tokens[s], alone,
                "{n} slots: the tokens of slot {s} differ from the request alone"
            );
            assert_eq!(
                last[s], row,
                "{n} slots: the last logits of slot {s} differ from the request alone"
            );
        }
        eprintln!(
            "{n} slots that decode at once give the tokens of each request alone: {:?}",
            tokens
        );
    }
}

/// 8 rows, the most that `max_segments` declares, at each count of cycles: each segment gives the bits of its twin. The
/// reduced form runs 3 cycles; `NAGAYA_FULL_MATRIX=1` runs 1, 3 and 5.
#[test]
fn eight_rows_through_the_engine_give_the_bits_of_each_row_alone_at_each_count_of_cycles() {
    let Some(dir) = model_dir("cuda_engine_batch") else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(1800), "the 8-row gate of the engine");
    let chat = chat_ids();
    let full = std::env::var("NAGAYA_FULL_MATRIX").is_ok_and(|v| v == "1");
    let counts: &[u8] = if full { &[1, 3, 5] } else { &[3] };
    for &cycles in counts {
        let mut cfg = config(&dir, &[SEQ; 16], CacheFormat::E4m3);
        cfg.extra_runs = nagaya_mk_inkling2_sm121::spec::MAX_EXTRA_RUNS;
        let mut engine = open(cfg);
        assert_eq!(engine.limits().max_segments, 8);
        // Slots 0 to 7 take the batch, and slot s + 8 is the twin of slot s. The prefixes differ, and slot 0 is empty.
        let mut at = [0u64; 16];
        for s in 0..16u32 {
            let n = [0usize, 1, 2, 3, 5, 17, 40, 100][(s % 8) as usize];
            if n > 0 {
                let ids = ids_of(&chat, (s % 8) as usize, 0, n);
                engine.pass(&[segment(s, 0, &ids, vec![], Some(cycles))], &[]).unwrap();
            }
            at[s as usize] = n as u64;
        }
        let row = |s: u32, at: u64| {
            let id = ids_of(&chat, (s % 8) as usize, at as usize, 1);
            segment(s, at, &id, vec![at], Some(cycles))
        };
        for step in 0..2 {
            let order = [7u32, 2, 4, 0, 6, 1, 5, 3];
            let segments: Vec<Segment> = order.iter().map(|s| row(*s, at[*s as usize])).collect();
            let got = engine
                .pass(&segments, &[])
                .unwrap_or_else(|e| panic!("{cycles} cycles, step {step}: {}", e.message));
            let got = logit_bits(&got);
            for (i, s) in order.iter().enumerate() {
                let twin = s + 8;
                let want = engine.pass(&[row(twin, at[twin as usize])], &[]).unwrap();
                assert_eq!(
                    got[i],
                    logit_bits(&want)[0],
                    "{cycles} cycles, step {step}: segment {i} (slot {s}) differs from its step alone"
                );
                at[*s as usize] += 1;
                at[twin as usize] += 1;
            }
        }
        eprintln!("8 rows through the engine at {cycles} cycles give the bits of each row alone");
    }
}
