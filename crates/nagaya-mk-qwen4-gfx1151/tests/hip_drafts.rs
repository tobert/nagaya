//! GPU conformance, bit-exact speculative decoding equivalence, and cost calibration for Qwen4 MTP (`spec 6.14`).
//!
//! Needs `--features hip`, `QWEN4_MODEL_DIR`, and exclusive access to `gfx1151` (`nagaya.service` stopped).
//! Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use std::sync::OnceLock;
use std::time::Instant;

use nagaya_abi::{Engine, OutputsWanted, Segment, SegmentInputs, State, WriteResult};
use nagaya_conformance::run_all;
use nagaya_mk_qwen4_gfx1151::spec::{DRAFT_MAX_K, MAX_VERIFY_ROWS, VOCAB};
use nagaya_mk_qwen4_gfx1151::{CanaryCheck, Hold, Qwen4Engine, Qwen4Paths, SlotClass, hold_with_mtp, open_with_mtp};

/// Compact two-class slot pool (`2 × 4096 + 2 × 8192`) matching `hip_conformance.rs`.
const MTP_CLASSES: [SlotClass; 2] = [
    SlotClass {
        count: 2,
        capacity: 4096,
    },
    SlotClass {
        count: 2,
        capacity: 8192,
    },
];

static HOLD: OnceLock<Hold> = OnceLock::new();

fn open_mtp() -> Qwen4Engine {
    let paths = Qwen4Paths::from_env().expect("QWEN4_MODEL_DIR");
    HOLD.get_or_init(|| {
        hold_with_mtp(&paths, &MTP_CLASSES, true, CanaryCheck::Measure).expect("hold Qwen4 + MTP weights")
    });
    open_with_mtp(&paths, &MTP_CLASSES, true, CanaryCheck::Measure).expect("open Qwen4 + MTP engine")
}

fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "non-finite logit at {i}");
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn plain_seg(slot: u32, start: u64, tokens: &[u32], want_logits: bool) -> Segment {
    let last = start + tokens.len() as u64 - 1;
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(slot),
        inputs: SegmentInputs::Tokens(tokens.to_vec()),
        positions: (start..start + tokens.len() as u64).collect(),
        meta: Vec::new(),
        outputs: OutputsWanted {
            logit_rows: if want_logits { vec![last] } else { Vec::new() },
        },
        layer_loop: None,
        cycles: None,
    }
}

fn verify_seg(slot: u32, start: u64, tokens: &[u32]) -> Segment {
    let positions: Vec<u64> = (start..start + tokens.len() as u64).collect();
    Segment {
        decode_rows: true,
        control: Vec::new(),
        state: State::Slot(slot),
        inputs: SegmentInputs::Tokens(tokens.to_vec()),
        positions: positions.clone(),
        meta: Vec::new(),
        outputs: OutputsWanted { logit_rows: positions },
        layer_loop: None,
        cycles: None,
    }
}

/// Deterministic xorshift64* PRNG for greedy + temperature sampling equivalence checks.
struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let bits = x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn sample_softmax(logits: &[f32], temp: f64, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        return argmax(logits);
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum = 0.0f64;
    let mut probs = Vec::with_capacity(logits.len());
    for &v in logits {
        let p = ((f64::from(v) - max_v) / temp).exp();
        probs.push(p);
        sum += p;
    }
    let u = rng.next_f64() * sum;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= u {
            return i as u32;
        }
    }
    (logits.len() - 1) as u32
}

#[test]
fn mtp_conformance_suite_passes_drafts_rewind_bits() {
    if Qwen4Paths::from_env().is_err() {
        if std::env::var("NAGAYA_REQUIRE_MODELS").as_deref() == Ok("1") {
            panic!("NAGAYA_REQUIRE_MODELS=1 but QWEN4_MODEL_DIR is unset");
        }
        return;
    }
    let suite = run_all(&mut open_mtp);
    eprintln!("{suite}");
    assert!(suite.passed(), "{suite}");
    assert_eq!(suite.failures().count(), 0, "{suite}");
    let not_applicable: Vec<&str> = suite.not_applicable().map(|gate| gate.name).collect();
    assert_eq!(
        not_applicable,
        vec!["stage_path_bits", "feed_rule_bits", "decode_rows_alone_bits"]
    );
}

#[test]
fn mtp_drafted_generation_matches_undrafted_and_measures_costs() {
    if Qwen4Paths::from_env().is_err() {
        if std::env::var("NAGAYA_REQUIRE_MODELS").as_deref() == Ok("1") {
            panic!("NAGAYA_REQUIRE_MODELS=1 but QWEN4_MODEL_DIR is unset");
        }
        return;
    }

    let mut engine = open_mtp();
    // Chat prompt: `<|im_start|>user\nWrite a short Rust function to compute Fibonacci numbers iteratively.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n`
    let prompt: Vec<u32> = vec![
        248045, 846, 198, 7985, 264, 2750, 14899, 718, 311, 10862, 62145, 5109, 86862, 13, 248046, 198, 248045, 74455,
        198, 248068, 198, 248069, 198,
    ];
    // `QWEN4_DRAFT_BENCH_STEPS` sets a longer generation for a steadier acceptance figure (default 64).
    let steps = std::env::var("QWEN4_DRAFT_BENCH_STEPS")
        .ok()
        .map(|v| v.parse::<usize>().expect("QWEN4_DRAFT_BENCH_STEPS: want a token count"))
        .unwrap_or(64);
    assert!(steps >= 2, "QWEN4_DRAFT_BENCH_STEPS: want at least 2 tokens");
    // `QWEN4_DRAFT_BENCH_SEED` sets the sampling seed, for acceptance figures over more than one sampled text.
    let seed = std::env::var("QWEN4_DRAFT_BENCH_SEED")
        .ok()
        .map(|v| {
            v.parse::<u64>()
                .expect("QWEN4_DRAFT_BENCH_SEED: want an unsigned integer")
        })
        .unwrap_or(0x1234_5678_9abc_def0);

    // 1. Greedy (T = 0.0) and sampled (T = 0.7) exact token equivalence.
    for (label, temp) in [("greedy", 0.0f64), ("temp=0.7", 0.7f64)] {
        assert_eq!(engine.slots().unwrap().slot_clear(0), WriteResult::Ok);
        assert_eq!(engine.slots().unwrap().slot_clear(1), WriteResult::Ok);

        // Undrafted reference on slot 0.
        let mut ref_rng = Rng(seed);
        let out0 = engine
            .pass(&[plain_seg(0, 0, &prompt, true)], &[])
            .expect("prefill ref");
        let mut ref_toks = Vec::with_capacity(steps);
        let mut next_tok = sample_softmax(&decode_f32s(&out0.outputs[0].bytes), temp, &mut ref_rng);
        ref_toks.push(next_tok);
        let t_ref_start = Instant::now();
        for step in 1..steps {
            let pos0 = prompt.len() as u64 + (step - 1) as u64;
            let out = engine
                .pass(&[plain_seg(0, pos0, &[next_tok], true)], &[])
                .expect("decode ref");
            next_tok = sample_softmax(&decode_f32s(&out.outputs[0].bytes), temp, &mut ref_rng);
            ref_toks.push(next_tok);
        }
        let ref_ms = t_ref_start.elapsed().as_secs_f64() * 1000.0;
        // The token stream, to compare generations across settings (for example QWEN4_HEAD8=0 against 1).
        eprintln!("MTP [{label}] undrafted tokens: {ref_toks:?}");

        // Drafted on slot 1 using exact same PRNG sequence (since `rows_exact == true`, each accepted position draws
        // the exact same RNG sample from the exact same logit bits!).
        let mut dr_rng = Rng(seed);
        let out1 = engine
            .pass(&[plain_seg(1, 0, &prompt, true)], &[])
            .expect("prefill drafted");
        let mut dr_toks = Vec::with_capacity(steps);
        let mut anchor = sample_softmax(&decode_f32s(&out1.outputs[0].bytes), temp, &mut dr_rng);
        dr_toks.push(anchor);
        let t_dr_start = Instant::now();
        let mut pos1 = prompt.len() as u64;
        let mut total_drafts = 0usize;
        let mut total_accepted = 0usize;
        let mut verify_calls = 0usize;
        while dr_toks.len() < steps {
            let draft = engine.drafts().unwrap().draft(State::Slot(1), anchor).expect("draft");
            assert_eq!(draft.tokens.len(), DRAFT_MAX_K as usize);
            let mut block = Vec::with_capacity(MAX_VERIFY_ROWS as usize);
            block.push(anchor);
            block.extend_from_slice(&draft.tokens);
            let out = engine.pass(&[verify_seg(1, pos1, &block)], &[]).expect("verify pass");
            verify_calls += 1;
            assert_eq!(out.outputs.len(), block.len());
            let mut kept = 1usize;
            let mut next_anchor = sample_softmax(&decode_f32s(&out.outputs[0].bytes), temp, &mut dr_rng);
            dr_toks.push(next_anchor);
            total_drafts += draft.tokens.len();
            for j in 0..draft.tokens.len() {
                if dr_toks.len() >= steps {
                    break;
                }
                if next_anchor == draft.tokens[j] {
                    total_accepted += 1;
                    kept += 1;
                    next_anchor = sample_softmax(&decode_f32s(&out.outputs[j + 1].bytes), temp, &mut dr_rng);
                    dr_toks.push(next_anchor);
                } else {
                    break;
                }
            }
            let target_n = pos1 + kept as u64;
            assert_eq!(
                engine.drafts().unwrap().rewind(State::Slot(1), target_n),
                WriteResult::Ok
            );
            pos1 = target_n;
            anchor = next_anchor;
        }
        let dr_ms = t_dr_start.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            dr_toks, ref_toks,
            "MTP drafted tokens diverged from undrafted ({label})"
        );
        let accept_pct = 100.0 * total_accepted as f64 / total_drafts.max(1) as f64;
        let mean_toks_per_step = (steps - 1) as f64 / verify_calls as f64;
        let ref_tps = (steps - 1) as f64 / (ref_ms / 1000.0);
        let dr_tps = (steps - 1) as f64 / (dr_ms / 1000.0);
        eprintln!(
            "MTP [{label}]: EXACT MATCH ({steps} toks) | accept={total_accepted}/{total_drafts} ({accept_pct:.1}%), \
             tok/verify={mean_toks_per_step:.2} | undrafted={ref_tps:.2} tok/s ({ref_ms:.1} ms) vs \
             drafted={dr_tps:.2} tok/s ({dr_ms:.1} ms), speedup={:.2}x",
            dr_tps / ref_tps
        );
    }

    // 2. Cost calibration: measure 1..=4 row verify latency and `draft()` latency relative to 1-row decode.
    assert_eq!(engine.slots().unwrap().slot_clear(0), WriteResult::Ok);
    engine
        .pass(&[plain_seg(0, 0, &prompt, false)], &[])
        .expect("calibration prefill");
    let mut pos = prompt.len() as u64;
    let iters = 10usize;
    let mut row_ms = [0.0f64; MAX_VERIFY_ROWS as usize];
    for r in 1..=MAX_VERIFY_ROWS as usize {
        let block: Vec<u32> = (0..r as u32).map(|k| 100 + k).collect();
        // Warmup 1 call.
        engine.pass(&[verify_seg(0, pos, &block)], &[]).expect("warmup");
        assert_eq!(engine.drafts().unwrap().rewind(State::Slot(0), pos), WriteResult::Ok);
        let t0 = Instant::now();
        for _ in 0..iters {
            engine.pass(&[verify_seg(0, pos, &block)], &[]).expect("bench verify");
            assert_eq!(engine.drafts().unwrap().rewind(State::Slot(0), pos), WriteResult::Ok);
        }
        row_ms[r - 1] = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    }
    // Measure draft() latency.
    let _ = engine
        .drafts()
        .unwrap()
        .draft(State::Slot(0), 100)
        .expect("warmup draft");
    let t0 = Instant::now();
    for _ in 0..iters {
        let d = engine
            .drafts()
            .unwrap()
            .draft(State::Slot(0), 100)
            .expect("bench draft");
        assert!(d.tokens.iter().all(|&tok| tok < VOCAB));
    }
    let draft_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    // Measure plain 1-token decode latency (without verify rewind copy).
    let t0 = Instant::now();
    for _ in 0..iters {
        engine
            .pass(&[plain_seg(0, pos, &[100], true)], &[])
            .expect("plain decode");
        pos += 1;
    }
    let plain_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    eprintln!(
        "MTP cost calibration (avg of {iters}): plain_decode={plain_ms:.2} ms | verify_rows(1..=4)=[{:.2}, {:.2}, {:.2}, {:.2}] ms \
         | draft(K={DRAFT_MAX_K})={draft_ms:.2} ms | ratios: block_cost=[{:.3}, {:.3}, {:.3}, {:.3}], draft_cost={:.3}",
        row_ms[0],
        row_ms[1],
        row_ms[2],
        row_ms[3],
        row_ms[0] / plain_ms,
        row_ms[1] / plain_ms,
        row_ms[2] / plain_ms,
        row_ms[3] / plain_ms,
        draft_ms / plain_ms
    );
}
