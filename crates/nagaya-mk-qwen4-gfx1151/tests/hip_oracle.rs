//! GPU oracle accuracy, taps, device control vectors, arena memory-lock, and throughput gate for `mk-qwen4-gfx1151`.
//!
//! Needs `QWEN4_MODEL_DIR` and exclusive access to `gfx1151` (`nagaya.service` stopped). Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use std::sync::OnceLock;
use std::time::Instant;

use nagaya_abi::{Control, ControlItem, ControlOp, Engine, OutputsWanted, Segment, SegmentInputs, Slots, State, Tap};
use nagaya_mk_qwen4_gfx1151::{
    CanaryCheck, DEFAULT_SLOT_CLASSES, Hold, Qwen4Engine, Qwen4Paths, control, hold_with, open_with_classes, spec,
};

static HOLD: OnceLock<Hold> = OnceLock::new();

fn open_default() -> Qwen4Engine {
    let paths = Qwen4Paths::from_env().expect("QWEN4_MODEL_DIR");
    HOLD.get_or_init(|| hold_with(&paths, &DEFAULT_SLOT_CLASSES, CanaryCheck::Measure).expect("hold Qwen4 weights"));
    open_with_classes(&paths, &DEFAULT_SLOT_CLASSES, CanaryCheck::Measure).expect("open Qwen4 engine")
}

fn seg(slot: u32, start: u64, ids: &[u32], want_logits: bool) -> Segment {
    let mut outputs = OutputsWanted::default();
    if want_logits {
        outputs.logit_rows = vec![start + ids.len() as u64 - 1];
    }
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(slot),
        inputs: SegmentInputs::Tokens(ids.to_vec()),
        positions: (start..start + ids.len() as u64).collect(),
        meta: Vec::new(),
        outputs,
        layer_loop: None,
        cycles: None,
    }
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn logsumexp_f64(logits: &[f32]) -> f64 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = logits.iter().map(|&v| ((v as f64) - m).exp()).sum();
    m + s.ln()
}

fn argmax_id(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

#[test]
fn arena_is_locked_and_pool_readings_fit_declarations() {
    let engine = open_default();
    let scratch = engine.pass_scratch();
    let max_tok = spec::max_slot_tokens(&DEFAULT_SLOT_CLASSES);
    let declared_scratch = spec::pass_scratch_declared_bytes(max_tok);
    eprintln!(
        "pass_scratch: measured={} ({:.2} MiB), declared={} ({:.2} MiB) for max_slot_tokens={}",
        scratch,
        scratch as f64 / (1024.0 * 1024.0),
        declared_scratch,
        declared_scratch as f64 / (1024.0 * 1024.0),
        max_tok
    );
    for r in engine.pool_readings() {
        eprintln!(
            "pool class {}x{}: measured={} ({:.2} MiB), declared={} ({:.2} MiB)",
            r.class.count,
            r.class.capacity,
            r.device,
            r.device as f64 / (1024.0 * 1024.0),
            r.declared,
            r.declared as f64 / (1024.0 * 1024.0),
        );
        assert!(r.device <= r.declared);
    }

    let smaps = std::fs::read_to_string("/proc/self/smaps").expect("read /proc/self/smaps");
    let mut lines = smaps.lines();
    let mut found_kib = 0u64;
    while let Some(line) = lines.next() {
        if !line.contains("memfd:qwen4-weights") {
            continue;
        }
        let mut size = None;
        let mut locked = None;
        for field in lines.by_ref() {
            let kib = |name: &str| -> Option<u64> {
                field.strip_prefix(name)?.trim().strip_suffix("kB")?.trim().parse().ok()
            };
            if let Some(v) = kib("Size:") {
                size = Some(v);
            }
            if let Some(v) = kib("Locked:") {
                locked = Some(v);
            }
            if field.starts_with("VmFlags:") {
                break;
            }
        }
        let (size, locked) = (size.expect("Size"), locked.expect("Locked"));
        assert_eq!(locked, size, "qwen4 weight arena is not fully locked: {line}");
        found_kib += size;
    }
    let head = match engine.identity().numbers["head8"].as_str() {
        "1" => nagaya_mk_qwen4_gfx1151::HeadFormat::Int8G128,
        _ => nagaya_mk_qwen4_gfx1151::HeadFormat::Bf16,
    };
    let planned = nagaya_mk_qwen4_gfx1151::planned_arena_bytes(head);
    assert!(
        found_kib * 1024 >= planned,
        "locked qwen4 arena {found_kib} KiB < planned {planned} B"
    );
}

#[test]
fn all_five_oracle_prompts_match_reference_and_measure_throughput() {
    let mut engine = open_default();
    let fast_mm = engine.identity().numbers.get("fast_mm").cloned().unwrap_or_default();
    let fixture_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nagaya-family-qwen4/tests/fixtures/oracle.json"
    );
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path).expect("read oracle.json"))
            .expect("parse oracle.json");
    let prompts = fixture["prompts"].as_array().expect("prompts array");
    assert_eq!(prompts.len(), 5);

    // Thresholds matching `qwen38/tests/support/oracle.rs`:
    // - Exact F32 (`fast_mm=0`): strict gate <= 1e-3 on top-64 logits and logsumexp, exact argmax.
    // - Fast WMMA (`fast_mm=1`, BF16/FP16 approx): exact argmax + top-8 inside top-16 + split-batch bit invariance.
    let is_exact = fast_mm == "0";

    for p in prompts {
        let name = p["name"].as_str().unwrap();
        let ids: Vec<u32> = p["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ref_top_ids: Vec<u32> = p["top_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ref_top_logits: Vec<f32> = p["top_logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let ref_lse = p["logsumexp"].as_f64().unwrap();

        assert_eq!(engine.slot_clear(0), nagaya_abi::WriteResult::Ok);
        let t0 = Instant::now();
        let mut pos = 0usize;
        let mut last_logits = Vec::new();
        while pos < ids.len() {
            let take = (ids.len() - pos).min(spec::MAX_PASS_TOKENS as usize);
            let is_last = pos + take == ids.len();
            let out = engine
                .pass(&[seg(0, pos as u64, &ids[pos..pos + take], is_last)], &[])
                .expect("oracle pass");
            if is_last {
                assert_eq!(out.outputs.len(), 1);
                last_logits = bytes_to_f32(&out.outputs[0].bytes);
            }
            pos += take;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let got_argmax = argmax_id(&last_logits);
        let got_lse = logsumexp_f64(&last_logits);
        let max_top64_diff = ref_top_ids
            .iter()
            .zip(&ref_top_logits)
            .map(|(&id, &rv)| (last_logits[id as usize] - rv).abs())
            .fold(0.0f32, f32::max);
        let lse_diff = (got_lse - ref_lse).abs();

        // Check how many of reference top-8 appear inside engine top-16.
        let mut top16: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
        top16.select_nth_unstable_by(16, |a, b| b.1.total_cmp(&a.1));
        let top16_ids: Vec<u32> = top16[..16].iter().map(|(i, _)| *i as u32).collect();
        let top8_in_16 = ref_top_ids[..8].iter().filter(|id| top16_ids.contains(id)).count();

        // Compute KL(ref || engine) over top-64 (renormalized).
        let ref_m = ref_top_logits[0] as f64;
        let ref_e: Vec<f64> = ref_top_logits.iter().map(|&v| ((v as f64) - ref_m).exp()).collect();
        let ref_z: f64 = ref_e.iter().sum();
        let eng_vals: Vec<f64> = ref_top_ids.iter().map(|&id| last_logits[id as usize] as f64).collect();
        let eng_m = eng_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let eng_e: Vec<f64> = eng_vals.iter().map(|&v| (v - eng_m).exp()).collect();
        let eng_z: f64 = eng_e.iter().sum();
        let kl: f64 = ref_e
            .iter()
            .zip(&eng_e)
            .map(|(&pe, &qe)| {
                let p = pe / ref_z;
                let q = qe / eng_z;
                if p > 0.0 { p * (p / q).ln() } else { 0.0 }
            })
            .sum();

        eprintln!(
            "oracle[{name}] fast_mm={fast_mm} n={} prefill={:.1} tok/s ({:.1} ms) argmax={} (ref={}) top8/16={top8_in_16}/8 max_top64_diff={:.4e} kl={:.3e} lse_diff={:.4e}",
            ids.len(),
            ids.len() as f64 / elapsed_s,
            elapsed_s * 1000.0,
            got_argmax,
            ref_top_ids[0],
            max_top64_diff,
            kl,
            lse_diff
        );
        assert_eq!(
            got_argmax, ref_top_ids[0],
            "oracle[{name}] argmax mismatch: got {got_argmax} vs ref {}",
            ref_top_ids[0]
        );
        assert_eq!(
            top8_in_16, 8,
            "oracle[{name}] only {top8_in_16}/8 of ref top-8 inside engine top-16"
        );
        if is_exact {
            assert!(
                max_top64_diff <= 1e-3,
                "oracle[{name}] exact max_top64_diff {max_top64_diff} > 1e-3"
            );
            assert!(lse_diff <= 1e-3, "oracle[{name}] exact lse_diff {lse_diff} > 1e-3");
            assert!(kl <= 1e-8, "oracle[{name}] exact kl {kl} > 1e-8");
        }

        // Verify decode path (<=16 tokens) and prefill path (>16 tokens) produce bit-identical logits on `chat` (n=27).
        if name == "chat" {
            assert_eq!(engine.slot_clear(1), nagaya_abi::WriteResult::Ok);
            engine.pass(&[seg(1, 0, &ids[..16], false)], &[]).expect("chat split 1");
            let split_out = engine.pass(&[seg(1, 16, &ids[16..], true)], &[]).expect("chat split 2");
            let split_logits = bytes_to_f32(&split_out.outputs[0].bytes);
            let max_split_diff = last_logits
                .iter()
                .zip(&split_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("chat 27 vs 16+11 split max_diff={max_split_diff:.4e}");
            assert_eq!(
                last_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                split_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "chat 27-token prefill must be bit-identical to 16+11 decode-tile split!"
            );
        }
    }

    // Measure steady-state decode tok/s (batch 1 and batch 2) + 256K slot sanity (slot 2).
    assert_eq!(engine.slot_clear(0), nagaya_abi::WriteResult::Ok);
    assert_eq!(engine.slot_clear(2), nagaya_abi::WriteResult::Ok);
    let seed = [760u32, 6511, 314, 9338, 369];
    let out0 = engine.pass(&[seg(0, 0, &seed, true)], &[]).expect("seed slot 0");
    let out2 = engine.pass(&[seg(2, 0, &seed, true)], &[]).expect("seed slot 2 (256K)");
    assert_eq!(
        out0.outputs[0].bytes, out2.outputs[0].bytes,
        "32K slot and 256K slot must be bit-identical"
    );

    let mut tok0 = argmax_id(&bytes_to_f32(&out0.outputs[0].bytes));
    let mut pos0 = seed.len() as u64;
    let steps = 32usize;
    // Greedy token streams, to compare generations across settings (for example QWEN4_HEAD8=0 against 1).
    let mut toks_b1 = Vec::with_capacity(steps);
    let t_b1 = Instant::now();
    for _ in 0..steps {
        let out = engine.pass(&[seg(0, pos0, &[tok0], true)], &[]).expect("b1 decode");
        tok0 = argmax_id(&bytes_to_f32(&out.outputs[0].bytes));
        toks_b1.push(tok0);
        pos0 += 1;
    }
    let dt_b1 = t_b1.elapsed().as_secs_f64();
    eprintln!("decode batch=1 tokens: {toks_b1:?}");
    eprintln!(
        "decode batch=1 (fast_mm={fast_mm}): {:.2} tok/s ({:.2} ms/tok over {steps} steps)",
        steps as f64 / dt_b1,
        dt_b1 * 1000.0 / steps as f64
    );

    let mut tok2 = argmax_id(&bytes_to_f32(&out2.outputs[0].bytes));
    let mut toks_b2 = Vec::with_capacity(2 * steps);
    let t_b2 = Instant::now();
    for pos2 in (seed.len() as u64..).take(steps) {
        let out = engine
            .pass(&[seg(0, pos0, &[tok0], true), seg(2, pos2, &[tok2], true)], &[])
            .expect("b2 decode");
        tok0 = argmax_id(&bytes_to_f32(&out.outputs[0].bytes));
        tok2 = argmax_id(&bytes_to_f32(&out.outputs[1].bytes));
        toks_b2.push((tok0, tok2));
        pos0 += 1;
    }
    let dt_b2 = t_b2.elapsed().as_secs_f64();
    eprintln!("decode batch=2 tokens: {toks_b2:?}");
    eprintln!(
        "decode batch=2 (fast_mm={fast_mm}, 32K+256K): {:.2} total tok/s ({:.2} tok/s/stream, {:.2} ms/step)",
        (2 * steps) as f64 / dt_b2,
        steps as f64 / dt_b2,
        dt_b2 * 1000.0 / steps as f64
    );
}

#[test]
fn residual_fold_taps_and_control_ops_match_host_arithmetic_bit_exact() {
    let mut engine = open_default();
    assert_eq!(engine.slot_clear(0), nagaya_abi::WriteResult::Ok);
    assert_eq!(engine.slot_clear(1), nagaya_abi::WriteResult::Ok);

    let ids = [760u32, 6511, 314, 9338, 369];
    // 1. Plain pass vs tapped pass (residual + fold) must produce bit-identical logits.
    let plain = engine.pass(&[seg(0, 0, &ids, true)], &[]).expect("plain");
    let tapped = engine
        .pass(
            &[seg(1, 0, &ids, true)],
            &[
                Tap {
                    name: control::RESIDUAL_TAP.to_owned(),
                },
                Tap {
                    name: control::FOLD_TAP.to_owned(),
                },
            ],
        )
        .expect("tapped");
    assert_eq!(tapped.outputs.len(), 3);
    assert_eq!(
        plain.outputs[0].bytes, tapped.outputs[0].bytes,
        "taps must not alter logits"
    );
    assert_eq!(tapped.outputs[1].name, control::RESIDUAL_TAP);
    assert_eq!(tapped.outputs[1].bytes.len(), control::LAYERS * control::WIDTH * 4);
    assert_eq!(tapped.outputs[2].name, control::FOLD_TAP);
    assert_eq!(tapped.outputs[2].bytes.len(), control::FOLD_WIDTH * 4);

    let res_plain = bytes_to_f32(&tapped.outputs[1].bytes);
    assert!(res_plain.iter().all(|v| v.is_finite()));

    // 2. Write a synthetic control vector into entry 0 (nonzero at layer 39 only so layer 39 residual changes cleanly).
    let mut vec_f32 = vec![0.0f32; control::LAYERS * control::WIDTH];
    for c in 0..control::WIDTH {
        vec_f32[39 * control::WIDTH + c] = ((c % 17) as f32 - 8.0) * 0.01;
    }
    let vec_bytes: Vec<u8> = vec_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    engine.control_write(0, &vec_bytes).expect("control_write");

    let layer39_plain = &res_plain[39 * control::WIDTH..40 * control::WIDTH];
    let layer39_vec = &vec_f32[39 * control::WIDTH..40 * control::WIDTH];

    for (op, strength) in [
        (ControlOp::Add, 0.75f32),
        (ControlOp::Ablate, 0.5f32),
        (ControlOp::Clamp, 0.25f32),
    ] {
        assert_eq!(engine.slot_clear(1), nagaya_abi::WriteResult::Ok);
        let mut s = seg(1, 0, &ids, true);
        s.control = vec![ControlItem {
            index: 0,
            op,
            strength,
            layers: Some(vec![(39, strength)]),
        }];
        let out = engine
            .pass(
                &[s],
                &[Tap {
                    name: control::RESIDUAL_TAP.to_owned(),
                }],
            )
            .expect("steered pass");
        let res_steered = bytes_to_f32(&out.outputs[1].bytes);
        let got = &res_steered[39 * control::WIDTH..40 * control::WIDTH];
        let mut expected = layer39_plain.to_vec();
        let vv = control::sum_squares(layer39_vec);
        control::apply_row(op, strength, &mut expected, layer39_vec, vv);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "device k_control ({op:?}) must match host control::apply_row bit-for-bit"
        );
    }
}
