//! End-to-end GPU verification and latency measurement for D2 (`dense = "mxfp8"` on J, wo, head) + L1 (SIMT decode).
//!
//! `INKLING2_MODEL_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test --release -p nagaya-mk-inkling2-sm121
//!  --features cuda --test cuda_dense_mxfp8 -- --ignored --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod engine_support;
mod latency_support;

use std::time::{Duration, Instant};

use nagaya_abi::Engine;
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::repack::DenseFormat;
use nagaya_mk_inkling2_sm121::spec::{self, Config};

use engine_support::{model_dir, open, segment, watchdog};

fn logits_f32(out: &nagaya_abi::PassOut) -> Vec<f32> {
    out.outputs[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap()
}

#[test]
#[ignore = "a measurement of speed in a release build: run it with --release --ignored"]
fn d2_mxfp8_dense_is_coherent_and_faster_at_short_and_long_context() {
    let Some(dir) = model_dir("cuda_dense_mxfp8") else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(600), "cuda_dense_mxfp8");

    let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).expect("tokenizer");
    let prompt_ids = tok.encode("The capital of France is").expect("encode");
    let cfg = Config {
        model_dir: dir.clone(),
        slots: vec![131_072],
        max_block: spec::DEFAULT_MAX_BLOCK,
        extra_runs: spec::DEFAULT_EXTRA_RUNS,
        cache: CacheFormat::E4m3,
        dense: DenseFormat::Mxfp8,
        taps: false,
        drafter: None,
        mode: None,
        template: None,
    };
    let t_open = Instant::now();
    let mut engine = open(cfg);
    eprintln!(
        "cuda_dense_mxfp8: open {:.2} s, weights {:.2} GB",
        t_open.elapsed().as_secs_f64(),
        engine.weights_bytes() as f64 / 1e9
    );

    let seg = segment(0, 0, &prompt_ids, vec![(prompt_ids.len() - 1) as u64], Some(3));
    let out = engine.pass(&[seg], &[]).expect("prefill pass");
    let logits = logits_f32(&out);
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    let first = argmax(&logits);
    eprintln!(
        "cuda_dense_mxfp8: prompt top1={first} (logit {:.3})",
        logits[first as usize]
    );
    assert_eq!(first, 152717, "expected token 152717 (' Paris'), got {first}");

    // 16 greedy decode steps at short context, measuring median decode time.
    let mut cur = first;
    let mut generated = vec![first];
    let mut times_ms = Vec::new();
    for pos in (prompt_ids.len() as u64..).take(16) {
        let t0 = Instant::now();
        let seg = segment(0, pos, &[cur], vec![pos], Some(3));
        let step = engine.pass(&[seg], &[]).expect("decode step");
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let step_logits = logits_f32(&step);
        assert!(step_logits.iter().all(|v| v.is_finite()), "non-finite decode logits");
        cur = argmax(&step_logits);
        generated.push(cur);
    }
    times_ms.sort_by(f64::total_cmp);
    let med = times_ms[times_ms.len() / 2];
    eprintln!(
        "cuda_dense_mxfp8: short decode median {:.2} ms ({:.1} tok/s), min {:.2} ms, tokens={generated:?}",
        med,
        1000.0 / med,
        times_ms[0]
    );
    assert!(med < 23.0, "expected MXFP8 short decode < 23 ms, got {med:.2} ms");

    // Measure 1-row decode at 32K, 65K, 131K (3 cycles) with E4m3 + MXFP8 + L1 SIMT!
    let fill = latency_support::Fill::new(CacheFormat::E4m3, 131_000);
    for depth in [32_768usize, 65_536, 131_000] {
        latency_support::fill_slot(
            &mut engine,
            &fill,
            CacheFormat::E4m3,
            131_072,
            spec::DEFAULT_EXTRA_RUNS,
            depth,
            3,
        );
        // Warm-up + 5 timed decode steps.
        let mut step_ms = Vec::new();
        for i in 0..6u64 {
            let at = depth as u64 + i;
            let t0 = Instant::now();
            let seg = segment(0, at, &[152717], vec![at], Some(3));
            let step = engine.pass(&[seg], &[]).expect("depth decode");
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let l = logits_f32(&step);
            assert!(l.iter().all(|v| v.is_finite()), "non-finite logits at depth {depth}");
            if i > 0 {
                step_ms.push(dt);
            }
        }
        step_ms.sort_by(f64::total_cmp);
        let m = step_ms[step_ms.len() / 2];
        eprintln!(
            "cuda_dense_mxfp8: E4m3+MXFP8+L1 depth={depth:6} cycles=3 rows=1: median {m:.2} ms ({:.1} tok/s)",
            1000.0 / m
        );
    }
}
