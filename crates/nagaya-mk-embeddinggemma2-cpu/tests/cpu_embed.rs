//! Behavioral, determinism, ISA-consistency, canary, and timing tests for `nagaya-mk-embeddinggemma2-cpu`.

mod common;

use nagaya_abi::{Embedding, Engine, PassErrorKind};
use nagaya_mk_embeddinggemma2_cpu::canary::{self, Refusal};
use nagaya_mk_embeddinggemma2_cpu::isa::{self, Level};
use nagaya_mk_embeddinggemma2_cpu::kernels;
use nagaya_mk_embeddinggemma2_cpu::spec::{MAX_TOKENS, VOCAB};
use nagaya_mk_embeddinggemma2_cpu::{Config, EmbeddingGemma2CpuEngine, OpenFailure, plan};

fn ids(n: usize, seed: u32) -> Vec<u32> {
    let mut out = vec![2u32];
    out.extend((0..n - 2).map(|i| 1000 + (i as u32 * 7919 + seed * 104_729) % 200_000));
    out.push(1);
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn canary_verify_accepts_match_and_refuses_missing_or_mismatch() {
    let table = [("blake3:abc", "sha256:111")];
    assert!(canary::verify(&table, "cpu", "blake3:abc", "sha256:111").is_ok());
    assert!(matches!(
        canary::verify(&table, "cpu", "blake3:missing", "sha256:111"),
        Err(Refusal::NoRecord { .. })
    ));
    assert!(matches!(
        canary::verify(&table, "cpu", "blake3:abc", "sha256:222"),
        Err(Refusal::Mismatch { .. })
    ));
}

#[test]
fn dot_and_linear_match_scalar_across_all_isa_levels() {
    let din = 515; // exercises both 8-wide body and non-zero tail
    let dout = 19;
    let n = 7;
    let x: Vec<f32> = (0..n * din).map(|i| ((i as f32 * 0.37).sin()) * 0.5).collect();
    let w_u16: Vec<u16> = (0..dout * din)
        .map(|i| ((((i as f32 * 0.19).cos()) * 0.25).to_bits() >> 16) as u16)
        .collect();
    let mut expected = vec![0.0f32; n * dout];
    for r in 0..n {
        for o in 0..dout {
            expected[r * dout + o] = kernels::dot_bf16(&x[r * din..][..din], &w_u16[o * din..][..din]);
        }
    }
    let exp_bits = bits(&expected);
    for lvl in Level::ALL {
        if lvl > isa::detected() {
            continue;
        }
        let mut y = vec![0.0f32; n * dout];
        isa::with_level(lvl, || {
            kernels::linear_bf16(&x, &w_u16, &mut y, n, dout, din, 1);
        });
        assert_eq!(bits(&y), exp_bits, "linear_bf16 mismatch at ISA level {}", lvl.name());
    }
}

#[test]
fn biattn_window_boundary_includes_exactly_window_distance() {
    let n = 10;
    let head_dim = 16;
    let q = vec![0.0f32; n * head_dim];
    let k = vec![0.0f32; n * head_dim];
    let mut v = vec![0.0f32; n * head_dim];
    for s in 0..n {
        v[s * head_dim] = s as f32;
    }
    let mut out_w2 = vec![0.0f32; n * head_dim];
    kernels::biattn(&q, &k, &v, &mut out_w2, n, 1, 1, head_dim, 2, 1.0, 1);
    // Uniform scores: for t = 4 and window = 2, keys s in {2,3,4,5,6} (inclusive |t - s| <= 2) average to 4.0.
    // For t = 0, keys {0,1,2} average to 1.0. For t = 9, keys {7,8,9} average to 8.0.
    assert_eq!(out_w2[0], 1.0, "t=0 should attend to s in 0..=2");
    assert_eq!(out_w2[4 * head_dim], 4.0, "t=4 should attend to s in 2..=6");
    assert_eq!(out_w2[9 * head_dim], 8.0, "t=9 should attend to s in 7..=9");
}

#[test]
fn threads_1_and_4_give_bit_identical_vectors_and_canary_passes() {
    if common::absent() {
        return;
    }
    let cfg = Config {
        model_dir: common::model_dir(),
    };
    let mut e1 = EmbeddingGemma2CpuEngine::open_unchecked(cfg.clone(), 1).expect("open 1 thread");
    let mut e4 = EmbeddingGemma2CpuEngine::open_unchecked(cfg.clone(), 4).expect("open 4 threads");

    let short = ids(19, 1);
    let long = ids(600, 2);
    assert_eq!(bits(&e1.embed(&short).unwrap()), bits(&e4.embed(&short).unwrap()));
    assert_eq!(bits(&e1.embed(&long).unwrap()), bits(&e4.embed(&long).unwrap()));
    // Call independence: running `long` must not perturb a subsequent `short` call.
    assert_eq!(bits(&e4.embed(&short).unwrap()), bits(&e1.embed(&short).unwrap()));

    // `limits()` after open must match `plan()` exactly.
    assert_eq!(e4.limits(), plan(&cfg, 4).unwrap());

    // Measure canary hash on both thread counts and print record line if missing or mismatched.
    let h1 = e1.measure_canary().expect("canary 1 thread");
    let h4 = e4.measure_canary().expect("canary 4 threads");
    assert_eq!(h1, h4, "canary hash differed across thread counts");
    println!("canary record: (\"{}\", \"{h4}\")", e4.checkpoint_digest());

    match EmbeddingGemma2CpuEngine::open(cfg, 2) {
        Ok(engine) => {
            assert_eq!(engine.identity().canary_hash, h4);
        }
        Err(OpenFailure::Canary(r)) => {
            panic!("{r}");
        }
        Err(OpenFailure::Other(m)) => panic!("unexpected open failure: {m}"),
    }
}

#[test]
fn bad_inputs_and_pass_are_refused_without_changing_state() {
    if common::absent() {
        return;
    }
    let mut engine = EmbeddingGemma2CpuEngine::open_unchecked(
        Config {
            model_dir: common::model_dir(),
        },
        2,
    )
    .expect("open CPU engine");

    let good = engine.embed(&ids(9, 3)).unwrap();
    for (what, bad) in [
        ("empty", Vec::new()),
        ("max_tokens + 1", ids(MAX_TOKENS + 1, 4)),
        ("id >= vocab", vec![2, VOCAB as u32, 1]),
    ] {
        let err = engine.embed(&bad).expect_err(what);
        assert_eq!(err.kind, PassErrorKind::Refused, "{what}");
        assert!(err.message.starts_with("nothing ran"), "{what}: {}", err.message);
        assert_eq!(engine.last_error(), Some(err.message));
    }
    assert_eq!(bits(&engine.embed(&ids(9, 3)).unwrap()), bits(&good));
    assert!(engine.pass(&[], &[]).is_err(), "embedding engine must refuse pass()");
}

#[test]
fn timings_19_512_2048() {
    if common::absent() {
        return;
    }
    let threads = 4u32;
    let mut engine = EmbeddingGemma2CpuEngine::open_unchecked(
        Config {
            model_dir: common::model_dir(),
        },
        threads,
    )
    .expect("open CPU engine");
    for n in [19usize, 512, MAX_TOKENS] {
        let input = ids(n, 5);
        let warm_start = std::time::Instant::now();
        let _ = engine.embed(&input).unwrap();
        let first_ms = warm_start.elapsed().as_secs_f64() * 1000.0;
        let start = std::time::Instant::now();
        let _ = engine.embed(&input).unwrap();
        let second_ms = start.elapsed().as_secs_f64() * 1000.0;
        println!("{n:5} tokens ({threads} threads): first {first_ms:.1} ms, second {second_ms:.1} ms");
    }
}
