//! The conformance suite of spec 8.3 on the GB10. The engine has parts, slots, coverage and a feed
//! rule, and no seal, no stages and no `segments_exact`, as the LFM3 engine has none. So the gates that apply are the
//! park, the identity, the isolation, the fit, the admission and the feed rule, and the gates of the lists below do
//! not apply.
//!
//! Each gate opens a new engine, and an open reads the whole checkpoint, so the run takes minutes.
//!
//! `the_conformance_suite_passes_on_the_gpu_with_a_drafter` runs the suite on the engine opened with the DFlash2 drafter
//! (`DFLASH2_DIR`), which declares drafts: the gate `drafts_rewind_bits` applies there, with the drafter's own drafts.
//!
//! `INKLING2_MODEL_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test -p nagaya-mk-inkling2-sm121 --features cuda
//!  --test cuda_engine_conformance -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod engine_support;

use std::time::Duration;

use std::path::PathBuf;

use nagaya_conformance::run_all;
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine;
use nagaya_mk_inkling2_sm121::spec::Config;

use engine_support::{config, model_dir, open, watchdog};

#[test]
fn the_conformance_suite_passes_on_the_gpu() {
    let Some(dir) = model_dir("cuda_engine_conformance") else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(3 * 3600), "the conformance suite");
    // Two slots, so the park and the isolation have a second state. The feed gate holds 1,536 tokens.
    let config = config(&dir, &[2048, 2048], CacheFormat::F32);
    let suite = run_all(&mut || -> Inkling2Sm121Engine { open(config.clone()) });
    println!("{suite}");
    assert!(suite.passed(), "{suite}");
    let names: Vec<&str> = suite.not_applicable().map(|gate| gate.name).collect();
    // With no drafter the engine declares no drafts (the gate of drafts came with stage d1).
    assert_eq!(
        names,
        vec![
            "seal_only_at_boundaries",
            "quantum_same_boundaries",
            "segments_exact_bits",
            "stage_path_bits",
            "drafts_rewind_bits"
        ],
        "{suite}"
    );
}

#[test]
fn the_conformance_suite_passes_on_the_gpu_with_a_drafter() {
    let Some(dir) = model_dir("cuda_engine_conformance") else {
        return;
    };
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let drafter = match std::env::var_os("DFLASH2_DIR").map(PathBuf::from) {
        Some(d) if d.join("model.safetensors").exists() => d,
        _ => {
            assert!(!require, "DFLASH2_DIR has no drafter and NAGAYA_REQUIRE_MODELS is set");
            eprintln!("the_conformance_suite_passes_on_the_gpu_with_a_drafter: skipped, DFLASH2_DIR is not set");
            return;
        }
    };
    let _guard = watchdog(Duration::from_secs(3 * 3600), "the conformance suite with a drafter");
    let config = Config {
        drafter: Some(drafter),
        ..config(&dir, &[2048, 2048], CacheFormat::F32)
    };
    let suite = run_all(&mut || -> Inkling2Sm121Engine { open(config.clone()) });
    println!("{suite}");
    assert!(suite.passed(), "{suite}");
    let names: Vec<&str> = suite.not_applicable().map(|gate| gate.name).collect();
    assert_eq!(
        names,
        vec![
            "seal_only_at_boundaries",
            "quantum_same_boundaries",
            "segments_exact_bits",
            "stage_path_bits"
        ],
        "the gate drafts_rewind_bits applies: {suite}"
    );
}
