//! Conformance suite gate (spec 8.3) for `nagaya-mk-embeddinggemma2-cpu`.

mod common;

use nagaya_conformance::run_all;
use nagaya_mk_embeddinggemma2_cpu::{Config, EmbeddingGemma2CpuEngine};

#[test]
fn conformance_suite_passes_on_cpu() {
    if common::absent() {
        return;
    }
    let suite = run_all(&mut || {
        EmbeddingGemma2CpuEngine::open_unchecked(
            Config {
                model_dir: common::model_dir(),
            },
            2,
        )
        .expect("open EmbeddingGemma 2 CPU engine")
    });
    println!("{suite}");
    assert!(suite.passed(), "{suite}");
    let names: Vec<&str> = suite.not_applicable().map(|gate| gate.name).collect();
    assert_eq!(
        names,
        vec![
            "park_and_restore",
            "seal_only_at_boundaries",
            "quantum_isolation",
            "quantum_same_boundaries",
            "quantum_resume_fit",
            "segments_exact_bits",
            "stage_path_bits",
            "feed_rule_bits",
            "decode_rows_alone_bits",
            "drafts_rewind_bits"
        ],
        "{suite}"
    );
}
