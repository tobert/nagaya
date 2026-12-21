//! Full `nagaya-conformance` gate suite on `mk-qwen4-gfx1151` (`gfx1151`).
//!
//! Needs `QWEN4_MODEL_DIR` and exclusive access to `gfx1151` (`nagaya.service` stopped). Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use std::sync::OnceLock;

use nagaya_conformance::run_all;
use nagaya_mk_qwen4_gfx1151::{CanaryCheck, Hold, Qwen4Engine, Qwen4Paths, SlotClass, hold_with, open_with_classes};

/// Compact two-class slot pool (`2 × 4096 + 2 × 8192`) so `quantum_resume_fit` and `segments_exact_bits`
/// (up to 4 concurrent segments) run fast while exercising every conformance gate cleanly.
const CONFORMANCE_CLASSES: [SlotClass; 2] = [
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

fn open_for_conformance() -> Qwen4Engine {
    let paths = Qwen4Paths::from_env().expect("QWEN4_MODEL_DIR");
    HOLD.get_or_init(|| hold_with(&paths, &CONFORMANCE_CLASSES, CanaryCheck::Measure).expect("hold Qwen4 weights"));
    open_with_classes(&paths, &CONFORMANCE_CLASSES, CanaryCheck::Measure).expect("open Qwen4 engine")
}

#[test]
fn conformance_suite_passes_all_applicable_gates() {
    let suite = run_all(&mut open_for_conformance);
    eprintln!("{suite}");
    assert!(suite.passed(), "{suite}");
    assert_eq!(suite.failures().count(), 0, "{suite}");
    let not_applicable: Vec<&str> = suite.not_applicable().map(|gate| gate.name).collect();
    assert_eq!(
        not_applicable,
        vec![
            "stage_path_bits",
            "feed_rule_bits",
            "decode_rows_alone_bits",
            "drafts_rewind_bits"
        ]
    );
}
