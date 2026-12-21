//! Canary measurement and determinism verification for `mk-qwen4-gfx1151` (spec 8.1).
//!
//! Needs `QWEN4_MODEL_DIR` and exclusive access to `gfx1151` (`nagaya.service` stopped). Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use nagaya_abi::Engine;
use nagaya_mk_qwen4_gfx1151::{CanaryCheck, Qwen4Paths, SlotClass, canary, open_with_classes};

const CANARY_CLASSES: [SlotClass; 1] = [SlotClass {
    count: 2,
    capacity: 4096,
}];

#[test]
fn canary_measures_and_matches_load_canary_bit_exact() {
    let paths = Qwen4Paths::from_env().expect("QWEN4_MODEL_DIR");
    let engine = open_with_classes(&paths, &CANARY_CLASSES, CanaryCheck::Measure).expect("open Qwen4 engine");
    let identity = engine.identity();
    let fast_mm_str = &identity.numbers["fast_mm"];
    let report = engine.canary().expect("run canary");
    assert_eq!(report.row_hashes.len(), canary::ROWS);
    assert_eq!(
        engine.load_canary().canary_hash,
        report.canary_hash,
        "load canary and second canary run in same process must be bit-identical"
    );
    eprintln!(
        "canary: hash={} fast_mm={fast_mm_str} head8={} kv_f16={} short_ms={:.0} long_ms={:.0} decode_ms={:.0} total_ms={:.0} row0={}",
        canary::hex(&report.canary_hash),
        identity.numbers["head8"],
        identity.numbers["kv_f16"],
        report.short_ms,
        report.long_ms,
        report.decode_ms,
        report.total_ms,
        canary::hex(&report.row_hashes[0]),
    );
    let key = canary::Key {
        checkpoint: identity.checkpoint_digest.clone(),
        fast_mm: fast_mm_str == "1",
        head8: identity.numbers["head8"] == "1",
        kv_f16: identity.numbers["kv_f16"] == "1",
    };
    match canary::record(&key) {
        Some(recorded) if recorded == canary::hex(&report.canary_hash) => eprintln!("RECORDS holds this exact hash"),
        // A differing record means this build moved output bits: fail, so a bit-neutral change cannot pass silently.
        Some(recorded) => panic!(
            "RECORDS holds {recorded} for this key, but this build measured {}: output bits moved; find the \
             change that moved them, or put it behind a knob that enters the engine identity",
            canary::hex(&report.canary_hash)
        ),
        None => eprintln!(
            "RECORDS has no line for this key; add:\n    {},",
            canary::table_line(&key, &report.canary_hash)
        ),
    }
}
