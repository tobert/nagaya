//! GPU gate of the drafter's plan and identity (DFlash2 design 6.2, 6.3; stage e): on the real engine with the real
//! drafter, the plan's term `drafter` equals the bytes that the drafter allocated, part by part (its weights, a context
//! ring for each slot, its work); the identity's numbers and bit settings equal those of the engine with no drafter,
//! and its `build` names the drafter; `describe` gives the identity and the limits of the open.
//!
//! The config is the profile of the DGX Spark example with the drafter: 4 slots of 131,072 positions, the `e4m3` cache,
//! blocks of 512 rows, `bf16` dense weights (the drafter's cubin reads `bf16` items).
//!
//! `NAGAYA_TEST_CARDS=<pci> INKLING2_MODEL_DIR=<folder> DFLASH2_DIR=<folder> cargo test --release -p
//! nagaya-mk-inkling2-sm121 --features cuda --test cuda_engine_drafter_plan -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod engine_support;

use std::path::PathBuf;

use nagaya_abi::{Engine, Tier};
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::test_cards;
use nagaya_mk_inkling2_sm121::describe::describe;
use nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine;
use nagaya_mk_inkling2_sm121::spec::{self, Config};

use engine_support::{config, model_dir};

#[test]
fn the_drafter_term_equals_its_allocations_and_the_build_names_it() {
    let who = "the_drafter_term_equals_its_allocations_and_the_build_names_it";
    let Some(model) = model_dir(who) else {
        return;
    };
    let Some(drafter) = std::env::var_os("DFLASH2_DIR").map(PathBuf::from) else {
        assert!(
            std::env::var_os("NAGAYA_REQUIRE_MODELS").is_none(),
            "DFLASH2_DIR is not set and NAGAYA_REQUIRE_MODELS is set"
        );
        eprintln!("{who}: skipped, DFLASH2_DIR is not set");
        return;
    };
    let plain = config(&model, &[131_072; 4], CacheFormat::E4m3);
    let drafted = Config {
        drafter: Some(drafter),
        ..plain.clone()
    };
    let card = test_cards::card();
    let (described, described_limits) = describe(&drafted, &card).unwrap_or_else(|e| panic!("{e}"));
    let (plain_identity, _) = describe(&plain, &card).unwrap_or_else(|e| panic!("{e}"));
    let engine = Inkling2Sm121Engine::open(drafted.clone(), &card).unwrap_or_else(|e| panic!("{e}"));
    let planned = spec::drafter_bytes(&drafted).unwrap();
    let allocated = engine.drafter_allocated().unwrap();
    eprintln!("{who}: planned {planned:?}, allocated {allocated:?}");
    assert_eq!(allocated, planned, "the plan's term is the drafter's allocations");
    let limits = engine.limits();
    let term = limits
        .memory
        .mandatory
        .iter()
        .find(|t| t.name == "drafter")
        .expect("the plan has the term drafter");
    assert_eq!((term.bytes, term.tier), (1_396_382_980, Tier::Device(0)));
    assert_eq!(limits, described_limits);
    let identity = engine.identity();
    assert_eq!(identity, described, "describe gives the identity of the open");
    assert_eq!(identity.numbers, plain_identity.numbers);
    assert_eq!(identity.bit_settings, plain_identity.bit_settings);
    assert!(plain_identity.build.is_empty());
    assert_eq!(
        identity.build.get("drafter_digest").map(String::as_str),
        Some("blake3:896e98e6c0b93623f97f49f348ff9406d474f2768baf442db2e7f7176c92a846")
    );
    assert_eq!(
        identity.build.get("drafter_cubin_blake3"),
        Some(
            &blake3::hash(nagaya_mk_cuda::INKLING2_DRAFTER_CUBIN)
                .to_hex()
                .to_string()
        )
    );
    assert_eq!(engine.close(), 0, "the engine freed every device buffer");
}
