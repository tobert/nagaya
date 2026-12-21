//! GPU report of stage f of the DFlash2 drafter (`DESIGN-DFLASH2.md` section 7): the cost of a verify pass in decode
//! order, by rows and by depth, as the job runs it. It prints `cost(rows)` of `DraftLimits.block_cost` and the
//! drafter's `h` measured through the engine (`Engine::pass` and `Drafts`), so each time holds the host part of a call:
//! the list, the launch, and the readback of every logit row.
//!
//! The engine: one slot of `SEQ` positions, the `e4m3` cache of the GB10 profile, `bf16` dense weights and the drafter
//! (the drafter refuses `mxfp8`), 3 cycles. The slot is filled with PG-19 text (`NAGAYA_HAYSTACK_DIR`) in blocks of 512
//! rows to each depth of `DEPTHS`. At each depth, `REPS` times for each count of rows 1 to 8: a draft after the anchor
//! (it commits the rows of the last pass, as in the job), then a verify pass of the anchor and `rows - 1` tokens with
//! `Segment::decode_rows` and a logit row for each, then `Drafts::rewind` back to the depth. Unlike the job, the rewind
//! drops the anchor's row too (the lower end of the ABI's bound; at 8 rows exactly the engine's limit of 8), so that
//! each call feeds the same rows; the next draft then commits rows that all lie above the count, which the ring takes
//! (DFlash2 design 5.2: refused rows are committed too). The unit is the pass of 1
//! row (a plain decode step of this engine: taps on, nothing to commit). The report takes the medians.
//!
//! `INKLING2_MODEL_DIR=<folder> DFLASH2_DIR=<folder> NAGAYA_HAYSTACK_DIR=<folder> NAGAYA_TEST_CARDS=<pci> cargo test
//!  --release -p nagaya-mk-inkling2-sm121 --features cuda --test cuda_verify_cost -- --ignored --test-threads=1
//!  --nocapture`
//!
//! A report test: no mutation applies, since nothing is asserted but that each call ran.

#![cfg(feature = "cuda")]

mod engine_support;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use nagaya_abi::{Engine, Segment, Slots, State, WriteResult};
use nagaya_family_inkling2::Tokenizer;
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::test_cards;
use nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine;
use nagaya_mk_inkling2_sm121::spec::Config;

use engine_support::{config, model_dir, segment, watchdog};

/// The depths of the report: 4K, 32K and 128K positions before the block.
const DEPTHS: [usize; 3] = [4096, 32_768, 131_072 - 64];
/// One slot that holds the deepest block.
const SEQ: usize = 131_072;
const SLOT: u32 = 0;
/// Calls that do not count, then calls that do.
const WARM: usize = 2;
const REPS: usize = 9;

/// `want` ids of PG-19 text, the books of `dir` in order.
fn book_ids(model: &std::path::Path, dir: &std::path::Path, want: usize) -> Vec<u32> {
    let tok = Tokenizer::from_file(&model.join("tokenizer.json")).unwrap_or_else(|e| panic!("{e}"));
    let mut ids = Vec::new();
    let mut n = 0;
    while ids.len() < want {
        let path = dir.join(format!("{n:03}.txt"));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        ids.extend(
            tok.encode_content(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
        );
        n += 1;
    }
    ids.truncate(want);
    ids
}

fn median_ms(mut v: Vec<Duration>) -> f64 {
    v.sort();
    v[v.len() / 2].as_secs_f64() * 1e3
}

/// Feed `ids[from..to]` in blocks of 512 rows, with no logits.
fn fill(engine: &mut Inkling2Sm121Engine, ids: &[u32], from: usize, to: usize) {
    let mut at = from;
    while at < to {
        let end = (at + 512).min(to);
        engine
            .pass(&[segment(SLOT, at as u64, &ids[at..end], Vec::new(), None)], &[])
            .unwrap_or_else(|e| panic!("a fill pass at {at}: {}", e.message));
        at = end;
    }
}

#[test]
#[ignore = "a GPU report; run with --ignored"]
fn the_cost_of_a_verify_pass_in_decode_order_by_rows_and_depth() {
    let Some(model) = model_dir("cuda_verify_cost") else {
        return;
    };
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let (Some(drafter), Some(haystack)) = (
        std::env::var_os("DFLASH2_DIR").map(PathBuf::from),
        std::env::var_os("NAGAYA_HAYSTACK_DIR").map(PathBuf::from),
    ) else {
        assert!(
            !require,
            "DFLASH2_DIR or NAGAYA_HAYSTACK_DIR is unset, and NAGAYA_REQUIRE_MODELS is set"
        );
        eprintln!("cuda_verify_cost: skipped, DFLASH2_DIR or NAGAYA_HAYSTACK_DIR is unset");
        return;
    };
    let _guard = watchdog(Duration::from_secs(1500), "cuda_verify_cost");
    let ids = book_ids(&model, &haystack, SEQ);
    let config = Config {
        drafter: Some(drafter),
        ..config(&model, &[SEQ], CacheFormat::E4m3)
    };
    let mut engine = Inkling2Sm121Engine::open(config, &test_cards::card()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(engine.slot_clear(SLOT), WriteResult::Ok);
    println!("e4m3 cache, bf16 dense, drafter on, 3 cycles; PG-19 text; medians of {REPS} calls after {WARM}");
    println!("depth | step ms | cost(rows) for 1..=8 rows, every logit row, decode order | draft ms (h) | rewind ms");
    let mut filled = 0;
    for depth in DEPTHS {
        fill(&mut engine, &ids, filled, depth);
        filled = depth;
        let n = depth as u64;
        let mut verify_ms = Vec::new();
        let mut drafts = Vec::new();
        let mut rewinds = Vec::new();
        for rows in 1..=8usize {
            let mut walls = Vec::new();
            for i in 0..WARM + REPS {
                let anchor = ids[depth];
                let t = Instant::now();
                let out = engine
                    .drafts()
                    .expect("an engine with a drafter declares drafts")
                    .draft(State::Slot(SLOT), anchor)
                    .unwrap_or_else(|e| panic!("a draft at {n}: {e:?}"));
                let drafted = t.elapsed();
                assert_eq!(out.tokens.len(), 7);
                let block = &ids[depth..depth + rows];
                let verify = Segment {
                    decode_rows: true,
                    ..segment(SLOT, n, block, (n..n + rows as u64).collect(), None)
                };
                let t = Instant::now();
                let out = engine
                    .pass(&[verify], &[])
                    .unwrap_or_else(|e| panic!("a verify pass of {rows} rows at {n}: {}", e.message));
                let wall = t.elapsed();
                assert_eq!(out.outputs.len(), rows);
                let t = Instant::now();
                let back = engine.drafts().unwrap().rewind(State::Slot(SLOT), n);
                let rewound = t.elapsed();
                assert_eq!(back, WriteResult::Ok, "{:?}", engine.last_error());
                if i >= WARM {
                    walls.push(wall);
                    drafts.push(drafted);
                    rewinds.push(rewound);
                }
            }
            verify_ms.push(median_ms(walls));
        }
        let step = verify_ms[0];
        let costs: Vec<String> = verify_ms.iter().map(|ms| format!("{:.3}", ms / step)).collect();
        let draft = median_ms(drafts);
        println!(
            "{depth:>6} | {step:>7.2} | {} | {draft:.2} ({:.3}) | {:.3}",
            costs.join(" "),
            draft / step,
            median_ms(rewinds)
        );
        let raw: Vec<String> = verify_ms.iter().map(|ms| format!("{ms:.2}")).collect();
        println!("        verify ms by rows: {}", raw.join(" "));
    }
}
