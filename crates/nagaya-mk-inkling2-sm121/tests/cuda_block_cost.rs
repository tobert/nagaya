//! GPU report: what a block of 1, 2, 3, 4, 5, 8 and 16 rows costs against 1 row, for the checked drafts of D1
//! (docs/gb10-research.md). It asserts nothing about speed: it prints the median launch time of each block size at a short
//! context (16 positions behind the block), at 3 cycles, with the f32 and the e4m3 cache, with the logits of the last row
//! only (a plain decode) and of every row (a check of drafts needs the logit of each row). The ratio to the 1-row step
//! is the `cost(rows)` of the doc.
//!
//! `INKLING2_MODEL_DIR=<folder> INKLING2_GOLDEN_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test --release -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_block_cost -- --ignored --test-threads=1 --nocapture`
//!
//! A second report, `the_time_of_a_block_of_many_rows`, prints the time of a block of 17 to 512 rows after 1,024
//! positions, on PG-19 text when `NAGAYA_HAYSTACK_DIR` names the folder of the `NNN.txt` files (else on the golden
//! prompts, which repeat). A block of more than 16 rows runs in the kernel of the block cubin. With
//! `NAGAYA_TEST_NO_BLOCK_CUBIN=1` it runs in the first cubin, so two runs compare the kernels at each count of rows.
//!
//! A report test: no mutation applies, since nothing is asserted but that each call ran.

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;

use nagaya_family_inkling2::Tokenizer;
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_inkling2_sm121::pass::step::Pass;
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec;

const SEQ: usize = 256;
/// The rows of the blocks that the report times.
const ROWS: [usize; 7] = [1, 2, 3, 4, 5, 8, 16];
/// The positions that a slot holds before the timed block: a short context.
const CONTEXT: usize = 16;
/// Calls that do not count, then calls that do; the report takes the median of the counted ones.
const WARM: usize = 2;
const COUNTED: usize = 9;

/// The ids of the prompt `long` of the golden: more than 200 ids to feed the calls.
fn long_ids() -> Vec<u32> {
    let dir = std::env::var_os("INKLING2_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/inkling2-golden")));
    let path = dir.join("inkling2-mini.quant.oracle.json");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap();
    json["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "long")
        .expect("the golden has the prompt long")["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// The median launch time in ms of a block of `rows` rows after `CONTEXT` positions, with the logits of `logit_rows`.
fn time_block(pass: &mut Pass, ids: &[u32], rows: usize, logit_rows: usize) -> f64 {
    let mut walls = Vec::new();
    for i in 0..WARM + COUNTED {
        pass.slots[0].zero().unwrap();
        pass.run(&ids[..CONTEXT], 1).unwrap_or_else(|e| panic!("{e}"));
        pass.run(&ids[CONTEXT..CONTEXT + rows], logit_rows)
            .unwrap_or_else(|e| panic!("{e}"));
        if i >= WARM {
            walls.push(pass.launches[0].wall.as_secs_f64() * 1e3);
        }
    }
    median(walls)
}

#[test]
#[ignore = "a GPU report; run with --ignored"]
fn the_cost_of_a_block_of_rows_against_one_row() {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let dir = match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => PathBuf::from(d),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("cuda_block_cost: skipped, INKLING2_MODEL_DIR has no checkpoint");
            return;
        }
    };
    let ids = long_ids();
    assert!(ids.len() >= CONTEXT + 16);
    for format in [CacheFormat::F32, CacheFormat::E4m3] {
        let dev = common::gpu::open_cache(format);
        let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
        let mut pass = Pass::with_cache_format(&dev, &weights, SEQ, 16, 3, format).unwrap_or_else(|e| panic!("{e}"));
        eprintln!(
            "cache {format:?}, 3 cycles, context {CONTEXT}, median launch of {COUNTED} calls (ms, ratio to 1 row)"
        );
        eprintln!("  rows | logits of the last row only | logits of every row");
        let base = time_block(&mut pass, &ids, 1, 1);
        for rows in ROWS {
            let last = time_block(&mut pass, &ids, rows, 1);
            let all = time_block(&mut pass, &ids, rows, rows);
            eprintln!(
                "  {rows:>4} | {last:>8.3} ms  x{:>5.2}        | {all:>8.3} ms  x{:>5.2}",
                last / base,
                all / base
            );
        }
    }
}

/// The rows of the blocks of the second report, and the positions before the timed block.
const MANY_ROWS: [usize; 10] = [17, 24, 32, 48, 64, 96, 128, 192, 256, 512];
const MANY_CONTEXT: usize = 1024;

/// `want` ids of text: PG-19 books from `NAGAYA_HAYSTACK_DIR`, or the prompts of the golden, repeated.
fn text_ids(model: &std::path::Path, want: usize) -> (Vec<u32>, &'static str) {
    if let Some(haystack) = std::env::var_os("NAGAYA_HAYSTACK_DIR").map(PathBuf::from) {
        let tok = Tokenizer::from_file(&model.join("tokenizer.json")).unwrap_or_else(|e| panic!("{e}"));
        let mut ids = Vec::new();
        let mut n = 0;
        while ids.len() < want {
            let path = haystack.join(format!("{n:03}.txt"));
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            ids.extend(
                tok.encode_content(&text)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            );
            n += 1;
        }
        ids.truncate(want);
        return (ids, "PG-19");
    }
    (
        long_ids().into_iter().cycle().take(want).collect(),
        "the golden prompt, repeated",
    )
}

#[test]
#[ignore = "a GPU report; run with --ignored"]
fn the_time_of_a_block_of_many_rows() {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let dir = match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => PathBuf::from(d),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("cuda_block_cost: skipped, INKLING2_MODEL_DIR has no checkpoint");
            return;
        }
    };
    let (ids, source) = text_ids(&dir, MANY_CONTEXT + 512);
    for format in [CacheFormat::F32, CacheFormat::E4m3] {
        let dev = common::gpu::open_cache(format);
        let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
        let mut pass = Pass::with_cache_format(&dev, &weights, MANY_CONTEXT + 512, 512, 3, format)
            .unwrap_or_else(|e| panic!("{e}"));
        eprintln!(
            "cache {format:?}, 3 cycles, {MANY_CONTEXT} positions before the block, text: {source}, median launch of 5 calls"
        );
        eprintln!("  rows | kernel | ms | tokens/s");
        for rows in MANY_ROWS {
            let mut walls = Vec::new();
            for i in 0..7 {
                pass.slots[0].zero().unwrap();
                for block in ids[..MANY_CONTEXT].chunks(512) {
                    pass.run(block, 1).unwrap_or_else(|e| panic!("{e}"));
                }
                pass.run(&ids[MANY_CONTEXT..MANY_CONTEXT + rows], 1)
                    .unwrap_or_else(|e| panic!("{e}"));
                if i >= 2 {
                    walls.push(pass.launches[0].wall.as_secs_f64() * 1e3);
                }
            }
            let ms = median(walls);
            eprintln!(
                "  {rows:>4} | {} | {ms:>8.3} | {:>6.0}",
                if pass.block_kernel { "block" } else { "first" },
                rows as f64 * 1e3 / ms
            );
        }
    }
}

/// The prompts of the third report, in tokens.
const PROMPTS: [usize; 5] = [2048, 4096, 16384, 27136, 35328];

/// GPU report: the time of a whole prefill of a prompt of PG-19 text, in blocks of 512 rows from position 0, with each
/// cache format. It is the rate of the engine for a prompt, with no service around it: the cost of the full runs grows
/// with the position, so the rate falls with the length of the prompt.
#[test]
#[ignore = "a GPU report; run with --ignored"]
fn the_time_of_a_prefill_of_a_whole_prompt() {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let dir = match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => PathBuf::from(d),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("cuda_block_cost: skipped, INKLING2_MODEL_DIR has no checkpoint");
            return;
        }
    };
    let most = PROMPTS[PROMPTS.len() - 1];
    let (ids, source) = text_ids(&dir, most);
    for format in [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3] {
        let dev = common::gpu::open_cache(format);
        let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
        let mut pass = Pass::with_cache_format(&dev, &weights, most, 512, 3, format).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("cache {format:?}, 3 cycles, text: {source}, blocks of 512 rows from position 0");
        eprintln!("  prompt tokens | s | tokens/s | the last block ms");
        // A warm-up, so that the first prompt does not pay the first launch of each shape.
        pass.slots[0].zero().unwrap();
        pass.run(&ids[..512], 1).unwrap_or_else(|e| panic!("{e}"));
        for prompt in PROMPTS {
            pass.slots[0].zero().unwrap();
            let started = std::time::Instant::now();
            let mut last = 0.0;
            for block in ids[..prompt].chunks(512) {
                pass.run(block, 1).unwrap_or_else(|e| panic!("{e}"));
                last = pass.launches[0].wall.as_secs_f64() * 1e3;
            }
            let s = started.elapsed().as_secs_f64();
            eprintln!("  {prompt:>6} | {s:>7.2} | {:>6.0} | {last:>7.1}", prompt as f64 / s);
        }
    }
}
