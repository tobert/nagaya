//! GPU gate: a split of a prompt into calls. The prompt of the chat (17 ids) runs as one block, as 16 rows then 1 row
//! (a decode step), as 9 rows then 8 rows, as `[17 - k, k]` for k of 2 to 7 (rule 4 for the blocks of a draft), and row
//! by row, at each width of the grid (48, 24, 7 and 1).
//! - A split with no call of 1 row: the logits of the last row, every plane of the cache and every conv state have the
//!   bits of the block of 17 rows. The comparison is of the whole slot, so it covers the plane rows of position 16 and
//!   the conv rings (16 raw rows) of each of the 4 streams of each of the 48 states: 17 positions fill each ring.
//! - A split with a call of 1 row: a decode step runs the 1-row path of `OP_ATTN` (a warp per key), whose sums differ
//!   from the block's (Decided 2026-11-29, spec 6.14 "Decode"). Its logits and slot have the same bits at each grid,
//!   its top token is the block's, and its logits are within `LOGIT_GAP` of the block's (a bound of a broken pass).
//!
//! `INKLING2_MODEL_DIR=<folder> INKLING2_GOLDEN_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_pass_decode -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;

use nagaya_mk_inkling2_sm121::pass::step::Pass;
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec;

const SEQ: usize = 1024;

/// The largest gap of a logit of a split with a decode step to the block of 17 rows. The pass is not continuous in its
/// inputs: a gap of 1e-7 in the attention of a decode row can flip a code of a quantizer or a route of the experts in a
/// later row. Measured 2026-11-29: 7.6e-6 with the decode step last ([16, 1]), 2.7 to 5.0 with rows after it. The gap of
/// main's own decode steps to the CPU golden is 1.9 to 8.0 (`cuda_pass_coherence`), so this bound catches only a broken
/// pass; the coherence gate measures quality.
const LOGIT_GAP: f32 = 10.0;

/// One hash for each buffer of the slot, with its name.
type Snapshot = Vec<(String, [u8; 32])>;

/// One hash for each buffer of the slot: the planes and the conv state of each run.
fn snapshot(pass: &Pass<'_>) -> Snapshot {
    let mut out = Vec::new();
    for run in &pass.slots[0].runs {
        for (name, buf) in [("k", &run.k_plane), ("v", &run.v_plane), ("conv", &run.conv)] {
            let bytes = buf.read(0, buf.bytes()).unwrap();
            out.push((
                format!("state {} layer {} {name}", run.state, run.layer),
                *blake3::hash(&bytes).as_bytes(),
            ));
        }
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn chat_ids() -> Vec<u32> {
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
        .find(|p| p["name"] == "chat")
        .expect("the golden has the prompt chat")["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect()
}

/// The ids of every prompt of the golden, one after the other, repeated to `count` ids.
fn many_ids(count: usize) -> Vec<u32> {
    let dir = std::env::var_os("INKLING2_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/inkling2-golden")));
    let path = dir.join("inkling2-mini.quant.oracle.json");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap();
    let all: Vec<u32> = json["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|p| p["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32))
        .collect();
    all.iter().copied().cycle().take(count).collect()
}

fn run_split(pass: &mut Pass<'_>, ids: &[u32], split: &[usize], grid: u32) -> Vec<f32> {
    pass.slots[0].zero().unwrap();
    pass.grid = grid;
    let mut at = 0;
    let mut out = Vec::new();
    for &n in split {
        out = pass.run(&ids[at..at + n], 1).unwrap_or_else(|e| panic!("{e}"));
        // A block of 17 rows or more runs PROJ in the block form, a block of 16 or fewer in the decode form. The bits of the
        // two forms are the same, and this gate is what shows it.
        let want = if n > 16 { 48 } else { 0 };
        assert_eq!(
            pass.proj_block_form, want,
            "a call of {n} rows: the PROJ tasks in the block form"
        );
        // The same count of rows picks the kernel: the block cubin for more than 16 rows, when the device holds one.
        assert_eq!(
            pass.block_kernel,
            n > 16 && std::env::var_os("NAGAYA_TEST_NO_BLOCK_CUBIN").is_none(),
            "a call of {n} rows: the kernel of the block cubin"
        );
        at += n;
    }
    assert_eq!(at, ids.len());
    out
}

#[test]
fn the_splits_of_a_prompt_keep_the_bits_of_the_block_and_a_decode_step_keeps_its_bits_at_each_grid() {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let dir = match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => PathBuf::from(d),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("cuda_pass_decode: skipped, INKLING2_MODEL_DIR has no checkpoint");
            return;
        }
    };
    let dev = common::gpu::open();
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = Pass::new(&dev, &weights, SEQ, 512, 3).unwrap_or_else(|e| panic!("{e}"));
    let ids = chat_ids();
    assert_eq!(ids.len(), 17);
    let width = dev.sm_count();
    let reference = run_split(&mut pass, &ids, &[17], width);
    let ref_snap = snapshot(&pass);
    assert!(reference.iter().all(|v| v.is_finite()));
    let mut cases: Vec<(Vec<usize>, u32)> = Vec::new();
    if let Ok(list) = std::env::var("PASS_SPLITS") {
        // For a diagnosis: splits such as "9,8;8,9;5,12", all at the width of the GPU.
        for split in list.split(';') {
            cases.push((split.split(',').map(|n| n.parse().unwrap()).collect(), width));
        }
    } else {
        for grid in [width, 24, 7, 1] {
            cases.push((vec![16, 1], grid));
            cases.push((vec![9, 8], grid));
        }
        cases.push((vec![1; 17], width));
        for k in 2..=7 {
            cases.push((vec![17 - k, k], width));
        }
        cases.push((vec![17], 7));
    }
    // The first run of each split with a decode step: the other grids of that split must give its bits.
    let mut decode_refs: Vec<(Vec<usize>, Vec<f32>, Snapshot)> = Vec::new();
    for (split, grid) in cases {
        let started = std::time::Instant::now();
        let logits = run_split(&mut pass, &ids, &split, grid);
        let snap = snapshot(&pass);
        if split.contains(&1) {
            let gap = logits
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let top = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
            eprintln!(
                "split {split:?} at grid {grid}: a decode step; the largest logit gap to the block is {gap:e} | {:.1} s",
                started.elapsed().as_secs_f64()
            );
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "split {split:?} at grid {grid}: a logit is not finite"
            );
            assert_eq!(
                top(&logits),
                top(&reference),
                "split {split:?} at grid {grid}: the top token differs from the block of 17 rows"
            );
            assert!(
                gap <= LOGIT_GAP,
                "split {split:?} at grid {grid}: a logit is {gap:e} from the block of 17 rows, bound {LOGIT_GAP:e}"
            );
            match decode_refs.iter().find(|r| r.0 == split) {
                None => decode_refs.push((split.clone(), logits, snap)),
                Some((_, first_logits, first_snap)) => {
                    assert!(
                        bits(&logits) == bits(first_logits) && snap == *first_snap,
                        "split {split:?}: grid {grid} changes the bits of the logits or of the slot"
                    );
                }
            }
            continue;
        }
        let same_logits = bits(&logits) == bits(&reference);
        let differing: Vec<&str> = snap
            .iter()
            .zip(&ref_snap)
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0.as_str())
            .collect();
        eprintln!(
            "split {split:?} at grid {grid}: logits {} | {} of {} buffers differ | {:.1} s",
            if same_logits { "equal" } else { "DIFFER" },
            differing.len(),
            snap.len(),
            started.elapsed().as_secs_f64()
        );
        assert!(
            same_logits,
            "split {split:?} at grid {grid}: the last logits differ from the block of 17 rows"
        );
        assert!(
            differing.is_empty(),
            "split {split:?} at grid {grid}: {} buffers of the slot differ from the block of 17 rows, the first is {}",
            differing.len(),
            differing[0]
        );
    }
}

/// The kernel of the block cubin gives the bits of the first kernel. A block of 512 rows, and blocks of counts that end
/// a tile of 16 or of 32 rows early, run in the block cubin. The same ids in steps of 16 rows or fewer run in the
/// first cubin, in the decode forms. The last logits and the whole slot must have the same bits.
#[test]
fn a_block_in_the_block_cubin_equals_steps_of_16_rows_in_the_first_cubin() {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let dir = match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => PathBuf::from(d),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("cuda_pass_decode: skipped, INKLING2_MODEL_DIR has no checkpoint");
            return;
        }
    };
    let dev = common::gpu::open();
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = Pass::new(&dev, &weights, SEQ, 512, 3).unwrap_or_else(|e| panic!("{e}"));
    let ids = many_ids(700);
    let width = dev.sm_count();
    // The reference: steps of 16 rows, then the rest, all in the first cubin.
    let mut steps = vec![16; 700 / 16];
    steps.push(700 % 16);
    let reference = run_split(&mut pass, &ids, &steps, width);
    let ref_snap = snapshot(&pass);
    assert!(reference.iter().all(|v| v.is_finite()));
    let cases: [(&[usize], u32); 5] = [
        (&[512, 188], width),
        (&[512, 188], 7),
        (&[17, 33, 100, 257, 293], width),
        (&[293, 257, 100, 33, 17], 24),
        (&[40, 148, 512], 1),
    ];
    for (split, grid) in cases {
        let started = std::time::Instant::now();
        let logits = run_split(&mut pass, &ids, split, grid);
        let snap = snapshot(&pass);
        let differing: Vec<&str> = snap
            .iter()
            .zip(&ref_snap)
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0.as_str())
            .collect();
        eprintln!(
            "split {split:?} at grid {grid}: {} of {} buffers differ | {:.1} s",
            differing.len(),
            snap.len(),
            started.elapsed().as_secs_f64()
        );
        assert!(
            bits(&logits) == bits(&reference),
            "split {split:?} at grid {grid}: the last logits differ from the steps of 16 rows"
        );
        assert!(
            differing.is_empty(),
            "split {split:?} at grid {grid}: {} buffers of the slot differ from the steps of 16 rows, the first is {}",
            differing.len(),
            differing[0]
        );
    }
}
