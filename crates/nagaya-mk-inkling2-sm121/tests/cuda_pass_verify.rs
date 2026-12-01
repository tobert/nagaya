//! GPU gate of a verify block (`Pass::run_verify`, decode order, decided 2026-11-30): each row of a block of 1 + K rows
//! (K of 1 to 7) has the bits of the same row in a call of 1 row (a decode step) at its position, given the same prior
//! state. Since 2026-11-29 a call of 1 row runs the 1-row path of `OP_ATTN` (a warp per key), whose sums differ from a
//! row of a block (`cuda_pass_decode`). A verify block runs one task of `OP_ATTN` of 1 row for each row; the other ops
//! of a block of at most 8 rows already give each row its bits of 1 row (`cuda_pass_batch`, `DESIGN-B2.md`).
//!
//! Two twin slots of 16,384 positions take the same prefix in the same blocks. At each site, slot 0 runs verify blocks of
//! 2, 3, .. 8 rows one after the other, and slot 1 (the twin) runs the same tokens as calls of 1 row at the width of the
//! GPU. For each block, at each grid (`pass.rewind` takes slot 0 back to the start of the block between grids):
//! - each row's logits have the bits of the twin's step at that position;
//! - the key and value rows that the block wrote in each state, and the whole conv ring of each state, have the bytes
//!   of the twin's;
//! - at 3 cycles each tap row (the three visits, the output row and its row factor) has the bits of the twin's step.
//!
//! After each matrix entry the two slots are equal in every byte. The sites put the blocks at the start of the slot
//! (positions 0 to 34), at the window (1,024), across 1,536, across the wrap of the sliding ring (`RING_ALLOC`), across
//! 4,096 after a block of 16 rows at depth (the split mode of the attention, whose scratch lies before the regions of
//! the rows), and across 12,288, where the chunk of a full decode row widens.
//!
//! The run of a lane takes the reduced form: the `e4m3` cache with the `bf16` dense cubins at 1 and 3 cycles and the
//! grids 48 and 7, and the `e4m3` cache with the MXFP8 dense cubins at 3 cycles and the grid 48. `NAGAYA_FULL_MATRIX=1`
//! runs the caches `f32`, `bf16` and `e4m3` with the `bf16` dense cubins and `e4m3` and `f32` with the MXFP8 ones, at 1
//! and 3 cycles, at every grid of `common::gpu::GRIDS`.
//!
//! `INKLING2_MODEL_DIR=<folder> INKLING2_GOLDEN_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_pass_verify -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;

use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::repack::DenseFormat;
use nagaya_mk_inkling2_sm121::pass::layout::batch_task_count;
use nagaya_mk_inkling2_sm121::pass::step::{Pass, PassConfig, TAP_CYCLES};
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec::{self, HIDDEN, LOGITS, RING_ALLOC};

const SEQ: usize = 16_384;
/// The verify slot and its twin.
const VERIFY: usize = 0;
const TWIN: usize = 1;
/// The most drafts of a block: a block has 2 to 8 rows.
const MAX_K: usize = 7;
/// The positions that the blocks of 2 to 8 rows cover from a site: 2 + 3 + ... + 8.
const SPAN: usize = (MAX_K + 1) * (MAX_K + 2) / 2 - 1;
// Between grids the gate takes the verify slot back by a whole block of up to 8 rows, which a rewind allows.
const _: () = assert!(MAX_K as u64 + 1 <= nagaya_mk_inkling2_sm121::rewind::MAX_REWIND);

/// The first position of each site. Its blocks cover `SPAN` positions from there.
fn sites() -> [usize; 6] {
    // The block of 6 rows of each site covers its boundary: 1,024 at the start of a block, then 1,536, the wrap of the
    // ring (1,792), 4,096, and 12,288, where the chunk of a full decode row widens to 512 keys.
    [0, 1_010, 1_520, RING_ALLOC - 15, 4_080, 12_270]
}

fn model_dir(who: &str) -> Option<PathBuf> {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => Some(d.into()),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("{who}: skipped, INKLING2_MODEL_DIR has no checkpoint");
            None
        }
    }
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

fn full_matrix() -> bool {
    std::env::var("NAGAYA_FULL_MATRIX").is_ok_and(|v| v == "1")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The token at position `at`.
fn token(chat: &[u32], at: usize) -> u32 {
    chat[(at * 7 + 3) % chat.len()]
}

/// The device of a cache format and a dense format.
fn open(format: CacheFormat, dense: DenseFormat) -> CudaDevice {
    if dense == DenseFormat::Bf16 {
        common::gpu::open_cache(format)
    } else {
        let mut dev = CudaDevice::open_by_pci(&nagaya_mk_cuda::test_cards::card(), format.cubin_for(dense))
            .expect("open the GPU with the cubin of the formats");
        dev.load_block_cubin(format.block_cubin_for(dense))
            .expect("load the block cubin");
        dev
    }
}

/// One hash for each buffer of each state of `slot`: the two planes and the conv ring.
fn snapshot(pass: &Pass<'_>, slot: usize) -> Vec<[u8; 32]> {
    let mut out = Vec::new();
    for run in &pass.slots[slot].runs {
        for buf in [&run.k_plane, &run.v_plane, &run.conv] {
            out.push(*blake3::hash(&buf.read(0, buf.bytes()).unwrap()).as_bytes());
        }
    }
    out
}

/// The rows of positions `from .. from + n` of every state (keys and values), and the whole conv ring of each state.
fn written(pass: &Pass<'_>, slot: usize, from: usize, n: usize) -> Vec<Vec<u8>> {
    let s = &pass.slots[slot];
    let mut out = Vec::new();
    for run in &s.runs {
        for value in [false, true] {
            out.push(s.read_cells(run.state, value, from, n).unwrap());
        }
        out.push(run.conv.read(0, run.conv.bytes()).unwrap());
    }
    out
}

/// The tap rows of one position: the three visit rows, the output row and its row factor, as bits.
fn tap_bits(taps: &nagaya_mk_inkling2_sm121::pass::step::TapRows, r: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(4 * HIDDEN + 1);
    for plane in 0..3 {
        let at = (plane * taps.rows + r) * HIDDEN;
        out.extend(bits(&taps.visits[at..at + HIDDEN]));
    }
    out.extend(bits(&taps.last[r * HIDDEN..(r + 1) * HIDDEN]));
    out.push(taps.last_rf[r].to_bits());
    out
}

/// Feed both slots from their position to `to` with the same blocks of no logits: blocks of up to 512 rows, the last
/// one 16 rows when the gap allows (a block of the split mode of the attention just before the site).
fn fill(pass: &mut Pass<'_>, chat: &[u32], cycles: usize, to: usize) {
    let from = pass.slots[VERIFY].position;
    assert_eq!(
        pass.slots[TWIN].position, from,
        "the twins differ in position before a fill"
    );
    assert!(from <= to);
    for slot in [VERIFY, TWIN] {
        let mut at = from;
        while at < to {
            let left = to - at;
            let rows = if left > 16 { (left - 16).min(512) } else { left };
            let ids: Vec<u32> = (at..at + rows).map(|p| token(chat, p)).collect();
            pass.run_slot(slot, cycles, &ids, &[]).unwrap_or_else(|e| panic!("{e}"));
            at += rows;
        }
    }
}

/// The blocks of 2 to 8 rows from the position of the verify slot, at each grid, against the twin's steps of 1 row.
fn site(pass: &mut Pass<'_>, chat: &[u32], cycles: usize, grids: &[u32], what: &str) {
    let taps = cycles == TAP_CYCLES;
    for k in 1..=MAX_K {
        let rows = k + 1;
        let p = pass.slots[VERIFY].position;
        assert_eq!(pass.slots[TWIN].position, p, "{what}");
        let ids: Vec<u32> = (p..p + rows).map(|q| token(chat, q)).collect();
        // The twin: one call of 1 row for each row, at the width of the GPU.
        pass.grid = 48;
        let mut want_logits = Vec::with_capacity(rows);
        let mut want_taps = Vec::with_capacity(rows);
        for id in &ids {
            want_logits.push(bits(&pass.run_slot(TWIN, cycles, &[*id], &[0]).unwrap()));
            if taps {
                want_taps.push(tap_bits(&pass.tap_rows(1).unwrap(), 0));
            }
        }
        let want_state = written(pass, TWIN, p, rows);
        let logit_rows: Vec<usize> = (0..rows).collect();
        for (g, &grid) in grids.iter().enumerate() {
            let at = format!("{what}: block of {rows} rows at {p}, grid {grid}");
            if g > 0 {
                pass.rewind(VERIFY, p).unwrap_or_else(|e| panic!("{at}: {e}"));
            }
            pass.grid = grid;
            let got = pass
                .run_verify(VERIFY, cycles, &ids, &logit_rows)
                .unwrap_or_else(|e| panic!("{at}: {e}"));
            pass.grid = 48;
            assert_eq!(got.len(), rows * LOGITS, "{at}");
            assert_eq!(pass.launches.len(), 1, "{at}: a verify block is one launch");
            for r in 0..rows {
                assert!(
                    bits(&got[r * LOGITS..(r + 1) * LOGITS]) == want_logits[r],
                    "{at}: the logits of row {r} (position {}) differ from its step of 1 row",
                    p + r
                );
            }
            if taps {
                let t = pass.tap_rows(rows).unwrap_or_else(|e| panic!("{at}: {e}"));
                for (r, want) in want_taps.iter().enumerate() {
                    assert!(
                        tap_bits(&t, r) == *want,
                        "{at}: the tap rows of row {r} (position {}) differ from its step of 1 row",
                        p + r
                    );
                }
            }
            let got_state = written(pass, VERIFY, p, rows);
            assert_eq!(got_state.len(), want_state.len(), "{at}");
            for (i, (a, b)) in got_state.iter().zip(&want_state).enumerate() {
                let state = i / 3;
                let part = ["keys", "values", "conv ring"][i % 3];
                assert!(a == b, "{at}: the {part} of state {state} differ from the twin's");
            }
            if cycles == 1 {
                assert_eq!(pass.planned_tasks(), batch_task_count(1, rows), "{at}");
            }
        }
    }
}

/// One entry of the matrix: a fresh pass of two twin slots, every site, at `cycles`.
fn entry(dev: &CudaDevice, weights: &DeviceWeights<'_>, format: CacheFormat, cycles: usize, grids: &[u32], what: &str) {
    let chat = chat_ids();
    let mut pass = Pass::open_with_taps(
        dev,
        weights,
        &PassConfig {
            seqs: vec![SEQ, SEQ],
            max_rows: 512,
            max_cycles: TAP_CYCLES,
            profile: false,
            format,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let live = dev.live_buffers();
    for s in sites() {
        fill(&mut pass, &chat, cycles, s);
        site(
            &mut pass,
            &chat,
            cycles,
            grids,
            &format!("{what}, {cycles} cycles, site {s}"),
        );
        assert_eq!(pass.slots[VERIFY].position, s + SPAN);
    }
    assert_eq!(
        dev.live_buffers(),
        live,
        "{what}: a verify block allocated on the device"
    );
    assert!(
        snapshot(&pass, VERIFY) == snapshot(&pass, TWIN),
        "{what}, {cycles} cycles: the verify slot differs from its twin after the sites"
    );
    eprintln!("{what}, {cycles} cycles, grids {grids:?}: every row of every block has the bits of its step of 1 row");
}

#[test]
fn each_row_of_a_verify_block_has_the_bits_of_its_step_of_1_row() {
    let Some(dir) = model_dir("cuda_pass_verify") else {
        return;
    };
    // (cache, dense, cycles, grids)
    let matrix: Vec<(CacheFormat, DenseFormat, Vec<usize>, Vec<u32>)> = if full_matrix() {
        let all = common::gpu::GRIDS.to_vec();
        [
            (CacheFormat::F32, DenseFormat::Bf16),
            (CacheFormat::Bf16, DenseFormat::Bf16),
            (CacheFormat::E4m3, DenseFormat::Bf16),
            (CacheFormat::E4m3, DenseFormat::Mxfp8),
            (CacheFormat::F32, DenseFormat::Mxfp8),
        ]
        .into_iter()
        .map(|(c, d)| (c, d, vec![1, 3], all.clone()))
        .collect()
    } else {
        vec![
            (CacheFormat::E4m3, DenseFormat::Bf16, vec![1, 3], vec![48, 7]),
            (CacheFormat::E4m3, DenseFormat::Mxfp8, vec![3], vec![48]),
        ]
    };
    for (format, dense, cycles, grids) in matrix {
        let what = format!("{format:?} + {dense:?}");
        let dev = open(format, dense);
        let weights = DeviceWeights::load_with_dense(&dev, &dir, dense, |_| {}).unwrap_or_else(|e| panic!("{e}"));
        for c in cycles {
            entry(&dev, &weights, format, c, &grids, &what);
        }
    }
}

#[test]
fn a_verify_block_refuses_more_rows_than_a_batch_and_a_call_of_1_row_is_a_decode_step() {
    let Some(dir) = model_dir("cuda_pass_verify") else {
        return;
    };
    let chat = chat_ids();
    let dev = common::gpu::open_cache(CacheFormat::E4m3);
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = Pass::open(
        &dev,
        &weights,
        &PassConfig {
            seqs: vec![SEQ, SEQ],
            max_rows: 512,
            max_cycles: 1,
            profile: false,
            format: CacheFormat::E4m3,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    fill(&mut pass, &chat, 1, 100);
    let ids: Vec<u32> = (100..109).map(|p| token(&chat, p)).collect();
    let e = pass.run_verify(VERIFY, 1, &ids, &[8]).unwrap_err();
    assert!(e.contains("1 to 8 rows"), "{e}");
    assert!(
        pass.run_verify(VERIFY, 1, &[], &[])
            .unwrap_err()
            .contains("1 to 8 rows")
    );
    assert_eq!(
        pass.slots[VERIFY].position, 100,
        "a refused verify block moved the slot"
    );
    // A verify block of 1 row is a decode step: the same ring and the same bits as `run_slot`.
    let a = pass.run_verify(VERIFY, 1, &ids[..1], &[0]).unwrap();
    let b = pass.run_slot(TWIN, 1, &ids[..1], &[0]).unwrap();
    assert_eq!(bits(&a), bits(&b));
    assert!(snapshot(&pass, VERIFY) == snapshot(&pass, TWIN));
}
