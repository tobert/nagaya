//! The measure of a batch of decode rows (milestone 37 step 12): tokens each second at 1, 2, 4 and 8 rows.
//!
//! The pass has 8 slots of the deploy formats (`e4m3` cache, MXFP8 dense cubins) at 3 cycles. Each slot holds a prefix
//! of `p` positions, for each `p` of `BATCH_RATE_POSITIONS` (default `4096,131072`), written as seeded finite rows with
//! no prefill, as the latency gate does (`latency_support`): a step reads only the rows below the position. The time
//! of the attention does not depend on the values, but the routing of the experts does, so a batch can pick more or
//! fewer distinct experts than after a prefill. A prefill of 8 slots of 131,072 positions takes over 30 minutes.
//!
//! For each count of rows N the gate runs 2 warm steps, then `STEPS` timed steps: 1 row as a plain pass
//! (`Pass::run_slot`), N rows as a batch (`Pass::run_batch`). It prints one `TABLE` line for each N: the wall time of
//! a step, the tokens each second of the batch (N / wall), the time of a step for each row, and the speedup over 1
//! row. It asserts no speed floor: the brief of the measure gives none.
//!
//! Release, with the CPU lock of a timing ticket:
//! `INKLING2_MODEL_DIR=<folder> INKLING2_GOLDEN_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test --release -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_batch_rate -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;
#[path = "latency_support/mod.rs"]
mod latency_support;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::repack::DenseFormat;
use nagaya_mk_inkling2_sm121::pass::step::{Pass, PassConfig};
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec;

const SLOTS: usize = 8;
const STEPS: usize = 10;
const COUNTS: [usize; 4] = [1, 2, 4, 8];

fn model_dir() -> Option<PathBuf> {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => Some(d.into()),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("cuda_batch_rate: skipped, INKLING2_MODEL_DIR has no checkpoint");
            None
        }
    }
}

fn positions() -> Vec<usize> {
    std::env::var("BATCH_RATE_POSITIONS").map_or_else(
        |_| vec![4_096, 131_072],
        |v| {
            v.split(',')
                .map(|p| p.trim().parse().expect("BATCH_RATE_POSITIONS holds counts"))
                .collect()
        },
    )
}

/// A token for slot `s` at position `at`.
fn token(s: usize, at: usize) -> u32 {
    ((at * 7919 + s * 104_729) % 150_000) as u32 + 100
}

#[test]
fn tokens_each_second_of_a_batch_at_1_2_4_and_8_rows() {
    let Some(dir) = model_dir() else {
        return;
    };
    let format = CacheFormat::E4m3;
    let dense = DenseFormat::Mxfp8;
    let mut dev = CudaDevice::open_by_pci(&nagaya_mk_cuda::test_cards::card(), format.cubin_for(dense))
        .expect("open the GPU with the cubin of the formats");
    dev.load_block_cubin(format.block_cubin_for(dense))
        .expect("load the block cubin");
    let weights = DeviceWeights::load_with_dense(&dev, &dir, dense, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    for p in positions() {
        // Room for the prefix, the warm steps and the timed steps of every count.
        let seq = (p + 4 * (STEPS + 2) + 64).next_multiple_of(256);
        let mut pass = Pass::open(
            &dev,
            &weights,
            &PassConfig {
                seqs: vec![seq; SLOTS],
                max_rows: 512,
                max_cycles: 3,
                profile: false,
                format,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let fill = Instant::now();
        let keys = latency_support::seeded_rows(format, p, 11);
        let values = latency_support::seeded_rows(format, p, 23);
        let conv = latency_support::seeded_conv(31);
        let row = format.row_bytes() * nagaya_mk_inkling2_sm121::spec::KV_HEADS;
        for slot in pass.slots.iter_mut() {
            // A write of the conv rows stages them in the slot (`Slot::write_conv` takes the slot mutably), so the loop
            // takes the fields of each run first.
            let runs: Vec<(usize, usize, usize)> =
                slot.runs.iter().map(|r| (r.state, r.window, r.plane_rows)).collect();
            for (state, window, plane_rows) in runs {
                // A sliding run keeps the last rows of its ring; a full run keeps every row from 0.
                let from = if window != 0 { p.saturating_sub(plane_rows) } else { 0 };
                let n = p - from;
                slot.write_cells(state, false, from, n, &keys[from * row..p * row])
                    .unwrap_or_else(|e| panic!("{e}"));
                slot.write_cells(state, true, from, n, &values[from * row..p * row])
                    .unwrap_or_else(|e| panic!("{e}"));
                slot.write_conv(state, &conv).unwrap_or_else(|e| panic!("{e}"));
            }
            slot.set_position(p).unwrap_or_else(|e| panic!("{e}"));
        }
        eprintln!(
            "cuda_batch_rate: {SLOTS} slots at {p} positions (fill {:?})",
            fill.elapsed()
        );
        let mut one = Duration::ZERO;
        for n in COUNTS {
            let run = |pass: &mut Pass<'_>| {
                if n == 1 {
                    let at = pass.slots[0].position;
                    pass.run_slot(0, 3, &[token(0, at)], &[0]).unwrap();
                } else {
                    let rows: Vec<(usize, u32)> = (0..n).map(|s| (s, token(s, pass.slots[s].position))).collect();
                    pass.run_batch(3, &rows).unwrap();
                }
            };
            for _ in 0..2 {
                run(&mut pass);
            }
            let started = Instant::now();
            for _ in 0..STEPS {
                run(&mut pass);
            }
            let wall = started.elapsed() / STEPS as u32;
            if n == 1 {
                one = wall;
            }
            let ms = wall.as_secs_f64() * 1e3;
            let rate = n as f64 / wall.as_secs_f64();
            let speedup = rate * one.as_secs_f64();
            eprintln!(
                "TABLE positions={p} rows={n} step_ms={ms:.1} tok_s={rate:.1} ms_per_row={:.1} speedup={speedup:.2}",
                ms / n as f64
            );
        }
    }
}
