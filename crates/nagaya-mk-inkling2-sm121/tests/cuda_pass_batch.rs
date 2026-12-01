//! GPU gates of a batch of decode rows (`Pass::run_batch`, milestone 37 step 12): one token on each of 1 to 8 slots in
//! one launch.
//!
//! Each gate opens 16 slots: slots 0 to 7 take the batches, and slot `s + 8` is the twin of slot `s`. A twin gets the
//! same prefix and then the same tokens, each one as a pass alone (`Pass::run_slot`, the plain form, at the width of the
//! GPU). The slots alternate two lengths, so the full planes differ, and the prefixes put the rows of a batch at the
//! positions 0 to 3, past the window (1,100) and past a wrap of the ring of 1,536 rows (1,600, 1,700 and 2,000).
//!
//! - Each row of a batch gives the logits of its twin, bit for bit, and after the steps each slot holds the planes and
//!   the conv states of its twin. A later step reads the cache and the conv state that a batch wrote.
//! - The batches are of 1 row (the rows form at 1 row against the plain form), 2, 3 and 8 rows, with the rows given out of
//!   the order of their slots, at the grids of `common::gpu::GRIDS`.
//! - A batch leaves the slots outside it as they were, and the poison of one slot stays on it. A batch refuses a full slot
//!   and more rows than the pass holds.
//! - A row at the top of a band of the widened chunk of a full run (12,287 and 24,575: 48 chunks, more than at the last
//!   position of its slot) has the bits of its step alone.
//! - A batch after a block of 16 rows at depth (the split mode of the attention) has the bits of its steps alone: the
//!   regions of the rows do not share a byte with the scratch of a block.
//! - Cycles 1, 3 and 5; cache formats f32, bf16 and e4m3; the MXFP8 dense cubins with e4m3 and f32.
//! - The ring of a batch has the count of tasks of `layout::batch_task_count`; 8 rows at 5 cycles fit the ring.
//!
//! The run of a lane takes the reduced form: the `e4m3` cache, the grids 48 and 7, and 8 rows (with the refusals, the
//! full slot and the band tops). `NAGAYA_FULL_MATRIX=1` runs the whole matrix above, as the final run of a step does.
//!
//! `INKLING2_MODEL_DIR=<folder> INKLING2_GOLDEN_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_pass_batch -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;

use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::repack::DenseFormat;
use nagaya_mk_inkling2_sm121::pass::layout::batch_task_count;
use nagaya_mk_inkling2_sm121::pass::step::{Pass, PassConfig};
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec::{self, LOGITS};

/// The slots that take the batches; slot `s + TWINS` is the twin of slot `s`.
const TWINS: usize = 8;

/// The length of slot `s`: two lengths, so that the full planes of two rows differ.
fn seq_of(s: usize) -> usize {
    if s.is_multiple_of(2) { 4096 } else { 2048 }
}

/// The prefix of slot `s` (and of its twin): its first row in a batch is at this position.
const PREFIX: [usize; TWINS] = [2000, 0, 1, 1100, 2, 1600, 3, 1700];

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

/// True when `NAGAYA_FULL_MATRIX=1` asks for the whole matrix of the gate.
fn full_matrix() -> bool {
    std::env::var("NAGAYA_FULL_MATRIX").is_ok_and(|v| v == "1")
}

/// The grids of a run: every grid of `common::gpu::GRIDS`, or 48 and 7 in the reduced form.
fn grids() -> Vec<u32> {
    if full_matrix() {
        common::gpu::GRIDS.to_vec()
    } else {
        vec![48, 7]
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One hash for each buffer of each state of slot `slot`: the two planes and the conv state.
fn snapshot(pass: &Pass<'_>, slot: usize) -> Vec<[u8; 32]> {
    let mut out = Vec::new();
    for run in &pass.slots[slot].runs {
        for buf in [&run.k_plane, &run.v_plane, &run.conv] {
            out.push(*blake3::hash(&buf.read(0, buf.bytes()).unwrap()).as_bytes());
        }
    }
    out
}

/// The device and the weights of a cache format and a dense format.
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

/// The token of slot `s` at position `at`: other slots hold other tokens.
fn token(chat: &[u32], s: usize, at: usize) -> u32 {
    chat[(at * 7 + 3 + (s % TWINS) * 5) % chat.len()]
}

/// A pass of 16 slots; each slot and its twin hold their prefix, written in blocks of up to 512 rows with no logits.
fn rig<'d>(
    dev: &'d CudaDevice,
    weights: &'d DeviceWeights<'d>,
    format: CacheFormat,
    max_cycles: usize,
    chat: &[u32],
) -> Pass<'d> {
    let seqs: Vec<usize> = (0..2 * TWINS).map(|s| seq_of(s % TWINS)).collect();
    let mut pass = Pass::open(
        dev,
        weights,
        &PassConfig {
            seqs,
            max_rows: 512,
            max_cycles,
            profile: false,
            format,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for s in 0..2 * TWINS {
        let prefix = PREFIX[s % TWINS];
        let mut at = 0;
        while at < prefix {
            let rows = (prefix - at).min(512);
            let ids: Vec<u32> = (at..at + rows).map(|p| token(chat, s, p)).collect();
            pass.run_slot(s, max_cycles, &ids, &[])
                .unwrap_or_else(|e| panic!("{e}"));
            at += rows;
        }
        assert_eq!(pass.slots[s].position, prefix);
    }
    pass
}

/// What a batch call showed of its ring: the count of tasks and the host time of its build (zero for a ring it found).
struct Ring {
    tasks: usize,
    build: std::time::Duration,
}

/// One batch step on `rows` (slots below `TWINS`, in the order given) at `cycles` and the width `grid`, then the same token
/// of each row on its twin as a pass alone at the width of the GPU. Each row must give the logits of its twin.
fn step(pass: &mut Pass<'_>, chat: &[u32], rows: &[usize], cycles: usize, grid: u32, what: &str) -> Ring {
    let batch: Vec<(usize, u32)> = rows
        .iter()
        .map(|s| (*s, token(chat, *s, pass.slots[*s].position)))
        .collect();
    pass.grid = grid;
    let got = pass.run_batch(cycles, &batch).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(got.len(), rows.len() * LOGITS, "{what}");
    let ring = Ring {
        tasks: pass.planned_tasks(),
        build: pass.host.build,
    };
    pass.grid = 48;
    for (i, (s, id)) in batch.iter().enumerate() {
        let twin = s + TWINS;
        assert_eq!(pass.slots[twin].position + 1, pass.slots[*s].position, "{what}");
        let want = pass.run_slot(twin, cycles, &[*id], &[0]).unwrap();
        assert_eq!(
            bits(&got[i * LOGITS..(i + 1) * LOGITS]),
            bits(&want),
            "{what}: row {i} (slot {s}, position {}) differs from its step alone",
            pass.slots[twin].position - 1
        );
    }
    ring
}

/// After the steps, each slot holds the planes and the conv states of its twin.
fn same_as_twins(pass: &Pass<'_>, what: &str) {
    for s in 0..TWINS {
        assert_eq!(
            pass.slots[s].position,
            pass.slots[s + TWINS].position,
            "{what}: slot {s}"
        );
        assert!(
            snapshot(pass, s) == snapshot(pass, s + TWINS),
            "{what}: slot {s} differs from its twin after the steps"
        );
    }
}

#[test]
fn each_row_of_a_batch_has_the_bits_of_its_step_alone_at_every_grid() {
    let Some(dir) = model_dir("cuda_pass_batch") else {
        return;
    };
    let chat = chat_ids();
    // The full matrix runs the oracle format; the reduced form runs the format of the deploy.
    let format = if full_matrix() {
        CacheFormat::F32
    } else {
        CacheFormat::E4m3
    };
    let dev = common::gpu::open_cache(format);
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = rig(&dev, &weights, format, 3, &chat);
    let live = dev.live_buffers();

    // A batch leaves every slot outside it as it was, the twins too.
    let rows = [5, 1];
    let outside: Vec<usize> = (0..2 * TWINS).filter(|s| !rows.contains(s)).collect();
    let before: Vec<_> = outside.iter().map(|s| snapshot(&pass, *s)).collect();
    step(&mut pass, &chat, &rows, 3, 48, "2 rows");
    // The twins of the batch moved in `step`; the others did not move.
    for (s, snap) in outside.iter().zip(&before) {
        if rows.iter().any(|r| r + TWINS == *s) {
            continue;
        }
        assert!(snapshot(&pass, *s) == *snap, "the batch of 2 rows moved slot {s}");
    }
    assert_eq!(dev.live_buffers(), live, "a batch allocated on the device");

    if full_matrix() {
        step(&mut pass, &chat, &[1], 3, 48, "the rows form at 1 row");
        step(&mut pass, &chat, &[6, 0, 3], 3, 48, "3 rows");
    }
    let eight = [7, 2, 4, 0, 6, 1, 5, 3];
    let mut planned = Vec::new();
    for grid in grids() {
        planned.push(step(&mut pass, &chat, &eight, 3, grid, &format!("8 rows at grid {grid}")).tasks);
    }
    // The rows in the order of their slots: the pass sorts the rows by slot, so this is the same ring.
    step(
        &mut pass,
        &chat,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        3,
        48,
        "8 rows in the order of the slots",
    );
    let planned = planned[0];
    eprintln!("8 rows at 3 cycles: {planned} tasks in the ring");
    assert_eq!(planned, batch_task_count(3, 8));
    assert_eq!(dev.live_buffers(), live, "a batch allocated on the device");
    same_as_twins(&pass, "3 cycles");

    // A refused batch changes nothing.
    let positions: Vec<usize> = pass.slots.iter().map(|s| s.position).collect();
    for (rows, text) in [
        (vec![(2, 1), (2, 1)], "both on slot 2"),
        (vec![(16, 1)], "names slot 16"),
        (vec![(0, u32::MAX)], "not in the vocabulary"),
        ((0..9).map(|s| (s, 1)).collect(), "from 1 to 8 rows"),
        (vec![], "from 1 to 8 rows"),
    ] {
        let e = pass.run_batch(3, &rows).unwrap_err();
        assert!(e.contains(text), "{rows:?}: {e}");
    }
    assert!(pass.run_batch(4, &[(0, 1)]).unwrap_err().contains("from 1 to 3 cycles"));
    pass.slots[3].poisoned = true;
    assert!(
        pass.run_batch(3, &[(0, 1), (3, 1)])
            .unwrap_err()
            .contains("slot 3 is poisoned")
    );
    let after: Vec<usize> = pass.slots.iter().map(|s| s.position).collect();
    assert_eq!(after, positions, "a refused batch moved a position");
    // The poison of one slot stays on that slot: the refusal poisons no other slot, and a batch without it runs.
    let poisoned: Vec<usize> = (0..2 * TWINS).filter(|s| pass.slots[*s].poisoned).collect();
    assert_eq!(poisoned, [3], "a refused batch poisoned another slot");
    step(&mut pass, &chat, &[5, 0], 3, 48, "2 rows beside a poisoned slot");
    let poisoned: Vec<usize> = (0..2 * TWINS).filter(|s| pass.slots[*s].poisoned).collect();
    assert_eq!(poisoned, [3], "a batch beside a poisoned slot changed a poison");
    pass.slots[3].poisoned = false;
    same_as_twins(&pass, "f32 after the refusals");
}

#[test]
fn a_batch_refuses_a_full_slot_and_more_rows_than_the_pass_holds() {
    let Some(dir) = model_dir("cuda_pass_batch") else {
        return;
    };
    let chat = chat_ids();
    let dev = common::gpu::open();
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    // A pass of 4 rows at most, with 5 slots of 16 positions.
    let mut pass = Pass::open(
        &dev,
        &weights,
        &PassConfig {
            seqs: vec![16; 5],
            max_rows: 4,
            max_cycles: 3,
            profile: false,
            format: CacheFormat::F32,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    // Slot 0 fills to its 16 positions in calls of the 4 rows that the pass holds.
    for at in (0..16).step_by(4) {
        let ids: Vec<u32> = (at..at + 4).map(|p| token(&chat, 0, p)).collect();
        pass.run_slot(0, 3, &ids, &[]).unwrap();
    }
    let e = pass.run_batch(3, &[(1, 1), (0, 1)]).unwrap_err();
    assert!(e.contains("slot 0 holds 16 positions"), "{e}");
    let e = pass
        .run_batch(3, &(0..5).map(|s| (s, 1)).collect::<Vec<_>>())
        .unwrap_err();
    assert!(e.contains("from 1 to 4 rows"), "{e}");
    let positions: Vec<usize> = pass.slots.iter().map(|s| s.position).collect();
    assert_eq!(positions, [16, 0, 0, 0, 0], "a refused batch moved a position");
    // 4 rows run.
    let got = pass
        .run_batch(3, &(1..5).map(|s| (s, token(&chat, s, 0))).collect::<Vec<_>>())
        .unwrap();
    assert_eq!(got.len(), 4 * LOGITS);
}

#[test]
fn a_row_at_the_top_of_a_band_of_the_widened_chunk_has_the_bits_of_its_step_alone() {
    let Some(dir) = model_dir("cuda_pass_batch") else {
        return;
    };
    let chat = chat_ids();
    let dev = common::gpu::open_cache(CacheFormat::E4m3);
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    // Slots 0 and 1 take the batch, and slots 2 and 3 are their twins. A decode row of a full run has 48 chunks at
    // 12,287 and 24,575, the top of a band, and the last position of these slots has fewer: the scratch of a row must
    // hold the most (review of step 12).
    let seqs = [16_384, 32_768, 16_384, 32_768];
    let prefix = [12_287, 24_575];
    let mut pass = Pass::open(
        &dev,
        &weights,
        &PassConfig {
            seqs: seqs.to_vec(),
            max_rows: 512,
            max_cycles: 3,
            profile: false,
            format: CacheFormat::E4m3,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for s in 0..4 {
        let end = prefix[s % 2];
        let mut at = 0;
        while at < end {
            let rows = (end - at).min(512);
            let ids: Vec<u32> = (at..at + rows).map(|p| token(&chat, s % 2, p)).collect();
            pass.run_slot(s, 3, &ids, &[]).unwrap_or_else(|e| panic!("{e}"));
            at += rows;
        }
    }
    // Two steps: at the top of the band, then the first position of the next band.
    for i in 0..2 {
        let batch: Vec<(usize, u32)> = (0..2).map(|s| (s, token(&chat, s, pass.slots[s].position))).collect();
        let got = pass.run_batch(3, &batch).unwrap_or_else(|e| panic!("step {i}: {e}"));
        for (r, (s, id)) in batch.iter().enumerate() {
            let want = pass.run_slot(s + 2, 3, &[*id], &[0]).unwrap();
            assert_eq!(
                bits(&got[r * LOGITS..(r + 1) * LOGITS]),
                bits(&want),
                "step {i}: the row of slot {s} at {} differs from its step alone",
                pass.slots[*s].position - 1
            );
        }
    }
    for s in 0..2 {
        assert!(
            snapshot(&pass, s) == snapshot(&pass, s + 2),
            "slot {s} differs from its twin"
        );
    }
    eprintln!("rows at 12,287 and 24,575 and the next positions have the bits of their steps alone");
}

#[test]
fn a_batch_after_a_block_of_16_rows_at_depth_has_the_bits_of_its_steps_alone() {
    let Some(dir) = model_dir("cuda_pass_batch") else {
        return;
    };
    let chat = chat_ids();
    let dev = common::gpu::open_cache(CacheFormat::E4m3);
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    // Slots 0 and 1 take the batch, and slots 2 and 3 are their twins. Slot 0 ends its prefix with a block of 16 rows
    // at 4,080 (the split mode of the attention, 16 chunks). In slots of 8,192 its partials end at 3,244,128 bytes, past
    // the 2,162,944 bytes of the region of a decode row, so they reached the counters of row 1 while the regions shared
    // bytes with the scratch of a block (rows 1 to 7 at more depth). Row 1 of the next batch then never merged its
    // attention (found 2026-11-30). The layout test `the_attention_rows_of_a_batch_lie_past_the_scratch_of_a_block`
    // guards the layout itself, whatever value a block leaves in the counters.
    let seqs = [8_192; 4];
    let mut pass = Pass::open(
        &dev,
        &weights,
        &PassConfig {
            seqs: seqs.to_vec(),
            max_rows: 512,
            max_cycles: 1,
            profile: false,
            format: CacheFormat::E4m3,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for s in [0, 2] {
        let mut at = 0;
        for rows in [512, 512, 512, 512, 512, 512, 512, 496, 16] {
            let ids: Vec<u32> = (at..at + rows).map(|p| token(&chat, 0, p)).collect();
            pass.run_slot(s, 1, &ids, &[]).unwrap_or_else(|e| panic!("{e}"));
            at += rows;
        }
        assert_eq!(pass.slots[s].position, 4_096);
    }
    for s in [1, 3] {
        let ids: Vec<u32> = (0..40).map(|p| token(&chat, 1, p)).collect();
        pass.run_slot(s, 1, &ids, &[]).unwrap_or_else(|e| panic!("{e}"));
    }
    for i in 0..2 {
        let batch: Vec<(usize, u32)> = (0..2).map(|s| (s, token(&chat, s, pass.slots[s].position))).collect();
        let got = pass.run_batch(1, &batch).unwrap_or_else(|e| panic!("step {i}: {e}"));
        for (r, (s, id)) in batch.iter().enumerate() {
            let want = pass.run_slot(s + 2, 1, &[*id], &[0]).unwrap();
            assert_eq!(
                bits(&got[r * LOGITS..(r + 1) * LOGITS]),
                bits(&want),
                "step {i}: row {r} (slot {s} at {}) differs from its step alone",
                pass.slots[*s].position - 1
            );
        }
    }
    for s in 0..2 {
        assert!(
            snapshot(&pass, s) == snapshot(&pass, s + 2),
            "slot {s} differs from its twin"
        );
    }
    eprintln!("a batch after a block of 16 rows at 4,080 has the bits of its steps alone");
}

#[test]
fn a_batch_has_the_bits_of_its_steps_alone_at_1_3_and_5_cycles() {
    let Some(dir) = model_dir("cuda_pass_batch") else {
        return;
    };
    let chat = chat_ids();
    let format = if full_matrix() {
        CacheFormat::F32
    } else {
        CacheFormat::E4m3
    };
    let dev = common::gpu::open_cache(format);
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = rig(&dev, &weights, format, 5, &chat);
    let lower: &[usize] = if full_matrix() { &[1, 3] } else { &[] };
    for &cycles in lower {
        step(
            &mut pass,
            &chat,
            &[4, 7, 1],
            cycles,
            48,
            &format!("3 rows at {cycles} cycles"),
        );
    }
    // 8 rows at 5 cycles: the most tasks and tables. The first call builds its ring cold.
    let eight = [3, 5, 7, 1, 0, 2, 4, 6];
    let cold = step(&mut pass, &chat, &eight, 5, 48, "8 rows at 5 cycles, cold");
    let planned = cold.tasks;
    pass.forget_rings();
    let again = step(&mut pass, &chat, &eight, 5, 48, "8 rows at 5 cycles, built again");
    let warm = step(&mut pass, &chat, &eight, 5, 48, "8 rows at 5 cycles, parked");
    eprintln!(
        "8 rows at 5 cycles: {planned} tasks in the ring; HostTime.build cold {:?}, after forget_rings {:?}, found {:?}",
        cold.build, again.build, warm.build
    );
    same_as_twins(&pass, "1, 3 and 5 cycles");
    assert_eq!(planned, batch_task_count(5, 8));
    assert!(planned < nagaya_mk_cuda::protocol::MAX_TASKS_PER_CARD);
}

#[test]
fn a_batch_has_the_bits_of_its_steps_alone_in_each_cache_format_and_the_mxfp8_dense_cubins() {
    let Some(dir) = model_dir("cuda_pass_batch") else {
        return;
    };
    let chat = chat_ids();
    let all = [
        (CacheFormat::Bf16, DenseFormat::Bf16),
        (CacheFormat::E4m3, DenseFormat::Bf16),
        (CacheFormat::E4m3, DenseFormat::Mxfp8),
        (CacheFormat::F32, DenseFormat::Mxfp8),
    ];
    // The reduced form runs the deploy config: the e4m3 cache with the MXFP8 dense cubins.
    let formats: &[(CacheFormat, DenseFormat)] = if full_matrix() { &all } else { &all[2..3] };
    for &(format, dense) in formats {
        let what = format!("{format:?} + {dense:?}");
        let dev = open(format, dense);
        let weights = DeviceWeights::load_with_dense(&dev, &dir, dense, |_| {}).unwrap_or_else(|e| panic!("{e}"));
        let mut pass = rig(&dev, &weights, format, 3, &chat);
        if full_matrix() {
            step(&mut pass, &chat, &[1], 3, 48, &format!("{what}: 1 row"));
            step(&mut pass, &chat, &[2, 7], 3, 48, &format!("{what}: 2 rows"));
            step(&mut pass, &chat, &[6, 0, 3], 3, 48, &format!("{what}: 3 rows"));
        }
        step(
            &mut pass,
            &chat,
            &[7, 2, 4, 0, 6, 1, 5, 3],
            3,
            7,
            &format!("{what}: 8 rows"),
        );
        same_as_twins(&pass, &what);
        eprintln!("{what}: each row of 1, 2, 3 and 8 rows has the bits of its step alone");
    }
}
