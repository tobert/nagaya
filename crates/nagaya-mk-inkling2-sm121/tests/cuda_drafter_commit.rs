//! Card gates of the drafter's commit with the real weights (DFlash2 design, stage c1). They need the trunk
//! (`INKLING2_MODEL_DIR`) and the drafter (`DFLASH2_DIR`, `incoai/Inkling-2-Mini-DFlash2` rev 4f9088ea), and skip when
//! either is absent (`NAGAYA_REQUIRE_MODELS` makes an absence fail).
//!
//! - `commits_of_any_cut_and_grid_give_the_same_ring`: the ring rows of 512 positions are bit equal whether the taps of
//!   one trunk pass of 512 rows are committed at once, or replayed into the tap region and committed in cuts of 8, 1 or
//!   3 rows, and at the grid widths 48, 24, 7 and 1 of the drafter.
//! - `trunk_taps_of_decode_steps_against_a_block` (ignored; a measure for the report): where the trunk's taps of passes
//!   of 16, 8 and 1 rows differ from those of one block of 512 rows.
//! - `export_commits_for_the_oracle` (`DRAFTER_COMMIT_OUT`, `MTP_TEXTS`, `MTP_NAMES`; skips when unset): the texts run in
//!   blocks of 512 rows with a commit after each block, and `NAME.safetensors` gets the `f32` features of every position
//!   (`feat [T, 4, 2304]`, the input of the oracle) and the committed ring rows (`k`, `v` `[5, T, 8, 128]` `bf16`).
//!   `tools/inkling2_dflash2_commit_check.py` compares them with the oracle's `context_kv` within the design's
//!   tolerance: that is the numeric gate of the commit.
//! - `the_engine_commits_the_pending_rows_before_each_trunk_launch`: through the `Engine` calls, a pass at 3 cycles
//!   leaves its rows pending, the next pass or batch of any slot commits them first, and the rows of one text at the
//!   same positions are the same bits in two slots.
//!
//! `NAGAYA_TEST_CARDS=<pci> INKLING2_MODEL_DIR=<folder> DFLASH2_DIR=<folder> cargo test --release -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_drafter_commit -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;
mod engine_support;

use std::path::PathBuf;

use nagaya_abi::{Engine, Slots};
use nagaya_mk_cuda::INKLING2_DRAFTER_CUBIN;
use nagaya_mk_cuda::protocol::{DRAFT_HEAD_DIM, DRAFT_KV_HEADS, DRAFT_LAYERS, DRAFT_RING_ROWS};
use nagaya_mk_inkling2_sm121::drafter::commit::{Drafter, TapSource, TrunkSource};
use nagaya_mk_inkling2_sm121::drafter::context::Pending;
use nagaya_mk_inkling2_sm121::pass::step::{Pass, PassConfig, TapRows};
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec::{self, HIDDEN, tap_plane_offset, tap_rf_offset};

const SEQ: usize = 4096;

fn dirs(who: &str) -> Option<(PathBuf, PathBuf)> {
    let model = engine_support::model_dir(who)?;
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    match std::env::var_os("DFLASH2_DIR") {
        Some(d) if PathBuf::from(&d).join("model.safetensors").exists() => Some((model, d.into())),
        _ => {
            assert!(
                !require,
                "DFLASH2_DIR has no model.safetensors and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("{who}: skipped, DFLASH2_DIR has no drafter");
            None
        }
    }
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect()
}

fn open_pass<'d>(dev: &'d nagaya_mk_cuda::driver::CudaDevice, weights: &'d DeviceWeights<'d>) -> Pass<'d> {
    let config = PassConfig {
        seqs: vec![SEQ],
        max_rows: 512,
        max_cycles: 3,
        profile: false,
        format: nagaya_mk_cuda::attn::CacheFormat::F32,
    };
    Pass::open_with_taps(dev, weights, &config).unwrap_or_else(|e| panic!("{e}"))
}

fn tap_source(pass: &Pass<'_>, weights: &DeviceWeights<'_>) -> TapSource {
    let (region, max_rows) = pass.tap_region().expect("the pass has taps");
    TapSource {
        region,
        max_rows,
        final_norm: weights.norm_bf16.ptr(),
    }
}

fn trunk_source(weights: &DeviceWeights<'_>) -> TrunkSource {
    TrunkSource {
        embed: weights.embed.ptr(),
        embed_norm: weights.embed_norm.ptr(),
        head: weights.head.ptr(),
    }
}

/// Run `ids` from position 0 in passes of `cut` rows at 3 cycles, and commit each pass. Gives the features (`f32`,
/// `[T][4][HIDDEN]`) when `norm` is given.
fn run_and_commit(
    pass: &mut Pass<'_>,
    drafter: &mut Drafter<'_>,
    ids: &[u32],
    cut: usize,
    norm: Option<&[f32]>,
) -> Vec<f32> {
    pass.slots[0].zero().unwrap();
    let mut feat = Vec::new();
    let mut at = 0;
    for block in ids.chunks(cut) {
        pass.run_slot(0, 3, block, &[]).unwrap_or_else(|e| panic!("{e}"));
        if let Some(norm) = norm {
            let taps = pass.tap_rows(block.len()).unwrap();
            for r in 0..block.len() {
                for plane in taps.features(r, norm) {
                    feat.extend(plane);
                }
            }
        }
        drafter
            .commit(0, at as u64, block.len())
            .unwrap_or_else(|e| panic!("{e}"));
        at += block.len();
    }
    feat
}

/// Write the taps of rows `from .. from + n` of `taps` (a call of `taps.rows` rows) into rows `0 .. n` of the tap region,
/// as a trunk pass of those `n` rows would leave them.
fn replay_taps(dev: &nagaya_mk_cuda::driver::CudaDevice, source: TapSource, taps: &TapRows, from: usize, n: usize) {
    let write = |at: u64, values: &[f32]| unsafe {
        dev.copy_htod(at, values.as_ptr().cast(), values.len() * 4)
            .expect("write the tap region")
    };
    for plane in 0..3 {
        let rows = &taps.visits[(plane * taps.rows + from) * HIDDEN..(plane * taps.rows + from + n) * HIDDEN];
        write(source.region + tap_plane_offset(plane, source.max_rows) as u64, rows);
    }
    write(
        source.region + tap_plane_offset(3, source.max_rows) as u64,
        &taps.last[from * HIDDEN..(from + n) * HIDDEN],
    );
    write(
        source.region + tap_rf_offset(source.max_rows) as u64,
        &taps.last_rf[from..from + n],
    );
}

/// The drafter's own bits do not depend on the cut of the commits or on its grid (design 4.4, the gate of c1). The taps
/// of one trunk pass of 512 rows are replayed into the tap region in cuts of 8 and of 1 rows and committed at their
/// positions, so every cut commits the same taps: only the drafter's ops can move a bit. (Whether the trunk's own taps
/// of decode steps equal those of a block is the trunk's rule 4, measured by `trunk_taps_of_decode_steps_against_a_block`.)
#[test]
fn commits_of_any_cut_and_grid_give_the_same_ring() {
    let Some((model, dflash)) = dirs("commits_of_any_cut_and_grid_give_the_same_ring") else {
        return;
    };
    let _guard = engine_support::watchdog(std::time::Duration::from_secs(600), "cuda_drafter_commit");
    let mut dev = common::gpu::open();
    dev.load_drafter_cubin(INKLING2_DRAFTER_CUBIN).unwrap();
    let weights = DeviceWeights::load(&dev, &model, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = open_pass(&dev, &weights);
    let source = tap_source(&pass, &weights);
    let mut drafter = Drafter::open(&dev, &dflash, 1, source, trunk_source(&weights)).unwrap_or_else(|e| panic!("{e}"));
    let ids: Vec<u32> = (0..512u32).map(|i| (i * 7919 + 13) % 200_000).collect();

    run_and_commit(&mut pass, &mut drafter, &ids, 512, None);
    let whole = drafter.ring_bytes(0).unwrap();
    let taps = pass.tap_rows(512).unwrap();
    // 512 positions of 5 layers x (K, V) x 8 heads: the rows are written, the rows past them are not.
    let row = |ring: &[u8], l: usize, v: usize, h: usize, p: usize| {
        let at = ((((l * 2 + v) * DRAFT_KV_HEADS + h) * DRAFT_RING_ROWS + p) * DRAFT_HEAD_DIM) * 2;
        ring[at..at + DRAFT_HEAD_DIM * 2].to_vec()
    };
    assert!(
        row(&whole, 4, 0, 7, 511).iter().any(|b| *b != 0),
        "the commit wrote the last row"
    );
    assert!(
        row(&whole, 0, 1, 0, 512).iter().all(|b| *b == 0),
        "the commit wrote past its rows"
    );
    println!(
        "the list of a commit of 512 rows plans {} tasks",
        drafter.planned_tasks()
    );
    for grid in [24, 7, 1] {
        drafter.zero_rings().unwrap();
        drafter.grid = grid;
        drafter.commit(0, 0, 512).unwrap();
        assert!(
            drafter.ring_bytes(0).unwrap() == whole,
            "grid {grid} gives other ring bits than grid 48"
        );
    }
    drafter.grid = dev.sm_count();
    for cut in [8, 1, 3] {
        drafter.zero_rings().unwrap();
        let started = std::time::Instant::now();
        let mut at = 0;
        while at < 512 {
            let n = cut.min(512 - at);
            replay_taps(&dev, source, &taps, at, n);
            drafter.commit(0, at as u64, n).unwrap_or_else(|e| panic!("{e}"));
            at += n;
        }
        println!(
            "512 positions in commits of {cut}: {:.1} s; the last commit took {:?}",
            started.elapsed().as_secs_f64(),
            drafter.last_wall
        );
        assert!(
            drafter.ring_bytes(0).unwrap() == whole,
            "commits of {cut} rows of the same taps give other ring bits than one of 512"
        );
    }
}

/// A measure for the report, not a gate of the drafter (ignored): do the trunk's taps of 512 decode steps equal the taps
/// of one block of 512 rows? The first card run of stage c1 found the commits of 1-row passes differ from those of a
/// block of 512 while passes of 8 rows matched; this names where the taps differ. Run with `--ignored`.
#[test]
#[ignore]
fn trunk_taps_of_decode_steps_against_a_block() {
    let Some((model, _)) = dirs("trunk_taps_of_decode_steps_against_a_block") else {
        return;
    };
    let dev = common::gpu::open();
    let weights = DeviceWeights::load(&dev, &model, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let norm = bf16_to_f32(&weights.norm_bf16.read(0, weights.norm_bf16.bytes()).unwrap());
    let mut pass = open_pass(&dev, &weights);
    let ids: Vec<u32> = (0..512u32).map(|i| (i * 7919 + 13) % 200_000).collect();
    let features = |pass: &mut Pass<'_>, cut: usize| -> Vec<f32> {
        pass.slots[0].zero().unwrap();
        let mut feat = Vec::new();
        for block in ids.chunks(cut) {
            pass.run_slot(0, 3, block, &[]).unwrap_or_else(|e| panic!("{e}"));
            let taps = pass.tap_rows(block.len()).unwrap();
            for r in 0..block.len() {
                for plane in taps.features(r, &norm) {
                    feat.extend(plane);
                }
            }
        }
        feat
    };
    let block = features(&mut pass, 512);
    for cut in [16, 8, 1] {
        let steps = features(&mut pass, cut);
        let mut differ = Vec::new();
        let mut worst: f32 = 0.0;
        for p in 0..512 {
            for tap in 0..4 {
                let at = (p * 4 + tap) * HIDDEN;
                let (a, b) = (&block[at..at + HIDDEN], &steps[at..at + HIDDEN]);
                if a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
                    differ.push((p, tap));
                    worst = a.iter().zip(b).fold(worst, |m, (x, y)| m.max((x - y).abs()));
                }
            }
        }
        println!(
            "passes of {cut} rows: {} of 2048 tap rows differ from the block of 512; the first {:?}; the largest gap {worst:e}",
            differ.len(),
            differ.first()
        );
    }
}

#[test]
fn export_commits_for_the_oracle() {
    let (Ok(out), Ok(texts), Ok(names)) = (
        std::env::var("DRAFTER_COMMIT_OUT"),
        std::env::var("MTP_TEXTS"),
        std::env::var("MTP_NAMES"),
    ) else {
        eprintln!("export_commits_for_the_oracle: skipped, DRAFTER_COMMIT_OUT, MTP_TEXTS or MTP_NAMES is not set");
        return;
    };
    let Some((model, dflash)) = dirs("export_commits_for_the_oracle") else {
        return;
    };
    let _guard = engine_support::watchdog(std::time::Duration::from_secs(900), "cuda_drafter_commit export");
    let all: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&texts).unwrap()).unwrap();
    let mut dev = common::gpu::open();
    dev.load_drafter_cubin(INKLING2_DRAFTER_CUBIN).unwrap();
    let weights = DeviceWeights::load(&dev, &model, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let norm = bf16_to_f32(&weights.norm_bf16.read(0, weights.norm_bf16.bytes()).unwrap());
    let mut pass = open_pass(&dev, &weights);
    let mut drafter = Drafter::open(&dev, &dflash, 1, tap_source(&pass, &weights), trunk_source(&weights))
        .unwrap_or_else(|e| panic!("{e}"));
    for name in names.split(',') {
        let text = all
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("no text {name} in MTP_TEXTS"));
        let ids: Vec<u32> = text["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let t = ids.len();
        assert!(
            t <= DRAFT_RING_ROWS,
            "{name} has {t} ids, and the ring holds {DRAFT_RING_ROWS} positions"
        );
        drafter.zero_rings().unwrap();
        let feat = run_and_commit(&mut pass, &mut drafter, &ids, 512, Some(&norm));
        let ring = drafter.ring_bytes(0).unwrap();
        // [layer][K | V][head][row][128] -> k and v of [layer][position][head][128].
        let mut kv = [Vec::new(), Vec::new()];
        for (v, plane) in kv.iter_mut().enumerate() {
            for l in 0..DRAFT_LAYERS {
                for p in 0..t {
                    for h in 0..DRAFT_KV_HEADS {
                        let at = ((((l * 2 + v) * DRAFT_KV_HEADS + h) * DRAFT_RING_ROWS + p) * DRAFT_HEAD_DIM) * 2;
                        plane.extend_from_slice(&ring[at..at + DRAFT_HEAD_DIM * 2]);
                    }
                }
            }
        }
        let feat_bytes: Vec<u8> = feat.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (fl, kl) = (feat_bytes.len(), kv[0].len());
        let header = serde_json::json!({
            "feat": {"dtype": "F32", "shape": [t, 4, HIDDEN], "data_offsets": [0, fl]},
            "k": {"dtype": "BF16", "shape": [DRAFT_LAYERS, t, DRAFT_KV_HEADS, DRAFT_HEAD_DIM], "data_offsets": [fl, fl + kl]},
            "v": {"dtype": "BF16", "shape": [DRAFT_LAYERS, t, DRAFT_KV_HEADS, DRAFT_HEAD_DIM], "data_offsets": [fl + kl, fl + 2 * kl]},
        })
        .to_string();
        let pad = (8 - header.len() % 8) % 8;
        let mut file = Vec::new();
        file.extend_from_slice(&((header.len() + pad) as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend(std::iter::repeat_n(b' ', pad));
        file.extend_from_slice(&feat_bytes);
        file.extend_from_slice(&kv[0]);
        file.extend_from_slice(&kv[1]);
        std::fs::write(format!("{out}/{name}.safetensors"), file).unwrap();
        println!("{name}: {t} positions committed and written");
    }
}

/// Mutation target of the design (c1): the flush skipped before a batch.
#[test]
fn the_engine_commits_the_pending_rows_before_each_trunk_launch() {
    let Some((model, dflash)) = dirs("the_engine_commits_the_pending_rows_before_each_trunk_launch") else {
        return;
    };
    let _guard = engine_support::watchdog(std::time::Duration::from_secs(600), "cuda_drafter_commit engine");
    let config = engine_support::config(&model, &[SEQ, SEQ], spec::DEFAULT_CACHE);
    let mut engine = nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine::open_with_drafter(
        config,
        &nagaya_mk_cuda::test_cards::card(),
        &dflash,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let chat = engine_support::chat_ids();
    let ids = engine_support::ids_of(&chat, 0, 0, 100);
    let pass = |engine: &mut nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine,
                segments: Vec<nagaya_abi::Segment>| {
        engine.pass(&segments, &[]).unwrap_or_else(|e| panic!("{}", e.message));
    };
    pass(&mut engine, vec![engine_support::segment(0, 0, &ids, vec![99], None)]);
    let context =
        |engine: &nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine| engine.drafter_context().unwrap().clone();
    assert_eq!(engine.drafter_commits(), Some(0), "a pass leaves its rows pending");
    assert_eq!(
        context(&engine).pending(),
        Some(Pending {
            slot: 0,
            pos0: 0,
            rows: 100
        })
    );
    // A batch of two rows commits the pending rows first; its own rows have no taps.
    let first = engine_support::ids_of(&chat, 1, 0, 1);
    pass(
        &mut engine,
        vec![
            engine_support::segment(0, 100, &first, vec![100], None),
            engine_support::segment(1, 0, &first, vec![0], None),
        ],
    );
    assert_eq!(
        engine.drafter_commits(),
        Some(1),
        "the batch committed the rows before its launch"
    );
    let c = context(&engine);
    assert_eq!((c.pending(), c.draft_from(0), c.draft_from(1)), (None, 101, 1));
    // The same text at the same positions in slot 1, committed before a pass of slot 0: the same ring rows.
    assert_eq!(engine.slot_clear(1), nagaya_abi::WriteResult::Ok);
    pass(&mut engine, vec![engine_support::segment(1, 0, &ids, vec![99], None)]);
    pass(
        &mut engine,
        vec![engine_support::segment(0, 101, &first, vec![101], None)],
    );
    assert_eq!(engine.drafter_commits(), Some(2));
    let c = context(&engine);
    assert_eq!(
        (c.pending(), c.draft_from(1)),
        (
            Some(Pending {
                slot: 0,
                pos0: 101,
                rows: 1
            }),
            0
        )
    );
    let (ring0, ring1) = (engine.drafter_ring(0).unwrap(), engine.drafter_ring(1).unwrap());
    // A pass at 1 cycle writes no taps: it commits the rows before it, and its slot's context starts after it.
    assert_eq!(engine.slot_clear(1), nagaya_abi::WriteResult::Ok);
    pass(
        &mut engine,
        vec![engine_support::segment(1, 0, &ids[..10], vec![9], Some(1))],
    );
    let c = context(&engine);
    assert_eq!(engine.drafter_commits(), Some(3));
    // Slot 0's context starts at 101, after its batch row at 100, which wrote no taps.
    assert_eq!((c.pending(), c.draft_from(0), c.draft_from(1)), (None, 101, 10));
    let rows = |ring: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        for lvh in 0..DRAFT_LAYERS * 2 * DRAFT_KV_HEADS {
            let at = lvh * DRAFT_RING_ROWS * DRAFT_HEAD_DIM * 2;
            out.extend_from_slice(&ring[at..at + 100 * DRAFT_HEAD_DIM * 2]);
        }
        out
    };
    assert!(
        rows(&ring0).iter().any(|b| *b != 0),
        "the rows of slot 0 are in its ring"
    );
    assert!(
        rows(&ring0) == rows(&ring1),
        "the same text at the same positions gives other ring rows in two slots"
    );
    assert!(engine.close() == 0, "the engine left device buffers");
}
