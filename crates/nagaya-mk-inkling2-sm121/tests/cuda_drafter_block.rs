//! Card gates of the drafter's block and drafts with the real weights (DFlash2 design, stages c2 and c3). They need the
//! trunk (`INKLING2_MODEL_DIR`) and the drafter (`DFLASH2_DIR`, `incoai/Inkling-2-Mini-DFlash2` rev 4f9088ea), and skip
//! when either is absent (`NAGAYA_REQUIRE_MODELS` makes an absence fail).
//!
//! - `drafts_are_the_same_bits_at_any_grid_and_with_the_fused_commit`: the drafts, the confidences, the residual rows
//!   of every layer and the top 16 of each step are bit equal at the grid widths 48, 24, 7 and 1 of the drafter; a draft
//!   whose launch commits the pending rows first gives the bits of a commit, then a draft; and a draft that misses those
//!   rows gives other drafts (the fused commit runs before the block reads the ring).
//! - `the_engine_drafts_after_committing_the_pending_rows`: `Inkling2Sm121Engine::draft_block` commits the rows that wait in
//!   the same launch, refuses an anchor out of the vocabulary with nothing taken, and refuses a poisoned slot.
//! - `export_drafts_for_the_oracle` (`DRAFTER_BLOCK_OUT`, `MTP_TEXTS`, `MTP_NAMES`; skips when unset): each text runs in
//!   passes of 512 rows with a commit after each, then the drafter drafts at every anchor of the text (`start` to the
//!   end). `NAME.safetensors` gets the drafts and confidences of every anchor, the residual rows of every stage of
//!   every 16th anchor (with their row factors and top 16, for diagnosis; the check does not read them), and the
//!   committed ring rows. `tools/inkling2_dflash2_block_check.py` compares them
//!   with the f32 oracle: that is the numeric gate of c2 and c3 (the rows within 1e-4 of their rms, 98% of first drafts
//!   equal, the acceptance within 0.05).
//! - `the_drafters_cost_by_depth` (ignored; a report, with the profile cubin): the wall time of a draft at 4K, 32K and
//!   128K positions, with and without a fused commit of 8 rows, the time of each op, and a decode step of the trunk at
//!   4K, so the cost reads in decode steps (the go or stop of c3: go at h <= 0.45).
//!
//! `NAGAYA_TEST_CARDS=<pci> INKLING2_MODEL_DIR=<folder> DFLASH2_DIR=<folder> cargo test --release -p
//!  nagaya-mk-inkling2-sm121 --features cuda --test cuda_drafter_block -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]
#![allow(clippy::needless_range_loop)]

mod common;
mod engine_support;

use std::path::PathBuf;
use std::time::Duration;

use nagaya_abi::{DraftError, Engine, Slots, State};
use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::protocol::{DRAFT_HEAD_DIM, DRAFT_KV_HEADS, DRAFT_LAYERS, DRAFT_RING_ROWS, DraftResult};
use nagaya_mk_cuda::{INKLING2_DRAFTER_CUBIN, INKLING2_DRAFTER_PROFILE_CUBIN};
use nagaya_mk_inkling2_sm121::drafter::commit::{Drafter, TapSource, TrunkSource};
use nagaya_mk_inkling2_sm121::drafter::draft::lo_of;
use nagaya_mk_inkling2_sm121::pass::step::{Pass, PassConfig};
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec::{self, HIDDEN};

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

/// The drafter cubin of the build, or the file that `NAGAYA_TEST_DRAFTER_CUBIN` names: a mutant cubin, so that a
/// mutation of a kernel is checked against the oracle's gate without a rebuild of the crate.
fn drafter_cubin() -> Vec<u8> {
    match std::env::var_os("NAGAYA_TEST_DRAFTER_CUBIN") {
        Some(path) => std::fs::read(&path).unwrap_or_else(|e| panic!("NAGAYA_TEST_DRAFTER_CUBIN {path:?}: {e}")),
        None => INKLING2_DRAFTER_CUBIN.to_vec(),
    }
}

fn open_pass<'d>(dev: &'d CudaDevice, weights: &'d DeviceWeights<'d>, seq: usize) -> Pass<'d> {
    let config = PassConfig {
        seqs: vec![seq],
        max_rows: 512,
        max_cycles: 3,
        profile: false,
        format: nagaya_mk_cuda::attn::CacheFormat::F32,
    };
    Pass::open_with_taps(dev, weights, &config).unwrap_or_else(|e| panic!("{e}"))
}

fn sources(pass: &Pass<'_>, weights: &DeviceWeights<'_>) -> (TapSource, TrunkSource) {
    let (region, max_rows) = pass.tap_region().expect("the pass has taps");
    (
        TapSource {
            region,
            max_rows,
            final_norm: weights.norm_bf16.ptr(),
        },
        TrunkSource {
            embed: weights.embed.ptr(),
            embed_norm: weights.embed_norm.ptr(),
            head: weights.head.ptr(),
        },
    )
}

/// Run `ids` from position 0 of slot 0 in passes of `cut` rows at 3 cycles, and commit each pass.
fn prefill(pass: &mut Pass<'_>, drafter: &mut Drafter<'_>, ids: &[u32], cut: usize) {
    pass.slots[0].zero().unwrap();
    let mut at = 0;
    for block in ids.chunks(cut) {
        pass.run_slot(0, 3, block, &[]).unwrap_or_else(|e| panic!("{e}"));
        drafter
            .commit(0, at as u64, block.len())
            .unwrap_or_else(|e| panic!("{e}"));
        at += block.len();
    }
}

/// The bits of a draft: the result, the residual rows and their factors, the candidates.
type DraftBits = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

fn bits(drafter: &Drafter<'_>, result: &DraftResult) -> DraftBits {
    let mut words: Vec<u32> = result.tokens.to_vec();
    words.push(result.status);
    words.extend(result.confidence.map(f32::to_bits));
    let (rows, rf) = drafter.block_rows().unwrap();
    let (vals, ids) = drafter.candidates().unwrap();
    let mut cand: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
    cand.extend(ids);
    (
        words,
        rows.iter().map(|v| v.to_bits()).collect(),
        rf.iter().map(|v| v.to_bits()).collect(),
        cand,
    )
}

fn synthetic_ids(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 7919 + 13) % 200_000).collect()
}

/// Design 4.4: the drafter's bits are a function of the weights, the ring rows, the anchor, `P` and `lo` only.
#[test]
fn drafts_are_the_same_bits_at_any_grid_and_with_the_fused_commit() {
    let Some((model, dflash)) = dirs("drafts_are_the_same_bits_at_any_grid_and_with_the_fused_commit") else {
        return;
    };
    let _guard = engine_support::watchdog(Duration::from_secs(900), "cuda_drafter_block bits");
    let mut dev = common::gpu::open();
    dev.load_drafter_cubin(&drafter_cubin()).unwrap();
    let weights = DeviceWeights::load(&dev, &model, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = open_pass(&dev, &weights, 4096);
    let (taps, trunk) = sources(&pass, &weights);
    let mut drafter = Drafter::open(&dev, &dflash, 1, taps, trunk).unwrap_or_else(|e| panic!("{e}"));
    let ids = synthetic_ids(600);
    prefill(&mut pass, &mut drafter, &ids, 512);
    for (anchor_pos, from) in [(1u64, 0u64), (300, 0), (599, 0), (599, 400)] {
        let anchor = ids[anchor_pos as usize];
        let lo = lo_of(from, anchor_pos);
        let mut first: Option<DraftBits> = None;
        for grid in common::gpu::GRIDS {
            drafter.grid = grid;
            let r = drafter
                .draft(0, None, anchor, anchor_pos, lo)
                .unwrap_or_else(|e| panic!("{e}"));
            let b = bits(&drafter, &r);
            match &first {
                None => {
                    println!(
                        "P {anchor_pos} lo {lo}: drafts {:?} confidences {:?}",
                        r.tokens, r.confidence
                    );
                    first = Some(b);
                }
                Some(f) => {
                    assert!(
                        f.0 == b.0,
                        "P {anchor_pos}: grid {grid} gives other drafts or confidences"
                    );
                    assert!(
                        f.1 == b.1 && f.2 == b.2,
                        "P {anchor_pos}: grid {grid} gives other residual rows"
                    );
                    assert!(f.3 == b.3, "P {anchor_pos}: grid {grid} gives other candidates");
                }
            }
        }
        drafter.grid = dev.sm_count();
    }

    // The fused commit: a pass of 88 rows whose rows wait, then one launch that commits them and drafts at 600.
    let anchor = 4242;
    let run_first = |pass: &mut Pass<'_>, drafter: &mut Drafter<'_>| {
        drafter.zero_rings().unwrap();
        pass.slots[0].zero().unwrap();
        pass.run_slot(0, 3, &ids[..512], &[]).unwrap();
        drafter.commit(0, 0, 512).unwrap();
        pass.run_slot(0, 3, &ids[512..], &[]).unwrap();
    };
    run_first(&mut pass, &mut drafter);
    let missing = drafter.draft(0, None, anchor, 600, lo_of(0, 600)).unwrap();
    let fused = drafter
        .draft(0, Some((0, 512, 88)), anchor, 600, lo_of(0, 600))
        .unwrap();
    let fused_bits = bits(&drafter, &fused);
    println!(
        "the list of a draft with a commit of 88 rows plans {} tasks at grid {}",
        drafter.planned_tasks(),
        drafter.grid
    );
    let fused_ring = drafter.ring_bytes(0).unwrap();
    run_first(&mut pass, &mut drafter);
    drafter.commit(0, 512, 88).unwrap();
    let apart = drafter.draft(0, None, anchor, 600, lo_of(0, 600)).unwrap();
    assert!(
        fused_bits == bits(&drafter, &apart),
        "a draft with its fused commit differs from a commit, then a draft"
    );
    assert!(
        fused_ring == drafter.ring_bytes(0).unwrap(),
        "the fused commit wrote other ring rows"
    );
    assert!(
        missing.tokens != fused.tokens || missing.confidence != fused.confidence,
        "a draft that misses 88 rows of its context gives the same drafts: the gate cannot see the fused commit"
    );
}

#[test]
fn the_engine_drafts_after_committing_the_pending_rows() {
    let Some((model, dflash)) = dirs("the_engine_drafts_after_committing_the_pending_rows") else {
        return;
    };
    let _guard = engine_support::watchdog(Duration::from_secs(600), "cuda_drafter_block engine");
    let config = engine_support::config(&model, &[4096, 4096], spec::DEFAULT_CACHE);
    let mut engine = nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine::open_with_drafter(
        config,
        &nagaya_mk_cuda::test_cards::card(),
        &dflash,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let chat = engine_support::chat_ids();
    let ids = engine_support::ids_of(&chat, 0, 0, 100);
    engine
        .pass(&[engine_support::segment(0, 0, &ids, vec![99], None)], &[])
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert!(engine.drafter_context().unwrap().pending().is_some());
    // A refused call takes nothing: the rows still wait.
    let Err(DraftError::Refused(refused)) = engine.draft_block(State::Slot(0), spec::LOGITS as u32) else {
        panic!("an anchor out of the vocabulary is refused");
    };
    assert!(refused.contains("anchor"), "{refused}");
    assert!(engine.drafter_context().unwrap().pending().is_some());
    assert_eq!(engine.drafter_commits(), Some(0));
    let r = engine
        .draft_block(State::Slot(0), ids[99])
        .unwrap_or_else(|e| panic!("{e:?}"));
    println!("the engine's draft after 100 rows: {:?} {:?}", r.tokens, r.confidence);
    assert_eq!(
        engine.drafter_commits(),
        Some(1),
        "the draft committed the rows that waited"
    );
    assert_eq!(engine.drafter_context().unwrap().pending(), None);
    assert!(r.tokens.iter().all(|t| (*t as usize) < spec::LOGITS));
    assert!(
        r.confidence
            .iter()
            .all(|c| (0.0..=1.0).contains(c) && *c >= 1.0 / 16.0 - 1e-6)
    );
    // The same draft again, with nothing pending, gives the same bits.
    let again = engine.draft_block(State::Slot(0), ids[99]).unwrap();
    assert_eq!((r.tokens.len(), r.confidence.len()), (7, 7));
    let bits = |c: &[f32]| c.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    assert_eq!(
        (&r.tokens, bits(&r.confidence)),
        (&again.tokens, bits(&again.confidence)),
        "the same draft again gives the same drafts and confidences"
    );
    engine.poison_for_test(1);
    assert!(matches!(engine.draft_block(State::Slot(1), 5), Err(DraftError::Refused(m)) if m.contains("poisoned")));
    assert!(engine.slot_clear(1) == nagaya_abi::WriteResult::Ok);
    assert!(engine.close() == 0, "the engine left device buffers");
}

#[test]
fn export_drafts_for_the_oracle() {
    let (Ok(out), Ok(texts), Ok(names)) = (
        std::env::var("DRAFTER_BLOCK_OUT"),
        std::env::var("MTP_TEXTS"),
        std::env::var("MTP_NAMES"),
    ) else {
        eprintln!("export_drafts_for_the_oracle: skipped, DRAFTER_BLOCK_OUT, MTP_TEXTS or MTP_NAMES is not set");
        return;
    };
    let Some((model, dflash)) = dirs("export_drafts_for_the_oracle") else {
        return;
    };
    let _guard = engine_support::watchdog(Duration::from_secs(1800), "cuda_drafter_block export");
    let all: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&texts).unwrap()).unwrap();
    let mut dev = common::gpu::open();
    dev.load_drafter_cubin(&drafter_cubin()).unwrap();
    let weights = DeviceWeights::load(&dev, &model, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = open_pass(&dev, &weights, 4096);
    let (taps, trunk) = sources(&pass, &weights);
    let mut drafter = Drafter::open(&dev, &dflash, 1, taps, trunk).unwrap_or_else(|e| panic!("{e}"));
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
        let start = text["start"].as_u64().unwrap() as usize;
        let t = ids.len();
        assert!(
            t <= DRAFT_RING_ROWS,
            "{name} has {t} ids, and the ring holds {DRAFT_RING_ROWS}"
        );
        drafter.zero_rings().unwrap();
        prefill(&mut pass, &mut drafter, &ids, 512);
        let started = std::time::Instant::now();
        let (mut anchors, mut drafts, mut conf) = (Vec::new(), Vec::new(), Vec::new());
        let (mut trace_anchors, mut trace, mut trace_rf, mut top_vals, mut top_ids) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for a in start..t - 1 {
            let r = drafter
                .draft(0, None, ids[a], a as u64, lo_of(0, a as u64))
                .unwrap_or_else(|e| panic!("{name} anchor {a}: {e}"));
            anchors.push(a as i32);
            drafts.extend(r.tokens.map(|x| x as i32));
            conf.extend(r.confidence);
            if (a - start).is_multiple_of(16) {
                let (rows, rf) = drafter.block_rows().unwrap();
                let (v, i) = drafter.candidates().unwrap();
                trace_anchors.push(a as i32);
                trace.extend(rows);
                trace_rf.extend(rf);
                top_vals.extend(v);
                top_ids.extend(i.iter().map(|x| *x as i32));
            }
        }
        let per = started.elapsed().as_secs_f64() * 1e3 / anchors.len() as f64;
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
        let (a, b) = (anchors.len(), trace_anchors.len());
        let le = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let lf = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("anchors", "I32", vec![a], le(&anchors)),
            ("drafts", "I32", vec![a, 7], le(&drafts)),
            ("conf", "F32", vec![a, 7], lf(&conf)),
            ("trace_anchors", "I32", vec![b], le(&trace_anchors)),
            ("trace", "F32", vec![b, 11, 8, HIDDEN], lf(&trace)),
            ("trace_rf", "F32", vec![b, 11, 8], lf(&trace_rf)),
            ("top_vals", "F32", vec![b, 7, 16], lf(&top_vals)),
            ("top_ids", "I32", vec![b, 7, 16], le(&top_ids)),
            (
                "k",
                "BF16",
                vec![DRAFT_LAYERS, t, DRAFT_KV_HEADS, DRAFT_HEAD_DIM],
                kv[0].clone(),
            ),
            (
                "v",
                "BF16",
                vec![DRAFT_LAYERS, t, DRAFT_KV_HEADS, DRAFT_HEAD_DIM],
                kv[1].clone(),
            ),
        ];
        let mut header = serde_json::Map::new();
        let mut at = 0;
        for (key, dtype, shape, data) in &tensors {
            header.insert(
                (*key).to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + data.len()]}),
            );
            at += data.len();
        }
        let header = serde_json::Value::Object(header).to_string();
        let pad = (8 - header.len() % 8) % 8;
        let mut file = Vec::new();
        file.extend_from_slice(&((header.len() + pad) as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend(std::iter::repeat_n(b' ', pad));
        for (_, _, _, data) in &tensors {
            file.extend_from_slice(data);
        }
        std::fs::write(format!("{out}/{name}.safetensors"), file).unwrap();
        println!("{name}: {a} anchors drafted ({per:.2} ms a draft with its readbacks), {b} traced, written");
    }
}

/// The median of `xs` in milliseconds.
fn median_ms(mut xs: Vec<Duration>) -> f64 {
    xs.sort();
    xs[xs.len() / 2].as_secs_f64() * 1e3
}

#[test]
#[ignore]
fn the_drafters_cost_by_depth() {
    let Some((model, dflash)) = dirs("the_drafters_cost_by_depth") else {
        return;
    };
    let _guard = engine_support::watchdog(Duration::from_secs(900), "cuda_drafter_block cost");
    let mut dev = common::gpu::open();
    dev.load_drafter_cubin(INKLING2_DRAFTER_PROFILE_CUBIN).unwrap();
    let weights = DeviceWeights::load(&dev, &model, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = open_pass(&dev, &weights, 8192);
    let (taps, trunk) = sources(&pass, &weights);
    let mut drafter = Drafter::open_profiled(&dev, &dflash, 1, taps, trunk).unwrap_or_else(|e| panic!("{e}"));
    // A trunk decode step at 4K positions (3 cycles, the logits of its row), the unit of the cost.
    let chat = engine_support::chat_ids();
    let ids: Vec<u32> = (0..4096).map(|i| chat[i % chat.len()]).collect();
    prefill(&mut pass, &mut drafter, &ids, 512);
    let mut steps = Vec::new();
    for i in 0..12 {
        let t = std::time::Instant::now();
        pass.run_slot(0, 3, &[chat[i]], &[0]).unwrap();
        steps.push(t.elapsed());
    }
    let step_ms = median_ms(steps[2..].to_vec());
    println!("a trunk decode step at 4K positions (3 cycles, f32 cache, its logits): {step_ms:.2} ms (median of 10)");
    // The last pass left 1 row of taps; a commit of 8 rows reads the region as a block of 8 would leave it.
    for pos in [4096u64, 32_768, 131_072] {
        let lo = lo_of(0, pos);
        for commit in [None, Some((0usize, pos - 8, 8usize))] {
            let mut walls = Vec::new();
            for _ in 0..13 {
                drafter.draft(0, commit, 1000, pos, lo).unwrap();
                walls.push(drafter.last_wall);
            }
            let ms = median_ms(walls[3..].to_vec());
            println!(
                "draft at P {pos}{}: {ms:.3} ms a block (median of 10, with the params write and the readback) = h {:.3} \
                 decode steps at 4K",
                if commit.is_some() {
                    " with a fused commit of 8 rows"
                } else {
                    ""
                },
                ms / step_ms
            );
        }
        let spans = drafter.spans().unwrap();
        let mut order: Vec<&'static str> = Vec::new();
        let mut sums: std::collections::HashMap<&'static str, (usize, u64)> = Default::default();
        for s in &spans {
            if !order.contains(&s.name) {
                order.push(s.name);
            }
            let e = sums.entry(s.name).or_default();
            e.0 += 1;
            e.1 += s.ns;
        }
        println!("  the ops of the last launch (a draft with a commit of 8 rows) at P {pos}:");
        println!("  {:<12} {:>5} {:>10} {:>10}", "op", "tasks", "mean us", "total ms");
        let mut total = 0;
        for name in order {
            let (n, ns) = sums[name];
            total += ns;
            println!(
                "  {name:<12} {n:>5} {:>10.1} {:>10.3}",
                ns as f64 / n as f64 / 1e3,
                ns as f64 / 1e6
            );
        }
        println!(
            "  sum of the spans {:.3} ms; wall {:.3} ms; the rest is the boundaries between tasks and the host",
            total as f64 / 1e6,
            drafter.last_wall.as_secs_f64() * 1e3
        );
    }
}
