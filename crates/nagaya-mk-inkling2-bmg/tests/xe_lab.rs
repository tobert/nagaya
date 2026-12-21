//! The gates of the lab of Inkling 2 on a B70 card (engine-abi "The lab of Inkling 2"): the taps
//! against the probe of the engine, the host form and the `f32` oracle of transformers, and control vectors against
//! the host form.
//!
//! - A pass with every tap gives the logit bits of the same pass with none.
//! - `residual`, `fold` and `blocks` give the bits of the probe of the engine, and the rows of the oracle.
//! - `messages` and `gates` give the rows of the oracle, and `routes` the picks of the host form.
//! - An add or an ablate of strength 0 gives the bits of no item. Each op follows the host form within a measured gap.
//! - A latent row of the normed embedding of `<|endoftext|>` gives the bits of that token.
//! - The times of a decode step with a tap and with a control list, against a plain step.
//!
//! Each gap prints. A test skips when the model or the oracle file is absent. Release the card first, and run alone:
//! `NAGAYA_TEST_CARDS=<pci> cargo test --release -p nagaya-mk-inkling2-bmg --features xe --test xe_lab --
//! --test-threads=1 --nocapture`.
#![cfg(feature = "xe")]

mod common;

use std::collections::HashMap;
use std::time::Instant;

use common::card;
use common::{Tensor, Which};
use nagaya_abi::{ControlItem, ControlOp, Engine, Output, PassErrorKind, Segment, SegmentInputs, Tap};
use nagaya_mk_inkling2_bmg::Inkling2Engine;
use nagaya_mk_inkling2_bmg::host::forward::{self, Context, Model, Trace};
use nagaya_mk_inkling2_bmg::host::ops::HIDDEN;
use nagaya_mk_inkling2_bmg::host::weights::LAYERS;
use nagaya_mk_inkling2_bmg::media::{LATENT_KIND, LATENT_TOKEN};
use nagaya_mk_inkling2_bmg::spec::{DEFAULT_MAX_BLOCK, ROUTE_WEIGHTS, TAPS, runs};

/// The tolerance of a tapped row against the oracle: a relative L2 error, as `ROW_TOL` of `xe_oracle.rs`.
const ROW_TOL: f64 = 5e-6;
/// The tolerance of a steered logit against the host form: an absolute gap. It holds the gap of the plain engine
/// from the host form, about 4e-5 (`xe_oracle.rs`), and the gap of the op.
const STEERED_LOGIT_TOL: f64 = 2e-3;
/// The tolerance of a steered row against the host form: a relative L2 error.
const STEERED_ROW_TOL: f64 = 1e-4;
/// The tolerance of the weight of a pick against the host form: an absolute gap.
const WEIGHT_TOL: f64 = 1e-5;

const FILE: &str = "inkling2-mini.layers.safetensors";

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn golden() -> Option<HashMap<String, Tensor>> {
    if common::model_absent(Which::Mini) || common::golden_absent(FILE) {
        return None;
    }
    Some(common::golden_tensors(FILE))
}

/// The outputs of a pass of `ids` from position 0 of an empty slot 0, with the logits of `rows`, the control items and
/// the taps. It empties the slot after.
fn run(engine: &mut Inkling2Engine, ids: &[u32], rows: &[u64], control: &[ControlItem], taps: &[&str]) -> Vec<Output> {
    card::clear(engine, 0);
    let segment = Segment {
        decode_rows: false,
        control: control.to_vec(),
        ..card::segment(0, 0, ids, rows)
    };
    let taps: Vec<Tap> = taps
        .iter()
        .map(|name| Tap {
            name: (*name).to_owned(),
        })
        .collect();
    let out = engine
        .pass(&[segment], &taps)
        .unwrap_or_else(|e| panic!("a pass of {} tokens: {}", ids.len(), e.message));
    card::clear(engine, 0);
    out.outputs
}

fn output<'a>(outputs: &'a [Output], name: &str) -> &'a Output {
    let mut found = outputs.iter().filter(|o| o.name == name);
    let one = found
        .next()
        .unwrap_or_else(|| panic!("the pass gave no output `{name}`"));
    assert!(found.next().is_none(), "the pass gave two outputs `{name}`");
    one
}

/// The logit rows of the outputs, in order. Each value is finite.
fn logits(outputs: &[Output]) -> Vec<Vec<f32>> {
    let rows: Vec<Vec<f32>> = outputs
        .iter()
        .filter(|o| o.name == "logits")
        .map(|o| f32s(&o.bytes))
        .collect();
    assert!(rows.iter().flatten().all(|v| v.is_finite()), "a logit is not finite");
    rows
}

/// The bytes of the logit rows of the outputs: a comparison of bits, which tells `-0.0` from `0.0`.
fn logit_bytes(outputs: &[Output]) -> Vec<Vec<u8>> {
    outputs
        .iter()
        .filter(|o| o.name == "logits")
        .map(|o| o.bytes.clone())
        .collect()
}

/// Row `p` of an oracle tensor of rows of `width` values.
fn oracle_row(t: &Tensor, p: usize, width: usize) -> Vec<f32> {
    t.f32()[p * width..(p + 1) * width].to_vec()
}

fn host_model() -> Model {
    let path = common::model_weights(Which::Mini);
    Model::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
}

#[test]
fn each_tap_gives_the_rows_of_the_probe_and_of_the_oracle_and_changes_no_logit() {
    let Some(oracle) = golden() else {
        return;
    };
    let ids = oracle["ids"].ids();
    let last = ids.len() - 1;
    let mut engine = card::open(Which::Mini, vec![4096], DEFAULT_MAX_BLOCK);
    // Two logit rows: the last position, and position 1.
    let rows = [last as u64, 1];
    let plain = run(&mut engine, &ids, &rows, &[], &[]);
    let tapped = run(&mut engine, &ids, &rows, &[], &TAPS);
    assert_eq!(logits(&plain).len(), 2);
    assert_eq!(
        logit_bytes(&plain),
        logit_bytes(&tapped),
        "a pass with every tap changes no logit bit"
    );
    for o in &tapped {
        if o.dtype == nagaya_abi::Dtype::F32 {
            assert!(
                f32s(&o.bytes).iter().all(|v| v.is_finite()),
                "the output `{}` holds a value that is not finite",
                o.name
            );
        }
    }
    let order: Vec<&str> = tapped
        .iter()
        .map(|o| o.name.as_str())
        .filter(|n| *n != "logits")
        .collect();
    assert_eq!(
        order,
        [
            "residual",
            "fold",
            "blocks",
            "messages",
            "gates",
            "routes",
            ROUTE_WEIGHTS
        ]
    );

    // residual: [2][48][2304], each row the bits of the probe of that many runs.
    let residual = f32s(&output(&tapped, "residual").bytes);
    assert_eq!(residual.len(), 2 * 48 * HIDDEN);
    let tap_row = |i: usize, r: usize| residual[(i * 48 + r) * HIDDEN..(i * 48 + r + 1) * HIDDEN].to_vec();
    let mut worst = 0f64;
    for r in 0..48 {
        let probe = engine.residual(0, &ids, r + 1, false).unwrap();
        for (i, p) in [(0usize, last), (1, 1)] {
            let want = &probe[p * HIDDEN..(p + 1) * HIDDEN];
            assert_eq!(
                card::other_bits(&tap_row(i, r), want).0,
                0,
                "run {r}, logit row {i}: the bits of the probe"
            );
            worst = worst.max(common::worst_row(
                &tap_row(i, r),
                &oracle_row(&oracle[&format!("run{r:02}")], p, HIDDEN),
                HIDDEN,
            ));
        }
    }
    eprintln!("residual: the bits of the probe at 48 runs and 2 rows; the oracle within {worst:.3e}");
    assert!(worst < ROW_TOL, "a tapped row differs from the oracle by {worst:.3e}");

    // fold: the final norm of the probe.
    let fold = f32s(&output(&tapped, "fold").bytes);
    let norm = engine.residual(0, &ids, 48, true).unwrap();
    for (i, p) in [(0usize, last), (1, 1)] {
        let got = &fold[i * HIDDEN..(i + 1) * HIDDEN];
        assert_eq!(
            card::other_bits(got, &norm[p * HIDDEN..(p + 1) * HIDDEN]).0,
            0,
            "fold of logit row {i}"
        );
    }
    let fold_gap = common::worst_row(
        &fold[..HIDDEN],
        &oracle_row(&oracle["final_norm"], last, HIDDEN),
        HIDDEN,
    );
    eprintln!("fold: the bits of the final norm of the probe; the oracle within {fold_gap:.3e}");
    assert!(fold_gap < ROW_TOL);

    // blocks: [2][6][2304]: the normed embedding, then the rows of runs 5, 11, 23, 35 and 41.
    let blocks = f32s(&output(&tapped, "blocks").bytes);
    assert_eq!(blocks.len(), 2 * 6 * HIDDEN);
    let embedded = engine.residual(0, &ids, 0, false).unwrap();
    for (i, p) in [(0usize, last), (1, 1)] {
        let block = |b: usize| blocks[(i * 6 + b) * HIDDEN..(i * 6 + b + 1) * HIDDEN].to_vec();
        assert_eq!(
            card::other_bits(&block(0), &embedded[p * HIDDEN..(p + 1) * HIDDEN]).0,
            0
        );
        for (b, r) in [(1, 5), (2, 11), (3, 23), (4, 35), (5, 41)] {
            assert_eq!(
                card::other_bits(&block(b), &tap_row(i, r)).0,
                0,
                "block {b} of logit row {i}"
            );
        }
    }

    // messages and gates: [2][24][4][2304] against the oracle at the last position.
    let messages = f32s(&output(&tapped, "messages").bytes);
    let gates = f32s(&output(&tapped, "gates").bytes);
    assert_eq!(
        (messages.len(), gates.len()),
        (2 * 24 * 4 * HIDDEN, 2 * 24 * 4 * HIDDEN)
    );
    let (mut worst_m, mut worst_g) = (0f64, 0f64);
    for (i, p) in [(0usize, last), (1, 1)] {
        for g in 0..24 {
            let at = (i * 24 + g) * 4 * HIDDEN;
            let got = &messages[at..at + 4 * HIDDEN];
            let want = oracle_row(&oracle[&format!("message{g:02}")], p, 4 * HIDDEN);
            worst_m = worst_m.max(common::worst_row(got, &want, HIDDEN));
            for k in 0..4 {
                let name = oracle
                    .keys()
                    .find(|n| n.starts_with(&format!("gate{:02}.", 4 * g + k)))
                    .unwrap();
                let got = &gates[at + k * HIDDEN..at + (k + 1) * HIDDEN];
                worst_g = worst_g.max(common::worst_row(got, &oracle_row(&oracle[name], p, HIDDEN), HIDDEN));
            }
        }
    }
    eprintln!("messages: the oracle within {worst_m:.3e}; gates: {worst_g:.3e}");
    assert!(worst_m < ROW_TOL && worst_g < ROW_TOL);

    // routes: the picks of the host form at each run, and their weights.
    let picks = u32s(&output(&tapped, "routes").bytes);
    let weights = f32s(&output(&tapped, ROUTE_WEIGHTS).bytes);
    assert_eq!((picks.len(), weights.len()), (2 * 48 * 8, 2 * 48 * 8));
    let host = host_model();
    let mut ctx = Context::new(3);
    let mut trace = Trace::default();
    host.forward(&mut ctx, &ids, &[last], Some(&mut trace));
    let mut worst_w = 0f64;
    for (r, routes) in trace.routes.iter().enumerate() {
        for (i, p) in [(0usize, last), (1, 1)] {
            let want = routes[p];
            let at = (i * 48 + r) * 8;
            let got: Vec<usize> = picks[at..at + 8].iter().map(|e| *e as usize).collect();
            assert_eq!(
                got,
                want.map(|(e, _)| e).to_vec(),
                "the picks of run {r}, logit row {i}"
            );
            for (k, (_, w)) in want.iter().enumerate() {
                worst_w = worst_w.max((f64::from(weights[at + k]) - f64::from(*w)).abs());
            }
        }
    }
    eprintln!("routes: the picks of the host form at 48 runs; the weights within {worst_w:.3e}");
    assert!(worst_w < WEIGHT_TOL);

    // One cycle: 24 runs, 4 block outputs, and no messages.
    let segment = Segment {
        decode_rows: false,
        cycles: Some(1),
        ..card::segment(0, 0, &ids, &[last as u64])
    };
    let taps: Vec<Tap> = TAPS.iter().map(|n| Tap { name: (*n).to_owned() }).collect();
    let one = engine.pass(&[segment], &taps).unwrap().outputs;
    card::clear(&mut engine, 0);
    assert_eq!(output(&one, "residual").bytes.len(), 24 * HIDDEN * 4);
    assert_eq!(output(&one, "blocks").bytes.len(), 4 * HIDDEN * 4);
    assert!(output(&one, "messages").bytes.is_empty() && output(&one, "gates").bytes.is_empty());
    let unknown = engine.pass(
        &[card::segment(0, 0, &ids, &[])],
        &[Tap {
            name: "lens".to_owned(),
        }],
    );
    let e = unknown.unwrap_err();
    assert_eq!(e.kind, PassErrorKind::Refused);
    assert!(e.message.contains("no tap `lens`"), "{}", e.message);
}

/// The vector of the gate: at layers 3, 8 and 20, the row after runs 3, 8 and 44 of "plain" at its last position.
/// Layer 3 is before the row after layer 5, from which each cycle starts, so the gate sees a cycle that starts from
/// an unsteered row.
fn vector(oracle: &HashMap<String, Tensor>, last: usize) -> Vec<f32> {
    let mut v = vec![0f32; LAYERS * HIDDEN];
    for (layer, run) in [(3usize, 3usize), (8, 8), (20, 44)] {
        v[layer * HIDDEN..(layer + 1) * HIDDEN].copy_from_slice(&oracle_row(
            &oracle[&format!("run{run:02}")],
            last,
            HIDDEN,
        ));
    }
    v
}

/// The vector of the ablate: at layers 3, 8 and 20, the row of [`vector`] at the last position less the row at the
/// position before it.
fn difference(oracle: &HashMap<String, Tensor>, last: usize) -> Vec<f32> {
    let (a, b) = (vector(oracle, last), vector(oracle, last - 1));
    a.iter().zip(&b).map(|(x, y)| x - y).collect()
}

fn item(op: ControlOp, strength: f32) -> ControlItem {
    ControlItem {
        index: 3,
        op,
        strength,
        layers: None,
    }
}

#[test]
fn control_items_of_strength_0_keep_the_bits_and_each_op_follows_the_host_form() {
    let Some(oracle) = golden() else {
        return;
    };
    let ids = oracle["ids"].ids();
    let last = ids.len() - 1;
    let v = vector(&oracle, last);
    let mut engine = card::open(Which::Mini, vec![4096], DEFAULT_MAX_BLOCK);
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    engine.control().unwrap().control_write(3, &bytes).unwrap();
    let rows = [last as u64];
    let plain = run(&mut engine, &ids, &rows, &[], &["residual"]);
    for op in [ControlOp::Add, ControlOp::Ablate] {
        let zero = run(&mut engine, &ids, &rows, &[item(op, 0.0)], &["residual"]);
        assert_eq!(
            logit_bytes(&zero),
            logit_bytes(&plain),
            "{op:?} 0: the logit bits of no item"
        );
        assert_eq!(
            output(&zero, "residual").bytes,
            output(&plain, "residual").bytes,
            "{op:?} 0: the rows"
        );
    }
    // An ablate along the row itself leaves only rounding, and the next norm makes that rounding large. So the
    // vector of the ablate is the difference of the rows at the last two positions, and a part of each row stays.
    let d = difference(&oracle, last);
    let d_bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
    engine.control().unwrap().control_write(4, &d_bytes).unwrap();
    let host = host_model();
    let layers = forward::run_layers(3);
    for (op, s, index, v) in [
        (ControlOp::Add, 0.25f32, 3, &v),
        (ControlOp::Ablate, 1.0, 4, &d),
        (ControlOp::Clamp, 8.0, 3, &v),
    ] {
        let one = ControlItem { index, ..item(op, s) };
        let got = run(&mut engine, &ids, &rows, &[one], &["residual"]);
        let mut ctx = Context::new(3);
        ctx.control = vec![forward::ControlItem {
            op,
            strengths: [Some(s); LAYERS],
            vector: v.clone(),
        }];
        let mut trace = Trace::default();
        let want = host.forward(&mut ctx, &ids, &[last], Some(&mut trace)).remove(0);
        let logit_gap = common::max_abs(&logits(&got)[0], &want);
        let residual = f32s(&output(&got, "residual").bytes);
        let mut row_gap = 0f64;
        for r in 0..48 {
            let want = &trace.runs[r][last * HIDDEN..(last + 1) * HIDDEN];
            row_gap = row_gap.max(common::worst_row(&residual[r * HIDDEN..(r + 1) * HIDDEN], want, HIDDEN));
        }
        let changed = common::max_abs(&logits(&got)[0], &logits(&plain)[0]);
        eprintln!(
            "{op:?} {s}: logits within {logit_gap:.3e} of the host form, rows within {row_gap:.3e}; the item moves a \
             logit by {changed:.3}"
        );
        assert!(changed > 1e-2, "{op:?} {s} changes the logits");
        assert!(logit_gap < STEERED_LOGIT_TOL && row_gap < STEERED_ROW_TOL);
        if op == ControlOp::Ablate {
            // No part along the vector is left after any of the 3 runs of layer 8.
            let u = &v[8 * HIDDEN..9 * HIDDEN];
            let norm = u.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            for (r, layer) in layers.iter().enumerate().filter(|(_, l)| **l == 8) {
                let h = &residual[r * HIDDEN..(r + 1) * HIDDEN];
                let along = h.iter().zip(u).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() / norm;
                assert!(
                    along.abs() < 1e-2,
                    "run {r} (layer {layer}) keeps {along} along the vector"
                );
            }
        }
    }
    // The table refuses what does not fit, and a pass refuses an item outside it.
    let table = engine.control().unwrap();
    assert!(table.control_write(8, &bytes).unwrap_err().contains("8 entries"));
    assert!(table.control_write(0, &bytes[4..]).unwrap_err().contains("bytes"));
    let outside = ControlItem {
        index: 8,
        ..item(ControlOp::Add, 1.0)
    };
    let segment = Segment {
        decode_rows: false,
        control: vec![outside],
        ..card::segment(0, 0, &ids, &rows)
    };
    let e = engine.pass(&[segment], &[]).unwrap_err();
    assert_eq!(e.kind, PassErrorKind::Refused);
    assert!(e.message.contains("table entry 8"), "{}", e.message);
}

/// The time of `steps` decode steps after a prompt of 300 tokens, each with the control items and the taps.
fn decode_ms(engine: &mut Inkling2Engine, control: &[ControlItem], taps: &[&str], steps: usize) -> f64 {
    card::clear(engine, 0);
    let prompt: Vec<u32> = (0..300).map(|i| 1000 + (i * 37) % 5000).collect();
    let feed = Segment {
        decode_rows: false,
        control: control.to_vec(),
        ..card::segment(0, 0, &prompt, &[299])
    };
    engine.pass(&[feed], &[]).unwrap();
    let taps: Vec<Tap> = taps.iter().map(|n| Tap { name: (*n).to_owned() }).collect();
    let mut total = 0f64;
    for s in 0..steps {
        let pos = 300 + s as u64;
        let step = Segment {
            decode_rows: false,
            control: control.to_vec(),
            ..card::segment(0, pos, &[1234], &[pos])
        };
        let started = Instant::now();
        engine.pass(&[step], &taps).unwrap();
        total += started.elapsed().as_secs_f64() * 1e3;
    }
    card::clear(engine, 0);
    total / steps as f64
}

#[test]
fn a_decode_step_with_a_tap_or_a_control_list_costs_its_copies_and_its_ops() {
    if common::model_absent(Which::Mini) {
        return;
    }
    let mut engine = card::open(Which::Mini, vec![4096], DEFAULT_MAX_BLOCK);
    let v: Vec<u8> = (0..LAYERS * HIDDEN)
        .flat_map(|i| (((i % 17) as f32 - 8.0) / 100.0).to_le_bytes())
        .collect();
    engine.control().unwrap().control_write(0, &v).unwrap();
    let steps = 16;
    // The first run warms the card.
    decode_ms(&mut engine, &[], &[], 4);
    let plain = decode_ms(&mut engine, &[], &[], steps);
    let residual = decode_ms(&mut engine, &[], &["residual"], steps);
    let all = decode_ms(&mut engine, &[], &TAPS, steps);
    let list = [ControlItem {
        index: 0,
        ..item(ControlOp::Ablate, 1.0)
    }];
    let steered = decode_ms(&mut engine, &list, &[], steps);
    let launches = engine.launches();
    eprintln!(
        "a decode step: plain {plain:.1} ms, with the tap residual {residual:.1} ms, with every tap {all:.1} ms, \
         with an ablate on 24 layers {steered:.1} ms ({launches} launches)"
    );
    assert_eq!(runs(3).len(), 48);
}

/// The record of `count` latent rows from `first`.
fn latent_record(first: u64, count: u32) -> Vec<u8> {
    let mut r = Vec::new();
    r.extend(LATENT_KIND.to_le_bytes());
    r.extend(count.to_le_bytes());
    r.extend(first.to_le_bytes());
    for word in [HIDDEN as u32, 0, 0, 0] {
        r.extend(word.to_le_bytes());
    }
    r
}

/// The logits and the tap `residual` of a block of `tokens` from `from` of slot 0, with the latent rows `rows` at the
/// positions `latent` when given.
fn block(engine: &mut Inkling2Engine, from: u64, tokens: &[u32], latent: Option<(u64, &[f32])>) -> (Vec<f32>, Vec<u8>) {
    let last = from + tokens.len() as u64 - 1;
    let mut segment = card::segment(0, from, tokens, &[last]);
    if let Some((first, rows)) = latent {
        segment.meta = latent_record(first, (rows.len() / HIDDEN) as u32);
        segment.inputs = SegmentInputs::TokensAndRows {
            tokens: tokens.to_vec(),
            rows: rows.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
    }
    let out = engine
        .pass(
            &[segment],
            &[Tap {
                name: "residual".to_owned(),
            }],
        )
        .unwrap_or_else(|e| panic!("a block at {from}: {}", e.message));
    (
        logits(&out.outputs).remove(0),
        output(&out.outputs, "residual").bytes.clone(),
    )
}

/// Twice each value of `row`.
fn doubled_of(row: &[f32]) -> Vec<f32> {
    row.iter().map(|v| 2.0 * v).collect()
}

/// Like [`block`], for a block inside a latent span that starts at `first` and holds `rows`, whole.
fn block_span(engine: &mut Inkling2Engine, from: u64, tokens: &[u32], first: u64, rows: &[f32]) -> (Vec<f32>, Vec<u8>) {
    block(engine, from, tokens, Some((first, rows)))
}

#[test]
fn a_latent_row_of_the_placeholder_embedding_gives_the_bits_of_the_placeholder() {
    let Some(oracle) = golden() else {
        return;
    };
    let ids = oracle["ids"].ids();
    let n = ids.len() as u64;
    let mut engine = card::open(Which::Mini, vec![4096], DEFAULT_MAX_BLOCK);
    // The normed embedding row of the placeholder: the probe of 0 runs.
    let row = engine.residual(0, &[LATENT_TOKEN], 0, false).unwrap();
    assert_eq!(row.len(), HIDDEN);
    let mut tokens = ids.clone();
    tokens.push(LATENT_TOKEN);
    // In the block of the prompt.
    card::clear(&mut engine, 0);
    let plain = block(&mut engine, 0, &tokens, None);
    card::clear(&mut engine, 0);
    let latent = block(&mut engine, 0, &tokens, Some((n, &row)));
    assert_eq!(card::other_bits(&plain.0, &latent.0).0, 0, "the logits of the block");
    assert_eq!(plain.1, latent.1, "the rows of the block");
    // As a step after the prompt.
    card::clear(&mut engine, 0);
    block(&mut engine, 0, &ids, None);
    let step_plain = block(&mut engine, n, &[LATENT_TOKEN], None);
    card::clear(&mut engine, 0);
    block(&mut engine, 0, &ids, None);
    let step_latent = block(&mut engine, n, &[LATENT_TOKEN], Some((n, &row)));
    assert_eq!(
        card::other_bits(&step_plain.0, &step_latent.0).0,
        0,
        "the logits of the step"
    );
    assert_eq!(step_plain.1, step_latent.1, "the rows of the step");
    // A span of 2 rows in two passes: the second pass takes the second row of the span. Its row is the placeholder's,
    // so it gives the bits of the token at that position after the same first pass.
    let mut two = doubled_of(&row);
    two.extend_from_slice(&row);
    card::clear(&mut engine, 0);
    block(&mut engine, 0, &ids, None);
    block(&mut engine, n, &[LATENT_TOKEN], Some((n, &two)));
    let split_latent = block_span(&mut engine, n + 1, &[LATENT_TOKEN], n, &two);
    card::clear(&mut engine, 0);
    block(&mut engine, 0, &ids, None);
    block(&mut engine, n, &[LATENT_TOKEN], Some((n, &two)));
    let split_plain = block(&mut engine, n + 1, &[LATENT_TOKEN], None);
    assert_eq!(
        card::other_bits(&split_plain.0, &split_latent.0).0,
        0,
        "the second row of a span in a later pass"
    );
    assert_eq!(split_plain.1, split_latent.1);
    // Another row changes the logits. Twice the row does not: the host form moves a logit by 8e-6 for it, because
    // the norms remove the scale. So the other row is the normed embedding row of the last token of the prompt.
    let other = engine.residual(0, &ids[ids.len() - 1..], 0, false).unwrap();
    card::clear(&mut engine, 0);
    block(&mut engine, 0, &ids, None);
    let moved = block(&mut engine, n, &[LATENT_TOKEN], Some((n, &other)));
    card::clear(&mut engine, 0);
    let gap = common::max_abs(&moved.0, &step_plain.0);
    eprintln!("latent: a row of the placeholder gives its bits; the row of another token moves a logit by {gap:.3}");
    assert!(gap > 1e-3);
}
