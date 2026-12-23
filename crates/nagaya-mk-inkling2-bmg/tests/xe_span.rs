//! Span cartridges on an exclusive B70: a span of a held context, exported from its snapshot and mounted behind the
//! same prefix at the same position, gives the bits of the context itself. A span shorter than one sliding window takes
//! the ring rows before it from the live prefix. A mount behind another prefix is a merge, and the test prints its
//! distance from a contiguous prefill of the same text.
#![cfg(feature = "xe")]

mod common;

use common::{Which, card};
use nagaya_abi::{Engine, PartKind, Slots, State};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_mk_inkling2_bmg::{
    Inkling2Engine, cartridge,
    spec::{Config, DEFAULT_EXTRA_RUNS, DEFAULT_MAX_BLOCK, KvFormat, WINDOW},
};
use nagaya_store::{
    ContentId, Snapshot, cartridge::Artifact, cartridge::Manifest, identity_digest, snapshot_from_engine,
};
use std::path::Path;

const CAPACITY: usize = 16_384;

fn feed(engine: &mut Inkling2Engine, slot: u32, mut from: u64, ids: &[u32]) -> u64 {
    for block in ids.chunks(DEFAULT_MAX_BLOCK) {
        card::pass(engine, slot, from, block, &[]);
        from += block.len() as u64;
    }
    from
}

/// A whole snapshot of `slot` at `end`, as the park takes one: every cells row, and the ring rows from the base of
/// the ring (`Coverage::coverage` of no bytes) to the end.
fn whole(engine: &mut Inkling2Engine, slot: u32, end: u64) -> Snapshot {
    let parts = engine.limits().parts;
    let rows: Vec<_> = parts
        .iter()
        .enumerate()
        .filter_map(|(id, part)| match part.kind {
            PartKind::Cells => Some((id, 0, end)),
            PartKind::Ring => {
                let base = engine.coverage().unwrap().coverage(State::Slot(slot), id, &[]).start;
                Some((id, base, end - base))
            }
            _ => None,
        })
        .collect();
    snapshot_from_engine(engine, State::Slot(slot), &rows).unwrap()
}

fn id(seed: u8) -> ContentId {
    ContentId::from_hex(&format!("{seed:02x}").repeat(32)).unwrap()
}

/// Softmax KL(p || q) of two logit rows, and whether their top tokens agree.
fn distance(p: &[f32], q: &[f32]) -> (f64, bool) {
    let soft = |row: &[f32]| {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = row.iter().map(|&x| (x as f64 - max).exp()).sum();
        row.iter()
            .map(move |&x| (x as f64 - max).exp() / sum)
            .collect::<Vec<_>>()
    };
    let (a, b) = (soft(p), soft(q));
    let kl = a
        .iter()
        .zip(&b)
        .filter(|(x, _)| **x > 0.0)
        .map(|(x, y)| x * (x / y.max(1e-300)).ln())
        .sum();
    let top = |row: &[f32]| row.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    (kl, top(p) == top(q))
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn a_span_mounted_behind_its_own_prefix_gives_the_bits_of_its_context() {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let mut engine = Inkling2Engine::open(
        Config {
            model_dir: card::model_dir(Which::Mini),
            slots: vec![CAPACITY; 3],
            max_block: DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            cache: KvFormat::F32,
            mode: None,
            template: None,
        },
        &nagaya_mk_bmg::test_cards::card(),
    )
    .unwrap();
    let identity = identity_digest(&engine.identity());
    let limits = engine.limits();
    let lib = tempfile::tempdir_in(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target")).unwrap();
    let source = include_str!("xe_bits.rs");
    let prose = "A short note from one member of a swarm: the packer should keep the largest items for the end, \
                 and it should test each bin from the fullest to the emptiest before it opens a new one.";
    let other = "A different preamble of another length. The summarizer reads the notes of two members below.\n";
    let short_prefix = tokenizer
        .encode_content("The task: pack items into bins of size 1.\n")
        .unwrap();
    // A prefix longer than one sliding window: a short span behind it takes ring rows from the middle of the prefix's
    // window, not from position 0.
    let long_prefix = tokenizer.encode_content(include_str!("xe_layer_ops.rs")).unwrap();
    assert!(long_prefix.len() > WINDOW + 64);
    let suffix = tokenizer.encode_content("\nWhat does the note say?").unwrap();
    // A span shorter than one window, and a span longer than one.
    for (label, prefix, span) in [
        ("short", &short_prefix, tokenizer.encode_content(prose).unwrap()),
        ("long", &short_prefix, tokenizer.encode_content(source).unwrap()),
        (
            "short behind a long prefix",
            &long_prefix,
            tokenizer.encode_content(prose).unwrap(),
        ),
    ] {
        for slot in 0..3 {
            assert_eq!(engine.slot_clear(slot), nagaya_abi::WriteResult::Ok);
        }
        let from = feed(&mut engine, 0, 0, prefix);
        let parent = whole(&mut engine, 0, from);
        let end = feed(&mut engine, 0, from, &span);
        let child = whole(&mut engine, 0, end);
        let exported = cartridge::export_span(
            &identity,
            &limits,
            (&id(1), &child),
            (&id(2), &parent),
            cartridge::Trim::NONE,
            lib.path(),
        )
        .unwrap();
        let mut artifact = Artifact::open(lib.path(), exported).unwrap();
        let digest = Manifest::span_digest(id(1).as_bytes(), from, end);

        assert_eq!(feed(&mut engine, 1, 0, prefix), from);
        let mounted = cartridge::mount(&mut engine, 1, 2, &digest, &mut artifact).unwrap();
        assert_eq!(mounted.positions, end);
        let row = end + suffix.len() as u64 - 1;
        let reference = card::pass(&mut engine, 0, end, &suffix, &[row]).remove(0);
        let answer = card::pass(&mut engine, 2, end, &suffix, &[row]).remove(0);
        assert_eq!(
            card::other_bits(&reference, &answer).0,
            0,
            "{label} span: the mount moved bits"
        );

        // A merge: the same span behind another prefix, against a contiguous prefill of that prefix and the span.
        for slot in 0..3 {
            assert_eq!(engine.slot_clear(slot), nagaya_abi::WriteResult::Ok);
        }
        let ids = tokenizer.encode_content(other).unwrap();
        let at = feed(&mut engine, 1, 0, &ids);
        let started = std::time::Instant::now();
        let mounted = cartridge::mount(&mut engine, 1, 2, &digest, &mut artifact).unwrap();
        let mount_ms = started.elapsed().as_secs_f64() * 1e3;
        let started = std::time::Instant::now();
        let contiguous = {
            let mid = feed(&mut engine, 0, 0, &ids);
            feed(&mut engine, 0, mid, &span)
        };
        let prefill_ms = started.elapsed().as_secs_f64() * 1e3;
        assert_eq!(contiguous, mounted.positions);
        assert_eq!(contiguous, at + span.len() as u64);
        let rows: Vec<u64> = (0..suffix.len() as u64).map(|i| contiguous + i).collect();
        let reference = card::pass(&mut engine, 0, contiguous, &suffix, &rows);
        let answer = card::pass(&mut engine, 2, contiguous, &suffix, &rows);
        let (mut kl, mut agree) = (0.0, 0);
        for (p, q) in reference.iter().zip(&answer) {
            let (d, same) = distance(p, q);
            kl += d;
            agree += usize::from(same);
        }
        eprintln!(
            "{label} span of {} tokens behind another prefix: mean KL {:.4}, top token {agree}/{}, mount {mount_ms:.0} ms, prefill of prefix and span {prefill_ms:.0} ms",
            span.len(),
            kl / rows.len() as f64,
            rows.len()
        );
    }
}
