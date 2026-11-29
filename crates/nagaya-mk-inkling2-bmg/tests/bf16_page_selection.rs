//! Offline query-aware selection over BF16 keys. Compare an extrema sketch with exact page scoring.
#![cfg(feature = "xe")]

use half::bf16;
use std::time::Instant;

const PAGE: usize = 64;
const D: usize = 128;
const PAGES: usize = 1024;
const RECENT: usize = 16;

struct Bounds {
    low: [bf16; D],
    high: [bf16; D],
}

impl Bounds {
    fn for_page(rows: &[[bf16; D]]) -> Self {
        let mut low = rows[0];
        let mut high = rows[0];
        for row in &rows[1..] {
            for (i, &value) in row.iter().enumerate() {
                low[i] = low[i].min(value);
                high[i] = high[i].max(value);
            }
        }
        Self { low, high }
    }

    fn score(&self, query: &[f32; D]) -> f32 {
        query
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let edge = if q < 0.0 { self.low[i] } else { self.high[i] };
                q * edge.to_f32()
            })
            .sum()
    }
}

fn key_score(query: &[f32; D], key: &[bf16; D]) -> f32 {
    query.iter().zip(key).map(|(&q, &k)| q * k.to_f32()).sum()
}

fn ranked(scores: &[f32]) -> Vec<usize> {
    let mut pages: Vec<_> = (0..scores.len() - RECENT).collect();
    pages.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    pages
}

#[test]
fn bf16_page_selection_measures_exact_ranking_and_attention_mass() {
    let mut state = 0xafa4e359u32;
    let mut noise = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        2.0 * (state as f32 / u32::MAX as f32) - 1.0
    };
    let mut keys: Vec<[bf16; D]> = (0..PAGES * PAGE)
        .map(|_| std::array::from_fn(|_| bf16::from_f32(noise())))
        .collect();
    let query: [f32; D] = std::array::from_fn(|_| noise());
    for (label, needles) in [("diffuse", &[][..]), ("two needles", &[43usize, 821][..])] {
        for &page in needles {
            keys[page * PAGE] = query.map(|q| bf16::from_f32(q * 4.0));
        }
        let sketches: Vec<_> = keys
            .as_chunks::<PAGE>()
            .0
            .iter()
            .map(|page| Bounds::for_page(page))
            .collect();
        let started = Instant::now();
        let approximate: Vec<_> = sketches.iter().map(|bounds| bounds.score(&query)).collect();
        let ordered = ranked(&approximate);
        let sketch_time = started.elapsed();
        let started = Instant::now();
        let exact_rows: Vec<_> = keys.iter().map(|row| key_score(&query, row)).collect();
        let exact: Vec<_> = exact_rows
            .as_chunks::<PAGE>()
            .0
            .iter()
            .map(|scores| scores.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        let exact_order = ranked(&exact);
        let exact_time = started.elapsed();
        for (&sketch, &actual) in approximate.iter().zip(&exact) {
            assert!(sketch + 1e-4 >= actual, "the extrema must bound the exact page score");
        }
        let max = exact.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let masses: Vec<f64> = exact_rows
            .as_chunks::<PAGE>()
            .0
            .iter()
            .map(|rows| {
                rows.iter()
                    .map(|&score| (f64::from(score - max) / (D as f64).sqrt()).exp())
                    .sum()
            })
            .collect();
        let total: f64 = masses.iter().sum();
        for budget in [8, 32, 128] {
            let selected = &ordered[..budget];
            let recall = exact_order[..budget]
                .iter()
                .filter(|page| selected.contains(page))
                .count();
            let retained = (selected.iter().map(|&i| masses[i]).sum::<f64>()
                + masses[PAGES - RECENT..].iter().sum::<f64>())
                / total;
            let needle_hits = needles.iter().filter(|p| selected.contains(p)).count();
            eprintln!(
                "{label}, {budget} far pages: exact top pages {recall}/{budget}, needles {needle_hits}/{}, softmax mass {retained:.4}",
                needles.len()
            );
        }
        assert!(needles.iter().all(|needle| ordered[..8].contains(needle)));
        eprintln!("{label}: BF16 extrema scan and sort {sketch_time:?}; exact K scan and sort {exact_time:?}");
    }
}

#[cfg(feature = "oracle-pages")]
#[test]
#[ignore = "requires an exclusive B70 and Inkling 2 Mini weights"]
fn real_inkling_queries_rank_bf16_pages() {
    use nagaya_abi::{Engine, Segment, SegmentInputs, Slots, State};
    use nagaya_family_inkling2::tokenizer::Tokenizer;
    use nagaya_mk_inkling2_bmg::{Inkling2Engine, spec};
    let model_dir = std::path::PathBuf::from(std::env::var_os("INKLING2_MODEL_DIR").unwrap());
    let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json")).unwrap();
    let mut engine = Inkling2Engine::open(
        spec::Config {
            model_dir,
            slots: vec![65_600],
            max_block: spec::DEFAULT_MAX_BLOCK,
            extra_runs: spec::DEFAULT_EXTRA_RUNS,
            cache: spec::KvFormat::Bf16,
        },
        &nagaya_mk_bmg::test_cards::card(),
    )
    .unwrap();
    let first = "// src/registry.rs\npub const ORCHID_ROUTE: &str = \"vireo\";\n";
    let second = "// src/routes.rs\n// Route vireo dispatches to archive_heliotrope.\n";
    let filler = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    let mut prompt = tokenizer.encode("<|message_user|><|content_text|>").unwrap();
    prompt.resize(64, filler[0]);
    prompt.extend(tokenizer.encode_content(first).unwrap());
    prompt.extend(filler.iter().copied().cycle().take(8192 - prompt.len()));
    prompt.extend(tokenizer.encode_content(second).unwrap());
    let question = tokenizer
        .encode_content("\nWhich function handles ORCHID_ROUTE?")
        .unwrap();
    let ending = tokenizer
        .encode("<|end_message|><|message_model|><|content_text|>")
        .unwrap();
    for (depth, run) in [(32768, 0), (65536, 7)] {
        let initial = engine.slot_high(0) as usize;
        let mut tail: Vec<_> = if initial == 0 { prompt.clone() } else { Vec::new() };
        tail.extend(
            filler
                .iter()
                .copied()
                .cycle()
                .take(depth - initial - tail.len() - question.len() - ending.len()),
        );
        tail.extend_from_slice(&question);
        tail.extend_from_slice(&ending);
        let (&last, body) = tail.split_last().unwrap();
        let mut at = initial as u64;
        for block in body.chunks(spec::DEFAULT_MAX_BLOCK) {
            engine
                .pass(
                    &[Segment {
                        state: State::Slot(0),
                        positions: (at..at + block.len() as u64).collect(),
                        inputs: SegmentInputs::Tokens(block.to_vec()),
                        meta: Vec::new(),
                        outputs: Default::default(),
                        control: Vec::new(),
                        layer_loop: None,
                        cycles: None,
                    }],
                    &[],
                )
                .unwrap();
            at += block.len() as u64;
        }
        let capture = engine.capture_full_attention(0, last, run).unwrap();
        assert_eq!(capture.keys.len(), depth * 8 * D);
        report_capture(depth, run, capture);
    }
}

#[cfg(feature = "oracle-pages")]
fn report_capture(depth: usize, run: usize, capture: nagaya_mk_inkling2_bmg::engine::FullAttentionCapture) {
    use nagaya_mk_inkling2_bmg::host::ops::{D_REL, HEADS, KV_HEADS, REL_EXTENT, relative_logits};
    let projection: Vec<_> = capture
        .projection
        .iter()
        .map(|&bits| bf16::from_bits(bits).to_f32())
        .collect();
    let mut bias = vec![0.0; HEADS * REL_EXTENT];
    assert_eq!(capture.relative.len(), HEADS * D_REL);
    relative_logits(&capture.relative, &projection, &mut bias);
    let mut medians = [Vec::new(), Vec::new(), Vec::new()];
    let mut exact_medians = [Vec::new(), Vec::new(), Vec::new()];
    let mut both = [0; 3];
    let mut sketch_ms = Vec::new();
    for kv_head in 0..KV_HEADS {
        let keys: Vec<[bf16; D]> = capture
            .keys
            .as_chunks::<{ KV_HEADS * D }>()
            .0
            .iter()
            .map(|row| std::array::from_fn(|i| bf16::from_bits(row[kv_head * D + i])))
            .collect();
        let sketches: Vec<_> = keys
            .as_chunks::<PAGE>()
            .0
            .iter()
            .map(|rows| Bounds::for_page(rows))
            .collect();
        for head in kv_head * (HEADS / KV_HEADS)..(kv_head + 1) * (HEADS / KV_HEADS) {
            let q = &capture.queries.as_chunks::<D>().0[head];
            let started = Instant::now();
            let bounds: Vec<_> = sketches.iter().map(|page| page.score(q)).collect();
            let selection = ranked(&bounds);
            sketch_ms.push(started.elapsed().as_secs_f64() * 1e3);
            let scale = (D as f32).sqrt().recip();
            let scores: Vec<_> = keys
                .iter()
                .enumerate()
                .map(|(position, key)| {
                    let distance = depth - position - 1;
                    let relative = if distance < REL_EXTENT {
                        bias[head * REL_EXTENT + distance]
                    } else {
                        0.0
                    };
                    key_score(q, key) * scale + relative
                })
                .collect();
            assert!(scores.iter().all(|score| score.is_finite()));
            let max = scores.iter().copied().fold(capture.sinks[head], f32::max);
            let masses: Vec<f64> = scores
                .as_chunks::<PAGE>()
                .0
                .iter()
                .map(|page| page.iter().map(|&score| f64::from(score - max).exp()).sum())
                .collect();
            let sink = f64::from(capture.sinks[head] - max).exp();
            let total: f64 = masses.iter().sum::<f64>() + sink;
            let recent = masses[masses.len() - RECENT..].iter().sum::<f64>() + sink;
            let exact_mass = ranked(&masses.iter().map(|&mass| mass as f32).collect::<Vec<_>>());
            for (i, budget) in [8, 32, 128].into_iter().enumerate() {
                let kept = |pages: &[usize]| (pages[..budget].iter().map(|&p| masses[p]).sum::<f64>() + recent) / total;
                medians[i].push(kept(&selection));
                exact_medians[i].push(kept(&exact_mass));
                both[i] += usize::from(selection[..budget].contains(&1) && selection[..budget].contains(&128));
            }
        }
    }
    sketch_ms.sort_unstable_by(f64::total_cmp);
    eprintln!(
        "{depth} tokens, full run {run}: median sketch scoring and sort {:.3} ms/head",
        sketch_ms[HEADS / 2]
    );
    for (i, budget) in [8, 32, 128].into_iter().enumerate() {
        medians[i].sort_unstable_by(f64::total_cmp);
        exact_medians[i].sort_unstable_by(f64::total_cmp);
        eprintln!(
            "  {budget} pages: retained min {:.1}% median {:.1}% (best-mass median {:.1}%); both source pages in {}/{HEADS} heads",
            100.0 * medians[i][0],
            100.0 * medians[i][HEADS / 2],
            100.0 * exact_medians[i][HEADS / 2],
            both[i]
        );
    }
}
