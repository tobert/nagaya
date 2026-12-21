//! GPU gate of drafts through the engine (DFlash2 design 1.2 and stage d2; spec 6.14, "The exception for drafts"): on
//! the real engine with the real weights, a reply with drafts equals the reply without them, in its tokens, in the
//! parts of the slot at the end of the reply, and in the parts of the slot after the head (the last sampled token and
//! the closing tokens, each fed as a pass of one token, as the job feeds them).
//!
//! The loop of the test is the job's (`council/generations.rs`, design 1.1): per block, `Drafts::draft` after the anchor,
//! a `K`, one verify pass of the anchor and `K` drafts with `Segment::decode_rows` and a logit row for each token, the
//! plain draw of each row (`nagaya_council::sampler::pick`, purpose 0, at the position of the token it draws), an
//! equality test of each draft against the token drawn before it, and `Drafts::rewind` past the rows of the refused
//! drafts. Slot 0 runs the reply with no drafts (one token a pass) once for each request, and the blake3 of each part
//! of its slot is the reference; slot 1 runs it with drafts for each way of picking `K`.
//!
//! Two sources of drafts run the same loop:
//! - **The drafter** (`Drafts::draft`, the drafter launch of stage c3): the drafts that a reply gets in service.
//! - **A script of the test**, in place of the `draft` call: the tokens of the reply with no drafts after the anchor,
//!   with a wrong draft at a depth chosen for each block, and a confidence from a hash. It reaches every depth of a
//!   refusal and a stop inside a block on purpose, which the drafter's own drafts reach only as they fall. The rows that
//!   wait are then committed by the commit-only launch before the next trunk pass, as for a step that does not draft.
//!
//! - `replies_with_drafts_equal_replies_without_them`: 6 texts of `MTP_TEXTS` (2 chat, code, prose, summary, think; the
//!   prompt is the text's own, up to `start`), replies of 256 tokens, greedy and sampled at temperatures 0.7 and 1.0
//!   with a fixed seed. The script: `K` forced to each of 1 to 7 and a `K` cut by the confidences. The drafter: `K`
//!   forced to 1, 4 and 7 and cut by its confidences. Then a stop token inside a block (a token of the reply, at its
//!   first place), greedy and sampled, with `K` 7 and the cut, from both sources. Each run: the same tokens, the same
//!   parts at the end of the reply and after the head.
//! - `a_verify_pass_of_up_to_8_rows_gives_every_row_the_bits_of_its_decode_step`: through `Engine::pass`, a segment
//!   with `decode_rows` of 1 to 8 tokens and a logit row for each (a block of `K` 7 at 8 rows) gives each row the bits
//!   of the same token in a pass of one token, and the slot the bytes of those passes; a segment of 9 rows with
//!   `decode_rows` is refused and changes nothing.
//!
//! `NAGAYA_TEST_CARDS=<pci> INKLING2_MODEL_DIR=<folder> DFLASH2_DIR=<folder> MTP_TEXTS=<texts.json> cargo test --release
//!  -p nagaya-mk-inkling2-sm121 --features cuda --test cuda_engine_drafts -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod engine_support;

use std::path::PathBuf;
use std::time::Duration;

use nagaya_abi::{DraftOut, Engine, PartKind, PassErrorKind, Segment, Slots, State, WriteResult};
use nagaya_council::sampler::{Settings, pick};
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::test_cards;
use nagaya_mk_inkling2_sm121::engine::Inkling2Sm121Engine;
use nagaya_mk_inkling2_sm121::spec::{Config, LOGITS};

use engine_support::{config, logit_bits, model_dir, segment, watchdog};

/// Slots of 2,048 positions: the longest prompt (783) and a reply of 256 tokens and the head fit.
const SEQ: usize = 2048;
const PLAIN: u32 = 0;
const DRAFTED: u32 = 1;
const MAX_TOKENS: usize = 256;
const MAX_K: usize = 7;
/// The texts of the gate: two chats, code, prose, a summary and a thinking text.
const NAMES: [&str; 6] = [
    "00-chat.json",
    "05-chat.json",
    "08-code.json",
    "16-prose.json",
    "24-summary.json",
    "32-think.json",
];
/// Two tokens that close the reply, fed one a pass after the last sampled token, as the job feeds the closing tokens
/// of the template. Any ids do: the gate compares the bytes of the head, not its text.
const CLOSING: [u32; 2] = [198, 271];

fn dirs(who: &str) -> Option<(PathBuf, PathBuf, PathBuf)> {
    let model = model_dir(who)?;
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    let drafter = std::env::var_os("DFLASH2_DIR").map(PathBuf::from);
    let texts = std::env::var_os("MTP_TEXTS").map(PathBuf::from);
    match (drafter, texts) {
        (Some(d), Some(t)) if d.join("model.safetensors").exists() && t.exists() => Some((model, d, t)),
        _ => {
            assert!(
                !require,
                "DFLASH2_DIR has no model.safetensors or MTP_TEXTS is missing, and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("{who}: skipped, DFLASH2_DIR or MTP_TEXTS is not set");
            None
        }
    }
}

/// The engine with the drafter of `drafter`, two slots, the `e4m3` cache of the GB10 profile and `bf16` dense weights
/// (the drafter's cubin reads `bf16` items).
fn open(model: &std::path::Path, drafter: &std::path::Path) -> Inkling2Sm121Engine {
    let config = Config {
        drafter: Some(drafter.to_owned()),
        ..config(model, &[SEQ, SEQ], CacheFormat::E4m3)
    };
    let engine = Inkling2Sm121Engine::open(config, &test_cards::card()).unwrap_or_else(|e| panic!("{e}"));
    let limits = engine.limits();
    let drafts = limits
        .drafts
        .as_ref()
        .expect("an engine with a drafter declares drafts");
    assert!(drafts.rows_exact && drafts.max_k as usize == MAX_K && drafts.cycles == [3]);
    engine
}

/// The prompt of each text: its ids up to `start`.
fn prompts(texts: &std::path::Path) -> Vec<(String, Vec<u32>)> {
    let all: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(texts).unwrap()).unwrap();
    NAMES
        .iter()
        .map(|name| {
            let text = all
                .iter()
                .find(|t| t["name"] == *name)
                .unwrap_or_else(|| panic!("no text {name} in MTP_TEXTS"));
            let start = text["start"].as_u64().unwrap() as usize;
            let ids: Vec<u32> = text["ids"].as_array().unwrap()[..start]
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            (name.to_string(), ids)
        })
        .collect()
}

fn settings(temperature: f64, seed: u64) -> Settings {
    Settings {
        temperature,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed,
    }
}

fn rows_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The logit rows of a pass, in order.
fn logit_rows(out: &nagaya_abi::PassOut) -> Vec<Vec<f32>> {
    out.outputs
        .iter()
        .filter(|o| o.name == "logits")
        .map(|o| rows_f32(&o.bytes))
        .collect()
}

/// The token drawn from the logit row of position `q`: the plain draw at `q + 1`, the position of the token.
fn draw(row: &[f32], s: &Settings, q: u64) -> u32 {
    assert_eq!(row.len(), LOGITS);
    pick(row, s, q + 1).unwrap().token
}

/// Every stored part of `slot`: the fixed parts whole, the cells of its count, the rows of a ring that it covers.
fn slot_parts(engine: &mut Inkling2Sm121Engine, slot: u32) -> Vec<Vec<u8>> {
    let state = State::Slot(slot);
    let limits = engine.limits();
    let n = engine.slot_high(slot);
    let mut out = Vec::new();
    for (id, part) in limits.parts.iter().enumerate() {
        let row = part.shape.iter().product::<u64>() * part.dtype.element_bytes();
        match part.kind {
            PartKind::Fixed => {
                let mut bytes = vec![0u8; row as usize];
                engine.parts().unwrap().part_read(state, id, &mut bytes).unwrap();
                out.push(bytes);
            }
            PartKind::Cells | PartKind::Ring if n > 0 => {
                let (from, count) = if part.kind == PartKind::Ring {
                    let span = engine.coverage().unwrap().coverage(state, id, &[]);
                    (span.start, span.end - span.start)
                } else {
                    (0, n)
                };
                let mut bytes = vec![0u8; (row * count) as usize];
                engine
                    .parts()
                    .unwrap()
                    .cells_read(state, id, from, count, &mut bytes)
                    .unwrap();
                out.push(bytes);
            }
            _ => {}
        }
    }
    out
}

/// The token count of `slot` and the blake3 of each of its stored parts (`slot_parts`).
fn slot_hashes(engine: &mut Inkling2Sm121Engine, slot: u32) -> (u64, Vec<blake3::Hash>) {
    let n = engine.slot_high(slot);
    (
        n,
        slot_parts(engine, slot)
            .iter()
            .map(|bytes| blake3::hash(bytes))
            .collect(),
    )
}

fn same_hashes(
    engine: &Inkling2Sm121Engine,
    want: &(u64, Vec<blake3::Hash>),
    got: &(u64, Vec<blake3::Hash>),
    what: &str,
) {
    assert_eq!(want.0, got.0, "{what}: the token counts differ");
    assert_eq!(want.1.len(), got.1.len(), "{what}");
    let limits = engine.limits();
    // The stored parts in the order of `slot_parts`, for the name of a part that differs.
    let names: Vec<&str> = limits
        .parts
        .iter()
        .filter(|p| p.kind == PartKind::Fixed || (want.0 > 0 && matches!(p.kind, PartKind::Cells | PartKind::Ring)))
        .map(|p| p.name.as_str())
        .collect();
    for (i, (a, b)) in want.1.iter().zip(&got.1).enumerate() {
        assert!(
            a == b,
            "{what}: the part {} differs",
            names.get(i).copied().unwrap_or("?")
        );
    }
}

fn same_parts(engine: &mut Inkling2Sm121Engine, what: &str) {
    let plain = slot_hashes(engine, PLAIN);
    let drafted = slot_hashes(engine, DRAFTED);
    same_hashes(engine, &plain, &drafted, what);
}

/// Empty `slot`, and feed the prompt as a prefill in blocks of 512 with the logits of its last row.
fn prefill(engine: &mut Inkling2Sm121Engine, slot: u32, prompt: &[u32]) -> Vec<f32> {
    assert_eq!(engine.slot_clear(slot), WriteResult::Ok);
    let mut at = 0;
    let mut last = Vec::new();
    while at < prompt.len() {
        let end = (at + 512).min(prompt.len());
        let logits = if end == prompt.len() {
            vec![end as u64 - 1]
        } else {
            Vec::new()
        };
        let out = engine
            .pass(&[segment(slot, at as u64, &prompt[at..end], logits, None)], &[])
            .unwrap_or_else(|e| panic!("{}", e.message));
        last = logit_rows(&out).pop().unwrap_or_default();
        at = end;
    }
    last
}

/// Feed `tokens` one a pass, with no logits: the head of the job.
fn feed_head(engine: &mut Inkling2Sm121Engine, slot: u32, tokens: &[u32]) {
    for token in tokens {
        let at = engine.slot_high(slot);
        engine
            .pass(&[segment(slot, at, &[*token], Vec::new(), None)], &[])
            .unwrap_or_else(|e| panic!("{}", e.message));
    }
}

/// The reply with no drafts, one token a pass, on slot `PLAIN`. It ends at a stop token or at `MAX_TOKENS`; the slot
/// holds every token of it but the last.
fn plain_reply(engine: &mut Inkling2Sm121Engine, prompt: &[u32], s: &Settings, stops: &[u32]) -> Vec<u32> {
    let mut row = prefill(engine, PLAIN, prompt);
    let mut tokens = Vec::new();
    loop {
        let q = engine.slot_high(PLAIN) - 1;
        let t = draw(&row, s, q);
        tokens.push(t);
        if stops.contains(&t) || tokens.len() == MAX_TOKENS {
            return tokens;
        }
        let at = q + 1;
        let out = engine
            .pass(&[segment(PLAIN, at, &[t], vec![at], None)], &[])
            .unwrap_or_else(|e| panic!("{}", e.message));
        row = logit_rows(&out).pop().unwrap();
    }
}

/// How the test picks the `K` of a block.
#[derive(Clone, Copy, Debug)]
enum Cut {
    /// `K` is this count, or fewer where the reply's end or the slot binds.
    Forced(usize),
    /// `K` grows while the product of the scripted confidences stays above 0.3.
    Confidence,
}

/// What a drafted reply did, for the report.
#[derive(Debug, Default)]
struct Blocks {
    blocks: usize,
    checked: usize,
    kept: usize,
    rewinds: usize,
    ended_inside: usize,
}

/// A hash of the words, for the scripted wrong depths and confidences.
fn mix(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_add(0x632b_e59b_d9b4_e019);
    x ^= x >> 31;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 29)
}

/// The script of drafts after the anchor at count `n`: the tokens of the reply with no drafts after it, with a wrong
/// draft at a depth from 1 to 7 that depends on `n` (or none, at depth 8), and a confidence for each draft.
fn script(base: usize, truth: Vec<u32>, seed: u64) -> Box<dyn FnMut(u64, u32) -> DraftOut> {
    Box::new(move |n, anchor| {
        let index = n as usize - base;
        assert_eq!(
            truth.get(index),
            Some(&anchor),
            "the anchor at {n} is the reply's token"
        );
        let wrong = 1 + (mix(seed, n) % 8) as usize;
        let tokens: Vec<u32> = (1..=MAX_K)
            .map(|d| {
                let right = truth.get(index + d).copied().unwrap_or(0);
                if d == wrong { (right + 1) % LOGITS as u32 } else { right }
            })
            .collect();
        let confidence = (1..=MAX_K)
            .map(|d| (mix(seed ^ 0x5eed, n * 8 + d as u64) % 1001) as f32 / 1000.0)
            .collect();
        DraftOut { tokens, confidence }
    })
}

/// The reply with drafts on slot `DRAFTED`, by the loop of the job (design 1.1). It gives the tokens and what the blocks
/// did. The slot holds every token but the last, as after a reply with no drafts.
/// Where the drafts of a reply come from.
enum Source {
    /// `Drafts::draft`: the drafter launch.
    Drafter,
    /// A script of the test (`script`), called with the count and the anchor in place of `Drafts::draft`.
    Script(Box<dyn FnMut(u64, u32) -> DraftOut>),
}

fn drafted_reply(
    engine: &mut Inkling2Sm121Engine,
    prompt: &[u32],
    s: &Settings,
    stops: &[u32],
    cut: Cut,
    source: &mut Source,
) -> (Vec<u32>, Blocks) {
    let row = prefill(engine, DRAFTED, prompt);
    let mut stats = Blocks::default();
    let q = engine.slot_high(DRAFTED) - 1;
    let mut b = draw(&row, s, q);
    let mut tokens = vec![b];
    if stops.contains(&b) || tokens.len() == MAX_TOKENS {
        return (tokens, stats);
    }
    loop {
        let n = engine.slot_high(DRAFTED);
        let out = match source {
            Source::Drafter => engine
                .drafts()
                .expect("the engine declares drafts")
                .draft(State::Slot(DRAFTED), b)
                .unwrap_or_else(|e| panic!("a draft at {n} failed: {e:?}")),
            Source::Script(script) => script(n, b),
        };
        assert_eq!((out.tokens.len(), out.confidence.len()), (MAX_K, MAX_K));
        let room = (MAX_TOKENS - tokens.len() - 1).min(SEQ - n as usize - 1);
        let k = match cut {
            Cut::Forced(k) => k,
            Cut::Confidence => {
                let mut prod = 1.0f32;
                out.confidence
                    .iter()
                    .take_while(|c| {
                        prod *= **c;
                        prod > 0.3
                    })
                    .count()
            }
        }
        .min(room);
        let mut block = vec![b];
        block.extend(&out.tokens[..k]);
        let positions: Vec<u64> = (n..n + block.len() as u64).collect();
        let verify = Segment {
            decode_rows: true,
            ..segment(DRAFTED, n, &block, positions, None)
        };
        let rows = logit_rows(
            &engine
                .pass(&[verify], &[])
                .unwrap_or_else(|e| panic!("a verify pass of {} rows at {n}: {}", block.len(), e.message)),
        );
        assert_eq!(rows.len(), k + 1);
        stats.blocks += 1;
        stats.checked += k;
        let mut end = None;
        let mut last = k;
        for (i, row) in rows.iter().enumerate() {
            let t = draw(row, s, n + i as u64);
            tokens.push(t);
            if stops.contains(&t) || tokens.len() == MAX_TOKENS {
                end = Some(i);
                last = i;
                break;
            }
            if i < k && out.tokens[i] == t {
                stats.kept += 1;
                continue;
            }
            last = i;
            break;
        }
        // Every exit from a block passes through the rewind: the slot keeps the anchor and the kept drafts.
        if last < k {
            let to = n + last as u64 + 1;
            assert_eq!(
                engine.drafts().unwrap().rewind(State::Slot(DRAFTED), to),
                WriteResult::Ok,
                "{:?}",
                engine.last_error()
            );
            stats.rewinds += 1;
        }
        if end.is_some() {
            if last < k {
                stats.ended_inside += 1;
            }
            return (tokens, stats);
        }
        b = *tokens.last().unwrap();
    }
}

/// The reply with no drafts of a request: its tokens, and the hashes of its slot at the end of the reply and after
/// the head.
struct Reference {
    tokens: Vec<u32>,
    end: (u64, Vec<blake3::Hash>),
    head: (u64, Vec<blake3::Hash>),
}

/// The head of a reply: its last sampled token and the closing tokens.
fn head_of(tokens: &[u32]) -> Vec<u32> {
    let mut head = vec![*tokens.last().unwrap()];
    head.extend(CLOSING);
    head
}

fn reference(engine: &mut Inkling2Sm121Engine, prompt: &[u32], s: &Settings, stops: &[u32]) -> Reference {
    let tokens = plain_reply(engine, prompt, s, stops);
    let end = slot_hashes(engine, PLAIN);
    feed_head(engine, PLAIN, &head_of(&tokens));
    let head = slot_hashes(engine, PLAIN);
    Reference { tokens, end, head }
}

/// Run one request with drafts against its reply with no drafts: the same tokens, and the same parts at the end of the
/// reply and after the head. It gives what the drafted blocks did.
fn same_reply(
    engine: &mut Inkling2Sm121Engine,
    plain: &Reference,
    prompt: &[u32],
    s: &Settings,
    stops: &[u32],
    (cut, drafter): (Cut, bool),
    what: &str,
) -> Blocks {
    let mut source = if drafter {
        Source::Drafter
    } else {
        Source::Script(script(prompt.len(), plain.tokens.clone(), s.seed ^ prompt.len() as u64))
    };
    let (tokens, stats) = drafted_reply(engine, prompt, s, stops, cut, &mut source);
    assert_eq!(tokens, plain.tokens, "{what}: the tokens differ");
    let end = slot_hashes(engine, DRAFTED);
    same_hashes(engine, &plain.end, &end, &format!("{what}: at the end of the reply"));
    feed_head(engine, DRAFTED, &head_of(&tokens));
    let head = slot_hashes(engine, DRAFTED);
    same_hashes(engine, &plain.head, &head, &format!("{what}: after the head"));
    stats
}

#[test]
fn replies_with_drafts_equal_replies_without_them() {
    let Some((model, drafter, texts)) = dirs("replies_with_drafts_equal_replies_without_them") else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(5400), "the drafts gate of the engine");
    let mut engine = open(&model, &drafter);
    let scripted: Vec<(Cut, bool)> = (1..=MAX_K)
        .map(Cut::Forced)
        .chain([Cut::Confidence])
        .map(|cut| (cut, false))
        .collect();
    let drafted = [Cut::Forced(1), Cut::Forced(4), Cut::Forced(MAX_K), Cut::Confidence].map(|cut| (cut, true));
    let samplings = [settings(0.0, 0), settings(0.7, 7), settings(1.0, 11)];
    let mut total = [Blocks::default(), Blocks::default()];
    for (name, prompt) in prompts(&texts) {
        for s in &samplings {
            let plain = reference(&mut engine, &prompt, s, &[]);
            for (cut, drafter) in scripted.iter().chain(&drafted) {
                let source = if *drafter { "the drafter" } else { "the script" };
                let what = format!("{name}, temperature {}, {cut:?}, {source}", s.temperature);
                let stats = same_reply(&mut engine, &plain, &prompt, s, &[], (*cut, *drafter), &what);
                println!("{what}: {stats:?}");
                if matches!(cut, Cut::Forced(_)) {
                    assert!(stats.checked > 0, "{what}: no block checked a draft");
                }
                let t = &mut total[usize::from(*drafter)];
                t.blocks += stats.blocks;
                t.checked += stats.checked;
                t.kept += stats.kept;
                t.rewinds += stats.rewinds;
            }
        }
        // A stop token inside a block: a token of the reply at its first place, past the start.
        for s in &samplings[..2] {
            let truth = plain_reply(&mut engine, &prompt, s, &[]);
            let Some(at) = (40..truth.len()).find(|&i| !truth[..i].contains(&truth[i])) else {
                continue;
            };
            let stops = [truth[at]];
            let plain = reference(&mut engine, &prompt, s, &stops);
            assert_eq!(plain.tokens.len(), at + 1, "the stop ends the reply at its first place");
            for drafter in [false, true] {
                for cut in [Cut::Forced(MAX_K), Cut::Confidence] {
                    let what = format!(
                        "{name}, temperature {}, {cut:?}, a stop at {at}, {}",
                        s.temperature,
                        if drafter { "the drafter" } else { "the script" }
                    );
                    let stats = same_reply(&mut engine, &plain, &prompt, s, &stops, (cut, drafter), &what);
                    println!("{what}: {stats:?}");
                    total[usize::from(drafter)].ended_inside += stats.ended_inside;
                }
            }
        }
    }
    println!("in all, the script: {:?}", total[0]);
    println!("in all, the drafter: {:?}", total[1]);
    let [script, drafter] = &total;
    assert!(script.kept > 0 && script.rewinds > 0, "the script: {script:?}");
    assert!(
        script.ended_inside > 0,
        "no stop of the script ended a reply inside a block: {script:?}"
    );
    // The drafter's drafts are its own: they are kept and refused as they fall (D1b: about 2 of 7 kept a block).
    assert!(drafter.kept > 0 && drafter.rewinds > 0, "the drafter: {drafter:?}");
    println!(
        "the drafter kept {:.3} drafts a block over {} blocks",
        drafter.kept as f64 / drafter.blocks.max(1) as f64,
        drafter.blocks
    );
}

#[test]
fn a_verify_pass_of_up_to_8_rows_gives_every_row_the_bits_of_its_decode_step() {
    let Some((model, drafter, texts)) =
        dirs("a_verify_pass_of_up_to_8_rows_gives_every_row_the_bits_of_its_decode_step")
    else {
        return;
    };
    let _guard = watchdog(Duration::from_secs(1200), "the verify rows of the engine");
    let mut engine = open(&model, &drafter);
    let (_, prompt) = prompts(&texts).swap_remove(3);
    for rows in 1..=MAX_K + 1 {
        prefill(&mut engine, PLAIN, &prompt[..prompt.len() - rows]);
        prefill(&mut engine, DRAFTED, &prompt[..prompt.len() - rows]);
        let n = engine.slot_high(PLAIN);
        let ids = &prompt[prompt.len() - rows..];
        let mut want = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            let at = n + i as u64;
            let out = engine.pass(&[segment(PLAIN, at, &[*id], vec![at], None)], &[]).unwrap();
            want.extend(logit_bits(&out));
        }
        let positions: Vec<u64> = (n..n + rows as u64).collect();
        let verify = Segment {
            decode_rows: true,
            ..segment(DRAFTED, n, ids, positions, None)
        };
        let got = logit_bits(&engine.pass(&[verify], &[]).unwrap());
        assert_eq!(got.len(), rows);
        for (r, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                a == b,
                "a verify pass of {rows} rows: row {r} differs from its decode step"
            );
        }
        same_parts(&mut engine, &format!("a verify pass of {rows} rows"));
    }
    // A segment of 9 rows with decode rows is refused and changes nothing.
    let n = engine.slot_high(DRAFTED);
    let before = slot_parts(&mut engine, DRAFTED);
    let ids: Vec<u32> = prompt[..9].to_vec();
    let nine = Segment {
        decode_rows: true,
        ..segment(DRAFTED, n, &ids, (n..n + 9).collect(), None)
    };
    let error = engine.pass(&[nine], &[]).unwrap_err();
    assert!(matches!(error.kind, PassErrorKind::Refused), "{}", error.message);
    assert!(error.message.contains("decode rows"), "{}", error.message);
    assert_eq!(slot_parts(&mut engine, DRAFTED), before);
}
