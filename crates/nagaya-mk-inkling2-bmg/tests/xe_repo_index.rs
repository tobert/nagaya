//! Source-index replay over actual Nagaya Rust files on an exclusive B70.
#![cfg(feature = "oracle-pages")]

mod common;

#[test]
fn repo_index_follows_existing_cross_file_calls() {
    let fragments = source_fragments();
    let index = SourceIndex::new(&fragments);
    assert_eq!(index.windows("What does open_store open?"), Some([1, 512]));
    assert_eq!(index.windows("How does rewind restore the mark?"), Some([128, 896]));
    assert_eq!(index.windows("How does rewind_backup restore a mark?"), None);
}

use common::{Which, card};
use nagaya_abi::{Engine, PartKind, Slots, State, WriteResult};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_mk_inkling2_bmg::{
    Inkling2Engine,
    spec::{Config, DEFAULT_EXTRA_RUNS, DEFAULT_MAX_BLOCK, KvFormat, RING_ROWS, WINDOW},
};
use nagaya_store::{Restored, snapshot_from_engine, write_snapshots};
use std::time::Instant;

const PAGE: usize = 64;
const DEPTH: usize = 65_536;

struct Fragment {
    path: &'static str,
    definition: &'static str,
    page: u16,
}

fn source_fragments() -> [Fragment; 4] {
    const PARK: &str = include_str!("../../nagaya/src/park.rs");
    const BUILD: &str = include_str!("../../nagaya/src/council/build.rs");
    const STORE: &str = include_str!("../../nagaya-store/src/lib.rs");
    [
        (
            "crates/nagaya/src/park.rs",
            PARK,
            "pub fn open_store(",
            "\n/// Store each state",
            1,
        ),
        (
            "crates/nagaya/src/council/build.rs",
            BUILD,
            "fn rewind(",
            "\n    /// Seal the context",
            128,
        ),
        (
            "crates/nagaya-store/src/lib.rs",
            STORE,
            "pub fn open_with_limits(",
            "\n    fn open_inner(",
            512,
        ),
        (
            "crates/nagaya-store/src/lib.rs",
            STORE,
            "pub fn write_snapshots(",
            "\n/// Make a snapshot",
            896,
        ),
    ]
    .map(|(path, source, start, end, page)| {
        let offset = source.find(start).unwrap();
        let definition = source[offset..].split_once(end).unwrap().0;
        Fragment { path, definition, page }
    })
}

fn identifiers(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|word| !word.is_empty())
}

/// A lexical index for the sampled definitions. Resolve only unique cross-file calls.
struct SourceIndex<'a> {
    fragments: &'a [Fragment],
    symbols: Vec<&'a str>,
}

impl<'a> SourceIndex<'a> {
    fn new(fragments: &'a [Fragment]) -> Self {
        let symbols = fragments
            .iter()
            .map(|fragment| {
                identifiers(fragment.definition)
                    .skip_while(|&word| word != "fn")
                    .nth(1)
                    .unwrap()
            })
            .collect();
        Self { fragments, symbols }
    }

    fn windows(&self, query: &str) -> Option<[u16; 2]> {
        let caller =
            &self.fragments[identifiers(query).find_map(|word| self.symbols.iter().position(|&s| s == word))?];
        let mut callees = self.fragments.iter().zip(&self.symbols).filter(|(callee, symbol)| {
            caller.path != callee.path
                && caller.definition.match_indices(*symbol).any(|(at, name)| {
                    let before = &caller.definition[..at];
                    let after = &caller.definition[at + name.len()..];
                    before
                        .chars()
                        .next_back()
                        .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
                        && after.trim_start().starts_with('(')
                })
        });
        let callee = callees.next()?.0;
        if callees.next().is_some() {
            return None;
        }
        let mut pages = [caller.page, callee.page];
        pages.sort_unstable();
        (usize::from(pages[1] - pages[0]) >= WINDOW / PAGE).then_some(pages)
    }
}

#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn repo_source_index_answers_at_64k() {
    assert!(!common::model_absent(Which::Mini));
    let model_dir = card::model_dir(Which::Mini);
    let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json")).unwrap();
    let fragments = source_fragments();
    let start = Instant::now();
    let index = SourceIndex::new(&fragments);
    eprintln!("source index build {:?}", start.elapsed());
    let mut corpus = tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>").unwrap();
    let filler = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    for fragment in &fragments {
        let at = usize::from(fragment.page) * PAGE;
        corpus.extend(filler.iter().copied().cycle().take(at - corpus.len()));
        let text = format!("\n// File: {}\n{}\n", fragment.path, fragment.definition);
        let tokens = tokenizer.encode_content(&text).unwrap();
        assert!(
            tokens.len() <= WINDOW,
            "{} needs {} tokens",
            fragment.path,
            tokens.len()
        );
        corpus.extend(tokens);
    }
    corpus.extend(filler.iter().copied().cycle().take(DEPTH - corpus.len()));
    let mut engine = Inkling2Engine::open(
        Config {
            model_dir,
            slots: vec![DEPTH + 512],
            max_block: DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            cache: KvFormat::Bf16,
        },
        &nagaya_mk_bmg::test_cards::card(),
    )
    .unwrap();
    let start = Instant::now();
    for (block, tokens) in corpus.chunks(DEFAULT_MAX_BLOCK).enumerate() {
        card::pass(&mut engine, 0, (block * DEFAULT_MAX_BLOCK) as u64, tokens, &[]);
    }
    eprintln!("dense prefix: {} tokens in {:?}", corpus.len(), start.elapsed());
    let end = corpus.len() as u64;
    let rows: Vec<_> = engine
        .limits()
        .parts
        .iter()
        .enumerate()
        .filter_map(|(id, part)| match part.kind {
            PartKind::Cells => Some((id, 0, end)),
            PartKind::Ring => Some((id, end - RING_ROWS as u64, RING_ROWS as u64)),
            _ => None,
        })
        .collect();
    let snapshot = snapshot_from_engine(&mut engine, State::Slot(0), &rows).unwrap();
    let questions = [
        (
            "Which two Tier variants does the constructor called by open_store insert into the store budget map? Reply with only the two unqualified variant names.",
            ["Host", "Nvme"],
            [1, 512],
        ),
        (
            "Which exact method does the snapshot writer called by rewind use to publish the final row count after all part writes? Reply with only the unqualified method name.",
            ["set_n", ""],
            [128, 896],
        ),
    ];
    let mut scores = [0; 3];
    for (question, expected, pinned) in questions {
        let lookup_start = Instant::now();
        let indexed = index.windows(question).unwrap();
        let lookup = lookup_start.elapsed();
        eprintln!("indexed {indexed:?}, evidence {pinned:?}, source lookup {lookup:?}");
        for (mode, (label, windows)) in [
            ("dense", None),
            ("pinned", Some(pinned)),
            ("source-index", Some(indexed)),
        ]
        .into_iter()
        .enumerate()
        {
            let start = Instant::now();
            assert_eq!(engine.slot_clear(0), WriteResult::Ok);
            assert!(matches!(
                write_snapshots(&mut engine, State::Slot(0), std::slice::from_ref(&snapshot)).unwrap(),
                Restored::Done
            ));
            if let Some(windows) = windows {
                engine.set_oracle_page_windows(0, windows).unwrap();
                engine.enable_compact_oracle(0).unwrap();
            }
            let reply = generate(&mut engine, &tokenizer, end, question);
            let total = start.elapsed() + if mode == 2 { lookup } else { std::time::Duration::ZERO };
            let mut actual: Vec<_> = identifiers(&reply).collect();
            let mut wanted: Vec<_> = expected.into_iter().filter(|word| !word.is_empty()).collect();
            actual.sort_unstable();
            wanted.sort_unstable();
            let correct = actual == wanted;
            scores[mode] += usize::from(correct);
            eprintln!("{label}: {total:?}, exact {correct}, answer {reply:?}");
        }
    }
    eprintln!("dense, pinned, source-index exact scores: {scores:?}");
    assert_eq!(scores[0], 2, "dense must establish that both questions are answerable");
    assert_eq!(scores[2], scores[1], "index replay must match the pinned control");
}

fn generate(engine: &mut Inkling2Engine, tokenizer: &Tokenizer, at: u64, question: &str) -> String {
    let mut cue = tokenizer
        .encode_content(&format!("\nEnd of source files.\n{question}"))
        .unwrap();
    cue.extend(
        tokenizer
            .encode("<|end_message|><|message_model|><|content_text|>")
            .unwrap(),
    );
    let position = at + cue.len() as u64;
    let mut logits = card::pass(engine, 0, at, &cue, &[position - 1]).remove(0);
    let stop = ["<|content_model_end_sampling|>", "<|end_message|>"].map(|s| tokenizer.token_id(s).unwrap());
    let mut tokens = Vec::new();
    for pos in position..position + 24 {
        let token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0 as u32;
        if stop.contains(&token) {
            break;
        }
        tokens.push(token);
        logits = card::pass(engine, 0, pos, &[token], &[pos]).remove(0);
    }
    tokenizer.decode_whole(&tokens).unwrap()
}
