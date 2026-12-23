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
    const BUILD: &str = include_str!("../../nagaya/src/service/build.rs");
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
            "crates/nagaya/src/service/build.rs",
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
    repo_replay(false);
}

#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn whole_file_source_index_answers() {
    repo_replay(true);
}

fn repo_replay(whole: bool) {
    assert!(!common::model_absent(Which::Mini));
    let model_dir = card::model_dir(Which::Mini);
    let tokenizer = Tokenizer::from_file(&model_dir.join("tokenizer.json")).unwrap();
    let fragments = source_fragments();
    let sources = [
        ("nagaya", include_str!("../../nagaya/src/park.rs")),
        ("nagaya", include_str!("../../nagaya/src/service/build.rs")),
        ("nagaya_store", include_str!("../../nagaya-store/src/lib.rs")),
    ];
    let start = Instant::now();
    let index = (!whole).then(|| SourceIndex::new(&fragments));
    let whole_index = whole.then(|| WholeIndex::new(&sources));
    eprintln!("source index build {:?}", start.elapsed());
    let mut corpus = tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>").unwrap();
    let filler = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    let mut offsets = Vec::new();
    if whole {
        let paths = [
            "crates/nagaya/src/park.rs",
            "crates/nagaya/src/service/build.rs",
            "crates/nagaya-store/src/lib.rs",
        ];
        for (path, (_, source)) in paths.into_iter().zip(sources) {
            corpus.extend(tokenizer.encode_content(&format!("\n// File: {path}\n")).unwrap());
            offsets.push(
                source
                    .split_inclusive('\n')
                    .map(|line| {
                        let page = u16::try_from(corpus.len() / PAGE).unwrap();
                        corpus.extend(tokenizer.encode_content(line).unwrap());
                        page
                    })
                    .collect::<Vec<_>>(),
            );
        }
        eprintln!("whole source corpus before padding: {} tokens", corpus.len());
    } else {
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
    }
    let pinned = if whole {
        let page = |file: usize, definition: &str| {
            let line = sources[file]
                .1
                .lines()
                .position(|line| line.trim_start().starts_with(definition))
                .unwrap();
            offsets[file][line]
        };
        [
            [page(0, "pub fn open_store("), page(2, "pub fn open_with_limits(")],
            [page(1, "fn rewind("), page(2, "pub fn write_snapshots(")],
        ]
    } else {
        [[1, 512], [128, 896]]
    };
    let resolve = |question| {
        if let Some(index) = &whole_index {
            index
                .resolve(question)
                .map(|locations| locations.map(|(file, line)| offsets[file][line]))
        } else {
            index.as_ref().unwrap().windows(question)
        }
    };
    if !whole {
        corpus.extend(filler.iter().copied().cycle().take(DEPTH - corpus.len()));
    }
    let mut engine = Inkling2Engine::open(
        Config {
            model_dir,
            slots: vec![corpus.len() + 512],
            max_block: DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            cache: KvFormat::Bf16,
            mode: None,
            template: None,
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
            "Which two Tier variants does the constructor called by `open_store` insert into the store budget map? Reply with only the two unqualified variant names.",
            ["Host", "Nvme"],
            pinned[0],
        ),
        (
            "Which exact method does the snapshot writer called by `rewind` use to publish the final row count after all part writes? Reply with only the unqualified method name.",
            ["set_n", ""],
            pinned[1],
        ),
    ];
    let mut scores = [0; 3];
    for (question, expected, pinned) in questions {
        let lookup_start = Instant::now();
        let indexed = resolve(question).expect("the whole-file index must resolve one cross-file call");
        assert_eq!(indexed, pinned);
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

#[test]
fn whole_file_index_resolves_alias_and_rejects_ambiguity() {
    let files = [
        (
            "client",
            "use store::{write as restore};\nfn rewind() { restore(); }\nfn ambiguous() { restore(); other::write(); }",
        ),
        ("store", "pub fn write() {}"),
        ("other", "pub fn write() {}"),
    ];
    let index = WholeIndex::new(&files);
    assert_eq!(index.resolve("How does rewind work?"), Some([(0, 1), (1, 0)]));
    assert_eq!(index.resolve("How does ambiguous work?"), None);
    assert_eq!(index.resolve("How does write work?"), None);
    assert_eq!(index.resolve("How does missing work?"), None);
}

/// A lexical probe for explicit imports and two-segment call paths in sampled files.
struct WholeIndex<'a> {
    files: &'a [(&'a str, &'a str)],
    definitions: Vec<(&'a str, usize, usize, &'a str)>,
    imports: Vec<Vec<(&'a str, &'a str, &'a str)>>,
}

impl<'a> WholeIndex<'a> {
    fn new(files: &'a [(&'a str, &'a str)]) -> Self {
        let mut definitions = Vec::new();
        let mut imports = Vec::new();
        for (file, &(_, source)) in files.iter().enumerate() {
            let lines: Vec<_> = source.lines().collect();
            for (line, raw) in lines.iter().enumerate() {
                let trimmed = raw.trim_start();
                let mut words = identifiers(trimmed);
                let first = words.next();
                let keyword = if first == Some("pub") { words.next() } else { first };
                if keyword != Some("fn") {
                    continue;
                }
                let name = words.next().unwrap();
                let indent = raw.len() - trimmed.len();
                let body_start = raw.as_ptr().addr() - source.as_ptr().addr();
                let body_end = if raw.trim_end().ends_with('}') {
                    body_start + raw.len()
                } else {
                    let closing = lines[line + 1..]
                        .iter()
                        .find(|next| next.trim() == "}" && next.len() - next.trim_start().len() == indent);
                    closing.map_or(body_start + raw.len(), |last| {
                        last.as_ptr().addr() - source.as_ptr().addr() + last.len()
                    })
                };
                definitions.push((name, file, line, &source[body_start..body_end]));
            }
            let mut bindings = Vec::new();
            for item in source.split(';').filter_map(|chunk| {
                let stmt = chunk
                    .rsplit_once("\nuse ")
                    .map(|(_, stmt)| stmt)
                    .or_else(|| chunk.trim_start().strip_prefix("use "))?;
                Some(stmt)
            }) {
                let Some((module, names)) = item.split_once("::") else {
                    continue;
                };
                let names = names.trim().trim_start_matches('{').trim_end_matches('}');
                for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let (name, alias) = name
                        .split_once(" as ")
                        .map_or((name, name), |(name, alias)| (name.trim(), alias.trim()));
                    if identifiers(name).next() == Some(name) && identifiers(alias).next() == Some(alias) {
                        bindings.push((alias, module, name));
                    }
                }
            }
            imports.push(bindings);
        }
        Self {
            files,
            definitions,
            imports,
        }
    }

    fn resolve(&self, query: &str) -> Option<[(usize, usize); 2]> {
        let query = query
            .split_once('`')
            .and_then(|(_, rest)| rest.split_once('`'))
            .map_or(query, |(name, _)| name);
        let mut callers = self
            .definitions
            .iter()
            .filter(|(name, ..)| identifiers(query).any(|word| word == *name));
        let &(_, caller, start, body) = callers.next()?;
        if callers.next().is_some() {
            return None;
        }
        let mut edges = std::collections::BTreeSet::new();
        for before in body.split('(').rev().skip(1) {
            let path = before
                .trim_end()
                .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
                .next()?;
            let mut names = path.rsplit("::");
            let Some(name) = names.next() else { continue };
            let qualifier = names.next();
            if names.next().is_some() {
                continue;
            }
            let bindings = &self.imports[caller];
            let target = match qualifier {
                Some(qualifier) => {
                    let module = bindings
                        .iter()
                        .find(|&&(alias, _, _)| alias == qualifier)
                        .map_or(qualifier, |&(_, module, _)| module);
                    Some((module, name))
                }
                None => bindings
                    .iter()
                    .find(|&&(alias, _, _)| alias == name)
                    .map(|&(_, module, name)| (module, name)),
            };
            if let Some((module, name)) = target {
                edges.extend(self.definitions.iter().filter_map(|&(symbol, file, line, _)| {
                    (file != caller && self.files[file].0 == module && symbol == name).then_some((file, line))
                }));
            }
        }
        (edges.len() == 1).then(|| [(caller, start), *edges.first().unwrap()])
    }
}

#[test]
fn whole_file_index_resolves_nagaya_calls() {
    let files = [
        ("nagaya", include_str!("../../nagaya/src/park.rs")),
        ("nagaya", include_str!("../../nagaya/src/service/build.rs")),
        ("nagaya_store", include_str!("../../nagaya-store/src/lib.rs")),
    ];
    let index = WholeIndex::new(&files);
    for (query, caller, target) in [
        (
            "Which two Tier variants does the constructor called by `open_store` insert into the store budget map?",
            0,
            "pub fn open_with_limits(",
        ),
        (
            "Which exact method does the snapshot writer called by `rewind` use to publish the final row count after all part writes?",
            1,
            "pub fn write_snapshots(",
        ),
    ] {
        let [(file, _), (callee, line)] = index.resolve(query).unwrap_or_else(|| panic!("unresolved: {query}"));
        assert_eq!((file, callee), (caller, 2));
        assert!(
            files[callee]
                .1
                .lines()
                .nth(line)
                .unwrap()
                .trim_start()
                .starts_with(target)
        );
    }
}
