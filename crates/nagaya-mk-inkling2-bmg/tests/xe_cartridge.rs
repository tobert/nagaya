//! Dense native-state cartridge probe. Release one B70 card as described in docs/deploy.md.
//! With INKLING2_MODEL_DIR and NAGAYA_TEST_CARDS set, run in a separate CARGO_TARGET_DIR:
//! cargo test --release -p nagaya-mk-inkling2-bmg --features xe --test xe_cartridge -- --ignored --test-threads=1 --nocapture
#![cfg(feature = "xe")]

mod common;

use common::{Which, card};
use nagaya_abi::{Engine, Parts, State, WriteResult};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_mk_inkling2_bmg::spec::{
    CONV_ROW, CONV_ROWS, DEFAULT_EXTRA_RUNS, DEFAULT_MAX_BLOCK, MAX_LOGIT_ROWS, Part, ROW_BYTES, WINDOW, part_list,
    ringed,
};
use std::io::{Read, Seek, Write};
use std::time::{Duration, Instant};

const CAPACITY: usize = 24_576;
const SOURCE: State = State::Slot(0);

fn feed(engine: &mut dyn Engine, slot: u32, from: usize, ids: &[u32]) {
    for (block, tokens) in ids.chunks(DEFAULT_MAX_BLOCK).enumerate() {
        card::pass(engine, slot, (from + block * DEFAULT_MAX_BLOCK) as u64, tokens, &[]);
    }
}

fn mount(
    parts: &mut dyn Parts,
    prefix_slot: u32,
    destination_slot: u32,
    strip: usize,
    prefix: usize,
    len: usize,
    mut artifact: Option<&mut std::fs::File>,
) -> (usize, usize) {
    let prefix_state = State::Slot(prefix_slot);
    let destination = State::Slot(destination_slot);
    let mut artifact_bytes = 0;
    let mut staged_bytes = 0;
    for (id, part) in part_list(DEFAULT_EXTRA_RUNS).into_iter().enumerate() {
        match part {
            Part::K(run) | Part::V(run) => {
                let (source, destination_row, rows, head) = if ringed(CAPACITY, run) {
                    (strip + len - WINDOW, prefix + len - WINDOW, WINDOW, 0)
                } else {
                    (strip, 0, len, prefix)
                };
                let row_bytes = ROW_BYTES as usize;
                let mut bytes = vec![0; (head + rows) * row_bytes];
                let (live, cartridge) = bytes.split_at_mut(head * row_bytes);
                if head > 0 {
                    parts.cells_read(prefix_state, id, 0, head as u64, live).unwrap();
                }
                if let Some(file) = artifact.as_deref_mut() {
                    file.read_exact(cartridge).unwrap();
                } else {
                    parts
                        .cells_read(SOURCE, id, source as u64, rows as u64, cartridge)
                        .unwrap();
                }
                assert_eq!(
                    parts.cells_write(destination, id, destination_row as u64, (head + rows) as u64, &bytes),
                    WriteResult::Ok,
                    "write part {id}"
                );
                artifact_bytes += rows * row_bytes;
                staged_bytes = staged_bytes.max(bytes.len());
            }
            Part::Conv(_) | Part::Cycles => {
                let size = if part == Part::Cycles {
                    4
                } else {
                    CONV_ROWS * CONV_ROW * 4
                };
                let mut bytes = vec![0; size];
                if let Some(file) = artifact.as_deref_mut() {
                    file.read_exact(&mut bytes).unwrap();
                } else {
                    parts.part_read(SOURCE, id, &mut bytes).unwrap();
                }
                assert_eq!(parts.part_write(destination, id, &bytes), WriteResult::Ok);
                artifact_bytes += size;
                staged_bytes = staged_bytes.max(size);
            }
        }
    }
    assert_eq!(parts.set_n(destination, (prefix + len) as u64), WriteResult::Ok);
    (artifact_bytes, staged_bytes)
}

fn write_artifact(parts: &mut dyn Parts, source: State, strip: usize, len: usize, writer: &mut std::fs::File) {
    for (id, part) in part_list(DEFAULT_EXTRA_RUNS).into_iter().enumerate() {
        let bytes = match part {
            Part::K(run) | Part::V(run) => {
                let rows = if ringed(CAPACITY, run) { WINDOW } else { len };
                let mut bytes = vec![0; rows * ROW_BYTES as usize];
                parts
                    .cells_read(source, id, (strip + len - rows) as u64, rows as u64, &mut bytes)
                    .unwrap();
                bytes
            }
            Part::Conv(_) | Part::Cycles => {
                let size = if part == Part::Cycles {
                    4
                } else {
                    CONV_ROWS * CONV_ROW * 4
                };
                let mut bytes = vec![0; size];
                parts.part_read(source, id, &mut bytes).unwrap();
                bytes
            }
        };
        writer.write_all(&bytes).unwrap();
    }
}

struct ScratchArtifact {
    path: std::path::PathBuf,
    file: std::fs::File,
}

impl ScratchArtifact {
    fn new() -> Self {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        std::fs::create_dir_all(&root).unwrap();
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = root.join(format!("cartridge-probe-{}-{serial}.bin", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        Self { path, file }
    }

    fn evict(&self) {
        self.file.sync_all().unwrap();
        let status = std::process::Command::new("python3")
            .args([
                "-c",
                "import os,sys; f=open(sys.argv[1], 'rb'); os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)",
            ])
            .arg(&self.path)
            .status()
            .unwrap();
        assert!(status.success());
    }
}

impl Drop for ScratchArtifact {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn log_normalizer(logits: &[f32]) -> f64 {
    let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    max + logits.iter().map(|&x| (f64::from(x) - max).exp()).sum::<f64>().ln()
}

fn kl(reference: &[f32], candidate: &[f32]) -> f64 {
    let r_norm = log_normalizer(reference);
    let c_norm = log_normalizer(candidate);
    reference
        .iter()
        .zip(candidate)
        .map(|(&r, &c)| {
            let r = f64::from(r) - r_norm;
            let c = f64::from(c) - c_norm;
            r.exp() * (r - c)
        })
        .sum()
}

fn top(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn dense_cartridge_replays_and_measures_shifted_mounts() {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let encode = |text: &str| tokenizer.encode_content(text).unwrap();
    let mut compile_prefix = encode("Beginning of an independent source file.\n");
    assert!(compile_prefix.len() >= 8);
    compile_prefix.truncate(8);
    let live_prefix = encode("You are reviewing a Rust project. Read this file and identify how the tests run.\n");
    let mut file = encode(include_str!("xe_bits.rs"));
    assert!(file.len() >= WINDOW);
    file.truncate(4096);
    let suffix = encode("\nQuestion: What does the test compare and what happens when the device changes?\n");
    let mut engine = card::open(Which::Mini, vec![CAPACITY; 3], DEFAULT_MAX_BLOCK);

    for (label, compile_prefix, live_prefix) in [
        ("exact", compile_prefix.as_slice(), compile_prefix.as_slice()),
        ("bare", &[][..], live_prefix.as_slice()),
        ("strip-eight", compile_prefix.as_slice(), live_prefix.as_slice()),
    ] {
        for slot in 0..3 {
            card::clear(&mut engine, slot);
        }
        let started = Instant::now();
        feed(&mut engine, 0, 0, compile_prefix);
        feed(&mut engine, 0, compile_prefix.len(), &file);
        let compile_time = started.elapsed();
        feed(&mut engine, 1, 0, live_prefix);
        let started = Instant::now();
        let (artifact, staging) = mount(
            engine.parts().unwrap(),
            1,
            2,
            compile_prefix.len(),
            live_prefix.len(),
            file.len(),
            None,
        );
        let mount_time = started.elapsed();
        let at = live_prefix.len() + file.len();
        let rows: Vec<u64> = (at as u64..(at + suffix.len().min(MAX_LOGIT_ROWS)) as u64).collect();
        let started = Instant::now();
        let mounted = card::pass(&mut engine, 2, at as u64, &suffix, &rows);
        let mounted_suffix_time = started.elapsed();

        // Continue the same prefix slot used by the mount and use the same file block boundaries.
        let started = Instant::now();
        feed(&mut engine, 1, live_prefix.len(), &file);
        let straight_prefill_time = started.elapsed();
        let reference = card::pass(&mut engine, 1, at as u64, &suffix, &rows);
        assert_eq!(mounted.len(), rows.len());
        assert_eq!(reference.len(), rows.len());
        let mut agreement = 0;
        let mut mean_kl = 0.0;
        for (reference, mounted) in reference.iter().zip(&mounted) {
            assert!(!reference.is_empty());
            assert_eq!(reference.len(), mounted.len());
            assert!(reference.iter().chain(mounted).all(|x| x.is_finite()));
            if label == "exact" {
                let (different, max_gap) = card::other_bits(reference, mounted);
                assert_eq!(different, 0, "exact replay changed logits (max gap {max_gap})");
            }
            agreement += usize::from(top(reference) == top(mounted));
            mean_kl += kl(reference, mounted);
        }
        mean_kl /= rows.len() as f64;
        eprintln!(
            "{label}: {} file tokens, compile {compile_time:?}, in-memory mount {mount_time:?}, \
             mounted suffix {mounted_suffix_time:?}, straight live file {straight_prefill_time:?}, \
             artifact {artifact} bytes, largest staging buffer {staging} bytes, top 1 {agreement}/{}, KL {mean_kl:.6}",
            file.len(),
            rows.len()
        );
    }
}

const XE_BITS: &str = "crates/nagaya-mk-inkling2-bmg/tests/xe_bits.rs";
const XE_FEED: &str = "crates/nagaya-mk-inkling2-bmg/tests/xe_feed.rs";
const CUDA_CACHE: &str = "crates/nagaya-mk-inkling2-sm121/src/cache.rs";
const PARK: &str = "crates/nagaya/src/park.rs";

struct Document<'a> {
    path: &'a str,
    text: String,
}

struct Question {
    prompt: &'static str,
    options: [&'static str; 3],
    correct: usize,
}

fn source_map(root: &std::path::Path, sources: &[Document<'_>]) -> Document<'static> {
    use std::fmt::Write as _;

    let tracked = std::process::Command::new("git")
        .args(["ls-files", "crates"])
        .current_dir(root)
        .output()
        .unwrap();
    assert!(tracked.status.success());
    let tracked = String::from_utf8(tracked.stdout).unwrap();
    let mut text = String::from("Nagaya workspace crates and selected source entry points.\n");
    for path in tracked
        .lines()
        .filter(|p| p.split('/').count() == 3 && p.ends_with("/Cargo.toml"))
    {
        writeln!(text, "crate {}", path.trim_end_matches("/Cargo.toml")).unwrap();
    }
    for doc in sources {
        writeln!(text, "\nFile {}", doc.path).unwrap();
        for (line, text_line) in doc.text.lines().enumerate() {
            let line_text = text_line.trim();
            if line_text.starts_with("fn ") || line_text.starts_with("pub fn ") || line_text.starts_with("pub struct ")
            {
                writeln!(text, "{}: {}", line + 1, line_text).unwrap();
            }
        }
    }
    Document {
        path: "nagaya-source-map",
        text,
    }
}

#[allow(clippy::too_many_arguments)]
fn explore(
    engine: &mut dyn Engine,
    tokenizer: &Tokenizer,
    label: &str,
    docs: &[Document<'_>],
    questions: &[Question],
    compile_prefix: Option<&[u32]>,
    manifest: bool,
    disk: bool,
    fork_questions: bool,
    private_prefix: Option<&str>,
    mut library: Option<&mut [ScratchArtifact]>,
) -> Vec<usize> {
    let encode = |text: &str| tokenizer.encode_content(text).unwrap();
    let mut cartridge_time = Duration::ZERO;
    let mut ingestion_time = Duration::ZERO;
    let mut corpus_tokens = 0;
    let mut cold_mount = Duration::ZERO;
    let mut slot = 1;
    for slot in 0..3 {
        card::clear(engine, slot);
    }
    let mut intro = String::from("You are navigating the Nagaya Rust repository. Use the provided evidence.\n");
    if manifest {
        intro.push_str("Files, in order:\n");
        for doc in docs {
            intro.push_str(doc.path);
            intro.push('\n');
        }
    }
    if let Some(private_prefix) = private_prefix {
        intro.push_str(private_prefix);
    }
    let intro = encode(&intro);
    feed(engine, slot, 0, &intro);
    let mut at = intro.len();
    for (index, doc) in docs.iter().enumerate() {
        let ids = encode(&doc.text);
        corpus_tokens += ids.len();
        let header = encode(&format!("\nBegin file: {}\n", doc.path));
        let footer = encode(&format!("\nEnd file: {}\n", doc.path));
        assert!(
            at + header.len() + ids.len() + footer.len() < CAPACITY - 512,
            "context exceeds capacity at {}",
            doc.path
        );
        feed(engine, slot, at, &header);
        at += header.len();
        if let Some(library) = &mut library {
            let artifact = &mut library[index].file;
            artifact.rewind().unwrap();
            let destination = 3 - slot;
            card::clear(engine, destination);
            let started = Instant::now();
            mount(
                engine.parts().unwrap(),
                slot,
                destination,
                0,
                at,
                ids.len(),
                Some(artifact),
            );
            ingestion_time += started.elapsed();
            slot = destination;
        } else if let Some(compile_prefix) = compile_prefix {
            assert!(ids.len() >= WINDOW, "{} needs a full sliding window", doc.path);
            card::clear(engine, 0);
            let started = Instant::now();
            feed(engine, 0, 0, compile_prefix);
            feed(engine, 0, compile_prefix.len(), &ids);
            let mut artifact = disk.then(|| {
                let mut artifact = ScratchArtifact::new();
                write_artifact(
                    engine.parts().unwrap(),
                    SOURCE,
                    compile_prefix.len(),
                    ids.len(),
                    &mut artifact.file,
                );
                artifact
            });
            cartridge_time += started.elapsed();

            let destination = 3 - slot;
            card::clear(engine, destination);
            if let Some(artifact) = &mut artifact {
                artifact.evict();
                artifact.file.rewind().unwrap();
                let started = Instant::now();
                let (bytes, _) = mount(
                    engine.parts().unwrap(),
                    slot,
                    destination,
                    compile_prefix.len(),
                    at,
                    ids.len(),
                    Some(&mut artifact.file),
                );
                cold_mount += started.elapsed();
                assert_eq!(artifact.file.stream_position().unwrap(), bytes as u64);
                assert_eq!(artifact.file.metadata().unwrap().len(), bytes as u64);
                card::clear(engine, destination);
                artifact.file.rewind().unwrap();
            }
            let started = Instant::now();
            mount(
                engine.parts().unwrap(),
                slot,
                destination,
                compile_prefix.len(),
                at,
                ids.len(),
                artifact.as_mut().map(|artifact| &mut artifact.file),
            );
            ingestion_time += started.elapsed();
            slot = destination;
        } else {
            let started = Instant::now();
            feed(engine, slot, at, &ids);
            ingestion_time += started.elapsed();
        }
        at += ids.len();
        feed(engine, slot, at, &footer);
        at += footer.len();
    }

    let mut head = fork_questions.then(|| {
        let mut head = ScratchArtifact::new();
        let started = Instant::now();
        write_artifact(engine.parts().unwrap(), State::Slot(slot), 0, at, &mut head.file);
        eprintln!(
            "{label}: saved {at}-position head in {:?}, {} bytes",
            started.elapsed(),
            head.file.metadata().unwrap().len()
        );
        head
    });
    let candidates = [" A", " B", " C"].map(|letter| {
        let ids = encode(letter);
        assert_eq!(ids.len(), 1, "{letter:?} must be a single token");
        ids[0] as usize
    });
    let mut correct = 0;
    let mut answers = Vec::with_capacity(questions.len());
    let mut first_readout = Duration::ZERO;
    for (i, question) in questions.iter().enumerate() {
        let ids = encode(&format!(
            "\nQuestion: {}\nA. {}\nB. {}\nC. {}\nAnswer:",
            question.prompt, question.options[0], question.options[1], question.options[2]
        ));
        let question_slot = if let Some(head) = &mut head {
            card::clear(engine, 0);
            head.file.rewind().unwrap();
            let started = Instant::now();
            mount(engine.parts().unwrap(), slot, 0, 0, 0, at, Some(&mut head.file));
            eprintln!("{label} Q{}: head restore {:?}", i + 1, started.elapsed());
            0
        } else {
            slot
        };
        let row = (at + ids.len() - 1) as u64;
        let started = Instant::now();
        let logits = card::pass(engine, question_slot, at as u64, &ids, &[row]).remove(0);
        if i == 0 {
            first_readout = started.elapsed();
        }
        if !fork_questions {
            at += ids.len();
        }
        let answer = (0..3)
            .max_by(|&a, &b| logits[candidates[a]].total_cmp(&logits[candidates[b]]))
            .unwrap();
        correct += usize::from(answer == question.correct);
        answers.push(answer);
        eprintln!(
            "{label} Q{}: chose {}, expected {}",
            i + 1,
            question.options[answer],
            question.options[question.correct]
        );
    }
    eprintln!(
        "{label}: {corpus_tokens} body tokens, {correct}/{} navigation, compile {cartridge_time:?}, \
         body ingestion {ingestion_time:?}, first question readout {first_readout:?}, advised-cold mount {cold_mount:?}",
        questions.len()
    );
    answers
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn repository_navigation_with_source_and_map_cartridges() {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let sources = [XE_BITS, XE_FEED, CUDA_CACHE, PARK].map(|path| Document {
        path,
        text: std::fs::read_to_string(root.join(path)).unwrap(),
    });
    let map = [source_map(&root, &sources)];
    let mut prefix = tokenizer
        .encode_content("Beginning of an independent source file.\n")
        .unwrap();
    prefix.truncate(8);
    assert_eq!(prefix.len(), 8);
    let questions = [
        Question {
            prompt: "Which file should I open to find the implementation of pack_e4m3?",
            options: [XE_FEED, CUDA_CACHE, PARK],
            correct: 1,
        },
        Question {
            prompt: "Which file contains the test for bit-exact logit hashes against a fixture?",
            options: [XE_BITS, XE_FEED, CUDA_CACHE],
            correct: 0,
        },
        Question {
            prompt: "Which file implements park_recipe?",
            options: [CUDA_CACHE, XE_BITS, PARK],
            correct: 2,
        },
        Question {
            prompt: "Which file contains the test for wrapped sliding rings in a 32768-position BMG slot?",
            options: [PARK, XE_FEED, XE_BITS],
            correct: 1,
        },
    ];
    let mut engine = card::open(Which::Mini, vec![CAPACITY; 3], DEFAULT_MAX_BLOCK);
    explore(
        &mut engine,
        &tokenizer,
        "source/raw",
        &sources,
        &questions,
        None,
        false,
        false,
        false,
        None,
        None,
    );
    explore(
        &mut engine,
        &tokenizer,
        "source/cartridge",
        &sources,
        &questions,
        Some(&prefix),
        false,
        false,
        false,
        None,
        None,
    );
    explore(
        &mut engine,
        &tokenizer,
        "source/cartridge+manifest",
        &sources,
        &questions,
        Some(&prefix),
        true,
        false,
        false,
        None,
        None,
    );
    explore(
        &mut engine,
        &tokenizer,
        "map/raw",
        &map,
        &questions,
        None,
        false,
        false,
        false,
        None,
        None,
    );
    explore(
        &mut engine,
        &tokenizer,
        "map/cartridge",
        &map,
        &questions,
        Some(&prefix),
        false,
        true,
        false,
        None,
        None,
    );
    let old_name = "pack_e4m3";
    let new_name = "pack_e4m3_revised";
    let original = &sources[2];
    assert!(original.text.contains(old_name));
    let revisions = [
        Document {
            path: original.path,
            text: original.text.clone(),
        },
        Document {
            path: original.path,
            text: original.text.replace(old_name, new_name),
        },
    ];
    assert_ne!(
        blake3::hash(revisions[0].text.as_bytes()),
        blake3::hash(revisions[1].text.as_bytes())
    );
    let revision_questions = [
        Question {
            prompt: "In the first of the two reads of cache.rs, what is the name of the public E4M3 scalar packer?",
            options: ["pack_e4m3_revised", "pack_e4m3", "pack_bf16"],
            correct: 1,
        },
        Question {
            prompt: "In the second of the two reads of cache.rs, what is the name of the public E4M3 scalar packer?",
            options: ["pack_e4m3", "pack_bf16", "pack_e4m3_revised"],
            correct: 2,
        },
    ];
    explore(
        &mut engine,
        &tokenizer,
        "revisions/raw",
        &revisions,
        &revision_questions,
        None,
        false,
        false,
        false,
        None,
        None,
    );
    explore(
        &mut engine,
        &tokenizer,
        "revisions/cartridge",
        &revisions,
        &revision_questions,
        Some(&prefix),
        false,
        false,
        false,
        None,
        None,
    );
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn questions_fork_from_a_code_loaded_head() {
    code_loaded_seats(false);
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn specialists_mount_separate_excerpts_and_synthesize() {
    code_loaded_seats(true);
}

fn code_loaded_seats(partitioned: bool) {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    const ENGINE: &str = "crates/nagaya-mk-inkling2-bmg/src/engine.rs";
    const SPEC: &str = "crates/nagaya-mk-inkling2-bmg/src/spec.rs";
    const TESTS: &str = "crates/nagaya-mk-inkling2-bmg/src/spec/tests.rs";
    let excerpt = |source: &str, start: &str, end: &str| {
        let at = source.find(start).unwrap();
        let rest = &source[at..];
        rest[..rest.find(end).unwrap()].to_owned()
    };
    let docs = [
        Document {
            path: ENGINE,
            text: excerpt(
                include_str!("../src/engine.rs"),
                "    fn read_rows(",
                "impl Slots for Inkling2Engine",
            ),
        },
        Document {
            path: SPEC,
            text: excerpt(
                include_str!("../src/spec.rs"),
                "    pub fn check_cells_write(",
                "    pub fn coverage(",
            ),
        },
        Document {
            path: TESTS,
            text: excerpt(
                include_str!("../src/spec/tests.rs"),
                "fn a_ring_holds_its_last_rows",
                "fn table_header(",
            ),
        },
    ];
    let mut prefix = tokenizer
        .encode_content("Beginning of an independent source file.\n")
        .unwrap();
    prefix.truncate(8);
    assert_eq!(prefix.len(), 8);
    let questions = [
        Question {
            prompt: "What sequence does Inkling2Engine use when restoring a range of sliding KV rows?",
            options: [
                "Validate and trim the range, copy pieces into the ring, record the part write.",
                "Advance the token count, run attention, then copy the resulting logits.",
                "Write all rows from zero and let set_n rotate the ring bytes.",
            ],
            correct: 0,
        },
        Question {
            prompt: "After the individual part writes, what does set_n verify before the engine can continue?",
            options: [
                "Only the sampler seed and a hash of its last token.",
                "All parts were written, coverage fits the count, and active rings share a start.",
                "Only that the convolution parts have the new row count.",
            ],
            correct: 1,
        },
        Question {
            prompt: "Which listed unit test specifically verifies that a restore writes every part before setting the count?",
            options: [
                "a_ring_holds_its_last_rows_and_a_short_slot_holds_every_position",
                "the_active_rings_of_a_restore_start_at_one_position",
                "a_restore_writes_every_part_and_set_n_takes_the_count_only_then",
            ],
            correct: 2,
        },
    ];
    let mut engine = card::open(Which::Mini, vec![CAPACITY; 3], DEFAULT_MAX_BLOCK);
    if !partitioned {
        explore(
            &mut engine,
            &tokenizer,
            "head/raw",
            &docs,
            &questions,
            None,
            true,
            false,
            true,
            None,
            None,
        );
        explore(
            &mut engine,
            &tokenizer,
            "head/cartridge",
            &docs,
            &questions,
            Some(&prefix),
            true,
            false,
            true,
            None,
            None,
        );
    }
    let started = Instant::now();
    let mut library: Vec<_> = docs
        .iter()
        .map(|doc| {
            let ids = tokenizer.encode_content(&doc.text).unwrap();
            assert!(ids.len() >= WINDOW);
            card::clear(&mut engine, 0);
            feed(&mut engine, 0, 0, &prefix);
            feed(&mut engine, 0, prefix.len(), &ids);
            let mut artifact = ScratchArtifact::new();
            write_artifact(
                engine.parts().unwrap(),
                SOURCE,
                prefix.len(),
                ids.len(),
                &mut artifact.file,
            );
            artifact
        })
        .collect();
    eprintln!(
        "seats: compiled one {}-artifact library in {:?}",
        library.len(),
        started.elapsed()
    );
    let mut findings = String::new();
    let symbols = [
        "Inkling2Engine::cells_write",
        "Held::check_set_n",
        "a_restore_writes_every_part_and_set_n_takes_the_count_only_then",
    ];
    for (index, role) in [
        "You are the kernel reviewer. Focus on device writes and operation ordering.\n",
        "You are the state validator. Focus on admission and restore coverage.\n",
        "You are the test reviewer. Focus on the named regression test.\n",
    ]
    .into_iter()
    .enumerate()
    {
        let source_range = if partitioned { index..index + 1 } else { 0..docs.len() };
        let answers = explore(
            &mut engine,
            &tokenizer,
            &format!("seat/{}", index + 1),
            &docs[source_range.clone()],
            &questions[index..index + 1],
            None,
            true,
            false,
            false,
            Some(role),
            Some(&mut library[source_range]),
        );
        if partitioned {
            use std::fmt::Write as _;
            writeln!(
                findings,
                "Reviewer {} cited {}::{} (excerpt digest {}). Finding: {}",
                index + 1,
                docs[index].path,
                symbols[index],
                blake3::hash(docs[index].text.as_bytes()),
                questions[index].options[answers[0]]
            )
            .unwrap();
        }
    }

    if partitioned {
        let synthesis = [
            Question {
                prompt: "Use the three review findings. Which conclusion accounts for both how the engine writes the ring and when a restore is published?",
                options: [
                    "Once a ring copy succeeds, restore can publish without checking other parts.",
                    "A range write records one part, and publishing the restored count still requires complete and consistent coverage.",
                    "Publishing the count happens first, and the range write then repairs coverage.",
                ],
                correct: 1,
            },
            Question {
                prompt: "Which reviewer should you cite for the regression test that checks when the restored count takes effect?",
                options: [
                    "Reviewer 3, the test reviewer.",
                    "Reviewer 1, the kernel reviewer.",
                    "Reviewer 2, the state validator.",
                ],
                correct: 0,
            },
        ];
        let findings = [Document {
            path: "reviewer-findings",
            text: findings,
        }];
        explore(
            &mut engine,
            &tokenizer,
            "synthesis",
            &findings,
            &synthesis,
            None,
            false,
            false,
            false,
            Some("Combine the reviewer findings. Use their source references and keep their roles distinct.\n"),
            None,
        );
    }
}
