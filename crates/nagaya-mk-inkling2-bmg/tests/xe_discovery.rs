//! Local discovery round using the native artifact API and an exclusive B70.
#![cfg(feature = "xe")]

mod common;
#[cfg(feature = "oracle-pages")]
#[path = "common/page_bounds.rs"]
mod page_bounds;

use common::{Which, card};
use nagaya_abi::{Engine, PartKind, Slots, State};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_mk_inkling2_bmg::{
    Inkling2Engine, cartridge,
    spec::{Config, DEFAULT_EXTRA_RUNS, DEFAULT_MAX_BLOCK, KvFormat, WINDOW},
};
use nagaya_store::{
    Restored,
    cartridge::{Artifact, GlobalFormat, publish},
    snapshot_from_engine, write_snapshots,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

const CAPACITY: usize = 16_384;

fn feed(engine: &mut Inkling2Engine, slot: u32, mut from: u64, ids: &[u32]) -> u64 {
    for block in ids.chunks(DEFAULT_MAX_BLOCK) {
        card::pass(engine, slot, from, block, &[]);
        from += block.len() as u64;
    }
    from
}

fn library() -> tempfile::TempDir {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn native_artifact_refusals_and_snapshot_replay() {
    check_native_artifact(KvFormat::F32);
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn packed_live_bf16_mount_and_snapshot_replay_are_bit_exact() {
    check_native_artifact(KvFormat::Bf16);
}

fn open_cache(cache: KvFormat, slots: Vec<usize>) -> Inkling2Engine {
    Inkling2Engine::open(
        Config {
            model_dir: card::model_dir(Which::Mini),
            slots,
            max_block: DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            cache,
            mode: None,
            template: None,
        },
        &nagaya_mk_bmg::test_cards::card(),
    )
    .unwrap()
}

fn check_native_artifact(cache: KvFormat) {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let mut engine = open_cache(cache, vec![CAPACITY; 3]);
    let lib = library();
    let source = include_str!("xe_bits.rs");
    let source_digest = *blake3::hash(source.as_bytes()).as_bytes();
    let cartridge_id = cartridge::compile(&mut engine, 0, &tokenizer, source, lib.path()).unwrap();
    let mut artifact = Artifact::open(lib.path(), cartridge_id).unwrap();
    assert_eq!(engine.slot_high(0), 0);
    let mut prefix = tokenizer
        .encode_content("Beginning of an independent source file.\n")
        .unwrap();
    prefix.truncate(8);
    let at = feed(&mut engine, 1, 0, &prefix);

    let edited = *blake3::hash([source.as_bytes(), b"\n// edit"].concat().as_slice()).as_bytes();
    assert!(
        cartridge::mount(&mut engine, 1, 2, &edited, &mut artifact)
            .unwrap_err()
            .contains("source digest")
    );
    let mut alien = artifact.manifest().clone();
    alien.producer[0] ^= 1;
    let id = publish(lib.path(), &alien, |_| Ok(())).unwrap();
    let mut alien = Artifact::open(lib.path(), id).unwrap();
    assert!(
        cartridge::mount(&mut engine, 1, 2, &source_digest, &mut alien)
            .unwrap_err()
            .contains("incompatible")
    );
    let id = publish(lib.path(), artifact.manifest(), |_| Ok(())).unwrap();
    let mut truncated = Artifact::open(lib.path(), id).unwrap();
    assert!(
        cartridge::mount(&mut engine, 1, 2, &source_digest, &mut truncated)
            .unwrap_err()
            .contains("length")
    );
    assert_eq!(engine.slot_high(2), 0);
    assert_eq!(engine.slot_high(1), at);

    let mounted = cartridge::mount(&mut engine, 1, 2, &source_digest, &mut artifact).unwrap();
    let rows: Vec<_> = engine
        .limits()
        .parts
        .iter()
        .enumerate()
        .filter_map(|(id, part)| match part.kind {
            PartKind::Cells => Some((id, 0, mounted.positions)),
            PartKind::Ring => Some((id, mounted.positions - WINDOW as u64, WINDOW as u64)),
            _ => None,
        })
        .collect();
    let snapshot = snapshot_from_engine(&mut engine, State::Slot(2), &rows).unwrap();
    assert!(matches!(
        write_snapshots(&mut engine, State::Slot(0), &[snapshot]).unwrap(),
        Restored::Done
    ));
    let end = feed(&mut engine, 1, at, &tokenizer.encode_content(source).unwrap());
    assert_eq!(end, mounted.positions);
    let suffix = tokenizer.encode_content("\nWhat do these tests check?").unwrap();
    let row = end + suffix.len() as u64 - 1;
    let reference = card::pass(&mut engine, 1, end, &suffix, &[row]).remove(0);
    for slot in [0, 2] {
        let answer = card::pass(&mut engine, slot, end, &suffix, &[row]).remove(0);
        assert_eq!(card::other_bits(&reference, &answer).0, 0);
    }
    eprintln!(
        "artifact {}: same-prefix mount and canonical snapshot replay kept all logit bits",
        cartridge_id.hex()
    );
}

struct Evidence {
    id: &'static str,
    path: &'static str,
    prompt: &'static str,
    source: &'static str,
}

fn excerpt(source: &'static str, start: &str, end: &str) -> &'static str {
    let tail = &source[source.find(start).unwrap()..];
    &tail[..tail.find(end).unwrap()]
}

fn answer(
    engine: &mut Inkling2Engine,
    tokenizer: &Tokenizer,
    slot: u32,
    at: u64,
    question: &str,
    limit: usize,
) -> (String, Duration) {
    let (text, first, _) = answer_with_first_logits(engine, tokenizer, slot, at, question, limit);
    (text, first)
}

fn answer_with_first_logits(
    engine: &mut Inkling2Engine,
    tokenizer: &Tokenizer,
    slot: u32,
    at: u64,
    question: &str,
    limit: usize,
) -> (String, Duration, Vec<f32>) {
    let mut finish = tokenizer.encode_content(question).unwrap();
    finish.extend(
        tokenizer
            .encode("<|end_message|><|message_model|><|content_text|>")
            .unwrap(),
    );
    let next = at + finish.len() as u64;
    let started = Instant::now();
    let mut row = card::pass(engine, slot, at, &finish, &[next - 1]).remove(0);
    let first = started.elapsed();
    let first_logits = row.clone();
    let stop = ["<|content_model_end_sampling|>", "<|end_message|>"].map(|s| tokenizer.token_id(s).unwrap());
    let mut ids = Vec::new();
    for next in (next..).take(limit) {
        let token = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0 as u32;
        if stop.contains(&token) {
            break;
        }
        ids.push(token);
        row = card::pass(engine, slot, next, &[token], &[next]).remove(0);
    }
    let mut text = tokenizer.decode_lossy(&ids).unwrap();
    for marker in tokenizer.markers() {
        text = text.replace(marker, "");
    }
    (text.trim().to_owned(), first, first_logits)
}

fn advise_cold(path: &Path) {
    let status = std::process::Command::new("python3")
        .args([
            "-c",
            "import os,sys; f=open(sys.argv[1], 'rb'); os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)",
        ])
        .arg(path)
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn open_ended_discovery_from_raw_and_packed_cartridges() {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let mut engine = card::open(Which::Mini, vec![CAPACITY; 3], DEFAULT_MAX_BLOCK);
    let lib = library();
    let evidence = [
        Evidence {
            id: "E1",
            path: "crates/nagaya-mk-inkling2-bmg/src/engine.rs",
            prompt: "Explain the steps of cells_write and what it records. Reply in at most two sentences and cite [E1].",
            source: excerpt(
                include_str!("../src/engine.rs"),
                "    fn read_rows(",
                "impl Slots for Inkling2Engine",
            ),
        },
        Evidence {
            id: "E2",
            path: "crates/nagaya-mk-inkling2-bmg/src/spec.rs",
            prompt: "Summarize the write-coverage and ring checks in check_set_n in at most 40 words. Cite [E2].",
            source: excerpt(
                include_str!("../src/spec.rs"),
                "    pub fn check_cells_write(",
                "    pub fn coverage(",
            ),
        },
        Evidence {
            id: "E3",
            path: "crates/nagaya-mk-inkling2-bmg/src/spec/tests.rs",
            prompt: "Name the test for publishing the row count only after each part is written. Cite [E3].",
            source: excerpt(
                include_str!("../src/spec/tests.rs"),
                "fn a_ring_holds_its_last_rows",
                "fn table_header(",
            ),
        },
    ];
    for item in &evidence {
        let current =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(item.path)).unwrap();
        assert!(
            current.contains(item.source),
            "{} no longer contains the pinned excerpt",
            item.path
        );
    }
    let header = tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>").unwrap();
    for (mode, format) in [
        ("text", None),
        ("fp32", Some(GlobalFormat::F32)),
        ("fp16", Some(GlobalFormat::F16)),
        ("bf16", Some(GlobalFormat::Bf16)),
    ] {
        let ids = format.map(|format| {
            let started = Instant::now();
            let ids = evidence.each_ref().map(|e| {
                cartridge::compile_with_format(&mut engine, 0, &tokenizer, e.source, lib.path(), format).unwrap()
            });
            eprintln!("{mode} library compile, seal and sync {:?}", started.elapsed());
            ids
        });
        let mut findings = String::new();
        for (index, item) in evidence.iter().enumerate() {
            let started = Instant::now();
            card::clear(&mut engine, 1);
            card::clear(&mut engine, 2);
            let at = feed(&mut engine, 1, 0, &header);
            let at = feed(
                &mut engine,
                1,
                at,
                &tokenizer
                    .encode_content(&format!("Source [{}] {}\n", item.id, item.path))
                    .unwrap(),
            );
            let question = format!("\nEnd of source [{}].\n{}", item.id, item.prompt);
            let (text, first) = if let Some(ids) = ids {
                let id = ids[index];
                let prefix_time = started.elapsed();
                let source = *blake3::hash(item.source.as_bytes()).as_bytes();
                advise_cold(&lib.path().join(id.hex()));
                let try_mount = |engine: &mut Inkling2Engine| {
                    let started = Instant::now();
                    let mut artifact = Artifact::open(lib.path(), id).unwrap();
                    let mounted = cartridge::mount(engine, 1, 2, &source, &mut artifact).unwrap();
                    (mounted, started.elapsed())
                };
                let (cold, cold_setup) = try_mount(&mut engine);
                let (_, cold_readout) = answer(&mut engine, &tokenizer, 2, cold.positions, &question, 0);
                card::clear(&mut engine, 2);
                let (warm, warm_setup) = try_mount(&mut engine);
                let (text, warm_readout) = answer(&mut engine, &tokenizer, 2, warm.positions, &question, 96);
                eprintln!(
                    "{mode}/{} {} artifact bytes, {} staging bytes, mount cold {cold_setup:?}, warm {warm_setup:?}, cold first readout {:?}",
                    item.id,
                    warm.artifact_bytes,
                    warm.staging_bytes,
                    prefix_time + cold_setup + cold_readout
                );
                (text, prefix_time + warm_setup + warm_readout)
            } else {
                let end = feed(&mut engine, 1, at, &tokenizer.encode_content(item.source).unwrap());
                let setup = started.elapsed();
                let (text, readout) = answer(&mut engine, &tokenizer, 1, end, &question, 96);
                (text, setup + readout)
            };
            eprintln!("{mode}/{} first readout {first:?}: {text}", item.id);
            use std::fmt::Write as _;
            writeln!(findings, "[{}] {} — {text}", item.id, item.path).unwrap();
        }
        card::clear(&mut engine, 1);
        let at = feed(&mut engine, 1, 0, &header);
        let (plan, _) = answer(
            &mut engine,
            &tokenizer,
            1,
            at,
            &format!(
                "Reviewer findings:\n{findings}\nStart with a concise two-step instrumentation plan. Then explain why a successful ring write cannot publish the restore alone and name the regression test. Use at most 100 words and cite [E1], [E2], [E3]."
            ),
            320,
        );
        let cited: std::collections::BTreeSet<_> = plan
            .split("[E")
            .skip(1)
            .filter_map(|value| value.split_once(']'))
            .map(|(id, _)| id)
            .collect();
        assert!(
            cited
                .iter()
                .all(|id| evidence.iter().any(|item| item.id.strip_prefix('E') == Some(id))),
            "unresolvable citation: {plan}"
        );
        eprintln!("{mode} synthesis resolved {}/3 evidence IDs: {plan}", cited.len());
    }
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn packed_live_bf16_compares_decode_and_exact_recall_at_depth() {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let header = tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>").unwrap();
    let evidence = tokenizer
        .encode_content("Remember this label for the end: cobalt-613.\n")
        .unwrap();
    let body = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    let payload: Vec<_> = header
        .into_iter()
        .chain(evidence)
        .chain(body.into_iter().cycle().take(12_000))
        .collect();
    let question = "\nQuestion: What exact label did I ask you to remember? Reply with only the label.";
    let forced = tokenizer.encode_content(" cobalt-613").unwrap();
    for cache in [KvFormat::F32, KvFormat::Bf16] {
        let mut engine = open_cache(cache, vec![CAPACITY; 2]);
        let limit = engine.limits();
        let started = Instant::now();
        let pos = feed(&mut engine, 0, 0, &payload);
        let prefill = started.elapsed();
        let (text, _) = answer(&mut engine, &tokenizer, 0, pos, question, 24);
        let pos = engine.slot_high(0);
        // Measure one-token decode passes on the same explicit inputs for each format.
        let started = Instant::now();
        for d in 0..32 {
            let at = pos + d;
            card::pass(&mut engine, 0, at, &[forced[d as usize % forced.len()]], &[at]);
        }
        let elapsed = started.elapsed() / 32;
        eprintln!(
            "{cache:?}: {} bytes per slot, {prefill:?} prefill, {elapsed:?}/token at {pos}, recall {text:?}",
            limit.slots[0].bytes
        );
        assert!(
            text.contains("cobalt-613"),
            "{cache:?} missed the exact label: {text:?}"
        );
    }
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn packed_live_bf16_batched_decode_matches_single_rows() {
    assert!(!common::model_absent(Which::Mini));
    let mut engine = open_cache(KvFormat::Bf16, vec![4096; 4]);
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let source = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    let positions = [41, 2289];
    let input: Vec<_> = source.into_iter().cycle().take(positions[1] + 1).collect();
    for (slot, &pos) in positions.iter().enumerate() {
        for duplicate in [slot, slot + positions.len()] {
            feed(&mut engine, duplicate as u32, 0, &input[..pos]);
        }
    }

    let segments: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(slot, &pos)| card::segment(slot as u32, pos as u64, &input[pos..pos + 1], &[pos as u64]))
        .collect();
    let joined = engine.pass(&segments, &[]).unwrap();
    for (slot, &pos) in positions.iter().enumerate() {
        let pos64 = pos as u64;
        let separate = card::pass(
            &mut engine,
            (slot + positions.len()) as u32,
            pos64,
            &input[pos..pos + 1],
            &[pos64],
        );
        assert_eq!(
            card::other_bits(&card::floats(&joined.outputs[slot].bytes), &separate[0]).0,
            0
        );
    }
}

#[cfg(feature = "oracle-pages")]
#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn oracle_pages_preserve_cross_file_recall_at_original_positions() {
    assert!(!common::model_absent(Which::Mini));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let mut engine = open_cache(KvFormat::Bf16, vec![CAPACITY; 3]);
    let mut input = tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>").unwrap();
    let filler = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    for (position, source) in [
        (
            64,
            "\n// File: src/registry.rs\npub const ORCHID_ROUTE: &str = \"vireo\";\n",
        ),
        (
            8192,
            "\n// File: src/routes.rs\n// Route vireo dispatches to the function archive_heliotrope.\n",
        ),
        (15040, "\nEnd of source files.\n"),
    ] {
        input.extend(filler.iter().copied().cycle().take(position - input.len()));
        input.extend(tokenizer.encode_content(source).unwrap());
    }
    let question = "\nIn the files above, what is the exact constant in src/registry.rs and which function does its route dispatch to? Give both identifiers.";
    let mut answers = Vec::new();
    for slot in 0..3 {
        let end = feed(&mut engine, slot, 0, &input);
        if slot > 0 {
            engine.set_oracle_page_windows(slot, [0, 128]).unwrap();
        }
        if slot == 2 {
            let (bytes, elapsed) = engine.roundtrip_oracle_pages_via_host(slot).unwrap();
            engine.enable_compact_oracle(slot).unwrap();
            let moved = engine.move_compact_oracle_history_to_ram(slot).unwrap();
            assert_eq!(moved, 8 * CAPACITY * 2 * 2048);
            let limits = engine.limits();
            let host = limits.memory.mandatory.iter().find(|t| t.name == "kv.host").unwrap();
            assert_eq!(host.bytes, moved as u64);
            assert_kv_accounting(&limits);
            eprintln!(
                "RAM to VRAM: {bytes} bytes across full-attention runs in {elapsed:?}; moved {moved} bytes of history to RAM"
            );
        }
        let (result, first, logits) = answer_with_first_logits(&mut engine, &tokenizer, slot, end, question, 40);
        let pos = engine.slot_high(slot);
        let forced = &input[64..80];
        let started = Instant::now();
        for (i, &token) in forced.iter().enumerate() {
            let at = pos + i as u64;
            card::pass(&mut engine, slot, at, &[token], &[at]);
        }
        let decode = started.elapsed() / forced.len() as u32;
        eprintln!("slot {slot} first readout {first:?}, forced decode {decode:?}/token: {result:?}");
        answers.push((result, logits));
    }
    assert_eq!(card::other_bits(&answers[1].1, &answers[2].1).0, 0);
    assert_eq!(answers[1].0, answers[2].0);
    for (result, _) in answers {
        assert!(
            result.contains("ORCHID_ROUTE") && result.contains("archive_heliotrope"),
            "{result:?}"
        );
    }
}

#[cfg(feature = "oracle-pages")]
fn assert_kv_accounting(limits: &nagaya_abi::Limits) {
    let slot_bytes: u64 = limits.slots.iter().map(|slot| slot.bytes * u64::from(slot.count)).sum();
    let kv_bytes: u64 = limits
        .memory
        .mandatory
        .iter()
        .filter(|term| matches!(term.name.as_str(), "kv" | "kv.host"))
        .map(|term| term.bytes)
        .sum();
    assert_eq!(slot_bytes, kv_bytes);
}

#[cfg(feature = "oracle-pages")]
#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn cartridge_mounts_directly_into_ram_history() {
    assert!(!common::model_absent(Which::Mini));
    let dir = card::model_dir(Which::Mini);
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let lib = library();
    let source = include_str!("xe_bits.rs").repeat(3);
    let mut engine = Inkling2Engine::open_with_ram_cartridge_slots(
        Config {
            model_dir: dir,
            slots: vec![CAPACITY, CAPACITY, 131_072, 131_072],
            max_block: DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            cache: KvFormat::Bf16,
            mode: None,
            template: None,
        },
        &nagaya_mk_bmg::test_cards::card(),
        &[2, 3],
    )
    .unwrap();
    let host = engine
        .limits()
        .memory
        .mandatory
        .into_iter()
        .find(|t| t.name == "kv.host")
        .unwrap();
    assert_eq!(host.bytes, 8 * 1024 * 1024 * 1024);
    assert_eq!(host.tier, nagaya_abi::Tier::Host);
    assert_kv_accounting(&engine.limits());

    let id = cartridge::compile(&mut engine, 0, &tokenizer, &source, lib.path()).unwrap();
    let digest = *blake3::hash(source.as_bytes()).as_bytes();
    let mut mounts = Vec::new();
    for slot in [1, 2] {
        let mut artifact = Artifact::open(lib.path(), id).unwrap();
        let started = Instant::now();
        let mounted = if slot == 2 {
            engine.mount_into_ram_slot(0, slot, &digest, &mut artifact)
        } else {
            cartridge::mount(&mut engine, 0, slot, &digest, &mut artifact)
        };
        mounts.push(mounted.unwrap());
        eprintln!("mount into slot {slot}: {:?}", started.elapsed());
    }
    assert_eq!(mounts[0].positions, mounts[1].positions);
    let end = mounts[0].positions;
    let mut second = Artifact::open(lib.path(), id).unwrap();
    let chained = engine.mount_into_ram_slot(2, 3, &digest, &mut second).unwrap();
    assert_eq!(chained.positions, 2 * end);
    assert_eq!(engine.slot_high(2), end);
    assert_eq!(engine.slot_high(3), 2 * end);
    let suffix = tokenizer
        .encode_content("\nWhich fixture checks bits across blocks?")
        .unwrap();
    let last = end + suffix.len() as u64 - 1;
    for slot in [1, 2] {
        engine.set_oracle_page_windows(slot, [0, 32]).unwrap();
    }
    engine.enable_compact_oracle(2).unwrap();
    let expected = card::pass(&mut engine, 1, end, &suffix, &[last]).remove(0);
    let actual = card::pass(&mut engine, 2, end, &suffix, &[last]).remove(0);
    assert_eq!(card::other_bits(&expected, &actual).0, 0);
    assert_eq!(engine.slot_clear(2), nagaya_abi::WriteResult::Ok);
    let mut artifact = Artifact::open(lib.path(), id).unwrap();
    engine.mount_into_ram_slot(0, 2, &digest, &mut artifact).unwrap();
    let segment = card::segment(2, end, &suffix, &[last]);
    assert!(engine.pass(&[segment], &[]).is_err());
    engine.set_oracle_page_windows(2, [0, 32]).unwrap();
    engine.enable_compact_oracle(2).unwrap();
    let restored = card::pass(&mut engine, 2, end, &suffix, &[last]).remove(0);
    assert_eq!(card::other_bits(&actual, &restored).0, 0);
    let at = last + 1;
    let ring = nagaya_mk_inkling2_bmg::spec::RING_ROWS as u64;
    let next = (at / ring + 1) * ring;
    let continuation: Vec<_> = suffix.iter().copied().cycle().take((next + 15 - at) as usize).collect();
    for slot in [1, 2] {
        feed(&mut engine, slot, at, &continuation);
    }
    let at = next + 15;
    let expected = card::pass(&mut engine, 1, at, &suffix[..1], &[at]).remove(0);
    let actual = card::pass(&mut engine, 2, at, &suffix[..1], &[at]).remove(0);
    assert_eq!(card::other_bits(&expected, &actual).0, 0);
    eprintln!(
        "mounted {end} positions directly into the RAM-backed slot and retained all logit bits across the recent ring wrap"
    );
}

#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn grouped_decode_compares_full_model_batches() {
    assert!(!common::model_absent(Which::Mini));
    let mut engine = open_cache(KvFormat::Bf16, vec![2048; 8]);
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let input = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    let mut baselines = Vec::new();
    for group in [false, true] {
        for slot in 0..8 {
            card::clear(&mut engine, slot);
            let offset = slot as usize * 7;
            feed(&mut engine, slot, 0, &input[offset..offset + 1024]);
        }
        engine.set_grouped_expert_probe(group);
        let mut at = [1024u64; 8];
        for (index, n) in [2usize, 4, 8].into_iter().enumerate() {
            let mut times = Vec::new();
            let mut signatures = Vec::new();
            for step in 0..17 {
                let segments: Vec<_> = (0..n)
                    .map(|slot| {
                        card::segment(
                            slot as u32,
                            at[slot],
                            &input[1024 + 7 * slot + step..][..1],
                            &[at[slot]],
                        )
                    })
                    .collect();
                let started = Instant::now();
                let pass = engine.pass(&segments, &[]).unwrap();
                if step != 0 {
                    times.push(started.elapsed());
                }
                for (slot, row) in pass.outputs.iter().enumerate() {
                    at[slot] += 1;
                    signatures.push(blake3::hash(&row.bytes));
                }
            }
            times.sort_unstable();
            if group {
                assert_eq!(signatures, baselines[index], "{n} rows");
            } else {
                baselines.push(signatures);
            }
            eprintln!(
                "grouped={group}, rows={n}: {:?} median decode step",
                times[times.len() / 2]
            );
        }
    }
}

#[cfg(feature = "oracle-pages")]
#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn page_selection_answers_at_depth() {
    page_selection_study(false);
}

#[cfg(feature = "oracle-pages")]
#[test]
#[ignore = "exclusive B70 and Inkling 2 Mini weights"]
fn page_selection_with_distractors() {
    page_selection_study(true);
}

#[cfg(feature = "oracle-pages")]
fn page_selection_study(distractors: bool) {
    assert!(!common::model_absent(Which::Mini));
    let depth = std::env::var("NAGAYA_PAGE_STUDY_DEPTH").map_or(65_536, |value| value.parse().unwrap());
    assert!([16_384, 65_536, 131_072].contains(&depth));
    let tokenizer = Tokenizer::from_file(&card::model_dir(Which::Mini).join("tokenizer.json")).unwrap();
    let ram = depth == 131_072;
    let mut engine = if ram {
        Inkling2Engine::open_with_ram_cartridge_slots(
            Config {
                model_dir: card::model_dir(Which::Mini),
                slots: vec![depth + 512; 2],
                max_block: DEFAULT_MAX_BLOCK,
                extra_runs: DEFAULT_EXTRA_RUNS,
                cache: KvFormat::Bf16,
                mode: None,
                template: None,
            },
            &nagaya_mk_bmg::test_cards::card(),
            &[1],
        )
        .unwrap()
    } else {
        open_cache(KvFormat::Bf16, vec![depth + 512])
    };
    let mut corpus = tokenizer.encode("<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>").unwrap();
    let filler = tokenizer.encode_content(include_str!("xe_bits.rs")).unwrap();
    let sources: &[(usize, &str)] = if distractors {
        assert!(depth >= 65_536);
        &[
            (64, "\n// src/registry.rs\npub const ORCHID_ROUTE: &str = \"vireo\";\n"),
            (
                4096,
                "\n// tests/mock_registry.rs\npub const ORCHID_ROUTE: &str = \"mock_vireo\";\n",
            ),
            (
                8192,
                "\n// src/routes.rs\n// Route vireo dispatches to archive_heliotrope.\n",
            ),
            (
                16384,
                "\n// tests/mock_routes.rs\n// Routes mock_vireo and mock_kestrel dispatch to archive_mock.\n",
            ),
            (32768, "\n// src/config.rs\npub const IRIS_ROUTE: &str = \"kestrel\";\n"),
            (
                40960,
                "\n// tests/mock_config.rs\npub const IRIS_ROUTE: &str = \"mock_kestrel\";\n",
            ),
            (
                57344,
                "\n// src/dispatch.rs\n// Route kestrel dispatches to persist_marigold.\n",
            ),
        ]
    } else {
        &[
            (
                64,
                "\n// File: src/registry.rs\npub const ORCHID_ROUTE: &str = \"vireo\";\n",
            ),
            (
                8192,
                "\n// File: src/routes.rs\n// Route vireo dispatches to the function archive_heliotrope.\n",
            ),
        ]
    };
    for (position, text) in sources
        .iter()
        .copied()
        .chain([(depth - 16, "\nEnd of source files.\n")])
    {
        corpus.extend(filler.iter().copied().cycle().take(position - corpus.len()));
        corpus.extend(tokenizer.encode_content(text).unwrap());
    }
    let index_start = Instant::now();
    let source_index = distractors.then(|| RouteSourceIndex::from_files(sources));
    let index_build = index_start.elapsed();
    if let Some(index) = &source_index {
        eprintln!(
            "source index build {index_build:?}, {} bindings, {} dispatch sites",
            index.bindings.len(),
            index.dispatch.len()
        );
    }
    let started = Instant::now();
    let end = feed(&mut engine, 0, 0, &corpus);
    eprintln!("dense prefix: {end} tokens in {:?}", started.elapsed());
    let rows: Vec<_> = engine
        .limits()
        .parts
        .iter()
        .enumerate()
        .filter_map(|(id, p)| match p.kind {
            PartKind::Cells => Some((id, 0, end)),
            PartKind::Ring => {
                let ring = nagaya_mk_inkling2_bmg::spec::RING_ROWS as u64;
                Some((id, end - ring, ring))
            }
            _ => None,
        })
        .collect();
    let snapshot = snapshot_from_engine(&mut engine, State::Slot(0), &rows).unwrap();
    let restore = |engine: &mut Inkling2Engine, slot| {
        assert_eq!(engine.slot_clear(slot), nagaya_abi::WriteResult::Ok);
        let outcome = write_snapshots(engine, State::Slot(slot), std::slice::from_ref(&snapshot)).unwrap();
        assert!(
            matches!(outcome, Restored::Done),
            "restore did not publish the prefix: {outcome:?}; {:?}",
            engine.last_error()
        );
    };
    let mut dense_passes = 0;
    let mut indexed_passes = 0;
    let questions = if distractors {
        [
            (
                "\nWhich exact function does the production ORCHID_ROUTE dispatch to? Reply with only the function identifier.",
                "archive_heliotrope",
                [0, 128],
            ),
            (
                "\nWhich exact function does the production IRIS_ROUTE dispatch to? Reply with only the function identifier.",
                "persist_marigold",
                [512, 896],
            ),
        ]
    } else {
        [
            (
                "\nWhat exact constant is declared in src/registry.rs? Reply with the identifier.",
                "ORCHID_ROUTE",
                [0, 128],
            ),
            (
                "\nWhich exact function does ORCHID_ROUTE dispatch to? Reply with the function identifier.",
                "archive_heliotrope",
                [0, 128],
            ),
        ]
    };
    for (question, expected, pinned) in questions {
        let lookup_start = Instant::now();
        let indexed = source_index.as_ref().map(|index| {
            index
                .windows(question)
                .expect("the source index must resolve the production route")
        });
        let lookup = lookup_start.elapsed();
        if let Some(windows) = indexed {
            eprintln!("indexed windows {windows:?}; source lookup {lookup:?}");
        }
        let mut cue = tokenizer.encode_content(question).unwrap();
        cue.extend(
            tokenizer
                .encode("<|end_message|><|message_model|><|content_text|>")
                .unwrap(),
        );
        let capture_start = Instant::now();
        restore(&mut engine, 0);
        let (&last, body) = cue.split_last().unwrap();
        feed(&mut engine, 0, end, body);
        let capture = engine.capture_full_attention(0, last, 7).unwrap();
        let capture_time = capture_start.elapsed();
        let ranking_start = Instant::now();
        let auto = exact_mass_windows(&capture, end as usize);
        let exact_time = ranking_start.elapsed();
        eprintln!("dense restore and query capture {capture_time:?}; exact windows {auto:?}; ranking {exact_time:?}");
        let sketch = distractors.then(|| sketch_windows(&capture, end as usize));
        drop(capture);

        let mut modes = vec![
            ("dense", 0, None),
            ("pinned", 0, Some(pinned)),
            ("automatic", 0, Some(auto)),
        ];
        if let Some((windows, build, rank)) = sketch {
            eprintln!("sketch windows {windows:?}; bounds build {build:?}; ranking {rank:?}");
            modes.push(("sketch", 0, Some(windows)));
        }
        if let Some(windows) = indexed {
            modes.push(("source-index", 0, Some(windows)));
        }
        if ram {
            modes.push(("pinned-ram", 1, Some(pinned)));
            modes.push(("automatic-ram", 1, Some(auto)));
            if let Some(windows) = indexed {
                modes.push(("source-index-ram", 1, Some(windows)));
            }
            if let Some((windows, _, _)) = sketch {
                modes.push(("sketch-ram", 1, Some(windows)));
            }
        }
        for (mode, slot, windows) in modes {
            let staging = Instant::now();
            restore(&mut engine, slot);
            if let Some(windows) = windows {
                engine.set_oracle_page_windows(slot, windows).unwrap();
                engine.enable_compact_oracle(slot).unwrap();
            }
            let staging = staging.elapsed();
            let readout_start = Instant::now();
            let (reply, first) = answer(&mut engine, &tokenizer, slot, end, question, 96);
            let readout = readout_start.elapsed();
            let mut step_times = Vec::new();
            for &token in &filler[..16] {
                let pos = engine.slot_high(slot);
                let step = Instant::now();
                card::pass(&mut engine, slot, pos, &[token], &[pos]);
                step_times.push(step.elapsed());
            }
            step_times.sort_unstable();
            let decode = step_times[step_times.len() / 2];
            let correct = if distractors {
                reply.trim().trim_matches('`') == expected
            } else {
                reply.contains(expected)
            };
            if mode == "dense" {
                dense_passes += usize::from(correct);
            }
            let hits = windows.map_or(2, |windows| {
                let evidence = [pinned[0] + u16::from(pinned[0] == 0), pinned[1]];
                evidence
                    .into_iter()
                    .filter(|page| {
                        windows
                            .iter()
                            .any(|&start| (start..start + (WINDOW / 64) as u16).contains(page))
                    })
                    .count()
            });
            if mode == "source-index" {
                indexed_passes += usize::from(correct && hits == 2);
            }
            let selection = match mode {
                "automatic" | "automatic-ram" => capture_time + exact_time,
                "sketch" | "sketch-ram" => {
                    let (_, build, rank) = sketch.unwrap();
                    capture_time + build + rank
                }
                "source-index" | "source-index-ram" => lookup,
                _ => Duration::ZERO,
            };
            let total = selection + staging + readout;
            eprintln!(
                "{mode}: evidence {hits}/2, total {total:?}, exact {correct}, restore {staging:?}, first {first:?}, median decode {decode:?}, expected {expected}, answer {reply:?}"
            );
        }
    }
    assert_eq!(dense_passes, 2, "the dense control must pass before judging selection");
    if distractors {
        assert_eq!(
            indexed_passes, 2,
            "the source index must recover both evidence pages and the exact answer"
        );
    }
}

#[cfg(feature = "oracle-pages")]
fn exact_mass_windows(capture: &nagaya_mk_inkling2_bmg::engine::FullAttentionCapture, prefix: usize) -> [u16; 2] {
    use half::bf16;
    use nagaya_mk_inkling2_bmg::host::ops::{HEAD_DIM, HEADS, KV_HEADS, REL_EXTENT, relative_logits};
    use rayon::prelude::*;
    const PAGE: usize = 64;
    let kv_rows = capture.keys.as_chunks::<{ KV_HEADS * HEAD_DIM }>().0;
    let far_pages = ((prefix - (WINDOW - 1)) / 32 * 32) / PAGE;
    let projection: Vec<_> = capture
        .projection
        .iter()
        .map(|&bits| bf16::from_bits(bits).to_f32())
        .collect();
    let mut bias = vec![0.0; HEADS * REL_EXTENT];
    relative_logits(&capture.relative, &projection, &mut bias);
    let per_head: Vec<Vec<f64>> = (0..HEADS)
        .into_par_iter()
        .map(|head| {
            let q = &capture.queries.as_chunks::<HEAD_DIM>().0[head];
            let k0 = (head / (HEADS / KV_HEADS)) * HEAD_DIM;
            let scale = (HEAD_DIM as f32).sqrt().recip();
            let scores: Vec<_> = kv_rows
                .iter()
                .enumerate()
                .map(|(pos, row)| {
                    let distance = kv_rows.len() - pos - 1;
                    let relative = if distance < REL_EXTENT {
                        bias[head * REL_EXTENT + distance]
                    } else {
                        0.0
                    };
                    let dot: f32 = q
                        .iter()
                        .zip(&row[k0..k0 + HEAD_DIM])
                        .map(|(&q, &bits)| q * bf16::from_bits(bits).to_f32())
                        .sum();
                    dot * scale + relative
                })
                .collect();
            let sink = capture.sinks[head];
            let max = scores.iter().copied().fold(sink, f32::max);
            let masses: Vec<_> = scores.iter().map(|&score| f64::from(score - max).exp()).collect();
            let denominator = masses.iter().sum::<f64>() + f64::from(sink - max).exp();
            masses.as_chunks::<PAGE>().0[..far_pages]
                .iter()
                .map(|page| page.iter().sum::<f64>() / denominator)
                .collect()
        })
        .collect();
    let page: Vec<f64> = (0..far_pages)
        .map(|i| per_head.iter().map(|head| head[i]).sum())
        .collect();
    best_window_pair(&page)
}

#[cfg(feature = "oracle-pages")]
fn sketch_windows(
    capture: &nagaya_mk_inkling2_bmg::engine::FullAttentionCapture,
    prefix: usize,
) -> ([u16; 2], Duration, Duration) {
    use half::bf16;
    use nagaya_mk_inkling2_bmg::host::ops::{HEAD_DIM, HEADS, KV_HEADS};
    use rayon::prelude::*;
    const PAGE: usize = 64;
    const GROUP: usize = HEADS / KV_HEADS;
    let started = Instant::now();
    let far_pages = ((prefix - (WINDOW - 1)) / 32 * 32) / PAGE;
    let rows = capture.keys.as_chunks::<{ KV_HEADS * HEAD_DIM }>().0;
    let bounds: Vec<Vec<_>> = (0..KV_HEADS)
        .into_par_iter()
        .map(|kv_head| {
            rows.as_chunks::<PAGE>().0[..far_pages]
                .iter()
                .map(|page| {
                    let keys: [[bf16; HEAD_DIM]; PAGE] = std::array::from_fn(|row| {
                        std::array::from_fn(|dim| bf16::from_bits(page[row][kv_head * HEAD_DIM + dim]))
                    });
                    page_bounds::Bounds::for_page(&keys)
                })
                .collect()
        })
        .collect();
    let build = started.elapsed();
    let started = Instant::now();
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let per_head: Vec<Vec<f64>> = (0..HEADS)
        .into_par_iter()
        .map(|head| {
            let q = &capture.queries.as_chunks::<HEAD_DIM>().0[head];
            let scores: Vec<_> = bounds[head / GROUP].iter().map(|page| page.score(q) * scale).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut weights: Vec<_> = scores.iter().map(|&score| f64::from(score - max).exp()).collect();
            let total = weights.iter().sum::<f64>();
            weights.iter_mut().for_each(|weight| *weight /= total);
            weights
        })
        .collect();
    // Give each head equal weight when combining its far-page bounds.
    let page: Vec<f64> = (0..far_pages)
        .map(|i| per_head.iter().map(|head| head[i]).sum())
        .collect();
    let windows = best_window_pair(&page);
    (windows, build, started.elapsed())
}

#[cfg(feature = "oracle-pages")]
fn best_window_pair(page: &[f64]) -> [u16; 2] {
    const SPAN: usize = WINDOW / 64;
    let windows: Vec<f64> = page.windows(SPAN).map(|span| span.iter().sum()).collect();
    let mut best = (f64::NEG_INFINITY, [0, SPAN as u16]);
    for (i, &left) in windows.iter().enumerate() {
        for (j, &right) in windows.iter().enumerate().skip(i + SPAN) {
            if left + right > best.0 {
                best = (left + right, [i as u16, j as u16]);
            }
        }
    }
    best.1
}

/// Index the declarations and dispatch annotations in the synthetic source fixture.
#[cfg(feature = "oracle-pages")]
#[derive(Default)]
struct RouteSourceIndex<'a> {
    bindings: std::collections::HashMap<&'a str, (&'a str, u16)>,
    dispatch: std::collections::HashMap<&'a str, u16>,
}

#[cfg(feature = "oracle-pages")]
impl<'a> RouteSourceIndex<'a> {
    fn from_files(files: &[(usize, &'a str)]) -> Self {
        let mut index = Self::default();
        for &(position, text) in files {
            let page = u16::try_from(position / 64).unwrap();
            let mut lines = text.trim().lines();
            if !lines.next().is_some_and(|header| header.starts_with("// src/")) {
                continue;
            }
            for line in lines {
                if let Some(decl) = line.strip_prefix("pub const ")
                    && let Some((symbol, value)) = decl.split_once(": &str = \"")
                    && let Some(route) = value.strip_suffix("\";")
                {
                    assert!(
                        index.bindings.insert(symbol, (route, page)).is_none(),
                        "duplicate binding {symbol}"
                    );
                }
                if let Some(dispatch) = line.strip_prefix("// Route ")
                    && let Some((route, _)) = dispatch.split_once(" dispatches to ")
                {
                    assert!(
                        index.dispatch.insert(route, page).is_none(),
                        "duplicate dispatch {route}"
                    );
                }
            }
        }
        index
    }

    fn windows(&self, question: &str) -> Option<[u16; 2]> {
        let (route, declaration) = question
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .find_map(|word| self.bindings.get(word))?;
        let mut windows = [*declaration, *self.dispatch.get(route)?];
        windows.sort_unstable();
        (usize::from(windows[1] - windows[0]) >= WINDOW / 64).then_some(windows)
    }
}

#[cfg(feature = "oracle-pages")]
#[test]
fn source_index_follows_the_production_route() {
    let files = [
        (64, "\n// tests/mock.rs\npub const LIVE_ROUTE: &str = \"mock\";\n"),
        (
            8192,
            "\n// src/dispatch.rs\n// Route kestrel_backup dispatches to backup.\n",
        ),
        (16384, "\n// src/config.rs\npub const LIVE_ROUTE: &str = \"kestrel\";\n"),
        (32768, "\n// src/dispatch.rs\n// Route kestrel dispatches to real.\n"),
    ];
    let index = RouteSourceIndex::from_files(&files);
    assert_eq!(index.windows("Where does LIVE_ROUTE dispatch?"), Some([256, 512]));
    assert_eq!(index.windows("Where does LIVE_ROUTE_BACKUP dispatch?"), None);
}
