//! Long-context decode bench for `mk-qwen4-gfx1151`: decode time against context length, for the QSA indexer.
//!
//! The test is ignored: run it by name on the card (`nagaya.service` stopped, `--test-threads=1`). It fills one
//! slot with real tokens by prefill (256 tokens a pass), then at each length decodes a few steps. The decode steps
//! are teacher-forced (each step feeds the next token of the text, not the argmax), so two runs with different
//! knobs see the same tokens at the same positions and their logits compare row by row.
//!
//! Environment:
//! - `QWEN4_MODEL_DIR`: the checkpoint folder.
//! - `QWEN4_LONGCTX_TEXT`: a UTF-8 text file. Its tokens fill the context; the text repeats if it is short.
//! - `QWEN4_LONGCTX_LENS`: ascending context lengths, comma-separated (default `1024,32768,131072,262144`).
//! - `QWEN4_LONGCTX_STEPS`: decode steps at each length (default 12).
//! - `QWEN4_LONGCTX_PROFILE_STEPS`: of those steps, how many last steps run with `QWEN4_PROFILE=1` (default 4).
//!   The other steps run with the profile off and give the wall time.
//! - `QWEN4_LONGCTX_DUMP`: optional folder. Each length writes `logits-<len>.f32`: the logit rows of its decode
//!   steps, `steps x vocab` little-endian `f32`.
//! - `QWEN4_LONGCTX_GREEDY`: greedy decode steps after the last length (default 0). Each step feeds the argmax of
//!   the step before, from the end of the teacher-forced steps of the last length. The test prints the tokens, and
//!   writes them to `greedy.u32` in the dump folder, so the tokens of two runs with different knobs compare.

#![cfg(feature = "hip")]

use std::path::PathBuf;
use std::time::Instant;

use nagaya_abi::{Engine, OutputsWanted, Segment, SegmentInputs, Slots, State};
use nagaya_family_qwen4::tokenizer::Tokenizer;
use nagaya_mk_qwen4_gfx1151::{CanaryCheck, Qwen4Paths, SlotClass, open_with_classes, spec};

fn seg(start: u64, ids: &[u32], want_logits: bool) -> Segment {
    let mut outputs = OutputsWanted::default();
    if want_logits {
        outputs.logit_rows = vec![start + ids.len() as u64 - 1];
    }
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(0),
        inputs: SegmentInputs::Tokens(ids.to_vec()),
        positions: (start..start + ids.len() as u64).collect(),
        meta: Vec::new(),
        outputs,
        layer_loop: None,
        cycles: None,
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn parse_u32(name: &str, text: &str) -> u32 {
    text.trim()
        .parse()
        .unwrap_or_else(|e| panic!("{name}: {text:?} is not a whole number: {e}"))
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    if s.is_empty() { f64::NAN } else { s[s.len() / 2] }
}

/// Set `QWEN4_PROFILE` for the next pass. The engine reads it at each pass, on its worker thread.
fn set_profile(on: bool) {
    // SAFETY: the test has one thread that calls the engine, and the engine worker reads the variable only inside
    // a pass, which this thread waits for. No other thread reads or writes the environment at this time.
    unsafe {
        if on {
            std::env::set_var("QWEN4_PROFILE", "1");
        } else {
            std::env::remove_var("QWEN4_PROFILE");
        }
    }
}

#[test]
#[ignore = "long-context bench: needs the card, QWEN4_MODEL_DIR and QWEN4_LONGCTX_TEXT; run it by name"]
fn long_context_decode_time() {
    let paths = Qwen4Paths::from_env().expect("QWEN4_MODEL_DIR");
    let text_path = PathBuf::from(std::env::var("QWEN4_LONGCTX_TEXT").expect("QWEN4_LONGCTX_TEXT: a UTF-8 text file"));
    let lens: Vec<u32> = env_or("QWEN4_LONGCTX_LENS", "1024,32768,131072,262144")
        .split(',')
        .map(|s| parse_u32("QWEN4_LONGCTX_LENS", s))
        .collect();
    assert!(
        lens.windows(2).all(|w| w[0] < w[1]) && lens[0] > 0,
        "QWEN4_LONGCTX_LENS must ascend: {lens:?}"
    );
    let steps = parse_u32("QWEN4_LONGCTX_STEPS", &env_or("QWEN4_LONGCTX_STEPS", "12"));
    let prof_steps = parse_u32(
        "QWEN4_LONGCTX_PROFILE_STEPS",
        &env_or("QWEN4_LONGCTX_PROFILE_STEPS", "4"),
    );
    assert!(
        steps > 0 && prof_steps <= steps,
        "want 0 < steps and profile steps <= steps"
    );
    let dump = std::env::var_os("QWEN4_LONGCTX_DUMP").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d).expect("make QWEN4_LONGCTX_DUMP folder");
    }
    // A profile left on by the caller would profile every prefill pass.
    set_profile(false);

    // Lengths are positions of the first decode step; each length's decode steps sit before the next length.
    for w in lens.windows(2) {
        assert!(
            w[0] + steps <= w[1],
            "lengths {} and {} are closer than {steps} steps",
            w[0],
            w[1]
        );
    }
    // The last decode step reads one token past its position, to count next-token hits.
    let greedy = parse_u32("QWEN4_LONGCTX_GREEDY", &env_or("QWEN4_LONGCTX_GREEDY", "0"));
    let need = (lens[lens.len() - 1] + steps + 1 + greedy) as usize;
    let tokenizer = Tokenizer::from_dir(&paths.model_dir).expect("load tokenizer");
    let text = std::fs::read_to_string(&text_path).expect("read QWEN4_LONGCTX_TEXT");
    let t0 = Instant::now();
    let base = tokenizer.encode_ordinary(&text).expect("tokenize QWEN4_LONGCTX_TEXT");
    assert!(!base.is_empty(), "QWEN4_LONGCTX_TEXT gave no tokens");
    let tokens: Vec<u32> = base.iter().copied().cycle().take(need).collect();
    eprintln!(
        "longctx text={} tokens={} (need {need}, repeats={}) tokenize_s={:.1}",
        text_path.display(),
        base.len(),
        need.div_ceil(base.len()) - 1,
        t0.elapsed().as_secs_f64()
    );

    // A capacity of a multiple of 65,536 tokens keeps each slot buffer on whole 2 MiB pages, inside the declared
    // allocation slack (an odd multiple of 256 can take more than `CONTEXT_ALLOCATION_BYTES`).
    let step = 65_536;
    assert_eq!(step % spec::CAPACITY_STEP, 0);
    let capacity = (need as u32).div_ceil(step) * step;
    let classes = [SlotClass { count: 1, capacity }];
    let mut engine = open_with_classes(&paths, &classes, CanaryCheck::Measure).expect("open Qwen4 engine");
    let id = engine.identity();
    eprintln!(
        "longctx capacity={capacity} numbers={:?} bit_settings={:?}",
        id.numbers,
        id.bit_settings
            .iter()
            .map(|b| format!("{}={}", b.name, b.value))
            .collect::<Vec<_>>()
    );
    assert_eq!(engine.slot_clear(0), nagaya_abi::WriteResult::Ok);

    let vocab = spec::VOCAB as usize;
    let mut pos = 0u32;
    for &len in &lens {
        // Prefill up to `len`.
        let tp = Instant::now();
        let p0 = pos;
        let mut last_print = Instant::now();
        while pos < len {
            let take = (len - pos).min(spec::MAX_PASS_TOKENS);
            let ids = &tokens[pos as usize..(pos + take) as usize];
            engine
                .pass(&[seg(u64::from(pos), ids, false)], &[])
                .expect("prefill pass");
            pos += take;
            if last_print.elapsed().as_secs_f64() > 30.0 {
                eprintln!(
                    "longctx prefill pos={pos} rate={:.0} tok/s",
                    f64::from(pos - p0) / tp.elapsed().as_secs_f64()
                );
                last_print = Instant::now();
            }
        }
        let prefill_s = tp.elapsed().as_secs_f64();
        eprintln!(
            "longctx prefill {p0}..{len}: {:.1} s, {:.0} tok/s",
            prefill_s,
            f64::from(len - p0) / prefill_s.max(1e-9)
        );

        // Teacher-forced decode steps at positions len..len+steps.
        let mut walls = Vec::new();
        let mut rows: Vec<u8> = Vec::with_capacity(steps as usize * vocab * 4);
        let mut agree = 0u32;
        for s in 0..steps {
            let profile = s >= steps - prof_steps;
            set_profile(profile);
            if profile {
                eprintln!("longctx profile len={len} step={s} pos={pos}");
            }
            let t = Instant::now();
            let out = engine
                .pass(
                    &[seg(u64::from(pos), &tokens[pos as usize..pos as usize + 1], true)],
                    &[],
                )
                .expect("decode pass");
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            set_profile(false);
            let bytes = &out.outputs[0].bytes;
            assert_eq!(bytes.len(), vocab * 4);
            let next = tokens[pos as usize + 1];
            let argmax = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            agree += u32::from(argmax == next);
            rows.extend_from_slice(bytes);
            eprintln!(
                "longctx step len={len} pos={pos} profile={} ms={ms:.2}",
                u8::from(profile)
            );
            if !profile {
                walls.push(ms);
            }
            pos += 1;
        }
        eprintln!(
            "longctx decode len={len} median_ms={:.2} min_ms={:.2} steps={} next_token_hits={agree}/{steps}",
            median(&walls),
            walls.iter().copied().fold(f64::INFINITY, f64::min),
            walls.len()
        );
        if let Some(d) = &dump {
            std::fs::write(d.join(format!("logits-{len}.f32")), &rows).expect("write logit rows");
        }
    }

    // Greedy decode from the end of the last length: each step feeds the argmax of the step before.
    if greedy > 0 {
        let mut next = tokens[pos as usize];
        let mut chosen = Vec::with_capacity(greedy as usize);
        for _ in 0..greedy {
            let out = engine
                .pass(&[seg(u64::from(pos), &[next], true)], &[])
                .expect("greedy decode pass");
            let bytes = &out.outputs[0].bytes;
            assert_eq!(bytes.len(), vocab * 4);
            next = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            chosen.push(next);
            pos += 1;
        }
        eprintln!("longctx greedy from={} tokens={chosen:?}", pos - greedy);
        if let Ok(text) = tokenizer.decode(&chosen) {
            eprintln!("longctx greedy text={text:?}");
        }
        if let Some(d) = &dump {
            let bytes: Vec<u8> = chosen.iter().flat_map(|t| t.to_le_bytes()).collect();
            std::fs::write(d.join("greedy.u32"), bytes).expect("write greedy tokens");
        }
    }
}
