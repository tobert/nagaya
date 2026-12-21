//! GPU integration tests for Qwen4 lab head/embedding readers and `fold`-tap latent row injection.
//!
//! Requires `--features hip`, `QWEN4_MODEL_DIR`, and a free `gfx1151` GPU (`nagaya.service` stopped).

#![cfg(feature = "hip")]

use nagaya_abi::{Engine, OutputsWanted, Segment, SegmentInputs, State, Tap};
use nagaya_council::latent::{LatentMap, top};
use nagaya_mk_qwen4_gfx1151::canary::CanaryCheck;
use nagaya_mk_qwen4_gfx1151::control::FOLD_TAP;
use nagaya_mk_qwen4_gfx1151::lab::Head;
use nagaya_mk_qwen4_gfx1151::media::{LATENT_KIND, LATENT_PLACEHOLDER, RECORD_BYTES};
use nagaya_mk_qwen4_gfx1151::spec::{EMBD, HC_DIM, LAYERS, SlotClass, VOCAB};
use nagaya_mk_qwen4_gfx1151::{Qwen4Paths, open_with_classes};

fn latent_meta(first: u64, count: u32) -> Vec<u8> {
    let mut rec = Vec::with_capacity(RECORD_BYTES);
    rec.extend(LATENT_KIND.to_le_bytes());
    rec.extend(count.to_le_bytes());
    rec.extend(first.to_le_bytes());
    rec.extend(EMBD.to_le_bytes());
    rec.extend([0u8; 12]);
    rec
}

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn plain_seg(slot: u32, start: u64, tokens: &[u32], want_logits: bool) -> Segment {
    let last = start + tokens.len() as u64 - 1;
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(slot),
        inputs: SegmentInputs::Tokens(tokens.to_vec()),
        positions: (start..start + tokens.len() as u64).collect(),
        meta: Vec::new(),
        outputs: OutputsWanted {
            logit_rows: if want_logits { vec![last] } else { Vec::new() },
        },
        layer_loop: None,
        cycles: None,
    }
}

#[test]
fn qwen4_lab_head_and_latent_rows_match_bit_exact_on_gpu() {
    let paths = match Qwen4Paths::from_env() {
        Ok(p) => p,
        Err(_) => {
            if std::env::var("NAGAYA_REQUIRE_MODELS").as_deref() == Ok("1") {
                panic!("NAGAYA_REQUIRE_MODELS=1 but QWEN4_MODEL_DIR is unset");
            }
            return;
        }
    };

    // 1. CPU lab::Head checks on the real checkpoint (zero GPU needed).
    let head = Head::open(&paths.model_dir).expect("open Qwen4 lab::Head");
    assert_eq!(head.facts().layers, LAYERS);
    assert_eq!(head.width(), HC_DIM as usize);
    assert_eq!(head.embed_width(), EMBD as usize);
    assert_eq!(head.rows(), VOCAB as usize);
    assert_eq!(head.ends(), &[248_046, 248_044]);

    let mean_norm = head.mean_row_norm();
    eprintln!("qwen4 lab: embed_tokens mean_row_norm = {mean_norm:.6}");
    assert!(mean_norm.is_finite() && mean_norm > 0.0);

    let ph_embed = head.embed_row(LATENT_PLACEHOLDER);
    assert_eq!(ph_embed.len(), EMBD as usize);
    assert!(ph_embed.iter().all(|v| v.is_finite()));

    let dir_8192: Vec<f32> = (0..HC_DIM as usize).map(|i| ((i % 37) as f32 - 18.0) * 0.01).collect();
    let folded_dir = head.fold_direction(&dir_8192);
    let score_pair = head.scores(&[&dir_8192, &folded_dir]);
    assert_eq!(score_pair.len(), 2);
    assert_eq!(score_pair[0].len(), VOCAB as usize);
    assert_eq!(
        score_pair[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        score_pair[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "scores(8192) must equal scores(fold_direction(8192)) bit-for-bit"
    );

    // 2. Open GPU engine with 4 small slots (512 tokens each) for parity + latent-step checks.
    let classes = [SlotClass {
        count: 4,
        capacity: 512,
    }];
    let mut engine = open_with_classes(&paths, &classes, CanaryCheck::Record).expect("open Qwen4Engine");

    let fold_tap = [Tap {
        name: FOLD_TAP.to_owned(),
    }];

    // Case A: all_latent == true (1-token decode step, skips ST_EMBED).
    let prefix = [9707u32, 11];
    engine
        .pass(&[plain_seg(0, 0, &prefix, false)], &[])
        .expect("prefix slot 0");
    engine
        .pass(&[plain_seg(1, 0, &prefix, false)], &[])
        .expect("prefix slot 1");

    let plain_out = engine
        .pass(&[plain_seg(0, 2, &[LATENT_PLACEHOLDER], true)], &fold_tap)
        .expect("plain step");
    let latent_seg = Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(1),
        inputs: SegmentInputs::TokensAndRows {
            tokens: vec![LATENT_PLACEHOLDER],
            rows: f32s_to_bytes(&ph_embed),
        },
        positions: vec![2],
        meta: latent_meta(2, 1),
        outputs: OutputsWanted { logit_rows: vec![2] },
        layer_loop: None,
        cycles: None,
    };
    let latent_out = engine.pass(&[latent_seg], &fold_tap).expect("all-latent step");
    assert_eq!(plain_out.outputs.len(), 2);
    assert_eq!(latent_out.outputs.len(), 2);
    assert_eq!(
        plain_out.outputs[0].bytes, latent_out.outputs[0].bytes,
        "all-latent embed_row(placeholder) logits must match plain token bit-for-bit"
    );
    assert_eq!(
        plain_out.outputs[1].bytes, latent_out.outputs[1].bytes,
        "all-latent embed_row(placeholder) fold tap must match plain token bit-for-bit"
    );

    // Verify CPU head.scores(&[&fold_gpu]) agrees with GPU lm_head logits (top-1 token + max diff).
    let gpu_logits = bytes_to_f32s(&plain_out.outputs[0].bytes);
    let fold_vec = bytes_to_f32s(&plain_out.outputs[1].bytes);
    let cpu_logits = &head.scores(&[&fold_vec])[0];
    let gpu_top = top(&gpu_logits).unwrap();
    let cpu_top = top(cpu_logits).unwrap();
    let max_diff = gpu_logits
        .iter()
        .zip(cpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "qwen4 lab: GPU vs CPU lm_head on fold tap: gpu_top={gpu_top}, cpu_top={cpu_top}, max_abs_diff={max_diff:.5}"
    );
    assert_eq!(
        gpu_top, cpu_top,
        "CPU Head::scores on fold tap must match GPU top-1 token"
    );
    assert!(max_diff < 0.05, "GPU vs CPU lm_head max_abs_diff too high: {max_diff}");

    // Case B: mixed pass (embed_cut == true, 2-token segment with 1 latent override at position 1).
    let mixed_plain = engine
        .pass(&[plain_seg(2, 0, &[9707, LATENT_PLACEHOLDER], true)], &fold_tap)
        .expect("mixed plain");
    let mixed_latent_seg = Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(3),
        inputs: SegmentInputs::TokensAndRows {
            tokens: vec![9707, LATENT_PLACEHOLDER],
            rows: f32s_to_bytes(&ph_embed),
        },
        positions: vec![0, 1],
        meta: latent_meta(1, 1),
        outputs: OutputsWanted { logit_rows: vec![1] },
        layer_loop: None,
        cycles: None,
    };
    let mixed_latent = engine.pass(&[mixed_latent_seg], &fold_tap).expect("mixed latent");
    assert_eq!(
        mixed_plain.outputs[0].bytes, mixed_latent.outputs[0].bytes,
        "mixed-pass embed_cut logits must match plain tokens bit-for-bit"
    );
    assert_eq!(
        mixed_plain.outputs[1].bytes, mixed_latent.outputs[1].bytes,
        "mixed-pass embed_cut fold tap must match plain tokens bit-for-bit"
    );

    // Case C: LatentMap::from_fold round-trip step at position 3 of slot 0.
    let map = LatentMap::from_fold(EMBD as usize, mean_norm);
    let next_row = map.row(&plain_out.outputs[1].bytes).expect("LatentMap::from_fold row");
    assert_eq!(next_row.len(), EMBD as usize);
    let step3 = Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(0),
        inputs: SegmentInputs::TokensAndRows {
            tokens: vec![LATENT_PLACEHOLDER],
            rows: f32s_to_bytes(&next_row),
        },
        positions: vec![3],
        meta: latent_meta(3, 1),
        outputs: OutputsWanted { logit_rows: vec![3] },
        layer_loop: None,
        cycles: None,
    };
    let step3_out = engine.pass(&[step3], &fold_tap).expect("latent step 3");
    let step3_logits = bytes_to_f32s(&step3_out.outputs[0].bytes);
    assert!(step3_logits.iter().all(|v| v.is_finite()));
    let step3_top = top(&step3_logits).unwrap();
    eprintln!("qwen4 lab: fold-tap latent step 3 top token = {step3_top}");

    // Clean up slots.
    for slot in 0..4 {
        engine.slots().unwrap().slot_clear(slot);
    }
}
