//! GPU integration tests for Qwen4 27-layer ViT (`model.visual.*`), 3D M-RoPE (`[11, 11, 10]`),
//! `HeldRows` split-image caching, and park-and-restore of multimodal contexts.
//!
//! Needs `--features hip`, `QWEN4_MODEL_DIR`, and exclusive access to `gfx1151` (`nagaya.service` stopped).
//! Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use std::time::Instant;

use nagaya_abi::{Engine, OutputsWanted, Segment, SegmentInputs, State, WriteResult};
use nagaya_mk_qwen4_gfx1151::media::{IMAGE_KIND, IMAGE_PLACEHOLDER, RECORD_BYTES};
use nagaya_mk_qwen4_gfx1151::spec::SlotClass;
use nagaya_mk_qwen4_gfx1151::vision::{VIS_PATCH_DIM, host_vision_forward};
use nagaya_mk_qwen4_gfx1151::{CanaryCheck, Qwen4Paths, open_with_classes};

fn synthetic_rgb(h: usize, w: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            rgb[p] = ((y * 7 + x * 13 + 17) % 256) as u8;
            rgb[p + 1] = ((y * 19 + x * 5 + 43) % 256) as u8;
            rgb[p + 2] = ((y * 3 + x * 29 + 91) % 256) as u8;
        }
    }
    rgb
}

fn pack_patches(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let rows = h / 32;
    let cols = w / 32;
    let mut out = Vec::with_capacity(rows * cols * 4 * VIS_PATCH_DIM);
    let norm = |v: u8| ((f32::from(v) / 255.0) - 0.5) / 0.5;
    for tr in 0..rows {
        for tc in 0..cols {
            for my in 0..2 {
                for mx in 0..2 {
                    let y0 = (tr * 2 + my) * 16;
                    let x0 = (tc * 2 + mx) * 16;
                    for c in 0..3 {
                        for _t in 0..2 {
                            for py in 0..16 {
                                let base = ((y0 + py) * w + x0) * 3 + c;
                                for px in 0..16 {
                                    out.push(norm(rgb[base + px * 3]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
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

fn image_meta(first: u64, count: u32, grid_h: u32, grid_w: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(RECORD_BYTES);
    out.extend(IMAGE_KIND.to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend(first.to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(grid_h.to_le_bytes());
    out.extend(grid_w.to_le_bytes());
    out.extend(0u32.to_le_bytes());
    out
}

#[test]
fn qwen4_vision_matches_host_oracle_and_is_split_and_restore_invariant() {
    let paths = match Qwen4Paths::from_env() {
        Ok(p) => p,
        Err(_) => {
            if std::env::var("NAGAYA_REQUIRE_MODELS").as_deref() == Ok("1") {
                panic!("NAGAYA_REQUIRE_MODELS=1 but QWEN4_MODEL_DIR is unset");
            }
            return;
        }
    };

    // 1. Optional cross-check of pure-Rust host_vision_forward against PyTorch reference fixture.
    if let Ok(oracle_path) = std::env::var("QWEN4_VISION_ORACLE") {
        let bytes = std::fs::read(&oracle_path).expect("read QWEN4_VISION_ORACLE");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("deserialize oracle safetensors");
        let pv1 = bytes_to_f32s(st.tensor("pv1").unwrap().data());
        let want1 = bytes_to_f32s(st.tensor("vit_out1").unwrap().data());
        let rgb1 = synthetic_rgb(64, 96);
        let packed1 = pack_patches(&rgb1, 96, 64);
        assert_eq!(packed1.len(), pv1.len());
        let max_pv_diff = packed1
            .iter()
            .zip(&pv1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_pv_diff < 1e-6, "patchify max diff {max_pv_diff}");

        let got1 = host_vision_forward(&paths.model_dir, 4, 6, &packed1).expect("host_vision_forward 64x96");
        let max_vit_diff = got1
            .iter()
            .zip(&want1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("Vision CPU host vs PyTorch oracle (64x96, 6 tokens): max_abs_diff = {max_vit_diff:.3e}");
        assert!(
            max_vit_diff < 2e-4,
            "host_vision_forward diverged from PyTorch oracle: max_abs_diff={max_vit_diff}"
        );
    }

    // 2. Direct GPU ViT vs CPU host_vision_forward parity on 64x96 (6 tokens) and 256x256 (64 tokens).
    let rgb64 = synthetic_rgb(64, 96);
    let patches64 = pack_patches(&rgb64, 96, 64);
    let host_emb64 = host_vision_forward(&paths.model_dir, 4, 6, &patches64).expect("host_vision_forward 64x96");

    let classes = [SlotClass {
        count: 4,
        capacity: 2048,
    }];
    let mut engine = open_with_classes(&paths, &classes, CanaryCheck::Record).expect("open Qwen4 with vision");

    let gpu_emb64 = engine.encode_image(4, 6, patches64).expect("GPU encode_image 64x96");
    assert_eq!(gpu_emb64.len(), host_emb64.len());
    let max_emb_diff = gpu_emb64
        .iter()
        .zip(&host_emb64)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms_emb_diff = (gpu_emb64
        .iter()
        .zip(&host_emb64)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / gpu_emb64.len() as f64)
        .sqrt();
    let cos_sim = {
        let dot: f64 = gpu_emb64
            .iter()
            .zip(&host_emb64)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let na: f64 = gpu_emb64.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = host_emb64.iter().map(|&b| f64::from(b).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    };
    eprintln!(
        "GPU ViT vs CPU host ViT (64x96, 6x2048): max_abs_diff={max_emb_diff:.4e}, rms_diff={rms_emb_diff:.4e}, \
         cos_sim={cos_sim:.6}"
    );
    assert!(cos_sim > 0.9999, "GPU ViT cosine similarity too low: {cos_sim}");
    assert!(max_emb_diff < 0.05, "GPU ViT max diff too large: {max_emb_diff}");

    if let Ok(oracle_path) = std::env::var("QWEN4_VISION_ORACLE") {
        let bytes = std::fs::read(&oracle_path).expect("read QWEN4_VISION_ORACLE");
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("deserialize oracle");
        let pv2 = bytes_to_f32s(st.tensor("pv2").unwrap().data());
        let want2 = bytes_to_f32s(st.tensor("vit_out2").unwrap().data());
        let gpu2 = engine.encode_image(16, 16, pv2).expect("GPU encode_image 256x256");
        let max_d2 = gpu2
            .iter()
            .zip(&want2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos2 = {
            let dot: f64 = gpu2
                .iter()
                .zip(&want2)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let na: f64 = gpu2.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = want2.iter().map(|&b| f64::from(b).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        eprintln!("GPU ViT vs PyTorch oracle (256x256, 64x2048): max_abs_diff={max_d2:.4e}, cos_sim={cos2:.6}");
        assert!(cos2 > 0.9999, "256x256 GPU ViT cosine similarity too low: {cos2}");
    }

    // 3. Split-image invariance (`256x256` -> 64 image tokens split 32 + 32 across two passes -> HeldRows hit + 3D M-RoPE).
    assert_eq!(engine.slots().unwrap().slot_clear(0), WriteResult::Ok);
    assert_eq!(engine.slots().unwrap().slot_clear(1), WriteResult::Ok);
    let rgb256 = synthetic_rgb(256, 256);
    let patches256 = pack_patches(&rgb256, 256, 256);
    let rows256 = f32s_to_bytes(&patches256);
    let meta256 = image_meta(4, 64, 16, 16);
    let mut seq256 = vec![248045u32, 846, 198, 248053];
    seq256.extend(std::iter::repeat_n(IMAGE_PLACEHOLDER, 64));
    seq256.extend([248054, 9707, 248046]); // total = 71 tokens

    let whole_seg = Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(0),
        inputs: SegmentInputs::TokensAndRows {
            tokens: seq256.clone(),
            rows: rows256.clone(),
        },
        positions: (0..seq256.len() as u64).collect(),
        meta: meta256.clone(),
        outputs: OutputsWanted {
            logit_rows: vec![seq256.len() as u64 - 1],
        },
        layer_loop: None,
        cycles: None,
    };
    let out_whole = engine.pass(&[whole_seg], &[]).expect("whole 256x256 image pass");

    let split_at = 36usize; // 4 prefix + 32 image tokens
    let part1_seg = Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(1),
        inputs: SegmentInputs::TokensAndRows {
            tokens: seq256[..split_at].to_vec(),
            rows: rows256.clone(),
        },
        positions: (0..split_at as u64).collect(),
        meta: meta256.clone(),
        outputs: OutputsWanted::default(),
        layer_loop: None,
        cycles: None,
    };
    let part2_seg = Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(1),
        inputs: SegmentInputs::TokensAndRows {
            tokens: seq256[split_at..].to_vec(),
            rows: rows256.clone(),
        },
        positions: (split_at as u64..seq256.len() as u64).collect(),
        meta: meta256.clone(),
        outputs: OutputsWanted {
            logit_rows: vec![seq256.len() as u64 - 1],
        },
        layer_loop: None,
        cycles: None,
    };
    engine.pass(&[part1_seg], &[]).expect("split image part 1");
    let out_split = engine.pass(&[part2_seg], &[]).expect("split image part 2");
    assert_eq!(
        out_whole.outputs[0].bytes, out_split.outputs[0].bytes,
        "split 256x256 image pass must match whole pass bit-for-bit"
    );
    eprintln!("Split 256x256 image invariance (36 + 35 vs 71 tokens): BIT-EXACT (0.0000e0)");

    // 4. Park-and-restore of multimodal context (all 8 stored parts including mrope_pos + mrope_cursor).
    let n = seq256.len() as u32;
    let mut saved: Vec<Vec<u8>> = Vec::with_capacity(8);
    for p in 0..8usize {
        let len = engine.part_bytes(p as u32, n).expect("part_bytes") as usize;
        let mut buf = vec![0u8; len];
        engine
            .parts()
            .unwrap()
            .part_read(State::Slot(0), p, &mut buf)
            .expect("part_read");
        saved.push(buf);
    }
    // Verify mrope_cursor == 4 + max(8, 8) + 3 == 15!
    let cursor = u32::from_le_bytes(saved[7][0..4].try_into().unwrap());
    assert_eq!(cursor, 15, "mrope_cursor after 4 text + 8x8 image + 3 text must be 15");

    for (p, data) in saved.iter().enumerate() {
        let res = if matches!(p, 3 | 4 | 6) {
            engine
                .parts()
                .unwrap()
                .cells_write(State::Slot(2), p, 0, u64::from(n), data)
        } else {
            engine.parts().unwrap().part_write(State::Slot(2), p, data)
        };
        assert_eq!(res, WriteResult::Ok, "restore part {p}");
    }
    assert_eq!(
        engine.parts().unwrap().set_n(State::Slot(2), u64::from(n)),
        WriteResult::Ok
    );
    // Feed next decode token on both Slot 0 (live) and Slot 2 (restored): must match bit-for-bit!
    let next_seg = |slot: u32| Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(slot),
        inputs: SegmentInputs::Tokens(vec![198]),
        positions: vec![u64::from(n)],
        meta: Vec::new(),
        outputs: OutputsWanted {
            logit_rows: vec![u64::from(n)],
        },
        layer_loop: None,
        cycles: None,
    };
    let live_next = engine.pass(&[next_seg(0)], &[]).expect("live next");
    let rest_next = engine.pass(&[next_seg(2)], &[]).expect("restored next");
    assert_eq!(
        live_next.outputs[0].bytes, rest_next.outputs[0].bytes,
        "park-and-restore after image must match live decode bit-for-bit"
    );
    eprintln!("Multimodal park-and-restore (8 parts, mrope_cursor={cursor}): BIT-EXACT");

    // 5. ViT latency benchmark on 512x512 (256 tokens, 1024 patches) and 1024x1024 (1024 tokens, 4096 patches).
    for side in [512usize, 1024usize] {
        assert_eq!(engine.slots().unwrap().slot_clear(3), WriteResult::Ok);
        let rgb = synthetic_rgb(side, side);
        let patches = pack_patches(&rgb, side, side);
        let rows = f32s_to_bytes(&patches);
        let grid_side = (side / 16) as u32;
        let t_img = (side / 32) * (side / 32);
        let meta = image_meta(0, t_img as u32, grid_side, grid_side);
        let first_chunk = t_img.min(256);
        let seg = Segment {
            decode_rows: false,
            control: Vec::new(),
            state: State::Slot(3),
            inputs: SegmentInputs::TokensAndRows {
                tokens: vec![IMAGE_PLACEHOLDER; first_chunk],
                rows,
            },
            positions: (0..first_chunk as u64).collect(),
            meta,
            outputs: OutputsWanted::default(),
            layer_loop: None,
            cycles: None,
        };
        let t0 = Instant::now();
        engine.pass(&[seg], &[]).expect("bench image pass");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Vision+Prefill bench ({side}x{side}, {t_img} image toks, {} patches, chunk0={first_chunk} toks): {ms:.1} ms",
            (grid_side as usize) * (grid_side as usize)
        );
    }
}
