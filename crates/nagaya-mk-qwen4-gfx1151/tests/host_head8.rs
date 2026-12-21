//! Accuracy cost of the 8-bit `int8 g128` `lm_head` (`QWEN4_HEAD8=1`, and the MTP draft head), measured on the host
//! `f32` forward pass (no GPU).
//!
//! For each of the five oracle prompts the host pass gives the final fold (the `lm_head` input) at every position.
//! The test computes the logits of each position with the BF16 head and with the `int8 g128` copy that the loader
//! makes (`formats::quantize_bf16_int8_g128`, dequantized as `code * f16 scale`), then prints:
//! - at the last position of each prompt: KL against the reference top-64 (the `hip_oracle` formula), argmax and
//!   top-8 in top-16, for both heads, and the largest difference between the dequantized logits and the bit-exact
//!   device model `host::int8_g128_dot` (the sum order is the only difference);
//! - over all positions (teacher-forced prompt text, 896 positions): top-1 agreement with the BF16 head and the
//!   full-vocabulary KL(BF16 || int8).
//!
//! Needs `QWEN4_MODEL_DIR`. It is a measurement (a few minutes on 32 cores, reads the 35 GB checkpoint), so it is
//! ignored by default: run it with `--ignored`.

use std::path::{Path, PathBuf};

use nagaya_mk_qwen4_gfx1151::formats::{bf16_to_f32, f16_to_f32, quantize_bf16_int8_g128};
use nagaya_mk_qwen4_gfx1151::host::{HostModel, HostState, int8_g128_dot};
use nagaya_mk_qwen4_gfx1151::safetensors::ShardedSafetensors;
use rayon::prelude::*;

const VOCAB: usize = 248_320;
const EMBD: usize = 2048;
/// Head 0 is BF16, head 1 the dequantized `int8 g128` copy.
const HEADS: usize = 2;

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("QWEN4_MODEL_DIR") {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("skip: QWEN4_MODEL_DIR is unset");
            None
        }
    }
}

/// The head in the arena format: int8 codes `[VOCAB, EMBD]` and f16 scales `[VOCAB, 16]`.
fn quantize_head(raw: &[u8]) -> (Vec<u8>, Vec<u16>) {
    let mut codes = vec![0u8; VOCAB * EMBD];
    let mut scales = vec![0u16; VOCAB * EMBD / 128];
    raw.par_chunks(128 * EMBD * 2)
        .zip(codes.par_chunks_mut(128 * EMBD))
        .zip(scales.par_chunks_mut(128 * EMBD / 128))
        .for_each(|((src, c), s)| quantize_bf16_int8_g128(src, EMBD, c, s).expect("quantize lm_head"));
    (codes, scales)
}

fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum()
}

/// `logits[h][p * VOCAB + v]` for both heads and every fold row `p` of `folds` (`[P, EMBD]`).
fn all_logits(raw: &[u8], codes: &[u8], scales: &[u16], folds: &[f32]) -> Vec<Vec<f32>> {
    let p = folds.len() / EMBD;
    let blocks: Vec<Vec<f32>> = (0..VOCAB / 128)
        .into_par_iter()
        .map(|b| {
            let rows = b * 128..b * 128 + 128;
            let bf: Vec<f32> = raw[rows.start * EMBD * 2..rows.end * EMBD * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect();
            let q: Vec<f32> = (rows.start * EMBD..rows.end * EMBD)
                .map(|i| f32::from(codes[i] as i8) * f16_to_f32(scales[i / 128]))
                .collect();
            // out[h][q][r]
            let mut out = vec![0.0f32; HEADS * p * 128];
            for (h, wh) in [bf, q].iter().enumerate() {
                for q in 0..p {
                    let x = &folds[q * EMBD..(q + 1) * EMBD];
                    for r in 0..128 {
                        out[(h * p + q) * 128 + r] = dot8(x, &wh[r * EMBD..(r + 1) * EMBD]);
                    }
                }
            }
            out
        })
        .collect();
    let mut logits = vec![vec![0.0f32; p * VOCAB]; HEADS];
    for (b, out) in blocks.iter().enumerate() {
        for (h, lh) in logits.iter_mut().enumerate() {
            for q in 0..p {
                let src = &out[(h * p + q) * 128..(h * p + q + 1) * 128];
                lh[q * VOCAB + b * 128..q * VOCAB + b * 128 + 128].copy_from_slice(src);
            }
        }
    }
    logits
}

fn argmax(l: &[f32]) -> usize {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

/// Full-vocabulary KL(softmax(p) || softmax(q)) in f64.
fn kl_full(p: &[f32], q: &[f32]) -> f64 {
    let lse = |l: &[f32]| {
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (zp, zq) = (lse(p), lse(q));
    p.iter()
        .zip(q)
        .map(|(&a, &b)| {
            let lp = a as f64 - zp;
            lp.exp() * (lp - (b as f64 - zq))
        })
        .sum()
}

/// KL(ref || engine) over the reference top-64, both renormalized (the `hip_oracle` formula).
fn kl_top64(ref_ids: &[usize], ref_logits: &[f32], l: &[f32]) -> f64 {
    let soft = |v: &[f64]| {
        let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = v.iter().map(|&x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        e.into_iter().map(|x| x / z).collect::<Vec<_>>()
    };
    let p = soft(&ref_logits.iter().map(|&v| v as f64).collect::<Vec<_>>());
    let q = soft(&ref_ids.iter().map(|&i| l[i] as f64).collect::<Vec<_>>());
    p.iter()
        .zip(&q)
        .map(|(&a, &b)| if a > 0.0 { a * (a / b).ln() } else { 0.0 })
        .sum()
}

fn top8_in_16(ref_ids: &[usize], l: &[f32]) -> usize {
    let mut idx: Vec<(usize, f32)> = l.iter().copied().enumerate().collect();
    idx.select_nth_unstable_by(16, |a, b| b.1.total_cmp(&a.1));
    let top16: Vec<usize> = idx[..16].iter().map(|x| x.0).collect();
    ref_ids[..8].iter().filter(|i| top16.contains(i)).count()
}

#[test]
#[ignore = "measurement: host forward of five prompts and two heads, a few minutes of CPU"]
fn int8_head_accuracy_against_oracle_and_bf16_head() {
    let Some(dir) = model_dir() else { return };
    let oracle_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nagaya-family-qwen4/tests/fixtures/oracle.json");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&oracle_path).expect("read oracle.json")).unwrap();
    let model = HostModel::open(&dir).expect("open HostModel");
    let st = ShardedSafetensors::open_dir(&dir).expect("open shards");
    let mut raw = vec![0u8; VOCAB * EMBD * 2];
    st.read_tensor_into("lm_head.weight", &mut raw)
        .expect("read lm_head.weight");
    let (codes, scales) = quantize_head(&raw);

    let names = ["bf16", "int8 g128"];
    let mut agree = 0usize;
    let mut kls: Vec<f64> = Vec::new();
    let mut positions = 0usize;
    for prompt in oracle["prompts"].as_array().unwrap() {
        let name = prompt["name"].as_str().unwrap();
        let ids: Vec<u32> = prompt["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let ref_ids: Vec<usize> = prompt["top_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let ref_logits: Vec<f32> = prompt["top_logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        let t0 = std::time::Instant::now();
        let out = model.forward(&mut HostState::new(), &ids, &[]).expect("host forward");
        let t_fwd = t0.elapsed().as_secs_f64();
        let p = ids.len();
        assert_eq!(out.final_fold.len(), p * EMBD);
        let logits = all_logits(&raw, &codes, &scales, &out.final_fold);
        let last = |h: usize| &logits[h][(p - 1) * VOCAB..p * VOCAB];
        // The harness BF16 head must agree with the host forward's own head (only the summation order differs).
        let d = last(0)
            .iter()
            .zip(&out.logits_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d < 1e-3, "harness BF16 logits differ from HostModel logits by {d}");
        // The dequantized int8 logits against the device arithmetic (host::int8_g128_dot).
        let x = &out.final_fold[(p - 1) * EMBD..p * EMBD];
        let exact: Vec<f32> = (0..VOCAB)
            .into_par_iter()
            .map(|r| int8_g128_dot(&codes[r * EMBD..(r + 1) * EMBD], &scales[r * 16..(r + 1) * 16], x))
            .collect();
        let d_exact = exact
            .iter()
            .zip(last(1))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            d_exact < 1e-3,
            "dequantized int8 logits differ from int8_g128_dot by {d_exact}"
        );
        eprintln!(
            "prompt {name}: n={p} host forward {t_fwd:.1} s, heads {:.1} s, |dequantized - device order| max {d_exact:.2e}",
            t0.elapsed().as_secs_f64() - t_fwd
        );
        for (h, head) in names.iter().enumerate() {
            eprintln!(
                "  oracle[{name}] {:<10} argmax={} (ref={}) top8/16={}/8 kl_top64={:.3e}{}",
                head,
                argmax(last(h)),
                ref_ids[0],
                top8_in_16(&ref_ids, last(h)),
                kl_top64(&ref_ids, &ref_logits, last(h)),
                if h > 0 {
                    format!(" kl_full_vs_bf16={:.3e}", kl_full(last(0), last(h)))
                } else {
                    String::new()
                }
            );
        }
        let mut prompt_agree = 0usize;
        for q in 0..p {
            let base = &logits[0][q * VOCAB..(q + 1) * VOCAB];
            let l = &logits[1][q * VOCAB..(q + 1) * VOCAB];
            prompt_agree += usize::from(argmax(l) == argmax(base));
            kls.push(kl_full(base, l));
        }
        agree += prompt_agree;
        eprintln!("  all positions int8 g128 top-1 = bf16 at {prompt_agree}/{p}");
        positions += p;
    }
    let mut k = kls.clone();
    k.sort_by(f64::total_cmp);
    let mean = k.iter().sum::<f64>() / k.len() as f64;
    eprintln!(
        "summary over {positions} teacher-forced positions: int8 g128 agree {agree}/{positions} ({:.2}%) \
         KL(bf16 || int8) mean={mean:.3e} median={:.3e} p99={:.3e} max={:.3e}",
        100.0 * agree as f64 / positions as f64,
        k[k.len() / 2],
        k[k.len() * 99 / 100],
        k[k.len() - 1]
    );
}
