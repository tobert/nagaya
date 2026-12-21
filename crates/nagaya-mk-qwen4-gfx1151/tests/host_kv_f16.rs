//! Value range of the attention K and V cells and accuracy cost of the f16 attention cache (`QWEN4_KV_F16=1`),
//! measured on the host `f32` forward pass (no GPU).
//!
//! For each of the five oracle prompts the test runs the host pass twice: with `f32` cells, then with cells rounded
//! as the device rounds them (`HostModel::set_kv_format(KvFormat::F16)`, `formats::kv_f16`). It prints:
//! - the range of the `f32` K and V values of each attention layer: largest magnitude, values in the f16 subnormal
//!   range (below 2^-14, where f16 keeps fewer than 11 significant bits), and values that do not fit f16
//!   (`|x| >= 65520`); the largest relative rounding error of the normal values. The test stops before the f16 pass
//!   when a value does not fit;
//! - at the last position: argmax and KL against the reference top-64 (the `hip_oracle` formula), for both;
//! - over all positions (teacher-forced prompt text, 896 positions): top-1 agreement of f16 with f32 and the
//!   full-vocabulary KL(f32 || f16), with the BF16 `lm_head`.
//!
//! Needs `QWEN4_MODEL_DIR`. It is a measurement (a few minutes on 32 cores, reads the 35 GB checkpoint), so it is
//! ignored by default: run it with `--ignored`.

use std::path::{Path, PathBuf};

use nagaya_mk_qwen4_gfx1151::formats::{bf16_to_f32, f16_to_f32, f32_to_f16_rne};
use nagaya_mk_qwen4_gfx1151::host::{HostModel, HostState};
use nagaya_mk_qwen4_gfx1151::safetensors::ShardedSafetensors;
use nagaya_mk_qwen4_gfx1151::spec::{KvFormat, QSA_HEAD_DIM, QSA_KV_HEADS, QSA_LAYERS};
use rayon::prelude::*;

const VOCAB: usize = 248_320;
const EMBD: usize = 2048;
const HD: usize = QSA_HEAD_DIM as usize;
const KVH: usize = QSA_KV_HEADS as usize;
/// Smallest normal f16 value, 2^-14.
const F16_MIN_NORMAL: f32 = 6.103_515_6e-5;

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("QWEN4_MODEL_DIR") {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("skip: QWEN4_MODEL_DIR is unset");
            None
        }
    }
}

/// Range facts of one set of values.
#[derive(Clone, Copy, Debug, Default)]
struct Range {
    count: u64,
    zero: u64,
    max_abs: f32,
    subnormal: u64,
    past_f16: u64,
    max_rel_err: f64,
}

impl Range {
    fn add(&mut self, x: f32) {
        self.count += 1;
        let a = x.abs();
        self.max_abs = self.max_abs.max(a);
        if x == 0.0 {
            self.zero += 1;
            return;
        }
        if a >= 65520.0 || !x.is_finite() {
            self.past_f16 += 1;
            return;
        }
        if a < F16_MIN_NORMAL {
            self.subnormal += 1;
            return;
        }
        let r = f16_to_f32(f32_to_f16_rne(x));
        self.max_rel_err = self.max_rel_err.max((f64::from(r) - f64::from(x)).abs() / f64::from(a));
    }

    fn merge(&mut self, o: &Range) {
        self.count += o.count;
        self.zero += o.zero;
        self.max_abs = self.max_abs.max(o.max_abs);
        self.subnormal += o.subnormal;
        self.past_f16 += o.past_f16;
        self.max_rel_err = self.max_rel_err.max(o.max_rel_err);
    }
}

/// `[layer][0 = K, 1 = V]` ranges of `state.kv` (rows `[K h0, K h1, V h0, V h1]`, 256 each).
fn kv_ranges(state: &HostState) -> Vec<[Range; 2]> {
    state
        .kv
        .iter()
        .map(|layer| {
            let mut r = [Range::default(); 2];
            for row in layer.as_chunks::<{ 2 * KVH * HD }>().0 {
                for (i, &x) in row.iter().enumerate() {
                    r[i / (KVH * HD)].add(x);
                }
            }
            r
        })
        .collect()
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

/// BF16 `lm_head` logits `[P, VOCAB]` for each fold set (`[P, EMBD]`).
fn logits(raw: &[u8], folds: &[&[f32]]) -> Vec<Vec<f32>> {
    let p = folds[0].len() / EMBD;
    let sets = folds.len();
    let blocks: Vec<Vec<f32>> = (0..VOCAB / 128)
        .into_par_iter()
        .map(|b| {
            let w: Vec<f32> = raw[b * 128 * EMBD * 2..(b + 1) * 128 * EMBD * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect();
            let mut out = vec![0.0f32; sets * p * 128];
            for (s, f) in folds.iter().enumerate() {
                for q in 0..p {
                    let x = &f[q * EMBD..(q + 1) * EMBD];
                    for r in 0..128 {
                        out[(s * p + q) * 128 + r] = dot8(x, &w[r * EMBD..(r + 1) * EMBD]);
                    }
                }
            }
            out
        })
        .collect();
    let mut all = vec![vec![0.0f32; p * VOCAB]; sets];
    for (b, out) in blocks.iter().enumerate() {
        for (s, l) in all.iter_mut().enumerate() {
            for q in 0..p {
                l[q * VOCAB + b * 128..q * VOCAB + b * 128 + 128]
                    .copy_from_slice(&out[(s * p + q) * 128..(s * p + q + 1) * 128]);
            }
        }
    }
    all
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

#[test]
#[ignore = "measurement: two host forwards of five prompts, a few minutes of CPU"]
fn kv_range_and_f16_cache_accuracy_against_f32_cache() {
    let Some(dir) = model_dir() else { return };
    let oracle_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nagaya-family-qwen4/tests/fixtures/oracle.json");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&oracle_path).expect("read oracle.json")).unwrap();
    let mut model = HostModel::open(&dir).expect("open HostModel");
    let st = ShardedSafetensors::open_dir(&dir).expect("open shards");
    let mut raw = vec![0u8; VOCAB * EMBD * 2];
    st.read_tensor_into("lm_head.weight", &mut raw)
        .expect("read lm_head.weight");

    let prompts = oracle["prompts"].as_array().unwrap();
    let ids_of = |prompt: &serde_json::Value| -> Vec<u32> {
        prompt["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };

    // Pass 1: f32 cells, and their range.
    model.set_kv_format(KvFormat::F32);
    let mut ranges = vec![[Range::default(); 2]; QSA_LAYERS as usize];
    let mut folds32 = Vec::new();
    for prompt in prompts {
        let mut state = HostState::new();
        let out = model
            .forward(&mut state, &ids_of(prompt), &[])
            .expect("f32 host forward");
        for (all, one) in ranges.iter_mut().zip(kv_ranges(&state)) {
            all[0].merge(&one[0]);
            all[1].merge(&one[1]);
        }
        folds32.push(out.final_fold);
    }
    let mut total = [Range::default(); 2];
    for (layer, r) in ranges.iter().enumerate() {
        for (kv, name) in ["K", "V"].iter().enumerate() {
            eprintln!(
                "range layer {layer} {name}: n={} zero={} max|x|={:.4e} subnormal(<2^-14)={} ({:.3e} of n) \
                 past_f16(>=65520)={} max_rel_err={:.3e}",
                r[kv].count,
                r[kv].zero,
                r[kv].max_abs,
                r[kv].subnormal,
                r[kv].subnormal as f64 / r[kv].count as f64,
                r[kv].past_f16,
                r[kv].max_rel_err
            );
            total[kv].merge(&r[kv]);
        }
    }
    for (kv, name) in ["K", "V"].iter().enumerate() {
        eprintln!(
            "range all layers {name}: n={} max|x|={:.4e} (f16 max 65504, headroom {:.1}x) subnormal={} past_f16={}",
            total[kv].count,
            total[kv].max_abs,
            65504.0 / total[kv].max_abs,
            total[kv].subnormal,
            total[kv].past_f16
        );
    }
    assert_eq!(
        total[0].past_f16 + total[1].past_f16,
        0,
        "K or V values do not fit f16: the f16 cache would trap; propose bf16 instead"
    );

    // Pass 2: f16 cells.
    model.set_kv_format(KvFormat::F16);
    let mut agree = 0usize;
    let mut positions = 0usize;
    let mut kls: Vec<f64> = Vec::new();
    for (prompt, fold32) in prompts.iter().zip(&folds32) {
        let name = prompt["name"].as_str().unwrap();
        let ids = ids_of(prompt);
        let out = model
            .forward(&mut HostState::new(), &ids, &[])
            .expect("f16 host forward");
        let p = ids.len();
        let all = logits(&raw, &[fold32, &out.final_fold]);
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
        for (s, cache) in ["f32", "f16"].iter().enumerate() {
            let last = &all[s][(p - 1) * VOCAB..p * VOCAB];
            eprintln!(
                "oracle[{name}] n={p} kv {cache}: argmax={} (ref={}) kl_top64={:.3e}",
                argmax(last),
                ref_ids[0],
                kl_top64(&ref_ids, &ref_logits, last)
            );
        }
        let mut prompt_agree = 0usize;
        for q in 0..p {
            let a = &all[0][q * VOCAB..(q + 1) * VOCAB];
            let b = &all[1][q * VOCAB..(q + 1) * VOCAB];
            prompt_agree += usize::from(argmax(a) == argmax(b));
            kls.push(kl_full(a, b));
        }
        eprintln!("  all positions f16 top-1 = f32 at {prompt_agree}/{p}");
        agree += prompt_agree;
        positions += p;
    }
    let mut k = kls.clone();
    k.sort_by(f64::total_cmp);
    let mean = k.iter().sum::<f64>() / k.len() as f64;
    eprintln!(
        "summary over {positions} teacher-forced positions: f16 cache agrees with f32 at {agree}/{positions} ({:.2}%) \
         KL(f32 || f16) mean={mean:.3e} median={:.3e} p99={:.3e} max={:.3e}",
        100.0 * agree as f64 / positions as f64,
        k[k.len() / 2],
        k[k.len() * 99 / 100],
        k[k.len() - 1]
    );
}
