//! Sealed memfd weight arena and mmap'd 128-shard PLE table for `Qwen/Qwen4-35B-A3B-FP8`.
//!
//! All GPU-resident text weights (BF16 dense projections, pre-baked F32 norms/convs/ssm_a, and
//! contiguous [256]-packed FP8 E4M3 routed MoE experts + F32 scales) live in one 2 MiB-aligned
//! anonymous memfd locked with `mlock2(MLOCK_ONFAULT)`, sealed with `F_SEAL_FUTURE_WRITE` against
//! resizes or new writable mappings, and registered coarse-grained with HIP.
//! The 20.48 GB PLE n-gram table stays mmap'd read-only from the safetensors shards with
//! `MADV_RANDOM` + per-pass `MADV_WILLNEED`.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::binding::{Binding, RtHostUnregister};
use crate::formats::{bf16_to_f32, expand_ple_fp8_row_f32};
use crate::pass::{MtpWeights, Tensor, Weights};
use crate::ple::{PLE_HEAD_DIM, PLE_HEADS, PLE_SHARDS, PleLayout};
use crate::safetensors::{ShardedSafetensors, TensorDtype};
use crate::spec::{
    EMBD, EXPERTS, GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_HEAD_DIM, GDN_V_HEADS, GDN_VAL_DIM, HC_DIM, HC_LOWRANK,
    IDX_HEAD_DIM, IDX_HEADS, LAYERS, MOE_INTERMEDIATE, ModelConfig, PLE_LAYER_INDEX_0, QSA_HEAD_DIM, QSA_HEADS,
    QSA_KV_HEADS, SHARED_INTERMEDIATE, VOCAB,
};
use crate::stage::{
    WTYPE_BF16, WTYPE_BF16_TILED, WTYPE_F16, WTYPE_F32, WTYPE_FP8_BLOCK128, WTYPE_FP8_TILED, WTYPE_INT8_G128,
};

const PREFIX: &str = "model.language_model.";
const ALIGN: u64 = 4096;
const DATA_ALIGN: u64 = 2 << 20;
const SEALS: libc::c_int = libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_FUTURE_WRITE;

fn round_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// Fast deterministic `spot-sha256:` checkpoint digest over `config.json`, `model.safetensors.index.json`,
/// and head/middle/tail 64 KiB windows of every shard (plus file lengths).
pub fn spot_digest(dir: &Path) -> Result<String, String> {
    let mut sha = Sha256::new();
    sha.update(b"nagaya-qwen4-spot-v1\0");
    for name in ["config.json", "model.safetensors.index.json"] {
        let p = dir.join(name);
        let bytes = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        sha.update(name.as_bytes());
        sha.update((bytes.len() as u64).to_le_bytes());
        sha.update(&bytes);
    }
    let st = ShardedSafetensors::open_dir(dir).map_err(|e| e.to_string())?;
    let win = 65_536u64;
    let mut buf = vec![0u8; win as usize];
    for path in st.shard_paths() {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let size = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("non-UTF-8 shard filename: {}", path.display()))?;
        sha.update(fname.as_bytes());
        sha.update(size.to_le_bytes());
        let offsets = [0u64, size / 2, size.saturating_sub(win)];
        for off in offsets {
            let take = (size.saturating_sub(off)).min(win) as usize;
            if take > 0 {
                file.read_exact_at(&mut buf[..take], off)
                    .map_err(|e| format!("read {}@{off}: {e}", path.display()))?;
                sha.update(&buf[..take]);
            }
        }
    }
    let digest = sha.finalize();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("spot-sha256:{hex}"))
}

#[derive(Clone)]
enum LoadSource {
    /// Raw copy of a whole BF16 tensor.
    Bf16Raw(String),
    /// Slice of rows `[row_start..row_start+rows]` from a BF16 `[total_rows, cols]` tensor.
    Bf16Rows {
        name: String,
        row_start: usize,
        rows: usize,
        cols: usize,
    },
    /// Raw BF16 bytes copied verbatim without 2D shape restriction (1D biases/norms, 5D patch_embed).
    Bf16Bytes(String),
    /// BF16 tensor converted to F32 with `+1.0` baked in (norms).
    Bf16PlusOneF32(String),
    /// BF16 tensor converted to F32 verbatim (conv1d, dt_bias, linear_attn.norm).
    Bf16ToF32(String),
    /// BF16/F32 A_log transformed to `-exp(a_log)` (ssm_a).
    NegExpF32(String),
    /// 256 routed experts packed contiguously (`F8_E4M3`), validated free of NaN codes.
    PackedFp8Experts {
        prefix: String,
        proj: &'static str,
        rows: usize,
        cols: usize,
    },
    /// 256 routed expert scales packed contiguously (`F32`), validated finite.
    PackedFp8Scales {
        prefix: String,
        proj: &'static str,
        s_rows: usize,
        s_cols: usize,
    },
    /// `[rows, cols]` BF16 tensor quantized at load to row-major E4M3 codes with one scale per `[128, 128]` block
    /// (`formats::quantize_bf16_rows128_e4m3`). It stays `FP8_BLOCK128` with `fast_mm` (see `fast_mm_kind`).
    Bf16E4m3Codes { name: String, rows: usize, cols: usize },
    /// The `[rows / 128, cols / 128]` f32 scales that go with `Bf16E4m3Codes` of the same tensor.
    Bf16E4m3Scales { name: String, rows: usize, cols: usize },
    /// `[rows, cols]` BF16 tensor quantized at load to row-major int8 codes with one f16 scale per row and per 128
    /// columns (`formats::quantize_bf16_int8_g128`, type `INT8_G128`).
    Bf16Int8Codes { name: String, rows: usize, cols: usize },
    /// The `[rows, cols / 128]` f16 scales (type `F16`) that go with `Bf16Int8Codes` of the same tensor.
    Bf16Int8Scales { name: String, rows: usize, cols: usize },
}

/// Storage of `lm_head` (`[248320, 2048]`) in the main weight arena, chosen at open by `QWEN4_HEAD8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadFormat {
    /// BF16 as in the checkpoint (1017 MB). The default.
    Bf16,
    /// `int8 g128` codes quantized at load, with one f16 scale per row and 128 columns (516.5 MB). It moves output
    /// bits, so it is part of the engine identity. MTP drafts read the same copy, so the MTP arena has no E4M3 draft
    /// head.
    Int8G128,
}

/// The two plan entries of the E4M3 draft copy of `lm_head`: row-major codes `codes` (`FP8_BLOCK128`,
/// `[2048, 248320]`, 508.6 MB) and the `[16, 1940]` f32 block scales `scales`.
fn e4m3_head_entries(codes: &str, scales: &str) -> [EntryPlan; 2] {
    let (vocab, embd) = (u64::from(VOCAB), u64::from(EMBD));
    let (rows, cols) = (VOCAB as usize, EMBD as usize);
    let name = "lm_head.weight".to_owned();
    [
        EntryPlan {
            name: codes.to_owned(),
            kind: WTYPE_FP8_BLOCK128,
            ne: [embd, vocab, 1],
            row_bytes: embd,
            bytes: vocab * embd,
            offset: 0,
            src: LoadSource::Bf16E4m3Codes {
                name: name.clone(),
                rows,
                cols,
            },
        },
        EntryPlan {
            name: scales.to_owned(),
            kind: WTYPE_F32,
            ne: [embd / 128, vocab / 128, 1],
            row_bytes: embd / 128 * 4,
            bytes: vocab / 128 * (embd / 128) * 4,
            offset: 0,
            src: LoadSource::Bf16E4m3Scales { name, rows, cols },
        },
    ]
}

/// The two plan entries of an `int8 g128` copy of `lm_head` (`[248320, 2048]`): row-major codes `codes`
/// (`INT8_G128`, 508.6 MB) and their f16 scales `scales` (`F16`, `[248320, 16]`, 7.9 MB). The scales are a stream of
/// their own: the code rows stay 2048-byte aligned, and the 16 rows of one matmul item read 512 B of scales in one run.
fn int8_head_entries(codes: &str, scales: &str) -> [EntryPlan; 2] {
    let (vocab, embd) = (u64::from(VOCAB), u64::from(EMBD));
    let (rows, cols) = (VOCAB as usize, EMBD as usize);
    let name = "lm_head.weight".to_owned();
    [
        EntryPlan {
            name: codes.to_owned(),
            kind: WTYPE_INT8_G128,
            ne: [embd, vocab, 1],
            row_bytes: embd,
            bytes: vocab * embd,
            offset: 0,
            src: LoadSource::Bf16Int8Codes {
                name: name.clone(),
                rows,
                cols,
            },
        },
        EntryPlan {
            name: scales.to_owned(),
            kind: WTYPE_F16,
            ne: [embd / 128, vocab, 1],
            row_bytes: embd / 128 * 2,
            bytes: vocab * (embd / 128) * 2,
            offset: 0,
            src: LoadSource::Bf16Int8Scales { name, rows, cols },
        },
    ]
}

struct EntryPlan {
    name: String,
    kind: u32,
    ne: [u64; 3],
    row_bytes: u64,
    bytes: u64,
    offset: u64,
    src: LoadSource,
}

fn build_plan(head: HeadFormat) -> (Vec<EntryPlan>, u64) {
    let mut entries = Vec::with_capacity(1024);
    let mut push = |name: String, kind: u32, ne: [u64; 3], row_bytes: u64, bytes: u64, src: LoadSource| {
        entries.push(EntryPlan {
            name,
            kind,
            ne,
            row_bytes,
            bytes,
            offset: 0,
            src,
        });
    };

    let bf16 = |rows: u64, cols: u64| (WTYPE_BF16, [cols, rows, 1], cols * 2, rows * cols * 2);
    let f32v = |len: u64| (WTYPE_F32, [len, 1, 1], len * 4, len * 4);

    // Global tensors.
    let (k, ne, rb, b) = bf16(u64::from(VOCAB), u64::from(EMBD));
    push(
        "tok_embd".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{PREFIX}embed_tokens.weight")),
    );
    let (k, ne, rb, b) = f32v(u64::from(HC_DIM));
    push(
        "out_hc_norm".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32(format!("{PREFIX}hyper_connection_mixer.hc_norm.weight")),
    );
    let (k, ne, rb, b) = bf16(u64::from(HC_LOWRANK), u64::from(HC_DIM));
    push(
        "out_hc_down".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{PREFIX}hyper_connection_mixer.input_mix_weight_down.weight")),
    );
    let (k, ne, rb, b) = bf16(u64::from(HC_DIM), u64::from(HC_LOWRANK));
    push(
        "out_hc_up".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{PREFIX}hyper_connection_mixer.input_mix_weight_up.weight")),
    );
    match head {
        HeadFormat::Bf16 => {
            let (k, ne, rb, b) = bf16(u64::from(VOCAB), u64::from(EMBD));
            push(
                "output".to_owned(),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw("lm_head.weight".to_owned()),
            );
        }
        HeadFormat::Int8G128 => {
            for e in int8_head_entries("output", "output_s") {
                push(e.name, e.kind, e.ne, e.row_bytes, e.bytes, e.src);
            }
        }
    }

    for il in 0..LAYERS {
        let lp = format!("{PREFIX}layers.{il}.");
        let bk = format!("blk.{il}.");

        // Hyper-connections (attn = 0, mlp = 1).
        for (idx, side) in ["attn_hyper_connection", "mlp_hyper_connection"].iter().enumerate() {
            let (k, ne, rb, b) = f32v(u64::from(HC_DIM));
            push(
                format!("{bk}hc_norm{idx}"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16PlusOneF32(format!("{lp}{side}.hc_norm.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(HC_LOWRANK), u64::from(HC_DIM));
            push(
                format!("{bk}hc_down{idx}"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}{side}.input_mix_weight_down.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(HC_DIM), u64::from(HC_LOWRANK));
            push(
                format!("{bk}hc_up{idx}"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}{side}.input_mix_weight_up.weight")),
            );
            let (k, ne, rb, b) = bf16(4, u64::from(HC_DIM));
            push(
                format!("{bk}hc_inject{idx}"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}{side}.block_inject_weight.weight")),
            );
        }

        // PLE (layer 1 only).
        if il == PLE_LAYER_INDEX_0 {
            let (k, ne, rb, b) = bf16(u64::from(HC_DIM), u64::from(EMBD));
            push(
                format!("{bk}ple_key"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}ple.key_proj.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(EMBD), u64::from(EMBD));
            push(
                format!("{bk}ple_value"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}ple.value_proj.weight")),
            );
            for (role, src) in [
                ("ple_norm_key", "ple.norm_key.weight"),
                ("ple_norm_query", "ple.norm_query.weight"),
                ("ple_norm_conv", "ple.norm_conv.weight"),
            ] {
                let (k, ne, rb, b) = f32v(u64::from(HC_DIM));
                push(
                    format!("{bk}{role}"),
                    k,
                    ne,
                    rb,
                    b,
                    LoadSource::Bf16PlusOneF32(format!("{lp}{src}")),
                );
            }
            let (k, ne, rb, b) = f32v(u64::from(HC_DIM) * 4);
            push(
                format!("{bk}ple_conv1d"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16ToF32(format!("{lp}ple.conv1d.weight")),
            );
        }

        // Attention or GDN.
        if il % 4 == 3 {
            let q_rows = u64::from(QSA_HEADS) * 2 * u64::from(QSA_HEAD_DIM);
            let kv_rows = u64::from(QSA_KV_HEADS) * u64::from(QSA_HEAD_DIM);
            let o_cols = u64::from(QSA_HEADS) * u64::from(QSA_HEAD_DIM);
            let (k, ne, rb, b) = bf16(q_rows, u64::from(EMBD));
            push(
                format!("{bk}q"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}self_attn.q_proj.weight")),
            );
            let (k, ne, rb, b) = bf16(kv_rows, u64::from(EMBD));
            push(
                format!("{bk}k"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}self_attn.k_proj.weight")),
            );
            let (k, ne, rb, b) = bf16(kv_rows, u64::from(EMBD));
            push(
                format!("{bk}v"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}self_attn.v_proj.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(EMBD), o_cols);
            push(
                format!("{bk}o"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}self_attn.o_proj.weight")),
            );
            let (k, ne, rb, b) = f32v(u64::from(QSA_HEAD_DIM));
            push(
                format!("{bk}q_norm"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.q_norm.weight")),
            );
            let (k, ne, rb, b) = f32v(u64::from(QSA_HEAD_DIM));
            push(
                format!("{bk}k_norm"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.k_norm.weight")),
            );
            // index_qk_proj is [640, 2048] BF16: rows 0..512 = idx_q, rows 512..640 = idx_k.
            let iq_rows = u64::from(IDX_HEADS) * u64::from(IDX_HEAD_DIM);
            let ik_rows = u64::from(IDX_HEAD_DIM);
            let qk_name = format!("{lp}self_attn.indexer.index_qk_proj.weight");
            let (k, ne, rb, b) = bf16(iq_rows, u64::from(EMBD));
            push(
                format!("{bk}idx_q"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Rows {
                    name: qk_name.clone(),
                    row_start: 0,
                    rows: iq_rows as usize,
                    cols: EMBD as usize,
                },
            );
            let (k, ne, rb, b) = bf16(ik_rows, u64::from(EMBD));
            push(
                format!("{bk}idx_k"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Rows {
                    name: qk_name,
                    row_start: iq_rows as usize,
                    rows: ik_rows as usize,
                    cols: EMBD as usize,
                },
            );
            let (k, ne, rb, b) = f32v(u64::from(IDX_HEAD_DIM));
            push(
                format!("{bk}idx_q_norm"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.indexer.q_layernorm.weight")),
            );
            let (k, ne, rb, b) = f32v(u64::from(IDX_HEAD_DIM));
            push(
                format!("{bk}idx_k_norm"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.indexer.k_layernorm.weight")),
            );
        } else {
            let (k, ne, rb, b) = bf16(u64::from(GDN_CONV_DIM), u64::from(EMBD));
            push(
                format!("{bk}qkv"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}linear_attn.in_proj_qkv.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(GDN_VAL_DIM), u64::from(EMBD));
            push(
                format!("{bk}zgate"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}linear_attn.in_proj_z.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(GDN_V_HEADS), u64::from(EMBD));
            push(
                format!("{bk}alpha"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}linear_attn.in_proj_a.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(GDN_V_HEADS), u64::from(EMBD));
            push(
                format!("{bk}beta"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}linear_attn.in_proj_b.weight")),
            );
            let (k, ne, rb, b) = f32v(u64::from(GDN_V_HEADS));
            push(
                format!("{bk}ssm_a"),
                k,
                ne,
                rb,
                b,
                LoadSource::NegExpF32(format!("{lp}linear_attn.A_log")),
            );
            let (k, ne, rb, b) = f32v(u64::from(GDN_V_HEADS));
            push(
                format!("{bk}dt_bias"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16ToF32(format!("{lp}linear_attn.dt_bias")),
            );
            let (k, ne, rb, b) = f32v(u64::from(GDN_CONV_DIM) * u64::from(GDN_CONV_KERNEL));
            push(
                format!("{bk}conv1d"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16ToF32(format!("{lp}linear_attn.conv1d.weight")),
            );
            // linear_attn.norm.weight is plain BF16 (NO +1!).
            let (k, ne, rb, b) = f32v(u64::from(GDN_HEAD_DIM));
            push(
                format!("{bk}ssm_norm"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16ToF32(format!("{lp}linear_attn.norm.weight")),
            );
            let (k, ne, rb, b) = bf16(u64::from(EMBD), u64::from(GDN_VAL_DIM));
            push(
                format!("{bk}ssm_out"),
                k,
                ne,
                rb,
                b,
                LoadSource::Bf16Raw(format!("{lp}linear_attn.out_proj.weight")),
            );
        }

        // MoE router + shared expert + packed FP8 routed experts.
        let (k, ne, rb, b) = bf16(u64::from(EXPERTS), u64::from(EMBD));
        push(
            format!("{bk}gate_inp"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}mlp.gate.weight")),
        );
        let (k, ne, rb, b) = bf16(1, u64::from(EMBD));
        push(
            format!("{bk}gate_inp_shexp"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert_gate.weight")),
        );
        let (k, ne, rb, b) = bf16(u64::from(SHARED_INTERMEDIATE), u64::from(EMBD));
        push(
            format!("{bk}gate_shexp"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert.gate_proj.weight")),
        );
        let (k, ne, rb, b) = bf16(u64::from(SHARED_INTERMEDIATE), u64::from(EMBD));
        push(
            format!("{bk}up_shexp"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert.up_proj.weight")),
        );
        let (k, ne, rb, b) = bf16(u64::from(EMBD), u64::from(SHARED_INTERMEDIATE));
        push(
            format!("{bk}down_shexp"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert.down_proj.weight")),
        );

        let exp = u64::from(EXPERTS);
        let ff = u64::from(MOE_INTERMEDIATE);
        let embd = u64::from(EMBD);
        for (role, proj, rows, cols) in [
            ("gate_exps", "gate_proj", ff, embd),
            ("up_exps", "up_proj", ff, embd),
            ("down_exps", "down_proj", embd, ff),
        ] {
            push(
                format!("{bk}{role}"),
                WTYPE_FP8_BLOCK128,
                [cols, rows, exp],
                cols,
                exp * rows * cols,
                LoadSource::PackedFp8Experts {
                    prefix: lp.clone(),
                    proj,
                    rows: rows as usize,
                    cols: cols as usize,
                },
            );
            let sr = rows / 128;
            let sc = cols / 128;
            push(
                format!("{bk}{role}_s"),
                WTYPE_F32,
                [sc, sr, exp],
                sc * 4,
                exp * sr * sc * 4,
                LoadSource::PackedFp8Scales {
                    prefix: lp.clone(),
                    proj,
                    s_rows: sr as usize,
                    s_cols: sc as usize,
                },
            );
        }
    }

    let mut offset = DATA_ALIGN;
    for e in &mut entries {
        e.offset = offset;
        offset = round_up(offset + e.bytes, ALIGN);
    }
    (entries, offset)
}

/// Deterministic byte size of the sealed Qwen4 weight arena with `lm_head` stored as `head` (no I/O or GPU).
pub fn planned_arena_bytes(head: HeadFormat) -> u64 {
    build_plan(head).1
}

fn build_vision_plan() -> (Vec<EntryPlan>, u64) {
    use crate::vision::{VIS_DEPTH, VIS_DIM, VIS_MERGER_DIM, VIS_MLP, VIS_OUT_DIM, VIS_PATCH_DIM, VIS_POS_ENTRIES};
    let mut entries = Vec::with_capacity(340);
    let mut push_bf16 = |key: String, src_name: String, elems: usize| {
        let bytes = (elems * 2) as u64;
        entries.push(EntryPlan {
            name: key,
            kind: WTYPE_BF16,
            ne: [elems as u64, 1, 1],
            row_bytes: bytes,
            bytes,
            offset: 0,
            src: LoadSource::Bf16Bytes(src_name),
        });
    };
    push_bf16(
        "patch_w".to_owned(),
        "model.visual.patch_embed.proj.weight".to_owned(),
        VIS_DIM * VIS_PATCH_DIM,
    );
    push_bf16(
        "patch_b".to_owned(),
        "model.visual.patch_embed.proj.bias".to_owned(),
        VIS_DIM,
    );
    push_bf16(
        "pos_embed".to_owned(),
        "model.visual.pos_embed.weight".to_owned(),
        VIS_POS_ENTRIES * VIS_DIM,
    );
    for l in 0..VIS_DEPTH {
        let lp = format!("model.visual.blocks.{l}.");
        for (short, suffix, elems) in [
            ("norm1_w", "norm1.weight", VIS_DIM),
            ("norm1_b", "norm1.bias", VIS_DIM),
            ("qkv_w", "attn.qkv.weight", 3 * VIS_DIM * VIS_DIM),
            ("qkv_b", "attn.qkv.bias", 3 * VIS_DIM),
            ("proj_w", "attn.proj.weight", VIS_DIM * VIS_DIM),
            ("proj_b", "attn.proj.bias", VIS_DIM),
            ("norm2_w", "norm2.weight", VIS_DIM),
            ("norm2_b", "norm2.bias", VIS_DIM),
            ("fc1_w", "mlp.linear_fc1.weight", VIS_MLP * VIS_DIM),
            ("fc1_b", "mlp.linear_fc1.bias", VIS_MLP),
            ("fc2_w", "mlp.linear_fc2.weight", VIS_DIM * VIS_MLP),
            ("fc2_b", "mlp.linear_fc2.bias", VIS_DIM),
        ] {
            push_bf16(format!("b{l}.{short}"), format!("{lp}{suffix}"), elems);
        }
    }
    push_bf16(
        "merger_norm_w".to_owned(),
        "model.visual.merger.norm.weight".to_owned(),
        VIS_DIM,
    );
    push_bf16(
        "merger_norm_b".to_owned(),
        "model.visual.merger.norm.bias".to_owned(),
        VIS_DIM,
    );
    push_bf16(
        "merger_fc1_w".to_owned(),
        "model.visual.merger.linear_fc1.weight".to_owned(),
        VIS_MERGER_DIM * VIS_MERGER_DIM,
    );
    push_bf16(
        "merger_fc1_b".to_owned(),
        "model.visual.merger.linear_fc1.bias".to_owned(),
        VIS_MERGER_DIM,
    );
    push_bf16(
        "merger_fc2_w".to_owned(),
        "model.visual.merger.linear_fc2.weight".to_owned(),
        VIS_OUT_DIM * VIS_MERGER_DIM,
    );
    push_bf16(
        "merger_fc2_b".to_owned(),
        "model.visual.merger.linear_fc2.bias".to_owned(),
        VIS_OUT_DIM,
    );

    let mut offset = DATA_ALIGN;
    for e in &mut entries {
        e.offset = offset;
        offset = round_up(offset + e.bytes, ALIGN);
    }
    (entries, offset)
}

/// Deterministic byte size of the sealed Qwen4 vision weight arena (`model.visual.*`, ~0.83 GiB).
pub fn planned_vision_arena_bytes() -> u64 {
    build_vision_plan().1
}

fn build_mtp_plan(head: HeadFormat) -> (Vec<EntryPlan>, u64) {
    let mut entries = Vec::with_capacity(64);
    let mut push = |name: String, kind: u32, ne: [u64; 3], row_bytes: u64, bytes: u64, src: LoadSource| {
        entries.push(EntryPlan {
            name,
            kind,
            ne,
            row_bytes,
            bytes,
            offset: 0,
            src,
        });
    };

    let bf16 = |rows: u64, cols: u64| (WTYPE_BF16, [cols, rows, 1], cols * 2, rows * cols * 2);
    let f32v = |len: u64| (WTYPE_F32, [len, 1, 1], len * 4, len * 4);

    // Pre-FC norms (+1 convention) and projections.
    let (k, ne, rb, b) = f32v(u64::from(EMBD));
    push(
        "pre_fc_norm_embedding".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32("mtp.pre_fc_norm_embedding.weight".to_owned()),
    );
    let (k, ne, rb, b) = f32v(u64::from(HC_DIM));
    push(
        "pre_fc_norm_hidden".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32("mtp.pre_fc_norm_hidden.weight".to_owned()),
    );
    let (k, ne, rb, b) = bf16(u64::from(EMBD), u64::from(EMBD));
    push(
        "fc_embedding".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw("mtp.fc_embedding.weight".to_owned()),
    );
    let (k, ne, rb, b) = bf16(u64::from(EMBD), u64::from(EMBD));
    push(
        "fc_hidden".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw("mtp.fc_hidden.weight".to_owned()),
    );

    // Output hyper-connection mixer.
    let (k, ne, rb, b) = f32v(u64::from(HC_DIM));
    push(
        "out_hc_norm".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32("mtp.hyper_connection_mixer.hc_norm.weight".to_owned()),
    );
    let (k, ne, rb, b) = bf16(u64::from(HC_LOWRANK), u64::from(HC_DIM));
    push(
        "out_hc_down".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw("mtp.hyper_connection_mixer.input_mix_weight_down.weight".to_owned()),
    );
    let (k, ne, rb, b) = bf16(u64::from(HC_DIM), u64::from(HC_LOWRANK));
    push(
        "out_hc_up".to_owned(),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw("mtp.hyper_connection_mixer.input_mix_weight_up.weight".to_owned()),
    );

    // Single MTP full-attention (QSA) + HC + FP8 MoE layer (`mtp.layers.0.`).
    let lp = "mtp.layers.0.";
    let bk = "mtp.0.";
    for (idx, side) in ["attn_hyper_connection", "mlp_hyper_connection"].iter().enumerate() {
        let (k, ne, rb, b) = f32v(u64::from(HC_DIM));
        push(
            format!("{bk}hc_norm{idx}"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16PlusOneF32(format!("{lp}{side}.hc_norm.weight")),
        );
        let (k, ne, rb, b) = bf16(u64::from(HC_LOWRANK), u64::from(HC_DIM));
        push(
            format!("{bk}hc_down{idx}"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}{side}.input_mix_weight_down.weight")),
        );
        let (k, ne, rb, b) = bf16(u64::from(HC_DIM), u64::from(HC_LOWRANK));
        push(
            format!("{bk}hc_up{idx}"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}{side}.input_mix_weight_up.weight")),
        );
        let (k, ne, rb, b) = bf16(4, u64::from(HC_DIM));
        push(
            format!("{bk}hc_inject{idx}"),
            k,
            ne,
            rb,
            b,
            LoadSource::Bf16Raw(format!("{lp}{side}.block_inject_weight.weight")),
        );
    }

    let q_rows = u64::from(QSA_HEADS) * 2 * u64::from(QSA_HEAD_DIM);
    let kv_rows = u64::from(QSA_KV_HEADS) * u64::from(QSA_HEAD_DIM);
    let o_cols = u64::from(QSA_HEADS) * u64::from(QSA_HEAD_DIM);
    let (k, ne, rb, b) = bf16(q_rows, u64::from(EMBD));
    push(
        format!("{bk}q"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}self_attn.q_proj.weight")),
    );
    let (k, ne, rb, b) = bf16(kv_rows, u64::from(EMBD));
    push(
        format!("{bk}k"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}self_attn.k_proj.weight")),
    );
    let (k, ne, rb, b) = bf16(kv_rows, u64::from(EMBD));
    push(
        format!("{bk}v"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}self_attn.v_proj.weight")),
    );
    let (k, ne, rb, b) = bf16(u64::from(EMBD), o_cols);
    push(
        format!("{bk}o"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}self_attn.o_proj.weight")),
    );
    let (k, ne, rb, b) = f32v(u64::from(QSA_HEAD_DIM));
    push(
        format!("{bk}q_norm"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.q_norm.weight")),
    );
    let (k, ne, rb, b) = f32v(u64::from(QSA_HEAD_DIM));
    push(
        format!("{bk}k_norm"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.k_norm.weight")),
    );
    let iq_rows = u64::from(IDX_HEADS) * u64::from(IDX_HEAD_DIM);
    let ik_rows = u64::from(IDX_HEAD_DIM);
    let qk_name = format!("{lp}self_attn.indexer.index_qk_proj.weight");
    let (k, ne, rb, b) = bf16(iq_rows, u64::from(EMBD));
    push(
        format!("{bk}idx_q"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Rows {
            name: qk_name.clone(),
            row_start: 0,
            rows: iq_rows as usize,
            cols: EMBD as usize,
        },
    );
    let (k, ne, rb, b) = bf16(ik_rows, u64::from(EMBD));
    push(
        format!("{bk}idx_k"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Rows {
            name: qk_name,
            row_start: iq_rows as usize,
            rows: ik_rows as usize,
            cols: EMBD as usize,
        },
    );
    let (k, ne, rb, b) = f32v(u64::from(IDX_HEAD_DIM));
    push(
        format!("{bk}idx_q_norm"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.indexer.q_layernorm.weight")),
    );
    let (k, ne, rb, b) = f32v(u64::from(IDX_HEAD_DIM));
    push(
        format!("{bk}idx_k_norm"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16PlusOneF32(format!("{lp}self_attn.indexer.k_layernorm.weight")),
    );

    // MoE router + shared expert + 256 packed FP8 routed experts.
    let (k, ne, rb, b) = bf16(u64::from(EXPERTS), u64::from(EMBD));
    push(
        format!("{bk}gate_inp"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}mlp.gate.weight")),
    );
    let (k, ne, rb, b) = bf16(1, u64::from(EMBD));
    push(
        format!("{bk}gate_inp_shexp"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert_gate.weight")),
    );
    let (k, ne, rb, b) = bf16(u64::from(SHARED_INTERMEDIATE), u64::from(EMBD));
    push(
        format!("{bk}gate_shexp"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert.gate_proj.weight")),
    );
    let (k, ne, rb, b) = bf16(u64::from(SHARED_INTERMEDIATE), u64::from(EMBD));
    push(
        format!("{bk}up_shexp"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert.up_proj.weight")),
    );
    let (k, ne, rb, b) = bf16(u64::from(EMBD), u64::from(SHARED_INTERMEDIATE));
    push(
        format!("{bk}down_shexp"),
        k,
        ne,
        rb,
        b,
        LoadSource::Bf16Raw(format!("{lp}mlp.shared_expert.down_proj.weight")),
    );
    let exp = u64::from(EXPERTS);
    let ff = u64::from(MOE_INTERMEDIATE);
    let embd = u64::from(EMBD);
    for (role, proj, rows, cols) in [
        ("gate_exps", "gate_proj", ff, embd),
        ("up_exps", "up_proj", ff, embd),
        ("down_exps", "down_proj", embd, ff),
    ] {
        push(
            format!("{bk}{role}"),
            WTYPE_FP8_BLOCK128,
            [cols, rows, exp],
            cols,
            exp * rows * cols,
            LoadSource::PackedFp8Experts {
                prefix: lp.to_owned(),
                proj,
                rows: rows as usize,
                cols: cols as usize,
            },
        );
        let sr = rows / 128;
        let sc = cols / 128;
        push(
            format!("{bk}{role}_s"),
            WTYPE_F32,
            [sc, sr, exp],
            sc * 4,
            exp * sr * sc * 4,
            LoadSource::PackedFp8Scales {
                prefix: lp.to_owned(),
                proj,
                s_rows: sr as usize,
                s_cols: sc as usize,
            },
        );
    }

    // 8-bit copy of the shared `lm_head` for draft logits only (E4M3, one f32 scale per [128, 128] block).
    // A draft step reads 0.51 GB instead of the 1.02 GB BF16 head. Verify passes keep the BF16 head, so drafts are
    // only proposals and no output bit moves (`rows_exact`). When the main head is already 8-bit
    // (`HeadFormat::Int8G128`), drafts read that copy and this arena holds no second one. The draft copy stays E4M3:
    // an int8 g128 draft head made the draft step 1% slower with the same acceptance (2026-12-14).
    if head == HeadFormat::Bf16 {
        for e in e4m3_head_entries("draft_head", "draft_head_s") {
            push(e.name, e.kind, e.ne, e.row_bytes, e.bytes, e.src);
        }
    }

    let mut offset = DATA_ALIGN;
    for e in &mut entries {
        e.offset = offset;
        offset = round_up(offset + e.bytes, ALIGN);
    }
    (entries, offset)
}

/// Deterministic byte size of the sealed Qwen4 MTP weight arena when the main `lm_head` is stored as `head`, no I/O
/// or GPU: ~1.42 GB with the BF16 head (the arena holds the E4M3 draft head), ~0.91 GB with the int8 head (drafts
/// share it).
pub fn planned_mtp_arena_bytes(head: HeadFormat) -> u64 {
    build_mtp_plan(head).1
}

/// Sealed anonymous memfd holding all GPU-resident weights, registered coarse-grained with HIP.
pub(crate) struct Arena {
    pub ptr: *mut u8,
    pub bytes: u64,
    fd: libc::c_int,
    unregister: Option<RtHostUnregister>,
}

impl Drop for Arena {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(unregister) = self.unregister {
                unsafe { unregister(self.ptr.cast()) };
            }
            let code = unsafe { libc::munmap(self.ptr.cast(), self.bytes as usize) };
            if code != 0 {
                eprintln!(
                    "qwen4 arena: munmap({} B) failed during drop: {}",
                    self.bytes,
                    std::io::Error::last_os_error()
                );
            }
        }
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
        }
    }
}

struct ShardMap {
    ptr: *const u8,
    len: usize,
    _file: File,
}

unsafe impl Send for ShardMap {}
unsafe impl Sync for ShardMap {}

impl Drop for ShardMap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { libc::munmap(self.ptr as *mut c_void, self.len) };
        }
    }
}

/// Read-only mmap of the safetensors shards holding the 128 FP8 PLE n-gram shards (20.48 GB).
pub(crate) struct PleMmap {
    maps: Vec<ShardMap>,
    /// For each of the 128 PLE shards: `(map_idx, byte_offset_in_map)`.
    shards: Vec<(usize, usize)>,
    layout: PleLayout,
    scale_bf16: u16,
}

impl PleMmap {
    pub(crate) fn open(st: &ShardedSafetensors) -> Result<Self, String> {
        let layout = PleLayout::qwen4_35b_a3b();
        let scale_name = format!("{PREFIX}layers.{PLE_LAYER_INDEX_0}.ple.ple_embedding.ngram_embedding.weight_scale");
        let scale_info = st.get(&scale_name).ok_or_else(|| format!("missing {scale_name}"))?;
        if scale_info.dtype != TensorDtype::Bf16 || scale_info.n_bytes() != 2 {
            return Err(format!(
                "{scale_name}: expected scalar BF16, got {:?} {:?}",
                scale_info.dtype, scale_info.shape
            ));
        }
        let mut scale_raw = [0u8; 2];
        st.read_tensor_into(&scale_name, &mut scale_raw)
            .map_err(|e| e.to_string())?;
        let scale_bf16 = u16::from_le_bytes(scale_raw);

        let mut shard_to_map: HashMap<usize, usize> = HashMap::new();
        let mut maps: Vec<ShardMap> = Vec::new();
        let mut shards: Vec<(usize, usize)> = Vec::with_capacity(PLE_SHARDS);

        for s in 0..PLE_SHARDS {
            let name = format!("{PREFIX}layers.{PLE_LAYER_INDEX_0}.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
            let info = st.get(&name).ok_or_else(|| format!("missing PLE shard {name}"))?;
            if info.dtype != TensorDtype::F8E4M3 || info.shape != [layout.shard_rows as usize, PLE_HEAD_DIM] {
                return Err(format!(
                    "{name}: expected F8E4M3 [{}, {PLE_HEAD_DIM}], got {:?} {:?}",
                    layout.shard_rows, info.dtype, info.shape
                ));
            }
            let map_idx = if let Some(&idx) = shard_to_map.get(&info.shard) {
                idx
            } else {
                let path = &st.shard_paths()[info.shard];
                let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
                let len = file
                    .metadata()
                    .map_err(|e| format!("stat {}: {e}", path.display()))?
                    .len() as usize;
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
                        libc::PROT_READ,
                        libc::MAP_SHARED,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if ptr == libc::MAP_FAILED {
                    return Err(format!("mmap {}: {}", path.display(), std::io::Error::last_os_error()));
                }
                unsafe {
                    libc::madvise(ptr, len, libc::MADV_RANDOM);
                }
                let idx = maps.len();
                maps.push(ShardMap {
                    ptr: ptr as *const u8,
                    len,
                    _file: file,
                });
                shard_to_map.insert(info.shard, idx);
                idx
            };
            shards.push((map_idx, info.start as usize));
        }

        Ok(Self {
            maps,
            shards,
            layout,
            scale_bf16,
        })
    }

    /// Gather and dequantize `[tokens.len(), 2048]` PLE n-gram rows into `out`.
    pub(crate) fn gather(&self, hist: [i32; 2], tokens: &[i32], out: &mut [f32]) -> Result<(), String> {
        let embd = PLE_HEADS * PLE_HEAD_DIM;
        assert_eq!(out.len(), tokens.len() * embd);
        let hist_u32 = [hist[0] as u32, hist[1] as u32];
        let toks_u32: Vec<u32> = tokens.iter().map(|&id| id as u32).collect();
        let row_ids = self.layout.row_ids(hist_u32, &toks_u32);

        // Issue MADV_WILLNEED hints for the touched pages before copying.
        let page = 4096usize;
        for &rid in &row_ids {
            let (s, row) = self
                .layout
                .shard_location(rid)
                .ok_or_else(|| format!("PLE row id {rid} out of range"))?;
            let (map_idx, base) = self.shards[s];
            let byte_off = base + (row as usize) * PLE_HEAD_DIM;
            let page_off = byte_off & !(page - 1);
            let adv_len = ((byte_off - page_off) + PLE_HEAD_DIM).min(self.maps[map_idx].len - page_off);
            unsafe {
                libc::madvise(
                    self.maps[map_idx].ptr.add(page_off) as *mut c_void,
                    adv_len,
                    libc::MADV_WILLNEED,
                );
            }
        }

        for (t, chunk) in out.chunks_exact_mut(embd).enumerate() {
            for h in 0..PLE_HEADS {
                let rid = row_ids[t * PLE_HEADS + h];
                let (s, row) = self
                    .layout
                    .shard_location(rid)
                    .ok_or_else(|| format!("PLE row id {rid} out of range"))?;
                let (map_idx, base) = self.shards[s];
                let byte_off = base + (row as usize) * PLE_HEAD_DIM;
                let codes = unsafe { std::slice::from_raw_parts(self.maps[map_idx].ptr.add(byte_off), PLE_HEAD_DIM) };
                expand_ple_fp8_row_f32(
                    codes,
                    self.scale_bf16,
                    &mut chunk[h * PLE_HEAD_DIM..(h + 1) * PLE_HEAD_DIM],
                )
                .map_err(|e| format!("PLE gather tok {t} head {h}: {e}"))?;
            }
        }
        Ok(())
    }
}

/// Validate `config.json` + shard headers, fill the sealed memfd arena in parallel, register it
/// Re-layout one 16-row group (`16 x cols` BF16 = `16 * cols * 2` bytes) into read-once 1024-byte tiles:
/// tile `u` holds `[32 x uint4 (w0)] [32 x uint4 (w1)]` where `lane = h * 16 + r` reads `src[r, u*64 + h*32 .. +32]`.
/// Seen as four 256-byte `[16 rows x 16 B]` blocks, the tile holds K 0..7, K 16..23, K 8..15, K 24..31 of each row
/// (the WMMA reader in `mm.h` loads these blocks into both wave halves).
pub(crate) fn tile_bf16_group16(src_group: &[u8], dst_group: &mut [u8], cols: usize) {
    debug_assert_eq!(cols % 32, 0);
    let row_bytes = cols * 2;
    debug_assert_eq!(src_group.len(), 16 * row_bytes);
    debug_assert_eq!(dst_group.len(), 16 * row_bytes);
    let units = cols / 32;
    for u in 0..units {
        let tile = &mut dst_group[u * 1024..(u + 1) * 1024];
        for lane in 0..32usize {
            let r = lane & 15;
            let h = lane >> 4;
            let s = r * row_bytes + u * 64 + h * 32;
            tile[lane * 16..lane * 16 + 16].copy_from_slice(&src_group[s..s + 16]);
            tile[512 + lane * 16..512 + lane * 16 + 16].copy_from_slice(&src_group[s + 16..s + 32]);
        }
    }
}

/// Re-layout a row-major `[rows, cols]` FP8 matrix into read-once 512-byte 16-row x 32-K tiles:
/// tile `(g, u)` holds `[32 x uint4]` where `lane = h * 16 + r` reads `src[g*16 + r, u*32 + h*16 .. +16]`.
pub(crate) fn tile_fp8_16x32(src: &[u8], dst: &mut [u8], rows: usize, cols: usize) {
    debug_assert_eq!(rows % 16, 0);
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);
    let groups = rows / 16;
    let units = cols / 32;
    for g in 0..groups {
        for u in 0..units {
            let tile = &mut dst[(g * units + u) * 512..(g * units + u + 1) * 512];
            for lane in 0..32usize {
                let r = lane & 15;
                let h = lane >> 4;
                let s = (g * 16 + r) * cols + u * 32 + h * 16;
                tile[lane * 16..lane * 16 + 16].copy_from_slice(&src[s..s + 16]);
            }
        }
    }
}

/// Weight type of a plan entry when `fast_mm` is on: large BF16 matrices take 16-row tiles and the routed expert
/// FP8 matrices take 16x32 tiles. The E4M3 draft head stays row-major `FP8_BLOCK128`: its `t = 1` matmul runs on
/// the exact `op_mm` FP8 K=2048 path, which read 237 GB/s against 202 GB/s for the tiled expert WMMA item
/// (`QWEN4_PROFILE=1`, 2026-12-13). Other types (the int8 head among them) keep their layout.
fn fast_mm_kind(e: &EntryPlan) -> u32 {
    if e.kind == WTYPE_BF16 && should_tile_bf16(&e.name, e.ne[1], e.ne[0]) {
        WTYPE_BF16_TILED
    } else if e.kind == WTYPE_FP8_BLOCK128 && !matches!(e.src, LoadSource::Bf16E4m3Codes { .. }) {
        WTYPE_FP8_TILED
    } else {
        e.kind
    }
}

/// Open the shard of BF16 tensor `name` with shape `[rows, cols]` (`rows % 128 == 0`); return it and the data start.
fn open_bf16_rows128(st: &ShardedSafetensors, name: &str, rows: usize, cols: usize) -> Result<(File, u64), String> {
    let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if info.dtype != TensorDtype::Bf16 || info.shape != [rows, cols] || !rows.is_multiple_of(128) {
        return Err(format!(
            "{name}: expected BF16 [{rows}, {cols}] with rows a multiple of 128 for 8-bit quantization, got {:?} {:?}",
            info.dtype, info.shape
        ));
    }
    let f = File::open(&st.shard_paths()[info.shard]).map_err(|e| format!("open shard for {name}: {e}"))?;
    Ok((f, info.start))
}

fn should_tile_bf16(name: &str, rows: u64, cols: u64) -> bool {
    name != "tok_embd"
        && (rows >= 512 || (rows >= 256 && cols >= 4096))
        && rows.is_multiple_of(16)
        && cols.is_multiple_of(64)
}

/// Build and fill a sealed memfd arena from `entries` and `total_bytes`, returning `(Arena, tensor_map)`.
fn load_entries_into_arena(
    st: &ShardedSafetensors,
    binding: &Binding,
    memfd_name: &str,
    label: &str,
    mut entries: Vec<EntryPlan>,
    total_bytes: u64,
    fast_mm: bool,
) -> Result<(Arena, HashMap<String, Tensor>), String> {
    if fast_mm {
        for e in &mut entries {
            e.kind = fast_mm_kind(e);
        }
    }

    let started = std::time::Instant::now();
    let name = std::ffi::CString::new(memfd_name).unwrap();
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!(
            "memfd_create({memfd_name}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    if unsafe { libc::ftruncate(fd, total_bytes as libc::off_t) } != 0 {
        let err = std::io::Error::last_os_error();
        unsafe { libc::close(fd) };
        return Err(format!("ftruncate({total_bytes}) failed: {err}"));
    }
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total_bytes as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        let err = std::io::Error::last_os_error();
        unsafe { libc::close(fd) };
        return Err(format!("mmap arena ({total_bytes} B) failed: {err}"));
    }
    unsafe {
        libc::madvise(ptr, total_bytes as usize, libc::MADV_HUGEPAGE);
    }
    if unsafe { libc::mlock2(ptr, total_bytes as usize, libc::MLOCK_ONFAULT) } != 0 {
        let err = std::io::Error::last_os_error();
        unsafe {
            libc::munmap(ptr, total_bytes as usize);
            libc::close(fd);
        }
        return Err(format!(
            "mlock2({total_bytes} B) failed: {err} (ensure LimitMEMLOCK=infinity / ulimit -l unlimited)"
        ));
    }
    unsafe { (binding.rt_host_register)(ptr, total_bytes) };
    let base_addr = ptr as usize;

    let fill_res: Result<(), String> = entries.par_iter().try_for_each(|e| {
        let dst =
            unsafe { std::slice::from_raw_parts_mut((base_addr + e.offset as usize) as *mut u8, e.bytes as usize) };
        fill_entry(st, &e.src, e.kind, e.ne, dst)
    });
    if let Err(err) = fill_res {
        unsafe {
            (binding.rt_host_unregister)(ptr);
            libc::munmap(ptr, total_bytes as usize);
            libc::close(fd);
        }
        return Err(err);
    }

    if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, SEALS) } != 0 {
        let err = std::io::Error::last_os_error();
        unsafe {
            (binding.rt_host_unregister)(ptr);
            libc::munmap(ptr, total_bytes as usize);
            libc::close(fd);
        }
        return Err(format!("fcntl(F_ADD_SEALS) failed: {err}"));
    }
    let got_seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
    if got_seals != SEALS {
        unsafe {
            (binding.rt_host_unregister)(ptr);
            libc::munmap(ptr, total_bytes as usize);
            libc::close(fd);
        }
        return Err(format!("arena seals are {got_seals:#x}, expected {SEALS:#x}"));
    }
    eprintln!(
        "qwen4 engine: loaded {:.2} GiB of {label} into sealed arena in {:.1} s",
        total_bytes as f64 / f64::from(1u32 << 30),
        started.elapsed().as_secs_f64()
    );

    let arena = Arena {
        ptr: ptr as *mut u8,
        bytes: total_bytes,
        fd,
        unregister: Some(binding.rt_host_unregister),
    };
    let mut map = HashMap::with_capacity(entries.len());
    for e in &entries {
        map.insert(
            e.name.clone(),
            Tensor {
                kind: e.kind,
                ne: e.ne,
                row_bytes: e.row_bytes,
                d: (base_addr + e.offset as usize) as *const u8,
            },
        );
    }
    Ok((arena, map))
}

/// Validate `config.json` + shard headers, fill the sealed memfd arena in parallel, register it
/// coarse-grained with HIP, and open the mmap'd PLE table.
pub(crate) fn load(
    dir: &Path,
    binding: &Binding,
    fast_mm: bool,
    head: HeadFormat,
) -> Result<(Arena, PleMmap, Weights, u64), String> {
    let cfg_bytes = std::fs::read(dir.join("config.json")).map_err(|e| format!("read config.json: {e}"))?;
    let cfg = ModelConfig::from_json(&cfg_bytes)?;
    if cfg.fp8_block_size != Some([128, 128]) {
        return Err(format!(
            "expected FP8 [128, 128] checkpoint, got {:?}",
            cfg.fp8_block_size
        ));
    }
    let st = ShardedSafetensors::open_dir(dir).map_err(|e| e.to_string())?;
    let ple = PleMmap::open(&st)?;
    let (entries, total_bytes) = build_plan(head);
    let (arena, map) =
        load_entries_into_arena(&st, binding, "qwen4-weights", "weights", entries, total_bytes, fast_mm)?;
    let weights = Weights::new(&map)?;
    Ok((arena, ple, weights, total_bytes))
}

/// Load `mtp.*` weights (~0.91 GB) into their own sealed memfd arena with the same `fast_mm` tiling as main weights.
pub(crate) fn load_mtp(
    dir: &Path,
    binding: &Binding,
    fast_mm: bool,
    head: HeadFormat,
) -> Result<(Arena, MtpWeights, u64), String> {
    let st = ShardedSafetensors::open_dir(dir).map_err(|e| e.to_string())?;
    let (entries, total_bytes) = build_mtp_plan(head);
    let (arena, map) = load_entries_into_arena(
        &st,
        binding,
        "qwen4-mtp-weights",
        "MTP weights",
        entries,
        total_bytes,
        fast_mm,
    )?;
    let weights = MtpWeights::new(&map)?;
    Ok((arena, weights, total_bytes))
}

/// Load `model.visual.*` weights (~0.83 GiB raw BF16) into their own sealed memfd arena.
pub(crate) fn load_vision(dir: &Path, binding: &Binding) -> Result<(Arena, crate::vision::VisionWeights, u64), String> {
    use crate::vision::{VIS_DEPTH, VisionBlockWeights, VisionWeights};
    let st = ShardedSafetensors::open_dir(dir).map_err(|e| e.to_string())?;
    let (entries, total_bytes) = build_vision_plan();
    let (arena, map) = load_entries_into_arena(
        &st,
        binding,
        "qwen4-vision-weights",
        "vision weights",
        entries,
        total_bytes,
        false,
    )?;
    let get = |k: &str| -> Result<*const u16, String> {
        map.get(k)
            .map(|t| t.d as *const u16)
            .ok_or_else(|| format!("missing vision arena entry `{k}`"))
    };
    let mut blocks = Vec::with_capacity(VIS_DEPTH);
    for l in 0..VIS_DEPTH {
        blocks.push(VisionBlockWeights {
            norm1_w: get(&format!("b{l}.norm1_w"))?,
            norm1_b: get(&format!("b{l}.norm1_b"))?,
            qkv_w: get(&format!("b{l}.qkv_w"))?,
            qkv_b: get(&format!("b{l}.qkv_b"))?,
            proj_w: get(&format!("b{l}.proj_w"))?,
            proj_b: get(&format!("b{l}.proj_b"))?,
            norm2_w: get(&format!("b{l}.norm2_w"))?,
            norm2_b: get(&format!("b{l}.norm2_b"))?,
            fc1_w: get(&format!("b{l}.fc1_w"))?,
            fc1_b: get(&format!("b{l}.fc1_b"))?,
            fc2_w: get(&format!("b{l}.fc2_w"))?,
            fc2_b: get(&format!("b{l}.fc2_b"))?,
        });
    }
    let weights = VisionWeights {
        patch_w: get("patch_w")?,
        patch_b: get("patch_b")?,
        pos_embed: get("pos_embed")?,
        blocks,
        merger_norm_w: get("merger_norm_w")?,
        merger_norm_b: get("merger_norm_b")?,
        merger_fc1_w: get("merger_fc1_w")?,
        merger_fc1_b: get("merger_fc1_b")?,
        merger_fc2_w: get("merger_fc2_w")?,
        merger_fc2_b: get("merger_fc2_b")?,
    };
    Ok((arena, weights, total_bytes))
}

fn fill_entry(
    st: &ShardedSafetensors,
    src: &LoadSource,
    kind: u32,
    ne: [u64; 3],
    dst: &mut [u8],
) -> Result<(), String> {
    match src {
        LoadSource::Bf16Raw(name) => {
            let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            let want_shape = [ne[1] as usize, ne[0] as usize];
            if info.dtype != TensorDtype::Bf16 || info.shape != want_shape || info.n_bytes() as usize != dst.len() {
                return Err(format!(
                    "{name}: expected BF16 {want_shape:?} ({} B), got {:?} {:?} ({} B)",
                    dst.len(),
                    info.dtype,
                    info.shape,
                    info.n_bytes()
                ));
            }
            if kind == WTYPE_BF16_TILED {
                let rows = ne[1] as usize;
                let cols = ne[0] as usize;
                let grp_bytes = 16 * cols * 2;
                let f = File::open(&st.shard_paths()[info.shard]).map_err(|e| format!("open shard for {name}: {e}"))?;
                let mut buf = vec![0u8; grp_bytes];
                for g in 0..(rows / 16) {
                    let off = info.start + (g * grp_bytes) as u64;
                    f.read_exact_at(&mut buf, off)
                        .map_err(|e| format!("read {name} group {g}: {e}"))?;
                    tile_bf16_group16(&buf, &mut dst[g * grp_bytes..(g + 1) * grp_bytes], cols);
                }
                Ok(())
            } else {
                st.read_tensor_into(name, dst).map_err(|e| e.to_string())
            }
        }
        LoadSource::Bf16Rows {
            name,
            row_start,
            rows,
            cols,
        } => {
            let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if info.dtype != TensorDtype::Bf16 {
                return Err(format!("{name}: expected BF16, got {:?}", info.dtype));
            }
            let row_bytes = cols * 2;
            let want = rows * row_bytes;
            if dst.len() != want {
                return Err(format!("{name}: slice dst {} != {want}", dst.len()));
            }
            let byte_off = info.start + (*row_start as u64) * (row_bytes as u64);
            if byte_off + (want as u64) > info.end {
                return Err(format!("{name}: row slice past tensor end"));
            }
            let f = File::open(&st.shard_paths()[info.shard]).map_err(|e| format!("open shard for {name}: {e}"))?;
            if kind == WTYPE_BF16_TILED {
                let grp_bytes = 16 * row_bytes;
                let mut buf = vec![0u8; grp_bytes];
                for g in 0..(*rows / 16) {
                    f.read_exact_at(&mut buf, byte_off + (g * grp_bytes) as u64)
                        .map_err(|e| format!("read {name} group {g}: {e}"))?;
                    tile_bf16_group16(&buf, &mut dst[g * grp_bytes..(g + 1) * grp_bytes], *cols);
                }
                Ok(())
            } else {
                f.read_exact_at(dst, byte_off).map_err(|e| format!("read {name}: {e}"))
            }
        }
        LoadSource::Bf16Bytes(name) => {
            let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if info.dtype != TensorDtype::Bf16 || info.n_bytes() as usize != dst.len() {
                return Err(format!(
                    "{name}: expected BF16 ({} B), got {:?} ({} B)",
                    dst.len(),
                    info.dtype,
                    info.n_bytes()
                ));
            }
            st.read_tensor_into(name, dst).map_err(|e| e.to_string())
        }
        LoadSource::Bf16PlusOneF32(name) => {
            let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if info.dtype != TensorDtype::Bf16 || (info.n_bytes() as usize) * 2 != dst.len() {
                return Err(format!(
                    "{name}: expected BF16 ({} elems), got {:?} ({} B)",
                    dst.len() / 4,
                    info.dtype,
                    info.n_bytes()
                ));
            }
            let mut raw = vec![0u8; info.n_bytes() as usize];
            st.read_tensor_into(name, &mut raw).map_err(|e| e.to_string())?;
            for (i, c) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = 1.0f32 + bf16_to_f32(u16::from_le_bytes(*c));
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        LoadSource::Bf16ToF32(name) => {
            let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if info.dtype != TensorDtype::Bf16 || (info.n_bytes() as usize) * 2 != dst.len() {
                return Err(format!(
                    "{name}: expected BF16 ({} elems), got {:?} ({} B)",
                    dst.len() / 4,
                    info.dtype,
                    info.n_bytes()
                ));
            }
            let mut raw = vec![0u8; info.n_bytes() as usize];
            st.read_tensor_into(name, &mut raw).map_err(|e| e.to_string())?;
            for (i, c) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = bf16_to_f32(u16::from_le_bytes(*c));
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        LoadSource::NegExpF32(name) => {
            let info = st.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            match info.dtype {
                TensorDtype::Bf16 if (info.n_bytes() as usize) * 2 == dst.len() => {
                    let mut raw = vec![0u8; info.n_bytes() as usize];
                    st.read_tensor_into(name, &mut raw).map_err(|e| e.to_string())?;
                    for (i, c) in raw.as_chunks::<2>().0.iter().enumerate() {
                        let v = -bf16_to_f32(u16::from_le_bytes(*c)).exp();
                        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    Ok(())
                }
                TensorDtype::F32 if info.n_bytes() as usize == dst.len() => {
                    let mut raw = vec![0u8; dst.len()];
                    st.read_tensor_into(name, &mut raw).map_err(|e| e.to_string())?;
                    for (i, c) in raw.as_chunks::<4>().0.iter().enumerate() {
                        let v = -f32::from_le_bytes(*c).exp();
                        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    Ok(())
                }
                other => Err(format!(
                    "{name}: expected BF16 or F32 ({} elems), got {other:?} ({} B)",
                    dst.len() / 4,
                    info.n_bytes()
                )),
            }
        }
        LoadSource::PackedFp8Experts {
            prefix,
            proj,
            rows,
            cols,
        } => {
            let per = rows * cols;
            let mut raw = if kind == WTYPE_FP8_TILED {
                vec![0u8; per]
            } else {
                Vec::new()
            };
            for e in 0..EXPERTS as usize {
                let name = format!("{prefix}mlp.experts.{e}.{proj}.weight");
                let info = st.get(&name).ok_or_else(|| format!("missing tensor {name}"))?;
                if info.dtype != TensorDtype::F8E4M3 || info.shape != [*rows, *cols] {
                    return Err(format!(
                        "{name}: expected F8E4M3 [{rows}, {cols}], got {:?} {:?}",
                        info.dtype, info.shape
                    ));
                }
                let slice = &mut dst[e * per..(e + 1) * per];
                if kind == WTYPE_FP8_TILED {
                    st.read_tensor_into(&name, &mut raw).map_err(|err| err.to_string())?;
                    if let Some((pos, &code)) = raw.iter().enumerate().find(|(_, b)| (**b & 0x7F) == 0x7F) {
                        return Err(format!("{name}: E4M3 NaN code 0x{code:02x} at byte {pos}"));
                    }
                    tile_fp8_16x32(&raw, slice, *rows, *cols);
                } else {
                    st.read_tensor_into(&name, slice).map_err(|err| err.to_string())?;
                    // Spec 8.5 fail-fast: reject any E4M3FN NaN byte (0x7F or 0xFF) at load time.
                    if let Some((pos, &code)) = slice.iter().enumerate().find(|(_, b)| (**b & 0x7F) == 0x7F) {
                        return Err(format!("{name}: E4M3 NaN code 0x{code:02x} at byte {pos}"));
                    }
                }
            }
            Ok(())
        }
        LoadSource::PackedFp8Scales {
            prefix,
            proj,
            s_rows,
            s_cols,
        } => {
            let per = s_rows * s_cols * 4;
            for e in 0..EXPERTS as usize {
                let name = format!("{prefix}mlp.experts.{e}.{proj}.weight_scale_inv");
                let info = st.get(&name).ok_or_else(|| format!("missing tensor {name}"))?;
                if info.dtype != TensorDtype::F32 || info.shape != [*s_rows, *s_cols] {
                    return Err(format!(
                        "{name}: expected F32 [{s_rows}, {s_cols}], got {:?} {:?}",
                        info.dtype, info.shape
                    ));
                }
                let slice = &mut dst[e * per..(e + 1) * per];
                st.read_tensor_into(&name, slice).map_err(|err| err.to_string())?;
                for (pos, c) in slice.as_chunks::<4>().0.iter().enumerate() {
                    if !f32::from_le_bytes(*c).is_finite() {
                        return Err(format!("{name}: non-finite scale at index {pos}"));
                    }
                }
            }
            Ok(())
        }
        LoadSource::Bf16E4m3Codes { name, rows, cols } => {
            let (f, start) = open_bf16_rows128(st, name, *rows, *cols)?;
            if dst.len() != rows * cols || kind != WTYPE_FP8_BLOCK128 {
                return Err(format!(
                    "{name}: E4M3 codes entry is {} B of type {kind}, want {} B of row-major FP8_BLOCK128",
                    dst.len(),
                    rows * cols
                ));
            }
            let block = 128 * cols;
            dst.par_chunks_mut(block).enumerate().try_for_each(|(b, out)| {
                let mut buf = vec![0u8; 2 * block];
                f.read_exact_at(&mut buf, start + (b * 2 * block) as u64)
                    .map_err(|e| format!("read {name} rows {}..{}: {e}", b * 128, b * 128 + 128))?;
                let mut scales = vec![0.0f32; cols / 128];
                crate::formats::quantize_bf16_rows128_e4m3(&buf, *cols, out, &mut scales)
                    .map_err(|e| format!("quantize {name} rows {}..{}: {e}", b * 128, b * 128 + 128))
            })
        }
        LoadSource::Bf16E4m3Scales { name, rows, cols } => {
            let (f, start) = open_bf16_rows128(st, name, *rows, *cols)?;
            let per = cols / 128;
            if dst.len() != rows / 128 * per * 4 {
                return Err(format!(
                    "{name}: E4M3 scales entry is {} B, want {} B",
                    dst.len(),
                    rows / 128 * per * 4
                ));
            }
            let block = 128 * cols;
            dst.par_chunks_mut(per * 4).enumerate().try_for_each(|(b, out)| {
                let mut buf = vec![0u8; 2 * block];
                f.read_exact_at(&mut buf, start + (b * 2 * block) as u64)
                    .map_err(|e| format!("read {name} rows {}..{}: {e}", b * 128, b * 128 + 128))?;
                let mut scales = vec![0.0f32; per];
                crate::formats::bf16_rows128_e4m3_scales(&buf, *cols, &mut scales)
                    .map_err(|e| format!("scale {name} rows {}..{}: {e}", b * 128, b * 128 + 128))?;
                for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(scales) {
                    *o = s.to_le_bytes();
                }
                Ok(())
            })
        }
        LoadSource::Bf16Int8Codes { name, rows, cols } => {
            let (f, start) = open_bf16_rows128(st, name, *rows, *cols)?;
            if dst.len() != rows * cols || kind != WTYPE_INT8_G128 {
                return Err(format!(
                    "{name}: int8 codes entry is {} B of type {kind}, want {} B of row-major INT8_G128",
                    dst.len(),
                    rows * cols
                ));
            }
            // 128 rows at a time, in parallel.
            let block = 128 * cols;
            dst.par_chunks_mut(block).enumerate().try_for_each(|(b, out)| {
                let mut buf = vec![0u8; 2 * block];
                f.read_exact_at(&mut buf, start + (b * 2 * block) as u64)
                    .map_err(|e| format!("read {name} rows {}..{}: {e}", b * 128, b * 128 + 128))?;
                let mut scales = vec![0u16; block / 128];
                crate::formats::quantize_bf16_int8_g128(&buf, *cols, out, &mut scales)
                    .map_err(|e| format!("quantize {name} rows {}..{}: {e}", b * 128, b * 128 + 128))
            })
        }
        LoadSource::Bf16Int8Scales { name, rows, cols } => {
            let (f, start) = open_bf16_rows128(st, name, *rows, *cols)?;
            let per = cols / 128;
            if dst.len() != rows * per * 2 || kind != WTYPE_F16 {
                return Err(format!(
                    "{name}: int8 scales entry is {} B of type {kind}, want {} B of F16",
                    dst.len(),
                    rows * per * 2
                ));
            }
            let block = 128 * cols;
            dst.par_chunks_mut(128 * per * 2).enumerate().try_for_each(|(b, out)| {
                let mut buf = vec![0u8; 2 * block];
                f.read_exact_at(&mut buf, start + (b * 2 * block) as u64)
                    .map_err(|e| format!("read {name} rows {}..{}: {e}", b * 128, b * 128 + 128))?;
                let mut codes = vec![0u8; block];
                let mut scales = vec![0u16; 128 * per];
                crate::formats::quantize_bf16_int8_g128(&buf, *cols, &mut codes, &mut scales)
                    .map_err(|e| format!("scale {name} rows {}..{}: {e}", b * 128, b * 128 + 128))?;
                for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(scales) {
                    *o = s.to_le_bytes();
                }
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_bf16_group16_matches_lane_layout() {
        let cols = 64usize;
        let row_bytes = cols * 2;
        let mut src = vec![0u8; 16 * row_bytes];
        for r in 0..16 {
            for b in 0..row_bytes {
                src[r * row_bytes + b] = ((r * 131 + b * 17) & 0xff) as u8;
            }
        }
        let mut dst = vec![0u8; src.len()];
        tile_bf16_group16(&src, &mut dst, cols);
        for u in 0..(cols / 32) {
            let tile = &dst[u * 1024..(u + 1) * 1024];
            for lane in 0..32usize {
                let r = lane & 15;
                let h = lane >> 4;
                let s = r * row_bytes + u * 64 + h * 32;
                assert_eq!(&tile[lane * 16..lane * 16 + 16], &src[s..s + 16]);
                assert_eq!(&tile[512 + lane * 16..512 + lane * 16 + 16], &src[s + 16..s + 32]);
            }
        }
    }

    /// The BF16 WMMA reader (`mm_wmma_bf16_load_b` in `hip/src/ops/mm.h`) loads row `r` of a tile from the four
    /// 256-byte blocks at `r * 16 + {0, 512}` (K 0..15, operand `b_lo`) and `r * 16 + {256, 768}` (K 16..31,
    /// operand `b_hi`). Check that view of the writer.
    #[test]
    fn tile_bf16_group16_block_view_matches_wmma_reader() {
        let cols = 96usize;
        let row_bytes = cols * 2;
        let mut src = vec![0u8; 16 * row_bytes];
        for r in 0..16 {
            for b in 0..row_bytes {
                src[r * row_bytes + b] = ((r * 37 + b * 11 + 5) & 0xff) as u8;
            }
        }
        let mut dst = vec![0u8; src.len()];
        tile_bf16_group16(&src, &mut dst, cols);
        for u in 0..(cols / 32) {
            let tile = &dst[u * 1024..(u + 1) * 1024];
            for r in 0..16usize {
                let row = &src[r * row_bytes + u * 64..r * row_bytes + u * 64 + 64];
                let read = |offset: usize| &tile[offset + r * 16..offset + r * 16 + 16];
                let b_lo = [read(0), read(512)].concat();
                let b_hi = [read(256), read(768)].concat();
                assert_eq!(b_lo, &row[..32], "unit {u} row {r}: b_lo must be K 0..15");
                assert_eq!(b_hi, &row[32..], "unit {u} row {r}: b_hi must be K 16..31");
            }
        }
    }

    #[test]
    fn tile_fp8_16x32_matches_lane_layout() {
        let rows = 32usize;
        let cols = 128usize;
        let mut src = vec![0u8; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                src[r * cols + c] = ((r * 73 + c * 29) & 0x7e) as u8;
            }
        }
        let mut dst = vec![0u8; src.len()];
        tile_fp8_16x32(&src, &mut dst, rows, cols);
        let units = cols / 32;
        for g in 0..(rows / 16) {
            for u in 0..units {
                let tile = &dst[(g * units + u) * 512..(g * units + u + 1) * 512];
                for lane in 0..32usize {
                    let r = lane & 15;
                    let h = lane >> 4;
                    let s = (g * 16 + r) * cols + u * 32 + h * 16;
                    assert_eq!(&tile[lane * 16..lane * 16 + 16], &src[s..s + 16]);
                }
            }
        }
    }

    fn entry<'a>(entries: &'a [EntryPlan], name: &str) -> Option<&'a EntryPlan> {
        entries.iter().find(|e| e.name == name)
    }

    #[test]
    fn head8_plan_holds_int8_output_and_scales_in_place_of_the_bf16_head() {
        let (bf, bf_total) = build_plan(HeadFormat::Bf16);
        let (q, q_total) = build_plan(HeadFormat::Int8G128);
        let (vocab, embd) = (u64::from(VOCAB), u64::from(EMBD));

        let head = entry(&bf, "output").expect("BF16 plan has output");
        assert_eq!(head.kind, WTYPE_BF16);
        assert_eq!(head.bytes, vocab * embd * 2);
        assert!(entry(&bf, "output_s").is_none());

        let head8 = entry(&q, "output").expect("int8 plan has output");
        assert_eq!(head8.kind, WTYPE_INT8_G128);
        assert_eq!(head8.ne, [embd, vocab, 1]);
        assert_eq!(head8.row_bytes, embd);
        assert_eq!(head8.bytes, 508_559_360);
        assert!(matches!(&head8.src, LoadSource::Bf16Int8Codes { name, rows, cols }
            if name == "lm_head.weight" && *rows == VOCAB as usize && *cols == EMBD as usize));
        let scales = entry(&q, "output_s").expect("int8 plan has output_s");
        assert_eq!(scales.kind, WTYPE_F16);
        assert_eq!(scales.ne, [embd / 128, vocab, 1]);
        assert_eq!(scales.bytes, 248_320 * 16 * 2);
        assert!(matches!(&scales.src, LoadSource::Bf16Int8Scales { name, rows, cols }
            if name == "lm_head.weight" && *rows == VOCAB as usize && *cols == EMBD as usize));
        // The head stays row-major with fast_mm (the INT8_G128 op_mm path).
        assert_eq!(fast_mm_kind(head8), WTYPE_INT8_G128);
        assert_eq!(fast_mm_kind(scales), WTYPE_F16);

        // All other entries are the same, and the arena shrinks by exactly the head difference.
        let others = |es: &[EntryPlan]| {
            es.iter()
                .filter(|e| e.name != "output" && e.name != "output_s")
                .map(|e| (e.name.clone(), e.kind, e.bytes))
                .collect::<Vec<_>>()
        };
        assert_eq!(others(&bf), others(&q));
        assert_eq!(
            bf_total - q_total,
            round_up(head.bytes, ALIGN) - round_up(head8.bytes, ALIGN) - round_up(scales.bytes, ALIGN)
        );
        assert_eq!(planned_arena_bytes(HeadFormat::Int8G128), q_total);
        assert_eq!(planned_arena_bytes(HeadFormat::Bf16), bf_total);
    }

    #[test]
    fn mtp_plan_drops_its_draft_head_when_the_main_head_is_int8() {
        let (bf, bf_total) = build_mtp_plan(HeadFormat::Bf16);
        let (q, q_total) = build_mtp_plan(HeadFormat::Int8G128);
        assert!(entry(&bf, "draft_head").is_some() && entry(&bf, "draft_head_s").is_some());
        assert!(entry(&q, "draft_head").is_none() && entry(&q, "draft_head_s").is_none());
        let head = entry(&bf, "draft_head").unwrap().bytes;
        let scales = entry(&bf, "draft_head_s").unwrap().bytes;
        assert_eq!(bf_total - q_total, round_up(head, ALIGN) + round_up(scales, ALIGN));
        assert_eq!(planned_mtp_arena_bytes(HeadFormat::Int8G128), q_total);
        assert_eq!(planned_mtp_arena_bytes(HeadFormat::Bf16), bf_total);
    }

    #[test]
    fn mtp_plan_holds_an_e4m3_draft_head_quantized_from_lm_head() {
        let (entries, total) = build_mtp_plan(HeadFormat::Bf16);
        let get = |n: &str| {
            entries
                .iter()
                .find(|e| e.name == n)
                .unwrap_or_else(|| panic!("no entry {n}"))
        };
        let (vocab, embd) = (u64::from(VOCAB), u64::from(EMBD));
        let head = get("draft_head");
        assert_eq!(head.kind, WTYPE_FP8_BLOCK128);
        assert_eq!(head.ne, [embd, vocab, 1]);
        assert_eq!(head.row_bytes, embd);
        assert_eq!(head.bytes, 508_559_360);
        assert!(matches!(&head.src, LoadSource::Bf16E4m3Codes { name, rows, cols }
            if name == "lm_head.weight" && *rows == VOCAB as usize && *cols == EMBD as usize));
        let scales = get("draft_head_s");
        assert_eq!(scales.kind, WTYPE_F32);
        assert_eq!(scales.ne, [embd / 128, vocab / 128, 1]);
        assert_eq!(scales.bytes, 1940 * 16 * 4);
        assert!(matches!(&scales.src, LoadSource::Bf16E4m3Scales { name, rows, cols }
            if name == "lm_head.weight" && *rows == VOCAB as usize && *cols == EMBD as usize));
        // The arena holds every entry once, each 4 KiB aligned, after the 2 MiB header.
        let packed: u64 = entries.iter().map(|e| round_up(e.bytes, ALIGN)).sum();
        assert_eq!(total, DATA_ALIGN + packed);
        assert_eq!(planned_mtp_arena_bytes(HeadFormat::Bf16), total);
    }

    #[test]
    fn fast_mm_tiles_expert_fp8_but_keeps_the_draft_head_row_major() {
        let (entries, _) = build_mtp_plan(HeadFormat::Bf16);
        let kind = |n: &str| fast_mm_kind(entries.iter().find(|e| e.name == n).unwrap());
        assert_eq!(kind("draft_head"), WTYPE_FP8_BLOCK128);
        assert_eq!(kind("draft_head_s"), WTYPE_F32);
        assert_eq!(kind("mtp.0.gate_exps"), WTYPE_FP8_TILED);
        assert_eq!(kind("mtp.0.q"), WTYPE_BF16_TILED);
    }
}
