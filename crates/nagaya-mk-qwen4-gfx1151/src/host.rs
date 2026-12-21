//! Pure-Rust `f32` host reference forward for `Qwen/Qwen4-35B-A3B-FP8` (`qwen4_moe`).
//!
//! Runs layer-by-layer directly from sharded safetensors on the CPU (peak RAM ~2–3 GiB), maintaining the exact
//! 7-part recurrent/KV/PLE state of `docs/engine-abi.md` ("Qwen4"). Serves as:
//! 1. The Rust verification against the Python transformers CPU oracle (`oracle.json` + golden layer residuals).
//! 2. The per-op and split-pass oracle for the `gfx1151` HIP device kernels in Phase 4.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use rayon::prelude::*;

use crate::formats::{bf16_to_f32, expand_fp8_block_f32, expand_ple_fp8_row_f32, f16_to_f32, kv_f16};
use crate::ple::{PLE_EMBED_DIM, PLE_EOS, PLE_HEAD_DIM, PLE_HEADS, PleLayout};
use crate::safetensors::{ShardedSafetensors, TensorDtype};
use crate::spec::{
    EMBD, EXPERTS, GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_HEAD_DIM, GDN_K_HEADS, GDN_LAYERS, GDN_V_HEADS, HC_COUNT, HC_DIM,
    HC_LOWRANK, IDX_BUDGET, IDX_COMPRESS_RATIO, IDX_HEAD_DIM, IDX_HEADS, KvFormat, LAYERS, MOE_INTERMEDIATE,
    PLE_CONV_DILATION, PLE_CONV_KERNEL, PLE_CONV_STATE_LEN, PLE_LAYER_INDEX_0, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS,
    QSA_LAYERS, QSA_ROPE_DIMS, SHARED_INTERMEDIATE, TOP_K, VOCAB,
};

const PREFIX: &str = "model.language_model.";
const RMS_EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 10_000_000.0;

/// Full stateful context for one Qwen4 sequence, mirroring the 7 ABI state parts.
#[derive(Clone, Debug)]
pub struct HostState {
    pub pos: usize,
    /// `[30][32 * 128 * 128]` recurrent GDN state `[vh, k, v]`.
    pub gdn_state: Vec<Vec<f32>>,
    /// `[30][3 * 8192]` pre-conv GDN inputs, oldest first (`[tap][channel]`).
    pub gdn_conv: Vec<Vec<f32>>,
    /// `[9 * 8192]` pre-conv PLE inputs, oldest first (`[tap][channel]`).
    pub ple_conv: Vec<f32>,
    /// Previous 2 token ids for PLE n-gram hashing (initialized to `[PLE_EOS, PLE_EOS]`).
    pub ple_hist: [u32; 2],
    /// `[10]` layers, each holding `[pos][2 (k,v) * 2 (kv_heads) * 256]`.
    pub kv: Vec<Vec<f32>>,
    /// `[10]` layers, each holding `[pos][128]` raw indexer keys (before pooling/norm/rope).
    pub idx_keys: Vec<Vec<f32>>,
    /// `[10]` layers, each holding `[pos / 4][128]` pooled+normed+roped block keys.
    pub idx_pooled: Vec<Vec<f32>>,
}

impl HostState {
    pub fn new() -> Self {
        Self {
            pos: 0,
            gdn_state: vec![vec![0.0f32; (GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM) as usize]; GDN_LAYERS as usize],
            gdn_conv: vec![vec![0.0f32; ((GDN_CONV_KERNEL - 1) * GDN_CONV_DIM) as usize]; GDN_LAYERS as usize],
            ple_conv: vec![0.0f32; (PLE_CONV_STATE_LEN * HC_DIM) as usize],
            ple_hist: [PLE_EOS, PLE_EOS],
            kv: vec![Vec::new(); QSA_LAYERS as usize],
            idx_keys: vec![Vec::new(); QSA_LAYERS as usize],
            idx_pooled: vec![Vec::new(); QSA_LAYERS as usize],
        }
    }
}

impl Default for HostState {
    fn default() -> Self {
        Self::new()
    }
}

/// Captured outputs from one host forward pass.
#[derive(Clone, Debug)]
pub struct HostOutput {
    pub embed: Vec<f32>,
    pub layer_outs: BTreeMap<usize, Vec<f32>>,
    pub ple_delta: Option<Vec<f32>>,
    pub final_fold: Vec<f32>,
    pub logits_last: Vec<f32>,
}

/// Streaming pure-Rust `f32` model runner backed by sharded safetensors.
pub struct HostModel {
    shards: ShardedSafetensors,
    ple_layout: PleLayout,
    ple_scale_bf16: u16,
    inv_freq: [f64; (QSA_ROPE_DIMS / 2) as usize],
    kv: KvFormat,
}

impl HostModel {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let shards = ShardedSafetensors::open_dir(dir).map_err(|e| e.to_string())?;
        let ple_layout = PleLayout::qwen4_35b_a3b();
        let scale_name = format!("{PREFIX}layers.{PLE_LAYER_INDEX_0}.ple.ple_embedding.ngram_embedding.weight_scale");
        let scale_info = shards.get(&scale_name).ok_or_else(|| format!("missing {scale_name}"))?;
        if scale_info.dtype != TensorDtype::Bf16 || scale_info.n_bytes() != 2 {
            return Err(format!(
                "{scale_name}: expected scalar BF16 (2 bytes), got {:?} shape {:?}",
                scale_info.dtype, scale_info.shape
            ));
        }
        let mut raw = [0u8; 2];
        shards
            .read_tensor_into(&scale_name, &mut raw)
            .map_err(|e| e.to_string())?;
        let ple_scale_bf16 = u16::from_le_bytes(raw);
        let half = (QSA_ROPE_DIMS / 2) as usize;
        let mut inv_freq = [0.0f64; (QSA_ROPE_DIMS / 2) as usize];
        for (i, slot) in inv_freq.iter_mut().enumerate().take(half) {
            *slot = 1.0 / ROPE_THETA.powf((2 * i) as f64 / f64::from(QSA_ROPE_DIMS));
        }
        Ok(Self {
            shards,
            ple_layout,
            ple_scale_bf16,
            inv_freq,
            kv: KvFormat::F32,
        })
    }

    /// Store the K and V cells as `kv` (default `F32`). With `F16` each cell value is rounded as the device rounds it
    /// (`formats::kv_f16`), so `HostState::kv` holds f16 values, and a value past the f16 range fails the forward.
    pub fn set_kv_format(&mut self, kv: KvFormat) {
        self.kv = kv;
    }

    /// Run `tokens` through all 40 layers, updating `state` in place, and return logits at the last position.
    /// `dump_layers` records `[S, 8192]` residuals leaving those layers (and `L1.ple` when layer 1 is included).
    pub fn forward(&self, state: &mut HostState, tokens: &[u32], dump_layers: &[usize]) -> Result<HostOutput, String> {
        if tokens.is_empty() {
            return Err("HostModel::forward requires at least 1 token".to_owned());
        }
        let s = tokens.len();
        let embd = EMBD as usize;
        let hc_dim = HC_DIM as usize;
        let pos0 = state.pos;

        // 1. Token embeddings -> [S, 2048], broadcast 4x -> [S, 8192].
        let embed = self.gather_embed(tokens)?;
        let mut hidden = vec![0.0f32; s * hc_dim];
        for t in 0..s {
            let src = &embed[t * embd..(t + 1) * embd];
            for stream in 0..HC_COUNT as usize {
                let dst = &mut hidden[t * hc_dim + stream * embd..t * hc_dim + (stream + 1) * embd];
                dst.copy_from_slice(src);
            }
        }

        let mut layer_outs = BTreeMap::new();
        let mut ple_delta_out = None;

        for l in 0..LAYERS as usize {
            let lp = format!("{PREFIX}layers.{l}.");

            // Layer 1 PLE before attn_hyper_connection.
            if l == PLE_LAYER_INDEX_0 as usize {
                let delta = self.run_ple(state, &hidden, tokens, &lp)?;
                if dump_layers.contains(&l) {
                    ple_delta_out = Some(delta.clone());
                }
                for (h, d) in hidden.iter_mut().zip(&delta) {
                    *h += *d;
                }
            }

            // Attention / GDN hyper-connection mix.
            let (mixed_attn, inj_attn) = self.run_hc(&hidden, &format!("{lp}attn_hyper_connection."), true)?;

            let block_out = if l % 4 == 3 {
                let qsa_idx = l / 4;
                self.run_qsa(state, qsa_idx, &mixed_attn, pos0, &format!("{lp}self_attn."))?
            } else {
                let gdn_idx = l - (l / 4);
                self.run_gdn(state, gdn_idx, &mixed_attn, &format!("{lp}linear_attn."))?
            };

            hc_inject(&mut hidden, &block_out, &inj_attn, s);

            // MoE hyper-connection mix.
            let (mixed_mlp, inj_mlp) = self.run_hc(&hidden, &format!("{lp}mlp_hyper_connection."), true)?;
            let mlp_out = self.run_moe(&mixed_mlp, &format!("{lp}mlp."))?;
            hc_inject(&mut hidden, &mlp_out, &inj_mlp, s);

            if dump_layers.contains(&l) {
                layer_outs.insert(l, hidden.clone());
            }
        }

        state.pos += s;

        // Final hyper-connection mixer (use_combine = false) -> [S, 2048].
        let (final_fold, _) = self.run_hc(&hidden, &format!("{PREFIX}hyper_connection_mixer."), false)?;

        // LM head on last position -> [248320].
        let last_row = &final_fold[(s - 1) * embd..s * embd];
        let logits_last = self.run_lm_head(last_row)?;

        Ok(HostOutput {
            embed,
            layer_outs,
            ple_delta: ple_delta_out,
            final_fold,
            logits_last,
        })
    }

    fn read_f32_tensor(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self
            .shards
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        let mut raw = vec![0u8; info.n_bytes() as usize];
        self.shards
            .read_tensor_into(name, &mut raw)
            .map_err(|e| e.to_string())?;
        match info.dtype {
            TensorDtype::F32 => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(format!("tensor {name:?} F32 byte length not divisible by 4"));
                }
                Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
            }
            TensorDtype::Bf16 => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(format!("tensor {name:?} BF16 byte length not divisible by 2"));
                }
                Ok(chunks.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect())
            }
            other => Err(format!("tensor {name:?} has unexpected dtype {other:?} for f32 read")),
        }
    }

    fn read_fp8_expanded(&self, weight_name: &str, scale_name: &str) -> Result<Vec<f32>, String> {
        let w_info = self
            .shards
            .get(weight_name)
            .ok_or_else(|| format!("missing FP8 weight {weight_name:?}"))?;
        if w_info.dtype != TensorDtype::F8E4M3 || w_info.shape.len() != 2 {
            return Err(format!(
                "tensor {weight_name:?} expected 2D F8_E4M3, got {:?} {:?}",
                w_info.dtype, w_info.shape
            ));
        }
        let rows = w_info.shape[0];
        let cols = w_info.shape[1];
        let mut w_raw = vec![0u8; w_info.n_bytes() as usize];
        self.shards
            .read_tensor_into(weight_name, &mut w_raw)
            .map_err(|e| e.to_string())?;
        let scales = self.read_f32_tensor(scale_name)?;
        let mut out = vec![0.0f32; rows * cols];
        expand_fp8_block_f32(&w_raw, &scales, rows, cols, &mut out).map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn gather_embed(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let name = format!("{PREFIX}embed_tokens.weight");
        let info = self
            .shards
            .get(&name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        if info.dtype != TensorDtype::Bf16 || info.shape != vec![VOCAB as usize, EMBD as usize] {
            return Err(format!(
                "unexpected embed_tokens shape/dtype: {:?} {:?}",
                info.dtype, info.shape
            ));
        }
        let file = File::open(&self.shards.shard_paths()[info.shard]).map_err(|e| e.to_string())?;
        let embd = EMBD as usize;
        let row_bytes = embd * 2;
        let mut raw = vec![0u8; row_bytes];
        let mut out = vec![0.0f32; tokens.len() * embd];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok >= VOCAB {
                return Err(format!("token id {tok} out of vocab {VOCAB}"));
            }
            let off = info.start + u64::from(tok) * row_bytes as u64;
            file.read_exact_at(&mut raw, off).map_err(|e| e.to_string())?;
            let (chunks, _) = raw.as_chunks::<2>();
            let dst = &mut out[t * embd..(t + 1) * embd];
            for (d, &c) in dst.iter_mut().zip(chunks) {
                *d = bf16_to_f32(u16::from_le_bytes(c));
            }
        }
        Ok(out)
    }

    fn run_hc(&self, x: &[f32], prefix: &str, use_combine: bool) -> Result<(Vec<f32>, Vec<f32>), String> {
        let s = x.len() / HC_DIM as usize;
        let hc_dim = HC_DIM as usize;
        let embd = EMBD as usize;
        let rank = HC_LOWRANK as usize;
        let hc = HC_COUNT as usize;

        let norm_w = self.read_f32_tensor(&format!("{prefix}hc_norm.weight"))?;
        let w_down = self.read_f32_tensor(&format!("{prefix}input_mix_weight_down.weight"))?;
        let w_up = self.read_f32_tensor(&format!("{prefix}input_mix_weight_up.weight"))?;

        let mut x_norm = vec![0.0f32; x.len()];
        grouped_rms_norm_plus1(x, &norm_w, &mut x_norm, s, hc, embd);

        let mut down = linear(&x_norm, &w_down, s, hc_dim, rank);
        let inv_hc = 1.0f32 / (hc as f32);
        for v in &mut down {
            *v = silu(*v * inv_hc);
        }
        let mut up = linear(&down, &w_up, s, rank, hc_dim);
        for v in &mut up {
            *v = sigmoid(*v);
        }

        let mut mixed = vec![0.0f32; s * embd];
        for t in 0..s {
            let m_row = &mut mixed[t * embd..(t + 1) * embd];
            for stream in 0..hc {
                let off = t * hc_dim + stream * embd;
                for d in 0..embd {
                    m_row[d] += up[off + d] * x_norm[off + d];
                }
            }
            for d in m_row.iter_mut() {
                *d *= inv_hc;
            }
        }

        let inj = if use_combine {
            let w_inj = self.read_f32_tensor(&format!("{prefix}block_inject_weight.weight"))?;
            let mut z = linear(&x_norm, &w_inj, s, hc_dim, hc);
            for v in &mut z {
                *v = 2.0 * sigmoid(*v * inv_hc);
            }
            z
        } else {
            Vec::new()
        };

        Ok((mixed, inj))
    }

    fn run_ple(
        &self,
        state: &mut HostState,
        hidden: &[f32],
        tokens: &[u32],
        layer_prefix: &str,
    ) -> Result<Vec<f32>, String> {
        let s = tokens.len();
        let embd = EMBD as usize;
        let hc = HC_COUNT as usize;
        let hc_dim = HC_DIM as usize;
        let ple_prefix = format!("{layer_prefix}ple.");

        // 1. Gather 16 FP8 rows per token and update ple_hist.
        let row_ids = self.ple_layout.row_ids(state.ple_hist, tokens);
        update_ple_hist(&mut state.ple_hist, tokens);

        let mut embeddings = vec![0.0f32; s * PLE_EMBED_DIM];
        let mut open_files: BTreeMap<usize, File> = BTreeMap::new();
        let mut raw_row = [0u8; PLE_HEAD_DIM];
        for (idx, &gid) in row_ids.iter().enumerate() {
            let (shard_idx, local_row) = self
                .ple_layout
                .shard_location(gid)
                .ok_or_else(|| format!("PLE row id {gid} out of range"))?;
            let tensor_name = format!("{ple_prefix}ple_embedding.ngram_embedding.shard_{shard_idx}.weight");
            let info = self
                .shards
                .get(&tensor_name)
                .ok_or_else(|| format!("missing PLE shard tensor {tensor_name}"))?;
            let file = match open_files.entry(info.shard) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    let f = File::open(&self.shards.shard_paths()[info.shard]).map_err(|err| err.to_string())?;
                    e.insert(f)
                }
            };
            let off = info.start + local_row * PLE_HEAD_DIM as u64;
            file.read_exact_at(&mut raw_row, off).map_err(|e| e.to_string())?;
            let tok_i = idx / PLE_HEADS;
            let head_i = idx % PLE_HEADS;
            let dst_off = tok_i * PLE_EMBED_DIM + head_i * PLE_HEAD_DIM;
            expand_ple_fp8_row_f32(
                &raw_row,
                self.ple_scale_bf16,
                &mut embeddings[dst_off..dst_off + PLE_HEAD_DIM],
            )
            .map_err(|e| e.to_string())?;
        }

        // 2. Projections + grouped +1 norms + sqrt-sign gate.
        let w_key = self.read_f32_tensor(&format!("{ple_prefix}key_proj.weight"))?;
        let w_val = self.read_f32_tensor(&format!("{ple_prefix}value_proj.weight"))?;
        let norm_key_w = self.read_f32_tensor(&format!("{ple_prefix}norm_key.weight"))?;
        let norm_query_w = self.read_f32_tensor(&format!("{ple_prefix}norm_query.weight"))?;
        let norm_conv_w = self.read_f32_tensor(&format!("{ple_prefix}norm_conv.weight"))?;
        let conv_w = self.read_f32_tensor(&format!("{ple_prefix}conv1d.weight"))?;

        let key_raw = linear(&embeddings, &w_key, s, PLE_EMBED_DIM, hc_dim);
        let value = linear(&embeddings, &w_val, s, PLE_EMBED_DIM, embd);

        let mut key_normed = vec![0.0f32; s * hc_dim];
        let mut query_normed = vec![0.0f32; s * hc_dim];
        grouped_rms_norm_plus1(&key_raw, &norm_key_w, &mut key_normed, s, hc, embd);
        grouped_rms_norm_plus1(hidden, &norm_query_w, &mut query_normed, s, hc, embd);

        let inv_sqrt_d = 1.0f32 / (embd as f32).sqrt();
        let mut gated_value = vec![0.0f32; s * hc_dim];
        for t in 0..s {
            let v_row = &value[t * embd..(t + 1) * embd];
            for stream in 0..hc {
                let off = t * hc_dim + stream * embd;
                let mut dot = 0.0f32;
                for d in 0..embd {
                    dot += key_normed[off + d] * query_normed[off + d];
                }
                let mut g = dot * inv_sqrt_d;
                let sign = if g > 0.0 {
                    1.0f32
                } else if g < 0.0 {
                    -1.0f32
                } else {
                    0.0f32
                };
                g = g.abs().max(1e-6).sqrt() * sign;
                let sig = sigmoid(g);
                for d in 0..embd {
                    gated_value[off + d] = sig * v_row[d];
                }
            }
        }

        let mut gv_normed = vec![0.0f32; s * hc_dim];
        grouped_rms_norm_plus1(&gated_value, &norm_conv_w, &mut gv_normed, s, hc, embd);

        // 3. Dilated causal depthwise conv1d (kernel=4, dilation=3, state_len=9, SiLU).
        let conv_out = depthwise_causal_conv1d(
            &gv_normed,
            &mut state.ple_conv,
            &conv_w,
            s,
            hc_dim,
            PLE_CONV_KERNEL as usize,
            PLE_CONV_DILATION as usize,
        );

        let mut out = vec![0.0f32; s * hc_dim];
        for i in 0..out.len() {
            out[i] = gated_value[i] + conv_out[i];
        }
        Ok(out)
    }

    fn run_gdn(&self, state: &mut HostState, gdn_idx: usize, mixed: &[f32], prefix: &str) -> Result<Vec<f32>, String> {
        let s = mixed.len() / EMBD as usize;
        let embd = EMBD as usize;
        let kh_n = GDN_K_HEADS as usize;
        let vh_n = GDN_V_HEADS as usize;
        let hd = GDN_HEAD_DIM as usize;
        let key_dim = kh_n * hd;
        let val_dim = vh_n * hd;
        let conv_dim = GDN_CONV_DIM as usize;

        let w_qkv = self.read_f32_tensor(&format!("{prefix}in_proj_qkv.weight"))?;
        let w_z = self.read_f32_tensor(&format!("{prefix}in_proj_z.weight"))?;
        let w_b = self.read_f32_tensor(&format!("{prefix}in_proj_b.weight"))?;
        let w_a = self.read_f32_tensor(&format!("{prefix}in_proj_a.weight"))?;
        let conv_w = self.read_f32_tensor(&format!("{prefix}conv1d.weight"))?;
        let a_log = self.read_f32_tensor(&format!("{prefix}A_log"))?;
        let dt_bias = self.read_f32_tensor(&format!("{prefix}dt_bias"))?;
        let norm_w = self.read_f32_tensor(&format!("{prefix}norm.weight"))?;
        let w_out = self.read_f32_tensor(&format!("{prefix}out_proj.weight"))?;

        let qkv_raw = linear(mixed, &w_qkv, s, embd, conv_dim);
        let z = linear(mixed, &w_z, s, embd, val_dim);
        let b = linear(mixed, &w_b, s, embd, vh_n);
        let a = linear(mixed, &w_a, s, embd, vh_n);

        let qkv = depthwise_causal_conv1d(
            &qkv_raw,
            &mut state.gdn_conv[gdn_idx],
            &conv_w,
            s,
            conv_dim,
            GDN_CONV_KERNEL as usize,
            1,
        );

        let q_scale = 1.0f32 / (hd as f32).sqrt();
        let v_per_k = vh_n / kh_n; // 2
        let mut core_out = vec![0.0f32; s * val_dim];

        // Parallelize across the 32 independent value heads!
        let head_state_len = hd * hd;
        let gdn_st = &mut state.gdn_state[gdn_idx];
        let head_outputs: Vec<Vec<f32>> = gdn_st
            .par_chunks_mut(head_state_len)
            .enumerate()
            .map(|(vh, s_mat)| {
                let kh = vh / v_per_k;
                let neg_exp_a = -(a_log[vh].exp());
                let dtb = dt_bias[vh];
                let mut out_vh = vec![0.0f32; s * hd];
                let mut q_norm = vec![0.0f32; hd];
                let mut k_norm = vec![0.0f32; hd];
                let mut kv_mem = vec![0.0f32; hd];
                let mut delta = vec![0.0f32; hd];
                let mut o = vec![0.0f32; hd];

                for t in 0..s {
                    let row = &qkv[t * conv_dim..(t + 1) * conv_dim];
                    let q_raw = &row[kh * hd..(kh + 1) * hd];
                    let k_raw = &row[key_dim + kh * hd..key_dim + (kh + 1) * hd];
                    let v_raw = &row[2 * key_dim + vh * hd..2 * key_dim + (vh + 1) * hd];

                    let q_inv = 1.0f32 / (q_raw.iter().map(|&x| x * x).sum::<f32>() + RMS_EPS).sqrt();
                    let k_inv = 1.0f32 / (k_raw.iter().map(|&x| x * x).sum::<f32>() + RMS_EPS).sqrt();
                    for i in 0..hd {
                        q_norm[i] = q_raw[i] * q_inv * q_scale;
                        k_norm[i] = k_raw[i] * k_inv;
                    }

                    let beta = sigmoid(b[t * vh_n + vh]);
                    let g = neg_exp_a * softplus(a[t * vh_n + vh] + dtb);
                    let decay = g.exp();

                    for x in s_mat.iter_mut() {
                        *x *= decay;
                    }
                    // kv_mem = S^T @ k_norm
                    kv_mem.fill(0.0);
                    for ki in 0..hd {
                        let kk = k_norm[ki];
                        let s_row = &s_mat[ki * hd..(ki + 1) * hd];
                        for vi in 0..hd {
                            kv_mem[vi] += s_row[vi] * kk;
                        }
                    }
                    for vi in 0..hd {
                        delta[vi] = (v_raw[vi] - kv_mem[vi]) * beta;
                    }
                    // S += outer(k_norm, delta); o = S^T @ q_norm
                    o.fill(0.0);
                    for ki in 0..hd {
                        let kk = k_norm[ki];
                        let qq = q_norm[ki];
                        let s_row = &mut s_mat[ki * hd..(ki + 1) * hd];
                        for vi in 0..hd {
                            let nv = s_row[vi] + kk * delta[vi];
                            s_row[vi] = nv;
                            o[vi] += nv * qq;
                        }
                    }

                    // Qwen4MoeTextRMSNormGated: plain weight (NOT +1), output_gate_type = "sigmoid"
                    let var = o.iter().map(|&x| x * x).sum::<f32>() / (hd as f32);
                    let r = 1.0f32 / (var + RMS_EPS).sqrt();
                    let z_row = &z[t * val_dim + vh * hd..t * val_dim + (vh + 1) * hd];
                    let dst = &mut out_vh[t * hd..(t + 1) * hd];
                    for vi in 0..hd {
                        dst[vi] = (o[vi] * r) * norm_w[vi] * sigmoid(z_row[vi]);
                    }
                }
                out_vh
            })
            .collect();

        for (vh, out_vh) in head_outputs.iter().enumerate() {
            for t in 0..s {
                let dst = &mut core_out[t * val_dim + vh * hd..t * val_dim + (vh + 1) * hd];
                dst.copy_from_slice(&out_vh[t * hd..(t + 1) * hd]);
            }
        }

        Ok(linear(&core_out, &w_out, s, val_dim, embd))
    }

    fn run_qsa(
        &self,
        state: &mut HostState,
        qsa_idx: usize,
        mixed: &[f32],
        pos0: usize,
        prefix: &str,
    ) -> Result<Vec<f32>, String> {
        let s = mixed.len() / EMBD as usize;
        let embd = EMBD as usize;
        let qh_n = QSA_HEADS as usize;
        let kvh_n = QSA_KV_HEADS as usize;
        let hd = QSA_HEAD_DIM as usize;
        let idx_h = IDX_HEADS as usize;
        let idx_d = IDX_HEAD_DIM as usize;
        let comp = IDX_COMPRESS_RATIO as usize;
        let max_blocks = (IDX_BUDGET / IDX_COMPRESS_RATIO) as usize;

        let w_q = self.read_f32_tensor(&format!("{prefix}q_proj.weight"))?;
        let w_k = self.read_f32_tensor(&format!("{prefix}k_proj.weight"))?;
        let w_v = self.read_f32_tensor(&format!("{prefix}v_proj.weight"))?;
        let w_o = self.read_f32_tensor(&format!("{prefix}o_proj.weight"))?;
        let q_norm_w = self.read_f32_tensor(&format!("{prefix}q_norm.weight"))?;
        let k_norm_w = self.read_f32_tensor(&format!("{prefix}k_norm.weight"))?;
        let w_iqk = self.read_f32_tensor(&format!("{prefix}indexer.index_qk_proj.weight"))?;
        let iq_norm_w = self.read_f32_tensor(&format!("{prefix}indexer.q_layernorm.weight"))?;
        let ik_norm_w = self.read_f32_tensor(&format!("{prefix}indexer.k_layernorm.weight"))?;

        let q_full = linear(mixed, &w_q, s, embd, qh_n * hd * 2);
        let k_raw = linear(mixed, &w_k, s, embd, kvh_n * hd);
        let v_raw = linear(mixed, &w_v, s, embd, kvh_n * hd);
        let iqk = linear(mixed, &w_iqk, s, embd, (idx_h + 1) * idx_d);

        // Split q/gate, norm + RoPE q & k, append k/v and idx_keys to state.
        let mut q_all = vec![0.0f32; s * qh_n * hd];
        let mut gate_all = vec![0.0f32; s * qh_n * hd];
        let mut iq_all = vec![0.0f32; s * idx_h * idx_d];

        let kv_row_len = 2 * kvh_n * hd;
        let kv_cache = &mut state.kv[qsa_idx];
        let ik_cache = &mut state.idx_keys[qsa_idx];
        let pooled_cache = &mut state.idx_pooled[qsa_idx];

        for t in 0..s {
            let pos = pos0 + t;
            for h in 0..qh_n {
                let src = &q_full[(t * qh_n + h) * (2 * hd)..(t * qh_n + h + 1) * (2 * hd)];
                let q_dst = &mut q_all[(t * qh_n + h) * hd..(t * qh_n + h + 1) * hd];
                rms_norm_plus1_vec(&src[..hd], &q_norm_w, q_dst);
                apply_rope_inplace(q_dst, pos, &self.inv_freq);
                let g_dst = &mut gate_all[(t * qh_n + h) * hd..(t * qh_n + h + 1) * hd];
                g_dst.copy_from_slice(&src[hd..]);
            }

            let mut kv_row = vec![0.0f32; kv_row_len];
            for h in 0..kvh_n {
                let k_src = &k_raw[(t * kvh_n + h) * hd..(t * kvh_n + h + 1) * hd];
                let k_dst = &mut kv_row[h * hd..(h + 1) * hd];
                rms_norm_plus1_vec(k_src, &k_norm_w, k_dst);
                apply_rope_inplace(k_dst, pos, &self.inv_freq);

                let v_src = &v_raw[(t * kvh_n + h) * hd..(t * kvh_n + h + 1) * hd];
                let v_dst = &mut kv_row[(kvh_n + h) * hd..(kvh_n + h + 1) * hd];
                v_dst.copy_from_slice(v_src);
            }
            if self.kv == KvFormat::F16 {
                for value in &mut kv_row {
                    let bits = kv_f16(*value).map_err(|e| format!("attention layer {qsa_idx} position {pos}: {e}"))?;
                    *value = f16_to_f32(bits);
                }
            }
            kv_cache.extend_from_slice(&kv_row);

            let iqk_row = &iqk[t * (idx_h + 1) * idx_d..(t + 1) * (idx_h + 1) * idx_d];
            for h in 0..idx_h {
                let iq_src = &iqk_row[h * idx_d..(h + 1) * idx_d];
                let iq_dst = &mut iq_all[(t * idx_h + h) * idx_d..(t * idx_h + h + 1) * idx_d];
                rms_norm_plus1_vec(iq_src, &iq_norm_w, iq_dst);
                apply_rope_inplace(iq_dst, pos, &self.inv_freq);
            }
            let ik_src = &iqk_row[idx_h * idx_d..(idx_h + 1) * idx_d];
            ik_cache.extend_from_slice(ik_src);

            // If position `pos` completes a 4-token compression block, pool -> norm -> RoPE(group_start).
            let total_seen = pos + 1;
            if total_seen.is_multiple_of(comp) {
                let g = total_seen / comp - 1;
                let g_start = g * comp;
                let mut mean = vec![0.0f32; idx_d];
                for j in 0..comp {
                    let row = &ik_cache[(g_start + j) * idx_d..(g_start + j + 1) * idx_d];
                    for d in 0..idx_d {
                        mean[d] += row[d];
                    }
                }
                for m in &mut mean {
                    *m *= 1.0 / (comp as f32);
                }
                let mut pooled = vec![0.0f32; idx_d];
                rms_norm_plus1_vec(&mean, &ik_norm_w, &mut pooled);
                apply_rope_inplace(&mut pooled, g_start, &self.inv_freq);
                pooled_cache.extend_from_slice(&pooled);
            }
        }

        // Compute causal QSA attention per token (parallel across tokens).
        let q_scale = 1.0f64 / (hd as f64).sqrt();
        let idx_scale = 1.0f32 / (idx_d as f32).sqrt();
        let groups_per_kv = qh_n / kvh_n; // 8

        let token_outs: Vec<Vec<f32>> = (0..s)
            .into_par_iter()
            .map(|t| {
                let pos = pos0 + t;
                let complete_blocks = (pos + 1) / comp;
                // Select complete blocks via QSA indexer if above budget; otherwise keep all complete blocks.
                let mut selected_cells: Vec<usize> = Vec::new();
                if complete_blocks <= max_blocks {
                    for c in 0..=pos {
                        selected_cells.push(c);
                    }
                } else {
                    let mut scored: Vec<(f32, usize)> = (0..complete_blocks)
                        .map(|g| {
                            let pk = &pooled_cache[g * idx_d..(g + 1) * idx_d];
                            let mut sum = 0.0f32;
                            for h in 0..idx_h {
                                let iq = &iq_all[(t * idx_h + h) * idx_d..(t * idx_h + h + 1) * idx_d];
                                let mut dot = 0.0f32;
                                for d in 0..idx_d {
                                    dot += iq[d] * pk[d];
                                }
                                if dot > 0.0 {
                                    sum += dot;
                                }
                            }
                            (sum * idx_scale, g)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    scored.truncate(max_blocks);
                    scored.sort_by_key(|&(_, g)| g);
                    for (_, g) in scored {
                        for j in 0..comp {
                            selected_cells.push(g * comp + j);
                        }
                    }
                    for c in complete_blocks * comp..=pos {
                        selected_cells.push(c);
                    }
                }

                let mut out_t = vec![0.0f32; qh_n * hd];
                let mut scores = vec![0.0f64; selected_cells.len()];
                for h in 0..qh_n {
                    let kvh = h / groups_per_kv;
                    let q_vec = &q_all[(t * qh_n + h) * hd..(t * qh_n + h + 1) * hd];
                    let g_vec = &gate_all[(t * qh_n + h) * hd..(t * qh_n + h + 1) * hd];

                    let mut max_s = f64::NEG_INFINITY;
                    for (si, &cell) in selected_cells.iter().enumerate() {
                        let k_vec = &kv_cache[cell * kv_row_len + kvh * hd..cell * kv_row_len + (kvh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(q_vec[d]) * f64::from(k_vec[d]);
                        }
                        let sc = dot * q_scale;
                        scores[si] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut denom = 0.0f64;
                    for sc in &mut scores {
                        let w = (*sc - max_s).exp();
                        *sc = w;
                        denom += w;
                    }
                    let inv_denom = 1.0 / denom;
                    let mut acc = vec![0.0f64; hd];
                    for (si, &cell) in selected_cells.iter().enumerate() {
                        let w = scores[si] * inv_denom;
                        let v_vec = &kv_cache
                            [cell * kv_row_len + (kvh_n + kvh) * hd..cell * kv_row_len + (kvh_n + kvh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += w * f64::from(v_vec[d]);
                        }
                    }
                    let dst = &mut out_t[h * hd..(h + 1) * hd];
                    for d in 0..hd {
                        dst[d] = (acc[d] as f32) * sigmoid(g_vec[d]);
                    }
                }
                out_t
            })
            .collect();

        let mut attn_flat = vec![0.0f32; s * qh_n * hd];
        for (t, row) in token_outs.iter().enumerate() {
            attn_flat[t * qh_n * hd..(t + 1) * qh_n * hd].copy_from_slice(row);
        }
        Ok(linear(&attn_flat, &w_o, s, qh_n * hd, embd))
    }

    fn run_moe(&self, mixed: &[f32], prefix: &str) -> Result<Vec<f32>, String> {
        let s = mixed.len() / EMBD as usize;
        let embd = EMBD as usize;
        let n_exp = EXPERTS as usize;
        let top_k = TOP_K as usize;
        let ff = MOE_INTERMEDIATE as usize;
        let s_ff = SHARED_INTERMEDIATE as usize;

        // 1. Router logits -> softmax -> top-8 -> renormalize.
        let w_gate = self.read_f32_tensor(&format!("{prefix}gate.weight"))?;
        let router_logits = linear(mixed, &w_gate, s, embd, n_exp);

        let mut expert_tokens: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for t in 0..s {
            let row = &router_logits[t * n_exp..(t + 1) * n_exp];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_l).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut probs: Vec<(usize, f32)> = exps.iter().enumerate().map(|(e, &v)| (e, v / sum)).collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            probs.truncate(top_k);
            let top_sum: f32 = probs.iter().map(|&(_, w)| w).sum();
            for &mut (e, ref mut w) in &mut probs {
                *w /= top_sum;
                expert_tokens.entry(e).or_default().push((t, *w));
            }
        }

        // 2. Run ONLY the hit experts (read + FP8-expand in parallel!).
        let hits: Vec<(usize, Vec<(usize, f32)>)> = expert_tokens.into_iter().collect();
        type TokenExpertPartials = Vec<(usize, Vec<f32>)>;
        let partials: Result<Vec<TokenExpertPartials>, String> = hits
            .into_par_iter()
            .map(|(e, assignments)| {
                let ep = format!("{prefix}experts.{e}.");
                let w_g = self.read_fp8_expanded(
                    &format!("{ep}gate_proj.weight"),
                    &format!("{ep}gate_proj.weight_scale_inv"),
                )?;
                let w_u =
                    self.read_fp8_expanded(&format!("{ep}up_proj.weight"), &format!("{ep}up_proj.weight_scale_inv"))?;
                let w_d = self.read_fp8_expanded(
                    &format!("{ep}down_proj.weight"),
                    &format!("{ep}down_proj.weight_scale_inv"),
                )?;

                let mut res = Vec::with_capacity(assignments.len());
                let mut h = vec![0.0f32; ff];
                let mut y = vec![0.0f32; embd];
                for (t, weight) in assignments {
                    let x = &mixed[t * embd..(t + 1) * embd];
                    for r in 0..ff {
                        let g = dot_f32(x, &w_g[r * embd..(r + 1) * embd]);
                        let u = dot_f32(x, &w_u[r * embd..(r + 1) * embd]);
                        h[r] = silu(g) * u;
                    }
                    for r in 0..embd {
                        y[r] = dot_f32(&h, &w_d[r * ff..(r + 1) * ff]) * weight;
                    }
                    res.push((t, y.clone()));
                }
                Ok(res)
            })
            .collect();

        let mut out = vec![0.0f32; s * embd];
        for batch in partials? {
            for (t, y) in batch {
                let dst = &mut out[t * embd..(t + 1) * embd];
                for d in 0..embd {
                    dst[d] += y[d];
                }
            }
        }

        // 3. Shared expert + sigmoid gate.
        let sw_g = self.read_f32_tensor(&format!("{prefix}shared_expert.gate_proj.weight"))?;
        let sw_u = self.read_f32_tensor(&format!("{prefix}shared_expert.up_proj.weight"))?;
        let sw_d = self.read_f32_tensor(&format!("{prefix}shared_expert.down_proj.weight"))?;
        let sw_gate = self.read_f32_tensor(&format!("{prefix}shared_expert_gate.weight"))?;

        let sh_g = linear(mixed, &sw_g, s, embd, s_ff);
        let sh_u = linear(mixed, &sw_u, s, embd, s_ff);
        let mut sh_h = vec![0.0f32; s * s_ff];
        for i in 0..sh_h.len() {
            sh_h[i] = silu(sh_g[i]) * sh_u[i];
        }
        let sh_y = linear(&sh_h, &sw_d, s, s_ff, embd);
        let sh_gate = linear(mixed, &sw_gate, s, embd, 1);

        for t in 0..s {
            let g = sigmoid(sh_gate[t]);
            let dst = &mut out[t * embd..(t + 1) * embd];
            let src = &sh_y[t * embd..(t + 1) * embd];
            for d in 0..embd {
                dst[d] += g * src[d];
            }
        }
        Ok(out)
    }

    fn run_lm_head(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let info = self
            .shards
            .get("lm_head.weight")
            .ok_or_else(|| "missing lm_head.weight".to_owned())?;
        let embd = EMBD as usize;
        if info.dtype != TensorDtype::Bf16 || info.shape != [VOCAB as usize, embd] {
            return Err(format!(
                "lm_head.weight: expected BF16 [{VOCAB}, {embd}], got {:?} {:?}",
                info.dtype, info.shape
            ));
        }
        let mut raw = vec![0u8; info.n_bytes() as usize];
        self.shards
            .read_tensor_into("lm_head.weight", &mut raw)
            .map_err(|e| e.to_string())?;
        let row_bytes = embd * 2;
        let logits: Vec<f32> = raw
            .par_chunks_exact(row_bytes)
            .map(|row| {
                let (chunks, _) = row.as_chunks::<2>();
                let mut acc = 0.0f32;
                for (&xv, &c) in x.iter().zip(chunks) {
                    acc += xv * bf16_to_f32(u16::from_le_bytes(c));
                }
                acc
            })
            .collect();
        Ok(logits)
    }
}

fn update_ple_hist(hist: &mut [u32; 2], tokens: &[u32]) {
    match tokens.len() {
        0 => {}
        1 => {
            hist[0] = hist[1];
            hist[1] = tokens[0];
        }
        n => {
            hist[0] = tokens[n - 2];
            hist[1] = tokens[n - 1];
        }
    }
}

fn hc_inject(hidden: &mut [f32], block_out: &[f32], inj: &[f32], s: usize) {
    let embd = EMBD as usize;
    let hc = HC_COUNT as usize;
    let hc_dim = HC_DIM as usize;
    for t in 0..s {
        let b = &block_out[t * embd..(t + 1) * embd];
        for stream in 0..hc {
            let scale = inj[t * hc + stream];
            let dst = &mut hidden[t * hc_dim + stream * embd..t * hc_dim + (stream + 1) * embd];
            for d in 0..embd {
                dst[d] += b[d] * scale;
            }
        }
    }
}

fn grouped_rms_norm_plus1(x: &[f32], w: &[f32], out: &mut [f32], s: usize, groups: usize, group_size: usize) {
    let width = groups * group_size;
    for t in 0..s {
        for g in 0..groups {
            let off = t * width + g * group_size;
            let w_off = g * group_size;
            rms_norm_plus1_vec(
                &x[off..off + group_size],
                &w[w_off..w_off + group_size],
                &mut out[off..off + group_size],
            );
        }
    }
}

fn rms_norm_plus1_vec(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let var = x.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
    let r = 1.0f32 / (var + RMS_EPS).sqrt();
    for i in 0..d {
        out[i] = x[i] * r * (1.0 + w[i]);
    }
}

fn apply_rope_inplace(vec: &mut [f32], pos: usize, inv_freq: &[f64]) {
    let half = inv_freq.len(); // 32
    let p = pos as f64;
    for (i, &freq) in inv_freq.iter().enumerate() {
        let angle = p * freq;
        let cos = angle.cos() as f32;
        let sin = angle.sin() as f32;
        let a = vec[i];
        let b = vec[i + half];
        vec[i] = a * cos - b * sin;
        vec[i + half] = b * cos + a * sin;
    }
}

/// Depthwise causal conv1d with dilation and SiLU activation, updating `state` (`[state_len * channels]`, oldest first).
fn depthwise_causal_conv1d(
    x: &[f32],
    state: &mut [f32],
    weight: &[f32],
    s: usize,
    channels: usize,
    kernel: usize,
    dilation: usize,
) -> Vec<f32> {
    let state_len = (kernel - 1) * dilation;
    debug_assert_eq!(state.len(), state_len * channels);
    debug_assert_eq!(weight.len(), channels * kernel);

    let ext = |t_ext: usize, c: usize| -> f32 {
        if t_ext < state_len {
            state[t_ext * channels + c]
        } else {
            x[(t_ext - state_len) * channels + c]
        }
    };

    let mut out = vec![0.0f32; s * channels];
    for t in 0..s {
        for c in 0..channels {
            let wc = &weight[c * kernel..(c + 1) * kernel];
            let mut acc = 0.0f32;
            for (j, &wj) in wc.iter().enumerate() {
                acc += wj * ext(t + j * dilation, c);
            }
            out[t * channels + c] = silu(acc);
        }
    }

    // Update trailing `state_len` raw (pre-SiLU) taps.
    let mut new_state = vec![0.0f32; state_len * channels];
    for i in 0..state_len {
        for c in 0..channels {
            new_state[i * channels + c] = ext(s + i, c);
        }
    }
    state.copy_from_slice(&new_state);
    out
}

fn linear(x: &[f32], w: &[f32], s: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * out_dim];
    if out_dim >= 256 {
        out.par_chunks_mut(out_dim).enumerate().for_each(|(t, dst)| {
            let xr = &x[t * in_dim..(t + 1) * in_dim];
            for (r, slot) in dst.iter_mut().enumerate() {
                *slot = dot_f32(xr, &w[r * in_dim..(r + 1) * in_dim]);
            }
        });
    } else {
        for t in 0..s {
            let xr = &x[t * in_dim..(t + 1) * in_dim];
            let dst = &mut out[t * out_dim..(t + 1) * out_dim];
            for (r, slot) in dst.iter_mut().enumerate() {
                *slot = dot_f32(xr, &w[r * in_dim..(r + 1) * in_dim]);
            }
        }
    }
    out
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// Columns of `lm_head` (`EMBD`): the only `K` of the device `int8 g128` matmul.
const INT8_K: usize = EMBD as usize;

/// Bit-exact host model of one output of the device `int8 g128` matmul (`op_mm` with `INT8_G128`,
/// `mm_int8_rows` in `hip/src/ops/mm.h`): row `codes` (`[2048]` i8 bits), its `[16]` f16 scales and one
/// activation row `x` (`[2048]` f32). The device arithmetic, in order:
/// 1. Lane `l` (`0..32`) of a wave owns the two 32-column units `u = l` and `u = l + 32`. Unit `u` lies in scale
///    group `u / 4`.
/// 2. For each unit: `p = +0`, then `p = fma(f32(code[32u + e]), x[32u + e], p)` for `e = 0..32` (the int8 to f32
///    conversion is exact).
/// 3. `acc = +0`, then `acc = fma(p_l, f32(scale[l / 4]), acc)`, then `acc = fma(p_{l+32}, f32(scale[(l+32) / 4]),
///    acc)` (the f16 to f32 conversion is exact).
/// 4. `wave_sum`: for `off` in `16, 8, 4, 2, 1`, every lane does `acc = acc + acc[lane ^ off]`; the result is lane 0.
///
/// Every step is one IEEE f32 rounding with a fixed order, so the device bits equal this function's bits for any
/// token count `t` of the stage (`tests/hip_int8_head.rs` checks this on the GPU).
pub fn int8_g128_dot(codes: &[u8], scales: &[u16], x: &[f32]) -> f32 {
    assert!(
        codes.len() == INT8_K && scales.len() == INT8_K / 128 && x.len() == INT8_K,
        "int8_g128_dot: want 2048 codes, 16 scales and 2048 activations; got {}, {}, {}",
        codes.len(),
        scales.len(),
        x.len()
    );
    let mut lanes = [0.0f32; 32];
    for (l, lane) in lanes.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for u in [l, l + 32] {
            let mut p = 0.0f32;
            for k in 32 * u..32 * u + 32 {
                p = f32::from(codes[k] as i8).mul_add(x[k], p);
            }
            acc = p.mul_add(crate::formats::f16_to_f32(scales[u / 4]), acc);
        }
        *lane = acc;
    }
    for off in [16, 8, 4, 2, 1] {
        let prev = lanes;
        for (l, lane) in lanes.iter_mut().enumerate() {
            *lane = prev[l] + prev[l ^ off];
        }
    }
    lanes[0]
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_g128_dot_follows_the_device_unit_and_lane_order() {
        // One nonzero unit u: the result is exactly round(p_u * scale), whatever the lane order.
        let mut codes = vec![0u8; 2048];
        let mut x = vec![0.0f32; 2048];
        let scales: Vec<u16> = (0..16).map(|g| 0x3C00 + g as u16).collect(); // 1.0, 1.000977, ...
        for e in 0..32 {
            codes[32 * 37 + e] = (e as i8 - 16) as u8;
            x[32 * 37 + e] = 0.1 * e as f32 + 0.013;
        }
        let mut p = 0.0f32;
        for e in 0..32 {
            p = f32::from(e as i8 - 16).mul_add(x[32 * 37 + e], p);
        }
        let want = p * crate::formats::f16_to_f32(scales[37 / 4]);
        assert_eq!(int8_g128_dot(&codes, &scales, &x).to_bits(), want.to_bits());

        // Values that round differently in another order: 1e8 in lane 0, -1e8 in lane 16 and +1 in the 30 other
        // lanes. The butterfly adds lane 0 and lane 16 first (exactly 0), so every +1 survives: 30. A plain
        // left-to-right sum over the columns loses the 15 terms between 1e8 and -1e8 (the f32 step at 1e8 is 8).
        let mut codes = vec![0u8; 2048];
        let mut x = vec![0.0f32; 2048];
        let ones = vec![0x3C00u16; 16];
        codes[0] = 1;
        x[0] = 1.0e8;
        codes[32 * 16] = 1;
        x[32 * 16] = -1.0e8;
        for l in (1..32).filter(|&l| l != 16) {
            codes[32 * l] = 1;
            x[32 * l] = 1.0;
        }
        assert_eq!(int8_g128_dot(&codes, &ones, &x), 30.0);
        let naive: f32 = codes.iter().zip(&x).map(|(&c, &v)| f32::from(c as i8) * v).sum();
        assert_eq!(naive, 15.0, "the test values must depend on the order");
    }

    #[test]
    fn dilated_causal_conv1d_split_equals_full_sequence() {
        let channels = 4;
        let kernel = 4;
        let dilation = 3;
        let state_len = (kernel - 1) * dilation;
        let w: Vec<f32> = (0..channels * kernel).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let x: Vec<f32> = (0..12 * channels).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();

        let mut st_full = vec![0.0f32; state_len * channels];
        let y_full = depthwise_causal_conv1d(&x, &mut st_full, &w, 12, channels, kernel, dilation);

        let mut st_split = vec![0.0f32; state_len * channels];
        let y1 = depthwise_causal_conv1d(&x[..5 * channels], &mut st_split, &w, 5, channels, kernel, dilation);
        let y2 = depthwise_causal_conv1d(&x[5 * channels..], &mut st_split, &w, 7, channels, kernel, dilation);

        assert_eq!(st_full, st_split);
        let mut joined = y1;
        joined.extend(y2);
        assert_eq!(y_full, joined);
    }
}
