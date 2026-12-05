//! 27-layer ViT (`model.visual.*`) weights, GPU workspace/runner, and pure-Rust CPU host reference for Qwen4-35B-A3B.

#![allow(dead_code)]

use std::path::Path;

use rayon::prelude::*;

use crate::binding::Binding;
use crate::context::Copy;
use crate::formats::bf16_to_f32;
use crate::safetensors::ShardedSafetensors;

/// ViT architectural constants (`config.json` -> `vision_config`).
pub const VIS_DEPTH: usize = 27;
pub const VIS_DIM: usize = 1152;
pub const VIS_HEADS: usize = 16;
pub const VIS_HEAD_DIM: usize = VIS_DIM / VIS_HEADS; // 72
pub const VIS_MLP: usize = 4304;
pub const VIS_POS_SIDE: usize = 48;
pub const VIS_POS_ENTRIES: usize = VIS_POS_SIDE * VIS_POS_SIDE; // 2304
pub const VIS_PATCH_PX: usize = 16;
pub const VIS_MERGE: usize = 2;
pub const VIS_TEMPORAL: usize = 2;
pub const VIS_PATCH_DIM: usize = 3 * VIS_TEMPORAL * VIS_PATCH_PX * VIS_PATCH_PX; // 1536
pub const VIS_MERGER_DIM: usize = VIS_DIM * VIS_MERGE * VIS_MERGE; // 4608
pub const VIS_OUT_DIM: usize = 2048;

/// Maximum single-image capacity supported by the persistent ViT device workspace (`1024 × 1024` px = 1,024 tokens).
pub const VIS_MAX_TOKENS: usize = 1024;
pub const VIS_MAX_PATCHES: usize = VIS_MAX_TOKENS * VIS_MERGE * VIS_MERGE; // 4096

/// Chunk sizes for token-independent stages so `qkv` (`54 MiB`) doubles as scratch for patch input, MLP, and merger.
const PATCH_EMBED_CHUNK: usize = 4096;
const MLP_CHUNK: usize = 2048;
const MERGER_CHUNK: usize = 1024;

const _: () = {
    let qkv_floats = VIS_MAX_PATCHES * 3 * VIS_DIM;
    assert!(PATCH_EMBED_CHUNK * VIS_PATCH_DIM <= qkv_floats);
    assert!(MLP_CHUNK * VIS_MLP <= qkv_floats);
    assert!(MERGER_CHUNK * VIS_MERGER_DIM <= qkv_floats);
};

/// Device bytes of the 4 persistent ViT workspace buffers (`h`, `norm`, `qkv`, `held_out` = 98 MiB).
pub const VIS_WORKSPACE_BYTES: u64 = (VIS_MAX_PATCHES as u64 * VIS_DIM as u64 * 4)
    + (VIS_MAX_PATCHES as u64 * VIS_DIM as u64 * 4)
    + (VIS_MAX_PATCHES as u64 * (3 * VIS_DIM) as u64 * 4)
    + (VIS_MAX_TOKENS as u64 * VIS_OUT_DIM as u64 * 4);

/// Total mandatory `"vision"` device bytes declared in `Limits::memory` (sealed BF16 weights + workspace + margin).
pub fn vision_declared_bytes() -> u64 {
    crate::arena::planned_vision_arena_bytes() + VIS_WORKSPACE_BYTES + (16 << 20)
}

/// Device pointers for one ViT transformer block (`model.visual.blocks.{i}.*`, all row-major BF16).
pub(crate) struct VisionBlockWeights {
    pub norm1_w: *const u16,
    pub norm1_b: *const u16,
    pub qkv_w: *const u16,
    pub qkv_b: *const u16,
    pub proj_w: *const u16,
    pub proj_b: *const u16,
    pub norm2_w: *const u16,
    pub norm2_b: *const u16,
    pub fc1_w: *const u16,
    pub fc1_b: *const u16,
    pub fc2_w: *const u16,
    pub fc2_b: *const u16,
}

/// Device pointers for all 333 `model.visual.*` tensors inside the sealed vision arena.
pub(crate) struct VisionWeights {
    pub patch_w: *const u16,
    pub patch_b: *const u16,
    pub pos_embed: *const u16,
    pub blocks: Vec<VisionBlockWeights>,
    pub merger_norm_w: *const u16,
    pub merger_norm_b: *const u16,
    pub merger_fc1_w: *const u16,
    pub merger_fc1_b: *const u16,
    pub merger_fc2_w: *const u16,
    pub merger_fc2_b: *const u16,
}

/// Persistent device workspace for running `model.visual.*` and holding the last image's `[T_img, 2048]` rows.
pub(crate) struct VisionWorkspace {
    pub h: *mut f32,        // [VIS_MAX_PATCHES, 1152]
    pub norm: *mut f32,     // [VIS_MAX_PATCHES, 1152] (reused as attn_out)
    pub qkv: *mut f32,      // [VIS_MAX_PATCHES, 3456] (reused as patch_in, mlp_hid, merger_hid)
    pub held_out: *mut f32, // [VIS_MAX_TOKENS, 2048]
}

impl VisionWorkspace {
    pub(crate) unsafe fn new(binding: &Binding) -> Result<Self, String> {
        let h_bytes = (VIS_MAX_PATCHES * VIS_DIM * 4) as u64;
        let qkv_bytes = (VIS_MAX_PATCHES * 3 * VIS_DIM * 4) as u64;
        let out_bytes = (VIS_MAX_TOKENS * VIS_OUT_DIM * 4) as u64;

        let alloc = |bytes: u64, what: &str| -> Result<*mut f32, String> {
            let p = unsafe { (binding.rt_malloc)(bytes) } as *mut f32;
            if p.is_null() {
                return Err(format!("qwen4_rt_malloc({bytes}) failed for vision {what}"));
            }
            unsafe { (binding.rt_memset)(p.cast(), 0, bytes) };
            Ok(p)
        };

        let h = alloc(h_bytes, "h")?;
        let norm = match alloc(h_bytes, "norm") {
            Ok(p) => p,
            Err(e) => {
                unsafe { (binding.rt_free)(h.cast()) };
                return Err(e);
            }
        };
        let qkv = match alloc(qkv_bytes, "qkv") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(norm.cast());
                    (binding.rt_free)(h.cast());
                }
                return Err(e);
            }
        };
        let held_out = match alloc(out_bytes, "held_out") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(qkv.cast());
                    (binding.rt_free)(norm.cast());
                    (binding.rt_free)(h.cast());
                }
                return Err(e);
            }
        };
        Ok(Self { h, norm, qkv, held_out })
    }

    pub(crate) unsafe fn free(self, binding: &Binding) {
        unsafe {
            (binding.rt_free)(self.held_out.cast());
            (binding.rt_free)(self.qkv.cast());
            (binding.rt_free)(self.norm.cast());
            (binding.rt_free)(self.h.cast());
        }
    }

    /// Run the 27-layer ViT + patch merger on GPU for one image of `(grid_h, grid_w)` patches.
    /// Writes `[grid_h * grid_w / 4, 2048]` f32 rows into `self.held_out`.
    pub(crate) unsafe fn run(
        &mut self,
        binding: &Binding,
        w: &VisionWeights,
        grid_h: u32,
        grid_w: u32,
        patch_values: &[f32],
        fast_mm: bool,
    ) -> Result<*const f32, String> {
        let p = (grid_h as usize) * (grid_w as usize);
        if p == 0 || !grid_h.is_multiple_of(2) || !grid_w.is_multiple_of(2) || p > VIS_MAX_PATCHES {
            return Err(format!(
                "invalid Qwen4 vision grid {grid_h}x{grid_w} ({p} patches, max {VIS_MAX_PATCHES})"
            ));
        }
        if patch_values.len() != p * VIS_PATCH_DIM {
            return Err(format!(
                "vision patch buffer has {} floats, expected {} for {grid_h}x{grid_w}",
                patch_values.len(),
                p * VIS_PATCH_DIM
            ));
        }
        let fast = u32::from(fast_mm);
        let t_img = p / (VIS_MERGE * VIS_MERGE);

        unsafe {
            // 1. Patch embedding (chunked H2D into `qkv` staging -> `h`).
            let mut p0 = 0usize;
            while p0 < p {
                let cn = (p - p0).min(PATCH_EMBED_CHUNK);
                let src = &patch_values[p0 * VIS_PATCH_DIM..(p0 + cn) * VIS_PATCH_DIM];
                (binding.rt_memcpy)(
                    self.qkv.cast(),
                    src.as_ptr().cast(),
                    std::mem::size_of_val(src) as u64,
                    Copy::HostToDevice as u32,
                );
                (binding.vis_gemm_bf16)(
                    w.patch_w,
                    w.patch_b,
                    self.qkv,
                    self.h.add(p0 * VIS_DIM),
                    cn as u32,
                    VIS_DIM as u32,
                    VIS_PATCH_DIM as u32,
                    0,
                    fast,
                );
                p0 += cn;
            }

            // 2. Bilinear position embedding add (`align_corners=True`, `48x48`, `merge=2`).
            (binding.vis_pos_embed_add)(self.h, w.pos_embed, grid_h, grid_w);

            // 3. 27 ViT blocks.
            for blk in &w.blocks {
                (binding.vis_layernorm)(self.h, self.norm, blk.norm1_w, blk.norm1_b, p as u32, VIS_DIM as u32);
                (binding.vis_gemm_bf16)(
                    blk.qkv_w,
                    blk.qkv_b,
                    self.norm,
                    self.qkv,
                    p as u32,
                    (3 * VIS_DIM) as u32,
                    VIS_DIM as u32,
                    0,
                    fast,
                );
                (binding.vis_rope_qkv)(self.qkv, grid_h, grid_w);
                (binding.vis_attn)(self.qkv, self.norm, p as u32);
                (binding.vis_gemm_bf16)(
                    blk.proj_w,
                    blk.proj_b,
                    self.norm,
                    self.h,
                    p as u32,
                    VIS_DIM as u32,
                    VIS_DIM as u32,
                    3, // residual add into h
                    fast,
                );

                (binding.vis_layernorm)(self.h, self.norm, blk.norm2_w, blk.norm2_b, p as u32, VIS_DIM as u32);
                let mut m0 = 0usize;
                while m0 < p {
                    let cn = (p - m0).min(MLP_CHUNK);
                    (binding.vis_gemm_bf16)(
                        blk.fc1_w,
                        blk.fc1_b,
                        self.norm.add(m0 * VIS_DIM),
                        self.qkv,
                        cn as u32,
                        VIS_MLP as u32,
                        VIS_DIM as u32,
                        1, // gelu_pytorch_tanh
                        fast,
                    );
                    (binding.vis_gemm_bf16)(
                        blk.fc2_w,
                        blk.fc2_b,
                        self.qkv,
                        self.h.add(m0 * VIS_DIM),
                        cn as u32,
                        VIS_DIM as u32,
                        VIS_MLP as u32,
                        3, // residual add into h
                        fast,
                    );
                    m0 += cn;
                }
            }

            // 4. Patch merger: LayerNorm(1152) -> reshape [T_img, 4608] -> fc1(4608->4608) + erf GELU -> fc2(4608->2048).
            (binding.vis_layernorm)(
                self.h,
                self.norm,
                w.merger_norm_w,
                w.merger_norm_b,
                p as u32,
                VIS_DIM as u32,
            );
            let mut t0 = 0usize;
            while t0 < t_img {
                let cn = (t_img - t0).min(MERGER_CHUNK);
                (binding.vis_gemm_bf16)(
                    w.merger_fc1_w,
                    w.merger_fc1_b,
                    self.norm.add(t0 * VIS_MERGER_DIM),
                    self.qkv,
                    cn as u32,
                    VIS_MERGER_DIM as u32,
                    VIS_MERGER_DIM as u32,
                    2, // exact erf GELU
                    fast,
                );
                (binding.vis_gemm_bf16)(
                    w.merger_fc2_w,
                    w.merger_fc2_b,
                    self.qkv,
                    self.held_out.add(t0 * VIS_OUT_DIM),
                    cn as u32,
                    VIS_OUT_DIM as u32,
                    VIS_MERGER_DIM as u32,
                    0,
                    fast,
                );
                t0 += cn;
            }
            (binding.vis_sync)();
        }
        Ok(self.held_out as *const f32)
    }
}

// ---- Pure-Rust f32 CPU host reference for oracle verification ----

fn read_bf16_f32(st: &ShardedSafetensors, name: &str) -> Result<Vec<f32>, String> {
    let info = st.get(name).ok_or_else(|| format!("missing vision tensor {name}"))?;
    let mut raw = vec![0u8; info.n_bytes() as usize];
    st.read_tensor_into(name, &mut raw).map_err(|e| e.to_string())?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect())
}

fn host_linear(x: &[f32], w: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    y.par_chunks_mut(n).enumerate().for_each(|(row, out)| {
        let xr = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let wr = &w[col * k..(col + 1) * k];
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += f64::from(xr[i]) * f64::from(wr[i]);
            }
            out[col] = acc as f32 + b[col];
        }
    });
    y
}

fn host_layernorm(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * dim];
    y.par_chunks_mut(dim).zip(x.par_chunks(dim)).for_each(|(yr, xr)| {
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
        let var = xr.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for d in 0..dim {
            yr[d] = ((f64::from(xr[d]) - mean) * inv) as f32 * w[d] + b[d];
        }
    });
    y
}

fn host_gelu_tanh(v: f32) -> f32 {
    let x = f64::from(v);
    let c = (2.0 / std::f64::consts::PI).sqrt();
    (0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())) as f32
}

fn host_erf(x: f64) -> f64 {
    let z = x.abs();
    let e = if z < 3.0 {
        let (mut term, mut sum, mut n) = (z, z, 0u32);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1;
            term *= -z * z / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        let mut f = z;
        for k in (1..=60).rev() {
            f = z + (f64::from(k) / 2.0) / f;
        }
        1.0 - (-z * z).exp() / std::f64::consts::PI.sqrt() / f
    };
    if x < 0.0 { -e } else { e }
}

fn host_gelu_erf(v: f32) -> f32 {
    (0.5 * f64::from(v) * (1.0 + host_erf(f64::from(v) / std::f64::consts::SQRT_2))) as f32
}

/// Pure-Rust f32 CPU forward of `model.visual.*`, producing `[grid_h * grid_w / 4, 2048]` f32 rows.
pub fn host_vision_forward(
    model_dir: &Path,
    grid_h: usize,
    grid_w: usize,
    patch_values: &[f32],
) -> Result<Vec<f32>, String> {
    let st = ShardedSafetensors::open_dir(model_dir).map_err(|e| e.to_string())?;
    let p = grid_h * grid_w;
    assert_eq!(patch_values.len(), p * VIS_PATCH_DIM);

    let patch_w = read_bf16_f32(&st, "model.visual.patch_embed.proj.weight")?;
    let patch_b = read_bf16_f32(&st, "model.visual.patch_embed.proj.bias")?;
    let pos_embed = read_bf16_f32(&st, "model.visual.pos_embed.weight")?;

    let mut h = host_linear(patch_values, &patch_w, &patch_b, p, VIS_DIM, VIS_PATCH_DIM);

    // Bilinear align_corners=True pos_embed add in spatial-merge-block order.
    let blocks_w = grid_w / VIS_MERGE;
    let patch_rc = |idx: usize| -> (usize, usize) {
        let tok = idx / 4;
        let inner = idx % 4;
        ((tok / blocks_w) * 2 + inner / 2, (tok % blocks_w) * 2 + inner % 2)
    };
    for idx in 0..p {
        let (row, col) = patch_rc(idx);
        let src_h = (row as f32) * ((VIS_POS_SIDE - 1) as f32) / ((grid_h - 1).max(1) as f32);
        let src_w = (col as f32) * ((VIS_POS_SIDE - 1) as f32) / ((grid_w - 1).max(1) as f32);
        let fh = src_h.floor();
        let fw = src_w.floor();
        let h0 = fh as usize;
        let w0 = fw as usize;
        let h1 = (h0 + 1).min(VIS_POS_SIDE - 1);
        let w1 = (w0 + 1).min(VIS_POS_SIDE - 1);
        let dh = src_h - fh;
        let dw = src_w - fw;
        let taps = [
            (h0 * VIS_POS_SIDE + w0, (1.0 - dh) * (1.0 - dw)),
            (h0 * VIS_POS_SIDE + w1, (1.0 - dh) * dw),
            (h1 * VIS_POS_SIDE + w0, dh * (1.0 - dw)),
            (h1 * VIS_POS_SIDE + w1, dh * dw),
        ];
        let out = &mut h[idx * VIS_DIM..(idx + 1) * VIS_DIM];
        for (ti, wt) in taps {
            let pe = &pos_embed[ti * VIS_DIM..(ti + 1) * VIS_DIM];
            for d in 0..VIS_DIM {
                out[d] += pe[d] * wt;
            }
        }
    }

    let inv_freq: [f32; 18] = std::array::from_fn(|k| 1.0f32 / 10_000.0f32.powf((2 * k) as f32 / 36.0));
    let scale = 1.0f32 / (VIS_HEAD_DIM as f32).sqrt();

    for l in 0..VIS_DEPTH {
        let lp = format!("model.visual.blocks.{l}.");
        let n1w = read_bf16_f32(&st, &format!("{lp}norm1.weight"))?;
        let n1b = read_bf16_f32(&st, &format!("{lp}norm1.bias"))?;
        let qkvw = read_bf16_f32(&st, &format!("{lp}attn.qkv.weight"))?;
        let qkvb = read_bf16_f32(&st, &format!("{lp}attn.qkv.bias"))?;
        let pw = read_bf16_f32(&st, &format!("{lp}attn.proj.weight"))?;
        let pb = read_bf16_f32(&st, &format!("{lp}attn.proj.bias"))?;
        let n2w = read_bf16_f32(&st, &format!("{lp}norm2.weight"))?;
        let n2b = read_bf16_f32(&st, &format!("{lp}norm2.bias"))?;
        let fc1w = read_bf16_f32(&st, &format!("{lp}mlp.linear_fc1.weight"))?;
        let fc1b = read_bf16_f32(&st, &format!("{lp}mlp.linear_fc1.bias"))?;
        let fc2w = read_bf16_f32(&st, &format!("{lp}mlp.linear_fc2.weight"))?;
        let fc2b = read_bf16_f32(&st, &format!("{lp}mlp.linear_fc2.bias"))?;

        let xn = host_layernorm(&h, &n1w, &n1b, p, VIS_DIM);
        let mut qkv = host_linear(&xn, &qkvw, &qkvb, p, 3 * VIS_DIM, VIS_DIM);

        // 2D axial RoPE on Q and K.
        for idx in 0..p {
            let (row, col) = patch_rc(idx);
            let mut cos = [0.0f32; 36];
            let mut sin = [0.0f32; 36];
            for k in 0..18 {
                let fh = (row as f32) * inv_freq[k];
                let fw = (col as f32) * inv_freq[k];
                cos[k] = fh.cos();
                sin[k] = fh.sin();
                cos[18 + k] = fw.cos();
                sin[18 + k] = fw.sin();
            }
            for qk in 0..2 {
                for hd in 0..VIS_HEADS {
                    let base = (idx * 3 + qk) * VIS_DIM + hd * VIS_HEAD_DIM;
                    for j in 0..36 {
                        let a = qkv[base + j];
                        let b = qkv[base + 36 + j];
                        qkv[base + j] = a * cos[j] - b * sin[j];
                        qkv[base + 36 + j] = b * cos[j] + a * sin[j];
                    }
                }
            }
        }

        // Full bidirectional attention.
        let mut attn_out = vec![0.0f32; p * VIS_DIM];
        attn_out.par_chunks_mut(VIS_DIM).enumerate().for_each(|(qi, out_row)| {
            let mut scores = vec![0.0f32; p];
            for hd in 0..VIS_HEADS {
                let qp = &qkv[qi * 3 * VIS_DIM + hd * VIS_HEAD_DIM..][..VIS_HEAD_DIM];
                let mut m = f32::NEG_INFINITY;
                for (ki, sc) in scores.iter_mut().enumerate() {
                    let kp = &qkv[(ki * 3 + 1) * VIS_DIM + hd * VIS_HEAD_DIM..][..VIS_HEAD_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..VIS_HEAD_DIM {
                        dot += qp[d] * kp[d];
                    }
                    *sc = dot * scale;
                    if *sc > m {
                        m = *sc;
                    }
                }
                let mut sum = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - m).exp();
                    sum += *sc;
                }
                let inv = 1.0f32 / sum;
                let dst = &mut out_row[hd * VIS_HEAD_DIM..(hd + 1) * VIS_HEAD_DIM];
                for (ki, &sc) in scores.iter().enumerate() {
                    let wgt = sc * inv;
                    let vp = &qkv[(ki * 3 + 2) * VIS_DIM + hd * VIS_HEAD_DIM..][..VIS_HEAD_DIM];
                    for d in 0..VIS_HEAD_DIM {
                        dst[d] += wgt * vp[d];
                    }
                }
            }
        });

        let proj = host_linear(&attn_out, &pw, &pb, p, VIS_DIM, VIS_DIM);
        for (o, d) in h.iter_mut().zip(&proj) {
            *o += *d;
        }

        let xn2 = host_layernorm(&h, &n2w, &n2b, p, VIS_DIM);
        let mut hid = host_linear(&xn2, &fc1w, &fc1b, p, VIS_MLP, VIS_DIM);
        hid.par_iter_mut().for_each(|v| *v = host_gelu_tanh(*v));
        let mlp_out = host_linear(&hid, &fc2w, &fc2b, p, VIS_DIM, VIS_MLP);
        for (o, d) in h.iter_mut().zip(&mlp_out) {
            *o += *d;
        }
    }

    let mnw = read_bf16_f32(&st, "model.visual.merger.norm.weight")?;
    let mnb = read_bf16_f32(&st, "model.visual.merger.norm.bias")?;
    let m1w = read_bf16_f32(&st, "model.visual.merger.linear_fc1.weight")?;
    let m1b = read_bf16_f32(&st, "model.visual.merger.linear_fc1.bias")?;
    let m2w = read_bf16_f32(&st, "model.visual.merger.linear_fc2.weight")?;
    let m2b = read_bf16_f32(&st, "model.visual.merger.linear_fc2.bias")?;

    let t_img = p / (VIS_MERGE * VIS_MERGE);
    let mn = host_layernorm(&h, &mnw, &mnb, p, VIS_DIM);
    let mut m1 = host_linear(&mn, &m1w, &m1b, t_img, VIS_MERGER_DIM, VIS_MERGER_DIM);
    m1.par_iter_mut().for_each(|v| *v = host_gelu_erf(*v));
    Ok(host_linear(&m1, &m2w, &m2b, t_img, VIS_OUT_DIM, VIS_MERGER_DIM))
}
