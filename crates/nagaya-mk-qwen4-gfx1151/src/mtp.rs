//! Per-slot MTP speculative drafter state, per-step verify rewind buffers, and deterministic readout (`spec 6.14`).
//!
//! Qwen4-35B-A3B includes a 1-layer full-attention (QSA) + 256-expert FP8 MoE MTP module (`mtp.*`, ~0.91 GB) sharing
//! `embed_tokens` and `lm_head`. Input fusion takes the 4-stream `L39.out` residual (`[S, 8192]`) normalized by a
//! 1-group 8192-wide `+1` RMSNorm and projected per stream by shared `fc_hidden`, summed with broadcast
//! `fc_embedding(rms_norm(embed_tokens[next_tok], 1 + pre_fc_norm_embedding))`. Draft logits come from an E4M3 copy
//! of `lm_head` made at load (0.51 GB, one f32 scale per `[128, 128]` block); verify passes use the BF16 head. With
//! `QWEN4_HEAD8=1` the main head is int8 and drafts read it.

#![allow(dead_code)]

use crate::binding::Binding;
use crate::context::{Copy, Qwen4Context};
use crate::pass::RewindTargets;
use crate::spec::{
    self, DRAFT_MAX_K, GDN_CONV_BYTES, GDN_STATE_BYTES, HC_DIM, IDX_COMPRESS_RATIO, IDX_HEAD_DIM, MAX_VERIFY_ROWS,
    MTP_MAX_CHUNK, PLE_CONV_BYTES, QSA_HEAD_DIM, QSA_KV_HEADS, SlotClass,
};

/// Bytes per token in the 1-layer MTP QSA KV + indexer + pooled cache (`4,736 B/tok`).
pub const MTP_KV_PER_TOKEN_BYTES: u64 =
    2 * (QSA_KV_HEADS as u64) * (QSA_HEAD_DIM as u64) * 4 + (IDX_HEAD_DIM as u64) * 4 + (IDX_HEAD_DIM as u64);

/// Bytes of one `L39.out` 4-stream residual row (`8192 * 4 = 32 KiB`).
pub const H_ROW_BYTES: u64 = (HC_DIM as u64) * 4;

/// Bytes of per-slot MTP hidden-state staging (`last_h` + `prev_last_h` + `verify_h[MAX_VERIFY_ROWS]`).
pub const MTP_H_CACHE_BYTES: u64 = (2 + MAX_VERIFY_ROWS as u64) * H_ROW_BYTES;

/// Number of rewind snapshot slots per context (`1` pre-verify + `DRAFT_MAX_K` intermediate steps).
pub const REWIND_SLOTS: usize = 1 + DRAFT_MAX_K as usize;

/// Bytes of one full recurrent snapshot (`gdn_state` + `gdn_conv` + `ple_conv` = 66,158,592 B).
pub const ONE_REWIND_SNAP_BYTES: u64 = GDN_STATE_BYTES + GDN_CONV_BYTES + PLE_CONV_BYTES;

/// Total device bytes of per-slot rewind buffers (`4 * 66.16 MiB` = 264.6 MiB).
pub const REWIND_SLOT_BYTES: u64 = (REWIND_SLOTS as u64) * ONE_REWIND_SNAP_BYTES;

/// Shared MTP scratch bytes (`mtp_enorm`, `mtp_eproj`, `mtp_hin`, `mtp_hnorm`, `mtp_hproj`, `mtp_argmax` [1.9 KiB],
/// plus `mtp_h_save` `[MAX_PASS_TOKENS, HC_DIM]` = 8 MiB absorbed by the 32 MiB margin).
pub const MTP_SCRATCH_DECLARED_BYTES: u64 =
    (MTP_MAX_CHUNK as u64) * ((2 * spec::EMBD as u64 + 3 * HC_DIM as u64) * 4) + (32 << 20);

/// Per-slot device bytes needed by MTP (1-layer KV/idx/pooled + `h` staging + rewind snapshot ring).
pub fn mtp_slot_bytes(capacity: u32) -> u64 {
    let cap = u64::from(capacity);
    // Align each allocation upward to 4 KiB to match ROCm allocator granularity.
    let align = |b: u64| b.div_ceil(4096) * 4096;
    align(cap * MTP_KV_PER_TOKEN_BYTES) + align(MTP_H_CACHE_BYTES) + align(REWIND_SLOT_BYTES)
}

/// Total mandatory `"mtp"` device bytes declared in `Limits::memory` for `classes`. `head` is the `lm_head` storage
/// of the main arena: with `Int8G128` the MTP arena holds no draft head.
pub fn mtp_declared_bytes(classes: &[SlotClass], head: crate::arena::HeadFormat) -> u64 {
    let weights = crate::arena::planned_mtp_arena_bytes(head);
    let slots: u64 = classes
        .iter()
        .map(|c| u64::from(c.count) * mtp_slot_bytes(c.capacity))
        .sum();
    weights + slots + MTP_SCRATCH_DECLARED_BYTES
}

/// Metadata recorded during a verify pass so `Drafts::rewind(state, to)` can restore any `to` in `base..=end` bit-exact.
#[derive(Clone, Debug)]
pub(crate) struct VerifyWindow {
    /// Context token count immediately before the verify pass.
    pub base: u32,
    /// Context token count immediately after the verify pass (`base + tokens.len()`).
    pub end: u32,
    /// `ple_hist` immediately before the verify pass.
    pub prev_ple_hist: [i32; 2],
    /// `mrope_cursor` immediately before the verify pass.
    pub prev_mrope_cursor: u32,
    /// Tokens fed by the verify pass (`1..=MAX_VERIFY_ROWS`).
    pub tokens: Vec<i32>,
    /// MTP state immediately before the verify pass (for `to == base`).
    pub prev_has_last_h: bool,
    pub prev_mtp_n: u32,
    pub prev_mtp_base: u32,
}

impl VerifyWindow {
    /// Compute the exact `ple_hist` after keeping `kept = to - self.base` tokens of this verify pass.
    pub fn ple_hist_at(&self, to: u32) -> [i32; 2] {
        let kept = (to - self.base) as usize;
        match kept {
            0 => self.prev_ple_hist,
            1 => [self.prev_ple_hist[1], self.tokens[0]],
            k => [self.tokens[k - 2], self.tokens[k - 1]],
        }
    }
}

/// Device buffers backing one slot's MTP 1-layer QSA context and verify rewind snapshots.
pub(crate) struct MtpSlotState {
    /// 1-layer QSA context (`kv`, `idx_keys`, `idx_pooled`; `gdn_*`/`ple_conv` null).
    pub ctx: Box<Qwen4Context>,
    /// Main-context position anchor: MTP index `i` holds the fusion `(h[base + i], tok[base + i + 1])`, so
    /// `ctx.n == main_n.saturating_sub(1).saturating_sub(base)` whenever `main_n > base` (0 on cold build, restored `n` after `set_n`).
    pub base: u32,
    /// True once `last_h` holds `L39.out` of main context position `c.n - 1`.
    pub has_last_h: bool,
    /// `[8192]` f32: `L39.out` of main position `c.n - 1`.
    pub last_h: *mut f32,
    /// `[8192]` f32: `L39.out` immediately before the last verify pass (for `rewind(base)`).
    pub prev_last_h: *mut f32,
    /// `[MAX_VERIFY_ROWS, 8192]` f32: `L39.out` of every token of the last verify pass.
    pub verify_h: *mut f32,
    /// Rewind snapshot buffers: slot 0 = pre-verify, slot `1 + ti` = after verify token `ti` (`ti in 0..t-1`).
    pub rw_gdn_state: *mut f32,
    pub rw_gdn_conv: *mut f32,
    pub rw_ple_conv: *mut f32,
    /// Active verify window eligible for `Drafts::rewind`, cleared on any non-verify pass/write/clear/restore.
    pub window: Option<VerifyWindow>,
}

impl MtpSlotState {
    pub(crate) unsafe fn new(binding: &Binding, capacity: u32) -> Result<Self, String> {
        let cap = u64::from(capacity);
        let kv_bytes = cap * 2 * (QSA_KV_HEADS as u64) * (QSA_HEAD_DIM as u64) * 4;
        let ik_bytes = cap * (IDX_HEAD_DIM as u64) * 4;
        let pool_bytes = (cap / u64::from(IDX_COMPRESS_RATIO)) * (IDX_HEAD_DIM as u64) * 4;

        let alloc = |bytes: u64, what: &str| -> Result<*mut f32, String> {
            let p = unsafe { (binding.rt_malloc)(bytes) } as *mut f32;
            if p.is_null() {
                return Err(format!("qwen4_rt_malloc({bytes}) failed for MTP {what}"));
            }
            unsafe { (binding.rt_memset)(p.cast(), 0, bytes) };
            Ok(p)
        };

        let kv = alloc(kv_bytes, "kv")?;
        let idx_keys = match alloc(ik_bytes, "idx_keys") {
            Ok(p) => p,
            Err(e) => {
                unsafe { (binding.rt_free)(kv.cast()) };
                return Err(e);
            }
        };
        let idx_pooled = match alloc(pool_bytes, "idx_pooled") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };
        let last_h = match alloc(H_ROW_BYTES, "last_h") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(idx_pooled.cast());
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };
        let prev_last_h = match alloc(H_ROW_BYTES, "prev_last_h") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(last_h.cast());
                    (binding.rt_free)(idx_pooled.cast());
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };
        let verify_h = match alloc((MAX_VERIFY_ROWS as u64) * H_ROW_BYTES, "verify_h") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(prev_last_h.cast());
                    (binding.rt_free)(last_h.cast());
                    (binding.rt_free)(idx_pooled.cast());
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };
        let rw_gdn_state = match alloc((REWIND_SLOTS as u64) * GDN_STATE_BYTES, "rw_gdn_state") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(verify_h.cast());
                    (binding.rt_free)(prev_last_h.cast());
                    (binding.rt_free)(last_h.cast());
                    (binding.rt_free)(idx_pooled.cast());
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };
        let rw_gdn_conv = match alloc((REWIND_SLOTS as u64) * GDN_CONV_BYTES, "rw_gdn_conv") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(rw_gdn_state.cast());
                    (binding.rt_free)(verify_h.cast());
                    (binding.rt_free)(prev_last_h.cast());
                    (binding.rt_free)(last_h.cast());
                    (binding.rt_free)(idx_pooled.cast());
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };
        let rw_ple_conv = match alloc((REWIND_SLOTS as u64) * PLE_CONV_BYTES, "rw_ple_conv") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    (binding.rt_free)(rw_gdn_conv.cast());
                    (binding.rt_free)(rw_gdn_state.cast());
                    (binding.rt_free)(verify_h.cast());
                    (binding.rt_free)(prev_last_h.cast());
                    (binding.rt_free)(last_h.cast());
                    (binding.rt_free)(idx_pooled.cast());
                    (binding.rt_free)(idx_keys.cast());
                    (binding.rt_free)(kv.cast());
                }
                return Err(e);
            }
        };

        let ctx = Box::new(Qwen4Context {
            n: 0,
            max: capacity,
            gdn_state: std::ptr::null_mut(),
            gdn_conv: std::ptr::null_mut(),
            ple_conv: std::ptr::null_mut(),
            kv,
            idx_keys,
            idx_pooled,
            pooled_n: 0,
            ple_hist: [crate::ple::PLE_EOS as i32; 2],
            poisoned: false,
            mrope_pos: std::ptr::null_mut(),
            mrope_cursor: 0,
            // The drafter keeps f32 K and V with either `QWEN4_KV_F16`: its cells never reach an output row
            // (`rows_exact`), and `mtp_slot_bytes` sizes them as f32.
            kv_f16: 0,
        });

        Ok(Self {
            ctx,
            base: 0,
            has_last_h: false,
            last_h,
            prev_last_h,
            verify_h,
            rw_gdn_state,
            rw_gdn_conv,
            rw_ple_conv,
            window: None,
        })
    }

    pub(crate) unsafe fn free(self, binding: &Binding) {
        unsafe {
            (binding.rt_free)(self.rw_ple_conv.cast());
            (binding.rt_free)(self.rw_gdn_conv.cast());
            (binding.rt_free)(self.rw_gdn_state.cast());
            (binding.rt_free)(self.verify_h.cast());
            (binding.rt_free)(self.prev_last_h.cast());
            (binding.rt_free)(self.last_h.cast());
            (binding.rt_free)(self.ctx.idx_pooled.cast());
            (binding.rt_free)(self.ctx.idx_keys.cast());
            (binding.rt_free)(self.ctx.kv.cast());
        }
    }

    /// Reset MTP state after `clear()` or `set_n(n)` (setting `base = n`).
    pub(crate) fn reset(&mut self, base: u32) {
        self.ctx.n = 0;
        self.ctx.pooled_n = 0;
        self.ctx.poisoned = false;
        self.base = base;
        self.has_last_h = false;
        self.window = None;
    }

    /// Copy the live main context's recurrent state into rewind snapshot slot 0 (`to == base`).
    pub(crate) unsafe fn save_pre_verify(&mut self, binding: &Binding, main_ctx: &Qwen4Context) {
        unsafe {
            (binding.rt_memcpy)(
                self.rw_gdn_state.cast(),
                main_ctx.gdn_state.cast(),
                GDN_STATE_BYTES,
                Copy::DeviceToDevice as u32,
            );
            (binding.rt_memcpy)(
                self.rw_gdn_conv.cast(),
                main_ctx.gdn_conv.cast(),
                GDN_CONV_BYTES,
                Copy::DeviceToDevice as u32,
            );
            (binding.rt_memcpy)(
                self.rw_ple_conv.cast(),
                main_ctx.ple_conv.cast(),
                PLE_CONV_BYTES,
                Copy::DeviceToDevice as u32,
            );
            if self.has_last_h {
                (binding.rt_memcpy)(
                    self.prev_last_h.cast(),
                    self.last_h.cast(),
                    H_ROW_BYTES,
                    Copy::DeviceToDevice as u32,
                );
            }
        }
    }

    /// Device pointers for intermediate verify snapshots `1..t-1` (slot index `1 + ti`).
    pub(crate) fn mid_targets(&self) -> RewindTargets {
        RewindTargets {
            gdn_state: self.rw_gdn_state.wrapping_add((GDN_STATE_BYTES / 4) as usize),
            gdn_conv: self.rw_gdn_conv.wrapping_add((GDN_CONV_BYTES / 4) as usize),
            ple_conv: self.rw_ple_conv.wrapping_add((PLE_CONV_BYTES / 4) as usize),
        }
    }

    /// Restore recurrent state from snapshot slot `kept` (`0..t-1`) into `main_ctx`.
    pub(crate) unsafe fn restore_snapshot(&self, binding: &Binding, main_ctx: &mut Qwen4Context, kept: usize) {
        debug_assert!(kept < REWIND_SLOTS);
        unsafe {
            let gdn_src = self.rw_gdn_state.add(kept * (GDN_STATE_BYTES / 4) as usize);
            let conv_src = self.rw_gdn_conv.add(kept * (GDN_CONV_BYTES / 4) as usize);
            let ple_src = self.rw_ple_conv.add(kept * (PLE_CONV_BYTES / 4) as usize);
            (binding.rt_memcpy)(
                main_ctx.gdn_state.cast(),
                gdn_src.cast(),
                GDN_STATE_BYTES,
                Copy::DeviceToDevice as u32,
            );
            (binding.rt_memcpy)(
                main_ctx.gdn_conv.cast(),
                conv_src.cast(),
                GDN_CONV_BYTES,
                Copy::DeviceToDevice as u32,
            );
            (binding.rt_memcpy)(
                main_ctx.ple_conv.cast(),
                ple_src.cast(),
                PLE_CONV_BYTES,
                Copy::DeviceToDevice as u32,
            );
        }
    }
}

/// Deterministic argmax token ID and softmax probability (confidence in `[0.0, 1.0]`) computed in `f64`.
/// Ties break toward the smaller token ID.
pub fn argmax_and_confidence(logits: &[f32]) -> Result<(u32, f32), String> {
    if logits.is_empty() {
        return Err("MTP logits row is empty".to_owned());
    }
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("MTP logit[{i}] is not finite ({v})"));
        }
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    let max_f64 = f64::from(best_val);
    let mut lanes = [0.0f64; 8];
    let (chunks, tail) = logits.as_chunks::<8>();
    for group in chunks {
        for j in 0..8 {
            lanes[j] += (f64::from(group[j]) - max_f64).exp();
        }
    }
    for (j, &v) in tail.iter().enumerate() {
        lanes[j] += (f64::from(v) - max_f64).exp();
    }
    let denom = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    let prob = (1.0 / denom).clamp(0.0, 1.0) as f32;
    Ok((best_id as u32, prob))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_and_confidence_is_deterministic_and_breaks_ties_to_smaller_id() {
        let (id, conf) = argmax_and_confidence(&[0.0, 2.0, 2.0, -1.0]).unwrap();
        assert_eq!(id, 1);
        let denom = (-2.0f64).exp() + 1.0 + 1.0 + (-3.0f64).exp();
        let want = (1.0 / denom) as f32;
        assert!((conf - want).abs() < 1e-6, "got={conf}, want={want}");
        assert!((0.0..=1.0).contains(&conf));
        assert!(argmax_and_confidence(&[1.0, f32::NAN]).is_err());
        assert!(argmax_and_confidence(&[]).is_err());
    }

    #[test]
    fn verify_window_ple_hist_tracks_every_kept_count() {
        let win = VerifyWindow {
            base: 10,
            end: 14,
            prev_ple_hist: [100, 101],
            prev_mrope_cursor: 10,
            tokens: vec![200, 201, 202, 203],
            prev_has_last_h: true,
            prev_mtp_n: 9,
            prev_mtp_base: 0,
        };
        assert_eq!(win.ple_hist_at(10), [100, 101]);
        assert_eq!(win.ple_hist_at(11), [101, 200]);
        assert_eq!(win.ple_hist_at(12), [200, 201]);
        assert_eq!(win.ple_hist_at(13), [201, 202]);
        assert_eq!(win.ple_hist_at(14), [202, 203]);
    }

    #[test]
    fn mtp_memory_plan_is_exact_and_fits_budget() {
        let weights = crate::arena::planned_mtp_arena_bytes(crate::arena::HeadFormat::Bf16);
        // ~0.912 GB raw weights + 0.509 GB E4M3 draft head + 2 MiB header alignment.
        assert!(
            weights > 1_400_000_000 && weights < 1_450_000_000,
            "mtp weights={weights}"
        );
        let total = mtp_declared_bytes(&spec::DEFAULT_SLOT_CLASSES, crate::arena::HeadFormat::Bf16);
        // The declaration holds the whole MTP arena, draft head included, beside the slots and the scratch.
        assert_eq!(
            total,
            weights
                + spec::DEFAULT_SLOT_CLASSES
                    .iter()
                    .map(|c| u64::from(c.count) * mtp_slot_bytes(c.capacity))
                    .sum::<u64>()
                + MTP_SCRATCH_DECLARED_BYTES
        );
        // 1.42 GB weights + ~2.8 GB MTP KV + ~1.06 GB rewind + 39 MB scratch ~= 5.3 GB (~4.95 GiB).
        assert!(total < (6u64 << 30), "mtp total {total} should be < 6 GiB");
        // With the int8 main head (QWEN4_HEAD8=1) drafts share it: the term shrinks by the draft head arena bytes.
        let head8 = crate::arena::HeadFormat::Int8G128;
        let saved = weights - crate::arena::planned_mtp_arena_bytes(head8);
        assert_eq!(total - mtp_declared_bytes(&spec::DEFAULT_SLOT_CLASSES, head8), saved);
        assert!(saved > 508_000_000, "draft head arena bytes {saved}");
    }
}
