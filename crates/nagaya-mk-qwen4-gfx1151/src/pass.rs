//! Stage-list builder for a Qwen4-35B-A3B-FP8 pass (40 layers, PLE layer 1, 30 GDN, 10 QSA, 256-expert FP8 MoE).

#![allow(clippy::too_many_arguments, clippy::ptr_eq, dead_code)]

use std::collections::HashMap;

use crate::context::Qwen4Context;
use crate::spec;
use crate::stage::*;

pub(crate) const LAYERS: u32 = spec::LAYERS;
pub(crate) const EMBD: u32 = spec::EMBD;
const HC: u32 = spec::HC_COUNT;
pub(crate) const HC_DIM: u32 = spec::HC_DIM;
const HC_RANK: u32 = spec::HC_LOWRANK;
pub(crate) const VOCAB: u32 = spec::VOCAB;
const RMS_EPS: f32 = 1e-6;
const ROPE_DIMS: u32 = spec::QSA_ROPE_DIMS;
const ROPE_THETA: f32 = 1e7;
const TOP_K: u32 = spec::TOP_K;
const FF: u32 = spec::MOE_INTERMEDIATE;
const FF_SHARED: u32 = spec::SHARED_INTERMEDIATE;
const PLE_LAYER: u32 = spec::PLE_LAYER_INDEX_0;
pub(crate) const MAX_PASS_TOKENS: u32 = spec::MAX_PASS_TOKENS;
pub(crate) const MAX_CONTEXT: u32 = spec::MAX_CONTEXT;
pub(crate) const MAX_SEGMENTS: u32 = spec::MAX_SEGMENTS;
const MAX_KSPLIT: u32 = 16;
const MM_WMMA_CHUNK_UNITS: u32 = 2;
const FUSE_MAX_T: u32 = 16;
const PART_FLOATS: usize = 16 * MAX_PASS_TOKENS as usize * 512;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Tensor {
    pub kind: u32,
    pub ne: [u64; 3],
    pub row_bytes: u64,
    pub d: *const u8,
}

impl Tensor {
    fn f32(&self) -> *const f32 {
        assert_eq!(self.kind, WTYPE_F32, "tensor is type {}, not F32", self.kind);
        self.d as *const f32
    }

    /// The f16 scales of an `INT8_G128` matrix, as the `f32` pointer that `MmArgs::scales` holds: the `INT8_G128`
    /// matmul reads binary16 data through it (`hip/src/ops/mm.h`).
    fn f16_scales(&self) -> *const f32 {
        assert_eq!(self.kind, WTYPE_F16, "tensor is type {}, not F16", self.kind);
        self.d as *const f32
    }
}

#[derive(Default)]
struct Layer {
    t: HashMap<&'static str, Tensor>,
}

impl Layer {
    fn get(&self, name: &str) -> Tensor {
        *self.t.get(name).unwrap_or_else(|| panic!("layer has no tensor {name}"))
    }
}

pub(crate) struct Weights {
    layers: Vec<Layer>,
    tok_embd: Tensor,
    out_hc_norm: Tensor,
    out_hc_down: Tensor,
    out_hc_up: Tensor,
    /// `lm_head`: BF16 (or `BF16_TILED`), or `INT8_G128` with `QWEN4_HEAD8=1`.
    output: Tensor,
    /// The `[248320, 16]` f16 scales of an `INT8_G128` `output`; `None` for a BF16 head.
    output_s: Option<Tensor>,
}

/// Device-resident weights for the 1-layer Qwen4 MTP speculative drafter (`mtp.*`).
pub(crate) struct MtpWeights {
    layer: Layer,
    pre_fc_norm_embedding: Tensor,
    pre_fc_norm_hidden: Tensor,
    fc_embedding: Tensor,
    fc_hidden: Tensor,
    out_hc_norm: Tensor,
    out_hc_down: Tensor,
    out_hc_up: Tensor,
    /// E4M3 copy of `lm_head` (row-major `FP8_BLOCK128`) for draft logits, and its `[1940, 16]` f32 block scales.
    /// `None` when the main head is int8 (`QWEN4_HEAD8=1`): drafts then read the main head.
    draft_head: Option<(Tensor, Tensor)>,
}

impl MtpWeights {
    pub(crate) fn new(tensors: &HashMap<String, Tensor>) -> Result<MtpWeights, String> {
        let get = |name: &str| {
            tensors
                .get(name)
                .copied()
                .ok_or_else(|| format!("no MTP tensor {name}"))
        };
        let b = "mtp.0.";
        let mut layer = Layer::default();
        for role in [
            "hc_norm0",
            "hc_down0",
            "hc_up0",
            "hc_inject0",
            "hc_norm1",
            "hc_down1",
            "hc_up1",
            "hc_inject1",
            "q",
            "k",
            "v",
            "o",
            "q_norm",
            "k_norm",
            "idx_q",
            "idx_k",
            "idx_q_norm",
            "idx_k_norm",
            "gate_inp",
            "gate_inp_shexp",
            "gate_shexp",
            "up_shexp",
            "down_shexp",
            "gate_exps",
            "gate_exps_s",
            "up_exps",
            "up_exps_s",
            "down_exps",
            "down_exps_s",
        ] {
            layer.t.insert(role, get(&format!("{b}{role}"))?);
        }
        Ok(MtpWeights {
            layer,
            pre_fc_norm_embedding: get("pre_fc_norm_embedding")?,
            pre_fc_norm_hidden: get("pre_fc_norm_hidden")?,
            fc_embedding: get("fc_embedding")?,
            fc_hidden: get("fc_hidden")?,
            out_hc_norm: get("out_hc_norm")?,
            out_hc_down: get("out_hc_down")?,
            out_hc_up: get("out_hc_up")?,
            draft_head: match (tensors.get("draft_head"), tensors.get("draft_head_s")) {
                (Some(h), Some(s)) => Some((*h, *s)),
                (None, None) => None,
                _ => return Err("the MTP arena has only one of draft_head and draft_head_s".to_owned()),
            },
        })
    }
}

/// Optional per-token intermediate recurrent snapshot buffers written during a verify pass (`t > 1`).
/// Snapshot slot `ti` (`0..t-1`) stores the state immediately after token `ti` finishes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RewindTargets {
    /// Base pointer for per-token `gdn_state` snapshots (`(t - 1) * 30 * 32 * 128 * 128` floats).
    pub gdn_state: *mut f32,
    /// Base pointer for per-token `gdn_conv` snapshots (`(t - 1) * 30 * 3 * 8192` floats).
    pub gdn_conv: *mut f32,
    /// Base pointer for per-token `ple_conv` snapshots (`(t - 1) * 9 * 8192` floats).
    pub ple_conv: *mut f32,
}

fn is_attn_layer(il: u32) -> bool {
    il % 4 == 3
}

impl Weights {
    pub(crate) fn new(tensors: &HashMap<String, Tensor>) -> Result<Weights, String> {
        let get = |name: &str| tensors.get(name).copied().ok_or_else(|| format!("no tensor {name}"));
        let mut layers = Vec::with_capacity(LAYERS as usize);
        for il in 0..LAYERS {
            let b = format!("blk.{il}.");
            let mut layer = Layer::default();
            let mut put = |role: &'static str| -> Result<(), String> {
                layer.t.insert(role, get(&format!("{b}{role}"))?);
                Ok(())
            };
            for role in [
                "hc_norm0",
                "hc_down0",
                "hc_up0",
                "hc_inject0",
                "hc_norm1",
                "hc_down1",
                "hc_up1",
                "hc_inject1",
            ] {
                put(role)?;
            }
            if is_attn_layer(il) {
                for role in [
                    "q",
                    "k",
                    "v",
                    "o",
                    "q_norm",
                    "k_norm",
                    "idx_q",
                    "idx_k",
                    "idx_q_norm",
                    "idx_k_norm",
                ] {
                    put(role)?;
                }
            } else {
                for role in [
                    "qkv", "zgate", "alpha", "beta", "ssm_a", "dt_bias", "conv1d", "ssm_norm", "ssm_out",
                ] {
                    put(role)?;
                }
            }
            for role in [
                "gate_inp",
                "gate_inp_shexp",
                "gate_shexp",
                "up_shexp",
                "down_shexp",
                "gate_exps",
                "gate_exps_s",
                "up_exps",
                "up_exps_s",
                "down_exps",
                "down_exps_s",
            ] {
                put(role)?;
            }
            if il == PLE_LAYER {
                for role in [
                    "ple_key",
                    "ple_value",
                    "ple_norm_key",
                    "ple_norm_query",
                    "ple_norm_conv",
                    "ple_conv1d",
                ] {
                    put(role)?;
                }
            }
            layers.push(layer);
        }
        Ok(Weights {
            layers,
            tok_embd: get("tok_embd")?,
            out_hc_norm: get("out_hc_norm")?,
            out_hc_down: get("out_hc_down")?,
            out_hc_up: get("out_hc_up")?,
            output: get("output")?,
            output_s: head_scales(get("output")?, tensors.get("output_s").copied())?,
        })
    }
}

pub(crate) trait Scratch {
    fn get(&mut self, name: &str, floats: usize) -> *mut f32;
}

#[derive(Clone, Copy)]
pub(crate) struct Seg {
    pub c: *mut Qwen4Context,
    pub t: u32,
}

impl Seg {
    fn ctx(&self) -> &Qwen4Context {
        unsafe { &*self.c }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Knobs {
    pub fast_mm: bool,
    pub fuse: bool,
    pub fuse_hc: bool,
    pub fuse_hcmix: bool,
    pub elide: bool,
    pub tail: bool,
    /// `QWEN4_PROFILE=1`: the engine prints a stage profile with the bytes of each stage. The builder then gives
    /// each MoE layer its own `count` buffer, so the profile can read the routed experts of each layer after the
    /// pass. The buffers hold the same values, so no output bit moves.
    pub profile: bool,
    /// `QWEN4_DRAFT_HEAD8` (default on): MTP draft steps take their logits from the E4M3 copy of `lm_head` (half the
    /// bytes of the BF16 head). `0` uses the BF16 head, for A/B measurement. Drafts are only proposals that the main
    /// model verifies with its BF16 head, so no output bit moves either way; only the proposals can change.
    pub draft_head8: bool,
}

pub(crate) fn switch(name: &str, value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("{name}={other}: want 0 or 1")),
    }
}

impl Knobs {
    pub(crate) fn from(fast_mm: bool, var: impl Fn(&str) -> Option<String>) -> Result<Knobs, String> {
        let on = |name: &str| switch(name, var(name).as_deref());
        Ok(Knobs {
            fast_mm,
            fuse: on("QWEN4_FUSE")?,
            fuse_hc: on("QWEN4_FUSE_HC")?,
            fuse_hcmix: on("QWEN4_FUSE_HCMIX")?,
            elide: on("QWEN4_ELIDE")?,
            tail: on("QWEN4_TAIL")?,
            // The same rule as `profile_enabled` in `hip/src/engine/engine.hip`: on only for exactly "1".
            profile: var("QWEN4_PROFILE").as_deref() == Some("1"),
            draft_head8: on("QWEN4_DRAFT_HEAD8")?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PassBuffers {
    pub tokens: *const i32,
    pub head_rows: *const u32,
    pub inv_freq: *const f32,
    /// Maximum slot capacity in the active pool (used to size `att_scores` scratch).
    pub max_slot_tokens: u32,
}

pub(crate) fn inv_freq() -> [f32; (ROPE_DIMS / 2) as usize] {
    std::array::from_fn(|i| 1.0 / ROPE_THETA.powf((2 * i) as f32 / ROPE_DIMS as f32))
}

pub(crate) fn st(op: u32, layer: u32) -> Stage {
    Stage {
        op,
        layer,
        sub: 0,
        sched: 0,
        args: StageArgs { raw: [0; 512] },
    }
}

fn mm_op(kind: u32, n: u32, k: u32, fast: bool) -> u32 {
    // Use BF16 WMMA for dense BF16 projections with n >= 512 (or hc_down: n >= 256, k >= 4096) and k % 64 == 0;
    // narrow gates/routers/alpha/beta/idx_k stay on vectorized exact ST_MM without split-K ksum barriers.
    if fast
        && (kind == WTYPE_BF16 || kind == WTYPE_BF16_TILED)
        && (n >= 512 || (n >= 256 && k >= 4096))
        && k.is_multiple_of(64)
    {
        ST_MM_WMMA
    } else {
        ST_MM
    }
}

fn mm_wmma_slice_units(units: u32, ksplit: u32) -> u32 {
    units.div_ceil(ksplit).div_ceil(MM_WMMA_CHUNK_UNITS) * MM_WMMA_CHUNK_UNITS
}

fn mm_wmma_ksplit_ok(k: u32, ksplit: u32) -> bool {
    ksplit >= 1 && k.is_multiple_of(64) && (ksplit - 1) * mm_wmma_slice_units(k / 32, ksplit) < k / 32
}

pub(crate) fn mm_wmma_ksplit(n: u32, k: u32) -> u32 {
    let groups = n.div_ceil(MM_WMMA_ROWS);
    let units = k / 32;
    if groups >= 40 || units < 32 {
        return 1;
    }
    let max_part_ks = (PART_FLOATS / (MAX_PASS_TOKENS as usize * n as usize)) as u32;
    let dec_groups = n.div_ceil(2 * MM_WMMA_ROWS);
    let mut ks = 80u32
        .div_ceil(dec_groups)
        .min(MAX_KSPLIT)
        .min(units / 8)
        .min(max_part_ks);
    while ks > 1 && !mm_wmma_ksplit_ok(k, ks) {
        ks -= 1;
    }
    ks
}

fn mm_args(w: &Tensor, n: u32, k: u32, t: u32, x: *const f32, ldx: u32, y: *mut f32, ldy: u32) -> MmArgs {
    MmArgs {
        r#type: w.kind,
        w: w.d,
        scales: std::ptr::null(),
        ldw: w.row_bytes,
        n,
        k,
        t,
        x,
        ldx,
        x_row: std::ptr::null(),
        y,
        ldy,
        y_row: std::ptr::null(),
        ksplit: 0,
        part: std::ptr::null_mut(),
        xin: XIN_PLAIN,
        xks: 0,
        xp: std::ptr::null(),
        xp2: std::ptr::null(),
        xscale: 0.0,
        yout: YOUT_PLAIN,
        mix_xn: std::ptr::null(),
        mix_z: std::ptr::null(),
        mix_out: std::ptr::null_mut(),
        mix_inject: std::ptr::null_mut(),
        mix_e: 0,
    }
}

/// Check the scales that go with `lm_head` tensor `head`: an `INT8_G128` head needs its f16 scales, a BF16 head has
/// none.
fn head_scales(head: Tensor, scales: Option<Tensor>) -> Result<Option<Tensor>, String> {
    match (head.kind, scales) {
        (WTYPE_INT8_G128, Some(s)) if s.kind == WTYPE_F16 => Ok(Some(s)),
        (WTYPE_INT8_G128, _) => Err("the int8 lm_head (output) has no F16 scales (output_s)".to_owned()),
        (_, None) => Ok(None),
        (kind, Some(_)) => Err(format!(
            "lm_head (output) of type {kind} has scales (output_s); only the int8 head takes them"
        )),
    }
}

/// `lm_head` matmul stage (`n = VOCAB`, `k = EMBD`) from `w` and, for an 8-bit head, its `scales`: f16 for the
/// `INT8_G128` main head (`QWEN4_HEAD8=1`), f32 `[128, 128]` block scales for the E4M3 draft head.
fn head_stage(
    layer: u32,
    w: &Tensor,
    scales: Option<&Tensor>,
    x: *const f32,
    ldx: u32,
    t: u32,
    y: *mut f32,
    ldy: u32,
) -> Stage {
    let mut s = mm_stage(layer, w, VOCAB, EMBD, x, ldx, t, y, ldy);
    match (w.kind, scales) {
        (WTYPE_INT8_G128, Some(sc)) => s.mm_mut().scales = sc.f16_scales(),
        (WTYPE_FP8_BLOCK128, Some(sc)) => s.mm_mut().scales = sc.f32(),
        (WTYPE_INT8_G128 | WTYPE_FP8_BLOCK128, None) | (_, Some(_)) => {
            panic!("lm_head of type {} needs scales exactly when it is 8-bit", w.kind)
        }
        _ => {}
    }
    s
}

thread_local! {
    static KNOB_FAST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn mm_stage(layer: u32, w: &Tensor, n: u32, k: u32, x: *const f32, ldx: u32, t: u32, y: *mut f32, ldy: u32) -> Stage {
    assert_eq!(w.ne[0], u64::from(k), "mm: weight K={}, want {k}", w.ne[0]);
    let mut s = st(mm_op(w.kind, n, k, KNOB_FAST.with(|f| f.get())), layer);
    s.args.mm = mm_args(w, n, k, t, x, ldx, y, ldy);
    s
}

fn mm_st(il: u32, w: &Tensor, n: u32, k: u32, x: *const f32, t: u32, y: *mut f32) -> Stage {
    assert!(
        w.ne[0] == u64::from(k) && w.ne[1] == u64::from(n),
        "layer {il}: mm weight is {}x{}, want K={k} N={n}",
        w.ne[0],
        w.ne[1]
    );
    mm_stage(il, w, n, k, x, k, t, y, n)
}

fn rms_stage(
    layer: u32,
    x: *const f32,
    y: *mut f32,
    g: &Tensor,
    t: u32,
    groups: u32,
    d: u32,
    per_group: bool,
) -> Stage {
    let mut s = st(ST_RMS, layer);
    s.args.rms = RmsArgs {
        x,
        ldx: groups * d,
        y,
        ldy: groups * d,
        gamma: g.f32(),
        t,
        n_groups: groups,
        d,
        gamma_per_group: u32::from(per_group),
        eps: RMS_EPS,
    };
    s
}

pub(crate) struct Built {
    pub stages: Vec<Stage>,
    pub layer_ends: Vec<u32>,
}

pub(crate) struct Builder<'a> {
    pub w: &'a Weights,
    pub scratch: &'a mut dyn Scratch,
    pub buffers: PassBuffers,
    pub knobs: Knobs,
}

const MP: usize = MAX_PASS_TOKENS as usize;

impl Builder<'_> {
    fn scratch(&mut self, name: &str, floats: usize) -> *mut f32 {
        self.scratch.get(name, floats)
    }

    pub(crate) fn build(&mut self, seg: &[Seg], t: u32, want_logits: bool) -> Result<Built, String> {
        self.build_with(seg, t, want_logits, false, None)
    }

    pub(crate) fn build_with(
        &mut self,
        seg: &[Seg],
        t: u32,
        want_logits: bool,
        all_logit_rows: bool,
        rewind: Option<RewindTargets>,
    ) -> Result<Built, String> {
        KNOB_FAST.with(|f| f.set(self.knobs.fast_mm));
        let mut ends = Vec::new();
        let s = self.build_stages(seg, t, want_logits, all_logit_rows, rewind, &mut ends);
        self.optimize_and_schedule(s, ends, t)
    }

    /// Build a 1-layer MTP forward pass for `t` tokens (`1 <= t <= spec::MTP_MAX_CHUNK`).
    /// `h_in` holds `[t, 8192]` input hidden states; `self.buffers.tokens` holds `[t]` next token IDs;
    /// output `[t, 8192]` is left in scratch `"h"`, and when `want_logits` is true (`t == 1`),
    /// `[1, VOCAB]` logits are written into scratch `"logits"`.
    pub(crate) fn build_mtp(
        &mut self,
        mtp: &MtpWeights,
        mtp_ctx: *mut Qwen4Context,
        h_in: *const f32,
        t: u32,
        want_logits: bool,
    ) -> Result<Built, String> {
        assert!(
            (1..=spec::MTP_MAX_CHUNK).contains(&t),
            "MTP pass takes 1..={} tokens, got {t}",
            spec::MTP_MAX_CHUNK
        );
        if want_logits {
            assert_eq!(t, 1, "MTP logits readout supports t == 1");
        }
        KNOB_FAST.with(|f| f.set(self.knobs.fast_mm));
        let cap = spec::MTP_MAX_CHUNK as usize;
        let e = self.scratch("e", MP * EMBD as usize);
        let h = self.scratch("h", MP * HC_DIM as usize);
        let xn = self.scratch("xn", MP * HC_DIM as usize);
        let down = self.scratch("down", MP * HC_RANK as usize);
        let act = self.scratch("act", MP * HC_RANK as usize);
        let up = self.scratch("up", MP * HC_DIM as usize);
        let z4 = self.scratch("z4", MP * 4);
        let inj = self.scratch("inj", MP * 4);
        let mixed = self.scratch("mixed", MP * EMBD as usize);
        let out = self.scratch("out", MP * EMBD as usize);
        let mtp_enorm = self.scratch("mtp_enorm", cap * EMBD as usize);
        let mtp_eproj = self.scratch("mtp_eproj", cap * EMBD as usize);
        let mtp_hnorm = self.scratch("mtp_hnorm", cap * HC_DIM as usize);
        let mtp_hproj = self.scratch("mtp_hproj", cap * HC_DIM as usize);

        let mut s: Vec<Stage> = Vec::new();
        // 1. Embed next tokens using shared `embed_tokens`.
        let mut emb = st(ST_EMBED, 0);
        emb.args.embed = EmbedArgs {
            w: self.w.tok_embd.d,
            ldw: self.w.tok_embd.row_bytes,
            k: EMBD,
            ids: self.buffers.tokens,
            t,
            out: e,
        };
        s.push(emb);
        // 2. RMSNorm(e, 1 + pre_fc_norm_embedding) -> fc_embedding -> mtp_eproj [t, 2048].
        s.push(rms_stage(
            0,
            e,
            mtp_enorm,
            &mtp.pre_fc_norm_embedding,
            t,
            1,
            EMBD,
            false,
        ));
        s.push(mm_stage(
            0,
            &mtp.fc_embedding,
            EMBD,
            EMBD,
            mtp_enorm,
            EMBD,
            t,
            mtp_eproj,
            EMBD,
        ));
        // 3. 1-group 8192-wide RMSNorm(h_in, 1 + pre_fc_norm_hidden) -> shared fc_hidden per stream [4*t, 2048].
        s.push(rms_stage(
            0,
            h_in,
            mtp_hnorm,
            &mtp.pre_fc_norm_hidden,
            t,
            1,
            HC_DIM,
            false,
        ));
        s.push(mm_stage(
            0,
            &mtp.fc_hidden,
            EMBD,
            EMBD,
            mtp_hnorm,
            EMBD,
            t * HC,
            mtp_hproj,
            EMBD,
        ));
        // 4. Broadcast-add mtp_eproj [t, 2048] across all 4 streams of mtp_hproj [t, 4, 2048] -> h [t, 8192].
        let mut ba = st(ST_BCAST_ADD, 0);
        ba.args.badd = BcastAddArgs {
            out: h,
            a: mtp_hproj,
            b: mtp_eproj,
            t,
            e: EMBD,
        };
        s.push(ba);

        // 5. Single full-attention (QSA) + HC + FP8 MoE layer (`mtp.layers.0`).
        let hc_pre_tensors =
            |s: &mut Vec<Stage>, il: u32, gn: Tensor, wd: Tensor, wu: Tensor, inj_w: Option<Tensor>| {
                s.push(rms_stage(il, h, xn, &gn, t, 4, EMBD, true));
                s.push(mm_stage(il, &wd, HC_RANK, HC_DIM, xn, HC_DIM, t, down, HC_RANK));
                let mut a = st(ST_SILU_SCALE, il);
                a.args.silu = SiluScaleArgs {
                    x: down,
                    y: act,
                    n: t * HC_RANK,
                    scale: 1.0 / HC as f32,
                };
                s.push(a);
                s.push(mm_stage(il, &wu, HC_DIM, HC_RANK, act, HC_RANK, t, up, HC_DIM));
                if let Some(iw) = inj_w {
                    s.push(mm_stage(il, &iw, 4, HC_DIM, xn, HC_DIM, t, z4, 4));
                }
                let mut m = st(ST_HC_MIX, il);
                m.args.mix = HcMixArgs {
                    xn,
                    up,
                    mixed,
                    z: if inj_w.is_some() { z4 } else { std::ptr::null() },
                    inject: inj,
                    t,
                    e: EMBD,
                };
                s.push(m);
            };
        let hc_post = |s: &mut Vec<Stage>, il: u32| {
            let mut cmb = st(ST_HC_COMBINE, il);
            cmb.args.comb = HcCombineArgs {
                h,
                out,
                inject: inj,
                t,
                e: EMBD,
            };
            s.push(cmb);
        };

        let l = &mtp.layer;
        hc_pre_tensors(
            &mut s,
            0,
            l.get("hc_norm0"),
            l.get("hc_down0"),
            l.get("hc_up0"),
            Some(l.get("hc_inject0")),
        );
        let mtp_seg = [Seg { c: mtp_ctx, t }];
        self.add_attn_layer(&mut s, &mtp_seg, l, 0, 0, t, mixed, out);
        hc_post(&mut s, 0);
        hc_pre_tensors(
            &mut s,
            0,
            l.get("hc_norm1"),
            l.get("hc_down1"),
            l.get("hc_up1"),
            Some(l.get("hc_inject1")),
        );
        self.add_moe_layer(&mut s, l, 0, t, mixed, out);
        hc_post(&mut s, 0);
        let ends = vec![s.len() as u32];

        // 6. Optional output mixer + shared `lm_head` (draft steps only; skipped during KV catch-up).
        if want_logits {
            hc_pre_tensors(&mut s, 1, mtp.out_hc_norm, mtp.out_hc_down, mtp.out_hc_up, None);
            let logits = self.scratch("logits", MAX_SEGMENTS as usize * VOCAB as usize);
            // With an int8 main head (`QWEN4_HEAD8=1`) the MTP arena has no draft head and drafts read the main one.
            let (w, sc) = match (&mtp.draft_head, self.knobs.draft_head8) {
                (Some((h, hs)), true) => (h, Some(hs)),
                _ => (&self.w.output, self.w.output_s.as_ref()),
            };
            s.push(head_stage(1, w, sc, mixed, EMBD, 1, logits, VOCAB));
        }

        self.optimize_and_schedule(s, ends, t)
    }

    fn optimize_and_schedule(&mut self, mut s: Vec<Stage>, mut ends: Vec<u32>, t: u32) -> Result<Built, String> {
        let elide = self.knobs.elide;
        let part = self.scratch("mm_part", PART_FLOATS);
        split_k(&mut s, &mut ends, part, PART_FLOATS, elide);
        if t <= FUSE_MAX_T && self.knobs.fuse {
            let part2 = self.scratch("mm_part2", PART_FLOATS);
            fuse_prologues(&mut s, &mut ends, part2, PART_FLOATS);
            if self.knobs.fuse_hc {
                fuse_hc(&mut s, &mut ends);
            }
        }
        // `fuse_hc_mix` is token-count independent: `mm_wmma_bf16_item` runs the same `YOUT_HC_MIX` epilogue for all `t`.
        if self.knobs.fuse && self.knobs.fuse_hcmix && self.knobs.fast_mm {
            fuse_hc_mix(&mut s, &mut ends);
        }
        let plan = crate::schedule::pass_plan(&s, &ends, elide, self.knobs.tail)?;
        let n = s.len();
        assert_eq!(plan.order.len(), n);
        let mut out = Vec::with_capacity(n);
        for (k, &index) in plan.order.iter().enumerate() {
            let mut stage = s[index as usize];
            stage.sched = plan.sched[k];
            out.push(stage);
        }
        Ok(Built {
            stages: out,
            layer_ends: ends,
        })
    }

    fn build_stages(
        &mut self,
        seg: &[Seg],
        t: u32,
        want_logits: bool,
        all_logit_rows: bool,
        rewind: Option<RewindTargets>,
        ends: &mut Vec<u32>,
    ) -> Vec<Stage> {
        let mut s: Vec<Stage> = Vec::new();
        let e = self.scratch("e", MP * EMBD as usize);
        let h = self.scratch("h", MP * HC_DIM as usize);
        let xn = self.scratch("xn", MP * HC_DIM as usize);
        let down = self.scratch("down", MP * HC_RANK as usize);
        let act = self.scratch("act", MP * HC_RANK as usize);
        let up = self.scratch("up", MP * HC_DIM as usize);
        let z4 = self.scratch("z4", MP * 4);
        let inj = self.scratch("inj", MP * 4);
        let mixed = self.scratch("mixed", MP * EMBD as usize);
        let out = self.scratch("out", MP * EMBD as usize);

        let mut stage = st(ST_EMBED, 0);
        stage.args.embed = EmbedArgs {
            w: self.w.tok_embd.d,
            ldw: self.w.tok_embd.row_bytes,
            k: EMBD,
            ids: self.buffers.tokens,
            t,
            out: e,
        };
        s.push(stage);
        let mut stage = st(ST_REPEAT4, 0);
        stage.args.rep = Repeat4Args { e, h, t, d: EMBD };
        s.push(stage);

        let w = self.w;
        let hc_pre = |s: &mut Vec<Stage>, il: u32, side: usize, inject: bool| {
            let (gn, wd, wu) = if il < LAYERS {
                let l = &w.layers[il as usize];
                let roles = [["hc_norm0", "hc_down0", "hc_up0"], ["hc_norm1", "hc_down1", "hc_up1"]];
                (l.get(roles[side][0]), l.get(roles[side][1]), l.get(roles[side][2]))
            } else {
                (w.out_hc_norm, w.out_hc_down, w.out_hc_up)
            };
            s.push(rms_stage(il, h, xn, &gn, t, 4, EMBD, true));
            s.push(mm_stage(il, &wd, HC_RANK, HC_DIM, xn, HC_DIM, t, down, HC_RANK));
            let mut a = st(ST_SILU_SCALE, il);
            a.args.silu = SiluScaleArgs {
                x: down,
                y: act,
                n: t * HC_RANK,
                scale: 1.0 / HC as f32,
            };
            s.push(a);
            s.push(mm_stage(il, &wu, HC_DIM, HC_RANK, act, HC_RANK, t, up, HC_DIM));
            if inject {
                let inj_w = w.layers[il as usize].get(["hc_inject0", "hc_inject1"][side]);
                s.push(mm_stage(il, &inj_w, 4, HC_DIM, xn, HC_DIM, t, z4, 4));
            }
            let mut m = st(ST_HC_MIX, il);
            m.args.mix = HcMixArgs {
                xn,
                up,
                mixed,
                z: if inject { z4 } else { std::ptr::null() },
                inject: inj,
                t,
                e: EMBD,
            };
            s.push(m);
        };
        let hc_post = |s: &mut Vec<Stage>, il: u32| {
            let mut cmb = st(ST_HC_COMBINE, il);
            cmb.args.comb = HcCombineArgs {
                h,
                out,
                inject: inj,
                t,
                e: EMBD,
            };
            s.push(cmb);
        };

        for il in 0..LAYERS {
            if il == PLE_LAYER {
                let l = &w.layers[il as usize];
                let pemb = self.scratch("ple_emb", MP * EMBD as usize);
                let pk = self.scratch("ple_k", MP * HC_DIM as usize);
                let kn = self.scratch("ple_kn", MP * HC_DIM as usize);
                let pv = self.scratch("ple_v", MP * EMBD as usize);
                let gv = self.scratch("ple_gv", MP * HC_DIM as usize);
                let gvn = self.scratch("ple_gvn", MP * HC_DIM as usize);
                let py = self.scratch("ple_y", MP * HC_DIM as usize);
                s.push(mm_stage(il, &l.get("ple_key"), HC_DIM, EMBD, pemb, EMBD, t, pk, HC_DIM));
                s.push(rms_stage(il, pk, kn, &l.get("ple_norm_key"), t, 4, EMBD, true));
                s.push(mm_stage(il, &l.get("ple_value"), EMBD, EMBD, pemb, EMBD, t, pv, EMBD));
                s.push(rms_stage(il, h, xn, &l.get("ple_norm_query"), t, 4, EMBD, true));
                let mut g = st(ST_PLE_GATE, il);
                g.args.pgate = PleGateArgs {
                    kn,
                    qn: xn,
                    pv,
                    gv,
                    t,
                    e: EMBD,
                };
                s.push(g);
                s.push(rms_stage(il, gv, gvn, &l.get("ple_norm_conv"), t, 4, EMBD, true));
                let ns = seg.len() as u32;
                let mut r0 = 0usize;
                for (i, sg) in seg.iter().enumerate() {
                    let (snap_out, snap_stride) = match rewind {
                        Some(rw) if ns == 1 && sg.t > 1 => (rw.ple_conv, spec::PLE_CONV_BYTES / 4),
                        _ => (std::ptr::null_mut(), 0),
                    };
                    let mut cv = st(ST_PLE_CONV, il);
                    cv.sub = if ns > 1 { i as u32 + 1 } else { 0 };
                    cv.args.pconv = PleConvArgs {
                        x: gvn.wrapping_add(r0 * HC_DIM as usize),
                        state: sg.ctx().ple_conv,
                        w: l.get("ple_conv1d").f32(),
                        y: py.wrapping_add(r0 * HC_DIM as usize),
                        t: sg.t,
                        c: HC_DIM,
                        snap_out,
                        snap_stride,
                    };
                    s.push(cv);
                    r0 += sg.t as usize;
                }
                let mut ad = st(ST_ADD, il);
                ad.args.add = AddArgs {
                    h,
                    a: gv,
                    b: py,
                    n: t * HC_DIM,
                };
                s.push(ad);
            }
            hc_pre(&mut s, il, 0, true);
            if is_attn_layer(il) {
                self.add_attn(&mut s, seg, il, t, mixed, out);
            } else {
                self.add_gdn(&mut s, seg, il, t, mixed, out, rewind);
            }
            hc_post(&mut s, il);
            hc_pre(&mut s, il, 1, true);
            self.add_moe(&mut s, il, t, mixed, out);
            hc_post(&mut s, il);
            ends.push(s.len() as u32);
        }
        hc_pre(&mut s, LAYERS, 0, false);
        if want_logits {
            let logits = self.scratch("logits", MAX_SEGMENTS as usize * VOCAB as usize);
            let hs = w.output_s.as_ref();
            let ns = seg.len() as u32;
            if ns == 1 && all_logit_rows {
                assert!(
                    t <= MAX_SEGMENTS,
                    "all_logit_rows t={t} exceeds logits scratch rows {MAX_SEGMENTS}"
                );
                s.push(head_stage(LAYERS, &w.output, hs, mixed, EMBD, t, logits, VOCAB));
            } else if ns == 1 {
                let x = mixed.wrapping_add((t as usize - 1) * EMBD as usize);
                s.push(head_stage(LAYERS, &w.output, hs, x, EMBD, 1, logits, VOCAB));
            } else {
                let mut hd = head_stage(LAYERS, &w.output, hs, mixed, EMBD, ns, logits, VOCAB);
                hd.args.mm.x_row = self.buffers.head_rows;
                s.push(hd);
            }
        }
        s
    }

    fn add_gdn(
        &mut self,
        s: &mut Vec<Stage>,
        seg: &[Seg],
        il: u32,
        t: u32,
        mixed: *const f32,
        out: *mut f32,
        rewind: Option<RewindTargets>,
    ) {
        let l = &self.w.layers[il as usize];
        let g = (il - (il + 1) / 4) as usize;
        let qkv = self.scratch("gdn_qkv", MP * GDN_CONV_DIM as usize);
        let qkvc = self.scratch("gdn_qkvc", MP * GDN_CONV_DIM as usize);
        let z = self.scratch("gdn_z", MP * GDN_VAL_DIM as usize);
        let a = self.scratch("gdn_a", MP * GDN_V_HEADS as usize);
        let b = self.scratch("gdn_b", MP * GDN_V_HEADS as usize);
        let core = self.scratch("gdn_core", MP * GDN_VAL_DIM as usize);
        s.push(mm_st(il, &l.get("qkv"), GDN_CONV_DIM, EMBD, mixed, t, qkv));
        s.push(mm_st(il, &l.get("zgate"), GDN_VAL_DIM, EMBD, mixed, t, z));
        s.push(mm_st(il, &l.get("alpha"), GDN_V_HEADS, EMBD, mixed, t, a));
        s.push(mm_st(il, &l.get("beta"), GDN_V_HEADS, EMBD, mixed, t, b));
        let ns = seg.len() as u32;
        let sub = |i: usize| if ns > 1 { i as u32 + 1 } else { 0 };
        let mut r0 = 0usize;
        for (i, sg) in seg.iter().enumerate() {
            let conv_off = g * GDN_CONV_DIM as usize * (GDN_CONV as usize - 1);
            let conv_state = sg.ctx().gdn_conv.wrapping_add(conv_off);
            let (snap_out, snap_stride) = match rewind {
                Some(rw) if ns == 1 && sg.t > 1 => (rw.gdn_conv.wrapping_add(conv_off), spec::GDN_CONV_BYTES / 4),
                _ => (std::ptr::null_mut(), 0),
            };
            let mut cv = st(ST_GDN_CONV, il);
            cv.sub = sub(i);
            cv.args.gconv = GdnConvArgs {
                x: qkv.wrapping_add(r0 * GDN_CONV_DIM as usize),
                state_in: conv_state,
                w: l.get("conv1d").f32(),
                y: qkvc.wrapping_add(r0 * GDN_CONV_DIM as usize),
                state_out: conv_state,
                t: sg.t,
                snap_out,
                snap_stride,
            };
            s.push(cv);
            r0 += sg.t as usize;
        }
        let mut r0 = 0usize;
        for (i, sg) in seg.iter().enumerate() {
            let state_off = g * (GDN_V_HEADS * GDN_K_DIM * GDN_V_DIM) as usize;
            let state = sg.ctx().gdn_state.wrapping_add(state_off);
            let (snap_out, snap_stride) = match rewind {
                Some(rw) if ns == 1 && sg.t > 1 => (rw.gdn_state.wrapping_add(state_off), spec::GDN_STATE_BYTES / 4),
                _ => (std::ptr::null_mut(), 0),
            };
            let mut co = st(ST_GDN_CORE, il);
            co.sub = sub(i);
            co.args.gcore = GdnCoreArgs {
                qkv: qkvc.wrapping_add(r0 * GDN_CONV_DIM as usize),
                z: z.wrapping_add(r0 * GDN_VAL_DIM as usize),
                a: a.wrapping_add(r0 * GDN_V_HEADS as usize),
                b: b.wrapping_add(r0 * GDN_V_HEADS as usize),
                ssm_a: l.get("ssm_a").f32(),
                dt_bias: l.get("dt_bias").f32(),
                gamma: l.get("ssm_norm").f32(),
                state_in: state,
                y: core.wrapping_add(r0 * GDN_VAL_DIM as usize),
                state_out: state,
                t: sg.t,
                snap_out,
                snap_stride,
            };
            s.push(co);
            r0 += sg.t as usize;
        }
        s.push(mm_st(il, &l.get("ssm_out"), EMBD, GDN_VAL_DIM, core, t, out));
    }

    fn add_moe(&mut self, s: &mut Vec<Stage>, il: u32, t: u32, mixed: *const f32, out: *mut f32) {
        self.add_moe_layer(s, &self.w.layers[il as usize], il, t, mixed, out);
    }

    fn add_moe_layer(&mut self, s: &mut Vec<Stage>, l: &Layer, il: u32, t: u32, mixed: *const f32, out: *mut f32) {
        let a_rows = t * TOP_K;
        let e = EXPERTS as usize;
        let tk = TOP_K as usize;
        let logits = self.scratch("moe_logits", MP * e);
        let tidx = self.scratch("moe_tidx", MP * tk) as *mut i32;
        let tw = self.scratch("moe_tw", MP * tk);
        let cnt = if self.knobs.profile {
            self.scratch(&format!("moe_cnt.{il}"), e)
        } else {
            self.scratch("moe_cnt", e)
        } as *mut u32;
        let off = self.scratch("moe_off", e + 1) as *mut u32;
        let asg = self.scratch("moe_asg", MP * tk) as *mut u32;
        let tok = self.scratch("moe_tok", MP * tk) as *mut u32;
        let igu = self.scratch("moe_igu", e + 1) as *mut u32;
        let idn = self.scratch("moe_idn", e + 1) as *mut u32;
        let gu = self.scratch("moe_gu", MP * tk * 2 * FF as usize);
        let hh = self.scratch("moe_h", MP * tk * FF as usize);
        let y = self.scratch("moe_y", MP * tk * EMBD as usize);
        let sg = self.scratch("moe_sg", MP * FF_SHARED as usize);
        let su = self.scratch("moe_su", MP * FF_SHARED as usize);
        let sh = self.scratch("moe_sh", MP * FF_SHARED as usize);
        let sd = self.scratch("moe_sd", MP * EMBD as usize);
        let sgt = self.scratch("moe_sgt", MP);

        s.push(mm_st(il, &l.get("gate_inp"), EXPERTS, EMBD, mixed, t, logits));
        let mut r = st(ST_MOE_ROUTER, il);
        r.args.router = MoeRouterArgs {
            logits,
            topk_idx: tidx,
            topk_w: tw,
            t,
        };
        s.push(r);
        let fast = u32::from(self.knobs.fast_mm);
        let mut gr = st(ST_MOE_GROUP, il);
        gr.args.group = MoeGroupArgs {
            topk_idx: tidx,
            t,
            count: cnt,
            offset: off,
            assign: asg,
            token: tok,
            item_gu: igu,
            item_dn: idn,
            fast,
        };
        s.push(gr);
        let (ge, ges) = (l.get("gate_exps"), l.get("gate_exps_s"));
        let (ue, ues) = (l.get("up_exps"), l.get("up_exps_s"));
        let (de, des) = (l.get("down_exps"), l.get("down_exps_s"));
        let f = MoeFfnArgs {
            gate: ge.d,
            up: ue.d,
            down: de.d,
            gate_s: ges.f32(),
            up_s: ues.f32(),
            down_s: des.f32(),
            x: mixed,
            gu,
            h: hh,
            y,
            count: cnt,
            offset: off,
            assign: asg,
            token: tok,
            item_gu: igu,
            item_dn: idn,
            fast,
        };
        let mut fg = st(ST_MOE_GU, il);
        fg.args.ffn = f;
        s.push(fg);
        let mut fd = st(ST_MOE_DOWN, il);
        fd.args.ffn = f;
        if self.knobs.fast_mm && self.knobs.fuse {
            // Fused SwiGLU inside op_moe_down: reads gate|up directly from `gu` during LDS staging (zero ST_SWIGLU stage).
            fd.args.ffn.h = std::ptr::null_mut();
        } else {
            let mut sw = st(ST_SWIGLU, il);
            sw.args.swiglu = SwigluArgs {
                g: gu,
                u: gu.wrapping_add(FF as usize),
                ldg: 2 * FF,
                ldu: 2 * FF,
                out: hh,
                ldo: FF,
                rows: a_rows,
                cols: FF,
            };
            s.push(sw);
        }
        s.push(fd);
        s.push(mm_st(il, &l.get("gate_shexp"), FF_SHARED, EMBD, mixed, t, sg));
        s.push(mm_st(il, &l.get("up_shexp"), FF_SHARED, EMBD, mixed, t, su));
        let mut ss = st(ST_SWIGLU, il);
        ss.args.swiglu = SwigluArgs {
            g: sg,
            u: su,
            ldg: FF_SHARED,
            ldu: FF_SHARED,
            out: sh,
            ldo: FF_SHARED,
            rows: t,
            cols: FF_SHARED,
        };
        s.push(ss);
        s.push(mm_st(il, &l.get("down_shexp"), EMBD, FF_SHARED, sh, t, sd));
        s.push(mm_st(il, &l.get("gate_inp_shexp"), 1, EMBD, mixed, t, sgt));
        let mut cb = st(ST_MOE_COMBINE, il);
        cb.args.mcomb = MoeCombineArgs {
            y,
            topk_idx: tidx,
            topk_w: tw,
            shared: sd,
            shared_gate: sgt,
            out,
            t,
        };
        s.push(cb);
    }

    fn add_attn(&mut self, s: &mut Vec<Stage>, seg: &[Seg], il: u32, t: u32, mixed: *const f32, out: *mut f32) {
        let ai = (il / 4) as usize;
        self.add_attn_layer(s, seg, &self.w.layers[il as usize], ai, il, t, mixed, out);
    }

    fn add_attn_layer(
        &mut self,
        s: &mut Vec<Stage>,
        seg: &[Seg],
        l: &Layer,
        ai: usize,
        il: u32,
        t: u32,
        mixed: *const f32,
        out: *mut f32,
    ) {
        let max_sel = IDX_BUDGET + IDX_RATIO - 1;
        let topk = IDX_BUDGET / IDX_RATIO;
        let scores_cap = MP * (self.buffers.max_slot_tokens / IDX_RATIO) as usize;
        let q = self.scratch("att_q", MP * (HEADS * 2 * HEAD_DIM) as usize);
        let k = self.scratch("att_k", MP * (KV_HEADS * HEAD_DIM) as usize);
        let v = self.scratch("att_v", MP * (KV_HEADS * HEAD_DIM) as usize);
        let iq = self.scratch("att_iq", MP * (IDX_HEADS * IDX_DIM) as usize);
        let ik = self.scratch("att_ik", MP * IDX_DIM as usize);
        let qo = self.scratch("att_qo", MP * (HEADS * HEAD_DIM) as usize);
        let go = self.scratch("att_go", MP * (HEADS * HEAD_DIM) as usize);
        let iqo = self.scratch("att_iqo", MP * (IDX_HEADS * IDX_DIM) as usize);
        let scores = self.scratch("att_scores", scores_cap);
        let sel = self.scratch("att_sel", MP * max_sel as usize) as *mut i32;
        let sel_n = self.scratch("att_seln", MP) as *mut u32;
        let ao = self.scratch("att_out", MP * (HEADS * HEAD_DIM) as usize);

        s.push(mm_st(il, &l.get("q"), HEADS * 2 * HEAD_DIM, EMBD, mixed, t, q));
        s.push(mm_st(il, &l.get("k"), KV_HEADS * HEAD_DIM, EMBD, mixed, t, k));
        s.push(mm_st(il, &l.get("v"), KV_HEADS * HEAD_DIM, EMBD, mixed, t, v));
        s.push(mm_st(il, &l.get("idx_q"), IDX_HEADS * IDX_DIM, EMBD, mixed, t, iq));
        s.push(mm_st(il, &l.get("idx_k"), IDX_DIM, EMBD, mixed, t, ik));

        let (mut prep, mut pool, mut score, mut select, mut attend) = (vec![], vec![], vec![], vec![], vec![]);
        let mut soff = 0usize;
        let ns = seg.len() as u32;
        let mut r = 0usize;
        for (i, sg) in seg.iter().enumerate() {
            let c = sg.ctx();
            let (ti, p0, max_nb) = (sg.t, c.n, c.max / IDX_RATIO);
            let sub = if ns > 1 { i as u32 + 1 } else { 0 };
            assert!(
                c.max <= self.buffers.max_slot_tokens,
                "context max {} exceeds pool max_slot_tokens {}",
                c.max,
                self.buffers.max_slot_tokens
            );
            // The K and V cells of layer `ai` start `ai * max` cells into `c.kv`; a cell is 1,024 `f32` or `f16`
            // values (`c.kv_f16`).
            let kv_f16 = c.kv_f16;
            let cell_bytes = c.kv_format().row_bytes() as usize / spec::QSA_LAYERS as usize;
            let kv =
                c.kv.cast::<u8>()
                    .wrapping_add(ai * c.max as usize * cell_bytes)
                    .cast::<f32>();
            let ikc = c.idx_keys.wrapping_add(ai * c.max as usize * IDX_DIM as usize);
            let pkc = c.idx_pooled.wrapping_add(ai * max_nb as usize * IDX_DIM as usize);
            assert!(
                c.pooled_n <= p0 / IDX_RATIO,
                "pooled_n {} past {}",
                c.pooled_n,
                p0 / IDX_RATIO
            );
            assert!(
                soff + ti as usize * max_nb as usize <= scores_cap,
                "att_scores overflow: need {}, cap {scores_cap}",
                soff + ti as usize * max_nb as usize
            );

            let mut pr = st(ST_ATTN_PREP, il);
            pr.sub = sub;
            pr.args.aprep = AttnPrepArgs {
                q_raw: q.wrapping_add(r * (HEADS * 2 * HEAD_DIM) as usize),
                k_raw: k.wrapping_add(r * (KV_HEADS * HEAD_DIM) as usize),
                v_raw: v.wrapping_add(r * (KV_HEADS * HEAD_DIM) as usize),
                iq_raw: iq.wrapping_add(r * (IDX_HEADS * IDX_DIM) as usize),
                ik_raw: ik.wrapping_add(r * IDX_DIM as usize),
                q_gamma: l.get("q_norm").f32(),
                k_gamma: l.get("k_norm").f32(),
                idxq_gamma: l.get("idx_q_norm").f32(),
                inv_freq: self.buffers.inv_freq,
                t: ti,
                p0,
                q_out: qo.wrapping_add(r * (HEADS * HEAD_DIM) as usize),
                gate_out: go.wrapping_add(r * (HEADS * HEAD_DIM) as usize),
                iq_out: iqo.wrapping_add(r * (IDX_HEADS * IDX_DIM) as usize),
                kv_cache: kv,
                ik_cache: ikc,
                mrope_pos: c.mrope_pos,
                kv_f16,
            };
            prep.push(pr);

            let sel_args = AttnSelectArgs {
                iq_out: iqo.wrapping_add(r * (IDX_HEADS * IDX_DIM) as usize),
                ik_cache: ikc,
                idxk_gamma: l.get("idx_k_norm").f32(),
                inv_freq: self.buffers.inv_freq,
                t: ti,
                p0,
                budget: IDX_BUDGET,
                ratio: IDX_RATIO,
                block_scores: scores.wrapping_add(soff),
                block_scores_out: std::ptr::null_mut(),
                sel: sel.wrapping_add(r * max_sel as usize),
                sel_count: sel_n.wrapping_add(r),
                max_nb,
                max_sel,
                block_topk_max: topk,
                pooled: pkc,
                pool_b0: c.pooled_n,
                mrope_pos: c.mrope_pos,
            };
            let new_blocks = (p0 + ti) / IDX_RATIO > c.pooled_n;
            if new_blocks {
                let mut pl = st(ST_ATTN_POOL, il);
                pl.sub = sub;
                pl.args.asel = sel_args;
                pool.push(pl);
            }
            let sparse = p0 + ti > max_sel;
            if sparse {
                let mut sc = st(ST_ATTN_SCORE, il);
                sc.sub = sub;
                sc.args.asel = sel_args;
                score.push(sc);
            }
            let mut em = st(ST_ATTN_EMIT, il);
            em.sub = sub;
            em.args.asel = sel_args;
            select.push(em);

            let mut at = st(ST_ATTN_CORE, il);
            at.sub = sub;
            at.args.aatt = AttnAttendArgs {
                q_out: qo.wrapping_add(r * (HEADS * HEAD_DIM) as usize),
                gate_out: go.wrapping_add(r * (HEADS * HEAD_DIM) as usize),
                kv_cache: kv,
                sel: sel.wrapping_add(r * max_sel as usize),
                sel_count: sel_n.wrapping_add(r),
                t: ti,
                max_sel,
                attn_out: ao.wrapping_add(r * (HEADS * HEAD_DIM) as usize),
                kv_f16,
            };
            attend.push(at);
            soff += ti as usize * max_nb as usize;
            r += ti as usize;
        }
        s.extend(prep);
        s.extend(pool);
        s.extend(score);
        s.extend(select);
        s.extend(attend);
        s.push(mm_st(il, &l.get("o"), EMBD, HEADS * HEAD_DIM, ao, t, out));
    }
}

/// Build the 10 pool stages that populate `idx_pooled` for blocks `0..n/4` after a `set_n` restore.
pub(crate) fn pool_stages(w: &Weights, c: &Qwen4Context, inv_freq: *const f32) -> Vec<Stage> {
    let nb = c.n / IDX_RATIO;
    if nb == 0 {
        return Vec::new();
    }
    let max_nb = c.max / IDX_RATIO;
    let mut stages = Vec::with_capacity(spec::QSA_LAYERS as usize);
    for ai in 0..spec::QSA_LAYERS as usize {
        let il = (ai as u32) * 4 + 3;
        let l = &w.layers[il as usize];
        let mut pl = st(ST_ATTN_POOL, il);
        pl.args.asel = AttnSelectArgs {
            iq_out: std::ptr::null(),
            ik_cache: c.idx_keys.wrapping_add(ai * c.max as usize * IDX_DIM as usize),
            idxk_gamma: l.get("idx_k_norm").f32(),
            inv_freq,
            t: c.n,
            p0: 0,
            budget: IDX_BUDGET,
            ratio: IDX_RATIO,
            block_scores: std::ptr::null_mut(),
            block_scores_out: std::ptr::null_mut(),
            sel: std::ptr::null_mut(),
            sel_count: std::ptr::null_mut(),
            max_nb,
            max_sel: 0,
            block_topk_max: 0,
            pooled: c.idx_pooled.wrapping_add(ai * max_nb as usize * IDX_DIM as usize),
            pool_b0: 0,
            mrope_pos: c.mrope_pos,
        };
        stages.push(pl);
    }
    stages
}

// ---- pass rewrites (split_k, fuse_prologues, fuse_hc, fuse_hc_mix) ----

fn split_k(stages: &mut Vec<Stage>, ends: &mut [u32], part: *mut f32, part_cap: usize, own_ranges: bool) {
    let mut out = Vec::with_capacity(stages.len() + 128);
    let mut ei = 0usize;
    let mut new_ends = Vec::with_capacity(ends.len());
    let mut next = 0usize;
    for (i, &orig) in stages.iter().enumerate() {
        while ei < ends.len() && ends[ei] as usize == i {
            new_ends.push(out.len() as u32);
            ei += 1;
        }
        if orig.op == ST_MM_WMMA {
            let a = orig.mm();
            // Split depends ONLY on matrix shape `(n, k)` (never on `t`), so decode (t<=16) and prefill (t>16)
            // sum partials in the exact same floating-point order (`segments_exact_bits`).
            if a.x_row.is_null() && a.y_row.is_null() && a.yout == YOUT_PLAIN {
                let ks = mm_wmma_ksplit(a.n, a.k);
                if ks > 1 {
                    let max_need = ks as usize * MAX_PASS_TOKENS as usize * a.n as usize;
                    assert!(
                        max_need <= part_cap,
                        "split-K partials for {}x{} at MAX_PASS_TOKENS={} (ks={ks}, {max_need} floats) exceed PART_FLOATS={part_cap}",
                        a.n,
                        a.k,
                        MAX_PASS_TOKENS
                    );
                    let need = ks as usize * a.t as usize * a.n as usize;
                    let mut m = orig;
                    m.mm_mut().ksplit = ks;
                    if own_ranges {
                        let aligned = need.div_ceil(64) * 64;
                        if next + aligned > part_cap {
                            next = 0;
                        }
                        m.mm_mut().part = part.wrapping_add(next);
                        next += aligned;
                    } else {
                        m.mm_mut().part = part;
                    }
                    let mut sum = st(ST_MM_KSUM, orig.layer);
                    sum.args.mm = *m.mm();
                    out.push(m);
                    out.push(sum);
                    continue;
                }
            }
        }
        out.push(orig);
    }
    while ei < ends.len() {
        new_ends.push(out.len() as u32);
        ei += 1;
    }
    *stages = out;
    ends.copy_from_slice(&new_ends);
}

fn fuse_prologues(stages: &mut Vec<Stage>, ends: &mut [u32], part2: *mut f32, part_cap: usize) {
    // Pattern 1: ST_MM_WMMA(ks>1, part) -> ST_MM_KSUM(->down) -> ST_SILU_SCALE(down->act) -> ST_MM_WMMA(x=act)
    // Fuse ksum + silu_scale into consumer's XIN_SILU_SUM!
    // Pattern 2: shared expert gate (split-K) + up (split-K, redirected to part2) + swiglu -> down (XIN_SWIGLU_SUM).
    let end_set: Vec<usize> = ends.iter().map(|&e| e as usize).collect();
    let is_end = |idx: usize| end_set.binary_search(&idx).is_ok();
    let mut out = Vec::with_capacity(stages.len());
    let mut map_end = vec![0u32; stages.len() + 1];
    let mut i = 0usize;
    while i < stages.len() {
        map_end[i] = out.len() as u32;
        if i + 3 < stages.len()
            && !is_end(i + 1)
            && !is_end(i + 2)
            && !is_end(i + 3)
            && stages[i].op == ST_MM_WMMA
            && stages[i + 1].op == ST_MM_KSUM
            && stages[i + 2].op == ST_SILU_SCALE
            && stages[i + 3].op == ST_MM_WMMA
        {
            let m0 = stages[i].mm();
            let ks = stages[i + 1].mm();
            let si = stages[i + 2].silu();
            let m1 = stages[i + 3].mm();
            if m0.ksplit > 1
                && ks.part == m0.part
                && ks.y.cast_const() == si.x
                && si.y.cast_const() == m1.x
                && m1.k == m0.n
                && m1.t == m0.t
                && m1.xin == XIN_PLAIN
                && m1.x_row.is_null()
            {
                out.push(stages[i]);
                let mut fused = stages[i + 3];
                let fm = fused.mm_mut();
                fm.xin = XIN_SILU_SUM;
                fm.xks = m0.ksplit;
                fm.xp = m0.part;
                fm.xscale = si.scale;
                out.push(fused);
                map_end[i + 1] = out.len() as u32;
                map_end[i + 2] = out.len() as u32;
                map_end[i + 3] = out.len() as u32;
                i += 4;
                continue;
            }
        }
        if i + 5 < stages.len()
            && !(1..=5).any(|d| is_end(i + d))
            && stages[i].op == ST_MM_WMMA
            && stages[i + 1].op == ST_MM_KSUM
            && stages[i + 2].op == ST_MM_WMMA
            && stages[i + 3].op == ST_MM_KSUM
            && stages[i + 4].op == ST_SWIGLU
            && stages[i + 5].op == ST_MM_WMMA
        {
            let g0 = stages[i].mm();
            let gk = stages[i + 1].mm();
            let u0 = stages[i + 2].mm();
            let uk = stages[i + 3].mm();
            let sw = stages[i + 4].swiglu();
            let dn = stages[i + 5].mm();
            let need = u0.ksplit as usize * u0.t as usize * u0.n as usize;
            if g0.ksplit > 1
                && u0.ksplit == g0.ksplit
                && need <= part_cap
                && gk.y.cast_const() == sw.g
                && uk.y.cast_const() == sw.u
                && sw.out.cast_const() == dn.x
                && dn.k == g0.n
                && dn.t == g0.t
                && dn.xin == XIN_PLAIN
                && dn.x_row.is_null()
            {
                out.push(stages[i]);
                let mut u_moved = stages[i + 2];
                u_moved.mm_mut().part = part2;
                out.push(u_moved);
                let mut fused = stages[i + 5];
                let fm = fused.mm_mut();
                fm.xin = XIN_SWIGLU_SUM;
                fm.xks = g0.ksplit;
                fm.xp = g0.part;
                fm.xp2 = part2;
                out.push(fused);
                for d in 1..=5 {
                    map_end[i + d] = out.len() as u32;
                }
                i += 6;
                continue;
            }
        }
        out.push(stages[i]);
        i += 1;
    }
    map_end[stages.len()] = out.len() as u32;
    for e in ends.iter_mut() {
        *e = map_end[*e as usize];
    }
    *stages = out;
}

fn fuse_hc(stages: &mut Vec<Stage>, ends: &mut [u32]) {
    let mut out = Vec::with_capacity(stages.len());
    let mut map_end = vec![0u32; stages.len() + 1];
    let mut i = 0usize;
    while i < stages.len() {
        map_end[i] = out.len() as u32;
        if i + 1 < stages.len() && stages[i].op == ST_HC_COMBINE && stages[i + 1].op == ST_RMS {
            let c = *stages[i].comb();
            let r = *stages[i + 1].rms();
            if r.x.cast_mut() == c.h
                && r.t == c.t
                && r.n_groups == 4
                && r.d == c.e
                && r.ldx == 4 * c.e
                && r.gamma_per_group != 0
            {
                let mut fused = st(ST_HC_COMBINE_RMS, stages[i].layer);
                fused.args.combrms = HcCombineRmsArgs { c, r };
                out.push(fused);
                map_end[i + 1] = out.len() as u32;
                i += 2;
                continue;
            }
        }
        out.push(stages[i]);
        i += 1;
    }
    map_end[stages.len()] = out.len() as u32;
    for e in ends.iter_mut() {
        *e = map_end[*e as usize];
    }
    *stages = out;
}

fn fuse_hc_mix(stages: &mut Vec<Stage>, ends: &mut [u32]) {
    let end_set: Vec<usize> = ends.iter().map(|&e| e as usize).collect();
    let is_end = |idx: usize| end_set.binary_search(&idx).is_ok();
    let mut out = Vec::with_capacity(stages.len());
    let mut map_end = vec![0u32; stages.len() + 1];
    let mut i = 0usize;
    while i < stages.len() {
        map_end[i] = out.len() as u32;
        // Two patterns:
        // (a) ST_MM_WMMA(up) -> ST_MM(inject) -> ST_HC_MIX
        // (b) ST_MM_WMMA(up) -> ST_HC_MIX (final mixer, z == null)
        if i + 2 < stages.len()
            && !is_end(i + 1)
            && !is_end(i + 2)
            && stages[i].op == ST_MM_WMMA
            && stages[i + 1].op == ST_MM
            && stages[i + 2].op == ST_HC_MIX
        {
            let up = stages[i].mm();
            let inj = stages[i + 1].mm();
            let mix = stages[i + 2].mix();
            if up.ksplit <= 1
                && up.y_row.is_null()
                && up.y.cast_const() == mix.up
                && up.n == 4 * mix.e
                && inj.y.cast_const() == mix.z
                && mix.e.is_multiple_of(16)
            {
                // Run inject BEFORE up so up's epilogue reads finished z!
                out.push(stages[i + 1]);
                let mut fused = stages[i];
                let fm = fused.mm_mut();
                fm.yout = YOUT_HC_MIX;
                fm.mix_xn = mix.xn;
                fm.mix_z = mix.z;
                fm.mix_out = mix.mixed;
                fm.mix_inject = mix.inject;
                fm.mix_e = mix.e;
                out.push(fused);
                map_end[i + 1] = out.len() as u32;
                map_end[i + 2] = out.len() as u32;
                i += 3;
                continue;
            }
        }
        if i + 1 < stages.len() && !is_end(i + 1) && stages[i].op == ST_MM_WMMA && stages[i + 1].op == ST_HC_MIX {
            let up = stages[i].mm();
            let mix = stages[i + 1].mix();
            if up.ksplit <= 1
                && up.y_row.is_null()
                && up.y.cast_const() == mix.up
                && up.n == 4 * mix.e
                && mix.z.is_null()
                && mix.e.is_multiple_of(16)
            {
                let mut fused = stages[i];
                let fm = fused.mm_mut();
                fm.yout = YOUT_HC_MIX;
                fm.mix_xn = mix.xn;
                fm.mix_z = std::ptr::null();
                fm.mix_out = mix.mixed;
                fm.mix_inject = std::ptr::null_mut();
                fm.mix_e = mix.e;
                out.push(fused);
                map_end[i + 1] = out.len() as u32;
                i += 2;
                continue;
            }
        }
        out.push(stages[i]);
        i += 1;
    }
    map_end[stages.len()] = out.len() as u32;
    for e in ends.iter_mut() {
        *e = map_end[*e as usize];
    }
    *stages = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_head8_knob_is_on_unless_set_to_zero() {
        let knobs = |v: Option<&str>| {
            Knobs::from(true, |name| {
                if name == "QWEN4_DRAFT_HEAD8" {
                    v.map(str::to_owned)
                } else {
                    None
                }
            })
        };
        assert!(knobs(None).unwrap().draft_head8);
        assert!(knobs(Some("1")).unwrap().draft_head8);
        assert!(!knobs(Some("0")).unwrap().draft_head8);
        assert!(knobs(Some("2")).is_err());
    }

    fn fake(kind: u32, ne: [u64; 3], row_bytes: u64, addr: usize) -> Tensor {
        // Host-only: the stage keeps the address; nothing reads it.
        Tensor {
            kind,
            ne,
            row_bytes,
            d: addr as *const u8,
        }
    }

    #[test]
    fn int8_lm_head_stage_carries_its_f16_scales_and_bf16_has_none() {
        let (n, k) = (u64::from(VOCAB), u64::from(EMBD));
        let head8 = fake(WTYPE_INT8_G128, [k, n, 1], k, 0x1000);
        let scales = fake(WTYPE_F16, [k / 128, n, 1], k / 128 * 2, 0x2000);
        let f32s = fake(WTYPE_F32, [k / 128, n, 1], k / 128 * 4, 0x2000);
        let bf16 = fake(WTYPE_BF16_TILED, [k, n, 1], k * 2, 0x3000);
        let (x, y) = (0x4000 as *const f32, 0x5000 as *mut f32);

        let s = head_stage(LAYERS, &head8, Some(&scales), x, EMBD, 2, y, VOCAB);
        assert_eq!(s.op, ST_MM);
        let a = s.mm();
        assert_eq!(a.r#type, WTYPE_INT8_G128);
        assert_eq!(a.scales, 0x2000 as *const f32);
        assert_eq!((a.n, a.k, a.t, a.ldw), (VOCAB, EMBD, 2, k));

        let s = head_stage(LAYERS, &bf16, None, x, EMBD, 1, y, VOCAB);
        assert!(s.mm().scales.is_null());

        // The E4M3 draft head takes its f32 block scales.
        let e4m3 = fake(WTYPE_FP8_BLOCK128, [k, n, 1], k, 0x6000);
        let s = head_stage(1, &e4m3, Some(&f32s), x, EMBD, 1, y, VOCAB);
        assert_eq!(s.mm().scales, 0x2000 as *const f32);
        assert_eq!(s.mm().r#type, WTYPE_FP8_BLOCK128);

        assert_eq!(head_scales(head8, Some(scales)).unwrap().map(|t| t.d), Some(scales.d));
        assert!(head_scales(head8, None).is_err());
        assert!(head_scales(head8, Some(f32s)).is_err());
        assert!(head_scales(bf16, None).unwrap().is_none());
        assert!(head_scales(bf16, Some(scales)).is_err());
    }

    #[test]
    #[should_panic(expected = "needs scales exactly when it is 8-bit")]
    fn int8_lm_head_stage_without_scales_panics() {
        let (n, k) = (u64::from(VOCAB), u64::from(EMBD));
        let head8 = fake(WTYPE_INT8_G128, [k, n, 1], k, 0x1000);
        head_stage(
            LAYERS,
            &head8,
            None,
            std::ptr::null(),
            EMBD,
            1,
            std::ptr::null_mut(),
            VOCAB,
        );
    }

    #[test]
    fn eight_bit_heads_run_on_op_mm() {
        // Row-major E4M3 (FP8 K=2048 path) and int8 (INT8_G128 path) take `op_mm` in both modes; only BF16 goes to
        // WMMA.
        assert_eq!(mm_op(WTYPE_FP8_BLOCK128, VOCAB, EMBD, true), ST_MM);
        assert_eq!(mm_op(WTYPE_FP8_BLOCK128, VOCAB, EMBD, false), ST_MM);
        assert_eq!(mm_op(WTYPE_INT8_G128, VOCAB, EMBD, true), ST_MM);
        assert_eq!(mm_op(WTYPE_INT8_G128, VOCAB, EMBD, false), ST_MM);
        assert_eq!(mm_op(WTYPE_BF16_TILED, VOCAB, EMBD, true), ST_MM_WMMA);
    }
}
