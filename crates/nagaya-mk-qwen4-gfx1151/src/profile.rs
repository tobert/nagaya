//! Bytes that each stage moves, for the `QWEN4_PROFILE=1` stage profile.
//!
//! The host derives the bytes from the stage list alone, so the profile costs nothing when it is off and moves no
//! bit when it is on. The rules:
//! - `weight` counts each weight byte once, at the size of its type: F32 4, BF16 2, FP8 and int8 1 byte for each
//!   element, one `f32` scale for each 128 x 128 block of FP8 and one `f16` scale for each row and 128 columns of
//!   int8. It is exact. Norm vectors and conv taps count as weights.
//! - `other` counts each activation, state, cache, and table buffer that the stage reads or writes once, at the
//!   extent that the arguments give. A re-read from the cache does not count. It is exact except where `estimate`
//!   is 1: the KV cells of a sparse attention over more than one token (the union of the selections is not known on
//!   the host), and the embedding rows of more than one token (two tokens can share a row). The rope table and the
//!   M-RoPE coordinates (a few bytes for each token) do not count.
//! - `per_expert` is the weight of one routed expert. The profile reads the `count` buffer of the stage after the
//!   pass and multiplies `per_expert` by the experts with a nonzero count. The builder gives each layer its own
//!   `count` buffer when the profile is on, so the count of each layer survives the pass.

use std::collections::HashMap;

use crate::stage::*;

const F: u64 = 4;

/// Values in one K and V cell of one attention layer (2 * 2 heads * 256).
const KV_CELL_VALUES: u64 = 2 * KV_HEADS as u64 * HEAD_DIM as u64;

/// Bytes of one K or V value: 2 for f16 cells (`QWEN4_KV_F16=1`), 4 for f32 cells.
fn kv_value_bytes(kv_f16: u32) -> u64 {
    if kv_f16 != 0 { 2 } else { F }
}

/// Weight bytes of an `n x k` matrix of type `kind`, with the FP8 block scales.
pub(crate) fn weight_bytes(kind: u32, n: u32, k: u32) -> u64 {
    let (n, k) = (u64::from(n), u64::from(k));
    match kind {
        WTYPE_F32 => 4 * n * k,
        WTYPE_BF16 | WTYPE_BF16_TILED => 2 * n * k,
        WTYPE_FP8_BLOCK128 | WTYPE_FP8_TILED => n * k + F * n.div_ceil(128) * k.div_ceil(128),
        // int8 codes and one f16 scale for each row and 128 columns.
        WTYPE_INT8_G128 => n * k + 2 * n * k.div_ceil(128),
        other => panic!("weight_bytes: weight type {other} has no byte rule; add one to src/profile.rs"),
    }
}

/// Cells that token `tok` of an attention pass from `p0` selects (`attn_select_emit` in `hip/src/ops/attn.h`).
fn selected_cells(a: &AttnSelectArgs, tok: u32) -> u64 {
    let n_vis = u64::from(a.p0) + u64::from(tok) + 1;
    let ratio = u64::from(a.ratio);
    let blocks = n_vis / ratio;
    let chosen = blocks.min(u64::from(a.budget) / ratio);
    if chosen == blocks {
        n_vis
    } else {
        chosen * ratio + (n_vis - blocks * ratio)
    }
}

/// Index blocks that token `tok` scores (`op_attn_score`).
fn scored_blocks(a: &AttnSelectArgs, tok: u32) -> u64 {
    (u64::from(a.p0) + u64::from(tok) + 1) / u64::from(a.ratio)
}

fn bytes(weight: u64, other: u64) -> StageBytes {
    StageBytes {
        weight,
        other,
        ..StageBytes::default()
    }
}

/// Bytes of `op_attn_score`: the pooled keys (or the raw keys it pools), the index queries, and the scores.
fn score_bytes(a: &AttnSelectArgs) -> StageBytes {
    let t = u64::from(a.t);
    let (idx_heads, idx_dim) = (u64::from(IDX_HEADS), u64::from(IDX_DIM));
    // The last token sees the most blocks; the others read a prefix of them.
    let blocks = scored_blocks(a, a.t - 1);
    let scores: u64 = (0..a.t).map(|tok| scored_blocks(a, tok)).sum();
    let (weight, keys) = if a.pooled.is_null() {
        (F * idx_dim, F * blocks * u64::from(a.ratio) * idx_dim)
    } else {
        (0, F * blocks * idx_dim)
    };
    bytes(weight, keys + F * t * idx_heads * idx_dim + F * scores)
}

/// Bytes of `attn_select_emit`: the scores in, the selection and its count out. A token that selects every block
/// (the dense branch) reads no score.
fn emit_bytes(a: &AttnSelectArgs) -> StageBytes {
    let t = u64::from(a.t);
    let block_topk = u64::from(a.budget) / u64::from(a.ratio);
    let scores: u64 = (0..a.t)
        .map(|tok| scored_blocks(a, tok))
        .filter(|&nb| nb > block_topk)
        .sum();
    bytes(0, F * scores + F * t * u64::from(a.max_sel) + F * t)
}

/// The bytes of each stage of `stages`, in order. A stage that needs a stage before it (an expert op needs the
/// group of its `count` buffer, an attention needs the selection of its layer and segment) panics without it.
pub(crate) fn stage_bytes(stages: &[Stage]) -> Vec<StageBytes> {
    let mut group_t: HashMap<usize, u32> = HashMap::new();
    let mut select: HashMap<(u32, u32), AttnSelectArgs> = HashMap::new();
    stages
        .iter()
        .map(|s| {
            if s.op == ST_MOE_GROUP {
                group_t.insert(s.group().count as usize, s.group().t);
            }
            if matches!(s.op, ST_ATTN_EMIT | ST_ATTN_SELECT) {
                select.insert((s.layer, s.sub), *s.asel());
            }
            one_stage(s, &group_t, &select)
        })
        .collect()
}

fn one_stage(s: &Stage, group_t: &HashMap<usize, u32>, select: &HashMap<(u32, u32), AttnSelectArgs>) -> StageBytes {
    let (experts, top_k, embd, ff) = (u64::from(EXPERTS), u64::from(TOP_K), u64::from(EMBD), u64::from(FF));
    let (heads, head_dim) = (u64::from(HEADS), u64::from(HEAD_DIM));
    let (idx_heads, idx_dim) = (u64::from(IDX_HEADS), u64::from(IDX_DIM));
    match s.op {
        ST_MM | ST_MM_WMMA | ST_MM_KSUM => mm_bytes(s),
        ST_RMS => {
            let a = s.rms();
            let cols = u64::from(a.n_groups) * u64::from(a.d);
            let gamma = if a.gamma_per_group != 0 { cols } else { u64::from(a.d) };
            bytes(F * gamma, 2 * F * u64::from(a.t) * cols)
        }
        ST_SILU_SCALE => bytes(0, 2 * F * u64::from(s.silu().n)),
        ST_HC_MIX => {
            let a = s.mix();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            let inject = if a.z.is_null() { 0 } else { 2 * t * 4 };
            bytes(0, F * (2 * t * 4 * e + t * e + inject))
        }
        ST_HC_COMBINE => {
            let a = s.comb();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            bytes(0, F * (2 * t * 4 * e + t * e + t * 4))
        }
        ST_HC_COMBINE_RMS => {
            let a = s.combrms();
            let (t, e) = (u64::from(a.c.t), u64::from(a.c.e));
            bytes(F * 4 * e, F * (2 * t * 4 * e + t * e + t * 4 + t * 4 * e))
        }
        ST_EMBED => {
            let a = s.embed();
            let (t, k) = (u64::from(a.t), u64::from(a.k));
            StageBytes {
                weight: 2 * t * k,
                other: F * t + F * t * k,
                estimate: u32::from(a.t > 1),
                ..StageBytes::default()
            }
        }
        ST_REPEAT4 => {
            let a = s.rep();
            let (t, d) = (u64::from(a.t), u64::from(a.d));
            bytes(0, F * (t * d + t * 4 * d))
        }
        ST_PLE_GATE => {
            let a = s.pgate();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            bytes(0, F * (2 * t * 4 * e + t * e + t * 4 * e))
        }
        ST_PLE_CONV => {
            let a = s.pconv();
            let (t, c) = (u64::from(a.t), u64::from(a.c));
            let snaps = if a.snap_out.is_null() {
                0
            } else {
                t.saturating_sub(1) * 9 * c
            };
            bytes(F * 4 * c, F * (2 * t * c + 2 * 9 * c + snaps))
        }
        ST_ADD => bytes(0, 4 * F * u64::from(s.add().n)),
        ST_BCAST_ADD => {
            let a = s.badd();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            bytes(0, F * (2 * t * 4 * e + t * e))
        }
        ST_GDN_CONV => {
            let a = s.gconv();
            let (t, dim, taps) = (u64::from(a.t), u64::from(GDN_CONV_DIM), u64::from(GDN_CONV));
            let state = (taps - 1) * dim;
            let snaps = if a.snap_out.is_null() {
                0
            } else {
                t.saturating_sub(1) * state
            };
            bytes(F * taps * dim, F * (2 * t * dim + 2 * state + snaps))
        }
        ST_GDN_CORE => {
            let a = s.gcore();
            let t = u64::from(a.t);
            let v_heads = u64::from(GDN_V_HEADS);
            let state = v_heads * u64::from(GDN_K_DIM) * u64::from(GDN_V_DIM);
            let snaps = if a.snap_out.is_null() {
                0
            } else {
                t.saturating_sub(1) * state
            };
            let acts = t * (u64::from(GDN_CONV_DIM) + 2 * u64::from(GDN_VAL_DIM) + 2 * v_heads);
            bytes(F * (2 * v_heads + u64::from(GDN_V_DIM)), F * (2 * state + snaps + acts))
        }
        ST_MOE_ROUTER => {
            let t = u64::from(s.router().t);
            bytes(0, F * (t * experts + 2 * t * top_k))
        }
        ST_MOE_GROUP => {
            let rows = u64::from(s.group().t) * top_k;
            bytes(0, F * rows + F * (experts + 3 * (experts + 1)) + 2 * F * rows)
        }
        ST_MOE_GU | ST_MOE_DOWN => {
            let a = s.ffn();
            let t = *group_t
                .get(&(a.count as usize))
                .unwrap_or_else(|| panic!("layer {}: expert op before the group of its count buffer", s.layer));
            let (t, rows) = (u64::from(t), u64::from(t) * top_k);
            let tables = F * (experts + 2 * (experts + 1));
            let (per_expert, other) = if s.op == ST_MOE_GU {
                let w = 2 * weight_bytes(WTYPE_FP8_BLOCK128, FF, EMBD);
                (w, F * t * embd + F * rows + F * rows * 2 * ff + tables)
            } else {
                let w = weight_bytes(WTYPE_FP8_BLOCK128, EMBD, FF);
                let x = if a.h.is_null() { rows * 2 * ff } else { rows * ff };
                (w, F * x + F * rows + F * rows * embd + tables)
            };
            StageBytes {
                other,
                per_expert,
                ..StageBytes::default()
            }
        }
        ST_SWIGLU => {
            let a = s.swiglu();
            bytes(0, 3 * F * u64::from(a.rows) * u64::from(a.cols))
        }
        ST_MOE_COMBINE => {
            let t = u64::from(s.mcomb().t);
            bytes(0, F * (t * top_k * embd + 2 * t * top_k + 2 * t * embd + t))
        }
        ST_ATTN_PREP => {
            let a = s.aprep();
            let t = u64::from(a.t);
            let kv = 2 * u64::from(KV_HEADS) * head_dim;
            let ins = heads * 2 * head_dim + kv + idx_heads * idx_dim + idx_dim;
            let outs = 2 * heads * head_dim + idx_heads * idx_dim + idx_dim;
            let cells = kv_value_bytes(a.kv_f16) * t * KV_CELL_VALUES;
            bytes(F * (2 * head_dim + idx_dim), F * t * (ins + outs) + cells)
        }
        ST_ATTN_POOL => {
            let a = s.asel();
            let blocks = (u64::from(a.p0) + u64::from(a.t)) / u64::from(a.ratio) - u64::from(a.pool_b0);
            bytes(F * idx_dim, F * blocks * (u64::from(a.ratio) + 1) * idx_dim)
        }
        ST_ATTN_SCORE => score_bytes(s.asel()),
        ST_ATTN_EMIT => emit_bytes(s.asel()),
        ST_ATTN_SELECT => {
            let (sc, em) = (score_bytes(s.asel()), emit_bytes(s.asel()));
            // The fused op keeps its scores in the scratch row it writes, then reads them back.
            bytes(sc.weight, sc.other + em.other)
        }
        ST_ATTN_CORE => {
            let a = s.aatt();
            let sel = select
                .get(&(s.layer, s.sub))
                .unwrap_or_else(|| panic!("layer {} segment {}: attention before its selection", s.layer, s.sub));
            assert_eq!(
                sel.t, a.t,
                "layer {}: attention and selection token counts differ",
                s.layer
            );
            let t = u64::from(a.t);
            let chosen: Vec<u64> = (0..a.t).map(|tok| selected_cells(sel, tok)).collect();
            let sum: u64 = chosen.iter().sum();
            let visible = u64::from(sel.p0) + t;
            let last = chosen[chosen.len() - 1];
            // One token, or a dense selection (the last token sees every cell), gives the exact union.
            let (cells, estimate) = if a.t == 1 || last == visible {
                (last, 0)
            } else {
                (visible.min(sum), 1)
            };
            StageBytes {
                other: cells * KV_CELL_VALUES * kv_value_bytes(a.kv_f16) + F * (3 * t * heads * head_dim + sum + t),
                estimate,
                ..StageBytes::default()
            }
        }
        op => panic!("stage op {op} has no byte rule; add one to src/profile.rs"),
    }
}

fn mm_bytes(s: &Stage) -> StageBytes {
    let a = s.mm();
    let (t, n, k) = (u64::from(a.t), u64::from(a.n), u64::from(a.k));
    let ks = u64::from(a.ksplit.max(1));
    if s.op == ST_MM_KSUM {
        return bytes(0, F * (ks * t * n + t * n));
    }
    let x = match a.xin {
        XIN_PLAIN => t * k,
        XIN_SILU_SUM => u64::from(a.xks) * t * k,
        XIN_SWIGLU_SUM => 2 * u64::from(a.xks) * t * k,
        other => panic!("layer {}: matmul input mode {other} has no byte rule", s.layer),
    };
    let rows = u64::from(!a.x_row.is_null()) * t + u64::from(!a.y_row.is_null()) * t;
    let y = if a.yout == YOUT_HC_MIX {
        let e = u64::from(a.mix_e);
        let inject = if a.mix_z.is_null() { 0 } else { 2 * t * 4 };
        t * 4 * e + t * e + inject
    } else if ks > 1 {
        ks * t * n
    } else {
        t * n
    };
    bytes(weight_bytes(a.r#type, a.n, a.k), F * (x + rows + y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::st;

    fn ptr<T>(at: usize) -> *mut T {
        at as *mut T
    }

    fn mm(op: u32, kind: u32, n: u32, k: u32, t: u32, ksplit: u32) -> Stage {
        let mut s = st(op, 0);
        let a = s.mm_mut();
        a.r#type = kind;
        a.w = ptr(0x1000);
        a.n = n;
        a.k = k;
        a.t = t;
        a.x = ptr(0x2000);
        a.ldx = k;
        a.y = ptr(0x3000);
        a.ldy = n;
        a.ksplit = ksplit;
        if ksplit > 1 {
            a.part = ptr(0x4000);
        }
        s
    }

    fn one(s: Stage) -> StageBytes {
        stage_bytes(&[s])[0]
    }

    #[test]
    fn weight_bytes_by_type() {
        // F32 4, BF16 2, FP8 1 byte for each element; FP8 adds one f32 scale for each 128 x 128 block.
        assert_eq!(weight_bytes(WTYPE_F32, 256, 2048), 256 * 2048 * 4);
        assert_eq!(weight_bytes(WTYPE_BF16, 8192, 2048), 33_554_432);
        assert_eq!(weight_bytes(WTYPE_BF16_TILED, 8192, 2048), 33_554_432);
        assert_eq!(weight_bytes(WTYPE_BF16_TILED, 248_320, 2048), 1_017_118_720);
        assert_eq!(weight_bytes(WTYPE_FP8_BLOCK128, 512, 2048), 1_048_576 + 4 * 16 * 4);
        assert_eq!(weight_bytes(WTYPE_FP8_TILED, 2048, 512), 1_048_576 + 16 * 4 * 4);
        // A partial block still has its own scale.
        assert_eq!(weight_bytes(WTYPE_FP8_BLOCK128, 129, 128), 129 * 128 + 2 * 4);
        // The 8-bit lm_head: 508.6 MB of codes and 7.9 MB of f16 scales.
        assert_eq!(weight_bytes(WTYPE_INT8_G128, 248_320, 2048), 508_559_360 + 7_946_240);
    }

    #[test]
    fn matmul_rows_count_weights_once_and_their_activations() {
        let b = one(mm(ST_MM_WMMA, WTYPE_BF16_TILED, 8192, 2048, 1, 1));
        assert_eq!(b.weight, 33_554_432);
        assert_eq!(b.other, 2048 * 4 + 8192 * 4, "x read and y write of one token");
        assert_eq!((b.per_expert, b.estimate), (0, 0));

        // A K split writes its partials in place of y, and the K sum reads them and writes y.
        let b = one(mm(ST_MM_WMMA, WTYPE_BF16_TILED, 2048, 4096, 2, 4));
        assert_eq!(b.weight, 2048 * 4096 * 2);
        assert_eq!(b.other, 2 * 4096 * 4 + 4 * 2 * 2048 * 4);
        let b = one(mm(ST_MM_KSUM, WTYPE_BF16_TILED, 2048, 4096, 2, 4));
        assert_eq!(b.weight, 0, "the K sum reads no weight");
        assert_eq!(b.other, 4 * 2 * 2048 * 4 + 2 * 2048 * 4);

        let b = one(mm(ST_MM, WTYPE_F32, 256, 2048, 1, 0));
        assert_eq!(b.weight, 256 * 2048 * 4);
        assert_eq!(b.other, 2048 * 4 + 256 * 4);
    }

    #[test]
    fn expert_rows_carry_the_weight_of_one_expert() {
        let count = ptr::<u32>(0x5000);
        let mut g = st(ST_MOE_GROUP, 3);
        let mut ga: MoeGroupArgs = unsafe { std::mem::zeroed() };
        ga.t = 2;
        ga.count = count;
        g.args.group = ga;
        let mut f: MoeFfnArgs = unsafe { std::mem::zeroed() };
        f.count = count;
        let mut gu = st(ST_MOE_GU, 3);
        gu.args.ffn = f;
        let mut dn = st(ST_MOE_DOWN, 3);
        dn.args.ffn = f; // h is null: the down op reads gate | up from `gu` (fused SwiGLU).
        let b = stage_bytes(&[g, gu, dn]);
        let tables = 4 * (256 + 2 * 257);
        let rows = 2 * 8;
        assert_eq!(b[1].weight, 0);
        assert_eq!(
            b[1].per_expert,
            2 * (512 * 2048 + 4 * 16 * 4),
            "gate and up of one expert, with scales"
        );
        assert_eq!(b[1].other, 2 * 2048 * 4 + rows * 4 + rows * 1024 * 4 + tables);
        assert_eq!(
            b[2].per_expert,
            2048 * 512 + 16 * 4 * 4,
            "down of one expert, with scales"
        );
        assert_eq!(b[2].other, rows * 1024 * 4 + rows * 4 + rows * 2048 * 4 + tables);
        assert_eq!(b[0].other, 2 * 8 * 4 + 4 * (256 + 3 * 257) + 2 * rows * 4);
    }

    #[test]
    fn gdn_core_reads_and_writes_its_state() {
        let mut s = st(ST_GDN_CORE, 0);
        let mut a: GdnCoreArgs = unsafe { std::mem::zeroed() };
        a.t = 1;
        s.args.gcore = a;
        let b = one(s);
        let state = 32 * 128 * 128 * 4;
        assert_eq!(b.weight, (32 + 32 + 128) * 4, "ssm_a, dt_bias, and the norm");
        assert_eq!(b.other, 2 * state + (8192 + 4096 + 32 + 32 + 4096) * 4);
        assert_eq!(b.estimate, 0);
    }

    fn sel_args(t: u32, p0: u32) -> AttnSelectArgs {
        let mut a: AttnSelectArgs = unsafe { std::mem::zeroed() };
        a.t = t;
        a.p0 = p0;
        a.budget = IDX_BUDGET;
        a.ratio = IDX_RATIO;
        a.max_nb = 4096;
        a.max_sel = IDX_BUDGET + IDX_RATIO - 1;
        a.sel_count = ptr(0x6000);
        a
    }

    fn attn_pair(t: u32, p0: u32) -> Vec<StageBytes> {
        attn_pair_kv(t, p0, 0)
    }

    fn attn_pair_kv(t: u32, p0: u32, kv_f16: u32) -> Vec<StageBytes> {
        let mut em = st(ST_ATTN_EMIT, 7);
        em.args.asel = sel_args(t, p0);
        let mut at = st(ST_ATTN_CORE, 7);
        let mut aa: AttnAttendArgs = unsafe { std::mem::zeroed() };
        aa.t = t;
        aa.max_sel = IDX_BUDGET + IDX_RATIO - 1;
        aa.kv_f16 = kv_f16;
        at.args.aatt = aa;
        stage_bytes(&[em, at])
    }

    #[test]
    fn f16_kv_cells_count_two_bytes_an_element() {
        let q = 16 * 256 * 4;
        // A cell is 2 (K, V) * 2 heads * 256 values: 4,096 bytes in f32, 2,048 bytes in f16.
        let b = attn_pair_kv(1, 99, 1);
        assert_eq!(b[1].other, 100 * 2048 + 3 * q + 100 * 4 + 4);
        let b = attn_pair_kv(1, 4999, 1);
        assert_eq!(b[1].other, 2048 * 2048 + 3 * q + 2048 * 4 + 4);
        // The prep stage writes one cell for each token: 2 * 2 * 256 values of 2 bytes.
        let prep = |kv_f16| {
            let mut s = st(ST_ATTN_PREP, 3);
            let mut a: AttnPrepArgs = unsafe { std::mem::zeroed() };
            a.t = 3;
            a.kv_f16 = kv_f16;
            s.args.aprep = a;
            one(s)
        };
        let (f32_prep, f16_prep) = (prep(0), prep(1));
        assert_eq!(f32_prep.other - f16_prep.other, 3 * 1024 * 2);
        assert_eq!(f32_prep.weight, f16_prep.weight);
    }

    #[test]
    fn attention_reads_the_kv_cells_that_it_selects() {
        let q = 16 * 256 * 4;
        // Dense: the token at position 99 sees cells 0..=99.
        let b = attn_pair(1, 99);
        assert_eq!(b[1].other, 100 * 4096 + 3 * q + 100 * 4 + 4);
        assert_eq!(b[1].estimate, 0);
        assert_eq!(
            b[0].other,
            2051 * 4 + 4,
            "dense: no score is read; sel and sel_count written"
        );
        let b = attn_pair(1, 4999);
        assert_eq!(
            b[0].other,
            1250 * 4 + 2051 * 4 + 4,
            "sparse: scores read, sel and sel_count written"
        );
        // Sparse: 512 blocks of 4 cells and no tail at position 4999.
        let b = attn_pair(1, 4999);
        assert_eq!(b[1].other, 2048 * 4096 + 3 * q + 2048 * 4 + 4);
        assert_eq!(b[1].estimate, 0);
        // Dense prefill of 3 tokens from 10: the last token sees all 13 cells.
        let b = attn_pair(3, 10);
        assert_eq!(b[1].other, 13 * 4096 + 3 * 3 * q + (11 + 12 + 13) * 4 + 3 * 4);
        assert_eq!(b[1].estimate, 0);
        // Sparse over two tokens: the union of the selections is a bound, the smaller of the visible cells (5001)
        // and the sum of the selections (2048 + 2049 with one tail cell).
        let b = attn_pair(2, 4999);
        assert_eq!(b[1].estimate, 1);
        assert_eq!(b[1].other, 4097 * 4096 + 3 * 2 * q + (2048 + 2049) * 4 + 2 * 4);
        // At the edge of sparse, the first token sees all 2051 cells and the second selects 2048 of 2052. The sum
        // (4099) is past the 2052 visible cells, which bound the union.
        let b = attn_pair(2, 2050);
        assert_eq!(b[1].estimate, 1);
        assert_eq!(b[1].other, 2052 * 4096 + 3 * 2 * q + (2051 + 2048) * 4 + 2 * 4);
    }

    #[test]
    fn indexer_pool_and_score_read_their_blocks() {
        let mut pl = st(ST_ATTN_POOL, 3);
        let mut a = sel_args(4, 96);
        a.pool_b0 = 24;
        a.pooled = ptr(0x7000);
        pl.args.asel = a;
        let b = one(pl);
        assert_eq!(b.weight, 128 * 4, "idx_k_norm");
        assert_eq!(
            b.other,
            4 * 128 * 4 + 128 * 4,
            "one new block: 4 keys read, 1 pooled key written"
        );

        let mut sc = st(ST_ATTN_SCORE, 3);
        let mut a = sel_args(1, 4999);
        a.pooled = ptr(0x7000);
        sc.args.asel = a;
        let b = one(sc);
        assert_eq!(b.weight, 0);
        assert_eq!(b.other, 1250 * 128 * 4 + 4 * 128 * 4 + 1250 * 4);
    }

    #[test]
    fn unknown_ops_have_no_byte_rule() {
        let s = st(0xdead, 0);
        assert!(std::panic::catch_unwind(|| stage_bytes(&[s])).is_err());
    }
}
