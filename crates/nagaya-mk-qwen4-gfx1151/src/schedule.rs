//! Footprint-based grid-barrier elision, workgroup rotation, and barrier tail scheduling for Qwen4.

#![allow(dead_code)]

use crate::stage::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Access {
    pub lo: u64,
    pub hi: u64,
    pub write: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Footprint {
    pub fence: bool,
    pub acc: Vec<Access>,
    pub op: u32,
    pub layer: u32,
    pub sub: u32,
    pub unbounded: bool,
}

#[derive(Debug)]
pub(crate) struct ScheduleError(String);

impl std::fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ScheduleError {}

fn refuse<T>(message: String) -> Result<T, ScheduleError> {
    Err(ScheduleError(message))
}

fn addr<T>(pointer: *const T) -> u64 {
    pointer as usize as u64
}

fn fl(n: u64) -> u64 {
    4 * n
}

fn rows_bytes(rows: u32, ld: u64, cols: u64) -> u64 {
    if rows == 0 {
        0
    } else {
        4 * ((u64::from(rows) - 1) * ld + cols)
    }
}

impl Footprint {
    fn rd(&mut self, at: u64, bytes: u64) {
        if at != 0 && bytes != 0 {
            self.acc.push(Access {
                lo: at,
                hi: at + bytes,
                write: false,
            });
        }
    }

    fn wr(&mut self, at: u64, bytes: u64) -> Result<(), ScheduleError> {
        if at == 0 {
            return refuse("stage footprint: a null output".to_owned());
        }
        if bytes != 0 {
            self.acc.push(Access {
                lo: at,
                hi: at + bytes,
                write: true,
            });
        }
        Ok(())
    }
}

fn sibling_op(op: u32) -> bool {
    matches!(
        op,
        ST_GDN_CORE | ST_ATTN_PREP | ST_ATTN_SELECT | ST_ATTN_POOL | ST_ATTN_SCORE | ST_ATTN_EMIT | ST_ATTN_CORE
    )
}

pub(crate) fn stage_footprint(s: &Stage, kv_cells: u64) -> Result<Footprint, ScheduleError> {
    let mut f = Footprint::default();
    if sibling_op(s.op) && s.sub != 0 {
        f.fence = true;
        f.op = s.op;
        f.layer = s.layer;
        f.sub = s.sub;
        state_footprint(s, kv_cells, &mut f)?;
        return Ok(f);
    }
    let (experts, top_k, embd) = (u64::from(EXPERTS), u64::from(TOP_K), u64::from(EMBD));
    match s.op {
        ST_MM | ST_MM_WMMA | ST_MM_KSUM => mm_footprint(s, &mut f)?,
        ST_RMS => {
            let a = s.rms();
            let cols = u64::from(a.n_groups) * u64::from(a.d);
            f.rd(addr(a.x), rows_bytes(a.t, a.ldx.into(), cols));
            f.wr(addr(a.y), rows_bytes(a.t, a.ldy.into(), cols))?;
        }
        ST_SILU_SCALE => {
            let a = s.silu();
            f.rd(addr(a.x), fl(a.n.into()));
            f.wr(addr(a.y), fl(a.n.into()))?;
        }
        ST_HC_MIX => {
            let a = s.mix();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            f.rd(addr(a.xn), fl(t * 4 * e));
            f.rd(addr(a.up), fl(t * 4 * e));
            f.wr(addr(a.mixed), fl(t * e))?;
            if !a.z.is_null() {
                f.rd(addr(a.z), fl(t * 4));
                f.wr(addr(a.inject), fl(t * 4))?;
            }
        }
        ST_HC_COMBINE => {
            let a = s.comb();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            f.rd(addr(a.h), fl(t * 4 * e));
            f.wr(addr(a.h), fl(t * 4 * e))?;
            f.rd(addr(a.out), fl(t * e));
            f.rd(addr(a.inject), fl(t * 4));
        }
        ST_HC_COMBINE_RMS => {
            let HcCombineRmsArgs { c, r } = *s.combrms();
            if r.x.cast_mut() != c.h
                || r.t != c.t
                || r.n_groups != 4
                || r.d != c.e
                || r.ldx != 4 * c.e
                || r.gamma_per_group == 0
            {
                return refuse("stage footprint: invalid fused combine + rms".to_owned());
            }
            let (t, e) = (u64::from(c.t), u64::from(c.e));
            f.rd(addr(c.h), fl(t * 4 * e));
            f.wr(addr(c.h), fl(t * 4 * e))?;
            f.rd(addr(c.out), fl(t * e));
            f.rd(addr(c.inject), fl(t * 4));
            f.wr(addr(r.y), rows_bytes(r.t, r.ldy.into(), 4 * e))?;
        }
        ST_EMBED => {
            let a = s.embed();
            f.rd(addr(a.ids), fl(a.t.into()));
            f.wr(addr(a.out), fl(u64::from(a.t) * u64::from(a.k)))?;
        }
        ST_REPEAT4 => {
            let a = s.rep();
            let (t, d) = (u64::from(a.t), u64::from(a.d));
            f.rd(addr(a.e), fl(t * d));
            f.wr(addr(a.h), fl(t * 4 * d))?;
        }
        ST_PLE_GATE => {
            let a = s.pgate();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            f.rd(addr(a.kn), fl(t * 4 * e));
            f.rd(addr(a.qn), fl(t * 4 * e));
            f.rd(addr(a.pv), fl(t * e));
            f.wr(addr(a.gv), fl(t * 4 * e))?;
        }
        ST_PLE_CONV => {
            let a = s.pconv();
            let (t, c) = (u64::from(a.t), u64::from(a.c));
            f.rd(addr(a.x), fl(t * c));
            f.rd(addr(a.state), fl(9 * c));
            f.wr(addr(a.state), fl(9 * c))?;
            f.wr(addr(a.y), fl(t * c))?;
            if !a.snap_out.is_null() && t > 1 {
                f.wr(addr(a.snap_out), fl((t - 1) * a.snap_stride))?;
            }
        }
        ST_ADD => {
            let a = s.add();
            let n = u64::from(a.n);
            f.rd(addr(a.h), fl(n));
            f.wr(addr(a.h), fl(n))?;
            f.rd(addr(a.a), fl(n));
            f.rd(addr(a.b), fl(n));
        }
        ST_BCAST_ADD => {
            let a = s.badd();
            let (t, e) = (u64::from(a.t), u64::from(a.e));
            f.rd(addr(a.a), fl(t * 4 * e));
            f.rd(addr(a.b), fl(t * e));
            f.wr(addr(a.out), fl(t * 4 * e))?;
        }
        ST_GDN_CONV => {
            let a = s.gconv();
            let (t, conv_dim) = (u64::from(a.t), u64::from(GDN_CONV_DIM));
            let state = conv_dim * (u64::from(GDN_CONV) - 1);
            f.rd(addr(a.x), fl(t * conv_dim));
            f.rd(addr(a.state_in), fl(state));
            f.wr(addr(a.y), fl(t * conv_dim))?;
            f.wr(addr(a.state_out), fl(state))?;
            if !a.snap_out.is_null() && t > 1 {
                f.wr(addr(a.snap_out), fl((t - 1) * a.snap_stride))?;
            }
        }
        ST_MOE_ROUTER => {
            let a = s.router();
            let t = u64::from(a.t);
            f.rd(addr(a.logits), fl(t * experts));
            f.wr(addr(a.topk_idx), fl(t * top_k))?;
            f.wr(addr(a.topk_w), fl(t * top_k))?;
        }
        ST_MOE_GROUP => {
            let a = s.group();
            let t = u64::from(a.t);
            f.rd(addr(a.topk_idx), fl(t * top_k));
            f.wr(addr(a.count), fl(experts))?;
            f.wr(addr(a.offset), fl(experts + 1))?;
            f.wr(addr(a.assign), fl(t * top_k))?;
            f.wr(addr(a.token), fl(t * top_k))?;
            f.wr(addr(a.item_gu), fl(experts + 1))?;
            f.wr(addr(a.item_dn), fl(experts + 1))?;
        }
        ST_MOE_GU | ST_MOE_DOWN => {
            let a = s.ffn();
            let tokens = u64::from(MAX_PASS_TOKENS);
            let most = tokens * top_k;
            f.rd(addr(a.count), fl(experts));
            f.rd(addr(a.offset), fl(experts + 1));
            f.rd(addr(a.assign), fl(most));
            f.rd(addr(a.token), fl(most));
            f.rd(addr(a.item_gu), fl(experts + 1));
            f.rd(addr(a.item_dn), fl(experts + 1));
            if s.op == ST_MOE_GU {
                f.rd(addr(a.x), fl(tokens * embd));
                f.wr(addr(a.gu), fl(most * 2 * u64::from(FF)))?;
            } else {
                if a.h.is_null() {
                    f.rd(addr(a.gu), fl(most * 2 * u64::from(FF)));
                } else {
                    f.rd(addr(a.h), fl(most * u64::from(FF)));
                }
                f.wr(addr(a.y), fl(most * embd))?;
            }
        }
        ST_SWIGLU => {
            let a = s.swiglu();
            let cols = u64::from(a.cols);
            f.rd(addr(a.g), rows_bytes(a.rows, a.ldg.into(), cols));
            f.rd(addr(a.u), rows_bytes(a.rows, a.ldu.into(), cols));
            f.wr(addr(a.out), rows_bytes(a.rows, a.ldo.into(), cols))?;
        }
        ST_MOE_COMBINE => {
            let a = s.mcomb();
            let t = u64::from(a.t);
            f.rd(addr(a.y), fl(t * top_k * embd));
            f.rd(addr(a.topk_idx), fl(t * top_k));
            f.rd(addr(a.topk_w), fl(t * top_k));
            f.rd(addr(a.shared), fl(t * embd));
            f.rd(addr(a.shared_gate), fl(t));
            f.wr(addr(a.out), fl(t * embd))?;
        }
        _ => f.fence = true,
    }
    Ok(f)
}

/// Bytes of one K or V element for the `kv_f16` flag of an attention stage.
fn kv_element_bytes(kv_f16: u32) -> Result<u64, ScheduleError> {
    match kv_f16 {
        0 => Ok(4),
        1 => Ok(2),
        other => refuse(format!("stage footprint: kv_f16 is {other}; want 0 or 1")),
    }
}

fn state_footprint(s: &Stage, kv_cells: u64, f: &mut Footprint) -> Result<(), ScheduleError> {
    let (heads, kv_heads, head_dim) = (u64::from(HEADS), u64::from(KV_HEADS), u64::from(HEAD_DIM));
    let (idx_heads, idx_dim) = (u64::from(IDX_HEADS), u64::from(IDX_DIM));
    let kv_cell = 2 * kv_heads * head_dim;
    let q_row = heads * head_dim;
    match s.op {
        ST_GDN_CORE => {
            let a = s.gcore();
            let t = u64::from(a.t);
            let (conv_dim, val_dim, v_heads) =
                (u64::from(GDN_CONV_DIM), u64::from(GDN_VAL_DIM), u64::from(GDN_V_HEADS));
            let state = v_heads * u64::from(GDN_K_DIM) * u64::from(GDN_V_DIM);
            f.rd(addr(a.qkv), fl(t * conv_dim));
            f.rd(addr(a.z), fl(t * val_dim));
            f.rd(addr(a.a), fl(t * v_heads));
            f.rd(addr(a.b), fl(t * v_heads));
            f.rd(addr(a.state_in), fl(state));
            f.wr(addr(a.y), fl(t * val_dim))?;
            f.wr(addr(a.state_out), fl(state))?;
            if !a.snap_out.is_null() && t > 1 {
                f.wr(addr(a.snap_out), fl((t - 1) * a.snap_stride))?;
            }
        }
        ST_ATTN_PREP => {
            let a = s.aprep();
            let t = u64::from(a.t);
            f.rd(addr(a.q_raw), fl(t * heads * 2 * head_dim));
            f.rd(addr(a.k_raw), fl(t * kv_heads * head_dim));
            f.rd(addr(a.v_raw), fl(t * kv_heads * head_dim));
            f.rd(addr(a.iq_raw), fl(t * idx_heads * idx_dim));
            f.rd(addr(a.ik_raw), fl(t * idx_dim));
            f.wr(addr(a.q_out), fl(t * q_row))?;
            f.wr(addr(a.gate_out), fl(t * q_row))?;
            f.wr(addr(a.iq_out), fl(t * idx_heads * idx_dim))?;
            let p0 = u64::from(a.p0);
            let kv_elem = kv_element_bytes(a.kv_f16)?;
            f.wr(addr(a.kv_cache) + p0 * kv_cell * kv_elem, t * kv_cell * kv_elem)?;
            f.wr(addr(a.ik_cache) + fl(p0 * idx_dim), fl(t * idx_dim))?;
        }
        ST_ATTN_SELECT => {
            let a = s.asel();
            let t = u64::from(a.t);
            f.rd(addr(a.iq_out), fl(t * idx_heads * idx_dim));
            f.rd(addr(a.ik_cache), fl((u64::from(a.p0) + t) * idx_dim));
            f.wr(addr(a.block_scores), fl(t * u64::from(a.max_nb)))?;
            if !a.block_scores_out.is_null() {
                f.wr(addr(a.block_scores_out), fl(t * u64::from(a.max_nb)))?;
            }
            f.wr(addr(a.sel), fl(t * u64::from(a.max_sel)))?;
            f.wr(addr(a.sel_count), fl(t))?;
        }
        ST_ATTN_POOL => {
            let a = s.asel();
            let ratio = u64::from(a.ratio);
            let nb1 = (u64::from(a.p0) + u64::from(a.t)) / ratio;
            if a.pooled.is_null() {
                return refuse("stage footprint: pool stage without cache".to_owned());
            }
            let b0 = u64::from(a.pool_b0);
            if b0 > nb1 {
                return refuse(format!("stage footprint: pool b0 {b0} past {nb1}"));
            }
            f.rd(
                addr(a.ik_cache) + fl(b0 * ratio * idx_dim),
                fl((nb1 - b0) * ratio * idx_dim),
            );
            f.wr(addr(a.pooled) + fl(b0 * idx_dim), fl((nb1 - b0) * idx_dim))?;
        }
        ST_ATTN_SCORE => {
            let a = s.asel();
            let t = u64::from(a.t);
            f.rd(addr(a.iq_out), fl(t * idx_heads * idx_dim));
            let cells = u64::from(a.p0) + t;
            if a.pooled.is_null() {
                f.rd(addr(a.ik_cache), fl(cells * idx_dim));
            } else {
                f.rd(addr(a.pooled), fl(cells / u64::from(a.ratio) * idx_dim));
            }
            f.wr(addr(a.block_scores), fl(t * u64::from(a.max_nb)))?;
        }
        ST_ATTN_EMIT => {
            let a = s.asel();
            let t = u64::from(a.t);
            f.rd(addr(a.block_scores), fl(t * u64::from(a.max_nb)));
            f.wr(addr(a.sel), fl(t * u64::from(a.max_sel)))?;
            f.wr(addr(a.sel_count), fl(t))?;
        }
        ST_ATTN_CORE => {
            let a = s.aatt();
            let t = u64::from(a.t);
            f.rd(addr(a.q_out), fl(t * q_row));
            f.rd(addr(a.gate_out), fl(t * q_row));
            if kv_cells != 0 {
                f.rd(addr(a.kv_cache), kv_cells * kv_cell * kv_element_bytes(a.kv_f16)?);
            } else {
                f.unbounded = true;
            }
            f.rd(addr(a.sel), fl(t * u64::from(a.max_sel)));
            f.rd(addr(a.sel_count), fl(t));
            f.wr(addr(a.attn_out), fl(t * q_row))?;
        }
        op => unreachable!("sibling_op does not name op {op}"),
    }
    Ok(())
}

fn mm_footprint(s: &Stage, f: &mut Footprint) -> Result<(), ScheduleError> {
    let a = s.mm();
    if !a.x_row.is_null() || !a.y_row.is_null() {
        f.fence = true;
        return Ok(());
    }
    let ks = if a.ksplit > 1 { a.ksplit } else { 1 };
    let (t, n, k) = (u64::from(a.t), u64::from(a.n), u64::from(a.k));
    if s.op == ST_MM && (ks > 1 || a.xin != XIN_PLAIN) {
        return refuse("stage footprint: exact mm with split-K or fused staging".to_owned());
    }
    if s.op == ST_MM_KSUM {
        if ks < 2 || a.part.is_null() {
            return refuse("stage footprint: split-K sum without partials".to_owned());
        }
        f.rd(addr(a.part), fl(u64::from(ks) * t * n));
        return f.wr(addr(a.y), rows_bytes(a.t, a.ldy.into(), n));
    }
    if a.xin == XIN_PLAIN {
        f.rd(addr(a.x), rows_bytes(a.t, a.ldx.into(), k));
    } else {
        if a.xks < 2 || a.xp.is_null() {
            return refuse("stage footprint: fused staging without partials".to_owned());
        }
        let xks = u64::from(a.xks);
        f.rd(addr(a.xp), fl(xks * t * k));
        if a.xin == XIN_SWIGLU_SUM {
            if a.xp2.is_null() {
                return refuse("stage footprint: swiglu staging without up partials".to_owned());
            }
            f.rd(addr(a.xp2), fl(xks * t * k));
        } else if a.xin != XIN_SILU_SUM {
            return refuse(format!("stage footprint: unknown xin {}", a.xin));
        }
    }
    if a.yout != YOUT_PLAIN {
        if s.op != ST_MM_WMMA || a.yout != YOUT_HC_MIX || ks > 1 {
            return refuse(format!("stage footprint: invalid yout {}", a.yout));
        }
        let e = u64::from(a.mix_e);
        f.rd(addr(a.mix_xn), fl(t * 4 * e));
        f.rd(addr(a.mix_z), fl(t * 4));
        f.wr(addr(a.mix_out), fl(t * e))?;
        if !a.mix_z.is_null() {
            f.wr(addr(a.mix_inject), fl(t * 4))?;
        }
        return Ok(());
    }
    if ks > 1 {
        if a.part.is_null() {
            return refuse("stage footprint: split-K without partials".to_owned());
        }
        f.wr(addr(a.part), fl(u64::from(ks) * t * n))
    } else {
        f.wr(addr(a.y), rows_bytes(a.t, a.ldy.into(), n))
    }
}

fn accesses_overlap(a: &Footprint, b: &Footprint) -> bool {
    a.acc
        .iter()
        .any(|p| b.acc.iter().any(|q| (p.write || q.write) && p.lo < q.hi && q.lo < p.hi))
}

fn siblings(a: &Footprint, b: &Footprint) -> bool {
    a.sub != 0 && b.sub != 0 && a.sub != b.sub && a.op == b.op && a.layer == b.layer
}

fn check_siblings(a: &Footprint, b: &Footprint) -> Result<(), ScheduleError> {
    if a.unbounded || b.unbounded {
        let sub = if a.unbounded { a.sub } else { b.sub };
        return refuse(format!(
            "schedule: attend of segment {} (layer {}) without its prep in window",
            sub - 1,
            a.layer
        ));
    }
    if accesses_overlap(a, b) {
        return refuse(format!(
            "schedule: segments {} and {} share state in op {} layer {}",
            a.sub - 1,
            b.sub - 1,
            a.op,
            a.layer
        ));
    }
    Ok(())
}

fn footprints_conflict(a: &Footprint, b: &Footprint) -> Result<bool, ScheduleError> {
    if siblings(a, b) {
        check_siblings(a, b)?;
        return Ok(false);
    }
    Ok(a.fence || b.fence || accesses_overlap(a, b))
}

pub(crate) fn stage_items(s: &Stage) -> u32 {
    let cdiv = |a: u64, b: u32| a.div_ceil(u64::from(b)) as u32;
    match s.op {
        ST_MM_WMMA => {
            let q = s.mm();
            let ks = if q.ksplit > 1 { q.ksplit } else { 1 };
            let rows = if q.t <= 16
                && ((q.yout == YOUT_PLAIN && q.n >= 128 && q.n.is_multiple_of(128))
                    || (q.yout == YOUT_HC_MIX && q.mix_e >= 32 && q.mix_e.is_multiple_of(32)))
            {
                2 * MM_WMMA_ROWS
            } else {
                MM_WMMA_ROWS
            };
            cdiv(q.n.into(), rows) * cdiv(q.t.into(), MM_WMMA_TOKS) * ks
        }
        ST_MM if s.mm().r#type == WTYPE_INT8_G128 => {
            // `mm_int8_items` in `hip/src/ops/mm.h`: whole groups of `MM_I8_ROWS` rows by `MM_I8_TOKS` tokens.
            let q = s.mm();
            (q.n / MM_I8_ROWS) * cdiv(q.t.into(), MM_I8_TOKS)
        }
        ST_MM => {
            let q = s.mm();
            let rows = match q.k {
                256 => 4 * MM_ROWS,
                512 => 2 * MM_ROWS,
                _ => MM_ROWS,
            };
            cdiv(q.n.into(), rows) * cdiv(q.t.into(), MM_TOKS)
        }
        ST_MM_KSUM => cdiv(u64::from(s.mm().t) * u64::from(s.mm().n), BLOCK_THREADS),
        ST_RMS => s.rms().t * s.rms().n_groups,
        ST_SILU_SCALE => cdiv(s.silu().n.into(), BLOCK_THREADS),
        ST_HC_MIX => cdiv(u64::from(s.mix().t) * u64::from(s.mix().e), BLOCK_THREADS),
        ST_HC_COMBINE => cdiv(u64::from(s.comb().t) * 4 * u64::from(s.comb().e), BLOCK_THREADS),
        ST_BCAST_ADD => cdiv(u64::from(s.badd().t) * 4 * u64::from(s.badd().e), BLOCK_THREADS),
        ST_HC_COMBINE_RMS => s.combrms().c.t * 4,
        ST_SWIGLU => cdiv(u64::from(s.swiglu().rows) * u64::from(s.swiglu().cols), BLOCK_THREADS),
        ST_MOE_ROUTER => s.router().t,
        ST_MOE_COMBINE => cdiv(u64::from(s.mcomb().t) * u64::from(EMBD), BLOCK_THREADS),
        ST_GDN_CONV => cdiv(GDN_CONV_DIM.into(), BLOCK_THREADS),
        ST_PLE_CONV => cdiv(s.pconv().c.into(), BLOCK_THREADS),
        ST_GDN_CORE => GDN_V_HEADS,
        ST_ATTN_PREP => cdiv(u64::from(s.aprep().t) * u64::from(ATTN_PREP_UNITS), WAVES_PER_BLOCK),
        ST_ATTN_SELECT | ST_ATTN_EMIT => s.asel().t,
        ST_ATTN_POOL => {
            let a = s.asel();
            let blocks = ((a.p0 + a.t) / a.ratio).wrapping_sub(a.pool_b0);
            cdiv(blocks.into(), WAVES_PER_BLOCK)
        }
        ST_ATTN_SCORE => {
            let a = s.asel();
            a.t * ((a.p0 + a.t) / a.ratio).div_ceil(SCORE_RANGE)
        }
        ST_ATTN_CORE => {
            let t = s.aatt().t;
            if t == 1 {
                HEADS
            } else {
                t * (HEADS / ATTN_HEADS_PER_WAVE)
            }
        }
        _ => 1,
    }
}

const TAIL_MAX_ITEMS: u32 = 4;

fn tail_op(s: &Stage) -> bool {
    s.op == ST_HC_COMBINE_RMS
        || (s.op == ST_MOE_GROUP && s.group().t == 1)
        || (s.op == ST_MOE_ROUTER && s.router().t == 1)
        || (s.op == ST_SILU_SCALE && s.silu().n <= 1024)
        || (s.op == ST_ATTN_EMIT && s.asel().t == 1)
        || s.op == ST_ATTN_POOL
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub order: Vec<u32>,
    pub sched: Vec<u32>,
    pub barriers: u32,
}

pub(crate) fn plain(n: u32) -> Plan {
    Plan {
        order: (0..n).collect(),
        sched: vec![0; n as usize],
        barriers: n,
    }
}

pub(crate) fn plan(stages: &[Stage], window_starts: &[u32], enable_tail: bool) -> Result<Plan, ScheduleError> {
    let n = u32::try_from(stages.len()).map_err(|_| ScheduleError(format!("schedule: {} stages", stages.len())))?;
    let mut bounds = vec![0u32];
    for &w in window_starts {
        let last = *bounds.last().unwrap();
        if w < last || w > n {
            return refuse(format!("schedule: window start {w} out of order or past {n}"));
        }
        if w > last {
            bounds.push(w);
        }
    }
    if *bounds.last().unwrap() != n {
        bounds.push(n);
    }
    let mut out = Plan {
        order: Vec::with_capacity(stages.len()),
        sched: Vec::with_capacity(stages.len()),
        barriers: 0,
    };
    for window in bounds.windows(2) {
        let (start, end) = (window[0] as usize, window[1] as usize);
        let w = &stages[start..end];
        let mut fp = Vec::with_capacity(w.len());
        for s in w {
            fp.push(stage_footprint(s, kv_reach(s, w))?);
        }
        for i in 0..w.len() {
            for j in 0..i {
                if siblings(&fp[j], &fp[i]) {
                    check_siblings(&fp[j], &fp[i])?;
                }
            }
        }
        let mut level = vec![0u32; w.len()];
        for i in 1..w.len() {
            for j in 0..i {
                if level[j] + 1 > level[i] && footprints_conflict(&fp[j], &fp[i])? {
                    level[i] = level[j] + 1;
                }
            }
        }
        let mut order: Vec<usize> = (0..w.len()).collect();
        order.sort_by_key(|&i| level[i]);
        let mut dealt: u64 = 0;
        for k in 0..order.len() {
            let s = &w[order[k]];
            let last_of_level = k + 1 == order.len() || level[order[k + 1]] != level[order[k]];
            if dealt > u64::from(SCHED_ROT_MASK) {
                return refuse(format!("schedule: rotation {dealt} overflows"));
            }
            let mut sched = dealt as u32 | if last_of_level { 0 } else { SCHED_NO_BARRIER };
            if enable_tail && tail_op(s) && stage_items(s) <= TAIL_MAX_ITEMS && !out.sched.is_empty() {
                let first_of_level = k == 0 || level[order[k - 1]] != level[order[k]];
                if first_of_level && last_of_level {
                    let before = *out.sched.last().unwrap();
                    if before & (SCHED_NO_BARRIER | SCHED_TAIL) == 0 {
                        sched |= SCHED_TAIL;
                    }
                }
            }
            dealt = if last_of_level {
                0
            } else {
                dealt + u64::from(stage_items(s))
            };
            out.barriers += u32::from(last_of_level);
            out.order.push((start + order[k]) as u32);
            out.sched.push(sched);
        }
    }
    Ok(out)
}

fn kv_reach(s: &Stage, w: &[Stage]) -> u64 {
    if s.op != ST_ATTN_CORE || s.sub == 0 {
        return 0;
    }
    let mut cells = 0;
    for p in w {
        if p.op == ST_ATTN_PREP
            && p.sub == s.sub
            && p.layer == s.layer
            && p.aprep().kv_cache.cast_const() == s.aatt().kv_cache
            && p.aprep().t == s.aatt().t
        {
            cells = u64::from(p.aprep().p0) + u64::from(p.aprep().t);
        }
    }
    cells
}

pub(crate) fn pass_plan(
    stages: &[Stage],
    window_starts: &[u32],
    elide: bool,
    enable_tail: bool,
) -> Result<Plan, String> {
    if !elide {
        return Ok(plain(stages.len() as u32));
    }
    plan(stages, window_starts, enable_tail).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::st;

    #[test]
    fn int8_head_items_are_16_row_groups_by_4_tokens() {
        let item = |kind: u32, t: u32| {
            let mut s = st(ST_MM, 0);
            let a = s.mm_mut();
            a.r#type = kind;
            a.n = 248_320;
            a.k = 2048;
            a.t = t;
            stage_items(&s)
        };
        assert_eq!((MM_I8_ROWS, MM_I8_TOKS), (16, 4));
        assert_eq!(item(WTYPE_INT8_G128, 1), 15_520);
        assert_eq!(item(WTYPE_INT8_G128, 4), 15_520);
        assert_eq!(item(WTYPE_INT8_G128, 5), 2 * 15_520);
        assert_eq!(item(WTYPE_INT8_G128, 9), 3 * 15_520);
        // The other row-major types keep 8 rows by 8 tokens.
        assert_eq!(item(WTYPE_FP8_BLOCK128, 1), 31_040);
        assert_eq!(item(WTYPE_BF16, 9), 2 * 31_040);
    }

    #[test]
    fn kv_cell_footprints_follow_the_kv_format() {
        let p = |a: u64| a as usize as *mut f32;
        // Segment stages (sub > 0) of a multi-segment pass have exact footprints. A prep stage writes the cells of
        // its 3 tokens from position 10: 1,024 values each.
        let prep = |kv_f16: u32| {
            let mut s = st(ST_ATTN_PREP, 3);
            s.sub = 1;
            let mut a: AttnPrepArgs = unsafe { std::mem::zeroed() };
            (a.t, a.p0, a.kv_f16) = (3, 10, kv_f16);
            (a.q_out, a.gate_out, a.iq_out, a.ik_cache) = (p(0x1000), p(0x2000), p(0x3000), p(0x4000));
            a.kv_cache = p(0x10_0000);
            s.args.aprep = a;
            let f = stage_footprint(&s, 0).expect("prep footprint");
            let w = *f.acc.iter().find(|x| x.write && x.lo >= 0x10_0000).expect("kv write");
            (w.lo - 0x10_0000, w.hi - w.lo)
        };
        assert_eq!(prep(0), (10 * 4096, 3 * 4096));
        assert_eq!(prep(1), (10 * 2048, 3 * 2048));
        // An attend stage reads the cells that the prep stage wrote: 13 cells.
        let attend = |kv_f16: u32| {
            let mut s = st(ST_ATTN_CORE, 3);
            s.sub = 1;
            let mut a: AttnAttendArgs = unsafe { std::mem::zeroed() };
            (a.t, a.max_sel, a.kv_f16) = (3, 2051, kv_f16);
            a.attn_out = p(0x5000);
            a.kv_cache = p(0x10_0000);
            s.args.aatt = a;
            let f = stage_footprint(&s, 13).expect("attend footprint");
            let r = *f.acc.iter().find(|x| !x.write && x.lo == 0x10_0000).expect("kv read");
            r.hi - r.lo
        };
        assert_eq!(attend(0), 13 * 4096);
        assert_eq!(attend(1), 13 * 2048);
        let mut s = st(ST_ATTN_CORE, 3);
        s.sub = 1;
        let mut a: AttnAttendArgs = unsafe { std::mem::zeroed() };
        (a.t, a.kv_f16, a.attn_out, a.kv_cache) = (1, 2, p(0x5000), p(0x10_0000));
        s.args.aatt = a;
        assert!(stage_footprint(&s, 1).is_err(), "kv_f16 = 2 is refused");
    }
}
