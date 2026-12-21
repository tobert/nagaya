//! Deterministic CPU kernels for the EmbeddingGemma 2 text tower (spec 3.2c, 8.5, 11.10).
//!
//! Every reduction uses a fixed 8-lane pairwise sum with no FMA, and every transcendental uses `libm` (or the
//! bit-exact vectorized `lanes::exp`). Each output element is computed whole by a single worker so output bits are
//! identical across thread counts and ISA levels.

use crate::isa::{self, leveled};
use crate::lanes::{self, Isa, Vf, join};
use crate::pool;
use crate::safetensors::bf16_to_f32;
use crate::spec::*;
use crate::weights::Weights;

/// Starts `threads` persistent worker threads on the calling thread (`threads <= 1` runs inline).
pub fn start_workers(threads: usize) {
    if threads > 1 {
        pool::start(threads);
    }
}

/// Scalar reference dot product of `f32` slices in fixed 8-lane pairwise order (non-FMA).
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 of slices of different lengths");
    let mut l = [0.0f32; 8];
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for k in 0..8 {
            l[k] += x[k] * y[k];
        }
    }
    for (k, (x, y)) in at.iter().zip(bt).enumerate() {
        l[k] += x * y;
    }
    join(l)
}

/// Scalar reference dot product of `f32` activations against `BF16` weights in fixed 8-lane pairwise order (non-FMA).
pub fn dot_bf16(x: &[f32], w: &[u16]) -> f32 {
    assert_eq!(x.len(), w.len(), "dot_bf16 of slices of different lengths");
    let mut l = [0.0f32; 8];
    let (xc, xt) = x.as_chunks::<8>();
    let (wc, wt) = w.as_chunks::<8>();
    for (xv, wv) in xc.iter().zip(wc) {
        for k in 0..8 {
            l[k] += xv[k] * bf16_to_f32(wv[k]);
        }
    }
    for (k, (xv, wv)) in xt.iter().zip(wt).enumerate() {
        l[k] += xv * bf16_to_f32(*wv);
    }
    join(l)
}

/// Sum of `v` in fixed 8-lane pairwise order.
pub fn sum_f32(v: &[f32]) -> f32 {
    let mut l = [0.0f32; 8];
    let (c, t) = v.as_chunks::<8>();
    for x in c {
        for k in 0..8 {
            l[k] += x[k];
        }
    }
    for (k, x) in t.iter().enumerate() {
        l[k] += x;
    }
    join(l)
}

/// `gelu_pytorch_tanh` using `libm::tanhf`.
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    const K0: f32 = 0.797_884_6_f32; // sqrt(2 / pi)
    const K1: f32 = 0.044_715_f32;
    let x3 = (x * x) * x;
    0.5 * x * (1.0 + libm::tanhf(K0 * (x + K1 * x3)))
}

struct Out(*mut f32);

// SAFETY: `split` assigns disjoint index ranges to workers and joins before returning.
unsafe impl Sync for Out {}

impl Out {
    fn at(&self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

/// Splits `out` into `out.len() / width` rows and invokes `f(first_row, chunk)` across workers.
fn split<F>(out: &mut [f32], width: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    assert!(
        width > 0 && out.len().is_multiple_of(width),
        "output length {} is not a multiple of width {width}",
        out.len()
    );
    let rows = out.len() / width;
    let threads = threads.max(1);
    if threads == 1 || rows <= 1 {
        f(0, out);
        return;
    }
    let per = rows.div_ceil(threads);
    let len = out.len();
    let base = Out(out.as_mut_ptr());
    pool::run(threads, &|i| {
        let start = (i * per * width).min(len);
        let end = ((i + 1) * per * width).min(len);
        if start == end {
            return;
        }
        // SAFETY: ranges `[start, end)` are disjoint and `out` stays borrowed until `pool::run` returns.
        let chunk = unsafe { std::slice::from_raw_parts_mut(base.at(start), end - start) };
        f(i * per, chunk);
    });
}

/// Splits `[0, total)` into disjoint contiguous subranges for each worker (used when parallelizing over output channels
/// across multiple rows).
fn split_range<F>(total: usize, threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let threads = threads.max(1);
    if threads == 1 || total <= 1 {
        f(0, total);
        return;
    }
    let per = total.div_ceil(threads);
    pool::run(threads, &|i| {
        let start = (i * per).min(total);
        let end = ((i + 1) * per).min(total);
        if start < end {
            f(start, end);
        }
    });
}

/// Precomputed `(cos, sin)` tables for both sliding (`head_dim = 256`, `theta = 1e4`) and full (`head_dim = 512`,
/// `theta = 1e6`) attention up to `MAX_TOKENS`.
pub struct RopeTables {
    /// `[MAX_TOKENS * (SLIDING.head_dim / 2)]` of `(cos, sin)`.
    pub sliding: Vec<(f32, f32)>,
    /// `[MAX_TOKENS * (FULL.head_dim / 2)]` of `(cos, sin)`.
    pub full: Vec<(f32, f32)>,
}

impl RopeTables {
    pub fn new(max_tokens: usize) -> Self {
        Self {
            sliding: build_rope_table(max_tokens, SLIDING.head_dim, SLIDING.theta),
            full: build_rope_table(max_tokens, FULL.head_dim, FULL.theta),
        }
    }
}

fn build_rope_table(max_tokens: usize, head_dim: usize, theta: f32) -> Vec<(f32, f32)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / libm::powf(theta, (2 * i) as f32 / (head_dim as f32)))
        .collect();
    let mut table = Vec::with_capacity(max_tokens * half);
    for pos in 0..max_tokens {
        let p = pos as f32;
        for &freq in &inv_freq {
            let ang = p * freq;
            table.push((libm::cosf(ang), libm::sinf(ang)));
        }
    }
    table
}

/// Reusable activation buffers sized for `MAX_TOKENS`.
pub struct Bufs {
    pub x: Vec<f32>,
    pub h: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub att: Vec<f32>,
    pub o: Vec<f32>,
    pub g: Vec<f32>,
    pub ple: Vec<f32>,
    pub out: Vec<f32>,
    pub rope: RopeTables,
}

impl Bufs {
    pub fn new(max_tokens: usize) -> Self {
        let wide = HEADS * FULL.head_dim.max(SLIDING.head_dim);
        let kv = (FULL.kv_heads * FULL.head_dim).max(SLIDING.kv_heads * SLIDING.head_dim);
        Self {
            x: vec![0.0; max_tokens * HIDDEN],
            h: vec![0.0; max_tokens * HIDDEN],
            q: vec![0.0; max_tokens * wide],
            k: vec![0.0; max_tokens * kv],
            v: vec![0.0; max_tokens * kv],
            att: vec![0.0; max_tokens * wide],
            o: vec![0.0; max_tokens * HIDDEN],
            g: vec![0.0; max_tokens * INTERMEDIATE],
            ple: vec![0.0; max_tokens * LAYERS * PER_LAYER],
            out: vec![0.0; max_tokens * DIMENSION],
            rope: RopeTables::new(max_tokens),
        }
    }
}

/// `embed_tokens` lookup multiplied by `embed_scale()`.
pub fn embed_lookup(ids: &[u32], table: &[u16], out: &mut [f32], scale: f32) {
    let n = ids.len();
    assert_eq!(out.len(), n * HIDDEN);
    for (t, &id) in ids.iter().enumerate() {
        let src = &table[id as usize * HIDDEN..][..HIDDEN];
        let dst = &mut out[t * HIDDEN..][..HIDDEN];
        for (d, &w) in dst.iter_mut().zip(src) {
            *d = bf16_to_f32(w) * scale;
        }
    }
}

/// `x[i] *= s`.
pub fn scale_in_place(x: &mut [f32], s: f32) {
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// RMSNorm across `rows` of length `dim`, optionally adding into `out` (`accumulate`).
pub fn rmsnorm(x: &[f32], w: Option<&[f32]>, out: &mut [f32], dim: usize, eps: f32, accumulate: bool, threads: usize) {
    assert_eq!(x.len(), out.len());
    split(out, dim, threads, |first, chunk| {
        for (k, row) in chunk.chunks_exact_mut(dim).enumerate() {
            let xr = &x[(first + k) * dim..][..dim];
            let ss = dot_f32(xr, xr);
            let inv = 1.0f32 / libm::sqrtf(ss / (dim as f32) + eps);
            match w {
                Some(gamma) => {
                    for i in 0..dim {
                        let v = xr[i] * inv * gamma[i];
                        row[i] = if accumulate { row[i] + v } else { v };
                    }
                }
                None => {
                    for i in 0..dim {
                        let v = xr[i] * inv;
                        row[i] = if accumulate { row[i] + v } else { v };
                    }
                }
            }
        }
    });
}

/// In-place RMSNorm for `[n, dim]` when `x` and `out` are the same buffer.
pub fn rmsnorm_in_place(buf: &mut [f32], w: Option<&[f32]>, dim: usize, eps: f32, threads: usize) {
    split(buf, dim, threads, |_, chunk| {
        for row in chunk.chunks_exact_mut(dim) {
            let ss = dot_f32(row, row);
            let inv = 1.0f32 / libm::sqrtf(ss / (dim as f32) + eps);
            match w {
                Some(gamma) => {
                    for i in 0..dim {
                        row[i] = row[i] * inv * gamma[i];
                    }
                }
                None => {
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            }
        }
    });
}

/// In-place per-head RMSNorm followed by full-head RoPE matching `megakernel.cl:747-786`.
pub fn qk_rope_in_place(
    buf: &mut [f32],
    norm_w: &[f32],
    table: &[(f32, f32)],
    heads: usize,
    head_dim: usize,
    eps: f32,
    threads: usize,
) {
    let half = head_dim / 2;
    assert_eq!(norm_w.len(), head_dim);
    split(buf, head_dim, threads, |first, chunk| {
        for (k, row) in chunk.chunks_exact_mut(head_dim).enumerate() {
            let r = first + k;
            let t = r / heads;
            let cs = &table[t * half..][..half];
            let ss = dot_f32(row, row);
            let inv = 1.0f32 / libm::sqrtf(ss / (head_dim as f32) + eps);
            for (i, &(c, s)) in cs.iter().enumerate() {
                let x0 = row[i] * inv * norm_w[i];
                let x1 = row[i + half] * inv * norm_w[i + half];
                row[i] = x0 * c - x1 * s;
                row[i + half] = x1 * c + x0 * s;
            }
        }
    });
}

trait LinearBlock: Isa {
    const ROWS: usize;
    const OUTS: usize;
    fn block_bf16<'a>(
        x: impl Fn(usize) -> &'a [f32],
        w: impl Fn(usize) -> &'a [u16],
        put: impl FnMut(usize, usize, f32),
    );
    fn row_bf16<'a>(x: &'a [f32], w: impl Fn(usize) -> &'a [u16], put: impl FnMut(usize, f32));
}

macro_rules! linear_block {
    ($t:ty, $rows:literal, $outs:literal) => {
        impl LinearBlock for $t {
            const ROWS: usize = $rows;
            const OUTS: usize = $outs;
            #[inline(always)]
            fn block_bf16<'a>(
                x: impl Fn(usize) -> &'a [f32],
                w: impl Fn(usize) -> &'a [u16],
                mut put: impl FnMut(usize, usize, f32),
            ) {
                let v = Self::dots_bf16::<$rows, $outs>(std::array::from_fn(x), std::array::from_fn(w));
                for (r, vr) in v.iter().enumerate() {
                    for (o, &vo) in vr.iter().enumerate() {
                        put(r, o, vo);
                    }
                }
            }
            #[inline(always)]
            fn row_bf16<'a>(x: &'a [f32], w: impl Fn(usize) -> &'a [u16], mut put: impl FnMut(usize, f32)) {
                let [v] = Self::dots_bf16::<1, $outs>([x], std::array::from_fn(w));
                for (o, &vo) in v.iter().enumerate() {
                    put(o, vo);
                }
            }
        }
    };
}

linear_block!(crate::lanes::Sse, 3, 2);
#[cfg(target_arch = "x86_64")]
linear_block!(crate::lanes::Avx2, 2, 4);
#[cfg(target_arch = "x86_64")]
linear_block!(crate::lanes::Avx512, 4, 8);

leveled! {
    fn linear_slice(x: &[f32], y: &mut [f32], n: usize, din: usize, dout: usize, w: &[u16], o_start: usize, o_end: usize) = linear_slice_of;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn linear_slice_of<I: LinearBlock>(
    x: &[f32],
    y: &mut [f32],
    n: usize,
    din: usize,
    dout: usize,
    w: &[u16],
    o_start: usize,
    o_end: usize,
) {
    let xr = |r: usize| &x[r * din..][..din];
    let wr = |o: usize| &w[o * din..][..din];
    let full_rows = n - n % I::ROWS;
    let count = o_end - o_start;
    let full_outs = o_start + (count - count % I::OUTS);
    for o0 in (o_start..full_outs).step_by(I::OUTS) {
        for r0 in (0..full_rows).step_by(I::ROWS) {
            I::block_bf16(
                |r| xr(r0 + r),
                |o| wr(o0 + o),
                |r, o, v| y[(r0 + r) * dout + o0 + o] = v,
            );
        }
        for r in full_rows..n {
            I::row_bf16(xr(r), |o| wr(o0 + o), |o, v| y[r * dout + o0 + o] = v);
        }
    }
    for o in full_outs..o_end {
        for r in 0..n {
            let [[v]] = I::dots_bf16([xr(r)], [wr(o)]);
            y[r * dout + o] = v;
        }
    }
}

/// `y[r, o] = dot_bf16(x[r], w[o])`. Splits by token rows for large `n` and by output channels for small `n`.
/// Each `(r, o)` value is computed whole by a single worker so bits never depend on `threads`.
pub fn linear_bf16(x: &[f32], w: &[u16], y: &mut [f32], n: usize, dout: usize, din: usize, threads: usize) {
    assert_eq!(x.len(), n * din);
    assert_eq!(w.len(), dout * din);
    assert_eq!(y.len(), n * dout);
    let level = isa::level();
    let threads = threads.max(1);
    if threads == 1 {
        linear_slice(level, x, y, n, din, dout, w, 0, dout);
        return;
    }
    if n >= threads * 4 {
        split(y, dout, threads, |first, chunk| {
            let rows = chunk.len() / dout;
            linear_slice(
                level,
                &x[first * din..][..rows * din],
                chunk,
                rows,
                din,
                dout,
                w,
                0,
                dout,
            );
        });
    } else {
        let base = Out(y.as_mut_ptr());
        let len = y.len();
        split_range(dout, threads, |o_start, o_end| {
            // SAFETY: workers write disjoint column ranges `[o_start, o_end)` inside every row of `y`, and `y`
            // remains borrowed until `pool::run` returns.
            let y_view = unsafe { std::slice::from_raw_parts_mut(base.at(0), len) };
            linear_slice(level, x, y_view, n, din, dout, w, o_start, o_end);
        });
    }
}

leveled! {
    fn geglu_slice(x: &[f32], g: &mut [f32], n: usize, din: usize, dout: usize, gate: &[u16], up: &[u16], o_start: usize, o_end: usize) = geglu_slice_of;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn geglu_slice_of<I: LinearBlock>(
    x: &[f32],
    g: &mut [f32],
    n: usize,
    din: usize,
    dout: usize,
    gate: &[u16],
    up: &[u16],
    o_start: usize,
    o_end: usize,
) {
    let xr = |r: usize| &x[r * din..][..din];
    let gr = |o: usize| &gate[o * din..][..din];
    let ur = |o: usize| &up[o * din..][..din];
    let full_rows = n - n % I::ROWS;
    let count = o_end - o_start;
    let full_outs = o_start + (count - count % I::OUTS);
    let mut gv = [[0.0f32; 8]; 4];
    for o0 in (o_start..full_outs).step_by(I::OUTS) {
        for r0 in (0..full_rows).step_by(I::ROWS) {
            I::block_bf16(|r| xr(r0 + r), |o| gr(o0 + o), |r, o, v| gv[r][o] = gelu_tanh(v));
            I::block_bf16(
                |r| xr(r0 + r),
                |o| ur(o0 + o),
                |r, o, v| g[(r0 + r) * dout + o0 + o] = gv[r][o] * v,
            );
        }
        for r in full_rows..n {
            I::row_bf16(xr(r), |o| gr(o0 + o), |o, v| gv[0][o] = gelu_tanh(v));
            I::row_bf16(xr(r), |o| ur(o0 + o), |o, v| g[r * dout + o0 + o] = gv[0][o] * v);
        }
    }
    for o in full_outs..o_end {
        for r in 0..n {
            let [[gs]] = I::dots_bf16([xr(r)], [gr(o)]);
            let [[us]] = I::dots_bf16([xr(r)], [ur(o)]);
            g[r * dout + o] = gelu_tanh(gs) * us;
        }
    }
}

/// `out[r, o] = gelu_tanh(dot_bf16(x[r], gate[o])) * dot_bf16(x[r], up[o])`.
#[allow(clippy::too_many_arguments)]
pub fn geglu_bf16(
    x: &[f32],
    gate: &[u16],
    up: &[u16],
    out: &mut [f32],
    n: usize,
    dout: usize,
    din: usize,
    threads: usize,
) {
    assert_eq!(x.len(), n * din);
    assert_eq!(gate.len(), dout * din);
    assert_eq!(up.len(), dout * din);
    assert_eq!(out.len(), n * dout);
    let level = isa::level();
    let threads = threads.max(1);
    if threads == 1 {
        geglu_slice(level, x, out, n, din, dout, gate, up, 0, dout);
        return;
    }
    if n >= threads * 4 {
        split(out, dout, threads, |first, chunk| {
            let rows = chunk.len() / dout;
            geglu_slice(
                level,
                &x[first * din..][..rows * din],
                chunk,
                rows,
                din,
                dout,
                gate,
                up,
                0,
                dout,
            );
        });
    } else {
        let base = Out(out.as_mut_ptr());
        let len = out.len();
        split_range(dout, threads, |o_start, o_end| {
            // SAFETY: workers write disjoint column ranges `[o_start, o_end)` inside every row of `out`.
            let out_view = unsafe { std::slice::from_raw_parts_mut(base.at(0), len) };
            geglu_slice(level, x, out_view, n, din, dout, gate, up, o_start, o_end);
        });
    }
}

/// `h[t, j] = gelu_tanh(h[t, j]) * ple[t * (LAYERS * PER_LAYER) + layer * PER_LAYER + j]`.
pub fn gelu_mul_ple(h: &mut [f32], ple: &[f32], n: usize, layer: usize, threads: usize) {
    let stride = LAYERS * PER_LAYER;
    let offset = layer * PER_LAYER;
    assert_eq!(h.len(), n * PER_LAYER);
    assert_eq!(ple.len(), n * stride);
    split(h, PER_LAYER, threads, |first, chunk| {
        for (k, row) in chunk.as_chunks_mut::<PER_LAYER>().0.iter_mut().enumerate() {
            let pr = &ple[(first + k) * stride + offset..][..PER_LAYER];
            for (hv, &pv) in row.iter_mut().zip(pr) {
                *hv = gelu_tanh(*hv) * pv;
            }
        }
    });
}

#[inline(always)]
fn exps_of<I: Isa>(x: &mut [f32], shift: f32) {
    let n = I::V::N;
    let body = x.len() - x.len() % n;
    let s = I::V::splat(shift);
    for i in (0..body).step_by(n) {
        lanes::exp(I::V::at(x, i).sub(s)).put(x, i);
    }
    for v in &mut x[body..] {
        *v = libm::expf(*v - shift);
    }
}

leveled! {
    fn biattn_chunk(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        n: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        scale: f32,
        first_item: usize,
    ) = biattn_chunk_of;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn biattn_chunk_of<I: Isa>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    scale: f32,
    first_item: usize,
) {
    let group = heads / kv_heads;
    let kv_stride = kv_heads * head_dim;
    let mut probs = vec![0.0f32; n];
    let vec_n = I::V::N;
    let body = head_dim - head_dim % vec_n;

    for (idx, dst) in out.chunks_exact_mut(head_dim).enumerate() {
        let item = first_item + idx;
        let t = item / heads;
        let h = item % heads;
        let g = h / group;
        let qr = &q[item * head_dim..][..head_dim];
        // Window boundary matches `embeddinggemma2_ops.cl`: `|t - s| <= window` (inclusive).
        let lo = if window != 0 { t.saturating_sub(window) } else { 0 };
        let hi = if window != 0 { n.min(t + window + 1) } else { n };
        let len = hi - lo;
        let ps = &mut probs[..len];

        let full8 = len - len % 8;
        let mut s = 0;
        while s < full8 {
            let ks: [&[f32]; 8] = std::array::from_fn(|j| &k[(lo + s + j) * kv_stride + g * head_dim..][..head_dim]);
            let [scores] = I::dots_f32([qr], ks);
            for j in 0..8 {
                ps[s + j] = scores[j] * scale;
            }
            s += 8;
        }
        for s in full8..len {
            let kr = &k[(lo + s) * kv_stride + g * head_dim..][..head_dim];
            let [[score]] = I::dots_f32([qr], [kr]);
            ps[s] = score * scale;
        }

        let max_s = ps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        exps_of::<I>(ps, max_s);
        let denom = sum_f32(ps);
        let inv_denom = 1.0f32 / denom;
        for p in ps.iter_mut() {
            *p *= inv_denom;
        }

        for d0 in (0..body).step_by(vec_n) {
            let mut acc = I::V::zero();
            for (rel_s, &w) in ps.iter().enumerate() {
                let vr = &v[(lo + rel_s) * kv_stride + g * head_dim..][..head_dim];
                acc = acc.add(I::V::splat(w).mul(I::V::at(vr, d0)));
            }
            acc.put(dst, d0);
        }
        for d in body..head_dim {
            let mut acc = 0.0f32;
            for (rel_s, &w) in ps.iter().enumerate() {
                acc += w * v[(lo + rel_s) * kv_stride + g * head_dim + d];
            }
            dst[d] = acc;
        }
    }
}

/// Bidirectional grouped-query attention matching `OP_BIATTN` (`embeddinggemma2_ops.cl:8-47`).
#[allow(clippy::too_many_arguments)]
pub fn biattn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
    scale: f32,
    threads: usize,
) {
    assert_eq!(q.len(), n * heads * head_dim);
    assert_eq!(k.len(), n * kv_heads * head_dim);
    assert_eq!(v.len(), n * kv_heads * head_dim);
    assert_eq!(out.len(), n * heads * head_dim);
    let level = isa::level();
    split(out, head_dim, threads, |first_item, chunk| {
        biattn_chunk(
            level, q, k, v, chunk, n, heads, kv_heads, head_dim, window, scale, first_item,
        );
    });
}

/// Runs the forward pass for `ids` up through `layers` layers (and the final norm + projection when `tail` is true).
/// `bufs.x` holds the residual stream after `layers`; `bufs.out` holds `[n, DIMENSION]` when `tail` is true.
pub fn forward(w: &Weights, b: &mut Bufs, ids: &[u32], layers: usize, tail: bool, threads: usize) {
    assert!(layers <= LAYERS && (layers == LAYERS || !tail));
    assert!((1..=MAX_TOKENS).contains(&ids.len()));
    let n = ids.len();
    let nx = n * HIDDEN;
    let nple = n * LAYERS * PER_LAYER;
    let nout = n * DIMENSION;

    embed_lookup(ids, &w.embed, &mut b.x[..nx], embed_scale());
    linear_bf16(
        &b.x[..nx],
        &w.ple_proj,
        &mut b.ple[..nple],
        n,
        LAYERS * PER_LAYER,
        HIDDEN,
        threads,
    );
    scale_in_place(&mut b.ple[..nple], per_layer_scale());
    rmsnorm_in_place(&mut b.ple[..nple], Some(&w.ple_norm), PER_LAYER, EPS, threads);

    for (l, lw) in w.layers.iter().enumerate().take(layers) {
        let a = attn(l);
        let d = a.head_dim;
        let kv = a.kv_heads;
        let q_dim = HEADS * d;
        let kv_dim = kv * d;
        let nq = n * q_dim;
        let nkv = n * kv_dim;
        let table = if a == FULL { &b.rope.full } else { &b.rope.sliding };

        rmsnorm(
            &b.x[..nx],
            Some(&lw.input_norm),
            &mut b.h[..nx],
            HIDDEN,
            EPS,
            false,
            threads,
        );
        linear_bf16(&b.h[..nx], &lw.q, &mut b.q[..nq], n, q_dim, HIDDEN, threads);
        linear_bf16(&b.h[..nx], &lw.k, &mut b.k[..nkv], n, kv_dim, HIDDEN, threads);
        linear_bf16(&b.h[..nx], &lw.v, &mut b.v[..nkv], n, kv_dim, HIDDEN, threads);
        qk_rope_in_place(&mut b.q[..nq], &lw.q_norm, table, HEADS, d, EPS, threads);
        qk_rope_in_place(&mut b.k[..nkv], &lw.k_norm, table, kv, d, EPS, threads);
        rmsnorm_in_place(&mut b.v[..nkv], None, d, EPS, threads);
        biattn(
            &b.q[..nq],
            &b.k[..nkv],
            &b.v[..nkv],
            &mut b.att[..nq],
            n,
            HEADS,
            kv,
            d,
            a.window,
            1.0,
            threads,
        );
        linear_bf16(&b.att[..nq], &lw.o, &mut b.o[..nx], n, HIDDEN, q_dim, threads);
        rmsnorm(
            &b.o[..nx],
            Some(&lw.post_attn_norm),
            &mut b.x[..nx],
            HIDDEN,
            EPS,
            true,
            threads,
        );

        rmsnorm(
            &b.x[..nx],
            Some(&lw.pre_ff_norm),
            &mut b.h[..nx],
            HIDDEN,
            EPS,
            false,
            threads,
        );
        geglu_bf16(
            &b.h[..nx],
            &lw.gate,
            &lw.up,
            &mut b.g[..n * INTERMEDIATE],
            n,
            INTERMEDIATE,
            HIDDEN,
            threads,
        );
        linear_bf16(
            &b.g[..n * INTERMEDIATE],
            &lw.down,
            &mut b.o[..nx],
            n,
            HIDDEN,
            INTERMEDIATE,
            threads,
        );
        rmsnorm(
            &b.o[..nx],
            Some(&lw.post_ff_norm),
            &mut b.x[..nx],
            HIDDEN,
            EPS,
            true,
            threads,
        );

        linear_bf16(&b.x[..nx], &lw.ple_gate, &mut b.h[..nx], n, PER_LAYER, HIDDEN, threads);
        gelu_mul_ple(&mut b.h[..nx], &b.ple[..nple], n, l, threads);
        linear_bf16(&b.h[..nx], &lw.ple_proj, &mut b.o[..nx], n, HIDDEN, PER_LAYER, threads);
        rmsnorm(
            &b.o[..nx],
            Some(&lw.ple_norm),
            &mut b.x[..nx],
            HIDDEN,
            EPS,
            true,
            threads,
        );
        scale_in_place(&mut b.x[..nx], lw.scalar);
    }

    if tail {
        rmsnorm(&b.x[..nx], Some(&w.norm), &mut b.h[..nx], HIDDEN, EPS, false, threads);
        linear_bf16(
            &b.h[..nx],
            &w.projection,
            &mut b.out[..nout],
            n,
            DIMENSION,
            HIDDEN,
            threads,
        );
    }
}

/// Column mean in `f64` in row order, then rounded to `f32` (matches `nagaya-mk-embeddinggemma2-bmg::model::mean`).
pub fn mean(rows: &[f32], n: usize) -> Vec<f32> {
    assert_eq!(
        rows.len(),
        n * DIMENSION,
        "expected {} values, got {}",
        n * DIMENSION,
        rows.len()
    );
    (0..DIMENSION)
        .map(|j| ((0..n).map(|t| rows[t * DIMENSION + j] as f64).sum::<f64>() / n as f64) as f32)
        .collect()
}
