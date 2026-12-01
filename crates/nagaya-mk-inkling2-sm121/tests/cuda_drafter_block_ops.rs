//! Card gates of the drafter cubin's block and candidate ops (DFlash2 design 4.2, stages c2 and c3), on synthetic inputs:
//! - `OP_DF_CONV` (both halves) gives the bits of a host emulation of its order of operations;
//! - `OP_DF_QK` gives an `f64` host form of `q_norm`/`k_norm` then RoPE within 1e-5 of the head's largest value, and
//!   leaves the values;
//! - `OP_DF_ATTN` gives an `f64` host form of the windowed attention over a `bf16` ring and the block's own keys, at
//!   windows that bind (a context of thousands of positions, `lo` inside and outside the window, across the end of the
//!   ring, far positions);
//! - `OP_DF_SWIGLU` within 4 ulp of the host;
//! - `OP_DF_TOPK` gives the exact top 16 (value down, id up) over the unpadded columns, ties and a NaN included;
//! - `OP_DF_SELECT` gives the walk of an `f64` host form: the tokens, and confidences within 1e-5;
//! - each op gives the same bits at the grid widths 48, 24, 7 and 1.
//!
//! `NAGAYA_TEST_CARDS=<pci address> cargo test --release -p nagaya-mk-inkling2-sm121 --features cuda --test
//!  cuda_drafter_block_ops -- --test-threads=1`

#![cfg(feature = "cuda")]
#![allow(clippy::needless_range_loop)]

mod common;

use common::gpu::{GRIDS, download, upload};
use nagaya_mk_cuda::driver::{CUdeviceptr, CudaDevice};
use nagaya_mk_cuda::protocol::{
    DF_ATTN_CHUNKS, DF_CONV_TABLE_BASE, DF_CONV_TABLE_NORM, DF_CONV_TABLE_RESIDUAL, DF_QK_TABLE_INV_FREQ,
    DF_QK_TABLE_K_NORM, DF_QK_TABLE_Q_NORM, DF_SELECT_TABLE_PRED, DF_SELECT_TABLE_SUCC, DF_TOPK_CHUNKS, DRAFT_HEAD_DIM,
    DRAFT_KV_HEADS, DRAFT_RING_BYTES, DRAFT_RING_ROWS, DRAFT_STATUS_NOT_FINITE, DraftParams, FLAG_DF_SECOND,
    MkTaskDescriptor, MkTaskTable, OP_DF_ATTN, OP_DF_CONV, OP_DF_QK, OP_DF_SELECT, OP_DF_SWIGLU, OP_DF_TOPK,
};
use nagaya_mk_cuda::ring::{Ring, Task};
use nagaya_mk_cuda::{INKLING2_CUBIN, INKLING2_DRAFTER_CUBIN, test_cards};
use nagaya_mk_inkling2_sm121::drafter::config::inv_freq;
use nagaya_mk_inkling2_sm121::drafter::draft::{ATTN_SCRATCH_FLOATS, TOPK_SCRATCH_FLOATS, lo_of};

const HIDDEN: usize = 2304;
const BLOCK: usize = 8;
const QKV: usize = 6144;
const Q_WIDTH: usize = 4096;
const CONV_PROJ: usize = 576;
const GROUPS: usize = 144;

/// The drafter cubin of the build, or the file that `NAGAYA_TEST_DRAFTER_CUBIN` names: a mutant cubin, so that a
/// mutation of a kernel is checked against these gates without a rebuild of the crate.
fn drafter_cubin() -> Vec<u8> {
    match std::env::var_os("NAGAYA_TEST_DRAFTER_CUBIN") {
        Some(path) => std::fs::read(&path).unwrap_or_else(|e| panic!("NAGAYA_TEST_DRAFTER_CUBIN {path:?}: {e}")),
        None => INKLING2_DRAFTER_CUBIN.to_vec(),
    }
}

fn open() -> CudaDevice {
    let mut dev = CudaDevice::open_by_pci(&test_cards::card(), INKLING2_CUBIN).expect("open the GPU");
    dev.load_drafter_cubin(&drafter_cubin())
        .expect("load the drafter cubin");
    dev
}

/// A deterministic stream of values in `[-1, 1)`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.next() * 0.5 + 0.5) * n as f32) as u32 % n
    }
}

fn bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn upload_table(dev: &CudaDevice, table: &MkTaskTable) -> CUdeviceptr {
    // SAFETY: `MkTaskTable` is `repr(C)` plain data.
    let bytes = unsafe { std::slice::from_raw_parts((table as *const MkTaskTable).cast::<u8>(), 128) };
    upload(dev, bytes)
}

fn upload_params(dev: &CudaDevice, params: &DraftParams) -> CUdeviceptr {
    upload(dev, std::slice::from_ref(params))
}

/// Run one task in the drafter's kernel at `grid` blocks, with a ring of `scratch_floats` floats of scratch (zeros); the
/// task gets the scratch's address.
fn run(dev: &CudaDevice, scratch_floats: usize, grid: u32, task: impl Fn(CUdeviceptr) -> MkTaskDescriptor) {
    let mut ring = Ring::new(dev, scratch_floats, false).expect("ring");
    ring.zero_device().unwrap();
    ring.set(&[Task::with_items(task(ring.scratch()))]);
    let shared = dev.max_drafter_dynamic_shared_bytes().unwrap();
    unsafe { ring.run_drafter_grid(grid, shared) }.expect("the drafter launch");
}

/// The sum that `rw_block_sum` gives for the per-worker values `v` (256): a butterfly in each warp, then the tree of the
/// 8 warps.
fn block_sum(mut v: [f32; 256]) -> f32 {
    for warp in 0..8 {
        let lanes = &mut v[warp * 32..warp * 32 + 32];
        for offset in [16, 8, 4, 2, 1] {
            let before: Vec<f32> = lanes.to_vec();
            for l in 0..32 {
                lanes[l] = before[l] + before[l ^ offset];
            }
        }
    }
    let s: Vec<f32> = (0..8).map(|w| v[w * 32]).collect();
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

/// Run `f` at each grid width and check that every width gives the bits of the first.
fn same_at_every_grid<T: PartialEq + std::fmt::Debug>(what: &str, mut f: impl FnMut(u32) -> T) -> T {
    let first = f(GRIDS[0]);
    for grid in &GRIDS[1..] {
        assert!(
            f(*grid) == first,
            "{what}: grid {grid} gives other bits than grid {}",
            GRIDS[0]
        );
    }
    first
}

/// Mutation target of the design (c2): the conv's test of a row inside its block (`r % 8 >= 1`).
#[test]
fn df_conv_halves_give_the_bits_of_their_host_emulation() {
    let dev = open();
    let mut rng = Rng(5);
    let x: Vec<f32> = (0..BLOCK * HIDDEN).map(|_| rng.next() * 2.0).collect();
    let rf: Vec<f32> = (0..BLOCK).map(|_| 0.5 + rng.next().abs()).collect();
    let delta: Vec<f32> = (0..BLOCK * CONV_PROJ).map(|_| rng.next() * 0.3).collect();
    let base: Vec<u16> = (0..4 * HIDDEN).map(|_| bf16_rne(rng.next())).collect();
    let norm: Vec<u16> = (0..HIDDEN).map(|_| bf16_rne(1.0 + 0.5 * rng.next())).collect();
    let residual: Vec<f32> = (0..BLOCK * HIDDEN).map(|_| rng.next() * 3.0).collect();
    let (x_dev, rf_dev, delta_dev) = (upload(&dev, &x), upload(&dev, &rf), upload(&dev, &delta));
    let (base_dev, norm_dev, res_dev) = (upload(&dev, &base), upload(&dev, &norm), upload(&dev, &residual));
    let out_dev = dev.alloc_device(BLOCK * HIDDEN * 4).unwrap();
    let out_rf_dev = dev.alloc_device(BLOCK * 4).unwrap();
    for second in [false, true] {
        let half = usize::from(second);
        let mut table = MkTaskTable::default();
        table.ptr[DF_CONV_TABLE_BASE] = base_dev;
        if second {
            table.ptr[DF_CONV_TABLE_RESIDUAL] = res_dev;
        } else {
            table.ptr[DF_CONV_TABLE_NORM] = norm_dev;
        }
        let table_dev = upload_table(&dev, &table);
        // The host emulation, in the kernel's order of operations (no fused multiply-add: the cubins build with
        // `--fmad=false`).
        let mut want = vec![0u32; BLOCK * HIDDEN];
        let mut want_rf = vec![0u32; BLOCK];
        for r in 0..BLOCK {
            let mut squares = [0.0f32; 256];
            for j in 0..9 {
                for w in 0..256 {
                    let e = w + j * 256;
                    let g = e / 16;
                    let has_prev = r % 8 >= 1;
                    let (mut cur, mut prev) = (x[r * HIDDEN + e], if has_prev { x[(r - 1) * HIDDEN + e] } else { 0.0 });
                    if !second {
                        let wn = bf16_f32(norm[e]);
                        cur = wn * (cur * rf[r]);
                        prev = if has_prev { wn * (prev * rf[r - 1]) } else { 0.0 };
                    }
                    let c0 = bf16_f32(base[(half * 2) * HIDDEN + e]) + delta[r * CONV_PROJ + (half * 2) * GROUPS + g];
                    let c1 = bf16_f32(base[(half * 2 + 1) * HIDDEN + e])
                        + delta[r * CONV_PROJ + (half * 2 + 1) * GROUPS + g];
                    let mut v = c0 * cur;
                    if has_prev {
                        v += c1 * prev;
                    }
                    if second {
                        v += residual[r * HIDDEN + e];
                        squares[w] += v * v;
                    }
                    want[r * HIDDEN + e] = v.to_bits();
                }
            }
            want_rf[r] = (1.0f32 / (block_sum(squares) / 2304.0 + 1e-6f32).sqrt()).to_bits();
        }
        let got = same_at_every_grid(if second { "conv second half" } else { "conv first half" }, |grid| {
            dev.memset_zero(out_dev, BLOCK * HIDDEN * 4).unwrap();
            run(&dev, 1, grid, |_| MkTaskDescriptor {
                opcode: OP_DF_CONV,
                flags: if second { FLAG_DF_SECOND } else { 0 },
                items: BLOCK as u32,
                rows: BLOCK as u32,
                a: x_dev,
                b: delta_dev,
                c: out_dev,
                d: table_dev,
                e: if second { out_rf_dev } else { rf_dev },
                ..Default::default()
            });
            let out: Vec<u32> = download(&dev, out_dev, BLOCK * HIDDEN);
            let out_rf: Vec<u32> = if second {
                download(&dev, out_rf_dev, BLOCK)
            } else {
                Vec::new()
            };
            (out, out_rf)
        });
        for (i, (g, w)) in got.0.iter().zip(&want).enumerate() {
            assert_eq!(
                g,
                w,
                "half {half}: value {i} (row {}) differs from the host",
                i / HIDDEN
            );
        }
        if second {
            assert_eq!(got.1, want_rf, "the row factors of the second half");
        }
    }
}

/// The `f64` host form of a head: the norm with weight `w` (`x * rsqrt(mean(x^2) + 1e-6) * w`), then RoPE in neox
/// halves at `pos` with the oracle's angle `f32(f64(pos) * inv_freq)`.
fn norm_rope(x: &[f32], w: &[f32], pos: u64, inv: &[f64]) -> Vec<f64> {
    let d = DRAFT_HEAD_DIM;
    let mean = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / d as f64;
    let rf = 1.0 / (mean + 1e-6).sqrt();
    let y: Vec<f64> = x
        .iter()
        .zip(w)
        .map(|(v, w)| f64::from(*w) * f64::from(*v) * rf)
        .collect();
    let mut out = vec![0.0; d];
    for i in 0..d / 2 {
        let angle = f64::from((pos as f64 * inv[i]) as f32);
        let (s, c) = angle.sin_cos();
        out[i] = y[i] * c - y[i + d / 2] * s;
        out[i + d / 2] = y[i + d / 2] * c + y[i] * s;
    }
    out
}

/// Mutation target of the design (c2): the neox halves swapped (`x1 * c + x2 * s` for the first half).
#[test]
fn df_qk_norms_and_rotates_q_and_k_at_the_position_of_each_row_and_leaves_v() {
    let dev = open();
    let mut rng = Rng(21);
    let qkv: Vec<f32> = (0..BLOCK * QKV).map(|_| rng.next() * 4.0).collect();
    let qn: Vec<u16> = (0..128).map(|_| bf16_rne(1.0 + 0.5 * rng.next())).collect();
    let kn: Vec<u16> = (0..128).map(|_| bf16_rne(1.0 + 0.5 * rng.next())).collect();
    let inv = inv_freq();
    let mut table = MkTaskTable::default();
    table.ptr[DF_QK_TABLE_Q_NORM] = upload(&dev, &qn);
    table.ptr[DF_QK_TABLE_K_NORM] = upload(&dev, &kn);
    table.ptr[DF_QK_TABLE_INV_FREQ] = upload(&dev, &inv);
    let table_dev = upload_table(&dev, &table);
    let buf = dev.alloc_device(BLOCK * QKV * 4).unwrap();
    let (wq, wk): (Vec<f32>, Vec<f32>) = (
        qn.iter().map(|h| bf16_f32(*h)).collect(),
        kn.iter().map(|h| bf16_f32(*h)).collect(),
    );
    let mut worst: f64 = 0.0;
    for pos in [0u32, 4093, 1_000_000] {
        let params = upload_params(
            &dev,
            &DraftParams {
                draft_pos: pos,
                ..Default::default()
            },
        );
        let got: Vec<f32> = same_at_every_grid("qk", |grid| {
            unsafe { dev.copy_htod(buf, qkv.as_ptr().cast(), qkv.len() * 4) }.unwrap();
            run(&dev, 1, grid, |_| MkTaskDescriptor {
                opcode: OP_DF_QK,
                items: BLOCK as u32,
                rows: BLOCK as u32,
                a: buf,
                d: table_dev,
                e: params,
                ..Default::default()
            });
            download::<u32>(&dev, buf, BLOCK * QKV)
        })
        .iter()
        .map(|b| f32::from_bits(*b))
        .collect();
        for r in 0..BLOCK {
            for head in 0..40 {
                let at = r * QKV + head * 128;
                let w = if head < 32 { &wq } else { &wk };
                let want = norm_rope(&qkv[at..at + 128], w, u64::from(pos) + r as u64, &inv);
                let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for d in 0..128 {
                    let err = (f64::from(got[at + d]) - want[d]).abs() / scale;
                    worst = worst.max(err);
                    assert!(
                        err <= 1e-5,
                        "pos {pos} row {r} head {head} d {d}: {} against {}",
                        got[at + d],
                        want[d]
                    );
                }
            }
            let v = r * QKV + Q_WIDTH + 1024;
            assert_eq!(&got[v..v + 1024], &qkv[v..v + 1024], "row {r}: the values moved");
        }
        dev.free_device(params).unwrap();
    }
    println!("df_qk: the largest error is {worst:.2e} of the head's largest value");
}

/// The `f64` host form of the draft's attention for one layer: row r of head h reads the ring keys of the positions p in
/// `[lo, P)` with `p >= P + r - 2047`, and the block's 8 keys; scores `q . k / sqrt(128)`; softmax; the values.
fn attn_host(qkv: &[f32], ring: &[u16], layer: usize, pos: u64, lo: u64) -> Vec<f64> {
    let head_rows = DRAFT_RING_ROWS * DRAFT_HEAD_DIM;
    let plane = |v: usize, kvh: usize| ((layer * 2 + v) * DRAFT_KV_HEADS + kvh) * head_rows;
    let mut out = vec![0.0; BLOCK * Q_WIDTH];
    for r in 0..BLOCK {
        for h in 0..32 {
            let kvh = h / 4;
            let q = &qkv[r * QKV + h * 128..r * QKV + h * 128 + 128];
            let mut keys: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            for p in lo..pos {
                if p + 2047 < pos + r as u64 {
                    continue;
                }
                let row = (p % DRAFT_RING_ROWS as u64) as usize;
                let k = (0..128)
                    .map(|d| f64::from(bf16_f32(ring[plane(0, kvh) + row * 128 + d])))
                    .collect();
                let v = (0..128)
                    .map(|d| f64::from(bf16_f32(ring[plane(1, kvh) + row * 128 + d])))
                    .collect();
                keys.push((k, v));
            }
            for j in 0..BLOCK {
                let k = (0..128)
                    .map(|d| f64::from(qkv[j * QKV + Q_WIDTH + kvh * 128 + d]))
                    .collect();
                let v = (0..128)
                    .map(|d| f64::from(qkv[j * QKV + Q_WIDTH + 1024 + kvh * 128 + d]))
                    .collect();
                keys.push((k, v));
            }
            let scores: Vec<f64> = keys
                .iter()
                .map(|(k, _)| q.iter().zip(k).map(|(a, b)| f64::from(*a) * b).sum::<f64>() / 128f64.sqrt())
                .collect();
            let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let sum: f64 = e.iter().sum();
            for d in 0..128 {
                out[r * Q_WIDTH + h * 128 + d] = keys.iter().zip(&e).map(|((_, v), w)| v[d] * w).sum::<f64>() / sum;
            }
        }
    }
    out
}

/// Mutation targets of the design (c2): the attention scale, and the window of a row (`p + 2047 >= P + r`).
#[test]
fn df_attn_follows_the_window_over_the_ring_and_the_block() {
    let dev = open();
    let mut rng = Rng(33);
    // The whole ring of one slot: random keys and values of every row of every layer.
    let ring: Vec<u16> = (0..DRAFT_RING_BYTES / 2).map(|_| bf16_rne(rng.next() * 2.0)).collect();
    let ring_dev = upload(&dev, &ring);
    // q and k as OP_DF_QK leaves them (normed heads have values of about 1).
    let qkv: Vec<f32> = (0..BLOCK * QKV).map(|_| rng.next() * 2.0).collect();
    let qkv_dev = upload(&dev, &qkv);
    let out_dev = dev.alloc_device(BLOCK * Q_WIDTH * 4).unwrap();
    let layer = 3;
    let mut worst: f64 = 0.0;
    // (P, draft_from): a short context; the window exactly full; a window that binds and starts inside a chunk; across
    // the end of the ring; `lo` inside the window (a restore); far positions; an empty context.
    for (pos, from) in [
        (5u64, 0u64),
        (2047, 0),
        (4096 + 77, 0),
        (2300, 0),
        (6000, 5200),
        (131_072 + 300, 0),
        (900, 900),
    ] {
        let lo = lo_of(from, pos);
        let params = upload_params(
            &dev,
            &DraftParams {
                draft_pos: pos as u32,
                draft_lo: lo as u32,
                draft_ring: ring_dev,
                ..Default::default()
            },
        );
        let got: Vec<f32> = same_at_every_grid("attn", |grid| {
            dev.memset_zero(out_dev, BLOCK * Q_WIDTH * 4).unwrap();
            run(&dev, ATTN_SCRATCH_FLOATS, grid, |scratch| MkTaskDescriptor {
                opcode: OP_DF_ATTN,
                items: (DRAFT_KV_HEADS * DF_ATTN_CHUNKS) as u32,
                rows: BLOCK as u32,
                a: qkv_dev,
                c: out_dev,
                e: params,
                f: scratch,
                layer: layer as u32,
                ..Default::default()
            });
            download::<u32>(&dev, out_dev, BLOCK * Q_WIDTH)
        })
        .iter()
        .map(|b| f32::from_bits(*b))
        .collect();
        let want = attn_host(&qkv, &ring, layer, pos, lo);
        for i in 0..want.len() {
            let err = (f64::from(got[i]) - want[i]).abs();
            worst = worst.max(err);
            assert!(
                err <= 1e-5,
                "P {pos} lo {lo}: row {} head {} d {}: {} against {}",
                i / Q_WIDTH,
                (i % Q_WIDTH) / 128,
                i % 128,
                got[i],
                want[i]
            );
        }
        dev.free_device(params).unwrap();
    }
    println!("df_attn: the largest error is {worst:.2e} (values of about 1)");
}

#[test]
fn df_swiglu_is_silu_of_the_gate_times_up() {
    let dev = open();
    let mut rng = Rng(41);
    let gu: Vec<f32> = (0..BLOCK * 2 * 6912).map(|_| rng.next() * 8.0).collect();
    let gu_dev = upload(&dev, &gu);
    let out_dev = dev.alloc_device(BLOCK * 6912 * 4).unwrap();
    let got: Vec<u32> = same_at_every_grid("swiglu", |grid| {
        run(&dev, 1, grid, |_| MkTaskDescriptor {
            opcode: OP_DF_SWIGLU,
            items: BLOCK as u32,
            rows: BLOCK as u32,
            a: gu_dev,
            c: out_dev,
            ..Default::default()
        });
        download(&dev, out_dev, BLOCK * 6912)
    });
    for r in 0..BLOCK {
        for j in 0..6912 {
            let g = f64::from(gu[r * 13824 + j]);
            let u = f64::from(gu[r * 13824 + 6912 + j]);
            let want = g / (1.0 + (-g).exp()) * u;
            let v = f64::from(f32::from_bits(got[r * 6912 + j]));
            assert!(
                (v - want).abs() <= 4.0 * f64::from(f32::EPSILON) * want.abs() + 1e-30,
                "row {r} column {j}: {v} against {want}"
            );
        }
    }
}

/// Mutation target of the design (c3): the top-16 tie order (value down, then id up).
#[test]
fn df_topk_gives_the_top_16_of_the_unpadded_columns_value_down_then_id_up() {
    const N: usize = 200_064;
    const K: usize = 200_058;
    let rows = 7;
    let dev = open();
    let mut rng = Rng(51);
    let mut logits: Vec<f32> = (0..rows * N).map(|_| rng.next() * 10.0).collect();
    for r in 0..rows {
        // The padding columns are larger than any logit: they must not be candidates.
        for c in K..N {
            logits[r * N + c] = 1e9;
        }
        // Ties at the top across chunks (and inside one), in an order that a scan of the columns would not give.
        for (i, c) in [150_000usize, 3, 4097, 4096, 199_999].iter().enumerate() {
            logits[r * N + c] = 50.0 + (i / 2) as f32;
        }
        // 10 more above every random logit, then a tie at the 16th place across two chunks: the smaller id is kept.
        for i in 0..10 {
            logits[r * N + 20_000 + i * 9_000] = 45.0 + i as f32 * 0.25;
        }
        logits[r * N + 180_001] = 40.0;
        logits[r * N + 70] = 40.0;
    }
    // A NaN counts as +inf: it is the first candidate, and the selector reports it.
    logits[2 * N + 77_777] = f32::NAN;
    let logits_dev = upload(&dev, &logits);
    let out_dev = dev.alloc_device(rows * 16 * 8).unwrap();
    let got: Vec<u32> = same_at_every_grid("topk", |grid| {
        dev.memset_zero(out_dev, rows * 16 * 8).unwrap();
        run(&dev, TOPK_SCRATCH_FLOATS, grid, |scratch| MkTaskDescriptor {
            opcode: OP_DF_TOPK,
            items: (rows * DF_TOPK_CHUNKS) as u32,
            rows: rows as u32,
            a: logits_dev,
            c: out_dev,
            f: scratch,
            n: N as u32,
            k: K as u32,
            group_items: DF_TOPK_CHUNKS as u32,
            ..Default::default()
        });
        download(&dev, out_dev, rows * 32)
    });
    for r in 0..rows {
        let mut all: Vec<(f32, u32)> = (0..K)
            .map(|c| {
                let v = logits[r * N + c];
                (if v.is_nan() { f32::INFINITY } else { v }, c as u32)
            })
            .collect();
        all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        if r != 2 {
            assert_eq!(
                (all[15], all[16]),
                ((40.0, 70), (40.0, 180_001)),
                "the tie sits at the 16th place"
            );
        }
        for i in 0..16 {
            let (v, id) = (f32::from_bits(got[r * 16 + i]), got[rows * 16 + r * 16 + i]);
            assert_eq!((v, id), all[i], "row {r}: candidate {i}");
        }
    }
}

/// The `f64` host form of the walk: (tokens, confidences).
fn walk_host(vals: &[f32], ids: &[u32], hsel: &[f32], pred: &[u16], succ: &[u16], anchor: u32) -> (Vec<u32>, Vec<f64>) {
    let mut prev = anchor as usize;
    let (mut tokens, mut conf) = (Vec::new(), Vec::new());
    for s in 0..7 {
        let scores: Vec<f64> = (0..16)
            .map(|c| {
                let id = ids[s * 16 + c] as usize;
                let edge: f64 = (0..256)
                    .map(|r| {
                        f64::from(bf16_f32(pred[prev * 256 + r]))
                            * f64::from(hsel[s * 256 + r])
                            * f64::from(bf16_f32(succ[id * 256 + r]))
                    })
                    .sum();
                30.0 * ((f64::from(vals[s * 16 + c]) + edge) / 30.0).tanh()
            })
            .collect();
        let mut best = 0;
        for c in 1..16 {
            if scores[c] > scores[best] {
                best = c;
            }
        }
        let sum: f64 = scores.iter().map(|x| (x - scores[best]).exp()).sum();
        tokens.push(ids[s * 16 + best]);
        conf.push(1.0 / sum);
        prev = ids[s * 16 + best] as usize;
    }
    (tokens, conf)
}

/// Mutation targets of the design (c3): the softcap before the correction; the walk that reads slot 0 at every step;
/// the confidence of another candidate than the chosen one.
#[test]
fn df_select_walks_the_candidates_and_gives_the_confidence_of_each_choice() {
    let dev = open();
    let mut rng = Rng(61);
    let vocab = 1000usize;
    // The codebooks are large enough that the edge scores reorder the candidates, so the walk depends on the path.
    let pred: Vec<u16> = (0..vocab * 256).map(|_| bf16_rne(rng.next() * 0.6)).collect();
    let succ: Vec<u16> = (0..vocab * 256).map(|_| bf16_rne(rng.next() * 0.6)).collect();
    let hsel: Vec<f32> = (0..7 * 256).map(|_| rng.next() * 1.5).collect();
    let mut vals = Vec::new();
    let mut ids = Vec::new();
    for _ in 0..7 {
        let mut v: Vec<f32> = (0..16).map(|_| 20.0 + rng.next() * 6.0).collect();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
        vals.extend(v);
        let mut chosen = Vec::new();
        while chosen.len() < 16 {
            let id = rng.below(vocab as u32);
            if !chosen.contains(&id) {
                chosen.push(id);
            }
        }
        ids.extend(chosen);
    }
    let mut table = MkTaskTable::default();
    table.ptr[DF_SELECT_TABLE_PRED] = upload(&dev, &pred);
    table.ptr[DF_SELECT_TABLE_SUCC] = upload(&dev, &succ);
    let table_dev = upload_table(&dev, &table);
    let hsel_dev = upload(&dev, &hsel);
    let result_dev = dev.alloc_device(64).unwrap();
    let anchor = 7u32;
    let params = upload_params(
        &dev,
        &DraftParams {
            tokens: [anchor, 0, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        },
    );
    let mut changed_path = false;
    for infinite in [false, true] {
        let mut v = vals.clone();
        if infinite {
            v[3 * 16 + 5] = f32::INFINITY;
        }
        let mut topk: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        topk.extend(&ids);
        let topk_dev = upload(&dev, &topk);
        let got: Vec<u32> = same_at_every_grid("select", |grid| {
            dev.memset_zero(result_dev, 64).unwrap();
            run(&dev, 1, grid, |_| MkTaskDescriptor {
                opcode: OP_DF_SELECT,
                items: 1,
                rows: 7,
                a: topk_dev,
                b: hsel_dev,
                c: result_dev,
                d: table_dev,
                e: params,
                n: vocab as u32,
                ..Default::default()
            });
            download(&dev, result_dev, 16)
        });
        let status = got[7];
        if infinite {
            assert_eq!(status, DRAFT_STATUS_NOT_FINITE, "an infinite logit sets the status");
            continue;
        }
        assert_eq!(status, 0);
        let (tokens, conf) = walk_host(&v, &ids, &hsel, &pred, &succ, anchor);
        assert_eq!(&got[..7], &tokens[..], "the drafts of the walk");
        for s in 0..7 {
            let c = f64::from(f32::from_bits(got[8 + s]));
            assert!(
                (c - conf[s]).abs() <= 1e-5,
                "step {s}: confidence {c} against {}",
                conf[s]
            );
            changed_path |= tokens[s] != ids[s * 16];
        }
        dev.free_device(topk_dev).unwrap();
    }
    assert!(
        changed_path,
        "the edge scores must change a choice, or the test does not see the walk"
    );
}
