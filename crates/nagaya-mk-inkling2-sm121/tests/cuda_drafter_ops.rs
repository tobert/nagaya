//! Card gates of the drafter cubin's commit ops (DFlash2 design 4.2, stage c1), on synthetic inputs:
//! - `OP_DF_CTX` gives the bits of a host emulation of its sums: `((p0 + p1) + p2) + p3`, and the row factor through the
//!   fixed tree of `rw_block_sum`;
//! - `OP_DF_KV` gives the keys of an `f64` host form of `k_norm` then RoPE within 1 `bf16` ulp (plus 1e-5 of the head
//!   row's largest value), the values as the `bf16` round of their `f32`, each at ring row `p % 2304`, and no other row;
//! - both give the same bits at the grid widths 48, 24, 7 and 1;
//! - `OP_MATMUL_BF16` at the drafter's two new K values (4096 and 6912) stays within the accuracy bound of the matmul.
//!
//! `NAGAYA_TEST_CARDS=<pci address> cargo test --release -p nagaya-mk-inkling2-sm121 --features cuda --test
//!  cuda_drafter_ops -- --test-threads=1`

#![cfg(feature = "cuda")]
#![allow(clippy::needless_range_loop)]

mod common;

use common::gpu::{GRIDS, download, upload};
use nagaya_mk_cuda::driver::{CUdeviceptr, CudaDevice};
use nagaya_mk_cuda::protocol::{
    DF_KV_TABLE_INV_FREQ, DF_KV_TABLE_K_NORM, DRAFT_HEAD_DIM, DRAFT_KV_HEADS, DRAFT_LAYERS, DRAFT_RING_BYTES,
    DRAFT_RING_ROWS, DraftParams, MkTaskDescriptor, MkTaskTable, OP_DF_CTX, OP_DF_KV,
};
use nagaya_mk_cuda::repack::{MatmulShape, repack_bf16};
use nagaya_mk_cuda::ring::{Ring, Task};
use nagaya_mk_cuda::{INKLING2_CUBIN, INKLING2_DRAFTER_CUBIN, test_cards};
use nagaya_mk_inkling2_sm121::drafter::config::inv_freq;

const HIDDEN: usize = 2304;
const KV: usize = DRAFT_KV_HEADS * DRAFT_HEAD_DIM;

fn open() -> CudaDevice {
    let mut dev = CudaDevice::open_by_pci(&test_cards::card(), INKLING2_CUBIN).expect("open the GPU");
    dev.load_drafter_cubin(INKLING2_DRAFTER_CUBIN)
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
}

fn bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn table_bytes(table: &MkTaskTable) -> &[u8] {
    // SAFETY: `MkTaskTable` is `repr(C)` plain data.
    unsafe { std::slice::from_raw_parts((table as *const MkTaskTable).cast::<u8>(), 128) }
}

/// Run one task in the drafter's kernel at `grid` blocks.
fn run(dev: &CudaDevice, task: Task, scratch_floats: usize, grid: u32) {
    let mut ring = Ring::new(dev, scratch_floats, false).expect("ring");
    ring.zero_device().unwrap();
    ring.set(&[task]);
    let shared = dev.max_drafter_dynamic_shared_bytes().unwrap();
    unsafe { ring.run_drafter_grid(grid, shared) }.expect("the drafter launch");
}

/// The sum that `rw_block_sum` gives for the per-worker values `v` (256): a butterfly of shuffles in each warp, then the
/// tree of the 8 warps.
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

/// Mutation target of the design (c1): the order of the `fc` sum.
#[test]
fn df_ctx_gives_the_bits_of_its_host_emulation_at_any_row_count_and_grid() {
    let dev = open();
    let max_rows = 512;
    let mut rng = Rng(7);
    let parts: Vec<f32> = (0..4 * max_rows * HIDDEN).map(|_| rng.next() * 3.0).collect();
    let parts_dev = upload(&dev, &parts);
    let ctx_dev = dev.alloc_device(max_rows * HIDDEN * 4).unwrap();
    let rf_dev = dev.alloc_device(max_rows * 4).unwrap();
    let plane = max_rows * HIDDEN;
    for rows in [1usize, 8, 512] {
        let mut want_ctx = vec![0u32; rows * HIDDEN];
        let mut want_rf = vec![0u32; rows];
        for r in 0..rows {
            let mut squares = [0.0f32; 256];
            for j in 0..9 {
                for w in 0..256 {
                    let e = w + j * 256;
                    let at = r * HIDDEN + e;
                    let v = ((parts[at] + parts[plane + at]) + parts[2 * plane + at]) + parts[3 * plane + at];
                    want_ctx[at] = v.to_bits();
                    squares[w] += v * v;
                }
            }
            want_rf[r] = (1.0f32 / (block_sum(squares) / 2304.0 + 1e-6f32).sqrt()).to_bits();
        }
        for grid in GRIDS {
            dev.memset_zero(ctx_dev, max_rows * HIDDEN * 4).unwrap();
            let desc = MkTaskDescriptor {
                opcode: OP_DF_CTX,
                items: rows as u32,
                rows: rows as u32,
                a: parts_dev,
                n: plane as u32,
                c: ctx_dev,
                e: rf_dev,
                k: HIDDEN as u32,
                ..Default::default()
            };
            run(&dev, Task::with_items(desc), 1, grid);
            let ctx: Vec<u32> = download(&dev, ctx_dev, rows * HIDDEN);
            let rf: Vec<u32> = download(&dev, rf_dev, rows);
            assert!(
                ctx == want_ctx,
                "rows {rows} grid {grid}: ctx differs from the host sum"
            );
            assert_eq!(rf, want_rf, "rows {rows} grid {grid}: the row factors differ");
        }
    }
}

/// The `f64` host form of one key head: `k_norm` with weight `w`, then RoPE (neox halves) at `pos` with the oracle's
/// angle `f32(f64(pos) * inv_freq)`.
fn key_head(k: &[f32], w: &[f32], pos: u64, inv: &[f64]) -> Vec<f64> {
    let d = DRAFT_HEAD_DIM;
    let mean = k.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / d as f64;
    let rf = 1.0 / (mean + 1e-6).sqrt();
    let x: Vec<f64> = k
        .iter()
        .zip(w)
        .map(|(v, w)| f64::from(*w) * f64::from(*v) * rf)
        .collect();
    let mut out = vec![0.0; d];
    for i in 0..d / 2 {
        let angle = f64::from((pos as f64 * inv[i]) as f32);
        let (s, c) = angle.sin_cos();
        out[i] = x[i] * c - x[i + d / 2] * s;
        out[i + d / 2] = x[i + d / 2] * c + x[i] * s;
    }
    out
}

/// One commit of `rows` rows at `pos0` through `OP_DF_KV` at `grid`, into a zeroed ring; the ring's `bf16` words.
#[allow(clippy::too_many_arguments)]
fn df_kv(
    dev: &CudaDevice,
    kv_dev: CUdeviceptr,
    max_rows: usize,
    table: CUdeviceptr,
    ring: CUdeviceptr,
    pos0: u32,
    rows: usize,
    grid: u32,
) -> Vec<u16> {
    dev.memset_zero(ring, DRAFT_RING_BYTES).unwrap();
    let params = DraftParams {
        commit_pos0: pos0,
        commit_rows: rows as u32,
        commit_ring: ring,
        ..Default::default()
    };
    let params_dev = upload(dev, std::slice::from_ref(&params));
    let desc = MkTaskDescriptor {
        opcode: OP_DF_KV,
        items: (DRAFT_LAYERS * rows) as u32,
        rows: rows as u32,
        a: kv_dev,
        n: (max_rows * 2 * KV) as u32,
        d: table,
        e: params_dev,
        k: (2 * KV) as u32,
        ..Default::default()
    };
    run(dev, Task::with_items(desc), 1, grid);
    dev.free_device(params_dev).unwrap();
    download(dev, ring, DRAFT_RING_BYTES / 2)
}

/// The index of the `bf16` word of `(layer, value?, head, row, d)` in the ring.
fn ring_index(layer: usize, value: bool, head: usize, row: usize, d: usize) -> usize {
    (((layer * 2 + usize::from(value)) * DRAFT_KV_HEADS + head) * DRAFT_RING_ROWS + row) * DRAFT_HEAD_DIM + d
}

/// Mutation target of the design (c1): `k_norm` after RoPE (a weight that varies over the head does not commute with the
/// rotation).
#[test]
fn df_kv_stores_normed_rotated_keys_and_rounded_values_at_the_ring_row_of_each_position() {
    let dev = open();
    let max_rows = 512;
    let mut rng = Rng(11);
    let kv: Vec<f32> = (0..DRAFT_LAYERS * max_rows * 2 * KV)
        .map(|_| rng.next() * 4.0)
        .collect();
    let kv_dev = upload(&dev, &kv);
    let norms: Vec<Vec<u16>> = (0..DRAFT_LAYERS)
        .map(|_| (0..DRAFT_HEAD_DIM).map(|_| bf16_rne(1.0 + 0.5 * rng.next())).collect())
        .collect();
    let norm_devs: Vec<CUdeviceptr> = norms.iter().map(|n| upload(&dev, n)).collect();
    let inv = inv_freq();
    let inv_dev = upload(&dev, &inv);
    let mut table = MkTaskTable::default();
    for (l, p) in norm_devs.iter().enumerate() {
        table.ptr[DF_KV_TABLE_K_NORM + l] = *p;
    }
    table.ptr[DF_KV_TABLE_INV_FREQ] = inv_dev;
    let table_dev = upload(&dev, table_bytes(&table));
    let ring = dev.alloc_device(DRAFT_RING_BYTES).unwrap();
    let mut worst: f64 = 0.0;
    // Positions at the start, across the end of the ring (2304), and far out, where the angles are large.
    for (pos0, rows) in [(0u32, 8usize), (2_300, 8), (1_000_000, 3), (5, 512)] {
        let mut first: Option<Vec<u16>> = None;
        for grid in GRIDS {
            let got = df_kv(&dev, kv_dev, max_rows, table_dev, ring, pos0, rows, grid);
            match &first {
                None => first = Some(got),
                Some(f) => assert!(
                    f == &got,
                    "pos0 {pos0} rows {rows}: grid {grid} gives other bits than grid 48"
                ),
            }
        }
        let got = first.unwrap();
        let mut written = vec![false; DRAFT_RING_ROWS];
        for r in 0..rows {
            let pos = u64::from(pos0) + r as u64;
            let row = (pos % DRAFT_RING_ROWS as u64) as usize;
            written[row] = true;
            for l in 0..DRAFT_LAYERS {
                let src = &kv[(l * max_rows + r) * 2 * KV..(l * max_rows + r + 1) * 2 * KV];
                let w: Vec<f32> = norms[l].iter().map(|h| bf16_f32(*h)).collect();
                for h in 0..DRAFT_KV_HEADS {
                    let want = key_head(&src[h * 128..(h + 1) * 128], &w, pos, &inv);
                    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    for d in 0..DRAFT_HEAD_DIM {
                        let key = f64::from(bf16_f32(got[ring_index(l, false, h, row, d)]));
                        let ulp = 2f64.powi((want[d].abs().max(f64::MIN_POSITIVE)).log2().floor() as i32 - 7);
                        let err = (key - want[d]).abs();
                        worst = worst.max(err / (ulp + 1e-5 * scale));
                        assert!(
                            err <= ulp + 1e-5 * scale,
                            "pos {pos} layer {l} head {h} d {d}: key {key}, host {}",
                            want[d]
                        );
                        let value = got[ring_index(l, true, h, row, d)];
                        assert_eq!(
                            value,
                            bf16_rne(src[KV + h * 128 + d]),
                            "pos {pos} layer {l} head {h} d {d}: value"
                        );
                    }
                }
            }
        }
        // No other ring row was written.
        for (row, done) in written.iter().enumerate() {
            if *done {
                continue;
            }
            for l in 0..DRAFT_LAYERS {
                for h in 0..DRAFT_KV_HEADS {
                    for value in [false, true] {
                        let at = ring_index(l, value, h, row, 0);
                        assert!(
                            got[at..at + DRAFT_HEAD_DIM].iter().all(|w| *w == 0),
                            "pos0 {pos0}: ring row {row} was written"
                        );
                    }
                }
            }
        }
    }
    println!("df_kv: the largest key error is {worst:.3} of the bound (1 bf16 ulp + 1e-5 of the head's largest value)");
}

/// `OP_MATMUL_BF16` at K 4096 (slice 512) and K 6912 (slice 768) in the drafter cubin: each result within 4 epsilons of
/// the sum of its absolute terms of an `f64` sum of the exact products (the bound of `nagaya-mk-cuda`'s `cuda_matmul`).
#[test]
fn the_matmul_of_the_drafters_new_k_values_is_accurate() {
    let dev = open();
    let mut rng = Rng(3);
    for k in [4096usize, 6912] {
        let n = 64;
        let rows = 5;
        let shape = MatmulShape::new(n, k).unwrap();
        let w: Vec<u16> = (0..n * k).map(|_| bf16_rne(rng.next() * 0.05)).collect();
        let x: Vec<f32> = (0..rows * k).map(|_| rng.next()).collect();
        let w_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let packed = upload(&dev, &repack_bf16(&w_bytes, &shape).unwrap());
        let x_dev = upload(&dev, &x);
        let y_dev = dev.alloc_device(rows * n * 4).unwrap();
        let scratch_floats = shape.scratch_floats(rows);
        let mut ring = Ring::new(&dev, scratch_floats, false).unwrap();
        ring.zero_device().unwrap();
        let desc = shape.descriptor(rows, x_dev, packed, y_dev, ring.scratch()).unwrap();
        ring.set(&[Task::with_items(desc)]);
        let shared = dev.max_drafter_dynamic_shared_bytes().unwrap();
        unsafe { ring.run_drafter_grid(dev.sm_count(), shared) }.unwrap();
        let y: Vec<f32> = download(&dev, y_dev, rows * n);
        for r in 0..rows {
            for c in 0..n {
                let terms: Vec<f64> = (0..k)
                    .map(|i| f64::from(x[r * k + i]) * f64::from(bf16_f32(w[c * k + i])))
                    .collect();
                let exact: f64 = terms.iter().sum();
                let bound = 4.0 * f64::from(f32::EPSILON) * terms.iter().map(|t| t.abs()).sum::<f64>();
                let err = (f64::from(y[r * n + c]) - exact).abs();
                assert!(
                    err <= bound,
                    "K {k} row {r} column {c}: {} against {exact}",
                    y[r * n + c]
                );
            }
        }
    }
}
