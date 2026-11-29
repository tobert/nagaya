//! GPU gates of `OP_MATMUL_BF16` in the MXFP8 dense cubins (`MK_DENSE_MXFP8`), on a real weight of Inkling 2 Mini.
//! A test skips when `INKLING2_MODEL_DIR` is absent, and fails with `NAGAYA_REQUIRE_MODELS`.
//!
//! The op quantizes each block of 32 values of a row of `x` to `e4m3` with a `ue8m0` scale, as the host reference
//! `quant::quantize_mxfp8_ue8m0` does, and multiplies it with the MXFP8 weight of `repack_mxfp8_from_bf16`. The host
//! model quantizes both with the reference and adds the exact products in `f64`. The gates:
//! - each output is within `ACCURACY_BOUND_EPS` epsilons of `f32` times the sum of the absolute terms of the model;
//! - with `FLAG_NORM` the op quantizes `w * (x * rf)`, and the model quantizes the same `f32` values;
//! - the bits of a row do not depend on the count of rows or on the grid.
//!
//! `NAGAYA_TEST_CARDS=<pci address> INKLING2_MODEL_DIR=<folder> cargo test -p nagaya-mk-inkling2-sm121 --features cuda
//!  --test cuda_dense_mxfp8_ops -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;
mod dense_support;

use common::gpu::{GRIDS, download, run_with_watchdog, upload};
use dense_support::{HIDDEN, bits, checkpoint, make_rows, row_factor};
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::driver::{CUdeviceptr, CudaDevice};
use nagaya_mk_cuda::protocol::{FLAG_NORM, MATMUL_TABLE_NORM_WEIGHT, MkTaskTable};
use nagaya_mk_cuda::repack::{DenseFormat, MatmulShape, repack_mxfp8_from_bf16};
use nagaya_mk_cuda::ring::{Ring, Task};
use nagaya_mk_cuda::test_cards;
use nagaya_mk_inkling2_sm121::quant::{decode_e4m3, decode_ue8m0, quantize_mxfp8_ue8m0};

/// The bound of the accuracy, in epsilons of `f32` times the sum of the absolute terms (the bound of the bf16 op).
const ACCURACY_BOUND_EPS: f64 = 4.0;

/// The weight of the gate: `wq_du` of layer 0, 3,072 rows of 2,304 values.
const WEIGHT: (&str, usize) = ("model.llm.layers.0.attn.wq_du.weight", 3072);

fn open_mxfp8() -> CudaDevice {
    CudaDevice::open_by_pci(&test_cards::card(), CacheFormat::F32.cubin_for(DenseFormat::Mxfp8))
        .expect("open the GPU with the MXFP8 dense cubin")
}

/// The dequantized values of a row quantized by the host reference.
fn dequantized(row: &[f32]) -> Vec<f64> {
    let q = quantize_mxfp8_ue8m0(row).unwrap();
    q.codes
        .iter()
        .enumerate()
        .map(|(i, &c)| f64::from(decode_e4m3(c).unwrap()) * f64::from(decode_ue8m0(q.scales[i / 32]).unwrap()))
        .collect()
}

struct Mm<'d> {
    dev: &'d CudaDevice,
    shape: MatmulShape,
    packed: CUdeviceptr,
    x: CUdeviceptr,
    rf: CUdeviceptr,
    table: CUdeviceptr,
    y: CUdeviceptr,
    ring: Ring<'d>,
    shared: u32,
    max_rows: usize,
}

impl<'d> Mm<'d> {
    fn new(dev: &'d CudaDevice, w: &[u8], n: usize, x: &[f32], rf: &[f32], norm_w: &[f32]) -> Self {
        let shape = MatmulShape::new(n, HIDDEN).unwrap();
        let max_rows = x.len() / HIDDEN;
        let packed = upload(dev, &repack_mxfp8_from_bf16(w, &shape).unwrap());
        let mut table = MkTaskTable::default();
        let bf: Vec<u16> = norm_w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        table.ptr[MATMUL_TABLE_NORM_WEIGHT] = upload(dev, &bf);
        let ring = Ring::new(dev, shape.scratch_floats(max_rows), false).unwrap();
        ring.zero_device().unwrap();
        Self {
            dev,
            shape,
            packed,
            x: upload(dev, x),
            rf: upload(dev, rf),
            table: upload(dev, &[table]),
            y: dev.alloc_device(max_rows * n * 4).unwrap(),
            ring,
            shared: dev.max_dynamic_shared_bytes().unwrap(),
            max_rows,
        }
    }

    fn run(&mut self, rows: usize, row0: usize, norm: bool, grid: u32) -> Vec<f32> {
        let shape = &self.shape;
        let x = self.x + (row0 * HIDDEN * 4) as u64;
        let mut desc = shape
            .descriptor(rows, x, self.packed, self.y, self.ring.scratch())
            .unwrap();
        desc.item_bytes = shape.item_bytes_for(DenseFormat::Mxfp8) as u32;
        if norm {
            desc.flags = FLAG_NORM;
            desc.e = self.rf + (row0 * 4) as u64;
            desc.d = self.table;
        }
        let task = Task::with_items(desc)
            .reads(x, rows * HIDDEN * 4)
            .reads(self.rf + (row0 * 4) as u64, rows * 4)
            .reads(self.packed, shape.packed_bytes_for(DenseFormat::Mxfp8))
            .writes(self.y, rows * shape.n * 4)
            .writes(self.ring.scratch(), shape.scratch_floats(rows) * 4);
        self.dev.memset_zero(self.y, self.max_rows * shape.n * 4).unwrap();
        self.ring.set(&[task]);
        run_with_watchdog(&self.ring, grid, 288, self.shared);
        download(self.dev, self.y, rows * shape.n)
    }

    fn free(self) {
        for p in [self.packed, self.x, self.rf, self.table, self.y] {
            self.dev.free_device(p).unwrap();
        }
        self.ring.free().unwrap();
    }
}

/// The rows of `x` that the op quantizes: `w * (x * rf)` with the norm (in the order of the op), `x` without.
fn op_input(x: &[f32], rf: f32, norm_w: &[f32], norm: bool) -> Vec<f32> {
    if !norm {
        return x.to_vec();
    }
    x.iter().zip(norm_w).map(|(v, w)| (v * rf) * w).collect()
}

fn accuracy(norm: bool) {
    let Some(ck) = checkpoint("cuda_dense_mxfp8_ops") else {
        return;
    };
    let (name, n) = WEIGHT;
    let w = &ck.bytes(name, "BF16", &[n, HIDDEN]);
    // The norm weight in bf16, the form the table holds: the model reads the same values.
    let norm_w: Vec<f32> = ck
        .bf16("model.llm.layers.0.attn_norm.weight", &[HIDDEN])
        .iter()
        .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
        .collect();
    let rows = 17;
    let x = make_rows(rows, HIDDEN, 7);
    let rf: Vec<f32> = x.chunks(HIDDEN).map(row_factor).collect();
    let dev = open_mxfp8();
    let mut mm = Mm::new(&dev, w, n, &x, &rf, &norm_w);
    let got = mm.run(rows, 0, norm, 48);
    let weights: Vec<Vec<f64>> = (0..n)
        .map(|c| {
            let row: Vec<f32> = w[c * HIDDEN * 2..(c + 1) * HIDDEN * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect();
            dequantized(&row)
        })
        .collect();
    let mut worst = 0f64;
    for r in 0..rows {
        let input = dequantized(&op_input(&x[r * HIDDEN..(r + 1) * HIDDEN], rf[r], &norm_w, norm));
        for (c, wc) in weights.iter().enumerate() {
            let (mut sum, mut magnitude) = (0f64, 0f64);
            for (a, b) in input.iter().zip(wc) {
                sum += a * b;
                magnitude += (a * b).abs();
            }
            let err = (f64::from(got[r * n + c]) - sum).abs();
            let eps = if magnitude > 0.0 {
                err / (magnitude * f64::from(f32::EPSILON))
            } else {
                err
            };
            worst = worst.max(eps);
            assert!(
                eps <= ACCURACY_BOUND_EPS,
                "{name} norm {norm}: row {r} column {c} is {} and the model {sum}: {eps:.2} eps of the terms, bound {ACCURACY_BOUND_EPS}",
                got[r * n + c]
            );
        }
    }
    eprintln!(
        "cuda_dense_mxfp8_ops: {name} norm {norm}: worst {worst:.2} eps of the terms, bound {ACCURACY_BOUND_EPS}"
    );
    mm.free();
}

#[test]
fn the_mxfp8_matmul_equals_the_host_model_of_both_quantizations() {
    accuracy(false);
}

#[test]
fn the_mxfp8_matmul_with_the_norm_quantizes_the_normed_row() {
    accuracy(true);
}

#[test]
fn the_bits_of_an_mxfp8_row_do_not_depend_on_the_rows_or_the_grid() {
    let Some(ck) = checkpoint("cuda_dense_mxfp8_ops") else {
        return;
    };
    let (name, n) = WEIGHT;
    let w = &ck.bytes(name, "BF16", &[n, HIDDEN]);
    let norm_w = ck.bf16("model.llm.layers.0.attn_norm.weight", &[HIDDEN]);
    let max_rows = 64;
    let x = make_rows(max_rows, HIDDEN, 11);
    let rf: Vec<f32> = x.chunks(HIDDEN).map(row_factor).collect();
    let dev = open_mxfp8();
    let mut mm = Mm::new(&dev, w, n, &x, &rf, &norm_w);
    let reference = mm.run(max_rows, 0, true, 48);
    for rows in [1usize, 8, 9, 16, 17, 33] {
        for row0 in [0usize, max_rows - rows] {
            for grid in GRIDS {
                let got = mm.run(rows, row0, true, grid);
                assert_eq!(
                    bits(&got),
                    bits(&reference[row0 * n..(row0 + rows) * n]),
                    "{name}: {rows} rows from row {row0} at grid {grid} differ from the same rows of a call of {max_rows}"
                );
            }
        }
    }
    mm.free();
}
