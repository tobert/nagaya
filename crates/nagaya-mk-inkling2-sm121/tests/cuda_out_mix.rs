//! GPU gates of `OP_OUT_MIX`: the output matmul `wo`, the short convolution of the
//! attention, the residual and the mix of the MLP input, on real weights of Inkling 2 Mini, against the host forms of the
//! B70 crate (`ops::*`, the order of `Model::layer` in `host/forward.rs`).
//!
//! The layers: 0 (sliding, the first layer of a block, so `r` has no `x`), 5 (full, a layer inside a block), 6 (sliding,
//! the first layer of the second block), 11 (full, with two block planes) and 18 (sliding, the first layer of the fourth
//! block, a stack of 5 rows).
//!
//! `NAGAYA_TEST_CARDS=<pci address> INKLING2_MODEL_DIR=<folder> cargo test -p nagaya-mk-inkling2-sm121 --features cuda
//!  --test cuda_out_mix -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;
mod dense_support;

use common::gpu::{
    CONV_BYTES, GRIDS, ROW_POSITIONS, RowSlot, download, open, open_cache, open_profile, run_with_watchdog, upload,
    upload_row_table,
};
use dense_support::*;
use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::driver::{CUdeviceptr, CudaDevice};
use nagaya_mk_cuda::outmix::{
    self, K, OutMixBuffers, OutMixShape, OutMixTable, WIDTH, out_floats, out_offsets, scratch_floats,
};
use nagaya_mk_cuda::protocol::{FLAG_ROWS, MkTaskTable, OUT_MIX_TABLE_STATE, PROFILE_WORDS, ROW_CONV_OFFSET_ATTN};
use nagaya_mk_cuda::repack::{DenseFormat, repack_bf16, repack_mxfp8_from_bf16};
use nagaya_mk_cuda::ring::{Ring, Task};
use nagaya_mk_inkling2_bmg::host::ops;
use nagaya_mk_inkling2_sm121::rewind::{ring_rows_written, ring_tail, ring_with_state, state_of_ring};
use nagaya_mk_inkling2_sm121::spec::CONV_RING;

/// The weights of one layer that the task reads.
struct Layer {
    wo: Vec<u8>,
    conv: Vec<u8>,
    norm: Vec<f32>,
    query: Vec<f32>,
}

fn load_layer(ck: &Checkpoint, l: usize) -> Layer {
    let name = |n: &str| format!("model.llm.layers.{l}.{n}");
    Layer {
        wo: ck.bytes(&name("attn.wo_ud.weight"), "BF16", &[WIDTH, K]),
        conv: ck.bytes(&name("attn_sconv.weight"), "BF16", &[WIDTH, 1, 4]),
        norm: ck.bf16(&name("mlp_norm.weight"), &[WIDTH]),
        query: ck
            .bytes(&format!("model.llm.attn_res.mlp_queries.{l}"), "F32", &[WIDTH])
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    }
}

/// The case of a layer: its place in the stack.
#[derive(Clone, Copy)]
struct Case {
    layer: usize,
    /// The planes of the stack before `r`.
    planes: usize,
    accumulate: bool,
}

/// The five layers that the gate runs. A layer of index `l` with `l % 6 == 0` starts a block: the input `x` becomes a plane
/// and `r` has no `x`.
const CASES: [Case; 5] = [
    Case {
        layer: 0,
        planes: 1,
        accumulate: false,
    },
    Case {
        layer: 5,
        planes: 1,
        accumulate: true,
    },
    Case {
        layer: 6,
        planes: 2,
        accumulate: false,
    },
    Case {
        layer: 11,
        planes: 2,
        accumulate: true,
    },
    Case {
        layer: 18,
        planes: 4,
        accumulate: false,
    },
];

/// The inputs of a block.
struct Inputs {
    attn: Vec<f32>,
    x: Vec<f32>,
    planes: Vec<Vec<f32>>,
    /// The 3 raw rows before the block, oldest first, and the position of the first row: the op reads them from the
    /// ring rows of the positions `pos0 - 3 .. pos0`.
    state: Vec<f32>,
    pos0: usize,
}

/// The value of the ring rows that hold no state: a wrong read of the ring cannot hide in the bounds.
const RING_FILL: f32 = 1.0e6;

fn make_inputs(case: &Case, rows: usize, seed: u64) -> Inputs {
    let mut rng = Rng::new(seed);
    // The attention output has values of the order of 1, as the gate of a real layer gives.
    let attn: Vec<f32> = (0..rows * K).map(|_| rng.value(1.0)).collect();
    Inputs {
        attn,
        x: make_rows(rows, WIDTH, seed + 1),
        planes: (0..case.planes)
            .map(|p| make_rows(rows, WIDTH, seed + 10 + p as u64))
            .collect(),
        state: (0..3 * WIDTH).map(|_| rng.value(2.0)).collect(),
        // A position that moves with the seed, so that the cases read and write other rows of the ring.
        pos0: (seed as usize * 7) % 37,
    }
}

/// What the device gives for a block.
#[derive(Default, Clone)]
struct Out {
    r: Vec<f32>,
    e: Vec<f32>,
    h: Vec<f32>,
    rf: Vec<f32>,
    /// The 3 raw rows before the end of the last task, oldest first, from the ring, and the whole ring.
    state: Vec<f32>,
    /// The row factor of `r` for each row, and the counters of the scratch after the task (all 0).
    r_rf: Vec<f32>,
    counters: Vec<u32>,
    ring: Vec<f32>,
}

/// The device side of one case.
struct Rig<'d> {
    dev: &'d CudaDevice,
    case: Case,
    max_rows: usize,
    packed: CUdeviceptr,
    attn: CUdeviceptr,
    x: CUdeviceptr,
    r: CUdeviceptr,
    state: CUdeviceptr,
    out: CUdeviceptr,
    r_rf: CUdeviceptr,
    table: CUdeviceptr,
    ring: Ring<'d>,
    shared: u32,
    owned: Vec<CUdeviceptr>,
    /// The task table that the rig built, for a run of the rows form that changes its slot of the state.
    host_table: MkTaskTable,
    dense: DenseFormat,
    /// The position of the first row of the inputs of the last `prepare`, and the end of the last task built.
    pos0: std::cell::Cell<usize>,
    end: std::cell::Cell<usize>,
}

impl<'d> Rig<'d> {
    fn new(dev: &'d CudaDevice, layer: &'d Layer, case: Case, inputs: &Inputs, max_rows: usize, profile: bool) -> Self {
        Self::new_dense(dev, layer, case, inputs, max_rows, profile, DenseFormat::Bf16)
    }

    fn new_dense(
        dev: &'d CudaDevice,
        layer: &'d Layer,
        case: Case,
        inputs: &Inputs,
        max_rows: usize,
        profile: bool,
        dense: DenseFormat,
    ) -> Self {
        let owned = std::cell::RefCell::new(Vec::new());
        let up = |p: CUdeviceptr| {
            owned.borrow_mut().push(p);
            p
        };
        let packed = up(upload(
            dev,
            &match dense {
                DenseFormat::Bf16 => repack_bf16(&layer.wo, &outmix::shape()),
                DenseFormat::Mxfp8 => repack_mxfp8_from_bf16(&layer.wo, &outmix::shape()),
            }
            .unwrap(),
        ));
        let attn = up(dev.alloc_device(max_rows * K * 4).unwrap());
        let x = up(upload(dev, &inputs.x));
        let r = up(dev.alloc_device(max_rows * WIDTH * 4).unwrap());
        let state = up(upload(
            dev,
            &ring_with_state(&inputs.state, WIDTH, inputs.pos0, RING_FILL),
        ));
        let out = up(dev.alloc_device(out_floats(max_rows) * 4).unwrap());
        let r_rf = up(dev.alloc_device(max_rows * 4 + 16).unwrap());
        let planes: Vec<(u64, u64)> = inputs
            .planes
            .iter()
            .map(|p| {
                let rf: Vec<f32> = p.chunks(WIDTH).map(row_factor).collect();
                (up(upload(dev, p)), up(upload(dev, &rf)))
            })
            .collect();
        let table = OutMixTable {
            planes,
            r,
            r_rf,
            conv_weight: up(upload(dev, &layer.conv)),
            conv_state: state,
            norm_weight: up(upload(dev, &layer.norm)),
            out,
            query: up(upload(dev, &layer.query)),
        }
        .table()
        .unwrap();
        let host_table = table;
        let table = up(upload(dev, &[table]));
        let ring = Ring::new(dev, scratch_floats(max_rows), profile).unwrap();
        ring.zero_device().unwrap();
        Self {
            dev,
            case,
            max_rows,
            packed,
            attn,
            x,
            r,
            state,
            out,
            r_rf,
            table,
            ring,
            shared: dev.max_dynamic_shared_bytes().unwrap(),
            owned: owned.into_inner(),
            host_table,
            dense,
            pos0: std::cell::Cell::new(inputs.pos0),
            end: std::cell::Cell::new(inputs.pos0),
        }
    }

    fn task(&self, rows: usize) -> Task {
        self.task_spread(rows, rows >= outmix::SPREAD_MIN_ROWS)
    }

    /// The task with the finisher in the item that arrives last (`spread` false) or in items after the matmul.
    fn task_spread(&self, rows: usize, spread: bool) -> Task {
        self.task_from(rows, spread, 0)
    }

    /// `task_spread` that reads the attention output and `x` from the row `row0` of their buffers, so that its inputs
    /// are not a prefix of another task's. The stack planes stay at row 0 (the table), so only `r` and the conv sums
    /// change, which is enough to tell a finisher that read `r` before the tiles wrote it.
    fn task_from(&self, rows: usize, spread: bool, row0: usize) -> Task {
        self.task_at(rows, spread, row0, self.pos0.get())
    }

    /// `task_from` at the position `pos0` of its first row.
    fn task_at(&self, rows: usize, spread: bool, row0: usize, pos0: usize) -> Task {
        self.end.set(pos0 + rows);
        let shape = OutMixShape::new(rows, self.case.planes + 1, self.case.accumulate, true)
            .unwrap()
            .with_spread(spread)
            .with_pos0(pos0);
        let desc = shape
            .descriptor(&OutMixBuffers {
                attn: self.attn + (row0 * K * 4) as u64,
                packed: self.packed,
                r: self.r,
                x: if self.case.accumulate {
                    self.x + (row0 * WIDTH * 4) as u64
                } else {
                    0
                },
                scratch: self.ring.scratch(),
                table: self.table,
            })
            .unwrap();
        let mut desc = desc;
        desc.item_bytes = outmix::shape().item_bytes_for(self.dense) as u32;
        let mut task = Task::with_items(desc)
            .reads(self.attn + (row0 * K * 4) as u64, rows * K * 4)
            .reads(self.packed, outmix::shape().packed_bytes())
            .writes(self.r, rows * WIDTH * 4)
            .writes(self.out, out_floats(rows) * 4)
            .writes(self.ring.scratch(), scratch_floats(rows) * 4);
        if self.case.accumulate {
            task = task.reads(self.x + (row0 * WIDTH * 4) as u64, rows * WIDTH * 4);
        }
        task
    }

    /// The two tasks of the split form: the block-form matmul of `wo` into the raw sums, then the rest.
    fn tasks_split(&self, rows: usize) -> [Task; 2] {
        self.tasks_split_at(rows, self.pos0.get())
    }

    /// `tasks_split` at the position `pos0` of its first row, which picks the rows of the conv ring, as in `task_at`.
    fn tasks_split_at(&self, rows: usize, pos0: usize) -> [Task; 2] {
        self.end.set(pos0 + rows);
        let shape = OutMixShape::new(rows, self.case.planes + 1, self.case.accumulate, true)
            .unwrap()
            .with_split(true)
            .with_pos0(pos0);
        let buffers = OutMixBuffers {
            attn: self.attn,
            packed: self.packed,
            r: self.r,
            x: if self.case.accumulate { self.x } else { 0 },
            scratch: self.ring.scratch(),
            table: self.table,
        };
        let raw = self.ring.scratch() + 4 * outmix::raw_offset_floats(rows) as u64;
        let matmul = Task::with_items(shape.matmul_descriptor(&buffers).unwrap())
            .reads(self.attn, rows * K * 4)
            .reads(self.packed, outmix::shape().packed_bytes())
            .writes(raw, rows * WIDTH * 4);
        let mut rest = Task::with_items(shape.descriptor(&buffers).unwrap())
            .reads(raw, rows * WIDTH * 4)
            .writes(self.r, rows * WIDTH * 4)
            .writes(self.out, out_floats(rows) * 4)
            .writes(self.ring.scratch(), scratch_floats(rows) * 4);
        if self.case.accumulate {
            rest = rest.reads(self.x, rows * WIDTH * 4);
        }
        [matmul, rest]
    }

    /// One launch of the split form (two tasks in one ring).
    fn run_split(&mut self, inputs: &Inputs, rows: usize, grid: u32) -> Out {
        self.prepare(inputs, rows);
        self.ring.zero_device().unwrap();
        let tasks = self.tasks_split(rows);
        self.ring.set(&tasks);
        run_with_watchdog(&self.ring, grid, 288, self.shared);
        assert!(self.ring.read_scoreboard().is_ok());
        self.collect(rows)
    }

    /// One launch of a block of `rows` rows, with the state and the rows of `inputs`.
    fn run(&mut self, inputs: &Inputs, rows: usize, grid: u32) -> Out {
        let spread = rows >= outmix::SPREAD_MIN_ROWS;
        self.run_spread(inputs, rows, grid, spread)
    }

    /// `run` with the choice of the form of the finisher.
    fn run_spread(&mut self, inputs: &Inputs, rows: usize, grid: u32, spread: bool) -> Out {
        self.prepare(inputs, rows);
        let task = self.task_spread(rows, spread);
        self.ring.set(&[task]);
        run_with_watchdog(&self.ring, grid, 288, self.shared);
        assert!(self.ring.read_scoreboard().is_ok());
        self.collect(rows)
    }

    /// Upload the state and the rows of `inputs`, and zero `r` and the outputs.
    fn prepare(&self, inputs: &Inputs, rows: usize) {
        let dev = self.dev;
        self.pos0.set(inputs.pos0);
        unsafe {
            let ring = ring_with_state(&inputs.state, WIDTH, inputs.pos0, RING_FILL);
            dev.copy_htod(self.state, ring.as_ptr().cast(), ring.len() * 4).unwrap();
            dev.copy_htod(self.attn, inputs.attn.as_ptr().cast(), rows * K * 4)
                .unwrap();
            dev.copy_htod(self.x, inputs.x.as_ptr().cast(), rows * WIDTH * 4)
                .unwrap();
        }
        dev.memset_zero(self.r, self.max_rows * WIDTH * 4).unwrap();
        dev.memset_zero(self.out, out_floats(self.max_rows) * 4).unwrap();
    }

    /// The outputs of the last task, which had `rows` rows.
    fn collect(&self, rows: usize) -> Out {
        let dev = self.dev;
        // The outputs sit at the offsets of `out_offsets(rows)`: `rows` is the count of the launch.
        let all: Vec<f32> = download(dev, self.out, out_floats(rows));
        let (e_at, h_at, rf_at) = out_offsets(rows);
        let ring: Vec<f32> = download(dev, self.state, CONV_RING * WIDTH);
        Out {
            r: download(dev, self.r, rows * WIDTH),
            e: all[e_at..h_at].to_vec(),
            h: all[h_at..rf_at].to_vec(),
            rf: all[rf_at..].to_vec(),
            r_rf: download(dev, self.r_rf, rows),
            counters: download(dev, self.ring.scratch(), 160),
            state: state_of_ring(&ring, WIDTH, self.end.get()),
            ring,
        }
    }

    fn free(self) {
        for p in &self.owned {
            self.dev.free_device(*p).unwrap();
        }
        self.ring.free().unwrap();
    }
}

fn row(v: &[f32], t: usize) -> &[f32] {
    &v[t * WIDTH..(t + 1) * WIDTH]
}

/// The error of `got` against `want`, in epsilons of `f32`, relative to the largest value of each vector of `width`.
fn scaled_error(got: &[f32], want: &[f32], width: usize) -> f64 {
    let mut worst = 0.0f64;
    for (g, w) in got.chunks(width).zip(want.chunks(width)) {
        let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        for (a, b) in g.iter().zip(w) {
            worst = worst.max(f64::from((a - b).abs() / scale) / f64::from(f32::EPSILON));
        }
    }
    worst
}

fn widen_bf16(bytes: &[u8]) -> Vec<f32> {
    widen(bytes)
}

/// The host form of `r` for each row, and the conv state after the block: `wo`, then `ops::short_conv` with the three
/// rows before the row, then the residual with `x`.
fn host_r(layer: &Layer, case: &Case, inputs: &Inputs, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let conv = widen_bf16(&layer.conv);
    let raw: Vec<Vec<f32>> = (0..rows)
        .map(|t| {
            let mut o = vec![0f32; WIDTH];
            ops::matvec_bf16(&layer.wo, &inputs.attn[t * K..(t + 1) * K], &mut o);
            o
        })
        .collect();
    // The row at the index `j` of the block, or of the state when `j` is negative.
    let at = |j: isize| -> Vec<f32> {
        if j >= 0 {
            raw[j as usize].clone()
        } else {
            row(&inputs.state, (3 + j) as usize).to_vec()
        }
    };
    let mut r = Vec::new();
    for (t, raw_t) in raw.iter().enumerate().take(rows) {
        let state: Vec<f32> = (-3..0).flat_map(|d| at(t as isize + d)).collect();
        let mut c = vec![0f32; WIDTH];
        ops::short_conv(&state, raw_t, &conv, &mut c);
        if case.accumulate {
            c.iter_mut().zip(row(&inputs.x, t)).for_each(|(c, x)| *c += x);
        }
        r.extend(c);
    }
    let after: Vec<f32> = (0..3).flat_map(|j| at(rows as isize - 3 + j)).collect();
    (r, after)
}

/// The host form of the whole conv ring after a block of `rows` rows, in the order of its 16 positions: the raw sums of
/// the block, the 3 rows of the state, and the fill of the rows that hold no state.
fn host_tail(layer: &Layer, inputs: &Inputs, rows: usize) -> Vec<f32> {
    (0..CONV_RING as isize)
        .flat_map(|j| {
            let t = rows as isize - CONV_RING as isize + j;
            if t >= 0 {
                let mut o = vec![0f32; WIDTH];
                ops::matvec_bf16(&layer.wo, &inputs.attn[t as usize * K..(t as usize + 1) * K], &mut o);
                o
            } else if t >= -3 {
                row(&inputs.state, (3 + t) as usize).to_vec()
            } else {
                vec![RING_FILL; WIDTH]
            }
        })
        .collect()
}

/// The host form of the mix, its row factor and `h_e`, for each row of `r`.
fn host_mix(layer: &Layer, inputs: &Inputs, r: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut e, mut rf, mut h) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..rows {
        let stack: Vec<&[f32]> = inputs.planes.iter().map(|p| row(p, t)).collect();
        let mut mixed = vec![Vec::new()];
        ops::attention_residual(&stack, row(r, t), &[&layer.query], &mut mixed);
        rf.push(row_factor(&mixed[0]));
        let mut n = vec![0f32; WIDTH];
        ops::rms_norm(&mixed[0], &layer.norm, &mut n);
        e.extend(mixed.pop().unwrap());
        h.extend(n);
    }
    (e, rf, h)
}

/// The bound of the error of `r` against the host, in the unit of `scaled_error`. The matmul rounds as the MMA of the
/// projection does, and the convolution and the residual add a few operations. The gate measured 9.0 at worst, over the five
/// layers at 1 and 16 rows, and the bound is about twice that.
const R_BOUND_EPS: f64 = 16.0;
/// The bound of the mix, `e`, `rf` and `h_e`, against the host form of the same `r`. It has no matmul: the same
/// operations in a fixed order. The gate measured 2.9 at worst.
const MIX_BOUND_EPS: f64 = 8.0;

/// The bound of the matmul alone, as a share of the sum of the absolute terms of a column.
/// The brief gives about 4e-7. The gate measured 3.7e-8 at worst over the five layers at 1 and 16 rows.
const MATMUL_BOUND: f64 = 1e-7;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_outputs_equal_the_host_forms() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    for case in CASES {
        let layer = load_layer(ck, case.layer);
        for (rows, pos0) in [(1usize, 0usize), (1, 14), (16, 2), (16, 4_097), (21, 5)] {
            let inputs = Inputs {
                pos0,
                ..make_inputs(&case, rows, 100 + case.layer as u64)
            };
            let mut rig = Rig::new(&dev, &layer, case, &inputs, rows, false);
            let got = rig.run(&inputs, rows, 48);
            let (r, after) = host_r(&layer, &case, &inputs, rows);
            let label = format!("layer {} ({} planes), {rows} rows at {pos0}", case.layer, case.planes);
            // The op writes the ring rows of its last positions only; the other rows keep their bytes.
            let before = ring_with_state(&inputs.state, WIDTH, pos0, RING_FILL);
            let written = ring_rows_written(pos0, rows);
            for r in (0..CONV_RING).filter(|r| !written.contains(r)) {
                assert_eq!(
                    bits(&got.ring[r * WIDTH..(r + 1) * WIDTH]),
                    bits(&before[r * WIDTH..(r + 1) * WIDTH]),
                    "{label}: ring row {r} is not a row of the block, and it moved"
                );
            }
            assert!(
                got.r.iter().chain(&got.e).chain(&got.h).all(|v| v.is_finite()),
                "{label}: not finite"
            );
            let r_err = scaled_error(&got.r, &r, WIDTH);
            let state_err = scaled_error(&got.state, &after, WIDTH);
            // The whole ring: the raw sums of the last 16 positions, each in the row of its position.
            let tail_err = scaled_error(
                &ring_tail(&got.ring, WIDTH, pos0 + rows),
                &host_tail(&layer, &inputs, rows),
                WIDTH,
            );
            assert!(
                tail_err <= R_BOUND_EPS,
                "{label}: ring error {tail_err} over {R_BOUND_EPS}"
            );
            // The mix of the device `r`: it isolates the finisher from the matmul.
            let (e, rf, h) = host_mix(&layer, &inputs, &got.r, rows);
            let e_err = scaled_error(&got.e, &e, WIDTH);
            let h_err = scaled_error(&got.h, &h, WIDTH);
            let rf_err = scaled_error(&got.rf, &rf, rows);
            eprintln!(
                "cuda_out_mix {label}: r {r_err:.2} state {state_err:.2} e {e_err:.2} h_e {h_err:.2} rf {rf_err:.2} epsilons"
            );
            assert!(r_err <= R_BOUND_EPS, "{label}: r error {r_err} over {R_BOUND_EPS}");
            assert!(
                state_err <= R_BOUND_EPS,
                "{label}: state error {state_err} over {R_BOUND_EPS}"
            );
            for (name, error) in [("e", e_err), ("h_e", h_err), ("rf", rf_err)] {
                assert!(
                    error <= MIX_BOUND_EPS,
                    "{label}: {name} error {error} over {MIX_BOUND_EPS}"
                );
            }
            // The last row of the state is the raw sum `o` of the last row of the block: the matmul alone, with no
            // convolution. Its error against the host is bounded by the share of the sum of the absolute terms.
            let wo = widen_bf16(&layer.wo);
            let last = &inputs.attn[(rows - 1) * K..rows * K];
            let mut worst_share = 0.0f64;
            for (c, got) in row(&got.state, 2).iter().enumerate() {
                let w = &wo[c * K..(c + 1) * K];
                let (mut sum, mut terms) = (0.0f64, 0.0f64);
                for (a, b) in w.iter().zip(last) {
                    sum += f64::from(*a) * f64::from(*b);
                    terms += (f64::from(*a) * f64::from(*b)).abs();
                }
                worst_share = worst_share.max((f64::from(*got) - sum).abs() / terms);
            }
            eprintln!("cuda_out_mix {label}: the matmul error is {worst_share:.2e} of the sum of |terms|");
            assert!(
                worst_share <= MATMUL_BOUND,
                "{label}: matmul error {worst_share} of the sum of |terms|"
            );
            // At one row the last row of the state is the raw sum of that row, so the convolution and the residual
            // have an exact host form from the device values: the bits of `r` must equal it. The bound of `r` does
            // not catch a divisor that is one ulp off.
            if rows == 1 {
                let mut c = vec![0f32; WIDTH];
                ops::short_conv(&inputs.state, row(&got.state, 2), &widen_bf16(&layer.conv), &mut c);
                if case.accumulate {
                    c.iter_mut().zip(&inputs.x).for_each(|(c, x)| *c += x);
                }
                assert_eq!(
                    bits(&got.r),
                    bits(&c),
                    "{label}: r is not the exact convolution of the raw sums"
                );
            }
            // `h_e` is `w * (e * rf)` in f32 with two multiplies, so the host form of the device `e` is exact. This catches a
            // norm weight that is one ulp off, which the bound of the mix does not.
            let w = &layer.norm;
            for t in 0..rows {
                for i in 0..WIDTH {
                    let want = w[i] * (got.e[t * WIDTH + i] * got.rf[t]);
                    assert_eq!(
                        got.h[t * WIDTH + i].to_bits(),
                        want.to_bits(),
                        "{label}: h_e at row {t}, value {i}"
                    );
                }
            }
            // The old rows of the state that stay in the state are exact.
            for j in 0..3usize.saturating_sub(rows) {
                assert_eq!(
                    bits(row(&got.state, j)),
                    bits(row(&inputs.state, j + rows)),
                    "{label}: the old state row {j} moved"
                );
            }
            rig.free();
        }
    }
}

#[test]
fn the_bits_do_not_depend_on_the_rows_or_the_grid() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    for case in [CASES[1], CASES[4]] {
        let layer = load_layer(ck, case.layer);
        let max = 512;
        let inputs = make_inputs(&case, max, 300 + case.layer as u64);
        let mut rig = Rig::new(&dev, &layer, case, &inputs, max, false);
        let full = rig.run(&inputs, max, 48);
        // Row `t` reads only the rows up to `t`: the first `rows` rows of a block of 512 equal a block of `rows`.
        for rows in [1usize, 7, 16, 17, 100] {
            let part = rig.run(&inputs, rows, 48);
            assert_eq!(
                bits(&part.r),
                bits(&full.r[..rows * WIDTH]),
                "layer {}: r of {rows} rows",
                case.layer
            );
            assert_eq!(
                bits(&part.e),
                bits(&full.e[..rows * WIDTH]),
                "layer {}: e of {rows} rows",
                case.layer
            );
            assert_eq!(
                bits(&part.h),
                bits(&full.h[..rows * WIDTH]),
                "layer {}: h_e of {rows} rows",
                case.layer
            );
            assert_eq!(
                bits(&part.rf),
                bits(&full.rf[..rows]),
                "layer {}: rf of {rows} rows",
                case.layer
            );
        }
        for grid in &GRIDS[1..] {
            let part = rig.run(&inputs, max, *grid);
            assert_eq!(bits(&part.r), bits(&full.r), "layer {}: r at grid {grid}", case.layer);
            assert_eq!(bits(&part.e), bits(&full.e), "layer {}: e at grid {grid}", case.layer);
            assert_eq!(bits(&part.h), bits(&full.h), "layer {}: h_e at grid {grid}", case.layer);
            assert_eq!(
                bits(&part.rf),
                bits(&full.rf),
                "layer {}: rf at grid {grid}",
                case.layer
            );
            assert_eq!(
                bits(&part.state),
                bits(&full.state),
                "layer {}: state at grid {grid}",
                case.layer
            );
        }
        eprintln!(
            "cuda_out_mix layer {}: the bits are equal at 1, 7, 16, 17, 100 and 512 rows and at grids {GRIDS:?}",
            case.layer
        );
        rig.free();
    }
}

#[test]
fn the_spread_finisher_has_the_bits_of_the_serial_finisher() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    for case in CASES {
        let layer = load_layer(ck, case.layer);
        let max = 512;
        let inputs = make_inputs(&case, max, 700 + case.layer as u64);
        let mut rig = Rig::new(&dev, &layer, case, &inputs, max, false);
        for rows in [1usize, 2, 3, 4, 5, 7, 16, 17, 100, 512] {
            // The serial form is the finisher of the code before the spread: the item that arrives last runs each row.
            let serial = rig.run_spread(&inputs, rows, 48, false);
            for grid in GRIDS {
                let spread = rig.run_spread(&inputs, rows, grid, true);
                let label = format!("layer {}, {rows} rows, grid {grid}", case.layer);
                assert_eq!(bits(&spread.r), bits(&serial.r), "{label}: r");
                assert_eq!(bits(&spread.e), bits(&serial.e), "{label}: e");
                assert_eq!(bits(&spread.h), bits(&serial.h), "{label}: h_e");
                assert_eq!(bits(&spread.rf), bits(&serial.rf), "{label}: rf");
                assert_eq!(bits(&spread.state), bits(&serial.state), "{label}: state");
            }
        }
        eprintln!(
            "cuda_out_mix layer {}: the spread finisher equals the serial one, bit for bit, at 10 row counts and grids {GRIDS:?}",
            case.layer
        );
        rig.free();
    }
}

fn assert_same(label: &str, got: &Out, want: &Out) {
    assert_eq!(bits(&got.r), bits(&want.r), "{label}: r");
    assert_eq!(bits(&got.e), bits(&want.e), "{label}: e");
    assert_eq!(bits(&got.h), bits(&want.h), "{label}: h_e");
    assert_eq!(bits(&got.rf), bits(&want.rf), "{label}: rf");
    assert_eq!(bits(&got.state), bits(&want.state), "{label}: state");
}

#[test]
fn the_split_form_has_the_bits_of_the_fused_op() {
    // The raw sums come from the block-form matmul, so they must keep the bits of the decode form, and r, e, h_e, rf and
    // the state must equal the fused op for every row, at each grid, at the row counts of the decode and of the block form.
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    for case in CASES {
        let layer = load_layer(ck, case.layer);
        let max = 512;
        let inputs = make_inputs(&case, max, 1300 + case.layer as u64);
        let mut rig = Rig::new(&dev, &layer, case, &inputs, max, false);
        for rows in [1usize, 2, 7, 16, 17, 33, 64, 65, 100, 129, 512] {
            let fused = rig.run_spread(&inputs, rows, 48, true);
            for grid in GRIDS {
                let split = rig.run_split(&inputs, rows, grid);
                assert_same(
                    &format!("layer {}, {rows} rows, grid {grid}", case.layer),
                    &split,
                    &fused,
                );
            }
        }
        eprintln!(
            "cuda_out_mix layer {}: the split form equals the fused op, bit for bit, at 11 row counts and grids {GRIDS:?}",
            case.layer
        );
        rig.free();
    }
}

#[test]
fn a_task_that_follows_another_reuses_the_counters_and_keeps_the_bits() {
    // The counters of the tiles and of the finisher items start at 0 and the op sets them back. The second task of a
    // ring reuses them. Its rows must equal the rows of the same task launched alone, after a zeroed scratch, with the
    // conv state that the first task left. The row counts differ, so the second task has other finisher items.
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    let case = CASES[1];
    let layer = load_layer(ck, case.layer);
    // The second task reads the rows 100 to 116 of the buffers: not a prefix of the first task's rows.
    let (first, second, row0) = (512usize, 17usize, 100usize);
    let inputs = make_inputs(&case, first, 900);
    let mut rig = Rig::new(&dev, &layer, case, &inputs, first, false);
    for grid in GRIDS {
        // Alone: two launches, the scratch zeroed before each.
        rig.prepare(&inputs, first);
        rig.ring.zero_device().unwrap();
        rig.ring.set(&[rig.task(first)]);
        run_with_watchdog(&rig.ring, grid, 288, rig.shared);
        rig.ring.zero_device().unwrap();
        rig.ring.set(&[rig.task_at(second, true, row0, inputs.pos0 + first)]);
        run_with_watchdog(&rig.ring, grid, 288, rig.shared);
        let alone = rig.collect(second);
        // Together: one ring of two tasks.
        rig.prepare(&inputs, first);
        rig.ring.zero_device().unwrap();
        let list = [rig.task(first), rig.task_at(second, true, row0, inputs.pos0 + first)];
        rig.ring.set(&list);
        run_with_watchdog(&rig.ring, grid, 288, rig.shared);
        assert!(rig.ring.read_scoreboard().is_ok());
        let together = rig.collect(second);
        assert_same(&format!("{first} then {second} rows, grid {grid}"), &together, &alone);
        let counters: Vec<u32> = download(&dev, rig.ring.scratch(), outmix::COUNTERS);
        assert!(
            counters.iter().all(|c| *c == 0),
            "grid {grid}: a counter is not 0 after two tasks: {counters:?}"
        );
    }
    eprintln!("cuda_out_mix: the second task of a ring equals the task alone, bit for bit, at grids {GRIDS:?}");
    rig.free();
}

#[test]
fn the_split_form_of_a_task_that_follows_another_reuses_the_counters_and_keeps_the_bits() {
    // The split form has the counters of the finisher items (words 144 and 145) and the raw sums of its matmul task.
    // A ring of two split tasks of 512 and 37 rows, with no zeroing between them, must give the second task the bits of
    // the same task launched alone after a zeroed scratch, with the conv state that the first left. The second task reads
    // the rows 100 to 136 of the buffers, which are not a prefix of the first's, so a task that read stale raw sums or
    // counters would show. The counters are 0 after, at every grid.
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    let case = CASES[1];
    let layer = load_layer(ck, case.layer);
    let (first, second, row0) = (512usize, 37usize, 100usize);
    let inputs = make_inputs(&case, first, 1500);
    let mut rig = Rig::new(&dev, &layer, case, &inputs, first, false);
    // The second task of the split form reads `attn` and `x` from the row `row0`.
    let second_tasks = |rig: &Rig| -> [Task; 2] {
        // It runs where the first task ended, so it reads the conv rows that the first wrote.
        let mut tasks = rig.tasks_split_at(second, inputs.pos0 + first);
        let shift = |t: &mut Task, bytes_attn: u64, bytes_x: u64, matmul: bool| {
            if matmul {
                t.desc.a += bytes_attn;
            } else if t.desc.e != 0 {
                t.desc.e += bytes_x;
            }
        };
        let (a, b) = tasks.split_at_mut(1);
        shift(&mut a[0], (row0 * K * 4) as u64, 0, true);
        shift(&mut b[0], 0, (row0 * WIDTH * 4) as u64, false);
        tasks
    };
    for grid in GRIDS {
        // Alone: two launches of one split task each, the scratch zeroed before each.
        rig.prepare(&inputs, first);
        rig.ring.zero_device().unwrap();
        rig.ring.set(&rig.tasks_split(first));
        run_with_watchdog(&rig.ring, grid, 288, rig.shared);
        rig.ring.zero_device().unwrap();
        rig.ring.set(&second_tasks(&rig));
        run_with_watchdog(&rig.ring, grid, 288, rig.shared);
        let alone = rig.collect(second);
        // Together: one ring of four tasks.
        rig.prepare(&inputs, first);
        rig.ring.zero_device().unwrap();
        let [m1, r1] = rig.tasks_split(first);
        let [m2, r2] = second_tasks(&rig);
        rig.ring.set(&[m1, r1, m2, r2]);
        run_with_watchdog(&rig.ring, grid, 288, rig.shared);
        assert!(rig.ring.read_scoreboard().is_ok());
        let together = rig.collect(second);
        assert_same(
            &format!("split {first} then {second} rows, grid {grid}"),
            &together,
            &alone,
        );
        let counters: Vec<u32> = download(&dev, rig.ring.scratch(), outmix::COUNTERS);
        assert!(
            counters.iter().all(|c| *c == 0),
            "grid {grid}: a counter is not 0 after the split tasks: {counters:?}"
        );
    }
    eprintln!("cuda_out_mix: the second split task of a ring equals the task alone at grids {GRIDS:?}");
    rig.free();
}

#[test]
fn finisher_items_that_spin_while_other_tasks_run_keep_the_bits() {
    // One ring of two independent OUT_MIX tasks of two layers (their own buffers and scratch). A block that ends the
    // matmul items of the first task goes on to the second while other blocks run or spin on the finisher items of the
    // first. Each task must equal the serial form of the same task.
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    let (ca, cb) = (CASES[1], CASES[4]);
    let (la, lb) = (load_layer(ck, ca.layer), load_layer(ck, cb.layer));
    let (ra, rb) = (512usize, 100usize);
    let (ia, ib) = (make_inputs(&ca, ra, 1100), make_inputs(&cb, rb, 1200));
    let mut a = Rig::new(&dev, &la, ca, &ia, ra, false);
    let mut b = Rig::new(&dev, &lb, cb, &ib, rb, false);
    let want_a = a.run_spread(&ia, ra, 48, false);
    let want_b = b.run_spread(&ib, rb, 48, false);
    for grid in GRIDS {
        a.prepare(&ia, ra);
        b.prepare(&ib, rb);
        a.ring.zero_device().unwrap();
        let list = [a.task_spread(ra, true), b.task_spread(rb, true)];
        a.ring.set(&list);
        run_with_watchdog(&a.ring, grid, 288, a.shared);
        assert!(a.ring.read_scoreboard().is_ok());
        assert_same(&format!("task A, grid {grid}"), &a.collect(ra), &want_a);
        assert_same(&format!("task B, grid {grid}"), &b.collect(rb), &want_b);
    }
    eprintln!("cuda_out_mix: two tasks in one ring equal their serial forms at grids {GRIDS:?}");
    a.free();
    b.free();
}

/// The rows `from..to` of a block, with the conv state `state`.
fn slice_inputs(all: &Inputs, from: usize, to: usize, state: Vec<f32>) -> Inputs {
    let pos0 = all.pos0 + from;
    let cut = |v: &[f32], width: usize| v[from * width..to * width].to_vec();
    Inputs {
        attn: cut(&all.attn, K),
        x: cut(&all.x, WIDTH),
        planes: all.planes.iter().map(|p| cut(p, WIDTH)).collect(),
        state,
        pos0,
    }
}

#[test]
fn the_conv_state_carries_from_one_block_to_the_next() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open();
    for case in [CASES[1], CASES[4]] {
        let layer = load_layer(ck, case.layer);
        for (first, second) in [(5usize, 11usize), (1, 16), (2, 30), (17, 1)] {
            let total = first + second;
            let all = make_inputs(&case, total, 500 + case.layer as u64);
            let mut joined = Rig::new(&dev, &layer, case, &all, total, false);
            let whole = joined.run(&all, total, 48);
            let one = slice_inputs(&all, 0, first, all.state.clone());
            let mut rig_one = Rig::new(&dev, &layer, case, &one, first, false);
            let got_one = rig_one.run(&one, first, 48);
            // The state after block 1 is the state before block 2.
            let two = slice_inputs(&all, first, total, got_one.state.clone());
            let mut rig_two = Rig::new(&dev, &layer, case, &two, second, false);
            let got_two = rig_two.run(&two, second, 48);
            let label = format!("layer {}, blocks of {first} and {second} rows", case.layer);
            assert_eq!(
                bits(&got_one.r),
                bits(&whole.r[..first * WIDTH]),
                "{label}: r of block 1"
            );
            assert_eq!(
                bits(&got_two.r),
                bits(&whole.r[first * WIDTH..]),
                "{label}: r of block 2"
            );
            assert_eq!(
                bits(&got_two.e),
                bits(&whole.e[first * WIDTH..]),
                "{label}: e of block 2"
            );
            assert_eq!(
                bits(&got_two.h),
                bits(&whole.h[first * WIDTH..]),
                "{label}: h_e of block 2"
            );
            assert_eq!(bits(&got_two.rf), bits(&whole.rf[first..]), "{label}: rf of block 2");
            assert_eq!(
                bits(&got_two.state),
                bits(&whole.state),
                "{label}: the state after block 2"
            );
            eprintln!("cuda_out_mix {label}: the two blocks equal the joined block, bit for bit");
            joined.free();
            rig_one.free();
            rig_two.free();
        }
    }
}

/// The task at one row must read `wo` at this share of the peak (the brief of the lane).
const OUT_MIX_GATE: f64 = 0.80;
/// The time of the design for the task at one row, in microseconds (`wo`: 14.16 MB).
const DESIGN_US: f64 = 61.0;

fn median(mut values: Vec<u64>) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Nanoseconds from the first block that passes the wait of ring task `task` to the last block that ends it.
fn task_ns(profile: &[u64], blocks: usize, task: usize) -> u64 {
    let slots = &profile[task * blocks * PROFILE_WORDS..(task + 1) * blocks * PROFILE_WORDS];
    let begin = slots.chunks(PROFILE_WORDS).map(|s| s[1]).min().unwrap();
    let end = slots.chunks(PROFILE_WORDS).map(|s| s[2]).max().unwrap();
    end - begin
}

/// Report: the phases of a tile item at 1, 16 and 512 rows, from the clocks of the profile build (words 150 to 159 of the
/// scratch, `kernels/ops_out_mix.cuh`). One task for each launch, the scratch zeroed before it, the median of 5 launches.
/// A phase is shown as the sum of its ns over the items, divided by the blocks: the time that each block spends in it.
#[test]
fn the_tile_phase_split() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open_profile();
    let blocks = dev.sm_count() as usize;
    let case = CASES[1];
    let layer = load_layer(ck, case.layer);
    for rows in [1usize, 16, 512] {
        let inputs = make_inputs(&case, rows, 400);
        let mut rig = Rig::new(&dev, &layer, case, &inputs, rows, true);
        rig.prepare(&inputs, rows);
        let mut runs: Vec<[f64; 9]> = Vec::new();
        for _ in 0..5 {
            rig.ring.zero_device().unwrap();
            rig.ring.set(&[rig.task(rows)]);
            run_with_watchdog(&rig.ring, blocks as u32, 288, rig.shared);
            let profile = rig.ring.read_profile().unwrap();
            let slots = &profile[rig.ring.ring_index(0) * blocks * PROFILE_WORDS..][..blocks * PROFILE_WORDS];
            let begin = slots.chunks(PROFILE_WORDS).map(|s| s[1]).min().unwrap();
            let end = slots.chunks(PROFILE_WORDS).map(|s| s[2]).max().unwrap();
            let w: Vec<u32> = download(&dev, rig.ring.scratch() + 146 * 4, 14);
            let big = |lo: usize| u64::from(w[lo]) | (u64::from(w[lo + 1]) << 32);
            // The words 156/157 hold the complement of the first start, and 158/159 the last end, of a tile item.
            let (first_start, last_end) = (!big(156 - 146), big(158 - 146));
            let per_block = |ns: u32| f64::from(ns) / blocks as f64 / 1e3;
            runs.push([
                (end - begin) as f64 / 1e3,                // 0 the op, from the first wait that ended
                (last_end - first_start) as f64 / 1e3,     // 1 the tile phase, first start to last end
                end.saturating_sub(last_end) as f64 / 1e3, // 2 the tail after the last tile item
                per_block(w[150 - 146]),                   // 3 matmul partials
                per_block(w[152 - 146]),                   // 4 arrival and merge of the slices
                per_block(w[153 - 146]),                   // 5 convolution and residual
                per_block(w[154 - 146]),                   // 6 state
                per_block(w[146 - 146]),                   // 7 spin of the finisher items
                f64::from(w[151 - 146]),                   // 8 items counted
            ]);
        }
        let med = |i: usize| {
            let mut v: Vec<f64> = runs.iter().map(|r| r[i]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let wo = outmix::shape().packed_bytes() as f64;
        let partial_bytes = (outmix::shape().items() * rows * 16 * 4) as f64;
        eprintln!(
            "cuda_out_mix tile: {rows:>3} rows: op {:>8.1} us = tile phase {:>8.1} + tail {:>7.1}; per block: partials {:>8.1} us ({:.1} GB/s of wo {:.1} MB), merge {:>7.1} us ({:.1} MB of partials in and out), conv+residual {:>7.1} us, state {:>5.1} us; finisher spin {:>7.1} us per block; {} tile items",
            med(0),
            med(1),
            med(2),
            med(3),
            wo / (med(3) * 1e3),
            wo / 1e6,
            med(4),
            partial_bytes / 1e6,
            med(5),
            med(6),
            med(7),
            med(8)
        );
        rig.free();
    }
}

#[test]
fn the_speed_of_the_task() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    let dev = open_profile();
    let blocks = dev.sm_count() as usize;
    let mut worst_at_one = f64::MAX;
    for case in [CASES[0], CASES[1]] {
        let layer = load_layer(ck, case.layer);
        let bytes = outmix::shape().packed_bytes();
        for rows in [1usize, 8, 16, 17, 20, 24, 28, 32, 33, 64, 512] {
            let inputs = make_inputs(&case, rows, 400);
            let mut rig = Rig::new(&dev, &layer, case, &inputs, rows, true);
            let tasks = 6;
            // Both forms of the finisher, for the choice of `SPREAD_MIN_ROWS`.
            for spread in [false, true] {
                let list: Vec<Task> = (0..tasks).map(|_| rig.task_spread(rows, spread)).collect();
                rig.ring.set(&list);
                run_with_watchdog(&rig.ring, blocks as u32, 288, rig.shared);
                let profile = rig.ring.read_profile().unwrap();
                let spans: Vec<u64> = (1..tasks)
                    .map(|t| task_ns(&profile, blocks, rig.ring.ring_index(t)))
                    .collect();
                eprintln!(
                    "cuda_out_mix finisher: layer {} {rows:>3} rows, finisher rows {}, {}: {:>8.1} us (best {:>8.1} us)",
                    case.layer,
                    outmix::FINISH_ROWS,
                    if spread { "spread" } else { "serial" },
                    median(spans.clone()) as f64 / 1e3,
                    *spans.iter().min().unwrap() as f64 / 1e3
                );
                if spread {
                    // The profile build counts the spin of the finisher items in the words 146 to 148 of the scratch:
                    // the sum of ns, the count of items and the longest spin, over the 6 tasks.
                    let spin: Vec<u32> = download(&dev, rig.ring.scratch() + 146 * 4, 3);
                    assert_eq!(
                        u64::from(spin[1]),
                        tasks as u64 * outmix::finisher_items(rows) as u64,
                        "{rows} rows: every finisher item of every task must have counted its spin"
                    );
                    let items = u64::from(spin[1]).max(1);
                    eprintln!(
                        "cuda_out_mix spin: layer {} {rows:>3} rows, finisher rows {}: {} finisher items in 6 tasks, mean spin {:.1} us, longest {:.1} us",
                        case.layer,
                        outmix::FINISH_ROWS,
                        spin[1],
                        f64::from(spin[0]) / items as f64 / 1e3,
                        f64::from(spin[2]) / 1e3
                    );
                }
            }
            // The split form (two tasks): from the first wait that ended in the matmul to the last end of the rest.
            {
                let list: Vec<Task> = (0..tasks).flat_map(|_| rig.tasks_split(rows)).collect();
                rig.ring.set(&list);
                run_with_watchdog(&rig.ring, blocks as u32, 288, rig.shared);
                let profile = rig.ring.read_profile().unwrap();
                let slots = |t: usize| {
                    let at = rig.ring.ring_index(t);
                    &profile[at * blocks * PROFILE_WORDS..(at + 1) * blocks * PROFILE_WORDS]
                };
                let spans: Vec<u64> = (1..tasks)
                    .map(|t| {
                        let begin = slots(2 * t).chunks(PROFILE_WORDS).map(|s| s[1]).min().unwrap();
                        let end = slots(2 * t + 1).chunks(PROFILE_WORDS).map(|s| s[2]).max().unwrap();
                        end - begin
                    })
                    .collect();
                eprintln!(
                    "cuda_out_mix finisher: layer {} {rows:>3} rows, finisher rows {}, split: {:>8.1} us (best {:>8.1} us)",
                    case.layer,
                    outmix::FINISH_ROWS,
                    median(spans.clone()) as f64 / 1e3,
                    *spans.iter().min().unwrap() as f64 / 1e3
                );
            }
            let list: Vec<Task> = (0..tasks).map(|_| rig.task(rows)).collect();
            rig.ring.set(&list);
            run_with_watchdog(&rig.ring, blocks as u32, 288, rig.shared);
            let profile = rig.ring.read_profile().unwrap();
            let spans: Vec<u64> = (1..tasks)
                .map(|t| task_ns(&profile, blocks, rig.ring.ring_index(t)))
                .collect();
            let (typical, best) = (median(spans.clone()), *spans.iter().min().unwrap());
            let gbps = bytes as f64 / typical as f64;
            eprintln!(
                "cuda_out_mix speed: layer {} {rows:>3} rows: {:>8.1} us (best {:>8.1} us), wo {:.2} MB, {:.1} GB/s ({:.1}% of {PEAK_GBPS}); design {DESIGN_US} us at one row",
                case.layer,
                typical as f64 / 1e3,
                best as f64 / 1e3,
                bytes as f64 / 1e6,
                gbps,
                gbps / PEAK_GBPS * 100.0
            );
            if rows == 1 {
                worst_at_one = worst_at_one.min(gbps);
            }
            rig.free();
        }
    }
    assert!(
        worst_at_one >= OUT_MIX_GATE * PEAK_GBPS,
        "OUT_MIX at one row reads {worst_at_one:.1} GB/s, under {:.0}% of {PEAK_GBPS} GB/s",
        OUT_MIX_GATE * 100.0
    );
}

// ---------------------------------------------------------------------------------------------------------------
// The rows form (`FLAG_ROWS`): 1 to 8 rows, each one token of its own context, with its own conv state 2. Each row must have
// the bits of the same token as a block of one row alone on its own slot.

impl Rig<'_> {
    /// One launch of the rows form: row `r` has the conv buffer of `slots[r]` at the position `positions[r]`. The rig reads
    /// its inputs `inputs` (one row for each slot).
    fn run_rows(&mut self, inputs: &Inputs, slots: &[RowSlot], positions: &[u32], grid: u32) -> Out {
        let rows = slots.len();
        self.prepare(inputs, rows);
        let (row_table, positions_ptr) = upload_row_table(self.dev, positions, slots);
        let mut table = self.host_table;
        table.ptr[OUT_MIX_TABLE_STATE] = row_table;
        let table_ptr = upload(self.dev, &[table]);
        let mut task = self.task_spread(rows, false);
        task.desc.d = table_ptr;
        task.desc.flags |= FLAG_ROWS;
        self.ring.set(&[task]);
        run_with_watchdog(&self.ring, grid, 288, self.shared);
        assert!(self.ring.read_scoreboard().is_ok());
        let out = self.collect(rows);
        for p in [row_table, positions_ptr, table_ptr] {
            self.dev.free_device(p).unwrap();
        }
        out
    }
}

/// The rows `r` of every input of `inputs`, with the conv state `state`.
fn lone_inputs(all: &Inputs, r: usize, state: Vec<f32>) -> Inputs {
    slice_inputs(all, r, r + 1, state)
}

fn rows_gate(dev: &CudaDevice, ck: &Checkpoint, dense: DenseFormat, cases: &[Case]) {
    for case in cases {
        let layer = load_layer(ck, case.layer);
        for n in [1usize, 2, 3, 8] {
            let inputs = make_inputs(case, n, 1_700 + case.layer as u64 + n as u64);
            // The conv buffer of each slot has random values in all 4 streams, so that a row that reads the wrong stream or the
            // wrong slot shows.
            let conv_of = |r: usize| -> Vec<f32> {
                let mut rng = Rng::new(8_000 + 17 * r as u64 + case.layer as u64);
                (0..CONV_BYTES / 4).map(|_| rng.value(2.0)).collect()
            };
            // The conv ring 2 of the slot of row `r`, and the position of the row: the lone block of the row reads the 3 ring
            // rows before its position, and the rows form must read the same rows of the slot's ring.
            let at = ROW_CONV_OFFSET_ATTN / 4;
            let ring_floats = CONV_RING * WIDTH;
            let lone: Vec<Out> = (0..n)
                .map(|r| {
                    let ring = &conv_of(r)[at..at + ring_floats];
                    let li = Inputs {
                        pos0: ROW_POSITIONS[r],
                        ..lone_inputs(&inputs, r, state_of_ring(ring, WIDTH, ROW_POSITIONS[r]))
                    };
                    let mut rig = Rig::new_dense(dev, &layer, *case, &li, 1, false, dense);
                    let out = rig.run(&li, 1, 48);
                    rig.free();
                    out
                })
                .collect();
            let positions: Vec<u32> = ROW_POSITIONS[..n].iter().map(|p| *p as u32).collect();
            let mut rig = Rig::new_dense(dev, &layer, *case, &inputs, n, false, dense);
            for grid in GRIDS {
                let slots: Vec<RowSlot> = (0..n)
                    .map(|r| RowSlot {
                        conv: upload(dev, &conv_of(r)),
                        k_plane: 0,
                        v_plane: 0,
                        plane_rows: 0,
                    })
                    .collect();
                let got = rig.run_rows(&inputs, &slots, &positions, grid);
                for r in 0..n {
                    let label = format!(
                        "layer {}, {n} rows, row {r} at {}, grid {grid}, {dense:?}",
                        case.layer, ROW_POSITIONS[r]
                    );
                    assert_eq!(bits(row(&got.r, r)), bits(&lone[r].r), "{label}: r");
                    assert_eq!(bits(row(&got.e, r)), bits(&lone[r].e), "{label}: e");
                    assert_eq!(bits(row(&got.h, r)), bits(&lone[r].h), "{label}: h_e");
                    assert_eq!(bits(&got.rf[r..r + 1]), bits(&lone[r].rf), "{label}: rf");
                    assert_eq!(
                        bits(&got.r_rf[r..r + 1]),
                        bits(&lone[r].r_rf),
                        "{label}: the row factor of r"
                    );
                    assert!(
                        got.counters.iter().all(|c| *c == 0),
                        "{label}: a counter is not back at 0"
                    );
                    assert!(
                        lone[r].counters.iter().all(|c| *c == 0),
                        "{label}: a counter of the lone run is not back at 0"
                    );
                    // The row writes its raw row into the ring row of its position, with the bits of the lone block, and
                    // leaves every other value of the conv buffer as it was.
                    let conv: Vec<f32> = download(dev, slots[r].conv, CONV_BYTES / 4);
                    let mut want = conv_of(r);
                    let written = ROW_POSITIONS[r] % CONV_RING;
                    want[at + written * WIDTH..at + (written + 1) * WIDTH]
                        .copy_from_slice(&lone[r].ring[written * WIDTH..(written + 1) * WIDTH]);
                    assert_eq!(
                        bits(&conv),
                        bits(&want),
                        "{label}: the conv buffer (ring row {written} of the state 2, the rest unchanged)"
                    );
                }
                for s in &slots {
                    dev.free_device(s.conv).unwrap();
                }
            }
            eprintln!(
                "cuda_out_mix rows: layer {} {dense:?}: {n} rows equal {n} blocks of one row at grids {GRIDS:?}",
                case.layer
            );
            rig.free();
        }
    }
}

#[test]
fn the_rows_form_equals_blocks_of_one_row_in_each_cubin() {
    let Some(ck) = checkpoint("cuda_out_mix") else { return };
    rows_gate(&open(), ck, DenseFormat::Bf16, &CASES);
    for format in [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3] {
        rows_gate(&open_cache(format), ck, DenseFormat::Bf16, &CASES[..2]);
        let dev = CudaDevice::open_by_pci(
            &nagaya_mk_cuda::test_cards::card(),
            format.cubin_for(DenseFormat::Mxfp8),
        )
        .expect("open the GPU with the MXFP8 dense cubin");
        rows_gate(&dev, ck, DenseFormat::Mxfp8, &CASES[..3]);
    }
}
