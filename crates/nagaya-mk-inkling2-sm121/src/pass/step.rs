//! A pass of the model on the device: the embedding, the runs, the output residual and the head (`cuda` feature).
//!
//! One launch of one ring runs the whole pass: 1 + the tasks of the runs + 2 tasks (+ 5 copies with taps). The DOWN op of each run writes the
//! row factors of the row that it wrote, so no task waits for the host. The waits come from the ranges that each task
//! declares (`nagaya_mk_cuda::graph`).
//!
//! One thread owns a pass. A pass holds several slots. A call names its slot, its count of cycles and the rows that give
//! logits, or it is a batch of decode rows (`Pass::run_batch`): one token on each of several slots. A launch that fails
//! poisons the slots of the call, and the pass refuses the next call on such a slot until the slot is cleared. A call
//! allocates no device memory: the arena, the scratch, the slots and the region of the taps exist from the open. It does
//! allocate on the host: the bytes of the ids, the logits it returns, and the tags of a list it activates; `tap_rows`
//! returns host vectors of the rows it reads.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use nagaya_mk_cuda::attn::{AttnShape, CacheFormat};
use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::ring::{Ring, RingList, Task};

use nagaya_mk_cuda::protocol::RowEntry;

use super::arena::Arena;
use super::batch::{MAX_BATCH_ROWS, row_attn_shape, row_table, slot_order};
use super::desc::{self, MixTable};
use super::dev::Dev;
use super::layout::{
    Buf, LOGIT_COLUMNS, MAX_CYCLES, RunPlan, ScratchKind, ScratchLayout, TaskKind, check_tap_sources, runs,
};
use super::run::{BLOCK_FORM_ROWS_ABOVE, BLOCK_KERNEL_ROWS_ABOVE, BatchRun, RunEnv, StepShape, TableSet, run_tasks};
use super::slot::Slot;
use super::weights::DeviceWeights;
use crate::spec::{
    CYCLE_LAYERS, CYCLE_START, HIDDEN, LOGITS, MAX_LOGIT_ROWS, TapCall, check_tap_read, tap_bytes, tap_plane_offset,
    tap_rf_offset,
};

/// The tables that a pass can hold: the embedding, 12 for each run of 5 cycles at most, and the output residual and head.
/// A batch of 8 rows at 5 cycles holds 1,418: one more ATTN table for each row after the first, and a table of rows of
/// 3 tables in each run.
const TABLES: usize = 2048;

// A batch never reaches a block form: each op of a batch runs in the form that a row of a pass alone runs in.
const _: () = assert!(
    MAX_BATCH_ROWS <= BLOCK_FORM_ROWS_ABOVE
        && MAX_BATCH_ROWS <= BLOCK_KERNEL_ROWS_ABOVE
        && MAX_BATCH_ROWS < nagaya_mk_cuda::outmix::SPLIT_MIN_ROWS
);

/// The time of a launch.
#[derive(Clone, Debug)]
pub struct Launch {
    pub what: String,
    pub wall: Duration,
}

/// What the pass knows of a task: its kind, its run, and the bytes of weights that it reads for one row.
#[derive(Clone, Debug)]
pub struct OpTag {
    pub name: &'static str,
    pub run: Option<usize>,
    pub layer: Option<usize>,
    /// The bytes of weights that the task reads for a call of 1 row. The cache of the attention is not counted.
    pub weight_bytes: usize,
}

/// The time of one task in the last call that the pass profiled: from the first wait that ended to the last end of an item.
#[derive(Clone, Debug)]
pub struct OpSpan {
    pub tag: OpTag,
    pub items: u32,
    pub ns: u64,
}

/// The times of the blocks of one task: `[t_start, t_after_wait, t_end]` in nanoseconds of the device timer, for each block.
#[derive(Clone, Debug)]
pub struct TaskTimes {
    pub tag: OpTag,
    pub items: u32,
    pub blocks: Vec<[u64; 3]>,
}

fn kind_name(kind: TaskKind) -> &'static str {
    match kind {
        TaskKind::Mix => "MIX",
        TaskKind::GateDown3 => "GATE_DOWN",
        TaskKind::GateUp3 => "GATE_UP",
        TaskKind::Proj => "PROJ",
        TaskKind::Attn => "ATTN",
        TaskKind::OutMatmul => "OUT_MATMUL",
        TaskKind::OutMix => "OUT_MIX",
        TaskKind::GateDownE => "GATE_DOWN_e",
        TaskKind::GateUpE => "GATE_UP_e",
        TaskKind::Quant => "QUANT",
        TaskKind::Route => "ROUTE",
        TaskKind::Up => "UP",
        TaskKind::Down => "DOWN",
    }
}

/// The bytes of weights that a task reads for a call of 1 row (8 experts, each read once).
fn weight_bytes(kind: TaskKind, plan: &RunPlan, rows: usize) -> usize {
    let nvfp4 = super::weights::expert_format(plan.layer) == nagaya_mk_cuda::experts::ExpertFormat::Nvfp4;
    // The bytes of one expert of 2,304 rows and `k` values: the codes and the scales.
    let expert = |k: usize| {
        let (codes, scales) = if nvfp4 { (k / 2, k / 16) } else { (k, k / 32) };
        HIDDEN * (codes + scales)
    };
    match kind {
        TaskKind::Mix | TaskKind::Attn | TaskKind::Quant => 0,
        TaskKind::OutMatmul => HIDDEN * 3072 * 2,
        TaskKind::GateDown3 => 3 * 64 * 2 * HIDDEN * 2,
        TaskKind::GateUp3 => 3 * 2 * HIDDEN * 64 * 2,
        TaskKind::GateDownE => 64 * 2 * HIDDEN * 2,
        TaskKind::GateUpE => 2 * HIDDEN * 64 * 2,
        TaskKind::Proj => super::desc::proj_layout(plan.full).rows() * HIDDEN * 2,
        // The split form of a big block has its matmul in `OutMatmul`: this task reads no weights.
        TaskKind::OutMix if rows >= nagaya_mk_cuda::outmix::SPLIT_MIN_ROWS => 0,
        TaskKind::OutMix => HIDDEN * 3072 * 2,
        TaskKind::Route => 128 * HIDDEN * 2,
        TaskKind::Up => 8 * expert(HIDDEN),
        TaskKind::Down => 8 * expert(crate::spec::INTERMEDIATE),
    }
}

/// An `OP_COPY` task: `items` items of `n` floats from `from` to `to`.
fn copy_desc(to: u64, from: u64, items: usize, n: usize) -> nagaya_mk_cuda::protocol::MkTaskDescriptor {
    nagaya_mk_cuda::protocol::MkTaskDescriptor {
        opcode: nagaya_mk_cuda::protocol::OP_COPY,
        items: items as u32,
        a: to,
        b: from,
        n: n as u32,
        ..Default::default()
    }
}

/// The lists that the pass keeps. A list holds a few hundred tasks, so the bound costs little host memory. A call that
/// needs a list that the bound dropped builds it again.
pub const MAX_BUILT: usize = 64;

/// What makes two calls share a ring: the arena and the tasks differ only in the fields that [`Pass::patch`] sets.
/// The tasks hold the addresses of the planes of their slots, so the slots are part of the key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ShapeKey {
    /// The slot of a block, or the slots of the rows of a batch in the order of the rows. The other entries are 0.
    slots: [usize; MAX_BATCH_ROWS],
    /// A batch of decode rows: the rows form of the ops that hold the state of a slot, and one ATTN task for each row.
    batch: bool,
    /// A verify block of 2 to `MAX_BATCH_ROWS` rows on one slot (`Pass::run_verify`): the ops of a block, and one ATTN task
    /// of 1 row for each row. A verify block of 1 row is a plain call, with this false.
    decode_order: bool,
    rows: usize,
    cycles: usize,
    /// The first row that gives logits, and the count of rows from there (0 for no logits).
    logit_first: usize,
    logit_span: usize,
    /// The block form of PROJ (more than `BLOCK_FORM_ROWS_ABOVE` rows) has other descriptors and other scratch.
    /// A list also depends on whether the device holds a block cubin (the finisher items of the down op), which the
    /// key does not hold: a device keeps or lacks its block cubin for the whole life of a pass.
    block: bool,
    /// The list holds the copy tasks of the taps (`Pass::open_with_taps`, 3 cycles only).
    taps: bool,
}

/// The first row and the count of rows of the span that holds `logit_rows`, a list of rows below `rows`.
fn span_of(logit_rows: &[usize], rows: usize) -> Result<(usize, usize), String> {
    let Some(first) = logit_rows.first() else {
        return Ok((0, 0));
    };
    if let Some(bad) = logit_rows.iter().find(|r| **r >= rows) {
        return Err(format!(
            "a call of {rows} rows has no row {bad} for logits. Name rows below {rows}"
        ));
    }
    if let Some(pair) = logit_rows.windows(2).find(|w| w[0] >= w[1]) {
        return Err(format!(
            "the rows for logits must rise one by one, and {} comes before {}. Sort the rows and drop a repeat",
            pair[0], pair[1]
        ));
    }
    let last = logit_rows[logit_rows.len() - 1];
    let span = last - first + 1;
    if span > MAX_LOGIT_ROWS {
        return Err(format!(
            "the rows for logits lie in {span} rows, from {first} to {last}. They must lie inside {MAX_LOGIT_ROWS} rows"
        ));
    }
    Ok((*first, span))
}

/// A field of a task that moves between calls of one shape.
#[derive(Clone, Copy, Debug)]
struct Patch {
    /// The number of the task in the list of the ring.
    input: usize,
    kind: TaskKind,
    /// The index of the run in `plans`.
    plan: usize,
    /// The row of a batch that an ATTN task serves, or `None` for a block.
    row: Option<usize>,
}

/// A ring list of one shape, with what the pass needs to launch it again.
struct Built {
    /// The list, while another shape holds the ring. It is empty while this shape holds the ring.
    list: RingList,
    /// The task tables, as bytes for the device array.
    tables: Vec<u8>,
    tags: Vec<OpTag>,
    proj_block_form: usize,
    patches: Vec<Patch>,
    /// The byte offset of the logits in the arena (0 when the call gives none).
    logits_at: usize,
    /// The count of the call that last used this list.
    used: u64,
}

/// What a pass holds, from the open.
#[derive(Clone, Debug)]
pub struct PassConfig {
    /// The positions of each slot. The slots differ in length; the scratch serves the longest.
    pub seqs: Vec<usize>,
    /// The most rows of a call.
    pub max_rows: usize,
    /// The most cycles of a call. Each slot keeps the reserve of the runs of this count.
    pub max_cycles: usize,
    /// Record the time of each task. The device must be open with the profile cubin.
    pub profile: bool,
    pub format: CacheFormat,
}

/// The host time of the last call, by part. The kernel time is in `Launch::wall` less `prep`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostTime {
    /// The whole call, from the checks to the logits.
    pub call: Duration,
    /// The build of the ring: zero when the call found the ring of its shape.
    pub build: Duration,
    /// The patches of the tasks that move between calls.
    pub patch: Duration,
    /// The descriptors and their copy to the device, inside the launch.
    pub prep: Duration,
}

pub struct Pass<'d> {
    dev: &'d CudaDevice,
    weights: &'d DeviceWeights<'d>,
    pub slots: Vec<Slot<'d>>,
    max_cycles: usize,
    max_rows: usize,
    scratch_layout: ScratchLayout,
    ring: Ring<'d>,
    tables: Dev<'d>,
    arena: Arena<'d>,
    /// The runs for 1 to `max_cycles` cycles: `plans[c - 1]` for `c` cycles.
    plans: Vec<Vec<RunPlan>>,
    /// The width of the launches. 48 is the width of the GPU.
    pub grid: u32,
    /// The launches of the last call, in order.
    pub launches: Vec<Launch>,
    /// The count of PROJ tasks of the last call that ran in the block form (a block of more than 16 rows).
    pub proj_block_form: usize,
    /// Whether the last launch ran in the kernel of the block cubin.
    pub block_kernel: bool,
    tags: Vec<OpTag>,
    profiled: bool,
    /// The lists of the shapes that the pass has run. The list of the shape in `loaded` is in the ring.
    built: HashMap<ShapeKey, Built>,
    loaded: Option<ShapeKey>,
    /// The count of calls, for the order of use of the lists.
    clock: u64,
    /// The host time of the last call.
    pub host: HostTime,
    /// The region of the taps (`TapLayout`), from `open_with_taps`.
    taps: Option<Dev<'d>>,
    taps_on: bool,
    /// The last call that ran to its end, for `tap_rows`: `None` before the first call and after a failed one.
    last_call: Option<TapCall>,
}

pub use crate::spec::{TAP_CYCLES, TAP_VISITS};

/// The rows that a pass exports as taps for the draft head (`docs/gb10-research.md`, D1; `Pass::open_with_taps`). A row `r`
/// of a block gives the features of its position: the inputs of the visits 5, 23 and 41, and the output of the last mix.
#[derive(Clone, Debug)]
pub struct TapRows {
    pub rows: usize,
    /// `[3][rows][HIDDEN]`: the working rows entering the visits of `TAP_VISITS`, in `f32`.
    pub visits: Vec<f32>,
    /// `[rows][HIDDEN]`: the row `F` before the final norm, and its row factors `[rows]`.
    pub last: Vec<f32>,
    pub last_rf: Vec<f32>,
}

impl TapRows {
    /// The features of row `r` as 4 rows of `HIDDEN` values: the three visit rows, then the final-norm output
    /// `w[k] * (F[k] * rf)` (the order of `ops::rms_norm`) with the weight `norm` of the final norm.
    pub fn features(&self, r: usize, norm: &[f32]) -> [Vec<f32>; 4] {
        let row =
            |plane: usize| self.visits[(plane * self.rows + r) * HIDDEN..(plane * self.rows + r + 1) * HIDDEN].to_vec();
        let f = &self.last[r * HIDDEN..(r + 1) * HIDDEN];
        let last = f.iter().zip(norm).map(|(v, w)| w * (v * self.last_rf[r])).collect();
        [row(0), row(1), row(2), last]
    }
}

impl<'d> Pass<'d> {
    /// A pass over `weights` for sequences of up to `seq` positions, blocks of up to `max_rows` rows and `cycles` cycles.
    pub fn new(
        dev: &'d CudaDevice,
        weights: &'d DeviceWeights<'d>,
        seq: usize,
        max_rows: usize,
        cycles: usize,
    ) -> Result<Self, String> {
        Self::with_profile(dev, weights, seq, max_rows, cycles, false)
    }

    /// Like [`Pass::new`]. With `profile` the ring records the time of each task, and the device must be open with the
    /// profile cubin.
    pub fn with_profile(
        dev: &'d CudaDevice,
        weights: &'d DeviceWeights<'d>,
        seq: usize,
        max_rows: usize,
        cycles: usize,
        profile: bool,
    ) -> Result<Self, String> {
        Self::with_options(dev, weights, seq, max_rows, cycles, profile, CacheFormat::F32)
    }

    /// Like [`Pass::new`], with the cache in `format`. The default format of the pass is `CacheFormat::F32`.
    pub fn with_cache_format(
        dev: &'d CudaDevice,
        weights: &'d DeviceWeights<'d>,
        seq: usize,
        max_rows: usize,
        cycles: usize,
        format: CacheFormat,
    ) -> Result<Self, String> {
        Self::with_options(dev, weights, seq, max_rows, cycles, false, format)
    }

    fn with_options(
        dev: &'d CudaDevice,
        weights: &'d DeviceWeights<'d>,
        seq: usize,
        max_rows: usize,
        cycles: usize,
        profile: bool,
        format: CacheFormat,
    ) -> Result<Self, String> {
        Self::open(
            dev,
            weights,
            &PassConfig {
                seqs: vec![seq],
                max_rows,
                max_cycles: cycles,
                profile,
                format,
            },
        )
    }

    /// A pass with one slot for each length in `config.seqs`.
    pub fn open(dev: &'d CudaDevice, weights: &'d DeviceWeights<'d>, config: &PassConfig) -> Result<Self, String> {
        let PassConfig {
            seqs,
            max_rows,
            max_cycles: cycles,
            profile,
            format,
        } = config.clone();
        if seqs.is_empty() || seqs.contains(&0) {
            return Err("a pass needs at least 1 slot, and each slot needs at least 1 position".to_owned());
        }
        if !(1..=MAX_CYCLES).contains(&cycles) {
            return Err(format!(
                "a pass runs from 1 to {MAX_CYCLES} cycles, and the call names {cycles}. Name a count in that range"
            ));
        }
        if !(1..=nagaya_mk_cuda::attn::MAX_ROWS).contains(&max_rows) {
            return Err(format!(
                "a pass takes from 1 to {} rows in a call, and the open names {max_rows}",
                nagaya_mk_cuda::attn::MAX_ROWS
            ));
        }
        let plans: Vec<Vec<RunPlan>> = (1..=cycles).map(runs).collect();
        let longest = *seqs.iter().max().expect("a slot");
        let scratch_layout = ScratchLayout::new(max_rows, longest);
        let ring = Ring::new(dev, scratch_layout.total_floats(), profile)?;
        ring.zero_device()?;
        let extra = (cycles - 1) * CYCLE_LAYERS;
        let slots = seqs
            .iter()
            .map(|seq| Slot::new(dev, *seq, extra, format))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            dev,
            weights,
            slots,
            max_cycles: cycles,
            max_rows,
            scratch_layout,
            ring,
            tables: Dev::alloc(dev, 128 * TABLES)?,
            arena: Arena::with_capacity(dev, max_rows, MAX_LOGIT_ROWS)?,
            plans,
            grid: dev.sm_count(),
            launches: Vec::new(),
            proj_block_form: 0,
            block_kernel: false,
            tags: Vec::new(),
            profiled: profile,
            built: HashMap::new(),
            loaded: None,
            clock: 0,
            host: HostTime::default(),
            taps: None,
            taps_on: false,
            last_call: None,
        })
    }

    /// The most cycles of a call, and the count of the calls of [`Pass::run`].
    pub fn cycles(&self) -> usize {
        self.max_cycles
    }

    /// Launch the loaded ring. A call of more than `BLOCK_KERNEL_ROWS_ABOVE` rows runs in the kernel of the block
    /// cubin, when the device holds one.
    fn launch(&mut self, what: &str, slots: &[usize], rows: usize) -> Result<(), String> {
        let started = Instant::now();
        self.block_kernel = rows > BLOCK_KERNEL_ROWS_ABOVE && self.dev.has_block_kernel();
        let result = if self.block_kernel {
            let shared = self.dev.max_block_dynamic_shared_bytes()?;
            unsafe { self.ring.run_block_grid(self.grid, shared) }
        } else {
            let shared = self.dev.max_dynamic_shared_bytes()?;
            unsafe {
                self.ring
                    .run_grid(self.grid, nagaya_mk_cuda::ring::DEFAULT_BLOCK_THREADS, shared)
            }
        };
        if let Err(e) = result {
            for slot in slots {
                self.slots[*slot].poisoned = true;
            }
            return Err(format!(
                "the launch of {what} failed: {e}. The state of slots {slots:?} may be wrong; zero each one before the next call"
            ));
        }
        self.launches.push(Launch {
            what: what.to_owned(),
            wall: started.elapsed(),
        });
        Ok(())
    }

    /// The count of tasks of the loaded ring at the width of the pass, with the JOINs that the graph put in.
    pub fn planned_tasks(&self) -> usize {
        self.ring.planned(self.grid).len()
    }

    /// Lower the position of slot `slot` to `to` after a block of drafts (`Slot::rewind`): by at most one block from
    /// the end of its farthest pass. The rows above `to` stay, and the next call writes over them before it reads them.
    /// A refused call changes nothing.
    pub fn rewind(&mut self, slot: usize, to: usize) -> Result<(), String> {
        let count = self.slots.len();
        let state = self.slots.get_mut(slot).ok_or_else(|| {
            format!("the pass has {count} slots, and the call names slot {slot}. Name a slot below {count}")
        })?;
        state.rewind(to).map_err(|why| format!("slot {slot}: {why}"))
    }

    /// Drop the rings of all shapes. The next call builds its ring again.
    pub fn forget_rings(&mut self) {
        drop(self.ring.take_list());
        self.built.clear();
        self.loaded = None;
    }

    /// Run the rows `ids` on slot 0 at its default count of cycles, and return the logits of the last `logit_rows` rows,
    /// `LOGITS` values each. The position of the slot moves by the count of rows.
    pub fn run(&mut self, ids: &[u32], logit_rows: usize) -> Result<Vec<f32>, String> {
        let rows = ids.len();
        if logit_rows == 0 || logit_rows > rows.min(MAX_LOGIT_ROWS) {
            return Err(format!(
                "a call of {rows} rows gives logits for 1 to {} rows, and this one asks for {logit_rows}",
                rows.min(MAX_LOGIT_ROWS)
            ));
        }
        let wanted: Vec<usize> = (rows - logit_rows..rows).collect();
        self.run_slot(0, self.max_cycles, ids, &wanted)
    }

    /// Run the rows `ids` at the next positions of slot `slot`, with `cycles` cycles (1 to the most of the open).
    ///
    /// `logit_rows` names the rows that give logits: each one is below the count of rows, they rise one by one, and they
    /// lie inside a span of at most `MAX_LOGIT_ROWS` rows. An empty list runs no MIX_OUT and no HEAD, and returns no
    /// logits. The result holds `LOGITS` values for each named row, in the order of the names. The position of the slot
    /// moves by the count of rows. A refused call changes nothing.
    pub fn run_slot(
        &mut self,
        slot: usize,
        cycles: usize,
        ids: &[u32],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.run_slot_in(slot, cycles, ids, logit_rows, false)
    }

    /// Run a verify block (decode order, decided 2026-11-30): the rows `ids` at the next positions of slot `slot`, each
    /// row with the bits of a call of 1 row (a decode step) at its position, given the same state before the block. The
    /// slot after the block holds the bytes of those calls. The rows are 1 to `MAX_BATCH_ROWS`, at most the rows of the
    /// pass; a block of 1 row is a plain decode step. `logit_rows` and the result are those of [`Pass::run_slot`], and
    /// the taps of a call at 3 cycles hold the rows of the steps.
    ///
    /// The attention runs one task of 1 row for each row, as a batch does (`run_tasks`), and every other op runs as in a
    /// block: at most 8 rows give each row its bits of 1 row (`DESIGN-B2.md`, `tests/cuda_pass_verify.rs`). A plain call
    /// of 2 or more rows keeps the bits of a block.
    pub fn run_verify(
        &mut self,
        slot: usize,
        cycles: usize,
        ids: &[u32],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        super::batch::check_verify_rows(ids.len(), self.max_rows)?;
        self.run_slot_in(slot, cycles, ids, logit_rows, ids.len() > 1)
    }

    fn run_slot_in(
        &mut self,
        slot: usize,
        cycles: usize,
        ids: &[u32],
        logit_rows: &[usize],
        decode_order: bool,
    ) -> Result<Vec<f32>, String> {
        let call = Instant::now();
        let rows = ids.len();
        let Some(state) = self.slots.get(slot) else {
            return Err(format!(
                "the pass has {} slots, and the call names slot {slot}. Name a slot below {}",
                self.slots.len(),
                self.slots.len()
            ));
        };
        if state.poisoned {
            return Err(format!(
                "slot {slot} is poisoned by a failed launch. Clear the slot before the next call"
            ));
        }
        if !(1..=self.max_cycles).contains(&cycles) {
            return Err(format!(
                "a call runs from 1 to {} cycles, and this one names {cycles}",
                self.max_cycles
            ));
        }
        if rows == 0 || rows > self.max_rows {
            return Err(format!(
                "a call takes from 1 to {} rows, and this one has {rows}",
                self.max_rows
            ));
        }
        let (logit_first, logit_span) = span_of(logit_rows, rows)?;
        let pos0 = state.position;
        if pos0 + rows > state.seq {
            return Err(format!(
                "slot {slot} holds {} positions, and this call ends at position {}. Use a slot of more positions",
                state.seq,
                pos0 + rows
            ));
        }
        if let Some(bad) = ids.iter().find(|i| **i as usize >= crate::spec::VOCAB) {
            return Err(format!(
                "the id {bad} is not in the vocabulary of {} entries",
                crate::spec::VOCAB
            ));
        }
        self.launches.clear();
        self.host = HostTime::default();
        // A verify block names the position of each row, for its ATTN tasks; a block names its first row.
        let positions: Vec<usize> = if decode_order {
            (pos0..pos0 + rows).collect()
        } else {
            vec![pos0]
        };
        let result = self.run_with(slot, cycles, ids, logit_first, logit_span, &positions);
        if result.is_ok() {
            self.slots[slot].ran(rows);
        }
        if let Some(launch) = self.launches.last() {
            self.host.prep = self.ring.last_prep();
            self.host.call = call.elapsed().saturating_sub(launch.wall) + self.host.prep;
        }
        let all = result?;
        let mut out = Vec::with_capacity(logit_rows.len() * LOGITS);
        for r in logit_rows {
            let at = (r - logit_first) * LOGIT_COLUMNS;
            out.extend_from_slice(&all[at..at + LOGITS]);
        }
        Ok(out)
    }

    /// Run a batch of decode rows: `rows` holds a slot and an id for each row, one token at the next position of its slot,
    /// with `cycles` cycles. Each row gives the bits of the same step on its slot in a pass alone. The result holds
    /// `LOGITS` values for each row, in the order of `rows`. The position of each slot moves by 1. A refused call changes
    /// nothing; a failed launch poisons every slot of the batch.
    ///
    /// The pass runs the rows in the order of their slots (`batch::slot_order`), so the calls on one set of slots share a
    /// ring whatever the order of their rows.
    pub fn run_batch(&mut self, cycles: usize, rows: &[(usize, u32)]) -> Result<Vec<f32>, String> {
        let call = Instant::now();
        let n = rows.len();
        let most = MAX_BATCH_ROWS.min(self.max_rows);
        if !(1..=most).contains(&n) {
            return Err(format!("a batch takes from 1 to {most} rows, and this one has {n}"));
        }
        if !(1..=self.max_cycles).contains(&cycles) {
            return Err(format!(
                "a call runs from 1 to {} cycles, and this one names {cycles}",
                self.max_cycles
            ));
        }
        let order = slot_order(&rows.iter().map(|(s, _)| *s).collect::<Vec<usize>>())?;
        for (slot, id) in rows {
            let Some(state) = self.slots.get(*slot) else {
                return Err(format!(
                    "the pass has {} slots, and the batch names slot {slot}. Name a slot below {}",
                    self.slots.len(),
                    self.slots.len()
                ));
            };
            if state.poisoned {
                return Err(format!(
                    "slot {slot} is poisoned by a failed launch. Clear the slot before the next call"
                ));
            }
            if state.position + 1 > state.seq {
                return Err(format!(
                    "slot {slot} holds {} positions, and its row of the batch is at position {}. Use a slot of more positions",
                    state.seq, state.position
                ));
            }
            if *id as usize >= crate::spec::VOCAB {
                return Err(format!(
                    "the id {id} is not in the vocabulary of {} entries",
                    crate::spec::VOCAB
                ));
            }
        }
        let mut slots = [0; MAX_BATCH_ROWS];
        for (j, i) in order.iter().enumerate() {
            slots[j] = rows[*i].0;
        }
        let positions: Vec<usize> = slots[..n].iter().map(|s| self.slots[*s].position).collect();
        self.launches.clear();
        self.host = HostTime::default();
        // The ids, then the positions right after them (`Arena::positions`), in one write.
        let words: Vec<u8> = order
            .iter()
            .map(|i| rows[*i].1)
            .chain(positions.iter().map(|p| *p as u32))
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let key = ShapeKey {
            slots,
            batch: true,
            decode_order: false,
            rows: n,
            cycles,
            logit_first: 0,
            logit_span: n,
            block: false,
            // A batch writes no taps: a drafting job never joins a batch (DFlash2 design). The region keeps the rows
            // of the last block call, and `last_call` is cleared below so that no read returns them as this call's.
            taps: false,
        };
        self.last_call = None;
        let result = self
            .arena
            .ids
            .write(0, &words)
            .and_then(|()| self.launch_key(key, &positions, &slots[..n]));
        if result.is_ok() {
            for s in &slots[..n] {
                self.slots[*s].ran(1);
            }
        }
        if let Some(launch) = self.launches.last() {
            self.host.prep = self.ring.last_prep();
            self.host.call = call.elapsed().saturating_sub(launch.wall) + self.host.prep;
        }
        let all = result?;
        // Row `order[j]` of the call ran as row `j`.
        let mut out = vec![0f32; n * LOGITS];
        for (j, i) in order.iter().enumerate() {
            let at = j * LOGIT_COLUMNS;
            out[i * LOGITS..(i + 1) * LOGITS].copy_from_slice(&all[at..at + LOGITS]);
        }
        Ok(out)
    }

    /// Run one call, and return the logits of the span, `LOGIT_COLUMNS` values for each row of it.
    fn run_with(
        &mut self,
        slot: usize,
        cycles: usize,
        ids: &[u32],
        logit_first: usize,
        logit_span: usize,
        positions: &[usize],
    ) -> Result<Vec<f32>, String> {
        let rows = ids.len();
        // A verify block names each row (`run_slot_in`).
        let decode_order = positions.len() > 1;
        // A read of the taps after this call is refused unless the call runs to its end (`check_tap_read`).
        self.last_call = None;
        self.arena
            .ids
            .write(0, &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut slots = [0; MAX_BATCH_ROWS];
        slots[0] = slot;
        let key = ShapeKey {
            slots,
            batch: false,
            decode_order,
            rows,
            cycles,
            logit_first,
            logit_span,
            block: rows > BLOCK_FORM_ROWS_ABOVE,
            taps: self.taps_on && cycles == TAP_CYCLES,
        };
        let logits = self.launch_key(key, positions, &[slot])?;
        // Only a call that returns its result counts for `tap_rows`.
        self.last_call = Some(TapCall {
            rows,
            cycles,
            taps_on: self.taps_on,
        });
        Ok(logits)
    }

    /// Put the ring of `key` in place for the rows at `positions` (the first row of a block, or each row of a batch),
    /// launch it, and return the logits of the span, `LOGIT_COLUMNS` values for each row of it. A failed launch poisons
    /// `slots`.
    fn launch_key(&mut self, key: ShapeKey, positions: &[usize], slots: &[usize]) -> Result<Vec<f32>, String> {
        let started = Instant::now();
        if self.loaded == Some(key) {
            self.patch(key, positions)?;
            self.host.patch = started.elapsed();
        } else {
            self.activate(key, positions)?;
            self.host.build = started.elapsed();
        }
        self.clock += 1;
        self.built.get_mut(&key).expect("the shape is loaded").used = self.clock;
        self.launch(if key.batch { "the batch" } else { "the pass" }, slots, key.rows)?;
        let logit_span = key.logit_span;
        if logit_span == 0 {
            return Ok(Vec::new());
        }
        let at = self.built[&key].logits_at;
        let raw = self.arena.buffer.read(at, logit_span * LOGIT_COLUMNS * 4)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// Put the list of the shape `key` in the ring: the list that an earlier call built, or a new one. The ring then
    /// holds this shape, and the device holds its task tables. The pass keeps at most [`MAX_BUILT`] lists.
    fn activate(&mut self, key: ShapeKey, positions: &[usize]) -> Result<(), String> {
        if let Some(old) = self.loaded.take() {
            let list = self.ring.take_list();
            self.built.get_mut(&old).expect("the loaded shape is in the map").list = list;
        }
        let parked = self.built.contains_key(&key);
        if parked {
            let built = self.built.get_mut(&key).expect("the shape was just found");
            self.ring.put_list(std::mem::take(&mut built.list));
        } else {
            let arena = self.arena.view(key.rows, key.logit_span)?;
            let (built, tasks) = self.build(&arena, &key, positions)?;
            if self.built.len() >= MAX_BUILT {
                let oldest = self
                    .built
                    .iter()
                    .min_by_key(|(_, b)| b.used)
                    .map(|(k, _)| *k)
                    .expect("the map is full");
                self.built.remove(&oldest);
            }
            self.ring.set(&tasks);
            self.built.insert(key, built);
        }
        let built = &self.built[&key];
        self.tables.write(0, &built.tables)?;
        self.tags = built.tags.clone();
        self.proj_block_form = built.proj_block_form;
        self.loaded = Some(key);
        if parked {
            self.patch(key, positions)?;
        }
        Ok(())
    }

    /// Set the fields of the loaded shape that move between calls: the position of the first row in PROJ, ATTN and
    /// OUT_MIX (`pos0`) and in DOWN (`layer`; its `pos0` is the tiles of an item), and the chunks of ATTN with the count
    /// of its items. The three ops with a conv state index its ring by the position. `positions` holds the position of
    /// the first row of a block, or of each row of a batch; PROJ, OUT_MIX and DOWN of a batch (the rows form) read the
    /// positions from the device and have no patch. The ranges of each task stay as they were, so the ring plans
    /// nothing (`Ring::patch`). A task that writes the cache or the scratch declares the whole plane or region.
    fn patch(&mut self, key: ShapeKey, positions: &[usize]) -> Result<(), String> {
        let built = &self.built[&key];
        let rows = key.rows;
        let pos0 = positions[0];
        for p in &built.patches {
            let mut task = self.ring.task(p.input).clone();
            let state = self.plans[key.cycles - 1][p.plan].state;
            match (p.kind, p.row) {
                (TaskKind::Proj | TaskKind::OutMix, None) => task.desc.pos0 = pos0 as u32,
                (TaskKind::Down, None) => task.desc.layer = pos0 as u32,
                (TaskKind::Attn, Some(r)) => {
                    // A row of a batch is on its own slot; every row of a verify block is on the slot of the call.
                    let slot = &self.slots[key.slots[if key.batch { r } else { 0 }]];
                    let run = &slot.runs[state];
                    let region = self.scratch_layout.attn_row(r).1;
                    let shape = row_attn_shape(positions[r], run.window, run.plane_rows, slot.format, region)?;
                    task.desc.items = shape.items() as u32;
                    task.desc.kt = shape.chunk_keys() as u32;
                    task.desc.group_items = shape.chunks() as u32;
                    task.desc.pos0 = shape.pos0 as u32;
                }
                (TaskKind::Attn, None) => {
                    let slot = &self.slots[key.slots[0]];
                    let run = &slot.runs[state];
                    let shape = AttnShape::new(rows, pos0, run.window, run.plane_rows, slot.format)?;
                    let region = self.scratch_layout.attn_block().1;
                    if shape.scratch_floats() * 4 > region {
                        return Err(format!(
                            "the attention of {rows} rows at position {pos0} needs {} bytes of scratch, and its region has {region}. \
                             Make the scratch layout for a longer slot",
                            shape.scratch_floats() * 4
                        ));
                    }
                    task.desc.items = shape.items() as u32;
                    task.desc.kt = shape.chunk_keys() as u32;
                    task.desc.group_items = shape.chunks() as u32;
                    task.desc.pos0 = pos0 as u32;
                }
                other => unreachable!("the task {other:?} has no field that moves"),
            }
            self.ring.patch(p.input, task);
        }
        Ok(())
    }

    /// Build the tasks of a pass for `rows` rows at `positions` (the first row of a block, or each row of a batch), with
    /// their task tables.
    fn build(&self, arena: &Arena<'d>, key: &ShapeKey, positions: &[usize]) -> Result<(Built, Vec<Task>), String> {
        let rows = key.rows;
        let pos0 = if key.batch { 0 } else { positions[0] };
        let plans = &self.plans[key.cycles - 1];
        if key.taps {
            check_tap_sources(plans)?;
        }
        let slot = &self.slots[key.slots[0]];
        let w = self.weights;
        let mut tables = TableSet::new(self.tables.ptr(), TABLES);
        let mut list: Vec<Task> = Vec::new();
        let mut tags: Vec<OpTag> = Vec::new();
        let mut patches: Vec<Patch> = Vec::new();
        // The embedding.
        {
            let table = tables.add(desc::embed_table(
                w.embed_norm.ptr(),
                arena.addr(Buf::B0),
                arena.rf(Buf::B0),
            )?)?;
            let mut d = desc::embed(
                rows,
                arena.ids.ptr(),
                w.embed.ptr(),
                arena.addr(Buf::B0),
                arena.rf(Buf::B0),
            )?;
            d.d = table;
            list.push(
                Task::with_items(d)
                    .writes(arena.addr(Buf::B0), rows * HIDDEN * 4)
                    .writes(arena.rf(Buf::B0), rows * 4),
            );
            tags.push(OpTag {
                name: "EMBED",
                run: None,
                layer: None,
                weight_bytes: HIDDEN * 2,
            });
        }
        let shape = StepShape {
            rows,
            pos0,
            decode_order: key.decode_order,
        };
        for (plan_index, plan) in plans.iter().enumerate() {
            // A batch: the state of the run on the slot of each row, in a table of rows that PROJ, OUT_MIX and DOWN read.
            let batch = if key.batch {
                let states: Vec<_> = key.slots[..rows]
                    .iter()
                    .map(|s| &self.slots[*s].runs[plan.state])
                    .collect();
                let entries: Vec<RowEntry> = states
                    .iter()
                    .map(|s| RowEntry {
                        k_plane: s.k_plane.ptr(),
                        v_plane: s.v_plane.ptr(),
                        conv: s.conv.ptr(),
                        plane_rows: s.plane_rows as u32,
                        window: s.window as u32,
                    })
                    .collect();
                let row_table = tables.add_row_table(&row_table(arena.positions(rows), &entries)?)?;
                Some(BatchRun {
                    slots: states,
                    positions: positions.to_vec(),
                    row_table,
                })
            } else {
                None
            };
            let env = RunEnv {
                weights: &w.layers[plan.layer],
                slot: &slot.runs[plan.state],
                batch,
                arena,
                scratch: self.ring.scratch(),
                scratch_layout: &self.scratch_layout,
                format: slot.format,
                dense: w.dense,
                message_queries: if plan.messages {
                    w.message_queries[plan.layer - CYCLE_START].ptr()
                } else {
                    0
                },
                block_kernel: self.dev.has_block_kernel(),
            };
            let tasks = run_tasks(plan, &shape, &env, &mut tables)?;
            // The order of the list orders the tasks (a task waits on the tasks before it), so a list that differs from the
            // plan's, in the place of the matmul task of OUT_MIX too, is an error and not a wrong result.
            let kinds = tasks.iter().map(|(k, _)| *k).collect::<Vec<TaskKind>>();
            let expected_kinds = if key.batch || key.decode_order {
                plan.task_kinds_for_batch(rows)
            } else if w.dense == nagaya_mk_cuda::repack::DenseFormat::Mxfp8 {
                plan.task_kinds()
            } else {
                plan.task_kinds_for(rows)
            };
            if kinds != expected_kinds {
                return Err(format!(
                    "the tasks built for run {} ({rows} rows) are {kinds:?}, and the plan lists {expected_kinds:?}. Fix `run_tasks`",
                    plan.run,
                ));
            }
            let mut attn_row = 0;
            let tap_after = key
                .taps
                .then(|| TAP_VISITS.iter().position(|v| *v == plan.run + 1))
                .flatten();
            for (kind, task) in tasks {
                // PROJ, OUT_MIX and DOWN of a batch read the positions from the device; each ATTN task of a batch serves
                // one row.
                let row = match kind {
                    TaskKind::Attn if key.batch || key.decode_order => {
                        attn_row += 1;
                        Some(attn_row - 1)
                    }
                    _ => None,
                };
                let positioned = matches!(kind, TaskKind::Proj | TaskKind::OutMix | TaskKind::Down);
                if kind == TaskKind::Attn || (positioned && !key.batch) {
                    patches.push(Patch {
                        input: list.len(),
                        kind,
                        plan: plan_index,
                        row,
                    });
                }
                tags.push(OpTag {
                    name: kind_name(kind),
                    run: Some(plan.run),
                    layer: Some(plan.layer),
                    weight_bytes: weight_bytes(kind, plan, rows),
                });
                list.push(task);
            }
            if let Some(plane) = tap_after {
                // The input row of the next run is the tap (`check_tap_sources` above). The copy reads `Xw` after the
                // DOWN that wrote it (read after write). What keeps the tap is the next writer of `Xw`, the DOWN of
                // the run after the visit (runs 6, 24, 42; the visits write `B1`, `B2` and `B3`): it waits for the
                // copy (write after read). The visit's own reads of `Xw` do not wait, as two reads do not conflict.
                // The builder orders both edges from the ranges that the tasks declare.
                let at = self.tap_addr(plane);
                let from = arena.addr(Buf::Xw);
                list.push(
                    Task::with_items(copy_desc(at.0, from, rows, HIDDEN))
                        .reads(from, rows * HIDDEN * 4)
                        .writes(at.0, rows * HIDDEN * 4),
                );
                tags.push(OpTag {
                    name: "TAP",
                    run: Some(plan.run),
                    layer: Some(plan.layer),
                    weight_bytes: 0,
                });
            }
        }
        // The output residual and the head. A call that asks for no logits ends after the last run, unless the taps need
        // the output row.
        if key.logit_span > 0 || key.taps {
            let last = plans.last().expect("a pass has runs");
            let r0 = key.logit_first;
            let logit_rows = key.logit_span;
            let stack: Vec<Buf> = {
                let mut s = last.stack_attn.clone();
                // The stack of the output residual: the four block outputs, then the row after the last run.
                s.pop();
                s.push(last.x_out);
                s
            };
            let stack_rows: Vec<(u64, u64)> = stack.iter().map(|b| (arena.addr(*b), arena.rf(*b))).collect();
            let mix_table = tables.add(
                MixTable {
                    stack: stack_rows,
                    message: Vec::new(),
                    queries: w.output_query.ptr(),
                    message_queries: 0,
                }
                .build()?,
            )?;
            let f = arena.addr(Buf::F);
            let f_rf = arena.rf(Buf::F);
            let mix_desc = desc::mix_out(rows, stack.len(), f, f_rf, mix_table)?;
            let mut mix_task = Task::with_items(mix_desc);
            for b in &stack {
                mix_task = mix_task
                    .reads(arena.addr(*b), rows * HIDDEN * 4)
                    .reads(arena.rf(*b), rows * 4);
            }
            list.push(mix_task.writes(f, rows * HIDDEN * 4).writes(f_rf, rows * 4));
            tags.push(OpTag {
                name: "MIX_OUT",
                run: None,
                layer: None,
                weight_bytes: 0,
            });
            if key.taps {
                // The output row and its row factors: the final norm applies in the consumer, from `w[k] * (F[k] * rf)`.
                let (to, to_rf) = self.tap_addr(3);
                list.push(
                    Task::with_items(copy_desc(to, f, rows, HIDDEN))
                        .reads(f, rows * HIDDEN * 4)
                        .writes(to, rows * HIDDEN * 4),
                );
                list.push(
                    Task::with_items(copy_desc(to_rf, f_rf, 1, rows))
                        .reads(f_rf, rows * 4)
                        .writes(to_rf, rows * 4),
                );
                for _ in 0..2 {
                    tags.push(OpTag {
                        name: "TAP",
                        run: None,
                        layer: None,
                        weight_bytes: 0,
                    });
                }
            }
            if key.logit_span > 0 {
                let head_table = tables.add(desc::head_table(w.norm_bf16.ptr())?)?;
                let scratch = self.ring.scratch() + self.scratch_layout.offset(ScratchKind::Head) as u64;
                let mut head_desc = desc::head(
                    logit_rows,
                    f + (r0 * HIDDEN * 4) as u64,
                    f_rf + (r0 * 4) as u64,
                    w.head.ptr(),
                    arena.addr(Buf::Logits),
                    scratch,
                )?;
                head_desc.item_bytes =
                    nagaya_mk_cuda::repack::MatmulShape::new(crate::pass::layout::LOGIT_COLUMNS, HIDDEN)?
                        .item_bytes_for(w.dense) as u32;
                head_desc.d = head_table;
                list.push(
                    Task::with_items(head_desc)
                        .reads(f + (r0 * HIDDEN * 4) as u64, logit_rows * HIDDEN * 4)
                        .reads(f_rf + (r0 * 4) as u64, logit_rows * 4)
                        .writes(arena.addr(Buf::Logits), logit_rows * LOGIT_COLUMNS * 4)
                        .writes(scratch, self.scratch_layout.bytes(ScratchKind::Head)),
                );
                tags.push(OpTag {
                    name: "HEAD",
                    run: None,
                    layer: None,
                    weight_bytes: LOGIT_COLUMNS * HIDDEN * 2,
                });
            }
        }
        let proj_block_form = list
            .iter()
            .filter(|t| {
                t.desc.opcode == nagaya_mk_cuda::protocol::OP_PROJ
                    && t.desc.flags & nagaya_mk_cuda::protocol::FLAG_BLOCK_FORM != 0
            })
            .count();
        let host: Vec<u8> = tables
            .host()
            .iter()
            .flat_map(|t| t.ptr.iter().flat_map(|p| p.to_le_bytes()))
            .collect();
        let built = Built {
            list: RingList::default(),
            tables: host,
            tags,
            proj_block_form,
            patches,
            logits_at: if key.logit_span > 0 {
                arena.layout.offset(Buf::Logits)
            } else {
                0
            },
            used: 0,
        };
        Ok((built, list))
    }

    /// Open a pass with the region of the taps, so that no call allocates device memory for them (the region is zeroed here).
    /// A pass at 3 cycles then copies, for each block, the rows that the draft head reads (`TapRows`) into the region. The
    /// taps only move rows; no value of the pass changes. `use_taps` turns the copies off and on.
    pub fn open_with_taps(
        dev: &'d CudaDevice,
        weights: &'d DeviceWeights<'d>,
        config: &PassConfig,
    ) -> Result<Self, String> {
        let mut pass = Self::open(dev, weights, config)?;
        let region = Dev::alloc(dev, tap_bytes(pass.max_rows))?;
        region.zero()?;
        pass.taps = Some(region);
        pass.taps_on = true;
        Ok(pass)
    }

    /// Turn the copies of the taps off or on. It needs the region of `open_with_taps`. The lists of the other setting stay
    /// built, because the setting is part of the shape of a list.
    pub fn use_taps(&mut self, on: bool) -> Result<(), String> {
        if on && self.taps.is_none() {
            return Err("the pass has no region for taps. Open it with Pass::open_with_taps".to_owned());
        }
        self.taps_on = on;
        Ok(())
    }

    /// The device address of the tap `plane` (0 to 2 the visits, 3 the output row) of a block of `rows` rows, and of the
    /// row factors of the output row. A plane holds `max_rows` rows, so an address does not depend on the shape.
    fn tap_addr(&self, plane: usize) -> (u64, u64) {
        let base = self.taps.as_ref().expect("the taps are enabled").ptr();
        (
            base + tap_plane_offset(plane, self.max_rows) as u64,
            base + tap_rf_offset(self.max_rows) as u64,
        )
    }

    /// The device address of the region of the taps and the rows of each of its planes, or `None` without
    /// `open_with_taps`. The drafter's commit reads the region in place (DFlash2 design 3).
    pub fn tap_region(&self) -> Option<(u64, usize)> {
        self.taps.as_ref().map(|region| (region.ptr(), self.max_rows))
    }

    /// The taps of the last call, which must have run to its end at 3 cycles with the taps on, and had `rows` rows
    /// (`check_tap_read`); any other read is refused, as the region would hold stale or unwritten rows.
    pub fn tap_rows(&self, rows: usize) -> Result<TapRows, String> {
        let region = self
            .taps
            .as_ref()
            .ok_or("the taps are not enabled. Open the pass with Pass::open_with_taps")?;
        if rows == 0 || rows > self.max_rows {
            return Err(format!(
                "the taps hold 1 to {} rows, and the call names {rows}",
                self.max_rows
            ));
        }
        check_tap_read(self.last_call, rows)?;
        let floats = |plane: usize, count: usize| -> Result<Vec<f32>, String> {
            let bytes = region.read(tap_plane_offset(plane, self.max_rows), count * 4)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let mut visits = Vec::with_capacity(3 * rows * HIDDEN);
        for plane in 0..3 {
            visits.extend(floats(plane, rows * HIDDEN)?);
        }
        let last = floats(3, rows * HIDDEN)?;
        let rf = region.read(tap_rf_offset(self.max_rows), rows * 4)?;
        let last_rf = rf.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Ok(TapRows {
            rows,
            visits,
            last,
            last_rf,
        })
    }

    /// The times of each block of each task of the last profiled call. A block that had no item of the task is left out.
    pub fn block_times(&self) -> Result<Vec<TaskTimes>, String> {
        if !self.profiled {
            return Err("the pass has no profile. Make it with Pass::with_profile".to_owned());
        }
        let profile = self.ring.read_profile()?;
        let blocks = self.ring.last_grid() as usize;
        let mut out = Vec::new();
        for (index, planned) in self.ring.planned(self.ring.last_grid()).iter().enumerate() {
            let Some(origin) = planned.origin else { continue };
            let used = (planned.items as usize).min(blocks);
            let slots = &profile[index * blocks * 3..(index + 1) * blocks * 3];
            let times = slots.chunks(3).take(used).map(|s| [s[0], s[1], s[2]]).collect();
            out.push(TaskTimes {
                tag: self.tags[origin].clone(),
                items: planned.items,
                blocks: times,
            });
        }
        Ok(out)
    }

    /// The time of each task in the last call, when the pass was made with a profile. Only the blocks that had an item count.
    pub fn spans(&self) -> Result<Vec<OpSpan>, String> {
        if !self.profiled {
            return Err("the pass has no profile. Make it with Pass::with_profile".to_owned());
        }
        let profile = self.ring.read_profile()?;
        let blocks = self.ring.last_grid() as usize;
        let mut out = Vec::new();
        for (index, planned) in self.ring.planned(self.ring.last_grid()).iter().enumerate() {
            let Some(origin) = planned.origin else { continue };
            let used = (planned.items as usize).min(blocks);
            if used == 0 {
                continue;
            }
            let slots = &profile[index * blocks * 3..(index + 1) * blocks * 3];
            let begin = slots.chunks(3).take(used).map(|s| s[1]).min().expect("a block");
            let end = slots.chunks(3).take(used).map(|s| s[2]).max().expect("a block");
            out.push(OpSpan {
                tag: self.tags[origin].clone(),
                items: planned.items,
                ns: end.saturating_sub(begin),
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_logit_rows_make_an_empty_span() {
        assert_eq!(span_of(&[], 5).unwrap(), (0, 0));
    }

    #[test]
    fn a_set_inside_16_rows_gives_its_first_row_and_span() {
        assert_eq!(span_of(&[3], 9).unwrap(), (3, 1));
        assert_eq!(span_of(&[1, 4, 16], 17).unwrap(), (1, 16));
        assert_eq!(span_of(&[0, 15], 16).unwrap(), (0, 16));
    }

    #[test]
    fn a_wide_unsorted_repeated_or_outside_set_is_refused_with_a_message() {
        assert!(span_of(&[0, 16], 17).unwrap_err().contains("lie in 17 rows"));
        assert!(span_of(&[2, 2], 5).unwrap_err().contains("rise one by one"));
        assert!(span_of(&[3, 1], 5).unwrap_err().contains("rise one by one"));
        assert!(span_of(&[5], 5).unwrap_err().contains("has no row 5"));
    }
}
