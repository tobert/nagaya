//! The drafter's ring on the device and the commit of context rows (`cuda` feature; DFlash2 design 4.3, 5.1, 5.2).
//!
//! The drafter runs in its own cubin (`MK_DRAFTER`) and its own ring, with its own scratch, tables and lists, on the
//! stream of the trunk, so its launches and the trunk's are ordered. A commit of the `rows` rows of a trunk pass at
//! positions `pos0 ..` reads the tap region of the pass in place and writes the keys and values of the 5 layers into the
//! context ring of the slot (`ops_drafter.cuh` names the 11 tasks). Every position and ring address lives in the params
//! block, which the host writes before the launch, so a list depends on its count of rows only, and the drafter keeps
//! one built list for each count it has run.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::protocol::{
    DF_KV_TABLE_INV_FREQ, DF_KV_TABLE_K_NORM, DRAFT_RING_BYTES, DraftParams, FLAG_NORM, MATMUL_TABLE_NORM_WEIGHT,
    MkTaskDescriptor, MkTaskTable, OP_DF_CTX, OP_DF_KV,
};
use nagaya_mk_cuda::repack::MatmulShape;
use nagaya_mk_cuda::ring::{Ring, RingList, Task};

use super::config::{KV_WIDTH, LAYERS, TAPS};
use super::weights::DrafterWeights;
use crate::pass::dev::Dev;
use crate::spec::{HIDDEN, tap_plane_offset, tap_rf_offset};

/// Where the commit reads the taps of a pass: the tap region of the trunk's pass (`Pass::tap_region`), whose planes
/// hold `max_rows` rows, and the trunk's final norm (`bf16`), which the 4th feature takes in the prologue of its `fc`
/// part (`w[k] * (F[k] * rf)`, the order of `TapRows::features`).
#[derive(Clone, Copy, Debug)]
pub struct TapSource {
    pub region: u64,
    pub max_rows: usize,
    pub final_norm: u64,
}

/// The work buffer of a commit, in bytes from its start: the 4 `fc` outputs, `ctx`, its row factors, and the 5 K/V
/// matmul outputs, each for `max_rows` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkLayout {
    pub max_rows: usize,
}

impl WorkLayout {
    /// The output of the `fc` part `j` (`f32`, rows of 2304).
    pub fn fc_out(&self, j: usize) -> usize {
        j * self.max_rows * HIDDEN * 4
    }
    pub fn ctx(&self) -> usize {
        self.fc_out(TAPS)
    }
    pub fn ctx_rf(&self) -> usize {
        self.ctx() + self.max_rows * HIDDEN * 4
    }
    /// The output of the K/V matmul of layer `l` (`f32`, rows of 2048: the keys, then the values). 16-byte aligned, as
    /// `OP_DF_KV` loads `float4`.
    pub fn kv_out(&self, l: usize) -> usize {
        (self.ctx_rf() + self.max_rows * 4).next_multiple_of(256) + l * self.max_rows * KV_WIDTH * 4
    }
    pub fn bytes(&self) -> usize {
        self.kv_out(LAYERS)
    }
}

/// The scratch of the matmuls of a commit, in floats from the start of the ring's scratch: each matmul has its own
/// counters and partials, so the 4 `fc` parts, and the 5 K/V matmuls, run side by side.
fn scratch_offsets(max_rows: usize) -> Result<(Vec<usize>, usize), String> {
    let fc = MatmulShape::new(HIDDEN, HIDDEN)?.scratch_floats(max_rows);
    let kv = MatmulShape::new(KV_WIDTH, HIDDEN)?.scratch_floats(max_rows);
    let mut at = 0;
    let mut out = Vec::new();
    for size in std::iter::repeat_n(fc, TAPS).chain(std::iter::repeat_n(kv, LAYERS)) {
        out.push(at);
        at += size.next_multiple_of(64);
    }
    Ok((out, at))
}

/// A message when `address` is 0 or not a multiple of `align`, which a kernel of the commit would trap on.
fn address_problem(what: &str, address: u64, align: u64) -> Option<String> {
    (address == 0 || !address.is_multiple_of(align)).then(|| {
        format!(
            "{what} is at {address:#x}, and the drafter's kernels need a nonzero address that is a multiple of {align}. \
             This is a defect of the allocation: report it"
        )
    })
}

/// The task tables of the drafter: the norm of the 4th `fc` part, the norm of the K/V matmuls (`hidden_norm`), and the
/// table of `OP_DF_KV`. They do not depend on the rows.
const TABLE_FC_NORM: usize = 0;
const TABLE_KV_NORM: usize = 1;
const TABLE_DF_KV: usize = 2;
const TABLES: usize = 3;

/// The drafter on one device: its weights, its ring, the context rings of the slots and the buffers of a commit.
pub struct Drafter<'d> {
    dev: &'d CudaDevice,
    pub weights: DrafterWeights<'d>,
    ring: Ring<'d>,
    /// The context rings of all slots, one after the other (`DRAFT_RING_BYTES` each).
    rings: Dev<'d>,
    slots: usize,
    params: Dev<'d>,
    tables: Dev<'d>,
    work: Dev<'d>,
    layout: WorkLayout,
    scratch: Vec<usize>,
    taps: TapSource,
    /// The list of each count of rows that has run. The list of `loaded` is in the ring.
    built: HashMap<usize, RingList>,
    loaded: Option<usize>,
    /// The width of the launches. 48 is the width of the GPU.
    pub grid: u32,
    /// The count of commits that ran, and the wall time of the last one.
    pub commits: u64,
    pub last_wall: Duration,
}

impl<'d> Drafter<'d> {
    /// Load the drafter of the folder `dir` onto `dev` (which must hold the drafter cubin), with context rings for
    /// `slots` slots and commits of up to `taps.max_rows` rows. The rings start at zeros.
    pub fn open(dev: &'d CudaDevice, dir: &std::path::Path, slots: usize, taps: TapSource) -> Result<Self, String> {
        if !dev.has_drafter_kernel() {
            return Err(
                "the device holds no drafter cubin. Call `load_drafter_cubin` before the drafter opens".to_owned(),
            );
        }
        if slots == 0 || taps.region == 0 || taps.final_norm == 0 || taps.max_rows == 0 {
            return Err(format!(
                "a drafter needs at least 1 slot and a tap region with rows ({slots} slots, {taps:?}). Open the pass with \
                 Pass::open_with_taps"
            ));
        }
        if taps.max_rows > nagaya_mk_cuda::repack::MAX_ROWS {
            return Err(format!(
                "a commit takes at most {} rows, and the tap region holds {}",
                nagaya_mk_cuda::repack::MAX_ROWS,
                taps.max_rows
            ));
        }
        if let Some(problem) = address_problem("the tap region", taps.region, 16)
            .or_else(|| address_problem("the final norm", taps.final_norm, 4))
        {
            return Err(problem);
        }
        let weights = DrafterWeights::load(dev, dir)?;
        let layout = WorkLayout {
            max_rows: taps.max_rows,
        };
        let (scratch, scratch_floats) = scratch_offsets(taps.max_rows)?;
        let ring = Ring::new(dev, scratch_floats, false)?;
        ring.zero_device()?;
        let rings = Dev::alloc(dev, slots * DRAFT_RING_BYTES)?;
        rings.zero()?;
        let params = Dev::alloc(dev, std::mem::size_of::<DraftParams>())?;
        params.zero()?;
        let tables = Dev::alloc(dev, TABLES * std::mem::size_of::<MkTaskTable>())?;
        // The kernel traps on a table that is not 128-byte aligned and on a params block that is not 64-byte aligned.
        if let Some(problem) = address_problem("the task tables", tables.ptr(), 128)
            .or_else(|| address_problem("the params block", params.ptr(), 64))
        {
            return Err(problem);
        }
        let mut all = [MkTaskTable::default(); TABLES];
        all[TABLE_FC_NORM].ptr[MATMUL_TABLE_NORM_WEIGHT] = taps.final_norm;
        all[TABLE_KV_NORM].ptr[MATMUL_TABLE_NORM_WEIGHT] = weights.hidden_norm.ptr();
        for (l, layer) in weights.layers.iter().enumerate() {
            all[TABLE_DF_KV].ptr[DF_KV_TABLE_K_NORM + l] = layer.k_norm.ptr();
        }
        all[TABLE_DF_KV].ptr[DF_KV_TABLE_INV_FREQ] = weights.inv_freq.ptr();
        // SAFETY: `MkTaskTable` is `repr(C)` plain data of pointers.
        let table_bytes = unsafe { std::slice::from_raw_parts(all.as_ptr().cast::<u8>(), std::mem::size_of_val(&all)) };
        tables.write(0, table_bytes)?;
        let work = Dev::alloc(dev, layout.bytes())?;
        Ok(Self {
            dev,
            weights,
            ring,
            rings,
            slots,
            params,
            tables,
            work,
            layout,
            scratch,
            taps,
            built: HashMap::new(),
            loaded: None,
            grid: dev.sm_count(),
            commits: 0,
            last_wall: Duration::ZERO,
        })
    }

    /// The device address of the context ring of `slot`.
    pub fn ring_of(&self, slot: usize) -> u64 {
        self.rings.ptr() + (slot * DRAFT_RING_BYTES) as u64
    }

    fn table(&self, index: usize) -> u64 {
        self.tables.ptr() + (index * std::mem::size_of::<MkTaskTable>()) as u64
    }

    /// The 11 tasks of a commit of `rows` rows.
    fn commit_tasks(&self, rows: usize) -> Result<Vec<Task>, String> {
        let work = self.work.ptr();
        let at = |offset: usize| work + offset as u64;
        let scratch = |i: usize| self.ring.scratch() + (self.scratch[i] * 4) as u64;
        let fc = MatmulShape::new(HIDDEN, HIDDEN)?;
        let kv = MatmulShape::new(KV_WIDTH, HIDDEN)?;
        let mut list = Vec::new();
        for j in 0..TAPS {
            let x = self.taps.region + tap_plane_offset(j, self.taps.max_rows) as u64;
            let y = at(self.layout.fc_out(j));
            let mut desc = fc.descriptor(rows, x, self.weights.fc[j].ptr(), y, scratch(j))?;
            let mut task = Task::with_items(desc);
            if j == TAPS - 1 {
                // The 4th feature is the final-norm output: `w[k] * (F[k] * rf)` in the prologue.
                let rf = self.taps.region + tap_rf_offset(self.taps.max_rows) as u64;
                desc.flags = FLAG_NORM;
                desc.e = rf;
                desc.d = self.table(TABLE_FC_NORM);
                task = Task::with_items(desc).reads(rf, rows * 4);
            }
            list.push(
                task.reads(x, rows * HIDDEN * 4)
                    .writes(y, rows * HIDDEN * 4)
                    .writes(scratch(j), fc.scratch_floats(rows) * 4),
            );
        }
        let plane = (self.layout.max_rows * HIDDEN) as u32;
        let mut ctx_task = Task::with_items(MkTaskDescriptor {
            opcode: OP_DF_CTX,
            items: rows as u32,
            rows: rows as u32,
            a: at(self.layout.fc_out(0)),
            n: plane,
            c: at(self.layout.ctx()),
            e: at(self.layout.ctx_rf()),
            k: HIDDEN as u32,
            ..Default::default()
        });
        for j in 0..TAPS {
            ctx_task = ctx_task.reads(at(self.layout.fc_out(j)), rows * HIDDEN * 4);
        }
        list.push(
            ctx_task
                .writes(at(self.layout.ctx()), rows * HIDDEN * 4)
                .writes(at(self.layout.ctx_rf()), rows * 4),
        );
        for l in 0..LAYERS {
            let y = at(self.layout.kv_out(l));
            let mut desc = kv.descriptor(
                rows,
                at(self.layout.ctx()),
                self.weights.kv_rows(l),
                y,
                scratch(TAPS + l),
            )?;
            desc.flags = FLAG_NORM;
            desc.e = at(self.layout.ctx_rf());
            desc.d = self.table(TABLE_KV_NORM);
            list.push(
                Task::with_items(desc)
                    .reads(at(self.layout.ctx()), rows * HIDDEN * 4)
                    .reads(at(self.layout.ctx_rf()), rows * 4)
                    .writes(y, rows * KV_WIDTH * 4)
                    .writes(scratch(TAPS + l), kv.scratch_floats(rows) * 4),
            );
        }
        let mut kv_task = Task::with_items(MkTaskDescriptor {
            opcode: OP_DF_KV,
            items: (LAYERS * rows) as u32,
            rows: rows as u32,
            a: at(self.layout.kv_out(0)),
            n: (self.layout.max_rows * KV_WIDTH) as u32,
            d: self.table(TABLE_DF_KV),
            e: self.params.ptr(),
            k: KV_WIDTH as u32,
            ..Default::default()
        })
        .reads(self.params.ptr(), std::mem::size_of::<DraftParams>());
        for l in 0..LAYERS {
            kv_task = kv_task.reads(at(self.layout.kv_out(l)), rows * KV_WIDTH * 4);
        }
        // The slot's ring comes from the params block, so the task declares the rings of all slots.
        list.push(kv_task.writes(self.rings.ptr(), self.rings.bytes()));
        Ok(list)
    }

    /// Put the list of a commit of `rows` rows in the ring: the list that an earlier commit built, or a new one.
    fn activate(&mut self, rows: usize) -> Result<(), String> {
        if self.loaded == Some(rows) {
            return Ok(());
        }
        if let Some(old) = self.loaded.take() {
            self.built.insert(old, self.ring.take_list());
        }
        match self.built.remove(&rows) {
            Some(list) => self.ring.put_list(list),
            None => {
                let tasks = self.commit_tasks(rows)?;
                self.ring.set(&tasks);
            }
        }
        self.loaded = Some(rows);
        Ok(())
    }

    /// Commit the `rows` rows that the last trunk pass wrote into the tap region, at positions `pos0 ..`, into the
    /// context ring of `slot`: ring row `p % DRAFT_RING_ROWS` of each position `p`. The caller names the pass whose taps
    /// the region holds (`drafter::context::Pending`).
    pub fn commit(&mut self, slot: usize, pos0: u64, rows: usize) -> Result<(), String> {
        if slot >= self.slots {
            return Err(format!(
                "the drafter has context rings for {} slots, and the commit names slot {slot}",
                self.slots
            ));
        }
        if rows == 0 || rows > self.taps.max_rows {
            return Err(format!(
                "a commit takes 1 to {} rows (the rows of the tap region), and this one has {rows}",
                self.taps.max_rows
            ));
        }
        if pos0 + rows as u64 > u64::from(u32::MAX) {
            return Err(format!(
                "the positions {pos0} + {rows} of the commit do not fit in 32 bits"
            ));
        }
        let commit_pos0 = pos0 as u32;
        let started = Instant::now();
        self.activate(rows)?;
        let params = DraftParams {
            commit_pos0,
            commit_rows: rows as u32,
            commit_ring: self.ring_of(slot),
            ..Default::default()
        };
        // SAFETY: `DraftParams` is `repr(C)` plain data.
        let bytes =
            unsafe { std::slice::from_raw_parts((&raw const params).cast::<u8>(), std::mem::size_of::<DraftParams>()) };
        self.params.write(0, bytes)?;
        let shared = self.dev.max_drafter_dynamic_shared_bytes()?;
        // SAFETY: every address of the list is a live buffer of the drafter, of its weights, or of the tap region and
        // the final norm of the trunk's pass, which outlive the drafter (the engine drops the drafter first).
        unsafe { self.ring.run_drafter_grid(self.grid, shared) }
            .map_err(|e| format!("the drafter's commit of {rows} rows of slot {slot} at {pos0} failed: {e}"))?;
        self.commits += 1;
        self.last_wall = started.elapsed();
        Ok(())
    }

    /// The bytes of the context ring of `slot` (`[layer][K | V][kv head][row][128]`, `bf16`). For tests and gates.
    pub fn ring_bytes(&self, slot: usize) -> Result<Vec<u8>, String> {
        if slot >= self.slots {
            return Err(format!("the drafter has no slot {slot}"));
        }
        self.rings.read(slot * DRAFT_RING_BYTES, DRAFT_RING_BYTES)
    }

    /// Set the context rings of all slots to zeros. A gate uses it, so that a row that a commit did not write shows.
    #[doc(hidden)]
    pub fn zero_rings(&self) -> Result<(), String> {
        self.rings.zero()
    }

    /// The count of tasks of the loaded list at the width of the drafter, with the JOINs that the graph put in.
    pub fn planned_tasks(&self) -> usize {
        self.ring.planned(self.grid).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_of_zero_or_off_its_alignment_is_refused() {
        assert_eq!(address_problem("x", 256, 128), None);
        assert!(
            address_problem("the task tables", 64, 128)
                .unwrap()
                .contains("multiple of 128")
        );
        assert!(
            address_problem("the tap region", 0, 16)
                .unwrap()
                .contains("the tap region is at 0x0")
        );
    }

    #[test]
    fn the_work_buffers_do_not_overlap_and_the_kv_outputs_are_16_byte_aligned() {
        let w = WorkLayout { max_rows: 512 };
        assert_eq!(w.fc_out(1), 512 * 2304 * 4);
        assert_eq!(w.ctx_rf(), 5 * 512 * 2304 * 4);
        assert!(w.kv_out(0) >= w.ctx_rf() + 512 * 4);
        for l in 0..LAYERS {
            assert_eq!(w.kv_out(l) % 16, 0);
        }
        assert_eq!(w.bytes(), w.kv_out(0) + 5 * 512 * 2048 * 4);
        let (offsets, total) = scratch_offsets(512).unwrap();
        assert_eq!(offsets.len(), 9);
        assert!(offsets.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(
            total,
            offsets[8]
                + MatmulShape::new(2048, 2304)
                    .unwrap()
                    .scratch_floats(512)
                    .next_multiple_of(64)
        );
    }
}
