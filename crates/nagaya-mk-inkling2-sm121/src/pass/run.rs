//! The tasks of one run of the pass (`cuda` feature): the ops of a layer in order, each with its descriptor, its task
//! table and the ranges that it reads and writes. The ranges give the waits (`nagaya_mk_cuda::graph`).
//!
//! This builder covers the runs with no messages. A task writes only its own regions of the scratch.

use nagaya_mk_cuda::attn::{AttnBuffers, AttnShape, CacheFormat, table as attn_table};
use nagaya_mk_cuda::experts::{QuantRowsLayout, route_pair_list_bytes, route_picks_bytes};
use nagaya_mk_cuda::outmix::{self, OutMixBuffers, OutMixShape, OutMixTable};
use nagaya_mk_cuda::proj::ProjLayout;
use nagaya_mk_cuda::protocol::{FLAG_ROWS, MkTaskTable, PROJ_TABLE_ROWS, RowTable, expert_pair_bound};
use nagaya_mk_cuda::repack::{DenseFormat, MatmulShape};
use nagaya_mk_cuda::ring::Task;

use super::arena::Arena;
use super::desc::{self, ExpertAddrs, GateInputs, MixShape, MixTable, ProjTable, RouteAddrs};
use super::layout::{Buf, RunPlan, ScratchKind, ScratchLayout, TaskKind};
use super::slot::{RunSlot, conv_ring_bytes};
use super::weights::{LayerWeights, expert_format};
use crate::spec::{HIDDEN, INTERMEDIATE};

/// The task tables of a ring, in one device array. A task has the table at `base + 128 * index`.
pub struct TableSet {
    base: u64,
    capacity: usize,
    tables: Vec<MkTaskTable>,
}

impl TableSet {
    /// A set over the device array at `base`, which has room for `capacity` tables.
    pub fn new(base: u64, capacity: usize) -> Self {
        Self {
            base,
            capacity,
            tables: Vec::new(),
        }
    }

    /// Add a table. The result is its device address.
    pub fn add(&mut self, table: MkTaskTable) -> Result<u64, String> {
        if self.tables.len() >= self.capacity {
            return Err(format!(
                "the ring has room for {} task tables. Make the array of tables larger",
                self.capacity
            ));
        }
        self.tables.push(table);
        Ok(self.base + 128 * (self.tables.len() as u64 - 1))
    }

    /// Add a table of rows. It takes `batch::ROW_TABLE_TABLES` tables in a row, and the result is its device address.
    pub fn add_row_table(&mut self, table: &RowTable) -> Result<u64, String> {
        let parts = super::batch::row_table_tables(table);
        if self.tables.len() + parts.len() > self.capacity {
            return Err(format!(
                "the ring has room for {} task tables. Make the array of tables larger",
                self.capacity
            ));
        }
        let at = self.base + 128 * self.tables.len() as u64;
        self.tables.extend(parts);
        Ok(at)
    }

    /// The tables, in the order of their addresses.
    pub fn host(&self) -> &[MkTaskTable] {
        &self.tables
    }

    pub fn len(&self) -> usize {
        self.tables.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }
}

/// The rows of a step, the position of its first row, and the order of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepShape {
    pub rows: usize,
    pub pos0: usize,
    /// A verify block (`Pass::run_verify`): each row takes the bits of a call of 1 row at its position. The attention is
    /// one task of 1 row for each row, at the position `pos0 + r` on the slot of the step; every other op is the op of a
    /// block, which gives each row of a block of at most `batch::MAX_BATCH_ROWS` rows its bits of 1 row.
    pub decode_order: bool,
}

/// The rows of a batch in one run: the state of the run on the slot of each row, the position of each row, and the
/// device address of the table of rows (`RowTable`) of the run.
pub struct BatchRun<'a, 'd> {
    pub slots: Vec<&'a RunSlot<'d>>,
    pub positions: Vec<usize>,
    pub row_table: u64,
}

/// What a run reads and writes outside its own tables.
pub struct RunEnv<'a, 'd> {
    pub weights: &'a LayerWeights<'d>,
    /// The state of the run on the slot of the step, or of the first row of a batch.
    pub slot: &'a RunSlot<'d>,
    /// A batch of decode rows, one token on each slot: the ops that hold the state of a slot take the rows form
    /// (`FLAG_ROWS`), and the attention is one task of 1 row for each row. `None` for a block on one slot.
    pub batch: Option<BatchRun<'a, 'd>>,
    pub arena: &'a Arena<'d>,
    /// The device address of the scratch of the ring, and the offsets of its regions.
    pub scratch: u64,
    pub scratch_layout: &'a ScratchLayout,
    pub format: CacheFormat,
    pub dense: DenseFormat,
    /// The device address of the message queries of the layer (`f32`, `[4][2304]`), or 0 for a layer with none.
    pub message_queries: u64,
    /// The device holds a block cubin, so a call of more than `BLOCK_KERNEL_ROWS_ABOVE` rows runs in its kernel, and
    /// its tasks can have the forms that only that kernel takes.
    pub block_kernel: bool,
}

impl RunEnv<'_, '_> {
    fn region(&self, kind: ScratchKind) -> (u64, usize) {
        (
            self.scratch + self.scratch_layout.offset(kind) as u64,
            self.scratch_layout.bytes(kind),
        )
    }

    /// The address and the bytes of a buffer, and of its row factors.
    fn buf(&self, buf: Buf) -> (u64, usize) {
        (self.arena.addr(buf), self.arena.layout.place(buf).bytes)
    }

    fn rf(&self, buf: Buf, rows: usize) -> (u64, usize) {
        let per = if matches!(buf, Buf::A | Buf::U) { 3 } else { 1 };
        (self.arena.rf(buf), per * rows * 4)
    }
}

/// The scratch bytes that a descriptor names with `floats` floats must fit in the region.
fn fits(kind: ScratchKind, floats: usize, region: usize) -> Result<(), String> {
    if floats * 4 > region {
        return Err(format!(
            "the op of {kind:?} needs {} bytes of scratch, and its region has {region}. Make the scratch layout for more rows",
            floats * 4
        ));
    }
    Ok(())
}

fn add_reads(mut task: Task, spans: &[(u64, usize)]) -> Task {
    for (at, bytes) in spans {
        task = task.reads(*at, *bytes);
    }
    task
}

fn add_writes(mut task: Task, spans: &[(u64, usize)]) -> Task {
    for (at, bytes) in spans {
        task = task.writes(*at, *bytes);
    }
    task
}

/// A block of more rows than this runs in the block form of PROJ (`FLAG_BLOCK_FORM`, for 17 to 512 rows).
pub const BLOCK_FORM_ROWS_ABOVE: usize = 16;

/// A call of more rows than this runs in the kernel of the block cubin, when the device holds one
/// (`CudaDevice::load_block_cubin`). The kernel is a function of the count of rows only, and each kernel gives the same
/// bits, so a row keeps its bits at each count of rows.
pub const BLOCK_KERNEL_ROWS_ABOVE: usize = 16;

/// The tasks of the run `plan`, in order, for a step of `shape`.
pub fn run_tasks(
    plan: &RunPlan,
    shape: &StepShape,
    env: &RunEnv<'_, '_>,
    tables: &mut TableSet,
) -> Result<Vec<(TaskKind, Task)>, String> {
    if plan.messages && env.message_queries == 0 {
        return Err(format!(
            "the run {} has messages, and the environment has no message queries. Give the queries of the layer",
            plan.run
        ));
    }
    let rows = shape.rows;
    if shape.decode_order && (env.batch.is_some() || rows > super::batch::MAX_BATCH_ROWS) {
        return Err(format!(
            "a verify block runs 1 to {} rows on one slot, and this step has {rows} rows{}",
            super::batch::MAX_BATCH_ROWS,
            if env.batch.is_some() { " in a batch" } else { "" }
        ));
    }
    if let Some(b) = &env.batch
        && (b.slots.len() != rows || b.positions.len() != rows || shape.pos0 != 0 || b.row_table == 0)
    {
        return Err(format!(
            "a batch of {rows} rows names {} slots and {} positions, at pos0 {} and a table of rows at {:#x}. \
             Name one slot and one position for each row, pos0 0 and a table",
            b.slots.len(),
            b.positions.len(),
            shape.pos0,
            b.row_table
        ));
    }
    // The states of the step: the slot of the step, or the slot of each row of a batch.
    let states: Vec<&RunSlot<'_>> = match &env.batch {
        Some(b) => b.slots.clone(),
        None => vec![env.slot],
    };
    let rows_flag = if env.batch.is_some() { FLAG_ROWS } else { 0 };
    let w = env.weights;
    let a = env.arena;
    let mut out: Vec<(TaskKind, Task)> = Vec::new();
    let row_bytes = rows * HIDDEN * 4;

    // The row that PROJ reads: the input row on layer 0, else the first output of the attention mix.
    let u_row = |i: usize| a.addr(Buf::U) + (i * row_bytes) as u64;
    let u_rf = |i: usize| a.rf(Buf::U) + (i * rows * 4) as u64;
    let (proj_x, proj_rf, proj_inputs): ([u64; 3], [u64; 3], Vec<(u64, usize)>) = if plan.messages {
        // The three gated inputs: the query, the key and the value.
        (
            std::array::from_fn(u_row),
            std::array::from_fn(u_rf),
            vec![env.buf(Buf::U), env.rf(Buf::U, rows)],
        )
    } else if plan.layer == 0 {
        let x = a.addr(plan.x_in);
        let rf = a.rf(plan.x_in);
        ([x; 3], [rf; 3], vec![env.buf(plan.x_in), env.rf(plan.x_in, rows)])
    } else {
        let queries = if plan.full { 3 } else { 1 };
        let x: [u64; 3] = std::array::from_fn(|i| a.addr(Buf::A) + (i.min(queries - 1) * row_bytes) as u64);
        let rf: [u64; 3] = std::array::from_fn(|i| a.rf(Buf::A) + (i.min(queries - 1) * rows * 4) as u64);
        (x, rf, vec![env.buf(Buf::A), env.rf(Buf::A, rows)])
    };

    // MIX: the attention residual over the stack of the block outputs and the input row.
    if plan.layer > 0 {
        let queries = if plan.full { 3 } else { 1 };
        let mix_shape = MixShape {
            rows,
            queries,
            depth: plan.depth_attn(),
            message_queries: if plan.messages { 4 } else { 0 },
        };
        let stack: Vec<(u64, u64)> = plan.stack_attn.iter().map(|b| (a.addr(*b), a.rf(*b))).collect();
        let query = w
            .attn_queries
            .as_ref()
            .ok_or_else(|| format!("layer {} has no attention queries. Load the weights again", plan.layer))?
            .ptr();
        let table = tables.add(
            MixTable {
                stack,
                message: plan.p.iter().chain(&plan.y).map(|b| (a.addr(*b), a.rf(*b))).collect(),
                queries: query,
                message_queries: env.message_queries,
            }
            .build()?,
        )?;
        let (m, m_rf) = if plan.messages {
            (a.addr(Buf::M), a.rf(Buf::M))
        } else {
            (0, 0)
        };
        let d = desc::mix(&mix_shape, a.addr(Buf::A), a.rf(Buf::A), m, m_rf, table)?;
        let mut reads: Vec<(u64, usize)> = plan.stack_attn.iter().map(|b| env.buf(*b)).collect();
        reads.extend(plan.stack_attn.iter().map(|b| env.rf(*b, rows)));
        for b in plan.p.iter().chain(&plan.y) {
            reads.push(env.buf(*b));
            reads.push(env.rf(*b, rows));
        }
        let task = add_reads(Task::with_items(d), &reads);
        let mut writes = vec![env.buf(Buf::A), env.rf(Buf::A, rows)];
        if plan.messages {
            writes.extend([env.buf(Buf::M), env.rf(Buf::M, rows)]);
        }
        out.push((TaskKind::Mix, add_writes(task, &writes)));
    }

    // The three message gates of the attention inputs: a gate blends the row of its query with its message.
    if plan.messages {
        let queries = if plan.full { 3 } else { 1 };
        let inputs: Vec<GateInputs> = (0..3)
            .map(|i| GateInputs {
                a: a.addr(Buf::A) + (i.min(queries - 1) * row_bytes) as u64,
                m: a.addr(Buf::M) + (i * row_bytes) as u64,
                a_rf: a.rf(Buf::A) + (i.min(queries - 1) * rows * 4) as u64,
                m_rf: a.rf(Buf::M) + (i * rows * 4) as u64,
            })
            .collect();
        let gate_down = w
            .gate_down
            .as_ref()
            .ok_or_else(|| format!("layer {} has no gates", plan.layer))?;
        let gate_up = w
            .gate_up
            .as_ref()
            .ok_or_else(|| format!("layer {} has no gates", plan.layer))?;
        let g = a.addr(Buf::G);
        let g_bytes = a.layout.place(Buf::G).bytes;
        {
            let (scratch, region) = env.region(ScratchKind::GateDown3);
            fits(ScratchKind::GateDown3, 16 + 3 * 24 * rows * 16, region)?;
            let table = tables.add(desc::gate_down_table(&inputs)?)?;
            let d = desc::gate_down(rows, 3, gate_down.ptr(), g, scratch, table)?;
            let task = add_reads(
                Task::with_items(d),
                &[
                    env.buf(Buf::A),
                    env.rf(Buf::A, rows),
                    env.buf(Buf::M),
                    env.rf(Buf::M, rows),
                ],
            );
            out.push((
                TaskKind::GateDown3,
                add_writes(task, &[(g, g_bytes), (scratch, region)]),
            ));
        }
        {
            let (scratch, region) = env.region(ScratchKind::GateUp3);
            fits(ScratchKind::GateUp3, 4 + 3 * 36 * rows, region)?;
            let outputs: Vec<(u64, u64)> = (0..3).map(|i| (u_row(i), u_rf(i))).collect();
            let table = tables.add(desc::gate_up_table(&inputs, &outputs, None)?)?;
            let d = desc::gate_up(rows, 3, g, gate_up.ptr(), None, scratch, table)?;
            let task = add_reads(
                Task::with_items(d),
                &[
                    (g, g_bytes),
                    env.buf(Buf::A),
                    env.buf(Buf::M),
                    env.rf(Buf::A, rows),
                    env.rf(Buf::M, rows),
                ],
            );
            out.push((
                TaskKind::GateUp3,
                add_writes(task, &[env.buf(Buf::U), env.rf(Buf::U, rows), (scratch, region)]),
            ));
        }
    }

    // PROJ.
    {
        let (scratch, region) = env.region(ScratchKind::Proj);
        let layout = desc::proj_layout(plan.full);
        fits(ScratchKind::Proj, layout.scratch_floats(rows), region)?;
        let norm = |i: usize| w.input_norms[i.min(w.input_norms.len() - 1)].ptr();
        // The rows form keeps the pointers of the first row in the slots of the state and the planes, and the table of
        // rows in `PROJ_TABLE_ROWS`.
        let mut proj_table = ProjTable {
            norms: [norm(0), norm(1), norm(2)],
            x: [proj_x[1], proj_x[2]],
            rf: [proj_rf[1], proj_rf[2]],
            q_scale: w.q_scale.ptr(),
            rel_scale: w.rel_scale.ptr(),
            conv: [w.k_conv.ptr(), w.v_conv.ptr()],
            state: [env.slot.conv_ptr(0), env.slot.conv_ptr(1)],
            planes: [env.slot.k_plane.ptr(), env.slot.v_plane.ptr()],
        }
        .build()?;
        if let Some(b) = &env.batch {
            proj_table.ptr[PROJ_TABLE_ROWS] = b.row_table;
        }
        let table = tables.add(proj_table)?;
        // A prefill block of 17 to 512 rows runs in the block form in bf16; MXFP8 uses the unified mm_item_partials.
        let build = if env.dense == DenseFormat::Bf16 && rows > BLOCK_FORM_ROWS_ABOVE {
            fits(ScratchKind::Proj, layout.block_scratch_floats(rows), region)?;
            ProjLayout::descriptor_block
        } else {
            ProjLayout::descriptor
        };
        let mut d = build(
            &layout,
            rows,
            shape.pos0 as u32,
            env.slot.plane_rows as u32,
            env.format,
            proj_x[0],
            w.j.ptr(),
            a.addr(Buf::ProjOut),
            table,
            proj_rf[0],
            scratch,
        )?;
        d.item_bytes = layout.shape().item_bytes_for(env.dense) as u32;
        d.flags |= rows_flag;
        let task = add_reads(Task::with_items(d), &proj_inputs);
        let mut writes = vec![env.buf(Buf::ProjOut)];
        for s in &states {
            writes.extend([
                (s.k_plane.ptr(), s.k_plane.bytes()),
                (s.v_plane.ptr(), s.v_plane.bytes()),
                (s.conv_ptr(0), conv_ring_bytes(0)),
                (s.conv_ptr(1), conv_ring_bytes(1)),
            ]);
        }
        writes.push((scratch, region));
        out.push((TaskKind::Proj, add_writes(task, &writes)));
    }

    // ATTN of a batch or of a verify block: one task of 1 row for each row, the task of the same row in a call of 1 row.
    // Task `r` reads the outputs of PROJ and the planes of its slot, and writes its row of `AttnOut` and its own region of
    // the scratch, so the tasks run side by side. In a verify block every row is on the slot of the step, at `pos0 + r`:
    // PROJ of the block wrote the keys and values of all its rows before, and the task of row `r` reads only the keys up
    // to its own position. A sliding plane holds `RING_ALLOC` rows, at least the window and a block, so the rows after
    // `r` overwrite no key of its window.
    let row_attn: Option<Vec<(&RunSlot<'_>, usize)>> = match &env.batch {
        Some(b) => Some(b.slots.iter().copied().zip(b.positions.iter().copied()).collect()),
        None if shape.decode_order => Some((0..rows).map(|r| (env.slot, shape.pos0 + r)).collect()),
        None => None,
    };
    if let Some(row_attn) = &row_attn {
        let q_all = a.addr(Buf::ProjOut);
        for (r, (s, pos)) in row_attn.iter().enumerate() {
            let (offset, region) = env.scratch_layout.attn_row(r);
            let scratch = env.scratch + offset as u64;
            let attn_shape = super::batch::row_attn_shape(*pos, s.window, s.plane_rows, env.format, region)?;
            let q = q_all + (r * 3072 * 4) as u64;
            let rel = q_all + ((rows * 3072 + r * 384) * 4) as u64;
            let sinks = q_all + ((rows * 3456 + r * 24) * 4) as u64;
            let gate = q_all + ((rows * 3480 + r * 3072) * 4) as u64;
            let table = tables.add(attn_table(rel, sinks, gate, w.rel_proj.ptr()))?;
            let out_row = (a.addr(Buf::AttnOut) + (r * 3072 * 4) as u64, 3072 * 4);
            let d = attn_shape.descriptor(&AttnBuffers {
                q,
                k: s.k_plane.ptr(),
                v: s.v_plane.ptr(),
                out: out_row.0,
                scratch,
                table,
            });
            let task = add_reads(
                Task::with_items(d),
                &[
                    env.buf(Buf::ProjOut),
                    (s.k_plane.ptr(), s.k_plane.bytes()),
                    (s.v_plane.ptr(), s.v_plane.bytes()),
                ],
            );
            out.push((TaskKind::Attn, add_writes(task, &[out_row, (scratch, region)])));
        }
    }

    // ATTN of a block.
    if row_attn.is_none() {
        // The scratch of a block: the start of the region, before the regions of the rows (`ScratchLayout::attn_block`).
        let (offset, region) = env.scratch_layout.attn_block();
        let scratch = env.scratch + offset as u64;
        let attn_shape = AttnShape::new(rows, shape.pos0, env.slot.window, env.slot.plane_rows, env.format)?;
        fits(
            ScratchKind::Attn,
            attn_shape.scratch_floats(),
            region.max(attn_shape.scratch_floats() * 4),
        )?;
        if attn_shape.scratch_floats() * 4 > region {
            return Err(format!(
                "the attention of {rows} rows at position {} needs {} bytes of scratch, and its region has {region}. \
                 Make the scratch layout for a longer slot",
                shape.pos0,
                attn_shape.scratch_floats() * 4
            ));
        }
        let q = a.addr(Buf::ProjOut);
        let rel = q + (rows * 3072 * 4) as u64;
        let sinks = q + (rows * 3456 * 4) as u64;
        let gate = q + (rows * 3480 * 4) as u64;
        let table = tables.add(attn_table(rel, sinks, gate, w.rel_proj.ptr()))?;
        let d = attn_shape.descriptor(&AttnBuffers {
            q,
            k: env.slot.k_plane.ptr(),
            v: env.slot.v_plane.ptr(),
            out: a.addr(Buf::AttnOut),
            scratch,
            table,
        });
        let task = add_reads(
            Task::with_items(d),
            &[
                env.buf(Buf::ProjOut),
                (env.slot.k_plane.ptr(), env.slot.k_plane.bytes()),
                (env.slot.v_plane.ptr(), env.slot.v_plane.bytes()),
            ],
        );
        let writes = [env.buf(Buf::AttnOut), (scratch, region)];
        out.push((TaskKind::Attn, add_writes(task, &writes)));
    }

    // OUT_MIX.
    {
        let (scratch, region) = env.region(ScratchKind::OutMix);
        let depth = plan.depth_mlp();
        // A block of `outmix::SPLIT_MIN_ROWS` rows or more splits the matmul of `wo` into its own task in the block form: the raw sums keep the
        // bits of the fused op, and the block form reads `x` once for 8 tiles (`outmix::SPLIT_MIN_ROWS`).
        // The position indexes the conv ring; a batch (rows form) reads the position of each row from its table of rows.
        let om = OutMixShape::new(rows, depth, !plan.first_of_block, !plan.messages)?
            .with_split(env.dense == DenseFormat::Bf16 && rows >= outmix::SPLIT_MIN_ROWS)
            .with_pos0(shape.pos0);
        fits(ScratchKind::OutMix, outmix::scratch_floats(rows), region)?;
        let planes: Vec<(u64, u64)> = plan.stack_mlp[..depth - 1]
            .iter()
            .map(|b| (a.addr(*b), a.rf(*b)))
            .collect();
        let table = tables.add(
            OutMixTable {
                planes,
                r_rf: a.rf(Buf::R),
                r: a.addr(Buf::R),
                conv_weight: w.attn_conv.ptr(),
                conv_state: env.batch.as_ref().map_or(env.slot.conv_ptr(2), |b| b.row_table),
                norm_weight: if plan.messages { 0 } else { w.mlp_norm.ptr() },
                out: a.addr(Buf::EOut),
                query: w.mlp_query.ptr(),
            }
            .table()?,
        )?;
        let x = if plan.first_of_block { 0 } else { a.addr(plan.x_in) };
        let buffers = OutMixBuffers {
            attn: a.addr(Buf::AttnOut),
            packed: w.wo.ptr(),
            r: a.addr(Buf::R),
            x,
            scratch,
            table,
        };
        let mut d = om.descriptor(&buffers)?;
        d.flags |= rows_flag;
        if !om.split {
            d.item_bytes = MatmulShape::new(HIDDEN, 3072)?.item_bytes_for(env.dense) as u32;
        }
        // The raw sums of the split form sit in the scratch of this op, `[row][2304]`. The matmul task writes them and the
        // task of the convolution reads them. Both name the range, and the task of the convolution also writes the whole
        // region, so a later run that reuses the region waits for both.
        // The range is the output of the matmul descriptor: one source for the address and the size.
        let mut reads = vec![env.buf(Buf::AttnOut)];
        if om.split {
            let m = om.matmul_descriptor(&buffers)?;
            let raw = (m.c, rows * m.n as usize * 4);
            let matmul = add_reads(Task::with_items(m), &[env.buf(Buf::AttnOut)]);
            out.push((TaskKind::OutMatmul, add_writes(matmul, &[raw])));
            reads = vec![raw];
        }
        for b in &plan.stack_mlp[..depth - 1] {
            reads.push(env.buf(*b));
            reads.push(env.rf(*b, rows));
        }
        if !plan.first_of_block {
            reads.push(env.buf(plan.x_in));
        }
        let task = add_reads(Task::with_items(d), &reads);
        let mut writes = vec![env.buf(Buf::R), env.rf(Buf::R, rows), env.buf(Buf::EOut)];
        writes.extend(states.iter().map(|s| (s.conv_ptr(2), conv_ring_bytes(2))));
        writes.push((scratch, region));
        out.push((TaskKind::OutMix, add_writes(task, &writes)));
    }

    let (_, h_off, rf_off) = a.layout.eout_parts();
    let format = expert_format(plan.layer);
    let h_e = a.addr(Buf::EOut) + h_off as u64;
    let h_e_span = (h_e, row_bytes);
    // The fourth gate blends the row `e` of the mlp mix with its message, and writes `h_e`, the input of the experts.
    if plan.messages {
        let e = a.addr(Buf::EOut);
        let inputs = [GateInputs {
            a: e,
            m: a.addr(Buf::M) + (3 * row_bytes) as u64,
            a_rf: a.addr(Buf::EOut) + rf_off as u64,
            m_rf: a.rf(Buf::M) + (3 * rows * 4) as u64,
        }];
        let gate_down = w
            .gate_down
            .as_ref()
            .ok_or_else(|| format!("layer {} has no gates", plan.layer))?;
        let gate_up = w
            .gate_up
            .as_ref()
            .ok_or_else(|| format!("layer {} has no gates", plan.layer))?;
        let down_per_gate = nagaya_mk_cuda::rows::gate_down_shape().packed_bytes() as u64;
        let up_per_gate = (nagaya_mk_cuda::rows::GATE_UP_TILES * nagaya_mk_cuda::rows::GATE_UP_ITEM_BYTES) as u64;
        let g4 = a.addr(Buf::G) + (3 * rows * 64 * 4) as u64;
        let g4_bytes = rows * 64 * 4;
        let e_spans = [
            (e, row_bytes),
            (a.addr(Buf::EOut) + rf_off as u64, rows * 4),
            (a.addr(Buf::M) + (3 * row_bytes) as u64, row_bytes),
            (a.rf(Buf::M) + (3 * rows * 4) as u64, rows * 4),
        ];
        {
            let (scratch, region) = env.region(ScratchKind::GateDownE);
            fits(ScratchKind::GateDownE, 16 + 24 * rows * 16, region)?;
            let table = tables.add(desc::gate_down_table(&inputs)?)?;
            let d = desc::gate_down(rows, 1, gate_down.ptr() + 3 * down_per_gate, g4, scratch, table)?;
            out.push((
                TaskKind::GateDownE,
                add_writes(
                    add_reads(Task::with_items(d), &e_spans),
                    &[(g4, g4_bytes), (scratch, region)],
                ),
            ));
        }
        {
            let (scratch, region) = env.region(ScratchKind::GateUpE);
            fits(ScratchKind::GateUpE, 4 + 36 * rows, region)?;
            let table = tables.add(desc::gate_up_table(
                &inputs,
                &[(u_row(0), u_rf(0))],
                Some(w.mlp_norm.ptr()),
            )?)?;
            let d = desc::gate_up(rows, 1, g4, gate_up.ptr() + 3 * up_per_gate, Some(h_e), scratch, table)?;
            let mut reads = vec![(g4, g4_bytes)];
            reads.extend(e_spans);
            out.push((
                TaskKind::GateUpE,
                add_writes(
                    add_reads(Task::with_items(d), &reads),
                    &[env.buf(Buf::U), env.rf(Buf::U, rows), h_e_span, (scratch, region)],
                ),
            ));
        }
    }
    // QUANT of h_e, and ROUTE of h_e, in parallel: they read the same rows and write other buffers.
    let xq_layout = QuantRowsLayout::new(format, rows, HIDDEN)?;
    out.push((
        TaskKind::Quant,
        add_writes(
            add_reads(
                Task::with_items(desc::quant(format, rows, HIDDEN, h_e, a.addr(Buf::Xq))?),
                &[h_e_span],
            ),
            &[(a.addr(Buf::Xq), xq_layout.bytes())],
        ),
    ));
    {
        let (scratch, region) = env.region(ScratchKind::Route);
        fits(
            ScratchKind::Route,
            nagaya_mk_cuda::experts::route_scratch_words(rows),
            region,
        )?;
        let table = tables.add(desc::route_table(w.router_bias.ptr())?)?;
        let d = desc::route(
            rows,
            &RouteAddrs {
                h: h_e,
                router: w.router.ptr(),
                picks: a.addr(Buf::Picks),
                pairs: a.addr(Buf::Pairs),
                scratch,
                table,
            },
        )?;
        out.push((
            TaskKind::Route,
            add_writes(
                add_reads(Task::with_items(d), &[h_e_span]),
                &[
                    (a.addr(Buf::Picks), route_picks_bytes(rows)),
                    (a.addr(Buf::Pairs), route_pair_list_bytes(rows)),
                    (scratch, region),
                ],
            ),
        ));
    }

    // UP: the gate and up matmul, the activation, and its quantization.
    let actq_layout = QuantRowsLayout::new(format, 8 * rows, INTERMEDIATE)?;
    let bank = &w.experts;
    {
        let (counters, region) = env.region(ScratchKind::Up);
        let table = tables.add(desc::up_table(
            bank.up_amax.as_ref().map(|d| d.ptr()),
            a.addr(Buf::Actq),
        )?)?;
        let d = desc::up(
            format,
            rows,
            rows,
            desc::up_tiles_per_item(rows),
            &ExpertAddrs {
                input: a.addr(Buf::Xq),
                bank: bank.up.ptr(),
                out: a.addr(Buf::Act),
                table,
                pairs: a.addr(Buf::Pairs),
                counters,
            },
            bank.up_denominator,
        )?;
        fits(ScratchKind::Up, expert_pair_bound(rows), region)?;
        out.push((
            TaskKind::Up,
            add_writes(
                add_reads(
                    Task::with_items(d),
                    &[
                        (a.addr(Buf::Xq), xq_layout.bytes()),
                        (a.addr(Buf::Pairs), route_pair_list_bytes(rows)),
                    ],
                ),
                &[
                    env.buf(Buf::Act),
                    (a.addr(Buf::Actq), actq_layout.bytes()),
                    (counters, region),
                ],
            ),
        ));
    }

    // DOWN: the down matmul, the slot sum, the conv of the mlp and the residual.
    {
        let (counters, region) = env.region(ScratchKind::Down);
        let table = tables.add(desc::down_table(
            bank.down_amax.as_ref().map(|d| d.ptr()),
            a.addr(Buf::R),
            w.mlp_conv.ptr(),
            env.batch.as_ref().map_or(env.slot.conv_ptr(3), |b| b.row_table),
            a.addr(plan.x_out),
            a.rf(plan.x_out),
        )?)?;
        fits(
            ScratchKind::Down,
            nagaya_mk_cuda::experts::down_scratch_words(HIDDEN, rows),
            region,
        )?;
        let mut d = desc::down(
            format,
            rows,
            desc::down_tiles_per_item(rows),
            env.block_kernel && rows > BLOCK_KERNEL_ROWS_ABOVE,
            shape.pos0,
            &ExpertAddrs {
                input: a.addr(Buf::Actq),
                bank: bank.down.ptr(),
                out: a.addr(Buf::Slots),
                table,
                pairs: a.addr(Buf::Pairs),
                counters,
            },
            bank.down_denominator,
        )?;
        d.flags |= rows_flag;
        let states_3: Vec<(u64, usize)> = states.iter().map(|s| (s.conv_ptr(3), conv_ring_bytes(3))).collect();
        let mut reads = vec![
            (a.addr(Buf::Actq), actq_layout.bytes()),
            (a.addr(Buf::Pairs), route_pair_list_bytes(rows)),
            env.buf(Buf::R),
        ];
        reads.extend(&states_3);
        let mut writes = vec![env.buf(Buf::Slots), env.buf(plan.x_out), env.rf(plan.x_out, rows)];
        writes.extend(&states_3);
        writes.push((counters, region));
        out.push((
            TaskKind::Down,
            add_writes(add_reads(Task::with_items(d), &reads), &writes),
        ));
    }
    Ok(out)
}
