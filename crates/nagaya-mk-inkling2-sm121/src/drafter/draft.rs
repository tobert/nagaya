//! The draft of a block (DFlash2 design 4.1 to 4.3, stages c2 and c3): the buffers of the 8 rows through the 5 layers,
//! the scratch of its merges, its task tables and its list of 70 tasks, and the result block.
//!
//! One draft runs, in one list of the drafter's ring (after the commit of the pending rows, when there are some):
//! `OP_EMBED` of the anchor and 7 mask tokens (the trunk's embedding and its norm); for each layer the 13 tasks named
//! in `ops_drafter.cuh`; the head (the trunk's unembedding with the drafter's `norm` and no softcap) and the selector
//! projection over the 7 mask rows; `OP_DF_TOPK`; `OP_DF_SELECT`. The positions and the ring of the slot live in the
//! params block, so the list is the same for every draft.
//!
//! The layout, the scratch and the params are host logic with tests and no GPU. The tables and the list need the
//! weights on the device (`cuda`).

use nagaya_mk_cuda::protocol::{
    ATTN_CHUNK_KEYS, DF_ATTN_CHUNKS, DF_ATTN_PARTIAL_FLOATS, DF_TOPK_CHUNKS, DRAFT_BLOCK, DRAFT_HEADS, DRAFT_KV_HEADS,
    DRAFT_RANK, DRAFT_STATUS_NOT_FINITE, DRAFT_STEPS, DRAFT_TOP_K, DraftParams, DraftResult,
};
use nagaya_mk_cuda::repack::MatmulShape;

use super::config::{HEAD_DIM, INTERMEDIATE, LAYERS, MASK_TOKEN, WINDOW};
use crate::pass::layout::LOGIT_COLUMNS;
use crate::spec::{HIDDEN, LOGITS};

/// The name of each task of a list and its layer (for a task of a layer), for the profile.
pub type TaskNames = Vec<(&'static str, Option<usize>)>;

/// The width of a row of the conv projection: 2 halves x 2 taps x 144 groups.
pub const CONV_PROJ: usize = 2 * 2 * (HIDDEN / super::config::CONV_GROUP);
/// The width of the joined `[q; k; v]` of a row.
pub const QKV: usize = (DRAFT_HEADS + 2 * DRAFT_KV_HEADS) * HEAD_DIM;
/// The width of the attention's output of a row (the input of `o_proj`).
pub const ATTN_OUT: usize = DRAFT_HEADS * HEAD_DIM;

/// The buffers of one layer of the block, in bytes from the start of the block's buffer. Each holds 8 rows (`f32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerBuffers {
    /// The conv projection of the attention's input (576 a row), the first conv half (2304), the joined `[q; k; v]`
    /// (6144; `OP_DF_QK` normalizes and rotates q and k in place), the attention's output (4096), `o_proj` (2304).
    pub attn_delta: usize,
    pub attn_in: usize,
    pub qkv: usize,
    pub attn_out: usize,
    pub o: usize,
    /// The residual after the attention, and its row factors (8 floats).
    pub mid: usize,
    pub mid_rf: usize,
    /// The conv projection of the mlp's input, the first conv half, `[gate; up]` (13,824), `silu(gate) * up` (6912),
    /// `down` (2304).
    pub mlp_delta: usize,
    pub mlp_in: usize,
    pub gate_up: usize,
    pub act: usize,
    pub down: usize,
    /// The residual after the layer, and its row factors.
    pub out: usize,
    pub out_rf: usize,
}

/// The buffers of a draft, in bytes from the start of one device buffer. Every buffer starts at a multiple of 256 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    /// The embedding rows of the anchor and the masks (the residual entering layer 0) and their row factors.
    pub x0: usize,
    pub x0_rf: usize,
    /// The second output of `OP_EMBED` (its plane `B0` in the trunk), which the draft does not read.
    pub embed_copy: usize,
    pub embed_copy_rf: usize,
    pub layers: Vec<LayerBuffers>,
    /// The logits of the 7 mask rows (rows of 200,064), the top 16 of each (16 values, then 16 ids for each of the 7
    /// rows), and the selector's projection of the rows (7 rows of 256).
    pub logits: usize,
    pub topk: usize,
    pub hsel: usize,
    pub bytes: usize,
}

struct Bump(usize);

impl Bump {
    fn take(&mut self, bytes: usize) -> usize {
        let at = self.0;
        self.0 = (self.0 + bytes).next_multiple_of(256);
        at
    }
    fn rows(&mut self, width: usize) -> usize {
        self.take(DRAFT_BLOCK * width * 4)
    }
}

impl BlockLayout {
    pub fn new() -> Self {
        let mut b = Bump(0);
        let x0 = b.rows(HIDDEN);
        let x0_rf = b.take(DRAFT_BLOCK * 4);
        let embed_copy = b.rows(HIDDEN);
        let embed_copy_rf = b.take(DRAFT_BLOCK * 4);
        let layers = (0..LAYERS)
            .map(|_| LayerBuffers {
                attn_delta: b.rows(CONV_PROJ),
                attn_in: b.rows(HIDDEN),
                qkv: b.rows(QKV),
                attn_out: b.rows(ATTN_OUT),
                o: b.rows(HIDDEN),
                mid: b.rows(HIDDEN),
                mid_rf: b.take(DRAFT_BLOCK * 4),
                mlp_delta: b.rows(CONV_PROJ),
                mlp_in: b.rows(HIDDEN),
                gate_up: b.rows(2 * INTERMEDIATE),
                act: b.rows(INTERMEDIATE),
                down: b.rows(HIDDEN),
                out: b.rows(HIDDEN),
                out_rf: b.take(DRAFT_BLOCK * 4),
            })
            .collect();
        let logits = b.take(DRAFT_STEPS * LOGIT_COLUMNS * 4);
        let topk = b.take(DRAFT_STEPS * DRAFT_TOP_K * 8);
        let hsel = b.take(DRAFT_STEPS * DRAFT_RANK * 4);
        Self {
            x0,
            x0_rf,
            embed_copy,
            embed_copy_rf,
            layers,
            logits,
            topk,
            hsel,
            bytes: b.0,
        }
    }

    /// The residual rows that the block leaves after each step, in order: the embedding, then for each layer the
    /// residual after its attention and after its mlp (11 stages), each with its row factors: `(rows, factors)`.
    pub fn stages(&self) -> Vec<(usize, usize)> {
        let mut out = vec![(self.x0, self.x0_rf)];
        for l in &self.layers {
            out.push((l.mid, l.mid_rf));
            out.push((l.out, l.out_rf));
        }
        out
    }

    /// Every buffer as `(start, bytes)`, for the check that none overlaps another.
    #[cfg(test)]
    fn spans(&self) -> Vec<(usize, usize)> {
        let rows = |w: usize| DRAFT_BLOCK * w * 4;
        let rf = DRAFT_BLOCK * 4;
        let mut out = vec![
            (self.x0, rows(HIDDEN)),
            (self.x0_rf, rf),
            (self.embed_copy, rows(HIDDEN)),
            (self.embed_copy_rf, rf),
        ];
        for l in &self.layers {
            out.extend([
                (l.attn_delta, rows(CONV_PROJ)),
                (l.attn_in, rows(HIDDEN)),
                (l.qkv, rows(QKV)),
                (l.attn_out, rows(ATTN_OUT)),
                (l.o, rows(HIDDEN)),
                (l.mid, rows(HIDDEN)),
                (l.mid_rf, rf),
                (l.mlp_delta, rows(CONV_PROJ)),
                (l.mlp_in, rows(HIDDEN)),
                (l.gate_up, rows(2 * INTERMEDIATE)),
                (l.act, rows(INTERMEDIATE)),
                (l.down, rows(HIDDEN)),
                (l.out, rows(HIDDEN)),
                (l.out_rf, rf),
            ]);
        }
        out.extend([
            (self.logits, DRAFT_STEPS * LOGIT_COLUMNS * 4),
            (self.topk, DRAFT_STEPS * DRAFT_TOP_K * 8),
            (self.hsel, DRAFT_STEPS * DRAFT_RANK * 4),
        ]);
        out
    }
}

impl Default for BlockLayout {
    fn default() -> Self {
        Self::new()
    }
}

/// The matmuls of one layer of the block, in the order of the list: `(N, K)`.
pub const LAYER_MATMULS: [(usize, usize); 6] = [
    (CONV_PROJ, HIDDEN),
    (QKV, HIDDEN),
    (HIDDEN, ATTN_OUT),
    (CONV_PROJ, HIDDEN),
    (2 * INTERMEDIATE, HIDDEN),
    (HIDDEN, INTERMEDIATE),
];

/// The scratch of a draft in the ring's scratch, in floats from its start (after the commit's): each matmul, each
/// attention and the top-k have their own counters and partials, which the merges set back to 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftScratch {
    /// `[layer][matmul]` in the order of [`LAYER_MATMULS`].
    pub layer_matmuls: Vec<[usize; 6]>,
    pub attn: Vec<usize>,
    pub head: usize,
    pub selector: usize,
    pub topk: usize,
    /// The first float after the draft's scratch: the floats of the ring's scratch.
    pub end: usize,
}

/// The floats of the scratch of one `OP_DF_ATTN`: 32 words of counters (8 used), then the partials.
pub const ATTN_SCRATCH_FLOATS: usize =
    32 + DRAFT_KV_HEADS * DF_ATTN_CHUNKS * (DRAFT_HEADS / DRAFT_KV_HEADS) * DRAFT_BLOCK * DF_ATTN_PARTIAL_FLOATS;
/// The floats of the scratch of `OP_DF_TOPK`: 16 words of counters (7 used), then the 16 values and 16 ids of each item.
pub const TOPK_SCRATCH_FLOATS: usize = 16 + DRAFT_STEPS * DF_TOPK_CHUNKS * 2 * DRAFT_TOP_K;

impl DraftScratch {
    /// The scratch of a draft from the float `start` on (a multiple of 64).
    pub fn new(start: usize) -> Result<Self, String> {
        if !start.is_multiple_of(64) {
            return Err(format!(
                "the draft's scratch starts at float {start}, and its ops need a multiple of 64 floats (256 bytes).                  This is a defect: report it"
            ));
        }
        let mut at = start;
        let mut take = |floats: usize| {
            let here = at;
            at = (at + floats).next_multiple_of(64);
            here
        };
        let mut layer_matmuls = Vec::new();
        let mut attn = Vec::new();
        for _ in 0..LAYERS {
            let mut m = [0; 6];
            for (slot, (n, k)) in m.iter_mut().zip(LAYER_MATMULS) {
                *slot = take(MatmulShape::new(n, k)?.scratch_floats(DRAFT_BLOCK));
            }
            layer_matmuls.push(m);
            attn.push(take(ATTN_SCRATCH_FLOATS));
        }
        let head = take(MatmulShape::new(LOGIT_COLUMNS, HIDDEN)?.scratch_floats(DRAFT_STEPS));
        let selector = take(MatmulShape::new(DRAFT_RANK, HIDDEN)?.scratch_floats(DRAFT_STEPS));
        let topk = take(TOPK_SCRATCH_FLOATS);
        Ok(Self {
            layer_matmuls,
            attn,
            head,
            selector,
            topk,
            end: at,
        })
    }
}

/// The task tables of the draft, after the commit's 3 (`commit::COMMIT_TABLES`): the embedding's, then 7 for each
/// layer (in the order of [`LayerTable`]), then the head's norm and the selector's codebooks.
pub const TABLE_EMBED: usize = 3;
/// The tables of one layer, from `TABLE_EMBED + 1 + 7 * layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerTable {
    /// The norm of the attention's conv projection (`input_layernorm`), as a matmul reads it.
    InputNorm = 0,
    /// The first and the second half of the attention's conv.
    AttnConv1 = 1,
    AttnConv2 = 2,
    /// The norm of the mlp's conv projection (`post_attention_layernorm`).
    PostNorm = 3,
    MlpConv1 = 4,
    MlpConv2 = 5,
    /// `q_norm`, `k_norm` and the inverse frequencies of `OP_DF_QK`.
    Qk = 6,
}
pub const LAYER_TABLES: usize = 7;

pub fn layer_table(layer: usize, which: LayerTable) -> usize {
    TABLE_EMBED + 1 + LAYER_TABLES * layer + which as usize
}
pub const TABLE_HEAD_NORM: usize = TABLE_EMBED + 1 + LAYER_TABLES * LAYERS;
pub const TABLE_SELECT: usize = TABLE_HEAD_NORM + 1;
pub const TABLES: usize = TABLE_SELECT + 1;

/// Fill the draft fields of the params block: the anchor and the 7 mask tokens, the anchor's position `pos` and `lo`,
/// the first context position that the block reads. `slots` and `slot` name the slot (its ring is set by the caller).
pub fn draft_params(
    params: &mut DraftParams,
    slots: usize,
    slot: usize,
    anchor: u32,
    pos: u64,
    lo: u64,
) -> Result<(), String> {
    if slot >= slots {
        return Err(format!(
            "the drafter has context rings for {slots} slots, and the draft names slot {slot}"
        ));
    }
    if anchor as usize >= LOGITS {
        return Err(format!(
            "the anchor {anchor} of the draft is not a token of the vocabulary (below {LOGITS}). The caller gives the \
             token it sampled"
        ));
    }
    if lo > pos || pos - lo > WINDOW as u64 - 1 {
        return Err(format!(
            "a draft at position {pos} reads the context from {lo}: that is not within the {} positions before it. Give \
             lo = max(draft_from, pos - {})",
            WINDOW - 1,
            WINDOW - 1
        ));
    }
    if pos + DRAFT_BLOCK as u64 > u64::from(u32::MAX) {
        return Err(format!("the positions of a draft at {pos} do not fit in 32 bits"));
    }
    params.tokens = [MASK_TOKEN; DRAFT_BLOCK];
    params.tokens[0] = anchor;
    params.draft_pos = pos as u32;
    params.draft_lo = lo as u32;
    Ok(())
}

/// The result block of a draft from its 64 bytes, or an error when its status reports a value that was not finite.
pub fn read_result(bytes: &[u8], slot: usize, pos: u64) -> Result<DraftResult, String> {
    if bytes.len() != std::mem::size_of::<DraftResult>() {
        return Err(format!(
            "the result of a draft is {} bytes, and the readback gave {}",
            std::mem::size_of::<DraftResult>(),
            bytes.len()
        ));
    }
    let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("4 bytes"));
    let mut out = DraftResult {
        status: word(7),
        ..Default::default()
    };
    for s in 0..DRAFT_STEPS {
        out.tokens[s] = word(s);
        out.confidence[s] = f32::from_bits(word(8 + s));
    }
    if out.status & DRAFT_STATUS_NOT_FINITE != 0 {
        return Err(format!(
            "the draft of slot {slot} at {pos} met a value that is not finite (a logit, a score or a confidence). Its \
             drafts mean nothing: restart the slot's drafter context at its count"
        ));
    }
    if out.status != 0 {
        return Err(format!(
            "the draft of slot {slot} at {pos} has the status {:#x}, which no op writes. This is a defect: report it",
            out.status
        ));
    }
    Ok(out)
}

/// The first context position that a draft at `pos` reads, given the first position `draft_from` whose ring row a
/// commit wrote: `max(draft_from, pos - 2047)`, and at most `pos`. The same rule as `DraftContext::lo`.
pub fn lo_of(draft_from: u64, pos: u64) -> u64 {
    draft_from.max(pos.saturating_sub(WINDOW as u64 - 1)).min(pos)
}

/// The keys of the ring chunk `chunk` (0 to 8) of `OP_DF_ATTN` that row 0 of a draft at `pos` reads, as the positions
/// `[first + lo_key, first + hi_key)`: the host form of `df_attn_keys` (`ops_drafter.cuh`), for the gates.
pub fn attn_chunk_keys(chunk: usize, pos: u64, lo: u64) -> (u64, usize, usize) {
    let start = pos.saturating_sub(WINDOW as u64 - 1);
    let first = (start / ATTN_CHUNK_KEYS as u64 + chunk as u64) * ATTN_CHUNK_KEYS as u64;
    let clamp = |x: u64| (x.min(ATTN_CHUNK_KEYS as u64)) as usize;
    (first, clamp(lo.saturating_sub(first)), clamp(pos.saturating_sub(first)))
}

#[cfg(feature = "cuda")]
mod device {
    use nagaya_mk_cuda::protocol::{
        DF_CONV_TABLE_BASE, DF_CONV_TABLE_NORM, DF_CONV_TABLE_RESIDUAL, DF_QK_TABLE_INV_FREQ, DF_QK_TABLE_K_NORM,
        DF_QK_TABLE_Q_NORM, DF_SELECT_TABLE_PRED, DF_SELECT_TABLE_SUCC, DF_TOPK_CHUNKS, DRAFT_BLOCK, DRAFT_RANK,
        DRAFT_STEPS, DRAFT_TOP_K, DraftParams, DraftResult, FLAG_DF_SECOND, FLAG_NORM, MATMUL_TABLE_NORM_WEIGHT,
        MkTaskDescriptor, MkTaskTable, OP_DF_ATTN, OP_DF_CONV, OP_DF_QK, OP_DF_SELECT, OP_DF_SWIGLU, OP_DF_TOPK,
    };
    use nagaya_mk_cuda::repack::MatmulShape;
    use nagaya_mk_cuda::ring::Task;

    use super::super::commit::{Drafter, TrunkSource};
    use super::super::config::INTERMEDIATE;
    use super::super::weights::DrafterWeights;
    use super::*;
    use crate::pass::desc;
    use crate::spec::VOCAB;

    /// Fill the draft's tables (from [`TABLE_EMBED`] on). `block` is the device address of the block's buffers.
    pub fn fill_tables(
        all: &mut [MkTaskTable],
        weights: &DrafterWeights<'_>,
        trunk: &TrunkSource,
        layout: &BlockLayout,
        block: u64,
    ) -> Result<(), String> {
        let at = |offset: usize| block + offset as u64;
        all[TABLE_EMBED] = desc::embed_table(trunk.embed_norm, at(layout.embed_copy), at(layout.embed_copy_rf))?;
        let mut residual_in = layout.x0;
        for (l, (w, b)) in weights.layers.iter().zip(&layout.layers).enumerate() {
            let t = |which| layer_table(l, which);
            all[t(LayerTable::InputNorm)].ptr[MATMUL_TABLE_NORM_WEIGHT] = w.input_norm.ptr();
            all[t(LayerTable::PostNorm)].ptr[MATMUL_TABLE_NORM_WEIGHT] = w.post_norm.ptr();
            all[t(LayerTable::AttnConv1)].ptr[DF_CONV_TABLE_BASE] = w.attn_conv_base.ptr();
            all[t(LayerTable::AttnConv1)].ptr[DF_CONV_TABLE_NORM] = w.input_norm.ptr();
            all[t(LayerTable::AttnConv2)].ptr[DF_CONV_TABLE_BASE] = w.attn_conv_base.ptr();
            all[t(LayerTable::AttnConv2)].ptr[DF_CONV_TABLE_RESIDUAL] = at(residual_in);
            all[t(LayerTable::MlpConv1)].ptr[DF_CONV_TABLE_BASE] = w.mlp_conv_base.ptr();
            all[t(LayerTable::MlpConv1)].ptr[DF_CONV_TABLE_NORM] = w.post_norm.ptr();
            all[t(LayerTable::MlpConv2)].ptr[DF_CONV_TABLE_BASE] = w.mlp_conv_base.ptr();
            all[t(LayerTable::MlpConv2)].ptr[DF_CONV_TABLE_RESIDUAL] = at(b.mid);
            all[t(LayerTable::Qk)].ptr[DF_QK_TABLE_Q_NORM] = w.q_norm.ptr();
            all[t(LayerTable::Qk)].ptr[DF_QK_TABLE_K_NORM] = w.k_norm.ptr();
            all[t(LayerTable::Qk)].ptr[DF_QK_TABLE_INV_FREQ] = weights.inv_freq.ptr();
            residual_in = b.out;
        }
        all[TABLE_HEAD_NORM].ptr[MATMUL_TABLE_NORM_WEIGHT] = weights.norm.ptr();
        all[TABLE_SELECT].ptr[DF_SELECT_TABLE_PRED] = weights.pred.ptr();
        all[TABLE_SELECT].ptr[DF_SELECT_TABLE_SUCC] = weights.succ.ptr();
        Ok(())
    }

    impl Drafter<'_> {
        /// The tasks of a draft (70) and the name and layer of each. Every task declares what it reads and writes, so
        /// the graph orders it after the commit that writes the ring.
        pub(in crate::drafter) fn draft_tasks(&self) -> Result<(Vec<Task>, TaskNames), String> {
            let block = self.block.ptr();
            let at = |offset: usize| block + offset as u64;
            let scratch = |floats: usize| self.ring.scratch() + (floats * 4) as u64;
            let rows = |w: usize| DRAFT_BLOCK * w * 4;
            let lay = &self.block_layout;
            let sc = &self.draft_scratch;
            let params = self.params.ptr();
            let params_bytes = std::mem::size_of::<DraftParams>();
            let mut tasks = Vec::new();
            let mut names = Vec::new();
            let mut push = |task: Task, name: &'static str, layer: Option<usize>| {
                tasks.push(task);
                names.push((name, layer));
            };

            let embed = desc::embed(DRAFT_BLOCK, params, self.trunk.embed, at(lay.x0), at(lay.x0_rf))?;
            let mut embed = Task::with_items(MkTaskDescriptor {
                d: self.table(TABLE_EMBED),
                ..embed
            });
            embed = embed
                .reads(params, params_bytes)
                .writes(at(lay.x0), rows(HIDDEN))
                .writes(at(lay.x0_rf), DRAFT_BLOCK * 4)
                .writes(at(lay.embed_copy), rows(HIDDEN))
                .writes(at(lay.embed_copy_rf), DRAFT_BLOCK * 4);
            push(embed, "EMBED", None);

            // A matmul of the block: `x` (rows of K) to `y` (rows of N), with an optional norm (its table and the row
            // factors of `x`).
            let matmul = |rows_n: usize,
                          (n, k): (usize, usize),
                          x: u64,
                          weight: u64,
                          y: u64,
                          scratch_at: u64,
                          norm: Option<(u64, u64)>|
             -> Result<Task, String> {
                let shape = MatmulShape::new(n, k)?;
                let mut desc = shape.descriptor(rows_n, x, weight, y, scratch_at)?;
                let mut task;
                if let Some((table, rf)) = norm {
                    desc.flags = FLAG_NORM;
                    desc.d = table;
                    desc.e = rf;
                    task = Task::with_items(desc).reads(rf, rows_n * 4);
                } else {
                    task = Task::with_items(desc);
                }
                task = task
                    .reads(x, rows_n * k * 4)
                    .writes(y, rows_n * n * 4)
                    .writes(scratch_at, shape.scratch_floats(rows_n) * 4);
                Ok(task)
            };
            // A conv half: `input` to `out`; the first half reads the row factors `rf` of the residual, the second
            // writes those of `out` and reads the residual `residual`.
            let conv = |table: u64, input: u64, delta: u64, out: u64, rf: u64, second: Option<u64>| -> Task {
                let desc = MkTaskDescriptor {
                    opcode: OP_DF_CONV,
                    flags: if second.is_some() { FLAG_DF_SECOND } else { 0 },
                    items: DRAFT_BLOCK as u32,
                    rows: DRAFT_BLOCK as u32,
                    a: input,
                    b: delta,
                    c: out,
                    d: table,
                    e: rf,
                    ..Default::default()
                };
                let task = Task::with_items(desc)
                    .reads(input, rows(HIDDEN))
                    .reads(delta, rows(CONV_PROJ))
                    .writes(out, rows(HIDDEN));
                match second {
                    Some(residual) => task.reads(residual, rows(HIDDEN)).writes(rf, DRAFT_BLOCK * 4),
                    None => task.reads(rf, DRAFT_BLOCK * 4),
                }
            };

            let (mut x, mut x_rf) = (lay.x0, lay.x0_rf);
            for (l, (w, b)) in self.weights.layers.iter().zip(&lay.layers).enumerate() {
                let m = &sc.layer_matmuls[l];
                let t = |which| self.table(layer_table(l, which));
                let layer = Some(l);
                push(
                    matmul(
                        DRAFT_BLOCK,
                        LAYER_MATMULS[0],
                        at(x),
                        w.attn_conv_proj.ptr(),
                        at(b.attn_delta),
                        scratch(m[0]),
                        Some((t(LayerTable::InputNorm), at(x_rf))),
                    )?,
                    "CONV_PROJ",
                    layer,
                );
                push(
                    conv(
                        t(LayerTable::AttnConv1),
                        at(x),
                        at(b.attn_delta),
                        at(b.attn_in),
                        at(x_rf),
                        None,
                    ),
                    "CONV_1",
                    layer,
                );
                push(
                    matmul(
                        DRAFT_BLOCK,
                        LAYER_MATMULS[1],
                        at(b.attn_in),
                        w.qkv.ptr(),
                        at(b.qkv),
                        scratch(m[1]),
                        None,
                    )?,
                    "QKV",
                    layer,
                );
                let qk = MkTaskDescriptor {
                    opcode: OP_DF_QK,
                    items: DRAFT_BLOCK as u32,
                    rows: DRAFT_BLOCK as u32,
                    a: at(b.qkv),
                    d: t(LayerTable::Qk),
                    e: params,
                    ..Default::default()
                };
                push(
                    Task::with_items(qk)
                        .reads(params, params_bytes)
                        .reads(at(b.qkv), rows(QKV))
                        .writes(at(b.qkv), rows(QKV)),
                    "QK",
                    layer,
                );
                let attn = MkTaskDescriptor {
                    opcode: OP_DF_ATTN,
                    items: (DRAFT_KV_HEADS * DF_ATTN_CHUNKS) as u32,
                    rows: DRAFT_BLOCK as u32,
                    a: at(b.qkv),
                    c: at(b.attn_out),
                    e: params,
                    f: scratch(sc.attn[l]),
                    layer: l as u32,
                    ..Default::default()
                };
                push(
                    Task::with_items(attn)
                        .reads(params, params_bytes)
                        .reads(at(b.qkv), rows(QKV))
                        .reads(self.rings.ptr(), self.rings.bytes())
                        .writes(at(b.attn_out), rows(ATTN_OUT))
                        .writes(scratch(sc.attn[l]), ATTN_SCRATCH_FLOATS * 4),
                    "ATTN",
                    layer,
                );
                push(
                    matmul(
                        DRAFT_BLOCK,
                        LAYER_MATMULS[2],
                        at(b.attn_out),
                        w.o.ptr(),
                        at(b.o),
                        scratch(m[2]),
                        None,
                    )?,
                    "O",
                    layer,
                );
                push(
                    conv(
                        t(LayerTable::AttnConv2),
                        at(b.o),
                        at(b.attn_delta),
                        at(b.mid),
                        at(b.mid_rf),
                        Some(at(x)),
                    ),
                    "CONV_2",
                    layer,
                );
                push(
                    matmul(
                        DRAFT_BLOCK,
                        LAYER_MATMULS[3],
                        at(b.mid),
                        w.mlp_conv_proj.ptr(),
                        at(b.mlp_delta),
                        scratch(m[3]),
                        Some((t(LayerTable::PostNorm), at(b.mid_rf))),
                    )?,
                    "CONV_PROJ",
                    layer,
                );
                push(
                    conv(
                        t(LayerTable::MlpConv1),
                        at(b.mid),
                        at(b.mlp_delta),
                        at(b.mlp_in),
                        at(b.mid_rf),
                        None,
                    ),
                    "CONV_1",
                    layer,
                );
                push(
                    matmul(
                        DRAFT_BLOCK,
                        LAYER_MATMULS[4],
                        at(b.mlp_in),
                        w.gate_up.ptr(),
                        at(b.gate_up),
                        scratch(m[4]),
                        None,
                    )?,
                    "GATE_UP",
                    layer,
                );
                let swiglu = MkTaskDescriptor {
                    opcode: OP_DF_SWIGLU,
                    items: DRAFT_BLOCK as u32,
                    rows: DRAFT_BLOCK as u32,
                    a: at(b.gate_up),
                    c: at(b.act),
                    ..Default::default()
                };
                push(
                    Task::with_items(swiglu)
                        .reads(at(b.gate_up), rows(2 * INTERMEDIATE))
                        .writes(at(b.act), rows(INTERMEDIATE)),
                    "SWIGLU",
                    layer,
                );
                push(
                    matmul(
                        DRAFT_BLOCK,
                        LAYER_MATMULS[5],
                        at(b.act),
                        w.down.ptr(),
                        at(b.down),
                        scratch(m[5]),
                        None,
                    )?,
                    "DOWN",
                    layer,
                );
                push(
                    conv(
                        t(LayerTable::MlpConv2),
                        at(b.down),
                        at(b.mlp_delta),
                        at(b.out),
                        at(b.out_rf),
                        Some(at(b.mid)),
                    ),
                    "CONV_2",
                    layer,
                );
                (x, x_rf) = (b.out, b.out_rf);
            }

            // The 7 mask rows (rows 1 .. 7 of the last residual) through the head and the selector projection, both
            // with the drafter's final norm in the prologue.
            let masks = at(x) + (HIDDEN * 4) as u64;
            let masks_rf = at(x_rf) + 4;
            let head_shape = MatmulShape::new(LOGIT_COLUMNS, HIDDEN)?;
            let mut head = desc::drafter_head(
                DRAFT_STEPS,
                masks,
                masks_rf,
                self.trunk.head,
                at(lay.logits),
                scratch(sc.head),
            )?;
            head.d = self.table(TABLE_HEAD_NORM);
            push(
                Task::with_items(head)
                    .reads(masks, DRAFT_STEPS * HIDDEN * 4)
                    .reads(masks_rf, DRAFT_STEPS * 4)
                    .writes(at(lay.logits), DRAFT_STEPS * LOGIT_COLUMNS * 4)
                    .writes(scratch(sc.head), head_shape.scratch_floats(DRAFT_STEPS) * 4),
                "HEAD",
                None,
            );
            push(
                matmul(
                    DRAFT_STEPS,
                    (DRAFT_RANK, HIDDEN),
                    masks,
                    self.weights.selector.ptr(),
                    at(lay.hsel),
                    scratch(sc.selector),
                    Some((self.table(TABLE_HEAD_NORM), masks_rf)),
                )?,
                "SELECTOR",
                None,
            );
            let topk = MkTaskDescriptor {
                opcode: OP_DF_TOPK,
                items: (DRAFT_STEPS * DF_TOPK_CHUNKS) as u32,
                rows: DRAFT_STEPS as u32,
                a: at(lay.logits),
                c: at(lay.topk),
                f: scratch(sc.topk),
                n: LOGIT_COLUMNS as u32,
                k: LOGITS as u32,
                group_items: DF_TOPK_CHUNKS as u32,
                ..Default::default()
            };
            push(
                Task::with_items(topk)
                    .reads(at(lay.logits), DRAFT_STEPS * LOGIT_COLUMNS * 4)
                    .writes(at(lay.topk), DRAFT_STEPS * DRAFT_TOP_K * 8)
                    .writes(scratch(sc.topk), TOPK_SCRATCH_FLOATS * 4),
                "TOPK",
                None,
            );
            let select = MkTaskDescriptor {
                opcode: OP_DF_SELECT,
                items: 1,
                rows: DRAFT_STEPS as u32,
                a: at(lay.topk),
                b: at(lay.hsel),
                c: self.result.ptr(),
                d: self.table(TABLE_SELECT),
                e: params,
                n: VOCAB as u32,
                ..Default::default()
            };
            push(
                Task::with_items(select)
                    .reads(at(lay.topk), DRAFT_STEPS * DRAFT_TOP_K * 8)
                    .reads(at(lay.hsel), DRAFT_STEPS * DRAFT_RANK * 4)
                    .reads(params, params_bytes)
                    .writes(self.result.ptr(), std::mem::size_of::<DraftResult>()),
                "SELECT",
                None,
            );
            Ok((tasks, names))
        }

        /// The residual rows of the last draft after each stage ([`BlockLayout::stages`]: 11 stages of 8 rows of 2304)
        /// and their row factors (11 x 8). For the gates against the oracle.
        pub fn block_rows(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
            let floats = |bytes: Vec<u8>| -> Vec<f32> {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            };
            let mut rows = Vec::new();
            let mut factors = Vec::new();
            for (x, rf) in self.block_layout.stages() {
                rows.extend(floats(self.block.read(x, DRAFT_BLOCK * HIDDEN * 4)?));
                factors.extend(floats(self.block.read(rf, DRAFT_BLOCK * 4)?));
            }
            Ok((rows, factors))
        }

        /// The top 16 of each of the 7 steps of the last draft: (values, ids), each 7 x 16. For the gates.
        pub fn candidates(&self) -> Result<(Vec<f32>, Vec<u32>), String> {
            let bytes = self.block.read(self.block_layout.topk, DRAFT_STEPS * DRAFT_TOP_K * 8)?;
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let (v, ids) = words.split_at(DRAFT_STEPS * DRAFT_TOP_K);
            Ok((v.iter().map(|w| f32::from_bits(*w)).collect(), ids.to_vec()))
        }

        /// The device address of the drafter's context rings (all slots) and their bytes. For the gates that fill a
        /// ring with a known pattern.
        #[doc(hidden)]
        pub fn rings_span(&self) -> (u64, usize) {
            (self.rings.ptr(), self.rings.bytes())
        }
    }
}

#[cfg(feature = "cuda")]
pub use device::fill_tables;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffers_of_a_block_do_not_overlap_and_start_on_256_bytes() {
        let lay = BlockLayout::new();
        let mut spans = lay.spans();
        assert!(spans.iter().all(|(at, _)| at % 256 == 0));
        spans.sort();
        for pair in spans.windows(2) {
            assert!(
                pair[0].0 + pair[0].1 <= pair[1].0,
                "{:?} overlaps {:?}",
                pair[0],
                pair[1]
            );
        }
        let (last, bytes) = *spans.last().unwrap();
        assert!(last + bytes <= lay.bytes);
        // 11 stages: the embedding, then 2 for each layer; the second and the last are the 2 residuals of layer 0
        // and layer 4.
        let stages = lay.stages();
        assert_eq!(stages.len(), 11);
        assert_eq!(stages[1].0, lay.layers[0].mid);
        assert_eq!(stages[10].0, lay.layers[4].out);
        // About 13 MB: the logits of 7 rows hold 5.6 MB.
        assert!(lay.bytes < 16 << 20, "{}", lay.bytes);
    }

    #[test]
    fn the_scratch_of_a_draft_follows_the_commit_and_gives_each_merge_its_own_floats() {
        let s = DraftScratch::new(1024).unwrap();
        // In the order of the allocation: each layer's 6 matmuls and its attention, then the head, the selector and
        // the top-k.
        let mut starts: Vec<usize> = Vec::new();
        for (m, a) in s.layer_matmuls.iter().zip(&s.attn) {
            starts.extend(m);
            starts.push(*a);
        }
        starts.extend([s.head, s.selector, s.topk]);
        assert_eq!(starts[0], 1024);
        assert!(starts.windows(2).all(|p| p[0] < p[1]), "in order and distinct");
        assert!(starts.iter().all(|a| a % 64 == 0));
        assert_eq!(s.end, (s.topk + TOPK_SCRATCH_FLOATS).next_multiple_of(64));
        assert!(DraftScratch::new(1000).unwrap_err().contains("multiple of 64"));
        assert_eq!(s.attn[1] - s.attn[0], {
            let mm: usize = LAYER_MATMULS
                .iter()
                .map(|(n, k)| MatmulShape::new(*n, *k).unwrap().scratch_floats(8).next_multiple_of(64))
                .sum();
            mm + ATTN_SCRATCH_FLOATS.next_multiple_of(64)
        });
    }

    #[test]
    fn the_tables_of_a_draft_follow_the_commits_and_fit_one_buffer() {
        assert_eq!(TABLE_EMBED, 3, "after the commit's 3 tables");
        assert_eq!(layer_table(0, LayerTable::InputNorm), 4);
        assert_eq!(layer_table(4, LayerTable::Qk), 4 + 7 * 4 + 6);
        assert_eq!(TABLE_HEAD_NORM, layer_table(4, LayerTable::Qk) + 1);
        assert_eq!(TABLES, 41);
    }

    #[test]
    fn the_params_of_a_draft_hold_the_anchor_the_masks_and_the_window() {
        let mut p = DraftParams::default();
        draft_params(&mut p, 2, 1, 42, 5000, 5000 - 2047).unwrap();
        assert_eq!(
            p.tokens,
            [
                42, MASK_TOKEN, MASK_TOKEN, MASK_TOKEN, MASK_TOKEN, MASK_TOKEN, MASK_TOKEN, MASK_TOKEN
            ]
        );
        assert_eq!((p.draft_pos, p.draft_lo), (5000, 2953));
        assert!(draft_params(&mut p, 2, 2, 42, 10, 0).unwrap_err().contains("slot 2"));
        assert!(
            draft_params(&mut p, 2, 0, LOGITS as u32, 10, 0)
                .unwrap_err()
                .contains("anchor")
        );
        assert!(
            draft_params(&mut p, 2, 0, 1, 5000, 5000 - 2048)
                .unwrap_err()
                .contains("2047")
        );
        assert!(draft_params(&mut p, 2, 0, 1, 10, 11).is_err());
        draft_params(&mut p, 2, 0, 1, 10, 10).unwrap();
    }

    #[test]
    fn a_result_with_a_status_is_an_error_and_a_clean_one_reads_back() {
        let mut bytes = vec![0u8; 64];
        for s in 0..DRAFT_STEPS {
            bytes[4 * s..4 * s + 4].copy_from_slice(&(100 + s as u32).to_le_bytes());
            bytes[32 + 4 * s..36 + 4 * s].copy_from_slice(&(0.5f32 + s as f32 / 100.0).to_bits().to_le_bytes());
        }
        let r = read_result(&bytes, 0, 9).unwrap();
        assert_eq!(r.tokens, [100, 101, 102, 103, 104, 105, 106]);
        assert_eq!(r.confidence[6], 0.56);
        bytes[28] = DRAFT_STATUS_NOT_FINITE as u8;
        assert!(read_result(&bytes, 0, 9).unwrap_err().contains("not finite"));
        bytes[28] = 4;
        assert!(read_result(&bytes, 0, 9).unwrap_err().contains("defect"));
        assert!(read_result(&bytes[..60], 0, 9).is_err());
    }

    /// Mutation target of the design (c2): the window of a row. Row 0 of a draft at P reads [lo, P); the 9 chunks hold
    /// every position of it once, each chunk a run of ring rows.
    #[test]
    fn the_chunks_of_the_attention_cover_the_window_once() {
        for (pos, draft_from) in [
            (0u64, 0u64),
            (5, 0),
            (2047, 0),
            (2048, 0),
            (2302, 0),
            (4096, 0),
            (4096, 3000),
            (131_071, 0),
            (300, 290),
        ] {
            let lo = lo_of(draft_from, pos);
            let mut seen = Vec::new();
            for chunk in 0..DF_ATTN_CHUNKS - 1 {
                let (first, a, b) = attn_chunk_keys(chunk, pos, lo);
                assert_eq!(first % ATTN_CHUNK_KEYS as u64, 0);
                seen.extend((a..b).map(|j| first + j as u64));
            }
            let want: Vec<u64> = (lo..pos).collect();
            assert_eq!(seen, want, "pos {pos} draft_from {draft_from}");
        }
    }
}
