//! The ring of one pass of the text model, and the device buffers that it uses.
//!
//! The ring follows `host::forward` and engine-abi "The ring of one run" for one block of `n` tokens at the positions
//! `pos0..pos0 + n` of one slot: the normed embedding, then each run of `spec::runs`, then the output residual, the
//! final norm and the head with the softcap of 30 for each logit row. The rows of the images of the block replace the
//! normed embedding rows of their placeholders, with no norm after them. Each run of a cycle after the first reads the
//! messages of the cycle before it.
//!
//! The ring is a list of runs, so that a pass whose tasks do not fit one launch runs as several, cut between two runs
//! (engine-abi "A pass in several launches"). The state of the block stays in the buffers between two launches.

use nagaya_mk_bmg::protocol::{ControlOp, FLAG_SOFTCAP_30, FLAG_TILED, MAX_TASKS_PER_CARD, MkTaskDescriptor};
use nagaya_mk_bmg::tasks::{self, ConvTaps, HeadClip, Inkling2Attention, Inkling2AttentionRows};

use crate::host::ops::{D_REL, EPS, EXPERTS, HEAD_DIM, HEADS, HIDDEN, INTERMEDIATE, KV_HEADS, QK_CLIP, REL_CLIP};
use crate::host::weights::{BLOCK, CYCLE_END, CYCLE_START, LAYERS, is_full};
use crate::spec::{
    self, CONV_ROW, HEAD_ROWS, KV_ROW, KvFormat, MAX_LOGIT_ROWS, RING_ROWS, ROUTE_WORDS, Run, SINK_ROWS, Taps,
    plane_rows, state_layer,
};
use crate::weights::{Layer, Weights};

/// The width of a query row and of an attention row: 24 heads of 128.
const Q_ROW: usize = HEADS * HEAD_DIM;
/// The width of the input row of a key or value convolution on a full layer: 1,024 values, then the taps of 8 heads.
const DYNAMIC_ROW: usize = KV_ROW + KV_HEADS * 4;
/// The columns of a conv part: the key, the value, the attention output and the expert output.
const CONV_KEY: usize = 0;
const CONV_VALUE: usize = KV_ROW;
const CONV_ATTN: usize = 2 * KV_ROW;
const CONV_MLP: usize = 2 * KV_ROW + HIDDEN;
/// The values of one row of a sink copy of `OP_EMBED`: 8 of the 32 sink values of a position.
const SINK_COPY: usize = 8;

const _: () = assert!(CONV_MLP + HIDDEN == CONV_ROW && HEADS == 3 * SINK_COPY && SINK_ROWS == 4 * SINK_COPY);

/// The most tasks of one launch: a ring ends with `OP_HALT`.
pub const LAUNCH_TASKS: usize = MAX_TASKS_PER_CARD - 1;

/// The activation buffers of a block of at most `max_block` tokens, all `f32` but the ids. A plane holds `max_block`
/// rows of one kind; `[k]` planes follow each other.
#[derive(Clone, Copy, Debug)]
pub struct Bufs {
    pub max_block: usize,
    /// The ids, as `u32`.
    pub ids: u64,
    /// The row ids of the sink copy: row `i` of 8 values takes row `4 (i / 3) + i % 3` of the rows of 32.
    pub sink_ids: u64,
    /// The residual `x`.
    pub x: u64,
    /// The block outputs `B`: 4 planes.
    pub blocks: u64,
    /// The block output of the cycle before, `P`: row 2 of `B` at the end of that cycle.
    pub previous: u64,
    /// The last residual of the cycle before, `y`.
    pub y: u64,
    /// The residual after layer 5, from which each cycle starts.
    pub start: u64,
    /// The attention residuals `a_q`, `a_k`, `a_v`: 3 planes.
    pub a: u64,
    /// The 4 messages: 4 planes.
    pub m: u64,
    /// The normed inputs `h_q`, `h_k`, `h_v`: 3 planes.
    pub h: u64,
    pub q: u64,
    /// The relative states: `[n][24][16]`.
    pub rel: u64,
    /// The sinks as the matmul gives them, `[n][32]`, and as the attention reads them, `[n][24]`.
    pub sinks32: u64,
    pub sinks: u64,
    /// The output gate before its sigmoid: `[n][3072]`.
    pub gate: u64,
    /// The inputs of the key and value convolutions: `[n][1056]` with the taps of a full layer.
    pub k_in: u64,
    pub v_in: u64,
    /// The keys and values after their convolutions, before the clip and the norm: `[n][1024]`.
    pub k_conv: u64,
    pub v_conv: u64,
    /// The attention after its output gate: `[n][3072]`.
    pub attn: u64,
    /// The output projection: `[n][2304]`.
    pub o: u64,
    /// The expert input `e`, and the output residual after the last run.
    pub e: u64,
    /// The norm of `e`, and the final norm.
    pub e_norm: u64,
    pub router: u64,
    pub decisions: u64,
    pub plan: u64,
    /// The rows of the experts in plan order: `[8 n][2304]`, `[8 n][1152]`, and the slot rows `[8 n][2304]`.
    pub gathered: u64,
    pub act: u64,
    pub slots: u64,
    /// The sum of the 8 picks: `[n][2304]`.
    pub moe: u64,
    /// The logits of each logit row: `[16][200064]`.
    pub logits: u64,
    /// The tables of the attention of a batch: one of `ROWS_TABLE_BYTES` for each run (`Inkling2AttentionRows`).
    pub attn_rows: u64,
}

impl Bufs {
    /// The buffers, each from `z`, which gives zeroed device memory of a byte count. The names follow
    /// `spec::block_buffers`, in its order.
    pub fn new(z: &mut dyn FnMut(usize) -> u64, max_block: usize) -> Self {
        let mut list = spec::block_buffers(max_block).into_iter();
        let mut next = |name: &str| {
            let (have, floats) = list.next().expect("spec::block_buffers names each buffer");
            assert_eq!(have, name, "spec::block_buffers names the buffers in the order of Bufs");
            z(floats * 4)
        };
        Self {
            max_block,
            ids: next("ids"),
            sink_ids: next("sink ids"),
            x: next("x"),
            blocks: next("B"),
            previous: next("P"),
            y: next("y"),
            start: next("x after layer 5"),
            a: next("a_q, a_k, a_v"),
            m: next("m"),
            h: next("h_q, h_k, h_v"),
            q: next("query"),
            rel: next("bias states"),
            sinks32: next("sinks of the matmul"),
            sinks: next("sinks"),
            gate: next("output gate"),
            k_in: next("key input"),
            v_in: next("value input"),
            k_conv: next("key"),
            v_conv: next("value"),
            attn: next("attention"),
            o: next("o"),
            e: next("e"),
            e_norm: next("norm of e"),
            router: next("router"),
            decisions: next("decisions"),
            plan: next("plan"),
            gathered: next("gathered rows"),
            act: next("activations"),
            slots: next("down rows"),
            moe: next("f"),
            logits: next("logits"),
            attn_rows: next("attention rows"),
        }
    }

    /// Row `t` of plane `p` of a buffer of planes of `width` values.
    fn plane(&self, at: u64, p: usize, width: usize) -> u64 {
        at + (p * self.max_block * width * 4) as u64
    }

    /// The ids of the sink copy for a block of `max_block` positions.
    pub fn sink_ids_of(max_block: usize) -> Vec<u32> {
        (0..3 * max_block).map(|i| (4 * (i / 3) + i % 3) as u32).collect()
    }
}

/// The buffers of the taps (engine-abi "The lab of Inkling 2"), for 16 logit rows at the most cycles of a reserve of
/// `extra` runs. Logit row `i` starts at row `i` of each buffer's rows of a logit row.
#[derive(Clone, Copy, Debug)]
pub struct TapBufs {
    /// The runs and the cycles that the buffers hold for each logit row.
    pub runs: usize,
    pub cycles: usize,
    /// `[16][runs][2304]`: the row after each run.
    pub residual: u64,
    /// `[16][cycles + 3][2304]`: the block outputs.
    pub blocks: u64,
    /// `[16][12 (cycles - 1)][4][2304]`: the messages, and the outputs of the gates.
    pub messages: u64,
    pub gates: u64,
    /// `[16][runs][32]` words: the decision of each run.
    pub routes: u64,
}

impl TapBufs {
    /// The buffers, each from `z`, in the order of `spec::tap_buffers`.
    pub fn new(z: &mut dyn FnMut(usize) -> u64, extra: usize) -> Self {
        let mut list = spec::tap_buffers(extra).into_iter();
        let mut next = |name: &str| {
            let (have, floats) = list.next().expect("spec::tap_buffers names each buffer");
            assert_eq!(
                have, name,
                "spec::tap_buffers names the buffers in the order of TapBufs"
            );
            z(floats * 4)
        };
        Self {
            runs: LAYERS + extra,
            cycles: spec::most_cycles(extra),
            residual: next(spec::RESIDUAL_TAP),
            blocks: next(spec::BLOCKS_TAP),
            messages: next(spec::MESSAGES_TAP),
            gates: next(spec::GATES_TAP),
            routes: next(spec::ROUTES_TAP),
        }
    }

    /// The rows of the cycles after the first that the buffers of messages and gates hold for each logit row.
    pub fn message_rows(&self) -> usize {
        (self.cycles - 1) * spec::CYCLE_LAYERS
    }

    /// The address of row `r` of the run rows of logit row `i`.
    pub fn residual_row(&self, i: usize, r: usize) -> u64 {
        self.residual + ((i * self.runs + r) * HIDDEN * 4) as u64
    }

    /// The address of block output `b` of logit row `i`.
    pub fn block_row(&self, i: usize, b: usize) -> u64 {
        self.blocks + ((i * (self.cycles + 3) + b) * HIDDEN * 4) as u64
    }

    /// The address of message `k` of cycle row `g` of logit row `i`, in `at`: the messages or the gates.
    pub fn message_row(&self, at: u64, i: usize, g: usize, k: usize) -> u64 {
        at + ((((i * self.message_rows()) + g) * 4 + k) * HIDDEN * 4) as u64
    }

    /// The address of the decision of run `r` of logit row `i`.
    pub fn route_row(&self, i: usize, r: usize) -> u64 {
        self.routes + ((i * self.runs + r) * ROUTE_WORDS * 4) as u64
    }
}

/// One control item of a pass (engine-abi "Control vectors"): the address of layer 0 of its vector in the table, the
/// op and the strength. Layer `l` of the vector follows at `l * 2304` values.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    pub vector: u64,
    pub op: ControlOp,
    pub strength: f32,
    /// The layers that the item acts on, each with its own strength. `None`: each layer at `strength` (spec 11.12).
    pub layers: Option<Vec<(u32, f32)>>,
}

impl Control {
    /// The strength at layer `l`, or `None` when the item leaves `l` untouched.
    pub fn strength_at(&self, l: usize) -> Option<f32> {
        match &self.layers {
            None => Some(self.strength),
            Some(layers) => layers.iter().find(|(layer, _)| *layer as usize == l).map(|(_, s)| *s),
        }
    }
}

/// The taps of a ring and their buffers.
#[derive(Clone, Copy, Debug)]
pub struct TapRing<'a> {
    pub named: Taps,
    pub bufs: &'a TapBufs,
}

/// The device memory of one slot: the planes and the conv part of each state. A key plane comes first, and its value
/// plane follows it.
#[derive(Clone, Debug)]
pub struct SlotMemory {
    pub cache: KvFormat,
    #[cfg(feature = "oracle-pages")]
    pub oracle_windows: Option<[u16; 2]>,
    #[cfg(feature = "oracle-pages")]
    pub oracle_staging: Option<u64>,
    #[cfg(feature = "oracle-pages")]
    pub oracle_host_history: bool,
    #[cfg(feature = "oracle-pages")]
    pub oracle_recent: Vec<u64>,
    #[cfg(feature = "oracle-pages")]
    pub oracle_active: bool,
    /// The positions of the slot.
    pub seq: usize,
    /// The planes of each state.
    pub planes: Vec<u64>,
    /// The conv part of each state: 3 rows of 6,656 values, oldest first.
    pub conv: Vec<u64>,
}

impl SlotMemory {
    /// The memory of a slot of `seq` positions with `extra` entries of the reserve, from `z`.
    pub fn new(z: &mut dyn FnMut(usize) -> u64, seq: usize, extra: usize) -> Self {
        Self::with_cache(z, seq, extra, KvFormat::F32)
    }

    pub fn with_cache(z: &mut dyn FnMut(usize) -> u64, seq: usize, extra: usize, cache: KvFormat) -> Self {
        Self::with_allocations(&mut |bytes, _| z(bytes), seq, extra, cache)
    }

    pub(crate) fn with_allocations(
        allocate: &mut dyn FnMut(usize, bool) -> u64,
        seq: usize,
        extra: usize,
        cache: KvFormat,
    ) -> Self {
        let mut planes = Vec::new();
        let mut conv = Vec::new();
        for s in 0..LAYERS + extra {
            planes.push(allocate(
                2 * plane_rows(seq, s) * cache.row_bytes() as usize,
                is_full(state_layer(s)),
            ));
            conv.push(allocate(spec::CONV_BYTES as usize, false));
        }
        Self {
            seq,
            planes,
            conv,
            cache,
            #[cfg(feature = "oracle-pages")]
            oracle_windows: None,
            #[cfg(feature = "oracle-pages")]
            oracle_staging: None,
            #[cfg(feature = "oracle-pages")]
            oracle_host_history: false,
            #[cfg(feature = "oracle-pages")]
            oracle_recent: Vec::new(),
            #[cfg(feature = "oracle-pages")]
            oracle_active: false,
        }
    }

    /// The entries of the reserve.
    pub fn extra(&self) -> usize {
        self.planes.len() - LAYERS
    }

    /// The ring rows of state `s`, or 0 for cells. Every sliding state holds a ring on the card (engine-abi "The host
    /// spec", "Slot sizes").
    pub fn ring(&self, s: usize) -> usize {
        if is_full(state_layer(s)) { 0 } else { RING_ROWS }
    }

    /// The device row of position `pos` in state `s`.
    fn row_of(&self, s: usize, pos: usize) -> usize {
        match self.ring(s) {
            0 => pos,
            ring => pos % ring,
        }
    }

    /// The address of the key row (`value` false) or the value row of position `pos` of state `s`.
    pub fn row(&self, s: usize, value: bool, pos: usize) -> u64 {
        let plane = if value { plane_rows(self.seq, s) } else { 0 };
        self.planes[s] + (plane + self.row_of(s, pos)) as u64 * self.cache.row_bytes()
    }

    /// The runs of device rows that hold positions `rows` of state `s`: one run, or two where a ring wraps. Each run is
    /// the address of its first row and its count of rows.
    pub fn runs(&self, s: usize, value: bool, rows: std::ops::Range<usize>) -> Vec<(u64, usize)> {
        let ring = self.ring(s);
        let n = rows.len();
        if ring > 0 && rows.start % ring + n > ring {
            let head = ring - rows.start % ring;
            vec![
                (self.row(s, value, rows.start), head),
                (self.row(s, value, rows.start + head), n - head),
            ]
        } else {
            vec![(self.row(s, value, rows.start), n)]
        }
    }
}

/// What one ring runs: a block of `n` tokens at `pos0` of one slot, and how far it goes.
#[derive(Clone, Copy, Debug)]
pub struct TaskRing<'a> {
    pub slot: &'a SlotMemory,
    pub pos0: usize,
    pub n: usize,
    /// The runs of the pass, in order (`spec::runs`).
    pub runs: &'a [Run],
    /// The runs that the ring runs, from the first. A probe of the oracle stops early.
    pub upto: usize,
    /// The block rows whose logits the ring gives. With `None`, the ring stops after the runs.
    pub logit_rows: Option<&'a [usize]>,
    /// The tasks after the norm of the embedding and before the first run: the copies of the image rows over the rows
    /// of their placeholders (engine-abi "The choices of the pass").
    pub after_embed: &'a [MkTaskDescriptor],
    /// The control items, in order. Each one changes every row of the block after each run of its layers.
    pub control: &'a [Control],
    /// The taps of the pass, which read the logit rows. `None` with no tap.
    pub taps: Option<TapRing<'a>>,
}

/// At most two resident runs of rows in the recent mirror.
#[cfg(feature = "oracle-pages")]
pub(crate) fn recent_runs(from: usize, n: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let first = from % RING_ROWS;
    let head = n.min(RING_ROWS - first);
    [(0, first, head), (head, 0, n - head)]
        .into_iter()
        .filter(|&(_, _, len)| len != 0)
}

/// The tasks of a pass: the tasks before the first run, the tasks of each run, and the tasks after the last run.
#[derive(Clone, Debug, Default)]
pub struct Pass {
    pub head: Vec<MkTaskDescriptor>,
    pub runs: Vec<Vec<MkTaskDescriptor>>,
    pub tail: Vec<MkTaskDescriptor>,
    /// The bytes that the engine writes to the card before the pass: the tables of the attention of a batch.
    pub writes: Vec<(u64, Vec<u8>)>,
}

impl Pass {
    /// The launches of the pass: whole runs, at most `limit` tasks each. The head goes with the first run, and the tail
    /// with the last. A run longer than `limit` is a defect of the builder.
    pub fn launches(&self, limit: usize) -> Vec<Vec<MkTaskDescriptor>> {
        let mut out: Vec<Vec<MkTaskDescriptor>> = vec![self.head.clone()];
        for run in &self.runs {
            assert!(
                run.len() <= limit,
                "a run of {} tasks does not fit a launch of {limit}",
                run.len()
            );
            if out.last().unwrap().len() + run.len() > limit {
                out.push(Vec::new());
            }
            out.last_mut().unwrap().extend_from_slice(run);
        }
        if out.last().unwrap().len() + self.tail.len() > limit {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().extend_from_slice(&self.tail);
        out.retain(|launch| !launch.is_empty());
        out
    }

    /// The count of tasks.
    pub fn len(&self) -> usize {
        self.head.len() + self.runs.iter().map(Vec::len).sum::<usize>() + self.tail.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A matmul on the tiled path: one row sums in the order of 2 to 8 rows (`FLAG_TILED`). Thus a decode row gets the
/// same bits in a batch of 1 to 8 rows (engine-abi "The first Inkling 2 binding", "The bits of a decode step").
fn tiled(mut task: MkTaskDescriptor) -> MkTaskDescriptor {
    task.flags |= FLAG_TILED;
    task
}

/// The tasks of one pass. The ids are in `bufs.ids`. After the pass, `bufs.x` holds the residual after the runs that
/// ran, `bufs.e_norm` the final norm, and row `i` of `bufs.logits` the logits of logit row `i` after the softcap.
pub fn pass(w: &Weights, bufs: &Bufs, ring: TaskRing<'_>) -> Pass {
    let TaskRing {
        slot,
        pos0,
        n,
        runs,
        upto,
        logit_rows,
        after_embed,
        control,
        taps,
    } = ring;
    assert!(
        n >= 1 && n <= bufs.max_block && pos0 + n <= slot.seq,
        "positions {pos0} to {} do not fit a block of {} in a slot of {}; the engine checks the pass first",
        pos0 + n,
        bufs.max_block,
        slot.seq
    );
    let place = Place { slot, pos0, n, row: 0 };
    build(w, bufs, &[place], (runs, upto), logit_rows, after_embed, control, taps)
}

/// What a batch runs: one decode row on each of several slots, each at its own position, with one count of cycles and
/// one control list for all of them (engine-abi "The first Inkling 2 binding", "A batch of decode rows"). The ids are
/// in `bufs.ids`, one for each row.
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    /// The slot of each row and the position of its token.
    pub rows: &'a [(&'a SlotMemory, usize)],
    /// The runs of the pass, in order (`spec::runs`).
    pub runs: &'a [Run],
    pub control: &'a [Control],
}

/// The tasks of a batch. The ops of the weights run once over the rows: the matmuls on the tiled path, and the other
/// ops one row at a time inside a task. Each row has its own convolutions, key and value rows, clips with the log
/// scale, and attention on its own slot, as a pass of one row has. Thus a row gets the bits of a pass alone, and row
/// `i` of `bufs.logits` holds the logits of row `i`.
pub fn batch(w: &Weights, bufs: &Bufs, batch: Batch<'_>) -> Pass {
    let Batch { rows, runs, control } = batch;
    assert!(
        (1..=MAX_BATCH_ROWS.min(bufs.max_block)).contains(&rows.len()),
        "a batch has 1 to {} rows, not {}; the engine checks the pass first",
        MAX_BATCH_ROWS.min(bufs.max_block),
        rows.len()
    );
    let places: Vec<Place<'_>> = rows
        .iter()
        .enumerate()
        .map(|(row, (slot, pos0))| {
            assert!(
                *pos0 < slot.seq,
                "position {pos0} does not fit a slot of {}; the engine checks the pass first",
                slot.seq
            );
            Place {
                slot,
                pos0: *pos0,
                n: 1,
                row,
            }
        })
        .collect();
    let logit_rows: Vec<usize> = (0..rows.len()).collect();
    build(
        w,
        bufs,
        &places,
        (runs, runs.len()),
        Some(&logit_rows),
        &[],
        control,
        None,
    )
}

/// The most runs of a pass: the layers and the largest reserve.
pub const MAX_RUNS: usize = LAYERS + spec::MAX_EXTRA_RUNS;

/// The bytes of the table of the attention of a batch, for one run: 4 words for each row.
pub const ROWS_TABLE_BYTES: usize = MAX_BATCH_ROWS * 16;

/// The most rows of a batch: the tiled path of `OP_MATMUL` takes 2 to 8 rows, and a row path of the experts takes 1
/// to 8 tokens. A ninth row would take another path, with other bits.
pub const MAX_BATCH_ROWS: usize = 8;

/// One context of a ring: a block of `n` tokens at `pos0` of `slot`, in the rows `row..row + n` of the buffers.
#[derive(Clone, Copy, Debug)]
struct Place<'a> {
    slot: &'a SlotMemory,
    pos0: usize,
    n: usize,
    row: usize,
}

/// The tasks of a ring over the contexts `places`, which hold the rows of the buffers in order.
#[allow(clippy::too_many_arguments)]
fn build(
    w: &Weights,
    bufs: &Bufs,
    places: &[Place<'_>],
    (runs, upto): (&[Run], usize),
    logit_rows: Option<&[usize]>,
    after_embed: &[MkTaskDescriptor],
    control: &[Control],
    taps: Option<TapRing<'_>>,
) -> Pass {
    let n: usize = places.iter().map(|p| p.n).sum();
    assert!(
        places
            .iter()
            .enumerate()
            .all(|(i, p)| p.row == places[..i].iter().map(|q| q.n).sum::<usize>())
            && (1..=bufs.max_block).contains(&n),
        "the contexts of a ring hold rows 0 to {n} of the buffers in order, in a block of {}",
        bufs.max_block
    );
    assert!(
        upto <= runs.len() && (upto == runs.len() || logit_rows.is_none()),
        "a ring gives logits only after every run"
    );
    assert!(
        taps.is_none() || logit_rows.is_some(),
        "the taps read the logit rows, so a ring with a tap gives logits"
    );
    let tapped: Option<(TapRing<'_>, &[usize])> = taps.map(|t| (t, logit_rows.expect("checked above")));
    if let Some((t, _)) = tapped {
        assert!(
            runs.len() <= t.bufs.runs,
            "the taps hold {} runs, and the pass has {}",
            t.bufs.runs,
            runs.len()
        );
    }
    let cycles = runs.iter().filter_map(|r| r.cycle).max().unwrap_or(1);
    let (n32, h32) = (n as u32, HIDDEN as u32);
    let mut embed = vec![
        tasks::embed(bufs.ids, w.embed, bufs.o, n32, h32, 0, false, false),
        tasks::rmsnorm(bufs.o, w.embed_norm, bufs.x, n32, h32, EPS, false),
    ];
    embed.extend_from_slice(after_embed);
    let mut pass = Pass {
        head: embed,
        ..Pass::default()
    };
    for (r, run) in runs.iter().take(upto).enumerate() {
        let lab = Lab {
            control,
            taps: tapped,
            index: r,
        };
        let tasks = run_tasks(w, bufs, places, n, *run, cycles, lab, &mut pass.writes);
        pass.runs.push(tasks);
    }
    if let Some(rows) = logit_rows {
        assert!(
            rows.len() <= MAX_LOGIT_ROWS,
            "a pass gives at most {MAX_LOGIT_ROWS} logit rows"
        );
        let t = &mut pass.tail;
        // The output residual over the 4 block outputs and the last row, then the final norm.
        t.push(tasks::attn_residual(
            bufs.blocks,
            4,
            bufs.x,
            w.output_query,
            1,
            bufs.e,
            n32,
            h32,
            bufs.max_block as u32,
        ));
        t.push(tasks::rmsnorm(bufs.e, w.norm, bufs.e_norm, n32, h32, EPS, false));
        // Each logit row is its own matmul of one row, so its bits do not depend on the other logit rows.
        for (i, row) in rows.iter().enumerate() {
            assert!(*row < n, "logit row {row} is outside the block of {n}");
            let mut head = tiled(tasks::matmul(
                bufs.e_norm + (row * HIDDEN * 4) as u64,
                w.head,
                bufs.logits + (i * HEAD_ROWS * 4) as u64,
                1,
                HEAD_ROWS as u32,
                h32,
                false,
            ));
            head.flags |= FLAG_SOFTCAP_30;
            t.push(head);
        }
        // The block outputs that the output residual read: the normed embedding, the row after layer 5, and the row
        // after layer 17 of the last cycle. The run of layer 17 of each cycle copied the row after its layer 11.
        if let Some((tap, rows)) = tapped
            && tap.named.blocks
        {
            for (i, row) in rows.iter().enumerate() {
                let from = |p: usize| bufs.plane(bufs.blocks, p, HIDDEN) + (row * HIDDEN * 4) as u64;
                for (p, b) in [(0, 0), (1, 1), (3, cycles + 2)] {
                    t.push(tasks::copy(from(p), tap.bufs.block_row(i, b), h32));
                }
            }
        }
    }
    pass
}

/// What a run adds for the lab: the control items and the taps, and the index of the run in the pass.
#[derive(Clone, Copy, Debug)]
struct Lab<'a> {
    control: &'a [Control],
    taps: Option<(TapRing<'a>, &'a [usize])>,
    index: usize,
}

/// The copies of row `row` of each buffer `from(i)` of the tap rows, one for each logit row: `to(i)` gets `words`.
fn tap_copies(
    t: &mut Vec<MkTaskDescriptor>,
    rows: &[usize],
    from: impl Fn(usize) -> u64,
    width: usize,
    to: impl Fn(usize) -> u64,
) {
    for (i, row) in rows.iter().enumerate() {
        t.push(tasks::copy(from(0) + (row * width * 4) as u64, to(i), width as u32));
    }
}

/// The tasks of one run of one layer over the `n` rows of `places` (engine-abi "The ring of one run"). The ops of the
/// slots run for each context; the other ops run once over the rows.
#[allow(clippy::too_many_arguments)]
fn run_tasks(
    w: &Weights,
    bufs: &Bufs,
    places: &[Place<'_>],
    n: usize,
    run: Run,
    cycles: usize,
    lab: Lab<'_>,
    writes: &mut Vec<(u64, Vec<u8>)>,
) -> Vec<MkTaskDescriptor> {
    let Run {
        layer: l,
        cycle,
        state: s,
    } = run;
    let lw: &Layer = &w.layers[l];
    let full = is_full(l);
    let messages = cycle.is_some_and(|c| c >= 2);
    let (n32, h32, mb) = (n as u32, HIDDEN as u32, bufs.max_block as u32);
    let hidden_plane = |at: u64, p: usize| bufs.plane(at, p, HIDDEN);
    let words = |rows: usize, width: usize| (rows * width) as u32;
    let block = l / BLOCK;
    let first_of_block = l.is_multiple_of(BLOCK);
    let mut t = Vec::new();

    // A cycle after the first starts from the row after layer 5, and reads the messages of the cycle before it.
    if messages && l == CYCLE_START {
        t.push(tasks::copy(
            hidden_plane(bufs.blocks, 2),
            bufs.previous,
            words(n, HIDDEN),
        ));
        t.push(tasks::copy(bufs.x, bufs.y, words(n, HIDDEN)));
        t.push(tasks::copy(bufs.start, bufs.x, words(n, HIDDEN)));
    }

    // 1. The attention residual of the query, key and value inputs. Layer 0 reads the embedding row.
    let queries = if full { 3 } else { 1 };
    let mut inputs = [bufs.x; 3];
    if l > 0 {
        let blocks = if first_of_block { block } else { block + 1 };
        t.push(tasks::attn_residual(
            bufs.blocks,
            blocks as u32,
            bufs.x,
            lw.attn_queries,
            queries,
            bufs.a,
            n32,
            h32,
            mb,
        ));
        inputs = if full {
            [0, 1, 2].map(|p| hidden_plane(bufs.a, p))
        } else {
            [hidden_plane(bufs.a, 0); 3]
        };
    }
    // 2. The messages, and the gates of the query, key and value inputs.
    if messages {
        let li = l - CYCLE_START;
        let queries = w.message_queries + (li * 4 * HIDDEN * 4) as u64;
        t.push(tasks::attn_residual(
            bufs.previous,
            1,
            bufs.y,
            queries,
            4,
            bufs.m,
            n32,
            h32,
            mb,
        ));
        let g = (cycle.expect("a run with messages is in a cycle") - 2) * spec::CYCLE_LAYERS + li;
        if let Some((tap, rows)) = lab.taps
            && tap.named.messages
        {
            for k in 0..4 {
                tap_copies(
                    &mut t,
                    rows,
                    |_| hidden_plane(bufs.m, k),
                    HIDDEN,
                    |i| tap.bufs.message_row(tap.bufs.messages, i, g, k),
                );
            }
        }
        let a = [0, 1, 2].map(|p| hidden_plane(bufs.a, p));
        let m = |i: usize| hidden_plane(bufs.m, i);
        // The rows g of each gate go in the router rows, which the router of this layer writes later.
        let gs = bufs.router;
        if full {
            for i in 0..3 {
                t.extend(tasks::message_gate(a[i], m(i), lw.gates[i], a[i], gs, n32, h32));
            }
        } else {
            // A sliding layer has one residual: the key and the value gate it into planes 1 and 2 first.
            t.extend(tasks::message_gate(a[0], m(1), lw.gates[1], a[1], gs, n32, h32));
            t.extend(tasks::message_gate(a[0], m(2), lw.gates[2], a[2], gs, n32, h32));
            t.extend(tasks::message_gate(a[0], m(0), lw.gates[0], a[0], gs, n32, h32));
        }
        // The outputs of the gates of the query, the key and the value.
        if let Some((tap, rows)) = lab.taps
            && tap.named.gates
        {
            for (k, plane) in a.iter().enumerate() {
                tap_copies(
                    &mut t,
                    rows,
                    |_| *plane,
                    HIDDEN,
                    |i| tap.bufs.message_row(tap.bufs.gates, i, g, k),
                );
            }
        }
        inputs = a;
    }
    // 3. The norms.
    let h = [0, 1, 2].map(|p| hidden_plane(bufs.h, p));
    let normed = if inputs[0] == inputs[1] && inputs[1] == inputs[2] {
        t.push(tasks::rmsnorm(inputs[0], lw.norms[0], h[0], n32, h32, EPS, false));
        [h[0]; 3]
    } else {
        for i in 0..3 {
            t.push(tasks::rmsnorm(inputs[i], lw.norms[i], h[i], n32, h32, EPS, false));
        }
        h
    };
    // 4. The projections. The sinks come out of rows of 32 into rows of 24.
    let kv_in = if full { DYNAMIC_ROW } else { KV_ROW } as u32;
    let q32 = Q_ROW as u32;
    t.push(tiled(tasks::matmul(normed[0], lw.wq, bufs.q, n32, q32, h32, false)));
    t.push(tiled(tasks::matmul(
        normed[0],
        lw.wr,
        bufs.rel,
        n32,
        (HEADS * D_REL) as u32,
        h32,
        false,
    )));
    t.push(tiled(tasks::matmul(
        normed[0],
        lw.sink,
        bufs.sinks32,
        n32,
        SINK_ROWS as u32,
        h32,
        false,
    )));
    t.push(tasks::embed(
        bufs.sink_ids,
        bufs.sinks32,
        bufs.sinks,
        3 * n32,
        SINK_COPY as u32,
        0,
        true,
        false,
    ));
    t.push(tiled(tasks::matmul(
        normed[0],
        lw.gate_attn,
        bufs.gate,
        n32,
        q32,
        h32,
        false,
    )));
    t.push(tiled(tasks::matmul(
        normed[1], lw.wk, bufs.k_in, n32, kv_in, h32, false,
    )));
    t.push(tiled(tasks::matmul(
        normed[2], lw.wv, bufs.v_in, n32, kv_in, h32, false,
    )));
    // 5. The clips with the log scale of a full layer, the convolutions, and the keys and values into the slot.
    // The log scale of a full layer reads the position, so each context gets its own clips there.
    let whole = [Place { n, ..places[0] }];
    for p in if full { places } else { &whole[..] } {
        let log_p0 = full.then_some(p.pos0 as u32);
        let (q, rel) = (
            bufs.q + (p.row * Q_ROW * 4) as u64,
            bufs.rel + (p.row * HEADS * D_REL * 4) as u64,
        );
        t.push(tasks::head_clip(
            q,
            q,
            p.n as u32,
            HEADS as u32,
            HEAD_DIM as u32,
            HeadClip::L2 {
                scale: lw.q_scale,
                bound: QK_CLIP,
            },
            log_p0,
        ));
        t.push(tasks::head_clip(
            rel,
            rel,
            p.n as u32,
            HEADS as u32,
            D_REL as u32,
            HeadClip::L2 {
                scale: lw.rel_scale,
                bound: REL_CLIP,
            },
            log_p0,
        ));
    }
    let taps = |at: u64| {
        if full {
            ConvTaps::Dynamic(at)
        } else {
            ConvTaps::Fixed(at)
        }
    };
    let (kv32, row) = (KV_ROW as u32, CONV_ROW as u32);
    // The conv part of state `s` of a context, from column `c`.
    let column = |p: &Place<'_>, c: usize| p.slot.conv[s] + (c * 4) as u64;
    // Row `r` of a buffer of rows of `width` values.
    let at_row = |at: u64, r: usize, width: usize| at + (r * width * 4) as u64;
    for p in places {
        let (slot, pos0, pn) = (p.slot, p.pos0, p.n as u32);
        t.push(tasks::residual_conv(
            at_row(bufs.k_in, p.row, kv_in as usize),
            kv_in,
            taps(lw.k_conv),
            column(p, CONV_KEY),
            row,
            at_row(bufs.k_conv, p.row, KV_ROW),
            pn,
            kv32,
            pos0 as u32,
            false,
        ));
        let write_kv = |input, output, clip| {
            if slot.cache == KvFormat::Bf16 {
                tasks::head_clip_bf16(input, output, pn, KV_HEADS as u32, HEAD_DIM as u32, clip)
            } else {
                tasks::head_clip(input, output, pn, KV_HEADS as u32, HEAD_DIM as u32, clip, None)
            }
        };
        t.push(write_kv(
            at_row(bufs.k_conv, p.row, KV_ROW),
            slot.row(s, false, pos0),
            HeadClip::L2 {
                scale: 0,
                bound: QK_CLIP,
            },
        ));
        t.push(tasks::residual_conv(
            at_row(bufs.v_in, p.row, kv_in as usize),
            kv_in,
            taps(lw.v_conv),
            column(p, CONV_VALUE),
            row,
            at_row(bufs.v_conv, p.row, KV_ROW),
            pn,
            kv32,
            pos0 as u32,
            false,
        ));
        t.push(write_kv(
            at_row(bufs.v_conv, p.row, KV_ROW),
            slot.row(s, true, pos0),
            HeadClip::Rms,
        ));
        // The rows past the end of a ring move to its start, bit for bit, before the attention reads them.
        let ring = slot.ring(s);
        if ring > 0 && pos0 % ring + p.n > ring {
            let row_words = (slot.cache.row_bytes() / 4) as usize;
            let spill = words(pos0 % ring + p.n - ring, row_words);
            for value in [false, true] {
                let start = slot.row(s, value, 0);
                let past = start + ring as u64 * slot.cache.row_bytes();
                t.push(tasks::copy(past, start, spill));
            }
        }
    }
    // 6. The attention, the output gate, the output projection and the convolution after the attention. The contexts
    // of a batch share one attention task, which gives each the bits of its pass alone.
    if places.len() > 1 {
        let ring = places[0].slot.ring(s);
        assert!(lab.index < MAX_RUNS, "a pass has at most {MAX_RUNS} runs");
        let attention = Inkling2AttentionRows {
            q: bufs.q,
            rel: bufs.rel,
            proj: lw.rel_proj,
            sinks: bufs.sinks,
            out: bufs.attn,
            table: bufs.attn_rows + (lab.index * ROWS_TABLE_BYTES) as u64,
            rows: places
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    assert!(
                        p.n == 1 && p.row == i && p.slot.ring(s) == ring,
                        "a context of a batch is one row, in order, with the ring of the others"
                    );
                    (p.slot.planes[s], p.pos0 as u32, p.slot.seq as u32)
                })
                .collect(),
            ring: ring as u32,
            chunk_keys: tasks::inkling2_chunk_keys(ring as u32),
        };
        let longest = places.iter().map(|p| p.slot.seq).max().unwrap();
        assert!(
            attention.scratch_floats() <= tasks::inkling2_attn_scratch_floats(bufs.max_block, longest),
            "the attention of a batch fits the scratch of a block"
        );
        writes.push((attention.table, attention.table()));
        t.extend(if places[0].slot.cache == KvFormat::Bf16 {
            attention.tasks_bf16()
        } else {
            attention.tasks()
        });
    }
    for p in places.iter().filter(|_| places.len() == 1) {
        let ring = p.slot.ring(s);
        let attention = Inkling2Attention {
            q: at_row(bufs.q, p.row, Q_ROW),
            kv: p.slot.planes[s],
            rel: at_row(bufs.rel, p.row, HEADS * D_REL),
            proj: lw.rel_proj,
            sinks: at_row(bufs.sinks, p.row, HEADS),
            out: at_row(bufs.attn, p.row, Q_ROW),
            n: p.n as u32,
            p0: p.pos0 as u32,
            max_seq: p.slot.seq as u32,
            ring: ring as u32,
            chunk_keys: tasks::inkling2_chunk_keys(ring as u32),
        };
        let mut attention_tasks = attention.tasks();
        if p.slot.cache == KvFormat::Bf16 {
            attention_tasks = attention.tasks_bf16();
        }
        #[cfg(feature = "oracle-pages")]
        if ring == 0
            && let Some(windows) = p.slot.oracle_windows
        {
            attention_tasks = attention.tasks_oracle_bf16(windows);
            if let Some(staging) = p.slot.oracle_staging {
                let recent = attention.compact_tail() as usize;
                attention_tasks = attention.tasks_compact_bf16(windows, staging);
                let plane_rows = u64::from(attention_tasks[0].m);
                let row_bytes = p.slot.cache.row_bytes();
                for (plane, value) in [false, true].into_iter().enumerate() {
                    let mut dst = staging + plane as u64 * plane_rows * row_bytes;
                    let row_words = (row_bytes / 4) as usize;
                    for from in windows.map(|start| usize::from(start) * 64) {
                        t.push(tasks::copy(
                            p.slot.row(s, value, from),
                            dst,
                            words(spec::WINDOW, row_words),
                        ));
                        dst += spec::WINDOW as u64 * row_bytes;
                    }
                    let count = p.pos0 + p.n - recent;
                    if let Some(&mirror) = p.slot.oracle_recent.get(s) {
                        let mirror = mirror + plane as u64 * RING_ROWS as u64 * row_bytes;
                        for (offset, row, len) in recent_runs(p.pos0, p.n) {
                            t.push(tasks::copy(
                                p.slot.row(s, value, p.pos0 + offset),
                                mirror + row as u64 * row_bytes,
                                words(len, row_words),
                            ));
                        }
                        for (offset, row, len) in recent_runs(recent, count) {
                            t.push(tasks::copy(
                                mirror + row as u64 * row_bytes,
                                dst + offset as u64 * row_bytes,
                                words(len, row_words),
                            ));
                        }
                    } else {
                        t.push(tasks::copy(p.slot.row(s, value, recent), dst, words(count, row_words)));
                    }
                }
            }
        }
        t.extend(attention_tasks);
    }
    t.push(tasks::output_gate(bufs.attn, bufs.gate, bufs.attn, n32, q32));
    t.push(tiled(tasks::matmul(bufs.attn, lw.wo, bufs.o, n32, h32, q32, false)));
    // 7. On the first layer of a block, `x` is a new block output and `r = o`. Else `r = x + o`.
    if first_of_block {
        t.push(tasks::copy(bufs.x, hidden_plane(bufs.blocks, block), words(n, HIDDEN)));
    }
    for p in places {
        t.push(tasks::residual_conv(
            at_row(bufs.o, p.row, HIDDEN),
            h32,
            ConvTaps::Fixed(lw.attn_conv),
            column(p, CONV_ATTN),
            row,
            at_row(bufs.x, p.row, HIDDEN),
            p.n as u32,
            h32,
            p.pos0 as u32,
            !first_of_block,
        ));
    }
    // 8. The expert input, its gate, the norm, the router, the experts and the convolution after them: `x = r + f`.
    t.push(tasks::attn_residual(
        bufs.blocks,
        block as u32 + 1,
        bufs.x,
        lw.mlp_query,
        1,
        bufs.e,
        n32,
        h32,
        mb,
    ));
    if messages {
        // The rows g go in the router rows: the router writes them after the gate.
        t.extend(tasks::message_gate(
            bufs.e,
            hidden_plane(bufs.m, 3),
            lw.gates[3],
            bufs.e,
            bufs.router,
            n32,
            h32,
        ));
        if let Some((tap, rows)) = lab.taps
            && tap.named.gates
        {
            let g = (cycle.expect("a run with messages is in a cycle") - 2) * spec::CYCLE_LAYERS + l - CYCLE_START;
            tap_copies(
                &mut t,
                rows,
                |_| bufs.e,
                HIDDEN,
                |i| tap.bufs.message_row(tap.bufs.gates, i, g, 3),
            );
        }
    }
    t.push(tasks::rmsnorm(bufs.e, lw.mlp_norm, bufs.e_norm, n32, h32, EPS, false));
    t.push(tiled(tasks::matmul(
        bufs.e_norm,
        lw.router,
        bufs.router,
        n32,
        EXPERTS as u32,
        h32,
        false,
    )));
    t.push(tasks::sigmoid_router(
        bufs.router,
        lw.router_bias,
        bufs.decisions,
        n32,
        l as u32,
    ));
    if let Some((tap, rows)) = lab.taps
        && tap.named.routes
    {
        tap_copies(
            &mut t,
            rows,
            |_| bufs.decisions,
            ROUTE_WORDS,
            |i| tap.bufs.route_row(i, lab.index),
        );
    }
    t.push(tasks::moe_plan(bufs.decisions, bufs.plan, n32));
    t.push(tasks::moe_gather(bufs.e_norm, bufs.gathered, bufs.plan, n32, h32));
    let i32_ = INTERMEDIATE as u32;
    t.push(tasks::expert_up(
        bufs.gathered,
        lw.w13,
        bufs.act,
        bufs.plan,
        i32_,
        h32,
        lw.mxfp8,
    ));
    t.push(tasks::expert_down(
        bufs.act, lw.w2, bufs.slots, bufs.plan, h32, i32_, lw.mxfp8,
    ));
    t.push(tasks::expert_sum(bufs.slots, bufs.moe, n32, h32));
    for p in places {
        t.push(tasks::residual_conv(
            at_row(bufs.moe, p.row, HIDDEN),
            h32,
            ConvTaps::Fixed(lw.mlp_conv),
            column(p, CONV_MLP),
            row,
            at_row(bufs.x, p.row, HIDDEN),
            p.n as u32,
            h32,
            p.pos0 as u32,
            true,
        ));
    }
    // The control items change the row before a later run or a copy reads it. An add or an ablate of strength 0
    // changes no bit, so it gets no task (engine-abi "Control vectors").
    let layer_vector = (l * HIDDEN * 4) as u64;
    for item in lab.control {
        let Some(strength) = item.strength_at(l) else {
            continue;
        };
        if strength == 0.0 && item.op != ControlOp::Clamp {
            continue;
        }
        t.push(tasks::inkling2_control(
            bufs.x,
            item.vector + layer_vector,
            n32,
            h32,
            item.op,
            strength,
        ));
    }
    if let Some((tap, rows)) = lab.taps {
        if tap.named.residual {
            tap_copies(
                &mut t,
                rows,
                |_| bufs.x,
                HIDDEN,
                |i| tap.bufs.residual_row(i, lab.index),
            );
        }
        // The run of layer 17 ends its cycle: block output 2 holds the row after layer 11 of the cycle.
        if tap.named.blocks
            && l == CYCLE_END - 1
            && let Some(c) = cycle
        {
            tap_copies(
                &mut t,
                rows,
                |_| hidden_plane(bufs.blocks, 2),
                HIDDEN,
                |i| tap.bufs.block_row(i, 1 + c),
            );
        }
    }
    // Each cycle starts again from the row after layer 5.
    if l == CYCLE_START - 1 && cycles > 1 {
        t.push(tasks::copy(bufs.x, bufs.start, words(n, HIDDEN)));
    }
    t
}

#[cfg(test)]
mod tests;
