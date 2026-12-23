//! The numbers of Inkling 2, the config of the engine, its limits, and the rules of its slots. None of this needs a
//! card, so the host tests cover it (`docs/new-engine.md` section 2).
//!
//! `Model::parse` reads `config.json` and refuses each value that the ops of the engine do not run (engine-abi "The
//! first Inkling 2 binding", "The host spec"). The plan reads `config.json` and the tensor headers, and no weight
//! bytes (spec 2.4).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use nagaya_abi::{
    CONTROL_TERM, Capability, ChainLimits, ControlItem, ControlLimit, CoverageSpan, CyclesLimit, Determinism, Dtype,
    FeedRule, Inputs, Kind, Lifetime, Limits, MandatoryTerm, MemoryLimits, PartId, PartKind, PartLimits, Segment,
    SegmentInputs, SlotLimit, State, Tap, TapLimit, Tier,
};
use nagaya_mk_bmg::protocol::{MAX_TASKS_PER_CARD, NUM_SCOREBOARD_EVENTS, RING_DEV_BYTES, WAKE_BYTES};
use nagaya_mk_bmg::safetensors::{self, MappedSafeTensors, TensorMeta};
use nagaya_mk_bmg::tasks;

use crate::host::ops::{
    CONV_TAPS, D_REL, EPS, EXPERTS, GATE_RANK, GATE_SOFTCAP, HEAD_DIM, HEADS, HIDDEN, INTERMEDIATE, KV_HEADS,
    LOG_ALPHA, LOG_FLOOR, LOGIT_SOFTCAP, QK_CLIP, REL_CLIP, REL_EXTENT, ROUTE_SCALE, TOP_K, UP_SOFTCAP,
};
use crate::host::weights::{BLOCK, CYCLE_END, CYCLE_START, LAYERS, LOGITS, NVFP4_LAYERS, VOCAB, is_full};
use crate::media::{self, SpanUse};
use crate::vision;

/// The engine kind in a placement profile (`AGENTS.md` "Layout": kind, model, target).
pub const KIND: &str = "mk-inkling2-bmg";

/// The family library that the engine needs (spec 11.3).
pub const FAMILY: &str = "inkling2";

/// The file of the weights in the model folder.
pub const WEIGHTS_FILE: &str = "model-00001-of-00001.safetensors";

/// The feed block when the config names none, and the largest feed block. The spill of a ring holds one block.
pub const DEFAULT_MAX_BLOCK: usize = 512;
pub const MAX_BLOCK: usize = 512;

/// The positions of a slot when the config gives a count of slots.
pub const SLOT_TOKENS: usize = 32_768;

/// The most positions of one slot: `model_max_length` of the post-trained checkpoints (`1_048_576`).
pub const MAX_SLOT_TOKENS: usize = 1_048_576;

/// `model_max_length` of pretrained base checkpoints (`524_288`).
pub const BASE_MAX_SLOT_TOKENS: usize = 524_288;

/// `pad_token_id` of pretrained base checkpoints (`<|unused|>`).
pub const BASE_PAD_TOKEN: u32 = 199_998;

/// The longest quantum in milliseconds (D8). The slowest text pass measured is about 2,020 ms, a block of 512 at
/// 164,352 positions. The bound leaves room over it and stays under the 10 s of the guidance of D8.
pub const MAX_QUANTUM_MS: u32 = 5_000;

/// The most segments in a pass. Two or more segments are a batch of decode rows, each on its own slot. The tiled path
/// of the matmuls and the row path of the experts keep the bits of a row for 1 to 8 rows (engine-abi "A batch of
/// decode rows").
pub const MAX_SEGMENTS: u32 = crate::model::MAX_BATCH_ROWS as u32;

/// The most logit rows of one pass.
pub const MAX_LOGIT_ROWS: usize = 16;

/// A sliding layer reads the keys of the last `WINDOW` positions.
pub const WINDOW: usize = 1024;

/// A sliding layer of a slot longer than this keeps its keys and values in a ring of this many rows. The row of a key
/// is its position modulo the ring. A block of 512 and the window before it span at most 1,535 positions.
pub const RING_ROWS: usize = 2048;

/// The rows past a ring that a block may write before a copy moves them to the start, as for LFM3.
pub const RING_SPILL: usize = 1024;

/// The layers of one cycle.
pub const CYCLE_LAYERS: usize = CYCLE_END - CYCLE_START;

/// The cycles of a segment with no count (`segment.cycles`). Mini is post-trained at 3 cycles.
pub const DEFAULT_CYCLES: usize = 3;

/// The reserve of each slot when the config names none: the runs of cycles 2 and 3.
pub const DEFAULT_EXTRA_RUNS: usize = (DEFAULT_CYCLES - 1) * CYCLE_LAYERS;

/// The largest reserve: the runs of cycles 2 to 5. The research model is trained at 1 to 5 cycles.
pub const MAX_EXTRA_RUNS: usize = 4 * CYCLE_LAYERS;

/// The values of one row of a conv part: the inputs of the key, the value, the attention output and the expert
/// output convolutions, in that order.
pub const CONV_ROW: usize = 2 * KV_HEADS * HEAD_DIM + 2 * HIDDEN;

/// The rows of a conv part: the 3 last inputs, oldest first.
pub const CONV_ROWS: usize = CONV_TAPS - 1;

/// The rows of the head on the card: the 200,058 logits and 6 rows of zeros. `OP_MATMUL` reads whole tiles of 16 rows
/// (engine-abi "The ring builder", "The head and the sinks").
pub const HEAD_ROWS: usize = LOGITS.next_multiple_of(16);

/// The rows of the sink projection on the card: its 24 rows and 8 rows of zeros.
pub const SINK_ROWS: usize = HEADS.next_multiple_of(16);

/// The bytes of a staging buffer of the host, as for LFM3.
pub const STAGING_BYTES: usize = 64 << 20;

const _: () = assert!(
    RING_ROWS.is_multiple_of(32)
        && RING_SPILL >= MAX_BLOCK
        && WINDOW + MAX_BLOCK + 32 <= RING_ROWS
        && SLOT_TOKENS > RING_ROWS
        && CONV_ROW == 6656
        && DEFAULT_EXTRA_RUNS == 24
);

/// The tap of the row after each run (engine-abi "The lab of Inkling 2").
pub const RESIDUAL_TAP: &str = "residual";
/// The tap of the input row of the head: the output residual through the final norm.
pub const FOLD_TAP: &str = "fold";
/// The tap of the block outputs that the attention residuals read.
pub const BLOCKS_TAP: &str = "blocks";
/// The tap of the four messages of each layer of each cycle after the first.
pub const MESSAGES_TAP: &str = "messages";
/// The tap of the output of each message gate.
pub const GATES_TAP: &str = "gates";
/// The tap of the 8 picks of each run. Its second output, `ROUTE_WEIGHTS`, holds their weights.
pub const ROUTES_TAP: &str = "routes";
pub const ROUTE_WEIGHTS: &str = "routes.weights";
/// The taps of the engine, in the order of the outputs of a pass.
pub const TAPS: [&str; 6] = [RESIDUAL_TAP, FOLD_TAP, BLOCKS_TAP, MESSAGES_TAP, GATES_TAP, ROUTES_TAP];

/// The `u32` words of one route in the buffer of the tap `routes`: a whole `MoERouteDecision`, whose first 8 words
/// are the picks and whose next 8 are their weights.
pub const ROUTE_WORDS: usize = std::mem::size_of::<nagaya_mk_bmg::protocol::MoERouteDecision>() / 4;

/// The vectors of the control table. A vector of 24 layers of 2,304 values is 221,184 bytes, so the table is
/// 1,769,472 bytes.
pub const CONTROL_TABLES: u32 = 8;

/// The taps that a pass names (spec 13.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taps {
    pub residual: bool,
    pub fold: bool,
    pub blocks: bool,
    pub messages: bool,
    pub gates: bool,
    pub routes: bool,
}

impl Taps {
    /// The taps of a pass. A name that the engine does not declare is an error that names the taps.
    pub fn of(taps: &[Tap]) -> Result<Taps, String> {
        let mut named = Taps::default();
        for tap in taps {
            let flag = match tap.name.as_str() {
                RESIDUAL_TAP => &mut named.residual,
                FOLD_TAP => &mut named.fold,
                BLOCKS_TAP => &mut named.blocks,
                MESSAGES_TAP => &mut named.messages,
                GATES_TAP => &mut named.gates,
                ROUTES_TAP => &mut named.routes,
                other => {
                    return Err(format!(
                        "the engine has no tap `{other}`; its taps are {}",
                        TAPS.join(", ")
                    ));
                }
            };
            *flag = true;
        }
        Ok(named)
    }

    /// True when the pass names a tap.
    pub fn any(&self) -> bool {
        self.residual || self.fold || self.blocks || self.messages || self.gates || self.routes
    }
}

/// The most cycles of a reserve of `extra` runs.
pub fn most_cycles(extra: usize) -> usize {
    1 + extra / CYCLE_LAYERS
}

/// The buffers of the taps for a reserve of `extra` runs, with their counts of 4-byte values, in the order of
/// `model::TapBufs`. Each holds 16 logit rows at the most cycles of the reserve. `fold` needs no buffer: the engine
/// reads the final norm of each logit row.
pub fn tap_buffers(extra: usize) -> Vec<(&'static str, usize)> {
    let (rows, runs) = (MAX_LOGIT_ROWS, LAYERS + extra);
    vec![
        (RESIDUAL_TAP, rows * runs * HIDDEN),
        (BLOCKS_TAP, rows * (most_cycles(extra) + 3) * HIDDEN),
        (MESSAGES_TAP, rows * extra * 4 * HIDDEN),
        (GATES_TAP, rows * extra * 4 * HIDDEN),
        (ROUTES_TAP, rows * runs * ROUTE_WORDS),
    ]
}

/// The device bytes of the buffers of the taps for a reserve of `extra` runs.
pub fn tap_bytes(extra: usize) -> u64 {
    tap_buffers(extra)
        .iter()
        .map(|(_, floats)| rounded(floats * 4) as u64)
        .sum()
}

/// The control table: 8 vectors of one row for each layer (engine-abi "The lab of Inkling 2").
pub fn control_limit() -> ControlLimit {
    ControlLimit {
        tables: CONTROL_TABLES,
        layers: LAYERS as u32,
        width: HIDDEN as u32,
    }
}

/// Check a write of `bytes` into entry `index` of the control table of `limit`. A wrong index, a wrong size or a
/// value that is not finite is an error that names it.
pub fn check_control_write(limit: &ControlLimit, index: u32, bytes: &[u8]) -> Result<(), String> {
    if index >= limit.tables {
        return Err(format!(
            "the control table has {} entries, not entry {index}",
            limit.tables
        ));
    }
    if bytes.len() as u64 != limit.entry_bytes() {
        return Err(format!(
            "a vector is {} layers of {} f32 values, {} bytes, not {} bytes",
            limit.layers,
            limit.width,
            limit.entry_bytes(),
            bytes.len()
        ));
    }
    match bytes
        .as_chunks::<4>()
        .0
        .iter()
        .position(|b| !f32::from_le_bytes(*b).is_finite())
    {
        Some(at) => Err(format!(
            "value {at} of the vector is not finite; the op needs finite values"
        )),
        None => Ok(()),
    }
}

/// Check the text of `generation_config.json`: its `pad_token_id` is `199998` (`<|unused|>`, base models) or `199999`
/// (`<|endoftext|>`, chat models and the placeholder of a latent position). Another value is an error that names it.
pub fn check_generation(text: &str) -> Result<(), String> {
    let root: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("generation_config.json is not JSON: {e}"))?;
    let pad = &root["pad_token_id"];
    if pad.as_u64() != Some(u64::from(BASE_PAD_TOKEN)) && pad.as_u64() != Some(u64::from(media::LATENT_TOKEN)) {
        return Err(format!(
            "generation_config.json has pad_token_id {pad}; Inkling 2 expects {BASE_PAD_TOKEN} (<|unused|>) or \
             {} (<|endoftext|>), and the engine puts {} at a latent position. The folder holds another model",
            media::LATENT_TOKEN,
            media::LATENT_TOKEN
        ));
    }
    Ok(())
}

/// Read and check `generation_config.json` of the folder `dir` (`check_generation`).
pub fn read_generation(dir: &Path) -> Result<(), String> {
    let path = dir.join("generation_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    check_generation(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The two models of the kind. They share every file but `config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// `Inkling-2-Mini`: `loop_config.is_varloop` is false.
    Mini,
    /// `TML-d24-varloop-research`: `loop_config.is_varloop` is true.
    Research,
}

/// The value that the engine needs at one key of `config.json`.
enum Want {
    Text(&'static str),
    Count(usize),
    OneOfCounts(&'static [usize]),
    /// A number, compared as the `f32` that the ops use.
    Number(f32),
    Flag(bool),
    Counts(Vec<usize>),
}

impl Want {
    fn holds(&self, v: &serde_json::Value) -> bool {
        match self {
            Want::Text(t) => v.as_str() == Some(t),
            Want::Count(n) => v.as_u64() == Some(*n as u64),
            Want::OneOfCounts(list) => v.as_u64().is_some_and(|n| list.iter().any(|&w| w as u64 == n)),
            Want::Number(x) => v.as_f64().is_some_and(|f| f as f32 == *x),
            Want::Flag(b) => v.as_bool() == Some(*b),
            Want::Counts(list) => v.as_array().is_some_and(|a| {
                a.len() == list.len() && a.iter().zip(list).all(|(v, n)| v.as_u64() == Some(*n as u64))
            }),
        }
    }

    fn show(&self) -> String {
        match self {
            Want::Text(t) => format!("\"{t}\""),
            Want::Count(n) => n.to_string(),
            Want::OneOfCounts(list) => format!("{list:?}"),
            Want::Number(x) => x.to_string(),
            Want::Flag(b) => b.to_string(),
            Want::Counts(list) => format!("{list:?}"),
        }
    }
}

/// The value at a key path such as `text_config.loop_config.core_start`.
fn at<'a>(root: &'a serde_json::Value, path: &str) -> &'a serde_json::Value {
    path.split('.').fold(root, |v, key| &v[key])
}

/// The keys of `config.json` that the ops read, with the values that they run. The research model differs only in
/// `is_varloop`, which `Model::parse` reads.
fn wanted() -> Vec<(&'static str, Want)> {
    use Want::*;
    let t = |key: &'static str, want: Want| (key, want);
    vec![
        t("model_type", Text("inkling2_loop")),
        t("text_config.model_type", Text("inkling2_loop_text")),
        t(
            "text_config.model_max_length",
            OneOfCounts(&[BASE_MAX_SLOT_TOKENS, MAX_SLOT_TOKENS]),
        ),
        t("text_config.hidden_size", Count(HIDDEN)),
        t("text_config.num_hidden_layers", Count(LAYERS)),
        t("text_config.vocab_size", Count(VOCAB)),
        t("text_config.unpadded_vocab_size", Count(LOGITS)),
        t("text_config.num_attention_heads", Count(HEADS)),
        t("text_config.num_key_value_heads", Count(KV_HEADS)),
        t("text_config.head_dim", Count(HEAD_DIM)),
        t("text_config.swa_num_attention_heads", Count(HEADS)),
        t("text_config.swa_num_key_value_heads", Count(KV_HEADS)),
        t("text_config.swa_head_dim", Count(HEAD_DIM)),
        t("text_config.d_rel", Count(D_REL)),
        t("text_config.rel_extent", Count(REL_EXTENT)),
        t("text_config.q_bias", Flag(false)),
        t("text_config.o_bias", Flag(false)),
        t("text_config.log_scaling_n_floor", Number(LOG_FLOOR)),
        t("text_config.log_scaling_alpha", Number(LOG_ALPHA)),
        t("text_config.rms_norm_eps", Number(EPS)),
        t("text_config.use_value_norm_no_gamma", Flag(true)),
        t("text_config.qk_l2_clip_threshold", Number(QK_CLIP)),
        t("text_config.rel_l2_clip_threshold", Number(REL_CLIP)),
        t(
            "text_config.local_layer_ids",
            Counts((0..LAYERS).filter(|l| !is_full(*l)).collect()),
        ),
        t("text_config.sliding_window_size", Count(WINDOW)),
        t("text_config.sconv_kernel_size", Count(CONV_TAPS)),
        t("text_config.final_logit_softcapping", Number(LOGIT_SOFTCAP)),
        t("text_config.n_layers_per_attn_res_block", Count(BLOCK)),
        t("text_config.attn_res_normalize_values", Flag(true)),
        t("text_config.n_routed_experts", Count(EXPERTS)),
        t("text_config.num_experts_per_tok", Count(TOP_K)),
        t("text_config.n_shared_experts", Count(0)),
        t("text_config.intermediate_size", Count(INTERMEDIATE)),
        t("text_config.mlp_gate_softcap", Number(GATE_SOFTCAP)),
        t("text_config.mlp_up_softcap", Number(UP_SOFTCAP)),
        t("text_config.route_scale", Number(ROUTE_SCALE)),
        t("text_config.use_gate_bias", Flag(true)),
        t("text_config.loop_config.core_start", Count(CYCLE_START)),
        t("text_config.loop_config.core_end", Count(CYCLE_END)),
        t("text_config.loop_config.num_passes", Count(DEFAULT_CYCLES)),
        t("text_config.loop_config.gate_rank", Count(GATE_RANK)),
    ]
}

impl Model {
    /// Read the model from the text of `config.json`. A value that the ops do not run is an error that names the key
    /// and the value.
    pub fn parse(text: &str) -> Result<Model, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("config.json is not JSON: {e}"))?;
        if root["architectures"][0] != "Inkling2LoopForConditionalGeneration" {
            return Err(format!(
                "config.json has architectures {}; this engine runs Inkling2LoopForConditionalGeneration",
                root["architectures"]
            ));
        }
        for (key, want) in wanted() {
            let value = at(&root, key);
            if !want.holds(value) {
                return Err(format!(
                    "config.json has {key} {value}, and the Inkling 2 engine runs {}. The folder holds another model",
                    want.show()
                ));
            }
        }
        let key = "text_config.loop_config.is_varloop";
        match at(&root, key).as_bool() {
            Some(false) => Ok(Model::Mini),
            Some(true) => Ok(Model::Research),
            None => Err(format!("config.json has {key} {}, not true or false", at(&root, key))),
        }
    }

    /// The name of the model in the identity, as the oracle files name it.
    pub fn name(self) -> &'static str {
        match self {
            Model::Mini => "inkling2-mini",
            Model::Research => "inkling2-varloop",
        }
    }

    /// Read the model from `config.json` of the folder `dir`.
    pub fn read(dir: &Path) -> Result<Model, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Model::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Read `text_config.model_max_length` from `config.json` in `dir`, after validating the model.
    pub fn max_length(dir: &Path) -> Result<usize, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Model::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: config.json is not JSON: {e}", path.display()))?;
        at(&root, "text_config.model_max_length")
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("{}: missing text_config.model_max_length", path.display()))
    }
}

/// One run of a pass: the layer whose weights it takes, its cycle, and the state of the slot that it reads and
/// writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub layer: usize,
    /// The cycle, from 1, of a run of layers 6 to 17. `None` for the layers outside the cycles.
    pub cycle: Option<usize>,
    /// The state of the slot: the layer for a run outside the cycles or in cycle 1, else `LAYERS + i` for entry `i`
    /// of the reserve.
    pub state: usize,
}

/// The runs of a pass of `cycles` cycles, in order: layers 0 to 5, each cycle of layers 6 to 17, then layers 18 to
/// 23.
pub fn runs(cycles: usize) -> Vec<Run> {
    let outside = |layer| Run {
        layer,
        cycle: None,
        state: layer,
    };
    let inner = (1..=cycles).flat_map(|c| {
        (CYCLE_START..CYCLE_END).map(move |layer| Run {
            layer,
            cycle: Some(c),
            state: if c == 1 {
                layer
            } else {
                LAYERS + (c - 2) * CYCLE_LAYERS + layer - CYCLE_START
            },
        })
    });
    (0..CYCLE_START)
        .map(outside)
        .chain(inner)
        .chain((CYCLE_END..LAYERS).map(outside))
        .collect()
}

/// The layer of state `s` of a slot: the layer itself, or the layer of entry `s - LAYERS` of the reserve.
pub fn state_layer(s: usize) -> usize {
    match s.checked_sub(LAYERS) {
        None => s,
        Some(i) => CYCLE_START + i % CYCLE_LAYERS,
    }
}

/// The name of state `s` in the name of a part: `ll` for a layer, `xii` for entry `ii` of the reserve.
fn state_name(s: usize) -> String {
    match s.checked_sub(LAYERS) {
        None => format!("{s:02}"),
        Some(i) => format!("x{i:02}"),
    }
}

/// The ring rows of a sliding run in a slot of `seq` positions, or 0 when its rows are positions.
pub fn ring_of(seq: usize) -> usize {
    if seq > RING_ROWS { RING_ROWS } else { 0 }
}

/// True when a state keeps a ring in a slot of `seq` positions: a sliding layer in a slot longer than the ring.
pub fn ringed(seq: usize, s: usize) -> bool {
    !is_full(state_layer(s)) && ring_of(seq) > 0
}

/// The rows of each key plane and each value plane of state `s` in a slot of `seq` positions. A sliding state holds a
/// ring on the card in a slot of any size, because the attention applies the window only to a ring. In a slot of
/// `RING_ROWS` positions or fewer the ring does not wrap, so the state still holds every position (`ringed`).
pub fn plane_rows(seq: usize, s: usize) -> usize {
    if is_full(state_layer(s)) {
        seq
    } else {
        RING_ROWS + RING_SPILL
    }
}

/// The `f32` values of one key row or one value row: 8 heads of 128.
pub const KV_ROW: usize = KV_HEADS * HEAD_DIM;

/// One part of the held state (engine-abi "Inkling 2", "The parts").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The keys of a state.
    K(usize),
    /// The values of a state.
    V(usize),
    /// The conv state of a state: a fixed part.
    Conv(usize),
    /// The count of cycles of the slot: a fixed part, `u32 [1]`, the last part (engine-abi "Inkling 2", "The part
    /// `cycles`").
    Cycles,
}

impl Part {
    /// The state of the slot that holds the part. The part `cycles` has no state, so a call for it is a defect.
    pub fn state(self) -> usize {
        match self {
            Part::K(s) | Part::V(s) | Part::Conv(s) => s,
            Part::Cycles => panic!("the part cycles has no state of a run; the caller must match it first"),
        }
    }
}

/// Where the bytes of a part read come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The memory of the card.
    Device,
    /// Zeros: a run that the count of the slot does not reach.
    Zeros,
    /// The count of cycles of the slot, or 0 for an empty slot.
    Count(u32),
}

/// True when a pass of `cycles` cycles runs state `s`: a state outside the reserve, or an entry of the reserve up to
/// the count.
pub fn runs_at(cycles: usize, s: usize) -> bool {
    s < LAYERS || s - LAYERS < CYCLE_LAYERS * cycles.saturating_sub(1)
}

/// The layout of the parts of a state, in the identity (`identity_numbers`). Version 2 adds the part `cycles`.
pub const STATE_LAYOUT: u32 = 2;

/// The parts in state order: `k.<ll>`, `v.<ll>` and `conv.<ll>` for each layer, then the same for each entry of a
/// reserve of `extra` runs, as `k.x<ii>`, then `cycles`. The part id is the index in this list.
pub fn part_list(extra: usize) -> Vec<Part> {
    (0..LAYERS + extra)
        .flat_map(|s| [Part::K(s), Part::V(s), Part::Conv(s)])
        .chain([Part::Cycles])
        .collect()
}

/// The parts of a state, as the ABI declares them. A full layer holds cells, a sliding layer holds a ring, and each
/// state holds a fixed conv part of 3 rows of 6,656 values, oldest first.
pub fn parts(extra: usize) -> Vec<PartLimits> {
    parts_with_cache(extra, KvFormat::F32)
}

pub fn parts_with_cache(extra: usize, cache: KvFormat) -> Vec<PartLimits> {
    part_list(extra)
        .into_iter()
        .map(|part| {
            if part == Part::Cycles {
                return PartLimits {
                    name: "cycles".to_owned(),
                    kind: PartKind::Fixed,
                    dtype: Dtype::U32,
                    shape: vec![1],
                    block_format: None,
                    stage: 0,
                };
            }
            let s = part.state();
            let row = if is_full(state_layer(s)) {
                PartKind::Cells
            } else {
                PartKind::Ring
            };
            let (prefix, kind, shape) = match part {
                Part::K(_) => ("k", row, vec![KV_HEADS as u64, HEAD_DIM as u64]),
                Part::V(_) => ("v", row, vec![KV_HEADS as u64, HEAD_DIM as u64]),
                Part::Conv(_) => ("conv", PartKind::Fixed, vec![CONV_ROWS as u64, CONV_ROW as u64]),
                Part::Cycles => unreachable!("the part cycles returned above"),
            };
            PartLimits {
                name: format!("{prefix}.{}", state_name(s)),
                kind,
                dtype: if kind == PartKind::Fixed {
                    Dtype::F32
                } else {
                    cache.dtype()
                },
                shape,
                block_format: None,
                stage: 0,
            }
        })
        .collect()
}

/// The bytes of a device allocation of `bytes`: at least 64, in steps of 64.
pub fn rounded(bytes: usize) -> usize {
    bytes.max(64).next_multiple_of(64)
}

/// On-device layout of the key and value planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    #[default]
    Bf16,
}

impl KvFormat {
    pub const fn dtype(self) -> Dtype {
        match self {
            Self::F32 => Dtype::F32,
            Self::Bf16 => Dtype::BF16,
        }
    }

    pub const fn row_bytes(self) -> u64 {
        match self {
            Self::F32 => ROW_BYTES,
            Self::Bf16 => ROW_BYTES / 2,
        }
    }
}

/// The device bytes of one slot of `seq` positions with a reserve of `extra` runs: the key and value planes and the
/// conv part of each state.
pub fn slot_bytes(seq: usize, extra: usize) -> u64 {
    slot_bytes_with_cache(seq, extra, KvFormat::F32)
}

fn slot_bytes_with_cache(seq: usize, extra: usize, cache: KvFormat) -> u64 {
    (0..LAYERS + extra)
        .map(|s| {
            (rounded(2 * plane_rows(seq, s) * cache.row_bytes() as usize) + rounded(CONV_ROWS * CONV_ROW * 4)) as u64
        })
        .sum()
}

/// The config of one engine. The factory of the process reads it from the profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// The model folder: `config.json`, the weights, and the files of the family.
    pub model_dir: PathBuf,
    /// The positions of each slot, from short to long. Thus the lowest slot that holds a job is the shortest.
    pub slots: Vec<usize>,
    /// The tokens of one block, and the feed block (engine-abi D11).
    pub max_block: usize,
    /// The entries of the reserve of each slot: the runs of the cycles after the first.
    pub extra_runs: usize,
    pub cache: KvFormat,
    /// Optional family mode override (`chat` or `base`). When `None`, auto-detected from `chat_template.jinja`.
    pub mode: Option<nagaya_family_inkling2::Mode>,
    /// Optional custom Jinja chat/prompt template file. When set without `mode`, defaults to `Mode::Base`.
    pub template: Option<PathBuf>,
}

impl Config {
    /// Check the sizes. The message names the value and the rule.
    pub fn check(&self) -> Result<(), String> {
        if self.max_block == 0 || self.max_block > MAX_BLOCK {
            return Err(format!(
                "max_block is {}; it must be 1 to {MAX_BLOCK} tokens",
                self.max_block
            ));
        }
        if self.slots.is_empty() {
            return Err("the config names no slot; give `slots`, a count of slots or a list of positions".to_owned());
        }
        if let Some(seq) = self.slots.iter().find(|seq| **seq == 0 || **seq > MAX_SLOT_TOKENS) {
            return Err(format!(
                "a slot of {seq} positions is outside 1 to {MAX_SLOT_TOKENS}, the positions of the model"
            ));
        }
        if !self.slots.is_sorted() {
            return Err(format!(
                "the slots {:?} are not in order; list them from short to long, so that a job takes the shortest \
                 slot that holds it",
                self.slots
            ));
        }
        if self.extra_runs < DEFAULT_EXTRA_RUNS
            || self.extra_runs > MAX_EXTRA_RUNS
            || !self.extra_runs.is_multiple_of(CYCLE_LAYERS)
        {
            return Err(format!(
                "extra_runs is {}; give {DEFAULT_EXTRA_RUNS}, 36 or {MAX_EXTRA_RUNS}. Each cycle after the first \
                 takes {CYCLE_LAYERS} runs, and a pass runs {DEFAULT_CYCLES} cycles",
                self.extra_runs
            ));
        }
        Ok(())
    }

    /// The positions of each slot, in slot order.
    pub fn seqs(&self) -> Vec<usize> {
        self.slots.clone()
    }

    /// The positions of the longest slot. The scratch of the attention holds its keys.
    pub fn max_seq(&self) -> usize {
        self.slots.iter().copied().max().unwrap_or(0)
    }

    /// The device bytes of all the slots.
    pub fn slots_bytes(&self) -> u64 {
        self.slots
            .iter()
            .map(|seq| slot_bytes_with_cache(*seq, self.extra_runs, self.cache))
            .sum()
    }
}

/// The counts of cycles that a config runs: 1 to `1 + extra_runs / 12`, and 3 by default (engine-abi "Inkling 2").
/// The reserve holds the runs of the cycles after the first, so it sets the most.
pub fn cycles_limit(extra_runs: usize) -> CyclesLimit {
    CyclesLimit {
        min: 1,
        max: (1 + extra_runs / CYCLE_LAYERS) as u8,
        default: DEFAULT_CYCLES as u8,
        start: CYCLE_START as u32,
        end: CYCLE_END as u32,
    }
}

/// The numbers of the identity that come from the config (spec 12.1). `max_block` sets the bits, and `extra_runs`
/// sets the parts of a state. Thus two configs that differ in either never share a recipe (spec 6.2).
pub fn identity_numbers(config: &Config) -> BTreeMap<String, String> {
    let mut numbers: BTreeMap<String, String> = [
        ("max_block", config.max_block.to_string()),
        ("ring_rows", RING_ROWS.to_string()),
        ("cycles", DEFAULT_CYCLES.to_string()),
        ("extra_runs", config.extra_runs.to_string()),
        ("state", STATE_LAYOUT.to_string()),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value))
    .collect();
    if config.cache == KvFormat::Bf16 {
        numbers.insert("kv".into(), "bf16".into());
    }
    numbers
}

/// The slot classes of the config: each run of equal sizes is one class.
pub fn slot_limits(slots: &[usize], extra: usize) -> Vec<SlotLimit> {
    slot_limits_with_cache(slots, extra, KvFormat::F32)
}

fn slot_limits_with_cache(slots: &[usize], extra: usize, cache: KvFormat) -> Vec<SlotLimit> {
    let mut classes: Vec<SlotLimit> = Vec::new();
    for &seq in slots {
        match classes.last_mut() {
            Some(class) if class.tokens == seq as u64 => class.count += 1,
            _ => classes.push(SlotLimit {
                bytes: slot_bytes_with_cache(seq, extra, cache),
                count: 1,
                tokens: seq as u64,
            }),
        }
    }
    classes
}

/// The buffers of a block of `n` tokens, with their counts of 4-byte values, in the order of `model::Bufs`. Each
/// follows a name of "The ring of one run" in engine-abi, and `model::Bufs::new` checks the names.
pub fn block_buffers(n: usize) -> Vec<(&'static str, usize)> {
    let q = HEADS * HEAD_DIM;
    let decision = std::mem::size_of::<nagaya_mk_bmg::protocol::MoERouteDecision>() / 4;
    vec![
        ("ids", n),
        ("sink ids", 3 * n),
        ("x", n * HIDDEN),
        ("B", 4 * n * HIDDEN),
        ("P", n * HIDDEN),
        ("y", n * HIDDEN),
        ("x after layer 5", n * HIDDEN),
        ("a_q, a_k, a_v", 3 * n * HIDDEN),
        ("m", 4 * n * HIDDEN),
        ("h_q, h_k, h_v", 3 * n * HIDDEN),
        ("query", n * q),
        ("bias states", n * HEADS * D_REL),
        ("sinks of the matmul", n * SINK_ROWS),
        ("sinks", n * HEADS),
        ("output gate", n * q),
        ("key input", n * (KV_ROW + KV_HEADS * CONV_TAPS)),
        ("value input", n * (KV_ROW + KV_HEADS * CONV_TAPS)),
        ("key", n * KV_ROW),
        ("value", n * KV_ROW),
        ("attention", n * q),
        ("o", n * HIDDEN),
        ("e", n * HIDDEN),
        ("norm of e", n * HIDDEN),
        ("router", n * EXPERTS),
        ("decisions", n * decision),
        ("plan", nagaya_mk_bmg::protocol::MOE_PLAN_BYTES.div_ceil(4)),
        ("gathered rows", n * TOP_K * HIDDEN),
        ("activations", n * TOP_K * INTERMEDIATE),
        ("down rows", n * TOP_K * HIDDEN),
        ("f", n * HIDDEN),
        ("logits", MAX_LOGIT_ROWS * HEAD_ROWS),
        // The tables of the attention of a batch: 4 words for each row of each run (`model::ROWS_TABLE_BYTES`).
        (
            "attention rows",
            crate::model::MAX_RUNS * crate::model::MAX_BATCH_ROWS * 4,
        ),
    ]
}

/// The device bytes of the buffers of a block of `max_block` tokens.
pub fn bufs_bytes(max_block: usize) -> u64 {
    block_buffers(max_block)
        .iter()
        .map(|(_, floats)| rounded(floats * 4) as u64)
        .sum()
}

/// The floats of the scratch of the ring for slots of up to `max_seq` positions: the scratch of `OP_INKLING2_ATTN` for
/// a block of `MAX_BLOCK` positions.
pub fn scratch_floats(max_seq: usize) -> usize {
    tasks::inkling2_attn_scratch_floats(MAX_BLOCK, max_seq)
}

/// The device bytes of the ring of one card: the scoreboard, the scratch, the wake buffer and the device copy of the
/// tasks.
pub(crate) fn ring_device_bytes(max_seq: usize) -> u64 {
    (NUM_SCOREBOARD_EVENTS * 4 + scratch_floats(max_seq).max(1) * 4 + WAKE_BYTES + RING_DEV_BYTES) as u64
}

/// The host bytes of the ring and of the copies: the tasks, the statistics and the staging buffer.
pub fn pinned_bytes() -> u64 {
    (MAX_TASKS_PER_CARD * 64 + 32 * 64 + STAGING_BYTES) as u64
}

fn term(name: &str, tier: Tier, bytes: u64) -> MandatoryTerm {
    MandatoryTerm {
        name: name.to_owned(),
        tier,
        bytes,
        lifetime: Lifetime::Engine,
        kinds: vec![Kind::Prefill, Kind::Decode, Kind::Read, Kind::Copy],
    }
}

/// The limits for a config, with the device bytes of the weights of the text model. The tower of images adds its
/// weights as the term `vision`, and its buffers to `work` (engine-abi "The choices of the pass").
pub fn limits(config: &Config, weights: u64) -> Limits {
    let work = bufs_bytes(config.max_block)
        + vision::PassBufs::bytes(config.max_block)
        + ring_device_bytes(config.max_seq())
        + tap_bytes(config.extra_runs);
    let control = control_limit();
    Limits {
        // A drop frees the weights, the slots, the buffers and the context of the card.
        capabilities: vec![
            Capability::Parts,
            Capability::Slots,
            Capability::Coverage,
            Capability::Close,
            Capability::Cycles,
            Capability::Control,
        ],
        parts: parts_with_cache(config.extra_runs, config.cache),
        // Both models hold the tower, so both take the rows of images.
        inputs: Inputs::TokensAndRows,
        devices: vec![0],
        stages: Vec::new(),
        // A batch has one row for each segment, and the buffers hold `max_block` rows.
        max_segments: MAX_SEGMENTS.min(config.max_block as u32),
        max_pass_inputs: config.max_block as u32,
        max_logit_rows: MAX_LOGIT_ROWS as u32,
        slots: slot_limits_with_cache(&config.seqs(), config.extra_runs, config.cache),
        max_quantum_ms: MAX_QUANTUM_MS,
        // The tower of a large image runs in a long pass (engine-abi D8, "The time of a large image").
        max_long_quantum_ms: std::num::NonZeroU32::new(crate::bound::MAX_LONG_QUANTUM_MS),
        memory: MemoryLimits {
            mandatory: vec![
                term("weights", Tier::Device(0), weights),
                term("vision", Tier::Device(0), vision::WEIGHTS_BYTES as u64),
                term("kv", Tier::Device(0), config.slots_bytes()),
                term("work", Tier::Device(0), work),
                term("pinned", Tier::Host, pinned_bytes()),
                term(CONTROL_TERM, Tier::Device(0), control.table_bytes()),
            ],
            elastic: Vec::new(),
        },
        chain: ChainLimits {
            max_depth: 0,
            delta_fraction: 0.0,
        },
        // The matmuls of the interpreter choose their reduction by the token count of a pass (engine-abi D11).
        segments_exact: false,
        determinism: Determinism::Always,
        bit_dependence: Vec::new(),
        taps: TAPS
            .iter()
            .map(|name| TapLimit {
                name: (*name).to_owned(),
                // The tap residual gives the row after each run (engine-abi "The lab of Inkling 2").
                conditions: if *name == RESIDUAL_TAP {
                    vec![nagaya_abi::TAP_EACH_RUN.to_owned()]
                } else {
                    Vec::new()
                },
            })
            .collect(),
        checkpoint_grain: None,
        residual_row_bytes: 0,
        control: Some(control),
        feed: Some(FeedRule {
            block: config.max_block as u64,
            decode_rows_alone: false,
        }),
        // The engine runs cycles, not layer loops (engine-abi "Inkling 2").
        layer_loops: None,
        cycles: Some(cycles_limit(config.extra_runs)),
        drafts: None,
    }
}

/// The bytes of the slab of one expert matrix on the card (`repack::expert_slab`): the codes, the scales, and one
/// `f32` factor of each expert for NVFP4.
pub fn expert_slab_bytes(experts: usize, rows: usize, cols: usize, mx: bool) -> usize {
    let (row_bytes, row_scales, factors) = if mx {
        (cols, cols / 32, 0)
    } else {
        (cols / 2, cols / 16, 4 * experts)
    };
    experts * rows * (row_bytes + row_scales) + factors
}

/// The tensor `name` of the header, which must have `dtype` and `shape`.
pub(crate) fn tensor<'a>(
    tensors: &'a HashMap<String, TensorMeta>,
    name: &str,
    dtype: safetensors::Dtype,
    shape: &[usize],
) -> Result<&'a TensorMeta, String> {
    let meta = tensors
        .get(name)
        .ok_or_else(|| format!("the checkpoint holds no tensor {name}. The file is not Inkling 2, or it is damaged"))?;
    if meta.dtype != dtype || meta.shape != shape {
        return Err(format!(
            "the tensor {name} is {:?} {:?}, and the engine needs {dtype:?} {shape:?}. The file is not Inkling 2",
            meta.dtype, meta.shape
        ));
    }
    Ok(meta)
}

/// Each tensor of `model.llm.` that the load reads, with its dtype and its shape (engine-abi "The host spec", "The
/// term `weights`"). The plan checks each one, so the load never meets a missing tensor.
pub fn text_tensors() -> Vec<(String, safetensors::Dtype, Vec<usize>)> {
    use safetensors::Dtype::{BF16, F8E4M3, F32, U8};
    let mut out = Vec::new();
    let mut t = |name: String, dtype, shape: &[usize]| out.push((format!("model.llm.{name}"), dtype, shape.to_vec()));
    t("embed.weight".into(), BF16, &[VOCAB, HIDDEN]);
    t("unembed.weight".into(), BF16, &[VOCAB, HIDDEN]);
    t("embed_norm.weight".into(), BF16, &[HIDDEN]);
    t("norm.weight".into(), BF16, &[HIDDEN]);
    t("attn_res.output_query".into(), F32, &[HIDDEN]);
    t(
        "middle_cycle_cross_pass_queries".into(),
        F32,
        &[2 * CYCLE_LAYERS, HIDDEN],
    );
    t(
        "middle_cycle_cross_pass_kv_queries".into(),
        F32,
        &[2 * CYCLE_LAYERS, HIDDEN],
    );
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for l in 0..LAYERS {
        let full = is_full(l);
        if l > 0 {
            // The queries of the input of layer `l` have the index `l - 1`: layer 0 reads the embedding row. A full
            // layer has three: query, key and value.
            let rows: &[usize] = if full { &[3, HIDDEN] } else { &[HIDDEN] };
            t(format!("attn_res.attn_queries.{}", l - 1), F32, rows);
        }
        t(format!("attn_res.mlp_queries.{l}"), F32, &[HIDDEN]);
        let mut layer = |name: &str, dtype, shape: &[usize]| t(format!("layers.{l}.{name}"), dtype, shape);
        layer("mlp_norm.weight", BF16, &[HIDDEN]);
        if full {
            for norm in ["q", "k", "v"] {
                layer(&format!("{norm}_input_norm.weight"), BF16, &[HIDDEN]);
            }
            for conv in ["k", "v"] {
                layer(&format!("attn.{conv}_sconv.static_w"), BF16, &[CONV_TAPS, kv]);
                layer(
                    &format!("attn.{conv}_sconv.weight_proj"),
                    BF16,
                    &[CONV_TAPS * KV_HEADS, HIDDEN],
                );
            }
        } else {
            layer("attn_norm.weight", BF16, &[HIDDEN]);
            for conv in ["k", "v"] {
                layer(&format!("attn.{conv}_sconv.weight"), BF16, &[kv, 1, CONV_TAPS]);
            }
        }
        layer("attn.wq_du.weight", BF16, &[q, HIDDEN]);
        layer("attn.wr_du.weight", BF16, &[HEADS * D_REL, HIDDEN]);
        layer("attn.attn_sink_proj.weight", BF16, &[HEADS, HIDDEN]);
        layer("attn.gate_attn.weight", BF16, &[q, HIDDEN]);
        layer("attn.wk_dv.weight", BF16, &[kv, HIDDEN]);
        layer("attn.wv_dv.weight", BF16, &[kv, HIDDEN]);
        layer("attn.wo_ud.weight", BF16, &[HIDDEN, q]);
        layer("attn.q_l2_clip.scale", BF16, &[HEADS, HEAD_DIM]);
        layer("attn.rel_l2_clip.scale", BF16, &[HEADS, D_REL]);
        layer("attn.rel_logits_proj.proj", BF16, &[D_REL, REL_EXTENT]);
        layer("attn_sconv.weight", BF16, &[HIDDEN, 1, CONV_TAPS]);
        layer("mlp_sconv.weight", BF16, &[HIDDEN, 1, CONV_TAPS]);
        layer("mlp.gate.weight", BF16, &[EXPERTS, HIDDEN]);
        layer("mlp.gate.bias", F32, &[EXPERTS]);
        if (CYCLE_START..CYCLE_END).contains(&l) {
            for g in ["attn", "k", "v", "mlp"] {
                layer(&format!("controllers.{g}.down_weight"), BF16, &[GATE_RANK, 2 * HIDDEN]);
                layer(&format!("controllers.{g}.forget_weight"), BF16, &[HIDDEN, GATE_RANK]);
                layer(&format!("controllers.{g}.gain_weight"), BF16, &[HIDDEN, GATE_RANK]);
            }
        }
        let mx = l >= NVFP4_LAYERS;
        for (w, rows, cols) in [("w13", 2 * INTERMEDIATE, HIDDEN), ("w2", HIDDEN, INTERMEDIATE)] {
            let p = |name: &str| format!("mlp.experts.{w}_{name}");
            if mx {
                // E4M3 values, and one UE8M0 scale in a `u8` for each 32 values.
                layer(&p("weight"), F8E4M3, &[EXPERTS, rows, cols]);
                layer(&p("weight_scale"), U8, &[EXPERTS, rows, cols / 32]);
            } else {
                // Two E2M1 codes in a `u8`, one E4M3 scale for each 16 values, and the two numbers of the factor.
                layer(&p("weight"), U8, &[EXPERTS, rows, cols / 2]);
                layer(&p("weight_scale"), F8E4M3, &[EXPERTS, rows, cols / 16]);
                layer(&p("weight_amax"), F32, &[EXPERTS]);
                layer(&p("weight_outer_scale_denominator"), F32, &[1]);
            }
        }
    }
    out
}

/// The device bytes of the weights from the table of tensors of the checkpoint. Each tensor of `text_tensors` must be
/// there with its dtype and shape. Each expert matrix is one slab, the embedding keeps its first `LOGITS` rows, the
/// head holds `HEAD_ROWS` rows, each sink projection `SINK_ROWS` rows, and each other tensor keeps its bytes. The
/// tensors of `vision::tensors` are the term `vision`: the plan checks them as `vision::load` does, and they add no
/// bytes here. Any other tensor is refused.
pub fn weights_bytes_of(tensors: &HashMap<String, TensorMeta>) -> Result<u64, String> {
    let mut total = 0usize;
    vision::check_tensors(tensors)?;
    let mut read: HashSet<String> = vision::tensors().into_iter().map(|(name, _, _)| name).collect();
    for (name, dtype, shape) in text_tensors() {
        let meta = tensor(tensors, &name, dtype, &shape)?;
        total += if let Some(rest) = name.strip_suffix("_weight")
            && let Some((_, w)) = rest.rsplit_once(".mlp.experts.")
        {
            let (rows, cols) = if w == "w13" {
                (2 * INTERMEDIATE, HIDDEN)
            } else {
                (HIDDEN, INTERMEDIATE)
            };
            rounded(expert_slab_bytes(
                EXPERTS,
                rows,
                cols,
                dtype == safetensors::Dtype::F8E4M3,
            ))
        } else if name.contains(".mlp.experts.") {
            // The scales and the factor go into the slab of their matrix.
            0
        } else if name == "model.llm.embed.weight" {
            rounded(LOGITS * HIDDEN * 2)
        } else if name == "model.llm.unembed.weight" {
            rounded(HEAD_ROWS * HIDDEN * 2)
        } else if name.ends_with(".attn.attn_sink_proj.weight") {
            rounded(SINK_ROWS * HIDDEN * 2)
        } else {
            rounded(meta.data_end - meta.data_start)
        };
        read.insert(name);
    }
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    if let Some(name) = names.into_iter().find(|name| !read.contains(*name)) {
        return Err(format!(
            "the checkpoint holds the tensor {name}, which the Inkling 2 engine does not know. The file is not \
             Inkling 2"
        ));
    }
    Ok(total as u64)
}

/// The device bytes of the weights in the folder `dir`, from the tensor headers.
pub fn weights_bytes(dir: &Path) -> Result<u64, String> {
    let map = MappedSafeTensors::open(&dir.join(WEIGHTS_FILE))?;
    weights_bytes_of(&map.view()?.tensors)
}

/// The facts of the identity that come from the family library: the family name, the tokenizer hash and the template
/// (spec 11.3, 12.1). The registry compares the hash with the family's at the start, so both come from one function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextFacts {
    pub family: &'static str,
    pub tokenizer_hash: String,
    pub template: String,
}

/// The text facts of the model folder `dir`, from the family library of its files.
pub fn text_facts(dir: &Path) -> Result<TextFacts, String> {
    text_facts_with(dir, None, None)
}

/// The text facts of the model folder `dir`, with optional family `mode` override and custom `template` path.
pub fn text_facts_with(
    dir: &Path,
    mode: Option<nagaya_family_inkling2::Mode>,
    template: Option<&Path>,
) -> Result<TextFacts, String> {
    let mut files = nagaya_family_inkling2::Files::read(dir)
        .map_err(|e| format!("cannot read the Inkling 2 family from {}: {e}", dir.display()))?;
    if let Some(path) = template {
        files.template = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read custom template {}: {e}", path.display()))?;
        if mode.is_none() {
            files.mode = nagaya_family_inkling2::Mode::Base;
        }
    }
    if let Some(m) = mode {
        files.mode = m;
    }
    let family_name = match files.mode {
        nagaya_family_inkling2::Mode::Chat => nagaya_family_inkling2::FAMILY,
        nagaya_family_inkling2::Mode::Base => nagaya_family_inkling2::FAMILY_BASE,
    };
    let family = nagaya_family_inkling2::Inkling2Family::from_files(files)
        .map_err(|e| format!("cannot build the Inkling 2 family from {}: {e}", dir.display()))?;
    Ok(TextFacts {
        family: family_name,
        tokenizer_hash: family.tokenizer_hash().to_owned(),
        template: family.template().to_owned(),
    })
}

/// Headroom left free on the card after an Inkling 2 open so the driver does not spill buffers into system memory.
/// On a 32 GiB B70 card this leaves 31.5 GiB usable.
pub const MIN_FREE_AFTER_BYTES: u64 = 512 << 20;

/// Device bytes required on card 0 by a planned [`Limits`] (`weights`, `vision`, `kv`, `work`, and `control`).
/// `work` already includes `ring_device_bytes(config.max_seq())`.
pub fn device_bytes(limits: &Limits) -> u64 {
    limits
        .memory
        .mandatory
        .iter()
        .filter(|term| term.tier == Tier::Device(0))
        .map(|term| term.bytes)
        .sum()
}

/// Check whether a planned open of `planned` device bytes fits `device_memory_bytes` given this process's current
/// `xe` card memory and `freed_bytes` released by unloads, keeping [`MIN_FREE_AFTER_BYTES`] free.
pub fn open_memory_problem(
    planned: u64,
    current: nagaya_mk_bmg::vram::CardMemory,
    device_memory_bytes: u64,
    freed_bytes: u64,
) -> Option<String> {
    if current.resident < current.vram {
        return Some(format!(
            "cannot open `{KIND}`: {} bytes of this process's buffers are already in system memory \
             (drm-resident-vram0 {} < drm-total-vram0 {}). Unload engines or reduce `slots` before loading",
            current.vram - current.resident,
            current.resident,
            current.vram
        ));
    }
    let used_after = current.vram.saturating_sub(freed_bytes);
    let needed = used_after.saturating_add(planned).saturating_add(MIN_FREE_AFTER_BYTES);
    if needed > device_memory_bytes {
        let short = needed - device_memory_bytes;
        return Some(format!(
            "cannot open `{KIND}`: {short} bytes short on the card (planned {planned} bytes, currently used {} bytes, \
             unload frees up to {freed_bytes} bytes, headroom floor {MIN_FREE_AFTER_BYTES} bytes, card total \
             {device_memory_bytes} bytes). Reduce `slots`, switch `cache` to `bf16`, or pass another engine in \
             `unload`",
            current.vram
        ));
    }
    None
}

/// Check before a swap whether opening `config` on `pci` fits `device_memory_bytes` after `freed_bytes` are unloaded
/// (spec 3.3b). Reads `config.json`, tensor headers, and `/proc/self/fdinfo`, and no weight bytes.
pub fn open_problem(config: &Config, pci: &str, device_memory_bytes: u64, freed_bytes: u64) -> Option<String> {
    let limits = match plan(config) {
        Ok(limits) => limits,
        Err(error) => return Some(error),
    };
    let current = match nagaya_mk_bmg::vram::card_memory(pci) {
        Ok(memory) => memory,
        Err(error) => return Some(error),
    };
    open_memory_problem(device_bytes(&limits), current, device_memory_bytes, freed_bytes)
}

/// The limits of a config, from `config.json` and the tensor headers. It reads no weight bytes (spec 2.4).
pub fn plan(config: &Config) -> Result<Limits, String> {
    config.check()?;
    let max_len = Model::max_length(&config.model_dir)?;
    if config.max_seq() > max_len {
        return Err(format!(
            "slot length {} exceeds text_config.model_max_length ({max_len}) of {}",
            config.max_seq(),
            config.model_dir.display()
        ));
    }
    let weights = weights_bytes(&config.model_dir)?;
    Ok(limits(config, weights))
}

/// One block that a pass runs, after its checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub slot: usize,
    /// The position of the first token. It is the token count of the slot before the pass.
    pub pos0: usize,
    pub tokens: Vec<u32>,
    /// The rows of the block whose logits the pass gives, in request order.
    pub logit_rows: Vec<usize>,
    /// The count of cycles of the pass: the count of the segment, or the default.
    pub cycles: usize,
    /// The image spans that the block reads, in the order of their rows.
    pub spans: Vec<SpanUse>,
    /// The control items of the segment, which the table limit passed.
    pub control: Vec<ControlItem>,
}

impl Block {
    /// True when the pass starts at position 0. Then each run starts from conv states of zeros, as the reference
    /// does (engine-abi "Inkling 2", "Position 0 and no way back").
    pub fn zero_conv(&self) -> bool {
        self.pos0 == 0
    }
}

/// The token count and the writes of each slot, and the rules of the part calls. The engine applies the device side.
///
/// A slot never goes back: the conv state holds only the last inputs, so a pass starts at the token count. A write
/// puts the token count at 0, and `set_n` takes a count only when every part got rows that end at it (engine-abi "The
/// first LFM3 binding", "No way back").
#[derive(Clone, Debug)]
pub struct Held {
    pub cache: KvFormat,
    pub list: Vec<Part>,
    /// The positions of each slot.
    pub seqs: Vec<usize>,
    /// The token count of each slot.
    pub n: Vec<u64>,
    /// The parts that got a write since the last `set_n`, with the positions of a row part.
    writes: Vec<BTreeMap<PartId, Write>>,
    /// The count of cycles that a restore wrote since the last `set_n`.
    pending: Vec<Option<u32>>,
    /// The first position that the rings of each slot hold since its last restore: 0, or the start of the restored
    /// rows.
    ring_from: Vec<u64>,
    /// The count of cycles that fed each slot, or `None` when no pass fed its positions: an empty slot, or a slot
    /// after a restore. The next pass then sets it.
    pub cycles: Vec<Option<usize>>,
    /// The counts of cycles that a pass can run.
    limit: CyclesLimit,
}

/// One write of a restore: the positions of a row part, and whether its bytes are all zeros.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    pub rows: Option<Range<u64>>,
    pub zero: bool,
}

/// The bytes of one row of a row part.
pub const ROW_BYTES: u64 = (KV_ROW * 4) as u64;

/// The bytes of a conv part.
pub const CONV_BYTES: u64 = (CONV_ROWS * CONV_ROW * 4) as u64;

impl Held {
    /// The rules of slots of `seqs` positions, each with a reserve of `extra` runs.
    pub fn new(seqs: &[usize], extra: usize) -> Self {
        Self::with_cache(seqs, extra, KvFormat::F32)
    }

    pub fn with_cache(seqs: &[usize], extra: usize, cache: KvFormat) -> Self {
        Self {
            cache,
            list: part_list(extra),
            seqs: seqs.to_vec(),
            n: vec![0; seqs.len()],
            writes: vec![BTreeMap::new(); seqs.len()],
            pending: vec![None; seqs.len()],
            ring_from: vec![0; seqs.len()],
            cycles: vec![None; seqs.len()],
            limit: cycles_limit(extra),
        }
    }

    /// The slot of a state, or `None` past the slots.
    pub fn slot(&self, state: State) -> Option<usize> {
        let State::Slot(slot) = state;
        ((slot as usize) < self.n.len()).then_some(slot as usize)
    }

    /// The part of an id, or `None` past the parts.
    pub fn part(&self, id: PartId) -> Option<Part> {
        self.list.get(id).copied()
    }

    /// The first position that a row part of state `s` holds in `slot`. A cells part, or a sliding state of a slot
    /// with no ring, holds every position from 0. A ring holds the last `RING_ROWS` positions, and after a restore no
    /// position before the restored rows.
    ///
    /// An inactive ring reads as zeros, so it holds the last `RING_ROWS` positions with no restored start.
    pub fn base(&self, slot: usize, s: usize) -> u64 {
        if !ringed(self.seqs[slot], s) {
            return 0;
        }
        let last = self.n[slot].saturating_sub(RING_ROWS as u64);
        if self.active(slot, s) {
            last.max(self.ring_from[slot]).min(self.n[slot])
        } else {
            last
        }
    }

    /// True when the count of `slot` runs state `s`. A slot with no count, empty or in a restore, runs each state.
    pub fn active(&self, slot: usize, s: usize) -> bool {
        self.cycles[slot].is_none_or(|c| runs_at(c, s))
    }

    /// The source of a read of state `s` of `slot`.
    fn source(&self, slot: usize, s: usize) -> Source {
        if self.active(slot, s) {
            Source::Device
        } else {
            Source::Zeros
        }
    }

    /// Check a pass before it changes anything, and give its block. The message says which rule breaks.
    ///
    /// - A pass has one segment of 1 to `max_block` tokens below `LOGITS`. A segment of tokens and rows has the `meta`
    ///   of its image spans (`media::check_spans`), and a segment of tokens alone has no `meta`.
    /// - The control items fit the table (`ControlLimit::check`), and the segment names no layer loop.
    /// - The count of cycles fits the limit. A slot that holds positions runs the count that fed them.
    /// - The positions run on from the token count of the slot. A slot does not go back.
    /// - `logit_rows` names at most `MAX_LOGIT_ROWS` positions of the block.
    pub fn check_pass(&self, segments: &[Segment], max_block: usize) -> Result<Block, String> {
        let [segment] = segments else {
            return Err(format!(
                "the pass has {} segments; a block has one, and a batch has 2 to {MAX_SEGMENTS}",
                segments.len()
            ));
        };
        let slot = self
            .slot(segment.state)
            .ok_or_else(|| format!("the engine has {} slots, not {:?}", self.n.len(), segment.state))?;
        let (tokens, rows) = match &segment.inputs {
            SegmentInputs::Tokens(tokens) => (tokens, None),
            SegmentInputs::TokensAndRows { tokens, rows } => (tokens, Some(rows)),
            SegmentInputs::Rows(_) => {
                return Err(
                    "the segment has rows and no tokens; the engine takes tokens, with the rows of their images (D2)"
                        .to_owned(),
                );
            }
        };
        match (rows, segment.meta.is_empty()) {
            (None, false) => {
                return Err(
                    "the segment has meta and no rows; the meta names image spans, and their rows come with the \
                     tokens"
                        .to_owned(),
                );
            }
            (Some(_), true) => {
                return Err("the segment has rows and no meta; the meta names the image span of the rows".to_owned());
            }
            _ => {}
        }
        control_limit().check(&segment.control)?;
        if segment.layer_loop.is_some() {
            return Err(
                "the segment names a layer loop; the Inkling 2 engine runs cycles, and it does not declare \
                 `layer_loops`"
                    .to_owned(),
            );
        }
        let cycles = usize::from(self.limit.resolve(segment.cycles));
        self.limit.check(cycles as u8)?;
        let n = tokens.len();
        if n == 0 || n > max_block {
            return Err(format!("the segment has {n} tokens; a block holds 1 to {max_block}"));
        }
        if let Some(bad) = tokens.iter().find(|token| **token as usize >= LOGITS) {
            return Err(format!(
                "token id {bad} is outside the vocabulary of {LOGITS} ids; the rows past it are padding"
            ));
        }
        if segment.positions.len() != n {
            return Err(format!(
                "the segment has {n} tokens and {} positions",
                segment.positions.len()
            ));
        }
        let held = self.n[slot];
        if segment.positions.iter().enumerate().any(|(t, p)| *p != held + t as u64) {
            return Err(format!(
                "slot {slot} holds {held} tokens, so the positions run from {held}; an Inkling 2 slot does not go \
                 back, because its conv state holds only the last inputs"
            ));
        }
        if let Some(fed) = self.cycles[slot]
            && held > 0
            && fed != cycles
        {
            return Err(format!(
                "slot {slot} holds {held} positions of {fed} cycles, and the pass runs {cycles}; each run of a cycle \
                 reads the keys of its own run at the earlier positions. The council keys a state by its count, so \
                 feed the slot at {fed} cycles, or clear it first"
            ));
        }
        let pos0 = held as usize;
        let seq = self.seqs[slot];
        if pos0 + n > seq {
            return Err(format!(
                "positions {pos0} to {} do not fit slot {slot} of {seq} positions",
                pos0 + n
            ));
        }
        let wanted = &segment.outputs.logit_rows;
        if wanted.len() > MAX_LOGIT_ROWS {
            return Err(format!(
                "the segment wants {} logit rows; a block gives at most {MAX_LOGIT_ROWS}",
                wanted.len()
            ));
        }
        let mut logit_rows = Vec::with_capacity(wanted.len());
        for row in wanted {
            if *row < pos0 as u64 || *row >= (pos0 + n) as u64 {
                return Err(format!(
                    "a logit row at {row} is not a position of the block, {pos0} to {}",
                    pos0 + n
                ));
            }
            logit_rows.push(*row as usize - pos0);
        }
        let spans = media::decode(&segment.meta)?;
        let spans = media::check_spans(&spans, tokens, pos0 as u64, rows.map_or(0, |r| r.len()))?;
        Ok(Block {
            slot,
            pos0,
            tokens: tokens.clone(),
            logit_rows,
            cycles,
            spans,
            control: segment.control.clone(),
        })
    }

    /// Check a batch before it changes anything, and give the block of each segment (engine-abi "A batch of decode
    /// rows"). The message says which rule breaks.
    ///
    /// - A batch has 2 to `MAX_SEGMENTS` segments, and no more than `max_block`: the buffers hold one row of each.
    /// - Each segment passes the checks of a pass alone (`check_pass`). It is one token with no media, and it asks
    ///   for the logits of its token.
    /// - The segments are on slots of their own. They have one control list and one count of cycles.
    pub fn check_batch(&self, segments: &[Segment], max_block: usize) -> Result<Vec<Block>, String> {
        let most = (MAX_SEGMENTS as usize).min(max_block);
        if !(2..=most).contains(&segments.len()) {
            return Err(format!(
                "the pass has {} segments; a batch has 2 to {most}, each one decode token on its own slot",
                segments.len()
            ));
        }
        let mut blocks: Vec<Block> = Vec::with_capacity(segments.len());
        for (i, segment) in segments.iter().enumerate() {
            let block = self
                .check_pass(std::slice::from_ref(segment), max_block)
                .map_err(|why| format!("segment {i}: {why}"))?;
            if block.tokens.len() != 1 || !matches!(segment.inputs, SegmentInputs::Tokens(_)) {
                return Err(format!(
                    "segment {i} has {} tokens; each segment of a batch is one decode token with no media",
                    block.tokens.len()
                ));
            }
            if block.logit_rows != [0] {
                return Err(format!(
                    "segment {i} asks for {} logit rows; each segment of a batch gives the logits of its token",
                    block.logit_rows.len()
                ));
            }
            if let Some(j) = blocks.iter().position(|b| b.slot == block.slot) {
                return Err(format!("segments {j} and {i} are both on slot {}", block.slot));
            }
            if segment.control != segments[0].control {
                return Err(format!(
                    "segment {i} has another control list than segment 0; a batch has one list"
                ));
            }
            if let Some(first) = blocks.first()
                && block.cycles != first.cycles
            {
                return Err(format!(
                    "segment {i} runs {} cycles, and segment 0 runs {}; the rows of a batch run one count",
                    block.cycles, first.cycles
                ));
            }
            blocks.push(block);
        }
        Ok(blocks)
    }

    /// Check a probe of the oracle (8.3): `ids` from position 0 of `slot` at the default count, as if the slot were
    /// empty. It changes nothing, so the caller empties the slot only after the check passes.
    pub fn check_probe(&self, slot: usize, ids: &[u32], max_block: usize) -> Result<Block, String> {
        // The probe segment names the slot as `u32`, so the check of the slot comes before that cast.
        if slot >= self.n.len() {
            return Err(format!("the engine has {} slots, not slot {slot}", self.n.len()));
        }
        let mut empty = self.clone();
        empty.clear(slot);
        empty.check_pass(&[probe_segment(slot, ids)], max_block)
    }

    /// Take a pass that ran: the slot holds the block's positions, and the writes before it are gone.
    pub fn ran(&mut self, block: &Block) {
        self.n[block.slot] = (block.pos0 + block.tokens.len()) as u64;
        self.writes[block.slot].clear();
        self.pending[block.slot] = None;
        self.cycles[block.slot] = Some(block.cycles);
    }

    fn row_part(&self, state: State, id: PartId) -> Result<(usize, Part), String> {
        let slot = self.slot(state).ok_or_else(|| format!("the engine has no {state:?}"))?;
        match self.part(id) {
            Some(part @ (Part::K(_) | Part::V(_))) => Ok((slot, part)),
            Some(Part::Conv(_)) => Err(format!(
                "part {id} is a conv state, a fixed part; use part_read and part_write"
            )),
            Some(Part::Cycles) => Err(format!(
                "part {id} is the count of cycles, a fixed part; use part_read and part_write"
            )),
            None => Err(format!("the engine has no part {id}")),
        }
    }

    /// Check a read of `n` rows from `from` of a row part, and give its slot, its part and the source of its bytes.
    pub fn check_read(
        &self,
        state: State,
        id: PartId,
        from: u64,
        n: u64,
        len: usize,
    ) -> Result<(usize, Part, Source), String> {
        let (slot, part) = self.row_part(state, id)?;
        let base = self.base(slot, part.state());
        let row_bytes = self.cache.row_bytes();
        if len as u64 != n * row_bytes || from < base || from + n > self.n[slot] {
            return Err(format!(
                "a read of rows {from} to {} of part {id} in {len} bytes does not fit: slot {slot} holds rows {base} to \
                 {} of {row_bytes} bytes",
                from + n,
                self.n[slot],
            ));
        }
        Ok((slot, part, self.source(slot, part.state())))
    }

    /// Check a whole read of a part into `len` bytes, and give the first row for a row part and the source of the
    /// bytes. The part `cycles` reads the count of the slot, or 0 for an empty slot.
    pub fn check_part_read(&self, state: State, id: PartId, len: usize) -> Result<(usize, Part, u64, Source), String> {
        let slot = self.slot(state).ok_or_else(|| format!("the engine has no {state:?}"))?;
        let part = self.part(id).ok_or_else(|| format!("the engine has no part {id}"))?;
        match part {
            Part::Conv(s) if len as u64 == CONV_BYTES => Ok((slot, part, 0, self.source(slot, s))),
            Part::Conv(_) => Err(format!("part {id} is a conv state of {CONV_BYTES} bytes, not {len}")),
            Part::Cycles if len == 4 => Ok((slot, part, 0, Source::Count(self.count(slot)))),
            Part::Cycles => Err(format!("part {id} is the count of cycles, 4 bytes, not {len}")),
            _ => {
                let row_bytes = self.cache.row_bytes();
                if !(len as u64).is_multiple_of(row_bytes) {
                    return Err(format!("{len} bytes are not whole rows of {row_bytes} bytes"));
                }
                let from = self.base(slot, part.state());
                let (_, _, source) = self.check_read(state, id, from, len as u64 / row_bytes, len)?;
                Ok((slot, part, from, source))
            }
        }
    }

    /// The count of cycles of `slot`: the count that fed its positions, or 0 for an empty slot.
    pub fn count(&self, slot: usize) -> u32 {
        if self.n[slot] == 0 {
            return 0;
        }
        let cycles = self.cycles[slot].expect("a slot that holds positions has a count of cycles");
        cycles as u32
    }

    /// Check a write of the rows of positions `from` to `from + n`, and give the slot, the part and the positions that
    /// the device keeps: all of them, or the last `RING_ROWS` of a ring.
    pub fn check_cells_write(
        &self,
        state: State,
        id: PartId,
        from: u64,
        n: u64,
        len: usize,
    ) -> Result<(usize, Part, Range<u64>), String> {
        let (slot, part) = self.row_part(state, id)?;
        let seq = self.seqs[slot];
        if len as u64 != n * self.cache.row_bytes() || from + n > seq as u64 {
            return Err(format!(
                "rows {from} to {} of part {id} in {len} bytes do not fit slot {slot} of {seq} positions",
                from + n
            ));
        }
        let kept = if ringed(seq, part.state()) {
            (from + n).saturating_sub(RING_ROWS as u64).max(from)..from + n
        } else {
            if from != 0 {
                return Err(format!(
                    "part {id} in slot {slot} holds every position from 0; the write starts at {from}"
                ));
            }
            from..from + n
        };
        Ok((slot, part, kept))
    }

    /// Check a whole write of a fixed part, and give its slot and part. The part `cycles` takes a count of 1 to the
    /// most of the limit, or 0 for an empty slot, and one count in each restore.
    pub fn check_part_write(&self, state: State, id: PartId, bytes: &[u8]) -> Result<(usize, Part), String> {
        let slot = self.slot(state).ok_or_else(|| format!("the engine has no {state:?}"))?;
        let len = bytes.len();
        match self.part(id) {
            Some(part @ Part::Conv(_)) if len as u64 == CONV_BYTES => Ok((slot, part)),
            Some(Part::Conv(_)) => Err(format!("part {id} is a conv state of {CONV_BYTES} bytes, not {len}")),
            Some(Part::Cycles) => {
                let Ok(word) = <[u8; 4]>::try_from(bytes) else {
                    return Err(format!("part {id} is the count of cycles, 4 bytes, not {len}"));
                };
                let count = u32::from_le_bytes(word);
                if count > u32::from(self.limit.max) {
                    return Err(format!(
                        "the part cycles holds the count of cycles {count}; the engine runs 1 to {}, and 0 is an \
                         empty slot",
                        self.limit.max
                    ));
                }
                if let Some(had) = self.pending[slot]
                    && had != count
                {
                    return Err(format!(
                        "slot {slot} got the count {had} in this restore, and this write names {count}; clear the \
                         slot first to restore another count"
                    ));
                }
                Ok((slot, Part::Cycles))
            }
            Some(_) => Err(format!("part {id} is a row part; write its rows with cells_write")),
            None => Err(format!("the engine has no part {id}")),
        }
    }

    /// Take a write that the device made: the slot holds no token until `set_n`. `zero` is true when its bytes are
    /// all zeros, the bytes of an inactive run.
    pub fn wrote(&mut self, slot: usize, id: PartId, rows: Option<Range<u64>>, zero: bool) {
        self.n[slot] = 0;
        self.cycles[slot] = None;
        self.writes[slot].insert(id, Write { rows, zero });
    }

    /// Take a write of the part `cycles` that `check_part_write` passed.
    pub fn wrote_count(&mut self, slot: usize, count: u32) {
        let id = self.list.len() - 1;
        self.wrote(slot, id, None, true);
        self.pending[slot] = Some(count);
    }

    /// True when a pass of `cycles` cycles runs state `s` (`runs_at`).
    pub fn runs_at(&self, cycles: usize, s: usize) -> bool {
        runs_at(cycles, s)
    }

    /// Check a `set_n`. With no write since the last count, the count must stay or go to 0. After writes, every part
    /// must have got its bytes, and the rows of each row part must end at `n` and fit the slot.
    pub fn check_set_n(&self, state: State, n: u64) -> Result<usize, String> {
        let slot = self.slot(state).ok_or_else(|| format!("the engine has no {state:?}"))?;
        let seq = self.seqs[slot];
        if n > seq as u64 {
            return Err(format!("slot {slot} holds {seq} positions, not {n}"));
        }
        let writes = &self.writes[slot];
        if writes.is_empty() {
            if n == self.n[slot] || n == 0 {
                return Ok(slot);
            }
            return Err(format!(
                "slot {slot} holds {} tokens and got no write; an Inkling 2 slot does not go back to {n}, because its \
                 conv state holds only the last inputs. Restore a snapshot instead",
                self.n[slot]
            ));
        }
        if let Some(id) = (0..self.list.len()).find(|id| !writes.contains_key(id)) {
            return Err(format!("part {id} got no bytes since the last set_n"));
        }
        let cycles = self.pending[slot].unwrap_or(0) as usize;
        if cycles == 0 && n > 0 {
            return Err(format!(
                "the restore wrote the count of cycles 0, and set_n names {n} positions; a count of 0 restores only an \
                 empty slot"
            ));
        }
        for (id, part) in self.list.iter().enumerate() {
            let write = &writes[&id];
            let inactive = match part {
                Part::Cycles => continue,
                Part::K(s) | Part::V(s) | Part::Conv(s) => n > 0 && !runs_at(cycles, *s),
            };
            if inactive && !write.zero {
                return Err(format!(
                    "part {id} is a run that {cycles} cycles do not reach, so it must hold zeros; the restore wrote \
                     other bytes"
                ));
            }
            match (part, &write.rows) {
                (Part::Conv(_), _) => {}
                (_, None) => return Err(format!("part {id} got no rows")),
                (_, Some(rows)) => {
                    if rows.end != n {
                        return Err(format!("part {id} got rows up to {}, not up to {n}", rows.end));
                    }
                    self.fits(
                        slot,
                        &CoverageSpan {
                            part: id,
                            start: rows.start,
                            end: rows.end,
                        },
                    )?;
                }
            }
        }
        // The base of a slot is one position for all its active rings, so they must start at one position.
        let mut ring_start: Option<(PartId, u64)> = None;
        for (id, part) in self.list.iter().enumerate() {
            let write = &writes[&id];
            if let (Part::K(s) | Part::V(s), Some(rows)) = (part, &write.rows)
                && n > 0
                && ringed(seq, *s)
                && runs_at(cycles, *s)
            {
                match ring_start {
                    None => ring_start = Some((id, rows.start)),
                    Some((first, start)) if start != rows.start => {
                        return Err(format!(
                            "the active rings of a restore must start at one position: part {first} starts at \
                             {start}, and part {id} at {}. Restore a snapshot that the engine read",
                            rows.start
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(slot)
    }

    /// Take a count that `check_set_n` passed. After writes, the slot takes the restored count of cycles, and the
    /// rings hold the positions from the start of the rows of the active ring parts, which `check_set_n` found equal.
    pub fn set_n(&mut self, slot: usize, n: u64) {
        let seq = self.seqs[slot];
        let restored = (!self.writes[slot].is_empty() && n > 0).then(|| self.pending[slot].unwrap_or(0) as usize);
        let from = restored.and_then(|cycles| {
            self.writes[slot]
                .iter()
                .filter_map(|(id, write)| match (self.list[*id], &write.rows) {
                    (Part::K(s) | Part::V(s), Some(rows)) if ringed(seq, s) && runs_at(cycles, s) => Some(rows.start),
                    _ => None,
                })
                .max()
        });
        if n == 0 {
            self.ring_from[slot] = 0;
            self.cycles[slot] = None;
        } else if let Some(cycles) = restored {
            self.cycles[slot] = Some(cycles);
            if let Some(from) = from {
                self.ring_from[slot] = from;
            }
        }
        self.n[slot] = n;
        self.writes[slot].clear();
        self.pending[slot] = None;
    }

    /// Empty a slot.
    pub fn clear(&mut self, slot: usize) {
        self.n[slot] = 0;
        self.ring_from[slot] = 0;
        self.writes[slot].clear();
        self.pending[slot] = None;
        self.cycles[slot] = None;
    }

    /// The positions that `bytes` of a part hold in a state, from the base of the part. A conv part holds none.
    pub fn coverage(&self, state: State, id: PartId, bytes: &[u8]) -> CoverageSpan {
        match (self.slot(state), self.part(id)) {
            (Some(slot), Some(part @ (Part::K(_) | Part::V(_)))) => {
                let start = self.base(slot, part.state());
                CoverageSpan {
                    part: id,
                    start,
                    end: start + bytes.len() as u64 / self.cache.row_bytes(),
                }
            }
            _ => CoverageSpan {
                part: id,
                start: 0,
                end: 0,
            },
        }
    }

    /// Check that the positions of `span` fit `slot`. A cells part, and any state of a slot with no ring, needs every
    /// position from 0. A ring needs the window of `WINDOW` positions before the end.
    pub fn fits(&self, slot: usize, span: &CoverageSpan) -> Result<(), String> {
        let seq = *self
            .seqs
            .get(slot)
            .ok_or_else(|| format!("the engine has no slot {slot}"))?;
        let part = self
            .part(span.part)
            .ok_or_else(|| format!("the engine has no part {}", span.part))?;
        match part {
            Part::Conv(_) => return Err(format!("part {} is a conv state; it has no positions", span.part)),
            Part::Cycles => {
                return Err(format!(
                    "part {} is the count of cycles; it has no positions",
                    span.part
                ));
            }
            Part::K(_) | Part::V(_) => {}
        }
        if span.start > span.end || span.end > seq as u64 {
            return Err(format!(
                "positions {} to {} do not fit a slot of {seq} positions",
                span.start, span.end
            ));
        }
        if !ringed(seq, part.state()) {
            if span.start != 0 {
                return Err(format!(
                    "part {} in a slot of {seq} positions needs every position from 0; it starts at {}",
                    span.part, span.start
                ));
            }
            return Ok(());
        }
        let need = span.end.saturating_sub(WINDOW as u64);
        if span.start > need {
            return Err(format!(
                "part {} needs the window of {WINDOW} positions before {}; it starts at {}",
                span.part, span.end, span.start
            ));
        }
        Ok(())
    }
}

/// The segment of a probe: `ids` from position 0 of `slot`, with no logit row.
pub fn probe_segment(slot: usize, ids: &[u32]) -> Segment {
    Segment {
        decode_rows: false,
        control: Vec::new(),
        state: State::Slot(slot as u32),
        inputs: SegmentInputs::Tokens(ids.to_vec()),
        positions: (0..ids.len() as u64).collect(),
        meta: Vec::new(),
        outputs: Default::default(),
        layer_loop: None,
        cycles: None,
    }
}

#[cfg(test)]
mod tests;
