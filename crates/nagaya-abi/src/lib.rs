//! The engine ABI: the `Engine` trait, its types, and a fake engine behind the feature `fake`.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::ops::Range;

/// One device in a device group.
pub type DeviceId = u32;

/// One slot in an engine that holds slots.
pub type SlotId = u32;

/// One part of a state object.
pub type PartId = usize;

/// What a part call operates on. v0 has slots only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    /// A slot index.
    Slot(SlotId),
}

/// How a bit setting affects the reference bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitClass {
    /// The setting defines the reference bits.
    ReferenceDefining,
    /// The setting changes the bits by an approved approximation.
    Approx,
    /// The setting is a policy that does not change the bits.
    Policy,
}

/// One setting that changes the bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitSetting {
    /// The setting name.
    pub name: String,
    /// The setting value.
    pub value: String,
    /// How the setting affects the bits.
    pub class: BitClass,
}

/// The identity of an engine and its weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The model name.
    pub model: String,
    /// The digest of the checkpoint.
    pub checkpoint_digest: String,
    /// The name of the family library that the engine needs: `toy`, `qwen38` or `gemma4` (spec 11.3).
    pub family: String,
    /// The hash of the tokenizer.
    pub tokenizer_hash: String,
    /// The chat template.
    pub template: String,
    /// The engine's numbers and their sources.
    pub numbers: BTreeMap<String, String>,
    /// The plan table lineage.
    pub plan_table: String,
    /// The settings that change the bits.
    pub bit_settings: Vec<BitSetting>,
    /// The canary hash.
    pub canary_hash: String,
    /// The facts of the build: the hash of the engine library, the compiler and the runtime version. The identity
    /// digest does not cover them (spec 12.1), so a new build with the same canary bits keeps its digest. An engine
    /// with no canary yet gives an empty map and keeps its build facts in `numbers`.
    pub build: BTreeMap<String, String>,
}

/// What a part is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    /// A constant-size block that each pass replaces whole.
    Fixed,
    /// Rows indexed by position, only appended.
    Cells,
    /// Rows in a window that wraps.
    Ring,
    /// A part rebuilt from other parts.
    Derived,
}

/// The element type of a part. The variants are the native dtypes of D10 rule 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// A 32-bit float.
    F32,
    /// A 16-bit float.
    F16,
    /// A bfloat16.
    BF16,
    /// An unsigned byte.
    U8,
    /// A 16-bit unsigned integer.
    U16,
    /// A 32-bit unsigned integer.
    U32,
    /// A 64-bit unsigned integer.
    U64,
    /// A signed byte.
    I8,
    /// A 16-bit signed integer.
    I16,
    /// A 32-bit signed integer.
    I32,
    /// A 64-bit signed integer.
    I64,
    /// An 8-bit float with 4 exponent bits and 3 mantissa bits.
    F8E4M3,
    /// An 8-bit float with 5 exponent bits and 2 mantissa bits.
    F8E5M2,
}

impl Dtype {
    /// Every dtype, so that a test can visit each one.
    pub const ALL: [Dtype; 13] = [
        Dtype::F32,
        Dtype::F16,
        Dtype::BF16,
        Dtype::U8,
        Dtype::U16,
        Dtype::U32,
        Dtype::U64,
        Dtype::I8,
        Dtype::I16,
        Dtype::I32,
        Dtype::I64,
        Dtype::F8E4M3,
        Dtype::F8E5M2,
    ];

    /// The size of one element in bytes.
    pub fn element_bytes(self) -> u64 {
        match self {
            Dtype::U8 | Dtype::I8 | Dtype::F8E4M3 | Dtype::F8E5M2 => 1,
            Dtype::F16 | Dtype::BF16 | Dtype::U16 | Dtype::I16 => 2,
            Dtype::F32 | Dtype::U32 | Dtype::I32 => 4,
            Dtype::U64 | Dtype::I64 => 8,
        }
    }
}

/// One part that an engine declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartLimits {
    /// The part name.
    pub name: String,
    /// The part kind.
    pub kind: PartKind,
    /// The element type.
    pub dtype: Dtype,
    /// The whole shape for a fixed or derived part; the row shape for cells or ring.
    pub shape: Vec<u64>,
    /// The name of the block format, when the dtype is `U8` for a block format. `None` otherwise.
    pub block_format: Option<String>,
    /// The stage that holds the part (engine-abi D1). An engine with no stages gives 0.
    pub stage: u32,
}

impl PartLimits {
    /// True when the store keeps the part.
    pub fn is_stored(&self) -> bool {
        self.kind != PartKind::Derived
    }

    /// True when the shape is one row.
    pub fn is_row(&self) -> bool {
        matches!(self.kind, PartKind::Cells | PartKind::Ring)
    }
}

/// One slot size and how many slots have it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotLimit {
    /// The slot size in bytes.
    pub bytes: u64,
    /// The number of slots with this size.
    pub count: u32,
    /// The most tokens that a slot of this size holds.
    pub tokens: u64,
}

/// What an engine takes as input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inputs {
    /// Token ids only.
    Tokens,
    /// Rows only.
    Rows,
    /// Token ids and rows.
    TokensAndRows,
}

/// One stage of a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage {
    /// The device that runs the stage.
    pub device: DeviceId,
    /// The layers on the device.
    pub layers: Range<u32>,
    /// True when the stage holds the head.
    pub head: bool,
}

/// Where a memory term lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Device memory.
    Device(DeviceId),
    /// Host memory.
    Host,
}

/// How long a memory term lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    /// The engine holds it.
    Engine,
    /// A context holds it.
    Context,
    /// One job at a time holds it.
    Loan,
}

/// The kind of quantum that uses a memory term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A read.
    Read,
    /// A prefill.
    Prefill,
    /// A decode.
    Decode,
    /// An embed.
    Embed,
    /// A copy.
    Copy,
    /// An image step.
    Step,
    /// A training micro-batch.
    Train,
    /// A chunk of a beat tracker (engine-abi "Beats").
    Beats,
}

/// One mandatory memory term.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MandatoryTerm {
    /// The term name.
    pub name: String,
    /// Where it lives.
    pub tier: Tier,
    /// Its size in bytes.
    pub bytes: u64,
    /// How long it lives.
    pub lifetime: Lifetime,
    /// The quantum kinds that use it.
    pub kinds: Vec<Kind>,
}

/// One elastic memory term.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticTerm {
    /// The term name.
    pub name: String,
    /// Where it lives.
    pub tier: Tier,
    /// The size of one unit in bytes.
    pub unit_bytes: u64,
    /// The minimum size in units (`unit_bytes` each).
    pub minimum: u64,
    /// The maximum size in units (`unit_bytes` each).
    pub maximum: u64,
    /// The quantum kinds that use it.
    pub kinds: Vec<Kind>,
}

/// The memory terms of an engine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryLimits {
    /// The mandatory terms.
    pub mandatory: Vec<MandatoryTerm>,
    /// The elastic terms.
    pub elastic: Vec<ElasticTerm>,
}

/// How the store may chain this engine's snapshots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainLimits {
    /// The deepest chain.
    pub max_depth: u32,
    /// The largest delta as a fraction of the whole.
    pub delta_fraction: f32,
}

/// The bits that an engine promises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Determinism {
    /// The same identity and inputs give the same bits in any process.
    Always,
    /// The same, because the plan table fixes every free choice.
    Pinned,
    /// The same bits within one process only.
    PerProcess,
}

/// A history that changes the bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitDependence {
    /// The bits depend on which state is resident.
    Residency,
}

/// One tap and the conditions that it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapLimit {
    /// The tap name.
    pub name: String,
    /// The conditions that the tap needs.
    pub conditions: Vec<String>,
}

/// The condition of the tap `residual` of an engine that gives the row after each run, not after each layer
/// (engine-abi "The lab of Inkling 2"). The council then reads the row of each layer after its last run.
pub const TAP_EACH_RUN: &str = "each run";

/// One optional capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    /// Arena export and check.
    Arena,
    /// Context calls.
    Contexts,
    /// Slot calls.
    Slots,
    /// Part calls.
    Parts,
    /// Seal.
    Seal,
    /// Geometry key.
    Geometry,
    /// Coverage and fit.
    Coverage,
    /// Elastic resize.
    Resize,
    /// Poison check.
    Poison,
    /// The engine's pass check.
    PassCheck,
    /// Stage pass.
    Stages,
    /// IO submit and wait.
    Io,
    /// Telemetry.
    Telemetry,
    /// Training.
    Train,
    /// Close.
    Close,
    /// Speech: `speech_feed`, `speech_frames` and `speech_clear` (engine-abi "Speech").
    Speech,
    /// Images: `image_begin`, `image_step`, `image_decode` and `image_clear` (engine-abi "Image").
    Image,
    /// Embeddings: `embed` (engine-abi "Embedding").
    Embedding,
    /// Beats: `beats` (engine-abi "Beats").
    Beats,
    /// Speech from the last row of a text pass: `frame`, `codec` and `codec_clear` (engine-abi "LFM3").
    SpeechFrames,
    /// Control vectors: `control_write` and `segment.control` (engine-abi "Control vectors").
    Control,
    /// Layer loops: `segment.layer_loop` (engine-abi "Layer loops").
    LayerLoops,
    /// Cycles: `segment.cycles`, the count of cycles of a model built to cycle (engine-abi "Inkling 2").
    Cycles,
    /// Drafts: `draft` and `rewind` of the drafts of a model's own drafter (engine-abi "Drafts").
    Drafts,
}

/// The largest ceiling of a long pass that an engine can declare, in milliseconds (engine-abi D8).
pub const LONG_QUANTUM_CEILING_MS: u32 = 180_000;

/// The limits that an engine declares.
#[derive(Clone, Debug, PartialEq)]
pub struct Limits {
    /// The capabilities that the engine has.
    pub capabilities: Vec<Capability>,
    /// The parts of a state object.
    pub parts: Vec<PartLimits>,
    /// What the engine takes as input.
    pub inputs: Inputs,
    /// The device group.
    pub devices: Vec<DeviceId>,
    /// The stages of a pass.
    pub stages: Vec<Stage>,
    /// The most segments in a pass.
    pub max_segments: u32,
    /// The most inputs in a pass.
    pub max_pass_inputs: u32,
    /// The most logit rows in a pass.
    pub max_logit_rows: u32,
    /// The slot sizes and counts.
    pub slots: Vec<SlotLimit>,
    /// The longest quantum in milliseconds.
    pub max_quantum_ms: u32,
    /// The ceiling of the bound of a long pass in milliseconds, or `None` when the engine has no long pass (engine-abi
    /// D8, "A long pass with a declared bound"). It is more than `max_quantum_ms` and at most
    /// [`LONG_QUANTUM_CEILING_MS`].
    pub max_long_quantum_ms: Option<NonZeroU32>,
    /// The memory terms.
    pub memory: MemoryLimits,
    /// The chain limits.
    pub chain: ChainLimits,
    /// True when segments share a pass with the bits of a pass alone.
    pub segments_exact: bool,
    /// The bits that the engine promises.
    pub determinism: Determinism,
    /// The history that changes the bits.
    pub bit_dependence: Vec<BitDependence>,
    /// The taps and their conditions.
    pub taps: Vec<TapLimit>,
    /// The token count at which an engine keeps a state that it can copy, or `None` when it keeps none (spec 6.13).
    pub checkpoint_grain: Option<u64>,
    /// The bytes of one residual row at a boundary between two stages (engine-abi D1). An engine with no stages
    /// gives 0.
    pub residual_row_bytes: u64,
    /// The feed rule, when the bits of the engine depend on the token count of a pass (engine-abi D11).
    pub feed: Option<FeedRule>,
    /// The table of control vectors, when the engine declares `control` (engine-abi "Control vectors").
    pub control: Option<ControlLimit>,
    /// The spans that the engine runs more than once, when it declares `layer_loops` (engine-abi "Layer loops").
    pub layer_loops: Option<LayerLoopLimit>,
    /// The counts of cycles that the engine runs, when it declares `cycles` (engine-abi "Inkling 2").
    pub cycles: Option<CyclesLimit>,
    /// The drafts of the engine's drafter, when it declares `drafts` (engine-abi "Drafts").
    pub drafts: Option<DraftLimits>,
}

/// The drafts that an engine's drafter makes, and what a block of them costs (engine-abi "Drafts"). A block is one
/// verify pass of `1 + K` rows: the last sampled token and `K` drafts, `K` from 0 to `max_k`.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftLimits {
    /// The most drafts of one call of `draft`. A call gives exactly this many.
    pub max_k: u32,
    /// The counts of cycles at which the drafter drafts, when the engine declares `cycles`. Empty: any count, for an
    /// engine with no cycles. The drafter of the GB10 Inkling 2 engine reads the taps of a 3-cycle pass, so it lists
    /// `[3]`.
    pub cycles: Vec<u8>,
    /// The cost of a verify pass of `rows` rows, every logit row read, in decode steps: entry `rows - 1`, for rows 1
    /// to `max_k + 1`. A pass of 1 row is a decode step.
    pub block_cost: Vec<f32>,
    /// The cost of one call of `draft`, in decode steps.
    pub draft_cost: f32,
    /// True when each row of a verify pass has the bits of the decode step at its position (spec 6.14, "Drafts").
    pub rows_exact: bool,
}

impl DraftLimits {
    /// The cost of a block of `rows` rows in decode steps, from the table. `rows` is 1 to `max_k + 1`.
    pub fn cost(&self, rows: usize) -> f64 {
        f64::from(self.block_cost[rows - 1])
    }
}

/// The counts of cycles that an engine runs: layers `start` to `end - 1` run once in each cycle (engine-abi "Inkling
/// 2"). A segment with no count runs `default`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CyclesLimit {
    pub min: u8,
    pub max: u8,
    pub default: u8,
    pub start: u32,
    pub end: u32,
}

impl CyclesLimit {
    /// The count that a segment runs: its own, or `default`.
    pub fn resolve(&self, cycles: Option<u8>) -> u8 {
        cycles.unwrap_or(self.default)
    }

    /// Check a count of a segment against the limit.
    pub fn check(&self, count: u8) -> Result<(), String> {
        if count < self.min || count > self.max {
            return Err(format!(
                "the segment runs {count} cycles; the engine runs {} to {}",
                self.min, self.max
            ));
        }
        Ok(())
    }
}

/// A span of layers that runs more than once: layers `start` to `end - 1` run `count` times (engine-abi "Layer
/// loops").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayerLoop {
    pub start: u32,
    pub end: u32,
    pub count: u32,
}

impl LayerLoop {
    /// The runs that the loop adds to each position: `(end - start) * (count - 1)`.
    pub fn extra_runs(&self) -> u64 {
        u64::from(self.end.saturating_sub(self.start)) * u64::from(self.count.saturating_sub(1))
    }
}

/// The spans that an engine runs more than once (engine-abi "Layer loops").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerLoopLimit {
    /// The layers of the model.
    pub layers: u32,
    /// The layers where a span may start or end, in rising order.
    pub bounds: Vec<u32>,
    /// The most runs of a span, 2 or more.
    pub count: u32,
    /// The most runs that a loop adds to each position: the entries of the reserve of each slot.
    pub extra_runs: u32,
}

impl LayerLoopLimit {
    /// Check a loop of a segment against the limit. The message says which rule the loop breaks.
    pub fn check(&self, layer_loop: &LayerLoop) -> Result<(), String> {
        let LayerLoop { start, end, count } = *layer_loop;
        if !self.bounds.contains(&start) || !self.bounds.contains(&end) || end <= start {
            return Err(format!(
                "the loop runs layers {start} to {end}; a span starts and ends at one of {:?}, with its end above its \
                 start",
                self.bounds
            ));
        }
        if count == 0 || count > self.count {
            return Err(format!(
                "the loop runs its span {count} times; the engine runs a span 1 to {} times",
                self.count
            ));
        }
        if layer_loop.extra_runs() > u64::from(self.extra_runs) {
            return Err(format!(
                "the loop adds {} runs of a layer to each position; each slot holds {}",
                layer_loop.extra_runs(),
                self.extra_runs
            ));
        }
        Ok(())
    }
}

/// The table of control vectors on the device (engine-abi "Control vectors").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlLimit {
    /// The vectors that fit on the device at once: the entries of the table.
    pub tables: u32,
    /// The layers of one vector.
    pub layers: u32,
    /// The width of the residual: the `f32` values of one layer of a vector.
    pub width: u32,
}

/// The name of the mandatory device term that holds the table of control vectors (engine-abi "Control vectors").
pub const CONTROL_TERM: &str = "control";

impl ControlLimit {
    /// The bytes of one entry: `layers` times `width` `f32` values.
    pub fn entry_bytes(&self) -> u64 {
        u64::from(self.layers) * u64::from(self.width) * 4
    }

    /// The bytes of the table: every entry.
    pub fn table_bytes(&self) -> u64 {
        u64::from(self.tables) * self.entry_bytes()
    }

    /// Check the control list of a segment against the table. The message says which item breaks a rule.
    pub fn check(&self, items: &[ControlItem]) -> Result<(), String> {
        for (i, item) in items.iter().enumerate() {
            if item.index >= self.tables {
                return Err(format!(
                    "control item {i} names table entry {}; the table has {} entries",
                    item.index, self.tables
                ));
            }
            if !item.strength.is_finite() {
                return Err(format!(
                    "control item {i} has the strength {}; a strength is a finite number",
                    item.strength
                ));
            }
            if let Some(layers) = &item.layers {
                if layers.is_empty() {
                    return Err(format!(
                        "control item {i} names no layer; leave `layers` out to act on each"
                    ));
                }
                if let Some((layer, s)) = layers.iter().find(|(_, s)| !s.is_finite()) {
                    return Err(format!(
                        "control item {i} has the strength {s} at layer {layer}; a strength is a finite number"
                    ));
                }
                if layers.windows(2).any(|w| w[0].0 >= w[1].0) {
                    return Err(format!(
                        "control item {i} names its layers out of rising order, or twice"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The feed rule of an engine (engine-abi D11, spec 6.14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedRule {
    /// The tokens of each pass from the start of a span. The last pass of a span holds the remainder.
    pub block: u64,
    /// True when each row of a pass of plain decode rows (one token on each segment, no media) has the bits of the same
    /// row in a pass alone (engine-abi D11, "Decode rows that keep their bits"). Then a reply whose decode rows shared
    /// a pass keeps its decoded head (spec 6.14, "No head from a shared pass"). False for an engine whose rows depend
    /// on the token count of a pass.
    pub decode_rows_alone: bool,
}

/// The name of the mandatory host term that holds the residual buffers (engine-abi D1).
pub const RESIDUAL_TERM: &str = "residual";

impl Limits {
    /// The rows of one residual buffer: `feed.block`, or `max_pass_inputs` for an engine with no feed rule.
    pub fn residual_rows(&self) -> u64 {
        self.feed.map_or(u64::from(self.max_pass_inputs), |feed| feed.block)
    }

    /// The bytes of the residual term: two buffers at each boundary between stages (engine-abi D1).
    pub fn residual_bytes(&self) -> u64 {
        let boundaries = self.stages.len().saturating_sub(1) as u64;
        2 * boundaries * self.residual_rows() * self.residual_row_bytes
    }

    /// Check the rules of the stages and the feed rule (engine-abi D1, D11). The message says which rule breaks.
    pub fn check(&self) -> Result<(), String> {
        self.check_long_quantum()?;
        self.check_control()?;
        self.check_layer_loops()?;
        self.check_cycles()?;
        self.check_drafts()?;
        if let Some(feed) = self.feed {
            if feed.block == 0 || feed.block > u64::from(self.max_pass_inputs) {
                return Err(format!(
                    "the feed block is {} tokens; it must be above 0 and at most max_pass_inputs ({})",
                    feed.block, self.max_pass_inputs
                ));
            }
            if self.segments_exact || self.checkpoint_grain.is_some() {
                return Err("an engine with a feed rule declares no segments_exact and no checkpoint grain".to_owned());
            }
        }
        let staged = self.capabilities.contains(&Capability::Stages);
        let stages = if staged { self.stages.len() } else { 1 };
        if let Some(part) = self.parts.iter().find(|part| part.stage as usize >= stages) {
            return Err(format!(
                "the part `{}` names stage {}, but the engine has {stages} stages",
                part.name, part.stage
            ));
        }
        if !staged {
            return Ok(());
        }
        if self.stages.len() < 2 {
            return Err(format!(
                "an engine with stages declares at least two, not {}",
                self.stages.len()
            ));
        }
        for (index, stage) in self.stages.iter().enumerate() {
            if self.stages[..index].iter().any(|other| other.device == stage.device) {
                return Err(format!(
                    "two stages run on device {}; each stage has its own device",
                    stage.device
                ));
            }
        }
        if self.capabilities.contains(&Capability::Seal) || self.checkpoint_grain.is_some() {
            return Err("an engine with stages declares no seal and no checkpoint grain in v0".to_owned());
        }
        if self.residual_row_bytes == 0 {
            return Err("an engine with stages declares residual_row_bytes above 0".to_owned());
        }
        let expected = self.residual_bytes();
        let term = self
            .memory
            .mandatory
            .iter()
            .find(|term| term.name == RESIDUAL_TERM)
            .ok_or_else(|| format!("an engine with stages declares the mandatory term `{RESIDUAL_TERM}`"))?;
        if term.tier != Tier::Host || term.lifetime != Lifetime::Engine || term.bytes != expected {
            return Err(format!(
                "the term `{RESIDUAL_TERM}` is {} bytes in {:?} for {:?}; it must be {expected} host bytes for the engine",
                term.bytes, term.tier, term.lifetime
            ));
        }
        Ok(())
    }
}

impl Limits {
    /// Check the rule of layer loops: the capability `layer_loops` and the limit come together, the bounds rise up to
    /// the layer count, and a span runs 2 times or more (engine-abi "Layer loops").
    fn check_layer_loops(&self) -> Result<(), String> {
        let declared = self.capabilities.contains(&Capability::LayerLoops);
        let Some(limit) = &self.layer_loops else {
            if declared {
                return Err("an engine that declares `layer_loops` gives limits().layer_loops".to_owned());
            }
            return Ok(());
        };
        if !declared {
            return Err("an engine with limits().layer_loops declares the capability `layer_loops`".to_owned());
        }
        let rising = limit.bounds.windows(2).all(|w| w[0] < w[1]);
        if limit.bounds.len() < 2 || !rising || limit.bounds.last().is_some_and(|last| *last > limit.layers) {
            return Err(format!(
                "the bounds of the layer loops are {:?}; they are 2 or more layers in rising order, up to {}",
                limit.bounds, limit.layers
            ));
        }
        if limit.count < 2 {
            return Err(format!(
                "the layer loops run a span at most {} times; the limit is 2 or more",
                limit.count
            ));
        }
        Ok(())
    }

    /// Check the loops of the segments of one pass: each loop fits the limit, and the segments name one loop, or
    /// none (engine-abi "Layer loops"). The message names the segment.
    pub fn check_segment_loops(&self, segments: &[Segment]) -> Result<(), String> {
        for (i, segment) in segments.iter().enumerate() {
            let Some(layer_loop) = &segment.layer_loop else {
                continue;
            };
            let Some(limit) = &self.layer_loops else {
                return Err(format!(
                    "segment {i} names a layer loop; the engine does not declare `layer_loops`"
                ));
            };
            limit
                .check(layer_loop)
                .map_err(|message| format!("segment {i}: {message}"))?;
        }
        if let Some(first) = segments.first()
            && let Some(other) = segments
                .iter()
                .position(|segment| segment.layer_loop != first.layer_loop)
        {
            return Err(format!(
                "segment {other} names the loop {:?}, and segment 0 names {:?}; the segments of one pass name one loop",
                segments[other].layer_loop, first.layer_loop
            ));
        }
        Ok(())
    }

    /// Check the ceiling of a long pass: it is more than `max_quantum_ms` and at most 180,000 ms, and an engine with
    /// stages declares none (engine-abi D8).
    fn check_long_quantum(&self) -> Result<(), String> {
        let Some(ceiling) = self.max_long_quantum_ms else {
            return Ok(());
        };
        if self.capabilities.contains(&Capability::Stages) {
            return Err(
                "an engine with stages declares no long pass in v0; remove max_long_quantum_ms or the stages"
                    .to_owned(),
            );
        }
        if ceiling.get() <= self.max_quantum_ms {
            return Err(format!(
                "max_long_quantum_ms is {ceiling} ms; it must be more than max_quantum_ms ({} ms)",
                self.max_quantum_ms
            ));
        }
        if ceiling.get() > LONG_QUANTUM_CEILING_MS {
            return Err(format!(
                "max_long_quantum_ms is {ceiling} ms; it must be at most {LONG_QUANTUM_CEILING_MS} ms"
            ));
        }
        Ok(())
    }

    /// Check the bound that `Engine::pass_bound_ms` declared for a pass of `segments`: the engine declares a ceiling,
    /// the bound is more than `max_quantum_ms` and at most the ceiling, and the pass holds one segment (a long block)
    /// or is a batch of decode rows: several segments, each one token with no rows (engine-abi D8). The message says
    /// which rule breaks.
    pub fn check_pass_bound(&self, segments: &[Segment], bound: NonZeroU32) -> Result<(), String> {
        let Some(ceiling) = self.max_long_quantum_ms else {
            return Err(format!(
                "the engine declared a bound of {bound} ms for a pass, but it declares no max_long_quantum_ms"
            ));
        };
        if bound.get() <= self.max_quantum_ms {
            return Err(format!(
                "the engine declared a bound of {bound} ms for a pass; a bound must be more than max_quantum_ms ({} \
                 ms), or the engine declares none",
                self.max_quantum_ms
            ));
        }
        if bound > ceiling {
            return Err(format!(
                "the engine declared a bound of {bound} ms for a pass; a bound must be at most max_long_quantum_ms \
                 ({ceiling} ms)"
            ));
        }
        if segments.is_empty() {
            return Err(format!(
                "the engine declared a bound of {bound} ms for a pass of no segments; a long pass holds one segment, \
                 or one decode token in each segment of a batch"
            ));
        }
        // A batch of decode rows may declare a bound (decided 2026-11-29): each row reads its own cache, so a batch of
        // deep rows can pass the quantum.
        if segments.len() > 1 {
            for (i, segment) in segments.iter().enumerate() {
                match &segment.inputs {
                    SegmentInputs::Tokens(tokens) if tokens.len() == 1 => {}
                    SegmentInputs::Tokens(tokens) => {
                        return Err(format!(
                            "the engine declared a bound of {bound} ms for a pass of {} segments, and segment {i} has \
                             {} inputs; a long pass holds one segment, or one decode token in each segment of a batch",
                            segments.len(),
                            tokens.len()
                        ));
                    }
                    SegmentInputs::Rows(_) | SegmentInputs::TokensAndRows { .. } => {
                        return Err(format!(
                            "the engine declared a bound of {bound} ms for a pass of {} segments, and segment {i} has \
                             rows; a long pass holds one segment, or one decode token in each segment of a batch",
                            segments.len()
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Check the rule of cycles: the capability `cycles` and the limit come together, and the limit is in order
    /// (engine-abi "Inkling 2").
    fn check_cycles(&self) -> Result<(), String> {
        let declared = self.capabilities.contains(&Capability::Cycles);
        let Some(l) = &self.cycles else {
            if declared {
                return Err("an engine that declares `cycles` gives limits().cycles".to_owned());
            }
            return Ok(());
        };
        if !declared {
            return Err("an engine with limits().cycles declares the capability `cycles`".to_owned());
        }
        if !(1 <= l.min && l.min <= l.default && l.default <= l.max && l.start < l.end) {
            return Err(format!(
                "the cycles are {l:?}; the limit holds 1 <= min <= default <= max, and start < end"
            ));
        }
        Ok(())
    }

    /// Check the decode rows of the segments of a pass (`Segment::decode_rows`, engine-abi "Drafts"): a segment with
    /// them needs drafts that declare `rows_exact`, and 1 to `max_k + 1` tokens, a verify pass of the anchor and its
    /// drafts. The message names the segment and the rule. An engine calls it before it changes anything.
    pub fn check_segment_decode_rows(&self, segments: &[Segment]) -> Result<(), String> {
        for (i, segment) in segments.iter().enumerate().filter(|(_, s)| s.decode_rows) {
            let Some(drafts) = self.drafts.as_ref().filter(|d| d.rows_exact) else {
                return Err(no_decode_rows(i));
            };
            let rows = match &segment.inputs {
                SegmentInputs::Tokens(tokens) => tokens.len(),
                SegmentInputs::TokensAndRows { tokens, .. } => tokens.len(),
                SegmentInputs::Rows(_) => 0,
            };
            let most = drafts.max_k as usize + 1;
            if !(1..=most).contains(&rows) {
                return Err(format!(
                    "segment {i} asks for decode rows over {rows} rows; a verify pass has 1 to {most} rows, the anchor \
                     and at most {} drafts",
                    drafts.max_k
                ));
            }
        }
        Ok(())
    }

    /// Check the rule of drafts: the capability `drafts` and the limit come together, a block of `max_k + 1` rows is
    /// one pass, the cost table has a finite positive cost for each block size, each count of cycles fits the limit
    /// of cycles, and the engine has no stages (engine-abi "Drafts").
    fn check_drafts(&self) -> Result<(), String> {
        let declared = self.capabilities.contains(&Capability::Drafts);
        let Some(l) = &self.drafts else {
            if declared {
                return Err("an engine that declares `drafts` gives limits().drafts".to_owned());
            }
            return Ok(());
        };
        if !declared {
            return Err("an engine with limits().drafts declares the capability `drafts`".to_owned());
        }
        if self.capabilities.contains(&Capability::Stages) {
            return Err("an engine with stages declares no drafts in v0: a verify pass runs whole".to_owned());
        }
        let rows = u64::from(l.max_k) + 1;
        if l.max_k == 0 || rows > u64::from(self.max_logit_rows) || rows > u64::from(self.max_pass_inputs) {
            return Err(format!(
                "the drafts are at most {} a call; a block of max_k + 1 rows is 2 or more rows, at most max_logit_rows \
                 ({}) and max_pass_inputs ({})",
                l.max_k, self.max_logit_rows, self.max_pass_inputs
            ));
        }
        if l.block_cost.len() as u64 != rows || l.block_cost.iter().any(|c| !(c.is_finite() && *c > 0.0)) {
            return Err(format!(
                "the cost table of the drafts is {:?}; it holds a finite cost above 0 for each block of 1 to {rows} rows",
                l.block_cost
            ));
        }
        if !(l.draft_cost.is_finite() && l.draft_cost >= 0.0) {
            return Err(format!(
                "the cost of a draft is {}; it is a finite count of decode steps, 0 or more",
                l.draft_cost
            ));
        }
        if !l.cycles.is_empty() {
            let Some(limit) = &self.cycles else {
                return Err(format!(
                    "the drafts name the counts of cycles {:?}; the engine does not declare `cycles`",
                    l.cycles
                ));
            };
            for count in &l.cycles {
                limit
                    .check(*count)
                    .map_err(|message| format!("the drafts name {count} cycles: {message}"))?;
            }
        }
        Ok(())
    }

    /// Check the cycles of the segments of one pass: each count fits the limit, the segments run one count, and no
    /// segment names a loop and cycles (engine-abi "Inkling 2"). A segment with no count runs the default. The
    /// message names the segment.
    pub fn check_segment_cycles(&self, segments: &[Segment]) -> Result<(), String> {
        for (i, segment) in segments.iter().enumerate() {
            if segment.cycles.is_some() && segment.layer_loop.is_some() {
                return Err(format!(
                    "segment {i} names a loop and cycles; the engine runs one of the two on a segment"
                ));
            }
            let Some(count) = segment.cycles else {
                continue;
            };
            let Some(limit) = &self.cycles else {
                return Err(format!(
                    "segment {i} runs {count} cycles; the engine does not declare `cycles`"
                ));
            };
            limit
                .check(count)
                .map_err(|message| format!("segment {i}: {message}"))?;
        }
        if let Some(limit) = &self.cycles
            && let Some(first) = segments.first()
        {
            let count = limit.resolve(first.cycles);
            if let Some(other) = segments.iter().position(|s| limit.resolve(s.cycles) != count) {
                return Err(format!(
                    "segment {other} runs {} cycles, and segment 0 runs {count}; the segments of one pass run one \
                     count",
                    limit.resolve(segments[other].cycles)
                ));
            }
        }
        Ok(())
    }

    /// Check the rule of the control table: the capability `control`, the limit and the term `control` come together.
    fn check_control(&self) -> Result<(), String> {
        let declared = self.capabilities.contains(&Capability::Control);
        let Some(control) = self.control else {
            if declared {
                return Err("an engine that declares `control` gives limits().control".to_owned());
            }
            return Ok(());
        };
        if !declared {
            return Err("an engine with limits().control declares the capability `control`".to_owned());
        }
        if control.tables == 0 || control.layers == 0 || control.width == 0 {
            return Err(format!(
                "the control table is {} entries of {} layers of {} values; each count is above 0",
                control.tables, control.layers, control.width
            ));
        }
        let expected = control.table_bytes();
        let term = self
            .memory
            .mandatory
            .iter()
            .find(|term| term.name == CONTROL_TERM)
            .ok_or_else(|| format!("an engine with control vectors declares the mandatory term `{CONTROL_TERM}`"))?;
        if !matches!(term.tier, Tier::Device(_)) || term.lifetime != Lifetime::Engine || term.bytes != expected {
            return Err(format!(
                "the term `{CONTROL_TERM}` is {} bytes in {:?} for {:?}; it must be {expected} device bytes for the \
                 engine",
                term.bytes, term.tier, term.lifetime
            ));
        }
        Ok(())
    }
}

/// The result of a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PassStatus {
    /// The pass ran.
    #[default]
    Ok,
    /// The pass changed a state and poisoned it.
    Poison,
    /// The pass ran past its bound.
    Timeout,
}

/// The check of an engine that declares no drafts with `rows_exact`: a segment that asks for decode rows
/// (`Segment::decode_rows`) is refused, and the message names it. It is [`Limits::check_segment_decode_rows`] for such
/// an engine.
pub fn refuse_decode_rows(segments: &[Segment]) -> Result<(), String> {
    match segments.iter().position(|segment| segment.decode_rows) {
        None => Ok(()),
        Some(i) => Err(no_decode_rows(i)),
    }
}

fn no_decode_rows(segment: usize) -> String {
    format!(
        "segment {segment} asks for decode rows (each row with the bits of a decode step); the engine does not declare \
         `drafts` with `rows_exact`. Send the verify pass as a plain segment, or do not draft"
    )
}

/// One segment in a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The state that the segment runs on.
    pub state: State,
    /// The inputs of the segment.
    pub inputs: SegmentInputs,
    /// The positions of the inputs.
    pub positions: Vec<u64>,
    /// Per-token metadata.
    pub meta: Vec<u8>,
    /// The outputs that the caller wants.
    pub outputs: OutputsWanted,
    /// The control items, in order (engine-abi "Control vectors"). An engine without `control` refuses a segment
    /// with items.
    pub control: Vec<ControlItem>,
    /// The span of layers that runs more than once (engine-abi "Layer loops"). An engine without `layer_loops`
    /// refuses a segment with a loop.
    pub layer_loop: Option<LayerLoop>,
    /// The count of cycles (engine-abi "Inkling 2"). With none, the engine runs its default. An engine without
    /// `cycles` refuses a segment with a count.
    pub cycles: Option<u8>,
    /// True when each row of the segment must have the bits of the decode step at its position: a verify pass of
    /// drafts (spec 6.14, "Drafts"; engine-abi "Drafts"). The rows are 1 to `max_k + 1`. Only an engine whose drafts
    /// declare `rows_exact` honors it; another engine refuses the segment (`Limits::check_segment_decode_rows`).
    /// False: the engine runs the rows in its plain form, as a block of a prefill.
    pub decode_rows: bool,
}

/// The operation of a control item (engine-abi "Control vectors"). Let `v` be the vector of a layer, `u` its unit
/// vector and `a` the strength.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ControlOp {
    /// `h + a * v`.
    Add,
    /// `h - a * (h . u) * u`.
    Ablate,
    /// `h + (a - h . u) * u`.
    Clamp,
}

/// One control item of a segment: an entry of the table, its operation and its strength.
#[derive(Clone, Debug)]
pub struct ControlItem {
    /// The entry of the table that holds the vector.
    pub index: u32,
    /// The operation.
    pub op: ControlOp,
    /// The strength.
    pub strength: f32,
    /// The layers that the item acts on, each with its own strength, in rising layer order. `None`: every layer of
    /// the vector at `strength` (spec 11.12, "The strength of each layer").
    pub layers: Option<Vec<(u32, f32)>>,
}

/// Two items are equal when their bits are equal, so a segment stays `Eq`.
impl PartialEq for ControlItem {
    fn eq(&self, other: &Self) -> bool {
        let bits = |layers: &Option<Vec<(u32, f32)>>| {
            layers
                .as_ref()
                .map(|l| l.iter().map(|(layer, s)| (*layer, s.to_bits())).collect::<Vec<_>>())
        };
        self.index == other.index
            && self.op == other.op
            && self.strength.to_bits() == other.strength.to_bits()
            && bits(&self.layers) == bits(&other.layers)
    }
}

impl Eq for ControlItem {}

impl ControlItem {
    /// True when the item changes no bit: an `add` or an `ablate` with strength 0 at each layer that it acts on
    /// (engine-abi "Control vectors").
    pub fn changes_nothing(&self) -> bool {
        if self.op == ControlOp::Clamp {
            return false;
        }
        match &self.layers {
            None => self.strength == 0.0,
            Some(layers) => layers.iter().all(|(_, s)| *s == 0.0),
        }
    }

    /// The strength of the item at layer `l`, or `None` when its layers leave `l` out, so it leaves `l` untouched.
    pub fn strength_at(&self, l: u32) -> Option<f32> {
        match &self.layers {
            None => Some(self.strength),
            Some(layers) => layers.iter().find(|(layer, _)| *layer == l).map(|(_, s)| *s),
        }
    }
}

/// The inputs of one segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentInputs {
    /// Token ids.
    Tokens(Vec<u32>),
    /// Rows.
    Rows(Vec<u8>),
    /// Token ids and rows.
    TokensAndRows {
        /// The token ids.
        tokens: Vec<u32>,
        /// The rows.
        rows: Vec<u8>,
    },
}

/// The outputs that a segment wants.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputsWanted {
    /// The logit rows that the caller wants.
    pub logit_rows: Vec<u64>,
}

/// One tap request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tap {
    /// The tap name.
    pub name: String,
}

/// One output of a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    /// The output name.
    pub name: String,
    /// The element type of the bytes. Conformance compares outputs by integer bit pattern and rejects NaN and Inf
    /// (spec 8.3).
    pub dtype: Dtype,
    /// The output bytes.
    pub bytes: Vec<u8>,
}

/// The result of a pass that ran.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassOut {
    /// The pass status.
    pub status: PassStatus,
    /// The elapsed milliseconds.
    pub ms: u64,
    /// The outputs.
    pub outputs: Vec<Output>,
}

/// Why a pass did not give its outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassErrorKind {
    /// The engine refused the pass before it ran. Nothing changed.
    Refused,
    /// The pass ran and gave no outputs. The status says what it did to its contexts.
    Ran(PassStatus),
}

/// A pass that did not give its outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassError {
    /// Whether the pass ran, and what it did to its contexts.
    pub kind: PassErrorKind,
    /// Why the pass failed.
    pub message: String,
}

/// One position range held in one part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoverageSpan {
    /// The part.
    pub part: PartId,
    /// The first position.
    pub start: u64,
    /// The position after the last.
    pub end: u64,
}

/// The result of a read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartError {
    /// The engine refused the read and changed nothing.
    Refused,
    /// The read failed after a change, so the state is poisoned.
    Failed,
}

/// The result of a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteResult {
    /// The write succeeded.
    Ok,
    /// The engine refused the write and changed nothing.
    Refused,
    /// The write failed after a change, so the state is poisoned.
    Failed,
}

/// A seal that did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SealError {
    /// The engine refused the seal and changed nothing.
    Refused,
    /// The seal failed after a change, so the state is poisoned.
    Failed,
}

/// The part capability.
pub trait Parts {
    /// Read a whole part into `out`.
    fn part_read(&mut self, state: State, part: PartId, out: &mut [u8]) -> Result<(), PartError>;

    /// Write a whole part from `bytes`.
    fn part_write(&mut self, state: State, part: PartId, bytes: &[u8]) -> WriteResult;

    /// Read `n` rows from `from` into `out`.
    fn cells_read(&mut self, state: State, part: PartId, from: u64, n: u64, out: &mut [u8]) -> Result<(), PartError>;

    /// Write `n` rows at `from` from `bytes`.
    fn cells_write(&mut self, state: State, part: PartId, from: u64, n: u64, bytes: &[u8]) -> WriteResult;

    /// Set the number of rows.
    fn set_n(&mut self, state: State, n: u64) -> WriteResult;
}

/// The slot capability.
pub trait Slots {
    /// The highest row that the slot holds.
    fn slot_high(&self, slot: SlotId) -> u64;

    /// Clear the slot.
    fn slot_clear(&mut self, slot: SlotId) -> WriteResult;
}

/// The coverage capability.
pub trait Coverage {
    /// The positions that `bytes` hold for one part, on one state.
    fn coverage(&self, state: State, part: PartId, bytes: &[u8]) -> CoverageSpan;

    /// True when the coverage fits the slot.
    fn fits(&self, coverage: &CoverageSpan, slot: SlotId) -> Result<(), String>;
}

/// The seal capability.
pub trait Seal {
    /// Run the engine's boundary rule on a state.
    fn seal(&mut self, state: State) -> Result<(), SealError>;
}

/// A host buffer of residual rows between two stages (engine-abi D1). The nagaya owns it, so a stage never allocates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Residual {
    row_bytes: usize,
    capacity: usize,
    rows: usize,
    bytes: Vec<u8>,
}

impl Residual {
    /// Make a buffer of `capacity` rows of `row_bytes` bytes. It holds no row.
    pub fn new(row_bytes: usize, capacity: usize) -> Self {
        Self {
            row_bytes,
            capacity,
            rows: 0,
            bytes: vec![0; row_bytes * capacity],
        }
    }

    /// The bytes of one row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// The most rows that the buffer holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The rows that the last stage wrote.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The bytes of the rows that the last stage wrote.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.rows * self.row_bytes]
    }

    /// Hold `rows` rows, and give their bytes to write. A count above the capacity is refused and changes nothing.
    pub fn write(&mut self, rows: usize) -> Result<&mut [u8], String> {
        if rows > self.capacity {
            return Err(format!(
                "a stage writes {rows} residual rows; the buffer holds {}",
                self.capacity
            ));
        }
        self.rows = rows;
        Ok(&mut self.bytes[..rows * self.row_bytes])
    }
}

/// What a stage pass gives (engine-abi D1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageOut {
    /// A stage before the last one wrote the residual.
    Residual {
        /// The pass status.
        status: PassStatus,
        /// The elapsed milliseconds.
        ms: u64,
    },
    /// The last stage gave the outputs of the pass.
    Last(PassOut),
}

/// The handle of one stage. It moves to the thread of its device, and it makes every call to that device.
pub trait StageHandle {
    /// Run this stage of one pass. A stage after the first reads `residual`, and a stage before the last writes it.
    fn stage_pass(&mut self, segments: &[Segment], residual: &mut Residual) -> Result<StageOut, PassError>;

    /// The part capability for the parts of this stage only. A part of another stage is refused.
    fn parts(&mut self) -> Option<&mut dyn Parts> {
        None
    }

    /// The slot capability for the parts of this stage only.
    fn slots(&mut self) -> Option<&mut dyn Slots> {
        None
    }

    /// The coverage capability for the parts of this stage only.
    fn coverage(&mut self) -> Option<&mut dyn Coverage> {
        None
    }
}

/// The stage capability (engine-abi D1).
pub trait Stages {
    /// Give one handle for each stage, in stage order. The first call gives them all, and a later call gives none.
    /// After it, `Engine::pass` refuses, and the `Engine` gives no parts, slots, coverage or seal.
    fn take_handles(&mut self) -> Vec<Box<dyn StageHandle + Send>>;
}

/// The strength of a check. Arenas and store entries use one enum (engine-abi "Capabilities").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckStrength {
    /// The check compared every byte.
    Full,
    /// The check compared some bytes.
    Spot,
    /// Nothing was checked.
    None,
}

impl CheckStrength {
    /// The word for the strength in a log line and an attribute.
    pub fn as_str(self) -> &'static str {
        match self {
            CheckStrength::Full => "full",
            CheckStrength::Spot => "spot",
            CheckStrength::None => "none",
        }
    }
}

/// One part of an arena, before the open: its device and its name (engine-abi "Arena calls in v0").
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArenaPart {
    /// The device of the part, as a group index (spec 2.4).
    pub device: usize,
    /// The name that the engine gives the part, for example `w15`.
    pub part: String,
}

/// One fd of an arena. The holder of the value owns the fd.
#[derive(Debug)]
pub struct ArenaFd {
    /// The device of the part, as a group index (spec 2.4).
    pub device: usize,
    /// The name that the engine gives the part.
    pub part: String,
    /// The fd of the memory that holds the part.
    pub fd: std::os::fd::OwnedFd,
}

/// The arena capability (spec 10.2).
pub trait Arena {
    /// Give a new fd for each part of the arena. The engine keeps its own fds, and the caller owns the new ones.
    fn arena_export(&mut self) -> Result<Vec<ArenaFd>, String>;
}

/// One position of a speech prompt (engine-abi "Speech"): an id of the text vocabulary and an id of the codec
/// vocabulary. Either can be absent. The family library makes the pairs; the engine never takes text (D2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptPair {
    /// The id of the text vocabulary, or `None`.
    pub text: Option<u32>,
    /// The id of the codec vocabulary, or `None`.
    pub codec: Option<u32>,
}

/// One position of a speech context (engine-abi "Held speech state"): a pair of a text id and a codec id, or a frame
/// of codes that the engine feeds as a frame that it made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeechPosition {
    /// A text id and a codec id, either of which can be absent.
    Pair(PromptPair),
    /// The codes of one frame, one for each codebook.
    Frame(Vec<u32>),
}

/// The sampler of a speech request (engine-abi "Speech", spec 11.2). The same identity, prompt, sampler and seed give
/// the same codes and the same audio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechSampler {
    /// The temperature.
    pub temperature: f32,
    /// The ids with the largest scores that stay; 0 keeps every id.
    pub top_k: u32,
    /// The repetition penalty of the first codebook.
    pub repetition_penalty: f32,
    /// The seed of the random stream.
    pub seed: u64,
}

/// What one `speech_frames` call made.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeechOut {
    /// The frames that the call made.
    pub frames: u32,
    /// The codes of each frame, frame after frame, `codebooks` codes for each frame.
    pub codes: Vec<u32>,
    /// The audio of the frames: signed 16-bit samples, mono, at the rate of the engine.
    pub audio: Vec<i16>,
    /// True when the engine sampled the end of speech. The slot makes no more frames.
    pub end: bool,
}

/// The speech capability (engine-abi "Speech").
pub trait Speech {
    /// Feed positions after the state of the slot. With a sampler, the feed starts a new line: the frame counter of the
    /// random stream starts at 0 again, and the feed samples the line's first code. With none, it holds the rows and
    /// starts no line. A slot whose line has not ended refuses a feed.
    fn speech_feed(
        &mut self,
        slot: SlotId,
        positions: &[SpeechPosition],
        sampler: Option<&SpeechSampler>,
    ) -> Result<(), PassError>;

    /// Make at most `max` frames in the slot and decode their audio. It stops at the end of speech.
    fn speech_frames(&mut self, slot: SlotId, max: u32) -> Result<SpeechOut, PassError>;

    /// Free the state of the slot. A slot that holds no request is not a failure.
    fn speech_clear(&mut self, slot: SlotId);
}

/// The draw of one frame of audio codes (engine-abi "The speech calls of LFM3"). The engine keeps no history, so the
/// same seed, frame and history give the same codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameDraw<'a> {
    /// The seed of the output.
    pub seed: u64,
    /// The frame of the output, from 0. The order of the codebooks and each draw depend on it.
    pub frame: u64,
    /// The codes of the frames of the output so far, `codebooks` codes for each frame. The end frame is not in it.
    pub history: &'a [u32],
}

/// What one `frame` call made.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameOut {
    /// The codes of the frame, one for each codebook. An end frame holds the end code in each codebook.
    pub codes: Vec<u32>,
    /// True when a codebook gave the end code. The engine fed the end frame too.
    pub end: bool,
    /// The logit row of the fed frame, when the call asked for it.
    pub logits: Option<Vec<f32>>,
}

/// The speech capability of an engine whose pass gives text logits and whose frames come from its last row
/// (engine-abi "LFM3", "The speech calls of LFM3"). The codec keeps its window for each slot, and it holds no state in a
/// snapshot.
pub trait SpeechFrames {
    /// The codes of one frame.
    fn codebooks(&self) -> u32;

    /// Run the depth decoder on the last row of the slot, sample the codes of one frame, and feed the frame into the
    /// slot as its next position. With `logits`, give the logit row of that position too.
    fn frame(&mut self, slot: SlotId, draw: &FrameDraw<'_>, logits: bool) -> Result<FrameOut, PassError>;

    /// Decode one frame of codes in the codec of the slot, and give the f32 samples that are whole: 1,440 after a
    /// clear, then 1,920 for LFM3.
    fn codec(&mut self, slot: SlotId, codes: &[u32]) -> Result<Vec<f32>, PassError>;

    /// Give the last samples of the stream of the slot, and free its window. A slot with no stream gives none.
    fn codec_clear(&mut self, slot: SlotId) -> Vec<f32>;
}

/// The ids of one chunk of a prompt for an image engine (spec 11.9a): the start id, 75 tokens and the end id, padded.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageChunk {
    /// The 77 ids of the first text encoder.
    pub ids1: Vec<u32>,
    /// The 77 ids of the second text encoder.
    pub ids2: Vec<u32>,
    /// The weight of each id. The start, the end and the pad ids have weight 1.
    pub weights: Vec<f32>,
}

/// A sampler of an image job (spec 11.9a).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSampler {
    /// `euler`.
    Euler,
    /// `euler a`.
    EulerAncestral,
    /// `dpm++ 2m karras`.
    DpmPp2mKarras,
    /// `dpm++ 2m sde karras`.
    DpmPp2mSdeKarras,
    /// `euler` on a flow model: FlowMatch Euler with its shift (spec 11.9c). SDXL refuses it.
    FlowEuler,
}

/// The timesteps of an Euler sampler (spec 11.9a). `Leading` is the spacing of SDXL base; `Trailing` ends at the first
/// step, as few-step checkpoints need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSpacing {
    /// `leading`: the steps start at 0, with an offset of 1.
    Leading,
    /// `trailing`: the steps start at the last training step.
    Trailing,
}

/// The prompt of an image job, in the form that its engine reads (engine-abi "Image", "Qwen-Image 2.1"). An engine
/// refuses the form that it does not read.
#[derive(Clone, Debug, PartialEq)]
pub enum ImagePrompt {
    /// The form of SDXL (spec 11.9a).
    Chunks {
        /// The chunks of the prompt.
        prompt: Vec<ImageChunk>,
        /// The chunks of the negative prompt.
        negative: Vec<ImageChunk>,
        /// 2 or 3, in A1111's count: the encoders give the hidden state of layer `-clip_skip`. 2 is the
        /// penultimate layer. The `clip_skip` of diffusers is 1 less.
        clip_skip: u32,
    },
    /// The form of Qwen-Image (spec 11.9c): the ids of the whole template, and the count of system ids that the
    /// engine cuts from the encoder output. There is no negative prompt.
    Tokens { ids: Vec<u32>, cut: u32 },
}

/// One image job (engine-abi "Image"). The engine never takes text: the family makes the prompt (D2).
#[derive(Clone, Debug, PartialEq)]
pub struct ImageJob {
    /// The prompt, in the form of the engine.
    pub prompt: ImagePrompt,
    /// The size of each image, in pixels.
    pub width: u32,
    pub height: u32,
    /// The steps of the sampler.
    pub steps: u32,
    /// The scale of classifier-free guidance.
    pub cfg: f32,
    pub sampler: ImageSampler,
    /// The spacing of the Euler timesteps. The DPM++ samplers refuse `Trailing`.
    pub spacing: ImageSpacing,
    /// The images of the job, 1 to 4. Image `i` uses the seed `seed + i`.
    pub count: u32,
    pub seed: u64,
    /// True when each step gives a preview of each image.
    pub previews: bool,
    /// The LoRAs of the job, in the order of the request (spec 11.9a). The engine adds each one's delta to its module.
    pub loras: Vec<LoraInput>,
    /// The rows of a conditioning hit in the store (spec 6.16), or none. With rows, the engine skips its encoder. An
    /// engine with no `image_conditioning` refuses rows.
    pub conditioning: Option<std::sync::Arc<Vec<u8>>>,
    /// The inputs of img2img or inpainting, or none for text to image (spec 11.9b). An engine that cannot run them
    /// refuses the job.
    pub init: Option<ImageInit>,
}

/// The inputs of a job with an image (engine-abi "Image inputs", spec 11.9b). The nagaya decodes and checks each PNG
/// on the route, so the engine takes pixels of the size of the job.
#[derive(Clone, PartialEq)]
pub struct ImageInit {
    /// The RGB bytes of the image, 3 for each pixel.
    pub pixels: std::sync::Arc<Vec<u8>>,
    /// Above 0.0, at most 1.0. The engine runs the last [`steps_that_run`] steps of its schedule.
    pub strength: f64,
    /// The blurred gray mask of an inpainting job, 1 byte for each pixel, or none for img2img. The engine makes the
    /// binary mask from it.
    pub mask: Option<std::sync::Arc<Vec<u8>>>,
}

impl std::fmt::Debug for ImageInit {
    /// The pixels are left out of a debug print: an image is megabytes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageInit")
            .field("pixels", &self.pixels.len())
            .field("strength", &self.strength)
            .field("mask", &self.mask.as_ref().map(|mask| mask.len()))
            .finish()
    }
}

/// The steps that a job with an image runs: `floor(steps * strength)` in f64, as diffusers computes
/// `int(num_inference_steps * strength)` (spec 11.9b). The route and the engine use this one function, so they agree.
pub fn steps_that_run(steps: u32, strength: f64) -> u32 {
    // `as` rounds toward zero, which is the floor of a value that is not negative.
    (f64::from(steps) * strength) as u32
}

/// What an engine with cached conditionings declares (spec 6.16, engine-abi "Image").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageConditioning {
    /// The bytes of one row.
    pub row_bytes: u32,
    /// The most rows of one conditioning.
    pub max_rows: u32,
    /// The encoder digest: `blake3:` and 64 hex digits. It names the encoder, the tokenizer, the template, the cut
    /// and the build, and not the rest of the engine. Thus variants with the same encoder share their conditionings.
    pub encoder_digest: String,
}

/// One LoRA of a job: the bytes of its safetensors file, and its weight from -2.0 to 2.0.
#[derive(Clone, PartialEq)]
pub struct LoraInput {
    /// The `blake3:` id of the object that holds the file.
    pub id: String,
    pub weight: f32,
    pub file: std::sync::Arc<Vec<u8>>,
}

impl std::fmt::Debug for LoraInput {
    /// The bytes are left out of a debug print: a LoRA file is megabytes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraInput")
            .field("id", &self.id)
            .field("weight", &self.weight)
            .field("bytes", &self.file.len())
            .finish()
    }
}

/// An image of 8-bit channels, row after row: 3 channels for RGB, or 4 for RGBA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// `width * height * channels` bytes.
    pub pixels: Vec<u8>,
}

/// What one `image_step` call did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageStepOut {
    /// The steps that ran, after this one.
    pub step: u32,
    /// The steps of the job.
    pub steps: u32,
    /// With previews on, one preview of each image at one eighth of its size; else empty.
    pub previews: Vec<DecodedImage>,
}

/// The image capability (engine-abi "Image").
pub trait Image {
    /// The most pixels of all the images of a slot, which keeps a quantum within `max_quantum_ms`.
    fn image_max_pixels(&self) -> u64;

    /// What the engine declares for cached conditionings, or none when it has no such cache (spec 6.16).
    fn image_conditioning(&self) -> Option<ImageConditioning> {
        None
    }

    /// Encode the prompts, make the noise, and keep the job in the slot. It is one quantum of kind `embed`. It gives
    /// the conditioning rows that its encoder made, or none on a hit or with no `image_conditioning`.
    fn image_begin(&mut self, slot: SlotId, job: &ImageJob) -> Result<Option<Vec<u8>>, PassError>;

    /// Run one step of each image of the slot. It is one quantum of kind `step`.
    fn image_step(&mut self, slot: SlotId) -> Result<ImageStepOut, PassError>;

    /// Decode each latent of the slot with the VAE, after the last step. It is one quantum of kind `step`.
    fn image_decode(&mut self, slot: SlotId) -> Result<Vec<DecodedImage>, PassError>;

    /// Free the state of the slot. A slot that holds no job is not a failure.
    fn image_clear(&mut self, slot: SlotId);

    /// True when the engine refuses a job without `init` and `mask`, as an SDXL engine with a 9-channel UNet does
    /// (engine-abi "The declaration of a 9-channel UNet"). The route then names the content of the last `user` message.
    fn image_needs_mask(&self) -> bool {
        false
    }
}

/// The drafts of one call of [`Drafts::draft`]: `max_k` tokens and the confidence of each, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftOut {
    /// The drafts: the token at each of the next `max_k` positions after the anchor.
    pub tokens: Vec<u32>,
    /// The confidence of each draft, from 0 to 1. The nagaya calibrates it; it is not a probability.
    pub confidence: Vec<f32>,
}

/// A call of [`Drafts::draft`] that gave no drafts. Neither changes a byte of the slot's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftError {
    /// The engine refused the call and changed nothing. The message says why.
    Refused(String),
    /// The drafter failed. The engine reset the drafter's context of the slot; the next call drafts again.
    Failed(String),
}

/// The drafts capability (engine-abi "Drafts"): an engine's own drafter, and the rewind of the rows of refused drafts.
pub trait Drafts {
    /// Lower the token count of the slot to `n` after a verify pass whose last drafts the job refused. `n` is at
    /// least the count before that pass, at most the count after it, and the slot had no write, clear or restore
    /// since. After it, every part read gives what a plain feed of the kept tokens gives. A refused call changes
    /// nothing.
    fn rewind(&mut self, state: State, n: u64) -> WriteResult;

    /// Draft the `max_k` tokens after `anchor`, the token at the slot's count that the slot does not hold yet. It
    /// changes no byte of the slot's state.
    fn draft(&mut self, state: State, anchor: u32) -> Result<DraftOut, DraftError>;
}

/// The control capability (engine-abi "Control vectors").
pub trait Control {
    /// Write one vector into table entry `index`: `layers` times `width` `f32` values, little-endian, in layer order.
    /// It never allocates. A wrong index or size is an error, and nothing changes.
    fn control_write(&mut self, index: u32, bytes: &[u8]) -> Result<(), String>;
}

/// The embedding capability (engine-abi "Embedding"). The engine never takes text: the family makes the ids (D2).
pub trait Embedding {
    /// The most ids of one call. It keeps a call within `max_quantum_ms`.
    fn embedding_max_tokens(&self) -> u32;

    /// The length of the vector of a call.
    fn embedding_dimension(&self) -> u32;

    /// Run one input and give its vector: the mean over each position of the model's last output, in f32, before any
    /// normalization. It is one quantum of kind `embed`, and it holds nothing after it ends.
    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>, PassError>;
}

/// The beats capability (engine-abi "Beats"). The engine never takes audio: the family makes the log-mel rows (D2).
pub trait Beats {
    /// The most frames of one call. It keeps a call within `max_quantum_ms`.
    fn beats_max_frames(&self) -> u32;

    /// Run one chunk of `frames` rows of 128 log-mel values, and give `frames` rows of 2 values: the beat and
    /// downbeat outputs of the model's last linear. It is one quantum of kind `beats`, and it holds nothing after it
    /// ends.
    fn beats(&mut self, rows: &[f32], frames: u32) -> Result<Vec<f32>, PassError>;
}

/// The core trait that every engine implements.
pub trait Engine {
    /// The identity of the engine and its weights.
    fn identity(&self) -> Identity;

    /// The limits of the engine.
    fn limits(&self) -> Limits;

    /// Run one pass.
    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError>;

    /// The bound of a pass of `segments` and `taps` in milliseconds, when it is a long pass (engine-abi D8, "A long
    /// pass with a declared bound"). The call does no device work and changes no state. `Some(b)` declares a long
    /// pass: `b` is more than `max_quantum_ms` and at most `max_long_quantum_ms`. `Err` refuses the pass before it
    /// runs. The default declares no long pass.
    fn pass_bound_ms(&self, _segments: &[Segment], _taps: &[Tap]) -> Result<Option<NonZeroU32>, String> {
        Ok(None)
    }

    /// Why the last call failed.
    fn last_error(&self) -> Option<String>;

    /// The part capability, when the engine has it.
    fn parts(&mut self) -> Option<&mut dyn Parts> {
        None
    }

    /// The coverage capability, when the engine has it.
    fn coverage(&mut self) -> Option<&mut dyn Coverage> {
        None
    }

    /// The seal capability, when the engine has it.
    fn seal(&mut self) -> Option<&mut dyn Seal> {
        None
    }

    /// The slot capability, when the engine has it.
    fn slots(&mut self) -> Option<&mut dyn Slots> {
        None
    }

    /// The stage capability, when the engine has it.
    fn stages(&mut self) -> Option<&mut dyn Stages> {
        None
    }

    /// The arena capability, when the engine has it. Call it before `Stages::take_handles`.
    fn arena(&mut self) -> Option<&mut dyn Arena> {
        None
    }

    /// The speech capability, when the engine has it (engine-abi "Speech").
    fn speech(&mut self) -> Option<&mut dyn Speech> {
        None
    }

    /// The capability `speech_frames`, when the engine has it (engine-abi "LFM3"). Its name is not `speech_frames`,
    /// because `Speech` has a call of that name.
    fn frames(&mut self) -> Option<&mut dyn SpeechFrames> {
        None
    }

    /// The image capability, when the engine has it (engine-abi "Image").
    fn image(&mut self) -> Option<&mut dyn Image> {
        None
    }

    /// The embedding capability, when the engine has it (engine-abi "Embedding").
    fn embedding(&mut self) -> Option<&mut dyn Embedding> {
        None
    }

    /// The control capability, when the engine has it (engine-abi "Control vectors").
    fn control(&mut self) -> Option<&mut dyn Control> {
        None
    }

    /// The beats capability, when the engine has it (engine-abi "Beats").
    fn beats(&mut self) -> Option<&mut dyn Beats> {
        None
    }

    /// The drafts capability, when the engine has it (engine-abi "Drafts").
    fn drafts(&mut self) -> Option<&mut dyn Drafts> {
        None
    }
}

#[cfg(feature = "fake")]
pub mod fake;
