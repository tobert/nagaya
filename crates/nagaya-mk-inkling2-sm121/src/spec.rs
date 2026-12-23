//! Host configuration, model validation, slot sizing, and `Limits` planning for `mk-inkling2-sm121`.
//!
//! `plan` reads only `config.json`, `generation_config.json`, and the safetensors header (zero weight bytes read),
//! so host tests and admission checks need no GPU (spec 2.4).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nagaya_abi::{
    BitClass, BitSetting, Capability, ChainLimits, CyclesLimit, Determinism, DraftLimits, Dtype, FeedRule, Inputs,
    Kind, Lifetime, Limits, MandatoryTerm, MemoryLimits, PartKind, PartLimits, SlotLimit, Tier,
};
use nagaya_mk_cuda::attn::{AttnShape, CacheFormat, DECODE_MAX_CHUNKS, plane_bytes, sliding_ring_rows};
use nagaya_mk_cuda::protocol::{ATTN_CHUNK_KEYS, ATTN_SPLIT_ROWS, NUM_EXPERTS, NUM_SCOREBOARD_EVENTS, RING_DEV_BYTES};
use nagaya_mk_cuda::safetensors::{SafeTensorsHeader, TensorMeta};

/// Engine kind name in a placement profile (`AGENTS.md`, "Layout").
pub const KIND: &str = "mk-inkling2-sm121";

/// Family library name (spec 11.3).
pub const FAMILY: &str = "inkling2";

/// Quantization mode string recorded in engine identity `numbers` (spec 12.1).
pub const QUANT_MODE: &str = "nvfp4_fouroversix_mae+mxfp8_ue8m0";

/// State layout version in engine identity `numbers` (version 2 includes `cycles`; version 3 has the head-major cache
/// planes and a ring with no spill).
pub const STATE_LAYOUT: u32 = 3;

/// Weight file inside the model folder.
pub const WEIGHTS_FILE: &str = "model-00001-of-00001.safetensors";

// Model architecture constants for Inkling 2 Mini / varloop.
pub const HIDDEN: usize = 2304;
pub const LAYERS: usize = 24;
pub const NVFP4_LAYERS: usize = 20;
pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const KV_ROW: usize = KV_HEADS * HEAD_DIM;
pub const VOCAB: usize = 201_024;
pub const LOGITS: usize = 200_058;
pub const CONV_TAPS: usize = 4;
pub const CONV_ROWS: usize = CONV_TAPS - 1;
pub const CONV_ROW: usize = 2 * KV_HEADS * HEAD_DIM + 2 * HIDDEN;
pub const CYCLE_START: usize = 6;
pub const CYCLE_END: usize = 18;
pub const CYCLE_LAYERS: usize = CYCLE_END - CYCLE_START;
pub const DEFAULT_CYCLES: usize = 3;
pub const DEFAULT_EXTRA_RUNS: usize = (DEFAULT_CYCLES - 1) * CYCLE_LAYERS;
pub const MAX_EXTRA_RUNS: usize = 4 * CYCLE_LAYERS;
pub const DEFAULT_MAX_BLOCK: usize = 512;
pub const MAX_BLOCK: usize = 512;
pub const SLOT_TOKENS: usize = 32_768;
pub const MAX_SLOT_TOKENS: usize = 1_048_576;
pub const BASE_MAX_SLOT_TOKENS: usize = 524_288;
pub const BASE_PAD_TOKEN: u32 = 199_998;
pub const WINDOW: usize = 1024;
/// Routed experts in each layer, and the width of one expert (`n_routed_experts`, `intermediate_size`).
pub const EXPERTS: usize = NUM_EXPERTS;
pub const INTERMEDIATE: usize = 1152;
/// The rows of the ring of a sliding state: the window and the longest block, rounded up to a chunk of the attention.
/// The projection writes a new row over the row that is one ring older, so the ring has no spill.
pub const RING_ROWS: usize = sliding_ring_rows(WINDOW, MAX_BLOCK);
/// The rows of a plane of a sliding state: the ring of `RING_ROWS` and a spare chunk, so that the rows of a block that
/// a rewind takes back (`rewind::MAX_REWIND`) overwrite no row of the exported `RING_ROWS`. A
/// chunk of the attention never crosses the end of a ring, so the spare is a whole chunk of 256 rows: 1,792 rows.
pub const RING_ALLOC: usize = sliding_ring_rows(WINDOW, MAX_BLOCK + 8);
/// The rows of the ring of each conv stream of a run. The raw row of position `p` lives in row `p % CONV_RING`
/// (`rewind::conv_ring_row`), so a rewind needs no save of the conv state.
pub const CONV_RING: usize = nagaya_mk_cuda::protocol::CONV_RING;
/// The format of the cache when the config names none. An f32 cache is the oracle form (`CacheFormat`).
pub const DEFAULT_CACHE: CacheFormat = CacheFormat::F32;
pub const MAX_QUANTUM_MS: u32 = 5_000;
/// The most segments of a pass: a block of one segment, or a batch of up to 8 decode rows (`pass::batch::MAX_BATCH_ROWS`),
/// one on each slot. A config of fewer rows than 8 caps the batch at `max_block`.
pub const MAX_SEGMENTS: u32 = 8;
pub const MAX_LOGIT_ROWS: usize = 16;
pub const LATENT_TOKEN: u32 = 199_999;

/// Staging host buffer size (64 MiB).
const STAGING_BYTES: usize = 64 << 20;

/// Fixed block activation buffers for `max_block` tokens (conservative upper bound matching Inkling 2).
const BLOCK_WORK_FLOATS_PER_TOKEN: usize = 64 * 1024;

/// Full-attention layers (layers 5, 11, 17, 23).
pub fn is_full(layer: usize) -> bool {
    layer % 6 == 5
}

/// Layer index for state `s` (layers 0..24, then cycle reserve entries).
pub fn state_layer(s: usize) -> usize {
    match s.checked_sub(LAYERS) {
        None => s,
        Some(i) => CYCLE_START + i % CYCLE_LAYERS,
    }
}

fn state_name(s: usize) -> String {
    match s.checked_sub(LAYERS) {
        None => format!("{s:02}"),
        Some(i) => format!("x{i:02}"),
    }
}

/// Rows allocated per key or value plane of state `s` in a slot of `seq` positions: a full state holds each position,
/// rounded up to a chunk of the attention, and a sliding state holds its ring.
pub fn plane_rows(seq: usize, s: usize) -> usize {
    if is_full(state_layer(s)) {
        seq.next_multiple_of(ATTN_CHUNK_KEYS)
    } else {
        RING_ALLOC
    }
}

/// Round an allocation size up to a multiple of 64 bytes (minimum 64).
pub fn rounded(bytes: usize) -> usize {
    bytes.max(64).next_multiple_of(64)
}

/// Device bytes of one slot of `seq` positions with a reserve of `extra` runs, for a cache in `format`. A conv state
/// is always f32.
pub fn slot_bytes(seq: usize, extra: usize, format: CacheFormat) -> u64 {
    (0..LAYERS + extra)
        .map(|s| (rounded(plane_bytes(plane_rows(seq, s), format) * 2) + rounded(CONV_RING * CONV_ROW * 4)) as u64)
        .sum()
}

/// The bytes of the scratch of the attention for slots of `max_seq` positions and blocks of `max_block` rows.
///
/// A block of at most `ATTN_SPLIT_ROWS` rows runs in the split mode: each chunk of keys writes a partial of 16 rows of
/// `ATTN_PARTIAL_ROW_FLOATS` floats for each (KV head, tile), and one counter for each group. The bound is the block of
/// the most rows in the split mode, at the end of a full run of `max_seq` positions. A larger block runs in the whole
/// mode, and it needs no scratch (`AttnShape::scratch_floats`).
pub fn attn_scratch_bytes(max_seq: usize, max_block: usize) -> u64 {
    let rows = max_block.min(ATTN_SPLIT_ROWS).min(max_seq);
    if rows == 0 {
        return 0;
    }
    let plane = max_seq.next_multiple_of(ATTN_CHUNK_KEYS);
    let floats = |pos0: usize| {
        AttnShape::new(rows, pos0, 0, plane, CacheFormat::F32)
            .expect("a block of the split mode fits a full run of the longest slot")
            .scratch_floats()
    };
    // A block of 2 or more rows has chunks of 256 keys, so its last position has the most chunks. A decode row of a
    // full run widens its chunk by 256 keys every `DECODE_MAX_CHUNKS` chunks, so its count of chunks is a sawtooth in
    // the position: the most (`DECODE_MAX_CHUNKS`) is at the top of the first band, and the last position of a longer
    // slot can have fewer. A sliding row has at most the chunks of a full row at the same position.
    let band_top = (DECODE_MAX_CHUNKS * ATTN_CHUNK_KEYS).min(max_seq) - 1;
    let most = if rows == 1 {
        floats(max_seq - 1).max(floats(band_top))
    } else {
        floats(max_seq - rows)
    };
    (most as u64).saturating_mul(4)
}

/// The bytes of the region of the attention in the scratch of a pass of up to `max_rows` rows in slots of up to
/// `max_seq` positions: the scratch of a block, then one region of a task of 1 row for each row of a batch or of a
/// verify block (at most `MAX_BATCH_ROWS`), each 256-byte aligned. `pass::layout::ScratchLayout` and the `work` of the
/// limits both take it, so the memory that the limits declare is the memory that the pass takes.
///
/// The parts do not overlap. A block of 2 to 16 rows writes partials from the start of the region, and a task of 1 row
/// keeps its merge counters at the start of its own region. The counters start at 0, and only their merger sets them
/// back, so a partial that a block left in them would stop the merge of the row (found 2026-11-30, gb10-b2).
pub fn attn_region_bytes(max_seq: usize, max_rows: usize) -> u64 {
    let align = crate::pass::layout::ALIGN as u64;
    let batch_rows = max_rows.min(crate::pass::batch::MAX_BATCH_ROWS) as u64;
    let row = attn_scratch_bytes(max_seq, 1).next_multiple_of(align);
    attn_scratch_bytes(max_seq, max_rows).next_multiple_of(align) + batch_rows * row
}

/// Supported Inkling 2 model variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Mini,
    Research,
}

impl Model {
    /// Validate `config.json` and return the model variant.
    pub fn parse(text: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("config.json is not valid JSON: {e}"))?;
        if root["architectures"][0] != "Inkling2LoopForConditionalGeneration" {
            return Err(format!(
                "config.json has architectures {}; this engine runs Inkling2LoopForConditionalGeneration",
                root["architectures"]
            ));
        }
        let tc = &root["text_config"];
        let check_u64 = |name: &str, got: &serde_json::Value, want: usize| -> Result<(), String> {
            if got.as_u64() == Some(want as u64) {
                Ok(())
            } else {
                Err(format!(
                    "config.json has {name} {got}, expected {want}. The folder holds another model: use Inkling-2-Mini \
                     or the variable-loop research model"
                ))
            }
        };
        check_u64("text_config.hidden_size", &tc["hidden_size"], HIDDEN)?;
        check_u64("text_config.num_hidden_layers", &tc["num_hidden_layers"], LAYERS)?;
        check_u64("text_config.num_attention_heads", &tc["num_attention_heads"], HEADS)?;
        check_u64("text_config.num_key_value_heads", &tc["num_key_value_heads"], KV_HEADS)?;
        check_u64("text_config.head_dim", &tc["head_dim"], HEAD_DIM)?;
        check_u64("text_config.vocab_size", &tc["vocab_size"], VOCAB)?;
        check_u64("text_config.unpadded_vocab_size", &tc["unpadded_vocab_size"], LOGITS)?;
        let max_len = &tc["model_max_length"];
        if max_len.as_u64() != Some(BASE_MAX_SLOT_TOKENS as u64) && max_len.as_u64() != Some(MAX_SLOT_TOKENS as u64) {
            return Err(format!(
                "config.json has text_config.model_max_length {max_len}, expected {BASE_MAX_SLOT_TOKENS} or \
                 {MAX_SLOT_TOKENS}. The folder holds another model: use Inkling-2-Mini, Inkling-2-Mini-Base, or the \
                 variable-loop research model"
            ));
        }
        // The slot plan reads the window and the taps of the convolution. The ops read the experts.
        check_u64("text_config.sliding_window_size", &tc["sliding_window_size"], WINDOW)?;
        check_u64("text_config.sconv_kernel_size", &tc["sconv_kernel_size"], CONV_TAPS)?;
        check_u64("text_config.n_routed_experts", &tc["n_routed_experts"], EXPERTS)?;
        check_u64("text_config.intermediate_size", &tc["intermediate_size"], INTERMEDIATE)?;
        // The slot plan holds a full state for each layer that is not local.
        let local: Vec<u64> = (0..LAYERS).filter(|&l| !is_full(l)).map(|l| l as u64).collect();
        let got_local: Option<Vec<u64>> = tc["local_layer_ids"]
            .as_array()
            .and_then(|ids| ids.iter().map(serde_json::Value::as_u64).collect());
        if got_local.as_ref() != Some(&local) {
            return Err(format!(
                "config.json has text_config.local_layer_ids {}, expected {local:?}. The folder holds another model: \
                 use Inkling-2-Mini or the variable-loop research model",
                tc["local_layer_ids"]
            ));
        }
        check_u64(
            "text_config.loop_config.core_start",
            &tc["loop_config"]["core_start"],
            CYCLE_START,
        )?;
        check_u64(
            "text_config.loop_config.core_end",
            &tc["loop_config"]["core_end"],
            CYCLE_END,
        )?;
        check_u64(
            "text_config.loop_config.num_passes",
            &tc["loop_config"]["num_passes"],
            DEFAULT_CYCLES,
        )?;

        match tc["loop_config"]["is_varloop"].as_bool() {
            Some(false) => Ok(Self::Mini),
            Some(true) => Ok(Self::Research),
            None => Err(format!(
                "config.json has text_config.loop_config.is_varloop {}, expected true or false",
                tc["loop_config"]["is_varloop"]
            )),
        }
    }

    /// Read and validate `config.json` from `dir`.
    pub fn read(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Read `text_config.model_max_length` from `config.json` in `dir`, after validating the model.
    pub fn max_length(dir: &Path) -> Result<usize, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("`{}` is not valid JSON: {e}", path.display()))?;
        root["text_config"]["model_max_length"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("`{}` has no text_config.model_max_length", path.display()))
    }

    /// Model name in engine identity.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mini => "inkling2-mini",
            Self::Research => "inkling2-varloop",
        }
    }
}

/// The name of a cache format in the config and in the identity: `f32`, `bf16` or `e4m3`.
pub fn cache_name(format: CacheFormat) -> &'static str {
    match format {
        CacheFormat::F32 => "f32",
        CacheFormat::Bf16 => "bf16",
        CacheFormat::E4m3 => "e4m3",
    }
}

/// The cache format that `name` names.
pub fn parse_cache(name: &str) -> Result<CacheFormat, String> {
    [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3]
        .into_iter()
        .find(|&format| cache_name(format) == name)
        .ok_or_else(|| format!("cache is `{name}`; it must be `f32`, `bf16` or `e4m3`"))
}

/// The default dense weight format: `bf16`.
pub const DEFAULT_DENSE: nagaya_mk_cuda::repack::DenseFormat = nagaya_mk_cuda::repack::DenseFormat::Bf16;

/// The name of a dense weight format in the config and in the identity: `bf16` or `mxfp8`.
pub fn dense_name(format: nagaya_mk_cuda::repack::DenseFormat) -> &'static str {
    match format {
        nagaya_mk_cuda::repack::DenseFormat::Bf16 => "bf16",
        nagaya_mk_cuda::repack::DenseFormat::Mxfp8 => "mxfp8",
    }
}

/// The dense weight format that `name` names.
pub fn parse_dense(name: &str) -> Result<nagaya_mk_cuda::repack::DenseFormat, String> {
    use nagaya_mk_cuda::repack::DenseFormat;
    [DenseFormat::Bf16, DenseFormat::Mxfp8]
        .into_iter()
        .find(|&format| dense_name(format) == name)
        .ok_or_else(|| format!("dense is `{name}`; it must be `bf16` or `mxfp8`"))
}

/// Configuration for one `mk-inkling2-sm121` engine instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub model_dir: PathBuf,
    pub slots: Vec<usize>,
    pub max_block: usize,
    pub extra_runs: usize,
    /// The format of the values in the cache. It defines the reference bits, and it selects the cubin.
    pub cache: CacheFormat,
    /// The format of the dense weights (`J`, `wo`, `head`). Defaults to `Bf16`.
    pub dense: nagaya_mk_cuda::repack::DenseFormat,
    /// Export the taps of the draft head: the pass copies 4 feature rows for each position at 3 cycles, and the plan counts
    /// their region in the `work` term (`tap_bytes`). It moves no bit of a row, so it is not in the identity.
    /// Decided 2026-11-30: these rows are internal to the engine, not ABI lab taps (`Limits.taps` stays empty;
    /// docs/engine-abi.md, "The features of a drafter are not taps"), because the engine reads them itself per block row.
    pub taps: bool,
    /// The folder of the DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`, the engine key `drafter`; DFlash2 design
    /// 6.4). With it the engine loads the drafter, turns the taps on, declares `drafts` (`draft_limits`), and the plan
    /// gains the term `drafter` (`drafter_bytes`). It moves no bit of a row, so it is not in the identity numbers; the
    /// identity's `build` names it (`identity_build`; design 6.2).
    pub drafter: Option<PathBuf>,
    /// Optional family mode override (`chat` or `base`). When `None`, auto-detected from `chat_template.jinja`.
    pub mode: Option<nagaya_family_inkling2::Mode>,
    /// Optional custom Jinja chat/prompt template file. When set without `mode`, defaults to `Mode::Base`.
    pub template: Option<PathBuf>,
}

/// The most drafts of one call of `draft`: the drafter's block of 8 rows is the anchor and 7 masks (DFlash2 design
/// 4.1). A verify pass of `DRAFT_MAX_K + 1` rows is the largest block in decode order (`Pass::run_verify`).
pub const DRAFT_MAX_K: u32 = 7;

/// The cost of a verify pass of 1 to 8 rows in decode order (`Segment::decode_rows`), every logit row read, in steps of
/// 1 row of the same engine (taps on). **Measured** 2026-12-01 (stage f, `tests/cuda_verify_cost.rs`, the `e4m3` cache,
/// `bf16` dense weights, 3 cycles, PG-19 text, medians of 9 calls through `Engine::pass` with the readback) at 4K
/// positions, the depth class of the gate's 4K runs (whose texts reach under 1,400 positions; `docs/gb10-research.md`
/// D1b). At depth a row costs more, since each row of a
/// decode-order pass reads the keys again: 2.46 at 8 rows at 32K and 3.57 at 128K. The job takes one table, so `K` is
/// a little too long at depth.
pub const DRAFT_BLOCK_COST: [f32; 8] = [1.0, 1.294, 1.464, 1.640, 1.820, 1.929, 2.027, 2.159];

/// The cost of one call of `draft`, in steps of 1 row of the same engine. **Measured** 2026-12-01 (stage f,
/// `tests/cuda_verify_cost.rs`, as `DRAFT_BLOCK_COST`): 10.2 ms with a fused commit of the rows of the last verify pass
/// (1 to 8), 0.353 steps of 28.85 ms at 4K. The drafter's time is flat with depth (10.2 to 10.3 ms to 128K), so it
/// falls to 0.31 steps at 32K and 0.25 at 128K. Stage c3 read 0.330 against the step of a `Pass` with no engine around it.
pub const DRAFT_COST: f32 = 0.353;

/// The drafts of the engine with a drafter (engine-abi "Drafts"; DFlash2 design 6.1): 7 a call, at 3 cycles (the taps
/// are visits 5, 23 and 41 of a 3-pass model), and each row of a verify pass with the bits of its decode step
/// (`rows_exact`; decided 2026-11-30, gates `tests/cuda_pass_verify.rs` and `tests/cuda_engine_drafts.rs`).
pub fn draft_limits() -> DraftLimits {
    DraftLimits {
        max_k: DRAFT_MAX_K,
        cycles: vec![TAP_CYCLES as u8],
        block_cost: DRAFT_BLOCK_COST.to_vec(),
        draft_cost: DRAFT_COST,
        rows_exact: true,
    }
}

/// The bytes of the region of the taps for blocks of `max_rows` rows: 4 planes of rows of `f32`, then the row factors of
/// the output row.
pub const fn tap_bytes(max_rows: usize) -> usize {
    4 * max_rows * HIDDEN * 4 + max_rows * 4
}

/// The byte offset of the tap `plane` (0 to 2: the visits of `TAP_VISITS`; 3: the output row `F`) in the region. A plane
/// holds `max_rows` rows, so an offset does not depend on the rows of a call.
pub const fn tap_plane_offset(plane: usize, max_rows: usize) -> usize {
    plane * max_rows * HIDDEN * 4
}

/// The byte offset of the row factors of the output row, after the 4 planes.
pub const fn tap_rf_offset(max_rows: usize) -> usize {
    tap_plane_offset(4, max_rows)
}

/// The runs whose input row is a tap at 3 cycles: the visits 5, 23 and 41 of the model (the inputs of the layers 5, 11
/// and 17 of the passes 0, 1 and 2). The tap is the working row that the run before it wrote.
pub const TAP_VISITS: [usize; 3] = [5, 23, 41];

/// The cycles that the taps serve: the visits above are those of a model that runs 3 passes.
pub const TAP_CYCLES: usize = 3;

/// What the last call of a pass was, for a read of its taps: its rows, its cycles, and whether the taps were on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapCall {
    pub rows: usize,
    pub cycles: usize,
    pub taps_on: bool,
}

/// Check a read of the taps of `rows` rows against the last call (`None`: no call yet, or the last call failed). The
/// region holds what the last exporting call wrote, so any other read would return stale or unwritten rows.
pub fn check_tap_read(last: Option<TapCall>, rows: usize) -> Result<(), String> {
    let Some(call) = last else {
        return Err(
            "no call exported taps: the pass has run no call since the open, or the last call failed. Run a \
                    call at 3 cycles with the taps on, then read its rows"
                .to_owned(),
        );
    };
    if !call.taps_on {
        return Err(
            "the last call ran with the taps off, so the region holds no rows of it. Turn them on with \
                    Pass::use_taps(true) and run the call again"
                .to_owned(),
        );
    }
    if call.cycles != TAP_CYCLES {
        return Err(format!(
            "the last call ran {} cycles, and the taps are written only at {TAP_CYCLES}. Run the call at {TAP_CYCLES} \
             cycles",
            call.cycles
        ));
    }
    if call.rows != rows {
        return Err(format!(
            "the last call exported {} rows, and the read names {rows}. Read the rows of the last call",
            call.rows
        ));
    }
    Ok(())
}

impl Config {
    /// True when the pass exports its taps: the key `taps`, or a drafter, which reads them.
    pub fn taps_on(&self) -> bool {
        self.taps || self.drafter.is_some()
    }

    /// Validate all config values.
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
        if let Some(seq) = self.slots.iter().find(|&&seq| seq == 0 || seq > MAX_SLOT_TOKENS) {
            return Err(format!(
                "a slot of {seq} positions is outside 1 to {MAX_SLOT_TOKENS}, the positions of the model"
            ));
        }
        if !matches!(self.extra_runs, 24 | 36 | 48) {
            return Err(format!(
                "extra_runs is {}; it must be 24, 36 or 48 (for 3, 4 or 5 cycles)",
                self.extra_runs
            ));
        }
        if self.drafter.is_some() {
            let rows = DRAFT_MAX_K as usize + 1;
            if self.max_block < rows {
                return Err(format!(
                    "max_block is {}; with a drafter it must be at least {rows}, a verify pass of the anchor and \
                     {DRAFT_MAX_K} drafts",
                    self.max_block
                ));
            }
            if self.dense != nagaya_mk_cuda::repack::DenseFormat::Bf16 {
                return Err(
                    "the drafter runs with bf16 dense weights only (its cubin reads bf16 items); set `dense` to bf16, \
                     or remove `drafter`"
                        .to_owned(),
                );
            }
        }
        Ok(())
    }

    /// Sorted slot lengths, shortest first.
    pub fn seqs(&self) -> Vec<usize> {
        let mut seqs = self.slots.clone();
        seqs.sort_unstable();
        seqs
    }

    /// Longest slot in the config.
    pub fn max_seq(&self) -> usize {
        self.slots.iter().copied().max().unwrap_or(0)
    }

    /// Total KV and conv bytes across all configured slots, in the cache format of the config.
    pub fn slots_bytes(&self) -> u64 {
        self.slots
            .iter()
            .map(|&seq| slot_bytes(seq, self.extra_runs, self.cache))
            .sum()
    }
}

/// The dtype of a key part and a value part: the dtype of the cache format. A snapshot holds the stored bits, so a read
/// of an e4m3 cache gives e4m3 bytes. Proposed.
pub fn part_dtype(format: CacheFormat) -> Dtype {
    match format {
        CacheFormat::F32 => Dtype::F32,
        CacheFormat::Bf16 => Dtype::BF16,
        CacheFormat::E4m3 => Dtype::F8E4M3,
    }
}

/// State parts declared in `Limits::parts` (matches `docs/engine-abi.md` "Inkling 2"), for a cache in `format`. The
/// conv part is `f32` in each format.
pub fn parts(extra: usize, format: CacheFormat) -> Vec<PartLimits> {
    let mut out = Vec::with_capacity((LAYERS + extra) * 3 + 1);
    for s in 0..LAYERS + extra {
        let name = state_name(s);
        let row_kind = if is_full(state_layer(s)) {
            PartKind::Cells
        } else {
            PartKind::Ring
        };
        out.push(PartLimits {
            name: format!("k.{name}"),
            kind: row_kind,
            dtype: part_dtype(format),
            shape: vec![KV_HEADS as u64, HEAD_DIM as u64],
            block_format: None,
            stage: 0,
        });
        out.push(PartLimits {
            name: format!("v.{name}"),
            kind: row_kind,
            dtype: part_dtype(format),
            shape: vec![KV_HEADS as u64, HEAD_DIM as u64],
            block_format: None,
            stage: 0,
        });
        out.push(PartLimits {
            name: format!("conv.{name}"),
            kind: PartKind::Fixed,
            dtype: Dtype::F32,
            shape: vec![CONV_ROWS as u64, CONV_ROW as u64],
            block_format: None,
            stage: 0,
        });
    }
    out.push(PartLimits {
        name: "cycles".to_owned(),
        kind: PartKind::Fixed,
        dtype: Dtype::U32,
        shape: vec![1],
        block_format: None,
        stage: 0,
    });
    out
}

fn slot_limits(seqs: &[usize], extra: usize, format: CacheFormat) -> Vec<SlotLimit> {
    let mut by_seq: BTreeMap<usize, u32> = BTreeMap::new();
    for &seq in seqs {
        *by_seq.entry(seq).or_insert(0) += 1;
    }
    by_seq
        .into_iter()
        .map(|(seq, count)| SlotLimit {
            count,
            tokens: seq as u64,
            bytes: slot_bytes(seq, extra, format),
        })
        .collect()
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

/// Sum the weight bytes of `model.llm.*` from the safetensors header, and verify the NVFP4 and MXFP8 expert tensors.
/// The tensors of the tower of images, `model.visual.*`, are not loaded yet, so they have no
/// term.
fn sum_checkpoint_weights(tensors: &BTreeMap<String, TensorMeta>) -> Result<u64, String> {
    let mut llm_bytes: u64 = 0;
    for (name, meta) in tensors {
        if name.starts_with("model.llm.") {
            llm_bytes = llm_bytes.saturating_add(rounded(meta.nbytes as usize) as u64);
        }
    }
    // Verify NVFP4 expert tensors in layers 0..20 and MXFP8 in layers 20..24 exist with expected dtypes.
    for layer in 0..LAYERS {
        let want_dtype = if layer < NVFP4_LAYERS { "U8" } else { "F8_E4M3" };
        for suffix in ["w13_weight", "w2_weight"] {
            let key = format!("model.llm.layers.{layer}.mlp.experts.{suffix}");
            let meta = tensors
                .get(&key)
                .ok_or_else(|| format!("checkpoint is missing required expert tensor `{key}`"))?;
            if meta.dtype != want_dtype {
                return Err(format!(
                    "tensor `{key}` has dtype `{}`, expected `{want_dtype}`",
                    meta.dtype
                ));
            }
        }
    }
    if llm_bytes == 0 {
        return Err("checkpoint has no `model.llm.` tensors".to_owned());
    }
    Ok(llm_bytes)
}

/// The counts of cycles that a config runs: 1 to `1 + extra_runs / 12`, and 3 by default.
pub fn cycles_limit(extra_runs: usize) -> CyclesLimit {
    CyclesLimit {
        min: 1,
        max: (1 + extra_runs / CYCLE_LAYERS) as u8,
        default: DEFAULT_CYCLES as u8,
        start: CYCLE_START as u32,
        end: CYCLE_END as u32,
    }
}

/// The device bytes of the drafter of `config` (the plan's `drafter` term), or `None` with no drafter: its weights,
/// a context ring for each slot, and its work for blocks of `max_block` rows (`drafter::memory`).
pub fn drafter_bytes(config: &Config) -> Option<crate::drafter::memory::DrafterBytes> {
    config
        .drafter
        .as_ref()
        .map(|_| crate::drafter::memory::DrafterBytes::of(config.slots.len(), config.max_block))
}

/// Build `Limits` from `config` and measured weight byte sizes.
pub fn limits(config: &Config, llm_weights: u64) -> Limits {
    let ring_bytes = (NUM_SCOREBOARD_EVENTS * 4 + RING_DEV_BYTES) as u64;
    let block_work = (config.max_block * BLOCK_WORK_FLOATS_PER_TOKEN * 4) as u64;
    let taps = if config.taps_on() {
        tap_bytes(config.max_block) as u64
    } else {
        0
    };
    let work = block_work + attn_region_bytes(config.max_seq(), config.max_block) + ring_bytes + taps;
    let drafter = drafter_bytes(config);
    // The drafter's ring keeps a pinned host copy of its descriptors, as the trunk's ring does.
    let pinned = (RING_DEV_BYTES + 256 * 24 + STAGING_BYTES) as u64
        + drafter.map_or(0, |_| crate::drafter::memory::PINNED_BYTES);
    let mut capabilities = vec![
        Capability::Parts,
        Capability::Slots,
        Capability::Coverage,
        Capability::Close,
        Capability::Cycles,
    ];
    let drafts = config.drafter.is_some().then(draft_limits);
    if drafts.is_some() {
        capabilities.push(Capability::Drafts);
    }
    Limits {
        capabilities,
        parts: parts(config.extra_runs, config.cache),
        inputs: Inputs::Tokens,
        devices: vec![0],
        stages: Vec::new(),
        max_segments: MAX_SEGMENTS.min(config.max_block as u32),
        max_pass_inputs: config.max_block as u32,
        max_logit_rows: MAX_LOGIT_ROWS as u32,
        slots: slot_limits(&config.seqs(), config.extra_runs, config.cache),
        max_quantum_ms: MAX_QUANTUM_MS,
        // A block at depth is a long pass (`bound`). The tower of images adds no stage here until step 13.
        max_long_quantum_ms: Some(
            std::num::NonZeroU32::new(crate::bound::MAX_LONG_QUANTUM_MS).expect("the ceiling is not 0"),
        ),
        memory: MemoryLimits {
            mandatory: [
                term("weights", Tier::Device(0), llm_weights),
                term("kv", Tier::Device(0), config.slots_bytes()),
                term("work", Tier::Device(0), work),
                term("pinned", Tier::Host, pinned),
            ]
            .into_iter()
            // The drafter's weights, its context rings and its work (DFlash2 design 6.3), in one term.
            .chain(drafter.map(|d| term("drafter", Tier::Device(0), d.total())))
            .collect(),
            elastic: Vec::new(),
        },
        chain: ChainLimits {
            max_depth: 0,
            delta_fraction: 0.0,
        },
        segments_exact: false,
        determinism: Determinism::Always,
        bit_dependence: Vec::new(),
        taps: Vec::new(),
        checkpoint_grain: None,
        residual_row_bytes: 0,
        control: None,
        // The rows of a batch keep the bits of their pass alone (`tests/cuda_pass_batch.rs`; engine-abi, the GB10
        // binding, "A batch of decode rows").
        feed: Some(FeedRule {
            block: config.max_block as u64,
            decode_rows_alone: true,
        }),
        layer_loops: None,
        cycles: Some(cycles_limit(config.extra_runs)),
        drafts,
    }
}

/// The bit settings of the identity (D11 rule 3). The block, cache format, and dense format define the reference bits.
pub fn bit_settings(config: &Config) -> Vec<BitSetting> {
    let mut settings = vec![
        BitSetting {
            name: "feed.block".to_owned(),
            value: config.max_block.to_string(),
            class: BitClass::ReferenceDefining,
        },
        BitSetting {
            name: "cache".to_owned(),
            value: cache_name(config.cache).to_owned(),
            class: BitClass::ReferenceDefining,
        },
    ];
    if config.dense != nagaya_mk_cuda::repack::DenseFormat::Bf16 {
        settings.push(BitSetting {
            name: "dense".to_owned(),
            value: dense_name(config.dense).to_owned(),
            class: BitClass::ReferenceDefining,
        });
    }
    settings
}

/// Plan `Limits` from `config.model_dir` without reading weight bytes (spec 2.4).
pub fn plan(config: &Config) -> Result<Limits, String> {
    config.check()?;
    // The drafter's config.json and the header of its weights (DFlash2 design 6.4), before the trunk's files.
    if let Some(dir) = &config.drafter {
        crate::drafter::config::check_folder(dir)?;
    }
    let max_len = Model::max_length(&config.model_dir)?;
    if config.max_seq() > max_len {
        return Err(format!(
            "slot length {} exceeds text_config.model_max_length ({max_len}) of `{}`",
            config.max_seq(),
            config.model_dir.display()
        ));
    }
    let gen_path = config.model_dir.join("generation_config.json");
    let gen_text =
        std::fs::read_to_string(&gen_path).map_err(|e| format!("cannot read `{}`: {e}", gen_path.display()))?;
    let gen_val: serde_json::Value =
        serde_json::from_str(&gen_text).map_err(|e| format!("`{}` is not valid JSON: {e}", gen_path.display()))?;
    let pad = gen_val["pad_token_id"].as_u64();
    if pad != Some(u64::from(BASE_PAD_TOKEN)) && pad != Some(u64::from(LATENT_TOKEN)) {
        return Err(format!(
            "`{}` has pad_token_id {}, expected {BASE_PAD_TOKEN} or {LATENT_TOKEN}",
            gen_path.display(),
            gen_val["pad_token_id"]
        ));
    }
    let header = SafeTensorsHeader::read(&config.model_dir.join(WEIGHTS_FILE))?;
    let llm_weights = sum_checkpoint_weights(&header.tensors)?;
    let lim = limits(config, llm_weights);
    lim.check().map_err(|e| format!("planned limits are invalid: {e}"))?;
    Ok(lim)
}

/// The `build` facts of the identity (spec 12.1): what runs that moves no bit of an output. With a drafter they name it:
/// `drafter_digest`, the digest of its folder (`identity::drafter_digest`), `drafter_k_slices`, the K slice of each K
/// of the drafter's matmuls (`K:slice`, a part of the order of their sums), `drafter_attn_chunk`, the keys of a chunk
/// of its attention, and with the feature `cuda` `drafter_cubin_blake3`, the BLAKE3 of the drafter cubin (design 6.2). A drafter changes no bit of a row (`rows_exact`; DFlash2
/// design 6.2), so it stays out of `numbers` and of the identity digest, and a change of the drafter keeps the store.
/// With no drafter the map is empty.
pub fn identity_build(drafter_digest: Option<&str>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(digest) = drafter_digest {
        map.insert("drafter_digest".to_owned(), digest.to_owned());
        let slices: Vec<String> = [
            HIDDEN,
            crate::drafter::config::HEADS * HEAD_DIM,
            crate::drafter::config::INTERMEDIATE,
        ]
        .iter()
        .map(|&k| {
            let kt = nagaya_mk_cuda::repack::k_slice(k).expect("each K of the drafter has a slice (drafter c1)");
            format!("{k}:{kt}")
        })
        .collect();
        map.insert("drafter_k_slices".to_owned(), slices.join(","));
        map.insert("drafter_attn_chunk".to_owned(), ATTN_CHUNK_KEYS.to_string());
        #[cfg(feature = "cuda")]
        map.insert(
            "drafter_cubin_blake3".to_owned(),
            blake3::hash(nagaya_mk_cuda::INKLING2_DRAFTER_CUBIN)
                .to_hex()
                .to_string(),
        );
    }
    map
}

/// Identity `numbers` map for `mk-inkling2-sm121` (spec 12.1).
pub fn identity_numbers(config: &Config) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("quant".to_owned(), QUANT_MODE.to_owned());
    map.insert("max_block".to_owned(), config.max_block.to_string());
    map.insert("ring_rows".to_owned(), RING_ROWS.to_string());
    map.insert(
        "attn_decode_chunks".to_owned(),
        nagaya_mk_cuda::attn::DECODE_MAX_CHUNKS.to_string(),
    );
    // The layout of the device state that a rewind needs: the conv ring and the rows of a sliding plane. The parts that
    // a snapshot holds do not change (`STATE_LAYOUT`), and the kernels that use the conv ring change `cubin_blake3`.
    map.insert("conv_ring".to_owned(), CONV_RING.to_string());
    map.insert("ring_alloc".to_owned(), RING_ALLOC.to_string());
    map.insert("cache".to_owned(), cache_name(config.cache).to_owned());
    if config.dense != nagaya_mk_cuda::repack::DenseFormat::Bf16 {
        map.insert("dense".to_owned(), dense_name(config.dense).to_owned());
    }
    map.insert("cycles".to_owned(), DEFAULT_CYCLES.to_string());
    map.insert("extra_runs".to_owned(), config.extra_runs.to_string());
    map.insert("state".to_owned(), STATE_LAYOUT.to_string());
    #[cfg(feature = "cuda")]
    {
        map.insert("nvcc".to_owned(), nagaya_mk_cuda::NVCC_VERSION.to_owned());
        map.insert(
            "cubin_blake3".to_owned(),
            blake3::hash(config.cache.cubin_for(config.dense)).to_hex().to_string(),
        );
        map.insert(
            "block_cubin_blake3".to_owned(),
            blake3::hash(config.cache.block_cubin_for(config.dense))
                .to_hex()
                .to_string(),
        );
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_check_refuses_bad_block_slots_and_extra_runs() {
        let base = Config {
            model_dir: PathBuf::from("unused"),
            slots: vec![SLOT_TOKENS],
            max_block: DEFAULT_MAX_BLOCK,
            extra_runs: DEFAULT_EXTRA_RUNS,
            taps: false,
            drafter: None,
            cache: DEFAULT_CACHE,
            dense: nagaya_mk_cuda::repack::DenseFormat::Bf16,
            mode: None,
            template: None,
        };
        assert!(base.check().is_ok());
        assert!(
            Config {
                max_block: 0,
                ..base.clone()
            }
            .check()
            .is_err()
        );
        assert!(
            Config {
                max_block: 513,
                ..base.clone()
            }
            .check()
            .is_err()
        );
        assert!(
            Config {
                slots: vec![],
                ..base.clone()
            }
            .check()
            .is_err()
        );
        assert!(
            Config {
                slots: vec![0],
                ..base.clone()
            }
            .check()
            .is_err()
        );
        assert!(
            Config {
                slots: vec![MAX_SLOT_TOKENS + 1],
                ..base.clone()
            }
            .check()
            .is_err()
        );
        assert!(
            Config {
                extra_runs: 12,
                taps: false,
                drafter: None,
                ..base.clone()
            }
            .check()
            .is_err()
        );
        assert!(
            Config {
                extra_runs: 36,
                taps: false,
                drafter: None,
                ..base.clone()
            }
            .check()
            .is_ok()
        );
        assert!(Config { extra_runs: 48, ..base }.check().is_ok());
    }

    /// The bytes of the conv rings of one state on the device: 16 rows of 6,656 `f32` values.
    const CONV_BYTES: u64 = 16 * 6_656 * 4;
    /// The bytes of the two planes of a sliding state: 1,792 rows of 1,024 values, for the keys and the values.
    const SLIDING_F32: u64 = 2 * 1_792 * 1_024 * 4;
    const SLIDING_E4M3: u64 = 2 * 1_792 * 1_024;

    #[test]
    fn the_state_plan_holds_eight_full_and_forty_sliding_states() {
        // 24 layers and 24 extra runs: 48 states. Layers 5 and 23 are full once. Layers 11 and 17 are full in each
        // of 3 cycles: once in the layers, and twice in the extra runs.
        let full: Vec<usize> = (0..LAYERS + 24).filter(|&s| is_full(state_layer(s))).collect();
        assert_eq!(full, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        let layers: Vec<usize> = full.iter().map(|&s| state_layer(s)).collect();
        assert_eq!(layers, vec![5, 11, 17, 23, 11, 17, 11, 17]);
        assert_eq!((LAYERS + 24) - full.len(), 40);
        // The local layers are the 20 that the config lists.
        let local: Vec<usize> = (0..LAYERS).filter(|&l| !is_full(l)).collect();
        assert_eq!(
            local,
            vec![0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]
        );
        // One row of a key plane holds 8 heads of 128 `f32` values.
        assert_eq!(KV_ROW, 1_024);
        assert_eq!(plane_rows(409_600, 5), 409_600);
        assert_eq!(
            plane_rows(409_600, 0),
            1_792,
            "a ring of the window, a block of 512 and a rewind of 8, in whole chunks of 256"
        );
        assert_eq!(plane_rows(409_600, 24), 1_792, "state 24 is layer 6, a sliding layer");
        assert_eq!(plane_rows(1_000, 5), 1_024, "a full state rounds up to a chunk of 256");
        assert_eq!(plane_rows(409_600, 29), 409_600, "state 29 is layer 11, a full layer");
    }

    #[test]
    fn slot_bytes_are_exact_for_each_length_and_format() {
        // Each full state holds two planes of `seq` rows of 1,024 values, and each sliding state two planes of 1,792
        // rows. A value is 4 bytes in an f32 cache and 1 byte in an e4m3 cache. Rows are 64-byte multiples.
        let formula =
            |seq: u64, per_value: u64, sliding: u64| 8 * (2 * seq * 1_024 * per_value) + 40 * sliding + 48 * CONV_BYTES;
        assert_eq!(SLIDING_F32, 14_680_064);
        assert_eq!(SLIDING_E4M3, 3_670_016);
        assert_eq!(CONV_BYTES, 425_984);
        let f32_ = CacheFormat::F32;
        let e4m3 = CacheFormat::E4m3;
        assert_eq!(slot_bytes(32_768, 24, f32_), 2_755_133_440);
        assert_eq!(slot_bytes(409_600, 24, f32_), 27_451_195_392);
        assert_eq!(slot_bytes(524_288, 24, f32_), 34_967_388_160);
        assert_eq!(slot_bytes(32_768, 24, e4m3), 704_118_784);
        assert_eq!(slot_bytes(409_600, 24, e4m3), 6_878_134_272);
        assert_eq!(slot_bytes(524_288, 24, e4m3), 8_757_182_464);
        // A bf16 cache has 2 bytes for each value: between the f32 and the e4m3 cache. Proposed.
        let bf16 = CacheFormat::Bf16;
        assert_eq!(slot_bytes(32_768, 24, bf16), 1_387_790_336);
        assert_eq!(slot_bytes(409_600, 24, bf16), 13_735_821_312);
        assert_eq!(slot_bytes(524_288, 24, bf16), 17_493_917_696);
        for seq in [32_768u64, 409_600, 524_288] {
            assert_eq!(slot_bytes(seq as usize, 24, bf16), formula(seq, 2, 2 * SLIDING_E4M3));
            assert_eq!(slot_bytes(seq as usize, 24, f32_), formula(seq, 4, SLIDING_F32));
            assert_eq!(slot_bytes(seq as usize, 24, e4m3), formula(seq, 1, SLIDING_E4M3));
        }
        // More cycles add states: 36 extra runs are 12 more states, 2 of them full, and 10 sliding.
        assert_eq!(
            slot_bytes(409_600, 36, f32_) - slot_bytes(409_600, 24, f32_),
            2 * (2 * 409_600 * 1_024 * 4) + 10 * SLIDING_F32 + 12 * CONV_BYTES
        );
        assert_eq!(
            slot_bytes(409_600, 36, e4m3) - slot_bytes(409_600, 24, e4m3),
            2 * (2 * 409_600 * 1_024) + 10 * SLIDING_E4M3 + 12 * CONV_BYTES
        );
    }

    /// The positions where a decode row of a full run has the most chunks: the top of each band of the widened chunk
    /// (12,288 * j - 1), and the last position of the slot.
    fn band_tops(seq: usize) -> Vec<usize> {
        let band = nagaya_mk_cuda::attn::DECODE_MAX_CHUNKS * ATTN_CHUNK_KEYS;
        (1..=seq / band).map(|j| band * j - 1).chain([seq - 1]).collect()
    }

    #[test]
    fn the_scratch_of_a_decode_row_holds_the_most_chunks_at_any_position_of_the_slot() {
        // Review of step 12: the chunk of a decode row of a full run widens by 256 keys every 12,288 * m positions, so
        // the count of chunks is a sawtooth in the position, with 48 at the top of each band and fewer just past it.
        for seq in [
            1,
            100,
            4_096,
            12_288,
            12_289,
            16_384,
            65_536,
            131_072,
            262_144,
            MAX_SLOT_TOKENS,
        ] {
            let bound = attn_scratch_bytes(seq, 1);
            let plane = seq.next_multiple_of(ATTN_CHUNK_KEYS);
            for p in band_tops(seq) {
                let full = AttnShape::new(1, p, 0, plane, CacheFormat::F32).unwrap();
                // A sliding plane holds `RING_ALLOC` rows on the device (the ring and the spare of a rewind).
                let sliding = AttnShape::new(1, p, WINDOW, RING_ALLOC, CacheFormat::F32).unwrap();
                for (what, shape) in [("full", full), ("sliding", sliding)] {
                    assert!(
                        (shape.scratch_floats() * 4) as u64 <= bound,
                        "slot of {seq}: a {what} row at {p} needs {} bytes, the bound is {bound}",
                        shape.scratch_floats() * 4
                    );
                }
            }
        }
        // Past the first band the bound is 48 chunks, and a row at 12,287 uses all of it.
        assert_eq!(attn_scratch_bytes(131_072, 1), (24 + 8 * 48 * 16 * 132) * 4);
        assert_eq!(attn_scratch_bytes(16_384, 1), (24 + 8 * 48 * 16 * 132) * 4);
        assert_eq!(attn_scratch_bytes(4_096, 1), (24 + 8 * 16 * 16 * 132) * 4);
    }

    #[test]
    fn the_attention_region_holds_a_block_then_a_batch_of_decode_rows() {
        // The scratch of a block, then the regions of the rows: the two do not overlap.
        let row = (attn_scratch_bytes(131_072, 1)).next_multiple_of(256);
        let block = |rows: usize| attn_scratch_bytes(131_072, rows).next_multiple_of(256);
        assert_eq!(attn_region_bytes(131_072, 1), block(1) + row);
        assert_eq!(attn_region_bytes(131_072, 4), block(4) + 4 * row);
        assert_eq!(attn_region_bytes(131_072, 8), block(8) + 8 * row);
        // More rows than a batch: the batch term stays at 8 rows.
        assert_eq!(attn_region_bytes(131_072, 512), block(512) + 8 * row);
        assert_eq!(attn_region_bytes(0, 4), 0);
    }

    /// The switch of the batch (milestone 37 step 12): a pass holds up to 8 decode rows, and the rows keep the bits of
    /// their pass alone (`tests/cuda_pass_batch.rs`), so the feed rule declares `decode_rows_alone`.
    #[test]
    fn the_limits_declare_a_batch_of_8_decode_rows_that_keep_their_bits() {
        let mut cfg = config_of(CacheFormat::F32);
        let lim = limits(&cfg, 1_000);
        assert_eq!(lim.max_segments, 8);
        assert_eq!(MAX_SEGMENTS as usize, crate::pass::batch::MAX_BATCH_ROWS);
        let feed = lim.feed.unwrap();
        assert_eq!((feed.block, feed.decode_rows_alone), (256, true));
        // A block of fewer rows than a batch caps the batch: the arena holds `max_block` rows.
        cfg.max_block = 4;
        assert_eq!(limits(&cfg, 1_000).max_segments, 4);
        lim.check().unwrap();
    }

    #[test]
    fn the_work_holds_the_attention_region_of_a_batch() {
        // In short slots the regions of 4 decode rows are larger than the scratch of a block of 4 rows.
        let mut cfg = config_of(CacheFormat::F32);
        cfg.max_block = 4;
        cfg.slots = vec![4_096, 4_096];
        let lim = limits(&cfg, 1_000);
        let work = lim.memory.mandatory[2].bytes;
        let ring = (NUM_SCOREBOARD_EVENTS * 4 + RING_DEV_BYTES) as u64;
        assert_eq!(work, 4 * 65_536 * 4 + attn_region_bytes(4_096, 4) + ring);
        assert!(attn_region_bytes(4_096, 4) > attn_scratch_bytes(4_096, 4));
    }

    #[test]
    fn attention_scratch_is_the_partials_of_the_split_mode() {
        // A block of 16 rows is 48 rows of the MMA: 3 tiles, so 24 groups. Each group holds a partial of
        // 16 x 132 floats for each chunk of 256 keys of a full run, after the 24 counters.
        assert_eq!(attn_scratch_bytes(0, 512), 0);
        assert_eq!(attn_scratch_bytes(409_600, 512), (24 + 24 * 1_600 * 16 * 132) * 4);
        assert_eq!(attn_scratch_bytes(524_288, 512), 415_236_192);
        assert_eq!(attn_scratch_bytes(524_288, 512), (24 + 24 * 2_048 * 16 * 132) * 4);
        // A decode row is 3 rows of the MMA: 1 tile, 8 groups, at most `DECODE_MAX_CHUNKS` (48) chunks for each KV
        // head. The 24 counters are the same for every row count.
        assert_eq!(attn_scratch_bytes(524_288, 1), (24 + 8 * 48 * 16 * 132) * 4);
        // A block of 1 row in a slot of 1 position: one chunk.
        assert_eq!(attn_scratch_bytes(1, 512), (24 + 8 * 16 * 132) * 4);
    }

    #[test]
    fn parts_follow_the_state_plan() {
        let list = parts(24, CacheFormat::F32);
        assert_eq!(list.len(), 48 * 3 + 1);
        let count = |kind: PartKind| list.iter().filter(|p| p.kind == kind).count();
        assert_eq!(
            count(PartKind::Cells),
            16,
            "8 full states, a key part and a value part each"
        );
        assert_eq!(count(PartKind::Ring), 80, "40 sliding states");
        assert_eq!(
            count(PartKind::Fixed),
            48 + 1,
            "a conv part for each state, and `cycles`"
        );
        let find = |name: &str| {
            list.iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("no part {name}"))
        };
        assert_eq!(find("k.04").kind, PartKind::Ring);
        assert_eq!(find("k.05").kind, PartKind::Cells);
        assert_eq!(find("v.x05").kind, PartKind::Cells, "extra entry 5 is layer 11");
        assert_eq!(find("k.x06").kind, PartKind::Ring, "extra entry 6 is layer 12");
        assert_eq!(find("k.05").shape, vec![8, 128]);
        assert_eq!(find("conv.x23").shape, vec![3, 6_656]);
        let last = list.last().unwrap();
        assert_eq!(
            (last.name.as_str(), last.dtype, last.kind),
            ("cycles", Dtype::U32, PartKind::Fixed)
        );
        assert_eq!(parts(0, CacheFormat::F32).len(), 24 * 3 + 1);
    }

    #[test]
    fn limits_pass_abi_check_for_512k_slot() {
        let cfg = Config {
            model_dir: PathBuf::from("unused"),
            slots: vec![524_288],
            max_block: 512,
            extra_runs: 24,
            taps: false,
            drafter: None,
            cache: DEFAULT_CACHE,
            dense: nagaya_mk_cuda::repack::DenseFormat::Bf16,
            mode: None,
            template: None,
        };
        // The sums of the Inkling 2 Mini header, with each tensor rounded up to 64 bytes.
        let lim = limits(&cfg, 18_889_360_896);
        lim.check().unwrap();
        let bytes = |name: &str| lim.memory.mandatory.iter().find(|t| t.name == name).unwrap().bytes;
        assert_eq!(bytes("weights"), 18_889_360_896);
        assert_eq!(bytes("kv"), 34_967_388_160);
        // The work: 512 rows of 65,536 `f32` values, the scratch of the attention (a block of 16 rows at the end of the
        // slot, aligned, then 8 regions of a decode row of 48 chunks), and the ring. The tower of images has no reserve.
        assert_eq!(
            bytes("work"),
            134_217_728 + (415_236_352 + 8 * 3_244_288) + (2_049 * 4 + 262_144)
        );
        assert_eq!(bytes("pinned"), 262_144 + 6_144 + 67_108_864);
        assert_eq!(lim.slots.len(), 1);
        assert_eq!(
            (lim.slots[0].count, lim.slots[0].tokens, lim.slots[0].bytes),
            (1, 524_288, 34_967_388_160)
        );
        let cycles = lim.cycles.unwrap();
        assert_eq!((cycles.min, cycles.max, cycles.default), (1, 3, 3));
    }

    /// The limits name only what the engine serves. Control vectors, the taps `residual` and `fold`, rows of images and
    /// the tower of images are not served yet, so a client that needs them sees the lack in the limits.
    #[test]
    fn the_limits_declare_only_what_the_engine_serves() {
        let lim = limits(&config_of(CacheFormat::F32), 1_000);
        lim.check().unwrap();
        assert_eq!(
            lim.capabilities,
            vec![
                Capability::Parts,
                Capability::Slots,
                Capability::Coverage,
                Capability::Close,
                Capability::Cycles
            ]
        );
        assert_eq!(lim.inputs, Inputs::Tokens);
        assert!(lim.taps.is_empty());
        assert!(lim.control.is_none());
        assert!(lim.layer_loops.is_none());
        assert_eq!(
            lim.max_long_quantum_ms.map(|b| b.get()),
            Some(crate::bound::MAX_LONG_QUANTUM_MS)
        );
        let names: Vec<&str> = lim.memory.mandatory.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["weights", "kv", "work", "pinned"]);
        // The work holds the block rows, the region of the attention and the ring, and no reserve for a tower.
        let work = lim.memory.mandatory[2].bytes;
        let ring = (NUM_SCOREBOARD_EVENTS * 4 + RING_DEV_BYTES) as u64;
        assert_eq!(work, 256 * 65_536 * 4 + attn_region_bytes(409_600, 256) + ring);
    }

    /// A drafter (the engine key `drafter`) turns the taps on and declares `drafts`: 7 a call at 3 cycles, the cost
    /// table of 1 to 8 rows, and `rows_exact` (DFlash2 design 6.1). The limits pass the rule of drafts, and nothing
    /// else moves: the identity is the same with and without a drafter (design 6.2).
    #[test]
    fn a_drafter_declares_drafts_with_rows_exact_and_moves_no_identity_number() {
        let plain = config_of(CacheFormat::E4m3);
        let drafted = Config {
            drafter: Some(PathBuf::from("drafter")),
            ..plain.clone()
        };
        drafted.check().unwrap();
        assert!(drafted.taps_on() && !plain.taps_on());
        let (a, b) = (limits(&plain, 1_000), limits(&drafted, 1_000));
        b.check().unwrap();
        assert!(!a.capabilities.contains(&Capability::Drafts) && a.drafts.is_none());
        assert_eq!(b.capabilities.last(), Some(&Capability::Drafts));
        let d = b.drafts.clone().unwrap();
        assert_eq!((d.max_k, d.cycles.clone(), d.rows_exact), (7, vec![3], true));
        assert_eq!(d.block_cost.len(), 8);
        // Measured 2026-12-01 (stage f, `tests/cuda_verify_cost.rs`, at 4K positions).
        let measured: [f32; 8] = [1.0, 1.294, 1.464, 1.640, 1.820, 1.929, 2.027, 2.159];
        for (rows, cost) in (1..=8).zip(measured) {
            assert_eq!(d.cost(rows), f64::from(cost), "the cost of {rows} rows");
        }
        assert!(
            d.block_cost.windows(2).all(|w| w[0] < w[1]),
            "a block of more rows costs more"
        );
        assert_eq!(d.draft_cost, 0.353);
        // The drafter reads the taps: the work holds their region. The drafter's own bytes are the term `drafter`,
        // and its ring's descriptors join `pinned`. Nothing else of the limits moves.
        let work = |l: &Limits| l.memory.mandatory[2].bytes;
        assert_eq!(work(&b) - work(&a), tap_bytes(plain.max_block) as u64);
        let bytes = |l: &Limits, name: &str| l.memory.mandatory.iter().find(|t| t.name == name).map(|t| t.bytes);
        assert_eq!(bytes(&a, "drafter"), None);
        assert_eq!(
            bytes(&b, "drafter"),
            Some(crate::drafter::memory::DrafterBytes::of(plain.slots.len(), plain.max_block).total())
        );
        assert_eq!(
            bytes(&b, "pinned").unwrap() - bytes(&a, "pinned").unwrap(),
            crate::drafter::memory::PINNED_BYTES
        );
        let same = Limits {
            capabilities: a.capabilities.clone(),
            drafts: None,
            memory: a.memory.clone(),
            ..b.clone()
        };
        assert_eq!(same, a);
        assert_eq!(identity_numbers(&plain), identity_numbers(&drafted));
        assert_eq!(bit_settings(&plain), bit_settings(&drafted));
    }

    /// The term `drafter` of the plan (DFlash2 design 6.3): on `device(0)`, for the engine's lifetime, the weights, a
    /// context ring for each slot and the work of blocks of `max_block` rows. The open counts it with the other device
    /// terms (`engine::device_bytes`), so a machine that cannot hold the drafter refuses the open.
    #[test]
    fn the_drafter_term_holds_its_weights_a_ring_a_slot_and_its_work() {
        let drafted = |slots: usize, max_block: usize| Config {
            drafter: Some(PathBuf::from("drafter")),
            slots: vec![131_072; slots],
            max_block,
            ..config_of(CacheFormat::E4m3)
        };
        let term = |config: &Config| {
            let lim = limits(config, 1_000);
            let t = lim
                .memory
                .mandatory
                .iter()
                .find(|t| t.name == "drafter")
                .cloned()
                .unwrap();
            assert_eq!((t.tier, t.lifetime), (Tier::Device(0), Lifetime::Engine));
            t.bytes
        };
        assert_eq!(term(&drafted(4, 512)), 1_396_382_980);
        assert_eq!(term(&drafted(1, 512)), 1_396_382_980 - 3 * 47_185_920);
        assert_eq!(term(&drafted(4, 8)), 989_967_360 + 4 * 47_185_920 + 56_132_100);
        assert_eq!(drafter_bytes(&drafted(4, 512)).unwrap().total(), 1_396_382_980);
        assert_eq!(drafter_bytes(&config_of(CacheFormat::E4m3)), None);
    }

    /// The identity's `build` names the drafter (its digest, and with `cuda` the hash of its cubin), and stays empty
    /// with no drafter. The numbers and the bit settings do not name it (`a_drafter_declares_drafts_...`).
    #[test]
    fn the_build_of_the_identity_names_the_drafter() {
        assert!(identity_build(None).is_empty());
        let build = identity_build(Some("blake3:ab"));
        assert_eq!(build.get("drafter_digest").map(String::as_str), Some("blake3:ab"));
        let keys: Vec<&str> = build.keys().map(String::as_str).collect();
        let mut want = vec!["drafter_attn_chunk", "drafter_digest", "drafter_k_slices"];
        if cfg!(feature = "cuda") {
            want.insert(1, "drafter_cubin_blake3");
        }
        assert_eq!(keys, want);
        assert_eq!(build["drafter_attn_chunk"], "256");
        assert!(build["drafter_k_slices"].starts_with("2304:"), "{build:?}");
    }

    /// A drafter needs blocks of 8 rows (a verify pass of the anchor and 7 drafts) and `bf16` dense weights (its cubin
    /// reads `bf16` items).
    #[test]
    fn a_drafter_needs_a_block_of_8_rows_and_bf16_dense_weights() {
        let drafted = Config {
            drafter: Some(PathBuf::from("drafter")),
            ..config_of(CacheFormat::E4m3)
        };
        Config {
            max_block: 8,
            ..drafted.clone()
        }
        .check()
        .unwrap();
        let e = Config {
            max_block: 7,
            ..drafted.clone()
        }
        .check()
        .unwrap_err();
        assert!(e.contains("at least 8"), "{e}");
        let e = Config {
            dense: nagaya_mk_cuda::repack::DenseFormat::Mxfp8,
            ..drafted
        }
        .check()
        .unwrap_err();
        assert!(e.contains("bf16"), "{e}");
    }

    #[test]
    fn the_identity_holds_each_number_that_moves_the_bits() {
        let cfg = Config {
            model_dir: PathBuf::from("unused"),
            slots: vec![SLOT_TOKENS],
            max_block: 256,
            extra_runs: 36,
            taps: false,
            drafter: None,
            cache: DEFAULT_CACHE,
            dense: nagaya_mk_cuda::repack::DenseFormat::Bf16,
            mode: None,
            template: None,
        };
        let nums = identity_numbers(&cfg);
        let host: Vec<(&str, &str)> = nums
            .iter()
            .filter(|(key, _)| !matches!(key.as_str(), "nvcc" | "cubin_blake3" | "block_cubin_blake3"))
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect();
        // The B70 identity holds the same keys, except `quant` and `attn_decode_chunks`, which only this engine has.
        assert_eq!(
            host,
            vec![
                ("attn_decode_chunks", "48"),
                ("cache", "f32"),
                ("conv_ring", "16"),
                ("cycles", "3"),
                ("extra_runs", "36"),
                ("max_block", "256"),
                ("quant", QUANT_MODE),
                ("ring_alloc", "1792"),
                ("ring_rows", "1536"),
                ("state", "3"),
            ]
        );
        assert_eq!(nums.contains_key("nvcc"), cfg!(feature = "cuda"));
        assert_eq!(nums.contains_key("cubin_blake3"), cfg!(feature = "cuda"));
        assert_eq!(nums.contains_key("block_cubin_blake3"), cfg!(feature = "cuda"));
    }

    fn config_of(cache: CacheFormat) -> Config {
        Config {
            model_dir: PathBuf::from("unused"),
            slots: vec![SLOT_TOKENS, 409_600],
            max_block: 256,
            extra_runs: 24,
            taps: false,
            drafter: None,
            cache,
            dense: nagaya_mk_cuda::repack::DenseFormat::Bf16,
            mode: None,
            template: None,
        }
    }

    #[test]
    fn the_cache_names_round_trip_and_a_bad_name_says_what_to_write() {
        for format in [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3] {
            assert_eq!(parse_cache(cache_name(format)), Ok(format));
        }
        let names: Vec<&str> = [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3]
            .into_iter()
            .map(cache_name)
            .collect();
        assert_eq!(names, vec!["f32", "bf16", "e4m3"]);
        let error = parse_cache("fp8").unwrap_err();
        assert!(error.contains("`fp8`") && error.contains("`bf16`"), "{error}");
        assert_eq!(DEFAULT_CACHE, CacheFormat::F32);
    }

    #[test]
    fn dense_format_round_trips_and_updates_identity_when_mxfp8() {
        use nagaya_mk_cuda::repack::DenseFormat;
        assert_eq!(parse_dense(dense_name(DenseFormat::Bf16)), Ok(DenseFormat::Bf16));
        assert_eq!(parse_dense(dense_name(DenseFormat::Mxfp8)), Ok(DenseFormat::Mxfp8));
        assert!(parse_dense("nvfp4").unwrap_err().contains("`mxfp8`"));
        let mut cfg = config_of(CacheFormat::E4m3);
        assert!(!identity_numbers(&cfg).contains_key("dense"));
        assert!(bit_settings(&cfg).iter().all(|s| s.name != "dense"));
        cfg.dense = DenseFormat::Mxfp8;
        assert_eq!(identity_numbers(&cfg).get("dense").map(String::as_str), Some("mxfp8"));
        assert!(
            bit_settings(&cfg)
                .iter()
                .any(|s| s.name == "dense" && s.value == "mxfp8")
        );
    }

    #[test]
    fn the_limits_and_the_identity_follow_the_cache_format_of_the_config() {
        for format in [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3] {
            let cfg = config_of(format);
            let lim = limits(&cfg, 1_000);
            lim.check().unwrap();
            let kv = lim.memory.mandatory.iter().find(|t| t.name == "kv").unwrap().bytes;
            assert_eq!(
                kv,
                slot_bytes(SLOT_TOKENS, 24, format) + slot_bytes(409_600, 24, format)
            );
            let by_tokens: Vec<(u64, u64)> = lim.slots.iter().map(|s| (s.tokens, s.bytes)).collect();
            assert_eq!(
                by_tokens,
                vec![
                    (SLOT_TOKENS as u64, slot_bytes(SLOT_TOKENS, 24, format)),
                    (409_600, slot_bytes(409_600, 24, format)),
                ]
            );
            assert_eq!(identity_numbers(&cfg)["cache"], cache_name(format));
        }
        let f32_kv = config_of(CacheFormat::F32).slots_bytes();
        assert!(config_of(CacheFormat::Bf16).slots_bytes() < f32_kv);
        assert!(config_of(CacheFormat::E4m3).slots_bytes() < config_of(CacheFormat::Bf16).slots_bytes());
    }

    #[test]
    fn the_bit_settings_name_the_block_and_the_cache_as_reference_defining() {
        let settings = bit_settings(&config_of(CacheFormat::Bf16));
        let found: Vec<(&str, &str, BitClass)> = settings
            .iter()
            .map(|s| (s.name.as_str(), s.value.as_str(), s.class))
            .collect();
        assert_eq!(
            found,
            vec![
                ("feed.block", "256", BitClass::ReferenceDefining),
                ("cache", "bf16", BitClass::ReferenceDefining),
            ]
        );
    }

    /// The cubin of a format holds only that format, so each format has its own hash in the identity.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_identity_hashes_the_cubin_of_the_cache_format() {
        let mut seen = Vec::new();
        for format in [CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3] {
            let nums = identity_numbers(&config_of(format));
            let want = blake3::hash(format.cubin()).to_hex().to_string();
            assert_eq!(nums["cubin_blake3"], want, "{}", cache_name(format));
            // The block cubin of the format runs the blocks of a prefill, so its hash is in the identity too.
            let want_block = blake3::hash(format.block_cubin()).to_hex().to_string();
            assert_eq!(nums["block_cubin_blake3"], want_block, "{}", cache_name(format));
            assert_ne!(want, want_block, "the two cubins of {} differ", cache_name(format));
            seen.push(want);
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 3, "the three cubins differ");
    }

    /// The key and value parts hold the stored bits of the cache, so their dtype is the dtype of the format. The conv
    /// parts stay `f32`, and `cycles` stays `u32`.
    #[test]
    fn the_part_dtype_of_the_rows_is_the_dtype_of_the_cache_format() {
        for (format, dtype) in [
            (CacheFormat::F32, Dtype::F32),
            (CacheFormat::Bf16, Dtype::BF16),
            (CacheFormat::E4m3, Dtype::F8E4M3),
        ] {
            let list = parts(24, format);
            assert_eq!(list.len(), 48 * 3 + 1);
            for part in &list {
                let want = match part.name.split('.').next().unwrap() {
                    "k" | "v" => dtype,
                    "conv" => Dtype::F32,
                    "cycles" => Dtype::U32,
                    other => panic!("a part named {other}"),
                };
                assert_eq!(part.dtype, want, "{} in {format:?}", part.name);
            }
            // The limits of a config declare the same list.
            let cfg = config_of(format);
            assert_eq!(limits(&cfg, 1_000).parts, parts(cfg.extra_runs, format));
        }
    }

    /// The region of the taps and its place in the plan (`Pass::open_with_taps` allocates `tap_bytes(max_rows)`, and the
    /// copy tasks write the planes at these offsets; `op_copy` checks no bound, so the numbers are pinned here).
    #[test]
    fn the_tap_region_and_its_work_term_are_pinned() {
        assert_eq!(tap_bytes(512), 18_876_416);
        assert_eq!(tap_bytes(1), 4 * 2304 * 4 + 4);
        let planes: Vec<usize> = (0..4).map(|p| tap_plane_offset(p, 512)).collect();
        assert_eq!(planes, vec![0, 4_718_592, 9_437_184, 14_155_776]);
        assert_eq!(tap_rf_offset(512), 18_874_368);
        assert_eq!(tap_rf_offset(512) + 512 * 4, tap_bytes(512));
        let work = |taps: bool| {
            let lim = limits(
                &Config {
                    taps,
                    max_block: 512,
                    ..config_of(CacheFormat::F32)
                },
                1_000,
            );
            lim.memory.mandatory.iter().find(|t| t.name == "work").unwrap().bytes
        };
        assert_eq!(work(true) - work(false), 18_876_416);
    }

    /// A read of the taps names the rows of the last call, and that call ran at 3 cycles with the taps on.
    #[test]
    fn a_tap_read_must_match_the_last_export() {
        let ok = TapCall {
            rows: 17,
            cycles: TAP_CYCLES,
            taps_on: true,
        };
        assert_eq!(check_tap_read(Some(ok), 17), Ok(()));
        let err = |last: Option<TapCall>, rows| check_tap_read(last, rows).unwrap_err();
        assert!(err(None, 17).contains("no call"));
        assert!(err(Some(ok), 16).contains("17 rows"));
        assert!(err(Some(TapCall { rows: 1, ..ok }), 17).contains("1 rows"));
        assert!(err(Some(TapCall { cycles: 4, ..ok }), 17).contains("4 cycles"));
        assert!(err(Some(TapCall { taps_on: false, ..ok }), 17).contains("taps off"));
    }
}
