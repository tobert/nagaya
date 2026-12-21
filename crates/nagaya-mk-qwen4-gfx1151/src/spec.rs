//! Architecture constants, `config.json` validation, state part shapes, and `Limits` planner for
//! `nagaya-mk-qwen4-gfx1151` (`Qwen/Qwen4-35B-A3B-FP8`, docs/engine-abi.md "Qwen4").
//!
//! Everything here runs on the host with no GPU and no ROCm toolchain.

use std::collections::BTreeMap;
use std::path::Path;

use nagaya_abi::{
    BitClass, BitSetting, CONTROL_TERM, Capability, ChainLimits, CoverageSpan, Determinism, DraftLimits, Dtype,
    ElasticTerm, Identity, Inputs, Kind, Lifetime, Limits, MandatoryTerm, MemoryLimits, PartKind, PartLimits,
    SlotLimit, Stage, TapLimit, Tier,
};
use sha2::{Digest, Sha256};

use crate::arena::HeadFormat;

/// Engine kind registered in placement profiles (`docs/new-engine.md`).
pub const KIND: &str = "mk-qwen4-gfx1151";

/// Family name reported in `Identity::family`.
pub const FAMILY: &str = "qwen4";

/// Vocabulary size (`config.text_config.vocab_size`).
pub const VOCAB: u32 = 248_320;

/// Total decoder layers (30 Gated DeltaNet + 10 Qwen Sparse Attention).
pub const LAYERS: u32 = 40;
pub const GDN_LAYERS: u32 = 30;
pub const QSA_LAYERS: u32 = 10;

/// Hidden and hyper-connection dimensions.
pub const EMBD: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_DIM: u32 = EMBD * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;

/// Qwen Sparse Attention dimensions (`il % 4 == 3`).
pub const QSA_HEADS: u32 = 16;
pub const QSA_KV_HEADS: u32 = 2;
pub const QSA_HEAD_DIM: u32 = 256;
pub const QSA_ROPE_DIMS: u32 = 64;
pub const IDX_HEADS: u32 = 4;
pub const IDX_KV_HEADS: u32 = 1;
pub const IDX_HEAD_DIM: u32 = 128;
pub const IDX_COMPRESS_RATIO: u32 = 4;
pub const IDX_BUDGET: u32 = 2048;

/// Gated DeltaNet dimensions (`il % 4 != 3`).
pub const GDN_K_HEADS: u32 = 16;
pub const GDN_V_HEADS: u32 = 32;
pub const GDN_HEAD_DIM: u32 = 128;
pub const GDN_VAL_DIM: u32 = GDN_V_HEADS * GDN_HEAD_DIM; // 4096
pub const GDN_CONV_KERNEL: u32 = 4;
pub const GDN_CONV_DIM: u32 = 2 * GDN_K_HEADS * GDN_HEAD_DIM + GDN_V_HEADS * GDN_HEAD_DIM; // 8192

/// MoE dimensions.
pub const EXPERTS: u32 = 256;
pub const TOP_K: u32 = 8;
pub const MOE_INTERMEDIATE: u32 = 512;
pub const SHARED_INTERMEDIATE: u32 = 512;

/// PLE dimensions (1-indexed layer 2 => 0-indexed layer 1).
pub const PLE_LAYER_INDEX_0: u32 = 1;
pub const PLE_CONV_KERNEL: u32 = 4;
pub const PLE_CONV_DILATION: u32 = 3;
pub const PLE_CONV_STATE_LEN: u32 = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION; // 9

/// Native maximum context length (`config.text_config.max_position_embeddings`).
pub const MAX_CONTEXT: u32 = 1_048_576;

/// Pass and slot granularity.
pub const MAX_PASS_TOKENS: u32 = 256;
pub const MAX_SEGMENTS: u32 = 16;
/// Maximum drafts produced by one `Drafts::draft` call when MTP is enabled (`spec 6.14`, `1 + 3 = 4` verify rows).
pub const DRAFT_MAX_K: u32 = 3;
/// Maximum verify rows (`anchor + DRAFT_MAX_K`).
pub const MAX_VERIFY_ROWS: u32 = DRAFT_MAX_K + 1;
/// Maximum tokens processed in one MTP KV catch-up chunk (`4 * 64 = 256 <= MAX_PASS_TOKENS`).
pub const MTP_MAX_CHUNK: u32 = 64;
/// Mandatory device memory term name for the optional MTP drafter (`docs/engine-abi.md` "Qwen4").
pub const MTP_TERM: &str = "mtp";
/// Mandatory device memory term name for the resident 27-layer vision tower (`model.visual.*` + workspace).
pub const VISION_TERM: &str = "vision";
/// Cost of a verify pass of `1..=4` rows in decode steps (measured on `gfx1151` in `hip_drafts`:
/// `[48.60, 56.55, 59.31, 62.12]` ms vs `48.74` ms plain decode).
pub const DRAFT_BLOCK_COST: [f32; MAX_VERIFY_ROWS as usize] = [1.0, 1.16, 1.22, 1.27];
/// Cost of one `Drafts::draft` call (`DRAFT_MAX_K` MTP steps with device `argmax_conf`) in decode steps
/// (measured on `gfx1151` with the E4M3 draft head, 2026-12-13: `10.9` ms vs `47.8` ms plain decode; `0.40` with
/// the BF16 head).
pub const DRAFT_COST: f32 = 0.23;

/// `DraftLimits` declared when Qwen4 MTP speculative drafting is enabled (`rows_exact: true`).
pub fn draft_limits() -> DraftLimits {
    DraftLimits {
        max_k: DRAFT_MAX_K,
        cycles: Vec::new(),
        block_cost: DRAFT_BLOCK_COST.to_vec(),
        draft_cost: DRAFT_COST,
        rows_exact: true,
    }
}
pub const CAPACITY_STEP: u32 = 256;
pub const PROBE_CAPACITY: u32 = CAPACITY_STEP;
pub const CHECKPOINT_GRAIN: u64 = 256;

/// Device allocator overhead added to each context slot over raw state bytes (4 MiB, matching `qwen38`).
pub const CONTEXT_ALLOCATION_BYTES: u64 = 4 << 20;

/// Base pass scratch declared excluding the dynamic `att_scores` buffer.
/// Measured on gfx1151 (2026-12-04): 306,184,192 B (292.00 MiB) at max_slot_tokens=262,144
/// (= 228.00 MiB base + 64.00 MiB att_scores). Declared base is 236 MiB (+2 MiB `vis_rows` +6 MiB headroom).
pub const PASS_SCRATCH_BASE_BYTES: u64 = 236 << 20;

/// Longest declared quantum in milliseconds (provisional until measured on gfx1151).
pub const MAX_QUANTUM_MS: u32 = 10_000;

/// Fixed state bytes per slot.
pub const GDN_STATE_BYTES: u64 =
    4 * (GDN_LAYERS as u64) * (GDN_V_HEADS as u64) * (GDN_HEAD_DIM as u64) * (GDN_HEAD_DIM as u64);
pub const GDN_CONV_BYTES: u64 = 4 * (GDN_LAYERS as u64) * ((GDN_CONV_KERNEL - 1) as u64) * (GDN_CONV_DIM as u64);
pub const PLE_CONV_BYTES: u64 = 4 * (PLE_CONV_STATE_LEN as u64) * (HC_DIM as u64);
pub const PLE_HIST_BYTES: u64 = 8;
pub const MROPE_CURSOR_BYTES: u64 = 4;

/// Storage of the attention K and V cells (part 3, `kv`), chosen at open by `QWEN4_KV_F16`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvFormat {
    /// `f32` values (the default).
    #[default]
    F32,
    /// IEEE `f16` values, rounded to nearest even when the attention prep stage writes them
    /// (`formats::kv_f16`); a value that does not fit traps. Each head row of 256 values is in lane order
    /// (`formats::kv_f16_position`). Half the bytes of `F32`; moves output bits.
    F16,
}

impl KvFormat {
    /// Bytes of one K or V element.
    pub const fn element_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Bytes of one context token of part 3 over the 10 attention layers: 40,960 (`F32`) or 20,480 (`F16`).
    pub const fn row_bytes(self) -> u64 {
        self.element_bytes() * (QSA_LAYERS as u64) * 2 * (QSA_KV_HEADS as u64) * (QSA_HEAD_DIM as u64)
    }

    /// The dtype of part 3 in `Limits`.
    pub const fn dtype(self) -> Dtype {
        match self {
            Self::F32 => Dtype::F32,
            Self::F16 => Dtype::F16,
        }
    }
}

/// Per-token cells/derived bytes per slot (part 3, `kv`, has `KvFormat::row_bytes`).
pub const IDX_ROW_BYTES: u64 = 4 * (QSA_LAYERS as u64) * (IDX_HEAD_DIM as u64); // 5_120
pub const MROPE_POS_ROW_BYTES: u64 = 12; // 3 * u32: [T, H, W]
pub const IDX_POOLED_PER_TOKEN_BYTES: u64 = IDX_ROW_BYTES / (IDX_COMPRESS_RATIO as u64); // 1_280

/// Total fixed state bytes per slot (66,158,604 bytes ~= 63.1 MiB).
pub const FIXED_STATE_BYTES: u64 =
    GDN_STATE_BYTES + GDN_CONV_BYTES + PLE_CONV_BYTES + PLE_HIST_BYTES + MROPE_CURSOR_BYTES;

/// Per-token state bytes per slot with K and V stored as `kv`: 47,372 bytes (46.26 KiB) for `F32`, 26,892 bytes
/// (26.26 KiB) for `F16`.
pub const fn per_token_state_bytes(kv: KvFormat) -> u64 {
    kv.row_bytes() + IDX_ROW_BYTES + MROPE_POS_ROW_BYTES + IDX_POOLED_PER_TOKEN_BYTES
}

/// One slot class in a placement plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotClass {
    pub count: u32,
    pub capacity: u32,
}

/// Default long-context slot pool for 128 GB Strix Halo (`gfx1151`, 112 GiB pool):
/// 2 medium slots of 32,768 tokens + 2 deep persistent-agent slots of 262,144 tokens (26.28 GiB declared with `f32`
/// K and V, 15.03 GiB with `f16`).
pub const DEFAULT_SLOT_CLASSES: [SlotClass; 2] = [
    SlotClass {
        count: 2,
        capacity: 32_768,
    },
    SlotClass {
        count: 2,
        capacity: 262_144,
    },
];

/// Exact device state bytes for one context slot of `capacity` tokens with K and V stored as `kv`.
pub fn context_bytes(capacity: u32, kv: KvFormat) -> u64 {
    FIXED_STATE_BYTES + per_token_state_bytes(kv) * u64::from(capacity)
}

/// Device bytes declared to the ledger for one context slot (raw state + allocator overhead).
pub fn context_declared_bytes(capacity: u32, kv: KvFormat) -> u64 {
    context_bytes(capacity, kv) + CONTEXT_ALLOCATION_BYTES
}

/// Device bytes declared for the pass scratch pool for a slot pool whose largest slot holds `max_slot_tokens`.
pub fn pass_scratch_declared_bytes(max_slot_tokens: u32) -> u64 {
    // `att_scores` holds MAX_PASS_TOKENS * (max_slot_tokens / IDX_COMPRESS_RATIO) f32 values
    // = MAX_PASS_TOKENS * max_slot_tokens bytes (since IDX_COMPRESS_RATIO == 4 == sizeof(f32)).
    PASS_SCRATCH_BASE_BYTES + u64::from(MAX_PASS_TOKENS) * u64::from(max_slot_tokens)
}

/// Largest slot capacity across `classes`, or `CAPACITY_STEP` when empty.
pub fn max_slot_tokens(classes: &[SlotClass]) -> u32 {
    classes.iter().map(|c| c.capacity).max().unwrap_or(CAPACITY_STEP)
}

/// Check that a measured scratch probe fits within the declared scratch bound for `max_slot_tokens`.
pub fn scratch_problem(max_slot_tokens: u32, measured: u64) -> Result<(), String> {
    let declared = pass_scratch_declared_bytes(max_slot_tokens);
    if measured > declared {
        return Err(format!(
            "the pass scratch of the Qwen4 engine measures {measured} bytes of device memory for max_slot_tokens={max_slot_tokens}; \
             this binding declares {declared}. Use the build that measured it, or measure again and raise PASS_SCRATCH_BASE_BYTES"
        ));
    }
    Ok(())
}

/// Check that a class of contexts with K and V stored as `kv` took no more device memory than declared.
pub fn class_problem(class: SlotClass, measured: u64, kv: KvFormat) -> Result<(), String> {
    let declared = u64::from(class.count) * context_declared_bytes(class.capacity, kv);
    if measured > declared {
        return Err(format!(
            "{} contexts of {} tokens took {measured} bytes of device memory; this binding declares {declared}. \
             Use the build that measured the pool, or measure again and raise CONTEXT_ALLOCATION_BYTES",
            class.count, class.capacity
        ));
    }
    Ok(())
}

/// The 9 state parts of `mk-qwen4-gfx1151` (parts 0..=7 stored, part 8 derived; `docs/engine-abi.md` "Qwen4"),
/// with part 3 (`kv`) in the dtype of `kv`.
pub fn parts(kv: KvFormat) -> Vec<PartLimits> {
    vec![
        PartLimits {
            name: "gdn_state".to_owned(),
            kind: PartKind::Fixed,
            dtype: Dtype::F32,
            shape: vec![
                u64::from(GDN_LAYERS),
                u64::from(GDN_V_HEADS),
                u64::from(GDN_HEAD_DIM),
                u64::from(GDN_HEAD_DIM),
            ],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "gdn_conv".to_owned(),
            kind: PartKind::Fixed,
            dtype: Dtype::F32,
            shape: vec![
                u64::from(GDN_LAYERS),
                u64::from(GDN_CONV_KERNEL - 1),
                u64::from(GDN_CONV_DIM),
            ],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "ple_conv".to_owned(),
            kind: PartKind::Fixed,
            dtype: Dtype::F32,
            shape: vec![u64::from(PLE_CONV_STATE_LEN), u64::from(HC_DIM)],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "kv".to_owned(),
            kind: PartKind::Cells,
            dtype: kv.dtype(),
            shape: vec![
                u64::from(QSA_LAYERS),
                2,
                u64::from(QSA_KV_HEADS),
                u64::from(QSA_HEAD_DIM),
            ],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "idx_keys".to_owned(),
            kind: PartKind::Cells,
            dtype: Dtype::F32,
            shape: vec![u64::from(QSA_LAYERS), u64::from(IDX_HEAD_DIM)],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "ple_hist".to_owned(),
            kind: PartKind::Fixed,
            dtype: Dtype::U32,
            shape: vec![2],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "mrope_pos".to_owned(),
            kind: PartKind::Cells,
            dtype: Dtype::U32,
            shape: vec![3],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "mrope_cursor".to_owned(),
            kind: PartKind::Fixed,
            dtype: Dtype::U32,
            shape: vec![1],
            block_format: None,
            stage: 0,
        },
        PartLimits {
            name: "idx_pooled".to_owned(),
            kind: PartKind::Derived,
            dtype: Dtype::F32,
            shape: vec![u64::from(QSA_LAYERS), u64::from(IDX_HEAD_DIM)],
            block_format: None,
            stage: 0,
        },
    ]
}

/// Validate that `part` is one of the 8 stored parts (0..=7; part 8 `idx_pooled` is derived).
pub fn stored_part(part: u32) -> Result<u32, String> {
    if part < 8 {
        Ok(part)
    } else {
        Err(format!(
            "the Qwen4 engine has no stored part {part}; parts 0-7 are stored and part 8 is derived; use a part from 0 to 7"
        ))
    }
}

/// Capacity in tokens of `slot` inside `classes` (in order).
pub fn slot_capacity(slot: u32, classes: &[SlotClass]) -> Option<u32> {
    let mut first = 0u32;
    for class in classes {
        if slot < first + class.count {
            return Some(class.capacity);
        }
        first += class.count;
    }
    None
}

/// Bytes of one row of a cells part (`kv` = part 3 stored as `kv`, `idx_keys` = part 4, `mrope_pos` = part 6).
pub fn row_bytes(part: usize, kv: KvFormat) -> Option<u64> {
    match part {
        3 => Some(kv.row_bytes()),
        4 => Some(IDX_ROW_BYTES),
        6 => Some(MROPE_POS_ROW_BYTES),
        _ => None,
    }
}

/// Positions covered by `len` bytes of `part`, with part 3 stored as `kv`.
pub fn coverage_of(part: usize, len: usize, kv: KvFormat) -> CoverageSpan {
    let Some(row) = row_bytes(part, kv) else {
        return CoverageSpan { part, start: 0, end: 0 };
    };
    let len = len as u64;
    assert!(
        len.is_multiple_of(row),
        "{len} bytes of part {part} is not a whole multiple of row size {row}"
    );
    CoverageSpan {
        part,
        start: 0,
        end: len / row,
    }
}

/// Check that a coverage span fits in `slot` of `classes` (cells are written from position 0).
pub fn fits_in(span: &CoverageSpan, slot: u32, classes: &[SlotClass]) -> Result<(), String> {
    if row_bytes(span.part, KvFormat::F32).is_none() {
        return Err(format!(
            "part {} is not a cells part; only parts 3, 4, and 6 hold rows",
            span.part
        ));
    }
    let capacity = slot_capacity(slot, classes).ok_or_else(|| format!("slot {slot} is not in the context pool"))?;
    if span.start != 0 {
        return Err(format!(
            "the span of part {} starts at position {}, but the Qwen4 engine writes rows from position 0; start the span at 0",
            span.part, span.start
        ));
    }
    if span.end > u64::from(capacity) {
        return Err(format!(
            "the span of part {} holds {} rows; slot {slot} holds {capacity} tokens",
            span.part, span.end
        ));
    }
    Ok(())
}

/// Check that a `cells_read` asks for a whole cells part from position 0, with part 3 stored as `kv`.
pub fn whole_read_problem(part: usize, from: u64, n: u64, len: usize, kv: KvFormat) -> Result<(), String> {
    if part == 8 {
        return Err("part 8 (idx_pooled) is derived state and is not readable".to_owned());
    }
    let row = row_bytes(part, kv).ok_or_else(|| format!("part {part} is not a cells part; read it with part_read"))?;
    if from != 0 {
        return Err(format!(
            "the Qwen4 engine has no range read: a cells read starts from 0, and this one starts at {from}; read from 0"
        ));
    }
    if n.checked_mul(row) != Some(len as u64) {
        return Err(format!(
            "{n} rows of part {part} are {} bytes; the buffer holds {len} bytes",
            n.saturating_mul(row)
        ));
    }
    Ok(())
}

fn declared_part_bytes(part: &PartLimits) -> u64 {
    part.shape.iter().product::<u64>() * part.dtype.element_bytes()
}

/// Check that the linked HIP library reports the exact same stored part sizes as this binding declares, with part 3
/// stored as `kv`.
pub fn parts_problem(
    kv: KvFormat,
    engine_state_bytes: impl Fn(u32) -> u64,
    engine_part_bytes: impl Fn(u32, u32) -> u64,
) -> Option<String> {
    for (index, part) in parts(kv).iter().enumerate() {
        if !part.is_stored() {
            continue;
        }
        let index = index as u32;
        let declared = declared_part_bytes(part);
        let actual = if part.is_row() {
            engine_part_bytes(index, 1)
        } else {
            engine_state_bytes(index)
        };
        if actual != declared {
            return Some(format!(
                "the Qwen4 engine says part {index} ({}) holds {actual} bytes, but this binding declares {declared}; \
                 build the engine and the binding from one source",
                part.name
            ));
        }
    }
    None
}

/// Tokenizer and template digests read from a Qwen4 model folder without loading weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextFacts {
    pub tokenizer_hash: String,
    pub template: String,
}

fn sha256_prefixed(bytes: &[u8]) -> String {
    let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex}")
}

/// Read `tiktoken.model`, `tokenizer_config.json`, and optional `encoding_qwen4.py` from `dir` to form identity facts.
pub fn text_facts(dir: &Path) -> Result<TextFacts, String> {
    let vocab_path = dir.join("tiktoken.model");
    let vocab_bytes = std::fs::read(&vocab_path).map_err(|e| format!("read {}: {e}", vocab_path.display()))?;
    let cfg_path = dir.join("tokenizer_config.json");
    let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let _: serde_json::Value =
        serde_json::from_slice(&cfg_bytes).map_err(|e| format!("parse {}: {e}", cfg_path.display()))?;
    let enc_path = dir.join("encoding_qwen4.py");
    let template = match std::fs::read(&enc_path) {
        Ok(bytes) => sha256_prefixed(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "qwen4-chat".to_owned(),
        Err(e) => return Err(format!("read {}: {e}", enc_path.display())),
    };
    Ok(TextFacts {
        tokenizer_hash: sha256_prefixed(&vocab_bytes),
        template,
    })
}

/// Model name derived from the model folder name (e.g. `Qwen4-35B-A3B-FP8`).
pub fn model_name_from_dir(dir: &Path) -> String {
    dir.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Qwen4-35B-A3B-FP8")
        .to_owned()
}

/// Build the `Identity` with optional MTP build metadata. Because Qwen4 MTP declares `rows_exact: true` and moves
/// zero bits of any output row, `mtp` appears only in `build` (not `numbers` or `bit_settings`), preserving snapshot
/// identity across `mtp = false` / `mtp = true`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn identity_with_mtp(
    dir: &Path,
    shard_count: usize,
    build: &crate::binding::Build,
    fast_mm: bool,
    checkpoint_digest: &str,
    text: &TextFacts,
    canary_hash: &str,
    mtp: bool,
    head: HeadFormat,
    kv: KvFormat,
) -> Identity {
    let mut numbers = BTreeMap::new();
    let mut facts = BTreeMap::new();
    facts.insert("engine_build_sha256".to_owned(), build.library_sha256.to_owned());
    facts.insert("engine_compiler".to_owned(), build.compiler.to_owned());
    facts.insert("engine_hip".to_owned(), build.hip.to_owned());
    if mtp {
        facts.insert("mtp".to_owned(), "1".to_owned());
        facts.insert("mtp_max_k".to_owned(), DRAFT_MAX_K.to_string());
        // Drafts read the E4M3 draft head, or the int8 main head when `QWEN4_HEAD8=1`.
        let draft_head = match head {
            HeadFormat::Bf16 => "e4m3-block128",
            HeadFormat::Int8G128 => "int8-g128",
        };
        facts.insert("mtp_draft_head".to_owned(), draft_head.to_owned());
    }
    // `QWEN4_HEAD8=1` stores `lm_head` as `int8 g128` and moves output bits, so it enters the identity (spec 8.5).
    let head8 = u8::from(head == HeadFormat::Int8G128).to_string();
    numbers.insert("fast_mm".to_owned(), u8::from(fast_mm).to_string());
    numbers.insert("head8".to_owned(), head8.clone());
    // `QWEN4_KV_F16=1` stores K and V as f16 and moves output bits, so it enters the identity (spec 8.5). The parked
    // states of one format have another identity digest than the other, so a restore under the other refuses them.
    let kv_f16 = u8::from(kv == KvFormat::F16).to_string();
    numbers.insert("kv_f16".to_owned(), kv_f16.clone());
    numbers.insert("fused".to_owned(), "1".to_owned());
    numbers.insert("device".to_owned(), "0".to_owned());
    numbers.insert("shards".to_owned(), shard_count.to_string());
    numbers.insert("max_context".to_owned(), MAX_CONTEXT.to_string());
    numbers.insert("max_pass_tokens".to_owned(), MAX_PASS_TOKENS.to_string());
    Identity {
        model: model_name_from_dir(dir),
        family: FAMILY.to_owned(),
        checkpoint_digest: checkpoint_digest.to_owned(),
        tokenizer_hash: text.tokenizer_hash.clone(),
        template: text.template.clone(),
        numbers,
        plan_table: "none".to_owned(),
        bit_settings: vec![
            BitSetting {
                name: "QWEN4_FAST_MM".to_owned(),
                value: u8::from(fast_mm).to_string(),
                class: BitClass::Approx,
            },
            BitSetting {
                name: "fused".to_owned(),
                value: "1".to_owned(),
                class: BitClass::Approx,
            },
            BitSetting {
                name: "QWEN4_HEAD8".to_owned(),
                value: head8,
                class: BitClass::Approx,
            },
            BitSetting {
                name: "QWEN4_KV_F16".to_owned(),
                value: kv_f16,
                class: BitClass::Approx,
            },
        ],
        canary_hash: canary_hash.to_owned(),
        build: facts,
    }
}

/// Checked model configuration parsed from `config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelConfig {
    pub model_type: String,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub vocab_size: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub output_gate_type: String,
    pub fp8_block_size: Option<[u32; 2]>,
}

impl ModelConfig {
    /// Parse and validate `config.json` against the `Qwen4-35B-A3B-FP8` binding constants.
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("config.json is not valid JSON: {e}"))?;
        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "config.json is missing string `model_type`".to_owned())?
            .to_owned();
        if model_type != "qwen4_moe" {
            return Err(format!(
                "config.json has model_type {model_type:?}, expected \"qwen4_moe\". Point QWEN4_MODEL_DIR at a Qwen4 MoE checkpoint."
            ));
        }
        let tc = root
            .get("text_config")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "config.json is missing object `text_config`".to_owned())?;

        let u32_field = |key: &str| -> Result<u32, String> {
            tc.get(key)
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("config.json `text_config.{key}` is missing or not a u32"))
        };

        let hidden_size = u32_field("hidden_size")?;
        let num_hidden_layers = u32_field("num_hidden_layers")?;
        let vocab_size = u32_field("vocab_size")?;
        let num_experts = u32_field("num_experts")?;
        let num_experts_per_tok = u32_field("num_experts_per_tok")?;
        let hc_count = u32_field("hc_count")?;
        let hc_lowrank = u32_field("hc_lowrank")?;
        let head_dim = u32_field("head_dim")?;
        let num_attention_heads = u32_field("num_attention_heads")?;
        let num_key_value_heads = u32_field("num_key_value_heads")?;
        let linear_num_key_heads = u32_field("linear_num_key_heads")?;
        let linear_num_value_heads = u32_field("linear_num_value_heads")?;
        let moe_intermediate_size = u32_field("moe_intermediate_size")?;
        let shared_expert_intermediate_size = u32_field("shared_expert_intermediate_size")?;

        let check = |name: &str, got: u32, want: u32| -> Result<(), String> {
            if got == want {
                Ok(())
            } else {
                Err(format!(
                    "config.json `text_config.{name}` is {got}, expected {want} for Qwen4-35B-A3B"
                ))
            }
        };
        check("hidden_size", hidden_size, EMBD)?;
        check("num_hidden_layers", num_hidden_layers, LAYERS)?;
        check("vocab_size", vocab_size, VOCAB)?;
        check("num_experts", num_experts, EXPERTS)?;
        check("num_experts_per_tok", num_experts_per_tok, TOP_K)?;
        check("hc_count", hc_count, HC_COUNT)?;
        check("hc_lowrank", hc_lowrank, HC_LOWRANK)?;
        check("head_dim", head_dim, QSA_HEAD_DIM)?;
        check("num_attention_heads", num_attention_heads, QSA_HEADS)?;
        check("num_key_value_heads", num_key_value_heads, QSA_KV_HEADS)?;
        check("linear_num_key_heads", linear_num_key_heads, GDN_K_HEADS)?;
        check("linear_num_value_heads", linear_num_value_heads, GDN_V_HEADS)?;
        check("moe_intermediate_size", moe_intermediate_size, MOE_INTERMEDIATE)?;
        check(
            "shared_expert_intermediate_size",
            shared_expert_intermediate_size,
            SHARED_INTERMEDIATE,
        )?;
        check("linear_key_head_dim", u32_field("linear_key_head_dim")?, GDN_HEAD_DIM)?;
        check(
            "linear_value_head_dim",
            u32_field("linear_value_head_dim")?,
            GDN_HEAD_DIM,
        )?;
        check(
            "linear_conv_kernel_dim",
            u32_field("linear_conv_kernel_dim")?,
            GDN_CONV_KERNEL,
        )?;
        check("indexer_n_heads", u32_field("indexer_n_heads")?, IDX_HEADS)?;
        check("indexer_kv_heads", u32_field("indexer_kv_heads")?, IDX_KV_HEADS)?;
        check("indexer_head_dim", u32_field("indexer_head_dim")?, IDX_HEAD_DIM)?;
        check(
            "indexer_compress_ratio",
            u32_field("indexer_compress_ratio")?,
            IDX_COMPRESS_RATIO,
        )?;
        check("indexer_budget", u32_field("indexer_budget")?, IDX_BUDGET)?;
        check("ple_embed_dim", u32_field("ple_embed_dim")?, EMBD)?;
        check(
            "ple_conv_kernel_size",
            u32_field("ple_conv_kernel_size")?,
            PLE_CONV_KERNEL,
        )?;
        check("eos_token_id", u32_field("eos_token_id")?, crate::ple::PLE_EOS)?;
        check("ngram_size", u32_field("ngram_size")?, 3)?;
        check("heads_per_ngram", u32_field("heads_per_ngram")?, 8)?;
        check("ngram_vocab_size_base", u32_field("ngram_vocab_size_base")?, 10_000_000)?;
        check(
            "make_ngram_vocab_size_divisible_by",
            u32_field("make_ngram_vocab_size_divisible_by")?,
            512,
        )?;
        check(
            "split_ngram_parts",
            u32_field("split_ngram_parts")?,
            crate::ple::PLE_SHARDS as u32,
        )?;
        check(
            "max_position_embeddings",
            u32_field("max_position_embeddings")?,
            MAX_CONTEXT,
        )?;

        if let Some(act) = tc.get("hidden_act").and_then(|v| v.as_str())
            && act != "silu"
        {
            return Err(format!(
                "config.json `text_config.hidden_act` is {act:?}, expected \"silu\""
            ));
        }
        if let Some(eps) = tc.get("rms_norm_eps").and_then(|v| v.as_f64())
            && (eps - 1e-6).abs() > 1e-12
        {
            return Err(format!(
                "config.json `text_config.rms_norm_eps` is {eps}, expected 1e-6"
            ));
        }
        if let Some(prf) = tc.get("partial_rotary_factor").and_then(|v| v.as_f64())
            && (prf - 0.25).abs() > 1e-9
        {
            return Err(format!(
                "config.json `text_config.partial_rotary_factor` is {prf}, expected 0.25"
            ));
        }
        if let Some(rp) = tc.get("rope_parameters").and_then(|v| v.as_object())
            && let Some(theta) = rp.get("rope_theta").and_then(|v| v.as_f64())
            && (theta - 1e7).abs() > 1.0
        {
            return Err(format!(
                "config.json `text_config.rope_parameters.rope_theta` is {theta}, expected 1e7"
            ));
        }
        if let Some(ple_ids) = tc.get("ple_layer_ids").and_then(|v| v.as_array()) {
            let got: Vec<u64> = ple_ids.iter().filter_map(|v| v.as_u64()).collect();
            if got != [u64::from(PLE_LAYER_INDEX_0) + 1] {
                return Err(format!(
                    "config.json `text_config.ple_layer_ids` is {got:?}, expected [{}]",
                    PLE_LAYER_INDEX_0 + 1
                ));
            }
        }
        if let Some(norm_topk) = tc.get("norm_topk_prob").and_then(|v| v.as_bool())
            && !norm_topk
        {
            return Err("config.json `text_config.norm_topk_prob` is false, expected true".to_owned());
        }

        let output_gate_type = tc
            .get("output_gate_type")
            .and_then(|v| v.as_str())
            .unwrap_or("silu")
            .to_owned();
        if output_gate_type != "sigmoid" {
            return Err(format!(
                "config.json `text_config.output_gate_type` is {output_gate_type:?}, expected \"sigmoid\" for Qwen4-35B-A3B"
            ));
        }

        let layer_types = tc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "config.json is missing array `text_config.layer_types`".to_owned())?;
        if layer_types.len() != LAYERS as usize {
            return Err(format!("layer_types length {} != {LAYERS}", layer_types.len()));
        }
        for (il, lt) in layer_types.iter().enumerate() {
            let want = if il % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            };
            if lt.as_str() != Some(want) {
                return Err(format!("layer_types[{il}] is {lt}, expected {want:?}"));
            }
        }

        let fp8_block_size = if let Some(qc) = root.get("quantization_config").and_then(|v| v.as_object()) {
            let method = qc.get("quant_method").and_then(|v| v.as_str());
            if method != Some("fp8") {
                return Err(format!(
                    "unsupported quantization_config.quant_method {method:?}; expected \"fp8\""
                ));
            }
            let bs = qc
                .get("weight_block_size")
                .and_then(|v| v.as_array())
                .ok_or_else(|| "quantization_config is missing `weight_block_size`".to_owned())?;
            if bs.len() != 2 {
                return Err("quantization_config.weight_block_size must have 2 elements".to_owned());
            }
            let r = bs[0].as_u64().ok_or("weight_block_size[0] is not u64")? as u32;
            let c = bs[1].as_u64().ok_or("weight_block_size[1] is not u64")? as u32;
            if [r, c] != [128, 128] {
                return Err(format!(
                    "unsupported FP8 weight_block_size [{r}, {c}]; expected [128, 128]"
                ));
            }
            Some([r, c])
        } else {
            None
        };

        Ok(Self {
            model_type,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            num_experts,
            num_experts_per_tok,
            output_gate_type,
            fp8_block_size,
        })
    }
}

/// Build validated `nagaya_abi::Limits` for `mk-qwen4-gfx1151` from planned weight bytes and slot classes,
/// using `pass_scratch_declared_bytes(max_slot_tokens(classes))` with MTP disabled.
pub fn limits(weights_bytes: u64, classes: &[SlotClass]) -> Result<Limits, String> {
    limits_with_mtp(weights_bytes, classes, false, HeadFormat::Bf16, KvFormat::F32)
}

/// Build validated `nagaya_abi::Limits` for `mk-qwen4-gfx1151`, optionally enabling the MTP speculative drafter.
/// `head` is the `lm_head` storage of the main arena (`QWEN4_HEAD8`); it sets the size of the `"mtp"` term. `kv` is
/// the storage of the K and V cells (`QWEN4_KV_F16`); it sets the slot bytes and the `"context"` term.
pub fn limits_with_mtp(
    weights_bytes: u64,
    classes: &[SlotClass],
    mtp: bool,
    head: HeadFormat,
    kv: KvFormat,
) -> Result<Limits, String> {
    plan_with_mtp(
        weights_bytes,
        pass_scratch_declared_bytes(max_slot_tokens(classes)),
        classes,
        mtp,
        head,
        kv,
    )
}

/// Build validated `nagaya_abi::Limits` for `mk-qwen4-gfx1151` from planned weight bytes, scratch bytes, and slot classes.
pub fn plan(weights_bytes: u64, pass_scratch_bytes: u64, classes: &[SlotClass]) -> Result<Limits, String> {
    plan_with_mtp(
        weights_bytes,
        pass_scratch_bytes,
        classes,
        false,
        HeadFormat::Bf16,
        KvFormat::F32,
    )
}

/// Build validated `nagaya_abi::Limits` with optional MTP drafting (`Capability::Drafts`, `"mtp"` term, `DraftLimits`).
pub fn plan_with_mtp(
    weights_bytes: u64,
    pass_scratch_bytes: u64,
    classes: &[SlotClass],
    mtp: bool,
    head: HeadFormat,
    kv: KvFormat,
) -> Result<Limits, String> {
    if weights_bytes == 0 {
        return Err("weights_bytes must be non-zero".to_owned());
    }
    if pass_scratch_bytes == 0 {
        return Err("pass_scratch_bytes must be non-zero".to_owned());
    }
    if classes.is_empty() {
        return Err("slot classes must not be empty".to_owned());
    }
    let mut pool_bytes = 0u64;
    let mut total_slots = 0u32;
    let mut slots = Vec::with_capacity(classes.len());
    for class in classes {
        if class.count == 0 {
            return Err("slot class count must be positive".to_owned());
        }
        if class.capacity == 0 || class.capacity > MAX_CONTEXT || !class.capacity.is_multiple_of(CAPACITY_STEP) {
            return Err(format!(
                "slot capacity {} must be a positive multiple of {CAPACITY_STEP} up to {MAX_CONTEXT}",
                class.capacity
            ));
        }
        let one_raw = context_bytes(class.capacity, kv);
        let one_declared = context_declared_bytes(class.capacity, kv);
        pool_bytes = pool_bytes
            .checked_add(
                one_declared
                    .checked_mul(u64::from(class.count))
                    .ok_or("pool bytes overflow")?,
            )
            .ok_or("pool bytes overflow")?;
        total_slots = total_slots.saturating_add(class.count);
        slots.push(SlotLimit {
            bytes: one_raw,
            count: class.count,
            tokens: u64::from(class.capacity),
        });
    }
    let max_segments = MAX_SEGMENTS.min(total_slots).max(1);
    let max_logit_rows = if mtp {
        max_segments.max(MAX_VERIFY_ROWS)
    } else {
        max_segments
    };
    let mut capabilities = vec![
        Capability::Parts,
        Capability::Coverage,
        Capability::Seal,
        Capability::Slots,
        Capability::Close,
        Capability::Control,
    ];
    if mtp {
        capabilities.push(Capability::Drafts);
    }
    let mut mandatory = vec![
        MandatoryTerm {
            name: "weights".to_owned(),
            tier: Tier::Device(0),
            bytes: weights_bytes,
            lifetime: Lifetime::Engine,
            kinds: vec![Kind::Read, Kind::Prefill, Kind::Decode],
        },
        MandatoryTerm {
            name: VISION_TERM.to_owned(),
            tier: Tier::Device(0),
            bytes: crate::vision::vision_declared_bytes(),
            lifetime: Lifetime::Engine,
            kinds: vec![Kind::Prefill],
        },
        MandatoryTerm {
            name: "pass_scratch".to_owned(),
            tier: Tier::Device(0),
            bytes: pass_scratch_bytes,
            lifetime: Lifetime::Engine,
            kinds: vec![Kind::Prefill, Kind::Decode],
        },
        MandatoryTerm {
            name: "context".to_owned(),
            tier: Tier::Device(0),
            bytes: pool_bytes,
            lifetime: Lifetime::Engine,
            kinds: vec![Kind::Prefill, Kind::Decode],
        },
        MandatoryTerm {
            name: CONTROL_TERM.to_owned(),
            tier: Tier::Device(0),
            bytes: crate::control::LIMIT.table_bytes(),
            lifetime: Lifetime::Engine,
            kinds: vec![Kind::Prefill, Kind::Decode],
        },
    ];
    if mtp {
        mandatory.push(MandatoryTerm {
            name: MTP_TERM.to_owned(),
            tier: Tier::Device(0),
            bytes: crate::mtp::mtp_declared_bytes(classes, head),
            lifetime: Lifetime::Engine,
            kinds: vec![Kind::Prefill, Kind::Decode],
        });
    }

    let limits = Limits {
        capabilities,
        parts: parts(kv),
        inputs: Inputs::TokensAndRows,
        devices: vec![0],
        stages: vec![Stage {
            device: 0,
            layers: 0..LAYERS,
            head: true,
        }],
        max_segments,
        max_pass_inputs: MAX_PASS_TOKENS,
        max_logit_rows,
        slots,
        max_quantum_ms: MAX_QUANTUM_MS,
        max_long_quantum_ms: None,
        memory: MemoryLimits {
            mandatory,
            elastic: Vec::<ElasticTerm>::new(),
        },
        chain: ChainLimits {
            max_depth: 0,
            delta_fraction: 0.0,
        },
        segments_exact: true,
        determinism: Determinism::Always,
        bit_dependence: Vec::new(),
        taps: vec![
            TapLimit {
                name: crate::control::RESIDUAL_TAP.to_owned(),
                conditions: Vec::new(),
            },
            TapLimit {
                name: crate::control::FOLD_TAP.to_owned(),
                conditions: Vec::new(),
            },
        ],
        checkpoint_grain: Some(CHECKPOINT_GRAIN),
        feed: None,
        residual_row_bytes: 0,
        control: Some(crate::control::LIMIT),
        layer_loops: None,
        cycles: None,
        drafts: mtp.then(draft_limits),
    };
    limits
        .check()
        .map_err(|e| format!("planned Limits failed ABI check: {e}"))?;
    Ok(limits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_head_enters_the_identity_and_the_default_says_bf16() {
        let build = crate::binding::Build {
            library_sha256: "sha256:00",
            compiler: "clang",
            hip: "hip",
        };
        let text = TextFacts {
            tokenizer_hash: "sha256:11".to_owned(),
            template: "t".to_owned(),
        };
        let id = |head| {
            identity_with_mtp(
                Path::new("/m/Qwen4"),
                4,
                &build,
                true,
                "spot-sha256:22",
                &text,
                "",
                true,
                head,
                KvFormat::F32,
            )
        };
        let (bf16, head8) = (id(HeadFormat::Bf16), id(HeadFormat::Int8G128));
        assert_ne!(bf16, head8);
        assert_eq!(bf16.numbers["head8"], "0");
        assert_eq!(head8.numbers["head8"], "1");
        assert_eq!(bf16.build["mtp_draft_head"], "e4m3-block128");
        assert_eq!(head8.build["mtp_draft_head"], "int8-g128");
        let setting = |i: &Identity| {
            i.bit_settings
                .iter()
                .find(|b| b.name == "QWEN4_HEAD8")
                .map(|b| (b.value.clone(), b.class))
        };
        assert_eq!(setting(&bf16), Some(("0".to_owned(), BitClass::Approx)));
        assert_eq!(setting(&head8), Some(("1".to_owned(), BitClass::Approx)));
    }

    #[test]
    fn state_byte_counts_match_abi_spec() {
        assert_eq!(GDN_STATE_BYTES, 62_914_560);
        assert_eq!(GDN_CONV_BYTES, 2_949_120);
        assert_eq!(PLE_CONV_BYTES, 294_912);
        assert_eq!(PLE_HIST_BYTES, 8);
        assert_eq!(MROPE_CURSOR_BYTES, 4);
        assert_eq!(FIXED_STATE_BYTES, 66_158_604);
        assert_eq!(KvFormat::F32.row_bytes(), 40_960);
        assert_eq!(KvFormat::F16.row_bytes(), 20_480);
        assert_eq!(IDX_ROW_BYTES, 5_120);
        assert_eq!(MROPE_POS_ROW_BYTES, 12);
        assert_eq!(IDX_POOLED_PER_TOKEN_BYTES, 1_280);
        assert_eq!(per_token_state_bytes(KvFormat::F32), 47_372);
        assert_eq!(per_token_state_bytes(KvFormat::F16), 26_892);
        assert_eq!(context_bytes(32_768, KvFormat::F32), 66_158_604 + 47_372 * 32_768);
        assert_eq!(context_bytes(262_144, KvFormat::F32), 66_158_604 + 47_372 * 262_144);
        assert_eq!(context_bytes(262_144, KvFormat::F16), 66_158_604 + 26_892 * 262_144);
    }

    #[test]
    fn f16_kv_halves_the_kv_bytes_of_the_slots_and_the_context_term() {
        let context_term = |kv| {
            let limits = limits_with_mtp(1 << 30, &DEFAULT_SLOT_CLASSES, false, HeadFormat::Bf16, kv).unwrap();
            let term = limits
                .memory
                .mandatory
                .iter()
                .find(|t| t.name == "context")
                .unwrap()
                .bytes;
            (term, limits)
        };
        let (f32_term, f32_limits) = context_term(KvFormat::F32);
        let (f16_term, f16_limits) = context_term(KvFormat::F16);
        // The default pool holds 2 * 32,768 + 2 * 262,144 tokens; f16 saves 20,480 bytes for each (11.25 GiB).
        assert_eq!(f32_term, 28_222_554_160);
        assert_eq!(f16_term, 16_142_958_640);
        assert_eq!(f32_term - f16_term, 589_824 * 20_480);
        for (one, two) in f32_limits.slots.iter().zip(&f16_limits.slots) {
            assert_eq!(one.bytes - two.bytes, one.tokens * 20_480);
        }
        assert_eq!(f32_limits.parts[3].dtype, Dtype::F32);
        assert_eq!(f16_limits.parts[3].dtype, Dtype::F16);
        for (index, part) in f16_limits.parts.iter().enumerate() {
            if index != 3 {
                assert_eq!(part, &f32_limits.parts[index], "only part 3 follows the KV format");
            }
        }
        // Rows of part 3 follow the format; the other cells parts do not.
        assert_eq!(row_bytes(3, KvFormat::F16), Some(20_480));
        assert_eq!(row_bytes(3, KvFormat::F32), Some(40_960));
        assert_eq!(row_bytes(4, KvFormat::F16), Some(IDX_ROW_BYTES));
        assert_eq!(coverage_of(3, 3 * 20_480, KvFormat::F16).end, 3);
        assert_eq!(coverage_of(3, 3 * 40_960, KvFormat::F32).end, 3);
        assert!(whole_read_problem(3, 0, 3, 3 * 20_480, KvFormat::F16).is_ok());
        assert!(whole_read_problem(3, 0, 3, 3 * 40_960, KvFormat::F16).is_err());
        assert!(whole_read_problem(3, 0, 3, 3 * 20_480, KvFormat::F32).is_err());
        // The binding check refuses an engine whose part 3 does not have the bytes of the format.
        let rows = |kv: KvFormat| {
            move |part: u32, n: u32| match part {
                3 => u64::from(n) * kv.row_bytes(),
                4 => u64::from(n) * IDX_ROW_BYTES,
                _ => u64::from(n) * MROPE_POS_ROW_BYTES,
            }
        };
        let fixed = |part: u32| match part {
            0 => GDN_STATE_BYTES,
            1 => GDN_CONV_BYTES,
            2 => PLE_CONV_BYTES,
            5 => PLE_HIST_BYTES,
            _ => MROPE_CURSOR_BYTES,
        };
        assert_eq!(parts_problem(KvFormat::F16, fixed, rows(KvFormat::F16)), None);
        assert_eq!(parts_problem(KvFormat::F32, fixed, rows(KvFormat::F32)), None);
        assert!(parts_problem(KvFormat::F16, fixed, rows(KvFormat::F32)).is_some());
    }

    #[test]
    fn f16_kv_enters_the_identity_and_its_digest() {
        let build = crate::binding::Build {
            library_sha256: "sha256:00",
            compiler: "clang",
            hip: "hip",
        };
        let text = TextFacts {
            tokenizer_hash: "sha256:11".to_owned(),
            template: "t".to_owned(),
        };
        let id = |kv| {
            identity_with_mtp(
                Path::new("/m/Qwen4"),
                4,
                &build,
                true,
                "spot-sha256:22",
                &text,
                "",
                false,
                HeadFormat::Bf16,
                kv,
            )
        };
        let (f32_id, f16_id) = (id(KvFormat::F32), id(KvFormat::F16));
        assert_eq!(f32_id.numbers["kv_f16"], "0");
        assert_eq!(f16_id.numbers["kv_f16"], "1");
        let setting = |i: &Identity| {
            i.bit_settings
                .iter()
                .find(|b| b.name == "QWEN4_KV_F16")
                .map(|b| (b.value.clone(), b.class))
        };
        assert_eq!(setting(&f32_id), Some(("0".to_owned(), BitClass::Approx)));
        assert_eq!(setting(&f16_id), Some(("1".to_owned(), BitClass::Approx)));
        // The store keys parked states by this digest, and quarantines a state whose digest is not the engine's.
        assert_ne!(
            nagaya_store::identity_digest(&f32_id),
            nagaya_store::identity_digest(&f16_id)
        );
    }

    #[test]
    fn default_plan_passes_abi_check_and_fits_strix_halo_112gib_pool() {
        // ~35.3 GiB text resident FP8 weights + 256 MiB provisional scratch + default pool (2x32K + 2x256K).
        let weights = 39_700_000_000u64;
        let scratch = 256 << 20;
        let limits = plan(weights, scratch, &DEFAULT_SLOT_CLASSES).expect("valid ABI Limits");
        let total_mandatory: u64 = limits.memory.mandatory.iter().map(|t| t.bytes).sum();
        let pool_112_gib = 112u64 << 30;
        assert!(
            total_mandatory < pool_112_gib,
            "total mandatory {total_mandatory} should fit inside 112 GiB pool {pool_112_gib}"
        );
    }

    #[test]
    fn rejects_invalid_slot_capacities() {
        assert!(
            plan(
                1024,
                1024,
                &[SlotClass {
                    count: 1,
                    capacity: 100
                }]
            )
            .is_err()
        );
        assert!(
            plan(
                1024,
                1024,
                &[SlotClass {
                    count: 1,
                    capacity: MAX_CONTEXT + 256
                }]
            )
            .is_err()
        );
        assert!(
            plan(
                1024,
                1024,
                &[SlotClass {
                    count: 0,
                    capacity: 256
                }]
            )
            .is_err()
        );
    }
}
