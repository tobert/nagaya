//! Architecture constants, `config.json` validation, state part shapes, and `Limits` planner for
//! `nagaya-mk-qwen4-gfx1151` (`Qwen/Qwen4-35B-A3B-FP8`, docs/engine-abi.md "Qwen4").
//!
//! Everything here runs on the host with no GPU and no ROCm toolchain.

use nagaya_abi::{
    Capability, ChainLimits, CoverageSpan, Determinism, Dtype, ElasticTerm, Inputs, Kind, Lifetime, Limits,
    MandatoryTerm, MemoryLimits, PartKind, PartLimits, SlotLimit, Stage, Tier,
};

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
pub const CAPACITY_STEP: u32 = 256;
pub const CHECKPOINT_GRAIN: u64 = 256;

/// Longest declared quantum in milliseconds (provisional until measured on gfx1151).
pub const MAX_QUANTUM_MS: u32 = 10_000;

/// Fixed state bytes per slot.
pub const GDN_STATE_BYTES: u64 =
    4 * (GDN_LAYERS as u64) * (GDN_V_HEADS as u64) * (GDN_HEAD_DIM as u64) * (GDN_HEAD_DIM as u64);
pub const GDN_CONV_BYTES: u64 = 4 * (GDN_LAYERS as u64) * ((GDN_CONV_KERNEL - 1) as u64) * (GDN_CONV_DIM as u64);
pub const PLE_CONV_BYTES: u64 = 4 * (PLE_CONV_STATE_LEN as u64) * (HC_DIM as u64);
pub const PLE_HIST_BYTES: u64 = 8;

/// Per-token cells/derived bytes per slot.
pub const KV_ROW_BYTES: u64 = 4 * (QSA_LAYERS as u64) * 2 * (QSA_KV_HEADS as u64) * (QSA_HEAD_DIM as u64); // 40_960
pub const IDX_ROW_BYTES: u64 = 4 * (QSA_LAYERS as u64) * (IDX_HEAD_DIM as u64); // 5_120
pub const IDX_POOLED_PER_TOKEN_BYTES: u64 = IDX_ROW_BYTES / (IDX_COMPRESS_RATIO as u64); // 1_280

/// Total fixed state bytes per slot (66,158,600 bytes ~= 63.1 MiB).
pub const FIXED_STATE_BYTES: u64 = GDN_STATE_BYTES + GDN_CONV_BYTES + PLE_CONV_BYTES + PLE_HIST_BYTES;

/// Per-token state bytes per slot (47,360 bytes = 46.25 KiB).
pub const PER_TOKEN_STATE_BYTES: u64 = KV_ROW_BYTES + IDX_ROW_BYTES + IDX_POOLED_PER_TOKEN_BYTES;

/// One slot class in a placement plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotClass {
    pub count: u32,
    pub capacity: u32,
}

/// Default long-context slot pool for 128 GB Strix Halo (`gfx1151`, 112 GiB pool):
/// 4 short slots of 16,384 tokens + 2 deep persistent-agent slots of 262,144 tokens (~26.5 GiB total).
pub const DEFAULT_SLOT_CLASSES: [SlotClass; 2] = [
    SlotClass {
        count: 4,
        capacity: 16_384,
    },
    SlotClass {
        count: 2,
        capacity: 262_144,
    },
];

/// Exact device state bytes for one context slot of `capacity` tokens.
pub fn context_bytes(capacity: u32) -> u64 {
    FIXED_STATE_BYTES + PER_TOKEN_STATE_BYTES * u64::from(capacity)
}

/// The 7 state parts of `mk-qwen4-gfx1151` (`docs/engine-abi.md` "Qwen4").
pub fn parts() -> Vec<PartLimits> {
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
            dtype: Dtype::F32,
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
            name: "idx_pooled".to_owned(),
            kind: PartKind::Derived,
            dtype: Dtype::F32,
            shape: vec![u64::from(QSA_LAYERS), u64::from(IDX_HEAD_DIM)],
            block_format: None,
            stage: 0,
        },
    ]
}

/// Bytes of one row of a cells part (`kv` = part 3, `idx_keys` = part 4).
pub fn row_bytes(part: usize) -> Option<u64> {
    match part {
        3 => Some(KV_ROW_BYTES),
        4 => Some(IDX_ROW_BYTES),
        _ => None,
    }
}

/// Positions covered by `len` bytes of `part`.
pub fn coverage_of(part: usize, len: usize) -> CoverageSpan {
    let Some(row) = row_bytes(part) else {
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

/// Build validated `nagaya_abi::Limits` for `mk-qwen4-gfx1151` from planned weight bytes, scratch bytes, and slot classes.
pub fn plan(weights_bytes: u64, pass_scratch_bytes: u64, classes: &[SlotClass]) -> Result<Limits, String> {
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
        let one = context_bytes(class.capacity);
        pool_bytes = pool_bytes
            .checked_add(one.checked_mul(u64::from(class.count)).ok_or("pool bytes overflow")?)
            .ok_or("pool bytes overflow")?;
        slots.push(SlotLimit {
            bytes: one,
            count: class.count,
            tokens: u64::from(class.capacity),
        });
    }

    let limits = Limits {
        capabilities: vec![Capability::Parts, Capability::Coverage, Capability::Slots],
        parts: parts(),
        inputs: Inputs::Tokens,
        devices: vec![0],
        stages: vec![Stage {
            device: 0,
            layers: 0..LAYERS,
            head: true,
        }],
        max_segments: MAX_SEGMENTS,
        max_pass_inputs: MAX_PASS_TOKENS,
        max_logit_rows: MAX_SEGMENTS,
        slots,
        max_quantum_ms: MAX_QUANTUM_MS,
        max_long_quantum_ms: None,
        memory: MemoryLimits {
            mandatory: vec![
                MandatoryTerm {
                    name: "weights".to_owned(),
                    tier: Tier::Device(0),
                    bytes: weights_bytes,
                    lifetime: Lifetime::Engine,
                    kinds: vec![Kind::Read, Kind::Prefill, Kind::Decode],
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
            ],
            elastic: Vec::<ElasticTerm>::new(),
        },
        chain: ChainLimits {
            max_depth: 0,
            delta_fraction: 0.0,
        },
        segments_exact: true,
        determinism: Determinism::Always,
        bit_dependence: Vec::new(),
        taps: Vec::new(),
        checkpoint_grain: Some(CHECKPOINT_GRAIN),
        feed: None,
        residual_row_bytes: 0,
        control: None,
        layer_loops: None,
        cycles: None,
        drafts: None,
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
    fn state_byte_counts_match_abi_spec() {
        assert_eq!(GDN_STATE_BYTES, 62_914_560);
        assert_eq!(GDN_CONV_BYTES, 2_949_120);
        assert_eq!(PLE_CONV_BYTES, 294_912);
        assert_eq!(PLE_HIST_BYTES, 8);
        assert_eq!(FIXED_STATE_BYTES, 66_158_600);
        assert_eq!(KV_ROW_BYTES, 40_960);
        assert_eq!(IDX_ROW_BYTES, 5_120);
        assert_eq!(IDX_POOLED_PER_TOKEN_BYTES, 1_280);
        assert_eq!(PER_TOKEN_STATE_BYTES, 47_360);
        assert_eq!(context_bytes(32_768), 66_158_600 + 47_360 * 32_768);
        assert_eq!(context_bytes(262_144), 66_158_600 + 47_360 * 262_144);
    }

    #[test]
    fn default_plan_passes_abi_check_and_fits_strix_halo_112gib_pool() {
        // ~37 GiB text resident FP8 weights + 256 MiB provisional scratch + default pool (4x16K + 2x256K).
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
