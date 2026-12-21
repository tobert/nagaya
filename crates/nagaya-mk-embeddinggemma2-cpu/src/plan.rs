//! Planning for the CPU-group EmbeddingGemma 2 engine (spec 2.4, 3.2c).
//!
//! `plan` reads only `config.json` and the `model.safetensors` JSON header (never weight payload bytes) and computes
//! host memory strictly from `threads` (never from the calling thread's CPU affinity mask).

use nagaya_abi::{
    Capability, ChainLimits, Determinism, Inputs, Kind, Lifetime, Limits, MandatoryTerm, MemoryLimits, Tier,
};

use crate::safetensors::SafeTensorsHeader;
use crate::spec::*;
use crate::weights::header_weight_bytes;

/// Upper bound of one `MAX_TOKENS` embed quantum in milliseconds (D8). Will be updated from measured release timing
/// if needed; generous initial bound keeps single-pass CPU execution safely inside the watchdog.
pub const MAX_QUANTUM_MS: u32 = 30_000;

/// Small fixed overhead for worker stacks/structures and metadata buffers.
const SMALL_BYTES: u64 = 16 << 10;

/// Bytes of reusable activation buffers allocated inside the engine for `max_tokens`.
pub fn activation_bytes(max_tokens: usize) -> u64 {
    let wide = HEADS * FULL.head_dim.max(SLIDING.head_dim);
    let kv = (FULL.kv_heads * FULL.head_dim).max(SLIDING.kv_heads * SLIDING.head_dim);
    let f32_elems =
        max_tokens * (HIDDEN + HIDDEN + wide + kv + kv + wide + HIDDEN + INTERMEDIATE + LAYERS * PER_LAYER + DIMENSION);
    let rope_elems = max_tokens * (SLIDING.head_dim / 2 + FULL.head_dim / 2) * 2;
    4 * (f32_elems + rope_elems) as u64
}

/// Per-worker scratch bytes during bidirectional attention (`scores` + `probs` buffers of length `max_tokens`).
pub fn worker_scratch_bytes(max_tokens: usize, threads: usize) -> u64 {
    let per_worker = (max_tokens * 2 * 4) as u64 + 64;
    threads.max(1) as u64 * per_worker
}

/// Total host memory term (`"weights-and-scratch"`) declared for `weights_bytes` and `threads`.
pub fn host_bytes_for(weights_bytes: u64, threads: usize) -> u64 {
    weights_bytes + activation_bytes(MAX_TOKENS) + worker_scratch_bytes(MAX_TOKENS, threads) + SMALL_BYTES
}

/// Reads only the safetensors header of `config.model_dir` and returns the weight bytes held in host memory.
pub fn weights_bytes(config: &Config) -> Result<u64, String> {
    let header = SafeTensorsHeader::read(&config.model_dir.join(WEIGHTS_FILE))?;
    header_weight_bytes(&header)
}

/// Returns the `Limits` for a validated checkpoint weight size and CPU-group thread budget.
pub fn limits(weights_bytes: u64, threads: usize) -> Limits {
    Limits {
        capabilities: vec![Capability::Embedding, Capability::Close],
        parts: Vec::new(),
        inputs: Inputs::Tokens,
        devices: Vec::new(),
        stages: Vec::new(),
        max_segments: 0,
        max_pass_inputs: 0,
        max_logit_rows: 0,
        slots: Vec::new(),
        max_quantum_ms: MAX_QUANTUM_MS,
        max_long_quantum_ms: None,
        memory: MemoryLimits {
            mandatory: vec![MandatoryTerm {
                name: "weights-and-scratch".to_owned(),
                tier: Tier::Host,
                bytes: host_bytes_for(weights_bytes, threads),
                lifetime: Lifetime::Engine,
                kinds: vec![Kind::Embed],
            }],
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
        feed: None,
        layer_loops: None,
        cycles: None,
        drafts: None,
    }
}

/// Plans the CPU engine from `config.json` and the `model.safetensors` header alone (no weight payload bytes read).
pub fn plan(config: &Config, threads: usize) -> Result<Limits, String> {
    check_config(&config.model_dir)?;
    let bytes = weights_bytes(config)?;
    Ok(limits(bytes, threads.max(1)))
}
