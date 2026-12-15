//! The Qwen4-35B-A3B-FP8 (`qwen4_moe`) megakernel engine for `gfx1151` unified memory (milestone 38,
//! docs/engine-abi.md "Qwen4").
//!
//! Host-side modules (`formats`, `ple`, `safetensors`, `spec`, `host`, `canary`, `control`, `pass`, `schedule`)
//! build and test with no GPU and no ROCm toolchain. Device kernels in `hip/` link statically behind `--features hip`.

pub mod arena;
mod binding;
pub mod canary;
mod context;
pub mod control;
mod cuts;
mod engine;
pub mod formats;
mod gpu_host;
pub mod host;
pub mod lab;
pub mod media;
pub mod mtp;
mod pass;
pub mod ple;
mod profile;
pub mod safetensors;
mod schedule;
pub mod spec;
mod stage;
pub mod vision;
mod worker;

pub use arena::HeadFormat;
pub use canary::CanaryCheck;
pub use engine::{
    Hold, Qwen4Engine, describe, describe_with, describe_with_mtp, hold, hold_with, hold_with_mtp, open, open_with,
    open_with_classes, open_with_mtp,
};
pub use spec::{DEFAULT_SLOT_CLASSES, KvFormat, MAX_CONTEXT, SlotClass};
pub use worker::{ClassReading, Qwen4Error, Qwen4ErrorKind, Qwen4Paths};

/// Memory and checkpoint pre-check before opening the engine with `DEFAULT_SLOT_CLASSES` (spec 3.3b).
pub fn open_problem(freed_bytes: u64) -> Option<String> {
    open_problem_with(&DEFAULT_SLOT_CLASSES, freed_bytes)
}

/// Memory and checkpoint pre-check before opening the engine with custom `classes` (spec 3.3b).
pub fn open_problem_with(classes: &[SlotClass], freed_bytes: u64) -> Option<String> {
    match Qwen4Paths::from_env() {
        Ok(paths) => worker::open_problem(&paths, classes, freed_bytes, false),
        Err(error) => Some(error.message().to_owned()),
    }
}

/// Memory and checkpoint pre-check with explicit `paths` and `classes` (spec 3.3b).
pub fn open_problem_for(paths: &Qwen4Paths, classes: &[SlotClass], freed_bytes: u64) -> Option<String> {
    worker::open_problem(paths, classes, freed_bytes, false)
}

/// Memory and checkpoint pre-check with explicit `paths`, `classes`, and optional MTP drafter (spec 3.3b).
pub fn open_problem_with_mtp(paths: &Qwen4Paths, classes: &[SlotClass], freed_bytes: u64, mtp: bool) -> Option<String> {
    worker::open_problem(paths, classes, freed_bytes, mtp)
}

/// Planned `Limits` for `weights_bytes` and `classes` with no GPU or weight reads (spec 2.4), BF16 `lm_head`.
pub fn plan(weights_bytes: u64, classes: &[SlotClass]) -> Result<nagaya_abi::Limits, String> {
    spec::limits(weights_bytes, classes)
}

/// Planned `Limits` for `weights_bytes`, `classes`, an optional MTP drafter, the `lm_head` storage `head` and the K
/// and V storage `kv` with no GPU or weight reads (spec 2.4). Give the `head` that `head_format()` reads and the `kv`
/// that `kv_format()` reads, the ones the engine opens with.
pub fn plan_with_mtp(
    weights_bytes: u64,
    classes: &[SlotClass],
    mtp: bool,
    head: HeadFormat,
    kv: KvFormat,
) -> Result<nagaya_abi::Limits, String> {
    spec::limits_with_mtp(weights_bytes, classes, mtp, head, kv)
}

/// The `lm_head` storage that the engine opens with, from `QWEN4_HEAD8` in the environment: unset or `0` keeps the
/// BF16 head, `1` stores it as `int8 g128` (moves output bits; part of the identity). Other values are refused.
pub fn head_format() -> Result<HeadFormat, Qwen4Error> {
    worker::head_format()
}

/// The storage of the attention K and V cells that the engine opens with, from `QWEN4_KV_F16` in the environment:
/// unset or `0` keeps `f32`, `1` stores `f16` (half the slot bytes of K and V; moves output bits; part of the
/// identity). Other values are refused.
pub fn kv_format() -> Result<KvFormat, Qwen4Error> {
    worker::kv_format()
}

/// GPU check of the FP8 weight expansion of the routed-expert matmul: for each E4M3FN code 0..=255, the f16 bits
/// of the per-byte reference conversion (`[0]`) and of the packed conversion (`[1]`). NaN codes 0x7f and 0xff have
/// no defined result (the arena rejects them at load). Uses the GPU: run it only when the GPU is free.
#[cfg(feature = "hip")]
pub fn fp8_expand_device_check() -> Result<Vec<[u16; 2]>, String> {
    binding::fp8_expand_check()
}

/// GPU check of the `INT8_G128` matmul of the 8-bit `lm_head`: returns `y[t, n]` (row-major `[t, n]`) that `op_mm`
/// computes for int8 `codes` (`[n, 2048]`), f16 `scales` (`[n, 16]`, bits) and activations `x` (`[t, 2048]`) on
/// `grid` workgroups. `n` must be a multiple of 16. Compare with `host::int8_g128_dot`. Uses the GPU: run it only
/// when the GPU is free.
#[cfg(feature = "hip")]
pub fn mm_int8_device_check(codes: &[u8], scales: &[u16], x: &[f32], grid: u32) -> Result<Vec<f32>, String> {
    binding::mm_int8_check(codes, scales, x, grid)
}

/// GPU check of the conversions of the f16 K and V cells (`QWEN4_KV_F16=1`): the f16 bits that the attention prep
/// stage stores for each value of `x` (at most 65,536), and the f32 bits that the attend stage reads for each of the
/// 65,536 f16 codes. Compare with `formats::f32_to_f16_rne` and `formats::f16_to_f32`. Uses the GPU: run it only
/// when the GPU is free.
#[cfg(feature = "hip")]
pub fn kv_f16_convert_device_check(x: &[f32]) -> Result<(Vec<u16>, Vec<u32>), String> {
    binding::kv_f16_convert_check(x)
}

/// GPU check of the attention prep stage of one layer for `t` tokens from position `p0`: runs it into f32 cells and
/// into f16 cells and returns both (`[p0 + t, 1024]`: f32 values, f16 bits). `k_raw` and `v_raw` are `[t, 512]`,
/// `k_gamma` `[256]`, `inv_freq` `[32]`; the other prep inputs are zero. The f16 cells must be
/// `formats::kv_f16` of the f32 cells. Uses the GPU: run it only when the GPU is free.
#[cfg(feature = "hip")]
pub fn kv_f16_prep_device_check(
    p0: u32,
    k_raw: &[f32],
    v_raw: &[f32],
    k_gamma: &[f32],
    inv_freq: &[f32],
    grid: u32,
) -> Result<(Vec<f32>, Vec<u16>), String> {
    binding::kv_f16_prep_check(p0, k_raw, v_raw, k_gamma, inv_freq, grid)
}

/// GPU check of the attention attend stage of one layer on f32 cells and on f16 cells (`[cells, 1024]` each; the f32
/// cells hold the f16 values widened): returns the outputs `[t, 4096]` of both, which must be bit-identical. Token
/// `i` of `q` and `gate` (`[t, 4096]`) attends to the first `sel_count[i]` cells of `sel[i * max_sel ..]`. Uses the
/// GPU: run it only when the GPU is free.
#[cfg(feature = "hip")]
#[allow(clippy::too_many_arguments)]
pub fn kv_f16_attend_device_check(
    cells32: &[f32],
    cells16: &[u16],
    q: &[f32],
    gate: &[f32],
    sel: &[i32],
    sel_count: &[u32],
    max_sel: u32,
    grid: u32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    binding::kv_f16_attend_check(cells32, cells16, q, gate, sel, sel_count, max_sel, grid)
}

/// Exact deterministic byte size of the sealed Qwen4 weight arena with `lm_head` stored as `head`.
pub fn planned_arena_bytes(head: HeadFormat) -> u64 {
    arena::planned_arena_bytes(head)
}

/// Exact deterministic byte size of the sealed Qwen4 MTP weight arena when the main `lm_head` is stored as `head`.
pub fn planned_mtp_arena_bytes(head: HeadFormat) -> u64 {
    arena::planned_mtp_arena_bytes(head)
}

/// Exact deterministic byte size of the sealed Qwen4 vision weight arena (`model.visual.*`).
pub fn planned_vision_arena_bytes() -> u64 {
    arena::planned_vision_arena_bytes()
}
