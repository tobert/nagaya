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
pub use spec::{DEFAULT_SLOT_CLASSES, MAX_CONTEXT, SlotClass};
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

/// Planned `Limits` for `weights_bytes`, `classes`, an optional MTP drafter and the `lm_head` storage `head` with no
/// GPU or weight reads (spec 2.4). Give the `head` that `head_format()` reads, the one the engine opens with.
pub fn plan_with_mtp(
    weights_bytes: u64,
    classes: &[SlotClass],
    mtp: bool,
    head: HeadFormat,
) -> Result<nagaya_abi::Limits, String> {
    spec::limits_with_mtp(weights_bytes, classes, mtp, head)
}

/// The `lm_head` storage that the engine opens with, from `QWEN4_HEAD8` in the environment: unset or `0` keeps the
/// BF16 head, `1` stores it as `int8 g128` (moves output bits; part of the identity). Other values are refused.
pub fn head_format() -> Result<HeadFormat, Qwen4Error> {
    worker::head_format()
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
