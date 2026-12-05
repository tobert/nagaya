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
mod pass;
pub mod ple;
pub mod safetensors;
mod schedule;
pub mod spec;
mod stage;
mod worker;

pub use canary::CanaryCheck;
pub use engine::{Hold, Qwen4Engine, describe, describe_with, hold, hold_with, open, open_with, open_with_classes};
pub use spec::{DEFAULT_SLOT_CLASSES, MAX_CONTEXT, SlotClass};
pub use worker::{ClassReading, Qwen4Error, Qwen4ErrorKind, Qwen4Paths};

/// Memory and checkpoint pre-check before opening the engine with `DEFAULT_SLOT_CLASSES` (spec 3.3b).
pub fn open_problem(freed_bytes: u64) -> Option<String> {
    open_problem_with(&DEFAULT_SLOT_CLASSES, freed_bytes)
}

/// Memory and checkpoint pre-check before opening the engine with custom `classes` (spec 3.3b).
pub fn open_problem_with(classes: &[SlotClass], freed_bytes: u64) -> Option<String> {
    match Qwen4Paths::from_env() {
        Ok(paths) => worker::open_problem(&paths, classes, freed_bytes),
        Err(error) => Some(error.message().to_owned()),
    }
}

/// Memory and checkpoint pre-check with explicit `paths` and `classes` (spec 3.3b).
pub fn open_problem_for(paths: &Qwen4Paths, classes: &[SlotClass], freed_bytes: u64) -> Option<String> {
    worker::open_problem(paths, classes, freed_bytes)
}

/// Planned `Limits` for `weights_bytes` and `classes` with no GPU or weight reads (spec 2.4).
pub fn plan(weights_bytes: u64, classes: &[SlotClass]) -> Result<nagaya_abi::Limits, String> {
    spec::limits(weights_bytes, classes)
}

/// Exact deterministic byte size of the sealed Qwen4 weight arena.
pub fn planned_arena_bytes() -> u64 {
    arena::planned_arena_bytes()
}
