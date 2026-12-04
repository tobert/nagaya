//! The Qwen4-35B-A3B-FP8 (`qwen4_moe`) megakernel engine for `gfx1151` unified memory (milestone 38,
//! docs/engine-abi.md "Qwen4").
//!
//! Host-side modules (`formats`, `ple`, `safetensors`, `spec`) build and run with no GPU and no ROCm toolchain.
//! Device kernels live behind `--features hip`.

pub mod formats;
pub mod ple;
pub mod safetensors;
pub mod spec;
