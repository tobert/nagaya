//! CPU-group engine for `google/embeddinggemma-2` (spec 3.2c, 8.1, 11.10; engine-abi "Embedding").
//!
//! Keeps text-tower matrix weights and `embed_tokens.weight` packed in BF16 in host memory, widens to `f32` in
//! registers during fixed 8-lane non-FMA dot products, and runs on a persistent `threads`-worker pool inheriting the
//! calling thread's CPU affinity mask.

pub mod canary;
pub mod engine;
pub mod isa;
pub mod kernels;
mod lanes;
pub mod plan;
mod pool;
pub mod safetensors;
pub mod spec;
pub mod weights;

pub use canary::OpenFailure;
pub use engine::{EmbeddingGemma2CpuEngine, Probes};
pub use plan::plan;
pub use spec::Config;
