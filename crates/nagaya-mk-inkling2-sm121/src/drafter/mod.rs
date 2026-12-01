//! The DFlash2 drafter of the GB10 Inkling 2 engine (`incoai/Inkling-2-Mini-DFlash2`, rev 4f9088ea; DFlash2 design,
//! stages c to f).
//!
//! `config` checks the drafter's folder and holds its sizes, `memory` the device bytes that the plan counts, and
//! `context` the host state of the context ring: what a draft may read and which rows wait for their commit. None
//! needs a GPU. With the feature `cuda`, `weights` loads the drafter onto the device and `commit` runs the drafter's
//! ring: the commit of the rows of a trunk pass into the context ring of their slot, and the draft of a block. `draft`
//! holds the layout of the draft's buffers and its list (host logic, tested with no GPU), and with `cuda` its launch.

#[cfg(feature = "cuda")]
pub mod commit;
pub mod config;
pub mod context;
pub mod draft;
pub mod memory;
#[cfg(feature = "cuda")]
pub mod weights;
