//! The DFlash2 drafter of the GB10 Inkling 2 engine (`incoai/Inkling-2-Mini-DFlash2`, rev 4f9088ea; DFlash2 design,
//! stages c to f).
//!
//! `config` checks the drafter's folder and holds its sizes, and `context` the host state of the context ring: what a
//! draft may read and which rows wait for their commit. Neither needs a GPU. With the feature `cuda`, `weights` loads
//! the drafter onto the device and `commit` runs the drafter's ring: the commit of the rows of a trunk pass into the
//! context ring of their slot.

#[cfg(feature = "cuda")]
pub mod commit;
pub mod config;
pub mod context;
#[cfg(feature = "cuda")]
pub mod weights;
