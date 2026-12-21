//! Startup canary for the CPU-group EmbeddingGemma 2 engine (spec 8.1).
//!
//! Runs two deterministic token sequences through `embed` at `open` and verifies the SHA-256 of their exact `f32`
//! bit patterns against `RECORDS` keyed by `checkpoint_digest`. Because the CPU engine is bit-exact across thread
//! counts and instruction sets (spec 3.2c, 8.5), no machine identifier is needed in the table key.

use sha2::{Digest, Sha256};

use crate::spec::DIMENSION;

/// Tag prefixed to the hashed canary bytes. Bump whenever the canary inputs or hash layout change.
pub const TAG: &[u8] = b"nagaya embeddinggemma2 cpu canary v1";

/// Target name reported in canary refusal diagnostics.
pub const TARGET: &str = "cpu";

/// Lengths of the two fixed canary token sequences.
pub const LENGTHS: [usize; 2] = [7, 37];

/// Known `(checkpoint_digest, canary_hash)` records.
/// Recorded 2026-12-21 for `google/embeddinggemma-2`; verified bit-identical across 1 and 4 threads.
pub const RECORDS: &[(&str, &str)] = &[(
    "blake3:da8da826755fb09b1ebdbff6bbede56f8789cc27ece21af097d82f0cd8113f9f",
    "sha256:801694dbec7cd85fe03097833d26ff5b62d5edc755f829bae1b70a8126d8f22f",
)];

/// Deterministic token sequence `index` of length `LENGTHS[index]`: `<bos>` (2), LCG-generated ids, `<eos>` (1).
pub fn input(index: usize) -> Vec<u32> {
    let n = LENGTHS[index];
    let mut state: u32 = 0x517c_c1b7 ^ (index as u32).wrapping_mul(0x9e37_79b9);
    let mut ids = Vec::with_capacity(n);
    ids.push(2);
    for _ in 0..n - 2 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ids.push(1000 + (state >> 8) % 200_000);
    }
    ids.push(1);
    ids
}

/// SHA-256 hash over `TAG` and the exact little-endian `f32` bits of each canary output vector.
pub fn hash(outputs: &[Vec<f32>]) -> String {
    assert_eq!(
        outputs.len(),
        LENGTHS.len(),
        "canary requires {} outputs",
        LENGTHS.len()
    );
    let mut h = Sha256::new();
    h.update(TAG);
    for (out, &len) in outputs.iter().zip(&LENGTHS) {
        assert_eq!(out.len(), DIMENSION, "canary output must have {DIMENSION} values");
        h.update((len as u32).to_le_bytes());
        for v in out {
            h.update(v.to_le_bytes());
        }
    }
    format!("sha256:{:x}", h.finalize())
}

/// Reason a canary verification rejected engine startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    NoRecord {
        target: &'static str,
        checkpoint: String,
        measured: String,
    },
    Mismatch {
        target: &'static str,
        checkpoint: String,
        record: String,
        measured: String,
    },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::NoRecord {
                target,
                checkpoint,
                measured,
            } => write!(
                f,
                "the EmbeddingGemma 2 canary has no record for checkpoint {checkpoint} on {target}; it measured \
                 {measured}. If these bits are intended, add (\"{checkpoint}\", \"{measured}\") to RECORDS in \
                 crates/nagaya-mk-embeddinggemma2-cpu/src/canary.rs (spec 8.1)"
            ),
            Refusal::Mismatch {
                target,
                checkpoint,
                record,
                measured,
            } => write!(
                f,
                "the EmbeddingGemma 2 canary for checkpoint {checkpoint} on {target} gave {measured}, and its record \
                 is {record}: the build or environment changed the bits. Do not serve it. If intended, update RECORDS \
                 in a commit documenting the bit change (spec 8.1)"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// Why opening the CPU engine failed.
#[derive(Debug)]
pub enum OpenFailure {
    Canary(Refusal),
    Other(String),
}

impl std::fmt::Display for OpenFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenFailure::Canary(r) => r.fmt(f),
            OpenFailure::Other(m) => f.write_str(m),
        }
    }
}

/// Checks `measured` against `table` for `checkpoint`.
pub fn verify(table: &[(&str, &str)], target: &'static str, checkpoint: &str, measured: &str) -> Result<(), Refusal> {
    match table.iter().find(|(c, _)| *c == checkpoint) {
        None => Err(Refusal::NoRecord {
            target,
            checkpoint: checkpoint.to_owned(),
            measured: measured.to_owned(),
        }),
        Some((_, rec)) if *rec == measured => Ok(()),
        Some((_, rec)) => Err(Refusal::Mismatch {
            target,
            checkpoint: checkpoint.to_owned(),
            record: (*rec).to_owned(),
            measured: measured.to_owned(),
        }),
    }
}

/// Returns the recorded canary hash for `checkpoint`, if present.
pub fn record<'a>(table: &[(&str, &'a str)], checkpoint: &str) -> Option<&'a str> {
    table.iter().find(|(c, _)| *c == checkpoint).map(|(_, r)| *r)
}
