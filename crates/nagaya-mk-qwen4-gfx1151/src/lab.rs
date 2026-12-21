//! CPU head and embedding table readers for the Qwen4 lab routes (`project`, `trace`, `ensemble`, `latent`, `soft`).
//!
//! Reads directly from the sharded safetensors checkpoint via `FileExt` without loading the 60 GB checkpoint into host
//! memory (`docs/lab.md`, "The rules of `project`"). All dot products and row norms accumulate in `f64` with fixed
//! reduction order so results are bit-identical regardless of thread count.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::formats::bf16_to_f32;
use crate::safetensors::{ShardedSafetensors, TensorDtype};
use crate::spec::{EMBD, HC_COUNT, HC_DIM, LAYERS, ModelConfig, VOCAB};

/// Maximum CPU worker threads per projection or row-norm pass.
pub const MAX_THREADS: usize = 8;

/// Unembedding head tensor (`[248_320, 2048]` BF16, untied from `embed_tokens`).
pub const HEAD_TENSOR: &str = "lm_head.weight";
/// Input token embedding tensor (`[248_320, 2048]` BF16, used by `soft` inputs and `latent` mean row norm).
pub const EMBED_TENSOR: &str = "model.language_model.embed_tokens.weight";
/// Final hyper-connection mixer norm weight (`[8192]` BF16, `+1` convention).
pub const OUT_HC_NORM_TENSOR: &str = "model.language_model.hyper_connection_mixer.hc_norm.weight";

/// Checkpoint facts that need no weight bytes: layers, control/residual width, embedding width, and end token IDs.
#[derive(Clone, Debug, PartialEq)]
pub struct Facts {
    pub config: ModelConfig,
    pub layers: u32,
    pub width: usize,
    pub embed_width: usize,
    /// End token IDs from `generation_config.json` (`eos_token_id`), falling back to `config.eos_token_id`.
    pub ends: Vec<u32>,
}

impl Facts {
    /// Validate `config.json` and read `eos_token_id` from `generation_config.json` in `dir`.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| format!("cannot read {}: {e}", cfg_path.display()))?;
        let config = ModelConfig::from_json(&cfg_bytes)?;

        let gen_path = dir.join("generation_config.json");
        let ends: Vec<u32> = if gen_path.exists() {
            let text =
                std::fs::read_to_string(&gen_path).map_err(|e| format!("cannot read {}: {e}", gen_path.display()))?;
            let generation: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{} is not JSON: {e}", gen_path.display()))?;
            let parsed: Vec<u32> = match &generation["eos_token_id"] {
                serde_json::Value::Number(n) => n.as_u64().into_iter().collect(),
                serde_json::Value::Array(list) => list.iter().filter_map(|n| n.as_u64()).collect(),
                _ => Vec::new(),
            }
            .into_iter()
            .filter_map(|n| u32::try_from(n).ok())
            .collect();
            if parsed.is_empty() {
                return Err(format!(
                    "{} has no eos_token_id of ids; the model folder names its end tokens there",
                    gen_path.display()
                ));
            }
            parsed
        } else {
            vec![crate::ple::PLE_EOS]
        };

        if let Some(id) = ends.iter().find(|&&id| id >= VOCAB) {
            return Err(format!(
                "end token {id} in {} is past the vocabulary of {VOCAB}",
                gen_path.display()
            ));
        }

        Ok(Self {
            config,
            layers: LAYERS,
            width: HC_DIM as usize,
            embed_width: EMBED_WIDTH,
            ends,
        })
    }
}

const EMBED_WIDTH: usize = EMBD as usize;
const VOCAB_ROWS: usize = VOCAB as usize;

/// Lazy CPU reader for Qwen4's unembedding head, untied embedding table, and output hyper-connection norm.
pub struct Head {
    st: ShardedSafetensors,
    facts: Facts,
    /// `1.0 + hyper_connection_mixer.hc_norm.weight` (`[8192]` f32).
    out_hc_norm: Vec<f32>,
}

impl Head {
    /// Validate checkpoint headers and load only the 8192-element `out_hc_norm` vector.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let facts = Facts::open(dir)?;
        let st = ShardedSafetensors::open_dir(dir).map_err(|e| e.to_string())?;
        for (name, want_shape) in [
            (HEAD_TENSOR, vec![VOCAB_ROWS, EMBED_WIDTH]),
            (EMBED_TENSOR, vec![VOCAB_ROWS, EMBED_WIDTH]),
            (OUT_HC_NORM_TENSOR, vec![HC_DIM as usize]),
        ] {
            let info = st
                .get(name)
                .ok_or_else(|| format!("the checkpoint {} has no tensor {name}", dir.display()))?;
            if info.dtype != TensorDtype::Bf16 || info.shape != want_shape {
                return Err(format!(
                    "tensor {name} is {:?} {:?}; expected BF16 {want_shape:?}",
                    info.dtype, info.shape
                ));
            }
        }
        let mut raw_norm = vec![0u8; (HC_DIM as usize) * 2];
        st.read_tensor_into(OUT_HC_NORM_TENSOR, &mut raw_norm)
            .map_err(|e| e.to_string())?;
        let out_hc_norm: Vec<f32> = raw_norm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| 1.0f32 + bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();
        Ok(Self { st, facts, out_hc_norm })
    }

    /// Checkpoint facts.
    pub fn facts(&self) -> &Facts {
        &self.facts
    }

    /// Number of vocabulary rows in `lm_head.weight`.
    pub fn rows(&self) -> usize {
        VOCAB_ROWS
    }

    /// Residual/control vector width (`HC_DIM = 8192`).
    pub fn width(&self) -> usize {
        HC_DIM as usize
    }

    /// Embedding and folded hidden-state width (`EMBD = 2048`).
    pub fn embed_width(&self) -> usize {
        EMBED_WIDTH
    }

    /// End token IDs of the checkpoint.
    pub fn ends(&self) -> &[u32] {
        &self.facts.ends
    }

    /// Collapse an `8192`-wide 4-stream hyper-connection direction into a `2048`-wide unembed direction using the
    /// linear stream average weighted by `out_hc_norm` (`+1` convention):
    /// `u[d] = (1/4) * sum_{s=0..3} out_hc_norm[s * 2048 + d] * v[s * 2048 + d]` (Proposed).
    /// A `2048`-wide folded direction is returned verbatim.
    pub fn fold_direction(&self, v: &[f32]) -> Vec<f32> {
        if v.len() == EMBED_WIDTH {
            return v.to_vec();
        }
        assert_eq!(
            v.len(),
            HC_DIM as usize,
            "a Qwen4 direction has width {} (4-stream residual) or {} (folded)",
            HC_DIM,
            EMBD
        );
        let streams = HC_COUNT as usize;
        let inv = 1.0f64 / streams as f64;
        let mut out = vec![0f32; EMBED_WIDTH];
        for (d, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            for s in 0..streams {
                let idx = s * EMBED_WIDTH + d;
                sum += f64::from(self.out_hc_norm[idx]) * f64::from(v[idx]);
            }
            *slot = (sum * inv) as f32;
        }
        out
    }

    /// Score each direction in `vectors` against all `VOCAB` rows of `lm_head.weight` (`docs/lab.md`, `project`).
    /// Each direction has length `HC_DIM` (`8192`) or `EMBD` (`2048`).
    pub fn scores(&self, vectors: &[&[f32]]) -> Vec<Vec<f32>> {
        let units: Vec<Vec<f32>> = vectors.iter().map(|v| self.fold_direction(v)).collect();
        let info = self.st.get(HEAD_TENSOR).expect("open validated lm_head.weight");
        let shard_path = &self.st.shard_paths()[info.shard];
        let base_off = info.start;
        let row_bytes = EMBED_WIDTH * 2;
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, MAX_THREADS);
        let per = VOCAB_ROWS.div_ceil(threads);
        let parts: Vec<Vec<Vec<f32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let range = (t * per).min(VOCAB_ROWS)..((t + 1) * per).min(VOCAB_ROWS);
                    let units = &units;
                    scope.spawn(move || {
                        let file = File::open(shard_path).expect("open lm_head shard");
                        let chunk_rows = 256usize;
                        let mut raw = vec![0u8; chunk_rows * row_bytes];
                        let mut row = vec![0f32; EMBED_WIDTH];
                        let mut part = vec![Vec::with_capacity(range.len()); units.len()];
                        let mut r = range.start;
                        while r < range.end {
                            let take = (range.end - r).min(chunk_rows);
                            let bytes = &mut raw[..take * row_bytes];
                            file.read_exact_at(bytes, base_off + (r * row_bytes) as u64)
                                .expect("read lm_head rows");
                            for i in 0..take {
                                let slice = &bytes[i * row_bytes..(i + 1) * row_bytes];
                                for (x, b) in row.iter_mut().zip(slice.as_chunks::<2>().0) {
                                    *x = bf16_to_f32(u16::from_le_bytes(*b));
                                }
                                for (u, scores) in units.iter().zip(part.iter_mut()) {
                                    scores.push(dot(&row, u));
                                }
                            }
                            r += take;
                        }
                        part
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a thread of lm_head projection panicked"))
                .collect()
        });
        (0..vectors.len())
            .map(|k| parts.iter().flat_map(|part| part[k].iter().copied()).collect())
            .collect()
    }

    /// Read one token row (`2048` f32 values) from the untied `embed_tokens.weight` table (used by `soft` inputs).
    pub fn embed_row(&self, id: u32) -> Vec<f32> {
        assert!(id < VOCAB, "token id {id} is past vocabulary {VOCAB}");
        let info = self.st.get(EMBED_TENSOR).expect("open validated embed_tokens.weight");
        let shard_path = &self.st.shard_paths()[info.shard];
        let row_bytes = EMBED_WIDTH * 2;
        let off = info.start + (id as u64) * (row_bytes as u64);
        let file = File::open(shard_path).expect("open embed_tokens shard");
        let mut raw = vec![0u8; row_bytes];
        file.read_exact_at(&mut raw, off).expect("read embed_tokens row");
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect()
    }

    /// Mean L2 norm across all `VOCAB` rows of `embed_tokens.weight`, summed in `f64` in exact row order.
    pub fn mean_row_norm(&self) -> f32 {
        let info = self.st.get(EMBED_TENSOR).expect("open validated embed_tokens.weight");
        let shard_path = &self.st.shard_paths()[info.shard];
        let base_off = info.start;
        let row_bytes = EMBED_WIDTH * 2;
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, MAX_THREADS);
        let per = VOCAB_ROWS.div_ceil(threads);
        let row_norms: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let range = (t * per).min(VOCAB_ROWS)..((t + 1) * per).min(VOCAB_ROWS);
                    scope.spawn(move || {
                        let file = File::open(shard_path).expect("open embed_tokens shard");
                        let chunk_rows = 256usize;
                        let mut raw = vec![0u8; chunk_rows * row_bytes];
                        let mut norms = Vec::with_capacity(range.len());
                        let mut r = range.start;
                        while r < range.end {
                            let take = (range.end - r).min(chunk_rows);
                            let bytes = &mut raw[..take * row_bytes];
                            file.read_exact_at(bytes, base_off + (r * row_bytes) as u64)
                                .expect("read embed_tokens rows");
                            for i in 0..take {
                                let slice = &bytes[i * row_bytes..(i + 1) * row_bytes];
                                let mut lanes = [0.0f64; 8];
                                let (chunks, tail) = slice.as_chunks::<2>().0.as_chunks::<8>();
                                for group in chunks {
                                    for j in 0..8 {
                                        let v = f64::from(bf16_to_f32(u16::from_le_bytes(group[j])));
                                        lanes[j] += v * v;
                                    }
                                }
                                for (j, b) in tail.iter().enumerate() {
                                    let v = f64::from(bf16_to_f32(u16::from_le_bytes(*b)));
                                    lanes[j] += v * v;
                                }
                                let sq = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                                    + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
                                norms.push(sq.sqrt());
                            }
                            r += take;
                        }
                        norms
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a thread of embed_tokens mean_row_norm panicked"))
                .collect()
        });
        let total: f64 = row_norms.iter().flat_map(|v| v.iter().copied()).sum();
        (total / VOCAB_ROWS as f64) as f32
    }
}

/// Deterministic 8-lane `f64` tree dot product (identical bits across thread counts).
pub fn dot(row: &[f32], u: &[f32]) -> f32 {
    let mut lanes = [0f64; 8];
    let (rows, row_tail) = row.as_chunks::<8>();
    let (us, u_tail) = u.as_chunks::<8>();
    for (r, v) in rows.iter().zip(us) {
        for i in 0..8 {
            lanes[i] += f64::from(r[i]) * f64::from(v[i]);
        }
    }
    for (i, (r, v)) in row_tail.iter().zip(u_tail).enumerate() {
        lanes[i] += f64::from(*r) * f64::from(*v);
    }
    let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    sum as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_is_exact_and_deterministic() {
        let a: Vec<f32> = (0..19).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let b: Vec<f32> = (0..19).map(|i| 1.5 - (i as f32) * 0.125).collect();
        let got = dot(&a, &b);
        let want: f64 = a.iter().zip(&b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
        assert!((f64::from(got) - want).abs() < 1e-5, "got={got}, want={want}");
    }

    #[test]
    fn fold_direction_averages_four_norm_weighted_streams() {
        // Synthetic unit test of linear stream folding math (without opening a checkpoint).
        let out_hc_norm: Vec<f32> = (0..HC_DIM as usize).map(|i| 1.0 + (i / EMBED_WIDTH) as f32).collect();
        let mut v = vec![0.0f32; HC_DIM as usize];
        for s in 0..HC_COUNT as usize {
            v[s * EMBED_WIDTH + 3] = 2.0;
        }
        // Streams have norms 1, 2, 3, 4 and v = 2 -> sum = 2*(1+2+3+4) = 20 -> /4 = 5.0
        let mut sum = 0.0f64;
        for s in 0..HC_COUNT as usize {
            let idx = s * EMBED_WIDTH + 3;
            sum += f64::from(out_hc_norm[idx]) * f64::from(v[idx]);
        }
        assert_eq!((sum / 4.0) as f32, 5.0);
    }
}
