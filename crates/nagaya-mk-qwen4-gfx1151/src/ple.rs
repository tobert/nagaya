//! Per-Layer N-gram Embedding (PLE) hash math and shard addressing for `Qwen4-35B-A3B`
//! (`Qwen4MoeTextNGramEmbedding` in transformers `modeling_qwen4_moe.py`).
//!
//! `Qwen4-35B-A3B` places one PLE layer at 0-indexed layer 1 (`ple_layer_ids = [2]`), with 16 heads
//! (8 bigram + 8 trigram), `ple_embed_dim = 2048` (`128` per head), `ngram_vocab_size_base = 10_000_000`,
//! `make_ngram_vocab_size_divisible_by = 512`, `split_ngram_parts = 128`, `seed = 1234`, and `eos_token_id = 248_044`.

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

/// Number of PLE n-gram heads for `ngram_size = 3`, `heads_per_ngram = 8`.
pub const PLE_HEADS: usize = 16;

/// Embedding dimension per PLE head (`2048 / 16`).
pub const PLE_HEAD_DIM: usize = 128;

/// Total PLE embedding width (`PLE_HEADS * PLE_HEAD_DIM`).
pub const PLE_EMBED_DIM: usize = PLE_HEADS * PLE_HEAD_DIM;

/// Default `eos_token_id` that resets PLE n-gram segments (`config.text_config.eos_token_id`).
pub const PLE_EOS: u32 = 248_044;

/// Number of checkpoint shards storing `ngram_embedding.shard_{0..127}.weight`.
pub const PLE_SHARDS: usize = 128;

/// Deterministic splitmix64 matching `modeling_qwen4_moe._splitmix64`.
pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Derive the 3 odd hash multipliers matching `modeling_qwen4_moe._build_layer_multipliers`.
pub fn build_layer_multipliers(unigram_vocab_size: u64, ple_layer_index: u64, seed: u64) -> [i64; 3] {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    std::array::from_fn(|index| {
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
        let odd = 2 * (splitmix64(value) % half_bound) + 1;
        odd as i64
    })
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut d = 3u64;
    while d * d <= value {
        if value.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Find the `count`-th prime strictly greater than `start` (matching `_find_nth_prime_after`).
pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime = prime.checked_add(1).expect("prime search overflowed u64");
        while !is_prime(prime) {
            prime = prime.checked_add(1).expect("prime search overflowed u64");
        }
    }
    prime
}

/// Derived PLE n-gram table layout and hash constants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleLayout {
    pub eos_token_id: i64,
    pub multipliers: [i64; 3],
    pub head_vocab_sizes: [i64; PLE_HEADS],
    pub head_offsets: [i64; PLE_HEADS],
    pub total_vocab_size: u64,
    pub padded_vocab_size: u64,
    pub shard_rows: u64,
}

impl PleLayout {
    /// Build the PLE layout from checkpoint `text_config` parameters.
    pub fn from_params(
        vocab_size: u64,
        eos_token_id: u32,
        ngram_vocab_size_base: u64,
        make_divisible_by: u64,
        split_ngram_parts: u64,
        ple_layer_index: u64,
        seed: u64,
    ) -> Result<Self, String> {
        if ngram_vocab_size_base < 2 {
            return Err(format!("ngram_vocab_size_base {ngram_vocab_size_base} must be >= 2"));
        }
        if make_divisible_by == 0 || split_ngram_parts == 0 {
            return Err("PLE divisor and shard count must be non-zero".to_owned());
        }
        let mut head_vocab_sizes = [0i64; PLE_HEADS];
        let mut head_offsets = [0i64; PLE_HEADS];
        let mut total = 0u64;
        for head_idx in 0..PLE_HEADS {
            let global_head_idx = ple_layer_index as usize * PLE_HEADS + head_idx;
            let size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1);
            head_vocab_sizes[head_idx] = size as i64;
            head_offsets[head_idx] = total as i64;
            total += size;
        }
        let padded_vocab_size = total.div_ceil(make_divisible_by) * make_divisible_by;
        if !padded_vocab_size.is_multiple_of(split_ngram_parts) {
            return Err(format!(
                "padded PLE vocab {padded_vocab_size} is not divisible by split_ngram_parts {split_ngram_parts}"
            ));
        }
        let shard_rows = padded_vocab_size / split_ngram_parts;
        Ok(Self {
            eos_token_id: i64::from(eos_token_id),
            multipliers: build_layer_multipliers(vocab_size, ple_layer_index, seed),
            head_vocab_sizes,
            head_offsets,
            total_vocab_size: total,
            padded_vocab_size,
            shard_rows,
        })
    }

    /// The exact layout for `Qwen/Qwen4-35B-A3B` (`config.text_config`).
    pub fn qwen4_35b_a3b() -> Self {
        Self::from_params(248_320, PLE_EOS, 10_000_000, 512, PLE_SHARDS as u64, 0, 1234)
            .expect("Qwen4-35B-A3B PLE parameters are valid")
    }

    /// Map a global row id into `(shard_index, row_within_shard)`.
    pub fn shard_location(&self, global_row: u64) -> Option<(usize, u64)> {
        if global_row >= self.padded_vocab_size {
            return None;
        }
        let shard = (global_row / self.shard_rows) as usize;
        let local_row = global_row % self.shard_rows;
        Some((shard, local_row))
    }

    /// Compute the 16 PLE row ids per token for `tokens` following history `hist` (`[t_{-2}, t_{-1}]`),
    /// matching `Qwen4MoeTextNGramEmbedding.forward` (PyTorch `torch.remainder` Euclidean modulo semantics).
    pub fn row_ids(&self, hist: [u32; 2], tokens: &[u32]) -> Vec<u64> {
        let all: Vec<i64> = hist.iter().chain(tokens).map(|&t| i64::from(t)).collect();
        let mut ids = Vec::with_capacity(tokens.len() * PLE_HEADS);
        let mut last_eos: i64 = -1;
        for (p_usize, &token) in all.iter().enumerate() {
            let p = p_usize as i64;
            let pos_in_seg = p - (last_eos + 1);
            if p >= 2 {
                let tok: [i64; 3] = std::array::from_fn(|shift| {
                    if pos_in_seg >= shift as i64 {
                        all[(p - shift as i64) as usize]
                    } else {
                        self.eos_token_id
                    }
                });
                for ngram in 2..=3usize {
                    let mut mixed = tok[0].wrapping_mul(self.multipliers[0]);
                    for s in 1..ngram {
                        mixed ^= tok[s].wrapping_mul(self.multipliers[s]);
                    }
                    for h in 0..8 {
                        let head = (ngram - 2) * 8 + h;
                        let v = self.head_vocab_sizes[head];
                        // PyTorch `torch.remainder` always yields `[0, v)` for `v > 0`.
                        let id = mixed.rem_euclid(v) + self.head_offsets[head];
                        debug_assert!(id >= 0 && (id as u64) < self.total_vocab_size);
                        ids.push(id as u64);
                    }
                }
            }
            if token == self.eos_token_id {
                last_eos = p;
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_35b_a3b_ple_shard_shape_matches_checkpoint() {
        let layout = PleLayout::qwen4_35b_a3b();
        // Observed directly in Qwen/Qwen4-35B-A3B-FP8 model-00001-of-00033.safetensors:
        // shard_0.weight has shape [1250028, 128] across 128 shards.
        assert_eq!(layout.padded_vocab_size, 128 * 1_250_028);
        assert_eq!(layout.shard_rows, 1_250_028);
        // First prime >= 10_000_000 is 10_000_019.
        assert_eq!(layout.head_vocab_sizes[0], 10_000_019);
        assert_eq!(layout.head_offsets[0], 0);
        assert_eq!(layout.head_offsets[1], 10_000_019);
        // Pin exact golden multipliers and 16-head row IDs against transformers Qwen4MoeTextNGramEmbedding.
        assert_eq!(
            layout.multipliers,
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        let plain_ids = layout.row_ids([PLE_EOS, PLE_EOS], &[760, 6511, 314, 9338, 369]);
        assert_eq!(
            &plain_ids[..PLE_HEADS],
            &[
                5_400_450,
                11_138_969,
                20_352_362,
                32_606_316,
                47_297_707,
                55_376_920,
                60_532_479,
                79_412_883,
                80_078_243,
                92_417_250,
                108_927_314,
                110_928_384,
                124_576_503,
                136_425_375,
                142_097_157,
                153_104_212,
            ]
        );
        assert_eq!(
            &plain_ids[4 * PLE_HEADS..5 * PLE_HEADS],
            &[
                5_837_027,
                14_227_077,
                21_237_745,
                37_866_351,
                45_669_552,
                59_942_607,
                61_285_309,
                76_842_022,
                86_537_928,
                95_352_900,
                102_591_320,
                111_935_612,
                124_600_516,
                130_762_205,
                144_949_473,
                150_408_723,
            ]
        );
    }

    #[test]
    fn eos_resets_ngram_history_and_shard_location_maps_bounds() {
        let layout = PleLayout::qwen4_35b_a3b();
        let a = layout.row_ids([PLE_EOS, PLE_EOS], &[42]);
        let b = layout.row_ids([10, 20], &[PLE_EOS, 42]);
        // Token 42 immediately after PLE_EOS must produce identical row ids as token 42 at fresh EOS history.
        assert_eq!(&a[..PLE_HEADS], &b[PLE_HEADS..2 * PLE_HEADS]);

        assert_eq!(layout.shard_location(0), Some((0, 0)));
        assert_eq!(layout.shard_location(1_250_028), Some((1, 0)));
        assert_eq!(layout.shard_location(layout.padded_vocab_size), None);
    }
}
