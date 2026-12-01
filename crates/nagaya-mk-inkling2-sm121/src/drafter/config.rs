//! The DFlash2 drafter's folder: the switches of its `config.json` that the engine models, and the pinned digests of
//! its files (DFlash2 design 4.1, 6.4). Host only: no GPU.
//!
//! The drafter is `incoai/Inkling-2-Mini-DFlash2` at rev 4f9088ea (Apache-2.0). The engine models exactly that build:
//! a `config.json` with another size or switch is refused with the switch named, and the weights file must have the
//! SHA-256 of that rev, which the open checks over the bytes it then uploads (no second read).

use std::path::Path;

use serde_json::Value;

use crate::spec::{HIDDEN, LOGITS, VOCAB};

/// The weights file of the drafter's folder.
pub const DRAFTER_WEIGHTS_FILE: &str = "model.safetensors";

/// The SHA-256 of `model.safetensors` at rev 4f9088ea (the name of its blob in the Hugging Face cache).
pub const DRAFTER_WEIGHTS_SHA256: &str = "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee";

/// The sizes of the drafter (`config.json`), as the ops of the drafter cubin take them.
pub const LAYERS: usize = nagaya_mk_cuda::protocol::DRAFT_LAYERS;
pub const HEADS: usize = 32;
pub const KV_HEADS: usize = nagaya_mk_cuda::protocol::DRAFT_KV_HEADS;
pub const HEAD_DIM: usize = nagaya_mk_cuda::protocol::DRAFT_HEAD_DIM;
pub const INTERMEDIATE: usize = 6912;
pub const WINDOW: usize = 2048;
pub const BLOCK: usize = 8;
pub const CONV_TAPS: usize = 2;
pub const CONV_GROUP: usize = 16;
pub const MASK_TOKEN: u32 = 200_056;
pub const SELECTOR_RANK: usize = 256;
pub const SELECTOR_TOP_K: usize = 16;
pub const ROPE_THETA: f64 = 10_000.0;
pub const EPS: f64 = 1e-6;
/// The trunk's feature rows that the drafter reads: the inputs of visits 5, 23 and 41, and the final-norm output (48).
pub const TARGET_LAYER_IDS: [u64; 4] = [5, 23, 41, 48];
/// The taps of a position: one feature row of `HIDDEN` for each id above. `fc` maps their `4 * HIDDEN` to `HIDDEN`.
pub const TAPS: usize = TARGET_LAYER_IDS.len();

/// The joined `[q; k; v]` of a layer: 4096 rows of q, then 1024 of k and 1024 of v. The commit reads its rows from
/// `QKV_K_ROW` on (k and v, N 2048).
pub const QKV_ROWS: usize = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
pub const QKV_K_ROW: usize = HEADS * HEAD_DIM;
pub const KV_WIDTH: usize = 2 * KV_HEADS * HEAD_DIM;

/// Check the text of the drafter's `config.json` against every switch and size that the engine models. The message
/// names the first key that differs and what the engine needs.
pub fn check_config(text: &str) -> Result<(), String> {
    let c: Value = serde_json::from_str(text).map_err(|e| format!("the drafter's config.json is not JSON: {e}"))?;
    let refuse = |key: &str, want: &str| -> Result<(), String> {
        Err(format!(
            "the drafter's config.json has {key} = {}, and the engine models {want} (DFlash2 rev 4f9088ea). Use that \
             drafter, or a build of the engine that models this one",
            lookup(&c, key).map_or("nothing".to_owned(), |v| v.to_string())
        ))
    };
    let int = |key: &str, want: u64| -> Result<(), String> {
        if lookup(&c, key).and_then(Value::as_u64) == Some(want) {
            Ok(())
        } else {
            refuse(key, &want.to_string())
        }
    };
    let float = |key: &str, want: f64| -> Result<(), String> {
        if lookup(&c, key).and_then(Value::as_f64) == Some(want) {
            Ok(())
        } else {
            refuse(key, &want.to_string())
        }
    };
    let text_is = |key: &str, want: &str| -> Result<(), String> {
        if lookup(&c, key).and_then(Value::as_str) == Some(want) {
            Ok(())
        } else {
            refuse(key, &format!("{want:?}"))
        }
    };
    int("hidden_size", HIDDEN as u64)?;
    int("num_attention_heads", HEADS as u64)?;
    int("num_key_value_heads", KV_HEADS as u64)?;
    int("head_dim", HEAD_DIM as u64)?;
    int("num_hidden_layers", LAYERS as u64)?;
    int("intermediate_size", INTERMEDIATE as u64)?;
    int("sliding_window", WINDOW as u64)?;
    int("vocab_size", VOCAB as u64)?;
    float("rms_norm_eps", EPS)?;
    text_is("hidden_act", "silu")?;
    if lookup(&c, "is_causal") != Some(&Value::Bool(false)) {
        return refuse("is_causal", "false (the block attends both ways)");
    }
    if lookup(&c, "attention_bias") != Some(&Value::Bool(false)) {
        return refuse("attention_bias", "false");
    }
    let sliding = lookup(&c, "layer_types")
        .and_then(Value::as_array)
        .is_some_and(|types| types.len() == LAYERS && types.iter().all(|t| t == "sliding_attention"));
    if !sliding {
        return refuse("layer_types", "5 layers of \"sliding_attention\"");
    }
    text_is("rope_parameters.rope_type", "default")?;
    float("rope_parameters.rope_theta", ROPE_THETA)?;
    int("dflash_config.block_size", BLOCK as u64)?;
    int("dflash_config.conv_kernel_size", CONV_TAPS as u64)?;
    int("dflash_config.conv_group_size", CONV_GROUP as u64)?;
    int("dflash_config.mask_token_id", u64::from(MASK_TOKEN))?;
    int("dflash_config.selector_rank", SELECTOR_RANK as u64)?;
    int("dflash_config.selector_top_k", SELECTOR_TOP_K as u64)?;
    float("dflash_config.final_logit_softcapping", 30.0)?;
    text_is("dflash_config.selector_softcap_mode", "after_correction")?;
    let ids = lookup(&c, "dflash_config.target_layer_ids")
        .and_then(Value::as_array)
        .map(|ids| ids.iter().map(Value::as_u64).collect::<Vec<_>>());
    if ids != Some(TARGET_LAYER_IDS.iter().map(|id| Some(*id)).collect()) {
        return refuse("dflash_config.target_layer_ids", "[5, 23, 41, 48]");
    }
    // The candidates are the unpadded vocabulary of the trunk; the mask token must be one of its ids.
    const { assert!((MASK_TOKEN as usize) < LOGITS) };
    Ok(())
}

/// The value at a dotted path of keys, or `None`.
fn lookup<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(value, |v, key| v.get(key))
}

/// The SHA-256 of `bytes` in hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// Check the bytes of the drafter's weights file against the pinned SHA-256. `path` names the file in the message.
pub fn check_weights_digest(bytes: &[u8], path: &Path) -> Result<(), String> {
    let got = sha256_hex(bytes);
    if got != DRAFTER_WEIGHTS_SHA256 {
        return Err(format!(
            "`{}` has the SHA-256 {got}, and the engine needs the DFlash2 weights of rev 4f9088ea ({DRAFTER_WEIGHTS_SHA256}). \
             The file is damaged or of another build: download incoai/Inkling-2-Mini-DFlash2 at that rev",
            path.display()
        ));
    }
    Ok(())
}

/// The inverse frequencies of RoPE in `f64`: `theta^(-2i / 128)` for `i` in 0 to 63, as the oracle computes them
/// (`tools/inkling2_dflash2.py`, `rope`).
pub fn inv_freq() -> Vec<f64> {
    (0..HEAD_DIM / 2)
        .map(|i| ROPE_THETA.powf(-((2 * i) as f64) / HEAD_DIM as f64))
        .collect()
}

/// The byte offset of the k rows in the repacked joined `[q; k; v]` (`[6144, 2304]`): the first item of the tile of row
/// `QKV_K_ROW`. The repack is tile-major (item = tile x slices + slice, `nagaya_mk_cuda::repack`), so the k and v rows
/// are one contiguous range of items, and the commit's matmul of N 2048 reads them in place, with no second copy of
/// `k_proj` and `v_proj` (DFlash2 design 4.2).
pub fn qkv_kv_offset() -> usize {
    let shape = nagaya_mk_cuda::repack::MatmulShape::new(QKV_ROWS, HIDDEN).expect("K 2304 has a slice");
    (QKV_K_ROW / nagaya_mk_cuda::repack::COLUMN_TILE) * shape.slices() * shape.item_bytes()
}

/// The columns `first .. first + width` of a row-major `bf16` matrix of `rows` rows of `cols` values, as a matrix of
/// `rows` rows of `width` values. `fc` (`[2304, 9216]`) splits into its 4 blocks of `[2304, 2304]`, one for each tap
/// plane (DFlash2 design 4.2: the taps lie as 4 planes, and only the 4th takes the final norm).
pub fn column_block(bf16: &[u8], rows: usize, cols: usize, first: usize, width: usize) -> Vec<u8> {
    assert!(
        bf16.len() == rows * cols * 2 && first + width <= cols,
        "a block of columns {first}..{} of a [{rows}, {cols}] bf16 matrix of {} bytes",
        first + width,
        bf16.len()
    );
    bf16.chunks_exact(cols * 2)
        .flat_map(|row| &row[first * 2..(first + width) * 2])
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `config.json` with every switch of rev 4f9088ea that the engine reads (written here, not copied).
    fn good() -> Value {
        serde_json::json!({
            "attention_bias": false,
            "dflash_config": {
                "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "final_logit_softcapping": 30.0,
                "mask_token_id": 200056, "selector_rank": 256, "selector_softcap_mode": "after_correction",
                "selector_top_k": 16, "target_layer_ids": [5, 23, 41, 48]
            },
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 2304, "intermediate_size": 6912, "is_causal": false,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention"],
            "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 2048,
            "vocab_size": 201024
        })
    }

    fn with(path: &str, value: Value) -> String {
        let mut c = good();
        let mut at = &mut c;
        let keys: Vec<&str> = path.split('.').collect();
        for key in &keys[..keys.len() - 1] {
            at = at.get_mut(*key).unwrap();
        }
        at[keys[keys.len() - 1]] = value;
        c.to_string()
    }

    #[test]
    fn the_modelled_config_passes() {
        check_config(&good().to_string()).unwrap();
    }

    /// The real file of rev 4f9088ea, when the folder is on the host (`DFLASH2_DIR`).
    #[test]
    fn the_config_of_the_pinned_rev_passes() {
        let Some(dir) = std::env::var_os("DFLASH2_DIR") else {
            eprintln!("the_config_of_the_pinned_rev_passes: skipped, DFLASH2_DIR is not set");
            return;
        };
        let text = std::fs::read_to_string(Path::new(&dir).join("config.json")).unwrap();
        check_config(&text).unwrap();
    }

    #[test]
    fn each_switch_that_differs_is_refused_by_name() {
        let cases: &[(&str, Value)] = &[
            ("hidden_size", 4096.into()),
            ("num_hidden_layers", 6.into()),
            ("num_key_value_heads", 4.into()),
            ("intermediate_size", 8192.into()),
            ("sliding_window", 4096.into()),
            ("rms_norm_eps", 1e-5.into()),
            ("is_causal", true.into()),
            ("hidden_act", "gelu".into()),
            ("rope_parameters.rope_type", "yarn".into()),
            ("rope_parameters.rope_theta", 1e6.into()),
            ("dflash_config.block_size", 16.into()),
            ("dflash_config.conv_kernel_size", 3.into()),
            ("dflash_config.mask_token_id", 1.into()),
            ("dflash_config.selector_softcap_mode", "before_correction".into()),
            ("dflash_config.target_layer_ids", serde_json::json!([5, 23, 41, 47])),
            ("layer_types", serde_json::json!(vec!["full_attention"; 5])),
        ];
        for (path, value) in cases {
            let error = check_config(&with(path, value.clone())).unwrap_err();
            assert!(error.contains(path), "{path}: {error}");
        }
        let error = check_config("{").unwrap_err();
        assert!(error.contains("not JSON"), "{error}");
    }

    #[test]
    fn a_weights_file_of_another_digest_is_refused_with_both_digests() {
        let error = check_weights_digest(b"not the weights", Path::new("/x/model.safetensors")).unwrap_err();
        assert!(
            error.contains(DRAFTER_WEIGHTS_SHA256) && error.contains("/x/model.safetensors"),
            "{error}"
        );
        assert!(error.contains(&sha256_hex(b"not the weights")), "{error}");
        // The digest is the plain SHA-256 of the bytes.
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn the_inverse_frequencies_start_at_1_and_fall_by_theta_over_the_halves() {
        let inv = inv_freq();
        assert_eq!(inv.len(), 64);
        assert_eq!(inv[0], 1.0);
        assert!((inv[32] - 0.01).abs() < 1e-15, "{}", inv[32]);
        assert!(inv.windows(2).all(|w| w[1] < w[0]));
    }

    #[test]
    fn a_column_block_holds_those_columns_of_each_row() {
        // [2, 6] of values v = 10 * row + col, as little-endian u16 words.
        let m: Vec<u8> = (0..2u16)
            .flat_map(|r| (0..6u16).flat_map(move |c| (10 * r + c).to_le_bytes()))
            .collect();
        let block = column_block(&m, 2, 6, 2, 3);
        let words: Vec<u16> = block
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        assert_eq!(words, [2, 3, 4, 12, 13, 14]);
        // The 4 blocks of fc put back side by side give fc.
        let fc: Vec<u8> = (0..4 * 8u16).flat_map(|v| v.to_le_bytes()).collect();
        let parts: Vec<Vec<u8>> = (0..4).map(|j| column_block(&fc, 2, 16, 4 * j, 4)).collect();
        let joined: Vec<u8> = (0..2)
            .flat_map(|r| parts.iter().flat_map(move |p| p[r * 8..(r + 1) * 8].to_vec()))
            .collect();
        assert_eq!(joined, fc);
    }

    /// Every word of the k and v rows of the repacked `[q; k; v]` sits where a repack of `[k; v]` alone puts it, after
    /// `qkv_kv_offset`.
    #[test]
    fn the_kv_rows_of_the_repacked_qkv_are_the_repack_of_kv_alone() {
        use nagaya_mk_cuda::repack::MatmulShape;
        let joined = MatmulShape::new(QKV_ROWS, HIDDEN).unwrap();
        let kv = MatmulShape::new(KV_WIDTH, HIDDEN).unwrap();
        assert_eq!(qkv_kv_offset(), 256 * 3 * 24_576);
        for col in (0..KV_WIDTH).step_by(37).chain([KV_WIDTH - 1]) {
            for kk in (0..HIDDEN).step_by(86).chain([HIDDEN - 2]) {
                assert_eq!(
                    joined.word_offset(QKV_K_ROW + col, kk),
                    qkv_kv_offset() + kv.word_offset(col, kk),
                    "column {col}, k {kk}"
                );
            }
        }
        assert_eq!(qkv_kv_offset() + kv.packed_bytes(), joined.packed_bytes());
    }

    #[test]
    fn the_joined_qkv_holds_k_and_v_after_q() {
        assert_eq!((QKV_ROWS, QKV_K_ROW, KV_WIDTH), (6144, 4096, 2048));
        // The k rows start at a whole tile, so the commit's matmul points at a contiguous range of items.
        assert_eq!(QKV_K_ROW % nagaya_mk_cuda::repack::COLUMN_TILE, 0);
    }
}
