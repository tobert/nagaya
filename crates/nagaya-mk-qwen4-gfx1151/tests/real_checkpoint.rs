//! Real-checkpoint header, config, PLE, and FP8 validation gated on `QWEN4_MODEL_DIR`.
//! Skips cleanly with one stderr line when the env var is absent (docs/new-engine.md).

use std::path::PathBuf;

use nagaya_mk_qwen4_gfx1151::formats::{expand_fp8_block_f32, expand_ple_fp8_row_f32};
use nagaya_mk_qwen4_gfx1151::ple::{PLE_HEAD_DIM, PLE_SHARDS, PleLayout};
use nagaya_mk_qwen4_gfx1151::safetensors::{ShardedSafetensors, TensorDtype};
use nagaya_mk_qwen4_gfx1151::spec::{DEFAULT_SLOT_CLASSES, ModelConfig, plan};

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("QWEN4_MODEL_DIR") {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            if std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some() {
                panic!("NAGAYA_REQUIRE_MODELS is set, but QWEN4_MODEL_DIR is unset");
            }
            eprintln!("skip: QWEN4_MODEL_DIR is unset");
            None
        }
    }
}

#[test]
fn real_checkpoint_headers_config_ple_and_fp8_slices_validate() {
    let Some(dir) = model_dir() else { return };

    // 1. Validate config.json against Qwen4-35B-A3B-FP8 spec constants.
    let cfg_bytes = std::fs::read(dir.join("config.json")).expect("read config.json");
    let cfg = ModelConfig::from_json(&cfg_bytes).expect("validate Qwen4 config.json");
    assert_eq!(cfg.fp8_block_size, Some([128, 128]));

    // 2. Validate all 33 safetensors shard headers without loading weights.
    let st = ShardedSafetensors::open_dir(&dir).expect("open all safetensors shards");
    assert_eq!(st.shard_count(), 33);
    let summary = st.summarize_bytes();
    assert!(summary.ple_table > 20_000_000_000, "PLE table should be ~20.48 GB");
    assert!(summary.text_resident > 30_000_000_000, "text weights should be >30 GB");
    assert_eq!(summary.fp8_tensors, 31_616, "FP8 tensors: 40*256*3 + 256*3 + 128 PLE");
    assert_eq!(summary.bf16_tensors, 1_254, "BF16 dense tensors");
    let q_info = st
        .get("model.language_model.layers.3.self_attn.q_proj.weight")
        .expect("missing layer 3 QSA q_proj.weight");
    assert_eq!(
        q_info.dtype,
        TensorDtype::Bf16,
        "full-attention QSA projections are BF16"
    );

    // 3. Verify all 128 PLE shard shapes match PleLayout::qwen4_35b_a3b().
    let ple = PleLayout::qwen4_35b_a3b();
    for s in 0..PLE_SHARDS {
        let name = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
        let info = st
            .get(&name)
            .unwrap_or_else(|| panic!("missing PLE shard tensor {name}"));
        assert_eq!(info.dtype, TensorDtype::F8E4M3);
        assert_eq!(info.shape, vec![ple.shard_rows as usize, PLE_HEAD_DIM]);
    }
    let scale_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    let scale_info = st.get(scale_name).expect("missing PLE weight_scale");
    assert_eq!(scale_info.dtype, TensorDtype::Bf16);
    let mut scale_raw = [0u8; 2];
    st.read_tensor_into(scale_name, &mut scale_raw)
        .expect("read PLE weight_scale");
    let scale_bf16 = u16::from_le_bytes(scale_raw);

    // Expand the first row of shard 0 to confirm no NaN codes.
    let mut shard0_head = vec![0u8; PLE_HEAD_DIM];
    let shard0_info = st
        .get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
        .unwrap();
    let f = std::fs::File::open(&st.shard_paths()[shard0_info.shard]).unwrap();
    std::os::unix::fs::FileExt::read_exact_at(&f, &mut shard0_head, shard0_info.start).unwrap();
    let mut ple_row = vec![0.0f32; PLE_HEAD_DIM];
    expand_ple_fp8_row_f32(&shard0_head, scale_bf16, &mut ple_row).expect("expand real PLE row");

    // 4. Verify a real routed expert FP8 tensor + [128, 128] weight_scale_inv expands cleanly.
    let w_name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
    let s_name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";
    let w_info = st.get(w_name).expect("missing expert 0 gate_proj.weight");
    let s_info = st.get(s_name).expect("missing expert 0 gate_proj.weight_scale_inv");
    assert_eq!(w_info.dtype, TensorDtype::F8E4M3);
    assert_eq!(w_info.shape, vec![512, 2048]);
    assert_eq!(s_info.dtype, TensorDtype::F32);
    assert_eq!(s_info.shape, vec![4, 16]);
    let mut w_bytes = vec![0u8; w_info.n_bytes() as usize];
    let mut s_bytes = vec![0u8; s_info.n_bytes() as usize];
    st.read_tensor_into(w_name, &mut w_bytes).unwrap();
    st.read_tensor_into(s_name, &mut s_bytes).unwrap();
    let (chunks, rem) = s_bytes.as_chunks::<4>();
    assert!(rem.is_empty());
    let scales: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let mut expanded = vec![0.0f32; 512 * 2048];
    expand_fp8_block_f32(&w_bytes, &scales, 512, 2048, &mut expanded).expect("expand real expert gate_proj");

    // 5. Verify planned Limits pass ABI check and fit Strix Halo's 112 GiB pool.
    let limits = plan(summary.text_resident, 256 << 20, &DEFAULT_SLOT_CLASSES).expect("valid planned Limits");
    let total_mandatory: u64 = limits.memory.mandatory.iter().map(|t| t.bytes).sum();
    eprintln!(
        "Qwen4-35B-A3B-FP8 verified: total={:.2} GB, text_resident={:.2} GB, ple_table={:.2} GB, vision={:.2} GB, mtp={:.2} GB, fp8_tensors={}, bf16_tensors={}, mandatory_with_default_slots={:.2} GiB",
        summary.total as f64 / 1e9,
        summary.text_resident as f64 / 1e9,
        summary.ple_table as f64 / 1e9,
        summary.vision as f64 / 1e9,
        summary.mtp as f64 / 1e9,
        summary.fp8_tensors,
        summary.bf16_tensors,
        total_mandatory as f64 / (1u64 << 30) as f64,
    );
    assert!(total_mandatory < (112u64 << 30));
}
