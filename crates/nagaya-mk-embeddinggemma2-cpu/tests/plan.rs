//! Planning tests for the CPU-group EmbeddingGemma 2 engine (spec 2.4, 3.2c).

mod common;

use nagaya_abi::{Capability, Determinism, Inputs, Kind, Lifetime, Tier};
use nagaya_mk_embeddinggemma2_cpu::plan;
use nagaya_mk_embeddinggemma2_cpu::spec::*;

fn synthetic_config_json() -> serde_json::Value {
    let layer_types: Vec<&str> = (0..LAYERS)
        .map(|l| {
            if FULL_LAYERS.contains(&l) {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let mut per_layer = serde_json::Map::new();
    for l in FULL_LAYERS {
        per_layer.insert(
            format!("{l:02}"),
            serde_json::json!({
                "head_dim": FULL.head_dim,
                "num_key_value_heads": FULL.kv_heads
            }),
        );
    }
    serde_json::json!({
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": SLIDING.kv_heads,
            "head_dim": SLIDING.head_dim,
            "intermediate_size": INTERMEDIATE,
            "hidden_size_per_layer_input": PER_LAYER,
            "embedding_dim": DIMENSION,
            "sliding_window": WINDOW,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": false,
            "rope_parameters": {
                "full_attention": {"rope_theta": FULL.theta as f64, "rope_type": "default"},
                "sliding_attention": {"rope_theta": SLIDING.theta as f64, "rope_type": "default"}
            },
            "layer_types": layer_types,
            "per_layer_config": per_layer
        }
    })
}

/// Builds a sparse safetensors file containing valid headers and declared offsets but zero-filled sparse payload,
/// confirming `plan` reads only the JSON header without allocating or reading weight payload bytes.
fn write_sparse_checkpoint(dir: &std::path::Path) {
    std::fs::write(dir.join("config.json"), synthetic_config_json().to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    let mut add = |name: &str, shape: &[usize]| {
        let full = format!("{PREFIX}{name}");
        let bytes = shape.iter().product::<usize>() * 2;
        let start = off;
        off += bytes;
        header.insert(
            full,
            serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, off]}),
        );
    };
    add("embed_tokens.weight", &[VOCAB, HIDDEN]);
    add("ple.per_layer_model_projection.weight", &[LAYERS * PER_LAYER, HIDDEN]);
    add("ple.per_layer_projection_norm.weight", &[PER_LAYER]);
    add("norm.weight", &[HIDDEN]);
    add("embedding_projection.weight", &[DIMENSION, HIDDEN]);
    for l in 0..LAYERS {
        let a = attn(l);
        let (q_rows, kv_rows) = (HEADS * a.head_dim, a.kv_heads * a.head_dim);
        for (n, s) in [
            ("input_layernorm.weight", vec![HIDDEN]),
            ("self_attn.q_proj.weight", vec![q_rows, HIDDEN]),
            ("self_attn.k_proj.weight", vec![kv_rows, HIDDEN]),
            ("self_attn.v_proj.weight", vec![kv_rows, HIDDEN]),
            ("self_attn.q_norm.weight", vec![a.head_dim]),
            ("self_attn.k_norm.weight", vec![a.head_dim]),
            ("self_attn.o_proj.weight", vec![HIDDEN, q_rows]),
            ("post_attention_layernorm.weight", vec![HIDDEN]),
            ("pre_feedforward_layernorm.weight", vec![HIDDEN]),
            ("mlp.gate_proj.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.up_proj.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.down_proj.weight", vec![HIDDEN, INTERMEDIATE]),
            ("post_feedforward_layernorm.weight", vec![HIDDEN]),
            ("ple_block.per_layer_input_gate.weight", vec![PER_LAYER, HIDDEN]),
            ("ple_block.per_layer_projection.weight", vec![HIDDEN, PER_LAYER]),
            ("ple_block.post_per_layer_input_norm.weight", vec![HIDDEN]),
            ("layer_scalar", vec![1]),
        ] {
            add(&format!("layers.{l}.{n}"), &s);
        }
    }
    let mut json = serde_json::Value::Object(header).to_string();
    while !json.len().is_multiple_of(8) {
        json.push(' ');
    }
    let path = dir.join(WEIGHTS_FILE);
    let mut file = std::fs::File::create(&path).unwrap();
    use std::io::Write;
    file.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
    file.write_all(json.as_bytes()).unwrap();
    // Set logical length sparsely so no 542 MB payload is actually written or read.
    file.set_len((8 + json.len() + off) as u64).unwrap();
}

#[test]
fn plan_reads_only_headers_declares_host_and_scales_with_threads() {
    let dir = tempfile::tempdir().unwrap();
    write_sparse_checkpoint(dir.path());
    let cfg = Config {
        model_dir: dir.path().to_path_buf(),
    };

    let l1 = plan(&cfg, 1).expect("plan with 1 thread");
    let l2 = plan(&cfg, 2).expect("plan with 2 threads");
    let l8 = plan(&cfg, 8).expect("plan with 8 threads");

    assert_eq!(l1.capabilities, vec![Capability::Embedding, Capability::Close]);
    assert!(l1.devices.is_empty(), "CPU engine must declare no devices");
    assert_eq!(l1.inputs, Inputs::Tokens);
    assert_eq!(l1.determinism, Determinism::Always);
    assert!(l1.slots.is_empty());
    assert!(l1.parts.is_empty());

    assert_eq!(l1.memory.mandatory.len(), 1);
    let t1 = &l1.memory.mandatory[0];
    let t2 = &l2.memory.mandatory[0];
    let t8 = &l8.memory.mandatory[0];
    assert_eq!(t1.name, "weights-and-scratch");
    assert_eq!(t1.tier, Tier::Host);
    assert_eq!(t1.lifetime, Lifetime::Engine);
    assert_eq!(t1.kinds, vec![Kind::Embed]);
    assert!(t1.bytes > 540_000_000, "unexpectedly small host bytes: {}", t1.bytes);
    assert!(
        t2.bytes > t1.bytes && t8.bytes > t2.bytes,
        "host scratch must grow with threads"
    );
    // Plan must be strictly a function of `threads`.
    assert_eq!(plan(&cfg, 2).unwrap(), l2);
    assert_eq!(t2.bytes - t1.bytes, plan::worker_scratch_bytes(MAX_TOKENS, 1));
}

#[test]
fn config_mismatch_is_refused_at_plan_time() {
    let dir = tempfile::tempdir().unwrap();
    write_sparse_checkpoint(dir.path());
    let cfg_path = dir.path().join("config.json");
    let orig: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();

    type Change = Box<dyn FnOnce(&mut serde_json::Value)>;
    let changes: [(&str, Change); 4] = [
        (
            "hidden_size",
            Box::new(|c| c["text_config"]["hidden_size"] = 640.into()),
        ),
        (
            "rope_theta",
            Box::new(|c| c["text_config"]["rope_parameters"]["full_attention"]["rope_theta"] = 10000.0.into()),
        ),
        (
            "layer_types",
            Box::new(|c| c["text_config"]["layer_types"][4] = "full_attention".into()),
        ),
        (
            "per_layer_config",
            Box::new(|c| c["text_config"]["per_layer_config"]["11"]["head_dim"] = 256.into()),
        ),
    ];
    for (what, change) in changes {
        let mut modified = orig.clone();
        change(&mut modified);
        std::fs::write(&cfg_path, modified.to_string()).unwrap();
        let err = plan(
            &Config {
                model_dir: dir.path().to_path_buf(),
            },
            2,
        );
        assert!(err.is_err(), "expected refusal for mismatched {what}");
    }
}

#[test]
fn real_checkpoint_plan_matches_bmg_header_size_range() {
    if common::absent() {
        return;
    }
    let cfg = Config {
        model_dir: common::model_dir(),
    };
    let limits = plan(&cfg, 4).expect("plan real checkpoint");
    assert!(limits.devices.is_empty());
    let term = &limits.memory.mandatory[0];
    assert_eq!(term.name, "weights-and-scratch");
    assert_eq!(term.tier, Tier::Host);
    assert!(term.bytes > 542_000_000, "bytes={}", term.bytes);
    println!("real checkpoint plan (4 threads): {} bytes", term.bytes);
}
