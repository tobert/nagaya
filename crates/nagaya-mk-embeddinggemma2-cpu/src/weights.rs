//! BF16 weight storage in host memory for the text tower of `google/embeddinggemma-2`.
//!
//! Matrix weights and `embed_tokens.weight` stay packed as `u16` (BF16) and are widened to `f32` in registers during
//! dot products. Norm weights and layer scalars are tiny vectors widened once at load time.

use crate::safetensors::{Dtype, MappedSafeTensors, SafeTensorsHeader, bf16_to_f32};
use crate::spec::*;

/// Weights of one transformer layer.
pub struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub q: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub o: Vec<u16>,
    pub post_attn_norm: Vec<f32>,
    pub pre_ff_norm: Vec<f32>,
    pub gate: Vec<u16>,
    pub up: Vec<u16>,
    pub down: Vec<u16>,
    pub post_ff_norm: Vec<f32>,
    pub ple_gate: Vec<u16>,
    pub ple_proj: Vec<u16>,
    pub ple_norm: Vec<f32>,
    pub scalar: f32,
}

/// Weights of the complete text tower.
pub struct Weights {
    /// `[VOCAB, HIDDEN]` in BF16.
    pub embed: Vec<u16>,
    /// `[LAYERS * PER_LAYER, HIDDEN]` in BF16.
    pub ple_proj: Vec<u16>,
    /// `[PER_LAYER]` widened to `f32`.
    pub ple_norm: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    /// `[HIDDEN]` widened to `f32`.
    pub norm: Vec<f32>,
    /// `[DIMENSION, HIDDEN]` in BF16.
    pub projection: Vec<u16>,
}

fn required_tensors() -> Vec<(String, Vec<usize>)> {
    let mut names: Vec<(String, Vec<usize>)> = vec![
        ("embed_tokens.weight".into(), vec![VOCAB, HIDDEN]),
        (
            "ple.per_layer_model_projection.weight".into(),
            vec![LAYERS * PER_LAYER, HIDDEN],
        ),
        ("ple.per_layer_projection_norm.weight".into(), vec![PER_LAYER]),
        ("norm.weight".into(), vec![HIDDEN]),
        ("embedding_projection.weight".into(), vec![DIMENSION, HIDDEN]),
    ];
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
            names.push((format!("layers.{l}.{n}"), s));
        }
    }
    names
}

fn check_tensor(header: &SafeTensorsHeader, name: &str, shape: &[usize]) -> Result<(), String> {
    let full = format!("{PREFIX}{name}");
    let meta = header
        .tensors
        .get(&full)
        .ok_or_else(|| format!("the checkpoint has no tensor {full}; use the checkpoint google/embeddinggemma-2"))?;
    if meta.dtype != Dtype::BF16 || meta.shape != shape {
        return Err(format!(
            "tensor {full} is {:?} {:?}, and this engine needs BF16 {shape:?}",
            meta.dtype, meta.shape
        ));
    }
    Ok(())
}

/// Validates every required tensor in `header` and returns the exact host memory bytes held for weights (BF16 matrices
/// + widened f32 norm vectors; scalars are stored in `f32`). Reads no payload bytes.
pub fn header_weight_bytes(header: &SafeTensorsHeader) -> Result<u64, String> {
    let tensors = required_tensors();
    let mut total = 0u64;
    for (name, shape) in &tensors {
        check_tensor(header, name, shape)?;
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        let is_widened = name.ends_with("norm.weight") || name.ends_with("layer_scalar");
        total += elems * if is_widened { 4 } else { 2 };
    }
    Ok(total)
}

fn load_bf16(map: &MappedSafeTensors, header: &SafeTensorsHeader, name: &str, shape: &[usize]) -> Vec<u16> {
    let full = format!("{PREFIX}{name}");
    let bytes = map.tensor_bytes(header, &full).expect("header checked before load");
    let expected = shape.iter().product::<usize>() * 2;
    assert_eq!(bytes.len(), expected, "tensor {full} byte length mismatch");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn load_norm_f32(map: &MappedSafeTensors, header: &SafeTensorsHeader, name: &str, shape: &[usize]) -> Vec<f32> {
    let full = format!("{PREFIX}{name}");
    let bytes = map.tensor_bytes(header, &full).expect("header checked before load");
    let expected = shape.iter().product::<usize>() * 2;
    assert_eq!(bytes.len(), expected, "tensor {full} byte length mismatch");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect()
}

/// Loads the text tower weights from `map` after validating every tensor entry in `header`.
pub fn load(map: &MappedSafeTensors, header: &SafeTensorsHeader) -> Result<Weights, String> {
    let _ = header_weight_bytes(header)?;
    let embed = load_bf16(map, header, "embed_tokens.weight", &[VOCAB, HIDDEN]);
    let ple_proj = load_bf16(
        map,
        header,
        "ple.per_layer_model_projection.weight",
        &[LAYERS * PER_LAYER, HIDDEN],
    );
    let ple_norm = load_norm_f32(map, header, "ple.per_layer_projection_norm.weight", &[PER_LAYER]);
    let norm = load_norm_f32(map, header, "norm.weight", &[HIDDEN]);
    let projection = load_bf16(map, header, "embedding_projection.weight", &[DIMENSION, HIDDEN]);

    let mut layers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let a = attn(l);
        let (q_rows, kv_rows) = (HEADS * a.head_dim, a.kv_heads * a.head_dim);
        let p = |n: &str| format!("layers.{l}.{n}");
        let scalar = load_norm_f32(map, header, &p("layer_scalar"), &[1])[0];
        layers.push(LayerWeights {
            input_norm: load_norm_f32(map, header, &p("input_layernorm.weight"), &[HIDDEN]),
            q: load_bf16(map, header, &p("self_attn.q_proj.weight"), &[q_rows, HIDDEN]),
            k: load_bf16(map, header, &p("self_attn.k_proj.weight"), &[kv_rows, HIDDEN]),
            v: load_bf16(map, header, &p("self_attn.v_proj.weight"), &[kv_rows, HIDDEN]),
            q_norm: load_norm_f32(map, header, &p("self_attn.q_norm.weight"), &[a.head_dim]),
            k_norm: load_norm_f32(map, header, &p("self_attn.k_norm.weight"), &[a.head_dim]),
            o: load_bf16(map, header, &p("self_attn.o_proj.weight"), &[HIDDEN, q_rows]),
            post_attn_norm: load_norm_f32(map, header, &p("post_attention_layernorm.weight"), &[HIDDEN]),
            pre_ff_norm: load_norm_f32(map, header, &p("pre_feedforward_layernorm.weight"), &[HIDDEN]),
            gate: load_bf16(map, header, &p("mlp.gate_proj.weight"), &[INTERMEDIATE, HIDDEN]),
            up: load_bf16(map, header, &p("mlp.up_proj.weight"), &[INTERMEDIATE, HIDDEN]),
            down: load_bf16(map, header, &p("mlp.down_proj.weight"), &[HIDDEN, INTERMEDIATE]),
            post_ff_norm: load_norm_f32(map, header, &p("post_feedforward_layernorm.weight"), &[HIDDEN]),
            ple_gate: load_bf16(
                map,
                header,
                &p("ple_block.per_layer_input_gate.weight"),
                &[PER_LAYER, HIDDEN],
            ),
            ple_proj: load_bf16(
                map,
                header,
                &p("ple_block.per_layer_projection.weight"),
                &[HIDDEN, PER_LAYER],
            ),
            ple_norm: load_norm_f32(map, header, &p("ple_block.post_per_layer_input_norm.weight"), &[HIDDEN]),
            scalar,
        });
    }

    Ok(Weights {
        embed,
        ple_proj,
        ple_norm,
        layers,
        norm,
        projection,
    })
}
