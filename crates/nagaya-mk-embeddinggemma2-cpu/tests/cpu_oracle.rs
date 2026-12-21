//! Oracle comparison for `nagaya-mk-embeddinggemma2-cpu` against sentence-transformers 6.1.0 f32 golden files
//! (spec 8.3, 11.10). Gate: `< 1e-4` max absolute difference at every Matryoshka cut `[768, 512, 256, 128]`.

mod common;

use nagaya_abi::Embedding;
use nagaya_mk_embeddinggemma2_cpu::{Config, EmbeddingGemma2CpuEngine};

const GATE: f64 = 1e-4;

fn open(threads: u32) -> EmbeddingGemma2CpuEngine {
    EmbeddingGemma2CpuEngine::open_unchecked(
        Config {
            model_dir: common::model_dir(),
        },
        threads,
    )
    .expect("open EmbeddingGemma 2 CPU engine")
}

#[test]
fn hidden_states_match_reference_layer_by_layer() {
    if common::absent() || common::golden_absent("golden.safetensors") {
        return;
    }
    let golden = common::golden("golden.safetensors");
    let ids = golden["ascii.query.ids"].ids();
    let mut engine = open(4);
    let probes = engine.probes(&ids).expect("probes run");
    let report = |name: &str, got: &[f32], want: &str| -> f64 {
        let err = common::rel(got, &golden[want].f32());
        println!("{name}: relative error {err:.3e}");
        err
    };
    assert!(report("scaled embeddings", &probes.embed, "parts.embed") < 1e-7);
    assert!(report("per-layer inputs", &probes.ple, "parts.ple") < 1e-5);
    let mut worst = 0.0f64;
    for (l, layer) in probes.layers.iter().enumerate() {
        worst = worst.max(report(&format!("layer {l}"), layer, &format!("parts.layer{l}")));
    }
    let out = report("last output", &probes.out, "parts.token_embeddings");
    assert!(worst < 1e-4, "layer relative error {worst:.3e} >= 1e-4");
    assert!(out < 1e-4, "final output relative error {out:.3e} >= 1e-4");
}

#[test]
fn every_case_and_task_passes_gate_at_all_cuts() {
    if common::absent() || common::golden_absent("cases.json") || common::golden_absent("golden.safetensors") {
        return;
    }
    let golden = common::golden("golden.safetensors");
    let cases: serde_json::Value =
        serde_json::from_slice(&std::fs::read(common::golden_dir().join("cases.json")).unwrap()).unwrap();
    let mut engine = open(4);
    let (mut worst, mut lowest) = (0.0f64, 1.0f64);
    let mut failures = Vec::new();
    for case in cases["cases"].as_array().unwrap() {
        let key = format!("{}.{}", case["case"].as_str().unwrap(), case["task"].as_str().unwrap());
        let ids = golden[&format!("{key}.ids")].ids();
        assert_eq!(ids.len() as u64, case["tokens"].as_u64().unwrap(), "{key}");
        let start = std::time::Instant::now();
        let mean = engine.embed(&ids).expect("embed runs");
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(mean.len(), 768);
        let mut line = format!("{key:32} {:5} tokens {ms:8.1} ms", ids.len());
        for dims in [768usize, 512, 256, 128] {
            let got = common::normalized(&mean[..dims]);
            let want = golden[&format!("{key}.v{dims}")].f32();
            let err = common::max_abs(&got, &want);
            let cos = common::cosine(&got, &want);
            worst = worst.max(err);
            lowest = lowest.min(cos);
            line += &format!("  {dims}: {err:.2e} cos {cos:.9}");
            if err >= GATE {
                failures.push(format!("{key} at {dims}: {err:.3e}"));
            }
        }
        println!("{line}");
    }
    println!("against f32: worst max_abs {worst:.3e}, lowest cosine {lowest:.9}");
    assert!(failures.is_empty(), "past gate {GATE}: {failures:#?}");
}
