//! Host `f32` forward pass oracle & split-cache verification gated on `QWEN4_MODEL_DIR`.

use std::path::{Path, PathBuf};

use nagaya_mk_qwen4_gfx1151::host::{HostModel, HostState};
use safetensors::SafeTensors;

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

fn f32_slice(st: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let view = st.tensor(name).unwrap_or_else(|e| panic!("missing {name}: {e}"));
    let (chunks, rem) = view.data().as_chunks::<4>();
    assert!(rem.is_empty());
    chunks.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn host_forward_matches_oracle_and_split_cache() {
    let Some(dir) = model_dir() else { return };
    let oracle_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../nagaya-family-qwen4/tests/fixtures/oracle.json");
    let oracle: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&oracle_path).expect("read oracle.json")).unwrap();
    let plain = &oracle["prompts"][0];
    assert_eq!(plain["name"].as_str(), Some("plain"));
    let ids: Vec<u32> = plain["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want_top_ids: Vec<usize> = plain["top_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let want_top_logits: Vec<f32> = plain["top_logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let want_lse = plain["logsumexp"].as_f64().unwrap();

    let model = HostModel::open(&dir).expect("open HostModel");
    let mut state_full = HostState::new();
    let out_full = model
        .forward(&mut state_full, &ids, &[0, 1, 2, 3, 39])
        .expect("full host forward");

    // If golden intermediates from tools/qwen4_oracle_fixture.py are present, check every layer!
    let golden_path = Path::new("/tmp/qwen4-golden/plain.safetensors");
    if golden_path.exists() {
        let bytes = std::fs::read(golden_path).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let d_embed = max_abs_diff(&out_full.embed, &f32_slice(&st, "embed"));
        let d_l0 = max_abs_diff(&out_full.layer_outs[&0], &f32_slice(&st, "L0.out"));
        let d_ple = max_abs_diff(out_full.ple_delta.as_ref().unwrap(), &f32_slice(&st, "L1.ple"));
        let d_l1 = max_abs_diff(&out_full.layer_outs[&1], &f32_slice(&st, "L1.out"));
        let d_l2 = max_abs_diff(&out_full.layer_outs[&2], &f32_slice(&st, "L2.out"));
        let d_l3 = max_abs_diff(&out_full.layer_outs[&3], &f32_slice(&st, "L3.out"));
        let d_l39 = max_abs_diff(&out_full.layer_outs[&39], &f32_slice(&st, "L39.out"));
        let d_fold = max_abs_diff(&out_full.final_fold, &f32_slice(&st, "final_fold"));
        let d_logits = max_abs_diff(&out_full.logits_last, &f32_slice(&st, "logits_last"));
        eprintln!(
            "host vs golden max_abs_diff: embed={d_embed:.2e} L0={d_l0:.2e} L1.ple={d_ple:.2e} L1={d_l1:.2e} L2={d_l2:.2e} L3={d_l3:.2e} L39={d_l39:.2e} fold={d_fold:.2e} logits={d_logits:.2e}"
        );
        assert!(d_embed == 0.0, "embed diff {d_embed}");
        assert!(d_l0 < 1e-4, "L0 diff {d_l0}");
        assert!(d_ple < 1e-4, "L1.ple diff {d_ple}");
        assert!(d_l1 < 1e-4, "L1 diff {d_l1}");
        assert!(d_l2 < 1e-4, "L2 diff {d_l2}");
        assert!(d_l3 < 1e-4, "L3 diff {d_l3}");
        assert!(d_l39 < 5e-4, "L39 diff {d_l39}");
        assert!(d_fold < 5e-4, "fold diff {d_fold}");
        assert!(d_logits < 5e-4, "logits diff {d_logits}");
    }

    // Check top-64 logits & logsumexp against oracle.json.
    let mut max_top_diff = 0.0f32;
    for (&id, &want) in want_top_ids.iter().zip(&want_top_logits) {
        let got = out_full.logits_last[id];
        max_top_diff = max_top_diff.max((got - want).abs());
    }
    let max_l = out_full
        .logits_last
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let got_lse = max_l
        + out_full
            .logits_last
            .iter()
            .map(|&v| (f64::from(v) - max_l).exp())
            .sum::<f64>()
            .ln();
    let lse_diff = (got_lse - want_lse).abs();
    eprintln!("host vs oracle.json (plain): max_top64_diff={max_top_diff:.2e}, lse_diff={lse_diff:.2e}");
    assert!(max_top_diff < 5e-4, "top-64 logit diff {max_top_diff}");
    assert!(lse_diff < 5e-4, "logsumexp diff {lse_diff}");

    // Split-pass cache equivalence: feed 3 tokens then 2 tokens and verify logits & state match!
    let mut state_split = HostState::new();
    model.forward(&mut state_split, &ids[..3], &[]).expect("split part 1");
    let out_split = model.forward(&mut state_split, &ids[3..], &[]).expect("split part 2");
    let split_diff = max_abs_diff(&out_full.logits_last, &out_split.logits_last);
    eprintln!("host full vs split (3+2) max_abs_diff={split_diff:.2e}");
    assert!(split_diff < 1e-5, "split-pass cache mismatch: {split_diff}");
    assert_eq!(state_full.pos, state_split.pos);
    assert_eq!(state_full.ple_hist, state_split.ple_hist);
    assert_eq!(state_full.ple_conv, state_split.ple_conv);
    assert_eq!(state_full.gdn_conv, state_split.gdn_conv);
    assert_eq!(state_full.gdn_state, state_split.gdn_state);
    assert_eq!(state_full.kv, state_split.kv);
    assert_eq!(state_full.idx_keys, state_split.idx_keys);
    assert_eq!(state_full.idx_pooled, state_split.idx_pooled);
}
