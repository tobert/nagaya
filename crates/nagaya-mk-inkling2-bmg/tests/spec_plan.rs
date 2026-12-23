//! The plan of the engine from the real model folders: `config.json` and the header of the checkpoint, with no
//! weight bytes (spec 2.4).

mod common;

use common::Which;
use nagaya_family_inkling2::Inkling2Family;
use nagaya_family_inkling2::tokenizer::sha256_of;
use nagaya_mk_bmg::safetensors::{Dtype, MappedSafeTensors};
use nagaya_mk_inkling2_bmg::spec::{self, Config, Model};
use std::path::PathBuf;

fn folder(which: Which) -> PathBuf {
    common::model_weights(which).parent().unwrap().to_path_buf()
}

/// The identity takes the tokenizer hash and the template of the family library, so the check of the registry at the
/// start passes (spec 11.3, 12.3). The hash is `sha256:` and 64 hex digits of the whole `tokenizer.json`.
#[test]
fn the_text_facts_are_the_facts_of_the_family() {
    for which in Which::BOTH {
        if common::model_absent(which) {
            continue;
        }
        let dir = folder(which);
        let facts = spec::text_facts(&dir).unwrap();
        let family = Inkling2Family::from_dir(&dir).unwrap();
        assert_eq!(facts.tokenizer_hash, family.tokenizer_hash(), "{which:?}");
        let bytes = std::fs::read(dir.join("tokenizer.json")).unwrap();
        assert_eq!(facts.tokenizer_hash, sha256_of(&bytes), "{which:?}");
        let hex = facts.tokenizer_hash.strip_prefix("sha256:").unwrap();
        assert!(
            hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()),
            "{}",
            facts.tokenizer_hash
        );
        let (want_family, template) = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(t) => (nagaya_family_inkling2::FAMILY, t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
                nagaya_family_inkling2::FAMILY_BASE,
                nagaya_family_inkling2::BASE_RAW_TEMPLATE.to_owned(),
            ),
            Err(e) => panic!("{e}"),
        };
        assert_eq!(facts.family, want_family, "{which:?}");
        assert_eq!(facts.template, template, "{which:?}");
    }
}

/// Each model reads as itself, and the weights of the two take the same bytes: they share every tensor.
#[test]
fn the_folders_give_their_model_and_the_bytes_of_the_weights() {
    for (which, model) in [(Which::Mini, Model::Mini), (Which::Varloop, Model::Research)] {
        if common::model_absent(which) {
            continue;
        }
        let dir = folder(which);
        assert_eq!(Model::read(&dir), Ok(model));
        // 15,670,464,512 bytes of expert slabs and 3,210,903,552 bytes of the other tensors, with the rows of zeros of
        // the head and of the sink projections.
        assert_eq!(spec::weights_bytes(&dir), Ok(18_881_368_064));
        let config = Config {
            model_dir: dir,
            slots: vec![32_768; 3],
            max_block: spec::DEFAULT_MAX_BLOCK,
            extra_runs: spec::DEFAULT_EXTRA_RUNS,
            cache: nagaya_mk_inkling2_bmg::spec::KvFormat::F32,
            mode: None,
            template: None,
        };
        let limits = spec::plan(&config).unwrap();
        limits.check().unwrap();
        let weights = limits.memory.mandatory.iter().find(|t| t.name == "weights").unwrap();
        assert_eq!(weights.bytes, 18_881_368_064);
        let bad = Config {
            extra_runs: 12,
            ..config
        };
        assert!(spec::plan(&bad).unwrap_err().contains("extra_runs is 12"));
    }
}

/// A missing tensor, a tensor of another dtype and a tensor that the engine does not know are refused by name.
#[test]
fn a_header_with_another_tensor_is_refused() {
    if common::model_absent(Which::Mini) {
        return;
    }
    let map = MappedSafeTensors::open(&common::model_weights(Which::Mini)).unwrap();
    let tensors = map.view().unwrap().tensors;
    assert_eq!(spec::weights_bytes_of(&tensors), Ok(18_881_368_064));
    let amax = "model.llm.layers.3.mlp.experts.w2_weight_amax";
    let mut missing = tensors.clone();
    missing.remove(amax).unwrap();
    let e = spec::weights_bytes_of(&missing).unwrap_err();
    assert!(e.contains(&format!("holds no tensor {amax}")), "{e}");
    let scale = "model.llm.layers.21.mlp.experts.w13_weight_scale";
    let mut other = tensors.clone();
    other.get_mut(scale).unwrap().dtype = Dtype::F8E4M3;
    let e = spec::weights_bytes_of(&other).unwrap_err();
    assert!(e.contains(&format!("the tensor {scale} is F8E4M3")), "{e}");
    for name in ["model.mtp.norm.weight", "model.llm.layers.0.mlp.experts.w2_weight_bias"] {
        let mut extra = tensors.clone();
        let mut meta = tensors["model.llm.norm.weight"].clone();
        meta.name = name.to_owned();
        extra.insert(name.to_owned(), meta);
        let e = spec::weights_bytes_of(&extra).unwrap_err();
        assert!(
            e.contains(&format!("the tensor {name}, which the Inkling 2 engine does not know")),
            "{e}"
        );
    }
    // The plan checks the tensors of the tower, and they add no bytes to the term `weights`.
    let mut visual = tensors.clone();
    visual.retain(|name, _| !name.starts_with("model.visual."));
    let e = spec::weights_bytes_of(&visual).unwrap_err();
    assert!(e.contains("holds no tensor model.visual."), "{e}");
}

/// The load of the weights into a count gives the bytes of the plan, so the open of a card finds the plan's bytes.
#[test]
fn the_load_counts_the_bytes_of_the_plan() {
    if common::model_absent(Which::Mini) {
        return;
    }
    let map = MappedSafeTensors::open(&common::model_weights(Which::Mini)).unwrap();
    let view = map.view().unwrap();
    let mut count = nagaya_mk_inkling2_bmg::weights::Count::default();
    let w = nagaya_mk_inkling2_bmg::weights::load(&mut count, &view).unwrap();
    assert_eq!(count.bytes as u64, spec::weights_bytes_of(&view.tensors).unwrap());
    assert_eq!(count.bytes, 18_881_368_064);
    assert_eq!(w.layers.len(), 24);
    assert!(w.layers[20].mxfp8 && !w.layers[19].mxfp8);
    assert!(w.layers[6].gates.iter().all(|g| *g == 0), "a count gives no addresses");
}

/// The table of the plan is the list of the text tensors of the checkpoint, with their dtypes and shapes. A load of a
/// view with a tensor missing gives an error that names it, and it does not panic.
#[test]
fn the_table_of_the_plan_is_the_text_model_of_the_checkpoint() {
    if common::model_absent(Which::Mini) {
        return;
    }
    let map = MappedSafeTensors::open(&common::model_weights(Which::Mini)).unwrap();
    let mut view = map.view().unwrap();
    let mut table: Vec<(String, Dtype, Vec<usize>)> = spec::text_tensors();
    table.sort_by(|a, b| a.0.cmp(&b.0));
    let mut file: Vec<(String, Dtype, Vec<usize>)> = view
        .tensors
        .values()
        .filter(|m| m.name.starts_with("model.llm."))
        .map(|m| (m.name.clone(), m.dtype, m.shape.clone()))
        .collect();
    file.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(table, file);
    let name = "model.llm.layers.3.mlp_norm.weight";
    view.tensors.remove(name).unwrap();
    let mut count = nagaya_mk_inkling2_bmg::weights::Count::default();
    let e = nagaya_mk_inkling2_bmg::weights::load(&mut count, &view).unwrap_err();
    assert!(e.contains(&format!("holds no tensor {name}")), "{e}");
    assert_eq!(count.bytes, 0, "a refused load uploads nothing");
}
