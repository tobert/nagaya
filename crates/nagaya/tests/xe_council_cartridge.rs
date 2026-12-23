//! The HTTP build and generation path for native cartridges on an exclusive B70.
#![cfg(feature = "xe")]

mod card_support;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use nagaya::{
    admission::Registry,
    cpu_sets::for_machine_with_devices_ignoring,
    http::{Council, router},
    inventory::Probe,
    lifecycle::{self, Options},
    probe::FileProbe,
    profile::PlacementProfile,
    serving::{FamilyRegistry, council},
};
use nagaya_family_inkling2::tokenizer::Tokenizer;
use nagaya_mk_inkling2_bmg::{
    Inkling2Engine, cartridge,
    spec::{Config, DEFAULT_MAX_BLOCK, MAX_EXTRA_RUNS, SLOT_TOKENS},
};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Duration};
use tower::ServiceExt;

fn send(council: &Arc<Council>, method: &str, path: &str, body: Body, mime: &str) -> (StatusCode, Value) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let request = Request::builder()
                .method(method)
                .uri(path)
                .header("content-type", mime)
                .body(body)
                .unwrap();
            let reply = router(Arc::clone(council)).oneshot(request).await.unwrap();
            let status = reply.status();
            let bytes = to_bytes(reply.into_body(), 1 << 20).await.unwrap();
            (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
        })
}

#[test]
#[ignore = "needs an exclusively available B70 card and Inkling 2 Mini weights"]
fn council_build_mounts_a_cartridge_and_generation_restores_the_head() {
    let model = PathBuf::from(std::env::var_os("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR"));
    let tokenizer = Tokenizer::from_file(&model.join("tokenizer.json")).unwrap();
    let source = include_str!("../../nagaya-mk-inkling2-bmg/tests/xe_bits.rs");
    let source_digest = format!("blake3:{}", blake3::hash(source.as_bytes()).to_hex());
    let artifact_dir = tempfile::tempdir().unwrap();
    let id = {
        let mut engine = Inkling2Engine::open(
            Config {
                model_dir: model.clone(),
                slots: vec![SLOT_TOKENS; 2],
                max_block: DEFAULT_MAX_BLOCK,
                extra_runs: MAX_EXTRA_RUNS,
                cache: Default::default(),
                mode: None,
                template: None,
            },
            &nagaya_mk_bmg::test_cards::card(),
        )
        .unwrap();
        cartridge::compile(&mut engine, 0, &tokenizer, source, artifact_dir.path()).unwrap()
    };

    let card = card_support::device();
    let probe = FileProbe::new("/");
    let mut inventory = Probe::probe(&probe).unwrap();
    let ignored: Vec<String> = inventory
        .devices
        .iter()
        .filter(|d| d.pci_address.ends_with("80:00.0"))
        .map(|d| d.pci_address.clone())
        .collect();
    inventory.ignore(&ignored).unwrap();
    let dir = model.display();
    let placement = PlacementProfile::parse(&format!(
        "[[engines]]\nname = \"inkling2-mini\"\nkind = \"mk-inkling2-bmg\"\ndevices = [{card}]\nshare = 1\n\
         [engines.config]\nmodel_dir = \"{dir}\"\nslots = 2\nextra_runs = 48\n\
         [engines.family]\nmodel_dir = \"{dir}\"\n\
         [[budgets]]\ntiers = [\"device(0)\"]\nbytes = 34359738368\n\
         [[budgets]]\ntiers = [\"device(1)\"]\nbytes = 34359738368\n\
         [[budgets]]\ntiers = [\"host\"]\nbytes = 34359738368\n\
         [store]\nnvme = 17179869184\nhost = 8589934592\nobjects = 4294967296\n"
    ))
    .unwrap();
    let store = tempfile::tempdir().unwrap();
    let sets = for_machine_with_devices_ignoring(&probe, &ignored).unwrap();
    let ready = lifecycle::start_with(
        placement.clone(),
        Registry::compiled_in(),
        inventory,
        store.path(),
        None,
        Options::new(Duration::from_secs(600)).cpu_sets(sets),
    )
    .unwrap();
    let ports = ready.process.ports();
    let council = Arc::new(
        council(
            &FamilyRegistry::compiled_in(),
            &placement,
            &ready.opened,
            &ports,
            store.path(),
            &[],
            None,
        )
        .unwrap(),
    );

    let object = format!("blake3:{}", id.hex());
    let context = json!({"thinking":false,"messages":[{"role":"user","snap":true,"content":[
        {"type":"text","text":"Evidence [E1]:\n"},
        {"type":"cartridge","id":object,"source_digest":source_digest},
        {"type":"text","text":"\nEnd evidence."}
    ]}]});
    let call = |path: &str, value: Value| {
        send(
            &council,
            "POST",
            path,
            Body::from(value.to_string()),
            "application/json",
        )
    };
    let build = |dry_run: bool, context: &Value| {
        call(
            "/council/v2/contexts",
            json!({"model":"inkling2-mini","dry_run":dry_run,"context":context}),
        )
    };
    let (status, body) = build(true, &context);
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    let (status, body) = send(
        &council,
        "PUT",
        &format!("/council/v2/objects/{object}"),
        Body::from(std::fs::read(artifact_dir.path().join(id.hex())).unwrap()),
        gogi_proto::objects::CARTRIDGE_MIME,
    );
    assert!(status.is_success(), "{status}: {body}");
    let mut stale = context.clone();
    stale["messages"][0]["content"][1]["source_digest"] = json!(format!("blake3:{}", "0".repeat(64)));
    let (status, body) = build(false, &stale);
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, plan) = build(true, &context);
    assert_eq!(status, StatusCode::OK, "{plan}");
    assert_eq!(
        plan["cartridge"]["mounted"],
        json!(tokenizer.encode_content(source).unwrap().len())
    );
    assert!(plan["snapshots"].as_array().unwrap().is_empty(), "{plan}");
    let (status, first) = build(false, &context);
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(first["cartridge"], plan["cartridge"]);
    let (status, again) = build(true, &context);
    assert_eq!(status, StatusCode::OK, "{again}");
    assert_eq!(again["from"], first["head"]);
    assert_eq!(again["cartridge"]["mounted"], json!(0));

    let mut question = context.clone();
    question["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"user","content":"What is the evidence about?"}));
    let (status, generated) = call(
        "/council/v2/generations",
        json!({"model":"inkling2-mini","context":question,"max_tokens":2,"sample":{"temperature":0}}),
    );
    assert_eq!(status, StatusCode::OK, "{generated}");
    assert_eq!(generated["usage"]["kept"], first["usage"]["prompt"]);
    let (status, by_parent) = call(
        "/council/v2/generations",
        json!({"model":"inkling2-mini","context":{"parent": first["context"],
        "messages":[{"role":"user","content":"What is the evidence about?"}]},
        "max_tokens":2,"sample":{"temperature":0}}),
    );
    assert_eq!(status, StatusCode::OK, "{by_parent}");
    assert!(by_parent["usage"]["kept"].as_u64().unwrap() >= first["usage"]["prompt"].as_u64().unwrap());

    // A second mount in the same message uses the state produced by the first mount.
    let mut twice = context;
    let parts = twice["messages"][0]["content"].as_array_mut().unwrap();
    let cartridge = parts[1].clone();
    parts[0]["text"] = json!("Fresh two-cartridge context:");
    parts.push(json!({"type":"text","text":"Second excerpt:"}));
    parts.push(cartridge);
    let (status, second) = build(false, &twice);
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_ne!(second["head"], first["head"]);
    assert!(second["from"].is_null(), "{second}");
    assert_eq!(
        second["cartridge"]["mounted"].as_u64().unwrap(),
        first["cartridge"]["mounted"].as_u64().unwrap() * 2
    );
    // A continuation of an open assistant message after a cartridge: the context before the open message renders with
    // the same cartridge, and the reply continues the prefilled words.
    let mut open = question.clone();
    open["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"assistant","content":"The evidence is about","continue":true}));
    let (status, continued) = call(
        "/council/v2/generations",
        json!({"model":"inkling2-mini","context":open,"max_tokens":8,"sample":{"temperature":0}}),
    );
    assert_eq!(status, StatusCode::OK, "{continued}");
    assert!(
        continued["content"]
            .as_str()
            .unwrap()
            .starts_with("The evidence is about"),
        "{continued}"
    );
    assert_eq!(continued["usage"]["reasoning"], json!(0), "{continued}");
    eprintln!(
        "cartridge build: {first}; warm generation usage: {}",
        generated["usage"]
    );
    drop(council);
}
