//! Wiring, admission, refusal, and end-to-end `/council/v2/embeddings` tests for `mk-embeddinggemma2-cpu`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use gogi_proto::embeddings::norm;
use nagaya::admission::{Factory, GroupDevice, Registry};
use nagaya::embeddinggemma2::{EmbeddingGemma2CpuFactory, KIND_CPU, embedding_services};
use nagaya::http::{Council, router};
use nagaya::inventory::Inventory;
use nagaya::process::Start;
use nagaya::profile::{BudgetSpec, CpuSpec, EnginePlacement, PlacementProfile, Residency, StoreSpec, TierSpec};
use nagaya_abi::Tier;
use serde_json::{Value, json};
use tower::ServiceExt;

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("EMBEDDINGGEMMA2_MODEL_DIR") {
        Some(dir) => Some(PathBuf::from(dir)),
        None if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") => {
            panic!("EMBEDDINGGEMMA2_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS=1")
        }
        None => {
            eprintln!("skipped: EMBEDDINGGEMMA2_MODEL_DIR is not set; set it to the google/embeddinggemma-2 directory");
            None
        }
    }
}

fn table(text: &str) -> toml::Table {
    text.parse().unwrap()
}

fn send(council: &Arc<Council>, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = router(Arc::clone(council)).oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    })
}

#[test]
fn registry_always_registers_mk_embeddinggemma2_cpu() {
    let registry = Registry::compiled_in();
    assert!(
        registry.factory(KIND_CPU).is_some(),
        "{KIND_CPU} must be registered unconditionally in Registry::compiled_in()"
    );
}

#[test]
fn factory_refuses_devices_on_plan_and_open() {
    let dev = GroupDevice {
        id: 0,
        name: "gpu".into(),
        pci_address: "0000:00:00.0".into(),
        memory_bytes: 1,
    };
    let cfg = table("model_dir = \"/eg2\"");
    let plan_err = EmbeddingGemma2CpuFactory
        .plan(&cfg, std::slice::from_ref(&dev))
        .unwrap_err();
    assert!(
        plan_err.message.contains("CPU group") && plan_err.message.contains("devices = []"),
        "{}",
        plan_err.message
    );
    let open_err = EmbeddingGemma2CpuFactory.open(&cfg, &[dev]).err().unwrap();
    assert!(
        open_err.message.contains("CPU group") && open_err.message.contains("devices = []"),
        "{}",
        open_err.message
    );
}

#[test]
fn cpu_profile_admits_and_serves_council_embeddings() {
    let Some(dir) = model_dir() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = toml::Table::new();
    cfg.insert("model_dir".into(), toml::Value::String(dir.display().to_string()));
    let profile = PlacementProfile {
        engines: vec![EnginePlacement {
            name: "embeddinggemma-2".to_owned(),
            kind: KIND_CPU.to_owned(),
            devices: vec![],
            config: cfg.clone(),
            family: cfg,
            lab: toml::Table::new(),
            aliases: Vec::new(),
            share: 1,
            residency: Residency::Resident,
            pinned: true,
        }],
        budgets: vec![BudgetSpec {
            tiers: vec![TierSpec::from(Tier::Host)],
            bytes: 4 << 30,
        }],
        store: Some(StoreSpec {
            nvme: 1 << 20,
            host: None,
            interval_copies: 0,
            objects: None,
        }),
        cpu: Some(CpuSpec { threads: 2 }),
    };
    let inventory = Inventory {
        devices: vec![],
        host_bytes: 8 << 30,
    };
    let mut process = Start::new(profile.clone(), Registry::compiled_in(), inventory)
        .store(tmp.path())
        .heartbeat(Duration::from_millis(50))
        .timeout(Duration::from_secs(60))
        .start()
        .expect("CPU-group profile admits mk-embeddinggemma2-cpu");
    process
        .wait_opens(Duration::from_secs(60))
        .expect("CPU engine opens and passes canary");

    let services = embedding_services(&profile, &process.ports()).expect("embedding_services builds for KIND_CPU");
    assert_eq!(services.len(), 1);
    let council = Arc::new(
        Council::new(Vec::new(), None)
            .unwrap()
            .with_embeddings(services)
            .with_loads(process.ports()),
    );

    let (status, body) = send(
        &council,
        "POST",
        "/council/v2/embeddings",
        json!({
            "model": "embeddinggemma-2",
            "task": "query",
            "inputs": ["The quick brown fox jumps over the lazy dog."]
        }),
    );
    assert_eq!(status, StatusCode::OK, "{body}");
    let vec_vals: Vec<f32> = body["embeddings"][0]["vector"]
        .as_array()
        .expect("vector array")
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(vec_vals.len(), 768);
    let l2 = norm(&vec_vals);
    assert!((l2 - 1.0).abs() < 1e-4, "expected unit norm vector, got {l2}");
}
