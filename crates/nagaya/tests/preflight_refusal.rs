//! Integration tests for Milestone 40 preflight `PassErrorKind::Refused` handling (spec 8.5).
//!
//! Verifies:
//! - Text generation: `PassErrorKind::Refused` on the first unjoined pass (nothing fed yet) returns 400
//!   `invalid_request` (`"nothing ran: ..."`), logs zero `"quantum failed:"` lines, frees slots, and leaves the
//!   council healthy for subsequent requests.
//! - Text generation: `PassErrorKind::Refused` AFTER prefill has already mutated the slot (decode pass), or
//!   `PassErrorKind::Ran(PassStatus::Poison)` on pass 0, stays 500 Internal Server Error and records the process
//!   failure (spec 8.5).
//! - Embeddings and Beats: `PassErrorKind::Refused` on item/chunk 0 returns 400 `invalid_request` naming
//!   `inputs[0]` / `audio` without tripping spec 8.5.

mod peer_support;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use nagaya::admission::{Factory, GroupDevice, OpenError, PlanError, Registry};
use nagaya::beats::BeatsService;
use nagaya::council::{Service, ServiceConfig};
use nagaya::embedding::{EmbeddingConfig, EmbeddingService};
use nagaya::http::{Council, Served, router};
use nagaya::process::Start;
use nagaya_abi::fake::{FakeAlways, FakeEmbedder};
use nagaya_abi::{
    Beats, Coverage, Embedding, Engine, Identity, Limits, Parts, PassError, PassErrorKind, PassOut, PassStatus, Seal,
    Segment, SlotLimit, Slots, Tap, Tier,
};
use nagaya_family_beatthis::audio;
use nagaya_family_toy::ToyFamily;
use nagaya_store::ContentId;
use nagaya_store::objects::ObjectStore;
use peer_support::{ENGINE, inventory, profile_with_copies};
use serde_json::{Value, json};
use tower::ServiceExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultMode {
    None,
    PreflightRefused,
    PostPrefillRefused,
    PreflightPoison,
}

#[derive(Default)]
struct FaultState {
    mode: FaultMode,
}

impl Default for FaultMode {
    fn default() -> Self {
        FaultMode::None
    }
}

struct FaultTextEngine {
    inner: FakeAlways,
    state: Arc<Mutex<FaultState>>,
    calls: usize,
}

impl FaultTextEngine {
    fn new(state: Arc<Mutex<FaultState>>) -> Self {
        let slots = vec![SlotLimit {
            bytes: 65_536,
            count: 2,
            tokens: 4096,
        }];
        Self {
            inner: FakeAlways::with_slots(slots).with_vocab(gogi_toy::VOCAB),
            state,
            calls: 0,
        }
    }
}

impl Engine for FaultTextEngine {
    fn identity(&self) -> Identity {
        self.inner.identity()
    }

    fn limits(&self) -> Limits {
        self.inner.limits()
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        let first_pos = segments.first().and_then(|s| s.positions.first()).copied().unwrap_or(0);
        self.calls += 1;
        let mode = self.state.lock().unwrap().mode;
        match mode {
            FaultMode::PreflightRefused if first_pos == 0 => {
                self.state.lock().unwrap().mode = FaultMode::None;
                return Err(PassError {
                    kind: PassErrorKind::Refused,
                    message: "bad control span".to_owned(),
                });
            }
            FaultMode::PreflightPoison if first_pos == 0 => {
                self.state.lock().unwrap().mode = FaultMode::None;
                return Err(PassError {
                    kind: PassErrorKind::Ran(PassStatus::Poison),
                    message: "device poison on pass 0".to_owned(),
                });
            }
            FaultMode::PostPrefillRefused if first_pos > 0 => {
                self.state.lock().unwrap().mode = FaultMode::None;
                return Err(PassError {
                    kind: PassErrorKind::Refused,
                    message: "decode refused after prefill".to_owned(),
                });
            }
            _ => {}
        }
        self.inner.pass(segments, taps)
    }

    fn last_error(&self) -> Option<String> {
        self.inner.last_error()
    }

    fn parts(&mut self) -> Option<&mut dyn Parts> {
        self.inner.parts()
    }

    fn coverage(&mut self) -> Option<&mut dyn Coverage> {
        self.inner.coverage()
    }

    fn seal(&mut self) -> Option<&mut dyn Seal> {
        self.inner.seal()
    }

    fn slots(&mut self) -> Option<&mut dyn Slots> {
        self.inner.slots()
    }
}

struct FaultTextFactory(Arc<Mutex<FaultState>>);

impl Factory for FaultTextFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(FaultTextEngine::new(Arc::clone(&self.0)).limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(FaultTextEngine::new(Arc::clone(&self.0))))
    }
}

struct FakeRefusingEmbed {
    fail_first: Arc<Mutex<bool>>,
}

impl FakeRefusingEmbed {
    fn limits(&self) -> Limits {
        let mut limits = FakeEmbedder::new(768, 2048, 1024).limits();
        limits.memory.mandatory = vec![nagaya_abi::MandatoryTerm {
            name: "weights".to_owned(),
            tier: Tier::Device(0),
            bytes: 1024,
            lifetime: nagaya_abi::Lifetime::Engine,
            kinds: vec![nagaya_abi::Kind::Embed],
        }];
        limits
    }
}

impl Engine for FakeRefusingEmbed {
    fn identity(&self) -> Identity {
        FakeEmbedder::new(768, 2048, 1024).identity()
    }

    fn limits(&self) -> Limits {
        FakeRefusingEmbed::limits(self)
    }

    fn pass(&mut self, _segments: &[Segment], _taps: &[Tap]) -> Result<PassOut, PassError> {
        Err(PassError {
            kind: PassErrorKind::Refused,
            message: "embedding engine takes embed calls only".to_owned(),
        })
    }

    fn last_error(&self) -> Option<String> {
        None
    }

    fn embedding(&mut self) -> Option<&mut dyn Embedding> {
        Some(self)
    }
}

impl Embedding for FakeRefusingEmbed {
    fn embedding_dimension(&self) -> u32 {
        768
    }

    fn embedding_max_tokens(&self) -> u32 {
        2048
    }

    fn embed(&mut self, _ids: &[u32]) -> Result<Vec<f32>, PassError> {
        if std::mem::take(&mut *self.fail_first.lock().unwrap()) {
            return Err(PassError {
                kind: PassErrorKind::Refused,
                message: "bad token id in input".to_owned(),
            });
        }
        Ok(vec![1.0; 768])
    }
}

struct FakeRefusingEmbedFactory(Arc<Mutex<bool>>);

impl Factory for FakeRefusingEmbedFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(FakeRefusingEmbed {
            fail_first: Arc::clone(&self.0),
        }
        .limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(FakeRefusingEmbed {
            fail_first: Arc::clone(&self.0),
        }))
    }
}

struct FakeRefusingBeats {
    fail_first: Arc<Mutex<bool>>,
}

impl FakeRefusingBeats {
    fn limits(&self) -> Limits {
        let mut limits = nagaya_abi::fake::FakeAlways::new().limits();
        limits.capabilities = vec![nagaya_abi::Capability::Beats];
        limits.memory.mandatory = vec![nagaya_abi::MandatoryTerm {
            name: "weights".to_owned(),
            tier: Tier::Device(0),
            bytes: 1024,
            lifetime: nagaya_abi::Lifetime::Engine,
            kinds: vec![nagaya_abi::Kind::Beats],
        }];
        limits
    }
}

impl Engine for FakeRefusingBeats {
    fn identity(&self) -> Identity {
        let mut id = FakeAlways::new().identity();
        id.model = "beatthis-test".to_owned();
        id
    }

    fn limits(&self) -> Limits {
        FakeRefusingBeats::limits(self)
    }

    fn pass(&mut self, _segments: &[Segment], _taps: &[Tap]) -> Result<PassOut, PassError> {
        Err(PassError {
            kind: PassErrorKind::Refused,
            message: "beats engine takes beats calls only".to_owned(),
        })
    }

    fn last_error(&self) -> Option<String> {
        None
    }

    fn beats(&mut self) -> Option<&mut dyn Beats> {
        Some(self)
    }
}

impl Beats for FakeRefusingBeats {
    fn beats_max_frames(&self) -> u32 {
        16_384
    }

    fn beats(&mut self, _rows: &[f32], frames: u32) -> Result<Vec<f32>, PassError> {
        if std::mem::take(&mut *self.fail_first.lock().unwrap()) {
            return Err(PassError {
                kind: PassErrorKind::Refused,
                message: "clip rejected before running".to_owned(),
            });
        }
        Ok(vec![0.0; frames as usize * 2])
    }
}

struct FakeRefusingBeatsFactory(Arc<Mutex<bool>>);

impl Factory for FakeRefusingBeatsFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(FakeRefusingBeats {
            fail_first: Arc::clone(&self.0),
        }
        .limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(FakeRefusingBeats {
            fail_first: Arc::clone(&self.0),
        }))
    }
}

struct TextRig {
    app: axum::Router,
    council: Arc<Council>,
    fault: Arc<Mutex<FaultState>>,
    _process: nagaya::process::Process,
    _dir: tempfile::TempDir,
}

fn start_text_rig() -> TextRig {
    let fault: Arc<Mutex<FaultState>> = Arc::default();
    let dir = tempfile::tempdir().unwrap();
    let mut registry = Registry::new();
    registry.register("term", Box::new(FaultTextFactory(Arc::clone(&fault))));
    let profile = profile_with_copies(1 << 20, 1 << 24, None, 0);
    let mut process = Start::new(profile, registry, inventory())
        .store(dir.path())
        .heartbeat(Duration::from_millis(10))
        .timeout(Duration::from_secs(10))
        .start()
        .unwrap();
    process.wait_opens(Duration::from_secs(10)).unwrap();
    let mut cfg = ServiceConfig::new("toy", ENGINE);
    cfg.context_tokens = 4096;
    cfg.decision_context_tokens = 4096;
    let service = Service::attach_with_clock(
        process.ports(),
        Arc::new(ToyFamily::new()),
        dir.path(),
        cfg,
        Arc::new(|| 1_000_000),
    )
    .unwrap();
    let council = Arc::new(
        Council::new(
            vec![Served {
                service,
                aliases: Vec::new(),
                device: None,
            }],
            None,
        )
        .unwrap(),
    );
    let app = router(Arc::clone(&council));
    TextRig {
        app,
        council,
        fault,
        _process: process,
        _dir: dir,
    }
}

async fn post_json(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }));
    (status, value)
}

fn gen_body() -> Value {
    json!({
        "model": "toy",
        "context": {
            "thinking": false,
            "messages": [{"role": "user", "content": "hello"}]
        },
        "max_tokens": 4,
        "sample": {"temperature": 0.0, "seed": 0}
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn text_preflight_refusal_returns_400_logs_no_failure_and_keeps_service_healthy() {
    let rig = start_text_rig();
    rig.fault.lock().unwrap().mode = FaultMode::PreflightRefused;

    let mut result = None;
    let lines = nagaya_telemetry::testing::log_lines(|| {
        let rt = tokio::runtime::Handle::current();
        result = Some(tokio::task::block_in_place(|| {
            rt.block_on(post_json(&rig.app, "/council/v2/generations", gen_body()))
        }));
    });
    let (status, body) = result.unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request", "{body}");
    let msg = body["error"]["message"].as_str().unwrap_or("");
    assert!(msg.starts_with("nothing ran:"), "expected 'nothing ran:' prefix: {msg}");
    assert!(msg.contains("bad control span"), "expected engine message: {msg}");
    let failures: Vec<_> = lines.iter().filter(|l| l.starts_with("quantum failed:")).collect();
    assert!(failures.is_empty(), "preflight refusal must not log quantum failed: {failures:?}");
    assert!(rig.council.failure().is_none(), "preflight refusal must not fail the process");

    // Subsequent valid request succeeds (slots released, service healthy).
    let (st_ok, b_ok) = post_json(&rig.app, "/council/v2/generations", gen_body()).await;
    assert_eq!(st_ok, StatusCode::OK, "{b_ok}");
}

#[tokio::test]
async fn post_prefill_refusal_and_preflight_poison_still_return_500_and_stop_process() {
    let poison_rig = start_text_rig();
    poison_rig.fault.lock().unwrap().mode = FaultMode::PreflightPoison;
    let (st_p, b_p) = post_json(&poison_rig.app, "/council/v2/generations", gen_body()).await;
    assert_eq!(st_p, StatusCode::INTERNAL_SERVER_ERROR, "{b_p}");
    assert!(
        poison_rig.council.failure().is_some(),
        "PassErrorKind::Ran(Poison) on pass 0 must trigger spec 8.5 failure"
    );

    let decode_rig = start_text_rig();
    decode_rig.fault.lock().unwrap().mode = FaultMode::PostPrefillRefused;
    let (st_d, b_d) = post_json(&decode_rig.app, "/council/v2/generations", gen_body()).await;
    assert_eq!(st_d, StatusCode::INTERNAL_SERVER_ERROR, "{b_d}");
    assert!(
        decode_rig.council.failure().is_some(),
        "Refused after prefill mutated the slot must trigger spec 8.5 failure"
    );
}

fn make_wav_22k_mono(seconds: f64) -> Vec<u8> {
    let sr = audio::SAMPLE_RATE;
    let total = (seconds * f64::from(sr)).round() as usize;
    let data_bytes = (total * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    out.resize(44 + data_bytes as usize, 0);
    out
}

#[tokio::test]
async fn embeddings_and_beats_preflight_refusals_return_400_and_keep_service_healthy() {
    // Embeddings
    let embed_fail = Arc::new(Mutex::new(true));
    let dir_e = tempfile::tempdir().unwrap();
    let mut reg_e = Registry::new();
    reg_e.register("term", Box::new(FakeRefusingEmbedFactory(Arc::clone(&embed_fail))));
    let mut proc_e = Start::new(profile_with_copies(1 << 20, 1 << 24, None, 0), reg_e, inventory())
        .store(dir_e.path())
        .heartbeat(Duration::from_millis(10))
        .timeout(Duration::from_secs(10))
        .start()
        .unwrap();
    proc_e.wait_opens(Duration::from_secs(10)).unwrap();
    let emb_cfg = EmbeddingConfig::new("eg2-test", ENGINE);
    let emb_svc = EmbeddingService::new(emb_cfg, Arc::new(ToyEmbedFamily), proc_e.ports()).unwrap();
    let council_e = Arc::new(Council::new(Vec::new(), None).unwrap().with_embeddings(vec![emb_svc]));
    let app_e = router(Arc::clone(&council_e));
    let (st_e, b_e) = post_json(
        &app_e,
        "/council/v2/embeddings",
        json!({"model": "eg2-test", "task": "query", "inputs": ["hello"]}),
    )
    .await;
    assert_eq!(st_e, StatusCode::BAD_REQUEST, "{b_e}");
    assert_eq!(b_e["error"]["param"], "inputs[0]", "{b_e}");
    assert!(council_e.failure().is_none(), "{b_e}");
    let (st_e2, b_e2) = post_json(
        &app_e,
        "/council/v2/embeddings",
        json!({"model": "eg2-test", "task": "query", "inputs": ["hello"]}),
    )
    .await;
    assert_eq!(st_e2, StatusCode::OK, "{b_e2}");

    // Beats
    let beats_fail = Arc::new(Mutex::new(true));
    let dir_b = tempfile::tempdir().unwrap();
    let mut reg_b = Registry::new();
    reg_b.register("term", Box::new(FakeRefusingBeatsFactory(Arc::clone(&beats_fail))));
    let mut proc_b = Start::new(profile_with_copies(1 << 20, 1 << 24, None, 0), reg_b, inventory())
        .store(dir_b.path())
        .heartbeat(Duration::from_millis(10))
        .timeout(Duration::from_secs(10))
        .start()
        .unwrap();
    proc_b.wait_opens(Duration::from_secs(10)).unwrap();
    let store = Arc::new(Mutex::new(
        ObjectStore::open(&dir_b.path().join("objects"), 1 << 24).unwrap(),
    ));
    let wav = make_wav_22k_mono(1.0);
    let wav_id = format!("blake3:{}", blake3::hash(&wav).to_hex());
    {
        let content = ContentId::from_hex(wav_id.trim_start_matches("blake3:")).unwrap();
        let mut s = store.lock().unwrap();
        let staged = s.staging_path();
        std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
        std::fs::write(&staged, &wav).unwrap();
        s.commit(&content, "audio/wav", &staged, wav.len() as u64, 0).unwrap();
    }
    let beats_svc = BeatsService::new(ENGINE, proc_b.ports()).unwrap();
    let council_b = Arc::new(
        Council::new(Vec::new(), None)
            .unwrap()
            .with_object_store(store)
            .with_beats(vec![beats_svc]),
    );
    let app_b = router(Arc::clone(&council_b));
    let (st_b, b_b) = post_json(
        &app_b,
        "/nagaya/v1/analysis/beats",
        json!({"model": ENGINE, "audio": wav_id}),
    )
    .await;
    assert_eq!(st_b, StatusCode::BAD_REQUEST, "{b_b}");
    assert_eq!(b_b["error"]["param"], "audio", "{b_b}");
    assert!(council_b.failure().is_none(), "{b_b}");
    let (st_b2, b_b2) = post_json(
        &app_b,
        "/nagaya/v1/analysis/beats",
        json!({"model": ENGINE, "audio": wav_id}),
    )
    .await;
    assert_eq!(st_b2, StatusCode::OK, "{b_b2}");
}

struct ToyEmbedFamily;

impl nagaya::embedding::EmbedFamily for ToyEmbedFamily {
    fn tasks(&self) -> Vec<String> {
        vec!["query".to_owned()]
    }

    fn template(&self) -> String {
        "toy".to_owned()
    }

    fn ids(&self, _task: &str, text: &str) -> Result<Vec<u32>, String> {
        Ok(text.bytes().map(u32::from).collect())
    }
}
