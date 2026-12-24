//! Integration tests for `nagaya-client` against live TCP listeners serving `nagaya::http::router`
//! and a stub router for unconfigured extension endpoints.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use bytes::Bytes;
use futures_util::{StreamExt, stream};
use nagaya::admission::{FAKE_TOY_KIND, Factory, GroupDevice, OpenError, PlanError, Registry};
use nagaya::embedding::{EmbedFamily, EmbeddingConfig, EmbeddingService};
use nagaya::http::{Api, Served, router};
use nagaya::image::{ImageConfig, ImageFamily, ImageService};
use nagaya::inventory::{Device, Inventory};
use nagaya::process::{Process, Start};
use nagaya::profile::{BudgetSpec, EnginePlacement, PlacementProfile, Residency, StoreSpec, TierSpec};
use nagaya::service::{Service, ServiceConfig};
use nagaya::speech::codes::CodeBook;
use nagaya::speech::{ContextItem, ContextRendering, SpeechConfig, SpeechError, SpeechFamily, SpeechService};
use nagaya_abi::fake::{FakeAlways, FakeEmbedder};
use nagaya_abi::{
    Capability, DecodedImage, Dtype, Engine, Identity, Image, ImageChunk, ImageJob, Lifetime, Limits, MandatoryTerm,
    PartError, PartId, PartKind, PartLimits, Parts, PassError, PassErrorKind, PassOut, PromptPair, Segment, SlotId,
    SlotLimit, Slots, Speech, SpeechOut as AbiSpeechOut, SpeechPosition, SpeechSampler, State, Tap, Tier, WriteResult,
};
use nagaya_api::content_id;
use nagaya_api::context::{Context, ContextBuild};
use nagaya_api::control::ControlVectorRequest;
use nagaya_api::decision::DecisionRequest;
use nagaya_api::embeddings::EmbeddingsRequest;
use nagaya_api::error::ErrorType;
use nagaya_api::ext::{
    BeatsRequest, CartridgeExportRequest, ComposeRequest, DetokenizeRequest, LoadBody, ProjectRequest, RenderRequest,
    TokenizeRequest,
};
use nagaya_api::generation::{GenerationRequest, StreamEvent};
use nagaya_api::message::{Content, Message};
use nagaya_api::objects::KeepsPut;
use nagaya_api::openai::{
    AudioSpeechRequest, ChatCompletionRequest, ChatContent, ChatMessage, ChatRole, ImageEditRequest,
    ImageGenerationRequest, OpenAiEmbeddingInput, OpenAiEmbeddingsRequest,
};
use nagaya_api::pins::PinsPut;
use nagaya_api::reads::ReadsRequest;
use nagaya_client::{Client, ClientError};
use nagaya_family_toy::ToyFamily;
use nagaya_store::objects::ObjectStore;
use serde_json::{Value, json};
use tokio::net::TcpListener;

const TEXT_MODEL: &str = "toy";
const TEXT_ALIAS: &str = "toy-alias";
const EMBED_MODEL: &str = "embedder";
const IMAGE_MODEL: &str = "painter";
const SPEECH_MODEL: &str = "fake-voice";
const EMBED_DIMS: [u32; 3] = [8, 4, 2];
const EMBED_CONTEXT_TOKENS: u64 = 64;
const SPEECH_FRAME: usize = 2;
const SPEECH_ROOM: u64 = 256;
const TEST_TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

#[derive(Clone, Debug)]
struct CapturedRequest {
    method: String,
    path: String,
    query: Option<String>,
    traceparent: Option<String>,
}

struct TestServer {
    base_url: String,
    captured: Arc<Mutex<Vec<CapturedRequest>>>,
    task: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start(app: Router) -> Self {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_mw = Arc::clone(&captured);
        let wrapped = app.layer(axum::middleware::from_fn(move |req: Request, next: Next| {
            let captured_mw = Arc::clone(&captured_mw);
            async move {
                let entry = CapturedRequest {
                    method: req.method().to_string(),
                    path: req.uri().path().to_owned(),
                    query: req.uri().query().map(str::to_owned),
                    traceparent: req
                        .headers()
                        .get("traceparent")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned),
                };
                captured_mw.lock().unwrap().push(entry);
                next.run(req).await
            }
        }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, wrapped).await;
        });
        Self {
            base_url: format!("http://{addr}"),
            captured,
            task,
        }
    }

    fn captured(&self) -> Vec<CapturedRequest> {
        self.captured.lock().unwrap().clone()
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

// ---- Fake engines and families (mirroring `crates/nagaya/tests/openai_v1.rs`)

fn fake_embedder() -> FakeEmbedder {
    FakeEmbedder::new(EMBED_DIMS[0], EMBED_CONTEXT_TOKENS as u32, 100)
}

struct EmbeddersFactory;

impl Factory for EmbeddersFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(fake_embedder().limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(fake_embedder()))
    }
}

struct ByteEmbedFamily;

impl EmbedFamily for ByteEmbedFamily {
    fn tasks(&self) -> Vec<String> {
        vec!["query".to_owned(), "document".to_owned()]
    }

    fn ids(&self, task: &str, text: &str) -> Result<Vec<u32>, String> {
        let prefix = match task {
            "query" => "q: ",
            "document" => "d: ",
            other => return Err(format!("no task {other}")),
        };
        let mut ids = vec![2];
        ids.extend(format!("{prefix}{text}").bytes().map(|b| u32::from(b) + 3));
        ids.push(1);
        Ok(ids)
    }

    fn template(&self) -> String {
        "bytes-tasks:1".to_owned()
    }
}

struct Painter {
    job: Option<ImageJob>,
    step: i32,
}

fn painter_limits() -> Limits {
    let mut limits = FakeAlways::new().limits();
    limits.capabilities = vec![Capability::Image, Capability::Close];
    limits.max_segments = 0;
    limits.parts = Vec::new();
    limits.slots = vec![SlotLimit {
        bytes: 0,
        count: 1,
        tokens: 0,
    }];
    limits.memory.mandatory = vec![MandatoryTerm {
        name: "weights".to_owned(),
        tier: Tier::Device(0),
        bytes: 100,
        lifetime: Lifetime::Engine,
        kinds: Vec::new(),
    }];
    limits.memory.elastic = Vec::new();
    limits
}

impl Image for Painter {
    fn image_max_pixels(&self) -> u64 {
        4 * 1_572_864
    }

    fn image_begin(&mut self, _slot: SlotId, job: &ImageJob) -> Result<Option<Vec<u8>>, PassError> {
        self.job = Some(job.clone());
        self.step = if job.init.is_some() { -1 } else { 0 };
        Ok(None)
    }

    fn image_step(&mut self, _slot: SlotId) -> Result<nagaya_abi::ImageStepOut, PassError> {
        let job = self.job.as_ref().unwrap();
        let step = if self.step < 0 {
            self.step = 0;
            0
        } else {
            self.step += 1;
            self.step as u32
        };
        Ok(nagaya_abi::ImageStepOut {
            step,
            steps: job.steps,
            previews: Vec::new(),
        })
    }

    fn image_decode(&mut self, _slot: SlotId) -> Result<Vec<DecodedImage>, PassError> {
        let job = self.job.as_ref().unwrap();
        Ok((0..job.count)
            .map(|i| DecodedImage {
                width: job.width,
                height: job.height,
                channels: 3,
                pixels: vec![job.seed.wrapping_add(u64::from(i)) as u8; (job.width * job.height * 3) as usize],
            })
            .collect())
    }

    fn image_clear(&mut self, _slot: SlotId) {
        self.job = None;
    }

    fn image_needs_mask(&self) -> bool {
        false
    }
}

impl Engine for Painter {
    fn identity(&self) -> Identity {
        let mut identity = FakeAlways::new().identity();
        identity.model = "fake-painter".to_owned();
        identity.family = "fake-image".to_owned();
        identity
    }

    fn limits(&self) -> Limits {
        painter_limits()
    }

    fn pass(&mut self, _segments: &[Segment], _taps: &[Tap]) -> Result<PassOut, PassError> {
        Err(PassError {
            kind: PassErrorKind::Refused,
            message: "an image engine takes no pass".to_owned(),
        })
    }

    fn last_error(&self) -> Option<String> {
        None
    }

    fn image(&mut self) -> Option<&mut dyn Image> {
        Some(self)
    }
}

struct PaintersFactory;

impl Factory for PaintersFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(painter_limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(Painter { job: None, step: 0 }))
    }
}

struct Characters;

impl ImageFamily for Characters {
    fn prompt(&self, text: &str) -> Result<(Vec<ImageChunk>, u64), String> {
        let ids: Vec<u32> = text.chars().map(u32::from).collect();
        let chunk = ImageChunk {
            ids1: ids.clone(),
            ids2: ids,
            weights: vec![1.0; text.chars().count()],
        };
        Ok((vec![chunk], text.chars().count() as u64))
    }
}

fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 29)
}

fn speech_words(position: &SpeechPosition) -> Vec<u64> {
    match position {
        SpeechPosition::Pair(p) => vec![0, u64::from(p.text.unwrap_or(7)), u64::from(p.codec.unwrap_or(9))],
        SpeechPosition::Frame(codes) => std::iter::once(1).chain(codes.iter().map(|&c| u64::from(c))).collect(),
    }
}

#[derive(Default)]
struct VoiceLine {
    seed: u64,
    frames: usize,
    total: usize,
}

#[derive(Default)]
struct VoiceSlot {
    rows: Vec<u64>,
    line: Option<VoiceLine>,
}

struct FakeVoice {
    slots: Vec<VoiceSlot>,
}

impl FakeVoice {
    fn push(&mut self, slot: SlotId, position: &SpeechPosition) {
        let rows = &mut self.slots[slot as usize].rows;
        let last = rows.last().copied().unwrap_or(1);
        rows.push(speech_words(position).into_iter().fold(last, mix));
    }
}

impl Speech for FakeVoice {
    fn speech_feed(
        &mut self,
        slot: SlotId,
        positions: &[SpeechPosition],
        sampler: Option<&SpeechSampler>,
    ) -> Result<(), PassError> {
        for position in positions {
            self.push(slot, position);
        }
        let s = &mut self.slots[slot as usize];
        s.line = sampler.map(|sampler| VoiceLine {
            seed: sampler.seed,
            frames: 0,
            total: 2 + (mix(*s.rows.last().unwrap(), sampler.seed) % 3) as usize,
        });
        Ok(())
    }

    fn speech_frames(&mut self, slot: SlotId, max: u32) -> Result<AbiSpeechOut, PassError> {
        let s = &mut self.slots[slot as usize];
        let line = s.line.as_mut().expect("frames of a line");
        let n = (line.total - line.frames).min(max as usize).min(2);
        let mut out = AbiSpeechOut::default();
        for _ in 0..n {
            let last = *s.rows.last().unwrap();
            let codes: Vec<u32> = (0..16)
                .map(|g| (mix(mix(last, line.seed), (line.frames * 16 + g) as u64) % 2048) as u32)
                .collect();
            out.audio.extend((0..SPEECH_FRAME).map(|i| codes[i] as i16));
            out.codes.extend(&codes);
            line.frames += 1;
            let frame = SpeechPosition::Frame(codes);
            s.rows.push(speech_words(&frame).into_iter().fold(last, mix));
        }
        out.frames = n as u32;
        out.end = line.frames == line.total;
        Ok(out)
    }

    fn speech_clear(&mut self, slot: SlotId) {
        self.slots[slot as usize] = VoiceSlot::default();
    }
}

impl Parts for FakeVoice {
    fn part_read(&mut self, _state: State, _part: PartId, _out: &mut [u8]) -> Result<(), PartError> {
        Err(PartError::Refused)
    }

    fn part_write(&mut self, _state: State, _part: PartId, _bytes: &[u8]) -> WriteResult {
        WriteResult::Refused
    }

    fn cells_read(&mut self, state: State, _part: PartId, from: u64, n: u64, out: &mut [u8]) -> Result<(), PartError> {
        let State::Slot(slot) = state;
        let rows = &self.slots[slot as usize].rows;
        let (from, n) = (from as usize, n as usize);
        if from + n > rows.len() || out.len() != n * 8 {
            return Err(PartError::Refused);
        }
        for (k, row) in rows[from..from + n].iter().enumerate() {
            out[k * 8..k * 8 + 8].copy_from_slice(&row.to_le_bytes());
        }
        Ok(())
    }

    fn cells_write(&mut self, state: State, _part: PartId, from: u64, n: u64, bytes: &[u8]) -> WriteResult {
        let State::Slot(slot) = state;
        let s = &mut self.slots[slot as usize];
        if s.line.is_some() || bytes.len() != n as usize * 8 {
            return WriteResult::Refused;
        }
        let end = (from + n) as usize;
        if s.rows.len() < end {
            s.rows.resize(end, 0);
        }
        for k in 0..n as usize {
            s.rows[from as usize + k] = u64::from_le_bytes(bytes[k * 8..k * 8 + 8].try_into().unwrap());
        }
        WriteResult::Ok
    }

    fn set_n(&mut self, state: State, n: u64) -> WriteResult {
        let State::Slot(slot) = state;
        self.slots[slot as usize].rows.truncate(n as usize);
        WriteResult::Ok
    }
}

impl Slots for FakeVoice {
    fn slot_high(&self, slot: SlotId) -> u64 {
        self.slots[slot as usize].rows.len() as u64
    }

    fn slot_clear(&mut self, slot: SlotId) -> WriteResult {
        self.speech_clear(slot);
        WriteResult::Ok
    }
}

fn voice_limits() -> Limits {
    let mut limits = FakeAlways::new().limits();
    limits.capabilities = vec![
        Capability::Speech,
        Capability::Close,
        Capability::Parts,
        Capability::Slots,
    ];
    limits.parts = vec![PartLimits {
        name: "kv".to_owned(),
        kind: PartKind::Cells,
        dtype: Dtype::U64,
        shape: vec![1],
        block_format: None,
        stage: 0,
    }];
    limits.slots = vec![SlotLimit {
        bytes: 0,
        count: 2,
        tokens: SPEECH_ROOM,
    }];
    limits.memory.mandatory = vec![MandatoryTerm {
        name: "weights".to_owned(),
        tier: Tier::Device(0),
        bytes: 100,
        lifetime: Lifetime::Engine,
        kinds: Vec::new(),
    }];
    limits.memory.elastic = Vec::new();
    limits
}

impl Engine for FakeVoice {
    fn identity(&self) -> Identity {
        let mut identity = FakeAlways::new().identity();
        identity.model = SPEECH_MODEL.to_owned();
        identity
    }

    fn limits(&self) -> Limits {
        voice_limits()
    }

    fn pass(&mut self, _segments: &[Segment], _taps: &[Tap]) -> Result<PassOut, PassError> {
        Err(PassError {
            kind: PassErrorKind::Refused,
            message: "a speech engine takes no pass".to_owned(),
        })
    }

    fn last_error(&self) -> Option<String> {
        None
    }

    fn speech(&mut self) -> Option<&mut dyn Speech> {
        Some(self)
    }

    fn parts(&mut self) -> Option<&mut dyn Parts> {
        Some(self)
    }

    fn slots(&mut self) -> Option<&mut dyn Slots> {
        Some(self)
    }
}

struct VoicesFactory;

impl Factory for VoicesFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(voice_limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(FakeVoice {
            slots: vec![VoiceSlot::default(), VoiceSlot::default()],
        }))
    }
}

struct LettersSpeechFamily;

impl SpeechFamily for LettersSpeechFamily {
    fn context(
        &self,
        voice: Option<&str>,
        items: &[ContextItem],
        language: &str,
    ) -> Result<ContextRendering, SpeechError> {
        let mut positions = Vec::new();
        let mut ends = Vec::new();
        let push_chars = |positions: &mut Vec<SpeechPosition>, text: &str| {
            positions.extend(text.chars().map(|c| {
                SpeechPosition::Pair(PromptPair {
                    text: Some(c as u32),
                    codec: None,
                })
            }));
        };
        if let Some(voice) = voice {
            push_chars(&mut positions, voice);
            ends.push(positions.len());
        }
        for item in items {
            match item {
                ContextItem::Line(text) => {
                    push_chars(&mut positions, language);
                    push_chars(&mut positions, text);
                }
                ContextItem::Audio(frames) => {
                    positions.extend(frames.iter().map(|f| SpeechPosition::Frame(f.to_vec())));
                }
            }
            ends.push(positions.len());
        }
        Ok(ContextRendering { positions, ends })
    }
}

struct FullRig {
    _process: Process,
    _dir: tempfile::TempDir,
    api: Arc<Api>,
}

impl FullRig {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut registry = Registry::with_fake();
        registry.register("embedders", Box::new(EmbeddersFactory));
        registry.register("painters", Box::new(PaintersFactory));
        registry.register("voices", Box::new(VoicesFactory));

        let mut toy_config = toml::Table::new();
        toy_config.insert("model".to_owned(), toml::Value::String(TEXT_MODEL.to_owned()));
        toy_config.insert("control".to_owned(), toml::Value::Integer(4));

        let placement = |name: &str, kind: &str, config: toml::Table| EnginePlacement {
            name: name.to_owned(),
            kind: kind.to_owned(),
            devices: vec![0],
            config,
            family: toml::Table::new(),
            lab: toml::Table::new(),
            aliases: Vec::new(),
            share: 1,
            residency: Residency::Resident,
            pinned: false,
        };

        let profile = PlacementProfile {
            engines: vec![
                placement(TEXT_MODEL, FAKE_TOY_KIND, toy_config),
                placement(EMBED_MODEL, "embedders", toml::Table::new()),
                placement(IMAGE_MODEL, "painters", toml::Table::new()),
                placement("voice", "voices", toml::Table::new()),
            ],
            budgets: vec![
                BudgetSpec {
                    tiers: vec![TierSpec::from(Tier::Device(0))],
                    bytes: 1 << 20,
                },
                BudgetSpec {
                    tiers: vec![TierSpec::from(Tier::Host)],
                    bytes: 1 << 20,
                },
            ],
            store: Some(StoreSpec {
                nvme: 1 << 22,
                host: None,
                interval_copies: 0,
                objects: None,
            }),
            cpu: None,
        };
        let inventory = Inventory {
            devices: vec![Device {
                id: 0,
                name: "device-0".to_owned(),
                pci_address: "0000:00:00.0".to_owned(),
                memory_bytes: 1 << 22,
                unified: false,
                ignored: false,
            }],
            host_bytes: 1 << 22,
        };
        let mut process = Start::new(profile, registry, inventory)
            .store(dir.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(5))
            .start()
            .unwrap();
        process.wait_opens(Duration::from_secs(5)).unwrap();

        let text_service = Service::attach(
            process.ports(),
            Arc::new(ToyFamily::new()),
            dir.path(),
            ServiceConfig::new(TEXT_MODEL, TEXT_MODEL),
        )
        .unwrap();
        let served = Served {
            service: text_service,
            aliases: vec![TEXT_ALIAS.to_owned()],
            device: Some("fake-0".to_owned()),
        };

        let mut embed_cfg = EmbeddingConfig::new(EMBED_MODEL, EMBED_MODEL);
        embed_cfg.dimensions = EMBED_DIMS.to_vec();
        embed_cfg.context_tokens = EMBED_CONTEXT_TOKENS;
        embed_cfg.inputs_per_request = 4;
        embed_cfg.timeout = Duration::from_secs(5);
        let embed_service = EmbeddingService::new(embed_cfg, Arc::new(ByteEmbedFamily), process.ports()).unwrap();

        let image_service = ImageService::new(
            ImageConfig::new(IMAGE_MODEL, IMAGE_MODEL),
            Arc::new(Characters),
            process.ports(),
        )
        .unwrap();

        let mut speech_cfg = SpeechConfig::new(SPEECH_MODEL, "voice", 2);
        speech_cfg.context_positions = SPEECH_ROOM;
        speech_cfg.snapshot_bytes = 8;
        let speech_service = SpeechService::new(speech_cfg, Arc::new(LettersSpeechFamily), process.ports())
            .unwrap()
            .with_codes(CodeBook::open(dir.path()).unwrap());

        let objects = ObjectStore::open(&dir.path().join("objects"), 1 << 24).unwrap();
        let api = Arc::new(
            Api::new(vec![served], None)
                .unwrap()
                .with_embeddings(vec![embed_service])
                .with_images(vec![image_service])
                .with_speech(vec![speech_service])
                .with_objects(objects)
                .with_loads(process.ports()),
        );
        Self {
            _process: process,
            _dir: dir,
            api,
        }
    }
}

fn make_png(width: u32, height: u32, seed: u8) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&vec![seed; (width * height * 3) as usize])
            .unwrap();
    }
    out
}

fn simple_context(text: &str) -> Context {
    Context::new(false, vec![Message::user(text)])
}

fn test_spec() -> Value {
    json!({
        "name": "sentiment",
        "instructions": "Classify the sentiment.",
        "input_label": "text",
        "questions": [
            {
                "id": "mood",
                "type": "choice",
                "instructions": "Pick one.",
                "criteria": [
                    {"option": "pos", "means": "Positive"},
                    {"option": "neg", "means": "Negative"}
                ]
            }
        ]
    })
}

fn zero_id() -> String {
    format!("blake3:{}", "0".repeat(64))
}

fn stub_extensions_router() -> Router {
    let fake_id = zero_id();
    let fake_id_compose = fake_id.clone();
    let fake_id_cartridge = fake_id.clone();
    Router::new()
        .route(
            "/v1/nagaya/analysis/beats",
            post(|| async {
                Json(json!({
                    "model": "beat-this",
                    "beats": [0.5, 1.0],
                    "downbeats": [0.5],
                    "frames": 100,
                    "fps": 50,
                    "usage": {"chunks": 1, "ms": 7}
                }))
            }),
        )
        .route(
            "/v1/nagaya/analysis/summarize",
            post(|| async {
                Json(json!({
                    "model": "toy",
                    "summary": "short"
                }))
            }),
        )
        .route(
            "/v1/nagaya/lab/project",
            post(|| async {
                Json(json!({
                    "model": "toy",
                    "through": "end",
                    "layers": [{
                        "layer": 0,
                        "up": [],
                        "down": [],
                        "end": [{"id": 1, "token": "a", "score": 1.0, "rank": 0}]
                    }]
                }))
            }),
        )
        .route(
            "/v1/nagaya/lab/trace",
            post(|| async { Json(json!({"model": "toy", "events": []})) }),
        )
        .route(
            "/v1/nagaya/lab/ensemble",
            post(|| async { Json(json!({"model": "toy", "results": []})) }),
        )
        .route(
            "/v1/nagaya/lab/compose",
            post(move || {
                let id = fake_id_compose.clone();
                async move {
                    Json(json!({
                        "model": "toy",
                        "vector": id,
                        "layers": [0],
                        "norms": {"0": 1.0},
                        "words": [{"text": "calm", "ids": [12]}]
                    }))
                }
            }),
        )
        .route(
            "/v1/nagaya/lab/cartridges",
            post(move || {
                let id = fake_id_cartridge.clone();
                async move {
                    Json(json!({
                        "id": id,
                        "source_digest": id,
                        "from": 0,
                        "to": 4,
                        "tokens": 4,
                        "bytes": 128,
                        "created": true
                    }))
                }
            }),
        )
        .route(
            "/v1/nagaya/cluster",
            get(|| async {
                Json(json!({
                    "node": "node-a",
                    "nodes": [{
                        "name": "node-a",
                        "id": "node-a:1:192.0.2.1:7777",
                        "self": true,
                        "gossip": "192.0.2.1:7777",
                        "http": "http://192.0.2.1:8080",
                        "engines": [{"name": "toy", "state": "ready", "models": ["toy"]}],
                        "conflicts": {"name": null, "models": []},
                        "refused": null
                    }],
                    "dead": []
                }))
            }),
        )
        .route(
            "/v1/nagaya/profile",
            get(|| async { Json(json!({"engines": [], "budgets": []})) })
                .put(|| async { (StatusCode::ACCEPTED, Json(json!({"accepted": true}))) }),
        )
        .route(
            "/v1/nagaya/engines/{name}/load",
            post(|| async {
                (
                    StatusCode::ACCEPTED,
                    Json(json!({"engine": "toy", "unload": [], "load": ["toy"]})),
                )
            }),
        )
        .route(
            "/v1/nagaya/engines/{name}/unload",
            post(|| async { (StatusCode::OK, Json(json!({"engine": "toy", "status": "unloaded"}))) }),
        )
        .route(
            "/v1/nagaya/devices/{id}/release",
            post(|| async { (StatusCode::ACCEPTED, Json(json!({"device": 0, "unload": ["toy"]}))) }),
        )
        .route(
            "/v1/nagaya/devices/{id}/reclaim",
            post(|| async { (StatusCode::ACCEPTED, Json(json!({"device": 0, "load": ["toy"]}))) }),
        )
        .route(
            "/v1/nagaya/devices/{id}/busy",
            get(|| async { Json(json!({"device": 0, "long_pass": null})) }),
        )
}

#[test]
fn client_builder_normalizes_url_and_options() {
    let err = Client::new("").unwrap_err();
    assert!(matches!(err, ClientError::InvalidUrl(_)));

    let client = Client::new("http://127.0.0.1:8080/")
        .unwrap()
        .with_connect_timeout(Duration::from_secs(3))
        .with_traceparent(TEST_TRACEPARENT);
    assert_eq!(client.base_url(), "http://127.0.0.1:8080");
    assert_eq!(client.connect_timeout(), Duration::from_secs(3));
    assert_eq!(client.traceparent(), Some(TEST_TRACEPARENT));
}

#[tokio::test]
async fn native_core_endpoints_and_traceparent_round_trip() {
    let rig = FullRig::new();
    let server = TestServer::start(router(Arc::clone(&rig.api))).await;
    let client = Client::new(&server.base_url)
        .unwrap()
        .with_connect_timeout(Duration::from_secs(5))
        .with_traceparent(TEST_TRACEPARENT);

    let identity = client.identity().await.unwrap();
    assert!(identity.models.iter().any(|m| m.model == TEXT_MODEL));
    assert!(identity.models.iter().any(|m| m.model == EMBED_MODEL));
    assert!(identity.models.iter().any(|m| m.model == IMAGE_MODEL));
    assert!(identity.models.iter().any(|m| m.model == SPEECH_MODEL));

    // Context build + get_context + get_snapshot
    let ctx = simple_context("hello nagaya");
    let built = client
        .build_context(&ContextBuild {
            model: TEXT_MODEL.to_owned(),
            context: ctx.clone(),
            dry_run: Some(false),
            class: None,
            priority: None,
        })
        .await
        .unwrap();
    assert_eq!(built.model, TEXT_MODEL);
    let context_id = built.context.as_ref().expect("non-dry build records context");
    let record = client.get_context(&context_id.to_string()).await.unwrap();
    assert_eq!(record.id, *context_id);
    assert_eq!(record.context, ctx);
    let snap = client.get_snapshot(&built.head.to_string()).await.unwrap();
    assert_eq!(snap.id, built.head);

    // Pins CRUD
    let pin_owner = "client-test-owner";
    let put_res = client
        .put_pins(
            pin_owner,
            &PinsPut {
                snapshots: vec![built.head.to_string()],
                contexts: vec![context_id.to_string()],
                ttl_s: 60,
            },
        )
        .await
        .unwrap();
    assert_eq!(put_res.owner, pin_owner);
    assert_eq!(put_res.snapshots.len(), 1);
    assert!(put_res.snapshots[0].held);
    let got_pins = client.get_pins(pin_owner).await.unwrap();
    assert_eq!(got_pins.snapshots, vec![built.head.to_string()]);
    assert_eq!(got_pins.contexts, vec![context_id.to_string()]);
    client.delete_pins(pin_owner).await.unwrap();

    // Specs CRUD
    let held = client.create_spec(&test_spec()).await.unwrap();
    let list = client.list_specs().await.unwrap();
    assert!(list.specs.iter().any(|s| s.spec_id == held.spec_id));
    let fetched = client.get_spec(&held.spec_id.to_string()).await.unwrap();
    assert_eq!(fetched.spec_id, held.spec_id);

    // Decide + Read
    let decision = client
        .decide(&DecisionRequest {
            model: TEXT_MODEL.to_owned(),
            case: json!("great day"),
            spec_id: held.spec_id.to_string(),
            contexts: vec![simple_context("Judge carefully.")],
            ..DecisionRequest::default()
        })
        .await
        .unwrap();
    assert_eq!(decision.model, TEXT_MODEL);
    assert!(decision.answers.contains_key("mood"));

    let reads = client
        .read(&ReadsRequest {
            model: TEXT_MODEL.to_owned(),
            contexts: vec![simple_context("Pick A or B.")],
            suffixes: vec!["Answer:".to_owned()],
            letters: vec!["A".to_owned(), "B".to_owned()],
            top: Some(2),
            class: None,
            priority: None,
        })
        .await
        .unwrap();
    assert_eq!(reads.model, TEXT_MODEL);
    assert_eq!(reads.reads.len(), 1);

    client.delete_spec(&held.spec_id.to_string()).await.unwrap();

    // Generate + Generate stream
    let gen_req = GenerationRequest {
        model: TEXT_MODEL.to_owned(),
        context: simple_context("say hi"),
        max_tokens: 4,
        sample: None,
        stream: Some(false),
        decisions: Vec::new(),
        class: None,
        priority: None,
        output: None,
        previews: None,
    };
    let done = client.generate(&gen_req).await.unwrap();
    assert_eq!(done.model, TEXT_MODEL);

    let stream_req = GenerationRequest {
        stream: Some(true),
        ..gen_req
    };
    let mut events = client.generate_stream(&stream_req).await.unwrap();
    let mut saw_token = false;
    let mut saw_done = false;
    while let Some(item) = events.next().await {
        match item.unwrap() {
            StreamEvent::Token(_) => saw_token = true,
            StreamEvent::Done(d) => {
                assert_eq!(d.model, TEXT_MODEL);
                saw_done = true;
            }
            StreamEvent::Error(e) => panic!("unexpected stream error: {e:?}"),
            _ => {}
        }
    }
    assert!(saw_token, "expected at least one StreamEvent::Token");
    assert!(saw_done, "expected StreamEvent::Done");

    // Native embeddings
    let emb = client
        .embed(&EmbeddingsRequest {
            model: EMBED_MODEL.to_owned(),
            task: "query".to_owned(),
            inputs: vec![Content::Text("hello world".to_owned())],
            dimensions: Some(4),
            dry_run: false,
            class: None,
            priority: None,
        })
        .await
        .unwrap();
    assert_eq!(emb.model, EMBED_MODEL);
    assert_eq!(emb.embeddings.len(), 1);

    // Control vector
    let cv = client
        .control_vector(&ControlVectorRequest {
            model: TEXT_MODEL.to_owned(),
            positive: vec![simple_context("be concise")],
            negative: vec![simple_context("be verbose")],
            dry_run: false,
            class: None,
            priority: None,
        })
        .await
        .unwrap();
    assert_eq!(cv.model, TEXT_MODEL);
    assert!(cv.vector.is_some());

    // Text extension routes: render, tokenize, detokenize
    let rendered = client
        .render(&RenderRequest {
            model: TEXT_MODEL.to_owned(),
            context: simple_context("render me"),
            generation_prompt: Some(true),
        })
        .await
        .unwrap();
    assert_eq!(rendered.model, TEXT_MODEL);
    assert_eq!(rendered.n_tokens, rendered.tokens.len());

    let tokenized = client
        .tokenize(&TokenizeRequest {
            model: TEXT_MODEL.to_owned(),
            text: "hello".to_owned(),
            special: Some(false),
            pieces: Some(true),
        })
        .await
        .unwrap();
    assert_eq!(tokenized.model, TEXT_MODEL);
    assert_eq!(tokenized.n_tokens, tokenized.tokens.len());
    assert!(tokenized.pieces.is_some());

    let detokenized = client
        .detokenize(&DetokenizeRequest {
            model: TEXT_MODEL.to_owned(),
            tokens: json!(tokenized.tokens),
        })
        .await
        .unwrap();
    assert_eq!(detokenized.model, TEXT_MODEL);
    assert_eq!(detokenized.text, "hello");

    // Verify traceparent reached the server on every request
    let seen = server.captured();
    assert!(!seen.is_empty());
    assert!(
        seen.iter().all(|r| r.traceparent.as_deref() == Some(TEST_TRACEPARENT)),
        "missing traceparent in captured requests: {seen:?}"
    );
}

#[tokio::test]
async fn objects_and_keeps_round_trip() {
    let rig = FullRig::new();
    let server = TestServer::start(router(Arc::clone(&rig.api))).await;
    let client = Client::new(&server.base_url).unwrap();

    // Put object (single buffer)
    let data = Bytes::from_static(b"0123456789abcdef");
    let id = content_id(&data);
    let put = client
        .put_object(&id, "application/octet-stream", data.clone())
        .await
        .unwrap();
    assert_eq!(put.id, id);
    assert_eq!(put.bytes, data.len() as u64);

    // Put object (streamed)
    let streamed = Bytes::from_static(b"chunk-one-and-chunk-two");
    let streamed_id = content_id(&streamed);
    let chunks = vec![
        Ok::<Bytes, std::io::Error>(streamed.slice(0..9)),
        Ok::<Bytes, std::io::Error>(streamed.slice(9..)),
    ];
    let put_s = client
        .put_object_stream(
            &streamed_id,
            "application/octet-stream",
            Some(streamed.len() as u64),
            stream::iter(chunks),
        )
        .await
        .unwrap();
    assert_eq!(put_s.id, streamed_id);
    assert_eq!(put_s.bytes, streamed.len() as u64);

    // Head, Get, Get range
    let head = client.head_object(&id).await.unwrap();
    assert_eq!(head.mime, "application/octet-stream");
    assert_eq!(head.bytes, data.len() as u64);
    assert_eq!(head.accept_ranges.as_deref(), Some("bytes"));

    let full = client.get_object(&id).await.unwrap();
    assert_eq!(full.status, 200);
    assert_eq!(full.bytes, data);

    let part = client.get_object_range(&id, "bytes=2-5").await.unwrap();
    assert_eq!(part.status, 206);
    assert_eq!(part.bytes, Bytes::from_static(b"2345"));
    assert_eq!(part.content_range.as_deref(), Some("bytes 2-5/16"));

    // Keeps CRUD
    let owner = "keeps-owner";
    let keep_put = client
        .put_keeps(
            owner,
            &KeepsPut {
                objects: vec![id.clone(), streamed_id.clone()],
                ttl_s: 120,
            },
        )
        .await
        .unwrap();
    assert_eq!(keep_put.owner, owner);
    assert!(keep_put.objects.iter().all(|o| o.held));
    let got = client.get_keeps(owner).await.unwrap();
    assert_eq!(got.owner, owner);
    assert_eq!(got.objects.len(), 2);
    client.delete_keeps(owner).await.unwrap();
}

#[tokio::test]
async fn openai_v1_endpoints_round_trip() {
    let rig = FullRig::new();
    let server = TestServer::start(router(Arc::clone(&rig.api))).await;
    let client = Client::new(&server.base_url).unwrap();

    // Models
    let models = client.list_models().await.unwrap();
    assert!(models.data.iter().any(|m| m.id == TEXT_MODEL));
    let model = client.get_model(TEXT_MODEL).await.unwrap();
    assert_eq!(model.id, TEXT_MODEL);

    // Chat completions (non-streaming)
    let chat_req = ChatCompletionRequest {
        model: TEXT_MODEL.to_owned(),
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: ChatContent::Text("hello".to_owned()),
            name: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }],
        max_tokens: Some(4),
        max_completion_tokens: None,
        temperature: Some(0.0),
        top_p: None,
        n: None,
        stream: Some(false),
        stream_options: None,
        stop: None,
        seed: None,
        tools: None,
        tool_choice: None,
        reasoning_effort: None,
        user: None,
        logit_bias: None,
        frequency_penalty: None,
        presence_penalty: None,
        logprobs: None,
        top_logprobs: None,
    };
    let chat_resp = client.chat_completions(&chat_req).await.unwrap();
    assert_eq!(chat_resp.model, TEXT_MODEL);
    assert_eq!(chat_resp.choices.len(), 1);

    // Chat completions (streaming SSE terminating cleanly after [DONE])
    let stream_req = ChatCompletionRequest {
        stream: Some(true),
        ..chat_req
    };
    let mut chunk_stream = client.chat_completions_stream(&stream_req).await.unwrap();
    let mut chunks = Vec::new();
    while let Some(item) = chunk_stream.next().await {
        chunks.push(item.unwrap());
    }
    assert!(!chunks.is_empty(), "expected at least one ChatCompletionChunk");
    assert!(
        chunks
            .iter()
            .any(|c| c.choices.iter().any(|ch| ch.finish_reason.is_some()))
    );

    // OpenAI embeddings
    let emb_resp = client
        .openai_embeddings(&OpenAiEmbeddingsRequest {
            model: EMBED_MODEL.to_owned(),
            input: OpenAiEmbeddingInput::Single("hello".to_owned()),
            dimensions: Some(4),
            encoding_format: Some("float".to_owned()),
            task: Some("query".to_owned()),
            user: None,
        })
        .await
        .unwrap();
    assert_eq!(emb_resp.model, EMBED_MODEL);
    assert_eq!(emb_resp.data.len(), 1);

    // Images generations
    let gen_img = client
        .images_generations(&ImageGenerationRequest {
            model: IMAGE_MODEL.to_owned(),
            prompt: "a blue square".to_owned(),
            n: Some(1),
            size: Some("512x512".to_owned()),
            response_format: Some("b64_json".to_owned()),
            seed: Some(7),
            steps: Some(2),
            cfg_scale: None,
            negative_prompt: None,
            user: None,
        })
        .await
        .unwrap();
    assert_eq!(gen_img.data.len(), 1);
    assert!(gen_img.data[0].b64_json.is_some());

    // Images edits
    let png_bytes = make_png(512, 512, 42);
    let data_uri = format!("data:image/png;base64,{}", BASE64.encode(&png_bytes));
    let edit_img = client
        .images_edits(&ImageEditRequest {
            model: IMAGE_MODEL.to_owned(),
            prompt: "make it brighter".to_owned(),
            image: data_uri,
            mask: None,
            n: Some(1),
            size: Some("512x512".to_owned()),
            response_format: Some("b64_json".to_owned()),
            seed: Some(8),
            steps: Some(2),
            strength: Some(1.0),
            cfg_scale: None,
            negative_prompt: None,
            user: None,
        })
        .await
        .unwrap();
    assert_eq!(edit_img.data.len(), 1);
    assert!(edit_img.data[0].b64_json.is_some());

    // Audio speech
    let audio = client
        .audio_speech(&AudioSpeechRequest {
            model: SPEECH_MODEL.to_owned(),
            input: "hello".to_owned(),
            voice: "default".to_owned(),
            instructions: None,
            response_format: Some("wav".to_owned()),
            language: None,
            seed: Some(1),
            temperature: None,
            speed: None,
        })
        .await
        .unwrap();
    assert!(audio.bytes.starts_with(b"RIFF"));
    assert_eq!(audio.content_type.as_deref(), Some("audio/wav"));
}

#[tokio::test]
async fn api_errors_preserve_status_request_id_type_and_param() {
    let rig = FullRig::new();
    let server = TestServer::start(router(Arc::clone(&rig.api))).await;
    let client = Client::new(&server.base_url).unwrap();

    // Unknown model -> 400 invalid_request with param="model" and request_id
    let err = client
        .build_context(&ContextBuild {
            model: "no-such-model".to_owned(),
            context: simple_context("hi"),
            dry_run: Some(true),
            class: None,
            priority: None,
        })
        .await
        .unwrap_err();
    match err {
        ClientError::Api {
            status,
            request_id,
            error,
            ..
        } => {
            assert_eq!(status, 400);
            assert!(request_id.as_deref().is_some_and(|s| s.starts_with("req_")));
            assert_eq!(error.r#type, ErrorType::InvalidRequest);
            assert_eq!(error.param.as_deref(), Some("model"));
        }
        other => panic!("expected ClientError::Api, got {other:?}"),
    }

    // Unconfigured cluster / profile / device routes return typed 404
    for err in [
        client.cluster().await.unwrap_err(),
        client.get_profile(None).await.unwrap_err(),
        client.put_profile(None, None, &json!({})).await.unwrap_err(),
        client.release_device(0).await.unwrap_err(),
        client.reclaim_device(0).await.unwrap_err(),
        client.device_busy(0).await.unwrap_err(),
    ] {
        match err {
            ClientError::Api { status, error, .. } => {
                assert_eq!(status, 404);
                assert_eq!(error.r#type, ErrorType::NotFound);
            }
            other => panic!("expected 404 ClientError::Api, got {other:?}"),
        }
    }

    // load_engine on already-loaded toy engine -> 200; unknown engine -> 404
    let loaded = client.load_engine(TEXT_MODEL, None, None).await.unwrap();
    assert_eq!(loaded["engine"], TEXT_MODEL);
    assert_eq!(loaded["status"], "ready");
    match client.load_engine("missing", None, None).await.unwrap_err() {
        ClientError::Api { status, error, .. } => {
            assert_eq!(status, 404);
            assert_eq!(error.param.as_deref(), Some("name"));
        }
        other => panic!("expected 404 ClientError::Api, got {other:?}"),
    }
}

#[tokio::test]
async fn extension_cluster_profile_device_and_lab_routes_round_trip() {
    let server = TestServer::start(stub_extensions_router()).await;
    let client = Client::new(&server.base_url).unwrap();
    let id = zero_id();

    let beats = client
        .beats(&BeatsRequest {
            model: "beat-this".to_owned(),
            audio: id.clone(),
            class: None,
            priority: None,
            timeout_ms: None,
            logits: false,
        })
        .await
        .unwrap();
    assert_eq!(beats.model, "beat-this");

    let summary = client
        .summarize(&json!({"model": "toy", "text": "hello"}))
        .await
        .unwrap();
    assert_eq!(summary["summary"], "short");

    let proj = client
        .lab_project(&ProjectRequest {
            model: "toy".to_owned(),
            vector: json!(id),
            through: "end".to_owned(),
            layers: Some(vec![0]),
            top_k: Some(1),
        })
        .await
        .unwrap();
    assert_eq!(proj.through, "end");

    let trace = client.lab_trace(&json!({"model": "toy"})).await.unwrap();
    assert!(trace["events"].is_array());

    let ensemble = client.lab_ensemble(&json!({"model": "toy"})).await.unwrap();
    assert!(ensemble["results"].is_array());

    let composed = client
        .lab_compose(&ComposeRequest {
            model: "toy".to_owned(),
            parts: vec![json!({"words": ["calm"]})],
        })
        .await
        .unwrap();
    assert_eq!(composed.vector, id);

    let exported = client
        .lab_cartridges(&CartridgeExportRequest {
            model: "toy".to_owned(),
            snapshot: id.clone(),
            after: id.clone(),
            drop_start: 0,
            drop_end: 0,
        })
        .await
        .unwrap();
    assert!(exported.created);

    let cluster = client.cluster().await.unwrap();
    assert_eq!(cluster.node, "node-a");

    let profile = client.get_profile(Some("node-b")).await.unwrap();
    assert!(profile["engines"].is_array());
    let put_prof = client.put_profile(Some("node-b"), Some(2), &json!({})).await.unwrap();
    assert_eq!(put_prof["accepted"], true);

    let load = client
        .load_engine("toy", Some("node-b"), Some(&LoadBody { unload: vec![] }))
        .await
        .unwrap();
    assert_eq!(load["engine"], "toy");
    let unload = client.unload_engine("toy", Some("node-b")).await.unwrap();
    assert_eq!(unload["status"], "unloaded");

    let release = client.release_device(0).await.unwrap();
    assert_eq!(release["device"], 0);
    let reclaim = client.reclaim_device(0).await.unwrap();
    assert_eq!(reclaim["device"], 0);
    let busy = client.device_busy(0).await.unwrap();
    assert_eq!(busy.device, 0);
    assert!(busy.long_pass.is_none());

    let seen = server.captured();
    assert!(
        seen.iter().any(|r| r.method == "PUT"
            && r.path == "/v1/nagaya/profile"
            && (r.query.as_deref() == Some("host=node-b&version=2")
                || r.query.as_deref() == Some("version=2&host=node-b"))),
        "expected profile PUT query params in {seen:?}"
    );
}

#[tokio::test]
async fn custom_headers_respect_precedence_and_reject_invalid_names_before_connect() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let bad_client = Client::new("http://127.0.0.1:1").unwrap();
    for bad in ["Bad Name", "", "x:y"] {
        let err = bad_client.clone().with_header(bad, "v").identity().await.unwrap_err();
        assert!(matches!(err, ClientError::InvalidRequest(_)), "{bad:?}: {err:?}");
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::<(String, Vec<(String, String)>)>::new()));
    let seen_bg = seen.clone();
    tokio::spawn(async move {
        for _ in 0..3 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let (head_end, len) = loop {
                let n = sock.read(&mut chunk).await.unwrap();
                if n == 0 {
                    return;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..i]).to_ascii_lowercase();
                    let len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    break (i + 4, len);
                }
            };
            while buf.len() < head_end + len {
                let n = sock.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
            let mut lines = head.lines();
            let first = lines.next().unwrap().to_owned();
            let headers = lines
                .filter_map(|l| l.split_once(':'))
                .map(|(n, v)| (n.trim().to_ascii_lowercase(), v.trim().to_owned()))
                .collect();
            seen_bg.lock().unwrap().push((first, headers));
            let body = "{}";
            let reply = format!(
                "HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(reply.as_bytes()).await;
        }
    });

    let c = Client::new(format!("http://{addr}"))
        .unwrap()
        .with_headers([("X-Session-Id", "s0"), ("content-type", "text/x-mine")])
        .with_headers([("x-session-id", "s1")]);
    let _ = c.identity().await;
    let payload = Bytes::from_static(b"png");
    let _ = c
        .put_object(&nagaya_api::content_id(&payload), "image/png", payload)
        .await;
    let _ = c.create_spec(&json!({"name": "g"})).await;

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    for (_, headers) in seen.iter() {
        let sessions: Vec<_> = headers
            .iter()
            .filter(|(n, _)| n == "x-session-id")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(sessions, ["s1"], "{headers:?}");
    }
    let put_cts: Vec<_> = seen[1]
        .1
        .iter()
        .filter(|(n, _)| n == "content-type")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(put_cts, ["image/png"]);
    let spec_cts: Vec<_> = seen[2]
        .1
        .iter()
        .filter(|(n, _)| n == "content-type")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(spec_cts, ["text/x-mine"]);
}

#[tokio::test]
async fn retry_after_request_id_precedence_http_status_has_object_and_sse_status() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let replies = vec![
        "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after: 3\r\nrequest-id: req_head\r\nconnection: close\r\ncontent-length: 71\r\n\r\n{\"error\":{\"type\":\"busy\",\"message\":\"full\"},\"request_id\":\"req_body_1234\"}"
            .to_owned(),
        "HTTP/1.1 404 Not Found\r\ncontent-type: text/plain\r\nconnection: close\r\ncontent-length: 13\r\n\r\nno such route"
            .to_owned(),
        "HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n".to_owned(),
        "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: 51\r\n\r\n{\"error\":{\"type\":\"not_found\",\"message\":\"not held\"}}"
            .to_owned(),
        "HTTP/1.1 202 Accepted\r\ncontent-type: text/event-stream\r\nconnection: close\r\ncontent-length: 0\r\n\r\n"
            .to_owned(),
    ];
    tokio::spawn(async move {
        for raw_reply in replies {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let _ = sock.write_all(raw_reply.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let c = Client::new(format!("http://{addr}")).unwrap();
    match c.identity().await.unwrap_err() {
        ClientError::Api {
            status,
            request_id,
            retry_after,
            body,
            error,
        } => {
            assert_eq!(status, 429);
            assert_eq!(request_id.as_deref(), Some("req_head"));
            assert_eq!(retry_after, Some(Duration::from_secs(3)));
            assert!(body.contains("busy"));
            assert_eq!(error.r#type, ErrorType::Busy);
        }
        other => panic!("expected ClientError::Api, got {other:?}"),
    }

    match c.identity().await.unwrap_err() {
        ClientError::HttpStatus { status, body, .. } => {
            assert_eq!(status, 404);
            assert_eq!(body, "no such route");
        }
        other => panic!("expected ClientError::HttpStatus, got {other:?}"),
    }

    let id = zero_id();
    assert!(c.has_object(&id).await.unwrap());
    assert!(!c.has_object(&id).await.unwrap());

    let gen_req = GenerationRequest {
        model: TEXT_MODEL.to_owned(),
        context: Context::new(false, vec![Message::user("hi")]),
        max_tokens: 4,
        sample: None,
        stream: Some(true),
        decisions: Vec::new(),
        class: None,
        priority: None,
        output: None,
        previews: None,
    };
    let err = match c.generate_stream(&gen_req).await {
        Err(e) => e,
        Ok(_) => panic!("expected decode status error"),
    };
    assert!(
        matches!(err, ClientError::Decode { what: "status", .. }),
        "expected Decode status, got {err:?}"
    );
}

#[tokio::test]
async fn request_timeout_sse_idle_timeout_and_strict_truncation() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let tok = json!({"id": 1, "piece": "a", "phase": "content", "p": 0.9, "h": 0.1, "n": 1, "tps": 10.0});
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\nevent: token\ndata: {tok}\n\n"
        );
        // 1: slow identity response -> request timeout
        let (mut s1, _) = listener.accept().await.unwrap();
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            let _ = s1.read(&mut buf).await;
            tokio::time::sleep(Duration::from_millis(400)).await;
            let _ = s1.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}").await;
        });

        // 2: stalled SSE stream -> idle timeout
        let (mut s2, _) = listener.accept().await.unwrap();
        let h2 = head.clone();
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            let _ = s2.read(&mut buf).await;
            let _ = s2.write_all(h2.as_bytes()).await;
            let _ = s2.flush().await;
            tokio::time::sleep(Duration::from_millis(400)).await;
            let _ = s2.shutdown().await;
        });

        // 3: truncated SSE stream before done -> Truncated
        let (mut s3, _) = listener.accept().await.unwrap();
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            let _ = s3.read(&mut buf).await;
            let _ = s3.write_all(head.as_bytes()).await;
            let _ = s3.shutdown().await;
        });
    });

    let base = format!("http://{addr}");
    let slow = Client::new(&base)
        .unwrap()
        .with_request_timeout(Duration::from_millis(120));
    assert!(matches!(slow.identity().await.unwrap_err(), ClientError::Timeout));

    let gen_req = GenerationRequest {
        model: TEXT_MODEL.to_owned(),
        context: Context::new(false, vec![Message::user("hi")]),
        max_tokens: 4,
        sample: None,
        stream: Some(true),
        decisions: Vec::new(),
        class: None,
        priority: None,
        output: None,
        previews: None,
    };
    let c = Client::new(&base).unwrap();
    let mut stalled = c
        .generate_stream_with_idle(&gen_req, Duration::from_millis(120))
        .await
        .unwrap();
    assert!(matches!(stalled.next().await, Some(Ok(StreamEvent::Token(_)))));
    assert!(matches!(stalled.next().await, Some(Err(ClientError::Timeout))));
    assert!(stalled.next().await.is_none());

    let mut cut = c
        .generate_stream_with_idle(&gen_req, Duration::from_secs(2))
        .await
        .unwrap();
    assert!(matches!(cut.next().await, Some(Ok(StreamEvent::Token(_)))));
    assert!(matches!(cut.next().await, Some(Err(ClientError::Truncated(_)))));
    assert!(cut.next().await.is_none());
}
