//! Test-first integration tests for the OpenAI-compatible `/v1/*` HTTP endpoints.
//!
//! Exercises models, chat completions (non-streaming, streaming SSE, reasoning effort, developer
//! role, tool calling, stop sequences, inline multimodal inputs, multi-choice `n`, fail-fast
//! validation, and cluster forwarding), embeddings, image generations/edits (JSON and multipart,
//! plus cluster forwarding), and audio speech (standalone `SpeechService` and speech-out `Served`
//! text models) against in-process fake engines and stub cluster peers.

mod forward_support;
#[allow(clippy::duplicate_mod)]
mod service_support;

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use http_body_util::BodyExt;
use nagaya::admission::{Factory, GroupDevice, OpenError, PlanError, Registry};
use nagaya::embedding::{EmbedFamily, EmbeddingConfig, EmbeddingService};
use nagaya::http::{Api, Served, router};
use nagaya::image::{ImageConfig, ImageFamily, ImageService};
use nagaya::inventory::{Device, Inventory};
use nagaya::process::{Process, Start};
use nagaya::profile::{BudgetSpec, EnginePlacement, PlacementProfile, Residency, StoreSpec, TierSpec};
use nagaya::service::speech_out::SpeechOut;
use nagaya::service::{Clock, Service, ServiceConfig};
use nagaya::speech::codes::CodeBook;
use nagaya::speech::{ContextItem, ContextRendering, SpeechConfig, SpeechError, SpeechFamily, SpeechService};
use nagaya_abi::fake::{FakeAlways, FakeEmbedder};
use nagaya_abi::{
    Capability, Coverage, DecodedImage, Dtype, Embedding, Engine, FrameDraw, FrameOut, Identity, Image, ImageChunk,
    ImageJob, Lifetime, Limits, MandatoryTerm, OutputsWanted, PartError, PartId, PartKind, PartLimits, Parts,
    PassError, PassErrorKind, PassOut, PromptPair, Seal, Segment, SegmentInputs, SlotId, SlotLimit, Slots, Speech,
    SpeechFrames, SpeechOut as AbiSpeechOut, SpeechPosition, SpeechSampler, State, Tap, Tier, WriteResult,
};
use nagaya_api::context::Context;
use nagaya_api::embeddings::{cut, norm};
use nagaya_api::openai::{
    ChatCompletionChunk, ChatCompletionResponse, ChatRole, ImagesResponse, ModelList, ModelObject,
    OpenAiEmbeddingVector, OpenAiEmbeddingsResponse,
};
use nagaya_family_toy::ToyFamily;
use nagaya_model::family::{DecisionInput, Family, FamilyError, RawRead, ReadPlan, Rendering, ReplyParser, ReplyStart};
use nagaya_store::objects::ObjectStore;
use serde_json::{Value, json};
use tower::ServiceExt;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

// ---- Shared HTTP and encoding helpers

struct HttpReply {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl HttpReply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "status {}: not JSON ({e}): {}",
                self.status,
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn text(&self) -> String {
        String::from_utf8(self.body.clone()).expect("UTF-8 body")
    }

    fn header(&self, name: &str) -> &str {
        self.headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("")
    }
}

fn send_raw(api: &Arc<Api>, method: &str, path: &str, body: Vec<u8>, headers: &[(&str, &str)]) -> HttpReply {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut req = Request::builder().method(method).uri(path);
        for (name, value) in headers {
            req = req.header(*name, *value);
        }
        let resp = router(Arc::clone(api))
            .oneshot(req.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
        HttpReply { status, headers, body }
    })
}

fn send_json(api: &Arc<Api>, method: &str, path: &str, body: Option<Value>) -> HttpReply {
    match body {
        Some(value) => send_raw(
            api,
            method,
            path,
            value.to_string().into_bytes(),
            &[("content-type", "application/json")],
        ),
        None => send_raw(api, method, path, Vec::new(), &[]),
    }
}

fn put_object(api: &Arc<Api>, bytes: &[u8], mime: &str) -> String {
    let id = id_of(bytes);
    let reply = send_raw(
        api,
        "PUT",
        &format!("/v1/nagaya/objects/{id}"),
        bytes.to_vec(),
        &[("content-type", mime)],
    );
    assert_eq!(reply.status, StatusCode::CREATED, "PUT object failed: {}", reply.text());
    id
}

fn id_of(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

fn make_png(width: u32, height: u32, color: png::ColorType, seed: u8) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        let channels = match color {
            png::ColorType::Grayscale => 1,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            other => panic!("unsupported color type: {other:?}"),
        };
        let pixels = vec![seed; (width * height * channels) as usize];
        writer.write_image_data(&pixels).unwrap();
    }
    assert!(out.starts_with(PNG_MAGIC));
    out
}

fn make_wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    let data_bytes = (samples.len() * 2) as u32;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn read_png_dims(bytes: &[u8]) -> (u32, u32) {
    assert!(bytes.starts_with(PNG_MAGIC), "not a PNG: len={}", bytes.len());
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let reader = decoder.read_info().unwrap();
    (reader.info().width, reader.info().height)
}

fn bytes_tokens(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn build_multipart(boundary: &str, text_fields: &[(&str, &str)], file_fields: &[(&str, &str, &str, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in text_fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes(),
        );
    }
    for (name, filename, content_type, data) in file_fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n\
                 Content-Type: {content_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

/// Parse an OpenAI-style SSE body: unnamed `data: <json>` events ending with `data: [DONE]`.
/// Asserts that no `event:` lines appear.
fn parse_openai_sse(body: &str) -> (Vec<ChatCompletionChunk>, bool) {
    assert!(
        !body.lines().any(|line| line.starts_with("event:")),
        "OpenAI SSE must use unnamed `data:` events without `event:` lines:\n{body}"
    );
    let mut chunks = Vec::new();
    let mut saw_done = false;
    for block in body.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            } else if !line.starts_with(':') {
                panic!("unexpected SSE line {line:?} in:\n{body}");
            }
        }
        if data_lines.is_empty() {
            continue;
        }
        let payload = data_lines.join("\n");
        if payload == "[DONE]" {
            saw_done = true;
            break;
        }
        let chunk: ChatCompletionChunk =
            serde_json::from_str(&payload).unwrap_or_else(|e| panic!("bad SSE chunk JSON ({e}): {payload}"));
        chunks.push(chunk);
    }
    (chunks, saw_done)
}

fn assert_bad_request_param(reply: &HttpReply, expected_param: &str) {
    assert_eq!(
        reply.status,
        StatusCode::BAD_REQUEST,
        "expected 400 (param={expected_param}), got {}: {}",
        reply.status,
        reply.text()
    );
    let v = reply.json();
    assert_eq!(
        v["error"]["param"].as_str(),
        Some(expected_param),
        "expected error.param={expected_param}, got {v}"
    );
}

// ---- Toy family wrappers

struct NonThinkingToyFamily(ToyFamily);

impl Family for NonThinkingToyFamily {
    fn render(&self, context: &Context, generation_prompt: bool) -> Result<Rendering, FamilyError> {
        let mut stripped = context.clone();
        for message in &mut stripped.messages {
            if let Some(nagaya_api::message::Content::Parts(parts)) = &mut message.content {
                for part in parts.iter_mut() {
                    if let nagaya_api::message::Part::Object { mime, .. } = part {
                        *part = nagaya_api::message::Part::Text {
                            text: format!("[{mime}]"),
                        };
                    }
                }
            }
        }
        self.0.render(&stripped, generation_prompt)
    }

    fn decision_read(&self, input: &DecisionInput<'_>) -> Result<Box<dyn ReadPlan>, FamilyError> {
        self.0.decision_read(input)
    }

    fn raw_read(&self, letters: &[String], suffixes: &[String]) -> Result<RawRead, FamilyError> {
        self.0.raw_read(letters, suffixes)
    }

    fn reply_parser(
        &self,
        start: ReplyStart,
        tools: &[nagaya_api::context::Tool],
    ) -> Result<Box<dyn ReplyParser>, FamilyError> {
        self.0.reply_parser(start, tools)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.0.tokenize(text)
    }

    fn tokenize_special(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.0.tokenize_special(text)
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, FamilyError> {
        self.0.detokenize(tokens)
    }

    fn pieces(&self, tokens: &[u32]) -> Result<Vec<String>, FamilyError> {
        self.0.pieces(tokens)
    }

    fn template_id(&self) -> &str {
        self.0.template_id()
    }

    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn thinks(&self) -> bool {
        false
    }
}

struct MediaToyFamily(ToyFamily);

impl Family for MediaToyFamily {
    fn render(&self, context: &Context, generation_prompt: bool) -> Result<Rendering, FamilyError> {
        let mut stripped = context.clone();
        for message in &mut stripped.messages {
            if let Some(nagaya_api::message::Content::Parts(parts)) = &mut message.content {
                for part in parts.iter_mut() {
                    if let nagaya_api::message::Part::Object { mime, .. } = part {
                        *part = nagaya_api::message::Part::Text {
                            text: format!("[{mime}]"),
                        };
                    }
                }
            }
        }
        self.0.render(&stripped, generation_prompt)
    }

    fn decision_read(&self, input: &DecisionInput<'_>) -> Result<Box<dyn ReadPlan>, FamilyError> {
        self.0.decision_read(input)
    }

    fn raw_read(&self, letters: &[String], suffixes: &[String]) -> Result<RawRead, FamilyError> {
        self.0.raw_read(letters, suffixes)
    }

    fn reply_parser(
        &self,
        start: ReplyStart,
        tools: &[nagaya_api::context::Tool],
    ) -> Result<Box<dyn ReplyParser>, FamilyError> {
        self.0.reply_parser(start, tools)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.0.tokenize(text)
    }

    fn tokenize_special(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.0.tokenize_special(text)
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, FamilyError> {
        self.0.detokenize(tokens)
    }

    fn pieces(&self, tokens: &[u32]) -> Result<Vec<String>, FamilyError> {
        self.0.pieces(tokens)
    }

    fn template_id(&self) -> &str {
        self.0.template_id()
    }

    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn thinks(&self) -> bool {
        true
    }

    fn media_inputs(&self) -> Vec<String> {
        vec!["image/png".to_owned(), "audio/wav".to_owned()]
    }
}

// ---- Local text rig

fn text_api(fixture: &service_support::Fixture, aliases: &[&str]) -> Arc<Api> {
    let served = Served {
        service: fixture.attach_again(),
        aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
        device: Some("fake-0".to_owned()),
    };
    Arc::new(Api::new(vec![served], None).unwrap())
}

fn text_api_with_family_and_objects(
    fixture: &service_support::Fixture,
    family: Arc<dyn Family>,
    aliases: &[&str],
) -> Arc<Api> {
    let service = Service::attach_with_clock(
        fixture.process.ports(),
        family,
        fixture.directory.path(),
        ServiceConfig::new("toy", service_support::ENGINE),
        fixture.reader(),
    )
    .unwrap();
    let objects = ObjectStore::open(&fixture.directory.path().join("objects"), 1 << 24).unwrap();
    let served = Served {
        service,
        aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
        device: Some("fake-0".to_owned()),
    };
    Arc::new(Api::new(vec![served], None).unwrap().with_objects(objects))
}

fn speaking_fixture(script: service_support::Script) -> service_support::Fixture {
    let factory = service_support::TermFactory {
        speaking: true,
        script,
        slots: service_support::roomy_slots(4),
        ..service_support::TermFactory::toy()
    };
    service_support::Fixture::with_factory(
        factory,
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    )
}

fn prompt_len(family: &dyn Family, thinking: bool, messages: Value, tools: Option<Value>) -> usize {
    let mut ctx_val = json!({"thinking": thinking, "messages": messages});
    if let Some(tools) = tools {
        ctx_val["tools"] = tools;
    }
    let ctx: Context = serde_json::from_value(ctx_val).unwrap();
    family.render(&ctx, true).unwrap().tokens.len()
}

// ---- Local embedding rig

const EMBED_MODEL: &str = "embedder";
const EMBED_DIMS: [u32; 3] = [8, 4, 2];
const EMBED_CONTEXT_TOKENS: u64 = 64;

struct CountedEmbedder {
    inner: FakeEmbedder,
    calls: Arc<AtomicUsize>,
}

impl Embedding for CountedEmbedder {
    fn embedding_max_tokens(&self) -> u32 {
        self.inner.embedding_max_tokens()
    }

    fn embedding_dimension(&self) -> u32 {
        self.inner.embedding_dimension()
    }

    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>, PassError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.embed(ids)
    }
}

impl Engine for CountedEmbedder {
    fn identity(&self) -> Identity {
        self.inner.identity()
    }

    fn limits(&self) -> Limits {
        self.inner.limits()
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        self.inner.pass(segments, taps)
    }

    fn last_error(&self) -> Option<String> {
        self.inner.last_error()
    }

    fn embedding(&mut self) -> Option<&mut dyn Embedding> {
        Some(self)
    }
}

fn fake_embedder() -> FakeEmbedder {
    FakeEmbedder::new(EMBED_DIMS[0], EMBED_CONTEXT_TOKENS as u32, 100)
}

struct EmbeddersFactory(Arc<AtomicUsize>);

impl Factory for EmbeddersFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(fake_embedder().limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(CountedEmbedder {
            inner: fake_embedder(),
            calls: Arc::clone(&self.0),
        }))
    }
}

struct ByteEmbedFamily {
    tasks: Vec<(&'static str, &'static str)>,
}

impl ByteEmbedFamily {
    fn query_and_document() -> Self {
        Self {
            tasks: vec![("query", "q: "), ("document", "d: ")],
        }
    }

    fn without_document() -> Self {
        Self {
            tasks: vec![("search", "s: "), ("cluster", "c: ")],
        }
    }

    fn ids_for(&self, task: &str, text: &str) -> Result<Vec<u32>, String> {
        let prompt = self
            .tasks
            .iter()
            .find(|(name, _)| *name == task)
            .map(|(_, p)| *p)
            .ok_or_else(|| format!("no task {task}"))?;
        let mut ids = vec![2];
        ids.extend(format!("{prompt}{text}").bytes().map(|b| u32::from(b) + 3));
        ids.push(1);
        Ok(ids)
    }
}

impl EmbedFamily for ByteEmbedFamily {
    fn tasks(&self) -> Vec<String> {
        self.tasks.iter().map(|(name, _)| (*name).to_owned()).collect()
    }

    fn ids(&self, task: &str, text: &str) -> Result<Vec<u32>, String> {
        self.ids_for(task, text)
    }

    fn template(&self) -> String {
        "bytes-tasks:1".to_owned()
    }
}

struct EmbedRig {
    process: Process,
    _directory: tempfile::TempDir,
}

impl EmbedRig {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut registry = Registry::new();
        registry.register("embedders", Box::new(EmbeddersFactory(calls)));
        let profile = PlacementProfile {
            engines: vec![EnginePlacement {
                name: EMBED_MODEL.to_owned(),
                kind: "embedders".to_owned(),
                devices: vec![0],
                config: toml::Table::new(),
                family: toml::Table::new(),
                lab: toml::Table::new(),
                aliases: Vec::new(),
                share: 1,
                residency: Residency::Resident,
                pinned: true,
            }],
            budgets: vec![BudgetSpec {
                tiers: vec![TierSpec::from(Tier::Device(0))],
                bytes: 1000,
            }],
            store: Some(StoreSpec {
                nvme: 1 << 20,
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
                memory_bytes: 4096,
                unified: false,
                ignored: false,
            }],
            host_bytes: 1 << 20,
        };
        let mut process = Start::new(profile, registry, inventory)
            .store(directory.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(5))
            .start()
            .unwrap();
        process.wait_opens(Duration::from_secs(5)).unwrap();
        Self {
            process,
            _directory: directory,
        }
    }

    fn council(&self, family: Arc<dyn EmbedFamily>) -> Arc<Api> {
        let mut config = EmbeddingConfig::new(EMBED_MODEL, EMBED_MODEL);
        config.dimensions = EMBED_DIMS.to_vec();
        config.context_tokens = EMBED_CONTEXT_TOKENS;
        config.inputs_per_request = 4;
        config.timeout = Duration::from_secs(5);
        let service = EmbeddingService::new(config, family, self.process.ports()).unwrap();
        Arc::new(
            Api::new(Vec::new(), None)
                .unwrap()
                .with_embeddings(vec![service])
                .with_loads(self.process.ports()),
        )
    }
}

// ---- Local image rig

const IMAGE_MODEL: &str = "painter";

type ImageJobs = Arc<Mutex<Vec<ImageJob>>>;

struct Painter {
    jobs: ImageJobs,
    job: Option<ImageJob>,
    step: u32,
    encoded: bool,
}

fn painter_steps(job: &ImageJob) -> u32 {
    job.init
        .as_ref()
        .map_or(job.steps, |init| nagaya_abi::steps_that_run(job.steps, init.strength))
}

impl Image for Painter {
    fn image_max_pixels(&self) -> u64 {
        4 * 1_572_864
    }

    fn image_begin(&mut self, _slot: SlotId, job: &ImageJob) -> Result<Option<Vec<u8>>, PassError> {
        self.jobs.lock().unwrap().push(job.clone());
        self.job = Some(job.clone());
        self.step = 0;
        self.encoded = job.init.is_none();
        Ok(None)
    }

    fn image_step(&mut self, _slot: SlotId) -> Result<nagaya_abi::ImageStepOut, PassError> {
        let job = self.job.as_ref().unwrap();
        if !self.encoded {
            self.encoded = true;
            return Ok(nagaya_abi::ImageStepOut {
                step: 0,
                steps: painter_steps(job),
                previews: Vec::new(),
            });
        }
        self.step += 1;
        Ok(nagaya_abi::ImageStepOut {
            step: self.step,
            steps: painter_steps(job),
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

struct PaintersFactory(ImageJobs);

impl Factory for PaintersFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(painter_limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(Painter {
            jobs: Arc::clone(&self.0),
            job: None,
            step: 0,
            encoded: true,
        }))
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

struct ImageRig {
    process: Process,
    jobs: ImageJobs,
    directory: tempfile::TempDir,
}

impl ImageRig {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let jobs: ImageJobs = Arc::default();
        let mut registry = Registry::new();
        registry.register("painters", Box::new(PaintersFactory(Arc::clone(&jobs))));
        let profile = PlacementProfile {
            engines: vec![EnginePlacement {
                name: IMAGE_MODEL.to_owned(),
                kind: "painters".to_owned(),
                devices: vec![0],
                config: toml::Table::new(),
                family: toml::Table::new(),
                lab: toml::Table::new(),
                aliases: Vec::new(),
                share: 1,
                residency: Residency::Resident,
                pinned: false,
            }],
            budgets: vec![BudgetSpec {
                tiers: vec![TierSpec::from(Tier::Device(0))],
                bytes: 1000,
            }],
            store: Some(StoreSpec {
                nvme: 1 << 20,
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
                memory_bytes: 4096,
                unified: false,
                ignored: false,
            }],
            host_bytes: 1 << 20,
        };
        let mut process = Start::new(profile, registry, inventory)
            .store(directory.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(5))
            .start()
            .unwrap();
        process.wait_opens(Duration::from_secs(5)).unwrap();
        Self {
            process,
            jobs,
            directory,
        }
    }

    fn council(&self) -> Arc<Api> {
        let service = ImageService::new(
            ImageConfig::new(IMAGE_MODEL, IMAGE_MODEL),
            Arc::new(Characters),
            self.process.ports(),
        )
        .unwrap();
        let objects = ObjectStore::open(&self.directory.path().join("objects"), 1 << 26).unwrap();
        Arc::new(
            Api::new(Vec::new(), None)
                .unwrap()
                .with_images(vec![service])
                .with_objects(objects),
        )
    }

    fn take_jobs(&self) -> Vec<ImageJob> {
        std::mem::take(&mut *self.jobs.lock().unwrap())
    }
}

// ---- Local standalone speech rig

const SPEECH_MODEL: &str = "fake-voice";
const SPEECH_FRAME: usize = 2;
const SPEECH_ROOM: u64 = 256;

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

struct SpeechRig {
    process: Process,
    directory: tempfile::TempDir,
}

impl SpeechRig {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = Registry::new();
        registry.register("voices", Box::new(VoicesFactory));
        let profile = PlacementProfile {
            engines: vec![EnginePlacement {
                name: "voice".to_owned(),
                kind: "voices".to_owned(),
                devices: vec![0],
                config: toml::Table::new(),
                family: toml::Table::new(),
                lab: toml::Table::new(),
                aliases: Vec::new(),
                share: 1,
                residency: Residency::Resident,
                pinned: false,
            }],
            budgets: vec![
                BudgetSpec {
                    tiers: vec![TierSpec::from(Tier::Device(0))],
                    bytes: 1000,
                },
                BudgetSpec {
                    tiers: vec![TierSpec::from(Tier::Host)],
                    bytes: 1 << 20,
                },
            ],
            store: Some(StoreSpec {
                nvme: 1 << 20,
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
                memory_bytes: 4096,
                unified: false,
                ignored: false,
            }],
            host_bytes: 1 << 20,
        };
        let mut process = Start::new(profile, registry, inventory)
            .store(directory.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(5))
            .start()
            .unwrap();
        process.wait_opens(Duration::from_secs(5)).unwrap();
        Self { process, directory }
    }

    fn council(&self) -> Arc<Api> {
        let mut config = SpeechConfig::new(SPEECH_MODEL, "voice", 2);
        config.context_positions = SPEECH_ROOM;
        config.snapshot_bytes = 8;
        let service = SpeechService::new(config, Arc::new(LettersSpeechFamily), self.process.ports())
            .unwrap()
            .with_codes(CodeBook::open(self.directory.path()).unwrap());
        let objects = ObjectStore::open(&self.directory.path().join("objects"), 1 << 24).unwrap();
        Arc::new(
            Api::new(Vec::new(), None)
                .unwrap()
                .with_speech(vec![service])
                .with_objects(objects),
        )
    }
}

// ---- Speech-out served text model rig

const AUDIO_START: u32 = b'{' as u32;
const MIXED_START: u32 = b'}' as u32;
const TEXT_END: u32 = b'|' as u32;
const AUDIO_OUT: u32 = b'~' as u32;
const END_CODE: u32 = 2016;
const CODEBOOKS: usize = 12;

struct SpeakingTextEngine {
    inner: FakeAlways,
    end_at: u64,
    codec_frames: HashMap<SlotId, usize>,
}

impl Engine for SpeakingTextEngine {
    fn identity(&self) -> Identity {
        self.inner.identity()
    }

    fn limits(&self) -> Limits {
        let mut limits = self.inner.limits();
        limits.capabilities.push(Capability::SpeechFrames);
        limits
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        let mut out = self.inner.pass(segments, taps)?;
        if let Some(segment) = segments.first() {
            for output in out.outputs.iter_mut().filter(|o| o.name == "logits") {
                let at = nagaya_toy::END as usize * 4;
                output.bytes[at..at + 4].copy_from_slice(&service_support::Script::LOGIT.to_le_bytes());
            }
            let _ = segment;
        }
        Ok(out)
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

    fn frames(&mut self) -> Option<&mut dyn SpeechFrames> {
        Some(self)
    }
}

impl SpeechFrames for SpeakingTextEngine {
    fn codebooks(&self) -> u32 {
        CODEBOOKS as u32
    }

    fn frame(&mut self, slot: SlotId, draw: &FrameDraw<'_>, logits: bool) -> Result<FrameOut, PassError> {
        let end = draw.frame >= self.end_at;
        let codes: Vec<u32> = if end {
            vec![END_CODE; CODEBOOKS]
        } else {
            (0..CODEBOOKS)
                .map(|g| ((draw.seed + draw.frame * 17 + g as u64) % END_CODE as u64) as u32)
                .collect()
        };
        let n = self.inner.slots().unwrap().slot_high(slot);
        let segment = Segment {
            decode_rows: false,
            control: Vec::new(),
            state: State::Slot(slot),
            inputs: SegmentInputs::Tokens(vec![AUDIO_OUT]),
            positions: vec![n],
            meta: Vec::new(),
            outputs: OutputsWanted {
                logit_rows: if logits { vec![n] } else { Vec::new() },
            },
            layer_loop: None,
            cycles: None,
        };
        let mut out = self.inner.pass(std::slice::from_ref(&segment), &[])?;
        for output in out.outputs.iter_mut().filter(|o| o.name == "logits") {
            let at = nagaya_toy::END as usize * 4;
            output.bytes[at..at + 4].copy_from_slice(&service_support::Script::LOGIT.to_le_bytes());
        }
        let logits = logits.then(|| {
            let row = out.outputs.iter().find(|o| o.name == "logits").unwrap();
            row.bytes
                .chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        });
        Ok(FrameOut { codes, end, logits })
    }

    fn codec(&mut self, slot: SlotId, codes: &[u32]) -> Result<Vec<f32>, PassError> {
        let frames = self.codec_frames.entry(slot).or_default();
        let count = if *frames == 0 { 1440 } else { 1920 };
        *frames += 1;
        Ok(vec![codes[0] as f32 / END_CODE as f32 - 0.5; count])
    }

    fn codec_clear(&mut self, slot: SlotId) -> Vec<f32> {
        match self.codec_frames.insert(slot, 0) {
            Some(n) if n > 0 => vec![0.25; 480],
            _ => Vec::new(),
        }
    }
}

struct SpeakingTextFactory;

impl Factory for SpeakingTextFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(SpeakingTextEngine {
            inner: FakeAlways::with_slots(service_support::roomy_slots(2)).with_vocab(nagaya_toy::VOCAB),
            end_at: 3,
            codec_frames: HashMap::new(),
        }
        .limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(SpeakingTextEngine {
            inner: FakeAlways::with_slots(service_support::roomy_slots(2)).with_vocab(nagaya_toy::VOCAB),
            end_at: 3,
            codec_frames: HashMap::new(),
        }))
    }
}

struct SpeechOutRig {
    api: Arc<Api>,
    _process: Process,
    _directory: tempfile::TempDir,
}

impl SpeechOutRig {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = Registry::new();
        registry.register("term", Box::new(SpeakingTextFactory));
        let profile = service_support::profile_with_copies(1 << 20, 1 << 24, None, 0);
        let mut process = Start::new(profile, registry, service_support::inventory())
            .store(directory.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(10))
            .start()
            .unwrap();
        process.wait_opens(Duration::from_secs(10)).unwrap();
        let mut config = ServiceConfig::new("toy", service_support::ENGINE);
        config.context_tokens = 1024;
        config.speech = Some(SpeechOut {
            audio_start: AUDIO_START,
            mixed_start: MIXED_START,
            text_end: TEXT_END,
            audio_out: AUDIO_OUT,
            n_text: 6,
            n_audio: 12,
        });
        let clock: Clock = Arc::new(|| 1_000_000);
        let service = Service::attach_with_clock(
            process.ports(),
            Arc::new(ToyFamily::new()),
            directory.path(),
            config,
            clock,
        )
        .unwrap();
        let objects = ObjectStore::open(&directory.path().join("objects"), 1 << 24).unwrap();
        let api = Arc::new(
            Api::new(
                vec![Served {
                    service,
                    aliases: Vec::new(),
                    device: Some("fake-0".to_owned()),
                }],
                None,
            )
            .unwrap()
            .with_objects(objects),
        );
        Self {
            api,
            _process: process,
            _directory: directory,
        }
    }
}

// =========================================================================
// 1. GET /v1/models and GET /v1/models/{model}
// =========================================================================

#[test]
fn models_lists_served_models_and_aliases() {
    let f = service_support::Fixture::new();
    let api = text_api(&f, &["tiny", "toy-alias"]);
    let reply = send_json(&api, "GET", "/v1/models", None);
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let list: ModelList = serde_json::from_slice(&reply.body).unwrap();
    assert_eq!(list.object, "list");
    let ids: Vec<&str> = list.data.iter().map(|m| m.id.as_str()).collect();
    assert!(ids.contains(&"toy"), "missing primary model in {ids:?}");
    for entry in &list.data {
        assert_eq!(entry.object, "model");
        assert!(!entry.owned_by.is_empty());
    }
}

#[test]
fn get_model_resolves_primary_alias_and_404s_unknown() {
    let f = service_support::Fixture::new();
    let api = text_api(&f, &["tiny"]);

    for name in ["toy", "tiny"] {
        let reply = send_json(&api, "GET", &format!("/v1/models/{name}"), None);
        assert_eq!(reply.status, StatusCode::OK, "{name}: {}", reply.text());
        let obj: ModelObject = serde_json::from_slice(&reply.body).unwrap();
        assert_eq!(obj.object, "model");
        assert_eq!(obj.id, "toy");
        assert!(!obj.owned_by.is_empty());
    }

    let missing = send_json(&api, "GET", "/v1/models/does-not-exist", None);
    assert_eq!(missing.status, StatusCode::NOT_FOUND, "{}", missing.text());
    let body = missing.json();
    assert_eq!(body["error"]["type"], "not_found");
}

// =========================================================================
// 2. POST /v1/chat/completions
// =========================================================================

#[test]
fn chat_completion_non_streaming_matches_native_and_reports_reasoning_and_usage() {
    let script = service_support::Script::default();
    let messages = json!([{"role": "user", "content": "Say hi."}]);
    let base = prompt_len(&ToyFamily::new(), true, messages.clone(), None);
    let mut seq = bytes_tokens("plan first");
    seq.push(nagaya_toy::ENDTHINK);
    seq.extend(bytes_tokens("hello!"));
    seq.push(nagaya_toy::END);
    script.set(base, seq);

    let f = speaking_fixture(script);
    let api = text_api(&f, &[]);

    let native = send_json(
        &api,
        "POST",
        "/v1/nagaya/generations",
        Some(json!({
            "model": "toy",
            "context": {"thinking": true, "messages": messages},
            "max_tokens": 64,
            "sample": {"temperature": 0.0}
        })),
    );
    assert_eq!(native.status, StatusCode::OK, "{}", native.text());
    let native_json = native.json();

    let oai = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": messages,
            "max_completion_tokens": 64,
            "temperature": 0.0
        })),
    );
    assert_eq!(oai.status, StatusCode::OK, "{}", oai.text());
    let resp: ChatCompletionResponse = serde_json::from_slice(&oai.body).unwrap();
    assert_eq!(resp.object, "chat.completion");
    assert_eq!(resp.model, "toy");
    assert_eq!(resp.choices.len(), 1);
    let choice = &resp.choices[0];
    assert_eq!(choice.index, 0);
    assert_eq!(choice.message.role, ChatRole::Assistant);
    assert_eq!(choice.message.content.as_deref(), native_json["content"].as_str());
    assert_eq!(choice.message.content.as_deref(), Some("hello!"));
    assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan first"));
    assert_eq!(choice.finish_reason.as_deref(), Some("stop"));

    let usage = resp.usage.expect("usage present");
    assert_eq!(usage.prompt_tokens, native_json["usage"]["prompt"].as_u64().unwrap());
    assert_eq!(
        usage.completion_tokens,
        native_json["usage"]["completion"].as_u64().unwrap()
    );
    assert_eq!(usage.total_tokens, usage.prompt_tokens + usage.completion_tokens);
    let reasoning_tokens = native_json["usage"]["reasoning"].as_u64().unwrap();
    assert!(reasoning_tokens > 0);
    assert_eq!(
        usage.completion_tokens_details.and_then(|d| d.reasoning_tokens),
        Some(reasoning_tokens)
    );
}

#[test]
fn chat_completion_reasoning_effort_controls_thinking_and_rejects_on_non_thinking_model() {
    let script = service_support::Script::default();
    let messages = json!([{"role": "user", "content": "Think."}]);

    // When thinking is enabled, emit reasoning + <endthink> + "ok".
    let think_base = prompt_len(&ToyFamily::new(), true, messages.clone(), None);
    let mut think_seq = bytes_tokens("deep");
    think_seq.push(nagaya_toy::ENDTHINK);
    think_seq.extend(bytes_tokens("ok"));
    think_seq.push(nagaya_toy::END);
    script.set(think_base, think_seq);

    let f = speaking_fixture(script.clone());
    let api = text_api(&f, &[]);

    for effort in ["low", "medium", "high"] {
        let reply = send_json(
            &api,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "toy",
                "messages": messages,
                "reasoning_effort": effort,
                "max_tokens": 32,
                "temperature": 0.0
            })),
        );
        assert_eq!(reply.status, StatusCode::OK, "effort={effort}: {}", reply.text());
        let resp: ChatCompletionResponse = serde_json::from_slice(&reply.body).unwrap();
        assert_eq!(resp.choices[0].message.reasoning_content.as_deref(), Some("deep"));
        assert_eq!(resp.choices[0].message.content.as_deref(), Some("ok"));
    }

    // `reasoning_effort: "none"` disables thinking.
    let nothink_base = prompt_len(&ToyFamily::new(), false, messages.clone(), None);
    let mut nothink_seq = bytes_tokens("fast");
    nothink_seq.push(nagaya_toy::END);
    script.set(nothink_base, nothink_seq);

    let none_reply = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": messages,
            "reasoning_effort": "none",
            "max_tokens": 32,
            "temperature": 0.0
        })),
    );
    assert_eq!(none_reply.status, StatusCode::OK, "{}", none_reply.text());
    let none_resp: ChatCompletionResponse = serde_json::from_slice(&none_reply.body).unwrap();
    assert!(
        none_resp.choices[0]
            .message
            .reasoning_content
            .as_deref()
            .unwrap_or("")
            .is_empty()
    );
    assert_eq!(none_resp.choices[0].message.content.as_deref(), Some("fast"));

    // On a model without Capability::Thinking, `"high"` is rejected with 400 naming `reasoning_effort`.
    let nt_f = service_support::Fixture::with_family(
        service_support::TermFactory {
            speaking: true,
            ..service_support::TermFactory::toy()
        },
        Arc::new(NonThinkingToyFamily(ToyFamily::new())),
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    );
    let nt_api = text_api_with_family_and_objects(&nt_f, Arc::new(NonThinkingToyFamily(ToyFamily::new())), &[]);
    let rejected = send_json(
        &nt_api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": messages,
            "reasoning_effort": "high",
            "max_tokens": 16
        })),
    );
    assert_bad_request_param(&rejected, "reasoning_effort");
}

#[test]
fn chat_completion_developer_role_maps_to_system() {
    let f = service_support::Fixture::with_factory(
        service_support::TermFactory {
            speaking: true,
            ..service_support::TermFactory::toy()
        },
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    );
    let api = text_api(&f, &[]);

    let with_system = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"}
            ],
            "reasoning_effort": "none",
            "max_tokens": 32,
            "temperature": 0.0
        })),
    );
    let with_developer = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": "Hi"}
            ],
            "reasoning_effort": "none",
            "max_tokens": 32,
            "temperature": 0.0
        })),
    );
    assert_eq!(with_system.status, StatusCode::OK, "{}", with_system.text());
    assert_eq!(with_developer.status, StatusCode::OK, "{}", with_developer.text());
    let sys_resp: ChatCompletionResponse = serde_json::from_slice(&with_system.body).unwrap();
    let dev_resp: ChatCompletionResponse = serde_json::from_slice(&with_developer.body).unwrap();
    assert_eq!(dev_resp.choices[0].message.content, sys_resp.choices[0].message.content);
    assert_eq!(
        dev_resp.usage.as_ref().unwrap().prompt_tokens,
        sys_resp.usage.as_ref().unwrap().prompt_tokens
    );
}

#[test]
fn chat_completion_tool_calling_round_trip_and_tool_choice_validation() {
    let tools_oai = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        }
    }]);
    let tools_native = json!([{
        "name": "lookup",
        "description": "Look up a value",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
    }]);

    // Step 1: assistant emits a tool call when `tool_choice: "auto"`.
    let first_msgs_oai = json!([{"role": "user", "content": "Look up alpha."}]);
    let first_base = prompt_len(
        &ToyFamily::new(),
        false,
        first_msgs_oai.clone(),
        Some(tools_native.clone()),
    );
    let mut call_seq = vec![nagaya_toy::CALL];
    call_seq.extend(bytes_tokens(r#"lookup({"q":"alpha"})"#));
    call_seq.push(nagaya_toy::ENDCALL);
    call_seq.push(nagaya_toy::END);
    let script = service_support::Script::default();
    script.set(first_base, call_seq);

    let f = speaking_fixture(script.clone());
    let api = text_api(&f, &[]);

    let r1 = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": first_msgs_oai,
            "tools": tools_oai,
            "tool_choice": "auto",
            "reasoning_effort": "none",
            "max_tokens": 64,
            "temperature": 0.0
        })),
    );
    assert_eq!(r1.status, StatusCode::OK, "{}", r1.text());
    let resp1: ChatCompletionResponse = serde_json::from_slice(&r1.body).unwrap();
    let calls = resp1.choices[0]
        .message
        .tool_calls
        .as_ref()
        .expect("tool_calls present");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].r#type, "function");
    assert_eq!(calls[0].function.name, "lookup");
    let parsed_args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(parsed_args, json!({"q": "alpha"}));
    assert_eq!(resp1.choices[0].finish_reason.as_deref(), Some("tool_calls"));

    // Step 2: send assistant tool_calls (with JSON-string arguments) and role:"tool" back.
    let call_id = calls[0].id.clone();
    let round_trip_oai = json!([
        {"role": "user", "content": "Look up alpha."},
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"alpha\"}"}
            }]
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": "{\"value\":42}"
        }
    ]);
    let round_trip_native = json!([
        {"role": "user", "content": "Look up alpha."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "name": "lookup",
                "input": {"q": "alpha"}
            }]
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": "{\"value\":42}"
        }
    ]);
    let rt_base = prompt_len(&ToyFamily::new(), false, round_trip_native, Some(tools_native));
    let mut final_seq = bytes_tokens("42");
    final_seq.push(nagaya_toy::END);
    script.set(rt_base, final_seq);

    let r2 = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": round_trip_oai,
            "tools": tools_oai,
            "tool_choice": "auto",
            "reasoning_effort": "none",
            "max_tokens": 32,
            "temperature": 0.0
        })),
    );
    assert_eq!(r2.status, StatusCode::OK, "{}", r2.text());
    let resp2: ChatCompletionResponse = serde_json::from_slice(&r2.body).unwrap();
    assert_eq!(resp2.choices[0].message.content.as_deref(), Some("42"));

    // `tool_choice: "none"` is accepted and suppresses tool calls.
    let none_choice = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": first_msgs_oai,
            "tools": tools_oai,
            "tool_choice": "none",
            "reasoning_effort": "none",
            "max_tokens": 32,
            "temperature": 0.0
        })),
    );
    assert_eq!(none_choice.status, StatusCode::OK, "{}", none_choice.text());
    let none_choice_resp: ChatCompletionResponse = serde_json::from_slice(&none_choice.body).unwrap();
    assert!(
        none_choice_resp.choices[0]
            .message
            .tool_calls
            .as_deref()
            .unwrap_or(&[])
            .is_empty(),
        "tool_choice=none must not emit tool calls"
    );

    // Unsupported forced function object returns 400 naming `tool_choice`.
    let forced = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": first_msgs_oai,
            "tools": tools_oai,
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "reasoning_effort": "none",
            "max_tokens": 16
        })),
    );
    assert_bad_request_param(&forced, "tool_choice");
}

#[test]
fn chat_completion_stop_sequences_truncate_reply_and_validate_bounds() {
    let script = service_support::Script::default();
    let messages = json!([{"role": "user", "content": "Count."}]);
    let base = prompt_len(&ToyFamily::new(), false, messages.clone(), None);
    let mut seq = bytes_tokens("alpha STOP beta END gamma");
    seq.push(nagaya_toy::END);
    script.set(base, seq);

    let f = speaking_fixture(script);
    let api = text_api(&f, &[]);

    // Single string stop sequence.
    let single = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": messages,
            "reasoning_effort": "none",
            "stop": "STOP",
            "max_tokens": 64,
            "temperature": 0.0
        })),
    );
    assert_eq!(single.status, StatusCode::OK, "{}", single.text());
    let s_resp: ChatCompletionResponse = serde_json::from_slice(&single.body).unwrap();
    assert_eq!(s_resp.choices[0].message.content.as_deref(), Some("alpha "));
    assert_eq!(s_resp.choices[0].finish_reason.as_deref(), Some("stop"));

    // Array of up to 4 non-empty stop sequences stops at the earliest match.
    let many = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": messages,
            "reasoning_effort": "none",
            "stop": ["ZZZ", "END", "STOP", "YYY"],
            "max_tokens": 64,
            "temperature": 0.0
        })),
    );
    assert_eq!(many.status, StatusCode::OK, "{}", many.text());
    let m_resp: ChatCompletionResponse = serde_json::from_slice(&many.body).unwrap();
    assert_eq!(m_resp.choices[0].message.content.as_deref(), Some("alpha "));
    assert_eq!(m_resp.choices[0].finish_reason.as_deref(), Some("stop"));

    // Empty stop string and >4 stop sequences fail with 400 naming `stop`.
    for bad_stop in [json!(""), json!(["ok", ""]), json!(["a", "b", "c", "d", "e"])] {
        let bad = send_json(
            &api,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "toy",
                "messages": messages,
                "stop": bad_stop,
                "max_tokens": 16
            })),
        );
        assert_bad_request_param(&bad, "stop");
    }
}

#[test]
fn chat_completion_streaming_sse_unnamed_events_reasoning_content_usage_and_done() {
    let script = service_support::Script::default();
    let messages = json!([{"role": "user", "content": "Stream me."}]);
    let base = prompt_len(&ToyFamily::new(), true, messages.clone(), None);
    let mut seq = bytes_tokens("hmm");
    seq.push(nagaya_toy::ENDTHINK);
    seq.extend(bytes_tokens("hi!"));
    seq.push(nagaya_toy::END);
    script.set(base, seq);

    let f = speaking_fixture(script);
    let api = text_api(&f, &[]);

    let reply = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 64,
            "temperature": 0.0
        })),
    );
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    assert!(
        reply.header("content-type").starts_with("text/event-stream"),
        "content-type was {:?}",
        reply.header("content-type")
    );
    let (chunks, saw_done) = parse_openai_sse(&reply.text());
    assert!(saw_done, "missing data: [DONE]");
    assert!(chunks.len() >= 2, "expected multiple chunks, got {}", chunks.len());
    for chunk in &chunks {
        assert_eq!(chunk.object, "chat.completion.chunk");
        assert_eq!(chunk.model, "toy");
    }
    assert_eq!(chunks[0].choices[0].delta.role, Some(ChatRole::Assistant));

    let reasoning: String = chunks
        .iter()
        .flat_map(|c| &c.choices)
        .filter_map(|ch| ch.delta.reasoning_content.as_deref())
        .collect();
    let content: String = chunks
        .iter()
        .flat_map(|c| &c.choices)
        .filter_map(|ch| ch.delta.content.as_deref())
        .collect();
    assert_eq!(reasoning, "hmm");
    assert_eq!(content, "hi!");

    let finish_chunk = chunks
        .iter()
        .rev()
        .find(|c| !c.choices.is_empty())
        .expect("choice chunks");
    assert_eq!(finish_chunk.choices[0].finish_reason.as_deref(), Some("stop"));

    let usage_chunk = chunks.last().expect("final usage chunk");
    assert!(
        usage_chunk.choices.is_empty(),
        "final include_usage chunk must have empty choices: {usage_chunk:?}"
    );
    let usage = usage_chunk.usage.as_ref().expect("usage on final chunk");
    assert!(usage.prompt_tokens > 0);
    assert!(usage.completion_tokens > 0);
    assert_eq!(usage.total_tokens, usage.prompt_tokens + usage.completion_tokens);
}

#[test]
fn chat_completion_inline_multimodal_data_uris_and_blake3_interned_in_store() {
    let f = service_support::Fixture::with_family(
        service_support::TermFactory {
            speaking: true,
            ..service_support::TermFactory::toy()
        },
        Arc::new(MediaToyFamily(ToyFamily::new())),
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    );
    let api = text_api_with_family_and_objects(&f, Arc::new(MediaToyFamily(ToyFamily::new())), &[]);

    let inline_png = make_png(16, 16, png::ColorType::Rgb, 11);
    let ref_png = make_png(16, 16, png::ColorType::Rgb, 22);
    let ref_png_id = put_object(&api, &ref_png, "image/png");
    let wav = make_wav(&[0, 100, -100, 200], 16_000);

    let reply = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "reasoning_effort": "none",
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect these."},
                    {
                        "type": "image_url",
                        "image_url": {"url": format!("data:image/png;base64,{}", BASE64.encode(&inline_png))}
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": ref_png_id}
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": BASE64.encode(&wav), "format": "wav"}
                    }
                ]
            }]
        })),
    );
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());

    // Inline image and audio payloads must have been interned in ObjectStore.
    let img_obj = send_json(&api, "GET", &format!("/v1/nagaya/objects/{}", id_of(&inline_png)), None);
    assert_eq!(img_obj.status, StatusCode::OK, "inline PNG not interned");
    assert_eq!(img_obj.body, inline_png);
    assert_eq!(img_obj.header("content-type"), "image/png");

    let wav_obj = send_json(&api, "GET", &format!("/v1/nagaya/objects/{}", id_of(&wav)), None);
    assert_eq!(wav_obj.status, StatusCode::OK, "inline WAV not interned");
    assert_eq!(wav_obj.body, wav);
    assert_eq!(wav_obj.header("content-type"), "audio/wav");
}

#[test]
fn chat_completion_external_media_urls_rejected_with_400() {
    let f = service_support::Fixture::with_family(
        service_support::TermFactory {
            speaking: true,
            ..service_support::TermFactory::toy()
        },
        Arc::new(MediaToyFamily(ToyFamily::new())),
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    );
    let api = text_api_with_family_and_objects(&f, Arc::new(MediaToyFamily(ToyFamily::new())), &[]);

    for url in ["http://example.invalid/cat.png", "https://example.invalid/cat.png"] {
        let reply = send_json(
            &api,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": "toy",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image_url", "image_url": {"url": url}}
                    ]
                }],
                "max_tokens": 16
            })),
        );
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{url}: {}", reply.text());
        let param = reply.json()["error"]["param"].as_str().unwrap_or("").to_owned();
        assert!(
            param.starts_with("messages[0].content[1]"),
            "expected param starting with messages[0].content[1], got {param:?}"
        );
    }
}

#[test]
fn chat_completion_n_choices_and_stream_validation() {
    let f = service_support::Fixture::with_factory(
        service_support::TermFactory {
            speaking: true,
            slots: service_support::roomy_slots(4),
            ..service_support::TermFactory::toy()
        },
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    );
    let api = text_api(&f, &[]);

    let reply = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": [{"role": "user", "content": "Give three."}],
            "n": 3,
            "reasoning_effort": "none",
            "max_tokens": 16,
            "temperature": 1.0,
            "seed": 7
        })),
    );
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let resp: ChatCompletionResponse = serde_json::from_slice(&reply.body).unwrap();
    assert_eq!(resp.choices.len(), 3);
    let indices: Vec<u32> = resp.choices.iter().map(|c| c.index).collect();
    assert_eq!(indices, vec![0, 1, 2]);

    let zero = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 0,
            "max_tokens": 8
        })),
    );
    assert_bad_request_param(&zero, "n");

    let stream_multi = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "stream": true,
            "max_tokens": 8
        })),
    );
    assert_bad_request_param(&stream_multi, "n");
}

#[test]
fn chat_completion_rejects_unsupported_distribution_altering_and_unknown_fields() {
    let f = service_support::Fixture::with_factory(
        service_support::TermFactory {
            speaking: true,
            ..service_support::TermFactory::toy()
        },
        1 << 20,
        None,
        ServiceConfig::new("toy", service_support::ENGINE),
    );
    let api = text_api(&f, &[]);

    let rejected_cases = [
        (json!({"logit_bias": {"42": 1.0}}), "logit_bias"),
        (json!({"frequency_penalty": 0.25}), "frequency_penalty"),
        (json!({"presence_penalty": 0.25}), "presence_penalty"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"top_logprobs": 5}), "top_logprobs"),
        (json!({"bogus_field": 123}), "bogus_field"),
    ];
    for (extra, param) in rejected_cases {
        let mut body = json!({
            "model": "toy",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "max_tokens": 8
        });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let reply = send_json(&api, "POST", "/v1/chat/completions", Some(body));
        assert_bad_request_param(&reply, param);
    }

    // Explicit 0.0 penalties are no-ops and must be accepted.
    let ok = send_json(
        &api,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "toy",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "logprobs": false,
            "max_tokens": 8,
            "temperature": 0.0
        })),
    );
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.text());
}

#[test]
fn chat_completion_forwards_non_streaming_and_streaming_to_peer() {
    let f = forward_support::Fixture::new();
    let (api, cluster) = forward_support::council(&f);

    let whole_body = json!({
        "id": "chatcmpl-peer",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "toy-b",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "from peer"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    })
    .to_string();
    let stub = forward_support::Stub::start(forward_support::Answer::Whole(
        200,
        "application/json",
        whole_body.clone(),
    ));
    forward_support::set_peers(
        &api,
        &cluster,
        vec![forward_support::peer_node(
            forward_support::PEER,
            "host-b:1:127.0.0.1:9",
            stub.http,
            "ready",
            &[forward_support::entry_like_local(&api, "toy-b")],
        )],
    );

    let req = json!({
        "model": "toy-b",
        "messages": [{"role": "user", "content": "hello peer"}],
        "max_tokens": 8
    });
    let reply = forward_support::send(&api, "POST", "/v1/chat/completions", &req.to_string(), &[]);
    assert_eq!(reply.status, 200);
    assert_eq!(reply.body.as_ref(), whole_body.as_bytes());
    let seen = stub.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].uri, "/v1/chat/completions");
    assert_eq!(seen[0].headers["nagaya-forwarded"], forward_support::OWN);

    // Streaming forward returns peer SSE chunks as they arrive.
    let sse_chunk = "data: {\"id\":\"chatcmpl-s\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"toy-b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}\n\n";
    let stream_stub = forward_support::Stub::start(forward_support::Answer::Hang(vec![
        sse_chunk.to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ]));
    forward_support::set_peers(
        &api,
        &cluster,
        vec![forward_support::peer_node(
            forward_support::PEER,
            "host-b:1:127.0.0.1:9",
            stream_stub.http,
            "ready",
            &[forward_support::entry_like_local(&api, "toy-b")],
        )],
    );

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "model": "toy-b",
                    "messages": [{"role": "user", "content": "stream peer"}],
                    "stream": true
                })
                .to_string(),
            ))
            .unwrap();
        let resp = router(Arc::clone(&api)).oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with("text/event-stream")
        );
        let mut body = resp.into_body();
        let first = tokio::time::timeout(Duration::from_secs(2), body.frame())
            .await
            .expect("first SSE frame arrived")
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        let text = String::from_utf8_lossy(&first);
        assert!(text.contains("chat.completion.chunk"), "{text}");
    });
    assert_eq!(stream_stub.seen().len(), 1);
    assert_eq!(stream_stub.seen()[0].uri, "/v1/chat/completions");
}

#[test]
fn chat_completion_forwards_inline_base64_media_to_peer() {
    let f = forward_support::Fixture::new();
    let (api, cluster) = forward_support::council(&f);
    let stub = forward_support::Stub::start(forward_support::Answer::Whole(200, "application/json", "{}".to_owned()));
    forward_support::set_peers(
        &api,
        &cluster,
        vec![forward_support::peer_node(
            forward_support::PEER,
            "host-b:1:127.0.0.1:9",
            stub.http,
            "ready",
            &[forward_support::entry_like_local(&api, "toy-b")],
        )],
    );

    let png = make_png(8, 8, png::ColorType::Rgb, 33);
    let data_uri = format!("data:image/png;base64,{}", BASE64.encode(&png));
    let req = json!({
        "model": "toy-b",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": data_uri}}
            ]
        }]
    })
    .to_string();
    let reply = forward_support::send(&api, "POST", "/v1/chat/completions", &req, &[]);
    assert_eq!(reply.status, 200);
    let seen = stub.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].uri, "/v1/chat/completions");
    assert_eq!(seen[0].body.as_ref(), req.as_bytes());
}

// =========================================================================
// 3. POST /v1/embeddings
// =========================================================================

#[test]
fn embeddings_single_and_batch_default_and_explicit_task_dimensions_and_encoding() {
    let rig = EmbedRig::new();
    let fam_doc = ByteEmbedFamily::query_and_document();
    let expected = |fam: &ByteEmbedFamily, task: &str, text: &str, d: usize| -> Vec<f32> {
        let ids = fam.ids_for(task, text).unwrap();
        cut(&fake_embedder().embed(&ids).unwrap(), d)
    };

    let api = rig.council(Arc::new(ByteEmbedFamily::query_and_document()));

    // Single string input with default task ("document" when offered), default encoding ("float").
    let single = send_json(
        &api,
        "POST",
        "/v1/embeddings",
        Some(json!({"model": EMBED_MODEL, "input": "hello"})),
    );
    assert_eq!(single.status, StatusCode::OK, "{}", single.text());
    let s_resp: OpenAiEmbeddingsResponse = serde_json::from_slice(&single.body).unwrap();
    assert_eq!(s_resp.object, "list");
    assert_eq!(s_resp.model, EMBED_MODEL);
    assert_eq!(s_resp.data.len(), 1);
    assert_eq!(s_resp.data[0].object, "embedding");
    assert_eq!(s_resp.data[0].index, 0);
    let OpenAiEmbeddingVector::Float(ref vec0) = s_resp.data[0].embedding else {
        panic!("expected float embedding");
    };
    assert_eq!(vec0, &expected(&fam_doc, "document", "hello", 8));
    assert!((norm(vec0) - 1.0).abs() < 1e-6);

    // Batch input with explicit `task: "query"`, `dimensions: 4`, float vs base64 match bit-for-bit.
    let batch_float = send_json(
        &api,
        "POST",
        "/v1/embeddings",
        Some(json!({
            "model": EMBED_MODEL,
            "input": ["alpha", "beta"],
            "task": "query",
            "dimensions": 4,
            "encoding_format": "float"
        })),
    );
    assert_eq!(batch_float.status, StatusCode::OK, "{}", batch_float.text());
    let bf: OpenAiEmbeddingsResponse = serde_json::from_slice(&batch_float.body).unwrap();
    assert_eq!(bf.data.len(), 2);
    for (i, text) in ["alpha", "beta"].iter().enumerate() {
        assert_eq!(bf.data[i].index, i);
        let OpenAiEmbeddingVector::Float(ref v) = bf.data[i].embedding else {
            panic!("expected float vector");
        };
        assert_eq!(v, &expected(&fam_doc, "query", text, 4));
        assert!((norm(v) - 1.0).abs() < 1e-6);
    }

    let batch_b64 = send_json(
        &api,
        "POST",
        "/v1/embeddings",
        Some(json!({
            "model": EMBED_MODEL,
            "input": ["alpha", "beta"],
            "task": "query",
            "dimensions": 4,
            "encoding_format": "base64"
        })),
    );
    assert_eq!(batch_b64.status, StatusCode::OK, "{}", batch_b64.text());
    let bb: OpenAiEmbeddingsResponse = serde_json::from_slice(&batch_b64.body).unwrap();
    for i in 0..2 {
        let OpenAiEmbeddingVector::Float(ref floats) = bf.data[i].embedding else {
            unreachable!();
        };
        let OpenAiEmbeddingVector::Base64(ref encoded) = bb.data[i].embedding else {
            panic!("expected base64 embedding");
        };
        let decoded = BASE64.decode(encoded).unwrap();
        assert_eq!(decoded.len(), floats.len() * 4);
        let decoded_floats: Vec<f32> = decoded
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        for (a, b) in decoded_floats.iter().zip(floats.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "LE f32 bits must match exactly");
        }
    }

    // When "document" is not offered, default task falls back to the first offered task ("search").
    let fam_first = ByteEmbedFamily::without_document();
    let api_first = rig.council(Arc::new(ByteEmbedFamily::without_document()));
    let first_reply = send_json(
        &api_first,
        "POST",
        "/v1/embeddings",
        Some(json!({"model": EMBED_MODEL, "input": "hello"})),
    );
    assert_eq!(first_reply.status, StatusCode::OK, "{}", first_reply.text());
    let first_resp: OpenAiEmbeddingsResponse = serde_json::from_slice(&first_reply.body).unwrap();
    let OpenAiEmbeddingVector::Float(ref fv) = first_resp.data[0].embedding else {
        panic!("expected float embedding");
    };
    assert_eq!(fv, &expected(&fam_first, "search", "hello", 8));
}

#[test]
fn embeddings_rejects_invalid_inputs_with_400() {
    let rig = EmbedRig::new();
    let api = rig.council(Arc::new(ByteEmbedFamily::query_and_document()));
    for bad_input in [json!([]), json!(""), json!([1, 2, 3])] {
        let reply = send_json(
            &api,
            "POST",
            "/v1/embeddings",
            Some(json!({"model": EMBED_MODEL, "input": bad_input})),
        );
        assert_bad_request_param(&reply, "input");
    }
}

#[test]
fn embeddings_forwards_to_peer() {
    let f = forward_support::Fixture::new();
    let (api, cluster) = forward_support::council(&f);
    let stub = forward_support::Stub::start(forward_support::Answer::Whole(200, "application/json", "{}".to_owned()));
    forward_support::set_peers(
        &api,
        &cluster,
        vec![forward_support::peer_node(
            forward_support::PEER,
            "host-b:1:127.0.0.1:9",
            stub.http,
            "ready",
            &[forward_support::entry_like_local(&api, "embed-b")],
        )],
    );
    let req = json!({"model": "embed-b", "input": "hello"}).to_string();
    let reply = forward_support::send(&api, "POST", "/v1/embeddings", &req, &[]);
    assert_eq!(reply.status, 200);
    let seen = stub.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].uri, "/v1/embeddings");
    assert_eq!(seen[0].body.as_ref(), req.as_bytes());
}

// =========================================================================
// 4. POST /v1/images/generations & POST /v1/images/edits
// =========================================================================

#[test]
fn images_generations_b64_json_and_url_and_n() {
    let rig = ImageRig::new();
    let api = rig.council();

    // Default `b64_json` with `n: 2`, `size: "512x512"`.
    let b64_reply = send_json(
        &api,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": IMAGE_MODEL,
            "prompt": "a red lantern",
            "size": "512x512",
            "n": 2,
            "seed": 9,
            "steps": 2
        })),
    );
    assert_eq!(b64_reply.status, StatusCode::OK, "{}", b64_reply.text());
    let resp: ImagesResponse = serde_json::from_slice(&b64_reply.body).unwrap();
    assert_eq!(resp.data.len(), 2);
    for item in &resp.data {
        let b64 = item.b64_json.as_deref().expect("b64_json present");
        let bytes = BASE64.decode(b64).unwrap();
        assert!(bytes.starts_with(PNG_MAGIC));
        assert_eq!(read_png_dims(&bytes), (512, 512));
    }

    // `response_format: "url"` returns `/v1/nagaya/objects/blake3:...` whose GET matches the PNG bytes.
    let url_reply = send_json(
        &api,
        "POST",
        "/v1/images/generations",
        Some(json!({
            "model": IMAGE_MODEL,
            "prompt": "a red lantern",
            "size": "512x512",
            "n": 1,
            "response_format": "url",
            "seed": 9,
            "steps": 2
        })),
    );
    assert_eq!(url_reply.status, StatusCode::OK, "{}", url_reply.text());
    let url_resp: ImagesResponse = serde_json::from_slice(&url_reply.body).unwrap();
    assert_eq!(url_resp.data.len(), 1);
    let url = url_resp.data[0].url.as_deref().expect("url present");
    assert!(url.starts_with("/v1/nagaya/objects/blake3:"), "unexpected url: {url}");
    let fetched = send_json(&api, "GET", url, None);
    assert_eq!(fetched.status, StatusCode::OK);
    assert_eq!(fetched.header("content-type"), "image/png");
    assert!(fetched.body.starts_with(PNG_MAGIC));
    assert_eq!(read_png_dims(&fetched.body), (512, 512));
}

#[test]
fn images_edits_json_data_uri_raw_b64_and_blake3_with_optional_mask() {
    let rig = ImageRig::new();
    let api = rig.council();
    let src_png = make_png(512, 512, png::ColorType::Rgb, 40);
    let mask_png = make_png(512, 512, png::ColorType::Grayscale, 255);
    let src_id = put_object(&api, &src_png, "image/png");

    let cases = [
        (
            "data_uri",
            format!("data:image/png;base64,{}", BASE64.encode(&src_png)),
            false,
        ),
        ("raw_b64", BASE64.encode(&src_png), true),
        ("blake3", src_id, true),
    ];
    for (label, image_val, with_mask) in cases {
        let mut body = json!({
            "model": IMAGE_MODEL,
            "prompt": "make it night",
            "image": image_val,
            "size": "512x512",
            "n": 1,
            "steps": 2,
            "seed": 5
        });
        if with_mask {
            body["mask"] = json!(format!("data:image/png;base64,{}", BASE64.encode(&mask_png)));
        }
        let reply = send_json(&api, "POST", "/v1/images/edits", Some(body));
        assert_eq!(reply.status, StatusCode::OK, "{label}: {}", reply.text());
        let resp: ImagesResponse = serde_json::from_slice(&reply.body).unwrap();
        assert_eq!(resp.data.len(), 1);
        let bytes = BASE64.decode(resp.data[0].b64_json.as_deref().unwrap()).unwrap();
        assert_eq!(read_png_dims(&bytes), (512, 512), "{label}");
        let jobs = rig.take_jobs();
        assert_eq!(jobs.len(), 1, "{label}");
        let init = jobs[0].init.as_ref().expect("edit job must carry init image");
        assert_eq!(init.mask.is_some(), with_mask, "{label}");
    }
}

#[test]
fn images_edits_multipart_with_image_and_mask() {
    let rig = ImageRig::new();
    let api = rig.council();
    let src_png = make_png(512, 512, png::ColorType::Rgb, 60);
    let mask_png = make_png(512, 512, png::ColorType::Grayscale, 255);
    let boundary = "nagayaboundary12345";
    let body = build_multipart(
        boundary,
        &[
            ("model", IMAGE_MODEL),
            ("prompt", "add snow"),
            ("size", "512x512"),
            ("n", "1"),
            ("response_format", "b64_json"),
        ],
        &[
            ("image", "src.png", "image/png", &src_png),
            ("mask", "mask.png", "image/png", &mask_png),
        ],
    );
    let ct = format!("multipart/form-data; boundary={boundary}");
    let reply = send_raw(&api, "POST", "/v1/images/edits", body, &[("content-type", &ct)]);
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let resp: ImagesResponse = serde_json::from_slice(&reply.body).unwrap();
    assert_eq!(resp.data.len(), 1);
    let bytes = BASE64.decode(resp.data[0].b64_json.as_deref().unwrap()).unwrap();
    assert_eq!(read_png_dims(&bytes), (512, 512));
    let jobs = rig.take_jobs();
    assert_eq!(jobs.len(), 1);
    let init = jobs[0].init.as_ref().expect("multipart edit job must carry init");
    assert!(init.mask.is_some(), "multipart mask must reach the job");
}

#[test]
fn images_edits_multipart_forwards_to_peer() {
    let f = forward_support::Fixture::new();
    let (api, cluster) = forward_support::council(&f);
    let stub = forward_support::Stub::start(forward_support::Answer::Whole(
        200,
        "application/json",
        json!({"created": 1, "data": [{"b64_json": "AA=="}]}).to_string(),
    ));
    forward_support::set_peers(
        &api,
        &cluster,
        vec![forward_support::peer_node(
            forward_support::PEER,
            "host-b:1:127.0.0.1:9",
            stub.http,
            "ready",
            &[forward_support::entry_like_local(&api, "painter-b")],
        )],
    );
    let src_png = make_png(16, 16, png::ColorType::Rgb, 77);
    let boundary = "nagayamultipartfwd";
    let body = build_multipart(
        boundary,
        &[("model", "painter-b"), ("prompt", "sunset")],
        &[("image", "src.png", "image/png", &src_png)],
    );
    let ct = format!("multipart/form-data; boundary={boundary}");
    let reply = send_raw(&api, "POST", "/v1/images/edits", body.clone(), &[("content-type", &ct)]);
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.text());
    let seen = stub.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].uri, "/v1/images/edits");
    assert_eq!(seen[0].body.as_ref(), body.as_slice());
}

// =========================================================================
// 5. POST /v1/audio/speech
// =========================================================================

#[test]
fn audio_speech_wav_and_pcm_match_and_validate_format_and_speed() {
    let rig = SpeechRig::new();
    let api = rig.council();

    // Default (`wav`) and `speed` omitted.
    let wav_default = send_json(
        &api,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": SPEECH_MODEL,
            "input": "Hello world.",
            "voice": "calm",
            "instructions": "warm tone",
            "seed": 42
        })),
    );
    assert_eq!(wav_default.status, StatusCode::OK, "{}", wav_default.text());
    assert_eq!(wav_default.header("content-type"), "audio/wav");
    assert!(wav_default.body.len() > 44);
    assert_eq!(&wav_default.body[..4], b"RIFF");
    assert_eq!(&wav_default.body[8..12], b"WAVE");

    // Explicit `response_format: "wav"` with `speed: 1.0`.
    let wav_one = send_json(
        &api,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": SPEECH_MODEL,
            "input": "Hello world.",
            "voice": "calm",
            "instructions": "warm tone",
            "response_format": "wav",
            "speed": 1.0,
            "seed": 42
        })),
    );
    assert_eq!(wav_one.status, StatusCode::OK, "{}", wav_one.text());
    assert_eq!(wav_one.body, wav_default.body);

    // `response_format: "pcm"` returns raw 16-bit LE PCM matching WAV bytes after header.
    let pcm = send_json(
        &api,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": SPEECH_MODEL,
            "input": "Hello world.",
            "voice": "calm",
            "instructions": "warm tone",
            "response_format": "pcm",
            "seed": 42
        })),
    );
    assert_eq!(pcm.status, StatusCode::OK, "{}", pcm.text());
    assert_eq!(pcm.header("content-type"), "audio/pcm");
    assert_eq!(pcm.body, wav_default.body[44..]);

    // Unsupported `speed` fails with 400 naming `speed`.
    let bad_speed = send_json(
        &api,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": SPEECH_MODEL,
            "input": "Hello.",
            "voice": "calm",
            "speed": 1.5
        })),
    );
    assert_bad_request_param(&bad_speed, "speed");

    // Unsupported audio formats fail with 400 naming `response_format`.
    for fmt in ["mp3", "opus", "aac", "flac"] {
        let bad_fmt = send_json(
            &api,
            "POST",
            "/v1/audio/speech",
            Some(json!({
                "model": SPEECH_MODEL,
                "input": "Hello.",
                "voice": "calm",
                "response_format": fmt
            })),
        );
        assert_bad_request_param(&bad_fmt, "response_format");
    }
}

#[test]
fn audio_speech_served_speech_out_model() {
    let rig = SpeechOutRig::new();
    let wav = send_json(
        &rig.api,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": "toy",
            "input": "Say hello.",
            "voice": "default",
            "seed": 7
        })),
    );
    assert_eq!(wav.status, StatusCode::OK, "{}", wav.text());
    assert_eq!(wav.header("content-type"), "audio/wav");
    assert!(wav.body.len() > 44);
    assert_eq!(&wav.body[..4], b"RIFF");
    assert_eq!(&wav.body[8..12], b"WAVE");

    let pcm = send_json(
        &rig.api,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": "toy",
            "input": "Say hello.",
            "voice": "default",
            "response_format": "pcm",
            "seed": 7
        })),
    );
    assert_eq!(pcm.status, StatusCode::OK, "{}", pcm.text());
    assert_eq!(pcm.header("content-type"), "audio/pcm");
    assert_eq!(pcm.body, wav.body[44..]);
}
