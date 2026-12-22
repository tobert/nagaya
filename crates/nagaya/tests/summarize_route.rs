//! Integration tests for `POST /nagaya/v1/analysis/summarize` (spec 11.20).
//!
//! Covers single-pass `brief`/`bullets`, `keep_record` retention, `shape: "sections"` via in-memory `describe`
//! specs and non-`describe` fallback, `loop: true` resolution (`{6, 10, 2}`) and refusal, UTF-8 text objects,
//! context-record inputs, invalid UTF-8 / missing object / missing context errors, hierarchical Map-Reduce on a
//! small-context model, `audio_out: true` spoken briefings (including combined with `loop: true`), peer + object
//! forwarding (`spec 11.1a`), and multi-window WAV summarization on real `Lfm3Family` (skipped when
//! `LFM3_OMNI_MODEL_DIR` is unset unless `NAGAYA_REQUIRE_MODELS=1`).

mod peer_support;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use gogi_proto::context::{Context, Tool};
use nagaya::admission::{Factory, GroupDevice, OpenError, PlanError, Registry};
use nagaya::council::speech_out::SpeechOut;
use nagaya::council::{Clock, Service, ServiceConfig};
use nagaya::http::{Council, Served, router};
use nagaya::lfm3::StoreObjects;
use nagaya::process::{Process, Start};
use nagaya_abi::fake::FakeAlways;
use nagaya_abi::{
    Capability, Coverage, Engine, FrameDraw, FrameOut, Identity, Inputs, LayerLoop, LayerLoopLimit, Limits,
    OutputsWanted, Parts, PassError, PassErrorKind, PassOut, Seal, Segment, SegmentInputs, SlotId, Slots, SpeechFrames,
    State,
};
use nagaya_council::family::{Advance, DecisionInput, Family, FamilyError, ReadPlan, WriteStep, Written};
use nagaya_family_lfm3::Lfm3Family;
use nagaya_family_toy::ToyFamily;
use nagaya_store::ContentId;
use nagaya_store::objects::ObjectStore;
use peer_support::{ENGINE, Has, Node, inventory, object, profile_with_copies};
use serde_json::{Value, json};
use tower::ServiceExt;

const AUDIO_START: u32 = b'{' as u32;
const MIXED_START: u32 = b'}' as u32;
const TEXT_END: u32 = b'|' as u32;
const AUDIO_OUT: u32 = b'~' as u32;
const END_CODE: u32 = 2016;
const CODEBOOKS: usize = 12;

fn speech() -> SpeechOut {
    SpeechOut {
        audio_start: AUDIO_START,
        mixed_start: MIXED_START,
        text_end: TEXT_END,
        audio_out: AUDIO_OUT,
        n_text: 6,
        n_audio: 12,
    }
}

fn id_of(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

fn put_object(store: &Arc<Mutex<ObjectStore>>, bytes: &[u8], mime: &str) -> String {
    let id = id_of(bytes);
    let content = ContentId::from_hex(id.trim_start_matches("blake3:")).unwrap();
    let mut store = store.lock().unwrap();
    let staged = store.staging_path();
    std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
    std::fs::write(&staged, bytes).unwrap();
    store.commit(&content, mime, &staged, bytes.len() as u64, 0).unwrap();
    id
}

fn make_wav_16k_mono(seconds: f64) -> Vec<u8> {
    let sample_rate = 16_000u32;
    let total = (seconds * f64::from(sample_rate)).round() as usize;
    let data_bytes = (total * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total {
        let s = ((i as f64 * 440.0 * 2.0 * std::f64::consts::PI / f64::from(sample_rate)).sin() * 8000.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

async fn send_json(app: &axum::Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(path);
    let body = match body {
        Some(value) => {
            builder = builder.header("content-type", "application/json");
            Body::from(value.to_string())
        }
        None => Body::empty(),
    };
    let response = app.clone().oneshot(builder.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 4 << 20).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }));
    (status, json)
}

async fn send_raw(app: &axum::Router, method: &str, path: &str) -> (StatusCode, Vec<u8>, Option<String>) {
    let response = app
        .clone()
        .oneshot(Request::builder().method(method).uri(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let mime = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = axum::body::to_bytes(response.into_body(), 4 << 20).await.unwrap();
    (status, bytes.to_vec(), mime)
}

#[derive(Default)]
struct Recorded {
    loops: Vec<Option<LayerLoop>>,
    segments: Vec<Segment>,
    frame_calls: usize,
}

type SharedRec = Arc<Mutex<Recorded>>;

struct FakeOmni {
    inner: FakeAlways,
    rec: SharedRec,
    loop24: bool,
    speaking: bool,
    tokens_and_rows: bool,
    cite_oracle: bool,
    audio_delay_ms: u64,
    max_speech_frames: usize,
    slot_tokens: HashMap<SlotId, Vec<u32>>,
    codec_frames: HashMap<SlotId, usize>,
}

impl FakeOmni {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rec: SharedRec,
        loop24: bool,
        speaking: bool,
        tokens_and_rows: bool,
        cite_oracle: bool,
        audio_delay_ms: u64,
        max_speech_frames: usize,
        slots: u32,
        vocab: usize,
    ) -> Self {
        let slot_limits = vec![nagaya_abi::SlotLimit {
            bytes: 65_536,
            count: slots,
            tokens: 4096,
        }];
        let inner = FakeAlways::with_slots(slot_limits).with_vocab(vocab);
        Self {
            inner,
            rec,
            loop24,
            speaking,
            tokens_and_rows,
            cite_oracle,
            audio_delay_ms,
            max_speech_frames,
            slot_tokens: HashMap::new(),
            codec_frames: HashMap::new(),
        }
    }

    fn cite_override(&self, slot: SlotId, position: u64) -> Option<(f32, f32)> {
        let history = self.slot_tokens.get(&slot)?;
        let len = (position as usize + 1).min(history.len());
        let bytes: Vec<u8> = history[..len].iter().map(|&t| (t & 0xff) as u8).collect();
        let text = String::from_utf8_lossy(&bytes);
        let (source_text, question_text) = text.split_once("Evaluation task")?;
        if source_text.contains("(empty)") {
            return Some((0.0, 4.0));
        }
        if question_text.contains("Point one") && source_text.contains("alpha_pad") {
            return Some((8.0, 0.0));
        }
        if question_text.contains("00:00-00:10 intro") {
            if source_text.contains("beta_strong") {
                return Some((12.0, 0.0));
            }
            if source_text.contains("alpha_pad") {
                return Some((5.0, 0.0));
            }
        }
        Some((0.0, 6.0))
    }
}

impl Engine for FakeOmni {
    fn identity(&self) -> Identity {
        self.inner.identity()
    }

    fn limits(&self) -> Limits {
        let mut limits = self.inner.limits();
        if self.loop24 {
            if !limits.capabilities.contains(&Capability::LayerLoops) {
                limits.capabilities.push(Capability::LayerLoops);
            }
            limits.layer_loops = Some(LayerLoopLimit {
                layers: 24,
                bounds: vec![2, 6, 10, 14, 18, 22],
                count: 4,
                extra_runs: 8,
            });
        }
        if self.speaking && !limits.capabilities.contains(&Capability::SpeechFrames) {
            limits.capabilities.push(Capability::SpeechFrames);
        }
        if self.tokens_and_rows {
            limits.inputs = Inputs::TokensAndRows;
        }
        limits
    }

    fn pass(&mut self, segments: &[Segment], taps: &[nagaya_abi::Tap]) -> Result<PassOut, PassError> {
        let mut stripped = Vec::with_capacity(segments.len());
        let mut overrides = Vec::new();
        {
            let mut rec = self.rec.lock().unwrap();
            for s in segments {
                rec.loops.push(s.layer_loop);
                rec.segments.push(s.clone());
                let mut copy = s.clone();
                copy.layer_loop = None;
                let fed_tokens: &[u32] = match &copy.inputs {
                    SegmentInputs::Tokens(tokens) => tokens,
                    SegmentInputs::TokensAndRows { tokens, .. } => tokens,
                    SegmentInputs::Rows(_) => &[],
                };
                if self.cite_oracle {
                    let State::Slot(slot) = copy.state;
                    let history = self.slot_tokens.entry(slot).or_default();
                    if let Some(&first_pos) = copy.positions.first() {
                        history.truncate(first_pos as usize);
                    }
                    history.extend_from_slice(fed_tokens);
                    for &row in &copy.outputs.logit_rows {
                        overrides.push(self.cite_override(slot, row));
                    }
                }
                if let SegmentInputs::TokensAndRows { tokens, .. } = &copy.inputs {
                    copy.inputs = SegmentInputs::Tokens(tokens.clone());
                }
                stripped.push(copy);
            }
        }
        let mut out = self.inner.pass(&stripped, taps)?;
        if self.cite_oracle {
            let yes_id = gogi_toy::read::option_letter(0) as usize;
            let no_id = gogi_toy::read::option_letter(1) as usize;
            for (output, maybe_pair) in out.outputs.iter_mut().filter(|o| o.name == "logits").zip(overrides) {
                if let Some((yes_logit, no_logit)) = maybe_pair {
                    let y = yes_id * 4;
                    let n = no_id * 4;
                    if y + 4 <= output.bytes.len() && n + 4 <= output.bytes.len() {
                        output.bytes[y..y + 4].copy_from_slice(&yes_logit.to_le_bytes());
                        output.bytes[n..n + 4].copy_from_slice(&no_logit.to_le_bytes());
                    }
                }
            }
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
        self.speaking.then_some(self)
    }
}

impl SpeechFrames for FakeOmni {
    fn codebooks(&self) -> u32 {
        CODEBOOKS as u32
    }

    fn frame(&mut self, slot: SlotId, draw: &FrameDraw<'_>, logits: bool) -> Result<FrameOut, PassError> {
        self.rec.lock().unwrap().frame_calls += 1;
        if self.audio_delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.audio_delay_ms));
        }
        let end = draw.frame >= self.max_speech_frames as u64;
        let codes = if end {
            vec![END_CODE; CODEBOOKS]
        } else {
            vec![(draw.frame as u32 + 1) % END_CODE; CODEBOOKS]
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
        let out = self.inner.pass(std::slice::from_ref(&segment), &[])?;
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
        if codes.iter().any(|c| *c >= END_CODE) {
            return Err(PassError {
                kind: PassErrorKind::Refused,
                message: "end frame".to_owned(),
            });
        }
        let f = self.codec_frames.entry(slot).or_default();
        let count = if *f == 0 { 1440 } else { 1920 };
        *f += 1;
        Ok(vec![0.1; count])
    }

    fn codec_clear(&mut self, slot: SlotId) -> Vec<f32> {
        match self.codec_frames.insert(slot, 0) {
            Some(n) if n > 0 => vec![0.0; 480],
            _ => Vec::new(),
        }
    }
}

struct FakeOmniFactory {
    rec: SharedRec,
    loop24: bool,
    speaking: bool,
    tokens_and_rows: bool,
    cite_oracle: bool,
    audio_delay_ms: u64,
    max_speech_frames: usize,
    slots: u32,
    vocab: usize,
}

impl Factory for FakeOmniFactory {
    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(FakeOmni::new(
            Arc::clone(&self.rec),
            self.loop24,
            self.speaking,
            self.tokens_and_rows,
            self.cite_oracle,
            self.audio_delay_ms,
            self.max_speech_frames,
            self.slots,
            self.vocab,
        )
        .limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(FakeOmni::new(
            Arc::clone(&self.rec),
            self.loop24,
            self.speaking,
            self.tokens_and_rows,
            self.cite_oracle,
            self.audio_delay_ms,
            self.max_speech_frames,
            self.slots,
            self.vocab,
        )))
    }
}

/// Toy family extended with 4-question `describe` writing support.
struct DescribingToy {
    toy: ToyFamily,
    answers: [&'static str; 4],
    seen_cases: Arc<Mutex<Vec<String>>>,
}

impl DescribingToy {
    fn new(answers: [&'static str; 4]) -> Self {
        Self {
            toy: ToyFamily::new(),
            answers,
            seen_cases: Arc::default(),
        }
    }
}

struct FourSectionPlan {
    inner: Box<dyn ReadPlan>,
    wrote: usize,
    answers: [&'static str; 4],
}

impl ReadPlan for FourSectionPlan {
    fn prefix(&self) -> &[u32] {
        self.inner.prefix()
    }

    fn control_text(&self) -> &[nagaya_council::family::ControlHit] {
        self.inner.control_text()
    }

    fn write(&mut self) -> Result<Option<WriteStep>, FamilyError> {
        if self.wrote < 4 {
            let feed = ToyFamily::new().tokenize(&format!("q{}", self.wrote))?;
            Ok(Some(WriteStep {
                question: self.wrote,
                feed,
                max_tokens: 4,
                stop: Vec::new(),
                never: Vec::new(),
            }))
        } else {
            Ok(None)
        }
    }

    fn wrote(&mut self, _tokens: &[u32]) -> Result<Written, FamilyError> {
        let text = self.answers[self.wrote].to_owned();
        self.wrote += 1;
        Ok(Written {
            text,
            close: ToyFamily::new().tokenize(".")?,
        })
    }

    fn advance(&mut self, last: Option<&[f64]>) -> Result<Advance, FamilyError> {
        self.inner.advance(last)
    }

    fn room(&self) -> usize {
        64
    }
}

impl Family for DescribingToy {
    fn render(
        &self,
        context: &Context,
        generation_prompt: bool,
    ) -> Result<nagaya_council::family::Rendering, FamilyError> {
        self.toy.render(context, generation_prompt)
    }

    fn decision_read(&self, input: &DecisionInput<'_>) -> Result<Box<dyn ReadPlan>, FamilyError> {
        let has_text = input
            .spec
            .questions
            .iter()
            .any(|q| matches!(q.kind, gogi_proto::spec::QuestionKind::Text { .. }));
        if !has_text {
            return self.toy.decision_read(input);
        }
        self.seen_cases.lock().unwrap().push(input.case.to_owned());
        Ok(Box::new(FourSectionPlan {
            inner: self.toy.decision_read(input)?,
            wrote: 0,
            answers: self.answers,
        }))
    }

    fn describes(&self) -> bool {
        true
    }

    fn raw_read(
        &self,
        letters: &[String],
        suffixes: &[String],
    ) -> Result<nagaya_council::family::RawRead, FamilyError> {
        self.toy.raw_read(letters, suffixes)
    }

    fn reply_parser(
        &self,
        start: nagaya_council::family::ReplyStart,
        tools: &[Tool],
    ) -> Result<Box<dyn nagaya_council::family::ReplyParser>, FamilyError> {
        self.toy.reply_parser(start, tools)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.toy.tokenize(text)
    }

    fn tokenize_special(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.toy.tokenize_special(text)
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, FamilyError> {
        self.toy.detokenize(tokens)
    }

    fn pieces(&self, tokens: &[u32]) -> Result<Vec<String>, FamilyError> {
        self.toy.pieces(tokens)
    }

    fn template_id(&self) -> &str {
        self.toy.template_id()
    }

    fn vocab_size(&self) -> usize {
        self.toy.vocab_size()
    }

    fn thinks(&self) -> bool {
        false
    }
}

struct AppRig {
    app: axum::Router,
    council: Arc<Council>,
    store: Arc<Mutex<ObjectStore>>,
    rec: SharedRec,
    _process: Process,
    _dir: tempfile::TempDir,
}

fn start_rig(
    family: Arc<dyn Family>,
    loop24: bool,
    speaking: bool,
    tokens_and_rows: bool,
    context_tokens: usize,
    describes: bool,
    slots: u32,
) -> AppRig {
    start_rig_inner(
        family,
        loop24,
        speaking,
        tokens_and_rows,
        false,
        context_tokens,
        describes,
        slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn start_rig_inner(
    family: Arc<dyn Family>,
    loop24: bool,
    speaking: bool,
    tokens_and_rows: bool,
    cite_oracle: bool,
    context_tokens: usize,
    describes: bool,
    slots: u32,
) -> AppRig {
    start_rig_with_delay(
        family,
        loop24,
        speaking,
        tokens_and_rows,
        cite_oracle,
        0,
        context_tokens,
        describes,
        slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn start_rig_with_delay(
    family: Arc<dyn Family>,
    loop24: bool,
    speaking: bool,
    tokens_and_rows: bool,
    cite_oracle: bool,
    audio_delay_ms: u64,
    context_tokens: usize,
    describes: bool,
    slots: u32,
) -> AppRig {
    start_rig_with_speech(
        family,
        loop24,
        speaking,
        tokens_and_rows,
        cite_oracle,
        audio_delay_ms,
        2,
        context_tokens,
        describes,
        slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn start_rig_with_speech(
    family: Arc<dyn Family>,
    loop24: bool,
    speaking: bool,
    tokens_and_rows: bool,
    cite_oracle: bool,
    audio_delay_ms: u64,
    max_speech_frames: usize,
    context_tokens: usize,
    describes: bool,
    slots: u32,
) -> AppRig {
    let rec: SharedRec = Arc::default();
    let dir = tempfile::tempdir().unwrap();
    let mut registry = Registry::new();
    registry.register(
        "term",
        Box::new(FakeOmniFactory {
            rec: Arc::clone(&rec),
            loop24,
            speaking,
            tokens_and_rows,
            cite_oracle,
            audio_delay_ms,
            max_speech_frames,
            slots,
            vocab: gogi_toy::VOCAB,
        }),
    );
    let profile = profile_with_copies(1 << 20, 1 << 24, None, 0);
    let mut process = Start::new(profile, registry, inventory())
        .store(dir.path())
        .heartbeat(Duration::from_millis(10))
        .timeout(Duration::from_secs(10))
        .start()
        .unwrap();
    process.wait_opens(Duration::from_secs(10)).unwrap();

    let store = Arc::new(Mutex::new(
        ObjectStore::open(&dir.path().join("objects"), 1 << 26).unwrap(),
    ));
    let mut config = ServiceConfig::new("lfm3-test", ENGINE);
    config.context_tokens = context_tokens;
    config.decision_context_tokens = context_tokens;
    if describes {
        config.spec_rules.describe = true;
        config.spec_rules.text_tokens = 256;
    }
    if speaking {
        config.speech = Some(speech());
    }
    let clock: Clock = Arc::new(|| 1_000_000);
    let service = Service::attach_with_clock(process.ports(), family, dir.path(), config, clock)
        .unwrap()
        .with_objects(Arc::clone(&store));
    let council = Arc::new(
        Council::new(
            vec![Served {
                service,
                aliases: Vec::new(),
                device: None,
            }],
            None,
        )
        .unwrap()
        .with_object_store(Arc::clone(&store)),
    );
    AppRig {
        app: router(Arc::clone(&council)),
        council,
        store,
        rec,
        _process: process,
        _dir: dir,
    }
}

#[tokio::test]
async fn single_pass_brief_bullets_determinism_and_keep_record() {
    let rig = start_rig(Arc::new(ToyFamily::new()), false, false, false, 4096, false, 4);

    let (st1, b1) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "hello world"}],
            "shape": "brief",
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st1, StatusCode::OK, "{b1}");
    assert_eq!(b1["shape"], "brief");
    assert!(
        b1.get("record_id").is_none(),
        "record_id omitted when keep_record=false: {b1}"
    );
    assert!(b1.get("sections").is_none());
    assert!(b1.get("audio").is_none());
    assert_eq!(b1["usage"]["chunks"], 1);
    assert!(b1["rendition_id"].as_str().unwrap().starts_with("blake3:"));

    let (st2, b2) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "hello world"}],
            "shape": "brief",
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(b1["rendition_id"], b2["rendition_id"]);
    assert_eq!(b1["summary"], b2["summary"]);

    // Verify keep_record: true writes a retrievable context record.
    let (st3, b3) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "hello world"}],
            "shape": "bullets",
            "keep_record": true
        })),
    )
    .await;
    assert_eq!(st3, StatusCode::OK, "{b3}");
    let record_id = b3["record_id"]
        .as_str()
        .expect("record_id present when keep_record=true");
    let (st_get, rec_body) = send_json(&rig.app, "GET", &format!("/council/v2/contexts/{record_id}"), None).await;
    assert_eq!(st_get, StatusCode::OK, "{rec_body}");
}

#[tokio::test]
async fn sections_uses_describe_without_persisting_specs_and_falls_back_when_absent() {
    let seen_cases: Arc<Mutex<Vec<String>>> = Arc::default();
    let family = DescribingToy {
        toy: ToyFamily::new(),
        answers: [
            "## Overview\nBrief overview text.",
            "### Key Points\n- Point one",
            "## Timeline:\n00:00-00:10 intro",
            "#### Open Questions\nNone open.",
        ],
        seen_cases: Arc::clone(&seen_cases),
    };
    let rig = start_rig(Arc::new(family), true, false, false, 4096, true, 4);
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "arrangement notes"}],
            "shape": "sections",
            "loop": true,
            "keep_record": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(body["sections"]["overview"], "Brief overview text.");
    assert_eq!(body["sections"]["key_points"], "- Point one");
    assert_eq!(body["sections"]["timeline"], "00:00-00:10 intro");
    assert_eq!(body["sections"]["open_questions"], "None open.");
    let summary = body["summary"].as_str().unwrap();
    assert!(summary.contains("## Overview\nBrief overview text."), "{summary}");
    assert!(!summary.contains("## Overview\n## Overview"), "{summary}");
    let cases = seen_cases.lock().unwrap().clone();
    assert_eq!(cases.len(), 1, "{cases:?}");
    assert!(
        !cases[0].contains("## Overview"),
        "describe case must not ask the model to repeat headings: {}",
        cases[0]
    );
    let record_id = body["record_id"].as_str().expect("record_id present");
    let (st_rec, rec_body) = send_json(&rig.app, "GET", &format!("/council/v2/contexts/{record_id}"), None).await;
    assert_eq!(st_rec, StatusCode::OK, "{rec_body}");
    assert_eq!(
        rec_body["context"]["loop"],
        json!({"start": 6, "end": 10, "count": 2}),
        "stored sections record must preserve resolved loop: {rec_body}"
    );
    let (st_specs, specs_body) = send_json(&rig.app, "GET", "/council/v2/specs", None).await;
    assert_eq!(st_specs, StatusCode::OK);
    assert_eq!(
        specs_body["specs"].as_array().unwrap().len(),
        0,
        "in-memory describe spec must not persist"
    );

    // Non-describe family still handles shape: "sections" via generation fallback.
    let plain = start_rig(Arc::new(ToyFamily::new()), false, false, false, 4096, false, 4);
    let (st_plain, body_plain) = send_json(
        &plain.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "arrangement notes"}],
            "shape": "sections"
        })),
    )
    .await;
    assert_eq!(st_plain, StatusCode::OK, "{body_plain}");
    assert!(body_plain["sections"].is_object());
}

#[tokio::test]
async fn loop_true_resolves_to_6_10_2_and_refuses_when_unsupported() {
    let rig = start_rig(Arc::new(ToyFamily::new()), true, false, false, 4096, false, 4);
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "loop check"}],
            "loop": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let loops = rig.rec.lock().unwrap().loops.clone();
    assert!(!loops.is_empty());
    let expected = Some(LayerLoop {
        start: 6,
        end: 10,
        count: 2,
    });
    assert!(
        loops.iter().all(|l| *l == expected),
        "expected every segment to carry loop {{6, 10, 2}}, got {loops:?}"
    );

    let no_loop = start_rig(Arc::new(ToyFamily::new()), false, false, false, 4096, false, 4);
    let (st_err, err_body) = send_json(
        &no_loop.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "loop check"}],
            "loop": true
        })),
    )
    .await;
    assert_eq!(st_err, StatusCode::BAD_REQUEST, "{err_body}");
    assert_eq!(err_body["error"]["param"], "loop");
}

#[tokio::test]
async fn text_objects_context_records_and_error_reporting() {
    let rig = start_rig(Arc::new(ToyFamily::new()), false, false, false, 4096, false, 4);
    let txt_id = put_object(&rig.store, b"plain note", "text/plain");
    let md_id = put_object(&rig.store, b"# Heading\nbody", "text/markdown");
    let json_id = put_object(&rig.store, br#"{"bpm":124}"#, "application/json");
    let bad_utf8_id = put_object(&rig.store, &[0x61, 0xff, 0x62], "text/plain");
    let missing_id = id_of(b"never uploaded");

    let (st_ctx, ctx_body) = send_json(
        &rig.app,
        "POST",
        "/council/v2/contexts",
        Some(json!({
            "model": "lfm3-test",
            "context": {
                "thinking": false,
                "messages": [{"role": "user", "content": "prior chat"}]
            }
        })),
    )
    .await;
    assert_eq!(st_ctx, StatusCode::OK, "{ctx_body}");
    let held_ctx_id = ctx_body["context"].as_str().unwrap().to_owned();

    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [
                {"type": "object", "id": txt_id, "mime": "text/plain", "label": "note"},
                {"type": "object", "id": md_id, "mime": "text/markdown"},
                {"type": "object", "id": json_id, "mime": "application/json"},
                {"type": "context", "id": held_ctx_id.to_string()}
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");

    let (st_utf8, b_utf8) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [
                {"type": "text", "text": "ok"},
                {"type": "object", "id": bad_utf8_id, "mime": "text/plain"}
            ]
        })),
    )
    .await;
    assert_eq!(st_utf8, StatusCode::BAD_REQUEST, "{b_utf8}");
    assert_eq!(b_utf8["error"]["param"], "inputs[1]");

    let (st_miss_obj, b_miss_obj) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "object", "id": missing_id, "mime": "text/plain"}]
        })),
    )
    .await;
    assert_eq!(st_miss_obj, StatusCode::NOT_FOUND, "{b_miss_obj}");
    assert_eq!(b_miss_obj["error"]["param"], "inputs[0]");

    let (st_miss_ctx, b_miss_ctx) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "context", "id": missing_id}]
        })),
    )
    .await;
    assert_eq!(st_miss_ctx, StatusCode::NOT_FOUND, "{b_miss_ctx}");
    assert_eq!(b_miss_ctx["error"]["param"], "inputs[0]");

    // Context record referencing a readable text/plain object that is missing from ObjectStore must fail fast (404).
    let service = &rig.council.text_model("lfm3-test").unwrap().service;
    let missing_ctx: Context = serde_json::from_value(json!({
        "thinking": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "see note:"},
                {"type": "object", "id": missing_id, "mime": "text/plain"}
            ]
        }]
    }))
    .unwrap();
    let missing_ctx_id = service.hold_record(&missing_ctx).unwrap();
    let (st_evicted, b_evicted) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "context", "id": missing_ctx_id.to_string()}]
        })),
    )
    .await;
    assert_eq!(st_evicted, StatusCode::NOT_FOUND, "{b_evicted}");
    assert_eq!(b_evicted["error"]["param"], "inputs[0]");

    // Context record referencing an invalid UTF-8 text/plain object must fail fast (400 naming inputs[0]).
    let bad_utf8_ctx: Context = serde_json::from_value(json!({
        "thinking": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "bad note:"},
                {"type": "object", "id": bad_utf8_id, "mime": "text/plain"}
            ]
        }]
    }))
    .unwrap();
    let bad_utf8_ctx_id = service.hold_record(&bad_utf8_ctx).unwrap();
    let (st_bad_ctx, b_bad_ctx) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "context", "id": bad_utf8_ctx_id.to_string()}]
        })),
    )
    .await;
    assert_eq!(st_bad_ctx, StatusCode::BAD_REQUEST, "{b_bad_ctx}");
    assert_eq!(b_bad_ctx["error"]["param"], "inputs[0]");

    // Context record referencing an unreadable object MIME on a text-only model still formats deterministically.
    let pdf_ctx: Context = serde_json::from_value(json!({
        "thinking": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "see doc:"},
                {"type": "object", "id": missing_id, "mime": "application/pdf"}
            ]
        }]
    }))
    .unwrap();
    let pdf_ctx_id = service.hold_record(&pdf_ctx).unwrap();
    let (st_pdf, b_pdf) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "context", "id": pdf_ctx_id.to_string()}]
        })),
    )
    .await;
    assert_eq!(st_pdf, StatusCode::OK, "{b_pdf}");
}

#[tokio::test]
async fn map_reduce_chunks_oversized_text_without_keeping_records() {
    let rig = start_rig(Arc::new(ToyFamily::new()), false, false, false, 512, false, 4);
    let para = "alpha beta gamma delta epsilon zeta eta theta iota kappa.\n\n";
    let long_text = para.repeat(12);
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": long_text}],
            "shape": "brief",
            "max_tokens": 16,
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(
        body["usage"]["chunks"].as_u64().unwrap() >= 2,
        "expected map-reduce with >=2 chunks: {body}"
    );
    assert!(body.get("record_id").is_none());
}

#[tokio::test]
async fn audio_out_seals_wav_even_with_loop_true_and_refuses_text_only_model() {
    let rig = start_rig(Arc::new(ToyFamily::new()), true, true, false, 4096, false, 4);
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "voice briefing"}],
            "loop": true,
            "audio_out": true,
            "max_tokens": 16
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let audio_id = body["audio"]["id"].as_str().expect("audio.id present");
    assert_eq!(body["audio"]["mime"], "audio/wav");
    assert!(body["audio"]["duration_s"].as_f64().unwrap() > 0.0);
    let (st_obj, wav_bytes, mime) = send_raw(&rig.app, "GET", &format!("/council/v2/objects/{audio_id}")).await;
    assert_eq!(st_obj, StatusCode::OK);
    assert_eq!(mime.as_deref(), Some("audio/wav"));
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    let text_only = start_rig(Arc::new(ToyFamily::new()), false, false, false, 4096, false, 4);
    let (st_err, err_body) = send_json(
        &text_only.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "no audio"}],
            "audio_out": true
        })),
    )
    .await;
    assert_eq!(st_err, StatusCode::BAD_REQUEST, "{err_body}");
    assert_eq!(err_body["error"]["param"], "audio_out");

    // Speech-phase timeout: text completes, speech frame runs and exceeds deadline -> 504 with no sealed WAV.
    let slow_rig = start_rig_with_delay(
        Arc::new(ToyFamily::new()),
        true,
        true,
        false,
        false,
        250,
        4096,
        false,
        4,
    );
    let (st_to, b_to) = send_json(
        &slow_rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "voice briefing"}],
            "audio_out": true,
            "max_tokens": 16,
            "timeout_ms": 120
        })),
    )
    .await;
    assert_eq!(st_to, StatusCode::GATEWAY_TIMEOUT, "{b_to}");
    assert!(
        slow_rig.rec.lock().unwrap().frame_calls >= 1,
        "timeout test must actually reach speech frame synthesis"
    );
    assert_eq!(
        walk_files(&slow_rig._dir.path().join("objects")),
        0,
        "timed-out audio_out must seal no WAV file"
    );
}

#[test]
fn peer_forwarding_carries_summarize_input_objects_before_forwarding() {
    let a = Node::start("host-a", Has::Both);
    let b = Node::start("host-b", Has::Both);
    let c = Node::start("host-c", Has::Objects);
    a.see(vec![b.as_peer_serving("toy-b"), c.as_peer()]);
    b.see(vec![a.as_peer(), c.as_peer()]);
    c.see(vec![a.as_peer(), b.as_peer()]);

    let bytes_a = b"summary input stored on host-a";
    let bytes_c = b"summary input stored on host-c";
    let (path_a, id_a) = object(bytes_a);
    let (path_c, id_c) = object(bytes_c);
    assert_eq!(
        a.send("PUT", &path_a, bytes_a, &[("content-type", "text/plain")])
            .status,
        201
    );
    assert_eq!(
        c.send("PUT", &path_c, bytes_c, &[("content-type", "text/plain")])
            .status,
        201
    );
    assert_eq!(
        b.send("HEAD", &path_a, &[], &[("nagaya-forwarded", "test")]).status,
        404
    );
    assert_eq!(
        b.send("HEAD", &path_c, &[], &[("nagaya-forwarded", "test")]).status,
        404
    );

    let req = json!({
        "model": "toy-b",
        "inputs": [
            {"type": "object", "id": id_a, "mime": "text/plain"},
            {"type": "object", "id": id_c, "mime": "text/plain"}
        ]
    });
    let reply = a.send(
        "POST",
        "/nagaya/v1/analysis/summarize",
        req.to_string().as_bytes(),
        &[("content-type", "application/json")],
    );
    assert_eq!(reply.status, 503, "{}", reply.text());
    assert!(reply.text().contains("does not forward again"), "{}", reply.text());
    assert_eq!(
        b.send("HEAD", &path_a, &[], &[("nagaya-forwarded", "test")]).status,
        200
    );
    assert_eq!(
        b.send("HEAD", &path_c, &[], &[("nagaya-forwarded", "test")]).status,
        200
    );
}

#[tokio::test]
async fn real_lfm3_family_multi_window_wav_writes_no_temp_objects() {
    let dir = match std::env::var_os("LFM3_OMNI_MODEL_DIR") {
        Some(dir) => PathBuf::from(dir),
        None if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") => {
            panic!("LFM3_OMNI_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS=1");
        }
        None => {
            eprintln!("skipped: LFM3_OMNI_MODEL_DIR is not set");
            return;
        }
    };
    let rec: SharedRec = Arc::default();
    let temp = tempfile::tempdir().unwrap();
    let store = Arc::new(Mutex::new(
        ObjectStore::open(&temp.path().join("objects"), 1 << 26).unwrap(),
    ));
    let family = Arc::new(
        Lfm3Family::from_dir(&dir)
            .unwrap()
            .with_objects(Arc::new(StoreObjects::new(Arc::clone(&store)))),
    );
    let vocab = family.vocab_size();
    let mut registry = Registry::new();
    registry.register(
        "term",
        Box::new(FakeOmniFactory {
            rec: Arc::clone(&rec),
            loop24: true,
            speaking: true,
            tokens_and_rows: true,
            cite_oracle: false,
            audio_delay_ms: 0,
            max_speech_frames: 2,
            slots: 4,
            vocab,
        }),
    );
    let profile = profile_with_copies(1 << 26, 1 << 26, None, 0);
    let mut process = Start::new(profile, registry, inventory())
        .store(temp.path())
        .heartbeat(Duration::from_millis(10))
        .timeout(Duration::from_secs(10))
        .start()
        .unwrap();
    process.wait_opens(Duration::from_secs(10)).unwrap();

    let mut config = ServiceConfig::new("lfm3-omni", ENGINE);
    config.context_tokens = 4096;
    config.decision_context_tokens = 4096;
    let service = Service::attach_with_clock(process.ports(), family, temp.path(), config, Arc::new(|| 1_000_000))
        .unwrap()
        .with_objects(Arc::clone(&store));
    let council = Arc::new(
        Council::new(
            vec![Served {
                service,
                aliases: Vec::new(),
                device: None,
            }],
            None,
        )
        .unwrap()
        .with_object_store(Arc::clone(&store)),
    );
    let app = router(council);

    let wav = make_wav_16k_mono(15.0);
    let wav_id = put_object(&store, &wav, "audio/wav");

    let (st, body) = send_json(
        &app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-omni",
            "inputs": [{"type": "object", "id": wav_id, "mime": "audio/wav", "label": "mix"}],
            "shape": "brief",
            "max_tokens": 8,
            "window_s": 6.0,
            "beats": [4.5, 9.5, 14.0]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(body["usage"]["windows"], 3, "{body}");
    let audio_spans: usize = rec
        .lock()
        .unwrap()
        .segments
        .iter()
        .filter(|s| matches!(s.inputs, SegmentInputs::TokensAndRows { .. }))
        .count();
    assert!(
        audio_spans >= 3,
        "expected at least 3 audio span segments, got {audio_spans}"
    );
    // Also verify cite: true works on real Lfm3Family across the 3 ephemeral WAV windows.
    let (st_cite, cite_body) = send_json(
        &app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-omni",
            "inputs": [{"type": "object", "id": wav_id, "mime": "audio/wav", "label": "mix"}],
            "shape": "brief",
            "max_tokens": 8,
            "window_s": 6.0,
            "beats": [4.5, 9.5, 14.0],
            "cite": true
        })),
    )
    .await;
    assert_eq!(st_cite, StatusCode::OK, "{cite_body}");
    assert!(cite_body["claims"].is_array(), "{cite_body}");
    assert!(cite_body.get("record_id").is_none(), "{cite_body}");
    for claim in cite_body["claims"].as_array().unwrap() {
        for src in claim["sources"].as_array().unwrap() {
            assert_eq!(src["input"], 0, "{cite_body}");
            assert!(src["start_s"].is_number() && src["end_s"].is_number(), "{cite_body}");
            assert!(src["score"].as_f64().unwrap() >= 0.05, "{cite_body}");
        }
    }
    // Verify keep_record: true on a multi-window WAV sanitizes ephemeral ids out of the saved record.
    let (st_mw_rec, mw_rec_body) = send_json(
        &app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-omni",
            "inputs": [{"type": "object", "id": wav_id, "mime": "audio/wav", "label": "mix"}],
            "shape": "brief",
            "max_tokens": 8,
            "window_s": 6.0,
            "beats": [4.5, 9.5, 14.0],
            "keep_record": true
        })),
    )
    .await;
    assert_eq!(st_mw_rec, StatusCode::OK, "{mw_rec_body}");
    let mw_record_id = mw_rec_body["record_id"].as_str().expect("record_id present");
    let (st_mw_get, mw_get_body) = send_json(&app, "GET", &format!("/council/v2/contexts/{mw_record_id}"), None).await;
    assert_eq!(st_mw_get, StatusCode::OK, "{mw_get_body}");
    let mw_text = mw_get_body["context"].to_string();
    assert!(
        mw_text.contains("[windowed audio/wav"),
        "expected sanitized placeholder: {mw_text}"
    );
    assert!(
        !mw_text.contains(r#""type":"object""#),
        "no dangling ephemeral object parts allowed: {mw_text}"
    );

    // Verify single-window WAV reuses the real ObjectStore id cleanly with keep_record: true.
    let short_wav = make_wav_16k_mono(2.0);
    let short_wav_id = put_object(&store, &short_wav, "audio/wav");
    let (st_sw_rec, sw_rec_body) = send_json(
        &app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-omni",
            "inputs": [{"type": "object", "id": short_wav_id, "mime": "audio/wav", "label": "short"}],
            "shape": "brief",
            "max_tokens": 8,
            "keep_record": true
        })),
    )
    .await;
    assert_eq!(st_sw_rec, StatusCode::OK, "{sw_rec_body}");
    let sw_record_id = sw_rec_body["record_id"].as_str().expect("record_id present");
    let (st_sw_get, sw_get_body) = send_json(&app, "GET", &format!("/council/v2/contexts/{sw_record_id}"), None).await;
    assert_eq!(st_sw_get, StatusCode::OK, "{sw_get_body}");
    let sw_text = sw_get_body["context"].to_string();
    assert!(
        sw_text.contains(&short_wav_id),
        "single-window record must keep real object id: {sw_text}"
    );
    let (st_specs, specs_body) = send_json(&app, "GET", "/council/v2/specs", None).await;
    assert_eq!(st_specs, StatusCode::OK);
    assert_eq!(specs_body["specs"].as_array().unwrap().len(), 0);
    // Verify only the uploaded WAVs sit in the object store.
    let objects_dir = temp.path().join("objects");
    let count = walk_files(&objects_dir);
    assert_eq!(
        count, 2,
        "expected only 2 stored object files (no temp objects), found {count}"
    );
}

#[tokio::test]
async fn cite_attributes_claims_ranks_sources_flags_ungrounded_and_persists_nothing() {
    let rig = start_rig_inner(
        Arc::new(DescribingToy::new([
            "Brief overview text.",
            "- Point one",
            "00:00-00:10 intro",
            "None open.",
        ])),
        false,
        false,
        false,
        true,
        4096,
        true,
        4,
    );
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [
                {"type": "text", "text": "alpha_pad notes", "label": "notes"},
                {"type": "text", "text": "beta_strong arrangement", "label": "mix"}
            ],
            "shape": "sections",
            "cite": true,
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert!(body.get("record_id").is_none(), "{body}");

    let claims = body["claims"].as_array().expect("claims array present");
    assert_eq!(claims.len(), 4, "{body}");

    let by_text = |needle: &str| {
        claims
            .iter()
            .find(|c| c["text"].as_str() == Some(needle))
            .unwrap_or_else(|| panic!("missing claim `{needle}` in {claims:?}"))
    };

    let overview = by_text("Brief overview text.");
    assert_eq!(overview["grounded"], false, "{overview}");
    assert_eq!(overview["sources"].as_array().unwrap().len(), 0, "{overview}");

    let point = by_text("Point one");
    assert_eq!(point["grounded"], true, "{point}");
    let p_sources = point["sources"].as_array().unwrap();
    assert_eq!(p_sources.len(), 1, "{point}");
    assert_eq!(p_sources[0]["input"], 0, "{point}");
    assert!(p_sources[0]["score"].as_f64().unwrap() > 0.0, "{point}");

    let intro = by_text("00:00-00:10 intro");
    assert_eq!(intro["grounded"], true, "{intro}");
    let i_sources = intro["sources"].as_array().unwrap();
    assert_eq!(i_sources.len(), 2, "{intro}");
    assert_eq!(i_sources[0]["input"], 1, "{intro}");
    assert_eq!(i_sources[1]["input"], 0, "{intro}");
    assert!(
        i_sources[0]["score"].as_f64().unwrap() > i_sources[1]["score"].as_f64().unwrap(),
        "{intro}"
    );

    let open = by_text("None open.");
    assert_eq!(open["grounded"], false, "{open}");
    assert_eq!(open["sources"].as_array().unwrap().len(), 0, "{open}");

    let (st_specs, specs_body) = send_json(&rig.app, "GET", "/council/v2/specs", None).await;
    assert_eq!(st_specs, StatusCode::OK);
    assert_eq!(
        specs_body["specs"].as_array().unwrap().len(),
        0,
        "in-memory cite specs must not persist"
    );
    let contexts_dir = rig._dir.path().join("contexts");
    let rec_files = if contexts_dir.exists() {
        std::fs::read_dir(&contexts_dir)
            .unwrap()
            .filter(|e| e.as_ref().is_ok_and(|e| e.path().is_file()))
            .count()
    } else {
        0
    };
    assert_eq!(
        rec_files, 0,
        "keep_record: false with cite: true must write 0 context records"
    );

    // Verify cite: true also works alongside Map-Reduce on an oversized text input.
    let small = start_rig_inner(Arc::new(ToyFamily::new()), false, false, false, true, 512, false, 4);
    let long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa.\n\n".repeat(12);
    let (st_mr, mr_body) = send_json(
        &small.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": long_text}],
            "shape": "brief",
            "max_tokens": 16,
            "cite": true,
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st_mr, StatusCode::OK, "{mr_body}");
    assert!(mr_body["usage"]["chunks"].as_u64().unwrap() >= 2, "{mr_body}");
    assert!(mr_body["claims"].is_array(), "{mr_body}");
    assert!(mr_body.get("record_id").is_none(), "{mr_body}");

    // Empty text input with cite: true must still emit extracted claims flagged grounded: false.
    let (st_empty, empty_body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": ""}],
            "shape": "sections",
            "cite": true,
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st_empty, StatusCode::OK, "{empty_body}");
    let empty_claims = empty_body["claims"].as_array().expect("claims array present");
    assert_eq!(empty_claims.len(), 4, "{empty_body}");
    for c in empty_claims {
        assert_eq!(c["grounded"], false, "{c}");
        assert_eq!(c["sources"].as_array().unwrap().len(), 0, "{c}");
    }
}

#[tokio::test]
async fn cite_runs_unlooped_and_omits_trailing_newline_after_final_input() {
    let rig = start_rig_inner(
        Arc::new(DescribingToy::new([
            "Brief overview text.",
            "- Point one",
            "00:00-00:10 intro",
            "None open.",
        ])),
        true,
        false,
        false,
        true,
        4096,
        true,
        4,
    );
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [
                {"type": "text", "text": "alpha_pad notes", "label": "notes"},
                {"type": "text", "text": "beta_strong arrangement", "label": "mix"}
            ],
            "shape": "sections",
            "loop": true,
            "cite": true,
            "keep_record": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");

    let segments = rig.rec.lock().unwrap().segments.clone();
    let decode_seg = |s: &Segment| -> String {
        let toks: &[u32] = match &s.inputs {
            SegmentInputs::Tokens(t) => t,
            SegmentInputs::TokensAndRows { tokens, .. } => tokens,
            SegmentInputs::Rows(_) => &[],
        };
        let bytes: Vec<u8> = toks.iter().map(|&t| (t & 0xff) as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let expected_loop = LayerLoop {
        start: 6,
        end: 10,
        count: 2,
    };
    // Synthesis/describe passes run with the requested layer loop.
    assert!(
        segments.iter().any(|s| s.layer_loop == Some(expected_loop)),
        "expected summary synthesis segment with loop {expected_loop:?}"
    );
    // All cite decision segments (those reading `Evaluation task`, and the `(empty)` baseline) run unlooped.
    let mut saw_cite_loop_none = 0usize;
    let mut slot_buf: HashMap<SlotId, Vec<u32>> = HashMap::new();
    let mut seen_texts: Vec<String> = Vec::new();
    for s in &segments {
        let State::Slot(slot) = s.state;
        let toks: &[u32] = match &s.inputs {
            SegmentInputs::Tokens(t) => t,
            SegmentInputs::TokensAndRows { tokens, .. } => tokens,
            SegmentInputs::Rows(_) => &[],
        };
        let buf = slot_buf.entry(slot).or_default();
        if let Some(&pos) = s.positions.first() {
            buf.truncate(pos as usize);
        }
        buf.extend_from_slice(toks);
        let text = String::from_utf8_lossy(&buf.iter().map(|&t| (t & 0xff) as u8).collect::<Vec<_>>()).into_owned();
        if text.contains("Evaluation task") || text.contains("(empty)") {
            assert_eq!(
                s.layer_loop, None,
                "cite decision segment must run unlooped (loop cleared), saw {:?} for {:?}",
                s.layer_loop, text
            );
            saw_cite_loop_none += 1;
        }
        seen_texts.push(text);
    }
    assert!(
        saw_cite_loop_none >= 3,
        "expected >=3 unlooped cite segments (empty + 2 sources), got {saw_cite_loop_none}"
    );

    // Multi-input rendering keeps `\n` between item 0 and item 1, but omits trailing `\n` after item 1.
    let joined_inputs = seen_texts
        .iter()
        .find(|s| s.contains("alpha_pad notes") && s.contains("beta_strong arrangement"))
        .unwrap_or_else(|| panic!("expected slot history containing both inputs; saw: {seen_texts:?}"));
    assert!(
        joined_inputs.contains("alpha_pad notes\n[input 1 (mix)]"),
        "expected newline separator between inputs: {joined_inputs:?}"
    );
    assert!(
        !joined_inputs.contains("beta_strong arrangement\n"),
        "expected no trailing newline after final input: {joined_inputs:?}"
    );

    // Single-input rendering omits trailing `\n` after the sole input.
    rig.rec.lock().unwrap().segments.clear();
    let (st_one, b_one) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "solo_body", "label": "solo"}],
            "shape": "brief",
            "cite": false
        })),
    )
    .await;
    assert_eq!(st_one, StatusCode::OK, "{b_one}");
    let one_seg = rig
        .rec
        .lock()
        .unwrap()
        .segments
        .iter()
        .map(decode_seg)
        .find(|s| s.contains("solo_body"))
        .expect("expected segment containing solo_body");
    assert!(
        !one_seg.contains("solo_body\n"),
        "expected no trailing newline after single input: {one_seg:?}"
    );
}

#[tokio::test]
async fn audio_out_caps_speech_frames_proportionally_without_affecting_generations() {
    let rig = start_rig_with_speech(
        Arc::new(ToyFamily::new()),
        true,
        true,
        false,
        false,
        0,
        1_000,
        4096,
        false,
        4,
    );
    let (st, body) = send_json(
        &rig.app,
        "POST",
        "/nagaya/v1/analysis/summarize",
        Some(json!({
            "model": "lfm3-test",
            "inputs": [{"type": "text", "text": "short spoken summary"}],
            "shape": "brief",
            "audio_out": true,
            "max_tokens": 3
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let frames = rig.rec.lock().unwrap().frame_calls;
    assert_eq!(
        frames, 100,
        "short summary should cap at MIN_AUDIO_OUT_FRAMES=100, got {frames}"
    );
    let duration_s = body["audio"]["duration_s"].as_f64().expect("duration_s present");
    assert!(
        duration_s <= 8.5,
        "expected capped duration <= 8.5s for 100 frames, got {duration_s}"
    );
    let audio_id = body["audio"]["id"].as_str().expect("audio.id present");
    let (st_obj, wav_bytes, mime) = send_raw(&rig.app, "GET", &format!("/council/v2/objects/{audio_id}")).await;
    assert_eq!(st_obj, StatusCode::OK);
    assert_eq!(mime.as_deref(), Some("audio/wav"));
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    // Plain /council/v2/generations with speech mode remains uncapped (spec 11.11).
    let gen_rig = start_rig_with_speech(
        Arc::new(ToyFamily::new()),
        true,
        true,
        false,
        false,
        0,
        150,
        4096,
        false,
        4,
    );
    let (st_gen, b_gen) = send_json(
        &gen_rig.app,
        "POST",
        "/council/v2/generations",
        Some(json!({
            "model": "lfm3-test",
            "context": {"thinking": false, "messages": [{"role": "user", "content": "hi"}]},
            "max_tokens": 3,
            "sample": {"temperature": 0.0, "seed": 0},
            "output": {"mime": "audio/wav", "options": {"mode": "speech"}}
        })),
    )
    .await;
    assert_eq!(st_gen, StatusCode::OK, "{b_gen}");
    assert_eq!(
        gen_rig.rec.lock().unwrap().frame_calls,
        151,
        "generations speech mode must remain uncapped past 100 frames"
    );
}

fn walk_files(dir: &std::path::Path) -> usize {
    let mut count = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            count += walk_files(&path);
        } else if path.extension().and_then(|e| e.to_str()) != Some("json")
            && path.file_name().and_then(|n| n.to_str()) != Some("index")
        {
            count += 1;
        }
    }
    count
}
