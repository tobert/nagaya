//! Decisions of the Qwen4 family with `case_media` through the council service (spec 11.11, "Media in a decision").
//! The engine is the fake engine with the vocabulary of Qwen4. It records each segment. The case turn of a Qwen4 read
//! is not a head, so the job feeds the images of the case after the build of the context, and each pass that holds
//! a position of an image gets its record and its rows.
//!
//! A test needs `QWEN4_MODEL_DIR` for the tokenizer. It skips when it is not set, and it fails then with
//! `NAGAYA_REQUIRE_MODELS=1` (AGENTS "Tests that need a model file").

mod council_support;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use council_support::{ENGINE, Fixture, Seen, TermFactory};
use gogi_proto::decision::{DecisionRequest, DecisionResponse};
use nagaya::council::ServiceConfig;
use nagaya::council::error::ServiceError;
use nagaya::lfm3::StoreObjects;
use nagaya_abi::{SegmentInputs, SlotLimit};
use nagaya_council::family::Family;
use nagaya_family_qwen4::Qwen4Family;
use nagaya_store::objects::ObjectStore;
use serde_json::{Value, json};

fn folder() -> Option<PathBuf> {
    match std::env::var_os("QWEN4_MODEL_DIR") {
        Some(dir) if !dir.is_empty() => Some(PathBuf::from(dir)),
        _ if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") => {
            panic!("QWEN4_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the Qwen4 model folder")
        }
        _ => {
            eprintln!("skipped: QWEN4_MODEL_DIR is not set; set it to the Qwen4 model folder");
            None
        }
    }
}

/// An RGB PNG of `width` by `height` pixels. `seed` changes the pixels and keeps the size.
fn png(width: u32, height: u32, seed: u8) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        writer.write_image_data(&pixels).unwrap();
    }
    out
}

fn id_of(bytes: &[u8]) -> String {
    format!("blake3:{}", blake3::hash(bytes).to_hex())
}

/// The reader of the objects of the process for the Qwen4 family.
struct Objects(StoreObjects);

impl nagaya_family_qwen4::Objects for Objects {
    fn bytes(&self, id: &str) -> Option<Vec<u8>> {
        nagaya_family_lfm3::Objects::bytes(&self.0, id)
    }
}

/// A service of Qwen4 on the fake engine, whose family and service read one object store.
struct Qwen4 {
    fixture: Fixture,
    store: Arc<Mutex<ObjectStore>>,
    seen: Seen,
    spec_id: String,
    _objects: tempfile::TempDir,
}

impl Qwen4 {
    fn start(slots: Vec<SlotLimit>) -> Option<Self> {
        let dir = folder()?;
        let objects = tempfile::tempdir().unwrap();
        let store = Arc::new(Mutex::new(
            ObjectStore::open(&objects.path().join("objects"), 1 << 26).unwrap(),
        ));
        let family = Qwen4Family::from_dir(&dir)
            .unwrap()
            .with_objects(Arc::new(Objects(StoreObjects::new(Arc::clone(&store)))));
        let seen = Seen::default();
        let factory = TermFactory {
            vocab: Some(family.vocab_size()),
            seen: Some(seen.clone()),
            slots,
            ..TermFactory::toy()
        };
        let mut fixture = Fixture::with_family(
            factory,
            Arc::new(family) as Arc<dyn Family>,
            1 << 26,
            None,
            ServiceConfig::new("qwen4", ENGINE),
        );
        let other = fixture.attach_again();
        fixture.service = std::mem::replace(&mut fixture.service, other).with_objects(Arc::clone(&store));
        let spec_id = fixture
            .service
            .hold_spec(json!({
                "name": "look",
                "instructions": "Look at the picture.",
                "input_label": "picture",
                "questions": [{"id": "kind", "type": "choice", "instructions": "What is it.", "criteria": [
                    {"option": "cat", "means": "a cat"}, {"option": "dog", "means": "a dog"}]}]
            }))
            .unwrap()
            .spec_id
            .to_string();
        Some(Self {
            fixture,
            store,
            seen,
            spec_id,
            _objects: objects,
        })
    }

    /// Put an object and give its id.
    fn put(&self, bytes: &[u8], mime: &str) -> String {
        let id = id_of(bytes);
        let content = nagaya_store::ContentId::from_hex(id.trim_start_matches("blake3:")).unwrap();
        let mut store = self.store.lock().unwrap();
        let staged = store.staging_path();
        std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
        std::fs::write(&staged, bytes).unwrap();
        store.commit(&content, mime, &staged, bytes.len() as u64, 0).unwrap();
        id
    }

    /// A decision over a context of text.
    fn decide(&self, case_media: Value) -> Result<DecisionResponse, ServiceError> {
        self.decide_after(json!("A picture follows."), case_media)
    }

    /// A decision over a context whose last user message has `content`.
    fn decide_after(&self, content: Value, case_media: Value) -> Result<DecisionResponse, ServiceError> {
        let request: DecisionRequest = serde_json::from_value(json!({
            "model": "qwen4", "spec_id": self.spec_id, "case": "this picture", "case_media": case_media,
            "contexts": [{"thinking": false, "messages": [
                {"role": "system", "content": "Look well."},
                {"role": "user", "content": content, "snap": true}]}]}))
        .unwrap();
        self.fixture.service.decide(&request)
    }
}

/// The records of the image spans in the passes that the engine saw, each as (kind, count, first). Each span must
/// hold a position of the pass that carries it, so a record names its span in the positions of the slot.
fn records(seen: &Seen) -> Vec<(u32, u32, u64)> {
    let mut out = Vec::new();
    for segment in seen.take() {
        if let SegmentInputs::TokensAndRows { .. } = segment.inputs {
            let from = *segment.positions.first().unwrap();
            let to = *segment.positions.last().unwrap() + 1;
            for record in segment.meta.chunks(32) {
                let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
                let first = u64::from_le_bytes(record[8..16].try_into().unwrap());
                assert!(
                    first < to && first + u64::from(word(4)) > from,
                    "the span at {first} of {} positions is not in the pass {from}..{to}",
                    word(4)
                );
                out.push((word(0), word(4), first));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn a_decision_feeds_the_record_and_the_rows_of_each_case_image() {
    let Some(q) = Qwen4::start(council_support::roomy_slots(3)) else {
        return;
    };
    let without = q.decide(json!([])).unwrap();
    assert!(
        records(&q.seen).is_empty(),
        "a decision with no case_media sends no rows"
    );
    assert!(without.usage.media.is_none());

    let a = q.put(&png(64, 64, 0), "image/png");
    let b = q.put(&png(96, 64, 5), "image/png");
    let with = q.decide(json!([{"id": a, "mime": "image/png"}])).unwrap();
    assert_eq!(with.usage.media.as_ref().map(|m| m.read.objects), Some(1));
    let seen = records(&q.seen);
    assert_eq!(seen.len(), 1, "one image span: {seen:?}");
    assert_eq!(
        (seen[0].0, seen[0].1),
        (1, 64),
        "kind 1, 64 positions of a 64 by 64 image"
    );
    assert_ne!(
        with.reads[0].rendered_hash, without.reads[0].rendered_hash,
        "the case media are part of the read"
    );

    let ab = q
        .decide(json!([{"id": a, "mime": "image/png"}, {"id": b, "mime": "image/png"}]))
        .unwrap();
    let in_ab = records(&q.seen);
    let ba = q
        .decide(json!([{"id": b, "mime": "image/png"}, {"id": a, "mime": "image/png"}]))
        .unwrap();
    let in_ba = records(&q.seen);
    assert_eq!(in_ab.len(), 2);
    assert_eq!(in_ba.len(), 2);
    assert_ne!(in_ab, in_ba, "the order of case_media is the order of the spans");
    assert_ne!(ab.reads[0].rendered_hash, ba.reads[0].rendered_hash);
}

/// The read of a context with an image expands the image of the context, as its build does, and a case image follows
/// it in the slot.
#[test]
fn a_decision_reads_a_context_with_an_image_then_its_case_images() {
    let Some(q) = Qwen4::start(council_support::roomy_slots(3)) else {
        return;
    };
    let a = q.put(&png(64, 64, 0), "image/png");
    let b = q.put(&png(96, 64, 5), "image/png");
    let content = json!([{"type": "text", "text": "This one:"}, {"type": "object", "id": b, "mime": "image/png"}]);
    let alone = q.decide_after(content.clone(), json!([])).unwrap();
    let in_alone = records(&q.seen);
    assert_eq!(in_alone.len(), 1, "the image of the context: {in_alone:?}");
    assert_eq!(alone.usage.media.as_ref().map(|m| m.read.objects), Some(1));

    let with = q
        .decide_after(content, json!([{"id": a, "mime": "image/png"}]))
        .unwrap();
    assert_eq!(with.usage.media.as_ref().map(|m| m.read.objects), Some(2));
    // The image of the case (64 positions) follows the image of the context (70 positions) in the slot. The build of
    // the context can be held from the decision before, so its span need not be in this job.
    let in_with = records(&q.seen);
    let context_span = in_alone[0];
    assert_eq!(context_span.1, 70);
    let case_span = *in_with.iter().find(|r| r.1 == 64).expect("a pass reads the case image");
    assert!(
        case_span.2 > context_span.2 + u64::from(context_span.1),
        "the case image follows the context"
    );
    assert_ne!(alone.reads[0].rendered_hash, with.reads[0].rendered_hash);
}

#[test]
fn case_images_past_the_slots_are_too_large() {
    // The fake holds 8 bytes of cells for each row, so a slot of 8192 bytes holds 1024 rows.
    let slots = vec![SlotLimit {
        bytes: 8192,
        count: 3,
        tokens: 1024,
    }];
    let Some(q) = Qwen4::start(slots) else {
        return;
    };
    // A 512 by 512 image takes 256 positions, so four take the whole slot before the text of the read.
    let big = q.put(&png(512, 512, 1), "image/png");
    let one = json!({"id": big, "mime": "image/png"});
    assert!(q.decide(json!([one.clone()])).is_ok());
    assert_eq!(records(&q.seen).len(), 1);
    match q.decide(json!([one.clone(), one.clone(), one.clone(), one])) {
        Err(ServiceError::TooLarge { param, .. }) => assert_eq!(param, "context_tokens"),
        other => panic!("a 413 that names context_tokens: {other:?}"),
    }
    assert!(q.seen.take().is_empty(), "no pass of the refused read ran");
}
