//! Tests of the decision reads of the Qwen4 family with `case_media` and with image parts in the context (spec 11.11,
//! "Media in a decision"). The tokenizer is synthetic, and the objects are PNG images in a map.

use std::collections::HashMap;
use std::sync::Arc;

use gogi_proto::canon::content_id;
use gogi_proto::context::Context;
use gogi_proto::objects::ObjectRef;
use gogi_proto::spec::{SpecRules, parse_spec};
use nagaya_council::family::{Advance, Asked, DecisionInput, Family, FamilyError, ReadPlan, Rendering};
use serde_json::json;

use super::tests::vision_tokenizer;
use super::{Objects, Qwen4Family};

/// The objects of a test, by id.
struct Store(HashMap<String, Vec<u8>>);

impl Objects for Store {
    fn bytes(&self, id: &str) -> Option<Vec<u8>> {
        self.0.get(id).cloned()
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

/// Two images of other sizes (64 by 64 and 96 by 64 pixels), a PNG whose header is whole and whose pixels are cut off,
/// and bytes that are no image. Each is in the store under its content id.
struct Fixture {
    family: Qwen4Family,
    a: Vec<u8>,
    b: Vec<u8>,
    cut: Vec<u8>,
    junk: Vec<u8>,
}

impl Fixture {
    fn new() -> Fixture {
        let a = png(64, 64, 0);
        let b = png(96, 64, 7);
        let whole = png(64, 64, 3);
        let cut = whole[..whole.len() / 2].to_vec();
        let junk = b"these bytes are no image".to_vec();
        let store = [&a, &b, &cut, &junk]
            .into_iter()
            .map(|bytes| (content_id(bytes), bytes.clone()))
            .collect();
        let family = Qwen4Family::new(vision_tokenizer())
            .unwrap()
            .with_objects(Arc::new(Store(store)));
        Fixture {
            family,
            a,
            b,
            cut,
            junk,
        }
    }
}

fn object(bytes: &[u8], mime: &str) -> ObjectRef {
    ObjectRef {
        id: content_id(bytes),
        mime: mime.to_owned(),
    }
}

fn spec() -> gogi_proto::spec::Spec {
    parse_spec(
        &json!({
            "name": "look",
            "instructions": "Look at the picture.",
            "input_label": "picture",
            "questions": [
                {"id": "kind", "type": "choice", "instructions": "What is it. Look close.", "criteria": [
                    {"option": "cat", "means": "a cat"},
                    {"option": "dog", "means": "a dog"}
                ]}
            ]
        }),
        &SpecRules::default(),
    )
    .unwrap()
}

const ASKED: [Asked; 1] = [Asked {
    question: 0,
    options: Vec::new(),
}];

fn asked() -> Vec<Asked> {
    vec![Asked {
        question: 0,
        options: vec![0, 1],
    }]
}

fn ctx(v: serde_json::Value) -> Context {
    serde_json::from_value(v).unwrap()
}

/// A context whose last message holds a text part and the image `id`, marked as a boundary.
fn image_context(id: &str) -> Context {
    ctx(json!({"thinking": false, "messages": [
        {"role": "system", "content": "Look well."},
        {"role": "user", "content": [{"type": "text", "text": "This one:"},
                                     {"type": "object", "id": id, "mime": "image/png"}], "snap": true}
    ]}))
}

fn plan(
    f: &Qwen4Family,
    context: Option<(&Context, &Rendering)>,
    case_media: &[ObjectRef],
) -> Result<Box<dyn ReadPlan>, FamilyError> {
    let spec = spec();
    let asked = asked();
    let input = DecisionInput {
        context,
        spec: &spec,
        case: "the picture",
        asked: &asked,
    };
    f.decision_read_with_media(&input, case_media)
}

/// The rendered hash of a plan, after one step.
fn hash(plan: &mut Box<dyn ReadPlan>) -> String {
    let Advance::Step(step) = plan.advance(None).unwrap() else {
        panic!("a read of one question has one step");
    };
    assert_eq!(step.letters.len(), 2);
    match plan.advance(Some(&[-0.5, -1.0])).unwrap() {
        Advance::Done(done) => done.rendered_hash,
        other => panic!("the read is done after its one step: {other:?}"),
    }
}

/// `tokens` with each run of `<|image_pad|>` of a span in `spans` put back to one token, as the template writes it.
fn collapsed(f: &Qwen4Family, tokens: &[u32], spans: &[(usize, usize)]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut at = 0;
    for &(first, count) in spans {
        out.extend_from_slice(&tokens[at..first]);
        out.push(f.tokenizer().special_id("<|image_pad|>").unwrap());
        at = first + count;
    }
    out.extend_from_slice(&tokens[at..]);
    out
}

fn client_param(e: FamilyError) -> (String, String) {
    match e {
        FamilyError::Client(invalid) => (invalid.param.unwrap_or_default(), invalid.message),
        other => panic!("a client error: {other:?}"),
    }
}

#[test]
fn the_case_turn_holds_each_image_of_case_media_in_order_before_its_text() {
    let fx = Fixture::new();
    let f = &fx.family;
    let media = [object(&fx.a, "image/png"), object(&fx.b, "image/png")];
    let mut read = plan(f, None, &media).unwrap();
    let prefix = read.prefix().to_vec();
    let inputs = read.media();
    assert_eq!(inputs.len(), 2, "one input for each object of case_media");
    let start = f.tokenizer().special_id("<|vision_start|>").unwrap();
    let end = f.tokenizer().special_id("<|vision_end|>").unwrap();
    let pad = f.tokenizer().special_id("<|image_pad|>").unwrap();
    for (input, bytes) in inputs.iter().zip([&fx.a, &fx.b]) {
        let span = &input.span;
        assert_eq!(span.id, content_id(bytes));
        assert_eq!(span.mime, "image/png");
        let rows = crate::media::prepare(bytes, "image/png").unwrap();
        assert_eq!(span.count, rows.positions());
        assert_eq!(prefix[span.first - 1], start);
        assert!(prefix[span.first..span.first + span.count].iter().all(|&t| t == pad));
        assert_eq!(prefix[span.first + span.count], end);
        assert_eq!(
            input.meta,
            rows.record(span.first),
            "the record names the first position of the span"
        );
        assert_eq!(&input.rows[..], &rows.bytes()[..]);
    }
    assert_ne!(
        inputs[0].span.count, inputs[1].span.count,
        "the two images have other sizes"
    );
    assert_eq!(
        inputs[0].span.first + inputs[0].span.count + 2,
        inputs[1].span.first,
        "the second image follows the first"
    );
    let spans: Vec<(usize, usize)> = inputs.iter().map(|i| (i.span.first, i.span.count)).collect();
    let text = f.tokenizer().decode(&collapsed(f, &prefix, &spans)).unwrap();
    let image = "<|vision_start|><|image_pad|><|vision_end|>";
    assert!(
        text.contains(&format!(
            "<|im_end|>\n<|im_start|>user\n{image}{image}picture:\nthe picture<|im_end|>"
        )),
        "the case turn is the images, then the label and the case: {text}"
    );
    assert!(
        text.ends_with("<|im_start|>assistant\n<think></think>Answer to question"),
        "{text}"
    );
    let want = format!("{text}\n{}\n{}", content_id(&fx.a), content_id(&fx.b));
    assert_eq!(
        hash(&mut read),
        content_id(want.as_bytes()),
        "the hash covers the text, then each id in order"
    );
}

#[test]
fn the_order_of_case_media_is_the_order_of_the_read() {
    let fx = Fixture::new();
    let f = &fx.family;
    let (a, b) = (object(&fx.a, "image/png"), object(&fx.b, "image/png"));
    let mut ab = plan(f, None, &[a.clone(), b.clone()]).unwrap();
    let mut ba = plan(f, None, &[b, a.clone()]).unwrap();
    assert_ne!(ab.prefix(), ba.prefix());
    let ids = |plan: &dyn ReadPlan| plan.media().into_iter().map(|i| i.span.id).collect::<Vec<_>>();
    assert_eq!(ids(ab.as_ref()), [content_id(&fx.a), content_id(&fx.b)]);
    assert_eq!(ids(ba.as_ref()), [content_id(&fx.b), content_id(&fx.a)]);
    assert_ne!(hash(&mut ab), hash(&mut ba));

    // One object twice is two images of the case, each with its own span.
    let twice = plan(f, None, &[a.clone(), a]).unwrap();
    let inputs = twice.media();
    assert_eq!(ids(twice.as_ref()), [content_id(&fx.a), content_id(&fx.a)]);
    assert!(inputs[0].span.first + inputs[0].span.count < inputs[1].span.first);
}

#[test]
fn a_read_with_no_case_media_is_the_read_of_before() {
    let fx = Fixture::new();
    let f = &fx.family;
    let spec = spec();
    let asked = asked();
    let input = DecisionInput {
        context: None,
        spec: &spec,
        case: "the picture",
        asked: &asked,
    };
    let mut text = f.decision_read(&input).unwrap();
    let mut empty = f.decision_read_with_media(&input, &[]).unwrap();
    assert_eq!(text.prefix(), empty.prefix());
    assert!(empty.media().is_empty());
    let decoded = f.tokenizer().decode(text.prefix()).unwrap();
    assert!(
        decoded.contains("<|im_start|>user\npicture:\nthe picture<|im_end|>"),
        "{decoded}"
    );
    let hash_text = hash(&mut text);
    assert_eq!(hash_text, hash(&mut empty));
    assert_eq!(
        hash_text,
        content_id(decoded.as_bytes()),
        "a read with no media hashes its text alone"
    );
    let mut with = plan(f, None, &[object(&fx.a, "image/png")]).unwrap();
    assert_ne!(hash(&mut with), hash_text, "a read with an image is another read");
}

#[test]
fn a_decision_reads_a_context_with_an_image_and_case_media_after_it() {
    let fx = Fixture::new();
    let f = &fx.family;
    let c = image_context(&content_id(&fx.b));
    let rendering = f.render(&c, false).unwrap();
    assert_eq!(rendering.media.len(), 1);
    let context = &rendering.tokens[..rendering.end];

    // The context's image alone: the read feeds no rows of its own, and its hash names the image of the context.
    let mut alone = plan(f, Some((&c, &rendering)), &[]).unwrap();
    assert!(alone.media().is_empty(), "the rows of the context are the build's");
    let mut whole = context.to_vec();
    whole.extend(alone.prefix());
    let spans = [(rendering.media[0].first, rendering.media[0].count)];
    let text = f.tokenizer().decode(&collapsed(f, &whole, &spans)).unwrap();
    assert_eq!(
        hash(&mut alone),
        content_id(format!("{text}\n{}", content_id(&fx.b)).as_bytes())
    );

    // With case_media: the read's span starts after the context, at its place in the whole read.
    let mut read = plan(f, Some((&c, &rendering)), &[object(&fx.a, "image/png")]).unwrap();
    let inputs = read.media();
    assert_eq!(inputs.len(), 1);
    let span = &inputs[0].span;
    assert_eq!(span.id, content_id(&fx.a));
    assert!(span.first > rendering.end);
    let mut whole = context.to_vec();
    whole.extend(read.prefix());
    let pad = f.tokenizer().special_id("<|image_pad|>").unwrap();
    assert!(whole[span.first..span.first + span.count].iter().all(|&t| t == pad));
    assert_eq!(
        inputs[0].meta,
        crate::media::prepare(&fx.a, "image/png").unwrap().record(span.first)
    );
    let spans = [spans[0], (span.first, span.count)];
    let text = f.tokenizer().decode(&collapsed(f, &whole, &spans)).unwrap();
    let want = format!("{text}\n{}\n{}", content_id(&fx.b), content_id(&fx.a));
    assert_eq!(hash(&mut read), content_id(want.as_bytes()));
}

#[test]
fn a_queue_read_holds_no_image() {
    let fx = Fixture::new();
    let f = &fx.family;
    let queue = |messages: serde_json::Value| {
        ctx(json!({
            "thinking": false,
            "tools": [{"name": "next", "input_schema": {"type": "object", "properties": {"answers": {
                "type": "object", "properties": {"kind": {"type": "string", "enum": ["A", "B"]}}}}}}],
            "queue": "next",
            "messages": messages
        }))
    };
    let call = json!({"role": "assistant", "tool_calls": [{"id": "c0", "name": "next", "input": {}}]});
    let text = queue(json!([{"role": "user", "content": "Start."}, call]));
    let rendering = f.render(&text, false).unwrap();
    assert!(plan(f, Some((&text, &rendering)), &[]).is_ok());
    let (param, message) = client_param(
        plan(f, Some((&text, &rendering)), &[object(&fx.a, "image/png")])
            .err()
            .unwrap(),
    );
    assert_eq!(param, "case_media[0]");
    assert!(message.contains("queue"), "{message}");

    let id = content_id(&fx.a);
    let image = queue(json!([
        {"role": "user", "content": [{"type": "text", "text": "Start."},
                                     {"type": "object", "id": id, "mime": "image/png"}]},
        call
    ]));
    let rendering = f.render(&image, false).unwrap();
    let (param, message) = client_param(plan(f, Some((&image, &rendering)), &[]).err().unwrap());
    assert_eq!(param, "messages[0].content[1]");
    assert!(message.contains("queue"), "{message}");
}

#[test]
fn each_object_of_case_media_that_the_family_cannot_read_is_refused_by_name() {
    let fx = Fixture::new();
    let f = &fx.family;
    let a = object(&fx.a, "image/png");
    let refused = |media: &[ObjectRef]| client_param(plan(f, None, media).err().unwrap());

    let (param, message) = refused(&[a.clone(), object(&fx.b, "audio/wav")]);
    assert_eq!(param, "case_media[1]");
    assert!(message.contains("audio/wav"), "{message}");

    let absent = object(b"not held", "image/png");
    let (param, message) = refused(std::slice::from_ref(&absent));
    assert_eq!(param, "case_media[0]");
    assert!(message.contains(&absent.id), "{message}");

    let (param, message) = refused(&[a.clone(), object(&fx.junk, "image/png")]);
    assert_eq!(param, "case_media[1]");
    assert!(message.contains("not an image"), "{message}");

    // The header gives the grid, and the pixels do not decode.
    let (param, message) = refused(&[object(&fx.cut, "image/png")]);
    assert_eq!(param, "case_media[0]");
    assert!(message.contains("not an image"), "{message}");

    // A JPEG type on PNG bytes does not decode.
    let (param, _) = refused(&[object(&fx.a, "image/jpeg")]);
    assert_eq!(param, "case_media[0]");

    // An aspect ratio above the limit of the processor.
    let thin = png(1, 300, 0);
    let store = Store([(content_id(&thin), thin.clone())].into_iter().collect());
    let g = Qwen4Family::new(vision_tokenizer())
        .unwrap()
        .with_objects(Arc::new(store));
    let (param, message) = client_param(plan(&g, None, &[object(&thin, "image/png")]).err().unwrap());
    assert_eq!(param, "case_media[0]");
    assert!(message.contains("refused"), "{message}");

    // A family with no reader of objects.
    let bare = Qwen4Family::new(vision_tokenizer()).unwrap();
    let (param, _) = client_param(plan(&bare, None, &[a]).err().unwrap());
    assert_eq!(param, "case_media[0]");
}

#[test]
fn the_asked_questions_are_checked_before_the_objects() {
    let fx = Fixture::new();
    let spec = spec();
    let input = DecisionInput {
        context: None,
        spec: &spec,
        case: "the picture",
        asked: &ASKED,
    };
    let e = fx
        .family
        .decision_read_with_media(&input, &[object(b"not held", "image/png")])
        .err()
        .unwrap();
    assert_eq!(client_param(e).0, "ask");
}
