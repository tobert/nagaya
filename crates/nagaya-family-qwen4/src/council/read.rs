//! The council reads of the Qwen4 family: plain decision reads, queue decision reads, and raw reads.

use std::collections::HashSet;
use std::sync::Arc;

use gogi_proto::canon::content_id;
use gogi_proto::context::Context;
use gogi_proto::decision::{check_queue_schema, queue_call, queue_tool};
use gogi_proto::objects::ObjectRef;
use gogi_proto::spec::{QuestionKind, Spec};
use nagaya_council::family::{
    Advance, Asked, Continues, ControlHit, DecisionInput, FamilyError, MediaInput, RawRead, ReadDone, ReadPlan,
    ReadStep, Rendering,
};
use serde_json::{Map, Value};

use super::messages::{ImagePart, message_value, tools_value, turn_value};
use super::{Qwen4Family, Site, encode_options, expand_image_placeholders, refusal};
use crate::encoding::{EncodeSegment, IM_START, Qwen4ChatEncoder, THINK_CLOSE, THINK_OPEN, TOOL_CALL_OPEN};
use crate::tokenizer::{Tokenizer, check_text};

#[cfg(test)]
use super::HookFn;

/// The words that end the case turn of a plain read. The question and its letter follow.
const ANSWER: &str = "Answer to question";

// ---------------------------------------------------------------- the raw read

/// Tokenize the letters and suffixes of a raw read. Letters are client text (`allow_special = false`) and must each
/// be one distinct token. Suffixes are the client's own structure (`allow_special = true`).
pub(crate) fn raw_read(family: &Qwen4Family, letters: &[String], suffixes: &[String]) -> Result<RawRead, FamilyError> {
    let mut ids: Vec<u32> = Vec::new();
    for letter in letters {
        let tokens = family
            .tokenizer()
            .tokenize_segment(letter, false)
            .map_err(|e| match refusal(e) {
                FamilyError::Client(invalid) => FamilyError::client_param("letters", invalid.message),
                other => other,
            })?;
        let [id] = tokens[..] else {
            return Err(FamilyError::client_param(
                "letters",
                format!(
                    "letter {letter:?} is {} tokens. Each letter must be exactly one token.",
                    tokens.len()
                ),
            ));
        };
        if ids.contains(&id) {
            return Err(FamilyError::client_param(
                "letters",
                format!("letter {letter:?} is the same token as an earlier letter. Send distinct letters."),
            ));
        }
        ids.push(id);
    }
    family.tweak(Site::Raw, &mut ids);
    let mut tokens = Vec::with_capacity(suffixes.len());
    let mut control_text: Vec<ControlHit> = Vec::new();
    for (i, suffix) in suffixes.iter().enumerate() {
        let place = format!("suffix:{i}");
        let mut t = family
            .tokenizer()
            .tokenize_segment(suffix, true)
            .map_err(|e| match refusal(e) {
                FamilyError::Client(invalid) => FamilyError::client_param("suffixes", invalid.message),
                other => other,
            })?;
        family.tweak(Site::Raw, &mut t);
        tokens.push(t);
        control_text.extend(family.hits(&place, suffix));
    }
    Ok(RawRead {
        letters: ids,
        suffixes: tokens,
        control_text,
    })
}

// ---------------------------------------------------------------- the pieces of the rendering

#[derive(Default)]
struct Layer {
    text: String,
    client: Vec<String>,
}

impl Layer {
    fn lit(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn content(&mut self, s: &str) {
        self.text.push_str(s);
        self.client.push(s.to_string());
    }
}

fn letter(j: usize) -> char {
    char::from(b'A' + u8::try_from(j).expect("an option position is below the letters"))
}

fn spec_layer(spec: &Spec) -> Result<Layer, FamilyError> {
    let mut l = Layer::default();
    if !spec.instructions.is_empty() {
        l.content(&spec.instructions);
        l.lit("\n\n");
    }
    l.lit("Answer each question below about the ");
    l.content(&spec.input_label);
    l.lit(" in the next message. Answer question N with the letter of one option, as \"Answer to question N: X\".\n");
    for (i, q) in spec.questions.iter().enumerate() {
        l.lit(&format!("\nQuestion {}. ", i + 1));
        match &q.kind {
            QuestionKind::Choice { options } => {
                l.content(&q.instructions);
                l.lit("\n");
                for (j, (option, means)) in options.iter().enumerate() {
                    l.lit(&format!("{}. ", letter(j)));
                    l.content(option);
                    l.lit(": ");
                    l.content(means);
                    l.lit("\n");
                }
            }
            QuestionKind::Score { levels } => {
                l.content(&q.instructions);
                l.lit(" The options run from lowest to highest.\n");
                for (j, level) in levels.iter().enumerate() {
                    l.lit(&format!("{}. ", letter(j)));
                    l.content(level);
                    l.lit("\n");
                }
            }
            QuestionKind::Noul { criteria } => {
                l.lit("Is this true? ");
                l.content(&q.instructions);
                if let Some(c) = criteria {
                    l.lit("\n");
                    l.content(c);
                }
                l.lit("\nA. yes\nB. no\n");
            }
            QuestionKind::Text { .. } => {
                return Err(FamilyError::internal(format!(
                    "question {} is a text question, which this server cannot ask. The spec should have been refused.",
                    q.id
                )));
            }
        }
    }
    Ok(l)
}

fn question_suffix(number: usize, instructions: &str) -> String {
    let stem = match instructions.find(". ") {
        Some(i) => &instructions[..=i],
        None => instructions,
    };
    format!(" {number} ({}):", stem.trim())
}

fn hits_of(family: &Qwen4Family, place: &str, pieces: &[String]) -> Vec<ControlHit> {
    pieces.iter().flat_map(|p| family.hits(place, p)).collect()
}

fn push_special(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    segs.push(EncodeSegment {
        text: text.into(),
        allow_special: true,
    });
}

// ---------------------------------------------------------------- the plan

struct Cursor {
    given: usize,
    awaiting: Option<usize>,
    done: bool,
}

impl Cursor {
    fn new() -> Self {
        Cursor {
            given: 0,
            awaiting: None,
            done: false,
        }
    }

    fn accept<'a>(&mut self, last: Option<&'a [f64]>) -> Result<Option<&'a [f64]>, FamilyError> {
        if self.done {
            return Err(FamilyError::internal("advance was called after the plan was done"));
        }
        match (self.awaiting.take(), last) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err(FamilyError::internal(
                "the first call to advance has no letter log probabilities",
            )),
            (Some(_), None) => Err(FamilyError::internal(
                "a later call to advance needs the letter log probabilities",
            )),
            (Some(want), Some(last)) if last.len() != want => Err(FamilyError::internal(format!(
                "the step has {want} letters; advance got {} log probabilities",
                last.len()
            ))),
            (Some(_), Some(last)) if last.iter().any(|x| x.is_nan()) => {
                Err(FamilyError::internal("a letter log probability is NaN"))
            }
            (Some(_), Some(last)) => Ok(Some(last)),
        }
    }

    fn step(&mut self, step: ReadStep) -> Advance {
        self.given += 1;
        self.awaiting = Some(step.letters.len());
        Advance::Step(step)
    }

    fn done(&mut self, rendered_hash: String) -> Advance {
        self.done = true;
        Advance::Done(ReadDone { rendered_hash })
    }
}

fn check_asked(family: &Qwen4Family, spec: &Spec, asked: &[Asked]) -> Result<(), FamilyError> {
    if asked.is_empty() {
        return Err(FamilyError::internal("a decision read asks at least one question"));
    }
    let letters = family.letters.len();
    let mut seen = HashSet::new();
    for a in asked {
        let Some(q) = spec.questions.get(a.question) else {
            return Err(FamilyError::internal(format!(
                "question {} is not in the spec, which has {}",
                a.question,
                spec.questions.len()
            )));
        };
        if !seen.insert(a.question) {
            return Err(FamilyError::internal(format!("question {} is asked twice", q.id)));
        }
        let keys = q.answer_keys().len();
        if keys == 0 || a.options.is_empty() {
            return Err(FamilyError::client_param(
                "ask",
                format!("question {} has no option to read", q.id),
            ));
        }
        if keys > letters {
            return Err(FamilyError::client_param(
                "spec_id",
                format!(
                    "question {} has {keys} options, and this model has letters for {letters}. Use a spec with at most {letters} options in a question.",
                    q.id
                ),
            ));
        }
        if a.options.windows(2).any(|w| w[0] >= w[1]) || a.options.iter().any(|&j| j >= keys) {
            return Err(FamilyError::internal(format!(
                "the options of question {} are not increasing positions below {keys}",
                q.id
            )));
        }
    }
    Ok(())
}

/// Plan a decision read. `case_media` are the objects of the case turn, in order (spec 11.11, "Media in a decision").
pub(crate) fn decision_read(
    family: &Qwen4Family,
    input: &DecisionInput<'_>,
    case_media: &[ObjectRef],
) -> Result<Box<dyn ReadPlan>, FamilyError> {
    check_asked(family, input.spec, input.asked)?;
    match input.context {
        Some((c, rendering)) if queue_call(c).is_some() => {
            // spec 11.11, "Media in a decision": the case of a queue read is the result of its call, so the read holds
            // no image.
            if let Some(part) = family.image_parts(c)?.first() {
                return Err(FamilyError::client_param(
                    part.param(),
                    "nothing ran: a queue read of Qwen4 holds no image. Send the decision with a context that is not \
                     a queue, or with no image in the context.",
                ));
            }
            if !case_media.is_empty() {
                return Err(FamilyError::client_param(
                    case_param(0),
                    "nothing ran: the case of a queue read is the result of its call, which holds no image. Send the \
                     decision with no case_media, or with a context that is not a queue.",
                ));
            }
            queue_plan(family, input, c, rendering)
        }
        _ => plain_plan(family, input, case_media),
    }
}

fn case_param(i: usize) -> String {
    format!("case_media[{i}]")
}

/// The image parts of the case turn at message `message`, one for each object of `case_media`, in order. An object of
/// a media type that the family does not read is a client error that names it. The case turn is not a message of the
/// request, so an error of a case part names `case_media[i]` (`case_param`), never `ImagePart::param`.
fn case_parts(message: usize, case_media: &[ObjectRef]) -> Result<Vec<ImagePart>, FamilyError> {
    case_media
        .iter()
        .enumerate()
        .map(|(i, object)| {
            if !crate::media::MEDIA_INPUTS.contains(&object.mime.as_str()) {
                return Err(FamilyError::client_param(
                    case_param(i),
                    format!(
                        "nothing ran: Qwen4 reads {}, not {}. Send one of those.",
                        crate::media::MEDIA_INPUTS.join(" and "),
                        object.mime
                    ),
                ));
            }
            Ok(ImagePart {
                message,
                part: i,
                id: object.id.clone(),
                mime: object.mime.clone(),
            })
        })
        .collect()
}

/// The case turn: a user message of one image part for each object of `case`, then the label and the case as one
/// text part. With no image it is a user message of the text alone, as before.
fn case_value(text: &str, case: &[ImagePart]) -> Value {
    if case.is_empty() {
        return turn_value("user", text);
    }
    let part = |kind: &str| {
        let mut item = Map::new();
        item.insert("type".to_owned(), Value::String(kind.to_owned()));
        item
    };
    let mut content: Vec<Value> = case.iter().map(|_| Value::Object(part("image"))).collect();
    let mut words = part("text");
    words.insert("text".to_owned(), Value::String(text.to_owned()));
    content.push(Value::Object(words));
    let mut obj = Map::new();
    obj.insert("role".to_owned(), Value::String("user".to_owned()));
    obj.insert("content".to_owned(), Value::Array(content));
    Value::Object(obj)
}

/// The prefix of a plain read after its context, and the input of each image of the case. `tokens` hold one
/// `<|image_pad|>` for each image of the read: those of the context first, then those of the case. Each becomes the
/// positions of its image, as in a rendering. The expanded tokens must begin with `context`. A read with no image keeps
/// its tokens.
fn expand_read(
    family: &Qwen4Family,
    tokens: &[u32],
    context: &[u32],
    context_parts: &[ImagePart],
    case: &[ImagePart],
) -> Result<(Vec<u32>, Vec<MediaInput>), FamilyError> {
    let (expanded, spans) = if context_parts.is_empty() && case.is_empty() {
        (tokens.to_vec(), Vec::new())
    } else {
        let parts: Vec<ImagePart> = context_parts.iter().chain(case).cloned().collect();
        let counts = context_parts
            .iter()
            .map(|part| family.grid_named(part, &part.param()))
            .chain(
                case.iter()
                    .enumerate()
                    .map(|(j, part)| family.grid_named(part, &case_param(j))),
            )
            .map(|grid| Ok(grid?.tokens()))
            .collect::<Result<Vec<_>, FamilyError>>()?;
        let placeholders = Rendering {
            tokens: tokens.to_vec(),
            end: tokens.len(),
            boundaries: Vec::new(),
            control_text: Vec::new(),
            media: Vec::new(),
        };
        let expanded = expand_image_placeholders(placeholders, family.image_pad()?, &parts, &counts)?;
        (expanded.tokens, expanded.media)
    };
    if !expanded.starts_with(context) {
        return Err(FamilyError::internal(
            "the read does not extend the rendering of its context. The rendering is not the context's.",
        ));
    }
    let case_spans = &spans[spans.len() - case.len()..];
    if case_spans.iter().any(|span| span.first < context.len()) {
        return Err(FamilyError::internal(
            "an image of the case is inside the tokens of the context. The rendering is not the context's.",
        ));
    }
    let media = case_spans
        .iter()
        .enumerate()
        .map(|(j, span)| family.media_input_named(span, &case_param(j)))
        .collect::<Result<Vec<_>, FamilyError>>()?;
    Ok((expanded[context.len()..].to_vec(), media))
}

fn context_tokens<'a>(input: &DecisionInput<'a>) -> &'a [u32] {
    match input.context {
        Some((_, r)) => &r.tokens[..r.end],
        None => &[],
    }
}

fn context_messages(input: &DecisionInput<'_>) -> Result<(Vec<Value>, Option<Vec<Value>>), FamilyError> {
    match input.context {
        Some((c, _)) => {
            let msgs = c
                .messages
                .iter()
                .enumerate()
                .map(|(i, m)| message_value(m, i))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((msgs, tools_value(&c.tools)))
        }
        None => Ok((Vec::new(), None)),
    }
}

// ---------------------------------------------------------------- a plain read

struct PlainPlan {
    prefix: Vec<u32>,
    rendered_hash: String,
    steps: Vec<(Vec<u32>, Vec<u32>)>,
    cursor: Cursor,
    control_text: Vec<ControlHit>,
    /// The record and the rows of each image of the case.
    media: Vec<MediaInput>,
}

fn plain_plan(
    family: &Qwen4Family,
    input: &DecisionInput<'_>,
    case_media: &[ObjectRef],
) -> Result<Box<dyn ReadPlan>, FamilyError> {
    let spec = spec_layer(input.spec)?;
    let case_turn = format!("{}:\n{}", input.spec.input_label, input.case);
    let mut control_text = hits_of(family, "spec", &spec.client);
    control_text.extend(family.hits("spec", &input.spec.input_label));
    control_text.extend(family.hits("case", input.case));

    // Match the context's own thinking effort so the prepended system instruction stays identical and the read
    // extends the context's tokens; then append a closed-thinking assistant turn (`<think></think>`) for the read.
    let context_thinking = input.context.is_some_and(|(c, _)| c.thinking);
    let (mut messages, tools) = context_messages(input)?;
    messages.push(turn_value("user", &spec.text));
    // spec 11.11, "Media in a decision": the case turn holds each object of case_media in order, then its text.
    let case = case_parts(messages.len(), case_media)?;
    messages.push(case_value(&case_turn, &case));
    let mut segs = Qwen4ChatEncoder::encode(&messages, tools.as_deref(), encode_options(context_thinking, false))
        .map_err(refusal)?;
    push_special(&mut segs, format!("{IM_START}assistant\n"));
    push_special(&mut segs, THINK_OPEN);
    push_special(&mut segs, THINK_CLOSE);
    let prompt = family.tokenize_segments(&segs)?;

    let answer_ids = family.tokenizer().tokenize_segment(ANSWER, false).map_err(refusal)?;
    let mut base = prompt.ids;
    base.extend_from_slice(&answer_ids);
    let context_parts = match input.context {
        Some((c, _)) => family.image_parts(c)?,
        None => Vec::new(),
    };
    let (mut prefix, media) = expand_read(family, &base, context_tokens(input), &context_parts, &case)?;
    family.tweak(Site::Prefix, &mut prefix);

    let mut steps = Vec::new();
    for a in input.asked {
        let q = &input.spec.questions[a.question];
        let suffix = question_suffix(a.question + 1, &q.instructions);
        let ids = family
            .tokenizer()
            .tokenize_segment(&format!("{ANSWER}{suffix}"), false)
            .map_err(refusal)?;
        if !ids.starts_with(&answer_ids) {
            return Err(FamilyError::internal(
                "the question suffix changes the tokens of the case. The rendering has a token border it cannot keep.",
            ));
        }
        let mut feed = ids[answer_ids.len()..].to_vec();
        family.tweak(Site::Feed, &mut feed);
        steps.push((feed, a.options.iter().map(|&j| family.letters[j]).collect()));
    }
    // spec 11.11, "Media in a decision": the hash covers the text, then the id of each image of the read in order.
    let mut rendered_text = format!("{}{ANSWER}", prompt.text);
    for part in context_parts.iter().chain(&case) {
        rendered_text.push('\n');
        rendered_text.push_str(&part.id);
    }
    Ok(Box::new(PlainPlan {
        prefix,
        rendered_hash: content_id(rendered_text.as_bytes()),
        steps,
        cursor: Cursor::new(),
        control_text,
        media,
    }))
}

impl ReadPlan for PlainPlan {
    fn prefix(&self) -> &[u32] {
        &self.prefix
    }

    fn control_text(&self) -> &[ControlHit] {
        &self.control_text
    }

    fn media(&self) -> Vec<MediaInput> {
        self.media.clone()
    }

    fn advance(&mut self, last: Option<&[f64]>) -> Result<Advance, FamilyError> {
        self.cursor.accept(last)?;
        let Some((feed, letters)) = self.steps.get(self.cursor.given) else {
            return Ok(self.cursor.done(self.rendered_hash.clone()));
        };
        let step = ReadStep {
            question: self.cursor.given,
            continues: Continues::Prefix,
            feed: feed.clone(),
            letters: letters.clone(),
        };
        Ok(self.cursor.step(step))
    }
}

// ---------------------------------------------------------------- a queue read

struct QueueStep {
    slot: usize,
    id: String,
    options: Vec<usize>,
}

struct QueuePlan {
    tokenizer: Arc<Tokenizer>,
    #[cfg(test)]
    hook: Option<HookFn>,
    prefix: Vec<u32>,
    /// All rendered text before the `<function=...>` data body.
    prefix_text: String,
    /// The `<function=...>` data body written so far (tokenized with `allow_special = false`).
    call_body: String,
    /// The tokens of `call_body`.
    call_tokens: Vec<u32>,
    bare_letters: Vec<u32>,
    steps: Vec<QueueStep>,
    cursor: Cursor,
    control_text: Vec<ControlHit>,
}

fn answer_keys(c: &Context) -> Vec<&str> {
    let Some(tool) = queue_tool(c) else {
        return Vec::new();
    };
    let props = tool.input_schema.get("properties").unwrap_or(&Value::Null);
    match &props["answers"]["properties"] {
        Value::Object(map) => map.keys().map(String::as_str).collect(),
        _ => Vec::new(),
    }
}

fn queue_plan(
    family: &Qwen4Family,
    input: &DecisionInput<'_>,
    c: &Context,
    rendering: &Rendering,
) -> Result<Box<dyn ReadPlan>, FamilyError> {
    let questions: Vec<(&str, usize)> = input
        .asked
        .iter()
        .map(|a| {
            let q = &input.spec.questions[a.question];
            (q.id.as_str(), q.answer_keys().len())
        })
        .collect();
    check_queue_schema(c, &questions)?;
    let schema_order = answer_keys(c);
    let mut order: Vec<usize> = (0..input.asked.len()).collect();
    order.sort_by_key(|&slot| {
        let id = input.spec.questions[input.asked[slot].question].id.as_str();
        schema_order
            .iter()
            .position(|k| *k == id)
            .expect("check_queue_schema found the property")
    });

    let (mut messages, tools) = context_messages(input)?;
    messages.push(turn_value("tool", input.case));
    let mut segs =
        Qwen4ChatEncoder::encode(&messages, tools.as_deref(), encode_options(c.thinking, false)).map_err(refusal)?;
    push_special(&mut segs, format!("{IM_START}assistant\n"));
    push_special(&mut segs, THINK_OPEN);
    push_special(&mut segs, THINK_CLOSE);
    push_special(&mut segs, format!("{TOOL_CALL_OPEN}\n"));
    let head = family.tokenize_segments(&segs)?;

    let queue_name = c.queue.as_deref().expect("a queue context names its queue");
    let call_body = format!("<function={queue_name}>\n<parameter=answers>\n");
    let call_tokens = family
        .tokenizer()
        .tokenize_segment(&call_body, false)
        .map_err(refusal)?;
    let mut tokens = head.ids;
    tokens.extend_from_slice(&call_tokens);
    let context = &rendering.tokens[..rendering.end];
    if !tokens.starts_with(context) {
        return Err(FamilyError::internal(
            "the queue read does not extend the rendering of its context. The rendering is not the context's.",
        ));
    }
    let mut prefix = tokens[context.len()..].to_vec();
    family.tweak(Site::Prefix, &mut prefix);

    let steps = order
        .into_iter()
        .map(|slot| {
            let id = input.spec.questions[input.asked[slot].question].id.clone();
            check_text(&id).map_err(refusal)?;
            Ok(QueueStep {
                slot,
                id,
                options: input.asked[slot].options.clone(),
            })
        })
        .collect::<Result<_, FamilyError>>()?;
    Ok(Box::new(QueuePlan {
        tokenizer: family.shared_tokenizer(),
        #[cfg(test)]
        hook: family.hook,
        prefix,
        prefix_text: head.text,
        call_body,
        call_tokens,
        bare_letters: family.bare_letters.clone(),
        steps,
        cursor: Cursor::new(),
        control_text: family.hits("case", input.case),
    }))
}

impl QueuePlan {
    #[cfg_attr(not(test), allow(unused_variables))]
    fn tweak(&self, site: Site, tokens: &mut [u32]) {
        #[cfg(test)]
        if let Some(hook) = self.hook {
            hook(site, tokens);
        }
    }
}

impl ReadPlan for QueuePlan {
    fn prefix(&self) -> &[u32] {
        &self.prefix
    }

    fn control_text(&self) -> &[ControlHit] {
        &self.control_text
    }

    fn advance(&mut self, last: Option<&[f64]>) -> Result<Advance, FamilyError> {
        let last = self.cursor.accept(last)?;
        let mut chosen = None;
        if let Some(last) = last {
            let before = &self.steps[self.cursor.given - 1];
            let best = (0..last.len()).fold(0, |b, i| if last[i] > last[b] { i } else { b });
            self.call_body.push(letter(before.options[best]));
            self.call_body.push('"');
            chosen = Some(self.bare_letters[before.options[best]]);
        }
        let Some(step) = self.steps.get(self.cursor.given) else {
            let hash = content_id(format!("{}{}", self.prefix_text, self.call_body).as_bytes());
            return Ok(self.cursor.done(hash));
        };
        self.call_body
            .push_str(if self.cursor.given == 0 { "{\"" } else { ", \"" });
        self.call_body.push_str(&step.id);
        self.call_body.push_str("\": \"");
        let ids = self
            .tokenizer
            .tokenize_segment(&self.call_body, false)
            .map_err(refusal)?;
        if !ids.starts_with(&self.call_tokens) {
            return Err(FamilyError::internal(
                "the queue call changes the tokens before it. The rendering has a token border it cannot keep.",
            ));
        }
        let mut feed = ids[self.call_tokens.len()..].to_vec();
        if let Some(letter) = chosen
            && feed.first() != Some(&letter)
        {
            return Err(FamilyError::internal(
                "the letter that was read is not the token that the text gives. The queue call has a token border it cannot keep.",
            ));
        }
        self.call_tokens = ids;
        self.tweak(Site::Feed, &mut feed);
        let letters = step.options.iter().map(|&j| self.bare_letters[j]).collect();
        let step = ReadStep {
            question: step.slot,
            continues: Continues::PreviousStep,
            feed,
            letters,
        };
        Ok(self.cursor.step(step))
    }
}
