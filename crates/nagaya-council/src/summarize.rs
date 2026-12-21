//! Pure request validation, context flattening, token-budget chunking, and deterministic `rendition_id` derivation
//! for `POST /nagaya/v1/analysis/summarize` (spec 11.20, Proposed).

use gogi_proto::canon::content_id;
use gogi_proto::context::Context;
use gogi_proto::identity::{Class, ServedModel};
use gogi_proto::layer_loop::Loop as LayerLoop;
use gogi_proto::message::{Content, Part, Role};
use gogi_proto::objects::mime_problem;
use gogi_proto::{Invalid, content_id_problem};
use serde::{Deserialize, Serialize};

/// Canonical section keys returned when `shape == "sections"`.
pub const SECTION_KEYS: [&str; 4] = ["overview", "key_points", "timeline", "open_questions"];

/// Default layer loop selected by `loop: true` on a 24-layer LFM3 model.
pub const DEFAULT_LFM3_LOOP: LayerLoop = LayerLoop {
    start: 6,
    end: 10,
    count: 2,
};

/// UTF-8 text object media types accepted in addition to a served model's `media.inputs`.
pub const TEXT_OBJECT_MIMES: [&str; 3] = ["text/plain", "text/markdown", "application/json"];

/// Maximum number of inputs allowed in one summarize request.
pub const MAX_INPUTS: usize = 64;

/// Maximum byte length of `focus`.
pub const MAX_FOCUS_BYTES: usize = 512;

/// Minimum allowed `window_s`.
pub const MIN_WINDOW_S: f64 = 5.0;

/// Maximum allowed `window_s`.
pub const MAX_WINDOW_S: f64 = 40.0;

/// Default `window_s` when windowing triggers.
pub const DEFAULT_WINDOW_S: f64 = 30.0;

/// Default request timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Token headroom reserved during single-pass eligibility checks.
pub const SINGLE_PASS_HEADROOM: usize = 256;

/// Upper bound on tokens per map chunk.
pub const MAX_CHUNK_TOKENS: usize = 16_384;

/// BLAKE3 derive-key context string for `rendition_id`.
pub const RENDITION_DERIVE_KEY: &str = "nagaya summarize rendition v1";

/// Prompt schema version folded into `rendition_id`.
pub const PROMPT_SCHEMA_VERSION: &str = "v1";

/// Output shape of a summarize reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummarizeShape {
    Brief,
    #[default]
    Bullets,
    Sections,
}

impl SummarizeShape {
    pub fn as_str(self) -> &'static str {
        match self {
            SummarizeShape::Brief => "brief",
            SummarizeShape::Bullets => "bullets",
            SummarizeShape::Sections => "sections",
        }
    }

    /// Default `max_tokens` when the request omits it.
    pub fn default_max_tokens(self) -> u32 {
        match self {
            SummarizeShape::Brief => 160,
            SummarizeShape::Bullets => 384,
            SummarizeShape::Sections => 512,
        }
    }
}

/// Optional `loop` request member: a boolean toggle or an explicit `{start, end, count}` span.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LoopSpec {
    Bool(bool),
    Explicit { start: u32, end: u32, count: u32 },
}

/// One input item in a summarize request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarizeInput {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Object {
        id: String,
        mime: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Context {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
}

/// Wire body for `POST /nagaya/v1/analysis/summarize`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SummarizeRequest {
    pub model: String,
    pub inputs: Vec<SummarizeInput>,
    #[serde(default)]
    pub shape: SummarizeShape,
    #[serde(default)]
    pub focus: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub window_s: Option<f64>,
    #[serde(default)]
    pub beats: Option<Vec<f64>>,
    #[serde(rename = "loop", default)]
    pub layer_loop: Option<LoopSpec>,
    #[serde(default)]
    pub cite: bool,
    #[serde(default)]
    pub audio_out: bool,
    #[serde(default)]
    pub keep_record: bool,
    #[serde(default)]
    pub class: Option<Class>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Structured sections returned when `shape == "sections"`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummarizeSections {
    pub overview: String,
    pub key_points: String,
    pub timeline: String,
    pub open_questions: String,
}

/// One supporting source entry for a grounded claim.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClaimSource {
    pub input: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_s: Option<f64>,
    pub score: f64,
}

/// One attributed claim returned when `cite == true`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    pub text: String,
    pub grounded: bool,
    pub sources: Vec<ClaimSource>,
}

/// Sealed spoken briefing returned when `audio_out == true`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioOutput {
    pub id: String,
    pub mime: String,
    pub duration_s: f64,
}

/// Execution counts reported in every summarize reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummarizeUsage {
    pub windows: usize,
    pub chunks: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ms: u64,
}

/// Wire reply for `POST /nagaya/v1/analysis/summarize`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SummarizeReply {
    pub model: String,
    pub rendition_id: String,
    pub shape: SummarizeShape,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sections: Option<SummarizeSections>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claims: Option<Vec<Claim>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioOutput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_id: Option<String>,
    pub usage: SummarizeUsage,
}

/// Resolved, validated parameters extracted from a [`SummarizeRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedSummarize {
    pub shape: SummarizeShape,
    pub max_tokens: u32,
    pub resolved_loop: Option<LayerLoop>,
    pub class: Class,
    pub priority: i32,
    pub timeout_ms: u64,
}

/// True when `mime` is one of the UTF-8 text object types accepted directly by summarize.
pub fn is_text_object_mime(mime: &str) -> bool {
    TEXT_OBJECT_MIMES.contains(&mime)
}

/// Validate a summarize request against `served`.
pub fn validate_request(req: &SummarizeRequest, served: &ServedModel) -> Result<ValidatedSummarize, Invalid> {
    if req.inputs.is_empty() || req.inputs.len() > MAX_INPUTS {
        return Err(Invalid::param(
            "inputs",
            format!(
                "nothing ran: inputs has {} items; send 1 to {MAX_INPUTS} items",
                req.inputs.len()
            ),
        ));
    }
    for (i, input) in req.inputs.iter().enumerate() {
        match input {
            SummarizeInput::Text { .. } => {}
            SummarizeInput::Object { id, mime, .. } => {
                if let Some(problem) = content_id_problem(id) {
                    return Err(Invalid::param(
                        format!("inputs[{i}].id"),
                        format!("nothing ran: inputs[{i}].id {problem}"),
                    ));
                }
                if let Some(problem) = mime_problem(mime) {
                    return Err(Invalid::param(
                        format!("inputs[{i}].mime"),
                        format!("nothing ran: inputs[{i}].mime {problem}"),
                    ));
                }
                if !is_text_object_mime(mime) && !served.reads(mime) {
                    return Err(Invalid::param(
                        format!("inputs[{i}].mime"),
                        format!(
                            "nothing ran: inputs[{i}].mime is {mime}, which {} does not read; send a supported media type or UTF-8 text object ({})",
                            served.model,
                            TEXT_OBJECT_MIMES.join(", ")
                        ),
                    ));
                }
            }
            SummarizeInput::Context { id, .. } => {
                if let Some(problem) = content_id_problem(id) {
                    return Err(Invalid::param(
                        format!("inputs[{i}].id"),
                        format!("nothing ran: inputs[{i}].id {problem}"),
                    ));
                }
            }
        }
    }

    if let Some(focus) = &req.focus
        && focus.len() > MAX_FOCUS_BYTES
    {
        return Err(Invalid::param(
            "focus",
            format!(
                "nothing ran: focus is {} bytes; keep focus at most {MAX_FOCUS_BYTES} bytes",
                focus.len()
            ),
        ));
    }

    if let Some(window_s) = req.window_s
        && !(window_s.is_finite() && (MIN_WINDOW_S..=MAX_WINDOW_S).contains(&window_s))
    {
        return Err(Invalid::param(
            "window_s",
            format!("nothing ran: window_s is {window_s}; send a finite number in {MIN_WINDOW_S}..={MAX_WINDOW_S}"),
        ));
    }

    if let Some(beats) = &req.beats {
        for (i, &beat) in beats.iter().enumerate() {
            if !(beat.is_finite() && beat >= 0.0) {
                return Err(Invalid::param(
                    "beats",
                    format!("nothing ran: beats[{i}] is {beat}; every beat must be a finite number >= 0.0"),
                ));
            }
        }
        for (i, pair) in beats.windows(2).enumerate() {
            if pair[1] <= pair[0] {
                return Err(Invalid::param(
                    "beats",
                    format!(
                        "nothing ran: beats[{i}] ({}) is not strictly before beats[{}] ({}); send strictly rising timestamps",
                        pair[0],
                        i + 1,
                        pair[1]
                    ),
                ));
            }
        }
    }

    let max_tokens = req.max_tokens.unwrap_or_else(|| req.shape.default_max_tokens());
    if max_tokens == 0 || u64::from(max_tokens) > served.limits.context_tokens {
        return Err(Invalid::param(
            "max_tokens",
            format!(
                "nothing ran: max_tokens is {max_tokens}; send 1 to {}",
                served.limits.context_tokens
            ),
        ));
    }

    if req.audio_out && !served.writes("audio/wav") {
        return Err(Invalid::param(
            "audio_out",
            format!(
                "nothing ran: audio_out is true, and {} does not write audio/wav",
                served.model
            ),
        ));
    }

    let resolved_loop = match req.layer_loop {
        None | Some(LoopSpec::Bool(false)) => None,
        Some(LoopSpec::Bool(true)) => {
            DEFAULT_LFM3_LOOP.check(served)?;
            Some(DEFAULT_LFM3_LOOP)
        }
        Some(LoopSpec::Explicit { start, end, count }) => {
            let spec = LayerLoop { start, end, count };
            spec.check(served)?;
            Some(spec)
        }
    };

    Ok(ValidatedSummarize {
        shape: req.shape,
        max_tokens,
        resolved_loop,
        class: req.class.unwrap_or(Class::Batch),
        priority: req.priority.unwrap_or(0),
        timeout_ms: req.timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS),
    })
}

/// Decode a UTF-8 text object payload, returning a 400-style error naming `inputs[input_index]` on invalid UTF-8.
pub fn read_text_object(bytes: &[u8], input_index: usize) -> Result<&str, Invalid> {
    std::str::from_utf8(bytes).map_err(|err| {
        Invalid::param(
            format!("inputs[{input_index}]"),
            format!(
                "nothing ran: inputs[{input_index}] is not valid UTF-8 at byte {}: {err}. Store valid UTF-8 text",
                err.valid_up_to()
            ),
        )
    })
}

/// One ordered element produced by flattening a context record into summarize prompt parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlatPart {
    Text(String),
    Object { id: String, mime: String },
}

fn flush_text(out: &mut Vec<FlatPart>, buf: &mut String) {
    if !buf.is_empty() {
        out.push(FlatPart::Text(std::mem::take(buf)));
    }
}

/// Deterministically flatten a context record into ordered text and media object parts.
pub fn flatten_context(context: &Context) -> Vec<FlatPart> {
    let mut out = Vec::new();
    let mut buf = String::new();

    for msg in &context.messages {
        if !buf.is_empty() && !buf.ends_with('\n') {
            buf.push('\n');
        }
        match (msg.role, msg.tool_call_id.as_deref(), msg.is_error) {
            (Role::Tool, Some(id), true) => {
                buf.push_str(&format!("[tool_error id={id}]\n"));
            }
            (Role::Tool, Some(id), false) => {
                buf.push_str(&format!("[tool_result id={id}]\n"));
            }
            (role, _, _) => {
                buf.push_str(&format!("[{}]\n", role.as_str()));
            }
        }
        if let Some(reasoning) = &msg.reasoning
            && !reasoning.is_empty()
        {
            buf.push_str("[reasoning]\n");
            buf.push_str(reasoning);
            if !reasoning.ends_with('\n') {
                buf.push('\n');
            }
        }
        match &msg.content {
            Some(Content::Text(text)) => {
                buf.push_str(text);
                if !text.ends_with('\n') {
                    buf.push('\n');
                }
            }
            Some(Content::Parts(parts)) => {
                for part in parts {
                    match part {
                        Part::Text { text } => buf.push_str(text),
                        Part::Object { id, mime } => {
                            flush_text(&mut out, &mut buf);
                            out.push(FlatPart::Object {
                                id: id.clone(),
                                mime: mime.clone(),
                            });
                        }
                        Part::Cartridge { id, .. } => {
                            buf.push_str(&format!("[cartridge {id}]"));
                        }
                    }
                }
                if !buf.is_empty() && !buf.ends_with('\n') {
                    buf.push('\n');
                }
            }
            None => {}
        }
        for call in &msg.tool_calls {
            let input_json = serde_json::to_string(&call.input).expect("tool call input is JSON");
            buf.push_str(&format!("[tool_call {} id={}] {input_json}\n", call.name, call.id));
        }
    }
    flush_text(&mut out, &mut buf);
    out
}

/// True when `prompt_tokens + max_tokens + SINGLE_PASS_HEADROOM <= context_tokens`.
pub fn fits_single_pass(prompt_tokens: usize, max_tokens: usize, context_tokens: usize) -> bool {
    prompt_tokens
        .saturating_add(max_tokens)
        .saturating_add(SINGLE_PASS_HEADROOM)
        <= context_tokens
}

/// Per-chunk token budget: `min(16_384, context_tokens / 2)`, at least 1.
pub fn chunk_budget(context_tokens: usize) -> usize {
    (context_tokens / 2).clamp(1, MAX_CHUNK_TOKENS)
}

/// One atomic item fed to [`plan_chunks`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkItem {
    pub input_index: usize,
    pub start_s: Option<f64>,
    pub end_s: Option<f64>,
    pub tokens: usize,
    pub text: Option<String>,
}

/// One greedily packed chunk for Map-Reduce execution.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedChunk {
    pub items: Vec<ChunkItem>,
    pub tokens: usize,
    pub inputs: Vec<usize>,
    pub start_s: Option<f64>,
    pub end_s: Option<f64>,
}

type TokenCounter<'a> = &'a dyn Fn(&str) -> usize;
type SplitFallback<'a> = &'a dyn Fn(&str, usize, TokenCounter<'_>, &mut Vec<String>);

fn split_by_chars(text: &str, budget: usize, count_tokens: TokenCounter<'_>, out: &mut Vec<String>) {
    let mut rest = text;
    while !rest.is_empty() {
        if count_tokens(rest) <= budget {
            out.push(rest.to_string());
            break;
        }
        let boundaries: Vec<usize> = rest
            .char_indices()
            .skip(1)
            .map(|(idx, _)| idx)
            .chain(std::iter::once(rest.len()))
            .collect();
        let mut lo = 0usize;
        let mut hi = boundaries.len();
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if count_tokens(&rest[..boundaries[mid - 1]]) <= budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        // Always take at least one character to guarantee forward progress.
        let end = boundaries[lo.saturating_sub(1)];
        out.push(rest[..end].to_string());
        rest = &rest[end..];
    }
}

fn pack_segments<'a>(
    segments: impl Iterator<Item = &'a str>,
    sep: &str,
    budget: usize,
    count_tokens: TokenCounter<'_>,
    fallback: SplitFallback<'_>,
    out: &mut Vec<String>,
) {
    let mut current = String::new();
    for seg in segments {
        if count_tokens(seg) > budget {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            fallback(seg, budget, count_tokens, out);
            continue;
        }
        if current.is_empty() {
            current.push_str(seg);
        } else {
            let mut candidate = String::with_capacity(current.len() + sep.len() + seg.len());
            candidate.push_str(&current);
            candidate.push_str(sep);
            candidate.push_str(seg);
            if count_tokens(&candidate) <= budget {
                current = candidate;
            } else {
                out.push(std::mem::replace(&mut current, seg.to_string()));
            }
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
}

fn split_by_whitespace(text: &str, budget: usize, count_tokens: TokenCounter<'_>, out: &mut Vec<String>) {
    pack_segments(text.split_whitespace(), " ", budget, count_tokens, &split_by_chars, out);
}

fn split_by_lines(text: &str, budget: usize, count_tokens: TokenCounter<'_>, out: &mut Vec<String>) {
    pack_segments(text.split('\n'), "\n", budget, count_tokens, &split_by_whitespace, out);
}

/// Split text cleanly at paragraph (`\n\n`), line (`\n`), whitespace, or UTF-8 char boundaries so each item fits
/// `<= budget` tokens.
pub fn split_text_paragraphs(
    input_index: usize,
    text: &str,
    budget: usize,
    count_tokens: &dyn Fn(&str) -> usize,
) -> Vec<ChunkItem> {
    if text.is_empty() {
        return Vec::new();
    }
    let budget = budget.max(1);
    let mut pieces = Vec::new();
    pack_segments(
        text.split("\n\n"),
        "\n\n",
        budget,
        count_tokens,
        &split_by_lines,
        &mut pieces,
    );
    pieces
        .into_iter()
        .map(|piece| {
            let tokens = count_tokens(&piece);
            ChunkItem {
                input_index,
                start_s: None,
                end_s: None,
                tokens,
                text: Some(piece),
            }
        })
        .collect()
}

fn finalize_chunk(items: Vec<ChunkItem>) -> PlannedChunk {
    let mut tokens = 0usize;
    let mut inputs = Vec::new();
    let mut start_s: Option<f64> = None;
    let mut end_s: Option<f64> = None;
    for item in &items {
        tokens = tokens.saturating_add(item.tokens);
        if !inputs.contains(&item.input_index) {
            inputs.push(item.input_index);
        }
        if let Some(s) = item.start_s {
            start_s = Some(match start_s {
                Some(prev) => prev.min(s),
                None => s,
            });
        }
        if let Some(e) = item.end_s {
            end_s = Some(match end_s {
                Some(prev) => prev.max(e),
                None => e,
            });
        }
    }
    PlannedChunk {
        items,
        tokens,
        inputs,
        start_s,
        end_s,
    }
}

/// Greedily pack consecutive items up to `budget` tokens without reordering. An oversized single item gets its own
/// solo chunk.
pub fn plan_chunks(items: &[ChunkItem], budget: usize) -> Vec<PlannedChunk> {
    let budget = budget.max(1);
    let mut chunks = Vec::new();
    let mut current: Vec<ChunkItem> = Vec::new();
    let mut current_tokens = 0usize;

    for item in items {
        if !current.is_empty() && current_tokens.saturating_add(item.tokens) > budget {
            chunks.push(finalize_chunk(std::mem::take(&mut current)));
            current_tokens = 0;
        }
        current_tokens = current_tokens.saturating_add(item.tokens);
        current.push(item.clone());
        if item.tokens > budget {
            chunks.push(finalize_chunk(std::mem::take(&mut current)));
            current_tokens = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(finalize_chunk(current));
    }
    chunks
}

/// Normalized identity record of one input for `rendition_id` derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenditionInput {
    pub kind: &'static str,
    pub content_id: String,
    pub mime: Option<String>,
    pub label: Option<String>,
}

impl RenditionInput {
    pub fn text(text: &str, label: Option<String>) -> Self {
        Self {
            kind: "text",
            content_id: content_id(text.as_bytes()),
            mime: Some("text/plain".to_string()),
            label,
        }
    }

    pub fn object(id: impl Into<String>, mime: impl Into<String>, label: Option<String>) -> Self {
        Self {
            kind: "object",
            content_id: id.into(),
            mime: Some(mime.into()),
            label,
        }
    }

    pub fn context(context: &Context, label: Option<String>) -> Self {
        let record = gogi_proto::record::record_text(context);
        Self {
            kind: "context",
            content_id: content_id(record.as_bytes()),
            mime: None,
            label,
        }
    }
}

/// All inputs that determine a summarize `rendition_id` (spec 11.20).
#[derive(Clone, Debug, PartialEq)]
pub struct RenditionSpec<'a> {
    pub engine_identity_digest: &'a str,
    pub prompt_schema_version: &'a str,
    pub shape: SummarizeShape,
    pub focus: Option<&'a str>,
    pub resolved_loop: Option<LayerLoop>,
    pub window_s: Option<f64>,
    pub beats: Option<&'a [f64]>,
    pub inputs: &'a [RenditionInput],
    pub max_tokens: u32,
    pub cite: bool,
    pub audio_out: bool,
    pub ffmpeg_versions: &'a [&'a str],
}

fn put_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn put_str(hasher: &mut blake3::Hasher, s: &str) {
    put_bytes(hasher, s.as_bytes());
}

fn put_opt_str(hasher: &mut blake3::Hasher, s: Option<&str>) {
    match s {
        Some(v) => {
            hasher.update(&[1]);
            put_str(hasher, v);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

fn put_bool(hasher: &mut blake3::Hasher, v: bool) {
    hasher.update(&[u8::from(v)]);
}

fn put_u32(hasher: &mut blake3::Hasher, v: u32) {
    hasher.update(&v.to_le_bytes());
}

fn put_f64(hasher: &mut blake3::Hasher, v: f64) {
    let normalized = if v == 0.0 { 0.0 } else { v };
    hasher.update(&normalized.to_le_bytes());
}

fn put_opt_f64(hasher: &mut blake3::Hasher, v: Option<f64>) {
    match v {
        Some(x) => {
            hasher.update(&[1]);
            put_f64(hasher, x);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

/// Derive the deterministic `blake3:<64-hex>` rendition key for `spec`.
pub fn derive_rendition_id(spec: &RenditionSpec<'_>) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(RENDITION_DERIVE_KEY);
    put_str(&mut hasher, spec.engine_identity_digest);
    put_str(&mut hasher, spec.prompt_schema_version);
    put_str(&mut hasher, spec.shape.as_str());
    put_opt_str(&mut hasher, spec.focus);
    match spec.resolved_loop {
        Some(l) => {
            hasher.update(&[1]);
            put_u32(&mut hasher, l.start);
            put_u32(&mut hasher, l.end);
            put_u32(&mut hasher, l.count);
        }
        None => {
            hasher.update(&[0]);
        }
    }
    put_opt_f64(&mut hasher, spec.window_s);
    match spec.beats {
        Some(beats) => {
            hasher.update(&[1]);
            hasher.update(&(beats.len() as u64).to_le_bytes());
            for &b in beats {
                put_f64(&mut hasher, b);
            }
        }
        None => {
            hasher.update(&[0]);
        }
    }
    hasher.update(&(spec.inputs.len() as u64).to_le_bytes());
    for input in spec.inputs {
        put_str(&mut hasher, input.kind);
        put_str(&mut hasher, &input.content_id);
        put_opt_str(&mut hasher, input.mime.as_deref());
        put_opt_str(&mut hasher, input.label.as_deref());
    }
    put_u32(&mut hasher, spec.max_tokens);
    put_bool(&mut hasher, spec.cite);
    put_bool(&mut hasher, spec.audio_out);
    hasher.update(&(spec.ffmpeg_versions.len() as u64).to_le_bytes());
    for ver in spec.ffmpeg_versions {
        put_str(&mut hasher, ver);
    }
    format!("blake3:{}", hasher.finalize().to_hex())
}
