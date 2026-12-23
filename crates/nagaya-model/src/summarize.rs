//! Pure request validation, context flattening, token-budget chunking, and deterministic `rendition_id` derivation
//! for `POST /v1/nagaya/analysis/summarize` (spec 11.20).

use nagaya_api::canon::content_id;
use nagaya_api::context::Context;
use nagaya_api::identity::{Class, ServedModel};
use nagaya_api::layer_loop::Loop as LayerLoop;
use nagaya_api::message::{Content, Part, Role};
use nagaya_api::objects::mime_problem;
use nagaya_api::{Invalid, content_id_problem};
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
pub const PROMPT_SCHEMA_VERSION: &str = "v4";

/// Minimum speech-frame cap for `audio_out: true` briefings (100 frames = 8.0 s at 12.5 fps).
pub const MIN_AUDIO_OUT_FRAMES: usize = 100;

/// Maximum speech-frame cap for `audio_out: true` briefings (500 frames = 40.0 s at 12.5 fps).
pub const MAX_AUDIO_OUT_FRAMES: usize = 500;

/// Speech frames budgeted per whitespace-separated word of `summary` (12.5 fps).
pub const AUDIO_OUT_FRAMES_PER_WORD: usize = 8;

/// Fixed frame cushion added on top of the word-proportional `audio_out` budget.
pub const AUDIO_OUT_PAD_FRAMES: usize = 50;

/// Compute the proportional speech-frame ceiling for a summarize `audio_out: true` briefing.
pub fn audio_out_max_frames(summary: &str) -> usize {
    summary
        .split_whitespace()
        .count()
        .saturating_mul(AUDIO_OUT_FRAMES_PER_WORD)
        .saturating_add(AUDIO_OUT_PAD_FRAMES)
        .clamp(MIN_AUDIO_OUT_FRAMES, MAX_AUDIO_OUT_FRAMES)
}

/// Minimum posterior log-probability `ln P(yes | source)` required for a claim to count as supported (`P > 0.5`).
pub const POSTERIOR_YES_LOGPROB_FLOOR: f64 = -std::f64::consts::LN_2;

/// Minimum log-probability gain above the empty-input baseline required for a claim to count as grounded.
pub const MIN_GROUNDED_SCORE: f64 = 0.05;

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

/// Wire body for `POST /v1/nagaya/analysis/summarize`.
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

fn section_heading_match(line: &str) -> Option<&'static str> {
    let trimmed = line.trim();
    if !trimmed.starts_with('#') {
        return None;
    }
    let after_hashes = trimmed.trim_start_matches('#');
    if after_hashes.is_empty() || !after_hashes.starts_with(char::is_whitespace) {
        return None;
    }
    let title = after_hashes
        .trim()
        .trim_end_matches(':')
        .trim()
        .trim_end_matches('#')
        .trim()
        .to_ascii_lowercase();
    match title.as_str() {
        "overview" => Some("overview"),
        "key points" | "key_points" => Some("key_points"),
        "timeline" => Some("timeline"),
        "open questions" | "open_questions" => Some("open_questions"),
        _ => None,
    }
}

/// Strip leading blank lines and redundant leading Markdown headings that match `section_key`.
pub fn clean_section_body(section_key: &str, text: &str) -> String {
    let mut lines = text.lines().peekable();
    while let Some(&line) = lines.peek() {
        if line.trim().is_empty() || section_heading_match(line) == Some(section_key) {
            lines.next();
        } else {
            break;
        }
    }
    lines.collect::<Vec<_>>().join("\n").trim().to_owned()
}

/// Render structured sections as canonical Markdown without repeating leading section headings.
pub fn render_sections(sections: &SummarizeSections) -> String {
    format!(
        "## Overview\n{}\n\n## Key Points\n{}\n\n## Timeline\n{}\n\n## Open Questions\n{}",
        clean_section_body("overview", &sections.overview),
        clean_section_body("key_points", &sections.key_points),
        clean_section_body("timeline", &sections.timeline),
        clean_section_body("open_questions", &sections.open_questions),
    )
}

fn fence_marker(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start();
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let len = trimmed.chars().take_while(|&c| c == ch).count();
    (len >= 3).then_some((ch, len))
}

/// Parse Markdown with the four summarize headings into [`SummarizeSections`], stripping duplicate leading headings
/// and ignoring heading-like lines inside fenced code blocks.
pub fn parse_sections_markdown(text: &str) -> SummarizeSections {
    let mut current = 0usize;
    let mut buckets = [String::new(), String::new(), String::new(), String::new()];
    let mut saw_heading = false;
    let mut active_fence: Option<(char, usize)> = None;
    for line in text.lines() {
        if let Some((open_ch, open_len)) = active_fence {
            if let Some((ch, len)) = fence_marker(line)
                && ch == open_ch
                && len >= open_len
            {
                active_fence = None;
            }
        } else if let Some(marker) = fence_marker(line) {
            active_fence = Some(marker);
        } else if let Some(key) = section_heading_match(line) {
            current = match key {
                "overview" => 0,
                "key_points" => 1,
                "timeline" => 2,
                "open_questions" => 3,
                _ => unreachable!("section_heading_match returns only the 4 canonical keys"),
            };
            saw_heading = true;
            continue;
        }
        if !buckets[current].is_empty() {
            buckets[current].push('\n');
        }
        buckets[current].push_str(line);
    }
    if !saw_heading {
        buckets[0] = text.trim().to_owned();
    }
    SummarizeSections {
        overview: clean_section_body("overview", &buckets[0]),
        key_points: clean_section_body("key_points", &buckets[1]),
        timeline: clean_section_body("timeline", &buckets[2]),
        open_questions: clean_section_body("open_questions", &buckets[3]),
    }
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

/// Wire reply for `POST /v1/nagaya/analysis/summarize`.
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
        let record = nagaya_api::record::record_text(context);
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
    pub context_tokens: u64,
    pub decision_context_tokens: u64,
    pub text_tokens: u64,
    pub questions_per_spec: u64,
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

/// Maximum number of claims extracted and scored when `cite == true`.
pub const MAX_CLAIMS: usize = 32;

/// Maximum number of supporting sources returned per attributed claim.
pub const MAX_SOURCES_PER_CLAIM: usize = 3;

/// Metadata for one candidate source span `(input, start_s?, end_s?)` scored during provenance attribution.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceSpan {
    pub input: usize,
    pub start_s: Option<f64>,
    pub end_s: Option<f64>,
}

fn norm_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn opt_f64_cmp(a: Option<f64>, b: Option<f64>) -> std::cmp::Ordering {
    match (a, b) {
        (None, None) => std::cmp::Ordering::Equal,
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        (Some(x), Some(y)) => x.total_cmp(&y),
    }
}

fn strip_bullet_marker(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("+ "))
    {
        let cleaned = rest.trim();
        return (!cleaned.is_empty()).then_some(cleaned);
    }
    let digits = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits > 0 {
        let after_digits = &trimmed[digits..];
        let mut chars = after_digits.chars();
        if matches!(chars.next(), Some('.' | ')')) && chars.next().is_some_and(char::is_whitespace) {
            let cleaned = chars.as_str().trim();
            return (!cleaned.is_empty()).then_some(cleaned);
        }
    }
    None
}

fn is_abbreviation(candidate: &str) -> bool {
    let lower = candidate.to_ascii_lowercase();
    lower.ends_with("e.g.") || lower.ends_with("i.e.") || lower.ends_with("vs.")
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut start = 0usize;
        let mut iter = trimmed.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            if matches!(ch, '.' | '!' | '?') && iter.peek().is_some_and(|&(_, next)| next.is_ascii_whitespace()) {
                let end = idx + ch.len_utf8();
                let candidate = trimmed[start..end].trim();
                if !candidate.is_empty() && !is_abbreviation(candidate) {
                    out.push(candidate.to_owned());
                    start = end;
                }
            }
        }
        let tail = trimmed[start..].trim();
        if !tail.is_empty() {
            out.push(tail.to_owned());
        }
    }
    out
}

fn push_unique_claim(out: &mut Vec<String>, seen: &mut std::collections::HashSet<String>, claim: String) {
    if out.len() >= MAX_CLAIMS {
        return;
    }
    let trimmed = claim.trim();
    if !trimmed.is_empty() && trimmed.chars().any(char::is_alphanumeric) && seen.insert(trimmed.to_owned()) {
        out.push(trimmed.to_owned());
    }
}

/// Extract deduplicated claim strings from a finished summary (at most [`MAX_CLAIMS`]).
pub fn extract_claims(shape: SummarizeShape, summary: &str, sections: Option<&SummarizeSections>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    match shape {
        SummarizeShape::Bullets => {
            for line in summary.lines() {
                if let Some(item) = strip_bullet_marker(line) {
                    push_unique_claim(&mut out, &mut seen, item.to_owned());
                }
            }
            if out.is_empty() {
                for sentence in split_sentences(summary) {
                    push_unique_claim(&mut out, &mut seen, sentence);
                }
            }
        }
        SummarizeShape::Sections => {
            let bodies: Vec<&str> = match sections {
                Some(sec) => vec![
                    sec.overview.as_str(),
                    sec.key_points.as_str(),
                    sec.timeline.as_str(),
                    sec.open_questions.as_str(),
                ],
                None => vec![summary],
            };
            for body in bodies {
                for line in body.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    if let Some(item) = strip_bullet_marker(trimmed) {
                        push_unique_claim(&mut out, &mut seen, item.to_owned());
                    } else {
                        for sentence in split_sentences(trimmed) {
                            push_unique_claim(&mut out, &mut seen, sentence);
                        }
                    }
                }
            }
        }
        SummarizeShape::Brief => {
            for line in summary.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some(item) = strip_bullet_marker(trimmed) {
                    push_unique_claim(&mut out, &mut seen, item.to_owned());
                } else {
                    for sentence in split_sentences(trimmed) {
                        push_unique_claim(&mut out, &mut seen, sentence);
                    }
                }
            }
        }
    }
    out
}

/// Compute normalized binary log-probability `ln P(yes | {yes, no})` in log space.
pub fn binary_yes_logprob(lp_yes: f64, lp_no: f64) -> f64 {
    let max = lp_yes.max(lp_no);
    if !max.is_finite() {
        return f64::NEG_INFINITY;
    }
    let lse = max + ((lp_yes - max).exp() + (lp_no - max).exp()).ln();
    lp_yes - lse
}

/// Rank and deduplicate supporting sources for one claim against the empty-input baseline prior.
///
/// A source qualifies only when its posterior satisfies `source_yes_lp > POSTERIOR_YES_LOGPROB_FLOOR`
/// (`P(yes | source) > 0.5`) and its log-probability gain satisfies `score >= MIN_GROUNDED_SCORE`.
pub fn build_attributed_claim(claim_text: String, prior_yes_lp: f64, measurements: &[(SourceSpan, f64)]) -> Claim {
    let mut best: std::collections::BTreeMap<(usize, Option<u64>, Option<u64>), ClaimSource> =
        std::collections::BTreeMap::new();
    for (span, source_yes_lp) in measurements {
        if !source_yes_lp.is_finite() || *source_yes_lp <= POSTERIOR_YES_LOGPROB_FLOOR {
            continue;
        }
        let gain = norm_zero(source_yes_lp - prior_yes_lp);
        if !gain.is_finite() {
            continue;
        }
        let start_s = span.start_s.map(norm_zero);
        let end_s = span.end_s.map(norm_zero);
        let key = (span.input, start_s.map(f64::to_bits), end_s.map(f64::to_bits));
        match best.get_mut(&key) {
            Some(existing) if gain > existing.score => {
                existing.score = gain;
            }
            None => {
                best.insert(
                    key,
                    ClaimSource {
                        input: span.input,
                        start_s,
                        end_s,
                        score: gain,
                    },
                );
            }
            _ => {}
        }
    }
    let mut sources: Vec<ClaimSource> = best.into_values().filter(|s| s.score >= MIN_GROUNDED_SCORE).collect();
    sources.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.input.cmp(&b.input))
            .then_with(|| opt_f64_cmp(a.start_s, b.start_s))
            .then_with(|| opt_f64_cmp(a.end_s, b.end_s))
    });
    sources.truncate(MAX_SOURCES_PER_CLAIM);
    Claim {
        text: claim_text,
        grounded: !sources.is_empty(),
        sources,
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
    hasher.update(&spec.context_tokens.to_le_bytes());
    hasher.update(&spec.decision_context_tokens.to_le_bytes());
    hasher.update(&spec.text_tokens.to_le_bytes());
    hasher.update(&spec.questions_per_spec.to_le_bytes());
    format!("blake3:{}", hasher.finalize().to_hex())
}
