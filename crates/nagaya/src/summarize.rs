//! Deterministic multimodal summarize service (`POST /nagaya/v1/analysis/summarize`, spec 11.20).
//!
//! Resolves text, context records, and content-addressed media objects in memory (windowing long audio and video
//! soundtracks without writing temporary objects to `ObjectStore`), derives `rendition_id`, and executes either a
//! single pass (greedy generation or 4-question in-memory `describe` extraction for `shape: "sections"`) or
//! hierarchical batched Map-Reduce. Optionally seals a spoken `audio/wav` briefing when `audio_out: true`.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gogi_proto::Invalid;
use gogi_proto::context::Context;
use gogi_proto::decision::{DecisionRequest, ReadAnswer};
use gogi_proto::generation::GenerationRequest;
use gogi_proto::identity::{Capability, Class, ServedModel};
use gogi_proto::layer_loop::Loop as LayerLoop;
use nagaya_council::summarize::{
    AudioOutput, ChunkItem, Claim, FlatPart, PROMPT_SCHEMA_VERSION, RenditionInput, RenditionSpec, SourceSpan,
    SummarizeInput, SummarizeReply, SummarizeRequest, SummarizeSections, SummarizeShape, SummarizeUsage,
    ValidatedSummarize, binary_yes_logprob, build_attributed_claim, chunk_budget, clean_section_body,
    derive_rendition_id, extract_claims, fits_single_pass, flatten_context, is_text_object_mime,
    parse_sections_markdown, plan_chunks, read_text_object, render_sections, split_text_paragraphs,
};
use nagaya_family_lfm3::Lfm3Family;
use nagaya_family_lfm3::media::window::{format_span_prefix, window_wav};
use nagaya_store::ContentId;
use serde_json::{Value, json};

use crate::council::error::ServiceError;
use crate::http::{Council, Served};

/// Maximum recursive reduction passes when digests remain larger than `context_tokens`.
const MAX_REDUCTION_PASSES: usize = 3;

/// Token overhead reserved per Map-Reduce chunk prompt for headers and instructions.
const CHUNK_PROMPT_OVERHEAD: usize = 256;

/// One prepared prompt item after resolving objects, flattening context records, and windowing media.
#[derive(Clone, Debug)]
enum PreparedItem {
    Text {
        input_index: usize,
        label: Option<String>,
        text: String,
    },
    Media {
        input_index: usize,
        label: Option<String>,
        start_s: Option<f64>,
        end_s: Option<f64>,
        prefix: Option<String>,
        id: String,
        source_id: String,
        mime: String,
    },
}

impl PreparedItem {
    fn input_index(&self) -> usize {
        match self {
            PreparedItem::Text { input_index, .. } | PreparedItem::Media { input_index, .. } => *input_index,
        }
    }

    fn start_s(&self) -> Option<f64> {
        match self {
            PreparedItem::Text { .. } => None,
            PreparedItem::Media { start_s, .. } => *start_s,
        }
    }

    fn end_s(&self) -> Option<f64> {
        match self {
            PreparedItem::Text { .. } => None,
            PreparedItem::Media { end_s, .. } => *end_s,
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is before the epoch")
        .as_millis() as u64
}

fn ephemeral_id(tag: &str, source_id: &str, a: u64, b: u64, ffmpeg_versions: &[String]) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(tag);
    hasher.update(source_id.as_bytes());
    hasher.update(&a.to_le_bytes());
    hasher.update(&b.to_le_bytes());
    hasher.update(&(ffmpeg_versions.len() as u64).to_le_bytes());
    for ver in ffmpeg_versions {
        hasher.update(&(ver.len() as u64).to_le_bytes());
        hasher.update(ver.as_bytes());
    }
    format!("blake3:{}", hasher.finalize().to_hex())
}

#[cfg(feature = "video")]
fn record_version(versions: &mut Vec<String>, version: String) {
    if !versions.contains(&version) {
        versions.push(version);
    }
}

fn read_store_object(
    council: &Council,
    id_str: &str,
    expected_mime: &str,
    param_base: &str,
) -> Result<Vec<u8>, ServiceError> {
    let store = council.objects().ok_or_else(|| ServiceError::NotHeld {
        param: param_base.to_owned(),
        message: format!("nothing ran: this node holds no objects, so {param_base} ({id_str}) is unavailable"),
    })?;
    let content = id_str
        .strip_prefix("blake3:")
        .and_then(|hex| ContentId::from_hex(hex).ok())
        .ok_or_else(|| {
            ServiceError::Invalid(Invalid::param(
                format!("{param_base}.id"),
                format!("nothing ran: {param_base}.id `{id_str}` is not a valid content id"),
            ))
        })?;
    let found = store
        .lock()
        .expect("the object store lock is poisoned")
        .get(&content, now_ms())
        .map_err(|err| ServiceError::internal(format!("cannot read object `{id_str}`: {err}")))?
        .ok_or_else(|| ServiceError::NotHeld {
            param: param_base.to_owned(),
            message: format!("nothing ran: {param_base} names {id_str}, which this node does not hold; PUT it first"),
        })?;
    if found.mime != expected_mime {
        return Err(ServiceError::Invalid(Invalid::param(
            format!("{param_base}.mime"),
            format!(
                "nothing ran: {param_base} is {id_str} of media type {expected_mime}, but it was stored as {}",
                found.mime
            ),
        )));
    }
    std::fs::read(&found.path)
        .map_err(|err| ServiceError::internal(format!("cannot read file for object `{id_str}`: {err}")))
}

#[allow(clippy::too_many_arguments)]
fn prepare_media_bytes(
    input_index: usize,
    label: Option<String>,
    id: &str,
    mime: &str,
    bytes: &[u8],
    window_s: Option<f64>,
    beats: Option<&[f64]>,
    max_video_window_positions: usize,
    guard: &mut Option<nagaya_family_lfm3::EphemeralMediaGuard<'_>>,
    guarded_set: &mut BTreeSet<(String, String)>,
    ephemeral_set: &mut BTreeSet<(String, String)>,
    ffmpeg_versions: &mut Vec<String>,
    windows_count: &mut usize,
    out: &mut Vec<PreparedItem>,
) -> Result<(), ServiceError> {
    #[cfg(not(feature = "video"))]
    let _ = (ffmpeg_versions, max_video_window_positions);
    let param = format!("inputs[{input_index}]");
    if mime == "audio/wav" {
        if let Some(g) = guard.as_mut() {
            let (windows, resampled) = window_wav(bytes, window_s, beats).map_err(|err| {
                ServiceError::Invalid(Invalid::param(param.clone(), format!("nothing ran: {param} {err}")))
            })?;
            #[cfg_attr(not(feature = "video"), allow(unused_mut))]
            let mut local_versions = Vec::new();
            #[cfg(feature = "video")]
            if resampled {
                let ver = nagaya_family_lfm3::media::decode::resampler_version();
                record_version(ffmpeg_versions, ver.clone());
                local_versions.push(ver);
            }
            *windows_count += windows.len();
            let single = windows.len() == 1;
            for w in windows {
                let win_id = if single {
                    id.to_owned()
                } else {
                    let eid = ephemeral_id(
                        "nagaya summarize audio window v2",
                        id,
                        w.start_sample as u64,
                        w.end_sample as u64,
                        &local_versions,
                    );
                    ephemeral_set.insert((eid.clone(), "audio/wav".to_owned()));
                    eid
                };
                guarded_set.insert((win_id.clone(), "audio/wav".to_owned()));
                g.insert_audio(win_id.clone(), Arc::new(w.rows), resampled);
                out.push(PreparedItem::Media {
                    input_index,
                    label: label.clone(),
                    start_s: Some(w.start_s),
                    end_s: Some(w.end_s),
                    prefix: Some(w.prefix),
                    id: win_id,
                    source_id: id.to_owned(),
                    mime: "audio/wav".to_owned(),
                });
            }
        } else {
            let (windows, resampled) = window_wav(bytes, window_s, beats).map_err(|err| {
                ServiceError::Invalid(Invalid::param(param.clone(), format!("nothing ran: {param} {err}")))
            })?;
            #[cfg(feature = "video")]
            if resampled {
                record_version(ffmpeg_versions, nagaya_family_lfm3::media::decode::resampler_version());
            }
            #[cfg(not(feature = "video"))]
            let _ = resampled;
            *windows_count += windows.len();
            out.push(PreparedItem::Media {
                input_index,
                label,
                start_s: windows.first().map(|w| w.start_s),
                end_s: windows.last().map(|w| w.end_s),
                prefix: None,
                id: id.to_owned(),
                source_id: id.to_owned(),
                mime: mime.to_owned(),
            });
        }
        return Ok(());
    }

    if matches!(mime, "video/mp4" | "video/webm") {
        #[cfg(feature = "video")]
        if let Some(g) = guard.as_mut() {
            let ver = nagaya_family_lfm3::media::decode::versions();
            record_version(ffmpeg_versions, ver.clone());
            let local_versions = [ver];
            let slices = nagaya_family_lfm3::media::window::window_video_with_limit(bytes, max_video_window_positions)
                .map_err(|err| {
                    ServiceError::Invalid(Invalid::param(param.clone(), format!("nothing ran: {param} {err}")))
                })?;
            let total_slices = slices.len();
            *windows_count += total_slices.max(1);
            let single = total_slices == 1;
            for (slice_idx, vw) in slices.into_iter().enumerate() {
                let vid_id = if single {
                    id.to_owned()
                } else {
                    let eid = ephemeral_id(
                        "nagaya summarize video window v2",
                        id,
                        slice_idx as u64,
                        total_slices as u64,
                        &local_versions,
                    );
                    ephemeral_set.insert((eid.clone(), mime.to_owned()));
                    eid
                };
                guarded_set.insert((vid_id.clone(), mime.to_owned()));
                g.insert_video(vid_id.clone(), Arc::new(vw.video));
                out.push(PreparedItem::Media {
                    input_index,
                    label: label.clone(),
                    start_s: Some(vw.start_s),
                    end_s: Some(vw.end_s),
                    prefix: Some(vw.prefix),
                    id: vid_id,
                    source_id: id.to_owned(),
                    mime: mime.to_owned(),
                });
            }
            return Ok(());
        }
        *windows_count += 1;
        out.push(PreparedItem::Media {
            input_index,
            label,
            start_s: None,
            end_s: None,
            prefix: None,
            id: id.to_owned(),
            source_id: id.to_owned(),
            mime: mime.to_owned(),
        });
        return Ok(());
    }

    *windows_count += 1;
    out.push(PreparedItem::Media {
        input_index,
        label,
        start_s: None,
        end_s: None,
        prefix: None,
        id: id.to_owned(),
        source_id: id.to_owned(),
        mime: mime.to_owned(),
    });
    Ok(())
}

fn item_header(input_index: usize, label: Option<&str>, prefix: Option<&str>) -> String {
    let tag = match label {
        Some(l) if !l.is_empty() => format!("[input {input_index} ({l})]"),
        _ => format!("[input {input_index}]"),
    };
    match prefix {
        Some(p) => format!("{tag} {p}\n"),
        None => format!("{tag}\n"),
    }
}

fn items_to_parts(items: &[PreparedItem]) -> Vec<Value> {
    let mut parts = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let is_last = idx + 1 == items.len();
        let sep = if is_last { "" } else { "\n" };
        match item {
            PreparedItem::Text {
                input_index,
                label,
                text,
            } => {
                let header = item_header(*input_index, label.as_deref(), None);
                parts.push(json!({"type": "text", "text": format!("{header}{text}{sep}")}));
            }
            PreparedItem::Media {
                input_index,
                label,
                prefix,
                id,
                mime,
                ..
            } => {
                let header = item_header(*input_index, label.as_deref(), prefix.as_deref());
                parts.push(json!({"type": "text", "text": header}));
                parts.push(json!({"type": "object", "id": id, "mime": mime}));
                if !is_last {
                    parts.push(json!({"type": "text", "text": "\n"}));
                }
            }
        }
    }
    if parts.is_empty() {
        parts.push(json!({"type": "text", "text": "(empty)"}));
    }
    parts
}

fn summarize_instruction(shape: SummarizeShape, focus: Option<&str>) -> String {
    let format_rule = match shape {
        SummarizeShape::Brief => "Write a concise brief summary in 2-4 plain sentences.",
        SummarizeShape::Bullets => "Write a concise bulleted summary using '- ' lines.",
        SummarizeShape::Sections => {
            "Write a structured summary with exactly these four Markdown headings:\n\
             ## Overview\n## Key Points\n## Timeline\n## Open Questions"
        }
    };
    match focus {
        Some(f) if !f.is_empty() => format!("{format_rule}\nFocus on: {f}"),
        _ => format_rule.to_owned(),
    }
}

fn has_ephemeral(items: &[PreparedItem], ephemeral_set: &BTreeSet<(String, String)>) -> bool {
    items.iter().any(|item| match item {
        PreparedItem::Media { id, mime, .. } => ephemeral_set.contains(&(id.clone(), mime.clone())),
        PreparedItem::Text { .. } => false,
    })
}

fn items_to_record_parts(items: &[PreparedItem], ephemeral_set: &BTreeSet<(String, String)>) -> Vec<Value> {
    let mut parts = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let is_last = idx + 1 == items.len();
        let sep = if is_last { "" } else { "\n" };
        match item {
            PreparedItem::Text {
                input_index,
                label,
                text,
            } => {
                let header = item_header(*input_index, label.as_deref(), None);
                parts.push(json!({"type": "text", "text": format!("{header}{text}{sep}")}));
            }
            PreparedItem::Media {
                input_index,
                label,
                prefix,
                id,
                source_id,
                mime,
                ..
            } => {
                let header = item_header(*input_index, label.as_deref(), prefix.as_deref());
                if ephemeral_set.contains(&(id.clone(), mime.clone())) {
                    let span = prefix.as_deref().unwrap_or("");
                    let placeholder = if span.is_empty() {
                        format!("[windowed {mime} {source_id}]")
                    } else {
                        format!("[windowed {mime} {source_id} {span}]")
                    };
                    parts.push(json!({"type": "text", "text": format!("{header}{placeholder}{sep}")}));
                } else {
                    parts.push(json!({"type": "text", "text": header}));
                    parts.push(json!({"type": "object", "id": id, "mime": mime}));
                    if !is_last {
                        parts.push(json!({"type": "text", "text": "\n"}));
                    }
                }
            }
        }
    }
    if parts.is_empty() {
        parts.push(json!({"type": "text", "text": "(empty)"}));
    }
    parts
}

fn build_record_context(
    items: &[PreparedItem],
    summary: &str,
    layer_loop: Option<LayerLoop>,
    ephemeral_set: &BTreeSet<(String, String)>,
) -> Result<Context, ServiceError> {
    let mut value = json!({
        "thinking": false,
        "messages": [
            {"role": "user", "snap": true, "content": items_to_record_parts(items, ephemeral_set)},
            {"role": "assistant", "snap": true, "content": summary}
        ]
    });
    if let Some(lp) = layer_loop {
        value["loop"] = json!({"start": lp.start, "end": lp.end, "count": lp.count});
    }
    serde_json::from_value(value)
        .map_err(|err| ServiceError::internal(format!("cannot build summarize record context: {err}")))
}

fn describe_case(focus: Option<&str>) -> String {
    let base = "Summarize the provided source material accurately and concisely without repeating section headings.";
    match focus {
        Some(f) if !f.is_empty() => format!("{base}\nFocus on: {f}"),
        _ => base.to_owned(),
    }
}

fn chunk_instruction(focus: Option<&str>) -> String {
    let base = "Extract the key facts, events, and time ranges from this chunk concisely.";
    match focus {
        Some(f) if !f.is_empty() => format!("{base}\nFocus on: {f}"),
        _ => base.to_owned(),
    }
}

fn build_context(
    items: &[PreparedItem],
    instruction: Option<&str>,
    layer_loop: Option<LayerLoop>,
    snap_inputs: bool,
) -> Result<Context, ServiceError> {
    let mut messages = vec![json!({
        "role": "user",
        "snap": snap_inputs,
        "content": items_to_parts(items)
    })];
    if let Some(inst) = instruction {
        messages.push(json!({
            "role": "user",
            "snap": false,
            "content": inst
        }));
    }
    let mut value = json!({
        "thinking": false,
        "messages": messages,
    });
    if let Some(lp) = layer_loop {
        value["loop"] = json!({"start": lp.start, "end": lp.end, "count": lp.count});
    }
    serde_json::from_value(value)
        .map_err(|err| ServiceError::internal(format!("cannot build summarize context: {err}")))
}

fn build_generation_request(
    model: &str,
    context: Context,
    max_tokens: u32,
    class: Class,
    priority: i32,
) -> Result<GenerationRequest, ServiceError> {
    let value = json!({
        "model": model,
        "context": context,
        "max_tokens": max_tokens,
        "sample": {"temperature": 0.0, "seed": 0},
        "class": class,
        "priority": priority,
    });
    serde_json::from_value(value)
        .map_err(|err| ServiceError::internal(format!("cannot build summarize generation request: {err}")))
}

fn sections_spec(per_section: usize) -> Value {
    json!({
        "name": "summarize_sections",
        "instructions": "Summarize the provided material into structured sections.",
        "input_label": "Request",
        "questions": [
            {"id": "overview", "type": "text", "instructions": "Provide a concise overview of the material.", "max_tokens": per_section},
            {"id": "key_points", "type": "text", "instructions": "List the key points as concise '- ' bullets.", "max_tokens": per_section},
            {"id": "timeline", "type": "text", "instructions": "Outline the timeline or sequence of events/changes with timestamps if present.", "max_tokens": per_section},
            {"id": "open_questions", "type": "text", "instructions": "Note any open questions, uncertainties, or follow-ups.", "max_tokens": per_section},
            {"id": "complete", "type": "noul", "instructions": "Do the four sections above cover the material?"}
        ]
    })
}

struct FinalPassOut {
    summary: String,
    sections: Option<SummarizeSections>,
    prompt_tokens: usize,
    completion_tokens: usize,
    record_id: Option<String>,
}

struct PreparedChunk {
    index: usize,
    inputs: Vec<usize>,
    start_s: Option<f64>,
    end_s: Option<f64>,
    items: Vec<PreparedItem>,
}

#[allow(clippy::too_many_arguments)]
fn run_describe_sections(
    served: &Served,
    served_model: &ServedModel,
    items: &[PreparedItem],
    instruction: &str,
    validated: &ValidatedSummarize,
    guarded_set: &BTreeSet<(String, String)>,
    ephemeral_set: &BTreeSet<(String, String)>,
    deadline: Instant,
    keep_record: bool,
) -> Result<FinalPassOut, ServiceError> {
    let text_limit = served.service.config().spec_rules.text_tokens.max(1);
    let per_section = (validated.max_tokens as usize).div_ceil(4).clamp(1, text_limit);
    let spec_value = sections_spec(per_section);
    let spec_id_str = gogi_proto::canon::content_id(spec_value.to_string().as_bytes());
    let spec_id = gogi_proto::SpecId::parse(spec_id_str)
        .map_err(|err| ServiceError::internal(format!("invalid in-memory describe spec id: {err}")))?;
    let inputs_ctx = build_context(items, None, validated.resolved_loop, true)?;
    let decision_req: DecisionRequest = serde_json::from_value(json!({
        "model": served_model.model,
        "spec_id": spec_id,
        "case": instruction,
        "contexts": [inputs_ctx],
        "class": validated.class,
        "priority": validated.priority,
    }))
    .map_err(|err| ServiceError::internal(format!("cannot build describe decision request: {err}")))?;

    let resp = served
        .service
        .decide_summarize(&spec_id, &spec_value, &decision_req, guarded_set, deadline, false)?;

    let mut overview = String::new();
    let mut key_points = String::new();
    let mut timeline = String::new();
    let mut open_questions = String::new();
    if let Some(read) = resp.reads.first()
        && let Some(described) = &read.described
    {
        for (id, text) in described {
            match id.as_str() {
                "overview" => overview = clean_section_body("overview", text),
                "key_points" => key_points = clean_section_body("key_points", text),
                "timeline" => timeline = clean_section_body("timeline", text),
                "open_questions" => open_questions = clean_section_body("open_questions", text),
                _ => {}
            }
        }
    }
    let sections = SummarizeSections {
        overview,
        key_points,
        timeline,
        open_questions,
    };
    let summary = render_sections(&sections);
    let record_id = if keep_record {
        let record_ctx = build_record_context(items, &summary, validated.resolved_loop, ephemeral_set)?;
        Some(served.service.hold_record(&record_ctx)?.to_string())
    } else {
        None
    };
    Ok(FinalPassOut {
        summary,
        sections: Some(sections),
        prompt_tokens: resp.usage.prompt as usize,
        completion_tokens: resp.usage.completion as usize,
        record_id,
    })
}

fn measure_item_tokens(served: &Served, item: &PreparedItem) -> usize {
    let Ok(ctx) = build_context(std::slice::from_ref(item), None, None, false) else {
        return 0;
    };
    served
        .service
        .family()
        .render(&ctx, false)
        .map_or(0, |r| r.tokens.len())
}

fn to_chunk_items(served: &Served, items: &[PreparedItem], item_budget: usize) -> Vec<ChunkItem> {
    let family = served.service.family();
    let count_tokens = |s: &str| family.tokenize(s).map_or(s.len(), |t| t.len());
    let mut out = Vec::new();
    for item in items {
        match item {
            PreparedItem::Text {
                input_index,
                label,
                text,
            } => {
                let labeled = match label {
                    Some(l) if !l.is_empty() => format!("[input {input_index} ({l})]\n{text}"),
                    _ => format!("[input {input_index}]\n{text}"),
                };
                out.extend(split_text_paragraphs(
                    *input_index,
                    &labeled,
                    item_budget,
                    &count_tokens,
                ));
            }
            PreparedItem::Media { .. } => {
                let tokens = measure_item_tokens(served, item);
                out.push(ChunkItem {
                    input_index: item.input_index(),
                    start_s: item.start_s(),
                    end_s: item.end_s(),
                    tokens,
                    text: None,
                });
            }
        }
    }
    out
}

fn chunk_to_prepared_items(
    chunk: &nagaya_council::summarize::PlannedChunk,
    originals: &[PreparedItem],
    media_cursor: &mut usize,
) -> Vec<PreparedItem> {
    let mut out = Vec::new();
    for ci in &chunk.items {
        if let Some(text) = &ci.text {
            out.push(PreparedItem::Text {
                input_index: ci.input_index,
                label: None,
                text: text.clone(),
            });
        } else {
            while *media_cursor < originals.len() {
                let candidate = &originals[*media_cursor];
                *media_cursor += 1;
                if matches!(candidate, PreparedItem::Media { .. }) {
                    out.push(candidate.clone());
                    break;
                }
            }
        }
    }
    out
}

fn format_digest_header(chunk_index: usize, inputs: &[usize], start_s: Option<f64>, end_s: Option<f64>) -> String {
    let ids: Vec<String> = inputs.iter().map(usize::to_string).collect();
    match (start_s, end_s) {
        (Some(s), Some(e)) => format!(
            "[chunk {chunk_index} | inputs {} | {}]",
            ids.join(","),
            format_span_prefix(s, e)
        ),
        _ => format!("[chunk {chunk_index} | inputs {}]", ids.join(",")),
    }
}

fn run_spoken_briefing(
    council: &Council,
    served: &Served,
    served_model: &ServedModel,
    summary: &str,
    validated: &ValidatedSummarize,
    deadline: Instant,
) -> Result<(AudioOutput, usize, usize), ServiceError> {
    let context_tokens = served.service.config().context_tokens;
    let max_tokens = u64::from(validated.max_tokens.max(64)).min(context_tokens.saturating_sub(32).max(1) as u64);
    // Speech generation refuses layer loops (spec 11.11, 11.16), so always clear `loop` here.
    let speech_req: GenerationRequest = serde_json::from_value(json!({
        "model": served_model.model,
        "context": {
            "thinking": false,
            "messages": [
                {"role": "user", "content": format!("Read this summary aloud clearly and verbatim:\n\n{summary}")}
            ]
        },
        "max_tokens": max_tokens,
        "sample": {"temperature": 0.0, "seed": 0},
        "output": {"mime": "audio/wav", "options": {"mode": "speech"}},
        "class": validated.class,
        "priority": validated.priority,
    }))
    .map_err(|err| ServiceError::internal(format!("cannot build audio_out speech request: {err}")))?;

    let plan = served
        .service
        .prepare_speech(&speech_req)?
        .with_max_frames(nagaya_council::summarize::audio_out_max_frames(summary));
    let spoken = served.service.speak_with_deadline(plan, None, None, Some(deadline))?;
    let wav_bytes = crate::http::speech_out::wav(&spoken.pcm)?;
    let sealed_id = crate::http::voice::seal(council, &wav_bytes, crate::http::speech_out::WAV)?;
    let objects = council.objects();
    let held = |id: &ContentId| {
        objects.as_ref().is_some_and(|store| {
            store
                .lock()
                .expect("the object store lock is poisoned")
                .bytes_of(id)
                .is_some()
        })
    };
    served.service.keep_output_codes(sealed_id, spoken.codes, &held);
    let duration_s = spoken.pcm.len() as f64 / f64::from(crate::council::speech_out::RATE);
    Ok((
        AudioOutput {
            id: format!("blake3:{}", sealed_id.hex()),
            mime: crate::http::speech_out::WAV.to_owned(),
            duration_s,
        },
        spoken.done.usage.prompt as usize,
        spoken.frames,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_final_pass(
    served: &Served,
    served_model: &ServedModel,
    items: &[PreparedItem],
    instruction: &str,
    focus: Option<&str>,
    validated: &ValidatedSummarize,
    guarded_set: &BTreeSet<(String, String)>,
    ephemeral_set: &BTreeSet<(String, String)>,
    deadline: Instant,
    keep_record: bool,
) -> Result<FinalPassOut, ServiceError> {
    if validated.shape == SummarizeShape::Sections && served_model.has(Capability::Describe) {
        let inputs_ctx = build_context(items, None, validated.resolved_loop, true)?;
        let inputs_tokens = served
            .service
            .family()
            .render(&inputs_ctx, false)
            .map_or(usize::MAX, |r| r.tokens.len());
        if inputs_tokens <= served.service.config().decision_context_tokens {
            let case = describe_case(focus);
            return run_describe_sections(
                served,
                served_model,
                items,
                &case,
                validated,
                guarded_set,
                ephemeral_set,
                deadline,
                keep_record,
            );
        }
    }
    let ctx = build_context(items, Some(instruction), validated.resolved_loop, true)?;
    let req = build_generation_request(
        &served_model.model,
        ctx,
        validated.max_tokens,
        validated.class,
        validated.priority,
    )?;
    let sanitize_record = keep_record && has_ephemeral(items, ephemeral_set);
    let done = served
        .service
        .generate_summarize(&req, guarded_set, Some(deadline), keep_record && !sanitize_record)?;
    let (summary, sections) = if validated.shape == SummarizeShape::Sections {
        let parsed = parse_sections_markdown(&done.content);
        (render_sections(&parsed), Some(parsed))
    } else {
        (done.content, None)
    };
    let record_id = if sanitize_record {
        let record_ctx = build_record_context(items, &summary, validated.resolved_loop, ephemeral_set)?;
        Some(served.service.hold_record(&record_ctx)?.to_string())
    } else {
        done.context.map(|id| id.to_string())
    };
    Ok(FinalPassOut {
        summary,
        sections,
        prompt_tokens: done.usage.prompt as usize,
        completion_tokens: done.usage.completion as usize,
        record_id,
    })
}

fn cite_spec(claims: &[String]) -> Value {
    let questions: Vec<Value> = claims
        .iter()
        .enumerate()
        .map(|(j, claim)| {
            json!({
                "id": format!("c_{j}"),
                "type": "noul",
                "instructions": format!("The source material above directly supports this claim:\n\"{claim}\""),
                "criteria": "Answer yes only when the source material above explicitly contains evidence for this claim. Answer no when the source material is (empty) or does not establish the claim."
            })
        })
        .collect();
    json!({
        "name": "summarize_cite",
        "instructions": "Determine whether the provided source material directly supports each summary claim.",
        "input_label": "Evaluation task",
        "questions": questions,
    })
}

fn coalesce_text_items(items: &[PreparedItem]) -> Vec<PreparedItem> {
    let mut out: Vec<PreparedItem> = Vec::with_capacity(items.len());
    for item in items {
        match (out.last_mut(), item) {
            (
                Some(PreparedItem::Text {
                    input_index: prev_idx,
                    text: prev_text,
                    ..
                }),
                PreparedItem::Text { input_index, text, .. },
            ) if *prev_idx == *input_index => {
                if !prev_text.is_empty() && !text.is_empty() {
                    prev_text.push_str("\n\n");
                }
                prev_text.push_str(text);
            }
            _ => out.push(item.clone()),
        }
    }
    out
}

fn build_cite_sources(
    served: &Served,
    items: &[PreparedItem],
    resolved_loop: Option<LayerLoop>,
) -> Result<(Vec<SourceSpan>, Vec<Context>), ServiceError> {
    let cfg = served.service.config();
    let text_budget = (cfg.decision_context_tokens.min(cfg.context_tokens) / 2).clamp(16, 16_384);
    let family = served.service.family();
    let count_tokens = |s: &str| family.tokenize(s).map_or(s.len(), |t| t.len());
    let coalesced = coalesce_text_items(items);
    let mut spans = Vec::new();
    let mut contexts = Vec::new();
    for item in &coalesced {
        match item {
            PreparedItem::Text {
                input_index,
                label,
                text,
            } => {
                for chunk in split_text_paragraphs(*input_index, text, text_budget, &count_tokens) {
                    if let Some(sub_text) = chunk.text {
                        let piece = PreparedItem::Text {
                            input_index: *input_index,
                            label: label.clone(),
                            text: sub_text,
                        };
                        let ctx = build_context(std::slice::from_ref(&piece), None, resolved_loop, true)?;
                        spans.push(SourceSpan {
                            input: *input_index,
                            start_s: None,
                            end_s: None,
                        });
                        contexts.push(ctx);
                    }
                }
            }
            PreparedItem::Media {
                input_index,
                start_s,
                end_s,
                ..
            } => {
                let ctx = build_context(std::slice::from_ref(item), None, resolved_loop, true)?;
                spans.push(SourceSpan {
                    input: *input_index,
                    start_s: *start_s,
                    end_s: *end_s,
                });
                contexts.push(ctx);
            }
        }
    }
    Ok((spans, contexts))
}

#[allow(clippy::too_many_arguments)]
fn run_cite_claims(
    served: &Served,
    served_model: &ServedModel,
    original_items: &[PreparedItem],
    summary: &str,
    sections: Option<&SummarizeSections>,
    validated: &ValidatedSummarize,
    ephemeral_set: &BTreeSet<(String, String)>,
    deadline: Instant,
) -> Result<(Vec<Claim>, usize, usize), ServiceError> {
    let claim_texts = extract_claims(validated.shape, summary, sections);
    if claim_texts.is_empty() {
        return Ok((Vec::new(), 0, 0));
    }
    // Layer loops apply to summary synthesis; run `noul` citation verification unlooped (matching `audio_out`
    // speech synthesis) so loop passes do not distort binary yes/no calibration.
    let (source_spans, source_contexts) = build_cite_sources(served, original_items, None)?;
    if source_spans.is_empty() {
        let ungrounded = claim_texts
            .into_iter()
            .map(|text| Claim {
                text,
                grounded: false,
                sources: Vec::new(),
            })
            .collect();
        return Ok((ungrounded, 0, 0));
    }
    let empty_ctx = build_context(&[], None, None, true)?;
    let mut all_contexts = Vec::with_capacity(1 + source_contexts.len());
    all_contexts.push(empty_ctx);
    all_contexts.extend(source_contexts);

    let cfg = served.service.config();
    let max_q = cfg.spec_rules.questions_per_spec.max(1);
    let max_ctx = cfg.contexts_per_decision.max(1);
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut claims = Vec::with_capacity(claim_texts.len());

    for claim_batch in claim_texts.chunks(max_q) {
        let spec_value = cite_spec(claim_batch);
        let spec_id_str = gogi_proto::canon::content_id(spec_value.to_string().as_bytes());
        let spec_id = gogi_proto::SpecId::parse(spec_id_str)
            .map_err(|err| ServiceError::internal(format!("invalid in-memory cite spec id: {err}")))?;
        let mut yes_lps: Vec<Vec<f64>> = Vec::with_capacity(all_contexts.len());
        for ctx_chunk in all_contexts.chunks(max_ctx) {
            let decision_req: DecisionRequest = serde_json::from_value(json!({
                "model": served_model.model,
                "spec_id": spec_id,
                "case": "Evaluate each summary claim strictly against the source material in the conversation above.",
                "contexts": ctx_chunk,
                "pool": {"method": "loglinear"},
                "class": validated.class,
                "priority": validated.priority,
            }))
            .map_err(|err| ServiceError::internal(format!("cannot build cite decision request: {err}")))?;
            let resp = served.service.decide_summarize(
                &spec_id,
                &spec_value,
                &decision_req,
                ephemeral_set,
                deadline,
                false,
            )?;
            prompt_tokens += resp.usage.prompt as usize;
            completion_tokens += resp.usage.completion as usize;
            for read in &resp.reads {
                let mut row = Vec::with_capacity(claim_batch.len());
                for j in 0..claim_batch.len() {
                    let qid = format!("c_{j}");
                    let lp = match read.answers.get(&qid) {
                        Some(ReadAnswer::Noul(noul)) => {
                            let lp_yes = noul.logprobs.get("yes").copied().unwrap_or(f64::NEG_INFINITY);
                            let lp_no = noul.logprobs.get("no").copied().unwrap_or(f64::NEG_INFINITY);
                            binary_yes_logprob(lp_yes, lp_no)
                        }
                        other => {
                            return Err(ServiceError::internal(format!(
                                "cite decision read returned unexpected answer for {qid}: {other:?}"
                            )));
                        }
                    };
                    row.push(lp);
                }
                yes_lps.push(row);
            }
        }
        let prior_row = &yes_lps[0];
        let source_rows = &yes_lps[1..];
        for (j, claim_text) in claim_batch.iter().enumerate() {
            let prior_yes_lp = prior_row[j];
            let measurements: Vec<(SourceSpan, f64)> = source_spans
                .iter()
                .zip(source_rows.iter())
                .map(|(span, row)| (span.clone(), row[j]))
                .collect();
            claims.push(build_attributed_claim(claim_text.clone(), prior_yes_lp, &measurements));
        }
    }
    Ok((claims, prompt_tokens, completion_tokens))
}

/// Execute a validated summarize request against `served` on this node.
pub fn run(
    council: &Council,
    served: &Served,
    served_model: &ServedModel,
    req: SummarizeRequest,
    validated: ValidatedSummarize,
) -> Result<SummarizeReply, ServiceError> {
    if req.audio_out && council.objects().is_none() {
        return Err(ServiceError::Invalid(Invalid::param(
            "audio_out",
            "nothing ran: this node has no object store to seal audio/wav outputs; send audio_out: false",
        )));
    }

    let started = Instant::now();
    let deadline = started + Duration::from_millis(validated.timeout_ms);
    let lfm3 = served
        .service
        .family()
        .as_any()
        .and_then(|any| any.downcast_ref::<Lfm3Family>());
    let mut guard = lfm3.map(Lfm3Family::ephemeral_media);
    let mut guarded_set = BTreeSet::new();
    let mut ephemeral_set = BTreeSet::new();
    let mut rendition_inputs = Vec::with_capacity(req.inputs.len());
    let mut ffmpeg_versions: Vec<String> = Vec::new();
    let mut windows_count = 0usize;
    let mut prepared_items = Vec::new();
    let cfg = served.service.config();
    let max_video_window_positions = chunk_budget(cfg.context_tokens)
        .saturating_sub(CHUNK_PROMPT_OVERHEAD)
        .clamp(
            nagaya_family_lfm3::media::window::MIN_VIDEO_WINDOW_POSITIONS,
            nagaya_family_lfm3::media::window::DEFAULT_MAX_VIDEO_WINDOW_POSITIONS,
        );

    for (i, input) in req.inputs.iter().enumerate() {
        match input {
            SummarizeInput::Text { text, label } => {
                rendition_inputs.push(RenditionInput::text(text, label.clone()));
                prepared_items.push(PreparedItem::Text {
                    input_index: i,
                    label: label.clone(),
                    text: text.clone(),
                });
            }
            SummarizeInput::Object { id, mime, label } => {
                let param = format!("inputs[{i}]");
                let bytes = read_store_object(council, id, mime, &param)?;
                rendition_inputs.push(RenditionInput::object(id, mime, label.clone()));
                if is_text_object_mime(mime) {
                    let text = read_text_object(&bytes, i).map_err(ServiceError::Invalid)?;
                    prepared_items.push(PreparedItem::Text {
                        input_index: i,
                        label: label.clone(),
                        text: text.to_owned(),
                    });
                } else {
                    prepare_media_bytes(
                        i,
                        label.clone(),
                        id,
                        mime,
                        &bytes,
                        req.window_s,
                        req.beats.as_deref(),
                        max_video_window_positions,
                        &mut guard,
                        &mut guarded_set,
                        &mut ephemeral_set,
                        &mut ffmpeg_versions,
                        &mut windows_count,
                        &mut prepared_items,
                    )?;
                }
            }
            SummarizeInput::Context { id, label } => {
                let ctx_id = gogi_proto::ContextId::parse(id.clone()).map_err(|err| {
                    ServiceError::Invalid(Invalid::param(
                        format!("inputs[{i}].id"),
                        format!("nothing ran: inputs[{i}].id {err}"),
                    ))
                })?;
                let ctx = served.service.record(&ctx_id).map_err(|err| match err {
                    ServiceError::NotFound(m) => ServiceError::NotHeld {
                        param: format!("inputs[{i}]"),
                        message: format!("nothing ran: inputs[{i}] names {id}, which this node does not hold ({m})"),
                    },
                    other => other,
                })?;
                rendition_inputs.push(RenditionInput::context(&ctx, label.clone()));
                for part in flatten_context(&ctx) {
                    match part {
                        FlatPart::Text(text) => prepared_items.push(PreparedItem::Text {
                            input_index: i,
                            label: label.clone(),
                            text,
                        }),
                        FlatPart::Object { id: oid, mime: omime } => {
                            let param = format!("inputs[{i}]");
                            if is_text_object_mime(&omime) {
                                let bytes = read_store_object(council, &oid, &omime, &param)?;
                                let text = read_text_object(&bytes, i).map_err(ServiceError::Invalid)?;
                                prepared_items.push(PreparedItem::Text {
                                    input_index: i,
                                    label: label.clone(),
                                    text: text.to_owned(),
                                });
                            } else if served_model.reads(&omime) {
                                let bytes = read_store_object(council, &oid, &omime, &param)?;
                                prepare_media_bytes(
                                    i,
                                    label.clone(),
                                    &oid,
                                    &omime,
                                    &bytes,
                                    req.window_s,
                                    req.beats.as_deref(),
                                    max_video_window_positions,
                                    &mut guard,
                                    &mut guarded_set,
                                    &mut ephemeral_set,
                                    &mut ffmpeg_versions,
                                    &mut windows_count,
                                    &mut prepared_items,
                                )?;
                            } else {
                                prepared_items.push(PreparedItem::Text {
                                    input_index: i,
                                    label: label.clone(),
                                    text: format!("[object {oid} ({omime})]"),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    let digest_hex = served.service.identity_digest_hex();
    let ffmpeg_refs: Vec<&str> = ffmpeg_versions.iter().map(String::as_str).collect();
    let rendition_id = derive_rendition_id(&RenditionSpec {
        engine_identity_digest: &digest_hex,
        prompt_schema_version: PROMPT_SCHEMA_VERSION,
        shape: validated.shape,
        focus: req.focus.as_deref(),
        resolved_loop: validated.resolved_loop,
        window_s: req.window_s,
        beats: req.beats.as_deref(),
        inputs: &rendition_inputs,
        max_tokens: validated.max_tokens,
        cite: req.cite,
        audio_out: req.audio_out,
        ffmpeg_versions: &ffmpeg_refs,
        context_tokens: cfg.context_tokens as u64,
        decision_context_tokens: cfg.decision_context_tokens as u64,
        text_tokens: cfg.spec_rules.text_tokens as u64,
        questions_per_spec: cfg.spec_rules.questions_per_spec as u64,
    });

    let final_instruction = summarize_instruction(validated.shape, req.focus.as_deref());
    let context_tokens = served.service.config().context_tokens;
    let cite_items = req.cite.then(|| prepared_items.clone());
    let mut active_items = prepared_items;
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut total_chunks = 0usize;

    let single_ctx = build_context(&active_items, Some(&final_instruction), validated.resolved_loop, true)?;
    let single_prompt_tokens = served.service.family().render(&single_ctx, true)?.tokens.len();

    if fits_single_pass(single_prompt_tokens, validated.max_tokens as usize, context_tokens) {
        total_chunks = 1;
    } else {
        let budget = chunk_budget(context_tokens);
        let overhead = CHUNK_PROMPT_OVERHEAD.min(budget / 3);
        let item_budget = budget.saturating_sub(overhead).max(16);
        let wave_width = served
            .service
            .total_slots()
            .min(served_model.limits.replies_per_generation.unwrap_or(1) as usize)
            .max(1);
        let max_digest_tokens = (item_budget / 3).max(8) as u32;
        let min_digest_tokens = 32u32.min(validated.max_tokens).min(max_digest_tokens);
        let map_max_tokens = (validated.max_tokens / 2)
            .clamp(min_digest_tokens, max_digest_tokens.min(512))
            .min(context_tokens.saturating_sub(32).max(1) as u32)
            .max(1);
        let map_instruction = chunk_instruction(req.focus.as_deref());

        for _pass in 0..MAX_REDUCTION_PASSES {
            let chunk_items = to_chunk_items(served, &active_items, item_budget);
            let planned = plan_chunks(&chunk_items, item_budget);
            if planned.is_empty() {
                break;
            }
            let mut media_cursor = 0usize;
            let chunk_prepared: Vec<PreparedChunk> = planned
                .iter()
                .enumerate()
                .map(|(k, c)| PreparedChunk {
                    index: k,
                    inputs: c.inputs.clone(),
                    start_s: c.start_s,
                    end_s: c.end_s,
                    items: chunk_to_prepared_items(c, &active_items, &mut media_cursor),
                })
                .collect();
            total_chunks += chunk_prepared.len();

            let mut digests = Vec::with_capacity(chunk_prepared.len());
            for wave in chunk_prepared.chunks(wave_width) {
                let wave_results: Vec<Result<(String, usize, usize), ServiceError>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = wave
                        .iter()
                        .map(|chunk| {
                            let map_instruction = &map_instruction;
                            let guarded_set = &guarded_set;
                            scope.spawn(move || {
                                let ctx =
                                    build_context(&chunk.items, Some(map_instruction), validated.resolved_loop, false)?;
                                let gen_req = build_generation_request(
                                    &served_model.model,
                                    ctx,
                                    map_max_tokens,
                                    validated.class,
                                    validated.priority,
                                )?;
                                let done =
                                    served
                                        .service
                                        .generate_summarize(&gen_req, guarded_set, Some(deadline), false)?;
                                let header =
                                    format_digest_header(chunk.index, &chunk.inputs, chunk.start_s, chunk.end_s);
                                Ok((
                                    format!("{header}\n{}", done.content.trim()),
                                    done.usage.prompt as usize,
                                    done.usage.completion as usize,
                                ))
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err(ServiceError::internal("summarize map worker panicked")))
                        })
                        .collect()
                });
                for res in wave_results {
                    let (digest, p, c) = res?;
                    prompt_tokens += p;
                    completion_tokens += c;
                    digests.push(PreparedItem::Text {
                        input_index: 0,
                        label: None,
                        text: digest,
                    });
                }
            }
            active_items = digests;
            let check_ctx = build_context(&active_items, Some(&final_instruction), validated.resolved_loop, true)?;
            let check_tokens = served.service.family().render(&check_ctx, true)?.tokens.len();
            if fits_single_pass(check_tokens, validated.max_tokens as usize, context_tokens) || planned.len() <= 1 {
                break;
            }
        }
    }

    let FinalPassOut {
        summary,
        sections,
        prompt_tokens: p,
        completion_tokens: c,
        record_id,
    } = run_final_pass(
        served,
        served_model,
        &active_items,
        &final_instruction,
        req.focus.as_deref(),
        &validated,
        &guarded_set,
        &ephemeral_set,
        deadline,
        req.keep_record,
    )?;
    prompt_tokens += p;
    completion_tokens += c;

    let claims = if let Some(original_items) = cite_items.as_deref() {
        let (attributed, cite_p, cite_c) = run_cite_claims(
            served,
            served_model,
            original_items,
            &summary,
            sections.as_ref(),
            &validated,
            &guarded_set,
            deadline,
        )?;
        prompt_tokens += cite_p;
        completion_tokens += cite_c;
        Some(attributed)
    } else {
        None
    };

    let audio = if req.audio_out {
        let (audio_out, sp_p, sp_c) =
            run_spoken_briefing(council, served, served_model, &summary, &validated, deadline)?;
        prompt_tokens += sp_p;
        completion_tokens += sp_c;
        Some(audio_out)
    } else {
        None
    };

    drop(guard);

    Ok(SummarizeReply {
        model: served_model.model.clone(),
        rendition_id,
        shape: validated.shape,
        summary,
        sections,
        claims,
        audio,
        record_id,
        usage: SummarizeUsage {
            windows: windows_count,
            chunks: total_chunks,
            prompt_tokens,
            completion_tokens,
            ms: started.elapsed().as_millis() as u64,
        },
    })
}
