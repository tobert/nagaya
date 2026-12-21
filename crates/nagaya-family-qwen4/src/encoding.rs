//! Qwen4 segment-based chat encoder and control-token response parser (`encoding_qwen4.py`).
//!
//! Each rendered conversation is a sequence of [`EncodeSegment`]s tagged with `allow_special`:
//! protocol delimiters use `allow_special = true` and client/reasoning/tool data uses `allow_special = false`,
//! preventing control-token injection while keeping exact training token boundaries.

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::{Error, Tokenizer};

/// Canonical control token strings (`encoding_qwen4.py`).
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

/// Supported Qwen4 reasoning effort levels (`encoding_qwen4.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn system_instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.as_str())
    }
}

/// Options for [`Qwen4ChatEncoder::encode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        }
    }
}

/// One contiguous chunk of a rendered Qwen4 conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

/// One parsed tool call from an assistant response.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// Parsed fields of an assistant response body (`parse_assistant_response_ids`).
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Pure-Rust port of `Qwen4ChatEncoder` (`encoding_qwen4.py`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    /// Validate and resolve `(enable_thinking, reasoning_effort)` into an effective effort level.
    pub fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<ReasoningEffort, Error> {
        match (enable_thinking, reasoning_effort) {
            (None, None) | (Some(true), None) => Ok(ReasoningEffort::High),
            (Some(false), None) | (Some(false), Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
            (None, Some(effort)) => Ok(effort),
            (Some(true), Some(effort)) if effort != ReasoningEffort::Off => Ok(effort),
            (enable, effort) => Err(Error::Encoding(format!(
                "conflicting thinking settings: enable_thinking={enable:?}, reasoning_effort={effort:?}"
            ))),
        }
    }

    /// Encode OpenAI-style JSON messages and optional tool schemas into [`EncodeSegment`]s.
    pub fn encode(
        messages: &[Value],
        tools: Option<&[Value]>,
        options: EncodeOptions,
    ) -> Result<Vec<EncodeSegment>, Error> {
        let effort = Self::normalize_thinking_controls(options.enable_thinking, options.reasoning_effort)?;
        let mut msgs = normalize_messages(messages, options.preserve_thinking)?;
        let tools_norm = normalize_tools(tools)?;

        msgs.insert(
            0,
            serde_json::json!({
                "role": "system",
                "content": effort.system_instruction(),
            }),
        );

        let tools_target = if !tools_norm.is_empty() {
            if msgs.first().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("system") {
                Some(0)
            } else {
                msgs.insert(0, serde_json::json!({ "role": "system", "content": "" }));
                Some(0)
            }
        } else {
            None
        };

        let mut segs = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Encoding(format!("message {i} is missing string field `role`")))?;
            match role {
                "system" => render_system(
                    &mut segs,
                    m,
                    if tools_target == Some(i) {
                        Some(&tools_norm)
                    } else {
                        None
                    },
                )?,
                "user" => render_user(&mut segs, m)?,
                "assistant" => render_assistant(&mut segs, m)?,
                "tool" => render_tool(&mut segs, m)?,
                other => {
                    return Err(Error::Encoding(format!(
                        "unsupported message role {other:?}; expected system, user, assistant, or tool"
                    )));
                }
            }
        }

        if options.add_generation_prompt {
            push_special(&mut segs, format!("{IM_START}assistant\n"));
            push_special(&mut segs, THINK_OPEN);
            if effort == ReasoningEffort::Off {
                push_special(&mut segs, THINK_CLOSE);
            }
        }
        Ok(segs)
    }

    /// Encode messages and tokenize each segment with its `allow_special` flag.
    pub fn render_tokens(
        tokenizer: &Tokenizer,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: EncodeOptions,
    ) -> Result<Vec<u32>, Error> {
        let segs = Self::encode(messages, tools, options)?;
        let mut ids = Vec::new();
        for seg in segs {
            ids.extend(tokenizer.tokenize_segment(&seg.text, seg.allow_special)?);
        }
        Ok(ids)
    }
}

fn push_special(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text,
            allow_special: true,
        });
    }
}

fn push_data(segs: &mut Vec<EncodeSegment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(EncodeSegment {
            text,
            allow_special: false,
        });
    }
}

fn normalize_messages(messages: &[Value], preserve_thinking: bool) -> Result<Vec<Value>, Error> {
    let mut msgs: Vec<Value> = messages.to_vec();
    for (idx, m) in msgs.iter_mut().enumerate() {
        let obj = m
            .as_object_mut()
            .ok_or_else(|| Error::Encoding(format!("message {idx} must be a JSON object")))?;
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Encoding(format!("message {idx} is missing string field `role`")))?
            .to_owned();
        let role = if role == "developer" {
            obj.insert("role".to_owned(), Value::String("system".to_owned()));
            "system"
        } else {
            role.as_str()
        };
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            return Err(Error::Encoding(format!(
                "unsupported message role {role:?}; expected system, user, assistant, or tool"
            )));
        }
        if !obj.contains_key("reasoning_content")
            && let Some(reasoning) = obj.remove("reasoning")
        {
            obj.insert("reasoning_content".to_owned(), reasoning);
        }
    }

    if !preserve_thinking {
        let last_user = msgs
            .iter()
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
        if let Some(last_user) = last_user {
            for m in msgs.iter_mut().take(last_user) {
                if m.get("role").and_then(Value::as_str) == Some("assistant")
                    && let Some(obj) = m.as_object_mut()
                {
                    obj.insert("reasoning_content".to_owned(), Value::Array(Vec::new()));
                }
            }
        }
    }

    Ok(reorder_tool_results(msgs))
}

fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].get("role").and_then(Value::as_str);
        if role == Some("assistant") {
            id_index.clear();
            if let Some(calls) = messages[i].get("tool_calls").and_then(Value::as_array) {
                for (pos, tc) in calls.iter().enumerate() {
                    if let Some(id_val) = tc.get("id")
                        && !id_val.is_null()
                    {
                        let key = value_as_id_string(id_val);
                        id_index.entry(key).or_insert(pos + 1);
                    }
                }
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if role != Some("tool") {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, Value)> = Vec::new();
        let mut off = 0;
        let mut unresolved = false;
        while i < messages.len() && messages[i].get("role").and_then(Value::as_str) == Some("tool") {
            let tm = &messages[i];
            let cid = tm
                .get("tool_call_id")
                .filter(|v| !v.is_null())
                .or_else(|| tm.get("id").filter(|v| !v.is_null()));
            let matched = cid.and_then(|v| id_index.get(&value_as_id_string(v)).copied());
            if matched.is_none() {
                unresolved = true;
            }
            run.push((matched, off, tm.clone()));
            off += 1;
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|(pos, off, _)| (pos.unwrap_or(usize::MAX), *off));
        }
        for (_, _, tm) in run {
            out.push(tm);
        }
    }
    out
}

fn value_as_id_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, Error> {
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let Some(obj) = t.as_object() else {
            return Err(Error::Encoding(format!("unsupported tool spec: {t}")));
        };
        if obj.get("type").and_then(Value::as_str) == Some("function") && obj.contains_key("function") {
            out.push(t.clone());
        } else if let Some(func) = obj.get("function") {
            out.push(serde_json::json!({ "type": "function", "function": func }));
        } else {
            out.push(serde_json::json!({ "type": "function", "function": t }));
        }
    }
    Ok(out)
}

fn render_system(segs: &mut Vec<EncodeSegment>, m: &Value, tools: Option<&[Value]>) -> Result<(), Error> {
    push_special(segs, format!("{IM_START}system\n"));
    let mut content_segs = Vec::new();
    render_content(&mut content_segs, m.get("content"))?;
    let has_text = content_segs.iter().any(|s| !s.text.is_empty());
    segs.extend(content_segs);
    if let Some(tools) = tools
        && !tools.is_empty()
    {
        if has_text {
            push_special(segs, "\n\n");
        }
        render_tools_block(segs, tools)?;
    }
    push_special(segs, format!("{IM_END}\n"));
    Ok(())
}

fn render_user(segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<(), Error> {
    push_special(segs, format!("{IM_START}user\n"));
    render_content(segs, m.get("content"))?;
    push_special(segs, format!("{IM_END}\n"));
    Ok(())
}

fn render_tool(segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<(), Error> {
    push_special(segs, format!("{IM_START}tool\n"));
    render_content(segs, m.get("content"))?;
    push_special(segs, format!("\n{IM_END}\n"));
    Ok(())
}

fn render_assistant(segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<(), Error> {
    push_special(segs, format!("{IM_START}assistant\n"));
    let mut content_block = Vec::new();
    render_content(&mut content_block, m.get("content"))?;

    // Canonicalize outer data-text boundaries, stopping at the first media/control segment.
    for seg in &mut content_block {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_start().to_owned();
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in content_block.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_end().to_owned();
        if !seg.text.is_empty() {
            break;
        }
    }

    let reasoning_text = reasoning_to_text(m.get("reasoning_content")).trim().to_owned();
    push_special(segs, THINK_OPEN);
    push_data(segs, reasoning_text);
    push_special(segs, THINK_CLOSE);

    segs.extend(content_block.into_iter().filter(|s| !s.text.is_empty()));
    if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
        for tc in calls {
            render_tool_call(segs, tc)?;
        }
    }
    push_special(segs, IM_END);
    push_special(segs, "\n");
    Ok(())
}

fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &Value) -> Result<(), Error> {
    let (name, args_val) = if let Some(func) = tc.get("function").and_then(Value::as_object) {
        (
            func.get("name").and_then(Value::as_str).unwrap_or(""),
            func.get("arguments"),
        )
    } else {
        (
            tc.get("name").and_then(Value::as_str).unwrap_or(""),
            tc.get("arguments"),
        )
    };
    let pairs = normalize_arguments(args_val)?;
    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(name);
    body.push_str(">\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    push_special(segs, format!("{TOOL_CALL_OPEN}\n"));
    push_data(segs, body);
    push_special(segs, TOOL_CALL_CLOSE);
    Ok(())
}

fn normalize_arguments(args: Option<&Value>) -> Result<Vec<(String, Value)>, Error> {
    let Some(args) = args else {
        return Ok(Vec::new());
    };
    if args.is_null() {
        return Ok(Vec::new());
    }
    let parsed: Value;
    let val = if let Some(s) = args.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        parsed = serde_json::from_str(trimmed)
            .map_err(|e| Error::Encoding(format!("tool arguments are not valid JSON: {e}")))?;
        &parsed
    } else {
        args
    };
    if let Some(obj) = val.as_object() {
        return Ok(obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
    }
    if let Some(arr) = val.as_array() {
        let mut pairs = Vec::new();
        for item in arr {
            let Some(obj) = item.as_object() else {
                return Err(Error::Encoding(format!(
                    "list argument element must be object, got {item}"
                )));
            };
            pairs.extend(obj.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        return Ok(pairs);
    }
    Err(Error::Encoding(format!("unsupported tool arguments value: {val}")))
}

const TOOLS_BLOCK_HEAD: &str = "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n";
const TOOLS_BLOCK_MID: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_BLOCK_EXAMPLE: &str = "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n";

impl Qwen4ChatEncoder {
    /// Canonical text derived directly from this encoder's fixed scaffolding strings, hashed into the
    /// `qwen4-chat:<hash>` half of `template_id` (spec 11.3a). Changing any rendered scaffolding string
    /// changes this text; comment or structural edits keep it unchanged.
    pub fn template_description() -> String {
        format!(
            "{IM_START}{{role}}\n{{body}}{IM_END}\n\
             {THINK_OPEN}{{reasoning}}{THINK_CLOSE}\n\
             {TOOL_CALL_OPEN}\n<function={{name}}>\n<parameter={{key}}>\n{{val}}\n</parameter>\n</function>\n{TOOL_CALL_CLOSE}\n\
             {}\n{}\n{}\n{}\n\
             {TOOLS_BLOCK_HEAD}{TOOLS_BLOCK_MID}{TOOLS_BLOCK_EXAMPLE}",
            ReasoningEffort::Off.system_instruction(),
            ReasoningEffort::Low.system_instruction(),
            ReasoningEffort::High.system_instruction(),
            ReasoningEffort::XHigh.system_instruction(),
        )
    }
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools: &[Value]) -> Result<(), Error> {
    push_special(segs, TOOLS_BLOCK_HEAD);
    for t in tools {
        push_data(segs, py_json_dumps(t));
        push_special(segs, "\n");
    }
    push_special(segs, TOOLS_BLOCK_MID);
    push_special(segs, format!("{TOOL_CALL_OPEN}\n"));
    push_data(segs, TOOLS_BLOCK_EXAMPLE);
    push_special(segs, TOOL_CALL_CLOSE);
    Ok(())
}

fn render_content(segs: &mut Vec<EncodeSegment>, content: Option<&Value>) -> Result<(), Error> {
    let Some(content) = content else {
        return Ok(());
    };
    if content.is_null() {
        return Ok(());
    }
    if let Some(s) = content.as_str() {
        push_data(segs, s);
        return Ok(());
    }
    if let Some(parts) = content.as_array() {
        for part in parts {
            if let Some(s) = part.as_str() {
                push_data(segs, s);
                continue;
            }
            let ptype = part.get("type").and_then(Value::as_str);
            match ptype {
                Some("text") => {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        push_data(segs, t);
                    }
                }
                Some("image" | "image_url") => push_special(segs, format!("{VISION_START}{IMAGE_PAD}{VISION_END}")),
                Some("video" | "video_url") => push_special(segs, format!("{VISION_START}{VIDEO_PAD}{VISION_END}")),
                Some("audio" | "audio_url") => push_special(segs, format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")),
                other => {
                    return Err(Error::Encoding(format!("unsupported content part type {other:?}")));
                }
            }
        }
        return Ok(());
    }
    push_data(segs, as_text(content));
    Ok(())
}

fn reasoning_to_text(reasoning: Option<&Value>) -> String {
    let Some(val) = reasoning else {
        return String::new();
    };
    if val.is_null() {
        return String::new();
    }
    if let Some(s) = val.as_str() {
        return s.to_owned();
    }
    if let Some(arr) = val.as_array() {
        let mut out = String::new();
        for part in arr {
            if let Some(s) = part.as_str() {
                out.push_str(s);
            } else if let Some(obj) = part.as_object()
                && matches!(obj.get("type").and_then(Value::as_str), None | Some("text"))
            {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            } else {
                out.push_str(&as_text(part));
            }
        }
        return out;
    }
    as_text(val)
}

fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_json_dumps(other),
    }
}

/// Format JSON identically to Python's `json.dumps(v, ensure_ascii=False)` (`, ` and `: ` separators).
pub fn py_json_dumps(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&py_float(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).expect("string serializes to JSON"));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, elem) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(elem, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).expect("key serializes to JSON"));
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
    }
}

fn py_float(f: f64) -> String {
    let sign = if f.is_sign_negative() { "-" } else { "" };
    if f == 0.0 {
        return format!("{sign}0.0");
    }
    let scientific = format!("{:e}", f.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("LowerExp always has an exponent");
    let exponent: i32 = exponent.parse().expect("exponent is an integer");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let point = exponent + 1;
    let body = if (-3..=16).contains(&point) {
        if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        }
    } else {
        let rest = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        format!(
            "{}{rest}e{}{:02}",
            &digits[..1],
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    };
    format!("{sign}{body}")
}

/// Parse generated assistant token ids (including leading `<think>` prefill if present) using control token ids
/// directly, matching `parse_assistant_response_ids` in `encoding_qwen4.py`.
pub fn parse_assistant_response_ids(
    token_ids: &[u32],
    tokenizer: &Tokenizer,
) -> Result<ParsedAssistantResponse, Error> {
    let ctrl = |tag: &str| {
        tokenizer
            .special_id(tag)
            .ok_or_else(|| Error::Parse(format!("tokenizer is missing control token {tag:?}")))
    };
    let think_o = ctrl(THINK_OPEN)?;
    let think_c = ctrl(THINK_CLOSE)?;
    let tc_o = ctrl(TOOL_CALL_OPEN)?;
    let tc_c = ctrl(TOOL_CALL_CLOSE)?;
    let im_end = ctrl(IM_END)?;

    let ids = match token_ids.iter().position(|&id| id == im_end) {
        Some(pos) => &token_ids[..pos],
        None => token_ids,
    };

    let mut start = 0usize;
    let reasoning_content = if ids.first() == Some(&think_o) {
        let close = ids[1..]
            .iter()
            .position(|&id| id == think_c)
            .map(|p| p + 1)
            .ok_or_else(|| Error::Parse("incomplete assistant block: missing </think> control token".to_owned()))?;
        let text = tokenizer.decode_lossy(&ids[1..close])?;
        start = close + 1;
        Some(text)
    } else {
        None
    };

    let first_call = ids[start..]
        .iter()
        .position(|&id| id == tc_o)
        .map(|p| start + p)
        .unwrap_or(ids.len());
    let prefix = tokenizer.decode_lossy(&ids[start..first_call])?;
    let content = if prefix.is_empty() { None } else { Some(prefix) };

    let mut tool_calls = Vec::new();
    let mut pos = first_call;
    while pos < ids.len() {
        let close = ids[pos + 1..]
            .iter()
            .position(|&id| id == tc_c)
            .map(|p| pos + 1 + p)
            .ok_or_else(|| Error::Parse("incomplete tool call: missing </tool_call> control token".to_owned()))?;
        let inner = tokenizer.decode_lossy(&ids[pos + 1..close])?;
        tool_calls.push(parse_tool_call_inner(&inner)?);
        pos = ids[close + 1..]
            .iter()
            .position(|&id| id == tc_o)
            .map(|p| close + 1 + p)
            .unwrap_or(ids.len());
    }

    Ok(ParsedAssistantResponse {
        reasoning_content,
        content,
        tool_calls,
    })
}

fn parse_tool_call_inner(inner: &str) -> Result<ParsedToolCall, Error> {
    let rest = inner
        .strip_prefix("\r\n")
        .or_else(|| inner.strip_prefix('\n'))
        .ok_or_else(|| Error::Parse("tool call body must start with a newline".to_owned()))?;
    let rest = rest
        .strip_prefix("<function=")
        .ok_or_else(|| Error::Parse("tool call body is missing `<function=`".to_owned()))?;
    let name_end = rest
        .find('>')
        .ok_or_else(|| Error::Parse("tool call `<function=` is missing closing `>`".to_owned()))?;
    let name = rest[..name_end].to_owned();
    let after_name = &rest[name_end + 1..];
    let body = after_name
        .strip_prefix("\r\n")
        .or_else(|| after_name.strip_prefix('\n'))
        .ok_or_else(|| Error::Parse("tool call `<function=...>` must be followed by a newline".to_owned()))?;
    let body = body
        .strip_suffix("</function>\r\n")
        .or_else(|| body.strip_suffix("</function>\n"))
        .ok_or_else(|| Error::Parse("tool call body is missing closing `</function>`".to_owned()))?;

    let mut arguments = Map::new();
    let mut cursor = body;
    while !cursor.is_empty() {
        let Some(after_open) = cursor.strip_prefix("<parameter=") else {
            return Err(Error::Parse(format!("unexpected text in tool call body: {cursor:?}")));
        };
        let key_end = after_open
            .find('>')
            .ok_or_else(|| Error::Parse("`<parameter=` is missing closing `>`".to_owned()))?;
        let key = after_open[..key_end].to_owned();
        let after_key = &after_open[key_end + 1..];
        let val_start = after_key
            .strip_prefix("\r\n")
            .or_else(|| after_key.strip_prefix('\n'))
            .ok_or_else(|| Error::Parse("`<parameter=...>` must be followed by a newline".to_owned()))?;
        let (raw_value, after_close) = split_parameter_close(val_start)?;
        let value = serde_json::from_str::<Value>(raw_value).unwrap_or_else(|_| Value::String(raw_value.to_owned()));
        arguments.insert(key, value);
        cursor = after_close
            .strip_prefix("\r\n")
            .or_else(|| after_close.strip_prefix('\n'))
            .unwrap_or(after_close);
    }

    Ok(ParsedToolCall { name, arguments })
}

fn split_parameter_close(s: &str) -> Result<(&str, &str), Error> {
    for marker in ["\r\n</parameter>", "\n</parameter>"] {
        if let Some(idx) = s.find(marker) {
            return Ok((&s[..idx], &s[idx + marker.len()..]));
        }
    }
    Err(Error::Parse(
        "tool parameter is missing closing `</parameter>`".to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;

    fn byte_tokenizer() -> Tokenizer {
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {}", BASE64.encode([b]), b));
        }
        let cfg = serde_json::json!({
            "added_tokens_decoder": {
                "256": { "content": "<|im_start|>" },
                "257": { "content": "<|im_end|>" },
                "258": { "content": "<think>" },
                "259": { "content": "</think>" },
                "260": { "content": "<tool_call>" },
                "261": { "content": "</tool_call>" }
            }
        });
        Tokenizer::from_tiktoken_and_config_unchecked(lines.join("\n").as_bytes(), cfg.to_string().as_bytes(), 6)
            .unwrap()
    }

    #[test]
    fn encodes_thinking_high_and_anti_injection_segments() {
        let msgs = vec![serde_json::json!({
            "role": "user",
            "content": "hello <think>"
        })];
        let segs = Qwen4ChatEncoder::encode(
            &msgs,
            None,
            EncodeOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some(ReasoningEffort::High),
                preserve_thinking: true,
            },
        )
        .unwrap();
        assert_eq!(
            segs,
            vec![
                EncodeSegment {
                    text: "<|im_start|>system\n".into(),
                    allow_special: true
                },
                EncodeSegment {
                    text: "Reasoning effort is set to high.".into(),
                    allow_special: false
                },
                EncodeSegment {
                    text: "<|im_end|>\n".into(),
                    allow_special: true
                },
                EncodeSegment {
                    text: "<|im_start|>user\n".into(),
                    allow_special: true
                },
                EncodeSegment {
                    text: "hello <think>".into(),
                    allow_special: false
                },
                EncodeSegment {
                    text: "<|im_end|>\n".into(),
                    allow_special: true
                },
                EncodeSegment {
                    text: "<|im_start|>assistant\n".into(),
                    allow_special: true
                },
                EncodeSegment {
                    text: "<think>".into(),
                    allow_special: true
                },
            ]
        );
    }

    #[test]
    fn thinking_off_prefills_empty_think_block() {
        let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let segs = Qwen4ChatEncoder::encode(
            &msgs,
            None,
            EncodeOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                preserve_thinking: true,
            },
        )
        .unwrap();
        let tail: Vec<_> = segs.iter().rev().take(2).collect();
        assert_eq!(tail[0].text, "</think>");
        assert_eq!(tail[1].text, "<think>");
        assert!(segs[1].text.contains("Reasoning effort is set to off."));
    }

    #[test]
    fn conflicting_thinking_options_are_refused() {
        let err = Qwen4ChatEncoder::normalize_thinking_controls(Some(false), Some(ReasoningEffort::High)).unwrap_err();
        assert!(matches!(err, Error::Encoding(_)));
    }

    #[test]
    fn parses_reasoning_content_and_tool_calls_from_control_ids() {
        let tok = byte_tokenizer();
        let mut ids = Vec::new();
        ids.extend(tok.tokenize_segment("<think>", true).unwrap());
        ids.extend(tok.tokenize_segment("plan step", false).unwrap());
        ids.extend(tok.tokenize_segment("</think>", true).unwrap());
        ids.extend(tok.tokenize_segment("Running tool.", false).unwrap());
        ids.extend(tok.tokenize_segment("<tool_call>\n", true).unwrap());
        ids.extend(
            tok.tokenize_segment(
                "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n<parameter=limit>\n42\n</parameter>\n</function>\n",
                false,
            )
            .unwrap(),
        );
        ids.extend(tok.tokenize_segment("</tool_call><|im_end|>", true).unwrap());

        let parsed = parse_assistant_response_ids(&ids, &tok).unwrap();
        assert_eq!(parsed.reasoning_content.as_deref(), Some("plan step"));
        assert_eq!(parsed.content.as_deref(), Some("Running tool."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "read_file");
        assert_eq!(parsed.tool_calls[0].arguments["path"], serde_json::json!("README.md"));
        assert_eq!(parsed.tool_calls[0].arguments["limit"], serde_json::json!(42));
    }

    #[test]
    fn reorders_tool_results_by_preceding_assistant_tool_call_ids() {
        let msgs = vec![
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "id": "call_1", "function": { "name": "a", "arguments": "{}" } },
                    { "id": "call_2", "function": { "name": "b", "arguments": "{}" } }
                ]
            }),
            serde_json::json!({ "role": "tool", "tool_call_id": "call_2", "content": "second" }),
            serde_json::json!({ "role": "tool", "tool_call_id": "call_1", "content": "first" }),
        ];
        let segs = Qwen4ChatEncoder::encode(&msgs, None, EncodeOptions::default()).unwrap();
        let tool_contents: Vec<&str> = segs
            .iter()
            .filter(|s| !s.allow_special && (s.text == "first" || s.text == "second"))
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(tool_contents, vec!["first", "second"]);
    }
}
