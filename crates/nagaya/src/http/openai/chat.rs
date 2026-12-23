//! `POST /v1/chat/completions` backed by `Service::generate`.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::mpsc::sync_channel;

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use nagaya_api::context::{Context, Tool};
use nagaya_api::error::ErrorType;
use nagaya_api::generation::{Finish, GenerationDone, GenerationRequest, Phase, ReplyToolCall, Sample, TokenEvent};
use nagaya_api::identity::Capability;
use nagaya_api::message::{Content, Message, Part, Role, ToolCall};
use nagaya_api::openai::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatContent,
    ChatContentPart, ChatDelta, ChatDeltaFunction, ChatDeltaToolCall, ChatFunctionCall, ChatResponseMessage, ChatRole,
    ChatTool, ChatToolCall, ChatUsage, CompletionTokensDetails, StopSequence, ToolChoice,
};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use super::{created, decode_base64, intern_blocking, invalid, is_external_url, lookup_mime_blocking, parse_data_uri};
use crate::http::errors::{Failure, parse};
use crate::http::routes::bytes;
use crate::http::{Api, RequestId, Served, guarded};
use crate::service::error::ServiceError;

/// Matches `http::stream::QUEUE` so slow clients apply backpressure without dropping tokens.
const STREAM_QUEUE: usize = 256;

/// Max stop sequences accepted per OpenAI contract.
const MAX_STOPS: usize = 4;

enum PendingMedia {
    Inline { bytes: Vec<u8>, mime: String },
    Held { id: String, param: String },
}

enum RawPart {
    Text(String),
    Media(PendingMedia),
}

struct PreparedRequest {
    served: Arc<Served>,
    model_name: String,
    gen_req: GenerationRequest,
    stops: Vec<String>,
    suppress_tools: bool,
    n: u32,
    stream: bool,
    include_usage: bool,
}

fn validate_unsupported(req: &ChatCompletionRequest) -> Result<(), Failure> {
    if req.logit_bias.is_some() {
        return Err(invalid(
            "logit_bias",
            "nothing ran: logit_bias is not supported; remove logit_bias",
        ));
    }
    if req.frequency_penalty.is_some_and(|v| !v.is_finite() || v != 0.0) {
        return Err(invalid(
            "frequency_penalty",
            "nothing ran: non-zero frequency_penalty is not supported; omit it or send 0.0",
        ));
    }
    if req.presence_penalty.is_some_and(|v| !v.is_finite() || v != 0.0) {
        return Err(invalid(
            "presence_penalty",
            "nothing ran: non-zero presence_penalty is not supported; omit it or send 0.0",
        ));
    }
    if req.logprobs == Some(true) {
        return Err(invalid(
            "logprobs",
            "nothing ran: logprobs is not supported; omit it or send false",
        ));
    }
    if req.top_logprobs.is_some() {
        return Err(invalid(
            "top_logprobs",
            "nothing ran: top_logprobs is not supported; remove top_logprobs",
        ));
    }
    Ok(())
}

fn parse_stops(stop: Option<StopSequence>) -> Result<Vec<String>, Failure> {
    let stops = match stop {
        None => Vec::new(),
        Some(StopSequence::Single(s)) => vec![s],
        Some(StopSequence::Many(v)) => v,
    };
    if stops.len() > MAX_STOPS {
        return Err(invalid(
            "stop",
            format!(
                "nothing ran: stop has {} sequences; give at most {MAX_STOPS}",
                stops.len()
            ),
        ));
    }
    if stops.iter().any(String::is_empty) {
        return Err(invalid("stop", "nothing ran: stop sequences must not be empty"));
    }
    Ok(stops)
}

fn parse_tool_choice(choice: Option<&ToolChoice>) -> Result<bool, Failure> {
    match choice {
        None => Ok(false),
        Some(ToolChoice::Mode(mode)) if mode == "auto" => Ok(false),
        Some(ToolChoice::Mode(mode)) if mode == "none" => Ok(true),
        Some(ToolChoice::Mode(other)) => Err(invalid(
            "tool_choice",
            format!("nothing ran: tool_choice {other:?} is not supported; give \"auto\" or \"none\""),
        )),
        Some(ToolChoice::Object(_)) => Err(invalid(
            "tool_choice",
            "nothing ran: forced function tool_choice objects are not supported; give \"auto\" or \"none\"",
        )),
    }
}

fn convert_tools(raw: Option<Vec<ChatTool>>) -> Result<Vec<Tool>, Failure> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    raw.into_iter()
        .enumerate()
        .map(|(i, tool)| {
            if tool.r#type != "function" {
                return Err(invalid(
                    format!("tools[{i}].type"),
                    format!(
                        "nothing ran: tools[{i}].type is {:?}; only \"function\" is supported",
                        tool.r#type
                    ),
                ));
            }
            let input_schema = match tool.function.parameters {
                None => Map::new(),
                Some(Value::Object(map)) => map,
                Some(_) => {
                    return Err(invalid(
                        format!("tools[{i}].function.parameters"),
                        format!("nothing ran: tools[{i}].function.parameters must be a JSON object"),
                    ));
                }
            };
            Ok(Tool {
                name: tool.function.name,
                description: tool.function.description,
                input_schema,
            })
        })
        .collect()
}

fn convert_tool_calls(i: usize, calls: Option<Vec<ChatToolCall>>) -> Result<Vec<ToolCall>, Failure> {
    let Some(calls) = calls else {
        return Ok(Vec::new());
    };
    calls
        .into_iter()
        .enumerate()
        .map(|(j, call)| {
            let value: Value = serde_json::from_str(&call.function.arguments).map_err(|error| {
                invalid(
                    format!("messages[{i}].tool_calls[{j}].function.arguments"),
                    format!(
                        "nothing ran: messages[{i}].tool_calls[{j}].function.arguments is not valid JSON ({error})"
                    ),
                )
            })?;
            let Value::Object(input) = value else {
                return Err(invalid(
                    format!("messages[{i}].tool_calls[{j}].function.arguments"),
                    format!("nothing ran: messages[{i}].tool_calls[{j}].function.arguments must encode a JSON object"),
                ));
            };
            Ok(ToolCall {
                id: call.id,
                name: call.function.name,
                input,
            })
        })
        .collect()
}

struct StagedMessage {
    role: Role,
    parts: Option<Vec<RawPart>>,
    text: Option<String>,
    reasoning: Option<String>,
    tool_calls: Vec<ToolCall>,
    tool_call_id: Option<String>,
}

async fn convert_messages(
    api: &Arc<Api>,
    req_messages: Vec<nagaya_api::openai::ChatMessage>,
) -> Result<Vec<Message>, Failure> {
    let mut staged: Vec<StagedMessage> = Vec::with_capacity(req_messages.len());

    for (i, msg) in req_messages.into_iter().enumerate() {
        let role = match msg.role {
            ChatRole::System | ChatRole::Developer => Role::System,
            ChatRole::User => Role::User,
            ChatRole::Assistant => Role::Assistant,
            ChatRole::Tool => Role::Tool,
        };
        let tool_calls = convert_tool_calls(i, msg.tool_calls)?;
        let (text_content, parts_content) = match msg.content {
            ChatContent::Null => (None, None),
            ChatContent::Text(s) => (Some(s), None),
            ChatContent::Parts(parts) => {
                let mut raw_parts = Vec::with_capacity(parts.len());
                for (j, part) in parts.into_iter().enumerate() {
                    let at = format!("messages[{i}].content[{j}]");
                    match part {
                        ChatContentPart::Text { text } => raw_parts.push(RawPart::Text(text)),
                        ChatContentPart::ImageUrl { image_url } => {
                            let url_param = format!("{at}.image_url.url");
                            let url = image_url.url;
                            if is_external_url(&url) {
                                return Err(invalid(
                                    url_param,
                                    format!(
                                        "nothing ran: {at}.image_url.url is an external URL; send a data: URI or blake3: object id"
                                    ),
                                ));
                            } else if url.starts_with("data:") {
                                let (mime, bytes) = parse_data_uri(&url, &url_param)?;
                                raw_parts.push(RawPart::Media(PendingMedia::Inline { bytes, mime }));
                            } else if url.starts_with("blake3:") {
                                if let Some(problem) = nagaya_api::content_id_problem(&url) {
                                    return Err(invalid(
                                        url_param,
                                        format!("nothing ran: {at}.image_url.url {problem}"),
                                    ));
                                }
                                raw_parts.push(RawPart::Media(PendingMedia::Held {
                                    id: url,
                                    param: url_param,
                                }));
                            } else {
                                return Err(invalid(
                                    url_param,
                                    format!(
                                        "nothing ran: {at}.image_url.url must be a data: URI or blake3: content id"
                                    ),
                                ));
                            }
                        }
                        ChatContentPart::InputAudio { input_audio } => {
                            let fmt_param = format!("{at}.input_audio.format");
                            let mime = match input_audio.format.as_str() {
                                "wav" => "audio/wav".to_owned(),
                                other => {
                                    return Err(invalid(
                                        fmt_param,
                                        format!(
                                            "nothing ran: {at}.input_audio.format is {other:?}; only \"wav\" is supported"
                                        ),
                                    ));
                                }
                            };
                            let data_param = format!("{at}.input_audio.data");
                            let bytes = decode_base64(&input_audio.data, &data_param)?;
                            raw_parts.push(RawPart::Media(PendingMedia::Inline { bytes, mime }));
                        }
                    }
                }
                (None, Some(raw_parts))
            }
        };
        staged.push(StagedMessage {
            role,
            parts: parts_content,
            text: text_content,
            reasoning: msg.reasoning_content,
            tool_calls,
            tool_call_id: msg.tool_call_id,
        });
    }

    // Check if any message needs ObjectStore I/O, and run all interning/lookups on one call thread.
    let needs_store = staged.iter().any(|m| {
        m.parts
            .as_ref()
            .is_some_and(|ps| ps.iter().any(|p| matches!(p, RawPart::Media(_))))
    });
    let mut messages = Vec::with_capacity(staged.len());
    if !needs_store {
        for m in staged {
            let content = match (m.text, m.parts) {
                (Some(t), _) => Some(Content::Text(t)),
                (None, Some(ps)) => Some(Content::Parts(
                    ps.into_iter()
                        .map(|p| match p {
                            RawPart::Text(text) => Part::Text { text },
                            RawPart::Media(_) => unreachable!("checked needs_store"),
                        })
                        .collect(),
                )),
                (None, None) => None,
            };
            messages.push(Message {
                role: m.role,
                content,
                reasoning: m.reasoning,
                tool_calls: m.tool_calls,
                tool_call_id: m.tool_call_id,
                is_error: false,
                snap: false,
                open: false,
            });
        }
        return Ok(messages);
    }

    let inner = Arc::clone(api);
    messages = api
        .call(move || {
            let mut out = Vec::with_capacity(staged.len());
            for m in staged {
                let content = match (m.text, m.parts) {
                    (Some(t), _) => Some(Content::Text(t)),
                    (None, Some(ps)) => {
                        let mut resolved = Vec::with_capacity(ps.len());
                        for p in ps {
                            match p {
                                RawPart::Text(text) => resolved.push(Part::Text { text }),
                                RawPart::Media(PendingMedia::Inline { bytes, mime }) => {
                                    let id = intern_blocking(&inner, &bytes, &mime)?;
                                    resolved.push(Part::Object {
                                        id: format!("blake3:{}", id.hex()),
                                        mime,
                                    });
                                }
                                RawPart::Media(PendingMedia::Held { id, param }) => {
                                    let mime = lookup_mime_blocking(&inner, &id, &param)?;
                                    resolved.push(Part::Object { id, mime });
                                }
                            }
                        }
                        Some(Content::Parts(resolved))
                    }
                    (None, None) => None,
                };
                out.push(Message {
                    role: m.role,
                    content,
                    reasoning: m.reasoning,
                    tool_calls: m.tool_calls,
                    tool_call_id: m.tool_call_id,
                    is_error: false,
                    snap: false,
                    open: false,
                });
            }
            Ok(out)
        })
        .await?;
    Ok(messages)
}

async fn prepare(api: &Arc<Api>, body: &[u8]) -> Result<PreparedRequest, Failure> {
    let req: ChatCompletionRequest = parse(body, "chat completion")?;
    validate_unsupported(&req)?;
    let n = req.n.unwrap_or(1);
    if n == 0 {
        return Err(invalid("n", "nothing ran: n must be at least 1"));
    }
    let stream = req.stream.unwrap_or(false);
    if n > 1 && stream {
        return Err(invalid(
            "n",
            "nothing ran: streaming with n > 1 is not supported; send n: 1 or stream: false",
        ));
    }
    if u64::from(n) > crate::http::replies::REPLIES_PER_GENERATION {
        return Err(invalid(
            "n",
            format!(
                "nothing ran: n is {n}; give 1 to {}",
                crate::http::replies::REPLIES_PER_GENERATION
            ),
        ));
    }
    let stops = parse_stops(req.stop)?;
    let suppress_tools = parse_tool_choice(req.tool_choice.as_ref())?;
    let include_usage = req.stream_options.and_then(|o| o.include_usage).unwrap_or(false);
    let tools = if suppress_tools {
        Vec::new()
    } else {
        convert_tools(req.tools)?
    };
    let (raw_max_tokens, max_param) = match (req.max_completion_tokens, req.max_tokens) {
        (Some(v), _) => (Some(v), "max_completion_tokens"),
        (None, Some(v)) => (Some(v), "max_tokens"),
        (None, None) => (None, "max_tokens"),
    };
    if raw_max_tokens == Some(0) {
        return Err(invalid(
            max_param,
            format!("nothing ran: {max_param} must be at least 1"),
        ));
    }
    let messages = convert_messages(api, req.messages).await?;

    let (served, model_name) = api.route_text(&req.model)?;
    let served_model = api.served_model(&served);
    let thinking = match req.reasoning_effort.as_deref() {
        None => served_model.has(Capability::Thinking),
        Some("none") => false,
        Some("low") | Some("medium") | Some("high") => {
            if !served_model.has(Capability::Thinking) {
                return Err(invalid(
                    "reasoning_effort",
                    format!(
                        "nothing ran: model {} does not declare thinking; omit reasoning_effort or send \"none\"",
                        served_model.model
                    ),
                ));
            }
            true
        }
        Some(other) => {
            return Err(invalid(
                "reasoning_effort",
                format!("nothing ran: reasoning_effort is {other:?}; give \"none\", \"low\", \"medium\", or \"high\""),
            ));
        }
    };
    let context_tokens = served.service.config().context_tokens.min(u32::MAX as usize) as u32;
    let max_tokens = match raw_max_tokens {
        Some(v) => u32::try_from(v).map_err(|_| {
            invalid(
                max_param,
                format!("nothing ran: {max_param} is {v}; give 1 to {context_tokens}"),
            )
        })?,
        None => context_tokens,
    };
    let sample = (req.temperature.is_some() || req.top_p.is_some() || req.seed.is_some()).then_some(Sample {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        min_p: None,
        seed: req.seed,
    });
    let context = Context {
        thinking,
        tools,
        queue: None,
        control: Vec::new(),
        layer_loop: None,
        cycles: None,
        messages,
    };
    Api::check_thinking(&served_model, &[&context], false)?;
    let gen_req = GenerationRequest {
        model: req.model,
        context,
        max_tokens,
        sample,
        stream: stream.then_some(true),
        decisions: Vec::new(),
        class: None,
        priority: None,
        output: None,
        previews: None,
    };
    gen_req.validate().map_err(ServiceError::Invalid)?;
    Ok(PreparedRequest {
        served,
        model_name,
        gen_req,
        stops,
        suppress_tools,
        n,
        stream,
        include_usage,
    })
}

fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

fn map_tool_calls(calls: Vec<ReplyToolCall>) -> Vec<ChatToolCall> {
    calls
        .into_iter()
        .map(|call| match call {
            ReplyToolCall::Parsed { id, name, input, .. } => ChatToolCall {
                id,
                r#type: "function".to_owned(),
                function: ChatFunctionCall {
                    name,
                    arguments: serde_json::to_string(&input).expect("tool call input is JSON"),
                },
            },
            ReplyToolCall::Unparsed { id, name, raw, .. } => ChatToolCall {
                id,
                r#type: "function".to_owned(),
                function: ChatFunctionCall {
                    name: name.unwrap_or_default(),
                    arguments: raw,
                },
            },
        })
        .collect()
}

fn map_finish_reason(finish: Finish, stopped: bool, has_tool_calls: bool) -> String {
    if stopped {
        return "stop".to_owned();
    }
    if has_tool_calls {
        return "tool_calls".to_owned();
    }
    match finish {
        Finish::EndTurn => "stop",
        Finish::ToolUse => "tool_calls",
        Finish::MaxTokens | Finish::ContextFull => "length",
    }
    .to_owned()
}

fn map_usage(usage: nagaya_api::context::Usage) -> ChatUsage {
    ChatUsage {
        prompt_tokens: usage.prompt,
        completion_tokens: usage.completion,
        total_tokens: usage.prompt + usage.completion,
        completion_tokens_details: (usage.reasoning > 0).then_some(CompletionTokensDetails {
            reasoning_tokens: Some(usage.reasoning),
        }),
    }
}

fn done_to_choice(
    index: u32,
    done: GenerationDone,
    stops: &[String],
    suppress_tools: bool,
) -> (ChatChoice, nagaya_api::context::Usage) {
    let mut content = done.content;
    let stopped = if let Some(pos) = earliest_stop(&content, stops) {
        content.truncate(pos);
        true
    } else {
        false
    };
    let tool_calls = if suppress_tools || done.tool_calls.is_empty() {
        None
    } else {
        Some(map_tool_calls(done.tool_calls))
    };
    let has_tool_calls = tool_calls.is_some();
    let finish_reason = map_finish_reason(done.finish, stopped, has_tool_calls);
    let reasoning_content = (!done.reasoning.is_empty()).then_some(done.reasoning);
    let content_opt = if has_tool_calls && content.is_empty() {
        None
    } else {
        Some(content)
    };
    let choice = ChatChoice {
        index,
        message: ChatResponseMessage {
            role: ChatRole::Assistant,
            content: content_opt,
            reasoning_content,
            tool_calls,
        },
        finish_reason: Some(finish_reason),
    };
    (choice, done.usage)
}

async fn non_streaming(api: Arc<Api>, prep: PreparedRequest, id: RequestId) -> Response {
    let n = prep.n as usize;
    let requests: Vec<GenerationRequest> = (0..n)
        .map(|i| {
            let mut req = prep.gen_req.clone();
            req.stream = None;
            if let Some(sample) = req.sample.as_mut()
                && let Some(seed) = sample.seed
            {
                sample.seed = Some(seed.wrapping_add(i as u64));
            }
            req
        })
        .collect();

    let mut results: Vec<Option<Result<GenerationDone, Failure>>> = (0..n).map(|_| None).collect();
    let mut waiting: Vec<usize> = (0..n).collect();
    while !waiting.is_empty() {
        let runs = waiting.iter().map(|&i| {
            let served = Arc::clone(&prep.served);
            let req = requests[i].clone();
            let api = Arc::clone(&api);
            async move { api.call(move || served.service.generate(&req, None)).await }
        });
        let round = futures_util::future::join_all(runs).await;
        let mut ended = false;
        let mut busy = Vec::new();
        for (&i, res) in waiting.iter().zip(round) {
            match &res {
                Ok(_) => ended = true,
                Err(failure) if failure.body.error.r#type == ErrorType::Busy => busy.push(i),
                Err(_) => {}
            }
            results[i] = Some(res);
        }
        if !ended {
            break;
        }
        waiting = busy;
    }

    let mut choices = Vec::with_capacity(n);
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;
    for (i, result) in results.into_iter().enumerate() {
        let done = match result.expect("every choice ran in round 0") {
            Ok(done) => done,
            Err(failure) => return failure.respond(&id),
        };
        let (choice, usage) = done_to_choice(i as u32, done, &prep.stops, prep.suppress_tools);
        if i == 0 {
            prompt_tokens = usage.prompt;
        }
        completion_tokens += usage.completion;
        reasoning_tokens += usage.reasoning;
        choices.push(choice);
    }

    let usage = ChatUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        completion_tokens_details: (reasoning_tokens > 0).then_some(CompletionTokensDetails {
            reasoning_tokens: Some(reasoning_tokens),
        }),
    };
    let resp = ChatCompletionResponse {
        id: format!("chatcmpl-{}", id.0),
        object: "chat.completion".to_owned(),
        created: created(),
        model: prep.model_name,
        choices,
        usage: Some(usage),
        system_fingerprint: None,
    };
    crate::http::routes::json(StatusCode::OK, &resp)
}

enum StreamItem {
    Token(TokenEvent),
    End(Box<Result<GenerationDone, ServiceError>>),
}

struct StreamState {
    first: Option<StreamItem>,
    items: mpsc::Receiver<StreamItem>,
    api: Arc<Api>,
    id: RequestId,
    chat_id: String,
    model: String,
    created: u64,
    stops: Vec<String>,
    max_stop_len: usize,
    suppress_tools: bool,
    include_usage: bool,
    sent_role: bool,
    pending: String,
    stopped: bool,
    ended: bool,
}

impl StreamState {
    fn chunk(&self, choices: Vec<ChatChunkChoice>, usage: Option<ChatUsage>) -> Event {
        let payload = ChatCompletionChunk {
            id: self.chat_id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
            system_fingerprint: None,
        };
        Event::default().data(serde_json::to_string(&payload).expect("SSE chunk encodes"))
    }

    fn take_role(&mut self) -> Option<ChatRole> {
        if self.sent_role {
            None
        } else {
            self.sent_role = true;
            Some(ChatRole::Assistant)
        }
    }

    fn push_content(&mut self, piece: &str) -> Vec<Event> {
        if self.stopped || piece.is_empty() {
            return Vec::new();
        }
        if self.stops.is_empty() {
            let role = self.take_role();
            return vec![self.chunk(
                vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role,
                        content: Some(piece.to_owned()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                None,
            )];
        }
        self.pending.push_str(piece);
        if let Some(pos) = earliest_stop(&self.pending, &self.stops) {
            let emit = self.pending[..pos].to_owned();
            self.pending.clear();
            self.stopped = true;
            if emit.is_empty() {
                return Vec::new();
            }
            let role = self.take_role();
            return vec![self.chunk(
                vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role,
                        content: Some(emit),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                None,
            )];
        }
        // Hold back at most `max_stop_len - 1` bytes so a stop sequence spanning tokens never leaks.
        let keep = self.max_stop_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return Vec::new();
        }
        let mut safe = self.pending.len() - keep;
        while safe > 0 && !self.pending.is_char_boundary(safe) {
            safe -= 1;
        }
        if safe == 0 {
            return Vec::new();
        }
        let emit = self.pending[..safe].to_owned();
        self.pending.drain(..safe);
        let role = self.take_role();
        vec![self.chunk(
            vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role,
                    content: Some(emit),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            None,
        )]
    }

    fn finish_ok(&mut self, done: GenerationDone) -> Vec<Event> {
        let mut events = Vec::new();
        if !self.stopped && !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            let role = self.take_role();
            events.push(self.chunk(
                vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role,
                        content: Some(tail),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                None,
            ));
        }
        let has_tool_calls = !self.suppress_tools && !self.stopped && !done.tool_calls.is_empty();
        if has_tool_calls {
            let role = self.take_role();
            let tool_calls = map_tool_calls(done.tool_calls)
                .into_iter()
                .enumerate()
                .map(|(i, call)| ChatDeltaToolCall {
                    index: i as u32,
                    id: Some(call.id),
                    r#type: Some(call.r#type),
                    function: Some(ChatDeltaFunction {
                        name: Some(call.function.name),
                        arguments: Some(call.function.arguments),
                    }),
                })
                .collect();
            events.push(self.chunk(
                vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role,
                        content: None,
                        reasoning_content: None,
                        tool_calls: Some(tool_calls),
                    },
                    finish_reason: None,
                }],
                None,
            ));
        }
        let finish_reason = map_finish_reason(done.finish, self.stopped, has_tool_calls);
        let role = self.take_role();
        events.push(self.chunk(
            vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role,
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some(finish_reason),
            }],
            None,
        ));
        if self.include_usage {
            events.push(self.chunk(Vec::new(), Some(map_usage(done.usage))));
        }
        events.push(Event::default().data("[DONE]"));
        events
    }

    fn finish_err(&self, error: ServiceError) -> Vec<Event> {
        let failure = self.api.failed(error);
        let body = (*failure.body).with_request_id(self.id.0.clone());
        vec![
            Event::default().data(serde_json::to_string(&body).expect("error body encodes")),
            Event::default().data("[DONE]"),
        ]
    }
}

async fn streaming(api: Arc<Api>, prep: PreparedRequest, id: RequestId) -> Response {
    let permit = match api.permit() {
        Ok(permit) => permit,
        Err(failure) => return failure.respond(&id),
    };
    let (out, mut items) = mpsc::channel::<StreamItem>(1);
    let served = Arc::clone(&prep.served);
    let request = prep.gen_req;
    let started = api.spawn(move || {
        let (tokens, events) = sync_channel::<TokenEvent>(STREAM_QUEUE);
        let relay_out = out.clone();
        let result = match std::thread::Builder::new()
            .name("nagaya-openai-stream".to_owned())
            .spawn(move || {
                for event in events {
                    if relay_out.blocking_send(StreamItem::Token(event)).is_err() {
                        return;
                    }
                }
            }) {
            Ok(forwarder) => {
                let result = guarded(|| served.service.generate(&request, Some(tokens)));
                let _ = forwarder.join();
                result
            }
            Err(error) => Err(ServiceError::internal(format!("cannot start a stream thread: {error}"))),
        };
        let _ = out.blocking_send(StreamItem::End(Box::new(result)));
        drop(permit);
    });
    if let Err(failure) = started {
        return failure.respond(&id);
    }

    let first = match items.recv().await {
        Some(StreamItem::End(result)) if result.is_err() => {
            return api.failed(result.err().expect("checked err")).respond(&id);
        }
        Some(item) => item,
        None => {
            return api
                .failed(ServiceError::internal("a generation ended with no result"))
                .respond(&id);
        }
    };

    let max_stop_len = prep.stops.iter().map(String::len).max().unwrap_or(0);
    let state = StreamState {
        first: Some(first),
        items,
        api,
        chat_id: format!("chatcmpl-{}", id.0),
        id,
        model: prep.model_name,
        created: created(),
        stops: prep.stops,
        max_stop_len,
        suppress_tools: prep.suppress_tools,
        include_usage: prep.include_usage,
        sent_role: false,
        pending: String::new(),
        stopped: false,
        ended: false,
    };

    let stream = futures_util::stream::unfold(state, |mut state| async move {
        if state.ended {
            return None;
        }
        let item = match state.first.take() {
            Some(item) => Some(item),
            None => state.items.recv().await,
        };
        let events = match item {
            Some(StreamItem::Token(token)) => match token.phase {
                Phase::Reasoning => {
                    if token.piece.is_empty() {
                        Vec::new()
                    } else {
                        let role = state.take_role();
                        vec![state.chunk(
                            vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role,
                                    content: None,
                                    reasoning_content: Some(token.piece),
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            None,
                        )]
                    }
                }
                Phase::Content => state.push_content(&token.piece),
                Phase::Call | Phase::Unknown => Vec::new(),
            },
            Some(StreamItem::End(result)) => {
                state.ended = true;
                match *result {
                    Ok(done) => state.finish_ok(done),
                    Err(error) => state.finish_err(error),
                }
            }
            None => {
                state.ended = true;
                state.finish_err(ServiceError::internal("a generation ended with no result"))
            }
        };
        let iter = futures_util::stream::iter(events.into_iter().map(Ok::<Event, Infallible>));
        Some((iter, state))
    });
    Sse::new(futures_util::StreamExt::flatten(stream)).into_response()
}

pub(super) async fn completions(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    body: Body,
) -> Response {
    let raw = match bytes(body).await {
        Ok(raw) => raw,
        Err(failure) => return failure.respond(&id),
    };
    let prep = match prepare(&api, &raw).await {
        Ok(prep) => prep,
        Err(failure) => return failure.respond(&id),
    };
    if prep.stream {
        streaming(api, prep, id).await
    } else {
        non_streaming(api, prep, id).await
    }
}
